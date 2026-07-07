from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from .fixed_pattern_star import FixedIFPatternStarRegion
from .pattern_enumeration import (
    Prefilter,
    enumerate_jointly_feasible_patterns,
    feasible_spike_times_from_star_currents,
)
from .spiking_star import SpikingStarSet
from .specs import Conv2DSpec, LinearSpec


@dataclass(frozen=True)
class ExactAffineLayerResult:
    output_set: SpikingStarSet
    time_slices: tuple[tuple[object, ...], ...]


@dataclass(frozen=True)
class ExactIFLayerStats:
    source_region_count: int
    total_candidate_pattern_count: int
    total_surviving_pattern_count: int
    per_source_candidate_pattern_count: tuple[int, ...]
    per_source_surviving_pattern_count: tuple[int, ...]
    enumeration_ms: float
    refinement_ms: float
    total_lp_node_count: int = 0
    total_pruned_node_count: int = 0
    per_source_lp_node_count: tuple[int, ...] = ()
    per_source_pruned_node_count: tuple[int, ...] = ()


@dataclass(frozen=True)
class ExactIFLayerResult:
    output_set: SpikingStarSet
    stats: ExactIFLayerStats


def propagate_exact_linear_layer(
    spiking_star: SpikingStarSet,
    layer: LinearSpec,
) -> ExactAffineLayerResult:
    base_matrix = np.asarray(layer.weight.detach().cpu().numpy(), dtype=np.float64)
    base_bias = (
        None if layer.bias is None else np.asarray(layer.bias.detach().cpu().numpy(), dtype=np.float64)
    )
    return _propagate_exact_affine(
        spiking_star=spiking_star,
        base_matrix=base_matrix,
        base_bias=base_bias,
    )


def propagate_exact_conv2d_layer(
    spiking_star: SpikingStarSet,
    layer: Conv2DSpec,
) -> ExactAffineLayerResult:
    base_matrix, base_bias = _conv2d_affine_map(layer)
    return _propagate_exact_affine(
        spiking_star=spiking_star,
        base_matrix=np.asarray(base_matrix, dtype=np.float64),
        base_bias=None if base_bias is None else np.asarray(base_bias, dtype=np.float64),
    )


def propagate_exact_if_layer(
    *,
    spiking_star: SpikingStarSet,
    current_stars_by_pattern: tuple[tuple[object, ...], ...],
    layer_shape: tuple[int, ...],
    time_horizon: int,
    threshold: float,
    prefilter: Prefilter = "box_sound",
) -> ExactIFLayerResult:
    source_stars = (
        tuple(region.refined_star for region in spiking_star.pattern_regions)
        if spiking_star.pattern_regions is not None
        else (spiking_star.input_star,)
    )
    if len(current_stars_by_pattern) != len(source_stars):
        raise ValueError("current_stars_by_pattern length must match the number of source regions")

    surviving_regions = []
    per_source_candidate_pattern_count = []
    per_source_surviving_pattern_count = []
    per_source_lp_node_count = []
    per_source_pruned_node_count = []
    enumeration_ms = 0.0
    refinement_ms = 0.0
    for base_star, current_stars in zip(source_stars, current_stars_by_pattern):
        enumeration_start = perf_counter()
        feasible_times = feasible_spike_times_from_star_currents(
            current_stars=tuple(current_stars),
            layer_shape=layer_shape,
            time_horizon=time_horizon,
            threshold=threshold,
            prefilter=prefilter,
        )
        dfs_result = enumerate_jointly_feasible_patterns(
            current_stars=tuple(current_stars),
            base_star=base_star,
            feasible_times=feasible_times,
            layer_shape=layer_shape,
            time_horizon=time_horizon,
            threshold=threshold,
        )
        survivor_patterns = dfs_result.patterns
        enumeration_ms += (perf_counter() - enumeration_start) * 1000.0

        # The naive Cartesian product is the RQ1 numerator; report it without
        # instantiating it (the DFS never materialized it).
        candidate_count = 1
        for options in feasible_times:
            candidate_count *= len(options)
        per_source_candidate_pattern_count.append(candidate_count)
        per_source_lp_node_count.append(dfs_result.lp_node_count)
        per_source_pruned_node_count.append(dfs_result.pruned_node_count)

        refinement_start = perf_counter()
        # DFS survivors are jointly feasible by construction, so we refine only
        # them and skip the per-region is_empty_set re-check (which would solve a
        # giant LP over the full base predicate matrix for every survivor).
        if survivor_patterns:
            branched = SpikingStarSet.from_fixed_if_patterns(
                input_star=base_star,
                current_stars=tuple(current_stars),
                patterns=survivor_patterns,
                threshold=threshold,
            )
            assert branched.pattern_regions is not None
            for region in branched.pattern_regions:
                surviving_regions.append(
                    FixedIFPatternStarRegion(
                        pattern=region.pattern,
                        refined_star=_merge_time_slices(region.spike_stars),
                        pre_reset_membrane_stars=region.pre_reset_membrane_stars,
                        spike_stars=region.spike_stars,
                    )
                )
        refinement_ms += (perf_counter() - refinement_start) * 1000.0
        per_source_surviving_pattern_count.append(len(survivor_patterns))

    if len(surviving_regions) == 0:
        raise ValueError("Exact IF propagation found no feasible firing patterns")

    output_set = SpikingStarSet.from_pattern_regions(
        input_star=surviving_regions[0].refined_star,
        pattern_regions=tuple(surviving_regions),
    )
    return ExactIFLayerResult(
        output_set=output_set,
        stats=ExactIFLayerStats(
            source_region_count=len(source_stars),
            total_candidate_pattern_count=sum(per_source_candidate_pattern_count),
            total_surviving_pattern_count=sum(per_source_surviving_pattern_count),
            per_source_candidate_pattern_count=tuple(per_source_candidate_pattern_count),
            per_source_surviving_pattern_count=tuple(per_source_surviving_pattern_count),
            enumeration_ms=enumeration_ms,
            refinement_ms=refinement_ms,
            total_lp_node_count=sum(per_source_lp_node_count),
            total_pruned_node_count=sum(per_source_pruned_node_count),
            per_source_lp_node_count=tuple(per_source_lp_node_count),
            per_source_pruned_node_count=tuple(per_source_pruned_node_count),
        ),
    )


def _propagate_exact_affine(
    *,
    spiking_star: SpikingStarSet,
    base_matrix: np.ndarray,
    base_bias: np.ndarray | None,
) -> ExactAffineLayerResult:
    """
    Apply one per-timestep affine map to every reachable pattern's star.

    The temporal map is block-diagonal across the ``time_horizon`` blocks of the
    state (output block ``t`` depends only on input block ``t``). Rather than
    materializing the full ``(T*out) x (T*in)`` ``kron`` matrix and multiplying
    through its ``T*(T-1)`` zero blocks, we apply the small ``out x in`` map to
    each timestep slice directly. This is mathematically identical to the dense
    block-diagonal map but avoids the ``T**2`` blow-up in the matmul.
    """

    block_rows = int(base_matrix.shape[0])
    block_cols = int(base_matrix.shape[1])
    time_horizon = spiking_star.time_horizon

    if spiking_star.pattern_regions is None:
        source_stars = tuple(spiking_star.input_star for _ in spiking_star.patterns)
    else:
        source_stars = tuple(region.refined_star for region in spiking_star.pattern_regions)

    output_stars = tuple(
        _apply_blockwise_affine(
            star,
            base_matrix=base_matrix,
            base_bias=base_bias,
            block_rows=block_rows,
            block_cols=block_cols,
            time_horizon=time_horizon,
        )
        for star in source_stars
    )
    rebuilt = _rebuild_spiking_star_set(spiking_star, output_stars)
    time_slices = tuple(
        _split_star_into_time_slices(star, block_rows=block_rows, time_horizon=time_horizon)
        for star in output_stars
    )
    return ExactAffineLayerResult(output_set=rebuilt, time_slices=time_slices)


def _apply_blockwise_affine(
    star: object,
    *,
    base_matrix: np.ndarray,
    base_bias: np.ndarray | None,
    block_rows: int,
    block_cols: int,
    time_horizon: int,
) -> object:
    state_v = np.asarray(star.V, dtype=np.float64)
    expected_rows = block_cols * time_horizon
    if state_v.shape[0] != expected_rows:
        raise ValueError(
            f"affine input has {state_v.shape[0]} rows, expected "
            f"{expected_rows} = block_cols({block_cols}) * time_horizon({time_horizon})"
        )

    num_columns = state_v.shape[1]
    output_v = np.empty((block_rows * time_horizon, num_columns), dtype=np.float64)
    for timestep in range(time_horizon):
        in_start = timestep * block_cols
        out_start = timestep * block_rows
        block = base_matrix @ state_v[in_start : in_start + block_cols]
        if base_bias is not None:
            block[:, 0] = block[:, 0] + base_bias
        output_v[out_start : out_start + block_rows] = block

    return type(star)(
        V=output_v,
        C=star.C.copy(),
        d=star.d.copy(),
        pred_lb=star.pred_lb.copy(),
        pred_ub=star.pred_ub.copy(),
    )


def _rebuild_spiking_star_set(
    source: SpikingStarSet,
    output_stars: tuple[object, ...],
) -> SpikingStarSet:
    if source.pattern_regions is None:
        return SpikingStarSet(input_star=output_stars[0], patterns=source.patterns)

    rebuilt_regions = tuple(
        FixedIFPatternStarRegion(
            pattern=region.pattern,
            refined_star=output_star,
            pre_reset_membrane_stars=region.pre_reset_membrane_stars,
            spike_stars=region.spike_stars,
        )
        for region, output_star in zip(source.pattern_regions, output_stars)
    )
    return SpikingStarSet.from_pattern_regions(
        input_star=output_stars[0],
        pattern_regions=rebuilt_regions,
    )


def _split_star_into_time_slices(
    star: object,
    *,
    block_rows: int,
    time_horizon: int,
) -> tuple[object, ...]:
    slices = []
    for timestep in range(time_horizon):
        start = timestep * block_rows
        end = start + block_rows
        slices.append(
            type(star)(
                V=star.V[start:end].copy(),
                C=star.C.copy(),
                d=star.d.copy(),
                pred_lb=star.pred_lb.copy(),
                pred_ub=star.pred_ub.copy(),
            )
        )
    return tuple(slices)


def _merge_time_slices(stars: tuple[object, ...]) -> object:
    if len(stars) == 0:
        raise ValueError("time-indexed stars must contain at least one slice")

    template = stars[0]
    return type(template)(
        V=np.vstack([star.V for star in stars]),
        C=template.C.copy(),
        d=template.d.copy(),
        pred_lb=template.pred_lb.copy(),
        pred_ub=template.pred_ub.copy(),
    )


def _conv2d_affine_map(layer: Conv2DSpec) -> tuple[np.ndarray, np.ndarray | None]:
    input_dim = int(np.prod(layer.input_shape))
    basis = torch.eye(input_dim, dtype=layer.weight.dtype).reshape(input_dim, *layer.input_shape)
    output = F.conv2d(
        basis,
        layer.weight,
        bias=None,
        stride=layer.stride,
        padding=layer.padding,
        dilation=layer.dilation,
        groups=layer.groups,
    )
    matrix = output.reshape(input_dim, -1).T.detach().cpu().numpy()

    if layer.bias is None:
        return matrix, None

    zero_input = torch.zeros((1, *layer.input_shape), dtype=layer.weight.dtype)
    bias_image = F.conv2d(
        zero_input,
        layer.weight,
        bias=layer.bias,
        stride=layer.stride,
        padding=layer.padding,
        dilation=layer.dilation,
        groups=layer.groups,
    )
    return matrix, bias_image.reshape(-1).detach().cpu().numpy()
