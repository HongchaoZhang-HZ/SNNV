from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .fixed_pattern_star import FixedIFPatternStarRegion
from .pattern_enumeration import enumerate_feasible_spike_once_patterns
from .spiking_star import PatternConditionedAffineMap, SpikingStarSet
from .specs import Conv2DSpec, LinearSpec


@dataclass(frozen=True)
class ExactAffineLayerResult:
    output_set: SpikingStarSet
    time_slices: tuple[tuple[object, ...], ...]


def propagate_exact_linear_layer(
    spiking_star: SpikingStarSet,
    layer: LinearSpec,
) -> ExactAffineLayerResult:
    time_horizon = spiking_star.time_horizon
    base_matrix = layer.weight.detach().cpu().numpy()
    base_bias = None if layer.bias is None else layer.bias.detach().cpu().numpy()
    matrix = _repeat_block_diagonal(base_matrix, time_horizon)
    bias = _repeat_bias(base_bias, time_horizon)
    return _propagate_exact_affine(
        spiking_star=spiking_star,
        matrix=matrix,
        bias=bias,
        block_rows=layer.output_features,
    )


def propagate_exact_conv2d_layer(
    spiking_star: SpikingStarSet,
    layer: Conv2DSpec,
) -> ExactAffineLayerResult:
    time_horizon = spiking_star.time_horizon
    base_matrix, base_bias = _conv2d_affine_map(layer)
    matrix = _repeat_block_diagonal(base_matrix, time_horizon)
    bias = _repeat_bias(base_bias, time_horizon)
    block_rows = int(np.prod(layer.output_shape))
    return _propagate_exact_affine(
        spiking_star=spiking_star,
        matrix=matrix,
        bias=bias,
        block_rows=block_rows,
    )


def propagate_exact_if_layer(
    *,
    spiking_star: SpikingStarSet,
    current_stars_by_pattern: tuple[tuple[object, ...], ...],
    layer_shape: tuple[int, ...],
    time_horizon: int,
    threshold: float,
) -> SpikingStarSet:
    source_stars = (
        tuple(region.refined_star for region in spiking_star.pattern_regions)
        if spiking_star.pattern_regions is not None
        else (spiking_star.input_star,)
    )
    if len(current_stars_by_pattern) != len(source_stars):
        raise ValueError("current_stars_by_pattern length must match the number of source regions")

    surviving_regions = []
    for base_star, current_stars in zip(source_stars, current_stars_by_pattern):
        candidate_patterns = enumerate_feasible_spike_once_patterns(
            current_stars=tuple(current_stars),
            layer_shape=layer_shape,
            time_horizon=time_horizon,
            threshold=threshold,
        )
        branched = SpikingStarSet.from_fixed_if_patterns(
            input_star=base_star,
            current_stars=tuple(current_stars),
            patterns=candidate_patterns,
            threshold=threshold,
        )
        assert branched.pattern_regions is not None
        for region in branched.pattern_regions:
            if region.refined_star.is_empty_set():
                continue
            surviving_regions.append(
                FixedIFPatternStarRegion(
                    pattern=region.pattern,
                    refined_star=_merge_time_slices(region.spike_stars),
                    pre_reset_membrane_stars=region.pre_reset_membrane_stars,
                    spike_stars=region.spike_stars,
                )
            )

    if len(surviving_regions) == 0:
        raise ValueError("Exact IF propagation found no feasible firing patterns")

    return SpikingStarSet.from_pattern_regions(
        input_star=surviving_regions[0].refined_star,
        pattern_regions=tuple(surviving_regions),
    )


def _propagate_exact_affine(
    *,
    spiking_star: SpikingStarSet,
    matrix: np.ndarray,
    bias: np.ndarray | None,
    block_rows: int,
) -> ExactAffineLayerResult:
    maps = tuple(
        PatternConditionedAffineMap(
            pattern=pattern,
            matrix=matrix,
            bias=bias,
        )
        for pattern in spiking_star.patterns
    )
    output_stars = spiking_star.exact_affine_images(maps)
    rebuilt = _rebuild_spiking_star_set(spiking_star, output_stars)
    time_slices = tuple(
        _split_star_into_time_slices(star, block_rows=block_rows, time_horizon=spiking_star.time_horizon)
        for star in output_stars
    )
    return ExactAffineLayerResult(output_set=rebuilt, time_slices=time_slices)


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


def _repeat_block_diagonal(base_matrix: np.ndarray, time_horizon: int) -> np.ndarray:
    base = np.asarray(base_matrix, dtype=np.float64)
    return np.kron(np.eye(time_horizon, dtype=np.float64), base)


def _repeat_bias(base_bias: np.ndarray | None, time_horizon: int) -> np.ndarray | None:
    if base_bias is None:
        return None
    return np.tile(np.asarray(base_bias, dtype=np.float64), time_horizon)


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
