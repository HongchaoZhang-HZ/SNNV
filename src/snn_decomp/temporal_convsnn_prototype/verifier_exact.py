from __future__ import annotations

from dataclasses import dataclass

import torch

from .input_star import compile_temporal_bounds_to_input_spiking_star
from .pipeline_exact import propagate_temporal_convsnn_spiking_stars
from .properties import certify_earliest_spike_target
from .spiking_star import SpikingStarSet
from .state import TemporalBounds
from .specs import TemporalConvSNNSpec


@dataclass(frozen=True)
class ExactSpikingStarVerificationResult:
    branch_count: int
    branch_certified: tuple[bool, ...]
    certified: bool


def verify_exact_temporal_bounds_earliest_spike_target(
    *,
    spec: TemporalConvSNNSpec,
    input_bounds: TemporalBounds,
    target_class: int,
    threshold: float = 1.0,
) -> ExactSpikingStarVerificationResult:
    input_spiking_star = compile_temporal_bounds_to_input_spiking_star(input_bounds)
    final_state = propagate_temporal_convsnn_spiking_stars(spec, input_spiking_star)
    return certify_exact_output_spiking_star_set(
        spiking_star=final_state.layer_sets[-1].spiking_star_set,
        output_features=spec.output_shape[0],
        time_horizon=spec.time_horizon,
        target_class=target_class,
        threshold=threshold,
    )


def certify_exact_output_spiking_star_set(
    *,
    spiking_star: SpikingStarSet,
    output_features: int,
    time_horizon: int,
    target_class: int,
    threshold: float = 1.0,
) -> ExactSpikingStarVerificationResult:
    branch_stars = (
        tuple(region.refined_star for region in spiking_star.pattern_regions)
        if spiking_star.pattern_regions is not None
        else (spiking_star.input_star,)
    )

    branch_results = []
    for branch_star in branch_stars:
        bounds = exact_output_star_to_temporal_bounds(
            branch_star,
            output_features=output_features,
            time_horizon=time_horizon,
        )
        certified = bool(
            certify_earliest_spike_target(
                bounds,
                target_class=target_class,
                threshold=threshold,
            ).item()
        )
        branch_results.append(certified)

    return ExactSpikingStarVerificationResult(
        branch_count=len(branch_results),
        branch_certified=tuple(branch_results),
        certified=all(branch_results),
    )


def exact_output_star_to_temporal_bounds(
    star: object,
    *,
    output_features: int,
    time_horizon: int,
) -> TemporalBounds:
    lower, upper = star.get_ranges(parallel=False)
    expected_dim = output_features * time_horizon
    if lower.shape != (expected_dim,) or upper.shape != (expected_dim,):
        raise ValueError(
            f"Output star dimension mismatch: expected {expected_dim}, got {lower.shape[0]}"
        )

    lower_tensor = torch.tensor(lower, dtype=torch.float64).reshape(time_horizon, output_features).transpose(0, 1).unsqueeze(0)
    upper_tensor = torch.tensor(upper, dtype=torch.float64).reshape(time_horizon, output_features).transpose(0, 1).unsqueeze(0)
    return TemporalBounds(lower=lower_tensor, upper=upper_tensor)
