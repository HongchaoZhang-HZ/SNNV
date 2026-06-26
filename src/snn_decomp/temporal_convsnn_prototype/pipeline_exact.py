from __future__ import annotations

from .semantics_exact import (
    propagate_exact_conv2d_layer,
    propagate_exact_if_layer,
    propagate_exact_linear_layer,
)
from .specs import TemporalConvSNNSpec
from .spiking_star import SpikingStarSet
from .state_exact import ExactSpikingStarState, initialize_exact_spiking_star_state


def propagate_temporal_convsnn_spiking_stars(
    spec: TemporalConvSNNSpec,
    input_spiking_star: SpikingStarSet,
) -> ExactSpikingStarState:
    state = initialize_exact_spiking_star_state(spec, input_spiking_star)
    current = input_spiking_star
    pending_currents_by_pattern: tuple[tuple[object, ...], ...] | None = None

    for layer in spec.layers:
        if layer.kind == "conv2d":
            result = propagate_exact_conv2d_layer(current, layer)
            current = result.output_set
            pending_currents_by_pattern = result.time_slices
        elif layer.kind == "if":
            if pending_currents_by_pattern is None:
                raise ValueError("IF layer requires exact current stars from a preceding affine layer")
            current = propagate_exact_if_layer(
                spiking_star=current,
                current_stars_by_pattern=pending_currents_by_pattern,
                layer_shape=layer.output_shape,
                time_horizon=spec.time_horizon,
                threshold=layer.threshold,
            )
            pending_currents_by_pattern = None
        elif layer.kind == "linear":
            result = propagate_exact_linear_layer(current, layer)
            current = result.output_set
            pending_currents_by_pattern = result.time_slices
        else:
            raise ValueError(f"Unsupported layer kind in exact pipeline: {layer.kind}")

        state = state.append(
            layer_name=layer.name,
            layer_kind=layer.kind,
            spiking_star_set=current,
        )

    return state


def summarize_exact_spiking_star_trace(
    state: ExactSpikingStarState,
) -> tuple[dict[str, object], ...]:
    return tuple(
        {
            "layer_name": layer.layer_name,
            "layer_kind": layer.layer_kind,
            "branch_count": layer.spiking_star_set.num_patterns,
            "pattern_time_horizon": layer.spiking_star_set.time_horizon,
        }
        for layer in state.layer_sets
    )
