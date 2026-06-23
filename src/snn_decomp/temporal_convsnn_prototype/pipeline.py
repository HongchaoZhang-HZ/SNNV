from __future__ import annotations

from .semantics import (
    propagate_conv2d_layer,
    propagate_if_layer,
    propagate_linear_layer,
)
from .specs import TemporalConvSNNSpec
from .state import TemporalBounds, TemporalPropagationState, initialize_propagation_state


def propagate_temporal_convsnn_bounds(
    spec: TemporalConvSNNSpec,
    input_bounds: TemporalBounds,
) -> TemporalPropagationState:
    """
    Run the current end-to-end temporal propagation pipeline for the supported prototype.

    The driver intentionally stays narrow: it trusts the extracted paper-specific
    layer grammar and dispatches each layer to its existing propagation rule.
    """

    state = initialize_propagation_state(spec, input_bounds)
    current_bounds = input_bounds

    for layer in spec.layers:
        if layer.kind == "conv2d":
            state = propagate_conv2d_layer(state, layer, bounds=current_bounds)
        elif layer.kind == "if":
            state = propagate_if_layer(state, layer, bounds=current_bounds)
        elif layer.kind == "linear":
            state = propagate_linear_layer(state, layer, bounds=current_bounds)
        else:
            raise ValueError(f"Unsupported layer kind in prototype pipeline: {layer.kind}")

        current_bounds = state.layer_bounds[-1].bounds

    return state
