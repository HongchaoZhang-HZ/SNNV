from __future__ import annotations

import torch
import torch.nn.functional as F

from .specs import Conv2DSpec
from .state import TemporalBounds, TemporalPropagationState


def propagate_conv2d_bounds(
    layer: Conv2DSpec,
    bounds: TemporalBounds,
) -> TemporalBounds:
    """
    Propagate interval bounds through one affine convolution layer.

    Input bounds must be time-indexed with shape:
        (batch, channels, height, width, time)

    The propagation is independent across timesteps because the convolution
    itself is spatial-affine and does not couple different times.
    """

    _validate_conv2d_input(layer, bounds)

    weight_pos = torch.clamp(layer.weight, min=0.0)
    weight_neg = torch.clamp(layer.weight, max=0.0)
    bias = layer.bias

    batch, _, _, _, time_horizon = bounds.shape
    lower_out = []
    upper_out = []

    for step in range(time_horizon):
        lower_t = bounds.lower[..., step]
        upper_t = bounds.upper[..., step]

        lower_step = (
            F.conv2d(lower_t, weight_pos, bias=None, stride=layer.stride, padding=layer.padding, dilation=layer.dilation, groups=layer.groups)
            + F.conv2d(upper_t, weight_neg, bias=None, stride=layer.stride, padding=layer.padding, dilation=layer.dilation, groups=layer.groups)
        )
        upper_step = (
            F.conv2d(upper_t, weight_pos, bias=None, stride=layer.stride, padding=layer.padding, dilation=layer.dilation, groups=layer.groups)
            + F.conv2d(lower_t, weight_neg, bias=None, stride=layer.stride, padding=layer.padding, dilation=layer.dilation, groups=layer.groups)
        )

        if bias is not None:
            bias_view = bias.view(1, -1, 1, 1)
            lower_step = lower_step + bias_view
            upper_step = upper_step + bias_view

        lower_out.append(lower_step)
        upper_out.append(upper_step)

    return TemporalBounds(
        lower=torch.stack(lower_out, dim=-1),
        upper=torch.stack(upper_out, dim=-1),
    )


def propagate_conv2d_layer(
    state: TemporalPropagationState,
    layer: Conv2DSpec,
    bounds: TemporalBounds | None = None,
) -> TemporalPropagationState:
    """
    Propagate one convolution layer and append its bounds to the state trace.

    If `bounds` is omitted, propagation starts from the state's input bounds.
    """

    source_bounds = state.input_bounds if bounds is None else bounds
    output_bounds = propagate_conv2d_bounds(layer, source_bounds)
    return state.append(layer_name=layer.name, layer_kind=layer.kind, bounds=output_bounds)


def _validate_conv2d_input(layer: Conv2DSpec, bounds: TemporalBounds) -> None:
    if len(bounds.shape) != 5:
        raise ValueError("Conv2d propagation expects bounds with shape (batch, channels, height, width, time)")

    expected = layer.input_shape
    actual = bounds.shape[1:4]
    if actual != expected:
        raise ValueError(f"Conv2d input shape mismatch: expected (*, {expected}, time), got {bounds.shape}")
