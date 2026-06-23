from __future__ import annotations

import torch
import torch.nn.functional as F

from .specs import Conv2DSpec, IFLayerSpec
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


def propagate_if_bounds(
    layer: IFLayerSpec,
    bounds: TemporalBounds,
) -> TemporalBounds:
    """
    Propagate interval bounds through one single-spike IF layer.

    The layer integrates current over time until threshold is reached once.
    After the first spike, future outputs are clamped to zero.
    """

    _validate_if_input(layer, bounds)

    threshold = torch.tensor(layer.threshold, dtype=bounds.lower.dtype, device=bounds.lower.device)
    mem_lower = torch.zeros_like(bounds.lower[..., 0])
    mem_upper = torch.zeros_like(bounds.upper[..., 0])
    fired_possible = torch.zeros_like(bounds.lower[..., 0], dtype=torch.bool)
    fired_definite = torch.zeros_like(bounds.lower[..., 0], dtype=torch.bool)

    spike_lower = []
    spike_upper = []

    for step in range(bounds.shape[-1]):
        lower_t = bounds.lower[..., step]
        upper_t = bounds.upper[..., step]

        active_possible = ~fired_definite
        updated_lower = mem_lower + lower_t
        updated_upper = mem_upper + upper_t

        spike_possible = active_possible & (updated_upper >= threshold)
        spike_definite_now = active_possible & (updated_lower >= threshold)
        spike_definite_output = (~fired_possible) & spike_definite_now

        spike_lower.append(spike_definite_output.to(dtype=bounds.lower.dtype))
        spike_upper.append(spike_possible.to(dtype=bounds.upper.dtype))

        no_spike_possible = active_possible & (updated_lower < threshold)
        threshold_cap = torch.full_like(updated_upper, layer.threshold)
        mem_lower = torch.where(no_spike_possible, updated_lower, torch.zeros_like(mem_lower))
        mem_upper = torch.where(
            no_spike_possible,
            torch.minimum(updated_upper, threshold_cap),
            torch.zeros_like(mem_upper),
        )

        fired_possible = fired_possible | spike_possible
        fired_definite = fired_definite | spike_definite_now

    return TemporalBounds(
        lower=torch.stack(spike_lower, dim=-1),
        upper=torch.stack(spike_upper, dim=-1),
    )


def propagate_if_layer(
    state: TemporalPropagationState,
    layer: IFLayerSpec,
    bounds: TemporalBounds | None = None,
) -> TemporalPropagationState:
    """
    Propagate one IF layer and append its spike-output bounds to the state trace.
    """

    source_bounds = state.input_bounds if bounds is None else bounds
    output_bounds = propagate_if_bounds(layer, source_bounds)
    return state.append(layer_name=layer.name, layer_kind=layer.kind, bounds=output_bounds)


def _validate_conv2d_input(layer: Conv2DSpec, bounds: TemporalBounds) -> None:
    if len(bounds.shape) != 5:
        raise ValueError("Conv2d propagation expects bounds with shape (batch, channels, height, width, time)")

    expected = layer.input_shape
    actual = bounds.shape[1:4]
    if actual != expected:
        raise ValueError(f"Conv2d input shape mismatch: expected (*, {expected}, time), got {bounds.shape}")


def _validate_if_input(layer: IFLayerSpec, bounds: TemporalBounds) -> None:
    if len(bounds.shape) != 5:
        raise ValueError("IF propagation expects bounds with shape (batch, channels, height, width, time)")

    expected = layer.input_shape
    actual = bounds.shape[1:4]
    if actual != expected:
        raise ValueError(f"IF input shape mismatch: expected (*, {expected}, time), got {bounds.shape}")
