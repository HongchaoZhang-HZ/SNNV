from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class IFState:
    membrane: torch.Tensor
    fired: torch.Tensor


class _SurrogateSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, membrane_minus_threshold: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.save_for_backward(membrane_minus_threshold)
        ctx.scale = float(scale)
        return (membrane_minus_threshold >= 0).to(dtype=membrane_minus_threshold.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        (membrane_minus_threshold,) = ctx.saved_tensors
        scale = ctx.scale
        grad = scale / (1.0 + torch.abs(membrane_minus_threshold) * scale) ** 2
        return grad_output * grad, None


class SingleSpikeIFNode(nn.Module):
    """
    Non-leaky integrate-and-fire neuron with at-most-one spike per horizon.

    This is a narrow model-side primitive for the temporal ConvSNN prototype.
    It is intentionally explicit rather than reusing the repo's leaky neuron
    machinery.
    """

    def __init__(self, threshold: float = 1.0, surrogate_scale: float = 10.0):
        super().__init__()
        self.threshold = threshold
        self.surrogate_scale = surrogate_scale

    def init_state(
        self,
        batch_size: int,
        spatial_shape: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
    ) -> IFState:
        membrane = torch.zeros(
            (batch_size, *spatial_shape),
            device=device,
            dtype=dtype,
        )
        fired = torch.zeros(
            (batch_size, *spatial_shape),
            device=device,
            dtype=torch.bool,
        )
        return IFState(membrane=membrane, fired=fired)

    def forward(self, current: torch.Tensor, state: IFState) -> tuple[torch.Tensor, IFState]:
        # Only neurons that have not fired yet keep integrating input current.
        active_mask = ~state.fired
        updated_membrane = torch.where(active_mask, state.membrane + current, state.membrane)
        # A neuron spikes the first time its membrane reaches threshold.
        spike_mask = active_mask & (updated_membrane >= self.threshold)
        spike_drive = _SurrogateSpike.apply(
            updated_membrane - self.threshold,
            self.surrogate_scale,
        )
        spike = torch.where(active_mask, spike_drive, torch.zeros_like(spike_drive))
        # After firing once, the neuron is clamped so it cannot spike again.
        next_membrane = torch.where(spike_mask, torch.zeros_like(updated_membrane), updated_membrane)
        next_fired = state.fired | spike_mask
        return spike, IFState(membrane=next_membrane, fired=next_fired)
