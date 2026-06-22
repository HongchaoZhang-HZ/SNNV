from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class IFState:
    membrane: torch.Tensor
    fired: torch.Tensor


class SingleSpikeIFNode(nn.Module):
    """
    Non-leaky integrate-and-fire neuron with at-most-one spike per horizon.

    This is a narrow model-side primitive for the temporal ConvSNN prototype.
    It is intentionally explicit rather than reusing the repo's leaky neuron
    machinery.
    """

    def __init__(self, threshold: float = 1.0):
        super().__init__()
        self.threshold = threshold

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
        spike = spike_mask.to(dtype=current.dtype)
        # After firing once, the neuron is clamped so it cannot spike again.
        next_membrane = torch.where(spike_mask, torch.zeros_like(updated_membrane), updated_membrane)
        next_fired = state.fired | spike_mask
        return spike, IFState(membrane=next_membrane, fired=next_fired)
