from __future__ import annotations

from dataclasses import dataclass

import torch

from .state import TemporalBounds


@dataclass(frozen=True)
class FirstSpikeTimeBounds:
    """
    Per-class first-spike-time intervals for the prototype output layer.

    `lower` is the earliest time a class could spike under the current bounds.
    `upper` is the earliest time the class is guaranteed to have spiked, or the
    time horizon sentinel if that is not guaranteed within the horizon.
    """

    lower: torch.Tensor
    upper: torch.Tensor

    def __post_init__(self) -> None:
        if self.lower.shape != self.upper.shape:
            raise ValueError("lower and upper first-spike times must have the same shape")
        if self.lower.dtype != self.upper.dtype:
            raise ValueError("lower and upper first-spike times must have the same dtype")
        if self.lower.device != self.upper.device:
            raise ValueError("lower and upper first-spike times must be on the same device")
        if torch.any(self.lower > self.upper):
            raise ValueError("lower first-spike time must be less than or equal to upper")


def compute_output_first_spike_time_bounds(
    bounds: TemporalBounds,
    *,
    threshold: float = 1.0,
) -> FirstSpikeTimeBounds:
    """
    Recover paper-aligned first-spike-time bounds from final output currents.

    The current prototype ends with a temporal affine readout of per-class
    currents. To recover the paper's decision rule, we treat each class neuron
    as a threshold integrator over time and bound when its first spike can
    happen.
    """

    _validate_output_bounds(bounds)

    cumulative_lower = torch.cumsum(bounds.lower, dim=-1)
    cumulative_upper = torch.cumsum(bounds.upper, dim=-1)
    time_horizon = bounds.shape[-1]

    earliest_possible = _first_true_index(cumulative_upper >= threshold, default=time_horizon)
    earliest_guaranteed = _first_true_index(cumulative_lower >= threshold, default=time_horizon)

    return FirstSpikeTimeBounds(
        lower=earliest_possible,
        upper=earliest_guaranteed,
    )


def certify_earliest_spike_target(
    bounds: TemporalBounds,
    *,
    target_class: int,
    threshold: float = 1.0,
) -> torch.Tensor:
    """
    Return a batch-wise certificate for the paper's earliest-spike property.

    The target class is certified only when its latest guaranteed first spike
    time is strictly earlier than every other class's earliest possible first
    spike time.
    """

    spike_time_bounds = compute_output_first_spike_time_bounds(bounds, threshold=threshold)
    num_classes = spike_time_bounds.lower.shape[1]
    if target_class < 0 or target_class >= num_classes:
        raise ValueError(f"target_class must be in [0, {num_classes}), got {target_class}")

    target_latest = spike_time_bounds.upper[:, target_class]
    competitor_earliest = torch.cat(
        [
            spike_time_bounds.lower[:, :target_class],
            spike_time_bounds.lower[:, target_class + 1 :],
        ],
        dim=1,
    )
    if competitor_earliest.shape[1] == 0:
        return torch.ones_like(target_latest, dtype=torch.bool)

    return torch.all(target_latest.unsqueeze(1) < competitor_earliest, dim=1)


def _validate_output_bounds(bounds: TemporalBounds) -> None:
    if len(bounds.shape) != 3:
        raise ValueError(
            "Output first-spike decoding expects bounds with shape (batch, classes, time)"
        )


def _first_true_index(mask: torch.Tensor, *, default: int) -> torch.Tensor:
    indices = torch.arange(mask.shape[-1], device=mask.device, dtype=torch.long)
    masked = torch.where(mask, indices.view(*([1] * (mask.ndim - 1)), -1), default)
    return masked.min(dim=-1).values
