from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class FiringTimePattern:
    """
    Compact spike-once pattern for the temporal ConvSNN prototype.

    Each entry stores the first timestep at which a neuron fires. The finite
    horizon itself is used as the no-spike sentinel.
    """

    firing_times: torch.Tensor
    time_horizon: int

    def __post_init__(self) -> None:
        if self.time_horizon <= 0:
            raise ValueError("time_horizon must be positive")
        if not isinstance(self.firing_times, torch.Tensor):
            raise TypeError("firing_times must be a torch.Tensor")
        if torch.is_floating_point(self.firing_times):
            if not torch.all(self.firing_times == self.firing_times.round()):
                raise ValueError("firing_times must contain integer timestep values")
            normalized = self.firing_times.to(dtype=torch.long)
        else:
            normalized = self.firing_times.to(dtype=torch.long)

        if torch.any(normalized < 0) or torch.any(normalized > self.time_horizon):
            raise ValueError("firing_times must be between 0 and time_horizon inclusive")

        object.__setattr__(self, "firing_times", normalized)

    @property
    def no_spike_sentinel(self) -> int:
        return self.time_horizon

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.firing_times.shape)

    def spike_mask_at_time(self, timestep: int) -> torch.Tensor:
        _validate_timestep(timestep, self.time_horizon)
        return self.firing_times == timestep

    def to_dense_spike_train(self, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """
        Convert firing times to a dense spike train with time on the last axis.
        """

        dense = torch.zeros(
            (*self.shape, self.time_horizon),
            dtype=dtype,
            device=self.firing_times.device,
        )
        finite_mask = self.firing_times < self.time_horizon
        if not bool(finite_mask.any()):
            return dense

        finite_indices = finite_mask.nonzero(as_tuple=True)
        finite_times = self.firing_times[finite_indices]
        dense[(*finite_indices, finite_times)] = 1.0
        return dense

    @classmethod
    def from_dense_spike_train(cls, spike_train: torch.Tensor) -> "FiringTimePattern":
        """
        Build a spike-once firing-time pattern from a dense train.

        The input must have time on the last axis. Every non-time position may
        contain at most one nonzero spike.
        """

        if not isinstance(spike_train, torch.Tensor):
            raise TypeError("spike_train must be a torch.Tensor")
        if spike_train.ndim < 1:
            raise ValueError("spike_train must have at least one time dimension")

        time_horizon = int(spike_train.shape[-1])
        if time_horizon <= 0:
            raise ValueError("spike_train must have a positive time dimension")

        spikes = spike_train != 0
        spike_counts = spikes.sum(dim=-1)
        if torch.any(spike_counts > 1):
            raise ValueError("spike-once patterns allow at most one spike per neuron")

        firing_times = torch.full(
            spike_counts.shape,
            fill_value=time_horizon,
            dtype=torch.long,
            device=spike_train.device,
        )
        has_spike = spike_counts == 1
        if bool(has_spike.any()):
            first_times = spikes.to(dtype=torch.long).argmax(dim=-1)
            firing_times = torch.where(has_spike, first_times, firing_times)

        return cls(firing_times=firing_times, time_horizon=time_horizon)


def _validate_timestep(timestep: int, time_horizon: int) -> None:
    if timestep < 0 or timestep >= time_horizon:
        raise ValueError(f"timestep must be in [0, {time_horizon}), got {timestep}")
