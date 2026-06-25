from __future__ import annotations

from dataclasses import dataclass

import torch

from .firing_time_pattern import FiringTimePattern


@dataclass(frozen=True)
class FixedIFTrace:
    """
    Concrete IF state trace under a fixed spike-once firing-time pattern.
    """

    pre_reset_membrane: torch.Tensor
    post_reset_membrane: torch.Tensor
    spikes: torch.Tensor
    pattern: FiringTimePattern


@dataclass(frozen=True)
class FixedIFPatternConsistency:
    """
    Per-neuron threshold-consistency result for a fixed IF firing pattern.
    """

    consistent: torch.Tensor
    quiet_before_fire: torch.Tensor
    threshold_met_at_fire: torch.Tensor
    quiet_when_no_spike: torch.Tensor

    @property
    def all_consistent(self) -> torch.Tensor:
        return torch.all(self.consistent)


def propagate_fixed_if_trace(
    currents: torch.Tensor,
    pattern: FiringTimePattern,
    *,
    threshold: float = 1.0,
) -> FixedIFTrace:
    """
    Propagate non-leaky hard-reset IF state under a fixed firing-time pattern.

    The threshold is part of the signature for symmetry with consistency checks;
    fixed propagation itself uses the supplied pattern to decide when reset and
    post-spike clamping occur.
    """

    del threshold
    _validate_current_shape(currents, pattern)

    pre_reset = torch.zeros_like(currents)
    post_reset = torch.zeros_like(currents)
    spikes = pattern.to_dense_spike_train(dtype=currents.dtype).to(
        device=currents.device
    )

    membrane = torch.zeros_like(currents[..., 0])
    fired = torch.zeros(pattern.shape, dtype=torch.bool, device=currents.device)

    for timestep in range(pattern.time_horizon):
        active = ~fired
        membrane_pre = torch.where(
            active,
            membrane + currents[..., timestep],
            torch.zeros_like(membrane),
        )
        spike_now = pattern.spike_mask_at_time(timestep).to(device=currents.device)
        membrane_post = torch.where(
            spike_now,
            torch.zeros_like(membrane_pre),
            membrane_pre,
        )

        pre_reset[..., timestep] = membrane_pre
        post_reset[..., timestep] = membrane_post

        fired = fired | spike_now
        membrane = membrane_post

    return FixedIFTrace(
        pre_reset_membrane=pre_reset,
        post_reset_membrane=post_reset,
        spikes=spikes,
        pattern=pattern,
    )


def check_fixed_if_pattern_consistency(
    currents: torch.Tensor,
    pattern: FiringTimePattern,
    *,
    threshold: float = 1.0,
) -> FixedIFPatternConsistency:
    """
    Check whether concrete currents realize the proposed fixed firing pattern.
    """

    trace = propagate_fixed_if_trace(currents, pattern, threshold=threshold)
    time_horizon = pattern.time_horizon
    threshold_value = torch.as_tensor(
        threshold,
        dtype=currents.dtype,
        device=currents.device,
    )

    time_axis = torch.arange(time_horizon, device=currents.device)
    view_shape = (1,) * len(pattern.shape) + (time_horizon,)
    time_grid = time_axis.view(view_shape)
    firing_times = pattern.firing_times.to(device=currents.device)
    finite_fire = firing_times < time_horizon

    before_fire = time_grid < firing_times.unsqueeze(-1)
    quiet_before_fire = torch.all(
        torch.where(
            before_fire,
            trace.pre_reset_membrane < threshold_value,
            torch.ones_like(trace.pre_reset_membrane, dtype=torch.bool),
        ),
        dim=-1,
    )

    flat_pre = trace.pre_reset_membrane.reshape(-1, time_horizon)
    flat_times = firing_times.reshape(-1).clamp(max=time_horizon - 1)
    fire_values = flat_pre.gather(1, flat_times.unsqueeze(1)).reshape(pattern.shape)
    threshold_met_at_fire = torch.where(
        finite_fire,
        fire_values >= threshold_value,
        torch.ones_like(finite_fire, dtype=torch.bool),
    )

    quiet_when_no_spike = torch.all(trace.pre_reset_membrane < threshold_value, dim=-1)
    consistent = torch.where(
        finite_fire,
        quiet_before_fire & threshold_met_at_fire,
        quiet_when_no_spike,
    )

    return FixedIFPatternConsistency(
        consistent=consistent,
        quiet_before_fire=quiet_before_fire,
        threshold_met_at_fire=threshold_met_at_fire,
        quiet_when_no_spike=quiet_when_no_spike,
    )


def infer_firing_time_pattern_from_if_currents(
    currents: torch.Tensor,
    *,
    threshold: float = 1.0,
) -> FiringTimePattern:
    """
    Simulate spike-once non-leaky IF neurons and return first firing times.
    """

    if currents.ndim < 1:
        raise ValueError("currents must include a time dimension")
    time_horizon = int(currents.shape[-1])
    if time_horizon <= 0:
        raise ValueError("currents must have a positive time dimension")

    neuron_shape = tuple(currents.shape[:-1])
    threshold_value = torch.as_tensor(
        threshold,
        dtype=currents.dtype,
        device=currents.device,
    )
    membrane = torch.zeros(neuron_shape, dtype=currents.dtype, device=currents.device)
    fired = torch.zeros(neuron_shape, dtype=torch.bool, device=currents.device)
    firing_times = torch.full(
        neuron_shape,
        fill_value=time_horizon,
        dtype=torch.long,
        device=currents.device,
    )

    for timestep in range(time_horizon):
        active = ~fired
        membrane_pre = torch.where(active, membrane + currents[..., timestep], membrane)
        spike_now = active & (membrane_pre >= threshold_value)
        firing_times = torch.where(
            spike_now,
            torch.full_like(firing_times, timestep),
            firing_times,
        )
        membrane = torch.where(spike_now, torch.zeros_like(membrane_pre), membrane_pre)
        fired = fired | spike_now

    return FiringTimePattern(firing_times=firing_times, time_horizon=time_horizon)


def _validate_current_shape(currents: torch.Tensor, pattern: FiringTimePattern) -> None:
    if not isinstance(currents, torch.Tensor):
        raise TypeError("currents must be a torch.Tensor")
    expected = (*pattern.shape, pattern.time_horizon)
    if tuple(currents.shape) != expected:
        raise ValueError(
            f"currents shape mismatch: expected {expected}, got {tuple(currents.shape)}"
        )
