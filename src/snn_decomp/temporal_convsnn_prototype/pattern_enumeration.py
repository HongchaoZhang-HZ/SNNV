from __future__ import annotations

from itertools import product

import numpy as np
import torch

from .firing_time_pattern import FiringTimePattern


def enumerate_spike_once_patterns(
    *,
    layer_shape: tuple[int, ...],
    time_horizon: int,
) -> tuple[FiringTimePattern, ...]:
    if len(layer_shape) == 0:
        raise ValueError("layer_shape must contain at least one dimension")
    if time_horizon <= 0:
        raise ValueError("time_horizon must be positive")

    num_neurons = 1
    for dim in layer_shape:
        if dim <= 0:
            raise ValueError("layer_shape dimensions must be positive")
        num_neurons *= dim

    assignments = product(range(time_horizon + 1), repeat=num_neurons)
    patterns = []
    for assignment in assignments:
        firing_times = torch.tensor(assignment, dtype=torch.long).reshape(layer_shape)
        patterns.append(
            FiringTimePattern(
                firing_times=firing_times,
                time_horizon=time_horizon,
            )
        )

    return tuple(patterns)


def feasible_spike_times_from_star_currents(
    *,
    current_stars: tuple[object, ...],
    layer_shape: tuple[int, ...],
    time_horizon: int,
    threshold: float,
) -> tuple[tuple[int, ...], ...]:
    _validate_layer_shape(layer_shape, time_horizon)
    if len(current_stars) != time_horizon:
        raise ValueError("current_stars length must match time_horizon")

    num_neurons = int(np.prod(layer_shape))
    lower_cumulative = np.zeros(num_neurons, dtype=np.float64)
    upper_cumulative = np.zeros(num_neurons, dtype=np.float64)
    has_definite_earlier_spike = np.zeros(num_neurons, dtype=bool)
    feasible: list[list[int]] = [[] for _ in range(num_neurons)]

    for timestep, current_star in enumerate(current_stars):
        if current_star.V.shape[0] != num_neurons:
            raise ValueError(
                f"current star shape mismatch at timestep {timestep}: "
                f"expected first dimension {num_neurons}, got {current_star.V.shape[0]}"
            )
        lower_t, upper_t = current_star.get_ranges(parallel=False)
        lower_cumulative = lower_cumulative + lower_t
        upper_cumulative = upper_cumulative + upper_t

        for neuron_idx in range(num_neurons):
            if has_definite_earlier_spike[neuron_idx]:
                continue
            if upper_cumulative[neuron_idx] >= threshold:
                feasible[neuron_idx].append(timestep)

        has_definite_earlier_spike = has_definite_earlier_spike | (lower_cumulative >= threshold)

    for neuron_idx in range(num_neurons):
        if not has_definite_earlier_spike[neuron_idx]:
            feasible[neuron_idx].append(time_horizon)
        if len(feasible[neuron_idx]) == 0:
            raise ValueError(f"Neuron {neuron_idx} has no feasible spike-time assignment")

    return tuple(tuple(options) for options in feasible)


def enumerate_feasible_spike_once_patterns(
    *,
    current_stars: tuple[object, ...],
    layer_shape: tuple[int, ...],
    time_horizon: int,
    threshold: float,
) -> tuple[FiringTimePattern, ...]:
    feasible_times = feasible_spike_times_from_star_currents(
        current_stars=current_stars,
        layer_shape=layer_shape,
        time_horizon=time_horizon,
        threshold=threshold,
    )

    patterns = []
    for assignment in product(*feasible_times):
        firing_times = torch.tensor(assignment, dtype=torch.long).reshape(layer_shape)
        patterns.append(
            FiringTimePattern(
                firing_times=firing_times,
                time_horizon=time_horizon,
            )
        )

    return tuple(patterns)


def _validate_layer_shape(layer_shape: tuple[int, ...], time_horizon: int) -> None:
    if len(layer_shape) == 0:
        raise ValueError("layer_shape must contain at least one dimension")
    if time_horizon <= 0:
        raise ValueError("time_horizon must be positive")
    for dim in layer_shape:
        if dim <= 0:
            raise ValueError("layer_shape dimensions must be positive")
