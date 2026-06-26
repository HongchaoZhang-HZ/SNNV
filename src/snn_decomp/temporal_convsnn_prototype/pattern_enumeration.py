from __future__ import annotations

from itertools import product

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
