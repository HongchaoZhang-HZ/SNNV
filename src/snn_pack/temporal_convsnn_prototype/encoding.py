from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass(frozen=True)
class TTFSInputEncodingConfig:
    """
    Executable time-to-first-spike input encoding configuration.

    This module provides a local, testable encoding surface for the prototype.
    The exact paper-aligned timing equations are still being tightened in the
    notes, so this implementation should be treated as the current executable
    contract rather than the final mathematical claim.
    """

    time_horizon: int
    alpha: Optional[float] = None
    input_min: float = 0.0
    input_max: float = 1.0


def encode_to_spike_times(
    images: torch.Tensor,
    config: TTFSInputEncodingConfig,
) -> torch.Tensor:
    """
    Map normalized intensities to first-spike times.

    This follows the paper's stated linear timing form:

        t_i = alpha * (-p_i + 1)

    where brighter pixels spike earlier and `p_i` is assumed to be normalized
    into `[0, 1]`.
    """

    if config.time_horizon <= 0:
        raise ValueError("time_horizon must be positive")
    if config.input_max <= config.input_min:
        raise ValueError("input_max must be greater than input_min")

    images = images.to(dtype=torch.float32)
    alpha = float(config.time_horizon - 1) if config.alpha is None else float(config.alpha)
    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    if alpha > config.time_horizon - 1:
        raise ValueError("alpha must fit within the discrete time horizon")

    normalized = torch.clamp(
        (images - config.input_min) / (config.input_max - config.input_min),
        min=0.0,
        max=1.0,
    )

    continuous_times = alpha * (1.0 - normalized)
    discrete_times = torch.round(continuous_times).to(dtype=torch.long)
    return torch.clamp(discrete_times, min=0, max=config.time_horizon - 1)


def encode_to_spike_trains(
    images: torch.Tensor,
    config: TTFSInputEncodingConfig,
) -> torch.Tensor:
    """
    Convert spike times into one-spike binary spike trains.

    Returns shape:
        (batch, channels, height, width, time)
    """

    spike_times = encode_to_spike_times(images, config)
    spike_trains = torch.zeros(
        (*spike_times.shape, config.time_horizon),
        dtype=images.dtype if images.is_floating_point() else torch.float32,
        device=images.device,
    )

    for step in range(config.time_horizon):
        spike_trains[..., step] = (spike_times == step).to(dtype=spike_trains.dtype)

    return spike_trains
