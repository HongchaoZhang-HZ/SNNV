from __future__ import annotations

import torch

from .firing_time_pattern import FiringTimePattern, _validate_timestep


def effective_linear_weights_at_time(
    weights: torch.Tensor,
    pattern: FiringTimePattern,
    timestep: int,
) -> torch.Tensor:
    """
    Mask a linear weight matrix by presynaptic neurons firing at one timestep.
    """

    _validate_timestep(timestep, pattern.time_horizon)
    if weights.ndim != 2:
        raise ValueError("linear weights must have shape (out_features, in_features)")

    mask = pattern.spike_mask_at_time(timestep).reshape(-1)
    if weights.shape[1] != mask.numel():
        raise ValueError(
            f"linear input feature mismatch: weights expect {weights.shape[1]}, "
            f"pattern has {mask.numel()} flattened firing times"
        )

    return weights * mask.to(device=weights.device, dtype=weights.dtype).unsqueeze(0)


def effective_conv2d_weights_at_time(
    weights: torch.Tensor,
    pattern: FiringTimePattern,
    timestep: int,
) -> torch.Tensor:
    """
    Mask Conv2d input channels active under a channel-spatial firing-time pattern.
    """

    _validate_timestep(timestep, pattern.time_horizon)
    if weights.ndim != 4:
        raise ValueError(
            "conv2d weights must have shape (out_channels, in_channels, kernel_h, kernel_w)"
        )
    if len(pattern.shape) != 3:
        raise ValueError(
            "conv2d firing-time patterns must have shape (in_channels, height, width)"
        )

    channel_count = pattern.shape[0]
    if weights.shape[1] != channel_count:
        raise ValueError(
            f"conv2d input channel mismatch: weights expect {weights.shape[1]}, "
            f"pattern has {channel_count}"
        )

    channel_mask = pattern.spike_mask_at_time(timestep).reshape(channel_count, -1).any(dim=1)
    return weights * channel_mask.to(device=weights.device, dtype=weights.dtype).view(1, -1, 1, 1)
