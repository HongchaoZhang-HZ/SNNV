from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass(frozen=True)
class PixelPerturbationBounds:
    """
    Prototype-specific pixel perturbation set before TTFS encoding.

    The tensors all have shape `(channels, height, width)` for one MNIST sample.
    `perturbed_flat_indices` stores the flattened pixel indices selected for
    perturbation, matching the original latency-verification pipeline.
    """

    nominal: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    perturbed_flat_indices: torch.Tensor


@dataclass(frozen=True)
class EncodedTemporalInputSet:
    """
    TTFS-encoded verifier input compiled from pixel perturbation bounds.

    `feasible_time_mask[row, step]` is true iff the perturbed pixel at
    `perturbed_flat_indices[row]` can legally spike at discrete time `step`.
    """

    pixel_bounds: PixelPerturbationBounds
    base_spike_times: torch.Tensor
    feasible_time_mask: torch.Tensor

    @property
    def perturbed_flat_indices(self) -> torch.Tensor:
        return self.pixel_bounds.perturbed_flat_indices


def build_pixel_perturbation_bounds(
    image: torch.Tensor,
    epsilon: float,
    k: int,
    perturbed_flat_indices: Optional[torch.Tensor] = None,
) -> PixelPerturbationBounds:
    """
    Build the first-step input perturbation set using the original pipeline contract.

    By default, this perturbs the `k` brightest non-background pixels. Tests and
    targeted experiments may override the selected flat indices explicitly.
    """

    if image.ndim != 3:
        raise ValueError("image must have shape (channels, height, width)")
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    if k < 0:
        raise ValueError("k must be non-negative")

    nominal = image.to(dtype=torch.float32).clone()
    flat_nominal = nominal.reshape(-1)

    if perturbed_flat_indices is None:
        selected = _select_perturbed_pixels(flat_nominal, k)
    else:
        selected = perturbed_flat_indices.to(device=nominal.device, dtype=torch.long)
        if selected.ndim != 1:
            raise ValueError("perturbed_flat_indices must be a 1D tensor")
        if selected.numel() != k:
            raise ValueError("perturbed_flat_indices length must match k")
        if selected.numel() > 0:
            if torch.any(selected < 0) or torch.any(selected >= flat_nominal.numel()):
                raise ValueError("perturbed_flat_indices out of range")
            if torch.unique(selected).numel() != selected.numel():
                raise ValueError("perturbed_flat_indices must be unique")

    lower = nominal.clone().reshape(-1)
    upper = nominal.clone().reshape(-1)
    if selected.numel() > 0:
        lower[selected] = torch.clamp(flat_nominal[selected] - epsilon, min=0.0, max=1.0)
        upper[selected] = torch.clamp(flat_nominal[selected] + epsilon, min=0.0, max=1.0)

    return PixelPerturbationBounds(
        nominal=nominal,
        lower=lower.reshape_as(nominal),
        upper=upper.reshape_as(nominal),
        perturbed_flat_indices=selected,
    )


def encode_bounds_to_feasible_times(
    pixel_bounds: PixelPerturbationBounds,
    encoding_config,
) -> EncodedTemporalInputSet:
    """
    Compile pixel perturbation bounds into per-pixel feasible TTFS spike times.
    """

    time_horizon, alpha, input_min, input_max = _resolve_encoding_parameters(encoding_config)
    nominal = _normalize_for_encoding(pixel_bounds.nominal, input_min=input_min, input_max=input_max)
    lower = _normalize_for_encoding(pixel_bounds.lower, input_min=input_min, input_max=input_max)
    upper = _normalize_for_encoding(pixel_bounds.upper, input_min=input_min, input_max=input_max)

    base_spike_times = _encode_to_spike_times(nominal, alpha, time_horizon)

    num_perturbed = int(pixel_bounds.perturbed_flat_indices.numel())
    feasible_time_mask = torch.zeros(
        (num_perturbed, time_horizon),
        dtype=torch.bool,
        device=pixel_bounds.nominal.device,
    )

    flat_lower = lower.reshape(-1)
    flat_upper = upper.reshape(-1)

    for row, flat_idx in enumerate(pixel_bounds.perturbed_flat_indices.tolist()):
        feasible_time_mask[row] = _feasible_times_for_interval(
            lower=float(flat_lower[flat_idx]),
            upper=float(flat_upper[flat_idx]),
            alpha=alpha,
            time_horizon=time_horizon,
            device=pixel_bounds.nominal.device,
        )

    return EncodedTemporalInputSet(
        pixel_bounds=pixel_bounds,
        base_spike_times=base_spike_times,
        feasible_time_mask=feasible_time_mask,
    )


def _select_perturbed_pixels(flat_image: torch.Tensor, k: int) -> torch.Tensor:
    non_background = torch.nonzero(flat_image > 0, as_tuple=False).flatten()
    if non_background.numel() == 0 or k == 0:
        return torch.zeros(0, dtype=torch.long, device=flat_image.device)
    if non_background.numel() <= k:
        return non_background.to(dtype=torch.long)

    order = torch.argsort(flat_image[non_background])
    return non_background[order[-k:]].to(dtype=torch.long)


def _resolve_encoding_parameters(encoding_config) -> tuple[int, float, float, float]:
    time_horizon = int(encoding_config.time_horizon)
    if time_horizon <= 0:
        raise ValueError("time_horizon must be positive")

    input_min = float(getattr(encoding_config, "input_min", 0.0))
    input_max = float(getattr(encoding_config, "input_max", 1.0))
    if input_max <= input_min:
        raise ValueError("input_max must be greater than input_min")

    alpha_value = getattr(encoding_config, "alpha", None)
    alpha = float(time_horizon - 1) if alpha_value is None else float(alpha_value)
    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    if alpha > time_horizon - 1:
        raise ValueError("alpha must fit within the discrete time horizon")

    return time_horizon, alpha, input_min, input_max


def _normalize_for_encoding(
    image: torch.Tensor,
    *,
    input_min: float,
    input_max: float,
) -> torch.Tensor:
    return torch.clamp(
        (image.to(dtype=torch.float32) - input_min) / (input_max - input_min),
        min=0.0,
        max=1.0,
    )


def _encode_to_spike_times(
    image: torch.Tensor,
    alpha: float,
    time_horizon: int,
) -> torch.Tensor:
    continuous_times = alpha * (1.0 - image.to(dtype=torch.float32))
    discrete_times = torch.round(continuous_times).to(dtype=torch.long)
    return torch.clamp(discrete_times, min=0, max=time_horizon - 1)


def _feasible_times_for_interval(
    lower: float,
    upper: float,
    alpha: float,
    time_horizon: int,
    device: torch.device,
) -> torch.Tensor:
    y_min = alpha * (1.0 - upper)
    y_max = alpha * (1.0 - lower)

    mask = torch.zeros(time_horizon, dtype=torch.bool, device=device)
    for step in range(time_horizon):
        left = step - 0.5
        right = step + 0.5
        overlap_left = max(y_min, left)
        overlap_right = min(y_max, right)

        if step % 2 == 0:
            mask[step] = overlap_left <= overlap_right
        else:
            mask[step] = overlap_left < overlap_right

    return mask
