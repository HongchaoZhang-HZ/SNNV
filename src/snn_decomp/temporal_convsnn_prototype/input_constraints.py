from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Optional

import torch

from .state import TemporalBounds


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


class CaseSplitBudgetExceededError(ValueError):
    """Raised when exact input branching would exceed the requested budget."""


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


def compile_encoded_input_to_temporal_bounds(
    encoded_input: EncodedTemporalInputSet,
    encoding_config=None,
) -> TemporalBounds:
    """
    Compile TTFS feasible times into verifier-side temporal interval bounds.

    Unperturbed pixels remain exact one-hot spike trains at their nominal spike
    times. Perturbed pixels preserve only the option-1 tightening:
    infeasible times are fixed to zero, and singleton feasible sets are compiled
    back into exact one-hot spikes.
    """

    time_horizon = _resolve_time_horizon(encoded_input, encoding_config)
    spatial_shape = encoded_input.pixel_bounds.nominal.shape
    output_shape = (1, *spatial_shape, time_horizon)
    device = encoded_input.base_spike_times.device
    dtype = encoded_input.pixel_bounds.nominal.dtype

    lower = torch.zeros(output_shape, dtype=dtype, device=device)
    upper = torch.zeros(output_shape, dtype=dtype, device=device)

    base_one_hot = torch.nn.functional.one_hot(
        encoded_input.base_spike_times.to(dtype=torch.long),
        num_classes=time_horizon,
    ).to(dtype=dtype)
    lower[0] = base_one_hot
    upper[0] = base_one_hot

    flat_lower = lower.reshape(-1, time_horizon)
    flat_upper = upper.reshape(-1, time_horizon)

    for row, flat_idx in enumerate(encoded_input.perturbed_flat_indices.tolist()):
        feasible_mask = encoded_input.feasible_time_mask[row]
        flat_lower[flat_idx].zero_()
        flat_upper[flat_idx].zero_()

        feasible_count = int(feasible_mask.sum().item())
        if feasible_count == 1:
            chosen_step = int(torch.nonzero(feasible_mask, as_tuple=False).item())
            flat_lower[flat_idx, chosen_step] = 1.0
            flat_upper[flat_idx, chosen_step] = 1.0
            continue

        flat_upper[flat_idx, feasible_mask] = 1.0

    return TemporalBounds(lower=lower, upper=upper)


def count_encoded_input_cases(encoded_input: EncodedTemporalInputSet) -> int:
    """
    Count the exact TTFS input branches induced by ambiguous feasible times.

    Singleton feasible sets do not branch. Each non-singleton feasible set adds
    one factor equal to its number of feasible spike times.
    """

    branch_count = 1
    for feasible_mask in encoded_input.feasible_time_mask:
        feasible_count = int(feasible_mask.sum().item())
        if feasible_count <= 0:
            raise ValueError("Each perturbed pixel must have at least one feasible spike time")
        if feasible_count > 1:
            branch_count *= feasible_count
    return branch_count


def enumerate_encoded_input_case_bounds(
    encoded_input: EncodedTemporalInputSet,
    encoding_config=None,
    *,
    max_cases: int | None = None,
) -> tuple[TemporalBounds, ...]:
    """
    Enumerate exact one-hot TTFS input cases for ambiguous feasible spike times.

    This is the budgeted input-level case-splitting primitive. Unperturbed
    pixels and singleton feasible pixels stay exact without branching. Only
    genuinely ambiguous feasible-time sets contribute to the cartesian product.
    """

    total_cases = count_encoded_input_cases(encoded_input)
    if max_cases is not None and total_cases > max_cases:
        raise CaseSplitBudgetExceededError(
            f"Exact case count {total_cases} exceeds max_cases={max_cases}"
        )

    time_horizon = _resolve_time_horizon(encoded_input, encoding_config)
    spatial_shape = encoded_input.pixel_bounds.nominal.shape
    output_shape = (1, *spatial_shape, time_horizon)
    device = encoded_input.base_spike_times.device
    dtype = encoded_input.pixel_bounds.nominal.dtype

    template = torch.zeros(output_shape, dtype=dtype, device=device)
    base_one_hot = torch.nn.functional.one_hot(
        encoded_input.base_spike_times.to(dtype=torch.long),
        num_classes=time_horizon,
    ).to(dtype=dtype)
    template[0] = base_one_hot

    flat_template = template.reshape(-1, time_horizon)
    ambiguous_options: list[tuple[int, tuple[int, ...]]] = []

    for row, flat_idx in enumerate(encoded_input.perturbed_flat_indices.tolist()):
        feasible_mask = encoded_input.feasible_time_mask[row]
        feasible_steps = tuple(torch.nonzero(feasible_mask, as_tuple=False).flatten().tolist())
        if len(feasible_steps) == 0:
            raise ValueError("Each perturbed pixel must have at least one feasible spike time")

        flat_template[flat_idx].zero_()
        if len(feasible_steps) == 1:
            flat_template[flat_idx, feasible_steps[0]] = 1.0
        else:
            ambiguous_options.append((flat_idx, feasible_steps))

    if not ambiguous_options:
        exact = template.clone()
        return (TemporalBounds(lower=exact, upper=exact.clone()),)

    cases = []
    for selected_steps in itertools.product(*(steps for _, steps in ambiguous_options)):
        exact_case = template.clone()
        flat_case = exact_case.reshape(-1, time_horizon)
        for (flat_idx, _), chosen_step in zip(ambiguous_options, selected_steps):
            flat_case[flat_idx].zero_()
            flat_case[flat_idx, chosen_step] = 1.0
        cases.append(TemporalBounds(lower=exact_case, upper=exact_case.clone()))

    return tuple(cases)


def _select_perturbed_pixels(flat_image: torch.Tensor, k: int) -> torch.Tensor:
    non_background = torch.nonzero(flat_image > 0, as_tuple=False).flatten()
    if non_background.numel() == 0 or k == 0:
        return torch.zeros(0, dtype=torch.long, device=flat_image.device)
    if non_background.numel() <= k:
        return non_background.to(dtype=torch.long)

    order = torch.argsort(flat_image[non_background])
    return non_background[order[-k:]].to(dtype=torch.long)


def _resolve_time_horizon(
    encoded_input: EncodedTemporalInputSet,
    encoding_config,
) -> int:
    if encoding_config is not None:
        time_horizon = int(encoding_config.time_horizon)
    elif encoded_input.feasible_time_mask.numel() > 0:
        time_horizon = int(encoded_input.feasible_time_mask.shape[1])
    else:
        time_horizon = int(encoded_input.base_spike_times.max().item()) + 1

    if time_horizon <= 0:
        raise ValueError("time_horizon must be positive")
    return time_horizon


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
