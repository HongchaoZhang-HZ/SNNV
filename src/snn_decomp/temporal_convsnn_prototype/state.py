from __future__ import annotations

from dataclasses import dataclass

import torch

from .specs import TemporalConvSNNSpec


@dataclass(frozen=True)
class TemporalBounds:
    """
    Lower and upper bounds for a time-indexed tensor.

    This is the first verifier-side state object. It is deliberately simple:
    it only captures interval-style bounds plus their tensor shape.
    """

    lower: torch.Tensor
    upper: torch.Tensor

    def __post_init__(self) -> None:
        if self.lower.shape != self.upper.shape:
            raise ValueError("lower and upper must have the same shape")
        if self.lower.dtype != self.upper.dtype:
            raise ValueError("lower and upper must have the same dtype")
        if self.lower.device != self.upper.device:
            raise ValueError("lower and upper must be on the same device")
        if torch.any(self.lower > self.upper):
            raise ValueError("lower must be less than or equal to upper elementwise")

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.lower.shape)


@dataclass(frozen=True)
class LayerTemporalBounds:
    """
    Named verifier-side state for one layer in the extracted prototype spec.
    """

    layer_name: str
    layer_kind: str
    bounds: TemporalBounds


@dataclass(frozen=True)
class TemporalPropagationState:
    """
    Minimal propagation container tied to one extracted prototype spec.

    This does not implement propagation yet. It only records the input bounds
    and the layer-by-layer states that future semantics will populate.
    """

    spec: TemporalConvSNNSpec
    input_bounds: TemporalBounds
    layer_bounds: tuple[LayerTemporalBounds, ...]

    def append(self, layer_name: str, layer_kind: str, bounds: TemporalBounds) -> "TemporalPropagationState":
        return TemporalPropagationState(
            spec=self.spec,
            input_bounds=self.input_bounds,
            layer_bounds=(
                *self.layer_bounds,
                LayerTemporalBounds(layer_name=layer_name, layer_kind=layer_kind, bounds=bounds),
            ),
        )


def initialize_propagation_state(
    spec: TemporalConvSNNSpec,
    input_bounds: TemporalBounds,
) -> TemporalPropagationState:
    """
    Create the initial verifier-side state for one extracted prototype spec.

    Expected input shape:
        (batch, channels, height, width, time)
    """

    expected = (*spec.input_shape, spec.time_horizon)
    actual = input_bounds.shape[1:]
    if len(input_bounds.shape) != 5:
        raise ValueError("input bounds must have shape (batch, channels, height, width, time)")
    if actual != expected:
        raise ValueError(f"input bounds shape mismatch: expected (*, {expected}), got {input_bounds.shape}")

    return TemporalPropagationState(spec=spec, input_bounds=input_bounds, layer_bounds=())
