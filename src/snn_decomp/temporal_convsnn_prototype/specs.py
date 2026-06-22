from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Union

import torch


Shape3D = tuple[int, int, int]


@dataclass(frozen=True)
class Conv2DSpec:
    """Verifier-facing description of one paper-style SCNN convolution."""

    name: str
    kind: Literal["conv2d"]
    input_shape: Shape3D
    output_shape: Shape3D
    in_channels: int
    out_channels: int
    kernel_size: tuple[int, int]
    stride: tuple[int, int]
    padding: tuple[int, int]
    dilation: tuple[int, int]
    groups: int
    weight: torch.Tensor
    bias: Optional[torch.Tensor]


@dataclass(frozen=True)
class IFLayerSpec:
    """Verifier-facing description of a single-spike IF layer with hard reset."""

    name: str
    kind: Literal["if"]
    input_shape: Shape3D
    output_shape: Shape3D
    threshold: float
    reset: Literal["hard_zero_clamped_after_first_spike"]


@dataclass(frozen=True)
class LinearSpec:
    """Verifier-facing description of the final affine readout."""

    name: str
    kind: Literal["linear"]
    input_features: int
    output_features: int
    input_shape: tuple[int]
    output_shape: tuple[int]
    weight: torch.Tensor
    bias: Optional[torch.Tensor]


LayerSpec = Union[Conv2DSpec, IFLayerSpec, LinearSpec]


@dataclass(frozen=True)
class TemporalConvSNNSpec:
    """
    Narrow bridge contract consumed by future verifier code.

    This spec intentionally describes the supported paper prototype rather than
    arbitrary PyTorch modules.
    """

    model_family: Literal["temporal_convsnn_prototype"]
    input_shape: Shape3D
    output_shape: tuple[int]
    time_horizon: int
    layers: tuple[LayerSpec, ...]
