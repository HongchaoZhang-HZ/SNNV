from __future__ import annotations

import math

import torch
import torch.nn as nn

from .specs import Conv2DSpec, IFLayerSpec, LinearSpec, Shape3D, TemporalConvSNNSpec


SUPPORTED_CHILDREN = ("scnn1", "if1", "scnn2", "if2", "fc")
RESET_CONVENTION = "hard_zero_clamped_after_first_spike"


def extract_temporal_convsnn_spec(model: nn.Module) -> TemporalConvSNNSpec:
    """
    Convert the paper-specific prototype model into a verifier-facing spec.

    The extractor is deliberately strict: it accepts only the current temporal
    ConvSNN prototype surface and raises if extra modules or mismatched layer
    parameters appear.
    """

    _validate_supported_surface(model)

    config = model.config
    input_shape = (config.input_channels, config.input_height, config.input_width)

    conv1 = _extract_conv(
        name="scnn1",
        layer=model.scnn1,
        input_shape=input_shape,
        expected_out_channels=config.layer1.out_channels,
        expected_kernel_size=config.layer1.kernel_size,
        expected_stride=config.layer1.stride,
        expected_bias=config.layer1.bias,
    )
    if1 = _extract_if(name="if1", layer=model.if1, shape=conv1.output_shape)

    conv2 = _extract_conv(
        name="scnn2",
        layer=model.scnn2,
        input_shape=if1.output_shape,
        expected_out_channels=config.layer2.out_channels,
        expected_kernel_size=config.layer2.kernel_size,
        expected_stride=config.layer2.stride,
        expected_bias=config.layer2.bias,
    )
    if2 = _extract_if(name="if2", layer=model.if2, shape=conv2.output_shape)

    flattened_features = math.prod(if2.output_shape)
    fc = _extract_linear(
        name="fc",
        layer=model.fc,
        input_features=flattened_features,
        output_features=config.num_classes,
    )

    return TemporalConvSNNSpec(
        model_family="temporal_convsnn_prototype",
        input_shape=input_shape,
        output_shape=fc.output_shape,
        time_horizon=config.time_horizon,
        layers=(conv1, if1, conv2, if2, fc),
    )


def _validate_supported_surface(model: nn.Module) -> None:
    missing = [name for name in ("config", *SUPPORTED_CHILDREN) if not hasattr(model, name)]
    if missing:
        raise ValueError(f"Unsupported temporal ConvSNN prototype: missing {missing}")

    if getattr(model, "time_horizon", None) != model.config.time_horizon:
        raise ValueError("Model time_horizon must match config.time_horizon")

    child_names = tuple(name for name, _ in model.named_children())
    if child_names != SUPPORTED_CHILDREN:
        raise ValueError(
            "Unsupported temporal ConvSNN prototype surface: "
            f"expected children {SUPPORTED_CHILDREN}, got {child_names}"
        )


def _extract_conv(
    name: str,
    layer: nn.Module,
    input_shape: Shape3D,
    expected_out_channels: int,
    expected_kernel_size: int,
    expected_stride: int,
    expected_bias: bool,
) -> Conv2DSpec:
    if not isinstance(layer, nn.Conv2d):
        raise ValueError(f"{name} must be nn.Conv2d, got {type(layer).__name__}")

    expected_kernel = (expected_kernel_size, expected_kernel_size)
    expected_stride_pair = (expected_stride, expected_stride)
    if layer.in_channels != input_shape[0]:
        raise ValueError(f"{name} in_channels mismatch")
    if layer.out_channels != expected_out_channels:
        raise ValueError(f"{name} out_channels mismatch")
    if layer.kernel_size != expected_kernel:
        raise ValueError(f"{name} kernel_size mismatch")
    if layer.stride != expected_stride_pair:
        raise ValueError(f"{name} stride mismatch")
    if (layer.bias is not None) != expected_bias:
        raise ValueError(f"{name} bias convention mismatch")

    output_shape = _conv_output_shape(
        input_shape=input_shape,
        out_channels=layer.out_channels,
        kernel_size=layer.kernel_size,
        stride=layer.stride,
        padding=layer.padding,
        dilation=layer.dilation,
    )

    return Conv2DSpec(
        name=name,
        kind="conv2d",
        input_shape=input_shape,
        output_shape=output_shape,
        in_channels=layer.in_channels,
        out_channels=layer.out_channels,
        kernel_size=layer.kernel_size,
        stride=layer.stride,
        padding=layer.padding,
        dilation=layer.dilation,
        groups=layer.groups,
        weight=_clone_parameter(layer.weight),
        bias=_clone_parameter(layer.bias),
    )


def _extract_if(name: str, layer: nn.Module, shape: Shape3D) -> IFLayerSpec:
    if not hasattr(layer, "threshold"):
        raise ValueError(f"{name} must expose a threshold")

    return IFLayerSpec(
        name=name,
        kind="if",
        input_shape=shape,
        output_shape=shape,
        threshold=float(layer.threshold),
        reset=RESET_CONVENTION,
    )


def _extract_linear(
    name: str,
    layer: nn.Module,
    input_features: int,
    output_features: int,
) -> LinearSpec:
    if not isinstance(layer, nn.Linear):
        raise ValueError(f"{name} must be nn.Linear, got {type(layer).__name__}")
    if layer.in_features != input_features:
        raise ValueError(f"{name} input feature mismatch")
    if layer.out_features != output_features:
        raise ValueError(f"{name} output feature mismatch")

    return LinearSpec(
        name=name,
        kind="linear",
        input_features=layer.in_features,
        output_features=layer.out_features,
        input_shape=(layer.in_features,),
        output_shape=(layer.out_features,),
        weight=_clone_parameter(layer.weight),
        bias=_clone_parameter(layer.bias),
    )


def _conv_output_shape(
    input_shape: Shape3D,
    out_channels: int,
    kernel_size: tuple[int, int],
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
) -> Shape3D:
    _, height, width = input_shape
    out_height = _conv_dim(height, kernel_size[0], stride[0], padding[0], dilation[0])
    out_width = _conv_dim(width, kernel_size[1], stride[1], padding[1], dilation[1])
    if out_height <= 0 or out_width <= 0:
        raise ValueError("Convolution produces invalid spatial dimensions")
    return (out_channels, out_height, out_width)


def _conv_dim(size: int, kernel_size: int, stride: int, padding: int, dilation: int) -> int:
    return math.floor((size + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1)


def _clone_parameter(parameter: torch.Tensor | None) -> torch.Tensor | None:
    if parameter is None:
        return None
    return parameter.detach().clone()
