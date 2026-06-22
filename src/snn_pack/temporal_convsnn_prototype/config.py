from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SCNNLayerSpec:
    """
    Paper-aligned SCNN layer convention.

    SCNN(kernel_size, out_channels, stride) denotes a spiking CNN layer with the
    given kernel size, output channel count, and convolution stride.
    """

    kernel_size: int
    out_channels: int
    stride: int
    bias: bool = True


@dataclass(frozen=True)
class TemporalConvSNNPrototypeConfig:
    """
    Minimal executable configuration for the paper-specific MNIST prototype.

    The temporal horizon is left as a caller-supplied parameter because the
    exact paper-aligned numeric choice is still being pinned down.
    """

    input_channels: int
    input_height: int
    input_width: int
    num_classes: int
    time_horizon: int
    threshold: float
    layer1: SCNNLayerSpec
    layer2: SCNNLayerSpec

    @classmethod
    def mnist_paper_prototype(
        cls,
        time_horizon: int,
        threshold: float = 1.0,
        bias: bool = True,
    ) -> "TemporalConvSNNPrototypeConfig":
        """
        Build the paper-specific MNIST prototype configuration:

        SCNN(5,32,2) -> SCNN(5,16,2) -> FC(10)
        """

        # Keep the paper's layer naming convention in one place so the model
        # and any future bridge code share the same source of truth.
        return cls(
            input_channels=1,
            input_height=28,
            input_width=28,
            num_classes=10,
            time_horizon=time_horizon,
            threshold=threshold,
            layer1=SCNNLayerSpec(kernel_size=5, out_channels=32, stride=2, bias=bias),
            layer2=SCNNLayerSpec(kernel_size=5, out_channels=16, stride=2, bias=bias),
        )
