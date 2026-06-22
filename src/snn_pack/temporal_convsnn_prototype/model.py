from __future__ import annotations

import math

import torch
import torch.nn as nn

from .config import TemporalConvSNNPrototypeConfig
from .neurons import SingleSpikeIFNode


class TemporalConvSNNPrototype(nn.Module):
    """
    Executable paper-specific MNIST temporal ConvSNN skeleton.

    Architecture:
        SCNN(5,32,2) -> SCNN(5,16,2) -> FC(10)

    The forward pass expects time-indexed input current/spike tensors with shape:
        (batch, channels, height, width, time)

    Output decoding is intentionally deferred; the model currently returns the
    per-time-step affine class responses.
    """

    def __init__(self, config: TemporalConvSNNPrototypeConfig):
        super().__init__()
        self.config = config
        self.time_horizon = config.time_horizon

        # The paper's MNIST prototype starts with the two SCNN blocks directly.
        self.scnn1 = nn.Conv2d(
            in_channels=config.input_channels,
            out_channels=config.layer1.out_channels,
            kernel_size=config.layer1.kernel_size,
            stride=config.layer1.stride,
            bias=config.layer1.bias,
        )
        self.if1 = SingleSpikeIFNode(threshold=config.threshold)

        self.scnn2 = nn.Conv2d(
            in_channels=config.layer1.out_channels,
            out_channels=config.layer2.out_channels,
            kernel_size=config.layer2.kernel_size,
            stride=config.layer2.stride,
            bias=config.layer2.bias,
        )
        self.if2 = SingleSpikeIFNode(threshold=config.threshold)

        # Compute the linear readout width from the two stride-2 conv stages.
        flattened_features = self._flattened_feature_count()
        self.fc = nn.Linear(
            in_features=flattened_features,
            out_features=config.num_classes,
            bias=True,
        )

    @staticmethod
    def _conv_dim(size: int, kernel_size: int, stride: int, padding: int = 0) -> int:
        return math.floor((size + 2 * padding - kernel_size) / stride + 1)

    def _flattened_feature_count(self) -> int:
        # The verifier bridge will need the exact spatial size after each stage,
        # so we compute it explicitly instead of relying on a runtime forward pass.
        h = self._conv_dim(
            self.config.input_height,
            self.config.layer1.kernel_size,
            self.config.layer1.stride,
        )
        w = self._conv_dim(
            self.config.input_width,
            self.config.layer1.kernel_size,
            self.config.layer1.stride,
        )
        h = self._conv_dim(h, self.config.layer2.kernel_size, self.config.layer2.stride)
        w = self._conv_dim(w, self.config.layer2.kernel_size, self.config.layer2.stride)
        if h <= 0 or w <= 0:
            raise ValueError("Invalid spatial dimensions for the temporal ConvSNN prototype.")
        return self.config.layer2.out_channels * h * w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input is time-major in the last dimension:
        # (batch, channel, height, width, time).
        if x.ndim != 5:
            raise ValueError(
                f"Expected input shape (batch, channels, height, width, time), got {tuple(x.shape)}"
            )
        if x.shape[1] != self.config.input_channels:
            raise ValueError(
                f"Expected {self.config.input_channels} input channels, got {x.shape[1]}"
            )
        if x.shape[2] != self.config.input_height or x.shape[3] != self.config.input_width:
            raise ValueError(
                "Input spatial shape does not match prototype configuration."
            )
        if x.shape[4] != self.time_horizon:
            raise ValueError(
                f"Expected time horizon {self.time_horizon}, got {x.shape[4]}"
            )

        batch_size = x.shape[0]
        device = x.device
        dtype = x.dtype

        h1 = self._conv_dim(
            self.config.input_height,
            self.config.layer1.kernel_size,
            self.config.layer1.stride,
        )
        w1 = self._conv_dim(
            self.config.input_width,
            self.config.layer1.kernel_size,
            self.config.layer1.stride,
        )
        h2 = self._conv_dim(h1, self.config.layer2.kernel_size, self.config.layer2.stride)
        w2 = self._conv_dim(w1, self.config.layer2.kernel_size, self.config.layer2.stride)

        state1 = self.if1.init_state(
            batch_size=batch_size,
            spatial_shape=(self.config.layer1.out_channels, h1, w1),
            device=device,
            dtype=dtype,
        )
        state2 = self.if2.init_state(
            batch_size=batch_size,
            spatial_shape=(self.config.layer2.out_channels, h2, w2),
            device=device,
            dtype=dtype,
        )

        outputs = []
        for step in range(self.time_horizon):
            # One timestep at a time: conv current -> IF spike -> next conv.
            x_t = x[:, :, :, :, step]
            current1 = self.scnn1(x_t)
            spike1, state1 = self.if1(current1, state1)
            current2 = self.scnn2(spike1)
            spike2, state2 = self.if2(current2, state2)
            # Decoding is intentionally deferred; we only expose raw class
            # responses here so the bridge/verifier can consume them later.
            logits = self.fc(spike2.reshape(batch_size, -1))
            outputs.append(logits)

        return torch.stack(outputs, dim=0)
