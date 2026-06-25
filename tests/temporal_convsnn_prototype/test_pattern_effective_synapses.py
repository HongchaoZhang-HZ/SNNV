import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
SNN_DECOMP_TEMPORAL_PARENT = ROOT / "src" / "snn_decomp"

sys.path.insert(0, str(SNN_DECOMP_TEMPORAL_PARENT))

from temporal_convsnn_prototype import (
    FiringTimePattern,
    effective_conv2d_weights_at_time,
    effective_linear_weights_at_time,
)


def test_linear_effective_weights_keep_only_columns_firing_at_timestep():
    weights = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    pattern = FiringTimePattern(torch.tensor([0, 2, 3]), time_horizon=3)

    effective = effective_linear_weights_at_time(weights, pattern, timestep=2)

    assert effective.tolist() == [[0.0, 2.0, 0.0], [0.0, 5.0, 0.0]]


def test_linear_effective_weights_flatten_spatial_firing_times():
    weights = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    pattern = FiringTimePattern(
        torch.tensor([[0, 2], [2, 3]]),
        time_horizon=3,
    )

    effective = effective_linear_weights_at_time(weights, pattern, timestep=2)

    assert effective.tolist() == [[0.0, 2.0, 3.0, 0.0]]


def test_conv2d_effective_weights_keep_channels_with_any_spatial_spike():
    weights = torch.arange(2 * 2 * 1 * 1, dtype=torch.float32).reshape(2, 2, 1, 1)
    firing_times = torch.tensor(
        [
            [[1, 3], [3, 3]],
            [[0, 3], [3, 3]],
        ]
    )
    pattern = FiringTimePattern(firing_times, time_horizon=3)

    effective = effective_conv2d_weights_at_time(weights, pattern, timestep=1)

    assert effective[:, 0].tolist() == weights[:, 0].tolist()
    assert effective[:, 1].tolist() == torch.zeros_like(weights[:, 1]).tolist()
