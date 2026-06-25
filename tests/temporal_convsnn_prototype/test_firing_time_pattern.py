import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SNN_DECOMP_TEMPORAL_PARENT = ROOT / "src" / "snn_decomp"

sys.path.insert(0, str(SNN_DECOMP_TEMPORAL_PARENT))

from temporal_convsnn_prototype import FiringTimePattern


def test_converts_firing_times_to_dense_spike_train_with_no_spike_sentinel():
    pattern = FiringTimePattern(
        firing_times=torch.tensor([2, 4, 0]),
        time_horizon=4,
    )

    dense = pattern.to_dense_spike_train()

    assert dense.tolist() == [
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ]


def test_extracts_first_firing_times_from_dense_spike_train():
    dense = torch.tensor(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    pattern = FiringTimePattern.from_dense_spike_train(dense)

    assert pattern.time_horizon == 4
    assert pattern.firing_times.tolist() == [2, 4, 0]


def test_rejects_multi_spike_dense_trace_in_spike_once_mode():
    dense = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32)

    with pytest.raises(ValueError, match="at most one spike"):
        FiringTimePattern.from_dense_spike_train(dense)


def test_rejects_firing_times_outside_horizon_or_sentinel():
    with pytest.raises(ValueError, match="between 0 and time_horizon"):
        FiringTimePattern(
            firing_times=torch.tensor([0, 5]),
            time_horizon=4,
        )
