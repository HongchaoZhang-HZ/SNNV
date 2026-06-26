import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SNN_DECOMP_TEMPORAL_PARENT = ROOT / "src" / "snn_decomp"

sys.path.insert(0, str(SNN_DECOMP_TEMPORAL_PARENT))

from temporal_convsnn_prototype import enumerate_spike_once_patterns


def test_enumerate_spike_once_patterns_covers_all_neuron_assignments():
    patterns = enumerate_spike_once_patterns(
        layer_shape=(2,),
        time_horizon=2,
    )

    realized = {
        tuple(pattern.firing_times.tolist())
        for pattern in patterns
    }
    assert len(patterns) == 9
    assert realized == {
        (0, 0), (0, 1), (0, 2),
        (1, 0), (1, 1), (1, 2),
        (2, 0), (2, 1), (2, 2),
    }


def test_enumerate_spike_once_patterns_preserves_layer_shape():
    patterns = enumerate_spike_once_patterns(
        layer_shape=(1, 2),
        time_horizon=3,
    )

    assert patterns[0].shape == (1, 2)
    assert all(pattern.time_horizon == 3 for pattern in patterns)


def test_enumerate_spike_once_patterns_rejects_non_positive_horizon():
    with pytest.raises(ValueError, match="time_horizon"):
        enumerate_spike_once_patterns(layer_shape=(1,), time_horizon=0)
