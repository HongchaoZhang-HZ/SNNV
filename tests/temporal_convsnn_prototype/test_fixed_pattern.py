import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
SNN_DECOMP_TEMPORAL_PARENT = ROOT / "src" / "snn_decomp"

sys.path.insert(0, str(SNN_DECOMP_TEMPORAL_PARENT))

from temporal_convsnn_prototype import (
    FiringTimePattern,
    check_fixed_if_pattern_consistency,
    infer_firing_time_pattern_from_if_currents,
    propagate_fixed_if_trace,
)


def test_fixed_if_trace_resets_and_clamps_after_fixed_spike():
    currents = torch.tensor([[0.4, 0.7, 10.0, 10.0]], dtype=torch.float32)
    pattern = FiringTimePattern(torch.tensor([1]), time_horizon=4)

    trace = propagate_fixed_if_trace(currents, pattern, threshold=1.0)

    assert torch.allclose(trace.spikes, torch.tensor([[0.0, 1.0, 0.0, 0.0]]))
    assert torch.allclose(
        trace.pre_reset_membrane,
        torch.tensor([[0.4, 1.1, 0.0, 0.0]]),
    )
    assert torch.allclose(
        trace.post_reset_membrane,
        torch.tensor([[0.4, 0.0, 0.0, 0.0]]),
    )


def test_fixed_if_pattern_consistency_accepts_exact_first_crossing():
    currents = torch.tensor([[0.4, 0.7, 10.0]], dtype=torch.float32)
    pattern = FiringTimePattern(torch.tensor([1]), time_horizon=3)

    check = check_fixed_if_pattern_consistency(currents, pattern, threshold=1.0)

    assert check.consistent.tolist() == [True]
    assert bool(check.all_consistent)


def test_fixed_if_pattern_consistency_rejects_late_spike_pattern():
    currents = torch.tensor([[1.2, 0.0]], dtype=torch.float32)
    pattern = FiringTimePattern(torch.tensor([1]), time_horizon=2)

    check = check_fixed_if_pattern_consistency(currents, pattern, threshold=1.0)

    assert check.consistent.tolist() == [False]
    assert not bool(check.all_consistent)


def test_infers_firing_time_pattern_from_concrete_if_currents():
    currents = torch.tensor(
        [
            [0.4, 0.7, 10.0],
            [0.2, 0.2, 0.2],
        ],
        dtype=torch.float32,
    )

    pattern = infer_firing_time_pattern_from_if_currents(currents, threshold=1.0)

    assert pattern.time_horizon == 3
    assert pattern.firing_times.tolist() == [1, 3]
