import sys
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SNN_DECOMP_TEMPORAL_PARENT = ROOT / "src" / "snn_decomp"

sys.path.insert(0, str(SNN_DECOMP_TEMPORAL_PARENT))

from temporal_convsnn_prototype import (
    enumerate_feasible_spike_once_patterns,
    enumerate_spike_once_patterns,
    feasible_spike_times_from_star_currents,
)


def _load_star_class():
    spec = importlib.util.spec_from_file_location(
        "direct_star_module_for_pattern_enumeration",
        ROOT / "src" / "snn_decomp" / "sets" / "star.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Star


Star = _load_star_class()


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


def test_feasible_spike_times_from_star_currents_prunes_impossible_times():
    base_star = Star.from_bounds(lb=np.array([0.0]), ub=np.array([1.0]))
    current_stars = (
        Star(
            V=np.array([[0.2, 0.0]]),
            C=base_star.C,
            d=base_star.d,
            pred_lb=base_star.pred_lb,
            pred_ub=base_star.pred_ub,
        ),
        Star(
            V=np.array([[0.7, 0.4]]),
            C=base_star.C,
            d=base_star.d,
            pred_lb=base_star.pred_lb,
            pred_ub=base_star.pred_ub,
        ),
    )

    feasible = feasible_spike_times_from_star_currents(
        current_stars=current_stars,
        layer_shape=(1,),
        time_horizon=2,
        threshold=1.0,
    )

    assert feasible == ((1, 2),)


def test_enumerate_feasible_spike_once_patterns_uses_local_feasible_sets():
    base_star = Star.from_bounds(lb=np.array([0.0]), ub=np.array([1.0]))
    current_stars = (
        Star(
            V=np.array([
                [0.2, 0.0],
                [1.1, 0.0],
            ]),
            C=base_star.C,
            d=base_star.d,
            pred_lb=base_star.pred_lb,
            pred_ub=base_star.pred_ub,
        ),
        Star(
            V=np.array([
                [0.7, 0.4],
                [0.0, 0.0],
            ]),
            C=base_star.C,
            d=base_star.d,
            pred_lb=base_star.pred_lb,
            pred_ub=base_star.pred_ub,
        ),
    )

    patterns = enumerate_feasible_spike_once_patterns(
        current_stars=current_stars,
        layer_shape=(2,),
        time_horizon=2,
        threshold=1.0,
    )

    realized = {tuple(pattern.firing_times.tolist()) for pattern in patterns}
    assert realized == {(1, 0), (2, 0)}
