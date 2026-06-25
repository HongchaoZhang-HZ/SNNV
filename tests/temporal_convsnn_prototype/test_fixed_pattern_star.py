import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SNN_DECOMP_TEMPORAL_PARENT = ROOT / "src" / "snn_decomp"

sys.path.insert(0, str(SNN_DECOMP_TEMPORAL_PARENT))

from temporal_convsnn_prototype import (
    FiringTimePattern,
    refine_star_to_fixed_if_pattern,
)


def _load_star_class():
    spec = importlib.util.spec_from_file_location(
        "direct_star_module_for_fixed_pattern_star",
        ROOT / "src" / "snn_decomp" / "sets" / "star.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Star


Star = _load_star_class()


def test_refines_star_with_threshold_constraints_for_fixed_firing_time():
    base_star = Star.from_bounds(lb=np.array([0.0]), ub=np.array([1.0]))
    current_t0 = Star(
        V=np.array([[0.5, 0.5]]),
        C=base_star.C,
        d=base_star.d,
        pred_lb=base_star.pred_lb,
        pred_ub=base_star.pred_ub,
    )
    current_t1 = Star(
        V=np.array([[0.6, 0.0]]),
        C=base_star.C,
        d=base_star.d,
        pred_lb=base_star.pred_lb,
        pred_ub=base_star.pred_ub,
    )
    pattern = FiringTimePattern(torch.tensor([1]), time_horizon=2)

    region = refine_star_to_fixed_if_pattern(
        base_star=base_star,
        current_stars=(current_t0, current_t1),
        pattern=pattern,
        threshold=1.0,
    )

    assert region.pattern == pattern
    assert region.refined_star.C.shape == (4, 1)
    np.testing.assert_allclose(region.refined_star.C[-2:], np.array([[0.5], [-0.5]]))
    np.testing.assert_allclose(region.refined_star.d[-2:], np.array([0.5, 0.1]))
    np.testing.assert_allclose(region.pre_reset_membrane_stars[1].V, np.array([[1.1, 0.5]]))
    assert not region.refined_star.is_empty_set()


def test_refined_region_can_be_empty_for_infeasible_pattern():
    base_star = Star.from_bounds(lb=np.array([0.0]), ub=np.array([0.5]))
    current_t0 = Star(
        V=np.array([[0.25, 0.25]]),
        C=base_star.C,
        d=base_star.d,
        pred_lb=base_star.pred_lb,
        pred_ub=base_star.pred_ub,
    )
    pattern = FiringTimePattern(torch.tensor([0]), time_horizon=1)

    region = refine_star_to_fixed_if_pattern(
        base_star=base_star,
        current_stars=(current_t0,),
        pattern=pattern,
        threshold=1.0,
    )

    assert region.refined_star.is_empty_set()


def test_no_spike_pattern_adds_quiet_constraints_for_every_timestep():
    base_star = Star.from_bounds(lb=np.array([0.0]), ub=np.array([1.0]))
    current = Star(
        V=np.array([[0.2, 0.0]]),
        C=base_star.C,
        d=base_star.d,
        pred_lb=base_star.pred_lb,
        pred_ub=base_star.pred_ub,
    )
    pattern = FiringTimePattern(torch.tensor([2]), time_horizon=2)

    region = refine_star_to_fixed_if_pattern(
        base_star=base_star,
        current_stars=(current, current),
        pattern=pattern,
        threshold=1.0,
    )

    assert region.refined_star.C.shape == (4, 1)
    np.testing.assert_allclose(region.refined_star.C[-2:], np.array([[0.0], [0.0]]))
    np.testing.assert_allclose(region.refined_star.d[-2:], np.array([0.8, 0.6]))
    np.testing.assert_allclose(region.spike_stars[0].V, np.array([[0.0, 0.0]]))
    np.testing.assert_allclose(region.spike_stars[1].V, np.array([[0.0, 0.0]]))
