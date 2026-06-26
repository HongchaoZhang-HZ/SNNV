import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SNN_DECOMP_TEMPORAL_PARENT = ROOT / "src" / "snn_decomp"

sys.path.insert(0, str(SNN_DECOMP_TEMPORAL_PARENT))

from temporal_convsnn_prototype import FiringTimePattern, SpikingStarSet


def _load_star_class():
    spec = importlib.util.spec_from_file_location(
        "direct_star_module_for_spiking_star_builder",
        ROOT / "src" / "snn_decomp" / "sets" / "star.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Star


Star = _load_star_class()


def test_builder_refines_each_pattern_into_attached_region():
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
    patterns = (
        FiringTimePattern(torch.tensor([1]), time_horizon=2),
        FiringTimePattern(torch.tensor([2]), time_horizon=2),
    )

    spiking_star = SpikingStarSet.from_fixed_if_patterns(
        input_star=base_star,
        current_stars=(current_t0, current_t1),
        patterns=patterns,
        threshold=1.0,
    )

    assert spiking_star.patterns == patterns
    assert spiking_star.pattern_regions is not None
    assert len(spiking_star.pattern_regions) == 2
    assert spiking_star.pattern_regions[0].pattern == patterns[0]
    assert spiking_star.pattern_regions[1].pattern == patterns[1]
    assert not spiking_star.pattern_regions[0].refined_star.is_empty_set()


def test_builder_preserves_infeasible_patterns_as_empty_regions():
    base_star = Star.from_bounds(lb=np.array([0.0]), ub=np.array([0.5]))
    current_t0 = Star(
        V=np.array([[0.25, 0.25]]),
        C=base_star.C,
        d=base_star.d,
        pred_lb=base_star.pred_lb,
        pred_ub=base_star.pred_ub,
    )
    pattern = FiringTimePattern(torch.tensor([0]), time_horizon=1)

    spiking_star = SpikingStarSet.from_fixed_if_patterns(
        input_star=base_star,
        current_stars=(current_t0,),
        patterns=(pattern,),
        threshold=1.0,
    )

    assert spiking_star.pattern_regions is not None
    assert spiking_star.pattern_regions[0].refined_star.is_empty_set()
