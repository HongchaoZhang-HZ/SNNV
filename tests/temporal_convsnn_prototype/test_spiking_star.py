import sys
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SNN_DECOMP_TEMPORAL_PARENT = ROOT / "src" / "snn_decomp"

sys.path.insert(0, str(SNN_DECOMP_TEMPORAL_PARENT))

from temporal_convsnn_prototype import (
    FiringTimePattern,
    FixedIFPatternStarRegion,
    PatternConditionedAffineMap,
    SpikingStarSet,
)


def _load_star_class():
    spec = importlib.util.spec_from_file_location(
        "direct_star_module",
        ROOT / "src" / "snn_decomp" / "sets" / "star.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Star


Star = _load_star_class()


def test_spiking_star_set_exposes_star_components_and_reachable_patterns():
    input_star = Star.from_bounds(
        lb=np.array([0.0, 1.0]),
        ub=np.array([2.0, 3.0]),
    )
    patterns = (
        FiringTimePattern(torch.tensor([0, 3]), time_horizon=3),
        FiringTimePattern(torch.tensor([1, 3]), time_horizon=3),
    )

    spiking_star = SpikingStarSet(input_star=input_star, patterns=patterns)

    assert spiking_star.time_horizon == 3
    assert spiking_star.num_patterns == 2
    np.testing.assert_allclose(spiking_star.center, np.array([1.0, 2.0]))
    np.testing.assert_allclose(spiking_star.basis_matrix, np.diag([1.0, 1.0]))
    np.testing.assert_allclose(spiking_star.predicate_matrix, input_star.C)
    np.testing.assert_allclose(spiking_star.predicate_bounds, input_star.d)


def test_spiking_star_set_rejects_patterns_with_mixed_time_horizons():
    input_star = Star.from_bounds(
        lb=np.array([0.0]),
        ub=np.array([1.0]),
    )

    with pytest.raises(ValueError, match="same time_horizon"):
        SpikingStarSet(
            input_star=input_star,
            patterns=(
                FiringTimePattern(torch.tensor([0]), time_horizon=2),
                FiringTimePattern(torch.tensor([0]), time_horizon=3),
            ),
        )


def test_pattern_conditioned_affine_images_apply_exact_star_affine_maps():
    input_star = Star.from_bounds(
        lb=np.array([0.0, 1.0]),
        ub=np.array([2.0, 3.0]),
    )
    pattern = FiringTimePattern(torch.tensor([0, 3]), time_horizon=3)
    spiking_star = SpikingStarSet(input_star=input_star, patterns=(pattern,))
    affine_map = PatternConditionedAffineMap(
        pattern=pattern,
        matrix=np.array([[1.0, 2.0]]),
        bias=np.array([0.5]),
    )

    (output_star,) = spiking_star.exact_affine_images((affine_map,))

    np.testing.assert_allclose(output_star.V, np.array([[5.5, 1.0, 2.0]]))
    np.testing.assert_allclose(output_star.C, input_star.C)
    np.testing.assert_allclose(output_star.d, input_star.d)


def test_pattern_conditioned_affine_images_reject_pattern_mismatch():
    input_star = Star.from_bounds(
        lb=np.array([0.0]),
        ub=np.array([1.0]),
    )
    pattern = FiringTimePattern(torch.tensor([0]), time_horizon=2)
    other_pattern = FiringTimePattern(torch.tensor([1]), time_horizon=2)
    spiking_star = SpikingStarSet(input_star=input_star, patterns=(pattern,))
    affine_map = PatternConditionedAffineMap(
        pattern=other_pattern,
        matrix=np.array([[1.0]]),
    )

    with pytest.raises(ValueError, match="pattern mismatch"):
        spiking_star.exact_affine_images((affine_map,))


def test_spiking_star_set_uses_refined_region_for_pattern_affine_image():
    input_star = Star.from_bounds(
        lb=np.array([0.0]),
        ub=np.array([1.0]),
    )
    pattern = FiringTimePattern(torch.tensor([0]), time_horizon=1)
    refined_star = input_star.intersect_half_space(np.array([1.0]), 0.25)
    region = FixedIFPatternStarRegion(
        pattern=pattern,
        refined_star=refined_star,
        pre_reset_membrane_stars=(),
        spike_stars=(),
    )
    spiking_star = SpikingStarSet.from_pattern_regions(
        input_star=input_star,
        pattern_regions=(region,),
    )
    affine_map = PatternConditionedAffineMap(
        pattern=pattern,
        matrix=np.array([[2.0]]),
    )

    (output_star,) = spiking_star.exact_affine_images((affine_map,))

    assert spiking_star.pattern_regions == (region,)
    np.testing.assert_allclose(output_star.C, refined_star.C)
    np.testing.assert_allclose(output_star.d, refined_star.d)


def test_spiking_star_set_rejects_region_pattern_mismatch():
    input_star = Star.from_bounds(
        lb=np.array([0.0]),
        ub=np.array([1.0]),
    )
    pattern = FiringTimePattern(torch.tensor([0]), time_horizon=1)
    region = FixedIFPatternStarRegion(
        pattern=FiringTimePattern(torch.tensor([1]), time_horizon=1),
        refined_star=input_star,
        pre_reset_membrane_stars=(),
        spike_stars=(),
    )

    with pytest.raises(ValueError, match="region pattern mismatch"):
        SpikingStarSet(
            input_star=input_star,
            patterns=(pattern,),
            pattern_regions=(region,),
        )
