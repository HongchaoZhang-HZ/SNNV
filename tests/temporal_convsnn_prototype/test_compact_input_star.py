"""Compact input star: predicates only for genuinely uncertain input dimensions.

At real scale the old construction (`Star.from_bounds`) built an identity
generator for EVERY flattened input dim (V (6272, 6273) ~ 315 MB) plus 2n
redundant box rows (C (12544, 6272) ~ 630 MB), even though a k-pixel
perturbation leaves all but a handful of dims fixed. Fixed dims have zero
radius, so dropping their predicates is an exact reparametrization: the
represented set is unchanged.

These tests pin the compact contract and its set-equivalence with the old
full-box construction.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "snn_decomp"))

from temporal_convsnn_prototype.input_star import (
    compile_temporal_bounds_to_input_star,
)
from temporal_convsnn_prototype.state import TemporalBounds


def _load_star_class():
    spec = importlib.util.spec_from_file_location(
        "star_module_compact_input",
        ROOT / "src" / "snn_decomp" / "sets" / "star.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Star


Star = _load_star_class()


def _mixed_bounds() -> TemporalBounds:
    """6 flattened dims (2 pixels x 3 timesteps); only 2 dims uncertain."""
    lower = torch.tensor([[[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]]])
    upper = torch.tensor([[[[[1.5, 2.0, 3.0], [4.0, 5.5, 6.0]]]]])
    return TemporalBounds(lower=lower, upper=upper)


def test_compact_star_builds_predicates_only_for_uncertain_dims():
    star = compile_temporal_bounds_to_input_star(_mixed_bounds())

    # time-major flattening: dims = [p0t0, p1t0, p0t1, p1t1, p0t2, p1t2]
    # uncertain dims: p0t0 (1.0..1.5) and p1t1 (5.0..5.5) -> exactly 2 predicates.
    assert star.V.shape == (6, 3), f"expected 2 predicates, got V {star.V.shape}"
    assert star.C.shape[1] == 2, f"predicate width must be 2, got C {star.C.shape}"
    assert star.C.shape[0] == 0, "box lives in pred bounds; no C rows needed"
    assert star.pred_lb.shape == (2,)
    # exact state bounds preserved
    np.testing.assert_allclose(star.state_lb, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0])
    np.testing.assert_allclose(star.state_ub, [1.5, 4.0, 2.0, 5.5, 3.0, 6.0])


def test_compact_star_is_set_equivalent_to_full_box_under_random_affine():
    """For any linear map W, ranges of W(compact) == ranges of W(full box).

    Equality of support functions over random directions is a strong practical
    certificate that the two stars represent the same set.
    """
    bounds = _mixed_bounds()
    compact = compile_temporal_bounds_to_input_star(bounds)

    lower = bounds.lower[0].movedim(-1, 0).reshape(-1).numpy()
    upper = bounds.upper[0].movedim(-1, 0).reshape(-1).numpy()
    full = Star.from_bounds(lb=lower.copy(), ub=upper.copy())

    rng = np.random.default_rng(7)
    for _ in range(5):
        W = rng.normal(size=(3, 6))
        img_compact = compact.affine_map(W, None)
        img_full = full.affine_map(W, None)
        lo_c, hi_c = img_compact.get_ranges(parallel=False)
        lo_f, hi_f = img_full.get_ranges(parallel=False)
        np.testing.assert_allclose(lo_c, lo_f, atol=1e-9)
        np.testing.assert_allclose(hi_c, hi_f, atol=1e-9)


def test_compact_star_ranges_match_declared_bounds():
    star = compile_temporal_bounds_to_input_star(_mixed_bounds())
    lo, hi = star.get_ranges(parallel=False)
    np.testing.assert_allclose(lo, star.state_lb, atol=1e-9)
    np.testing.assert_allclose(hi, star.state_ub, atol=1e-9)


def test_all_dims_uncertain_still_works():
    lower = torch.zeros((1, 1, 1, 2, 2))
    upper = torch.ones((1, 1, 1, 2, 2))
    star = compile_temporal_bounds_to_input_star(TemporalBounds(lower=lower, upper=upper))
    assert star.V.shape == (4, 5)  # all 4 dims uncertain
    lo, hi = star.get_ranges(parallel=False)
    np.testing.assert_allclose(lo, np.zeros(4), atol=1e-9)
    np.testing.assert_allclose(hi, np.ones(4), atol=1e-9)
