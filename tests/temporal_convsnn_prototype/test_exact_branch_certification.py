"""Tests for the per-branch exact-LP certifier (P1 / Step 2).

Replaces the interval-hull first-spike check with an exact LP counterexample
search on the branch's output star. Certification semantics:

  branch certified  <=>  for all alpha in the branch, target's first spike time
                         is strictly earlier than every competitor's.

Equivalently NOT certified iff exists alpha and a "bad event":
  * competitor j fires by t while target has not fired before t, or
  * target never fires within the horizon.

Boundary convention (documented): firing uses U >= threshold; "not fired" uses
U <= threshold (non-strict, matching refine_star_to_fixed_if_pattern). So an
alpha with U exactly == threshold may register as a boundary counterexample; a
SAT witness should be re-checked against the true spike rule.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "snn_decomp"))

from temporal_convsnn_prototype import (
    FiringTimePattern,
    FixedIFPatternStarRegion,
    SpikingStarSet,
)
from temporal_convsnn_prototype.verifier_exact import (
    box_output_star_to_temporal_bounds,
    branch_star_certified_by_exact_lp,
    certify_exact_output_spiking_star_set,
    exact_output_star_to_temporal_bounds,
)
from temporal_convsnn_prototype.properties import certify_earliest_spike_target


def _load_star_class():
    spec = importlib.util.spec_from_file_location(
        "star_module_exact_branch",
        ROOT / "src" / "snn_decomp" / "sets" / "star.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Star


Star = _load_star_class()


def _star_from_rows(rows, *, pred_lb, pred_ub):
    """Build a Star with explicit affine current rows and a box predicate domain."""
    V = np.asarray(rows, dtype=np.float64)
    npred = V.shape[1] - 1
    return Star(
        V=V,
        C=np.zeros((0, npred), dtype=np.float64),
        d=np.zeros(0, dtype=np.float64),
        pred_lb=np.asarray(pred_lb, dtype=np.float64),
        pred_ub=np.asarray(pred_ub, dtype=np.float64),
    )


def _interval_certifies(star, *, output_features, time_horizon, target_class, threshold):
    bounds = exact_output_star_to_temporal_bounds(
        star, output_features=output_features, time_horizon=time_horizon
    )
    return bool(
        certify_earliest_spike_target(bounds, target_class=target_class, threshold=threshold).item()
    )


# ---------------------------------------------------------------------------
# Case 1: correlated output. target current t0 = 0.6+α, t1 = 0.6-α -> cumulative
# 1.2 for ALL α; competitor never fires. Interval hull says False; exact says True.
# Layout is time-major: rows [t0c0, t0c1, t1c0, t1c1], target=class0.
# ---------------------------------------------------------------------------

def test_exact_lp_certifies_correlated_output_that_interval_rejects():
    star = _star_from_rows(
        [[0.6, 1.0], [0.0, 0.0], [0.6, -1.0], [0.0, 0.0]],
        pred_lb=[-1.0], pred_ub=[1.0],
    )
    assert _interval_certifies(
        star, output_features=2, time_horizon=2, target_class=0, threshold=1.0
    ) is False  # interval hull loses the cancellation

    cert = branch_star_certified_by_exact_lp(
        star, output_features=2, time_horizon=2, target_class=0, threshold=1.0
    )
    assert cert.certified is True
    assert cert.counterexample_alpha is None


def test_certify_output_set_uses_exact_lp_not_interval_hull():
    """The output-set certifier must adopt the exact LP so correlated branches pass."""
    correlated = _star_from_rows(
        [[0.6, 1.0], [0.0, 0.0], [0.6, -1.0], [0.0, 0.0]],
        pred_lb=[-1.0], pred_ub=[1.0],
    )
    region = FixedIFPatternStarRegion(
        pattern=FiringTimePattern(torch.tensor([1]), time_horizon=2),
        refined_star=correlated,
        pre_reset_membrane_stars=(),
        spike_stars=(),
    )
    spiking_star = SpikingStarSet.from_pattern_regions(
        input_star=correlated, pattern_regions=(region,)
    )

    result = certify_exact_output_spiking_star_set(
        spiking_star=spiking_star,
        output_features=2,
        time_horizon=2,
        target_class=0,
        threshold=1.0,
    )
    assert result.branch_certified == (True,)
    assert result.certified is True


def test_certify_output_set_surfaces_witness_on_falsification():
    """A non-robust branch must surface a concrete witness alpha up to the result."""
    # target fires only at t1 (U=1.2); competitor fires at t0 when alpha >= 5/6.
    star = _star_from_rows(
        [[0.2, 0.0], [0.5, 0.6], [1.0, 0.0], [0.0, 0.0]],
        pred_lb=[-1.0], pred_ub=[1.0],
    )
    region = FixedIFPatternStarRegion(
        pattern=FiringTimePattern(torch.tensor([1]), time_horizon=2),
        refined_star=star,
        pre_reset_membrane_stars=(),
        spike_stars=(),
    )
    spiking_star = SpikingStarSet.from_pattern_regions(
        input_star=star, pattern_regions=(region,)
    )

    result = certify_exact_output_spiking_star_set(
        spiking_star=spiking_star,
        output_features=2,
        time_horizon=2,
        target_class=0,
        threshold=1.0,
    )
    assert result.certified is False
    assert result.counterexample is not None
    cx = result.counterexample
    assert cx["branch_index"] == 0
    alpha = cx["alpha"]
    # witness must actually break certification: competitor fires no later than target
    a = float(alpha[0])
    assert 0.5 + 0.6 * a >= 1.0 - 1e-9


# ---------------------------------------------------------------------------
# Case 2: real counterexample. target fires only at t1 (U=1.2 const); competitor
# t0 current = 0.5 + 0.6α -> fires at t0 when α >= 5/6, beating target. Should be
# NOT certified, and the witness α must actually make competitor win.
# ---------------------------------------------------------------------------

def test_exact_lp_rejects_true_counterexample_and_returns_valid_witness():
    star = _star_from_rows(
        [[0.2, 0.0], [0.5, 0.6], [1.0, 0.0], [0.0, 0.0]],
        pred_lb=[-1.0], pred_ub=[1.0],
    )
    cert = branch_star_certified_by_exact_lp(
        star, output_features=2, time_horizon=2, target_class=0, threshold=1.0
    )
    assert cert.certified is False
    alpha = cert.counterexample_alpha
    assert alpha is not None

    # Verify the witness: competitor cumulative reaches threshold no later than target.
    a = float(alpha[0])
    comp_cum_t0 = 0.5 + 0.6 * a
    target_cum_t0 = 0.2
    target_cum_t1 = 1.2
    comp_first = 0 if comp_cum_t0 >= 1.0 else (2)  # competitor first spike time
    target_first = 0 if target_cum_t0 >= 1.0 else (1 if target_cum_t1 >= 1.0 else 2)
    assert comp_first <= target_first, "witness must actually break certification"


# ---------------------------------------------------------------------------
# Case 3: guardrail. A branch the interval hull certifies must also pass exact LP.
# target fires at t0 (U=1.2); competitor never fires.
# ---------------------------------------------------------------------------

def test_interval_certified_branch_is_also_exact_certified():
    star = _star_from_rows(
        [[1.2, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        pred_lb=[-1.0], pred_ub=[1.0],
    )
    assert _interval_certifies(
        star, output_features=2, time_horizon=2, target_class=0, threshold=1.0
    ) is True
    cert = branch_star_certified_by_exact_lp(
        star, output_features=2, time_horizon=2, target_class=0, threshold=1.0
    )
    assert cert.certified is True


# ---------------------------------------------------------------------------
# Case 4: target-never-fires. target cumulative can stay <= threshold for some α;
# competitor is zero. Must be NOT certified (target not guaranteed to fire).
# ---------------------------------------------------------------------------

def test_exact_lp_rejects_when_target_may_never_fire():
    # target t0 = 0.3+0.3α, t1 = 0.3+0.3α -> U[t1] = 0.6+0.6α <= 1 for α <= 2/3.
    star = _star_from_rows(
        [[0.3, 0.3], [0.0, 0.0], [0.3, 0.3], [0.0, 0.0]],
        pred_lb=[-1.0], pred_ub=[1.0],
    )
    cert = branch_star_certified_by_exact_lp(
        star, output_features=2, time_horizon=2, target_class=0, threshold=1.0
    )
    assert cert.certified is False
    assert cert.counterexample_alpha is not None


# ---------------------------------------------------------------------------
# Case 5: mixed pinned + free predicates. One predicate is pinned (lb==ub) and
# must be folded into the constant; only the free predicate should drive the LP.
# Same correlated structure as Case 1 but with an extra pinned predicate.
# ---------------------------------------------------------------------------

def test_box_prescreen_bounds_are_sound_superset_of_exact_lp_ranges():
    """The fast box pre-screen must over-approximate the exact per-coordinate ranges.

    Box arithmetic ignores coupling constraints, so its bounds are wider-or-equal
    than the LP-exact ranges. That keeps the pre-screen sound: if the looser box
    interval already certifies a branch, the branch is truly safe.
    """
    # 1 output coord, 2 predicates with coupling α0+α1 <= 0. Value = α0+α1.
    star = Star(
        V=np.array([[0.0, 1.0, 1.0]]),
        C=np.array([[1.0, 1.0]]),
        d=np.array([0.0]),
        pred_lb=np.array([-1.0, -1.0]),
        pred_ub=np.array([1.0, 1.0]),
    )
    box = box_output_star_to_temporal_bounds(star, output_features=1, time_horizon=1)
    exact = exact_output_star_to_temporal_bounds(star, output_features=1, time_horizon=1)

    assert bool((box.lower <= exact.lower + 1e-9).all()), "box lower must be <= exact lower"
    assert bool((box.upper >= exact.upper - 1e-9).all()), "box upper must be >= exact upper"
    # And strictly wider here: coupling caps the exact upper at 0 but box sees +2.
    assert float(box.upper.max()) > float(exact.upper.max()) + 1e-6


def test_exact_lp_handles_pinned_predicates():
    # 2 predicates: α0 free in [-1,1], α1 pinned at 0.5.
    # target t0 = 0.6 + α0 + 0*α1, t1 = 0.6 - α0 + 0.2*α1 (pinned contributes 0.1)
    # cumulative target = 1.2 + 0.1 = 1.3 (constant) -> always fires by t1.
    star = _star_from_rows(
        [
            [0.6, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.6, -1.0, 0.2],
            [0.0, 0.0, 0.0],
        ],
        pred_lb=[-1.0, 0.5], pred_ub=[1.0, 0.5],
    )
    cert = branch_star_certified_by_exact_lp(
        star, output_features=2, time_horizon=2, target_class=0, threshold=1.0
    )
    assert cert.certified is True
