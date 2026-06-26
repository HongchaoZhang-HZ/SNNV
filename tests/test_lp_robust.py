"""Tests for the robust LP solver (src/snn_decomp/sets/lp_solve.py).

Covers the 'collapsing LP bounds' / spurious-infeasible bug: a numerically
thin but mathematically non-empty polytope must be rescued with a small,
recorded, *sound* relaxation, while a genuinely contradictory system must
still be reported infeasible.

The regression fixture ``fixtures/thin_lp.npz`` is a real bound LP captured
from ``build_symbolic_relaxation_lp`` (208 vars, 221 ineq + 14 eq rows) that
plain ``linprog(method="highs")`` reports infeasible even though the relaxed
SNN reachable set it encodes is non-empty.
"""
import os
import sys
import warnings

import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import linprog

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from snn_decomp.sets.lp_solve import (  # noqa: E402
    robust_solve_bound,
    robust_is_feasible,
)

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "thin_lp.npz")


def _load_fixture():
    d = np.load(FIXTURE)
    A_ub = sparse.csr_matrix(d["A_ub"]) if d["A_ub"].size else None
    A_eq = sparse.csr_matrix(d["A_eq"]) if d["A_eq"].size else None
    bounds = [(0.0, 1.0)] * int(d["n_vars"])
    return dict(c=d["c"], A_ub=A_ub, b_ub=d["b_ub"], A_eq=A_eq,
                b_eq=d["b_eq"], bounds=bounds)


def _gross_contradiction():
    """Truly-empty system: x+y == 1 AND x+y == 1.5 (inconsistent by 0.5)."""
    A_eq = np.array([[1.0, 1.0], [1.0, 1.0]])
    b_eq = np.array([1.0, 1.5])
    bounds = [(0.0, 1.0), (0.0, 1.0)]
    c = np.array([1.0, 0.0])
    return c, bounds, A_eq, b_eq


@pytest.mark.skipif(not os.path.exists(FIXTURE), reason="fixture missing")
def test_vanilla_linprog_actually_fails_on_real_lp():
    """Sanity: the bug exists — plain HiGHS calls this real LP infeasible."""
    f = _load_fixture()
    res = linprog(f["c"], A_ub=f["A_ub"], b_ub=f["b_ub"], A_eq=f["A_eq"],
                  b_eq=f["b_eq"], bounds=f["bounds"], method="highs")
    assert not res.success
    assert res.status == 2  # HiGHS "infeasible"


@pytest.mark.skipif(not os.path.exists(FIXTURE), reason="fixture missing")
def test_robust_rescues_real_lp_with_small_slack():
    f = _load_fixture()
    r = robust_solve_bound(f["c"], f["bounds"], A_ub=f["A_ub"], b_ub=f["b_ub"],
                           A_eq=f["A_eq"], b_eq=f["b_eq"])
    assert r.status == "optimal"
    assert r.relaxed is True
    assert np.isfinite(r.value)
    # rescued by a tiny scale-aware slack, far below the PR's blanket 1e-5
    assert r.slack_used < 1e-6


def test_genuinely_infeasible_stays_infeasible():
    """A grossly contradictory system must NOT be relaxed into feasibility."""
    c, bounds, A_eq, b_eq = _gross_contradiction()
    r = robust_solve_bound(c, bounds, A_eq=A_eq, b_eq=b_eq)
    assert r.status == "infeasible"
    assert r.value is None


def test_exact_solve_uses_no_slack():
    """A well-conditioned LP must be solved exactly (slack_used == 0)."""
    c = np.array([1.0, 1.0])
    A_ub = np.array([[1.0, 0.0], [0.0, 1.0]])
    b_ub = np.array([0.5, 0.5])
    bounds = [(0.0, 1.0), (0.0, 1.0)]
    r = robust_solve_bound(c, bounds, A_ub=A_ub, b_ub=b_ub, maximize=True)
    assert r.status == "optimal"
    assert r.relaxed is False
    assert r.slack_used == 0.0
    assert r.value == pytest.approx(1.0)  # max x+y = 0.5+0.5


def test_relaxation_is_sound_outer_bound():
    """Relaxed min must be <= true min; relaxed max must be >= true max."""
    eps = 1e-10
    A_ub = np.array([[1.0, 0.0], [-1.0, 0.0]])
    b_ub = np.array([0.5 + eps, -0.5])  # 0.5 <= x <= 0.5+eps
    bounds = [(0.0, 1.0), (0.0, 1.0)]
    c = np.array([1.0, 0.0])
    rmin = robust_solve_bound(c, bounds, A_ub=A_ub, b_ub=b_ub)
    rmax = robust_solve_bound(c, bounds, A_ub=A_ub, b_ub=b_ub, maximize=True)
    assert rmin.status == "optimal" and rmax.status == "optimal"
    assert rmin.value <= 0.5 + 1e-12         # sound lower outer bound
    assert rmax.value >= 0.5 + eps - 1e-12   # sound upper outer bound
    assert rmin.value <= rmax.value          # never inverted


@pytest.mark.skipif(not os.path.exists(FIXTURE), reason="fixture missing")
def test_warns_when_slack_exceeds_threshold():
    f = _load_fixture()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = robust_solve_bound(f["c"], f["bounds"], A_ub=f["A_ub"], b_ub=f["b_ub"],
                               A_eq=f["A_eq"], b_eq=f["b_eq"],
                               warn_slack=1e-12, warn_context="unit-test")
        assert r.status == "optimal"
        assert any(issubclass(x.category, RuntimeWarning) for x in w)


def test_robust_is_feasible_distinguishes_numerical_from_genuine():
    # gross contradiction -> infeasible
    _, bounds, A_eq, b_eq = _gross_contradiction()
    feasible, _ = robust_is_feasible(bounds, A_eq=A_eq, b_eq=b_eq, n_vars=2)
    assert feasible is False


@pytest.mark.skipif(not os.path.exists(FIXTURE), reason="fixture missing")
def test_robust_is_feasible_rescues_real_lp():
    f = _load_fixture()
    feasible, slack = robust_is_feasible(
        f["bounds"], A_ub=f["A_ub"], b_ub=f["b_ub"], A_eq=f["A_eq"], b_eq=f["b_eq"]
    )
    assert feasible is True
    assert slack < 1e-6


def test_no_variables_edge_case():
    r = robust_solve_bound(np.zeros(0), [], A_ub=None, b_ub=None)
    assert r.status == "optimal"
    assert r.value == 0.0
