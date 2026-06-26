"""
Robust linear-program solving for star-set / triangle-relaxation reachability.

Small input perturbations make the predicate polytope
``{x : A_ub x <= b_ub, A_eq x = b_eq, lb <= x <= ub}`` extremely thin or
near-degenerate. HiGHS (via ``scipy.optimize.linprog(method="highs")``) then
reports such a *mathematically non-empty* polytope as **infeasible**, because
its width falls below the solver's primal-feasibility tolerance (default
``1e-7``). Callers that treat this report as "empty" either raise, or collapse
output bounds to ``+-inf`` — the "collapsing LP bounds" bug.

This module centralises a robust, **sound** solve used by every LP site:

  1. Exact attempts first (presolve simplex, interior point, presolve-off).
     If any succeeds the result is exact (``slack_used == 0``).
  2. Only if every exact attempt reports infeasible do we apply a
     **scale-aware, two-sided constraint relaxation** with progressively
     increasing slack until the LP solves. The slack ``s_i`` on each row is
     proportional to that row's norm, so it is invariant to constraint
     scaling (unlike a blanket ``b += 1e-5``). Equalities ``A_eq x = b_eq`` are
     relaxed two-sided to ``|A_eq x - b_eq| <= s``.

Soundness: relaxation only ever *expands* the feasible set, so a minimisation
returns a value ``<=`` the true minimum and a maximisation a value ``>=`` the
true maximum. For a verifier computing outer (over-approximate) bounds this is
always sound — bounds get looser, never unsound. The amount of relaxation used
is returned as ``slack_used`` and a warning is emitted when it exceeds
``warn_slack`` so any numerically-rescued result is auditable.

References:
  * scipy ``linprog(method="highs")`` default ``primal_feasibility_tolerance``
    is ``1e-7``.
  * HiGHS can flip an LP between "infeasible" and "optimal" depending on
    presolve (ERGO-Code/HiGHS issue #1578), confirming such reports are
    numerical artifacts rather than true emptiness.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import linprog

try:  # SciPy sparse is optional at type level; benchmark passes csr matrices.
    from scipy import sparse as _sparse
    _HAS_SPARSE = True
except Exception:  # pragma: no cover
    _HAS_SPARSE = False

ArrayLike = Union[np.ndarray, "object"]

# Progressive relative-slack schedule. The minimal slack needed to cross the
# 1e-7 feasibility boundary is ~tolerance scale; escalate so we use the
# *smallest* relaxation that restores feasibility (keeps bounds tightest).
DEFAULT_RELAX_SCHEDULE: Tuple[float, ...] = (
    1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3,
)
DEFAULT_ABS_SLACK = 1e-12
DEFAULT_WARN_SLACK = 1e-5
_FEAS_TOL = 1e-7


@dataclass
class LPResult:
    """Outcome of a robust LP solve.

    Attributes:
        value: Optimal objective in the *original* sense (already negated back
            for maximisation). ``None`` iff genuinely infeasible.
        status: ``"optimal"``, ``"infeasible"``, or ``"unbounded"``.
        slack_used: Largest absolute row slack applied to make the LP feasible
            (``0.0`` when an exact solve succeeded).
        relaxed: True iff a relaxation was needed.
        method: The solve route that produced ``value``.
    """

    value: Optional[float]
    status: str
    slack_used: float = 0.0
    relaxed: bool = False
    method: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "optimal"


def _row_norms(A) -> np.ndarray:
    """L2 norm of each row, for dense ndarray or scipy sparse matrix."""
    if A is None:
        return np.zeros(0)
    if _HAS_SPARSE and _sparse.issparse(A):
        return np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] == 0:
        return np.zeros(A.shape[0] if A.ndim == 2 else 0)
    return np.sqrt((A * A).sum(axis=1))


def _nrows(A) -> int:
    return 0 if A is None else A.shape[0]


def _drop_empty(A, b):
    """Return (A, b) or (None, None) if the system has no rows."""
    if A is None or _nrows(A) == 0:
        return None, None
    return A, np.asarray(b, dtype=np.float64).ravel()


def _vstack(mats):
    mats = [m for m in mats if m is not None]
    if not mats:
        return None
    if _HAS_SPARSE and any(_sparse.issparse(m) for m in mats):
        return _sparse.vstack([_sparse.csr_matrix(m) for m in mats], format="csr")
    return np.vstack([np.asarray(m, dtype=np.float64) for m in mats])


def _try_linprog(c, A_ub, b_ub, A_eq, b_eq, bounds, *, method, presolve) -> LPResult:
    options = {"presolve": presolve}
    try:
        res = linprog(
            c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
            bounds=bounds, method=method, options=options,
        )
    except Exception:
        return LPResult(None, "infeasible", method=f"{method}(error)")
    if res.success:
        return LPResult(float(res.fun), "optimal", method=method)
    # status: 2 = infeasible, 3 = unbounded, others = numerical/iter limit.
    if getattr(res, "status", None) == 3:
        return LPResult(None, "unbounded", method=method)
    return LPResult(None, "infeasible", method=method)


def _relaxed_system(A_ub, b_ub, A_eq, b_eq, rel: float, abs_slack: float):
    """Build a scale-aware two-sided relaxation of the constraint system.

    Inequalities:  A_ub x <= b_ub + s_ub
    Equalities:    -s_eq <= A_eq x - b_eq <= s_eq   (split into two <= rows)
    where ``s = rel * ||row|| + abs_slack``. Returns (A, b, max_slack) for a
    single <=-only system suitable for linprog ``A_ub``/``b_ub``.
    """
    rows, rhs = [], []
    max_slack = 0.0
    if A_ub is not None and _nrows(A_ub):
        s = rel * _row_norms(A_ub) + abs_slack
        rows.append(A_ub)
        rhs.append(np.asarray(b_ub, dtype=np.float64).ravel() + s)
        max_slack = max(max_slack, float(s.max()))
    if A_eq is not None and _nrows(A_eq):
        s = rel * _row_norms(A_eq) + abs_slack
        b_eq = np.asarray(b_eq, dtype=np.float64).ravel()
        rows.extend([A_eq, _negate(A_eq)])
        rhs.extend([b_eq + s, -b_eq + s])
        max_slack = max(max_slack, float(s.max()))
    A = _vstack(rows)
    b = np.concatenate(rhs) if rhs else None
    return A, b, max_slack


def _negate(A):
    if _HAS_SPARSE and _sparse.issparse(A):
        return -A
    return -np.asarray(A, dtype=np.float64)


def robust_solve_bound(
    c: Sequence[float],
    bounds: Sequence[Tuple[float, float]],
    *,
    A_ub=None,
    b_ub=None,
    A_eq=None,
    b_eq=None,
    maximize: bool = False,
    relax_schedule: Sequence[float] = DEFAULT_RELAX_SCHEDULE,
    abs_slack: float = DEFAULT_ABS_SLACK,
    warn_slack: float = DEFAULT_WARN_SLACK,
    warn_context: str = "",
) -> LPResult:
    """Solve ``min/max c^T x`` over the (possibly degenerate) polytope robustly.

    Exact solves are attempted first; a numerically-empty polytope is rescued
    by the smallest scale-aware relaxation that restores feasibility. The
    returned :class:`LPResult` carries ``value`` in the original sense and the
    ``slack_used``. See module docstring for the soundness argument.
    """
    c = np.asarray(c, dtype=np.float64).ravel()
    obj = -c if maximize else c

    A_ub, b_ub = _drop_empty(A_ub, b_ub)
    A_eq, b_eq = _drop_empty(A_eq, b_eq)

    # No decision variables: feasibility reduces to checking the constants.
    if c.size == 0:
        feasible = True
        if b_ub is not None:
            feasible = bool(np.all(b_ub >= -_FEAS_TOL))
        if feasible and b_eq is not None:
            feasible = bool(np.all(np.abs(b_eq) <= _FEAS_TOL))
        if feasible:
            return LPResult(0.0, "optimal", method="trivial")
        return LPResult(None, "infeasible", method="trivial")

    def _back(value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        return -value if maximize else value

    # ---- Stage 1: exact attempts (tightest; slack_used == 0) ----------------
    for method, presolve in (("highs", True), ("highs-ipm", True), ("highs", False)):
        r = _try_linprog(obj, A_ub, b_ub, A_eq, b_eq, bounds,
                         method=method, presolve=presolve)
        if r.status == "optimal":
            return LPResult(_back(r.value), "optimal", 0.0, False, r.method)
        if r.status == "unbounded":
            return LPResult(_back(r.value), "unbounded", 0.0, False, r.method)

    # ---- Stage 2: progressive scale-aware relaxation (sound, recorded) ------
    for rel in relax_schedule:
        A_rel, b_rel, max_slack = _relaxed_system(A_ub, b_ub, A_eq, b_eq, rel, abs_slack)
        r = _try_linprog(obj, A_rel, b_rel, None, None, bounds,
                         method="highs", presolve=True)
        if r.status == "optimal":
            if max_slack > warn_slack:
                ctx = f" [{warn_context}]" if warn_context else ""
                warnings.warn(
                    f"robust_solve_bound: LP was numerically empty; relaxed by "
                    f"slack={max_slack:.2e} to recover a sound bound{ctx}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return LPResult(_back(r.value), "optimal", max_slack, True,
                            f"{r.method}+relax")

    # Genuinely infeasible: empty by more than the largest relaxation.
    return LPResult(None, "infeasible", method="highs+relax-exhausted")


def robust_is_feasible(
    bounds: Sequence[Tuple[float, float]],
    *,
    A_ub=None,
    b_ub=None,
    A_eq=None,
    b_eq=None,
    n_vars: Optional[int] = None,
    **kwargs,
) -> Tuple[bool, float]:
    """Relaxation-aware feasibility test (``min 0`` over the polytope).

    Returns ``(feasible, slack_used)``. Using this in place of a bare
    ``linprog`` feasibility check prevents numerically-empty (but genuinely
    non-empty) regions from being falsely declared empty — a soundness
    improvement for branch enumeration, where dropping a real branch loses
    reachable states.
    """
    if n_vars is None:
        for A in (A_ub, A_eq):
            if A is not None and _nrows(A):
                n_vars = A.shape[1]
                break
        else:
            n_vars = len(bounds)
    c = np.zeros(int(n_vars), dtype=np.float64)
    r = robust_solve_bound(c, bounds, A_ub=A_ub, b_ub=b_ub,
                           A_eq=A_eq, b_eq=b_eq, **kwargs)
    return r.ok, r.slack_used
