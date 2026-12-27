"""LP assembly and bound solving for the F2F triangle relaxation.

A thin layer over :mod:`snnv.lp_solve`: the relaxation rows are stacked into
sparse matrices once per subproblem and then reused for every objective
(per-class bounds and pairwise margins) over the same polytope.  Setting
``SNNV_LP_BACKEND=highspy`` keeps one warm-started HiGHS model instead, with
``SNNV_HIGHS_THREADS`` controlling its thread count; any non-optimal status is
handed back to the robust solver, so the returned bound stays a sound outer
approximation either way.

The code is the benchmark's original implementation, moved here unchanged, so
numerical behaviour is identical.
"""

from __future__ import annotations

import os

import numpy as np

from .lp_solve import robust_solve_bound


def _linear_interval(center: float, coeffs: np.ndarray,
                     bounds: list[tuple[float, float]]) -> tuple[float, float]:
    lb = center
    ub = center
    nz = np.nonzero(coeffs)[0]
    for j in nz:
        lo, hi = bounds[j]
        val = coeffs[j]
        if val >= 0.0:
            lb += val * lo
            ub += val * hi
        else:
            lb += val * hi
            ub += val * lo
    return float(lb), float(ub)


def _solve_bound(obj: np.ndarray, A_ub: list[np.ndarray], b_ub: list[float],
                 A_eq: list[np.ndarray], b_eq: list[float],
                 bounds: list[tuple[float, float]], maximize: bool = False) -> float:
    lp_matrices = _prepare_lp_matrices(A_ub, b_ub, A_eq, b_eq)
    return _solve_bound_prepared(obj, lp_matrices, bounds, maximize=maximize)


def _prepare_lp_matrices(A_ub: list[np.ndarray], b_ub: list[float],
                         A_eq: list[np.ndarray], b_eq: list[float]):
    from scipy import sparse

    A_ub_mat = sparse.csr_matrix(np.vstack(A_ub)) if A_ub else None
    b_ub_vec = np.asarray(b_ub, dtype=np.float64) if A_ub else None
    A_eq_mat = sparse.csr_matrix(np.vstack(A_eq)) if A_eq else None
    b_eq_vec = np.asarray(b_eq, dtype=np.float64) if A_eq else None
    lp_matrices = A_ub_mat, b_ub_vec, A_eq_mat, b_eq_vec
    if os.environ.get("SNNV_LP_BACKEND", "").lower() == "highspy":
        return _HighsPreparedLP(lp_matrices, bounds=None)
    return lp_matrices


class _HighsPreparedLP:
    def __init__(self, lp_matrices, bounds):
        self.lp_matrices = lp_matrices
        self.bounds = bounds
        self.highs = None
        self.highspy = None
        self.indices = None

    def _init_model(self, bounds: list[tuple[float, float]]):
        from scipy import sparse
        import highspy

        A_ub_mat, b_ub_vec, A_eq_mat, b_eq_vec = self.lp_matrices
        mats = []
        lower_parts = []
        upper_parts = []
        if A_ub_mat is not None:
            mats.append(A_ub_mat)
            lower_parts.append(np.full(A_ub_mat.shape[0], -highspy.kHighsInf))
            upper_parts.append(b_ub_vec)
        if A_eq_mat is not None:
            mats.append(A_eq_mat)
            lower_parts.append(b_eq_vec)
            upper_parts.append(b_eq_vec)
        if mats:
            A = sparse.vstack(mats, format="csr")
            row_lower = np.concatenate(lower_parts).astype(np.float64)
            row_upper = np.concatenate(upper_parts).astype(np.float64)
        else:
            A = sparse.csr_matrix((0, len(bounds)), dtype=np.float64)
            row_lower = np.empty(0, dtype=np.float64)
            row_upper = np.empty(0, dtype=np.float64)

        lower = np.asarray([lo for lo, _ in bounds], dtype=np.float64)
        upper = np.asarray([hi for _, hi in bounds], dtype=np.float64)
        lower[np.isneginf(lower)] = -highspy.kHighsInf
        upper[np.isposinf(upper)] = highspy.kHighsInf

        highs = highspy.Highs()
        highs.setOptionValue("output_flag", False)
        highs.setOptionValue("threads", int(os.environ.get("SNNV_HIGHS_THREADS", "1")))
        highs.setOptionValue("solver", "simplex")
        # Presolve + explicit feasibility tolerances make the warm-started,
        # reused simplex far less likely to spuriously report a degenerate
        # (thin) polytope as non-optimal; any residual non-optimal is handled
        # soundly by the robust fallback in solve().
        highs.setOptionValue("presolve", "on")
        highs.setOptionValue("primal_feasibility_tolerance", 1e-7)
        highs.setOptionValue("dual_feasibility_tolerance", 1e-7)
        highs.addVars(len(bounds), lower, upper)
        highs.addRows(
            A.shape[0],
            row_lower,
            row_upper,
            A.nnz,
            A.indptr.astype(np.int32),
            A.indices.astype(np.int32),
            A.data.astype(np.float64),
        )
        self.highs = highs
        self.highspy = highspy
        self.indices = np.arange(len(bounds), dtype=np.int32)
        self.bounds = bounds

    def solve(self, obj: np.ndarray, bounds: list[tuple[float, float]],
              maximize: bool = False) -> float:
        if self.highs is None:
            self._init_model(bounds)
        c = np.asarray(-obj if maximize else obj, dtype=np.float64)
        self.highs.changeColsCost(len(c), self.indices, c)
        self.highs.run()
        status = self.highs.getModelStatus()
        if status != self.highspy.HighsModelStatus.kOptimal:
            # Warm-started simplex can stall or spuriously report non-optimal on
            # degenerate polytopes. Hand the LP to the shared robust solver
            # (fresh exact solve, then a minimal, sound, scale-aware relaxation)
            # rather than a scale-blind bound bump.
            A_ub_mat, b_ub_vec, A_eq_mat, b_eq_vec = self.lp_matrices
            res = robust_solve_bound(
                obj, bounds, A_ub=A_ub_mat, b_ub=b_ub_vec,
                A_eq=A_eq_mat, b_eq=b_eq_vec, maximize=maximize,
                warn_context="ftf bound LP (highspy fallback)",
            )
            if res.status == "optimal":
                return res.value
            return float("inf") if maximize else float("-inf")
        value = float(self.highs.getInfo().objective_function_value)
        return -value if maximize else value


def _solve_bound_prepared(obj: np.ndarray, lp_matrices,
                          bounds: list[tuple[float, float]],
                          maximize: bool = False) -> float:
    if isinstance(lp_matrices, _HighsPreparedLP):
        return lp_matrices.solve(obj, bounds, maximize=maximize)

    A_ub_mat, b_ub_vec, A_eq_mat, b_eq_vec = lp_matrices
    # Robust solve: exact when possible, else a minimal sound relaxation that
    # keeps the returned bound a valid outer approximation (see lp_solve.py).
    res = robust_solve_bound(
        obj, bounds, A_ub=A_ub_mat, b_ub=b_ub_vec,
        A_eq=A_eq_mat, b_eq=b_eq_vec, maximize=maximize,
        warn_context="ftf bound LP",
    )
    if res.status == "optimal":
        return res.value
    # Genuinely empty (after relaxation): trivially-sound infinite bound — the
    # sample simply will not be certified, never a false certificate.
    return float("inf") if maximize else float("-inf")
