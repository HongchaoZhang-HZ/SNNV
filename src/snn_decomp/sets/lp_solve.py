"""Backward-compatible alias for the robust LP solver.

The implementation moved to :mod:`snnv.lp_solve` when the verifier was extracted
into the installable ``snnv`` package; there is exactly one copy of it. This
module re-exports that single implementation so existing imports —
``from snn_decomp.sets.lp_solve import robust_solve_bound`` and the relative
imports in ``star.py`` / ``temporal_star.py`` — keep working unchanged.

See :mod:`snnv.lp_solve` for the solver itself and its soundness argument.
"""

from __future__ import annotations

# Which spelling of the package this module was imported under decides where
# ``snnv`` lives. Deciding on ``__package__`` keeps a genuinely missing
# dependency (scipy, highspy, …) an ImportError the caller sees, instead of
# silently retrying the other spelling and reporting the wrong module.
if (__package__ or "").split(".")[0] == "src":
    # Imported as ``src.snn_decomp.sets``: the examples/ scripts put the
    # repository root on the path, not src/, so ``snnv`` is ``src.snnv``,
    # reached relatively — no sys.path mutation from inside a library module.
    from ...snnv.lp_solve import (  # noqa: F401
        DEFAULT_ABS_SLACK,
        DEFAULT_RELAX_SCHEDULE,
        DEFAULT_WARN_SLACK,
        ArrayLike,
        LPResult,
        robust_is_feasible,
        robust_solve_bound,
    )
else:
    # Normal case: ``src`` is on the path (checkout) or the wheel is installed,
    # so ``snnv`` is importable top-level — as is this module's own package.
    from snnv.lp_solve import (  # noqa: F401
        DEFAULT_ABS_SLACK,
        DEFAULT_RELAX_SCHEDULE,
        DEFAULT_WARN_SLACK,
        ArrayLike,
        LPResult,
        robust_is_feasible,
        robust_solve_bound,
    )

__all__ = [
    "ArrayLike",
    "DEFAULT_ABS_SLACK",
    "DEFAULT_RELAX_SCHEDULE",
    "DEFAULT_WARN_SLACK",
    "LPResult",
    "robust_is_feasible",
    "robust_solve_bound",
]
