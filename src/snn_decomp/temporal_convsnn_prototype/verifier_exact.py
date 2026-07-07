from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import linprog

from .input_star import compile_temporal_bounds_to_input_spiking_star
from .pattern_enumeration import _box_ranges, _fold_box_rows
from .pipeline_exact import (
    propagate_temporal_convsnn_spiking_stars,
    summarize_exact_spiking_star_trace,
)
from .properties import certify_earliest_spike_target
from .spiking_star import SpikingStarSet
from .state import TemporalBounds
from .specs import TemporalConvSNNSpec

_LP_TOL = 1e-9


@dataclass(frozen=True)
class ExactSpikingStarVerificationTrace:
    compile_input_ms: float
    propagation_ms: float
    certification_ms: float
    total_runtime_ms: float
    layer_trace: tuple[dict[str, object], ...]


@dataclass(frozen=True)
class ExactSpikingStarVerificationResult:
    branch_count: int
    branch_certified: tuple[bool, ...]
    certified: bool
    trace: ExactSpikingStarVerificationTrace
    # When certified is False, the first falsifying witness:
    #   {"branch_index", "alpha", "competitor", "time"}. alpha is in the branch's
    #   predicate space (= the input perturbation predicates, preserved through
    #   affine maps), so it maps back to a concrete adversarial input.
    counterexample: dict | None = None


def verify_exact_temporal_bounds_earliest_spike_target(
    *,
    spec: TemporalConvSNNSpec,
    input_bounds: TemporalBounds,
    target_class: int,
    threshold: float = 1.0,
) -> ExactSpikingStarVerificationResult:
    total_start = perf_counter()
    compile_start = perf_counter()
    input_spiking_star = compile_temporal_bounds_to_input_spiking_star(input_bounds)
    compile_input_ms = (perf_counter() - compile_start) * 1000.0

    propagation_start = perf_counter()
    final_state = propagate_temporal_convsnn_spiking_stars(spec, input_spiking_star)
    propagation_ms = (perf_counter() - propagation_start) * 1000.0

    certification_start = perf_counter()
    result = certify_exact_output_spiking_star_set(
        spiking_star=final_state.layer_sets[-1].spiking_star_set,
        output_features=spec.output_shape[0],
        time_horizon=spec.time_horizon,
        target_class=target_class,
        threshold=threshold,
    )
    certification_ms = (perf_counter() - certification_start) * 1000.0
    total_runtime_ms = (perf_counter() - total_start) * 1000.0
    return ExactSpikingStarVerificationResult(
        branch_count=result.branch_count,
        branch_certified=result.branch_certified,
        certified=result.certified,
        trace=ExactSpikingStarVerificationTrace(
            compile_input_ms=compile_input_ms,
            propagation_ms=propagation_ms,
            certification_ms=certification_ms,
            total_runtime_ms=total_runtime_ms,
            layer_trace=summarize_exact_spiking_star_trace(final_state),
        ),
        counterexample=result.counterexample,
    )


def certify_exact_output_spiking_star_set(
    *,
    spiking_star: SpikingStarSet,
    output_features: int,
    time_horizon: int,
    target_class: int,
    threshold: float = 1.0,
) -> ExactSpikingStarVerificationResult:
    branch_stars = (
        tuple(region.refined_star for region in spiking_star.pattern_regions)
        if spiking_star.pattern_regions is not None
        else (spiking_star.input_star,)
    )

    branch_results = []
    counterexample: dict | None = None
    for branch_index, branch_star in enumerate(branch_stars):
        # Fast sound pre-screen via box arithmetic (no LP): box bounds
        # over-approximate the reachable set, so the interval check only ever
        # under-certifies -- anything it accepts is truly safe and skips the LP.
        # Using box (not get_ranges) keeps the pre-screen off the 630 MB
        # dense-matrix LP path. Branches it cannot decide fall through to the
        # exact per-branch counterexample search, which is complete.
        bounds = box_output_star_to_temporal_bounds(
            branch_star,
            output_features=output_features,
            time_horizon=time_horizon,
        )
        interval_certified = bool(
            certify_earliest_spike_target(
                bounds,
                target_class=target_class,
                threshold=threshold,
            ).item()
        )
        if interval_certified:
            branch_results.append(True)
            continue

        exact = branch_star_certified_by_exact_lp(
            branch_star,
            output_features=output_features,
            time_horizon=time_horizon,
            target_class=target_class,
            threshold=threshold,
        )
        branch_results.append(exact.certified)
        if not exact.certified and counterexample is None:
            counterexample = {
                "branch_index": branch_index,
                "alpha": exact.counterexample_alpha,
                "competitor": exact.witness_competitor,
                "time": exact.witness_time,
            }

    return ExactSpikingStarVerificationResult(
        branch_count=len(branch_results),
        branch_certified=tuple(branch_results),
        certified=all(branch_results),
        trace=ExactSpikingStarVerificationTrace(
            compile_input_ms=0.0,
            propagation_ms=0.0,
            certification_ms=0.0,
            total_runtime_ms=0.0,
            layer_trace=(),
        ),
        counterexample=counterexample,
    )


def exact_output_star_to_temporal_bounds(
    star: object,
    *,
    output_features: int,
    time_horizon: int,
) -> TemporalBounds:
    lower, upper = star.get_ranges(parallel=False)
    expected_dim = output_features * time_horizon
    if lower.shape != (expected_dim,) or upper.shape != (expected_dim,):
        raise ValueError(
            f"Output star dimension mismatch: expected {expected_dim}, got {lower.shape[0]}"
        )

    lower_tensor = torch.tensor(lower, dtype=torch.float64).reshape(time_horizon, output_features).transpose(0, 1).unsqueeze(0)
    upper_tensor = torch.tensor(upper, dtype=torch.float64).reshape(time_horizon, output_features).transpose(0, 1).unsqueeze(0)
    return TemporalBounds(lower=lower_tensor, upper=upper_tensor)


def box_output_star_to_temporal_bounds(
    star: object,
    *,
    output_features: int,
    time_horizon: int,
) -> TemporalBounds:
    """Fast interval bounds for an output star via box arithmetic (no LP).

    Uses per-generator interval propagation over the predicate box, ignoring the
    star's coupling constraints. The result over-approximates the exact
    per-coordinate ranges, so it is a SOUND pre-screen: whatever it certifies is
    truly safe. Cost is O(output_dim * num_pred) with zero LP solves, which is
    what keeps certification off the 630 MB dense-matrix LP path at real scale.
    """

    lower, upper = _box_ranges(
        np.asarray(star.V, dtype=np.float64),
        np.asarray(star.pred_lb, dtype=np.float64),
        np.asarray(star.pred_ub, dtype=np.float64),
    )
    expected_dim = output_features * time_horizon
    if lower.shape != (expected_dim,) or upper.shape != (expected_dim,):
        raise ValueError(
            f"Output star dimension mismatch: expected {expected_dim}, got {lower.shape[0]}"
        )

    lower_tensor = torch.tensor(lower, dtype=torch.float64).reshape(time_horizon, output_features).transpose(0, 1).unsqueeze(0)
    upper_tensor = torch.tensor(upper, dtype=torch.float64).reshape(time_horizon, output_features).transpose(0, 1).unsqueeze(0)
    return TemporalBounds(lower=lower_tensor, upper=upper_tensor)


@dataclass(frozen=True)
class ExactBranchCertificate:
    """Result of the exact per-branch first-spike certification LP.

    ``certified`` is True iff the target class is guaranteed to fire strictly
    before every competitor for all predicate assignments in the branch. When
    False, ``counterexample_alpha`` is a witness predicate assignment; for a
    competitor-beats-target event ``witness_competitor``/``witness_time`` name
    the class and firing time; for a target-never-fires event they are ``None``.
    """

    certified: bool
    counterexample_alpha: np.ndarray | None = None
    witness_competitor: int | None = None
    witness_time: int | None = None


def branch_star_certified_by_exact_lp(
    branch_star: object,
    *,
    output_features: int,
    time_horizon: int,
    target_class: int,
    threshold: float = 1.0,
) -> ExactBranchCertificate:
    """Exactly certify one branch's first-spike property via LP counterexample search.

    Unlike the interval-hull check, this couples target and competitor cumulative
    currents (and different timesteps) in a single feasibility LP over the shared
    predicate space, so no cross-dimension correlation is lost.

    A branch fails certification iff some predicate assignment realizes a "bad
    event": either a competitor ``j`` crosses threshold by time ``t`` while the
    target has not crossed before ``t``, or the target never crosses within the
    horizon (unified as the ``competitor=None, t=time_horizon`` event). Boundary
    convention: firing uses ``U >= threshold`` and not-fired uses ``U <= threshold``
    (non-strict), matching ``refine_star_to_fixed_if_pattern``.

    Reuses the DFS predicate reductions so each LP stays lean: single-variable box
    rows fold into bounds, and pinned predicates (``lb == ub``) collapse into the
    affine constants, leaving only the genuinely free predicates as LP variables.
    """

    threshold = float(threshold)
    state_v = np.asarray(branch_star.V, dtype=np.float64)
    expected_rows = output_features * time_horizon
    if state_v.shape[0] != expected_rows:
        raise ValueError(
            f"branch star has {state_v.shape[0]} rows, expected "
            f"{expected_rows} = output_features({output_features}) * time_horizon({time_horizon})"
        )
    if target_class < 0 or target_class >= output_features:
        raise ValueError(f"target_class must be in [0, {output_features}), got {target_class}")

    num_pred = state_v.shape[1] - 1
    # Cumulative currents U[t, c] = sum_{s<=t} I[c, s]; V is time-major (row t*F + c).
    per_time = state_v.reshape(time_horizon, output_features, num_pred + 1)
    cumulative = np.cumsum(per_time, axis=0)  # (time, features, num_pred + 1)

    base_c, base_d, pred_lb, pred_ub = _fold_box_rows(
        np.asarray(branch_star.C, dtype=np.float64),
        np.asarray(branch_star.d, dtype=np.float64),
        np.asarray(branch_star.pred_lb, dtype=np.float64),
        np.asarray(branch_star.pred_ub, dtype=np.float64),
    )

    free = (pred_ub - pred_lb) > _LP_TOL
    pinned = ~free
    pinned_values = pred_lb[pinned]

    # Reduce cumulative rows and base constraints onto the free predicates,
    # folding the pinned predicates' contribution into the constant terms.
    u_center = cumulative[:, :, 0] + cumulative[:, :, 1:][:, :, pinned] @ pinned_values
    u_gens = cumulative[:, :, 1:][:, :, free]
    base_c_free = base_c[:, free] if base_c.shape[0] else np.zeros((0, int(free.sum())), dtype=np.float64)
    base_d_free = base_d - (base_c[:, pinned] @ pinned_values if base_c.shape[0] else 0.0)
    free_lb = pred_lb[free]
    free_ub = pred_ub[free]

    def solve(extra_rows: list[np.ndarray], extra_d: list[float]) -> np.ndarray | None:
        if extra_rows:
            c_lp = np.vstack([base_c_free, np.asarray(extra_rows, dtype=np.float64)])
            d_lp = np.concatenate([base_d_free, np.asarray(extra_d, dtype=np.float64)])
        else:
            c_lp = base_c_free
            d_lp = base_d_free
        nfree = c_lp.shape[1]
        if nfree == 0:
            # No free variables: feasible iff every A_ub row 0 <= d holds.
            return np.zeros(0, dtype=np.float64) if bool(np.all(d_lp >= -_LP_TOL)) else None
        result = linprog(
            np.zeros(nfree),
            A_ub=c_lp,
            b_ub=d_lp,
            bounds=list(zip(free_lb, free_ub)),
            method="highs",
            options={"disp": False},
        )
        return np.asarray(result.x, dtype=np.float64) if result.success else None

    def full_alpha(free_alpha: np.ndarray) -> np.ndarray:
        alpha = pred_lb.copy()
        alpha[free] = free_alpha
        return alpha

    def target_not_fired_rows(before: int) -> tuple[list[np.ndarray], list[float]]:
        rows = [u_gens[s, target_class] for s in range(before)]
        dvals = [threshold - u_center[s, target_class] for s in range(before)]
        return rows, dvals

    # Bad event: competitor j fires by t while target has not fired before t.
    for competitor in range(output_features):
        if competitor == target_class:
            continue
        for t in range(time_horizon):
            rows, dvals = target_not_fired_rows(before=t)
            rows = [-u_gens[t, competitor]] + rows
            dvals = [u_center[t, competitor] - threshold] + dvals
            witness = solve(rows, dvals)
            if witness is not None:
                return ExactBranchCertificate(
                    certified=False,
                    counterexample_alpha=full_alpha(witness),
                    witness_competitor=competitor,
                    witness_time=t,
                )

    # Bad event: target never fires within the horizon (competitor=None, t=T).
    rows, dvals = target_not_fired_rows(before=time_horizon)
    witness = solve(rows, dvals)
    if witness is not None:
        return ExactBranchCertificate(
            certified=False,
            counterexample_alpha=full_alpha(witness),
            witness_competitor=None,
            witness_time=time_horizon,
        )

    return ExactBranchCertificate(certified=True)
