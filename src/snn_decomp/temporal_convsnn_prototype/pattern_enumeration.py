from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from itertools import product
from typing import Literal

import numpy as np
import torch
from scipy.optimize import linprog

from .firing_time_pattern import FiringTimePattern

# Diagnostic only: set SNNV_DFS_PROGRESS=<N> to print DFS progress every N LP nodes.
_DFS_PROGRESS = int(os.environ.get("SNNV_DFS_PROGRESS", "0"))

Prefilter = Literal["lp_exact", "box_sound"]

_FEASIBILITY_TOL = 1e-9


@dataclass(frozen=True)
class JointFeasibilityResult:
    """Result of the feasibility-guided DFS over per-neuron spike times.

    ``lp_node_count`` is the total number of joint-feasibility LP solves the DFS
    performed (root check plus one per branched child); ``pruned_node_count`` is
    how many of those returned infeasible, i.e. partial assignments whose subtree
    was cut. Both feed the benchmark's "LP nodes" reporting.
    """

    patterns: tuple[FiringTimePattern, ...]
    lp_node_count: int
    pruned_node_count: int


def _box_ranges(
    state_v: np.ndarray,
    pred_lb: np.ndarray,
    pred_ub: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sound interval over-approximation of a star's output range.

    Ignores correlations between predicates; never excludes a truly reachable
    value. Runs in O(N * num_pred) with no LP solves.
    """
    center = state_v[:, 0]
    gens = state_v[:, 1:]
    mid = (pred_ub + pred_lb) / 2.0
    rad = (pred_ub - pred_lb) / 2.0
    return (
        center + gens @ mid - np.abs(gens) @ rad,
        center + gens @ mid + np.abs(gens) @ rad,
    )


def enumerate_spike_once_patterns(
    *,
    layer_shape: tuple[int, ...],
    time_horizon: int,
) -> tuple[FiringTimePattern, ...]:
    if len(layer_shape) == 0:
        raise ValueError("layer_shape must contain at least one dimension")
    if time_horizon <= 0:
        raise ValueError("time_horizon must be positive")

    num_neurons = 1
    for dim in layer_shape:
        if dim <= 0:
            raise ValueError("layer_shape dimensions must be positive")
        num_neurons *= dim

    assignments = product(range(time_horizon + 1), repeat=num_neurons)
    patterns = []
    for assignment in assignments:
        firing_times = torch.tensor(assignment, dtype=torch.long).reshape(layer_shape)
        patterns.append(
            FiringTimePattern(
                firing_times=firing_times,
                time_horizon=time_horizon,
            )
        )

    return tuple(patterns)


def feasible_spike_times_from_star_currents(
    *,
    current_stars: tuple[object, ...],
    layer_shape: tuple[int, ...],
    time_horizon: int,
    threshold: float,
    prefilter: Prefilter = "box_sound",
) -> tuple[tuple[int, ...], ...]:
    """Compute per-neuron feasible spike times from a sequence of current stars.

    prefilter controls how per-neuron current bounds are computed:
      "box_sound"  – vectorised interval arithmetic; O(N*P) with no LP solves;
                     over-approximates (never drops a truly feasible time).
      "lp_exact"   – exact LP per neuron per timestep (2 solves each);
                     tight bounds but ~tens of thousands of serial LP calls.

    Either way the returned feasible-time sets are sound: the joint-feasibility
    DFS that follows uses exact LP and discards patterns that turn out infeasible.
    """
    _validate_layer_shape(layer_shape, time_horizon)
    if len(current_stars) != time_horizon:
        raise ValueError("current_stars length must match time_horizon")
    if prefilter not in ("lp_exact", "box_sound"):
        raise ValueError(f"prefilter must be 'lp_exact' or 'box_sound', got {prefilter!r}")

    num_neurons = int(np.prod(layer_shape))
    lower_cumulative = np.zeros(num_neurons, dtype=np.float64)
    upper_cumulative = np.zeros(num_neurons, dtype=np.float64)
    has_definite_earlier_spike = np.zeros(num_neurons, dtype=bool)
    feasible: list[list[int]] = [[] for _ in range(num_neurons)]

    if prefilter == "box_sound":
        pred_lb = np.asarray(current_stars[0].pred_lb, dtype=np.float64)
        pred_ub = np.asarray(current_stars[0].pred_ub, dtype=np.float64)

    for timestep, current_star in enumerate(current_stars):
        if current_star.V.shape[0] != num_neurons:
            raise ValueError(
                f"current star shape mismatch at timestep {timestep}: "
                f"expected first dimension {num_neurons}, got {current_star.V.shape[0]}"
            )

        if prefilter == "box_sound":
            lower_t, upper_t = _box_ranges(
                np.asarray(current_star.V, dtype=np.float64), pred_lb, pred_ub
            )
        else:
            lower_t, upper_t = current_star.get_ranges(parallel=False)

        lower_cumulative += lower_t
        upper_cumulative += upper_t

        for neuron_idx in range(num_neurons):
            if has_definite_earlier_spike[neuron_idx]:
                continue
            if upper_cumulative[neuron_idx] >= threshold:
                feasible[neuron_idx].append(timestep)

        has_definite_earlier_spike |= lower_cumulative >= threshold

    for neuron_idx in range(num_neurons):
        if not has_definite_earlier_spike[neuron_idx]:
            feasible[neuron_idx].append(time_horizon)
        if len(feasible[neuron_idx]) == 0:
            raise ValueError(f"Neuron {neuron_idx} has no feasible spike-time assignment")

    return tuple(tuple(options) for options in feasible)


def enumerate_feasible_spike_once_patterns(
    *,
    current_stars: tuple[object, ...],
    layer_shape: tuple[int, ...],
    time_horizon: int,
    threshold: float,
    prefilter: Prefilter = "box_sound",
) -> tuple[FiringTimePattern, ...]:
    feasible_times = feasible_spike_times_from_star_currents(
        current_stars=current_stars,
        layer_shape=layer_shape,
        time_horizon=time_horizon,
        threshold=threshold,
        prefilter=prefilter,
    )

    patterns = []
    for assignment in product(*feasible_times):
        firing_times = torch.tensor(assignment, dtype=torch.long).reshape(layer_shape)
        patterns.append(
            FiringTimePattern(
                firing_times=firing_times,
                time_horizon=time_horizon,
            )
        )

    return tuple(patterns)


def enumerate_jointly_feasible_patterns(
    *,
    current_stars: tuple[object, ...],
    base_star: object,
    feasible_times: tuple[tuple[int, ...], ...],
    layer_shape: tuple[int, ...],
    time_horizon: int,
    threshold: float,
) -> JointFeasibilityResult:
    """Feasibility-guided DFS over per-neuron feasible spike times.

    Returns only the firing-time patterns that are JOINTLY feasible, i.e. for
    which some predicate assignment realizes every neuron's chosen spike time at
    once. This is exactly the set the naive path (`product(*feasible_times)` ->
    refine -> drop empty regions) would keep, but produced without instantiating
    the full Cartesian product: infeasible partial assignments are pruned by the
    same joint LP that backs ``Star.is_empty_set``.

    Exactness rests on three facts:
      * A neuron with a single feasible time is *determined* over the whole base
        region (the box screen over-approximates, so a singleton there is a true
        singleton). Its threshold constraints hold everywhere in the base region
        and are therefore redundant -- they are pinned, not branched on.
      * Single-variable rows of the base predicate matrix are folded exactly into
        per-predicate bounds.
      * A predicate that appears in no ambiguous threshold row and no residual
        coupling row is free under its box bound and cannot affect feasibility,
        so it is dropped. Each step preserves the feasible set exactly.

    The variable ordering and the per-node feasibility test are isolated in
    ``_default_variable_order`` and ``_lean_infeasible`` to keep them swappable
    for future search optimizations.
    """

    _validate_layer_shape(layer_shape, time_horizon)
    num_neurons = int(np.prod(layer_shape))
    if len(feasible_times) != num_neurons:
        raise ValueError("feasible_times length must match the number of neurons")
    if len(current_stars) != time_horizon:
        raise ValueError("current_stars length must match time_horizon")

    threshold = float(threshold)
    pinned = np.array([options[0] for options in feasible_times], dtype=np.int64)
    ambiguous = tuple(i for i, options in enumerate(feasible_times) if len(options) > 1)

    # Cumulative membrane (running current sum, no reset) for ambiguous neurons.
    if ambiguous:
        per_t = np.stack(
            [np.asarray(cs.V, dtype=np.float64)[list(ambiguous)] for cs in current_stars],
            axis=0,
        )
        membrane = np.cumsum(per_t, axis=0)  # (T, n_amb, num_pred + 1)
    else:
        membrane = np.zeros((time_horizon, 0, int(base_star.V.shape[1])), dtype=np.float64)

    base_c, base_d, pred_lb, pred_ub = _fold_box_rows(
        np.asarray(base_star.C, dtype=np.float64),
        np.asarray(base_star.d, dtype=np.float64),
        np.asarray(base_star.pred_lb, dtype=np.float64),
        np.asarray(base_star.pred_ub, dtype=np.float64),
    )

    # Relevant predicates: those touched by an ambiguous threshold row or a
    # residual (multi-variable) base constraint. Everything else is free.
    amb_gens = membrane[:, :, 1:] if ambiguous else np.zeros((time_horizon, 0, pred_lb.shape[0]))
    touched = np.any(amb_gens != 0.0, axis=(0, 1)) if ambiguous else np.zeros(pred_lb.shape[0], dtype=bool)
    if base_c.shape[0]:
        touched = touched | np.any(base_c != 0.0, axis=0)
    relevant = np.nonzero(touched)[0]

    base_c = base_c[:, relevant] if base_c.shape[0] else np.zeros((0, relevant.shape[0]), dtype=np.float64)
    pred_lb = pred_lb[relevant]
    pred_ub = pred_ub[relevant]

    # Precompute (C-rows, d-vals) for each (ambiguous neuron, candidate time),
    # already restricted to the relevant predicate columns.
    precomp: list[dict[int, tuple[np.ndarray, np.ndarray]]] = []
    for j, neuron in enumerate(ambiguous):
        by_time: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for fire_time in feasible_times[neuron]:
            rows: list[np.ndarray] = []
            dvals: list[float] = []
            for t in range(time_horizon):
                mem = membrane[t, j]
                coeffs = mem[1:][relevant]
                if t < fire_time:  # membrane stays below threshold
                    rows.append(coeffs)
                    dvals.append(threshold - mem[0])
                elif t == fire_time and fire_time < time_horizon:  # membrane reaches threshold
                    rows.append(-coeffs)
                    dvals.append(mem[0] - threshold)
            if rows:
                by_time[fire_time] = (
                    np.asarray(rows, dtype=np.float64),
                    np.asarray(dvals, dtype=np.float64),
                )
            else:
                by_time[fire_time] = (
                    np.zeros((0, relevant.shape[0]), dtype=np.float64),
                    np.zeros(0, dtype=np.float64),
                )
        precomp.append(by_time)

    order = _default_variable_order(feasible_times, ambiguous)

    survivors: list[FiringTimePattern] = []
    assignment = pinned.copy()
    counters = {"lp": 0, "pruned": 0}
    if _DFS_PROGRESS:
        candidate_product = 1
        for options in feasible_times:
            candidate_product *= len(options)
        start = time.perf_counter()
        print(
            f"[dfs] ambiguous_neurons={len(order)} relevant_predicates={relevant.shape[0]} "
            f"candidate_product={candidate_product:.3e}",
            file=sys.stderr, flush=True,
        )

    def dfs(depth: int, c_acc: np.ndarray, d_acc: np.ndarray) -> None:
        if depth == len(order):
            firing_times = torch.tensor(assignment.tolist(), dtype=torch.long).reshape(layer_shape)
            survivors.append(FiringTimePattern(firing_times=firing_times, time_horizon=time_horizon))
            return
        j = order[depth]
        neuron = ambiguous[j]
        for fire_time in feasible_times[neuron]:
            rows, dvals = precomp[j][fire_time]
            c_new = np.vstack([c_acc, rows]) if rows.shape[0] else c_acc
            d_new = np.concatenate([d_acc, dvals]) if dvals.shape[0] else d_acc
            counters["lp"] += 1
            if _DFS_PROGRESS and counters["lp"] % _DFS_PROGRESS == 0:
                print(
                    f"[dfs] lp_nodes={counters['lp']} pruned={counters['pruned']} "
                    f"survivors={len(survivors)} depth={depth}/{len(order)} "
                    f"elapsed={time.perf_counter() - start:.0f}s",
                    file=sys.stderr, flush=True,
                )
            if _lean_infeasible(c_new, d_new, pred_lb, pred_ub):
                counters["pruned"] += 1
                continue
            assignment[neuron] = fire_time
            dfs(depth + 1, c_new, d_new)
        assignment[neuron] = pinned[neuron]

    counters["lp"] += 1
    if not _lean_infeasible(base_c, base_d, pred_lb, pred_ub):
        dfs(0, base_c, base_d)
    else:
        counters["pruned"] += 1

    return JointFeasibilityResult(
        patterns=tuple(survivors),
        lp_node_count=counters["lp"],
        pruned_node_count=counters["pruned"],
    )


def _default_variable_order(
    feasible_times: tuple[tuple[int, ...], ...],
    ambiguous: tuple[int, ...],
) -> tuple[int, ...]:
    """Branch the most-constrained neuron first (fewest choices)."""
    return tuple(sorted(range(len(ambiguous)), key=lambda j: len(feasible_times[ambiguous[j]])))


def _fold_box_rows(
    c: np.ndarray,
    d: np.ndarray,
    pred_lb: np.ndarray,
    pred_ub: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fold single-variable constraint rows into per-predicate bounds (exact).

    A row with one nonzero coefficient ``a`` at index ``i`` means ``a*x_i <= dv``,
    a tighter bound on ``x_i`` that ``linprog`` already enforces via ``bounds``.
    Folding it removes a redundant dense row. Multi-variable rows are kept.
    """
    pred_lb = pred_lb.copy()
    pred_ub = pred_ub.copy()
    keep_rows: list[np.ndarray] = []
    keep_d: list[float] = []
    for row, dv in zip(c, d):
        nz = np.nonzero(row)[0]
        if len(nz) == 1:
            i = int(nz[0])
            a = float(row[i])
            if a > 0:
                pred_ub[i] = min(pred_ub[i], dv / a)
            elif a < 0:
                pred_lb[i] = max(pred_lb[i], dv / a)
            # a == 0: row is 0 <= dv, trivially satisfiable -> drop
        else:
            keep_rows.append(row)
            keep_d.append(dv)
    if keep_rows:
        return (
            np.asarray(keep_rows, dtype=np.float64),
            np.asarray(keep_d, dtype=np.float64),
            pred_lb,
            pred_ub,
        )
    return (
        np.zeros((0, c.shape[1]), dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        pred_lb,
        pred_ub,
    )


def _lean_infeasible(
    c: np.ndarray,
    d: np.ndarray,
    pred_lb: np.ndarray,
    pred_ub: np.ndarray,
) -> bool:
    """Mirror ``Star.is_empty_set`` on raw constraints. True == empty (infeasible)."""
    npred = c.shape[1]
    if npred == 0:
        return bool(np.any(d < -_FEASIBILITY_TOL))
    result = linprog(
        np.zeros(npred),
        A_ub=c,
        b_ub=d,
        bounds=list(zip(pred_lb, pred_ub)),
        method="highs",
        options={"disp": False},
    )
    return not result.success


def _validate_layer_shape(layer_shape: tuple[int, ...], time_horizon: int) -> None:
    if len(layer_shape) == 0:
        raise ValueError("layer_shape must contain at least one dimension")
    if time_horizon <= 0:
        raise ValueError("time_horizon must be positive")
    for dim in layer_shape:
        if dim <= 0:
            raise ValueError("layer_shape dimensions must be positive")
