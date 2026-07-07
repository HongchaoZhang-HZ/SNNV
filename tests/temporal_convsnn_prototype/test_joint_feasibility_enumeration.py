"""Tests for feasibility-guided DFS enumeration of jointly-feasible firing patterns.

`enumerate_jointly_feasible_patterns` must return EXACTLY the firing patterns
that survive the existing naive path (Cartesian product -> refine -> drop empty
regions via is_empty_set), but without instantiating the full product. The DFS
prunes infeasible partial assignments via the same joint LP that backs
Star.is_empty_set, so survivor SETS must be identical.

The reference oracle below reproduces the old propagate_exact_if_layer inner
body verbatim, so equality against it is the equivalence guarantee.
"""
from __future__ import annotations

import importlib.util
import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "snn_decomp"))

from temporal_convsnn_prototype import (
    FiringTimePattern,
    SpikingStarSet,
)
from temporal_convsnn_prototype.pattern_enumeration import (
    enumerate_jointly_feasible_patterns,
    feasible_spike_times_from_star_currents,
)


def _load_star_class():
    spec = importlib.util.spec_from_file_location(
        "star_module_joint_feasibility",
        ROOT / "src" / "snn_decomp" / "sets" / "star.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Star


Star = _load_star_class()


def _reference_survivors(base_star, current_stars, feasible_times, layer_shape, T, threshold):
    """Old naive path: full product, refine each, keep non-empty regions."""
    patterns = tuple(
        FiringTimePattern(
            torch.tensor(assignment, dtype=torch.long).reshape(layer_shape),
            time_horizon=T,
        )
        for assignment in product(*feasible_times)
    )
    branched = SpikingStarSet.from_fixed_if_patterns(
        input_star=base_star,
        current_stars=tuple(current_stars),
        patterns=patterns,
        threshold=threshold,
    )
    return {
        tuple(region.pattern.firing_times.tolist())
        for region in branched.pattern_regions
        if not region.refined_star.is_empty_set()
    }


def _dfs_survivor_set(base_star, current_stars, feasible_times, layer_shape, T, threshold):
    result = enumerate_jointly_feasible_patterns(
        current_stars=tuple(current_stars),
        base_star=base_star,
        feasible_times=feasible_times,
        layer_shape=layer_shape,
        time_horizon=T,
        threshold=threshold,
    )
    return {tuple(p.firing_times.tolist()) for p in result.patterns}


# ---------------------------------------------------------------------------
# Case A: pure box, two neurons whose threshold conditions leave a gap.
#   neuron0 current = 0.6 + α   -> fires (cum>=1) iff α >= 0.4
#   neuron1 current = 0.4 + α   -> fires (cum>=1) iff α >= 0.6
#   α ∈ [0, 1], T=1, threshold=1.0
# Product = {(0,0),(0,1),(1,0),(1,1)} (1 == no-spike sentinel).
#   (1,0) needs α<=0.4 AND α>=0.6 -> EMPTY (gap (0.4,0.6)) -> pruned.
# ---------------------------------------------------------------------------

def _build_case_a():
    box = Star.from_bounds(lb=np.array([0.0]), ub=np.array([1.0]))
    base_star = Star(
        V=np.zeros((2, 2)), C=box.C, d=box.d, pred_lb=box.pred_lb, pred_ub=box.pred_ub
    )
    cur0 = Star(
        V=np.array([[0.6, 1.0], [0.4, 1.0]]),
        C=box.C, d=box.d, pred_lb=box.pred_lb, pred_ub=box.pred_ub,
    )
    return base_star, (cur0,), (2,), 1, 1.0


def test_dfs_matches_reference_pure_box_with_gap_prune():
    base_star, current_stars, shape, T, thr = _build_case_a()
    feasible = feasible_spike_times_from_star_currents(
        current_stars=current_stars, layer_shape=shape, time_horizon=T, threshold=thr
    )
    dfs = _dfs_survivor_set(base_star, current_stars, feasible, shape, T, thr)
    ref = _reference_survivors(base_star, current_stars, feasible, shape, T, thr)
    assert dfs == ref


def test_dfs_actually_prunes_in_pure_box_case():
    base_star, current_stars, shape, T, thr = _build_case_a()
    feasible = feasible_spike_times_from_star_currents(
        current_stars=current_stars, layer_shape=shape, time_horizon=T, threshold=thr
    )
    product_count = 1
    for opts in feasible:
        product_count *= len(opts)
    dfs = _dfs_survivor_set(base_star, current_stars, feasible, shape, T, thr)
    assert len(dfs) < product_count, "expected at least one combo pruned as infeasible"
    assert (1, 0) not in dfs, "the gap-contradictory pattern must be pruned"


# ---------------------------------------------------------------------------
# Case B: coupling constraint α1 + α2 <= 1 couples two otherwise-independent neurons.
#   neuron0 current = 0.4 + 0.9*α1 -> fires iff α1 >= 2/3
#   neuron1 current = 0.4 + 0.9*α2 -> fires iff α2 >= 2/3
#   α1,α2 ∈ [0,1], T=1, threshold=1.0
#   (0,0) [both fire] needs α1,α2 >= 2/3 -> sum >= 4/3 > 1 -> violates coupling -> pruned.
# ---------------------------------------------------------------------------

def _build_case_b():
    box = Star.from_bounds(lb=np.array([0.0, 0.0]), ub=np.array([1.0, 1.0]))
    C = np.vstack([box.C, np.array([[1.0, 1.0]])])
    d = np.concatenate([box.d, np.array([1.0])])
    base_star = Star(
        V=np.zeros((2, 3)), C=C, d=d, pred_lb=box.pred_lb, pred_ub=box.pred_ub
    )
    cur0 = Star(
        V=np.array([[0.4, 0.9, 0.0], [0.4, 0.0, 0.9]]),
        C=C, d=d, pred_lb=box.pred_lb, pred_ub=box.pred_ub,
    )
    return base_star, (cur0,), (2,), 1, 1.0


def test_dfs_matches_reference_with_coupling_constraint():
    base_star, current_stars, shape, T, thr = _build_case_b()
    feasible = feasible_spike_times_from_star_currents(
        current_stars=current_stars, layer_shape=shape, time_horizon=T, threshold=thr
    )
    dfs = _dfs_survivor_set(base_star, current_stars, feasible, shape, T, thr)
    ref = _reference_survivors(base_star, current_stars, feasible, shape, T, thr)
    assert dfs == ref


def test_dfs_prunes_coupling_violating_pattern():
    base_star, current_stars, shape, T, thr = _build_case_b()
    feasible = feasible_spike_times_from_star_currents(
        current_stars=current_stars, layer_shape=shape, time_horizon=T, threshold=thr
    )
    dfs = _dfs_survivor_set(base_star, current_stars, feasible, shape, T, thr)
    assert (0, 0) not in dfs, "both-fire pattern violates α1+α2<=1 and must be pruned"
    assert (1, 1) in dfs and (0, 1) in dfs and (1, 0) in dfs


# ---------------------------------------------------------------------------
# Scaling: N neurons sharing ONE predicate, monotone thresholds. The naive
# product is 2**N (astronomical) but the jointly-feasible set is the monotone
# staircase of size N+1. This is the sub-combinatorial structure RQ1 exploits;
# it must complete fast without instantiating 2**N candidates. (No torchvision
# / MNIST needed, so it runs in any environment.)
# ---------------------------------------------------------------------------

def test_dfs_is_subcombinatorial_on_shared_predicate_monotone_case():
    import time

    N = 40
    box = Star.from_bounds(lb=np.array([0.0]), ub=np.array([1.0]))
    # neuron i current = c_i + α, fires (cum>=1) iff α >= θ_i = 1 - c_i,
    # with θ_i = (i+1)/(N+1) distinct in (0,1).
    centers = np.array([1.0 - (i + 1) / (N + 1) for i in range(N)], dtype=np.float64)
    cur_v = np.column_stack([centers, np.ones(N)])
    base_star = Star(
        V=np.zeros((N, 2)), C=box.C, d=box.d, pred_lb=box.pred_lb, pred_ub=box.pred_ub
    )
    cur0 = Star(V=cur_v, C=box.C, d=box.d, pred_lb=box.pred_lb, pred_ub=box.pred_ub)

    feasible = feasible_spike_times_from_star_currents(
        current_stars=(cur0,), layer_shape=(N,), time_horizon=1, threshold=1.0
    )
    product_count = 1
    for opts in feasible:
        product_count *= len(opts)
    assert product_count == 2 ** N  # every neuron ambiguous

    start = time.perf_counter()
    result = enumerate_jointly_feasible_patterns(
        current_stars=(cur0,),
        base_star=base_star,
        feasible_times=feasible,
        layer_shape=(N,),
        time_horizon=1,
        threshold=1.0,
    )
    elapsed = time.perf_counter() - start

    assert len(result.patterns) == N + 1, "monotone staircase => exactly N+1 jointly-feasible patterns"
    assert elapsed < 10.0, f"DFS should be fast; took {elapsed:.1f}s"


def test_dfs_result_exposes_lp_node_counts():
    """The DFS must report LP solves and pruned nodes for the Step 3 paper table."""
    base_star, current_stars, shape, T, thr = _build_case_b()
    feasible = feasible_spike_times_from_star_currents(
        current_stars=current_stars, layer_shape=shape, time_horizon=T, threshold=thr
    )
    result = enumerate_jointly_feasible_patterns(
        current_stars=current_stars,
        base_star=base_star,
        feasible_times=feasible,
        layer_shape=shape,
        time_horizon=T,
        threshold=thr,
    )
    survivors = {tuple(p.firing_times.tolist()) for p in result.patterns}
    assert (0, 0) not in survivors  # behavior unchanged
    assert result.lp_node_count > 0, "every DFS does at least the root feasibility LP"
    assert result.pruned_node_count >= 1, "case B prunes the coupling-violating combo"


def test_dfs_lp_node_count_is_subcombinatorial_at_scale():
    """LP solves must scale polynomially, not as the 2**N product."""
    N = 40
    box = Star.from_bounds(lb=np.array([0.0]), ub=np.array([1.0]))
    centers = np.array([1.0 - (i + 1) / (N + 1) for i in range(N)], dtype=np.float64)
    cur0 = Star(
        V=np.column_stack([centers, np.ones(N)]),
        C=box.C, d=box.d, pred_lb=box.pred_lb, pred_ub=box.pred_ub,
    )
    base_star = Star(
        V=np.zeros((N, 2)), C=box.C, d=box.d, pred_lb=box.pred_lb, pred_ub=box.pred_ub
    )
    feasible = feasible_spike_times_from_star_currents(
        current_stars=(cur0,), layer_shape=(N,), time_horizon=1, threshold=1.0
    )
    result = enumerate_jointly_feasible_patterns(
        current_stars=(cur0,),
        base_star=base_star,
        feasible_times=feasible,
        layer_shape=(N,),
        time_horizon=1,
        threshold=1.0,
    )
    assert result.lp_node_count < 50 * N, "LP solves must be polynomial, not exponential"
