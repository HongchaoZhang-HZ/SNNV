"""Equivalence tests for prefilter="box_sound" vs prefilter="lp_exact".

Two properties are verified on a case designed so that box gives strictly
MORE per-neuron candidate spike times than LP (i.e., box_candidate_count >
lp_candidate_count) while the jointly-feasible survivors remain identical:

  1. box_candidates ⊇ lp_candidates  (soundness invariant)
  2. set(box_survivors) == set(lp_survivors)  (equivalence under DFS pruning)

Case construction
-----------------
2 neurons, T=2 timesteps, threshold=1.0, 2 predicates α₁,α₂.

Predicate domain: α₁,α₂ ∈ [0, 1] with COUPLING constraint α₁+α₂ ≤ 0.8.

Current at each timestep (same for t=0 and t=1):
  neuron 0: 0.3 + 0.6*α₁ + 0.6*α₂
  neuron 1: 0.8 (constant, no predicate dependence)

Per-neuron analysis:
  neuron 0 at t=0:
    box upper = 0.3 + 0.6 + 0.6 = 1.5 ≥ 1.0  → box: can spike
    LP  upper = 0.3 + 0.6*0.8   = 0.78 < 1.0  → LP:  cannot spike  ← divergence
  neuron 0 at t=1 (cumulative):
    both: upper ≥ 1.0, lower < 1.0  → can spike, not certain  → t=1 and T added
  neuron 1 at t=1 (cumulative = 1.6):
    lower = 1.6 ≥ 1.0  → definitely fires  → only t=1, T excluded

Per-neuron feasible times:
  box: neuron 0 = {0,1,T},  neuron 1 = {1}   product = 3
  LP:  neuron 0 = {1,T},    neuron 1 = {1}   product = 2

Candidate patterns:
  box: (0,1), (1,1), (T,1)
  LP:          (1,1), (T,1)

Joint feasibility (DFS exact LP):
  (0,1): requires α₁+α₂ ≥ 7/6 > 0.8  → INFEASIBLE (pruned from box candidates)
  (1,1): requires 1/3 ≤ α₁+α₂ ≤ 0.8  → FEASIBLE
  (T,1): requires α₁+α₂ < 1/3         → FEASIBLE

Survivors (both modes): {(1,1), (T,1)} = {(1,1), (2,1)}
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "snn_decomp"))

from temporal_convsnn_prototype import (
    FiringTimePattern,
    SpikingStarSet,
    propagate_exact_if_layer,
)
from temporal_convsnn_prototype.pattern_enumeration import (
    feasible_spike_times_from_star_currents,
)


def _load_star_class():
    spec = importlib.util.spec_from_file_location(
        "star_module_prefilter_equiv",
        ROOT / "src" / "snn_decomp" / "sets" / "star.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Star


Star = _load_star_class()

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

# Predicate domain: α₁,α₂ ∈ [0,1] with coupling constraint α₁+α₂ ≤ 0.8
_C = np.array([[1.0, 1.0]])
_d = np.array([0.8])
_pred_lb = np.array([0.0, 0.0])
_pred_ub = np.array([1.0, 1.0])

# V[:,0] = center, V[:,1:] = generators (per predicate)
# neuron 0: current = 0.3 + 0.6*α₁ + 0.6*α₂
# neuron 1: current = 0.8  (constant)
_V_curr = np.array([
    [0.3, 0.6, 0.6],
    [0.8, 0.0, 0.0],
])
_T = 2
_THRESHOLD = 1.0
_LAYER_SHAPE = (2,)


def _make_current_star():
    return Star(V=_V_curr, C=_C, d=_d, pred_lb=_pred_lb, pred_ub=_pred_ub)


def _make_base_star():
    # V doesn't affect feasibility checks (only C/d/pred_lb/pred_ub do),
    # but shape must match: (num_neurons, 1 + num_predicates).
    return Star(
        V=np.zeros((2, 3)),
        C=_C, d=_d, pred_lb=_pred_lb, pred_ub=_pred_ub,
    )


def _pattern_set(result) -> set[tuple[int, ...]]:
    return {
        tuple(r.pattern.firing_times.tolist())
        for r in result.output_set.pattern_regions
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_box_per_neuron_feasible_times_is_superset_of_lp():
    """box_sound must never exclude a time that lp_exact considers feasible."""
    current_star = _make_current_star()
    current_stars = (current_star, current_star)

    box_times = feasible_spike_times_from_star_currents(
        current_stars=current_stars,
        layer_shape=_LAYER_SHAPE,
        time_horizon=_T,
        threshold=_THRESHOLD,
        prefilter="box_sound",
    )
    lp_times = feasible_spike_times_from_star_currents(
        current_stars=current_stars,
        layer_shape=_LAYER_SHAPE,
        time_horizon=_T,
        threshold=_THRESHOLD,
        prefilter="lp_exact",
    )

    for i, (box_t, lp_t) in enumerate(zip(box_times, lp_times)):
        assert set(lp_t).issubset(set(box_t)), (
            f"neuron {i}: LP feasible times {set(lp_t)} not a subset of "
            f"box feasible times {set(box_t)} — box violated soundness"
        )


def test_box_per_neuron_is_strictly_wider_for_this_case():
    """This specific case must exercise the 'box gives extra candidates' path.

    If this assertion fails the coupling constraint is not tight enough and
    the equivalence test below would trivially pass without real coverage.
    """
    current_star = _make_current_star()
    current_stars = (current_star, current_star)

    box_times = feasible_spike_times_from_star_currents(
        current_stars=current_stars,
        layer_shape=_LAYER_SHAPE,
        time_horizon=_T,
        threshold=_THRESHOLD,
        prefilter="box_sound",
    )
    lp_times = feasible_spike_times_from_star_currents(
        current_stars=current_stars,
        layer_shape=_LAYER_SHAPE,
        time_horizon=_T,
        threshold=_THRESHOLD,
        prefilter="lp_exact",
    )

    box_product = 1
    lp_product = 1
    for box_t, lp_t in zip(box_times, lp_times):
        box_product *= len(box_t)
        lp_product  *= len(lp_t)

    assert box_product > lp_product, (
        f"Expected box candidate count ({box_product}) > LP candidate count "
        f"({lp_product}); case is trivial and does not test the pruning path"
    )


def test_surviving_patterns_are_identical_across_prefilters():
    """After joint-feasibility DFS, box_sound and lp_exact must agree on survivors."""
    current_star = _make_current_star()
    base_star = _make_base_star()
    prior = SpikingStarSet(
        input_star=base_star,
        patterns=(FiringTimePattern(torch.tensor([0, 0]), time_horizon=_T),),
    )

    result_box = propagate_exact_if_layer(
        spiking_star=prior,
        current_stars_by_pattern=((current_star, current_star),),
        layer_shape=_LAYER_SHAPE,
        time_horizon=_T,
        threshold=_THRESHOLD,
        prefilter="box_sound",
    )
    result_lp = propagate_exact_if_layer(
        spiking_star=prior,
        current_stars_by_pattern=((current_star, current_star),),
        layer_shape=_LAYER_SHAPE,
        time_horizon=_T,
        threshold=_THRESHOLD,
        prefilter="lp_exact",
    )

    assert _pattern_set(result_box) == _pattern_set(result_lp), (
        f"Survivors differ:\n  box={_pattern_set(result_box)}\n  lp={_pattern_set(result_lp)}"
    )
    # Confirm box had strictly more candidates (the pruning path was actually taken)
    assert (
        result_box.stats.total_candidate_pattern_count
        > result_lp.stats.total_candidate_pattern_count
    ), (
        "box_sound should have produced more candidates than lp_exact for this case"
    )
