"""No-reset triangle relaxation of an F2F SNN, with latency case splitting.

``build_symbolic_relaxation_lp`` encodes the whole network over the perturbed
input set as one linear program: binary-valued spike indicators relaxed to
``[0, 1]``, at-most-once (AMO) constraints per neuron, and a two-sided
"first fire" triangle relaxation of ``t* = min{t : V_NR[i, t] >= theta}`` built
on the no-reset membrane potential.  Bounds on each potential come from
AMO-aware interval arithmetic (or from LPs with ``tight_bounds=True``), and the
spiking range of a layer tightens the next layer's bounds.

``build_symbolic_relaxation_lp_split`` refines that relaxation by case-splitting
on input-pixel latencies: each cell of the split is a separate LP, and a cell in
which every perturbed pixel is pinned is simulated exactly instead.  Merging the
per-cell bounds keeps the result a sound outer approximation at every depth.

Moved verbatim out of ``experiments/ftf_mlp_benchmark.py`` so the experiments
and the installable verifier share one implementation.
"""

from __future__ import annotations

import multiprocessing
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import torch

from .encoding import (
    feasible_latencies,
    latency_from_values,
    make_bounds,
    select_pixels,
    spike_train_from_latencies,
)
from .lp import _linear_interval, _prepare_lp_matrices, _solve_bound, _solve_bound_prepared
from .model import F2FMLP

_SPLIT_WORKER = {}


def _init_symbolic_split_worker(config, state_dict, image_flat, epsilon, k,
                                num_steps, keys, indices, base_lat,
                                tight_bounds, label, cert_only):
    torch.set_num_threads(1)
    model = F2FMLP(**config)
    model.load_state_dict(state_dict)
    model.eval()
    _SPLIT_WORKER.clear()
    _SPLIT_WORKER.update({
        "model": model,
        "image_flat": image_flat,
        "epsilon": epsilon,
        "k": k,
        "num_steps": num_steps,
        "keys": keys,
        "indices": set(int(i) for i in indices),
        "pixel_indices": np.asarray(indices, dtype=int),
        "base_lat": base_lat,
        "tight_bounds": tight_bounds,
        "label": label,
        "cert_only": cert_only,
    })


def _solve_symbolic_split_worker(combo):
    cfg = _SPLIT_WORKER
    keys = cfg["keys"]
    fixed = {keys[j]: combo[j] for j in range(len(keys))} if keys else {}
    label = cfg["label"]
    if len(fixed) == len(cfg["indices"]):
        lats = cfg["base_lat"].copy()
        for pix, lat in fixed.items():
            lats[pix] = lat
        st = spike_train_from_latencies(lats, cfg["num_steps"])
        score, _, _ = cfg["model"].simulate_with_patterns(st)
        score_arr = np.array(score, dtype=np.float64)
        gap_joint = None
        if label is not None:
            gap_joint = np.full(len(score_arr), np.inf, dtype=np.float64)
            for c in range(len(score_arr)):
                if c != label:
                    gap_joint[c] = float(score_arr[label] - score_arr[c])
        return {
            "lb": score_arr,
            "ub": score_arr,
            "gap_joint": gap_joint,
            "n_lp_variables": 0,
            "n_lp_constraints": 0,
            "invalid_subproblem": False,
        }
    return build_symbolic_relaxation_lp(
        cfg["model"], cfg["image_flat"], cfg["epsilon"], cfg["k"], cfg["num_steps"],
        tight_bounds=cfg["tight_bounds"], fixed_latencies=fixed, label=label,
        cert_only=cfg["cert_only"], pixel_indices=cfg["pixel_indices"],
    )


def order_split_indices(model, indices: np.ndarray, lb_x: np.ndarray, ub_x: np.ndarray,
                        num_steps: int, strategy: str = "selected") -> np.ndarray:
    if strategy == "selected":
        return indices
    W1 = model._linears[0].weight.detach().cpu().numpy()
    influence = np.sum(np.abs(W1[:, indices]), axis=0)
    choice_counts = np.array([
        len(feasible_latencies(float(lb_x[p]), float(ub_x[p]), num_steps))
        for p in indices
    ], dtype=np.float64)
    if strategy == "influence":
        scores = influence
    elif strategy == "choice-influence":
        scores = influence * np.maximum(choice_counts - 1.0, 0.0)
    else:
        raise ValueError(f"Unsupported split strategy: {strategy}")
    return indices[np.argsort(scores)[::-1]]


def build_symbolic_relaxation_lp(model, image_flat: np.ndarray, epsilon: float,
                                 k: int, num_steps: int,
                                 tight_bounds: bool = False,
                                 fixed_latencies: dict[int, int] | None = None,
                                 label: int | None = None,
                                 cert_only: bool = False,
                                 pixel_indices: np.ndarray | None = None):
    """Build a no-reset triangle-relaxed LP for the F2F MLP at one input set.

    fixed_latencies: optional dict {pixel_idx: latency} that pins specific pixels
    to a single latency (used for case splitting).
    label: if given, also compute joint-LP gaps min(score[label] - score[c']) per c'.
    """
    # Generalized: N linear+LIF layers with a per-layer beta/threshold.
    Ws = [lin.weight.detach().cpu().numpy() for lin in model._linears]
    bs = [lin.bias.detach().cpu().numpy() for lin in model._linears]
    betas = [float(lif.beta.item() if hasattr(lif.beta, "item") else lif.beta)
             for lif in model._lifs]
    thetas = [float(lif.threshold.item() if hasattr(lif.threshold, "item")
                    else lif.threshold) for lif in model._lifs]
    n_layers = len(Ws)
    sizes = [Ws[0].shape[1]] + [W.shape[0] for W in Ws]   # [input, layer1, ..., output]
    num_classes = sizes[-1]

    indices = (
        np.asarray(pixel_indices, dtype=int)
        if pixel_indices is not None else select_pixels(image_flat, k)
    )
    lb_x, ub_x = make_bounds(image_flat, indices, epsilon)
    base_lat = latency_from_values(torch.from_numpy(image_flat).float(), num_steps).numpy()

    p_vars: dict[tuple[int, int], int] = {}
    fixed_input = np.zeros((num_steps, image_flat.shape[0]), dtype=np.float64)
    A_ub: list[np.ndarray] = []
    b_ub: list[float] = []
    A_eq: list[np.ndarray] = []
    b_eq: list[float] = []
    bounds: list[tuple[float, float]] = []

    selected = set(int(i) for i in indices)
    for pix, latency in enumerate(base_lat):
        if pix not in selected and latency < num_steps:
            fixed_input[int(latency), pix] = 1.0

    if fixed_latencies is None:
        fixed_latencies = {}

    for pix in indices:
        if int(pix) in fixed_latencies:
            t_fix = fixed_latencies[int(pix)]
            if t_fix < num_steps:
                fixed_input[t_fix, pix] = 1.0
            continue  # treat as fixed; no p_var needed
        choices = feasible_latencies(float(lb_x[pix]), float(ub_x[pix]), num_steps)
        finite_choices = [t for t in choices if t < num_steps]
        silent_feasible = num_steps in choices

        if len(finite_choices) == 1 and not silent_feasible:
            fixed_input[finite_choices[0], pix] = 1.0
            continue

        pix_var_ids = []
        for t in finite_choices:
            p_vars[(int(pix), int(t))] = len(bounds)
            pix_var_ids.append(len(bounds))
            bounds.append((0.0, 1.0))

        if pix_var_ids:
            row = np.zeros(len(bounds), dtype=np.float64)
            row[pix_var_ids] = 1.0
            if silent_feasible:
                A_ub.append(row.copy())
                b_ub.append(1.0)
            else:
                A_eq.append(row.copy())
                b_eq.append(1.0)

    n_input_vars = len(bounds)
    layer_offset = []
    off = n_input_vars
    for _l in range(n_layers):
        layer_offset.append(off)
        off += sizes[_l + 1] * num_steps
    n_vars = off
    bounds.extend([(0.0, 1.0)] * (sum(sizes[1:]) * num_steps))

    def pad_rows(rows: list[np.ndarray]) -> list[np.ndarray]:
        padded = []
        for row in rows:
            if row.shape[0] == n_vars:
                padded.append(row)
            else:
                full = np.zeros(n_vars, dtype=np.float64)
                full[:row.shape[0]] = row
                padded.append(full)
        return padded

    A_ub = pad_rows(A_ub)
    A_eq = pad_rows(A_eq)

    def s_var(layer: int, i: int, t: int) -> int:
        return layer_offset[layer] + i * num_steps + t

    def add_amo(layer: int, size: int):
        for i in range(size):
            row = np.zeros(n_vars, dtype=np.float64)
            for t in range(num_steps):
                row[s_var(layer, i, t)] = 1.0
            A_ub.append(row)
            b_ub.append(1.0)

    for _l in range(n_layers):
        add_amo(_l, sizes[_l + 1])

    # Layer-0 synaptic current from the encoded input pixels.
    in_current_c = Ws[0] @ fixed_input.T + bs[0][:, None]
    in_current_rows = np.zeros((sizes[1], num_steps, n_vars), dtype=np.float64)
    for (pix, t), var_idx in p_vars.items():
        in_current_rows[:, t, var_idx] = Ws[0][:, pix]

    # Precompute pixel choice groupings for AMO-aware bounds
    pix_to_choices: dict[int, list[tuple[int, int]]] = {}  # pix -> [(tau, var_idx)]
    for (pix, tau), var_idx in p_vars.items():
        pix_to_choices.setdefault(int(pix), []).append((int(tau), var_idx))

    def add_first_fire_relaxation(var_idx: int, u_center: float, u_row: np.ndarray,
                                  previous_vars: list[int], theta: float,
                                  u_lb_amo: float | None = None,
                                  u_ub_amo: float | None = None):
        if tight_bounds:
            u_lb = u_center + _solve_bound(u_row, A_ub, b_ub, A_eq, b_eq, bounds)
            u_ub = u_center + _solve_bound(
                u_row, A_ub, b_ub, A_eq, b_eq, bounds, maximize=True
            )
        elif u_lb_amo is not None:
            u_lb, u_ub = u_lb_amo, u_ub_amo
        else:
            u_lb, u_ub = _linear_interval(u_center, u_row, bounds)
        if u_ub < theta:
            row = np.zeros(n_vars, dtype=np.float64)
            row[var_idx] = 1.0
            A_ub.append(row)
            b_ub.append(0.0)
            return

        upper_denom = theta - u_lb
        if upper_denom > 1e-10:
            row = -u_row.copy()
            row[var_idx] += upper_denom
            A_ub.append(row)
            b_ub.append(u_center - u_lb)

        lower_denom = u_ub - theta
        if lower_denom > 1e-10:
            row = u_row.copy()
            row[var_idx] -= lower_denom
            for prev in previous_vars:
                row[prev] -= lower_denom
            A_ub.append(row)
            b_ub.append(theta - u_center)

    # ── Per-layer no-reset V_NR relaxation + spiking-range propagation ──────────
    # First-fire: t* = min{t : V_NR[i,t] >= theta}; before it, V[t] = V_NR[t].
    # Each non-terminal layer L tracks, per neuron i:
    #   t_min[L][i] earliest possible first fire (ub_NR >= theta)
    #   t_def[L][i] first definite fire (lb_NR >= theta)
    #   t_max[L][i] latest feasible first fire,
    # which tighten the NEXT layer's bounds via beta^{max(0, t - t_max[prev])}.
    # The terminal (output) layer needs no ranges and is not pinned.
    t_min = [None] * n_layers
    t_max = [None] * n_layers
    t_def = [None] * n_layers
    for layer in range(n_layers):
        W, b = Ws[layer], bs[layer]
        beta, theta = betas[layer], thetas[layer]
        size = sizes[layer + 1]
        terminal = layer == n_layers - 1
        ub_NR = np.full((size, num_steps), -np.inf)
        lb_NR = np.full((size, num_steps), np.inf)

        for i in range(size):
            for t in range(num_steps):
                u_center = 0.0
                u_row = np.zeros(n_vars, dtype=np.float64)
                for tau in range(t + 1):
                    scale = beta ** (t - tau)
                    if layer == 0:
                        u_center += scale * in_current_c[i, tau]
                        u_row += scale * in_current_rows[i, tau]
                    else:
                        u_center += scale * b[i]
                        for j in range(sizes[layer]):
                            u_row[s_var(layer - 1, j, tau)] += scale * W[i, j]

                u_lb_amo = u_center
                u_ub_amo = u_center
                if layer == 0:
                    # AMO over input pixels (each pixel fires at most once)
                    for pix, choices_pix in pix_to_choices.items():
                        at_or_before = [(tau, vid) for (tau, vid) in choices_pix if tau <= t]
                        if not at_or_before:
                            continue
                        max_scale = max(beta ** (t - tau) for (tau, _) in at_or_before)
                        w = W[i, pix]
                        if w >= 0.0:
                            u_ub_amo += w * max_scale
                        else:
                            u_lb_amo += w * max_scale
                else:
                    # AMO over previous-layer neurons, tightened by their spiking range
                    p_min, p_max, p_def = t_min[layer - 1], t_max[layer - 1], t_def[layer - 1]
                    for j in range(sizes[layer]):
                        if p_min[j] > t or p_max[j] < 0:
                            continue
                        if p_def[j] <= t and p_min[j] == p_max[j] == p_def[j]:
                            exact_scale = beta ** (t - p_def[j])
                            u_lb_amo += W[i, j] * exact_scale
                            u_ub_amo += W[i, j] * exact_scale
                            continue
                        latest = min(t, p_max[j])
                        max_scale = beta ** (t - latest)
                        w = W[i, j]
                        if w >= 0.0:
                            u_ub_amo += w * max_scale
                        else:
                            u_lb_amo += w * max_scale

                ub_NR[i, t] = u_ub_amo
                lb_NR[i, t] = u_lb_amo
                add_first_fire_relaxation(
                    s_var(layer, i, t), u_center, u_row,
                    [s_var(layer, i, tau) for tau in range(t)], theta,
                    u_lb_amo=u_lb_amo, u_ub_amo=u_ub_amo,
                )

        tmin = np.full(size, num_steps, dtype=int)
        tmax = np.full(size, -1, dtype=int)
        tdef = np.full(size, num_steps, dtype=int)
        if not terminal:
            for i in range(size):
                for t in range(num_steps):
                    if ub_NR[i, t] >= theta:
                        tmin[i] = t
                        break
                for t in range(num_steps):
                    if lb_NR[i, t] >= theta:
                        tdef[i] = t
                        break
                if tdef[i] < num_steps:
                    tmax[i] = tdef[i]
                elif tmin[i] < num_steps:
                    for t in range(num_steps - 1, -1, -1):
                        if ub_NR[i, t] >= theta:
                            tmax[i] = t
                            break
            # Pin singleton-definite neurons (fire in every feasible input): sigma = 1.
            for i in range(size):
                if tdef[i] < num_steps and tmin[i] == tmax[i] == tdef[i]:
                    row = np.zeros(n_vars, dtype=np.float64)
                    row[s_var(layer, i, tdef[i])] = 1.0
                    A_eq.append(row)
                    b_eq.append(1.0)
        t_min[layer], t_max[layer], t_def[layer] = tmin, tmax, tdef

    last = n_layers - 1
    score_rows = np.zeros((num_classes, n_vars), dtype=np.float64)
    for c in range(num_classes):
        for t in range(num_steps):
            score_rows[c, s_var(last, c, t)] = float(num_steps - t)

    lp_matrices = _prepare_lp_matrices(A_ub, b_ub, A_eq, b_eq)

    # Separate lb/ub per class (for soundness checking)
    t0 = time.perf_counter()
    lb_y = None
    ub_y = None
    if not (cert_only and label is not None):
        lb_y = np.zeros(num_classes, dtype=np.float64)
        ub_y = np.zeros(num_classes, dtype=np.float64)
        for c in range(num_classes):
            lb_y[c] = _solve_bound_prepared(score_rows[c], lp_matrices, bounds)
            ub_y[c] = _solve_bound_prepared(
                score_rows[c], lp_matrices, bounds, maximize=True
            )

    # Pairwise robustness LPs.  A sample is certified only if every competing
    # class has a strictly positive worst-case margin.
    gap_joint = None
    if label is not None:
        gap_joint = np.full(num_classes, np.inf)
        for c_prime in range(num_classes):
            if c_prime == label:
                continue
            joint_obj = score_rows[label] - score_rows[c_prime]
            gap_joint[c_prime] = _solve_bound_prepared(joint_obj, lp_matrices, bounds)

    runtime = time.perf_counter() - t0

    return {
        "lb": lb_y,
        "ub": ub_y,
        "gap_joint": gap_joint,   # min(score[c*] − score[c']) per competing class
        "runtime_s": runtime,
        "n_input_vars": n_input_vars,
        "n_hidden_spike_vars": sum(sizes[1:-1]) * num_steps,
        "n_output_spike_vars": num_classes * num_steps,
        "n_lp_variables": n_vars,
        "n_lp_constraints": len(A_ub) + len(A_eq),
        "t_min_h": (t_min[0].tolist() if t_min[0] is not None else []),
        "t_max_h": (t_max[0].tolist() if t_max[0] is not None else []),
    }


def build_symbolic_relaxation_lp_split(
    model, image_flat: np.ndarray, epsilon: float,
    k: int, num_steps: int,
    split_depth: int = 0,
    label: int | None = None,
    tight_bounds: bool = False,
    parallel_workers: int = 1,
    cert_only: bool = False,
    parallel_backend: str = "thread",
    split_strategy: str = "selected",
    pixel_indices: np.ndarray | None = None,
) -> dict:
    """Triangle LP with case splitting on input latencies.

    split_depth=0 : pure no-reset triangle LP (fastest, loosest)
    split_depth=k : full latency enumeration (= explicit method, tightest)
    split_depth in (0,k): partial splitting — trades LP count for tightness
    """
    indices = (
        np.asarray(pixel_indices, dtype=int)
        if pixel_indices is not None else select_pixels(image_flat, k)
    )
    lb_x, ub_x = make_bounds(image_flat, indices, epsilon)
    num_classes = model._linears[-1].out_features

    ordered_indices = order_split_indices(model, indices, lb_x, ub_x, num_steps, split_strategy)
    split_indices = ordered_indices[:split_depth]
    pix_choices_split = {}
    for pix in split_indices:
        choices = feasible_latencies(float(lb_x[pix]), float(ub_x[pix]), num_steps)
        pix_choices_split[int(pix)] = choices

    from itertools import product as iproduct
    keys = sorted(pix_choices_split)
    combos = list(iproduct(*[pix_choices_split[p] for p in keys])) if keys else [()]

    lb_merged: np.ndarray | None = None
    ub_merged: np.ndarray | None = None
    gap_joint_merged: np.ndarray | None = None
    if label is not None:
        gap_joint_merged = np.full(num_classes, np.inf, dtype=np.float64)
    n_lp_vars_total = 0
    n_lp_constr_total = 0
    invalid_subproblem = False

    base_lat = latency_from_values(torch.from_numpy(image_flat).float(), num_steps).numpy()

    simulate_lock = threading.Lock()

    def solve_combo(combo):
        fixed = {keys[j]: combo[j] for j in range(len(keys))} if keys else {}
        if len(fixed) == len(indices):
            lats = base_lat.copy()
            for pix, lat in fixed.items():
                lats[pix] = lat
            st = spike_train_from_latencies(lats, num_steps)
            with simulate_lock:
                score, _, _ = model.simulate_with_patterns(st)
            score_arr = np.array(score, dtype=np.float64)
            gap_joint = None
            if label is not None and gap_joint_merged is not None:
                gap_joint = np.full(num_classes, np.inf, dtype=np.float64)
                for c in range(len(score_arr)):
                    if c != label:
                        gap = float(score_arr[label] - score_arr[c])
                        gap_joint[c] = min(gap_joint[c], gap)
            return {
                "lb": score_arr,
                "ub": score_arr,
                "gap_joint": gap_joint,
                "n_lp_variables": 0,
                "n_lp_constraints": 0,
                "invalid_subproblem": False,
            }

        return build_symbolic_relaxation_lp(
            model, image_flat, epsilon, k, num_steps,
            tight_bounds=tight_bounds, fixed_latencies=fixed, label=label,
            cert_only=cert_only, pixel_indices=indices,
        )

    if parallel_workers > 1 and len(combos) > 1 and parallel_backend == "process":
        config = {
            "input_size": model._linears[0].in_features,
            "hidden_sizes": [lin.out_features for lin in model._linears[:-1]],
            "num_classes": model._linears[-1].out_features,
            "beta": [float(lif.beta.item() if hasattr(lif.beta, "item") else lif.beta)
                     for lif in model._lifs],
            "threshold": [float(lif.threshold.item() if hasattr(lif.threshold, "item")
                                else lif.threshold) for lif in model._lifs],
            "num_steps": num_steps,
        }
        state_dict = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
        mp_context = multiprocessing.get_context("fork" if os.name == "posix" else "spawn")
        with ProcessPoolExecutor(
            max_workers=int(parallel_workers),
            mp_context=mp_context,
            initializer=_init_symbolic_split_worker,
            initargs=(
                config, state_dict, image_flat, epsilon, k, num_steps, keys, indices,
                base_lat, tight_bounds, label, cert_only,
            ),
        ) as executor:
            combo_results = list(executor.map(_solve_symbolic_split_worker, combos))
    elif parallel_workers > 1 and len(combos) > 1:
        with ThreadPoolExecutor(max_workers=int(parallel_workers)) as executor:
            combo_results = list(executor.map(solve_combo, combos))
    else:
        combo_results = [solve_combo(combo) for combo in combos]

    for r in combo_results:
        # An invalid relaxed subproblem cannot be skipped soundly.  Force the
        # adaptive verifier to split deeper, where full-depth exact simulation
        # handles the same latency cell.
        if r["lb"] is not None and r["ub"] is not None and (
            np.any(np.isinf(r["lb"])) or np.any(np.isinf(r["ub"]))
        ):
            invalid_subproblem = True
            break
        if r["lb"] is not None and r["ub"] is not None:
            if lb_merged is None:
                lb_merged = r["lb"].copy()
                ub_merged = r["ub"].copy()
            else:
                lb_merged = np.minimum(lb_merged, r["lb"])
                ub_merged = np.maximum(ub_merged, r["ub"])
        if label is not None and gap_joint_merged is not None and r.get("gap_joint") is not None:
            gap_joint_merged = np.minimum(gap_joint_merged, r["gap_joint"])
        n_lp_vars_total += r["n_lp_variables"]
        n_lp_constr_total += r["n_lp_constraints"]

    return {
        "lb": None if invalid_subproblem else lb_merged,
        "ub": None if invalid_subproblem else ub_merged,
        "gap_joint": gap_joint_merged,
        "n_cases": len(combos),
        "invalid_subproblem": invalid_subproblem,
        "n_lp_variables": n_lp_vars_total,
        "n_lp_constraints": n_lp_constr_total,
        "n_input_vars": 0,
        "n_hidden_spike_vars": 0,
        "n_output_spike_vars": 0,
        "runtime_s": 0.0,
    }


def _gap_from_result(result, label):
    """Extract the tightest gap from an LP result dict."""
    gap_joint = result.get("gap_joint")
    if gap_joint is not None:
        competitors = [c for c in range(len(gap_joint)) if c != label]
        if competitors and np.all(np.isfinite(gap_joint[competitors])):
            return float(np.min(gap_joint[competitors]))
    lb_y = result["lb"]
    ub_y = result["ub"]
    if lb_y is None or ub_y is None:
        return float("-inf")
    return float(lb_y[label] - np.max(np.delete(ub_y, label)))
