"""Foreground-fraction frontier experiment (ATVA rebuttal).

Keep the number of perturbed MNIST pixels fixed at k=20 and vary the mix of
light/foreground versus dark/background pixels (19D+1L, 17D+3L, 15D+5L,
10D+10L, optionally 0D+20L). For every setting, run three methods on the SAME
pixel set:

  - adaptive:   pruned adaptive latency-splitting search with certified-prefix
                pruning (drives the same level loop as
                adaptive_deep_cert_search.py)
  - full_depth: exact latency-cell enumeration bounded by a wall-clock timeout
                (re-creates the ``full_depth_exact_bounded`` method recorded in
                experiments/outputs/baselines/dark19_light1/test_run_600s.json)
  - dcs:        Seong-style direct counterexample search with the same timeout
                (replicates solve_seong_dcs from run_smt_baselines.py, which is
                not importable here because that module imports z3 at top level)

Soundness rule: a timed-out full_depth/DCS run is UNKNOWN even if every
evaluated cell had positive margin — partial enumeration is not a certificate.

Run from the SNNV repository root:
    uv run python experiments/foreground_fraction_frontier.py \
        --settings 19D+1L,17D+3L,15D+5L,10D+10L --epsilon 0.20
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.ftf_mlp_benchmark import (  # noqa: E402
    F2FMLP,
    encode_batch,
    feasible_latencies,
    latency_from_values,
    make_bounds,
    order_split_indices,
    select_pixels,
)
from experiments.adaptive_deep_cert_search import (  # noqa: E402
    _batched,
    _frontier_size,
    _full_frontier,
    _init_worker,
    _solve_batch,
)

ORIG_19D1L_JSON = ROOT / "experiments/outputs/baselines/dark19_light1/test_run_600s.json"
DEFAULT_MODEL = ROOT / "experiments/outputs/baselines/mnist_table1_seed0_model/ftf_mlp_checkpoint.pt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_clean_correct_indices(model, test_ds, *, count: int,
                                 scan_limit: int, num_steps: int) -> list[int]:
    """Select the first ``count`` correctly classified test images."""
    selected: list[int] = []
    for image_idx in range(min(scan_limit, len(test_ds))):
        image, label = test_ds[image_idx]
        spikes = encode_batch(image.unsqueeze(0), num_steps)
        pred = int(model(spikes)[0].argmax().item())
        if pred == int(label):
            selected.append(image_idx)
            if len(selected) == count:
                return selected
    raise RuntimeError(
        f"requested {count} clean-correct images but found {len(selected)} "
        f"within scan_limit={scan_limit}"
    )


# ── Pixel selection ──────────────────────────────────────────────────────────

def select_mixed_dark_light_pixels(model, image_flat: np.ndarray, n_dark: int,
                                   n_light: int, *,
                                   background_threshold: float = 0.0,
                                   rng: np.random.Generator | None = None) -> np.ndarray:
    """Mixed dark/light pixel selector.

    Deterministic mode (rng=None):
      Light pixels: the n_light brightest non-background pixels (same rule as
      the Table 2 top-k selector, ``select_pixels``).
      Dark pixels: background pixels (x <= background_threshold) with the
      largest first-layer influence sum(|W1[:, i]|); ties broken by index.
    Randomized mode (rng given): lights drawn uniformly from non-background
      pixels and darks uniformly from background pixels, without replacement.
    """
    non_bg = np.where(image_flat > background_threshold)[0]
    if rng is not None:
        if len(non_bg) < n_light:
            raise RuntimeError(f"Only {len(non_bg)} light candidates for n_light={n_light}")
        light = np.sort(rng.choice(non_bg, size=n_light, replace=False)).astype(int) \
            if n_light > 0 else np.empty(0, dtype=int)
    else:
        light = np.sort(select_pixels(image_flat, n_light)).astype(int) if n_light > 0 \
            else np.empty(0, dtype=int)
    if len(light) != n_light:
        raise RuntimeError(f"Requested {n_light} light pixels, got {len(light)}")

    dark = np.empty(0, dtype=int)
    if n_dark > 0:
        candidates = np.where(image_flat <= background_threshold)[0]
        candidates = np.setdiff1d(candidates, light)
        if len(candidates) < n_dark:
            raise RuntimeError(f"Only {len(candidates)} dark candidates for n_dark={n_dark}")
        if rng is not None:
            dark = np.sort(rng.choice(candidates, size=n_dark, replace=False)).astype(int)
        else:
            W1 = model._linears[0].weight.detach().cpu().numpy()
            influence = np.sum(np.abs(W1[:, candidates]), axis=0)
            order = np.lexsort((candidates, -influence))  # influence desc, index asc
            dark = candidates[order[:n_dark]].astype(int)

    indices = np.concatenate([dark, light]).astype(int)
    assert len(set(indices.tolist())) == n_dark + n_light, "duplicate pixels selected"
    return indices


def build_pixel_metadata(image_flat, indices, lb, ub, num_steps, dark_set):
    meta = []
    for pix in indices:
        n_feas = len(feasible_latencies(float(lb[pix]), float(ub[pix]), num_steps))
        meta.append({
            "index": int(pix),
            "x": float(image_flat[pix]),
            "type": "dark" if int(pix) in dark_set else "light",
            "n_feasible_latencies": int(n_feas),
        })
    return meta


# ── Exact numpy simulation (copied from run_smt_baselines.py:72-98, which is
#    not importable without z3) ────────────────────────────────────────────────

def simulate_scores_np(W1, b1, W2, b2, latencies, *, beta, threshold, num_steps):
    hidden_size = W1.shape[0]
    num_classes = W2.shape[0]
    mem1 = np.zeros(hidden_size, dtype=np.float64)
    mem2 = np.zeros(num_classes, dtype=np.float64)
    fired1 = np.zeros(hidden_size, dtype=bool)
    fired2 = np.zeros(num_classes, dtype=bool)
    scores = np.zeros(num_classes, dtype=np.float64)
    for t in range(num_steps):
        x_t = (latencies == t).astype(np.float64)
        cur1 = W1 @ x_t + b1
        reset1 = mem1 > threshold
        mem1 = beta * mem1 + cur1 - reset1.astype(np.float64) * threshold
        raw1 = mem1 > threshold
        spk1 = raw1 & ~fired1
        fired1 |= spk1
        cur2 = W2 @ spk1.astype(np.float64) + b2
        reset2 = mem2 > threshold
        mem2 = beta * mem2 + cur2 - reset2.astype(np.float64) * threshold
        raw2 = mem2 > threshold
        spk2 = raw2 & ~fired2
        fired2 |= spk2
        scores += float(num_steps - t) * spk2.astype(np.float64)
    return scores


# ── Bounded explicit enumeration (full-depth) ────────────────────────────────

def full_depth_exact_bounded(np_weights, base_lat, indices, choices, label, *,
                             beta, threshold, num_steps, timeout_s,
                             total_cells: int):
    W1, b1, W2, b2 = np_weights
    t0 = time.perf_counter()
    evaluated = 0
    min_margin = float("inf")
    witness = None
    lat = base_lat.copy()
    timed_out = False
    for combo in itertools.product(*choices):
        if time.perf_counter() - t0 > timeout_s:
            timed_out = True
            break
        lat[indices] = np.asarray(combo, dtype=np.int64)
        scores = simulate_scores_np(W1, b1, W2, b2, lat, beta=beta,
                                    threshold=threshold, num_steps=num_steps)
        evaluated += 1
        margin = float(scores[label] - np.max(np.delete(scores, label)))
        min_margin = min(min_margin, margin)
        if margin <= 0.0:
            witness = {
                "latencies": {str(int(p)): int(v) for p, v in zip(indices, combo)},
                "scores": [float(v) for v in scores],
                "margin": margin,
            }
            break
    runtime = time.perf_counter() - t0
    if witness is not None:
        conclusion = "not_robust"
        delta = min_margin
    elif timed_out:
        conclusion = "unknown"  # partial enumeration is not a certificate
        delta = None
    else:
        conclusion = "certified" if min_margin > 0.0 else "unknown"
        delta = min_margin
    return {
        "conclusion": conclusion,
        "time_sec": runtime,
        "evaluated_cells": int(evaluated),
        "total_cells": int(total_cells),
        "coverage_pct": 100.0 * evaluated / max(1, total_cells),
        "delta": delta,
        "min_margin_seen": (None if evaluated == 0 else float(min_margin)),
        "witness": witness,
    }


# ── DCS (replicates solve_seong_dcs, run_smt_baselines.py:295-349) ───────────

def dcs_bounded(np_weights, base_lat, indices, choices, label, *,
                beta, threshold, num_steps, timeout_s, total_cells: int):
    W1, b1, W2, b2 = np_weights
    t0 = time.perf_counter()
    evaluated = 0
    witness = None
    selected = [int(p) for p in indices]

    def dfs(depth: int, latencies: np.ndarray) -> bool:
        nonlocal evaluated, witness
        if time.perf_counter() - t0 > timeout_s:
            return False
        if depth == len(selected):
            evaluated += 1
            scores = simulate_scores_np(W1, b1, W2, b2, latencies, beta=beta,
                                        threshold=threshold, num_steps=num_steps)
            best_comp = max(scores[c] for c in range(len(scores)) if c != label)
            if best_comp >= scores[label]:
                witness = {
                    "latencies": {str(p): int(latencies[p]) for p in selected},
                    "scores": [float(v) for v in scores],
                }
                return True
            return False
        pix = selected[depth]
        for value in choices[depth]:
            latencies[pix] = value
            if dfs(depth + 1, latencies):
                return True
        return False

    lat = base_lat.copy()
    found = dfs(0, lat)
    runtime = time.perf_counter() - t0
    if found:
        conclusion = "not_robust"
    elif runtime > timeout_s:
        conclusion = "unknown"  # incomplete coverage: not a certificate
    else:
        conclusion = "certified"  # exhaustive coverage with no counterexample
    return {
        "conclusion": conclusion,
        "time_sec": runtime,
        "evaluated_cells": int(evaluated),
        "total_cells": int(total_cells),
        "coverage_pct": 100.0 * evaluated / max(1, total_cells),
        "counterexample_found": bool(found),
        "witness": witness,
    }


# ── Pruned adaptive search (level loop mirrors adaptive_deep_cert_search.py,
#    with per-level certified/unknown min-gap tracking added) ─────────────────

def _run_level(frontier_iter, frontier_size, workers, choices, depth, k):
    mp_context = multiprocessing.get_context("fork" if os.name == "posix" else "spawn")
    batch_size = max(1, min(1024, frontier_size // max(1, workers * 8)))
    solved = 0
    certified_nodes = 0
    cert_min_gap = float("inf")
    unk_min_gap = float("inf")
    unknown_prefixes = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_context) as executor:
        futures = [executor.submit(_solve_batch, batch)
                   for batch in _batched(frontier_iter, batch_size)]
        for future in as_completed(futures):
            for result in future.result():
                solved += 1
                if result["certified"]:
                    certified_nodes += 1
                    cert_min_gap = min(cert_min_gap, result["gap"])
                else:
                    unk_min_gap = min(unk_min_gap, result["gap"])
                    unknown_prefixes.append(tuple(result["prefix"]))
    unknown_nodes = solved - certified_nodes
    if depth == k:
        next_frontier, next_full_depth = [], None
    elif certified_nodes == 0:
        next_frontier, next_full_depth = [], depth + 1
    else:
        next_frontier = [tuple(p + (int(c),)) for p in unknown_prefixes
                         for c in choices[depth]]
        next_full_depth = None
    return {
        "solved": solved,
        "certified_nodes": certified_nodes,
        "unknown_nodes": unknown_nodes,
        "cert_min_gap": cert_min_gap,
        "unknown_min_gap": unk_min_gap,
        "next_frontier": next_frontier,
        "next_full_depth": next_full_depth,
        "unknown_prefixes": unknown_prefixes,
    }


def adaptive_pruned(model, image_flat, epsilon, k, num_steps, indices, label, *,
                    workers, max_depth, timeout_s, split_strategy="choice-influence"):
    lb_x, ub_x = make_bounds(image_flat, indices, epsilon)
    ordered = order_split_indices(model, indices, lb_x, ub_x, num_steps,
                                  split_strategy).astype(int)
    choices = [feasible_latencies(float(lb_x[p]), float(ub_x[p]), num_steps)
               for p in ordered]
    base_lat = latency_from_values(
        torch.from_numpy(image_flat).float(), num_steps).numpy()
    config = {
        "input_size": model._linears[0].in_features,
        "hidden_size": model._linears[0].out_features,
        "num_classes": model._linears[-1].out_features,
        "beta": float(model._lifs[0].beta.item() if hasattr(model._lifs[0].beta, "item")
                      else model._lifs[0].beta),
        "threshold": float(model._lifs[0].threshold.item()
                           if hasattr(model._lifs[0].threshold, "item")
                           else model._lifs[0].threshold),
        "num_steps": num_steps,
    }
    state_dict = {n: t.detach().cpu() for n, t in model.state_dict().items()}
    _init_worker(config, state_dict, image_flat, epsilon, k, num_steps,
                 ordered, choices, base_lat, int(label))

    t0 = time.perf_counter()
    frontier = [()]
    frontier_full_depth = None
    levels = []
    robust = None
    total_solved = 0
    global_cert_min_gap = float("inf")
    last_unknown_min_gap = None
    depth_reached = 0
    timed_out = False

    while frontier_full_depth is not None or frontier:
        if frontier_full_depth is not None:
            depth = frontier_full_depth
            frontier_size = _frontier_size(choices, depth)
            frontier_iter = _full_frontier(choices, depth)
        else:
            depth = len(frontier[0])
            frontier_size = len(frontier)
            frontier_iter = frontier
        if depth > max_depth:
            break
        elapsed = time.perf_counter() - t0
        if elapsed > timeout_s:
            timed_out = True
            break
        # Cells-aware shortcut: if exact enumeration of the UNRESOLVED region
        # fits the remaining budget (~0.5 ms per simulated cell across
        # workers), jump straight to depth k. Exact cells always resolve
        # (certificate or counterexample), so this bounds the worst case by
        # the full-depth mode instead of paying useless relaxation levels.
        if depth < k and max_depth >= k:
            rem_cells = int(np.prod([len(c) for c in choices[depth:]], dtype=object))
            exact_nodes = frontier_size * rem_cells
            budget_left = timeout_s - elapsed
            if exact_nodes * 0.0005 / max(1, workers) <= budget_left * 0.8:
                if frontier_full_depth is not None:
                    frontier_iter = _full_frontier(choices, k)
                    frontier_size = _frontier_size(choices, k)
                else:
                    tails = list(itertools.product(*choices[depth:]))
                    frontier_size = exact_nodes
                    frontier_iter = (tuple(p) + t for p in frontier for t in tails)
                print(f"    adaptive jump-to-exact at depth={depth}: "
                      f"{exact_nodes} cells", flush=True)
                depth = k
        # Budget guard: skip a level whose projected cost exceeds the remaining
        # wall-clock budget (~10 ms per relaxation node across workers).
        projected = frontier_size * (0.0005 if depth == k else 0.010) / max(1, workers)
        if depth < k and elapsed + projected > timeout_s:
            timed_out = True
            break
        depth_reached = depth
        lvl_t0 = time.perf_counter()
        summary = _run_level(frontier_iter, frontier_size, workers, choices, depth, k)
        total_solved += summary["solved"]
        if summary["certified_nodes"] > 0:
            global_cert_min_gap = min(global_cert_min_gap, summary["cert_min_gap"])
        last_unknown_min_gap = (summary["unknown_min_gap"]
                                if summary["unknown_nodes"] > 0 else None)
        levels.append({
            "depth": int(depth),
            "solved": summary["solved"],
            "certified_nodes": summary["certified_nodes"],
            "unknown_nodes": summary["unknown_nodes"],
            "cert_min_gap": (None if summary["certified_nodes"] == 0
                             else float(summary["cert_min_gap"])),
            "unknown_min_gap": (None if summary["unknown_nodes"] == 0
                                else float(summary["unknown_min_gap"])),
            "runtime_s": time.perf_counter() - lvl_t0,
        })
        print(f"    adaptive depth={depth} solved={summary['solved']} "
              f"certified={summary['certified_nodes']} "
              f"unknown={summary['unknown_nodes']}", flush=True)
        if depth == k and summary["unknown_nodes"] > 0:
            robust = False  # exact nonpositive-margin cell at full depth
            break
        frontier = summary["next_frontier"]
        frontier_full_depth = summary["next_full_depth"]
        if frontier_full_depth is None and not frontier:
            robust = True
            break

    runtime = time.perf_counter() - t0
    if robust is True:
        conclusion = "certified"
        delta = float(global_cert_min_gap)
        certified_depth = depth_reached
    elif robust is False:
        conclusion = "not_robust"
        delta = float(last_unknown_min_gap) if last_unknown_min_gap is not None else None
        certified_depth = None
    else:
        conclusion = "unknown"
        certified_depth = None
        # Sound whole-domain margin lower bound from the last completed cover:
        # certified nodes so far plus the unresolved nodes of the last level.
        parts = []
        if np.isfinite(global_cert_min_gap):
            parts.append(global_cert_min_gap)
        if last_unknown_min_gap is not None:
            parts.append(last_unknown_min_gap)
        delta = float(min(parts)) if parts else None
    return {
        "conclusion": conclusion,
        "time_sec": runtime,
        "timed_out": timed_out,
        "depth_reached": int(depth_reached),
        "max_depth": int(max_depth),
        "certified_depth": certified_depth,
        "delta": delta,
        "num_subproblems": int(total_solved),
        "pruning_by_depth": levels,
        "split_order": [int(p) for p in ordered],
        "workers": int(workers),
    }


# ── Driver ───────────────────────────────────────────────────────────────────

def parse_setting(name: str):
    core = name.replace("-orig", "")
    n_dark, n_light = core.split("+")
    return int(n_dark.rstrip("Dd")), int(n_light.rstrip("Ll"))


def load_model(model_path: Path, num_steps: int, beta: float, threshold: float):
    model = F2FMLP(input_size=784, hidden_size=64, num_classes=10, beta=beta,
                   threshold=threshold, num_steps=num_steps)
    data = torch.load(model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(data["model_state_dict"])
    return model.eval()


def np_weights_from_model(model):
    return (model._linears[0].weight.detach().cpu().numpy().astype(np.float64),
            model._linears[0].bias.detach().cpu().numpy().astype(np.float64),
            model._linears[1].weight.detach().cpu().numpy().astype(np.float64),
            model._linears[1].bias.detach().cpu().numpy().astype(np.float64))


def cross_check_simulators(model, np_w, base_lat, indices, choices, label,
                           num_steps, beta, threshold, n_random=5, seed=0):
    """Guard: numpy simulate_scores must match the torch model on sample cells."""
    from experiments.ftf_mlp_benchmark import spike_train_from_latencies
    rng = np.random.default_rng(seed)
    cells = [tuple(c[0] for c in choices)]
    for _ in range(n_random):
        cells.append(tuple(int(rng.choice(c)) for c in choices))
    for combo in cells:
        lat = base_lat.copy()
        lat[indices] = np.asarray(combo, dtype=np.int64)
        s_np = simulate_scores_np(*np_w, lat, beta=beta, threshold=threshold,
                                  num_steps=num_steps)
        st = spike_train_from_latencies(lat, num_steps)
        s_torch, _, _ = model.simulate_with_patterns(st)
        if not np.allclose(s_np, np.asarray(s_torch, dtype=np.float64), atol=1e-9):
            raise RuntimeError(
                f"Simulator mismatch on cell {combo}: np={s_np}, torch={s_torch}")


def fmt_cells(n: int) -> str:
    if n < 100000:
        return str(n)
    exp = int(np.floor(np.log10(n)))
    return f"{n / 10**exp:.1f}e{exp}"


def latex_cell_adaptive(a):
    if a is None:
        return "--"
    d = a["delta"]
    ds = f"{d:.1f}" if d is not None else "--"
    if a["conclusion"] == "certified":
        return (f"cert., d={a['certified_depth']}, $\\Delta$={ds}, "
                f"{a['time_sec']:.2f}s")
    if a["conclusion"] == "not_robust":
        return f"cex (exact cell), {a['time_sec']:.1f}s"
    return (f"unk., d$\\le${a['depth_reached']}, bound={ds}, "
            f"{a['time_sec']:.1f}s")


def latex_cell_explicit(r, is_dcs=False):
    if r is None:
        return "--"
    if r["conclusion"] == "certified":
        d = r.get("delta")
        ds = f", $\\Delta$={d:.1f}" if d is not None else ""
        return f"cert.{ds}, {r['time_sec']:.2f}s"
    if r["conclusion"] == "not_robust":
        return f"cex, {r['time_sec']:.1f}s"
    return f"timeout, cov.={r['coverage_pct']:.2g}\\%"


def write_outputs(records, out_json: Path, out_csv: Path, out_tex: Path, meta):
    out_json.parent.mkdir(parents=True, exist_ok=True)
    json_tmp = out_json.with_suffix(out_json.suffix + ".tmp")
    json_tmp.write_text(
        json.dumps({"meta": meta, "records": records}, indent=2) + "\n",
        encoding="utf-8",
    )
    json_tmp.replace(out_json)
    # Table rows: group by mix (increasing foreground count), then epsilon.
    records = sorted(records, key=lambda r: (r["n_light"], r["setting"], r["eps"]))

    with out_csv.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_id", "pixel_seed", "eps", "setting", "n_dark", "n_light", "k",
                    "total_cells", "adaptive_conclusion", "adaptive_depth",
                    "adaptive_delta", "adaptive_time_sec",
                    "full_depth_conclusion", "full_depth_coverage_pct",
                    "full_depth_time_sec", "dcs_conclusion", "dcs_coverage_pct",
                    "dcs_time_sec"])
        for r in records:
            a, f, d = r.get("adaptive"), r.get("full_depth"), r.get("dcs")
            w.writerow([
                r["sample_id"], r.get("pixel_seed"), r["eps"], r["setting"], r["n_dark"], r["n_light"],
                r["k"], r["total_cells"],
                a["conclusion"] if a else "", a["depth_reached"] if a else "",
                a["delta"] if a else "", f"{a['time_sec']:.3f}" if a else "",
                f["conclusion"] if f else "",
                f"{f['coverage_pct']:.4g}" if f else "",
                f"{f['time_sec']:.3f}" if f else "",
                d["conclusion"] if d else "",
                f"{d['coverage_pct']:.4g}" if d else "",
                f"{d['time_sec']:.3f}" if d else "",
            ])

    lines = [
        "% Foreground-fraction frontier (MNIST, k=20). Generated by",
        "% experiments/foreground_fraction_frontier.py",
        "\\begin{tabular}{llrrlll}",
        "\\toprule",
        "Setting & $\\varepsilon$ & $k$ & $N_{\\mathrm{cells}}$ & "
        "Adaptive/ADCS & Full-depth 600\\,s & DCS 600\\,s \\\\",
        "\\midrule",
    ]
    for r in records:
        lines.append(
            f"{r['setting']} & {r['eps']:g} & {r['k']} & "
            f"{fmt_cells(r['total_cells'])} & "
            f"{latex_cell_adaptive(r.get('adaptive'))} & "
            f"{latex_cell_explicit(r.get('full_depth'))} & "
            f"{latex_cell_explicit(r.get('dcs'), is_dcs=True)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    out_tex.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", default="19D+1L,17D+3L,15D+5L,10D+10L")
    parser.add_argument("--include-0d20l", action="store_true")
    parser.add_argument("--orig-19d1l", action="store_true", default=True,
                        help="Also run the exact pixel set recorded for the "
                             "original Table 2 19D+1L row (19D+1L-orig).")
    parser.add_argument("--no-orig-19d1l", dest="orig_19d1l", action="store_false")
    parser.add_argument("--epsilon", type=float, default=0.20)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--image-idx", type=int, default=0,
                        help="MNIST test index (0 = the original 19D+1L sample)")
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--threshold", type=float, default=1.0)
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL))
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--adaptive-timeout", type=float, default=900.0)
    parser.add_argument("--adaptive-max-depth", type=int, default=6)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--methods", default="adaptive,full_depth,dcs")
    parser.add_argument("--output", default="results/foreground_fraction_frontier_mnist_k20.json")
    parser.add_argument("--background-threshold", type=float, default=0.0)
    parser.add_argument("--rerun", action="store_true",
                        help="Re-run the requested --methods on rows that already "
                             "have a record, updating them in place (other "
                             "methods' results are kept).")
    parser.add_argument("--rerun-unknown-only", action="store_true",
                        help="With --rerun: skip rows whose adaptive result is "
                             "already certified; re-run only unresolved rows.")
    parser.add_argument("--image-idxs", default="",
                        help="Comma-separated MNIST test indices; overrides --image-idx.")
    parser.add_argument("--sample-count", type=int, default=0,
                        help="Select this many first clean-correct test images.")
    parser.add_argument("--scan-limit", type=int, default=10000,
                        help="Maximum test images scanned by --sample-count.")
    parser.add_argument("--pixel-seeds", default="",
                        help="Comma-separated seeds for RANDOMIZED pixel picking "
                             "(uniform darks/lights). Empty = deterministic selector.")
    args = parser.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    model = load_model(Path(args.model_path), args.num_steps, args.beta, args.threshold)
    np_w = np_weights_from_model(model)

    from experiments.ftf_mlp_benchmark import get_datasets
    _, test_ds, _, _ = get_datasets("mnist")

    settings = [s.strip() for s in args.settings.split(",") if s.strip()]
    if args.include_0d20l:
        settings.append("0D+20L")
    if args.sample_count < 0:
        raise ValueError("sample-count must be nonnegative")
    if args.scan_limit <= 0:
        raise ValueError("scan-limit must be positive")
    if args.sample_count and args.image_idxs:
        raise ValueError("use either --sample-count or --image-idxs, not both")
    if args.sample_count:
        image_idxs = select_clean_correct_indices(
            model, test_ds, count=args.sample_count,
            scan_limit=args.scan_limit, num_steps=args.num_steps,
        )
    else:
        image_idxs = ([int(x) for x in args.image_idxs.split(",") if x.strip()]
                      if args.image_idxs else [args.image_idx])
    pixel_seeds = ([int(x) for x in args.pixel_seeds.split(",") if x.strip()]
                   if args.pixel_seeds else [None])

    # work items: (image_idx, label, image_flat, base_lat, seed, name, n_dark, n_light, indices)
    work = []
    for image_idx in image_idxs:
        image, label = test_ds[image_idx]
        label = int(label)
        image_flat = image.view(-1).numpy()
        spikes = encode_batch(image.unsqueeze(0), args.num_steps)
        pred = int(model(spikes)[0].argmax().item())
        if pred != label:
            print(f"[skip] image {image_idx} misclassified (pred={pred}, "
                  f"label={label})", flush=True)
            continue
        base_lat = latency_from_values(
            torch.from_numpy(image_flat).float(), args.num_steps).numpy()
        if args.orig_19d1l and ORIG_19D1L_JSON.exists() and pixel_seeds == [None]:
            orig = json.loads(ORIG_19D1L_JSON.read_text())["setting"]
            if orig["image_idx"] == image_idx and abs(orig["epsilon"] - args.epsilon) < 1e-12:
                work.append((image_idx, label, image_flat, base_lat, None,
                             "19D+1L-orig", 19, 1,
                             np.asarray(orig["selected_indices"], dtype=int)))
        for seed in pixel_seeds:
            for name in settings:
                n_dark, n_light = parse_setting(name)
                if n_dark + n_light != args.k:
                    raise ValueError(f"{name}: n_dark+n_light != k={args.k}")
                rng = (
                    np.random.default_rng([seed, image_idx, n_dark, n_light])
                    if seed is not None else None
                )
                idx = select_mixed_dark_light_pixels(
                    model, image_flat, n_dark, n_light,
                    background_threshold=args.background_threshold, rng=rng)
                work.append((image_idx, label, image_flat, base_lat, seed,
                             name, n_dark, n_light, idx))

    out_json = ROOT / args.output
    out_csv = out_json.with_suffix(".csv")
    out_tex = out_json.with_suffix(".tex")
    meta = {
        "dataset": "MNIST",
        "model_path": str(args.model_path),
        "model_sha256": sha256(Path(args.model_path)),
        "image_idxs": image_idxs,
        "sample_selection": {
            "kind": "first-clean-correct" if args.sample_count else "explicit",
            "requested_count": args.sample_count or len(image_idxs),
            "scan_limit": args.scan_limit,
            "selected_count": len(image_idxs),
        },
        "pixel_seeds": pixel_seeds,
        "num_steps": args.num_steps,
        "beta": args.beta,
        "threshold": args.threshold,
        "timeout_s": args.timeout,
        "adaptive_timeout_s": args.adaptive_timeout,
        "adaptive_max_depth": args.adaptive_max_depth,
        "workers": args.workers,
        "lp_backend": os.environ.get("SNNV_LP_BACKEND", "scipy"),
        "seed": 0,
        "seed_note": (
            "Randomized pixel selection uses NumPy SeedSequence state "
            "[pixel_seed, image_idx, n_dark, n_light], independently for each "
            "image and setting. The model checkpoint remains training seed 0."
            if any(seed is not None for seed in pixel_seeds)
            else "Pixel selection is deterministic; model checkpoint seed is 0."
        ),
        "note": ("full_depth/dcs conclusions are UNKNOWN on timeout: partial "
                 "enumeration is not a certificate. 19D+1L-orig reuses the "
                 "recorded original pixel set (darks chosen by LOWEST "
                 "first-layer influence); the selector rows use darks with "
                 "HIGHEST first-layer influence per the rebuttal spec."),
    }

    records = []
    existing = []
    if out_json.exists():
        try:
            existing = json.loads(out_json.read_text()).get("records", [])
        except json.JSONDecodeError:
            existing = []
    records.extend(existing)

    for image_idx, label, image_flat, base_lat, seed, name, n_dark, n_light, indices in work:
        existing_rec = next(
            (r for r in records
             if r["setting"] == name and abs(r["eps"] - args.epsilon) < 1e-12
             and r["sample_id"] == image_idx and r.get("pixel_seed") == seed), None)
        if existing_rec is not None and not args.rerun:
            print(f"[skip] {name} eps={args.epsilon} img={image_idx} seed={seed} "
                  f"already in {out_json}", flush=True)
            continue
        if (existing_rec is not None and args.rerun_unknown_only
                and existing_rec.get("adaptive")
                and existing_rec["adaptive"]["conclusion"] == "certified"):
            print(f"[skip-cert] {name} img={image_idx} seed={seed}", flush=True)
            continue
        lb, ub = make_bounds(image_flat, indices, args.epsilon)
        choices = [feasible_latencies(float(lb[p]), float(ub[p]), args.num_steps)
                   for p in indices]
        total_cells = int(np.prod([len(c) for c in choices], dtype=object))
        dark_set = {int(p) for p in indices[:n_dark]} if name != "19D+1L-orig" else \
            {int(p) for p in indices if image_flat[p] <= args.background_threshold}
        if existing_rec is not None:
            record = existing_rec  # rerun: update requested methods in place
        else:
            record = {
                "dataset": "MNIST",
                "sample_id": image_idx,
                "label": label,
                "eps": args.epsilon,
                "k": args.k,
                "setting": name,
                "pixel_seed": seed,
                "n_dark": n_dark,
                "n_light": n_light,
                "pixel_indices": [int(p) for p in indices],
                "pixel_metadata": build_pixel_metadata(
                    image_flat, indices, lb, ub, args.num_steps, dark_set),
                "total_cells": total_cells,
                "adaptive": None,
                "full_depth": None,
                "dcs": None,
            }
        print(f"[row] {name} eps={args.epsilon} img={image_idx} seed={seed} "
              f"total_cells={total_cells:,}", flush=True)
        cross_check_simulators(model, np_w, base_lat, indices, choices, label,
                               args.num_steps, args.beta, args.threshold)

        if "adaptive" in methods:
            record["adaptive"] = adaptive_pruned(
                model, image_flat, args.epsilon, args.k, args.num_steps,
                indices, label, workers=args.workers,
                max_depth=args.adaptive_max_depth,
                timeout_s=args.adaptive_timeout)
            print(f"  adaptive: {record['adaptive']['conclusion']} "
                  f"depth={record['adaptive']['depth_reached']} "
                  f"delta={record['adaptive']['delta']} "
                  f"{record['adaptive']['time_sec']:.2f}s", flush=True)
            records_now = records if existing_rec is not None else records + [record]
            write_outputs(records_now, out_json, out_csv, out_tex, meta)
        if "full_depth" in methods:
            record["full_depth"] = full_depth_exact_bounded(
                np_w, base_lat, indices, choices, label, beta=args.beta,
                threshold=args.threshold, num_steps=args.num_steps,
                timeout_s=args.timeout, total_cells=total_cells)
            print(f"  full_depth: {record['full_depth']['conclusion']} "
                  f"cov={record['full_depth']['coverage_pct']:.3g}% "
                  f"{record['full_depth']['time_sec']:.1f}s", flush=True)
            records_now = records if existing_rec is not None else records + [record]
            write_outputs(records_now, out_json, out_csv, out_tex, meta)
        if "dcs" in methods:
            record["dcs"] = dcs_bounded(
                np_w, base_lat, indices, choices, label, beta=args.beta,
                threshold=args.threshold, num_steps=args.num_steps,
                timeout_s=args.timeout, total_cells=total_cells)
            print(f"  dcs: {record['dcs']['conclusion']} "
                  f"cov={record['dcs']['coverage_pct']:.3g}% "
                  f"{record['dcs']['time_sec']:.1f}s", flush=True)
        if existing_rec is None:
            records.append(record)
        write_outputs(records, out_json, out_csv, out_tex, meta)

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n=== Foreground-fraction frontier summary ===")
    for r in records:
        a, f, d = r.get("adaptive"), r.get("full_depth"), r.get("dcs")
        parts = [f"{r['setting']:>12} eps={r['eps']:.2f} cells={fmt_cells(r['total_cells'])}"]
        if a:
            parts.append(f"adaptive={a['conclusion']}(d={a['depth_reached']},"
                         f"delta={a['delta']},{a['time_sec']:.1f}s)")
        if f:
            parts.append(f"full_depth={f['conclusion']}(cov={f['coverage_pct']:.3g}%)")
        if d:
            parts.append(f"dcs={d['conclusion']}(cov={d['coverage_pct']:.3g}%)")
        print("  " + "  ".join(parts))
    certified = [r["setting"] for r in records
                 if r.get("adaptive") and r["adaptive"]["conclusion"] == "certified"]
    print(f"\nAdaptive certified settings: {certified or 'none'}")
    cex = [r["setting"] for r in records
           if (r.get("dcs") and r["dcs"]["conclusion"] == "not_robust")
           or (r.get("full_depth") and r["full_depth"]["conclusion"] == "not_robust")]
    print(f"Counterexample settings: {cex or 'none'}")
    print(f"Outputs: {out_json}, {out_csv}, {out_tex}")


if __name__ == "__main__":
    main()
