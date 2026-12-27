"""Run adapted SMT/DCS baselines on exported F2F robustness instances.

Reads the instance/weight files written by ``export_baseline_instances.py``
and writes ``smt_baseline_results.jsonl``, ``smt_baseline_summary.json``,
``table_smt_baseline_rows.tex`` and ``baseline_comparison_report.md`` into
``--output-dir``. The solvers need the ``smt`` extra (z3); no dataset is
loaded, so the ``vision`` extra is not required here.

Run from the SNNV repository root after exporting instances:
    uv run --extra smt python experiments/run_smt_baselines.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import z3


REAL_ZERO = z3.RealVal("0")
REAL_ONE = z3.RealVal("1")


@dataclass(frozen=True)
class Weights:
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray


def _real(value: float | int) -> z3.ArithRef:
    if isinstance(value, (int, np.integer)):
        return z3.RealVal(int(value))
    value = float(value)
    if math.isclose(value, 0.0, abs_tol=1e-15):
        return REAL_ZERO
    return z3.RealVal(repr(value))


def _indicator(cond: z3.BoolRef) -> z3.ArithRef:
    return z3.If(cond, REAL_ONE, REAL_ZERO)


def _sum_real(terms: list[z3.ArithRef]) -> z3.ArithRef:
    if not terms:
        return REAL_ZERO
    return z3.Sum(terms)


def _finite_choices(instance: dict, pix: int, num_steps: int) -> list[int]:
    return [int(t) for t in instance["choices"][str(int(pix))] if int(t) < num_steps]


def _base_fixed_currents(weights: Weights, instance: dict, num_steps: int) -> np.ndarray:
    selected = set(int(i) for i in instance["selected_indices"])
    base_latencies = np.array(instance["base_latencies"], dtype=np.int64)
    fixed_spikes = np.zeros((num_steps, weights.W1.shape[1]), dtype=np.float64)
    for pix, latency in enumerate(base_latencies):
        if pix in selected:
            continue
        if 0 <= latency < num_steps:
            fixed_spikes[latency, pix] = 1.0
    return fixed_spikes @ weights.W1.T + weights.b1[None, :]


def simulate_scores(weights: Weights, latencies: np.ndarray, *,
                    beta: float, threshold: float, num_steps: int) -> np.ndarray:
    hidden_size = weights.W1.shape[0]
    num_classes = weights.W2.shape[0]
    mem1 = np.zeros(hidden_size, dtype=np.float64)
    mem2 = np.zeros(num_classes, dtype=np.float64)
    fired1 = np.zeros(hidden_size, dtype=bool)
    fired2 = np.zeros(num_classes, dtype=bool)
    scores = np.zeros(num_classes, dtype=np.float64)

    for t in range(num_steps):
        x_t = (latencies == t).astype(np.float64)
        cur1 = weights.W1 @ x_t + weights.b1
        reset1 = mem1 > threshold
        mem1 = beta * mem1 + cur1 - reset1.astype(np.float64) * threshold
        raw1 = mem1 > threshold
        spk1 = raw1 & ~fired1
        fired1 |= spk1

        cur2 = weights.W2 @ spk1.astype(np.float64) + weights.b2
        reset2 = mem2 > threshold
        mem2 = beta * mem2 + cur2 - reset2.astype(np.float64) * threshold
        raw2 = mem2 > threshold
        spk2 = raw2 & ~fired2
        fired2 |= spk2
        scores += float(num_steps - t) * spk2.astype(np.float64)
    return scores


def _status_from_z3(result: z3.CheckSatResult, solver: z3.Solver) -> tuple[str, str]:
    if result == z3.sat:
        return "counterexample", "sat"
    if result == z3.unsat:
        return "certified", "unsat"
    reason = solver.reason_unknown()
    if "timeout" in reason.lower():
        return "timeout", reason
    return "unknown", reason


def _finish(method: str, instance: dict, status: str, solver_status: str,
            build_time_s: float, solve_time_s: float, **extra) -> dict:
    row = {
        "method": method,
        "sample_id": int(instance["sample_id"]),
        "image_idx": int(instance["image_idx"]),
        "label": int(instance["label"]),
        "status": status,
        "solver_status": solver_status,
        "build_time_s": float(build_time_s),
        "solve_time_s": float(solve_time_s),
        "runtime_s": float(build_time_s + solve_time_s),
        "max_rss_raw": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    row.update(extra)
    return row


def solve_banerjee_smt(instance: dict, weights: Weights, config: dict,
                       timeout_s: int) -> dict:
    t_build = time.perf_counter()
    method = "banerjee_smt"
    num_steps = int(config["num_steps"])
    beta = float(config["beta"])
    threshold = float(config["threshold"])
    theta = _real(threshold)
    selected = [int(i) for i in instance["selected_indices"]]
    fixed_cur1 = _base_fixed_currents(weights, instance, num_steps)
    hidden_size = weights.W1.shape[0]
    num_classes = weights.W2.shape[0]

    solver = z3.Solver()
    solver.set(timeout=int(timeout_s * 1000))

    x: dict[tuple[int, int], z3.BoolRef] = {}
    for pix in selected:
        finite = _finite_choices(instance, pix, num_steps)
        pix_vars = []
        for t in finite:
            var = z3.Bool(f"ban_x_{pix}_{t}")
            x[(pix, t)] = var
            pix_vars.append(var)
        if int(num_steps) in [int(c) for c in instance["choices"][str(pix)]]:
            solver.add(_sum_real([_indicator(v) for v in pix_vars]) <= REAL_ONE)
        else:
            solver.add(_sum_real([_indicator(v) for v in pix_vars]) == REAL_ONE)

    mem1 = [[z3.Real(f"ban_m1_{h}_{t}") for t in range(num_steps)] for h in range(hidden_size)]
    raw1 = [[z3.Bool(f"ban_raw1_{h}_{t}") for t in range(num_steps)] for h in range(hidden_size)]
    spk1 = [[z3.Bool(f"ban_spk1_{h}_{t}") for t in range(num_steps)] for h in range(hidden_size)]
    fired1 = [[z3.Bool(f"ban_fired1_{h}_{t}") for t in range(num_steps)] for h in range(hidden_size)]

    for h in range(hidden_size):
        for t in range(num_steps):
            cur_terms = [_real(fixed_cur1[t, h])]
            for pix in selected:
                if (pix, t) in x:
                    cur_terms.append(_real(weights.W1[h, pix]) * _indicator(x[(pix, t)]))
            prev_mem = REAL_ZERO if t == 0 else mem1[h][t - 1]
            prev_fired = z3.BoolVal(False) if t == 0 else fired1[h][t - 1]
            reset = prev_mem > theta
            solver.add(mem1[h][t] == _real(beta) * prev_mem + _sum_real(cur_terms) - z3.If(reset, theta, REAL_ZERO))
            solver.add(raw1[h][t] == (mem1[h][t] > theta))
            solver.add(spk1[h][t] == z3.And(raw1[h][t], z3.Not(prev_fired)))
            solver.add(fired1[h][t] == z3.Or(prev_fired, spk1[h][t]))

    mem2 = [[z3.Real(f"ban_m2_{c}_{t}") for t in range(num_steps)] for c in range(num_classes)]
    raw2 = [[z3.Bool(f"ban_raw2_{c}_{t}") for t in range(num_steps)] for c in range(num_classes)]
    spk2 = [[z3.Bool(f"ban_spk2_{c}_{t}") for t in range(num_steps)] for c in range(num_classes)]
    fired2 = [[z3.Bool(f"ban_fired2_{c}_{t}") for t in range(num_steps)] for c in range(num_classes)]

    for c in range(num_classes):
        for t in range(num_steps):
            cur_terms = [_real(weights.b2[c])]
            for h in range(hidden_size):
                cur_terms.append(_real(weights.W2[c, h]) * _indicator(spk1[h][t]))
            prev_mem = REAL_ZERO if t == 0 else mem2[c][t - 1]
            prev_fired = z3.BoolVal(False) if t == 0 else fired2[c][t - 1]
            reset = prev_mem > theta
            solver.add(mem2[c][t] == _real(beta) * prev_mem + _sum_real(cur_terms) - z3.If(reset, theta, REAL_ZERO))
            solver.add(raw2[c][t] == (mem2[c][t] > theta))
            solver.add(spk2[c][t] == z3.And(raw2[c][t], z3.Not(prev_fired)))
            solver.add(fired2[c][t] == z3.Or(prev_fired, spk2[c][t]))

    scores = []
    for c in range(num_classes):
        scores.append(_sum_real([
            _real(num_steps - t) * _indicator(spk2[c][t])
            for t in range(num_steps)
        ]))
    label = int(instance["label"])
    solver.add(z3.Or([scores[c] >= scores[label] for c in range(num_classes) if c != label]))

    build_time_s = time.perf_counter() - t_build
    t_solve = time.perf_counter()
    result = solver.check()
    solve_time_s = time.perf_counter() - t_solve
    status, solver_status = _status_from_z3(result, solver)
    return _finish(
        method, instance, status, solver_status, build_time_s, solve_time_s,
        n_assertions=len(solver.assertions()),
    )


def solve_seong_smt(instance: dict, weights: Weights, config: dict,
                    timeout_s: int) -> dict:
    t_build = time.perf_counter()
    method = "seong_smt"
    num_steps = int(config["num_steps"])
    beta = float(config["beta"])
    threshold = float(config["threshold"])
    theta = _real(threshold)
    selected = [int(i) for i in instance["selected_indices"]]
    fixed_cur1 = _base_fixed_currents(weights, instance, num_steps)
    hidden_size = weights.W1.shape[0]
    num_classes = weights.W2.shape[0]

    solver = z3.Solver()
    solver.set(timeout=int(timeout_s * 1000))

    input_time: dict[int, z3.ArithRef] = {}
    for pix in selected:
        choices = [int(c) for c in instance["choices"][str(pix)]]
        var = z3.Int(f"seo_in_time_{pix}")
        input_time[pix] = var
        solver.add(z3.Or([var == c for c in choices]))

    first1 = [z3.Int(f"seo_first1_{h}") for h in range(hidden_size)]
    mem1 = [[z3.Real(f"seo_m1_{h}_{t}") for t in range(num_steps)] for h in range(hidden_size)]
    raw1 = [[z3.Bool(f"seo_raw1_{h}_{t}") for t in range(num_steps)] for h in range(hidden_size)]
    for h in range(hidden_size):
        solver.add(z3.Or([first1[h] == t for t in range(num_steps + 1)]))
        for t in range(num_steps):
            cur_terms = [_real(fixed_cur1[t, h])]
            for pix in selected:
                cur_terms.append(_real(weights.W1[h, pix]) * _indicator(input_time[pix] == t))
            prev_mem = REAL_ZERO if t == 0 else mem1[h][t - 1]
            reset = prev_mem > theta
            solver.add(mem1[h][t] == _real(beta) * prev_mem + _sum_real(cur_terms) - z3.If(reset, theta, REAL_ZERO))
            solver.add(raw1[h][t] == (mem1[h][t] > theta))
            solver.add((first1[h] == t) == z3.And(raw1[h][t], *[z3.Not(raw1[h][s]) for s in range(t)]))
        solver.add((first1[h] == num_steps) == z3.And(*[z3.Not(raw1[h][t]) for t in range(num_steps)]))

    first2 = [z3.Int(f"seo_first2_{c}") for c in range(num_classes)]
    mem2 = [[z3.Real(f"seo_m2_{c}_{t}") for t in range(num_steps)] for c in range(num_classes)]
    raw2 = [[z3.Bool(f"seo_raw2_{c}_{t}") for t in range(num_steps)] for c in range(num_classes)]
    for c in range(num_classes):
        solver.add(z3.Or([first2[c] == t for t in range(num_steps + 1)]))
        for t in range(num_steps):
            cur_terms = [_real(weights.b2[c])]
            for h in range(hidden_size):
                cur_terms.append(_real(weights.W2[c, h]) * _indicator(first1[h] == t))
            prev_mem = REAL_ZERO if t == 0 else mem2[c][t - 1]
            reset = prev_mem > theta
            solver.add(mem2[c][t] == _real(beta) * prev_mem + _sum_real(cur_terms) - z3.If(reset, theta, REAL_ZERO))
            solver.add(raw2[c][t] == (mem2[c][t] > theta))
            solver.add((first2[c] == t) == z3.And(raw2[c][t], *[z3.Not(raw2[c][s]) for s in range(t)]))
        solver.add((first2[c] == num_steps) == z3.And(*[z3.Not(raw2[c][t]) for t in range(num_steps)]))

    def score(first_time: z3.ArithRef) -> z3.ArithRef:
        return _sum_real([
            _real(num_steps - t) * _indicator(first_time == t)
            for t in range(num_steps)
        ])

    label = int(instance["label"])
    label_score = score(first2[label])
    solver.add(z3.Or([
        score(first2[c]) >= label_score
        for c in range(num_classes) if c != label
    ]))

    build_time_s = time.perf_counter() - t_build
    t_solve = time.perf_counter()
    result = solver.check()
    solve_time_s = time.perf_counter() - t_solve
    status, solver_status = _status_from_z3(result, solver)
    return _finish(
        method, instance, status, solver_status, build_time_s, solve_time_s,
        n_assertions=len(solver.assertions()),
    )


def solve_seong_dcs(instance: dict, weights: Weights, config: dict,
                    timeout_s: int) -> dict:
    t0 = time.perf_counter()
    method = "seong_dcs"
    num_steps = int(config["num_steps"])
    beta = float(config["beta"])
    threshold = float(config["threshold"])
    selected = [int(i) for i in instance["selected_indices"]]
    base_latencies = np.array(instance["base_latencies"], dtype=np.int64)
    choices = [[int(c) for c in instance["choices"][str(pix)]] for pix in selected]
    label = int(instance["label"])
    evaluated = 0
    witness = None

    def dfs(depth: int, latencies: np.ndarray) -> bool:
        nonlocal evaluated, witness
        if time.perf_counter() - t0 > timeout_s:
            return False
        if depth == len(selected):
            evaluated += 1
            scores = simulate_scores(
                weights, latencies, beta=beta,
                threshold=threshold, num_steps=num_steps
            )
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

    lat = base_latencies.copy()
    found = dfs(0, lat)
    runtime = time.perf_counter() - t0
    if found:
        status = "counterexample"
        solver_status = "found"
    elif runtime > timeout_s:
        status = "timeout"
        solver_status = "timeout"
    else:
        status = "certified"
        solver_status = "exhaustive"
    return _finish(
        method, instance, status, solver_status, 0.0, runtime,
        evaluated_cells=int(evaluated), witness=witness,
    )


METHODS: dict[str, Callable[[dict, Weights, dict, int], dict]] = {
    "banerjee_smt": solve_banerjee_smt,
    "seong_smt": solve_seong_smt,
    "seong_dcs": solve_seong_dcs,
}


def load_weights(path: str | Path) -> Weights:
    data = np.load(path)
    return Weights(data["W1"], data["b1"], data["W2"], data["b2"])


def summarize(rows: list[dict]) -> list[dict]:
    summaries = []
    for method in sorted({r["method"] for r in rows}):
        group = [r for r in rows if r["method"] == method]
        times = [float(r["runtime_s"]) for r in group]
        total = len(group)
        counts = {name: sum(1 for r in group if r["status"] == name)
                  for name in ["certified", "counterexample", "timeout", "unknown", "error"]}
        resolved = counts["certified"] + counts["counterexample"]
        summaries.append({
            "method": method,
            "samples": total,
            "resolved": resolved,
            "resolved_pct": 100.0 * resolved / max(1, total),
            "certified": counts["certified"],
            "certified_pct": 100.0 * counts["certified"] / max(1, total),
            "counterexample": counts["counterexample"],
            "timeout": counts["timeout"],
            "unknown": counts["unknown"],
            "error": counts["error"],
            "median_runtime_s": statistics.median(times) if times else None,
            "max_runtime_s": max(times) if times else None,
        })
    return summaries


def _git_sha(path: Path) -> str:
    if not path.exists():
        return "missing"
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception as exc:
        return f"unavailable: {exc}"


def write_tex_rows(summary: list[dict], path: Path) -> None:
    display = {
        "banerjee_smt": r"Banerjee SMT~\cite{banerjee2023smt}",
        "seong_smt": r"Seong SMT~\cite{seong2024towards}",
        "seong_dcs": r"Seong DCS~\cite{seong2024towards}",
    }
    lines = []
    for row in summary:
        method = row["method"]
        cov = row["resolved_pct"]
        cert = row["certified_pct"]
        time_s = row["median_runtime_s"]
        note = (
            f"{row['certified']} cert., {row['counterexample']} cex., "
            f"{row['timeout']} timeout, {row['unknown']} unknown"
        )
        lines.append(
            f"{display.get(method, method)} & MNIST & {cov:.1f}/{cert:.1f} "
            f"& -- & {time_s:.3f} & {note} \\\\"
        )
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def write_report(payload: dict, rows: list[dict], summary: list[dict],
                 output_dir: Path, baseline_root: Path | None, timeout_s: int,
                 method_limits: dict[str, int]) -> Path:
    report_path = output_dir / "baseline_comparison_report.md"
    config = payload["config"]
    lines = [
        "# SMT/DCS Baseline Comparison Report",
        "",
        "## Setup",
        "",
        f"- Dataset/query: {payload['dataset']} F2F MLP, epsilon={config['epsilon']}, k={config['k']}.",
        f"- Network: {config['input_size']}-{config['hidden_size']}-{config['num_classes']}, T={config['num_steps']}, beta={config['beta']}, threshold={config['threshold']}.",
        f"- Samples: {len(payload['instances'])} correctly classified test images.",
        f"- Timeout: {timeout_s} seconds per method/sample.",
    ]
    if baseline_root is None:
        # No --baseline-root: record that provenance is absent instead of
        # looking for (or reporting on) a checkout outside this repository.
        lines.append(
            "- Baseline source checkouts: not recorded "
            "(pass `--baseline-root` to log their paths and commits)."
        )
    else:
        banerjee_path = baseline_root / "banerjee-smt"
        seong_path = baseline_root / "seong-smt-dcs"
        lines.append(f"- Banerjee code: `{banerjee_path}`, commit `{_git_sha(banerjee_path)}`.")
        lines.append(f"- Seong code: `{seong_path}`, commit `{_git_sha(seong_path)}`.")
    if method_limits:
        limit_text = ", ".join(f"{k}={v}" for k, v in sorted(method_limits.items()))
        lines.append(f"- Method sample limits used in this run: {limit_text}.")
    lines.extend([
        "",
        "The SMT runners use the released baseline encodings as templates but feed our exported F2F model, fixed pixel set, latency choices, and strict-margin counterexample query. Seong DCS is run as exhaustive direct counterexample search over the same exported latency cells.",
        "",
        "## Example commands",
        "",
        "```bash",
        "uv run --extra vision python experiments/export_baseline_instances.py --verify-samples 20 --epsilon 0.20 --k 1",
        "uv run --extra smt python experiments/run_smt_baselines.py --timeout-s 60 --method-limit banerjee_smt=1 seong_smt=1 seong_dcs=20",
        "uv run --extra smt python experiments/run_smt_baselines.py --timeout-s 1800",
        "```",
        "",
        "## Summary",
        "",
        "| Method | Samples | Resolved | Certified | Counterexamples | Timeouts | Unknown | Median time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summary:
        lines.append(
            f"| {row['method']} | {row['samples']} | {row['resolved']} ({row['resolved_pct']:.1f}%) "
            f"| {row['certified']} ({row['certified_pct']:.1f}%) | {row['counterexample']} "
            f"| {row['timeout']} | {row['unknown']} | {row['median_runtime_s']:.3f} |"
        )
    lines.extend([
        "",
        "## Per-Sample Results",
        "",
        "| Method | Sample | Image idx | Status | Solver status | Runtime (s) | Details |",
        "|---|---:|---:|---|---|---:|---|",
    ])
    for row in rows:
        details = []
        if "n_assertions" in row:
            details.append(f"assertions={row['n_assertions']}")
        if "evaluated_cells" in row:
            details.append(f"cells={row['evaluated_cells']}")
        lines.append(
            f"| {row['method']} | {row['sample_id']} | {row['image_idx']} | {row['status']} "
            f"| {row['solver_status']} | {row['runtime_s']:.3f} | {', '.join(details)} |"
        )
    lines.extend([
        "",
        "## Table-Ready Rows",
        "",
        f"`{output_dir / 'table_smt_baseline_rows.tex'}` contains LaTeX rows in the paper table format.",
        "",
        "## Notes",
        "",
        "- `sat` means a tie or competitor win is reachable, so the sample is not certified.",
        "- `unsat` means no tie or competitor win exists under the exported latency cells.",
        "- DCS certification is exhaustive only for the exported fixed-pixel latency cells; it is not a claim about the baselines' original all-pixel perturbation setting.",
    ])
    report_path.write_text("\n".join(lines) + "\n")
    return report_path


def run(args: argparse.Namespace) -> dict:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = json.loads(Path(args.instances).read_text())
    weights_path = Path(payload["weights_path"])
    if not weights_path.is_absolute():
        weights_path = Path(args.instances).parent / weights_path.name
    weights = load_weights(weights_path)
    rows = []
    method_limits = _parse_method_limits(args.method_limit)
    jsonl_path = out_dir / "smt_baseline_results.jsonl"
    with jsonl_path.open("w") as fh:
        for method in args.methods:
            fn = METHODS[method]
            method_limit = method_limits.get(method, args.limit_samples)
            for instance in payload["instances"][:method_limit]:
                print(f"{method}: sample {instance['sample_id']}")
                try:
                    row = fn(instance, weights, payload["config"], args.timeout_s)
                except Exception as exc:
                    row = {
                        "method": method,
                        "sample_id": int(instance["sample_id"]),
                        "image_idx": int(instance["image_idx"]),
                        "label": int(instance["label"]),
                        "status": "error",
                        "solver_status": type(exc).__name__,
                        "error": str(exc),
                        "build_time_s": 0.0,
                        "solve_time_s": 0.0,
                        "runtime_s": 0.0,
                    }
                rows.append(row)
                fh.write(json.dumps(row) + "\n")
                fh.flush()

    summary = summarize(rows)
    summary_payload = {
        "schema": "ftf_mlp_smt_baseline_results_v1",
        "instances": str(args.instances),
        "timeout_s": int(args.timeout_s),
        "methods": args.methods,
        "summary": summary,
        "rows": rows,
    }
    summary_path = out_dir / "smt_baseline_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2))
    write_tex_rows(summary, out_dir / "table_smt_baseline_rows.tex")
    baseline_root = Path(args.baseline_root) if args.baseline_root else None
    report_path = write_report(
        payload, rows, summary, out_dir, baseline_root, args.timeout_s,
        method_limits,
    )
    print(f"wrote {jsonl_path}")
    print(f"wrote {summary_path}")
    print(f"wrote {report_path}")
    return summary_payload


def _parse_method_limits(items: list[str] | None) -> dict[str, int]:
    limits: dict[str, int] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"method limit must be METHOD=N, got {item!r}")
        method, value = item.split("=", 1)
        if method not in METHODS:
            raise ValueError(f"unknown method in limit: {method}")
        limits[method] = int(value)
    return limits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--instances",
        default="experiments/outputs/baselines/mnist_ftf_mlp_k1_instances.json",
    )
    parser.add_argument("--output-dir", default="experiments/outputs/baselines")
    parser.add_argument(
        "--baseline-root",
        default=None,
        help="Optional path to a checkout holding the baseline sources "
             "(banerjee-smt/, seong-smt-dcs/). When given, their paths and git "
             "commits are recorded in the report; omitted by default, so no "
             "path outside this repository is read.",
    )
    parser.add_argument("--timeout-s", type=int, default=1800)
    parser.add_argument("--limit-samples", type=int, default=10**9)
    parser.add_argument(
        "--method-limit",
        nargs="*",
        default=None,
        help="Optional per-method limits, e.g. banerjee_smt=1 seong_smt=1.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=sorted(METHODS),
        default=["banerjee_smt", "seong_smt", "seong_dcs"],
    )
    return parser.parse_args()


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    run(parse_args())
