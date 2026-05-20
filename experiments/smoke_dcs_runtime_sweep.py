"""Smoke-test DCS runtime against the adaptive F2F verifier.

Run from the SNNV repository root:
    uv run python experiments/smoke_dcs_runtime_sweep.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.ftf_mlp_benchmark import (
    collect_correct_samples,
    feasible_latencies,
    get_datasets,
    latency_from_values,
    make_bounds,
    select_pixels,
    train_or_load,
    verify_symbolic_sample,
)
from experiments.run_smt_baselines import Weights, simulate_scores


DEFAULT_SETTINGS = [
    (0.20, 1),
    (0.20, 3),
    (0.20, 5),
    (0.05, 10),
    (0.03, 15),
]


def _load_model(args: argparse.Namespace):
    bench_args = Namespace(
        output_dir=args.model_output_dir,
        dataset="mnist",
        num_steps=args.num_steps,
        hidden_size=args.hidden_size,
        beta=args.beta,
        threshold=args.threshold,
        epochs=args.epochs,
        train_limit=args.train_limit,
        scan_limit=args.scan_limit,
        verify_samples=args.scan_limit,
        batch_size=args.batch_size,
        lr=args.lr,
        retrain=False,
    )
    train_ds, test_ds, input_size, num_classes = get_datasets("mnist")
    bench_args.input_size = input_size
    bench_args.num_classes = num_classes
    model, train_summary = train_or_load(bench_args, train_ds)
    selected = collect_correct_samples(model, test_ds, bench_args)[:args.samples]
    weights = Weights(
        model.fc1.weight.detach().cpu().numpy(),
        model.fc1.bias.detach().cpu().numpy(),
        model.fc2.weight.detach().cpu().numpy(),
        model.fc2.bias.detach().cpu().numpy(),
    )
    return model, weights, test_ds, selected, train_summary


def _dcs_sample(weights: Weights, image_flat: np.ndarray, label: int,
                epsilon: float, k: int, num_steps: int, beta: float,
                threshold: float, max_cells: int) -> dict:
    indices = select_pixels(image_flat, k)
    lb, ub = make_bounds(image_flat, indices, epsilon)
    base_lat = latency_from_values(torch.from_numpy(image_flat).float(), num_steps).numpy()
    choices = [
        feasible_latencies(float(lb[pix]), float(ub[pix]), num_steps)
        for pix in indices
    ]
    n_cells = int(np.prod([len(c) for c in choices], dtype=np.int64)) if choices else 1
    t0 = time.perf_counter()
    evaluated = 0
    min_gap = float("inf")
    status = "certified"

    if n_cells > max_cells:
        return {
            "status": "skipped",
            "runtime_s": 0.0,
            "n_cells": n_cells,
            "evaluated_cells": 0,
            "gap": None,
        }

    for combo in itertools.product(*choices):
        lat = base_lat.copy()
        lat[indices] = np.array(combo, dtype=np.int64)
        scores = simulate_scores(
            weights, lat, beta=beta, threshold=threshold, num_steps=num_steps
        )
        gap = float(scores[label] - np.max(np.delete(scores, label)))
        min_gap = min(min_gap, gap)
        evaluated += 1
        if gap <= 0.0:
            status = "counterexample"
            break

    runtime = time.perf_counter() - t0
    return {
        "status": status,
        "runtime_s": runtime,
        "n_cells": n_cells,
        "evaluated_cells": evaluated,
        "gap": min_gap,
    }


def _resolve_device(name: str) -> torch.device | None:
    if name == "scalar":
        return None
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def _dcs_sample_batched(weights: Weights, image_flat: np.ndarray, label: int,
                        epsilon: float, k: int, num_steps: int, beta: float,
                        threshold: float, max_cells: int,
                        batch_size: int, device: torch.device) -> dict:
    indices = select_pixels(image_flat, k)
    lb, ub = make_bounds(image_flat, indices, epsilon)
    base_lat = latency_from_values(torch.from_numpy(image_flat).float(), num_steps).numpy()
    choices = [
        feasible_latencies(float(lb[pix]), float(ub[pix]), num_steps)
        for pix in indices
    ]
    n_cells = int(np.prod([len(c) for c in choices], dtype=np.int64)) if choices else 1
    if n_cells > max_cells:
        return {
            "status": "skipped",
            "runtime_s": 0.0,
            "n_cells": n_cells,
            "evaluated_cells": 0,
            "gap": None,
            "device": str(device),
        }

    selected = torch.tensor(indices, dtype=torch.long, device=device)
    W1 = torch.tensor(weights.W1, dtype=torch.float32, device=device)
    b1 = torch.tensor(weights.b1, dtype=torch.float32, device=device)
    W2 = torch.tensor(weights.W2, dtype=torch.float32, device=device)
    b2 = torch.tensor(weights.b2, dtype=torch.float32, device=device)
    W1_sel = W1[:, selected].T.contiguous()

    fixed = np.zeros((num_steps, W1.shape[1]), dtype=np.float32)
    selected_set = set(int(i) for i in indices)
    for pix, latency in enumerate(base_lat):
        if pix in selected_set:
            continue
        if 0 <= latency < num_steps:
            fixed[latency, pix] = 1.0
    fixed_cur1 = torch.tensor(fixed @ weights.W1.T + weights.b1[None, :],
                              dtype=torch.float32, device=device)

    t0 = time.perf_counter()
    evaluated = 0
    min_gap = float("inf")
    status = "certified"
    combo_iter = itertools.product(*choices)
    threshold_t = torch.tensor(float(threshold), dtype=torch.float32, device=device)
    beta_t = torch.tensor(float(beta), dtype=torch.float32, device=device)

    while True:
        batch = list(itertools.islice(combo_iter, batch_size))
        if not batch:
            break
        combo = torch.tensor(batch, dtype=torch.long, device=device)
        bsz = combo.shape[0]
        mem1 = torch.zeros((bsz, W1.shape[0]), dtype=torch.float32, device=device)
        mem2 = torch.zeros((bsz, W2.shape[0]), dtype=torch.float32, device=device)
        fired1 = torch.zeros_like(mem1, dtype=torch.bool)
        fired2 = torch.zeros_like(mem2, dtype=torch.bool)
        scores = torch.zeros((bsz, W2.shape[0]), dtype=torch.float32, device=device)

        for t in range(num_steps):
            mask = (combo == t).to(torch.float32)
            cur1 = fixed_cur1[t].unsqueeze(0) + mask @ W1_sel
            reset1 = mem1 > threshold_t
            mem1 = beta_t * mem1 + cur1 - reset1.to(torch.float32) * threshold_t
            raw1 = mem1 > threshold_t
            spk1 = raw1 & ~fired1
            fired1 |= spk1

            cur2 = spk1.to(torch.float32) @ W2.T + b2.unsqueeze(0)
            reset2 = mem2 > threshold_t
            mem2 = beta_t * mem2 + cur2 - reset2.to(torch.float32) * threshold_t
            raw2 = mem2 > threshold_t
            spk2 = raw2 & ~fired2
            fired2 |= spk2
            scores += float(num_steps - t) * spk2.to(torch.float32)

        label_scores = scores[:, label]
        comp = torch.cat([scores[:, :label], scores[:, label + 1:]], dim=1).max(dim=1).values
        gaps = label_scores - comp
        batch_min = float(gaps.min().detach().cpu().item())
        min_gap = min(min_gap, batch_min)
        evaluated += bsz
        if bool((gaps <= 0).any().detach().cpu().item()):
            status = "counterexample"
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    runtime = time.perf_counter() - t0
    return {
        "status": status,
        "runtime_s": runtime,
        "n_cells": n_cells,
        "evaluated_cells": evaluated,
        "gap": min_gap,
        "device": str(device),
    }


def _summarize(rows: list[dict]) -> dict:
    dcs_times = [r["dcs_runtime_s"] for r in rows if r["dcs_status"] != "skipped"]
    adaptive_times = [r["adaptive_runtime_s"] for r in rows]
    dcs_cells = [r["dcs_cells"] for r in rows]
    return {
        "samples": len(rows),
        "dcs_certified": sum(1 for r in rows if r["dcs_status"] == "certified"),
        "dcs_counterexample": sum(1 for r in rows if r["dcs_status"] == "counterexample"),
        "dcs_skipped": sum(1 for r in rows if r["dcs_status"] == "skipped"),
        "dcs_median_time_s": statistics.median(dcs_times) if dcs_times else None,
        "adaptive_certified": sum(1 for r in rows if r["adaptive_certified"]),
        "adaptive_median_time_s": statistics.median(adaptive_times) if adaptive_times else None,
        "median_cells": statistics.median(dcs_cells) if dcs_cells else None,
        "max_cells": max(dcs_cells) if dcs_cells else None,
    }


def _write_report(payload: dict, output_dir: Path) -> Path:
    path = output_dir / "dcs_runtime_smoke_report.md"
    lines = [
        "# DCS Runtime Smoke Sweep",
        "",
        f"Samples per setting: {payload['samples_per_setting']}.",
        f"Max DCS cells per sample: {payload['max_cells']}.",
        f"DCS device: {payload['config']['dcs_device']}; batch size: {payload['config']['dcs_batch_size']}.",
        f"Adaptive split workers: {payload['config']['adaptive_workers']}.",
        "",
        "| epsilon | k | samples | DCS cert. | DCS skipped | DCS median time (s) | Adaptive cert. | Adaptive median time (s) | median cells | max cells |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["summary"]:
        dcs_time = "--" if row["dcs_median_time_s"] is None else f"{row['dcs_median_time_s']:.6f}"
        adaptive_time = "--" if row["adaptive_median_time_s"] is None else f"{row['adaptive_median_time_s']:.6f}"
        lines.append(
            f"| {row['epsilon']:.3f} | {row['k']} | {row['samples']} | {row['dcs_certified']} "
            f"| {row['dcs_skipped']} | {dcs_time} | {row['adaptive_certified']} "
            f"| {adaptive_time} | {row['median_cells']:.0f} | {row['max_cells']} |"
        )
    lines.extend([
        "",
        "## Per-Sample Rows",
        "",
        "| epsilon | k | sample | DCS status | DCS time (s) | cells | Adaptive cert. | Adaptive time (s) | depth |",
        "|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ])
    for row in payload["rows"]:
        lines.append(
            f"| {row['epsilon']:.3f} | {row['k']} | {row['sample_id']} | {row['dcs_status']} "
            f"| {row['dcs_runtime_s']:.6f} | {row['dcs_cells']} | {int(row['adaptive_certified'])} "
            f"| {row['adaptive_runtime_s']:.6f} | {row['adaptive_depth']} |"
        )
    lines.extend([
        "",
        "DCS is exhaustive for rows that are not skipped. Skipped rows exceed the smoke-test cell budget and should not be read as certified.",
    ])
    path.write_text("\n".join(lines) + "\n")
    return path


def run(args: argparse.Namespace) -> dict:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model, weights, test_ds, selected, train_summary = _load_model(args)
    settings = _parse_settings(args.settings)
    dcs_device = _resolve_device(args.dcs_device)

    all_rows = []
    summary = []
    for epsilon, k in settings:
        setting_rows = []
        for sample in selected:
            image, _ = test_ds[sample["idx"]]
            image_flat = image.view(-1).numpy()
            if dcs_device is None:
                dcs = _dcs_sample(
                    weights, image_flat, sample["label"], epsilon, k,
                    args.num_steps, args.beta, args.threshold, args.max_cells,
                )
                dcs["device"] = "scalar"
            else:
                dcs = _dcs_sample_batched(
                    weights, image_flat, sample["label"], epsilon, k,
                    args.num_steps, args.beta, args.threshold, args.max_cells,
                    args.dcs_batch_size, dcs_device,
                )
            adaptive = verify_symbolic_sample(
                model, image_flat, sample["label"], epsilon, k, args.num_steps,
                split_depth=args.symbolic_split_depth,
                parallel_workers=args.adaptive_workers,
            )
            row = {
                "epsilon": float(epsilon),
                "k": int(k),
                "sample_id": int(sample["idx"]),
                "label": int(sample["label"]),
                "dcs_status": dcs["status"],
                "dcs_runtime_s": float(dcs["runtime_s"]),
                "dcs_cells": int(dcs["n_cells"]),
                "dcs_evaluated_cells": int(dcs["evaluated_cells"]),
                "dcs_gap": dcs["gap"],
                "dcs_device": dcs.get("device", "scalar"),
                "adaptive_certified": bool(adaptive["certified"]),
                "adaptive_runtime_s": float(adaptive["runtime_s"]),
                "adaptive_depth": int(adaptive["depth_reached"]),
                "adaptive_gap": float(adaptive["gap"]),
            }
            setting_rows.append(row)
            all_rows.append(row)
            print(
                f"eps={epsilon:.3f} k={k} sample={sample['idx']} "
                f"DCS={row['dcs_status']} {row['dcs_runtime_s']:.4f}s "
                f"adaptive={row['adaptive_certified']} {row['adaptive_runtime_s']:.4f}s"
            )
        s = _summarize(setting_rows)
        s["epsilon"] = float(epsilon)
        s["k"] = int(k)
        summary.append(s)

    payload = {
        "schema": "dcs_runtime_smoke_v1",
        "samples_per_setting": int(args.samples),
        "max_cells": int(args.max_cells),
        "config": {
            "num_steps": int(args.num_steps),
            "hidden_size": int(args.hidden_size),
            "beta": float(args.beta),
            "threshold": float(args.threshold),
            "model_output_dir": args.model_output_dir,
            "dcs_device": str(dcs_device) if dcs_device is not None else "scalar",
            "dcs_batch_size": int(args.dcs_batch_size),
            "adaptive_workers": int(args.adaptive_workers),
        },
        "train_summary": train_summary,
        "summary": summary,
        "rows": all_rows,
    }
    json_path = output_dir / "dcs_runtime_smoke.json"
    json_path.write_text(json.dumps(payload, indent=2))
    report_path = _write_report(payload, output_dir)
    print(f"wrote {json_path}")
    print(f"wrote {report_path}")
    return payload


def _parse_settings(items: list[str] | None) -> list[tuple[float, int]]:
    if not items:
        return DEFAULT_SETTINGS
    settings = []
    for item in items:
        if ":" not in item:
            raise ValueError(f"setting must be EPSILON:K, got {item!r}")
        epsilon, k = item.split(":", 1)
        settings.append((float(epsilon), int(k)))
    return settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="experiments/outputs/baselines")
    parser.add_argument("--model-output-dir", default="experiments/outputs/ftf_mlp_k1_endpoint")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--max-cells", type=int, default=1_000_000)
    parser.add_argument(
        "--settings",
        nargs="*",
        default=None,
        help="Optional EPSILON:K settings, e.g. 0.05:20 0.2:5.",
    )
    parser.add_argument(
        "--dcs-device",
        default="scalar",
        help="DCS execution device: scalar, cpu, cuda, mps, or auto.",
    )
    parser.add_argument("--dcs-batch-size", type=int, default=4096)
    parser.add_argument("--adaptive-workers", type=int, default=1)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--threshold", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train-limit", type=int, default=12000)
    parser.add_argument("--scan-limit", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--symbolic-split-depth", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
