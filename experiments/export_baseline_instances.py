"""Export F2F MNIST robustness instances for SMT/DCS baselines.

Writes ``<output-dir>/mnist_ftf_mlp_k<k>_instances.json`` (the queries) and
``<output-dir>/mnist_ftf_mlp_weights.npz`` (the exported network), which
``run_smt_baselines.py`` reads. Loading MNIST needs the ``vision`` extra.

Run from the SNNV repository root:
    uv run --extra vision python experiments/export_baseline_instances.py
"""

from __future__ import annotations

import argparse
import json
import sys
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
    verify_sample,
    verify_symbolic_sample,
)


def _json_float_list(values) -> list[float]:
    return [float(v) for v in values]


def export_instances(args: argparse.Namespace) -> dict:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_dir = Path(args.model_output_dir)
    bench_args = Namespace(
        output_dir=str(model_dir),
        dataset=args.dataset,
        num_steps=args.num_steps,
        hidden_size=args.hidden_size,
        beta=args.beta,
        threshold=args.threshold,
        epochs=args.epochs,
        train_limit=args.train_limit,
        scan_limit=args.scan_limit,
        verify_samples=args.verify_samples,
        batch_size=args.batch_size,
        lr=args.lr,
        retrain=False,
    )

    train_ds, test_ds, input_size, num_classes = get_datasets(args.dataset)
    bench_args.input_size = input_size
    bench_args.num_classes = num_classes
    model, train_summary = train_or_load(bench_args, train_ds)
    selected = collect_correct_samples(model, test_ds, bench_args)

    weights_path = output_dir / f"{args.dataset}_ftf_mlp_weights.npz"
    np.savez(
        weights_path,
        W1=model.fc1.weight.detach().cpu().numpy(),
        b1=model.fc1.bias.detach().cpu().numpy(),
        W2=model.fc2.weight.detach().cpu().numpy(),
        b2=model.fc2.bias.detach().cpu().numpy(),
    )

    instances = []
    for ordinal, sample in enumerate(selected):
        image, _ = test_ds[sample["idx"]]
        image_flat = image.view(-1).numpy()
        indices = select_pixels(image_flat, args.k)
        lb_x, ub_x = make_bounds(image_flat, indices, args.epsilon)
        base_latencies = latency_from_values(
            torch.from_numpy(image_flat).float(), args.num_steps
        ).numpy()

        explicit = verify_sample(
            model, image_flat, sample["label"], args.epsilon, args.k,
            args.num_steps, mode="full"
        )
        endpoint = verify_sample(
            model, image_flat, sample["label"], args.epsilon, args.k,
            args.num_steps, mode="endpoint"
        )
        adaptive = verify_symbolic_sample(
            model, image_flat, sample["label"], args.epsilon, args.k,
            args.num_steps, split_depth=args.symbolic_split_depth,
        )

        choices = {
            str(int(pix)): [
                int(t) for t in feasible_latencies(
                    float(lb_x[pix]), float(ub_x[pix]), args.num_steps
                )
            ]
            for pix in indices
        }
        instances.append({
            "sample_id": int(ordinal),
            "image_idx": int(sample["idx"]),
            "label": int(sample["label"]),
            "pred": int(sample["pred"]),
            "epsilon": float(args.epsilon),
            "k": int(args.k),
            "selected_indices": [int(i) for i in indices],
            "selected_lb": {str(int(i)): float(lb_x[i]) for i in indices},
            "selected_ub": {str(int(i)): float(ub_x[i]) for i in indices},
            "base_latencies": [int(t) for t in base_latencies],
            "choices": choices,
            "explicit": {
                "certified": bool(explicit["certified"]),
                "gap": float(explicit["gap"]),
                "runtime_s": float(explicit["runtime_s"]),
                "n_lambda": int(explicit["n_lambda"]),
                "n_patterns": int(explicit["n_patterns"]),
                "lb": _json_float_list(explicit["lb"]),
                "ub": _json_float_list(explicit["ub"]),
            },
            "endpoint": {
                "certified": bool(endpoint["certified"]),
                "gap": float(endpoint["gap"]),
                "runtime_s": float(endpoint["runtime_s"]),
                "n_lambda": int(endpoint["n_lambda"]),
                "n_patterns": int(endpoint["n_patterns"]),
            },
            "adaptive": {
                "certified": bool(adaptive["certified"]),
                "gap": float(adaptive["gap"]),
                "runtime_s": float(adaptive["runtime_s"]),
                "depth_reached": int(adaptive["depth_reached"]),
                "n_lp_variables": int(adaptive["n_lp_variables"]),
                "n_lp_constraints": int(adaptive["n_lp_constraints"]),
            },
        })

    payload = {
        "schema": "ftf_mlp_smt_baseline_instances_v1",
        "dataset": args.dataset,
        "weights_path": str(weights_path),
        "config": {
            "num_steps": int(args.num_steps),
            "hidden_size": int(args.hidden_size),
            "input_size": int(input_size),
            "num_classes": int(num_classes),
            "beta": float(args.beta),
            "threshold": float(args.threshold),
            "epsilon": float(args.epsilon),
            "k": int(args.k),
            "verify_samples": int(args.verify_samples),
            "model_output_dir": str(model_dir),
        },
        "train_summary": train_summary,
        "instances": instances,
    }

    out_path = output_dir / f"{args.dataset}_ftf_mlp_k{args.k}_instances.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"wrote {len(instances)} instances to {out_path}")
    print(f"wrote weights to {weights_path}")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="experiments/outputs/baselines")
    parser.add_argument("--model-output-dir", default="experiments/outputs/ftf_mlp_k1_endpoint")
    parser.add_argument("--dataset", default="mnist", choices=["mnist"])
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--threshold", type=float, default=1.0)
    parser.add_argument("--epsilon", type=float, default=0.20)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--verify-samples", type=int, default=20)
    parser.add_argument("--scan-limit", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train-limit", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--symbolic-split-depth", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    export_instances(parse_args())
