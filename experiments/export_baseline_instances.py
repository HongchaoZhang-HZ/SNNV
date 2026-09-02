"""Export F2F MNIST robustness instances for SMT/DCS baselines.

Run from the SNNV repository root:
    uv run python experiments/export_baseline_instances.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def _expected_sha256(value: str | None, option: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
        raise ValueError(f"{option} must be exactly 64 hexadecimal characters")
    return value.lower()


def _load_pixel_source(path: Path, dataset_key: str, *, epsilon: float,
                       k: int, seed: int,
                       expected_sha256: str | None = None) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"canonical pixel source does not exist: {path}")
    raw = path.read_bytes()
    source_sha256 = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and source_sha256 != expected_sha256:
        raise ValueError(
            f"canonical pixel source SHA-256 mismatch: "
            f"expected={expected_sha256}, actual={source_sha256}"
        )
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid canonical pixel source JSON: {path}") from exc

    source_epsilon = payload.get("epsilon")
    if (isinstance(source_epsilon, bool)
            or not isinstance(source_epsilon, (int, float))
            or not math.isclose(float(source_epsilon), float(epsilon),
                                rel_tol=0.0, abs_tol=1e-12)):
        raise ValueError(
            f"canonical epsilon mismatch: source={source_epsilon!r}, requested={epsilon!r}"
        )
    source_k = _require_int(payload.get("k"), "canonical k")
    if source_k != k:
        raise ValueError(f"canonical k mismatch: source={source_k}, requested={k}")
    source_seed = _require_int(payload.get("seed"), "canonical seed")
    if source_seed != seed:
        raise ValueError(
            f"canonical seed mismatch: source={source_seed}, requested={seed}"
        )

    datasets = payload.get("datasets")
    if not isinstance(datasets, list):
        raise ValueError("canonical pixel source must contain a datasets list")
    matches = [item for item in datasets
               if isinstance(item, dict) and item.get("dataset_key") == dataset_key]
    if len(matches) != 1:
        raise ValueError(
            f"canonical dataset_key {dataset_key!r} matched {len(matches)} entries"
        )
    expected_dataset = {
        "mnist": "MNIST",
        "fashion-mnist": "Fashion-MNIST",
    }[dataset_key]
    source_dataset = matches[0].get("dataset")
    if source_dataset != expected_dataset:
        raise ValueError(
            f"canonical dataset display mismatch for {dataset_key!r}: "
            f"source={source_dataset!r}, expected={expected_dataset!r}"
        )
    rows = matches[0].get("rows")
    if not isinstance(rows, list):
        raise ValueError(f"canonical dataset {dataset_key!r} must contain a rows list")
    return {
        "path": str(path.resolve()),
        "sha256": source_sha256,
        "expected_sha256": expected_sha256,
        "dataset": source_dataset,
        "dataset_key": dataset_key,
        "epsilon": float(source_epsilon),
        "k": source_k,
        "seed": source_seed,
        "rows": rows,
    }


def _resolve_pixel_source_row(source: dict, *, sample_id: int, image_idx: int,
                              label: int, pred: int, image_flat: np.ndarray,
                              k: int) -> tuple[np.ndarray, dict]:
    matches = []
    for row in source["rows"]:
        if not isinstance(row, dict):
            raise ValueError("canonical rows must be objects")
        row_image_idx = _require_int(row.get("image_idx"), "canonical image_idx")
        if row_image_idx == image_idx:
            matches.append(row)
    if len(matches) != 1:
        raise ValueError(
            f"canonical image_idx {image_idx} matched {len(matches)} rows "
            f"for dataset_key {source['dataset_key']!r}"
        )

    row = matches[0]
    row_sample_id = _require_int(row.get("sample_id"), "canonical sample_id")
    row_label = _require_int(row.get("label"), "canonical label")
    row_pred = _require_int(row.get("pred"), "canonical pred")
    if row_sample_id != sample_id:
        raise ValueError(
            f"canonical sample_id mismatch for image_idx {image_idx}: "
            f"source={row_sample_id}, selected={sample_id}"
        )
    if row_label != label:
        raise ValueError(
            f"canonical label mismatch for image_idx {image_idx}: "
            f"source={row_label}, observed={label}"
        )
    if row_pred != pred:
        raise ValueError(
            f"canonical pred mismatch for image_idx {image_idx}: "
            f"source={row_pred}, observed={pred}"
        )

    pixels = row.get("pixels")
    if not isinstance(pixels, list):
        raise ValueError(f"canonical pixels for image_idx {image_idx} must be a list")
    if len(pixels) != k:
        raise ValueError(
            f"canonical pixel count mismatch for image_idx {image_idx}: "
            f"source={len(pixels)}, requested={k}"
        )
    if any(isinstance(pixel, bool) or not isinstance(pixel, int) for pixel in pixels):
        raise ValueError(f"canonical pixels for image_idx {image_idx} must be integers")
    if len(set(pixels)) != len(pixels):
        raise ValueError(f"canonical pixels for image_idx {image_idx} contain duplicates")
    if any(pixel < 0 or pixel >= image_flat.size for pixel in pixels):
        raise ValueError(f"canonical pixels for image_idx {image_idx} are out of range")
    if any(float(image_flat[pixel]) <= 0.0 for pixel in pixels):
        raise ValueError(
            f"canonical pixels for image_idx {image_idx} must be non-background"
        )

    indices = np.asarray(pixels, dtype=int)
    identity = {
        "dataset_key": source["dataset_key"],
        "sample_id": row_sample_id,
        "image_idx": image_idx,
        "label": row_label,
        "pred": row_pred,
        "pixels": [int(pixel) for pixel in pixels],
    }
    return indices, identity


def _model_verifier_config(model, *, num_steps: int, beta: float,
                           threshold: float) -> dict:
    actual_num_steps = getattr(model, "num_steps", None)
    if (isinstance(actual_num_steps, bool)
            or not isinstance(actual_num_steps, int)):
        raise ValueError("loaded model num_steps must be an integer")
    if actual_num_steps != num_steps:
        raise ValueError(
            f"loaded model num_steps mismatch: model={actual_num_steps}, requested={num_steps}"
        )

    lifs = getattr(model, "_lifs", None)
    if not isinstance(lifs, (list, tuple)) or not lifs:
        raise ValueError("loaded model must expose at least one LIF layer")
    actual_betas = []
    actual_thresholds = []
    for layer, lif in enumerate(lifs):
        try:
            actual_beta = float(lif.beta.item() if hasattr(lif.beta, "item") else lif.beta)
            actual_threshold = float(
                lif.threshold.item()
                if hasattr(lif.threshold, "item") else lif.threshold
            )
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            raise ValueError(f"loaded model LIF layer {layer} has invalid parameters") from exc
        if not math.isclose(actual_beta, float(beta), rel_tol=1e-7, abs_tol=1e-7):
            raise ValueError(
                f"loaded model beta mismatch at LIF layer {layer}: "
                f"model={actual_beta}, requested={beta}"
            )
        if not math.isclose(
            actual_threshold, float(threshold), rel_tol=1e-7, abs_tol=1e-7
        ):
            raise ValueError(
                f"loaded model threshold mismatch at LIF layer {layer}: "
                f"model={actual_threshold}, requested={threshold}"
            )
        actual_betas.append(actual_beta)
        actual_thresholds.append(actual_threshold)
    return {
        "num_steps": actual_num_steps,
        "beta": actual_betas[0],
        "threshold": actual_thresholds[0],
        "beta_by_layer": actual_betas,
        "threshold_by_layer": actual_thresholds,
    }


def export_instances(args: argparse.Namespace) -> dict:
    model_dir = Path(args.model_output_dir)
    checkpoint_path = model_dir / "ftf_mlp_checkpoint.pt"
    pixel_source_path = getattr(args, "pixel_source", None)
    require_checkpoint = bool(getattr(args, "require_existing_checkpoint", False))
    seed = int(getattr(args, "seed", 0))
    expected_pixel_source_sha256 = _expected_sha256(
        getattr(args, "expected_pixel_source_sha256", None),
        "--expected-pixel-source-sha256",
    )
    expected_checkpoint_sha256 = _expected_sha256(
        getattr(args, "expected_checkpoint_sha256", None),
        "--expected-checkpoint-sha256",
    )
    if pixel_source_path and not require_checkpoint:
        raise ValueError(
            "--pixel-source requires --require-existing-checkpoint to prevent retraining"
        )
    if pixel_source_path and (
        expected_pixel_source_sha256 is None or expected_checkpoint_sha256 is None
    ):
        raise ValueError(
            "--pixel-source requires --expected-pixel-source-sha256 and "
            "--expected-checkpoint-sha256"
        )
    if require_checkpoint and not checkpoint_path.is_file():
        raise FileNotFoundError(f"required checkpoint does not exist: {checkpoint_path}")

    checkpoint_sha256_before = _sha256(checkpoint_path) if checkpoint_path.is_file() else None
    if (expected_checkpoint_sha256 is not None
            and checkpoint_sha256_before != expected_checkpoint_sha256):
        raise ValueError(
            f"checkpoint SHA-256 mismatch: expected={expected_checkpoint_sha256}, "
            f"actual={checkpoint_sha256_before}"
        )

    pixel_source = None
    if pixel_source_path:
        pixel_source = _load_pixel_source(
            Path(pixel_source_path), args.dataset,
            epsilon=args.epsilon, k=args.k, seed=seed,
            expected_sha256=expected_pixel_source_sha256,
        )

    torch.manual_seed(seed)
    np.random.seed(seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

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
    model_config = _model_verifier_config(
        model, num_steps=args.num_steps, beta=args.beta, threshold=args.threshold
    )
    selected = collect_correct_samples(model, test_ds, bench_args)

    if not checkpoint_path.is_file():
        raise RuntimeError(f"training/loading did not produce checkpoint: {checkpoint_path}")
    checkpoint_sha256 = _sha256(checkpoint_path)
    if (checkpoint_sha256_before is not None
            and checkpoint_sha256 != checkpoint_sha256_before):
        raise RuntimeError(f"checkpoint changed while exporting: {checkpoint_path}")
    num_steps = model_config["num_steps"]

    resolved_samples = []
    for ordinal, sample in enumerate(selected):
        image, dataset_label = test_ds[sample["idx"]]
        image_flat = image.view(-1).numpy()
        if int(dataset_label) != int(sample["label"]):
            raise ValueError(
                f"dataset label mismatch for image_idx {sample['idx']}: "
                f"dataset={int(dataset_label)}, selected={int(sample['label'])}"
            )
        source_row = None
        if pixel_source is None:
            indices = select_pixels(image_flat, args.k)
        else:
            indices, source_row = _resolve_pixel_source_row(
                pixel_source, sample_id=ordinal, image_idx=int(sample["idx"]),
                label=int(sample["label"]), pred=int(sample["pred"]),
                image_flat=image_flat, k=args.k,
            )
        resolved_samples.append((sample, image_flat, indices, source_row))

    weights_path = output_dir / f"{args.dataset}_ftf_mlp_weights.npz"
    np.savez(
        weights_path,
        W1=model.fc1.weight.detach().cpu().numpy(),
        b1=model.fc1.bias.detach().cpu().numpy(),
        W2=model.fc2.weight.detach().cpu().numpy(),
        b2=model.fc2.bias.detach().cpu().numpy(),
    )

    instances = []
    for ordinal, (sample, image_flat, indices, source_row) in enumerate(resolved_samples):
        lb_x, ub_x = make_bounds(image_flat, indices, args.epsilon)
        base_latencies = latency_from_values(
            torch.from_numpy(image_flat).float(), num_steps
        ).numpy()

        explicit = verify_sample(
            model, image_flat, sample["label"], args.epsilon, args.k,
            num_steps, mode="full", pixel_indices=indices,
        )
        endpoint = verify_sample(
            model, image_flat, sample["label"], args.epsilon, args.k,
            num_steps, mode="endpoint", pixel_indices=indices,
        )
        adaptive = verify_symbolic_sample(
            model, image_flat, sample["label"], args.epsilon, args.k,
            num_steps, split_depth=args.symbolic_split_depth,
            pixel_indices=indices,
        )

        choices = {
            str(int(pix)): [
                int(t) for t in feasible_latencies(
                    float(lb_x[pix]), float(ub_x[pix]), num_steps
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
            "pixel_source_row": source_row,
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
        "provenance": {
            "checkpoint": {
                "path": str(checkpoint_path.resolve()),
                "sha256": checkpoint_sha256,
                "expected_sha256": expected_checkpoint_sha256,
            },
            "pixel_source": (
                None if pixel_source is None else {
                    key: pixel_source[key]
                    for key in (
                        "path", "sha256", "expected_sha256", "dataset", "dataset_key",
                        "epsilon", "k", "seed",
                    )
                }
            ),
        },
        "config": {
            "num_steps": int(model_config["num_steps"]),
            "hidden_size": int(args.hidden_size),
            "input_size": int(input_size),
            "num_classes": int(num_classes),
            "beta": float(model_config["beta"]),
            "threshold": float(model_config["threshold"]),
            "beta_by_layer": [float(value) for value in model_config["beta_by_layer"]],
            "threshold_by_layer": [
                float(value) for value in model_config["threshold_by_layer"]
            ],
            "epsilon": float(args.epsilon),
            "k": int(args.k),
            "verify_samples": int(args.verify_samples),
            "model_output_dir": str(model_dir),
            "seed": seed,
            "require_existing_checkpoint": require_checkpoint,
            "expected_pixel_source_sha256": expected_pixel_source_sha256,
            "expected_checkpoint_sha256": expected_checkpoint_sha256,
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
    parser.add_argument("--dataset", default="mnist", choices=["mnist", "fashion-mnist"])
    parser.add_argument(
        "--pixel-source",
        help="Canonical Table-1 JSON supplying exact pixels by dataset_key/image_idx.",
    )
    parser.add_argument(
        "--require-existing-checkpoint",
        action="store_true",
        help="Fail instead of training when model-output-dir has no checkpoint.",
    )
    parser.add_argument("--expected-pixel-source-sha256")
    parser.add_argument("--expected-checkpoint-sha256")
    parser.add_argument("--seed", type=int, default=0)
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
