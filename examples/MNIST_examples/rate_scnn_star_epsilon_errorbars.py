"""
Multi-model MNIST verification timing + error margins.

Runs star-set verification timing across the requested trained models and
epsilon magnitudes, then computes error margins from trial-to-trial
differences.

Requested setup:
  - Models:
      1) snn_mnist_rate_best
      2) mnist ftf
      3) snn_mnist_T5_best
      4) snn_mmnist_T50_best (mapped to snn_mnist_rate_T50_best)
  - Epsilon deltas: 1, 3, 5, 10 (used as delta/255 by default)
  - Perturbed pixels: 10

Usage:
  uv run python examples/MNIST_examples/rate_scnn_star_epsilon_errorbars.py

Optional:
  uv run python examples/MNIST_examples/rate_scnn_star_epsilon_errorbars.py \
      --trials 5 --timeout-mins 20 --image-idx 0
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.sets.ftf_star_rep_cnn import FTFStarRepCNN

from ftf_scnn_star_rep import (
    create_input_star as create_input_star_ftf,
    load_model as load_model_ftf,
    load_test_image,
)
from rate_scnn_star_rep import (
    create_input_star as create_input_star_rate,
    enumerate_star_vertices,
    load_model as load_model_rate,
    simulate_rate_coding,
)


MODEL_ALIASES = {
    "snn_mnist_rate_best": "snn_mnist_rate_best.pth",
    "mnist ftf": "snn_mnist_best.pth",
    "snn_mnist_t5_best": "snn_mnist_rate_T5_best.pth",
    "snn_mmnist_t50_best": "snn_mnist_rate_T50_best.pth",
}


def resolve_checkpoint(base_dir: Path, model_alias: str) -> Path:
    key = model_alias.strip().lower()
    if key not in MODEL_ALIASES:
        raise ValueError(f"Unknown model alias: {model_alias}")
    return base_dir / MODEL_ALIASES[key]


def convert_epsilon_values(epsilon_values: list[int], use_raw_epsilon: bool) -> list[float]:
    return [float(v) if use_raw_epsilon else float(v) / 255.0 for v in epsilon_values]


def infer_model_type(model_alias: str) -> str:
    return "ftf" if model_alias.strip().lower() == "mnist ftf" else "rate"


def run_single_trial_rate(
    model: torch.nn.Module,
    epsilon: float,
    epsilon_value: int,
    num_perturb_pixels: int,
    image_idx: int,
    device: torch.device,
    timeout_s: float,
) -> dict:
    image, label = load_test_image(image_idx)
    input_star, input_shape, _ = create_input_star_rate(
        image=image,
        epsilon=epsilon,
        num_perturb_pixels=num_perturb_pixels,
    )

    vertices = enumerate_star_vertices(input_star)
    vertex_count = len(vertices)
    num_steps = int(getattr(model, "num_steps", 25))

    start = time.perf_counter()
    processed = 0
    timed_out = False

    for vertex in vertices:
        _ = simulate_rate_coding(
            model=model,
            image_flat=vertex,
            input_shape=input_shape,
            num_steps=num_steps,
            device=device,
        )
        processed += 1
        if (time.perf_counter() - start) > timeout_s:
            timed_out = True
            break

    elapsed = time.perf_counter() - start
    return {
        "epsilon": epsilon,
        "epsilon_value": epsilon_value,
        "status": "timeout" if timed_out else "ok",
        "elapsed": elapsed,
        "vertices": vertex_count,
        "processed": processed,
        "image_idx": image_idx,
        "label": label,
        "num_perturb_pixels": num_perturb_pixels,
    }


def run_single_trial_ftf(
    model: torch.nn.Module,
    epsilon: float,
    epsilon_value: int,
    num_perturb_pixels: int,
    image_idx: int,
    device: torch.device,
    timeout_s: float,
) -> dict:
    image, label = load_test_image(image_idx)
    input_star, input_shape, _ = create_input_star_ftf(
        image=image,
        epsilon=epsilon,
        num_perturb_pixels=num_perturb_pixels,
    )

    # Use shared enumerator only to report intended workload size.
    vertices = enumerate_star_vertices(input_star)
    vertex_count = len(vertices)

    container = SNNContainer(
        model,
        encoding_scheme="first-to-fire",
        time_steps=int(getattr(model, "num_steps", 25)),
    )

    ftf_rep = FTFStarRepCNN(
        container,
        input_star,
        input_shape=input_shape,
        verbose=False,
        device=device,
    )

    start = time.perf_counter()
    status = "ok"
    processed = vertex_count
    try:
        _ = ftf_rep.compute_reachability()
    except Exception:
        status = "error"
    elapsed = time.perf_counter() - start

    if elapsed > timeout_s and status == "ok":
        status = "timeout"

    if status != "ok":
        processed = 0

    return {
        "epsilon": epsilon,
        "epsilon_value": epsilon_value,
        "status": status,
        "elapsed": elapsed,
        "vertices": vertex_count,
        "processed": processed,
        "image_idx": image_idx,
        "label": label,
        "num_perturb_pixels": num_perturb_pixels,
    }


def run_sweep_for_model(
    model_alias: str,
    checkpoint_path: Path,
    epsilons: list[float],
    epsilon_values: list[int],
    trials: int,
    base_image_idx: int,
    num_perturb_pixels: int,
    timeout_s: float,
    device: torch.device,
) -> list[dict]:
    model_type = infer_model_type(model_alias)
    if model_type == "ftf":
        model = load_model_ftf(str(checkpoint_path), device)
    else:
        model = load_model_rate(str(checkpoint_path), device)

    rows: list[dict] = []
    trial_ctr = 0

    for epsilon, epsilon_value in zip(epsilons, epsilon_values):
        for trial in range(1, trials + 1):
            trial_ctr += 1
            image_idx = (base_image_idx + trial_ctr - 1) % 10000

            if model_type == "ftf":
                rec = run_single_trial_ftf(
                    model=model,
                    epsilon=epsilon,
                    epsilon_value=epsilon_value,
                    num_perturb_pixels=num_perturb_pixels,
                    image_idx=image_idx,
                    device=device,
                    timeout_s=timeout_s,
                )
            else:
                rec = run_single_trial_rate(
                    model=model,
                    epsilon=epsilon,
                    epsilon_value=epsilon_value,
                    num_perturb_pixels=num_perturb_pixels,
                    image_idx=image_idx,
                    device=device,
                    timeout_s=timeout_s,
                )

            rec["model_alias"] = model_alias
            rec["model_type"] = model_type
            rec["checkpoint"] = str(checkpoint_path)
            rec["trial"] = trial

            rows.append(rec)
            print(
                f"[{model_alias}] eps={epsilon:.6f} (Δ={epsilon_value}) | "
                f"trial={trial:02d} | img={image_idx:04d} | "
                f"time={rec['elapsed']:.3f}s | {rec['status']}"
            )

            if rec["status"] in {"timeout", "error"}:
                break

    return rows


def summarize(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, float, int], list[tuple[int, float]]] = {}

    for rec in rows:
        if rec.get("status") != "ok":
            continue
        key = (rec["model_alias"], rec["epsilon"], rec["epsilon_value"])
        grouped.setdefault(key, []).append((rec["trial"], rec["elapsed"]))

    summary = []
    for (model_alias, eps, eps_val), trial_times in sorted(grouped.items(), key=lambda x: (x[0][0], x[0][1])):
        trial_times = sorted(trial_times, key=lambda x: x[0])
        times = np.array([t for _, t in trial_times], dtype=float)

        n = len(times)
        mean_t = float(np.mean(times))
        std_t = float(np.std(times, ddof=1)) if n > 1 else 0.0

        diffs = np.diff(times)
        if len(diffs) >= 2:
            sigma_diff = float(np.std(diffs, ddof=1) / np.sqrt(2.0))
            mad_diff = float(np.median(np.abs(diffs - np.median(diffs))) / np.sqrt(2.0))
        elif len(diffs) == 1:
            sigma_diff = float(abs(diffs[0]) / np.sqrt(2.0))
            mad_diff = sigma_diff
        else:
            sigma_diff = 0.0
            mad_diff = 0.0

        summary.append(
            {
                "model_alias": model_alias,
                "epsilon": eps,
                "epsilon_value": eps_val,
                "num_trials": n,
                "mean_time": mean_t,
                "std_time": std_t,
                "diff_sigma": sigma_diff,
                "diff_mad": mad_diff,
                "times": times,
            }
        )

    return summary


def save_raw_csv(rows: list[dict], output_dir: Path) -> Path:
    out_csv = output_dir / "multi_model_epsilon_timings.csv"
    fieldnames = [
        "model_alias",
        "model_type",
        "checkpoint",
        "epsilon",
        "epsilon_value",
        "trial",
        "status",
        "elapsed_s",
        "vertices",
        "processed",
        "image_idx",
        "label",
        "num_perturb_pixels",
    ]

    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in rows:
            writer.writerow(
                {
                    "model_alias": rec["model_alias"],
                    "model_type": rec["model_type"],
                    "checkpoint": rec["checkpoint"],
                    "epsilon": f"{rec['epsilon']:.6f}",
                    "epsilon_value": rec["epsilon_value"],
                    "trial": rec["trial"],
                    "status": rec["status"],
                    "elapsed_s": f"{rec['elapsed']:.3f}",
                    "vertices": rec["vertices"],
                    "processed": rec["processed"],
                    "image_idx": rec["image_idx"],
                    "label": rec["label"],
                    "num_perturb_pixels": rec["num_perturb_pixels"],
                }
            )
    return out_csv


def save_summary_csv(summary: list[dict], output_dir: Path) -> Path:
    out_csv = output_dir / "multi_model_epsilon_errorbar_summary.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model_alias",
                "epsilon",
                "epsilon_value",
                "num_trials",
                "mean_time_s",
                "std_time_s",
                "diff_sigma_s",
                "diff_mad_s",
            ]
        )
        for s in summary:
            writer.writerow(
                [
                    s["model_alias"],
                    f"{s['epsilon']:.6f}",
                    s["epsilon_value"],
                    s["num_trials"],
                    f"{s['mean_time']:.3f}",
                    f"{s['std_time']:.3f}",
                    f"{s['diff_sigma']:.3f}",
                    f"{s['diff_mad']:.3f}",
                ]
            )
    return out_csv


def save_summary_json(summary: list[dict], output_dir: Path) -> Path:
    out_json = output_dir / "multi_model_epsilon_errorbar_summary.json"
    payload = []
    for s in summary:
        payload.append(
            {
                "model_alias": s["model_alias"],
                "epsilon": round(float(s["epsilon"]), 6),
                "epsilon_value": int(s["epsilon_value"]),
                "num_trials": int(s["num_trials"]),
                "mean_time_s": round(float(s["mean_time"]), 3),
                "std_time_s": round(float(s["std_time"]), 3),
                "diff_sigma_s": round(float(s["diff_sigma"]), 3),
                "diff_mad_s": round(float(s["diff_mad"]), 3),
            }
        )

    with out_json.open("w") as f:
        json.dump(payload, f, indent=2)
    return out_json


def plot_errorbars(summary: list[dict], output_dir: Path) -> Path:
    if not summary:
        raise RuntimeError("No successful model/epsilon runs to plot.")

    fig, ax = plt.subplots(figsize=(10, 6))

    model_names = sorted({s["model_alias"] for s in summary})
    color_map = {
        model: plt.cm.tab10(i % 10) for i, model in enumerate(model_names)
    }

    for model in model_names:
        entries = [s for s in summary if s["model_alias"] == model]
        entries = sorted(entries, key=lambda x: x["epsilon"])

        eps = [e["epsilon"] for e in entries]
        means = [e["mean_time"] for e in entries]
        yerr = [e["diff_sigma"] for e in entries]

        ax.errorbar(
            eps,
            means,
            yerr=yerr,
            fmt="o-",
            capsize=4,
            linewidth=2,
            markersize=6,
            color=color_map[model],
            label=f"{model}: mean ± diff_sigma",
        )

        for e in entries:
            x = np.full_like(e["times"], e["epsilon"], dtype=float)
            jitter = np.random.uniform(-0.00015, 0.00015, size=len(x))
            ax.scatter(x + jitter, e["times"], alpha=0.35, s=18, color=color_map[model], edgecolors="none")

    ax.set_xlabel("Epsilon")
    ax.set_ylabel("Verification time (s)")
    ax.set_title("Verification Time Error Margins Across Models")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)

    all_eps = sorted({s["epsilon"] for s in summary})
    eps_to_delta = {s["epsilon"]: s["epsilon_value"] for s in summary}
    ax.set_xticks(all_eps)
    ax.set_xticklabels([f"{e:.4f}\n(Δ={eps_to_delta[e]})" for e in all_eps])

    out_png = output_dir / "verification_time_errorbars_multi_model.png"
    plt.tight_layout()
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run multi-model epsilon timing sweeps and compute error margins"
    )
    parser.add_argument("--image-idx", type=int, default=0, help="Starting image index")
    parser.add_argument("--trials", type=int, default=5, help="Trials per epsilon per model")
    parser.add_argument("--timeout-mins", type=float, default=30.0, help="Timeout per trial in minutes")
    parser.add_argument(
        "--epsilon-values",
        nargs="*",
        type=int,
        default=[1, 3, 5, 10],
        help="Epsilon magnitudes in pixel delta units",
    )
    parser.add_argument(
        "--use-raw-epsilon",
        action="store_true",
        help="Use epsilon-values directly instead of delta/255",
    )
    parser.add_argument(
        "--num-perturb-pixels",
        type=int,
        default=10,
        help="Number of perturbed pixels",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="examples/MNIST_examples/outputs/multi_model_epsilon_sweep",
        help="Output directory",
    )
    args = parser.parse_args()

    device = torch.device("cpu")
    timeout_s = args.timeout_mins * 60.0
    epsilons = convert_epsilon_values(args.epsilon_values, args.use_raw_epsilon)

    model_order = [
        "snn_mnist_rate_best",
        "mnist ftf",
        "snn_mnist_t5_best",
        "snn_mmnist_t50_best",
    ]

    cwd = Path.cwd()
    if cwd.name == "MNIST_examples":
        ckpt_base = Path("checkpoints")
    else:
        ckpt_base = Path("examples/MNIST_examples/checkpoints")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 96)
    print("MULTI-MODEL VERIFICATION TIMING SWEEP")
    print("Models:", model_order)
    print("Epsilon deltas:", args.epsilon_values)
    print("Epsilon used:", [f"{e:.6f}" for e in epsilons])
    print(f"Perturbed pixels: {args.num_perturb_pixels}")
    print(f"Trials per epsilon/model: {args.trials}")
    print(f"Timeout per trial: {args.timeout_mins} mins")
    print("=" * 96)

    all_rows: list[dict] = []
    for model_alias in model_order:
        checkpoint = resolve_checkpoint(ckpt_base, model_alias)
        if not checkpoint.exists():
            print(f"Skipping {model_alias}: missing checkpoint {checkpoint}")
            continue

        print(f"\nRunning model: {model_alias} ({checkpoint.name})")
        rows = run_sweep_for_model(
            model_alias=model_alias,
            checkpoint_path=checkpoint,
            epsilons=epsilons,
            epsilon_values=args.epsilon_values,
            trials=args.trials,
            base_image_idx=args.image_idx,
            num_perturb_pixels=args.num_perturb_pixels,
            timeout_s=timeout_s,
            device=device,
        )
        all_rows.extend(rows)

    if not all_rows:
        raise RuntimeError("No trials executed. Check checkpoint paths.")

    summary = summarize(all_rows)

    raw_csv = save_raw_csv(all_rows, output_dir)
    summary_csv = save_summary_csv(summary, output_dir)
    summary_json = save_summary_json(summary, output_dir)
    plot_path = plot_errorbars(summary, output_dir)

    print("\nSaved files:")
    print(f"  - {raw_csv}")
    print(f"  - {summary_csv}")
    print(f"  - {summary_json}")
    print(f"  - {plot_path}")

    print("\nPer-model/epsilon summary:")
    for s in sorted(summary, key=lambda x: (x["model_alias"], x["epsilon"])):
        print(
            f"  {s['model_alias']} | eps={s['epsilon']:.6f} (Δ={s['epsilon_value']}) | "
            f"n={s['num_trials']} | mean={s['mean_time']:.3f}s | std={s['std_time']:.3f}s | "
            f"diff_sigma={s['diff_sigma']:.3f}s"
        )


if __name__ == "__main__":
    main()
