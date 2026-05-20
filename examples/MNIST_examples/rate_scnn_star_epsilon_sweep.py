"""
MNIST Rate-Coding Star Set Verification Epsilon Sweep

Measure verification time as a function of perturbation magnitude epsilon,
reusing the existing explicit vertex-enumeration timing/timeout workflow.

Default perturbation levels are pixel deltas [1, 3, 5], interpreted as
normalized epsilon values delta/255 for MNIST (unless --use-raw-epsilon is set).

Usage:
    uv run python examples/MNIST_examples/rate_scnn_star_epsilon_sweep.py \
        --image-idx 0 \
        --checkpoint examples/MNIST_examples/checkpoints/snn_mnist_rate_best.pth \
        --num-perturb-pixels 10 \
        --epsilon-values 1 3 5 \
        --trials 10 \
        --timeout-mins 30
"""

import argparse
import csv
import faulthandler
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

faulthandler.enable()
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from rate_scnn_star_rep import (
    create_input_star,
    enumerate_star_vertices,
    load_model,
    load_test_image,
)


def run_model_rate(
    model: torch.nn.Module,
    image_flat: np.ndarray,
    input_shape: tuple,
    device: torch.device,
) -> np.ndarray:
    """Run the rate-coded SNN and return mean logits."""
    x = torch.tensor(image_flat.reshape(input_shape), dtype=torch.float32)
    x = x.unsqueeze(0).to(device)
    with torch.no_grad():
        out_rec = model(x)
        logits = out_rec.mean(dim=0).squeeze(0)
    return logits.cpu().numpy()


def convert_epsilon_values(epsilon_values: list[int], use_raw_epsilon: bool) -> list[float]:
    """Convert integer pixel deltas to epsilon values used by the verifier."""
    if use_raw_epsilon:
        return [float(v) for v in epsilon_values]
    return [float(v) / 255.0 for v in epsilon_values]


def verify_epsilon_sweep(
    model: torch.nn.Module,
    epsilons: list[float],
    epsilon_values: list[int],
    num_perturb_pixels: int,
    device: torch.device,
    timeout_s: float,
    trials: int,
    base_image_idx: int,
    stop_on_timeout: bool,
):
    """Run verification timing across epsilon settings with multiple trials."""
    results = []
    total_trial_ctr = 0

    for epsilon, epsilon_value in zip(epsilons, epsilon_values):
        print(f"\n--- epsilon={epsilon:.6f} (delta={epsilon_value}) ---")
        trial_times = []
        timeout_hit = False

        for trial_idx in range(1, trials + 1):
            total_trial_ctr += 1
            image_idx = (base_image_idx + total_trial_ctr - 1) % 10000
            image, label = load_test_image(image_idx)

            input_star, input_shape, _ = create_input_star(
                image=image,
                epsilon=epsilon,
                num_perturb_pixels=num_perturb_pixels,
            )
            vertices = enumerate_star_vertices(input_star)
            vertex_count = len(vertices)

            start = time.perf_counter()
            vertex_outputs = []
            timed_out = False

            for idx, vertex in enumerate(vertices):
                logits = run_model_rate(
                    model=model,
                    image_flat=vertex,
                    input_shape=input_shape,
                    device=device,
                )
                vertex_outputs.append(logits)

                elapsed = time.perf_counter() - start
                if elapsed > timeout_s:
                    timed_out = True
                    break

            elapsed = time.perf_counter() - start

            if timed_out:
                print(
                    f"  Trial {trial_idx:2d} (img {image_idx}): TIMEOUT after {elapsed:.1f}s "
                    f"(processed {idx + 1}/{vertex_count} vertices)"
                )
                results.append({
                    "epsilon": epsilon,
                    "epsilon_value": epsilon_value,
                    "trial": trial_idx,
                    "status": "timeout",
                    "elapsed": elapsed,
                    "vertices": vertex_count,
                    "processed": idx + 1,
                    "image_idx": image_idx,
                    "label": label,
                    "num_perturb_pixels": num_perturb_pixels,
                })
                timeout_hit = True
                break

            vertex_outputs = np.stack(vertex_outputs, axis=0)
            output_lb = vertex_outputs.min(axis=0)
            output_ub = vertex_outputs.max(axis=0)

            print(
                f"  Trial {trial_idx:2d} (img {image_idx}): time={elapsed:.3f}s | vertices={vertex_count:4d} | "
                f"bounds range (mean)={(output_ub - output_lb).mean():.4f}"
            )

            trial_times.append(elapsed)
            results.append({
                "epsilon": epsilon,
                "epsilon_value": epsilon_value,
                "trial": trial_idx,
                "status": "ok",
                "elapsed": elapsed,
                "vertices": vertex_count,
                "processed": vertex_count,
                "image_idx": image_idx,
                "label": label,
                "num_perturb_pixels": num_perturb_pixels,
            })

        if trial_times:
            print(
                f"  epsilon={epsilon:.6f}: mean={np.mean(trial_times):.3f}s, "
                f"std={np.std(trial_times):.3f}s over {len(trial_times)} trials"
            )

        if timeout_hit and stop_on_timeout:
            break

    return results


def plot_timings(results: list, output_dir: Path):
    """Plot verification time vs epsilon with mean/std error bars."""
    completed = [r for r in results if r.get("status") == "ok"]
    if not completed:
        print("No completed runs to plot.")
        return

    by_eps = {}
    by_eps_vertices = {}
    by_eps_value = {}
    for r in completed:
        eps = r["epsilon"]
        by_eps.setdefault(eps, []).append(r["elapsed"])
        by_eps_vertices.setdefault(eps, []).append(r["vertices"])
        by_eps_value[eps] = r["epsilon_value"]

    epsilons = sorted(by_eps.keys())
    times_mean = [np.mean(by_eps[e]) for e in epsilons]
    times_std = [np.std(by_eps[e]) for e in epsilons]
    vertices_mean = [np.mean(by_eps_vertices[e]) for e in epsilons]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.errorbar(
        epsilons,
        times_mean,
        yerr=times_std,
        marker="o",
        linewidth=2,
        label="Verification time",
    )
    ax1.set_xlabel("Epsilon")
    ax1.set_ylabel("Time (s)")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(
        epsilons,
        vertices_mean,
        marker="s",
        linestyle="--",
        color="tab:red",
        label="Mean vertices",
    )
    ax2.set_ylabel("Mean vertices enumerated")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    # Show pixel-delta ticks for readability
    tick_labels = [f"{e:.4f}\n(Δ={by_eps_value[e]})" for e in epsilons]
    ax1.set_xticks(epsilons)
    ax1.set_xticklabels(tick_labels)

    plt.title("Verification Time vs Epsilon (Rate-Coded SNN)")
    output_path = output_dir / "verification_time_vs_epsilon.png"
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved timing plot to: {output_path}")


def save_results(results: list, output_dir: Path):
    """Save per-trial data to CSV and JSON with >=3 decimal timing precision."""
    csv_path = output_dir / "epsilon_timings.csv"
    json_path = output_dir / "epsilon_timings.json"

    fieldnames = [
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

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "epsilon": f"{r.get('epsilon', 0.0):.6f}",
                "epsilon_value": r.get("epsilon_value"),
                "trial": r.get("trial"),
                "status": r.get("status"),
                "elapsed_s": f"{r.get('elapsed', 0.0):.3f}",
                "vertices": r.get("vertices"),
                "processed": r.get("processed"),
                "image_idx": r.get("image_idx"),
                "label": r.get("label"),
                "num_perturb_pixels": r.get("num_perturb_pixels"),
            })

    json_rows = []
    for r in results:
        json_rows.append({
            "epsilon": round(r.get("epsilon", 0.0), 6),
            "epsilon_value": r.get("epsilon_value"),
            "trial": r.get("trial"),
            "status": r.get("status"),
            "elapsed_s": round(r.get("elapsed", 0.0), 3),
            "vertices": r.get("vertices"),
            "processed": r.get("processed"),
            "image_idx": r.get("image_idx"),
            "label": r.get("label"),
            "num_perturb_pixels": r.get("num_perturb_pixels"),
        })

    with json_path.open("w") as f:
        json.dump(json_rows, f, indent=2)

    print(f"Saved results to: {csv_path} and {json_path}")


def main():
    parser = argparse.ArgumentParser(
        description="MNIST Rate-Coding Star Set Verification Epsilon Sweep"
    )
    parser.add_argument(
        "--image-idx",
        type=int,
        default=0,
        help="Starting test image index (advances each trial)",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint path")
    parser.add_argument(
        "--num-perturb-pixels",
        type=int,
        default=10,
        help="Number of perturbed pixels for each trial",
    )
    parser.add_argument(
        "--epsilon-values",
        nargs="*",
        type=int,
        default=[1, 3, 5],
        help="Pixel-delta epsilon levels (e.g., 1 3 5)",
    )
    parser.add_argument(
        "--use-raw-epsilon",
        action="store_true",
        help="Interpret epsilon-values directly, instead of delta/255",
    )
    parser.add_argument("--trials", type=int, default=10, help="Trials per epsilon setting")
    parser.add_argument("--timeout-mins", type=float, default=30.0, help="Timeout per setting (minutes)")
    parser.add_argument(
        "--stop-on-timeout",
        action="store_true",
        help="Stop sweep at first timeout",
    )

    args = parser.parse_args()

    device = torch.device("cpu")
    timeout_s = args.timeout_mins * 60.0
    epsilons = convert_epsilon_values(args.epsilon_values, args.use_raw_epsilon)

    cwd = Path.cwd()
    if cwd.name == "MNIST_examples":
        output_dir = Path("outputs/rate_star_epsilon_sweep")
        if args.checkpoint is None:
            args.checkpoint = "checkpoints/snn_mnist_rate_best.pth"
    else:
        output_dir = Path("examples/MNIST_examples/outputs/rate_star_epsilon_sweep")
        if args.checkpoint is None:
            args.checkpoint = "examples/MNIST_examples/checkpoints/snn_mnist_rate_best.pth"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("MNIST RATE-CODING STAR SET EPSILON SWEEP")
    print("Epsilon values (delta):", args.epsilon_values)
    print("Epsilon used:", [f"{e:.6f}" for e in epsilons])
    print(f"Trials per epsilon: {args.trials}")
    print(f"Perturbed pixels (k): {args.num_perturb_pixels}")
    print(f"Timeout per setting: {args.timeout_mins} minutes")
    print(f"Starting image idx: {args.image_idx} (advances each trial)")
    print("=" * 80)

    model = load_model(args.checkpoint, device)

    results = verify_epsilon_sweep(
        model=model,
        epsilons=epsilons,
        epsilon_values=args.epsilon_values,
        num_perturb_pixels=args.num_perturb_pixels,
        device=device,
        timeout_s=timeout_s,
        trials=args.trials,
        base_image_idx=args.image_idx,
        stop_on_timeout=args.stop_on_timeout,
    )

    plot_timings(results, output_dir)
    save_results(results, output_dir)

    print("\nSummary:")
    for r in results:
        print(
            f"  eps={r['epsilon']:.6f} (Δ={r['epsilon_value']}) | trial={r.get('trial', '-'):>2} | "
            f"img={r.get('image_idx', '-'):>4} | vertices={r['vertices']:>4} | "
            f"processed={r.get('processed', r['vertices']):>4} | time={r['elapsed']:.3f}s | {r['status']}"
        )


if __name__ == "__main__":
    main()
