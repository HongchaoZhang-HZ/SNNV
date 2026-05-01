"""
CIFAR10 Rate-Coding Reachable-Set Comparison Across Epsilon Levels

Step-2 verification script for methodology:
- Choose random 10 perturbed pixels (seeded, same subset across all epsilons)
- Sweep epsilon levels [1, 3, 5] / 255 by default
- Compute output reachable sets via star-set vertex enumeration
- Quantify degradation as output bound growth and robust margin reduction

    NOTE: PROLLY DONT NEED THIS ANYMORE

Usage:
    uv run python examples/CIFAR10/rate_cifar10_epsilon_reachset_compare.py

    uv run python examples/CIFAR10/rate_cifar10_epsilon_reachset_compare.py \
      --image-idx 0 --epsilon-values 1 3 5 --num-perturb-pixels 10 --seed 42
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from rate_cifar10_rep import (  # noqa: E402
    compute_reachability_rate_coding,
    create_input_star,
    load_model,
    load_test_image,
    visualize_output_bounds,
)


def convert_epsilon_values(epsilon_values: list[int], use_raw_epsilon: bool) -> list[float]:
    """Convert integer pixel deltas to epsilon used by verifier."""
    if use_raw_epsilon:
        return [float(v) for v in epsilon_values]
    return [float(v) / 255.0 for v in epsilon_values]


def compute_degradation_metrics(output_lb: np.ndarray, output_ub: np.ndarray, true_label: int) -> dict:
    """Compute summary metrics describing reachable-set expansion/degradation."""
    widths = output_ub - output_lb

    other_classes = [c for c in range(len(output_lb)) if c != true_label]
    best_other_ub = float(np.max(output_ub[other_classes])) if other_classes else float("nan")
    true_lb = float(output_lb[true_label])
    robust_margin = true_lb - best_other_ub

    return {
        "mean_width": float(np.mean(widths)),
        "max_width": float(np.max(widths)),
        "true_class_lb": true_lb,
        "true_class_ub": float(output_ub[true_label]),
        "best_other_ub": best_other_ub,
        "robust_margin": robust_margin,
    }


def plot_summary(results: list[dict], true_label: int, output_dir: Path) -> None:
    """Create summary plots for output-set growth and degradation trend."""
    eps = [r["epsilon"] for r in results]
    eps_labels = [r["epsilon_value"] for r in results]
    mean_width = [r["mean_width"] for r in results]
    max_width = [r["max_width"] for r in results]
    robust_margin = [r["robust_margin"] for r in results]

    # Plot 1: Width growth
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(eps, mean_width, marker="o", linewidth=2, label="Mean class width")
    ax.plot(eps, max_width, marker="s", linewidth=2, label="Max class width")
    ax.set_xlabel("Epsilon")
    ax.set_ylabel("Reachable-set width (output rate)")
    ax.set_title("CIFAR10 Reachable-Set Size vs Epsilon")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    ax.set_xticks(eps)
    ax.set_xticklabels([f"{e:.4f}\n(Δ={d})" for e, d in zip(eps, eps_labels)])
    plt.tight_layout()
    width_path = output_dir / "reachable_set_width_vs_epsilon.png"
    plt.savefig(width_path, dpi=150, bbox_inches="tight")
    plt.close()

    # Plot 2: Robust margin trend (true class LB - best other UB)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(eps, robust_margin, marker="o", linewidth=2, color="tab:red")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2, label="Decision boundary")
    ax.set_xlabel("Epsilon")
    ax.set_ylabel(f"Robust margin for true class {true_label}")
    ax.set_title("Robust Margin Degradation vs Epsilon")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    ax.set_xticks(eps)
    ax.set_xticklabels([f"{e:.4f}\n(Δ={d})" for e, d in zip(eps, eps_labels)])
    plt.tight_layout()
    margin_path = output_dir / "robust_margin_vs_epsilon.png"
    plt.savefig(margin_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved summary plots to: {width_path} and {margin_path}")


def save_results(results: list[dict], output_dir: Path) -> None:
    """Save per-epsilon results to CSV and JSON."""
    csv_path = output_dir / "epsilon_reachset_comparison.csv"
    json_path = output_dir / "epsilon_reachset_comparison.json"

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epsilon",
            "epsilon_value",
            "num_perturb_pixels",
            "seed",
            "image_idx",
            "true_label",
            "num_vertices",
            "mean_width",
            "max_width",
            "true_class_lb",
            "true_class_ub",
            "best_other_ub",
            "robust_margin",
            "output_lb",
            "output_ub",
        ])
        for r in results:
            writer.writerow([
                f"{r['epsilon']:.6f}",
                r["epsilon_value"],
                r["num_perturb_pixels"],
                r["seed"],
                r["image_idx"],
                r["true_label"],
                r["num_vertices"],
                f"{r['mean_width']:.6f}",
                f"{r['max_width']:.6f}",
                f"{r['true_class_lb']:.6f}",
                f"{r['true_class_ub']:.6f}",
                f"{r['best_other_ub']:.6f}",
                f"{r['robust_margin']:.6f}",
                json.dumps([round(v, 6) for v in r["output_lb"]]),
                json.dumps([round(v, 6) for v in r["output_ub"]]),
            ])

    json_rows = []
    for r in results:
        json_rows.append({
            "epsilon": round(r["epsilon"], 6),
            "epsilon_value": r["epsilon_value"],
            "num_perturb_pixels": r["num_perturb_pixels"],
            "seed": r["seed"],
            "image_idx": r["image_idx"],
            "true_label": r["true_label"],
            "num_vertices": r["num_vertices"],
            "mean_width": round(r["mean_width"], 6),
            "max_width": round(r["max_width"], 6),
            "true_class_lb": round(r["true_class_lb"], 6),
            "true_class_ub": round(r["true_class_ub"], 6),
            "best_other_ub": round(r["best_other_ub"], 6),
            "robust_margin": round(r["robust_margin"], 6),
            "output_lb": [round(v, 6) for v in r["output_lb"]],
            "output_ub": [round(v, 6) for v in r["output_ub"]],
        })

    with json_path.open("w") as f:
        json.dump(json_rows, f, indent=2)

    print(f"Saved results to: {csv_path} and {json_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CIFAR10 Reachable-Set Comparison Across Epsilon Levels"
    )
    parser.add_argument("--image-idx", type=int, default=0, help="Single test image index")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint path")
    parser.add_argument(
        "--epsilon-values",
        nargs="*",
        type=int,
        default=[1, 3, 5],
        help="Pixel-delta epsilon levels (default interpreted as delta/255)",
    )
    parser.add_argument(
        "--use-raw-epsilon",
        action="store_true",
        help="Interpret --epsilon-values directly, instead of delta/255",
    )
    parser.add_argument(
        "--num-perturb-pixels",
        type=int,
        default=10,
        help="Number of random perturbed pixels",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for random perturbed pixel subset")
    parser.add_argument("--verbose", action="store_true", help="Verbose reachability output")

    args = parser.parse_args()
    device = torch.device("cpu")

    epsilons = convert_epsilon_values(args.epsilon_values, args.use_raw_epsilon)

    cwd = Path.cwd()
    if cwd.name == "CIFAR10":
        output_dir = Path("outputs/rate_star_epsilon_reachset_compare")
        if args.checkpoint is None:
            args.checkpoint = "checkpoints/snn_cifar10_rate_best.pth"
    else:
        output_dir = Path("examples/CIFAR10/outputs/rate_star_epsilon_reachset_compare")
        if args.checkpoint is None:
            args.checkpoint = "examples/CIFAR10/checkpoints/snn_cifar10_rate_best.pth"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("CIFAR10 REACHABLE-SET COMPARISON ACROSS EPSILON LEVELS")
    print(f"Image index: {args.image_idx}")
    print(f"Epsilon deltas: {args.epsilon_values}")
    print(f"Epsilon used: {[f'{e:.6f}' for e in epsilons]}")
    print(f"Random perturbed pixels: {args.num_perturb_pixels}, seed={args.seed}")
    print("=" * 80)

    model = load_model(args.checkpoint, device)
    num_steps = getattr(model, "num_steps", 25)

    image, true_label = load_test_image(args.image_idx)
    print(f"Using fixed sample image_idx={args.image_idx}, true_label={true_label}")

    results = []
    for epsilon, epsilon_value in zip(epsilons, args.epsilon_values):
        print(f"\n--- epsilon={epsilon:.6f} (Δ={epsilon_value}) ---")

        # Fixed random subset across epsilon values by reusing same seed
        input_star, input_shape, perturbed_pixels = create_input_star(
            image=image,
            epsilon=epsilon,
            num_perturb_pixels=args.num_perturb_pixels,
            seed=args.seed,
        )

        output_star, vertex_outputs, _ = compute_reachability_rate_coding(
            model=model,
            input_star=input_star,
            input_shape=input_shape,
            num_steps=num_steps,
            device=device,
            verbose=args.verbose,
        )

        # Save per-epsilon output bound visualization in separate subdir
        eps_dir = output_dir / f"epsilon_delta_{epsilon_value}"
        eps_dir.mkdir(parents=True, exist_ok=True)
        visualize_output_bounds(
            output_star=output_star,
            vertex_outputs=vertex_outputs,
            num_steps=num_steps,
            output_dir=eps_dir,
        )

        output_lb = output_star.state_lb
        output_ub = output_star.state_ub
        metrics = compute_degradation_metrics(output_lb=output_lb, output_ub=output_ub, true_label=true_label)

        result = {
            "epsilon": float(epsilon),
            "epsilon_value": int(epsilon_value),
            "num_perturb_pixels": int(args.num_perturb_pixels),
            "seed": int(args.seed),
            "image_idx": int(args.image_idx),
            "true_label": int(true_label),
            "num_vertices": int(len(vertex_outputs)),
            "perturbed_pixels": [[int(v) for v in p] for p in perturbed_pixels],
            "output_lb": output_lb.tolist(),
            "output_ub": output_ub.tolist(),
            **metrics,
        }
        results.append(result)

        print(
            f"  Vertices={result['num_vertices']} | mean_width={result['mean_width']:.6f} | "
            f"max_width={result['max_width']:.6f} | robust_margin={result['robust_margin']:.6f}"
        )

    # Save one copy of the shared random perturbed pixel coordinates
    with (output_dir / "shared_perturbed_pixels.json").open("w") as f:
        json.dump(
            {
                "image_idx": args.image_idx,
                "seed": args.seed,
                "num_perturb_pixels": args.num_perturb_pixels,
                "pixel_coordinates_chw": results[0]["perturbed_pixels"] if results else [],
            },
            f,
            indent=2,
        )

    plot_summary(results=results, true_label=true_label, output_dir=output_dir)
    save_results(results=results, output_dir=output_dir)

    print("\nSummary:")
    for r in results:
        print(
            f"  eps={r['epsilon']:.6f} (Δ={r['epsilon_value']}) | "
            f"mean_width={r['mean_width']:.6f} | max_width={r['max_width']:.6f} | "
            f"robust_margin={r['robust_margin']:.6f}"
        )
    print(f"\nAll outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
