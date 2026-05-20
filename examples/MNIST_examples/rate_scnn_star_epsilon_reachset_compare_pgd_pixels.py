"""
MNIST Rate-Coding Reachable-Set Comparison Across Epsilon Levels (PGD Pixel Selection)

This script uses a PGD attack ONLY to select which pixels to perturb, then runs
star-set reachability for epsilon levels E=[1,3,5]/255 (default).

Pipeline:
1) Load trained MNIST rate-coded SNN and one test image
2) Run PGD to obtain saliency over pixels (|delta|)
3) Select top-k pixel indices from PGD perturbation
4) For each epsilon in sweep, perturb ONLY those selected pixels and compute output reachable set
5) Save plots + CSV/JSON summaries

Usage:
    uv run python examples/MNIST_examples/rate_scnn_star_epsilon_reachset_compare_pgd_pixels.py

    uv run python examples/MNIST_examples/rate_scnn_star_epsilon_reachset_compare_pgd_pixels.py \
        --image-idx 0 --epsilon-values 1 3 5 --num-perturb-pixels 10 \
        --pgd-eps-value 8 --pgd-steps 20
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.snn_decomp.sets import Star
from rate_scnn_star_rep import (  # noqa: E402
    compute_reachability_rate_coding,
    load_model,
    load_test_image,
    visualize_output_bounds2,
)


def convert_epsilon_values(epsilon_values: list[int], use_raw_epsilon: bool) -> list[float]:
    if use_raw_epsilon:
        return [float(v) for v in epsilon_values]
    return [float(v) / 255.0 for v in epsilon_values]


def create_input_star_from_indices(
    image: np.ndarray,
    epsilon: float,
    perturb_indices: np.ndarray,
) -> tuple[Star, tuple, list[tuple[int, int, int]]]:
    """Create star bounds by perturbing exactly the provided flat pixel indices."""
    image_flat = image.flatten()
    input_shape = image.shape

    lb = image_flat.copy()
    ub = image_flat.copy()

    for idx in perturb_indices:
        idx_int = int(idx)
        lb[idx_int] = np.clip(image_flat[idx_int] - epsilon, 0.0, 1.0)
        ub[idx_int] = np.clip(image_flat[idx_int] + epsilon, 0.0, 1.0)

    C, H, W = input_shape
    perturbed_pixel_coords = []
    for idx in perturb_indices:
        idx_int = int(idx)
        c = idx_int // (H * W)
        rem = idx_int % (H * W)
        y = rem // W
        x = rem % W
        perturbed_pixel_coords.append((int(c), int(y), int(x)))

    return Star.from_bounds(lb, ub), input_shape, perturbed_pixel_coords


def select_pixels_with_pgd(
    model: torch.nn.Module,
    image: np.ndarray,
    true_label: int,
    num_perturb_pixels: int,
    pgd_eps: float,
    pgd_alpha: float,
    pgd_steps: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run untargeted PGD to score pixels by |delta|.

    Returns:
      topk_indices: selected flat pixel indices
      delta_abs_flat: |delta| over all flattened pixels
    """
    model.eval()

    x0 = torch.tensor(image, dtype=torch.float32, device=device).unsqueeze(0)  # (1,1,28,28)
    y = torch.tensor([true_label], dtype=torch.long, device=device)

    delta = torch.zeros_like(x0, requires_grad=True)

    for _ in range(pgd_steps):
        x_adv = torch.clamp(x0 + delta, 0.0, 1.0)
        out_rec = model(x_adv)
        logits = out_rec.mean(dim=0)  # (1,10)

        # Untargeted PGD: maximize CE loss on true label
        loss = F.cross_entropy(logits, y)

        loss.backward()
        with torch.no_grad():
            delta += pgd_alpha * delta.grad.sign()
            delta.clamp_(-pgd_eps, pgd_eps)
            delta.copy_(torch.clamp(x0 + delta, 0.0, 1.0) - x0)
        delta.grad.zero_()

    delta_abs_flat = delta.detach().abs().view(-1).cpu().numpy()

    k = min(num_perturb_pixels, delta_abs_flat.shape[0])
    topk_indices = np.argsort(delta_abs_flat)[-k:]
    topk_indices = np.sort(topk_indices)

    return topk_indices, delta_abs_flat


def compute_degradation_metrics(output_lb: np.ndarray, output_ub: np.ndarray, true_label: int) -> dict:
    widths = output_ub - output_lb
    other_classes = [c for c in range(len(output_lb)) if c != true_label]

    true_lb = float(output_lb[true_label])
    best_other_ub = float(np.max(output_ub[other_classes])) if other_classes else float("nan")
    robust_margin = true_lb - best_other_ub

    return {
        "mean_width": float(np.mean(widths)),
        "max_width": float(np.max(widths)),
        "true_class_lb": true_lb,
        "true_class_ub": float(output_ub[true_label]),
        "best_other_ub": best_other_ub,
        "robust_margin": robust_margin,
    }


def plot_summary(results: list[dict], output_dir: Path) -> None:
    eps = [r["epsilon"] for r in results]
    eps_labels = [r["epsilon_value"] for r in results]

    mean_width = [r["mean_width"] for r in results]
    max_width = [r["max_width"] for r in results]
    robust_margin = [r["robust_margin"] for r in results]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(eps, mean_width, marker="o", linewidth=2, label="Mean class width")
    ax.plot(eps, max_width, marker="s", linewidth=2, label="Max class width")
    ax.set_xlabel("Epsilon")
    ax.set_ylabel("Reachable-set width (output rate)")
    ax.set_title("Reachable-Set Size vs Epsilon (PGD-selected pixels)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    ax.set_xticks(eps)
    ax.set_xticklabels([f"{e:.4f}\n(Δ={d})" for e, d in zip(eps, eps_labels)])
    plt.tight_layout()
    width_path = output_dir / "reachable_set_width_vs_epsilon.png"
    plt.savefig(width_path, dpi=150, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(eps, robust_margin, marker="o", linewidth=2, color="tab:red")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2, label="Decision boundary")
    ax.set_xlabel("Epsilon")
    ax.set_ylabel("Robust margin (true LB - best other UB)")
    ax.set_title("Robust Margin vs Epsilon (PGD-selected pixels)")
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
    csv_path = output_dir / "epsilon_reachset_comparison.csv"
    json_path = output_dir / "epsilon_reachset_comparison.json"

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epsilon",
            "epsilon_value",
            "num_perturb_pixels",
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
        description="MNIST Reachable-Set Comparison with PGD-selected perturbation pixels"
    )
    parser.add_argument("--image-idx", type=int, default=0, help="Single test image index")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint path")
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
    parser.add_argument("--num-perturb-pixels", type=int, default=10, help="Top-k PGD-selected pixels")
    parser.add_argument("--pgd-eps-value", type=int, default=8, help="PGD budget in pixel delta units")
    parser.add_argument("--pgd-alpha-value", type=float, default=1.0, help="PGD step size in pixel delta units")
    parser.add_argument("--pgd-steps", type=int, default=20, help="PGD iterations")
    parser.add_argument("--verbose", action="store_true", help="Verbose reachability output")

    args = parser.parse_args()
    device = torch.device("cpu")

    epsilons = convert_epsilon_values(args.epsilon_values, args.use_raw_epsilon)
    pgd_eps = float(args.pgd_eps_value) / 255.0
    pgd_alpha = float(args.pgd_alpha_value) / 255.0

    cwd = Path.cwd()
    if cwd.name == "MNIST_examples":
        output_dir = Path("outputs/rate_star_epsilon_reachset_compare_pgd_pixels")
        if args.checkpoint is None:
            args.checkpoint = "checkpoints/snn_mnist_rate_best.pth"
    else:
        output_dir = Path("examples/MNIST_examples/outputs/rate_star_epsilon_reachset_compare_pgd_pixels")
        if args.checkpoint is None:
            args.checkpoint = "examples/MNIST_examples/checkpoints/snn_mnist_rate_best.pth"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("MNIST REACHABLE-SET EPSILON COMPARISON (PGD PIXEL SELECTION)")
    print(f"Image index: {args.image_idx}")
    print(f"Epsilon deltas: {args.epsilon_values}")
    print(f"Epsilon used: {[f'{e:.6f}' for e in epsilons]}")
    print(f"Top-k pixels: {args.num_perturb_pixels}")
    print(f"PGD config: eps={pgd_eps:.6f} (Δ={args.pgd_eps_value}), alpha={pgd_alpha:.6f}, steps={args.pgd_steps}")
    print("=" * 80)

    model = load_model(args.checkpoint, device)
    num_steps = getattr(model, "num_steps", 25)

    image, true_label = load_test_image(args.image_idx)
    print(f"Using fixed sample image_idx={args.image_idx}, true_label={true_label}")

    perturb_indices, delta_abs_flat = select_pixels_with_pgd(
        model=model,
        image=image,
        true_label=int(true_label),
        num_perturb_pixels=args.num_perturb_pixels,
        pgd_eps=pgd_eps,
        pgd_alpha=pgd_alpha,
        pgd_steps=args.pgd_steps,
        device=device,
    )

    with (output_dir / "pgd_selected_pixels.json").open("w") as f:
        json.dump(
            {
                "image_idx": int(args.image_idx),
                "true_label": int(true_label),
                "num_perturb_pixels": int(args.num_perturb_pixels),
                "pgd_eps": float(pgd_eps),
                "pgd_alpha": float(pgd_alpha),
                "pgd_steps": int(args.pgd_steps),
                "selected_indices": [int(v) for v in perturb_indices.tolist()],
                "selected_scores_abs_delta": [
                    float(delta_abs_flat[int(v)]) for v in perturb_indices.tolist()
                ],
            },
            f,
            indent=2,
        )

    print(f"Selected {len(perturb_indices)} PGD-based pixels (saved to pgd_selected_pixels.json)")

    results = []
    for epsilon, epsilon_value in zip(epsilons, args.epsilon_values):
        print(f"\n--- epsilon={epsilon:.6f} (Δ={epsilon_value}) ---")

        input_star, input_shape, _ = create_input_star_from_indices(
            image=image,
            epsilon=epsilon,
            perturb_indices=perturb_indices,
        )

        output_star, vertex_outputs, _ = compute_reachability_rate_coding(
            model=model,
            input_star=input_star,
            input_shape=input_shape,
            num_steps=num_steps,
            device=device,
            verbose=args.verbose,
        )

        eps_dir = output_dir / f"epsilon_delta_{epsilon_value}"
        eps_dir.mkdir(parents=True, exist_ok=True)
        visualize_output_bounds2(
            output_star=output_star,
            vertex_outputs=vertex_outputs,
            num_steps=num_steps,
            output_dir=eps_dir,
        )

        output_lb = output_star.state_lb
        output_ub = output_star.state_ub
        metrics = compute_degradation_metrics(output_lb, output_ub, int(true_label))

        results.append({
            "epsilon": float(epsilon),
            "epsilon_value": int(epsilon_value),
            "num_perturb_pixels": int(args.num_perturb_pixels),
            "num_vertices": int(len(vertex_outputs)),
            "output_lb": output_lb.tolist(),
            "output_ub": output_ub.tolist(),
            **metrics,
        })

        print(
            f"  Vertices={len(vertex_outputs)} | mean_width={metrics['mean_width']:.6f} | "
            f"max_width={metrics['max_width']:.6f} | robust_margin={metrics['robust_margin']:.6f}"
        )

    plot_summary(results, output_dir)
    save_results(results, output_dir)

    print("\nSummary:")
    for r in results:
        print(
            f"  eps={r['epsilon']:.6f} (Δ={r['epsilon_value']}) | vertices={r['num_vertices']} | "
            f"mean_width={r['mean_width']:.6f} | max_width={r['max_width']:.6f} | "
            f"robust_margin={r['robust_margin']:.6f}"
        )
    print(f"\nAll outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
