"""
FTF All-Layers Reachability Bounds (MNIST CNN)

This script computes star-set reachability for a first-to-fire (FTF) MNIST model
and visualizes lower/upper first-fire-time limits for leaky layers and output layer.

For each selected layer, it computes per-neuron bounds across all input-star vertices:
  - lower bound: earliest possible first-fire time (t_min)
  - upper bound: latest possible first-fire time (t_max)

Usage:
  uv run python examples/MNIST_examples/ftf_all_layers_reachability_bounds.py \
      --image-idx 0 --epsilon 0.03 --num-perturb-pixels 10
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.sets.ftf_star_rep_cnn import FTFStarRepCNN

from ftf_scnn_star_rep import (
    create_input_star,
    load_model,
    load_test_image,
    visualize_input_perturbations,
)


def _resolve_default_checkpoint(candidates: List[Path]) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _layer_sort_key(name: str) -> Tuple[int, str]:
    match = re.search(r"(\d+)$", name)
    return (int(match.group(1)) if match else 10_000, name)


def _flatten_vertex_time_features(activations: np.ndarray) -> np.ndarray:
    """Convert (V,T,C,H,W) or (V,T,F) to (V,T,F)."""
    if activations.ndim == 5:
        vertices, time_steps, channels, height, width = activations.shape
        return activations.reshape(vertices, time_steps, channels * height * width)
    if activations.ndim == 3:
        return activations
    raise ValueError(f"Unsupported activation shape: {activations.shape}")


def _layer_threshold(layer_name: str) -> float:
    # Match existing conventions from ftf_scnn_star_rep.py:
    # - LIF/spiking layers: threshold 0.5
    # - non-spiking layers (conv/pool/linear): threshold 0.1
    return 0.5 if "leaky" in layer_name.lower() else 0.1


def _is_selected_layer(layer_name: str) -> bool:
    """Keep only leaky layers and output linear layer for plotting/summaries."""
    lname = layer_name.lower()
    if "leaky" in lname:
        return True
    return "linear" in lname


def _compute_first_fire_bounds(
    layer_name: str,
    layer_acts: np.ndarray,
) -> Dict[str, np.ndarray | float]:
    feats = _flatten_vertex_time_features(layer_acts)  # (V, T, F)
    threshold = _layer_threshold(layer_name)

    fired = feats > threshold
    has_fire = fired.any(axis=1)  # (V, F)
    first_idx = fired.argmax(axis=1)  # (V, F), 0 where no fire

    time_steps = feats.shape[1]
    first_idx = np.where(has_fire, first_idx, time_steps)

    t_min = first_idx.min(axis=0)
    t_max = first_idx.max(axis=0)

    return {
        "t_min": t_min,
        "t_max": t_max,
        "time_steps": float(time_steps),
        "threshold": float(threshold),
    }


def _plot_all_layer_bounds(
    per_layer_bounds: List[Dict],
    output_path: Path,
    max_display_neurons: int = 140,
) -> None:
    if not per_layer_bounds:
        print("No layer bounds available; skipping plot.")
        return

    n_layers = len(per_layer_bounds)
    n_cols = 2
    n_rows = int(np.ceil(n_layers / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 5.2 * n_rows))
    axes = np.array(axes).reshape(n_rows, n_cols)

    for idx, layer_item in enumerate(per_layer_bounds):
        row = idx // n_cols
        col = idx % n_cols
        ax = axes[row, col]

        layer_name = layer_item["name"]
        stats = layer_item["stats"]

        t_min = stats["t_min"]
        t_max = stats["t_max"]
        time_steps = int(stats["time_steps"])
        threshold = stats["threshold"]

        if len(t_min) > max_display_neurons:
            ids = np.linspace(0, len(t_min) - 1, max_display_neurons, dtype=int)
        else:
            ids = np.arange(len(t_min))

        lower = t_min[ids]
        upper = t_max[ids]
        center = 0.5 * (lower + upper)
        yerr = np.vstack([center - lower, upper - center])

        ax.errorbar(
            ids,
            center,
            yerr=yerr,
            fmt="o",
            markersize=3.2,
            markerfacecolor="white",
            markeredgecolor="navy",
            color="navy",
            ecolor="royalblue",
            elinewidth=1.35,
            capsize=2,
            alpha=0.9,
            label="[t_min, t_max]",
        )

        ax.plot(
            ids,
            lower,
            linestyle="None",
            marker="_",
            color="crimson",
            markersize=8,
            markeredgewidth=1.5,
            label="t_min / t_max",
        )
        ax.plot(
            ids,
            upper,
            linestyle="None",
            marker="_",
            color="crimson",
            markersize=8,
            markeredgewidth=1.5,
        )

        ax.set_title(f"{layer_name}  (thr={threshold:.1f})", fontweight="bold")
        ax.set_xlabel("Neuron index")
        ax.set_ylabel("First-fire time")
        ax.set_ylim(-0.5, time_steps + 0.5)
        ax.invert_yaxis()  # earlier times shown higher
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize="small")

    # hide extra subplot if odd
    for idx in range(n_layers, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].axis("off")

    fig.suptitle(
        "FTF Reachability Bounds (Leaky + Output)\nPer-neuron earliest/latest first-fire times",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FTF leaky/output first-fire lower/upper reachability bounds"
    )
    parser.add_argument("--image-idx", type=int, default=0, help="MNIST test image index")
    parser.add_argument("--epsilon", type=float, default=0.03, help="Input perturbation radius")
    parser.add_argument(
        "--num-perturb-pixels",
        type=int,
        default=10,
        help="Number of non-background perturbed pixels",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to FTF checkpoint")
    parser.add_argument("--verbose", action="store_true", help="Verbose reachability logging")
    args = parser.parse_args()

    device = torch.device("cpu")

    cwd = Path.cwd()
    if cwd.name == "MNIST_examples":
        base = Path(".")
        output_dir = Path("outputs/ftf_all_layers_bounds")
    else:
        base = Path("examples/MNIST_examples")
        output_dir = Path("examples/MNIST_examples/outputs/ftf_all_layers_bounds")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.checkpoint is None:
        args.checkpoint = str(
            _resolve_default_checkpoint(
                [
                    base / "checkpoints" / "snn_mnist_best.pth",
                    base / "checkpoints" / "snn_mnist_final.pth",
                ]
            )
        )

    print("=" * 88)
    print("FTF LEAKY/OUTPUT REACHABILITY BOUNDS")
    print("=" * 88)
    print(f"Checkpoint: {args.checkpoint}")

    model = load_model(args.checkpoint, device)
    num_steps = int(getattr(model, "num_steps", 25))

    image, label = load_test_image(args.image_idx)
    input_star, input_shape, perturbed_pixels = create_input_star(
        image,
        args.epsilon,
        args.num_perturb_pixels,
    )

    lb_image = input_star.state_lb.reshape(input_shape)
    ub_image = input_star.state_ub.reshape(input_shape)
    visualize_input_perturbations(
        image=image,
        lower_bound=lb_image,
        upper_bound=ub_image,
        perturbed_pixel_coords=perturbed_pixels,
        output_dir=output_dir,
    )
    default_input_plot = output_dir / "input_perturbations.png"
    renamed_input_plot = output_dir / "input_perturbations_ftf.png"
    if default_input_plot.exists():
        default_input_plot.replace(renamed_input_plot)

    container = SNNContainer(
        model,
        encoding_scheme="first-to-fire",
        time_steps=num_steps,
    )
    ftf_rep = FTFStarRepCNN(
        container,
        input_star,
        input_shape=input_shape,
        verbose=args.verbose,
        device=device,
    )

    output_star = ftf_rep.compute_reachability()

    sorted_layers = sorted(ftf_rep.layer_activations.keys(), key=_layer_sort_key)
    selected_layers = [name for name in sorted_layers if _is_selected_layer(name)]

    per_layer_bounds: List[Dict] = []
    for layer_name in selected_layers:
        stats = _compute_first_fire_bounds(layer_name, ftf_rep.layer_activations[layer_name])
        per_layer_bounds.append({"name": layer_name, "stats": stats})

    plot_path = output_dir / "ftf_all_layers_first_fire_bounds.png"
    _plot_all_layer_bounds(per_layer_bounds, plot_path)

    # JSON summary
    summary = {
        "image_idx": int(args.image_idx),
        "true_label": int(label),
        "epsilon": float(args.epsilon),
        "num_perturb_pixels": int(args.num_perturb_pixels),
        "checkpoint": args.checkpoint,
        "num_steps": num_steps,
        "output_bounds": {
            "lb": output_star.state_lb.tolist(),
            "ub": output_star.state_ub.tolist(),
        },
        "layers": [],
        "plots": {
            "input": str(renamed_input_plot if renamed_input_plot.exists() else default_input_plot),
            "all_layers": str(plot_path),
        },
    }

    for layer_item in per_layer_bounds:
        stats = layer_item["stats"]
        t_min = stats["t_min"]
        t_max = stats["t_max"]
        summary["layers"].append(
            {
                "name": layer_item["name"],
                "threshold": float(stats["threshold"]),
                "neurons": int(len(t_min)),
                "global_t_min": float(np.min(t_min)),
                "global_t_max": float(np.max(t_max)),
                "mean_interval_width": float(np.mean(t_max - t_min)),
            }
        )

    summary_path = output_dir / "ftf_all_layers_bounds_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("\n" + "=" * 88)
    print("SUMMARY")
    print("=" * 88)
    print(f"Image idx: {args.image_idx}, true label: {label}")
    print(f"Input perturbation: epsilon={args.epsilon}, perturbed_pixels={args.num_perturb_pixels}")
    print(f"Output bounds [lb, ub]:\n  {output_star.state_lb}\n  {output_star.state_ub}")
    print(f"Layers processed: {len(per_layer_bounds)}")
    print(f"Saved plot : {plot_path}")
    print(f"Saved JSON : {summary_path}")
    print("=" * 88)


if __name__ == "__main__":
    main()
