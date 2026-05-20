"""
Encoding-Specific Reachability Comparison: FTF vs Rate-Coding (MNIST CNN)

This script compares how the same input star set propagates under:
  1) First-to-Fire (FTF) encoding -> output bounds in spike-time intervals
  2) Rate-coding encoding        -> output bounds in spike-rate intervals

It reuses existing methods from:
  - examples/MNIST_examples/ftf_scnn_star_rep.py
  - examples/MNIST_examples/rate_scnn_star_rep.py

Outputs:
  - input_perturbations_shared.png
  - output_bounds_ftf_vs_rate.png
  - hidden_layer_bounds_ftf_vs_rate.png
  - comparison_summary.json

Usage:
  uv run python examples/MNIST_examples/encoding_specific_reachability_comparison.py \
      --image-idx 0 --epsilon 0.05 --num-perturb-pixels 2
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
    load_model as load_ftf_model,
    load_test_image,
    visualize_input_perturbations,
)
from rate_scnn_star_rep import (
    compute_reachability_rate_coding,
    load_model as load_rate_model,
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


def _ftf_first_spike_bounds(layer_acts: np.ndarray, threshold: float = 0.5) -> Dict[str, np.ndarray]:
    """Compute per-neuron first-spike-time min/max over vertices for FTF layer activations."""
    feats = _flatten_vertex_time_features(layer_acts)  # (V, T, F)
    spikes = feats > threshold

    has_spike = spikes.any(axis=1)  # (V, F)
    first_idx = spikes.argmax(axis=1)  # (V, F), 0 when never spike

    time_steps = feats.shape[1]
    first_idx = np.where(has_spike, first_idx, time_steps)

    return {
        "min": first_idx.min(axis=0),
        "max": first_idx.max(axis=0),
        "time_steps": np.array([time_steps], dtype=float),
    }


def _rate_spike_rate_bounds(layer_acts: np.ndarray, threshold: float = 0.5) -> Dict[str, np.ndarray]:
    """Compute per-neuron spike-rate min/max over vertices for rate layer activations."""
    feats = _flatten_vertex_time_features(layer_acts)  # (V, T, F)
    spikes = feats > threshold
    spike_rates = spikes.sum(axis=1) / feats.shape[1]  # (V, F)

    return {
        "min": spike_rates.min(axis=0),
        "max": spike_rates.max(axis=0),
    }


def _extract_ftf_hidden_bounds(ftf_layer_activations: Dict[str, np.ndarray]) -> List[Dict]:
    lif_layers = sorted(
        [name for name in ftf_layer_activations.keys() if "leaky" in name.lower()],
        key=_layer_sort_key,
    )

    summaries = []
    for name in lif_layers:
        stats = _ftf_first_spike_bounds(ftf_layer_activations[name])
        summaries.append({"name": name, "stats": stats})
    return summaries


def _extract_rate_hidden_bounds(rate_layer_activations: Dict[str, np.ndarray]) -> List[Dict]:
    lif_layers = sorted(
        [name for name in rate_layer_activations.keys() if "lif" in name.lower()],
    )

    summaries = []
    for name in lif_layers:
        stats = _rate_spike_rate_bounds(rate_layer_activations[name])
        summaries.append({"name": name, "stats": stats})
    return summaries


def _plot_output_bounds_comparison(
    ftf_lb: np.ndarray,
    ftf_ub: np.ndarray,
    rate_lb: np.ndarray,
    rate_ub: np.ndarray,
    ftf_num_steps: int,
    rate_num_steps: int,
    output_path: Path,
) -> None:
    classes = np.arange(len(ftf_lb))

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # FTF: spike-time intervals
    ftf_center = 0.5 * (ftf_lb + ftf_ub)
    ftf_err = np.vstack([ftf_center - ftf_lb, ftf_ub - ftf_center])

    axes[0].errorbar(
        classes,
        ftf_center,
        yerr=ftf_err,
        fmt="o",
        color="navy",
        ecolor="crimson",
        elinewidth=2.2,
        capsize=7,
        markersize=7,
    )
    axes[0].vlines(classes, ftf_lb, ftf_ub, colors="lightcoral", alpha=0.2, linewidth=5)
    axes[0].set_title(f"FTF Output Reach Set (Spike Time)\nT={ftf_num_steps}", fontweight="bold")
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("First Spike Time Interval [t_min, t_max]")
    axes[0].set_xticks(classes)
    axes[0].set_ylim(-0.5, max(ftf_num_steps, int(np.max(ftf_ub)) + 1) + 0.5)
    axes[0].grid(True, axis="y", alpha=0.3, linestyle="--")
    axes[0].invert_yaxis()  # Earlier spikes appear higher

    # Rate: spike-rate intervals
    rate_center = 0.5 * (rate_lb + rate_ub)
    rate_err = np.vstack([rate_center - rate_lb, rate_ub - rate_center])

    axes[1].errorbar(
        classes,
        rate_center,
        yerr=rate_err,
        fmt="o",
        color="darkgreen",
        ecolor="forestgreen",
        elinewidth=2.2,
        capsize=7,
        markersize=7,
    )
    axes[1].vlines(classes, rate_lb, rate_ub, colors="mediumseagreen", alpha=0.2, linewidth=5)
    axes[1].set_title(f"Rate Output Reach Set (Spike Rate)\nT={rate_num_steps}", fontweight="bold")
    axes[1].set_xlabel("Class")
    axes[1].set_ylabel("Spike Rate Interval [r_min, r_max]")
    axes[1].set_xticks(classes)
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(True, axis="y", alpha=0.3, linestyle="--")

    fig.suptitle(
        "Encoding-Specific Reachability: Identical Input Star, Different Output Geometry",
        fontsize=14,
        fontweight="bold",
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()


def _plot_hidden_layer_bounds_comparison(
    ftf_hidden: List[Dict],
    rate_hidden: List[Dict],
    ftf_output_lb: np.ndarray,
    ftf_output_ub: np.ndarray,
    rate_output_lb: np.ndarray,
    rate_output_ub: np.ndarray,
    ftf_num_steps: int,
    output_path: Path,
    max_display_neurons: int = 120,
) -> None:
    num_pairs = min(len(ftf_hidden), len(rate_hidden))

    total_rows = num_pairs + 1  # +1 for output layer reachability

    fig, axes = plt.subplots(total_rows, 2, figsize=(14, 5 * total_rows))
    if total_rows == 1:
        axes = np.array([axes])

    for row in range(num_pairs):
        ftf_layer = ftf_hidden[row]
        rate_layer = rate_hidden[row]

        # ----- FTF first-spike intervals -----
        ftf_stats = ftf_layer["stats"]
        ftf_min = ftf_stats["min"]
        ftf_max = ftf_stats["max"]
        ftf_time_steps = int(ftf_stats["time_steps"][0])

        if len(ftf_min) > max_display_neurons:
            idx = np.linspace(0, len(ftf_min) - 1, max_display_neurons, dtype=int)
        else:
            idx = np.arange(len(ftf_min))

        ax_left = axes[row, 0]
        ftf_mid = 0.5 * (ftf_min[idx] + ftf_max[idx])
        ftf_err = np.vstack([ftf_mid - ftf_min[idx], ftf_max[idx] - ftf_mid])
        ax_left.errorbar(
            idx,
            ftf_mid,
            yerr=ftf_err,
            fmt="o",
            markersize=3.5,
            markerfacecolor="white",
            markeredgecolor="navy",
            color="navy",
            ecolor="royalblue",
            elinewidth=1.4,
            capsize=2,
            alpha=0.85,
            label="[t_min, t_max] per neuron",
        )
        ax_left.plot(idx, ftf_min[idx], linestyle="None", marker="_", color="crimson", markersize=8, markeredgewidth=1.5, label="t_min / t_max")
        ax_left.plot(idx, ftf_max[idx], linestyle="None", marker="_", color="crimson", markersize=8, markeredgewidth=1.5)
        ax_left.set_title(f"FTF {ftf_layer['name']} (first-spike min/max)", fontweight="bold")
        ax_left.set_xlabel("Neuron index")
        ax_left.set_ylabel("First spike time")
        ax_left.set_ylim(-0.5, ftf_time_steps + 0.5)
        ax_left.invert_yaxis()
        ax_left.grid(True, alpha=0.3)
        ax_left.legend(fontsize="small")

        # ----- Rate spike-rate intervals -----
        rate_stats = rate_layer["stats"]
        rate_min = rate_stats["min"]
        rate_max = rate_stats["max"]

        if len(rate_min) > max_display_neurons:
            idx2 = np.linspace(0, len(rate_min) - 1, max_display_neurons, dtype=int)
        else:
            idx2 = np.arange(len(rate_min))

        ax_right = axes[row, 1]
        rate_mid = 0.5 * (rate_min[idx2] + rate_max[idx2])
        rate_err = np.vstack([rate_mid - rate_min[idx2], rate_max[idx2] - rate_mid])
        ax_right.errorbar(
            idx2,
            rate_mid,
            yerr=rate_err,
            fmt="o",
            markersize=3.5,
            markerfacecolor="white",
            markeredgecolor="darkgreen",
            color="darkgreen",
            ecolor="seagreen",
            elinewidth=1.4,
            capsize=2,
            alpha=0.85,
            label="[r_min, r_max] per neuron",
        )
        ax_right.plot(idx2, rate_min[idx2], linestyle="None", marker="_", color="forestgreen", markersize=8, markeredgewidth=1.5, label="r_min / r_max")
        ax_right.plot(idx2, rate_max[idx2], linestyle="None", marker="_", color="forestgreen", markersize=8, markeredgewidth=1.5)
        ax_right.set_title(f"Rate {rate_layer['name']} (spike-rate min/max)", fontweight="bold")
        ax_right.set_xlabel("Neuron index")
        ax_right.set_ylabel("Spike rate")
        ax_right.set_ylim(-0.05, 1.05)
        ax_right.grid(True, alpha=0.3)
        ax_right.legend(fontsize="small")

    # ----- Final row: output layer reachability -----
    out_row = total_rows - 1
    classes = np.arange(len(ftf_output_lb))

    # FTF output (first-spike-time bounds)
    ax_out_left = axes[out_row, 0]
    ftf_center = 0.5 * (ftf_output_lb + ftf_output_ub)
    ftf_err = np.vstack([ftf_center - ftf_output_lb, ftf_output_ub - ftf_center])
    ax_out_left.errorbar(
        classes,
        ftf_center,
        yerr=ftf_err,
        fmt="o",
        markersize=6,
        markerfacecolor="white",
        markeredgecolor="navy",
        color="navy",
        ecolor="royalblue",
        elinewidth=1.8,
        capsize=4,
        alpha=0.9,
        label="[t_min, t_max] per class",
    )
    ax_out_left.plot(classes, ftf_output_lb, linestyle="None", marker="_", color="crimson", markersize=12, markeredgewidth=1.8, label="t_min / t_max")
    ax_out_left.plot(classes, ftf_output_ub, linestyle="None", marker="_", color="crimson", markersize=12, markeredgewidth=1.8)
    ax_out_left.set_title("FTF output layer (first-spike min/max)", fontweight="bold")
    ax_out_left.set_xlabel("Class")
    ax_out_left.set_ylabel("First spike time")
    ax_out_left.set_xticks(classes)
    ax_out_left.set_ylim(-0.5, max(ftf_num_steps, int(np.max(ftf_output_ub)) + 1) + 0.5)
    ax_out_left.invert_yaxis()
    ax_out_left.grid(True, alpha=0.3)
    ax_out_left.legend(fontsize="small")

    # Rate output (spike-rate bounds)
    ax_out_right = axes[out_row, 1]
    rate_center = 0.5 * (rate_output_lb + rate_output_ub)
    rate_err = np.vstack([rate_center - rate_output_lb, rate_output_ub - rate_center])
    ax_out_right.errorbar(
        classes,
        rate_center,
        yerr=rate_err,
        fmt="o",
        markersize=6,
        markerfacecolor="white",
        markeredgecolor="darkgreen",
        color="darkgreen",
        ecolor="seagreen",
        elinewidth=1.8,
        capsize=4,
        alpha=0.9,
        label="[r_min, r_max] per class",
    )
    ax_out_right.plot(classes, rate_output_lb, linestyle="None", marker="_", color="forestgreen", markersize=12, markeredgewidth=1.8, label="r_min / r_max")
    ax_out_right.plot(classes, rate_output_ub, linestyle="None", marker="_", color="forestgreen", markersize=12, markeredgewidth=1.8)
    ax_out_right.set_title("Rate output layer (spike-rate min/max)", fontweight="bold")
    ax_out_right.set_xlabel("Class")
    ax_out_right.set_ylabel("Spike rate")
    ax_out_right.set_xticks(classes)
    ax_out_right.set_ylim(-0.05, 1.05)
    ax_out_right.grid(True, alpha=0.3)
    ax_out_right.legend(fontsize="small")

    fig.suptitle(
        "Reachability Contrast: Hidden Layers + Output Layer (FTF vs Rate-Coding)",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare star-set reachability between FTF and rate-coding MNIST SNNs"
    )
    parser.add_argument("--image-idx", type=int, default=0, help="MNIST test image index")
    parser.add_argument("--epsilon", type=float, default=0.05, help="Input perturbation radius")
    parser.add_argument(
        "--num-perturb-pixels",
        type=int,
        default=2,
        help="Number of non-background pixels to perturb (small keeps enumeration tractable)",
    )
    parser.add_argument("--samples", type=int, default=100, help="Reserved for future sampling validation")
    parser.add_argument("--ftf-checkpoint", type=str, default=None, help="Path to FTF checkpoint")
    parser.add_argument("--rate-checkpoint", type=str, default=None, help="Path to rate checkpoint")
    parser.add_argument("--verbose", action="store_true", help="Verbose reachability logging")
    args = parser.parse_args()

    device = torch.device("cpu")

    cwd = Path.cwd()
    if cwd.name == "MNIST_examples":
        base = Path(".")
        output_dir = Path("outputs/encoding_specific_reachability")
    else:
        base = Path("examples/MNIST_examples")
        output_dir = Path("examples/MNIST_examples/outputs/encoding_specific_reachability")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.ftf_checkpoint is None:
        args.ftf_checkpoint = str(
            _resolve_default_checkpoint([
                base / "checkpoints" / "snn_mnist_best.pth",
                base / "checkpoints" / "snn_mnist_final.pth",
            ])
        )

    if args.rate_checkpoint is None:
        args.rate_checkpoint = str(
            _resolve_default_checkpoint([
                base / "checkpoints" / "snn_mnist_rate_T25_best.pth",
                base / "checkpoints" / "snn_mnist_rate_best.pth",
                base / "checkpoints" / "snn_mnist_rate_T10_best.pth",
            ])
        )

    print("=" * 88)
    print("ENCODING-SPECIFIC REACHABILITY COMPARISON (FTF vs RATE)")
    print("=" * 88)
    print(f"FTF checkpoint : {args.ftf_checkpoint}")
    print(f"Rate checkpoint: {args.rate_checkpoint}")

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
    # Keep a dedicated filename for this experiment
    shared_input_plot = output_dir / "input_perturbations_shared.png"
    default_input_plot = output_dir / "input_perturbations.png"
    if default_input_plot.exists():
        default_input_plot.replace(shared_input_plot)

    # ---------------------------
    # Rate-coding reachability
    # ---------------------------
    print("\n[Rate] Computing star reachability...")
    rate_model = load_rate_model(args.rate_checkpoint, device)
    rate_num_steps = int(getattr(rate_model, "num_steps", 25))

    rate_output_star, _, rate_layer_activations = compute_reachability_rate_coding(
        model=rate_model,
        input_star=input_star,
        input_shape=input_shape,
        num_steps=rate_num_steps,
        device=device,
        verbose=args.verbose,
    )

    # ---------------------------
    # FTF reachability
    # ---------------------------
    print("\n[FTF] Computing star reachability...")
    ftf_model = load_ftf_model(args.ftf_checkpoint, device)
    ftf_num_steps = int(getattr(ftf_model, "num_steps", 25))

    ftf_container = SNNContainer(
        ftf_model,
        encoding_scheme="first-to-fire",
        time_steps=ftf_num_steps,
    )
    ftf_rep = FTFStarRepCNN(
        ftf_container,
        input_star,
        input_shape=input_shape,
        verbose=args.verbose,
        device=device,
    )
    ftf_output_star = ftf_rep.compute_reachability()

    if rate_num_steps != ftf_num_steps:
        print(
            f"Warning: timestep mismatch (rate T={rate_num_steps}, FTF T={ftf_num_steps}). "
            f"Comparison remains valid qualitatively but scales differ."
        )

    ftf_hidden = _extract_ftf_hidden_bounds(ftf_rep.layer_activations)
    rate_hidden = _extract_rate_hidden_bounds(rate_layer_activations)

    output_plot = output_dir / "output_bounds_ftf_vs_rate.png"
    hidden_plot = output_dir / "hidden_layer_bounds_ftf_vs_rate.png"

    _plot_output_bounds_comparison(
        ftf_lb=ftf_output_star.state_lb,
        ftf_ub=ftf_output_star.state_ub,
        rate_lb=rate_output_star.state_lb,
        rate_ub=rate_output_star.state_ub,
        ftf_num_steps=ftf_num_steps,
        rate_num_steps=rate_num_steps,
        output_path=output_plot,
    )

    _plot_hidden_layer_bounds_comparison(
        ftf_hidden=ftf_hidden,
        rate_hidden=rate_hidden,
        ftf_output_lb=ftf_output_star.state_lb,
        ftf_output_ub=ftf_output_star.state_ub,
        rate_output_lb=rate_output_star.state_lb,
        rate_output_ub=rate_output_star.state_ub,
        ftf_num_steps=ftf_num_steps,
        output_path=hidden_plot,
    )

    summary = {
        "image_idx": args.image_idx,
        "true_label": int(label),
        "epsilon": float(args.epsilon),
        "num_perturb_pixels": int(args.num_perturb_pixels),
        "ftf": {
            "checkpoint": args.ftf_checkpoint,
            "num_steps": ftf_num_steps,
            "output_lb": ftf_output_star.state_lb.tolist(),
            "output_ub": ftf_output_star.state_ub.tolist(),
            "hidden_layers": [item["name"] for item in ftf_hidden],
        },
        "rate": {
            "checkpoint": args.rate_checkpoint,
            "num_steps": rate_num_steps,
            "output_lb": rate_output_star.state_lb.tolist(),
            "output_ub": rate_output_star.state_ub.tolist(),
            "hidden_layers": [item["name"] for item in rate_hidden],
        },
        "outputs": {
            "input_plot": str(shared_input_plot),
            "output_bounds_plot": str(output_plot),
            "hidden_bounds_plot": str(hidden_plot),
        },
    }

    summary_path = output_dir / "comparison_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("\n" + "=" * 88)
    print("COMPARISON SUMMARY")
    print("=" * 88)
    print(f"Image idx: {args.image_idx}, true label: {label}")
    print(f"Input perturbation: epsilon={args.epsilon}, perturbed_pixels={args.num_perturb_pixels}")
    print(f"FTF output bounds (time):  lb={ftf_output_star.state_lb}, ub={ftf_output_star.state_ub}")
    print(f"Rate output bounds (rate): lb={rate_output_star.state_lb}, ub={rate_output_star.state_ub}")
    print(f"Saved output comparison : {output_plot}")
    print(f"Saved hidden comparison : {hidden_plot}")
    print(f"Saved summary JSON      : {summary_path}")
    print("=" * 88)


if __name__ == "__main__":
    main()
