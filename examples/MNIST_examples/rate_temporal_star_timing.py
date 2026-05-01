"""
Lightweight timing comparison for MNIST small-MLP symbolic checking vs explicit enumeration.

This script reuses the helper functions from rate_temporal_star_symbolic_check.py and
prints wall-clock timings for:
  - symbolic propagation through fc1/lif1/fc2/lif2/fc_out
  - explicit vertex enumeration over the same input Star

Usage:
    python examples/MNIST_examples/rate_temporal_star_timing.py
    python examples/MNIST_examples/rate_temporal_star_timing.py \
        --checkpoint examples/MNIST_examples/checkpoints/snn_mnist_rate_best_small.pth \
        --hard-search-limit 500 --num-perturb 10 --epsilon 0.02
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples" / "MNIST_examples"))

from rate_scnn_star_rep import load_model  # noqa: E402
from rate_temporal_star_symbolic_check import (  # noqa: E402
    build_box_star,
    choose_perturb_indices,
    explicit_small_mlp_patterns,
    get_num_steps,
    is_small_mlp_model,
    propagate_symbolic_small_mlp,
    sample_points_in_box_star,
    select_hard_sample_index,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Time symbolic checking vs explicit enumeration")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="examples/MNIST_examples/checkpoints/snn_mnist_rate_best_small.pth",
        help="Path to MNIST rate checkpoint",
    )
    parser.add_argument(
        "--image-idx",
        type=int,
        default=-1,
        help="MNIST test image index; use -1 to auto-select a hard sample",
    )
    parser.add_argument(
        "--num-perturb",
        type=int,
        default=10,
        help="Number of input dimensions to perturb",
    )
    parser.add_argument("--epsilon", type=float, default=0.02, help="Perturbation size")
    parser.add_argument("--threshold", type=float, default=1.0, help="Spike threshold")
    parser.add_argument(
        "--num-steps",
        type=int,
        default=-1,
        help="Rate-coding steps; use -1 to read model.num_steps when available",
    )
    parser.add_argument(
        "--hard-search-limit",
        type=int,
        default=1000,
        help="How many MNIST test images to scan when selecting a hard sample",
    )
    parser.add_argument(
        "--concrete-samples",
        type=int,
        default=1000,
        help="Samples to draw inside the input Star for a quick bound sanity check",
    )
    parser.add_argument(
        "--max-branches",
        type=int,
        default=64,
        help="Max branches for symbolic splitting",
    )
    parser.add_argument(
        "--strict-epsilon",
        type=float,
        default=1e-9,
        help="Strict epsilon for off-branch constraints",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    torch.manual_seed(0)
    np.random.seed(0)

    ckpt_path = ROOT / args.checkpoint
    model = load_model(str(ckpt_path), device=torch.device("cpu"))
    if not is_small_mlp_model(model):
        raise ValueError("This timing script is intended for the small-MLP MNIST checkpoint.")

    num_steps = get_num_steps(model, args.num_steps)
    if args.image_idx >= 0:
        from rate_temporal_star_symbolic_check import load_mnist_image  # noqa: E402

        image, label = load_mnist_image(args.image_idx)
        selected_idx = args.image_idx
    else:
        selected_idx, image_flat, label, _ = select_hard_sample_index(
            model,
            args.hard_search_limit,
            num_steps,
            torch.device("cpu"),
        )
        image = image_flat.reshape(1, 28, 28)

    image_flat = image.reshape(-1)
    anchor = image_flat
    perturb_indices = choose_perturb_indices(anchor, max(args.num_perturb, 10))
    input_star = build_box_star(anchor, args.epsilon, perturb_indices)

    # Quick sanity sample check.
    samples = sample_points_in_box_star(input_star, min(args.concrete_samples, 64))
    _ = samples.shape[0]

    t0 = time.perf_counter()
    symbolic = propagate_symbolic_small_mlp(
        input_star,
        model,
        args.threshold,
        args.max_branches,
        args.strict_epsilon,
    )
    symbolic_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    explicit_patterns = explicit_small_mlp_patterns(input_star, model, max_vertices=4096)
    explicit_time = time.perf_counter() - t1

    # Summarize results.
    lif1_regions = len(symbolic.get("lif1", {}).get("regions", set()))
    lif2_regions = len(symbolic.get("lif2", {}).get("regions", set()))
    out_regions = len(symbolic.get("fc_out_spike", {}).get("regions", set()))
    explicit_vertices = len(explicit_patterns.get("fc_out_spike", set()))

    print("=" * 72)
    print("MNIST TIMING COMPARISON")
    print("=" * 72)
    print(f"checkpoint: {ckpt_path}")
    print(f"image_idx / label: {selected_idx} / {label}")
    print(f"perturbed dims: {len(perturb_indices)}")
    print(f"epsilon: {args.epsilon}")
    print(f"num_steps: {num_steps}")
    print(f"symbolic_time_sec: {symbolic_time:.6f}")
    print(f"explicit_time_sec: {explicit_time:.6f}")
    if explicit_time > 0:
        print(f"speedup_explicit_over_symbolic: {explicit_time / symbolic_time:.2f}x")
    print(f"symbolic_regions: lif1={lif1_regions}, lif2={lif2_regions}, fc_out={out_regions}")
    print(f"explicit_patterns_fc_out_spike: {explicit_vertices}")
    print("=" * 72)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
