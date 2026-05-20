"""
CIFAR10 Rate-Coding Star Set Visualization and Verification

This script propagates a CIFAR10 rate-coding SNN through a star set:
    - Input: raw pixel values (3x32x32) fed as constant current each timestep
    - LIF neurons can fire multiple times (membrane resets after each spike)
    - Output: spike_count / num_steps (rate readout)

Pipeline:
1. Load trained CIFAR10 rate-coding SNN (same conv architecture as training)
2. Create an input star around a chosen test image
3. Enumerate vertices and simulate with rate-coding (constant current)
4. Compute output bounds (spike rate per class)
5. Validate bounds with random sampling
6. Generate visualizations

Usage:
        uv run python examples/CIFAR10/rate_cifar10_rep.py [--image-idx 0] [--epsilon 0.05] [--samples 100]

Author: SNNV Project
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.sets import Star
from snn_classifier_cifar10_rate import RateSNNClassifier


def load_model(checkpoint_path: str, device: torch.device) -> RateSNNClassifier:
    """Load trained rate-coding CIFAR10 CNN model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint.get("config", {})
    beta = config.get("beta", 0.95)
    num_steps = config.get("num_steps", 25)

    model = RateSNNClassifier(beta=beta, num_steps=num_steps)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded rate-coding model (epoch {checkpoint.get('epoch', '?')}, val_acc={checkpoint.get('val_acc', '?')}%)")
    else:
        model.load_state_dict(checkpoint)
        print(f"Loaded model weights from: {checkpoint_path}")
    model.to(device)
    model.eval()
    return model


def load_test_image(image_idx: int) -> tuple:
    """Load a test image from CIFAR10 dataset (normalized as in training)."""
    from torchvision import datasets, transforms

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616),
        ),
    ])

    test_dataset = datasets.CIFAR10(
        root="data", train=False, download=True, transform=transform
    )
    image, label = test_dataset[image_idx]
    image_np = image.numpy()  # (3, 32, 32)
    print(f"Loaded test image {image_idx}: label={label}, shape={image_np.shape}")
    return image_np, label


def create_input_star(
    image: np.ndarray,
    epsilon: float = 1 / 255,
    num_perturb_pixels: int = 10,
    seed: int = 42,
) -> tuple:
    """
    Create input star set around CIFAR10 image with selective pixel perturbation.

    Perturbs a seeded-random subset of flattened input dimensions.
    This makes vertex enumeration tractable (2^n vertices for n perturbed pixels).
    """
    image_flat = image.flatten()
    input_shape = image.shape  # (3, 32, 32)

    total_dims = image_flat.shape[0]
    if total_dims < num_perturb_pixels:
        num_perturb_pixels = total_dims

    rng = np.random.default_rng(seed)
    perturb_indices = rng.choice(total_dims, size=num_perturb_pixels, replace=False)
    perturb_indices = np.sort(perturb_indices)

    # Map flat indices back to (C, H, W)
    perturbed_pixel_coords = []
    C, H, W = input_shape
    for idx in perturb_indices:
        c = idx // (H * W)
        rem = idx % (H * W)
        y = rem // W
        x = rem % W
        perturbed_pixel_coords.append((c, y, x))

    lb = image_flat.copy()
    ub = image_flat.copy()
    for idx in perturb_indices:
        lb[idx] = np.clip(image_flat[idx] - epsilon, 0.0, 1.0)
        ub[idx] = np.clip(image_flat[idx] + epsilon, 0.0, 1.0)

    input_star = Star.from_bounds(lb, ub)

    print(f"Created input star set:")
    print(f"  Epsilon: {epsilon}, Perturbed pixels: {num_perturb_pixels}, Seed: {seed}")
    print(f"  Vertices: 2^{num_perturb_pixels} = {2**num_perturb_pixels}")

    return input_star, input_shape, perturbed_pixel_coords

# TODO: change this to have all the values within epsilon bounds being enumerated
def enumerate_star_vertices(star: Star) -> np.ndarray:
    """
    Enumerate vertices of input star (corner points of varying dimensions).
    Also adds edge midpoints and center.
    """
    lb = star.state_lb
    ub = star.state_ub
    varying_dims = np.where(np.abs(ub - lb) > 1e-10)[0]
    n_varying = len(varying_dims)

    if n_varying == 0:
        return lb.reshape(1, -1)

    n_corners = 2**n_varying
    corners = np.tile(lb, (n_corners, 1))
    for v_idx in range(n_corners):
        for dim_idx, dim in enumerate(varying_dims):
            if (v_idx >> dim_idx) & 1:
                corners[v_idx, dim] = ub[dim]

    # Add edge midpoints
    edge_midpoints = []
    for i in range(n_corners):
        for dim_idx, dim in enumerate(varying_dims):
            j = i ^ (1 << dim_idx)
            if j > i:
                edge_midpoints.append((corners[i] + corners[j]) / 2.0)

    center = lb.copy()
    for dim in varying_dims:
        center[dim] = (lb[dim] + ub[dim]) / 2.0

    all_points = [corners]
    if edge_midpoints:
        all_points.append(np.stack(edge_midpoints, axis=0))
    all_points.append(center.reshape(1, -1))

    return np.vstack(all_points)


def simulate_rate_coding(
    model: RateSNNClassifier,
    image_flat: np.ndarray,
    input_shape: tuple,
    num_steps: int,
    device: torch.device,
) -> dict:
    """
    Simulate SNN with rate-coding: constant current injection at every timestep.

    Instead of encoding to spikes first, the raw pixel values are fed as
    constant current through Conv layers at each timestep.

    Returns dict with:
      - spike_rates: (10,) = spike_count / num_steps per output neuron
      - layer_activations: dict of layer_name -> (time, ...) arrays
    """
    # Reshape to spatial: (1, 3, 32, 32)
    C, H, W = input_shape
    x_const = torch.tensor(image_flat.reshape(input_shape), dtype=torch.float32)
    x_const = x_const.unsqueeze(0).to(device)  # (1, 3, 32, 32)

    # Initialize membrane potentials
    mem1 = model.lif1.init_leaky()
    mem2 = model.lif2.init_leaky()

    # Storage
    output_spike_count = torch.zeros(10, device=device)
    layer_activations = {}
    layer_keys = ["conv1", "lif1", "pool1", "conv2", "lif2", "pool2", "fc"]
    for k in layer_keys:
        layer_activations[k] = []

    with torch.no_grad():
        for t in range(num_steps):
            # Constant current injection: feed the same raw image every timestep
            cur1 = model.conv1(x_const)
            layer_activations["conv1"].append(cur1.squeeze(0).cpu().numpy())

            spk1, mem1 = model.lif1(cur1, mem1)
            layer_activations["lif1"].append(spk1.squeeze(0).cpu().numpy())

            spk1_pool = model.pool1(spk1)
            layer_activations["pool1"].append(spk1_pool.squeeze(0).cpu().numpy())

            cur2 = model.conv2(spk1_pool)
            layer_activations["conv2"].append(cur2.squeeze(0).cpu().numpy())

            spk2, mem2 = model.lif2(cur2, mem2)
            layer_activations["lif2"].append(spk2.squeeze(0).cpu().numpy())

            spk2_pool = model.pool2(spk2)
            layer_activations["pool2"].append(spk2_pool.squeeze(0).cpu().numpy())

            spk2_flat = spk2_pool.view(1, -1)
            out = model.fc(spk2_flat)
            layer_activations["fc"].append(out.squeeze(0).cpu().numpy())

            # Count output spikes (threshold-based for FC output)
            output_spike_count += (out.squeeze(0) > 0.1).float()

    # Rate = spike_count / num_steps
    spike_rates = (output_spike_count / num_steps).cpu().numpy()

    # Stack layer activations: (time, ...)
    for k in layer_keys:
        layer_activations[k] = np.stack(layer_activations[k], axis=0)

    return {
        "spike_rates": spike_rates,
        "layer_activations": layer_activations,
    }


def compute_reachability_rate_coding(
    model: RateSNNClassifier,
    input_star: Star,
    input_shape: tuple,
    num_steps: int,
    device: torch.device,
    verbose: bool = False,
) -> tuple:
    """
    Compute output reachability via vertex enumeration with rate-coding simulation.

    Returns:
        (output_star, vertex_outputs, all_layer_activations)
    """
    vertices = enumerate_star_vertices(input_star)
    print(f"Enumerating {len(vertices)} vertices...")

    vertex_outputs = []
    all_layer_activations = {}

    for idx, vertex in enumerate(vertices):
        result = simulate_rate_coding(model, vertex, input_shape, num_steps, device)
        vertex_outputs.append(result["spike_rates"])

        for layer_name, acts in result["layer_activations"].items():
            if layer_name not in all_layer_activations:
                all_layer_activations[layer_name] = []
            all_layer_activations[layer_name].append(acts)

        if verbose and idx < 3:
            print(f"  Vertex {idx}: rates = {result['spike_rates']}")

    vertex_outputs = np.stack(vertex_outputs, axis=0)  # (num_vertices, 10)

    # Stack layer activations: (num_vertices, time, ...)
    for layer_name in all_layer_activations:
        all_layer_activations[layer_name] = np.stack(
            all_layer_activations[layer_name], axis=0
        )

    # Compute axis-aligned bounding box
    output_lb = vertex_outputs.min(axis=0)
    output_ub = vertex_outputs.max(axis=0)

    center = (output_lb + output_ub) / 2.0
    radius = (output_ub - output_lb) / 2.0
    output_dim = len(center)

    V = np.column_stack([center, np.diag(radius)])
    C = np.vstack([np.eye(output_dim), -np.eye(output_dim)])
    d = np.ones(2 * output_dim)
    pred_lb = -np.ones(output_dim)
    pred_ub = np.ones(output_dim)

    output_star = Star(V, C, d, pred_lb, pred_ub, output_lb, output_ub)

    print(f"Output bounds (spike rates):")
    print(f"  Lower: {output_lb}")
    print(f"  Upper: {output_ub}")

    return output_star, vertex_outputs, all_layer_activations


def visualize_input_perturbations(
    image: np.ndarray,
    input_star: Star,
    perturbed_pixel_coords: list,
    output_dir: Path,
):
    """Visualize original CIFAR10 image and perturbation regions."""
    lb_image = input_star.state_lb.reshape(image.shape)
    ub_image = input_star.state_ub.reshape(image.shape)

    # Convert CHW -> HWC and unnormalize for display
    cifar_mean = np.array([0.4914, 0.4822, 0.4465])
    cifar_std = np.array([0.2470, 0.2435, 0.2616])
    image_hwc = np.transpose(image, (1, 2, 0))
    img_disp = np.clip(image_hwc * cifar_std + cifar_mean, 0.0, 1.0)

    lb_hwc = np.transpose(lb_image, (1, 2, 0))
    ub_hwc = np.transpose(ub_image, (1, 2, 0))
    diff = np.abs(ub_hwc - lb_hwc)  # HWC

    # Aggregate per-pixel diff across channels for heatmap
    diff_max = diff.max(axis=2)

    # Deduplicate spatial coords when multiple channels of same pixel are perturbed
    spatial_coords = {(y, x) for (_, y, x) in perturbed_pixel_coords}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].imshow(img_disp)
    axes[0].set_title("Original Image", fontweight="bold")
    axes[0].axis("off")
    for y, x in spatial_coords:
        axes[0].plot(x, y, "r+", markersize=8, markeredgewidth=1.5)

    im2 = axes[1].imshow(diff_max, cmap="hot", interpolation="nearest")
    axes[1].set_title(
        f"Perturbation |UB - LB|\n({len(spatial_coords)} pixels)",
        fontweight="bold",
    )
    axes[1].axis("off")
    plt.colorbar(im2, ax=axes[1], fraction=0.046, label="Channel-wise max diff")

    axes[2].imshow(img_disp, alpha=0.7)
    axes[2].imshow(diff_max, cmap="hot", alpha=0.45, interpolation="nearest")
    axes[2].set_title("Overlay", fontweight="bold")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(output_dir / "input_perturbations.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved input perturbation visualization")


def visualize_output_bounds(
    output_star: Star,
    vertex_outputs: np.ndarray,
    num_steps: int,
    output_dir: Path,
):
    """
    Visualize per-class spike rate bounds.

    Shows formal bounds (from vertex enumeration) as bars with
    individual vertex outputs overlaid as scatter.
    """
    output_lb = output_star.state_lb
    output_ub = output_star.state_ub
    num_classes = len(output_lb)
    classes = np.arange(num_classes)

    fig, ax = plt.subplots(1, 1, figsize=(14, 7))

    # Formal bounds as bars
    bar_heights = output_ub - output_lb
    ax.bar(
        classes,
        bar_heights,
        bottom=output_lb,
        alpha=0.3,
        color="red",
        edgecolor="darkred",
        linewidth=1.5,
        label="Formal Bounds (Star Set)",
    )

    # Bound lines
    ax.plot(classes, output_lb, "rv-", linewidth=2, markersize=8, label="Lower Bound")
    ax.plot(classes, output_ub, "r^--", linewidth=2, markersize=8, label="Upper Bound")

    # Vertex outputs as scatter
    for i in range(num_classes):
        class_vals = vertex_outputs[:, i]
        x_jitter = np.full(len(class_vals), i) + np.random.uniform(
            -0.2, 0.2, len(class_vals)
        )
        ax.scatter(
            x_jitter,
            class_vals,
            alpha=0.5,
            s=20,
            color="blue",
            edgecolors="navy",
            linewidths=0.5,
            label="Vertex Outputs" if i == 0 else "",
            zorder=3,
        )

    ax.set_xlabel("Class (CIFAR10)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Spike Rate (spike_count / T)", fontsize=12, fontweight="bold")
    ax.set_title(
        f"Rate-Coding Output Bounds (T={num_steps})\n"
        f"Formal Star Set Bounds vs. Vertex Outputs ({len(vertex_outputs)} vertices)",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xticks(classes)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="best", fontsize=10, framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout()
    plt.savefig(output_dir / "output_rate_bounds.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved output rate bounds visualization")


def visualize_layer_by_layer(
    all_layer_activations: dict,
    num_steps: int,
    epsilon: float,
    output_dir: Path,
):
    """
    Visualize layer-by-layer reachability bounds.

    Row 1: Per-neuron spike rate bounds (min/max across vertices)
    Row 2: Temporal evolution envelopes for selected neurons
    """
    layer_order = ["conv1", "lif1", "pool1", "conv2", "lif2", "pool2", "fc"]
    layer_names = [k for k in layer_order if k in all_layer_activations]
    num_layers = len(layer_names)

    fig, axes = plt.subplots(2, num_layers, figsize=(5 * num_layers, 10))
    if num_layers == 1:
        axes = axes.reshape(2, 1)

    fig.suptitle(
        f"Rate-Coding Star Set Propagation Through CNN Layers\nEpsilon: {epsilon:.3f}",
        fontsize=14,
        fontweight="bold",
    )

    for col, layer_name in enumerate(layer_names):
        activations = all_layer_activations[layer_name]
        # activations shape: (num_vertices, time, ...) where ... can be (C, H, W) or (features,)

        # Flatten spatial dims
        if activations.ndim == 5:  # (V, T, C, H, W)
            V, T, C, H, W = activations.shape
            acts_flat = activations.reshape(V, T, C * H * W)
        elif activations.ndim == 3:  # (V, T, features)
            acts_flat = activations
        else:
            continue

        num_vertices, T, num_features = acts_flat.shape
        is_lif = "lif" in layer_name

        # === Row 1: Spike rate / activation bounds per neuron ===
        ax1 = axes[0, col]

        if is_lif:
            # Compute spike rate per neuron per vertex
            spike_counts = (acts_flat > 0.5).sum(axis=1)  # (V, features)
            spike_rates = spike_counts / T
            min_rates = spike_rates.min(axis=0)
            max_rates = spike_rates.max(axis=0)
            mean_rates = spike_rates.mean(axis=0)

            max_display = 100
            if num_features > max_display:
                idx = np.linspace(0, num_features - 1, max_display, dtype=int)
            else:
                idx = np.arange(num_features)

            ax1.fill_between(
                idx, min_rates[idx], max_rates[idx], alpha=0.3, color="blue", label="Rate range"
            )
            ax1.plot(idx, mean_rates[idx], "b-", linewidth=2, label="Mean rate")
            ax1.set_ylabel("Spike Rate")
            ax1.set_title(f"{layer_name}\nSpike Rate Bounds", fontweight="bold")
            ax1.set_ylim(-0.05, 1.05)
        else:
            # Non-spiking: show activation magnitude bounds
            act_mean_time = acts_flat.mean(axis=1)  # (V, features) - time-averaged
            min_vals = act_mean_time.min(axis=0)
            max_vals = act_mean_time.max(axis=0)
            mean_vals = act_mean_time.mean(axis=0)

            max_display = 100
            if num_features > max_display:
                idx = np.linspace(0, num_features - 1, max_display, dtype=int)
            else:
                idx = np.arange(num_features)

            ax1.fill_between(
                idx, min_vals[idx], max_vals[idx], alpha=0.3, color="orange", label="Activation range"
            )
            ax1.plot(idx, mean_vals[idx], "b-", linewidth=2, label="Mean")
            ax1.set_ylabel("Mean Activation")
            ax1.set_title(f"{layer_name}\nActivation Bounds", fontweight="bold")

        ax1.set_xlabel("Neuron Index")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize="small")

        # === Row 2: Temporal evolution for selected neurons ===
        ax2 = axes[1, col]

        neurons_to_show = min(5, num_features)
        neuron_subset = np.linspace(0, num_features - 1, neurons_to_show, dtype=int)
        time_indices = np.arange(T)

        for neuron_idx in neuron_subset:
            traces = acts_flat[:, :, neuron_idx]  # (V, T)
            min_trace = traces.min(axis=0)
            max_trace = traces.max(axis=0)
            mean_trace = traces.mean(axis=0)

            color = f"C{neuron_idx % 10}"
            ax2.fill_between(time_indices, min_trace, max_trace, alpha=0.2, color=color)
            ax2.plot(
                time_indices, mean_trace, color=color, linewidth=1.5,
                label=f"N{neuron_idx}",
            )

        ax2.set_xlabel("Time Step")
        ax2.set_ylabel("Activation")
        ax2.set_title(f"{layer_name}\nTemporal Evolution", fontweight="bold")
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize="small", loc="best")

    plt.tight_layout()
    output_path = output_dir / "layer_by_layer_visualization.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved layer-by-layer visualization to: {output_path}")


def validate_with_sampling(
    model: RateSNNClassifier,
    input_star: Star,
    input_shape: tuple,
    output_star: Star,
    num_samples: int,
    num_steps: int,
    device: torch.device,
    output_dir: Path,
) -> dict:
    """Validate formal bounds by sampling points within input star."""
    print(f"\nValidating with {num_samples} samples...")

    lb = input_star.state_lb
    ub = input_star.state_ub
    varying_dims = np.where(np.abs(ub - lb) > 1e-10)[0]

    sample_outputs = []
    for i in range(num_samples):
        sample = lb.copy()
        for dim in varying_dims:
            sample[dim] = np.random.uniform(lb[dim], ub[dim])

        result = simulate_rate_coding(model, sample, input_shape, num_steps, device)
        sample_outputs.append(result["spike_rates"])

    sample_outputs = np.stack(sample_outputs, axis=0)  # (num_samples, 10)

    output_lb = output_star.state_lb
    output_ub = output_star.state_ub
    empirical_lb = sample_outputs.min(axis=0)
    empirical_ub = sample_outputs.max(axis=0)

    # Check containment
    contained_count = 0
    for sample in sample_outputs:
        if np.all(sample >= output_lb - 1e-6) and np.all(sample <= output_ub + 1e-6):
            contained_count += 1
    coverage = 100.0 * contained_count / num_samples

    formal_range = output_ub - output_lb
    empirical_range = empirical_ub - empirical_lb
    over_approx_ratio = formal_range / (empirical_range + 1e-10)

    print(f"\nValidation Results:")
    print(f"  Coverage: {coverage:.1f}% ({contained_count}/{num_samples} samples contained)")
    print(f"  Per-class bounds:")
    for c in range(len(output_lb)):
        status = "ok" if (empirical_lb[c] >= output_lb[c] - 1e-6 and empirical_ub[c] <= output_ub[c] + 1e-6) else "VIOLATION"
        print(
            f"    Class {c}: Formal [{output_lb[c]:.4f}, {output_ub[c]:.4f}]  "
            f"Empirical [{empirical_lb[c]:.4f}, {empirical_ub[c]:.4f}]  {status}"
        )
    print(f"  Mean over-approximation ratio: {over_approx_ratio.mean():.2f}x")

    # === Visualization ===
    fig, ax = plt.subplots(1, 1, figsize=(14, 7))
    classes = np.arange(10)

    # Formal bounds envelope
    ax.fill_between(
        classes, output_lb, output_ub,
        alpha=0.3, color="red", label="Formal Bounds (Star Set)",
    )
    ax.plot(classes, output_lb, "r-", linewidth=2, label="Formal Lower Bound")
    ax.plot(classes, output_ub, "r--", linewidth=2, label="Formal Upper Bound")
    ax.scatter(classes, output_lb, s=50, color="darkred", alpha=0.7, zorder=5)
    ax.scatter(classes, output_ub, s=50, color="darkred", alpha=0.7, zorder=5)

    # Empirical samples
    for i in range(10):
        class_samples = sample_outputs[:, i]
        x = np.full(len(class_samples), i)
        x_jitter = x + np.random.uniform(-0.15, 0.15, len(x))
        ax.scatter(
            x_jitter, class_samples,
            alpha=0.6, s=30, color="blue", edgecolors="navy", linewidths=0.5,
            label="Empirical Samples" if i == 0 else "", zorder=3,
        )

    # Empirical range
    ax.fill_between(
        classes, empirical_lb, empirical_ub,
        alpha=0.15, color="blue", label="Empirical Range",
    )

    ax.set_xlabel("Class (CIFAR10)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Spike Rate (spike_count / T)", fontsize=12, fontweight="bold")
    ax.set_title(
        f"Rate-Coding Output Bounds\n"
        f"Formal (Star Set) vs. Empirical ({num_samples} samples) | Coverage: {coverage:.1f}%",
        fontsize=14, fontweight="bold",
    )
    ax.set_xticks(classes)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="best", fontsize=10, framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout()
    plt.savefig(output_dir / "validation_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved validation visualization")

    return {
        "coverage": coverage,
        "empirical_lb": empirical_lb,
        "empirical_ub": empirical_ub,
        "over_approx_ratio": over_approx_ratio,
        "sample_outputs": sample_outputs,
    }


def main():
    parser = argparse.ArgumentParser(
        description="CIFAR10 Rate-Coding Star Set Visualization"
    )
    parser.add_argument("--image-idx", type=int, default=0, help="Test image index")
    parser.add_argument("--epsilon", type=float, default=1.0, help="Perturbation epsilon")
    parser.add_argument("--seed", type=int, default=42, help="Seed for random pixel selection")
    parser.add_argument("--samples", type=int, default=100, help="Validation samples")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint path")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")

    args = parser.parse_args()

    device = torch.device("cpu")
    num_steps = 25

    # Determine paths
    cwd = Path.cwd()
    if cwd.name == "CIFAR10":
        output_dir = Path("outputs/rate_star_visualization")
        if args.checkpoint is None:
            args.checkpoint = "checkpoints/snn_cifar10_rate_best.pth"
    else:
        output_dir = Path("examples/CIFAR10/outputs/rate_star_visualization")
        if args.checkpoint is None:
            args.checkpoint = "examples/CIFAR10/checkpoints/snn_cifar10_rate_best.pth"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("CIFAR10 RATE-CODING STAR SET VISUALIZATION")
    print("=" * 80)

    # Step 1: Load model
    model = load_model(args.checkpoint, device)

    # Step 2: Load test image
    image, label = load_test_image(args.image_idx)
    print(f"True label: {label}")

    # Step 3: Create input star set
    input_star, input_shape, perturbed_pixels = create_input_star(
        image,
        args.epsilon,
        seed=args.seed,
    )

    # Step 4: Visualize input perturbations
    visualize_input_perturbations(image, input_star, perturbed_pixels, output_dir)

    # Step 5: Compute reachability with rate-coding
    print(f"\nComputing rate-coding reachability (T={num_steps})...")
    output_star, vertex_outputs, all_layer_activations = compute_reachability_rate_coding(
        model, input_star, input_shape, num_steps, device, verbose=args.verbose
    )

    # Step 6: Visualize output bounds
    visualize_output_bounds(output_star, vertex_outputs, num_steps, output_dir)

    # Step 7: Layer-by-layer visualization
    print("\nGenerating layer-by-layer visualization...")
    visualize_layer_by_layer(all_layer_activations, num_steps, args.epsilon, output_dir)

    # Step 8: Validate with sampling
    validation_results = validate_with_sampling(
        model, input_star, input_shape, output_star,
        args.samples, num_steps, device, output_dir,
    )

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Image index: {args.image_idx}, True label: {label}")
    print(f"Epsilon: {args.epsilon}")
    print(f"Encoding: rate-coding (constant current, T={num_steps})")
    print(f"Output: spike_rate = spike_count / {num_steps}")
    print(f"Formal bounds: [{output_star.state_lb.min():.4f}, {output_star.state_ub.max():.4f}]")
    print(f"Validation coverage: {validation_results['coverage']:.1f}%")
    print(f"Mean over-approximation: {validation_results['over_approx_ratio'].mean():.2f}x")
    print(f"\nAll visualizations saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
