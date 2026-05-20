"""
MNIST First-to-Fire Star Set Visualization and Verification

This script demonstrates star set propagation through a convolutional SNN
trained on MNIST with first-to-fire encoding. It:
1. Loads a trained CNN model
2. Creates an input star set around a test image
3. Visualizes spike time perturbations
4. Computes star set reachability through CNN layers
5. Validates formal bounds against sampling

Usage:
    uv run python examples/MNIST_examples/ftf_scnn_star_rep.py [--image-idx 0] [--epsilon 0.05] [--samples 100]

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
from torchvision import datasets, transforms
from snntorch import spikegen

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.sets import Star
from src.snn_decomp.sets.ftf_star_rep_cnn import FTFStarRepCNN
from snn_classifier_mnist_ftf import SNNClassifier, encode_first_to_fire


def load_model(checkpoint_path: str, device: torch.device) -> SNNClassifier:
    """
    Load trained MNIST CNN model from checkpoint.

    Args:
        checkpoint_path: Path to .pth checkpoint file
        device: Device to load model on

    Returns:
        Loaded SNNClassifier model in eval mode
    """
    # Initialize model with same hyperparameters as training
    model = SNNClassifier(beta=0.95, num_steps=25)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Check if checkpoint contains full training state or just model weights
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        # Full training checkpoint
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded model from checkpoint (epoch {checkpoint.get('epoch', '?')})")
    else:
        # Just model weights
        model.load_state_dict(checkpoint)
        print(f"Loaded model weights from: {checkpoint_path}")

    model.to(device)
    model.eval()
    return model


def load_test_image(image_idx: int) -> tuple[np.ndarray, int]:
    """
    Load a test image from MNIST dataset.

    Args:
        image_idx: Index of test image to load (0-9999)

    Returns:
        Tuple of (image_array, label) where image is (1, 28, 28) normalized to [0, 1]
    """
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = datasets.MNIST(
        root="data", train=False, download=True, transform=transform
    )

    if image_idx < 0 or image_idx >= len(test_dataset):
        raise ValueError(f"image_idx must be in [0, {len(test_dataset)-1}]")

    image, label = test_dataset[image_idx]
    image_np = image.numpy()  # (1, 28, 28)

    print(f"Loaded test image {image_idx}: label={label}, shape={image_np.shape}")
    return image_np, label


def create_input_star(
    image: np.ndarray, epsilon: float, num_perturb_pixels: int = 10
) -> tuple[Star, tuple[int, int, int], list[tuple[int, int]]]:
    """
    Create input star set around MNIST image with selective pixel perturbation.

    Only perturbs the specified number of non-background pixels (non-zero intensity).
    This makes vertex enumeration tractable (2^n vertices for n perturbed pixels).

    Args:
        image: MNIST image (1, 28, 28)
        epsilon: Perturbation radius in normalized intensity
        num_perturb_pixels: Number of non-background pixels to perturb (default: 10)

    Returns:
        Tuple of (input_star, input_shape, perturbed_pixel_coords) where:
        - input_star is flattened
        - input_shape is (C, H, W)
        - perturbed_pixel_coords is list of (y, x) coordinates of perturbed pixels
    """
    # Flatten image for star set
    image_flat = image.flatten()
    input_shape = image.shape  # (1, 28, 28)

    # Identify non-background pixels (non-zero intensity)
    non_bg_mask = image_flat > 0.0
    non_bg_indices = np.where(non_bg_mask)[0]

    if len(non_bg_indices) < num_perturb_pixels:
        print(
            f"Warning: Only {len(non_bg_indices)} non-background pixels available, "
            f"using all of them instead of {num_perturb_pixels}"
        )
        num_perturb_pixels = len(non_bg_indices)

    # Select top-N brightest pixels for perturbation
    non_bg_intensities = image_flat[non_bg_indices]
    brightest_indices = np.argsort(non_bg_intensities)[-num_perturb_pixels:]
    perturb_indices = non_bg_indices[brightest_indices]

    # Convert flat indices to 2D coordinates
    perturbed_pixel_coords = [(idx // 28, idx % 28) for idx in perturb_indices]

    # Create star set: only perturb selected pixels, others remain fixed
    lb = image_flat.copy()
    ub = image_flat.copy()

    # Perturb only selected pixels
    for idx in perturb_indices:
        lb[idx] = np.clip(image_flat[idx] - epsilon, 0.0, 1.0)
        ub[idx] = np.clip(image_flat[idx] + epsilon, 0.0, 1.0)

    input_star = Star.from_bounds(lb, ub)

    print(f"Created input star set:")
    print(f"  Input shape: {input_shape}")
    print(f"  Epsilon: {epsilon}")
    print(f"  Perturbed pixels: {num_perturb_pixels} (brightest non-background)")
    print(f"  Perturbed pixel coordinates: {perturbed_pixel_coords}")
    print(f"  Bounds: [{lb.min():.3f}, {ub.max():.3f}]")
    print(
        f"  Vertex enumeration: 2^{num_perturb_pixels} = {2**num_perturb_pixels} vertices"
    )

    return input_star, input_shape, perturbed_pixel_coords


def visualize_input_perturbations(
    image: np.ndarray,
    lower_bound: np.ndarray,
    upper_bound: np.ndarray,
    perturbed_pixel_coords: list[tuple[int, int]],
    output_dir: Path,
):
    """
    Visualize original image and perturbation difference heatmap.

    Args:
        image: Original image (1, 28, 28)
        lower_bound: Lower bound image (1, 28, 28)
        upper_bound: Upper bound image (1, 28, 28)
        perturbed_pixel_coords: List of (y, x) coordinates of perturbed pixels
        output_dir: Directory to save visualization
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Original image
    im1 = axes[0].imshow(image[0], cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original Image", fontweight="bold")
    axes[0].axis("off")
    plt.colorbar(im1, ax=axes[0], fraction=0.046)

    # Mark perturbed pixels on original
    for y, x in perturbed_pixel_coords:
        axes[0].plot(x, y, "r+", markersize=10, markeredgewidth=2)

    # Difference heatmap: |upper - lower|
    diff = np.abs(upper_bound - lower_bound)
    im2 = axes[1].imshow(diff[0], cmap="hot", interpolation="nearest")
    axes[1].set_title(
        f"Perturbation Magnitude |UB - LB|\n({len(perturbed_pixel_coords)} pixels perturbed)",
        fontweight="bold",
    )
    axes[1].axis("off")
    plt.colorbar(im2, ax=axes[1], fraction=0.046, label="Intensity difference")

    # Mark perturbed pixels on difference map
    for i, (y, x) in enumerate(perturbed_pixel_coords, 1):
        axes[1].plot(
            x, y, "bo", markersize=8, markeredgewidth=1.5, markerfacecolor="none"
        )
        axes[1].text(x + 1.5, y, f"{i}", color="blue", fontsize=10, fontweight="bold")

    # Show both bounds overlaid
    axes[2].imshow(image[0], cmap="gray", vmin=0, vmax=1, alpha=0.7)
    axes[2].imshow(diff[0], cmap="hot", alpha=0.5, interpolation="nearest")
    axes[2].set_title("Original + Perturbation Overlay", fontweight="bold")
    axes[2].axis("off")

    # Mark perturbed pixels
    for y, x in perturbed_pixel_coords:
        axes[2].plot(x, y, "r+", markersize=10, markeredgewidth=2)

    plt.tight_layout()
    plt.savefig(output_dir / "input_perturbations.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved input perturbation visualization")


def visualize_spike_time_deltas(
    image: np.ndarray,
    lower_bound: np.ndarray,
    upper_bound: np.ndarray,
    num_steps: int,
    output_dir: Path,
):
    """
    Visualize spike time differences between lower and upper bounds.

    Args:
        image: Original image (1, 28, 28)
        lower_bound: Lower bound image (1, 28, 28)
        upper_bound: Upper bound image (1, 28, 28)
        num_steps: Number of time steps for encoding
        output_dir: Directory to save visualization
    """
    # Encode images using first-to-fire
    image_tensor = torch.from_numpy(image).unsqueeze(0)  # (1, 1, 28, 28)
    lb_tensor = torch.from_numpy(lower_bound).unsqueeze(0)
    ub_tensor = torch.from_numpy(upper_bound).unsqueeze(0)

    spikes_orig = encode_first_to_fire(
        image_tensor, num_steps=num_steps
    )  # (1, 1, 28, 28, T)
    spikes_lb = encode_first_to_fire(lb_tensor, num_steps=num_steps)
    spikes_ub = encode_first_to_fire(ub_tensor, num_steps=num_steps)
    # print(spikes_lb.reshape(shape=[-1, 25]).where(spikes_lb > 0))
    # print(spikes_ub.reshape(shape=[-1, 25]).where(spikes_ub > 0))

    spike_diff = spikes_ub.type(torch.int) ^ spikes_lb.type(torch.int)  # XOR to find differing spikes
    spike_diff = spike_diff.reshape(shape=[-1, 25])

    for i in range(len(spike_diff)):
        for j in range(len(spike_diff[i])):
            if spike_diff[i][j] > 0:
                print(f"Spike diff at Neuron {i}, Time {j}")

    # Extract first spike times per pixel
    def get_first_spike_times(spikes):
        # spikes: (1, 1, 28, 28, T)
        spikes_np = spikes.squeeze().numpy()  # (28, 28, T)
        first_times = np.argmax(spikes_np, axis=-1)  # (28, 28)
        # Handle pixels that never spike (argmax returns 0)
        no_spike_mask = spikes_np.sum(axis=-1) == 0
        first_times[no_spike_mask] = num_steps
        return first_times

    times_orig = get_first_spike_times(spikes_orig)
    times_lb = get_first_spike_times(spikes_lb)
    times_ub = get_first_spike_times(spikes_ub)

    # Compute spike time delta: max change from original
    delta_lb = np.abs(times_lb - times_orig)
    delta_ub = np.abs(times_ub - times_orig)
    delta_max = np.maximum(delta_lb, delta_ub)

    # Find top-3 pixels with largest changes
    delta_flat = delta_max.flatten()
    top3_indices = np.argsort(delta_flat)[-3:][::-1]
    top3_coords = [(idx // 28, idx % 28) for idx in top3_indices]

    # Visualize delta heatmap
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    im = ax.imshow(delta_max, cmap="hot", interpolation="nearest")
    ax.set_title("Spike Time Delta (|t_ub - t_orig| or |t_lb - t_orig|)")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    plt.colorbar(im, ax=ax, label="Time steps")

    # Mark top-3 pixels
    for i, (y, x) in enumerate(top3_coords, 1):
        ax.plot(x, y, "bo", markersize=10, label=f"Top-{i}")
        ax.text(x + 1, y, f"{i}", color="blue", fontsize=12, fontweight="bold")

    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "spike_time_delta.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Top-3 pixels with largest spike time changes:")
    for i, (y, x) in enumerate(top3_coords, 1):
        print(f"  {i}. Pixel ({y},{x}): delta={delta_max[y, x]:.1f} steps")

    # Visualize top-3 spike trains
    fig, axes = plt.subplots(3, 1, figsize=(10, 8))

    for i, (y, x) in enumerate(top3_coords):
        ax = axes[i]
        pixel_idx = y * 28 + x

        # Extract spike trains for this pixel
        train_orig = spikes_orig[0, 0, y, x, :].numpy()
        train_lb = spikes_lb[0, 0, y, x, :].numpy()
        train_ub = spikes_ub[0, 0, y, x, :].numpy()

        # Plot raster
        for t in range(num_steps):
            if train_orig[t] > 0:
                ax.plot(t, 0, "ko", markersize=8)
            if train_lb[t] > 0:
                ax.plot(t, 1, "bs", markersize=8)
            if train_ub[t] > 0:
                ax.plot(t, 2, "r^", markersize=8)

        ax.set_ylim(-0.5, 2.5)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(["Original", "Lower", "Upper"])
        ax.set_xlabel("Time step")
        ax.set_title(f"Pixel ({y},{x}) - Intensity: {image[0, y, x]:.3f}")
        ax.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "top3_spike_trains.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved spike time visualizations")


def visualize_layer_by_layer(
    ftf_rep_cnn: FTFStarRepCNN,
    input_shape: tuple,
    epsilon: float,
    output_dir: Path,
):
    """
    Visualize star set propagation through CNN layers (matching star_snn_regressor style).

    Args:
        ftf_rep_cnn: FTFStarRepCNN instance with computed reachability
        input_shape: Original input spatial shape (C, H, W)
        epsilon: Perturbation epsilon value
        output_dir: Directory to save visualization
    """
    layer_activations = ftf_rep_cnn.layer_activations

    if not layer_activations:
        print(
            "Warning: No layer activations collected, skipping layer-by-layer visualization"
        )
        return

    # Determine layer sequence (Conv → LIF → MaxPool → Conv → LIF → MaxPool → Linear)
    layer_names = sorted(
        layer_activations.keys(), key=lambda x: int(x[6:]) if x[6:].isdigit() else 0
    )

    num_layers = len(layer_names)
    fig, axes = plt.subplots(2, num_layers, figsize=(5 * num_layers, 10))
    if num_layers == 1:
        axes = axes.reshape(2, 1)

    fig.suptitle(
        f"Star Set Propagation Through CNN Layers\nEpsilon: {epsilon:.3f}",
        fontsize=14,
        fontweight="bold",
    )

    for idx, layer_name in enumerate(layer_names):
        col_idx = idx
        activations = layer_activations[layer_name]  # (num_vertices, time, ...)

        # Determine layer type from name
        if "leaky" in layer_name:
            layer_type = "LIF"
        elif "conv" in layer_name:
            layer_type = "Conv2d"
        elif "maxpool" in layer_name:
            layer_type = "MaxPool2d"
        elif "linear" in layer_name:
            layer_type = "Linear"
        elif "flatten" in layer_name:
            layer_type = "Flatten"
        else:
            layer_type = layer_name.upper()

        # Row 1: Spatial/activation distribution
        ax_spatial = axes[0, col_idx]

        # Handle different layer types
        if layer_type == "LIF":
            # LIF layers: Show first spike time distribution
            ax_spatial.set_title(
                f"{layer_type} Layer {layer_name[-1]}\nFirst Spike Time Bounds",
                fontweight="bold",
            )

            # Reshape if spatial: (num_vertices, time, C, H, W) → (num_vertices, time, features)
            if activations.ndim == 5:
                num_vert, T, C, H, W = activations.shape
                activations_flat = activations.reshape(num_vert, T, C * H * W)
            else:
                activations_flat = activations

            num_vertices, T, num_neurons = activations_flat.shape

            # Compute first spike times for each vertex
            first_spike_times = np.full((num_vertices, num_neurons), T)
            for v_idx in range(num_vertices):
                for n_idx in range(num_neurons):
                    spike_train = activations_flat[v_idx, :, n_idx]
                    spike_indices = np.where(spike_train > 0.5)[0]
                    if len(spike_indices) > 0:
                        first_spike_times[v_idx, n_idx] = spike_indices[0]

            # Get min/max/mean across vertices
            min_vals = first_spike_times.min(axis=0)
            max_vals = first_spike_times.max(axis=0)
            mean_vals = first_spike_times.mean(axis=0)

            # Subsample neurons if too many (for readability)
            max_neurons_display = 100
            if num_neurons > max_neurons_display:
                subsample_indices = np.linspace(
                    0, num_neurons - 1, max_neurons_display, dtype=int
                )
                neuron_indices = subsample_indices
                min_vals = min_vals[subsample_indices]
                max_vals = max_vals[subsample_indices]
                mean_vals = mean_vals[subsample_indices]
            else:
                neuron_indices = np.arange(num_neurons)

            # Plot envelope
            ax_spatial.fill_between(
                neuron_indices,
                min_vals,
                max_vals,
                alpha=0.3,
                color="blue",
                label="Star set range",
            )
            ax_spatial.plot(neuron_indices, mean_vals, "b-", linewidth=2, label="Mean")
            ax_spatial.scatter(
                neuron_indices, min_vals, s=10, color="red", alpha=0.5, label="Min"
            )
            ax_spatial.scatter(
                neuron_indices, max_vals, s=10, color="green", alpha=0.5, label="Max"
            )

            ax_spatial.set_xlabel(
                "Neuron Index (subsampled)"
                if num_neurons > max_neurons_display
                else "Neuron Index"
            )
            ax_spatial.set_ylabel("First Spike Time")
            ax_spatial.set_ylim(-0.5, T + 0.5)
            ax_spatial.grid(True, alpha=0.3)
            ax_spatial.legend(fontsize="small")
            ax_spatial.invert_yaxis()  # Earlier spikes at top

        elif layer_type in ["Conv2d", "MaxPool2d", "Linear", "Flatten"]:
            # Non-spiking layers: Show first firing time (threshold-based)
            ax_spatial.set_title(
                f"{layer_type} Layer {layer_name[-1]}\nFirst Spike Time Bounds",
                fontweight="bold",
            )

            # Reshape if spatial: (num_vertices, time, C, H, W) → (num_vertices, time, features)
            if activations.ndim == 5:
                num_vert, T, C, H, W = activations.shape
                activations_flat = activations.reshape(num_vert, T, C * H * W)
            else:
                activations_flat = activations

            num_vertices, T, num_features = activations_flat.shape

            # Compute first spike times using threshold detection (same as output decoding)
            threshold = 0.1
            first_spike_times = np.full((num_vertices, num_features), T)
            for v_idx in range(num_vertices):
                for f_idx in range(num_features):
                    activation_trace = activations_flat[v_idx, :, f_idx]
                    spike_indices = np.where(activation_trace > threshold)[0]
                    if len(spike_indices) > 0:
                        first_spike_times[v_idx, f_idx] = spike_indices[0]

            # Get min/max/mean across vertices
            min_vals = first_spike_times.min(axis=0)
            max_vals = first_spike_times.max(axis=0)
            mean_vals = first_spike_times.mean(axis=0)

            # Subsample features if too many
            max_features_display = 100
            if num_features > max_features_display:
                subsample_indices = np.linspace(
                    0, num_features - 1, max_features_display, dtype=int
                )
                feature_indices = subsample_indices
                min_vals = min_vals[subsample_indices]
                max_vals = max_vals[subsample_indices]
                mean_vals = mean_vals[subsample_indices]
            else:
                feature_indices = np.arange(num_features)

            ax_spatial.fill_between(
                feature_indices,
                min_vals,
                max_vals,
                alpha=0.3,
                color="blue",
                label="Star set range",
            )
            ax_spatial.plot(feature_indices, mean_vals, "b-", linewidth=2, label="Mean")
            ax_spatial.scatter(
                feature_indices, min_vals, s=10, color="red", alpha=0.5, label="Min"
            )
            ax_spatial.scatter(
                feature_indices, max_vals, s=10, color="green", alpha=0.5, label="Max"
            )

            ax_spatial.set_xlabel(
                "Feature Index (subsampled)"
                if num_features > max_features_display
                else "Feature Index"
            )
            ax_spatial.set_ylabel("First Spike Time")
            ax_spatial.set_ylim(-0.5, T + 0.5)
            ax_spatial.grid(True, alpha=0.3)
            ax_spatial.legend(fontsize="small")
            ax_spatial.invert_yaxis()  # Earlier spikes at top

        # Row 2: Temporal evolution (pick subset of neurons)
        ax_temporal = axes[1, col_idx]
        ax_temporal.set_title(
            f"{layer_type} Layer {layer_name[-1]}\nTemporal Evolution",
            fontweight="bold",
        )

        # Reshape if spatial
        if activations.ndim == 5:
            num_vert, T, C, H, W = activations.shape
            activations_flat = activations.reshape(num_vert, T, C * H * W)
        else:
            activations_flat = activations

        num_vertices, T, num_features = activations_flat.shape
        time_indices = np.arange(T)

        # Select up to 5 neurons to visualize
        neurons_to_show = min(5, num_features)
        neuron_subset = np.linspace(0, num_features - 1, neurons_to_show, dtype=int)

        for neuron_idx in neuron_subset:
            neuron_traces = activations_flat[:, :, neuron_idx]  # (num_vertices, time)

            min_trace = neuron_traces.min(axis=0)
            max_trace = neuron_traces.max(axis=0)
            mean_trace = neuron_traces.mean(axis=0)

            color = f"C{neuron_idx % 10}"
            ax_temporal.fill_between(
                time_indices, min_trace, max_trace, alpha=0.2, color=color
            )
            ax_temporal.plot(
                time_indices,
                mean_trace,
                color=color,
                linewidth=1.5,
                label=f"Neuron {neuron_idx}",
            )

        ax_temporal.set_xlabel("Time Step")
        ax_temporal.set_ylabel("Activation")
        ax_temporal.grid(True, alpha=0.3)
        ax_temporal.legend(fontsize="small", loc="best")

    plt.tight_layout()
    output_path = output_dir / "layer_by_layer_visualization.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved layer-by-layer visualization to: {output_path}")


def validate_with_sampling(
    model: SNNClassifier,
    input_star: Star,
    input_shape: tuple,
    output_star: Star,
    num_samples: int,
    num_steps: int,
    device: torch.device,
    output_dir: Path,
    perturbed_pixels: list[tuple[int, int]] = None,
) -> dict:
    """
    Validate formal bounds by sampling points within input star.

    Args:
        model: Trained SNN model
        input_star: Input star set
        input_shape: Original spatial shape (C, H, W)
        output_star_lb: Formal lower bounds (10,)
        output_star_ub: Formal upper bounds (10,)
        num_samples: Number of samples to generate
        num_steps: Number of time steps
        device: Device to run on
        output_dir: Directory to save visualization

    Returns:
        Dictionary with validation results
    """
    print(f"\nValidating with {num_samples} samples...")

    lb = input_star.state_lb
    ub = input_star.state_ub

    sample_outputs = []

    # Identify which dimensions actually vary in the Star set
    varying_dims = np.where(np.abs(ub - lb) > 1e-10)[0]
    num_varying = len(varying_dims)

    with torch.no_grad():
        for i in range(num_samples):
            # Sample from the Star set properly:
            # Only perturb the varying dimensions, keep others fixed
            sample = (
                lb.copy()
            )  # Start with lower bound (fixed dimensions stay at their value)

            # Sample uniformly for each varying dimension
            for dim in varying_dims:
                sample[dim] = np.random.uniform(lb[dim], ub[dim])

            # Reshape to spatial shape
            sample_image = sample.reshape(input_shape)  # (1, 28, 28)
            sample_tensor = (
                torch.from_numpy(sample_image).unsqueeze(0).float()
            )  # (1, 1, 28, 28)

            # Encode and simulate
            sample_encoded = encode_first_to_fire(sample_tensor, num_steps=num_steps)
            sample_encoded = sample_encoded.to(device)

            # Forward pass
            out_rec = model(sample_encoded)  # (T, 1, 10)

            # Compute first spike times (matching formal decoding and decode_first_to_fire)
            threshold = 0.1
            num_classes = out_rec.shape[2]
            spike_times = torch.full(
                (num_classes,), num_steps, dtype=torch.float32, device=device
            )

            # Find first spike time for each output neuron
            for t in range(num_steps):
                out_t = out_rec[t, 0, :]  # (10,)
                spiked = (out_t > threshold) & (spike_times == num_steps)
                spike_times[spiked] = t

            first_spike_times = spike_times.cpu().numpy()  # (10,)
            sample_outputs.append(first_spike_times)

    sample_outputs = np.stack(sample_outputs, axis=0)  # (num_samples, 10)

    # Extract formal bounds from Star set (cached state bounds)
    output_star_lb = output_star.state_lb
    output_star_ub = output_star.state_ub

    # Compute empirical bounds
    empirical_lb = sample_outputs.min(axis=0)
    empirical_ub = sample_outputs.max(axis=0)

    # Check containment using Star.contains() method (affine representation)
    samples_contained = []
    samples_not_contained = []
    star_method_used = 0
    fallback_method_used = 0
    for idx, sample in enumerate(sample_outputs):
        # Use Star's contains method to check if sample is in the affine set
        try:
            is_contained = output_star.contains(sample)
            star_method_used += 1
            samples_contained.append(is_contained)
            if not is_contained:
                samples_not_contained.append((idx, sample))
        except Exception as e:
            # Fallback to box containment check if Star.contains fails
            fallback_method_used += 1
            within_lb = np.all(sample >= output_star_lb - 1e-6)
            within_ub = np.all(sample <= output_star_ub + 1e-6)
            samples_contained.append(within_lb and within_ub)
            if not (within_lb and within_ub):
                samples_not_contained.append((idx, sample))

    print(
        f"  Containment check: Star.contains() used {star_method_used}/{num_samples}, fallback used {fallback_method_used}/{num_samples}"
    )

    coverage = 100.0 * np.mean(samples_contained)

    # Debug: print samples that are not contained
    if len(samples_not_contained) > 0:
        print(
            f"\n  WARNING: {len(samples_not_contained)} samples NOT contained in Star:"
        )
        for idx, sample in samples_not_contained[:5]:  # Show first 5
            violations = []
            for class_idx in range(len(sample)):
                if sample[class_idx] < output_star_lb[class_idx] - 1e-6:
                    violations.append(
                        f"class {class_idx}: {sample[class_idx]:.2f} < {output_star_lb[class_idx]:.2f} (lb)"
                    )
                elif sample[class_idx] > output_star_ub[class_idx] + 1e-6:
                    violations.append(
                        f"class {class_idx}: {sample[class_idx]:.2f} > {output_star_ub[class_idx]:.2f} (ub)"
                    )
            print(f"    Sample {idx}: {', '.join(violations)}")

    # Also check if empirical bounds are contained
    lb_contained = np.all(empirical_lb >= output_star_lb - 1e-6)
    ub_contained = np.all(empirical_ub <= output_star_ub + 1e-6)
    all_contained = lb_contained and ub_contained

    # Compute over-approximation ratio
    formal_range = output_star_ub - output_star_lb
    empirical_range = empirical_ub - empirical_lb
    over_approx_ratio = formal_range / (empirical_range + 1e-10)

    print(f"\nValidation Results:")
    print(
        f"  Coverage: {coverage:.1f}% ({int(np.sum(samples_contained))}/{num_samples} samples contained)"
    )
    print(
        f"  Status: {'PASS' if coverage == 100.0 else 'PARTIAL' if coverage > 0 else 'FAIL'}"
    )
    print(f"  Empirical lower bound contained: {lb_contained}")
    print(f"  Empirical upper bound contained: {ub_contained}")

    # Debug: show per-class bounds
    print(f"\n  Per-class bounds comparison:")
    for class_idx in range(len(output_star_lb)):
        formal_lb = output_star_lb[class_idx]
        formal_ub = output_star_ub[class_idx]
        emp_lb = empirical_lb[class_idx]
        emp_ub = empirical_ub[class_idx]
        status = (
            "✓" if (emp_lb >= formal_lb - 1e-6 and emp_ub <= formal_ub + 1e-6) else "✗"
        )
        print(
            f"    Class {class_idx}: Formal [{formal_lb:5.1f}, {formal_ub:5.1f}]  Empirical [{emp_lb:5.1f}, {emp_ub:5.1f}]  {status}"
        )

    print(f"\n  Over-approximation ratio (per class): {over_approx_ratio}")
    print(f"  Mean ratio: {over_approx_ratio.mean():.2f}x")

    # Visualize comparison (matching layer-by-layer style with envelopes)
    fig, ax = plt.subplots(1, 1, figsize=(14, 7))

    classes = np.arange(10)

    # Plot formal bounds as filled envelope (matching layer viz style)
    ax.fill_between(
        classes,
        output_star_lb,
        output_star_ub,
        alpha=0.3,
        color="red",
        label="Formal Bounds (Star Set)",
    )

    # Plot formal bound lines
    ax.plot(classes, output_star_lb, "r-", linewidth=2, label="Formal Lower Bound")
    ax.plot(classes, output_star_ub, "r--", linewidth=2, label="Formal Upper Bound")

    # Mark formal bounds with scatter
    ax.scatter(classes, output_star_lb, s=50, color="darkred", alpha=0.7, zorder=5)
    ax.scatter(classes, output_star_ub, s=50, color="darkred", alpha=0.7, zorder=5)

    # Plot empirical samples as scatter with jitter
    for i in range(10):
        class_samples = sample_outputs[:, i]
        x = np.full(len(class_samples), i)
        x_jitter = x + np.random.uniform(-0.15, 0.15, len(x))
        ax.scatter(
            x_jitter,
            class_samples,
            alpha=0.6,
            s=30,
            color="blue",
            edgecolors="navy",
            linewidths=0.5,
            label="Empirical Samples" if i == 0 else "",
            zorder=3,
        )

    # Add empirical bounds envelope (optional - for comparison)
    ax.fill_between(
        classes,
        empirical_lb,
        empirical_ub,
        alpha=0.15,
        color="blue",
        label="Empirical Range",
    )

    ax.set_xlabel("Class (Digit)", fontsize=12, fontweight="bold")
    ax.set_ylabel("First Spike Time (steps)", fontsize=12, fontweight="bold")
    ax.set_title(
        f"Output Layer First-to-Fire Time Bounds\n"
        f"Formal (Star Set) vs. Empirical ({num_samples} samples) | Coverage: {coverage:.1f}%",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xticks(classes)
    ax.set_ylim(-0.5, num_steps + 0.5)
    ax.invert_yaxis()  # Earlier spikes (lower values) at top
    ax.legend(loc="best", fontsize=10, framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout()
    plt.savefig(output_dir / "validation_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved validation visualization")

    return {
        "coverage": coverage,
        "all_contained": all_contained,
        "empirical_lb": empirical_lb,
        "empirical_ub": empirical_ub,
        "over_approx_ratio": over_approx_ratio,
        "sample_outputs": sample_outputs,
    }


def main():
    parser = argparse.ArgumentParser(
        description="MNIST First-to-Fire Star Set Visualization"
    )
    parser.add_argument(
        "--image-idx", type=int, default=0, help="Test image index (0-9999)"
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.05,
        help="Perturbation epsilon (default: 0.05)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=100,
        help="Number of validation samples (default: 100)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint (defaults to checkpoints/snn_mnist_best.pth relative to script)",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")

    args = parser.parse_args()

    # Setup
    device = torch.device("cpu")  # Star set computation on CPU
    num_steps = 25

    # Determine paths based on current working directory
    cwd = Path.cwd()
    if cwd.name == "MNIST_examples":
        # Running from MNIST_examples folder
        output_dir = Path("outputs/star_visualization")
        if args.checkpoint is None:
            args.checkpoint = "checkpoints/snn_mnist_best.pth"
    else:
        # Running from project root or elsewhere
        output_dir = Path("examples/MNIST_examples/outputs/star_visualization")
        if args.checkpoint is None:
            args.checkpoint = "examples/MNIST_examples/checkpoints/snn_mnist_best.pth"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("MNIST FIRST-TO-FIRE STAR SET VISUALIZATION")
    print("=" * 80)

    # Step 1: Load model
    model = load_model(args.checkpoint, device)

    # Step 2: Load test image
    image, label = load_test_image(args.image_idx)
    print(f"True label: {label}")

    # Step 3: Create input star set
    input_star, input_shape, perturbed_pixels = create_input_star(image, args.epsilon)

    # Step 4: Visualize input perturbations
    lb_image = input_star.state_lb.reshape(input_shape)
    ub_image = input_star.state_ub.reshape(input_shape)
    visualize_input_perturbations(
        image, lb_image, ub_image, perturbed_pixels, output_dir
    )

    # Step 5: Visualize spike time deltas
    visualize_spike_time_deltas(image, lb_image, ub_image, num_steps, output_dir)

    # Step 6: Create SNNContainer and compute reachability
    print("\nCreating SNNContainer...")
    container = SNNContainer(
        model, encoding_scheme="first-to-fire", time_steps=num_steps
    )

    print(f"\nComputing star set reachability...")
    ftf_rep_cnn = FTFStarRepCNN(
        container,
        input_star,
        input_shape=input_shape,
        verbose=args.verbose,
        device=device,
    )

    output_star = ftf_rep_cnn.compute_reachability()

    print(f"\nOutput star set bounds:")
    print(f"  Lower: {output_star.state_lb}")
    print(f"  Upper: {output_star.state_ub}")

    # Step 6.5: Layer-by-layer visualization
    print(f"\nGenerating layer-by-layer visualization...")
    visualize_layer_by_layer(ftf_rep_cnn, input_shape, args.epsilon, output_dir)

    # Step 7: Validate with sampling
    validation_results = validate_with_sampling(
        model,
        input_star,
        input_shape,
        output_star,
        args.samples,
        num_steps,
        device,
        output_dir,
        perturbed_pixels,
    )

    # Step 8: Summary report
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Image index: {args.image_idx}, True label: {label}")
    print(f"Epsilon: {args.epsilon}")
    print(
        f"Formal output bounds: [{output_star.state_lb.min():.3f}, {output_star.state_ub.max():.3f}]"
    )
    print(f"Validation coverage: {validation_results['coverage']:.1f}%")
    print(
        f"Mean over-approximation ratio: {validation_results['over_approx_ratio'].mean():.2f}x"
    )
    print(f"\nAll visualizations saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
