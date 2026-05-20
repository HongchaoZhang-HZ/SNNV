"""
MNIST First-to-Fire Star Set Reachability - Symbolic Approach (WORK IN PROGRESS)

⚠️  WARNING: This script is currently under development and does NOT work for CNNs.
⚠️  Symbolic propagation via TemporalZono is only implemented for fully-connected SNNs.
⚠️  For CNNs, use ftf_scnn_star_rep.py (numeric/explicit approach) instead.

This script ATTEMPTS to demonstrate SYMBOLIC star set propagation through a
convolutional SNN trained on MNIST with first-to-fire encoding, using case
splitting and TemporalZono.

CURRENT LIMITATIONS:
1. propagate_symbolic_temporal() not implemented for Conv2d/MaxPool2d layers
2. TemporalZono._propagate_conv2d() needs symbolic mode implementation
3. Only works for fully-connected SNNs (see examples/ftf_star_rep_symb_demo.py)

For working symbolic analysis examples with fully-connected SNNs, see:
- examples/ftf_star_rep_symb_demo.py (2D input → 1D output regressor)
- examples/ftf_star_rep_symb_regressor.py (alternative regressor)

INTENDED USAGE (when implemented):
    uv run python examples/MNIST_examples/ftf_scnn_star_rep_symbolic.py [--image-idx 0] [--epsilon 0.01] [--num-pixels 2]

Key differences from ftf_scnn_star_rep.py (which DOES work):
1. Symbolic: Propagates affine constraints symbolically
2. Exact: No over-approximation (when working)
3. Limited: Only 1-3 pixels due to case splitting explosion
4. Incomplete: CNN layers not yet supported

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
from src.snn_decomp.DecompositionEngine import DecompositionEngine
from src.snn_decomp.sets import Star
from src.snn_decomp.sets.temporal_zono import TemporalZono
from src.snn_decomp.sets.vertex_enum import enumerate_star_predicate_vertices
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
    image: np.ndarray, epsilon: float, num_perturb_pixels: int = 5
) -> tuple[Star, tuple[int, int, int], list[tuple[int, int]]]:
    """
    Create input star set around MNIST image with selective pixel perturbation.

    For symbolic case splitting, we need SMALL perturbations (<=5 pixels recommended).
    Only perturbs the brightest non-background pixels.

    Args:
        image: MNIST image (1, 28, 28)
        epsilon: Perturbation radius in normalized intensity
        num_perturb_pixels: Number of pixels to perturb (keep small, e.g., 3-5)

    Returns:
        Tuple of (input_star, input_shape, perturbed_pixel_coords)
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
    print(
        f"  ⚠️  Symbolic analysis: complexity scales with 2^(num_pixels × num_timesteps)"
    )

    return input_star, input_shape, perturbed_pixel_coords


def encode_input_star_to_temporal(
    input_star: Star, input_shape: tuple, num_timesteps: int, verbose: bool = True
) -> TemporalZono:
    """
    Encode input Star (pixel intensities) to TemporalZono (spike times).

    This converts the input from pixel intensity space to temporal spike-time space.
    For MNIST first-to-fire encoding, brighter pixels spike earlier.

    Args:
        input_star: Input Star in pixel space
        input_shape: Original spatial shape (C, H, W)
        num_timesteps: Number of time steps
        verbose: Print debug info

    Returns:
        TemporalZono with encoded spike patterns as cases
    """
    if verbose:
        print(f"\n{'='*80}")
        print(f"ENCODING INPUT STAR TO TEMPORAL SPIKE REPRESENTATION")
        print(f"{'='*80}")
        print(f"Input bounds: [{input_star.state_lb.min():.3f}, {input_star.state_ub.max():.3f}]")

    # Identify varying dimensions (where lb != ub)
    lb = input_star.state_lb
    ub = input_star.state_ub
    varying_dims = np.where(np.abs(ub - lb) > 1e-10)[0]
    n_varying = len(varying_dims)

    if verbose:
        print(f"Found {n_varying} varying dimensions out of {len(lb)} total dimensions")

    # Enumerate corner vertices in the varying dimensions
    n_vertices = 2**n_varying
    if n_vertices > 1000:
        raise RuntimeError(
            f"Too many vertices to enumerate: 2^{n_varying} = {n_vertices}. "
            f"Please reduce num_perturb_pixels to <= 10."
        )

    if verbose:
        print(f"Enumerating {n_vertices} corner vertices...")

    # Generate all corner vertices
    vertices_x = []
    for v_idx in range(n_vertices):
        vertex = lb.copy()
        for dim_idx, dim in enumerate(varying_dims):
            # Use binary representation: bit i determines dimension i
            if (v_idx >> dim_idx) & 1:
                vertex[dim] = ub[dim]
        vertices_x.append(vertex)

    # For each vertex, compute spike times
    spike_patterns = {}
    for vertex_x in vertices_x:
        # Reshape to spatial shape for encoding
        x_spatial = vertex_x.reshape(input_shape)
        x_tensor = torch.from_numpy(x_spatial).float().unsqueeze(0)  # (1, C, H, W)

        # Encode using first-to-fire
        encoded = encode_first_to_fire(x_tensor, num_steps=num_timesteps)

        # Find spike times for each neuron (flatten spatial dimensions)
        encoded_flat = encoded.reshape(1, -1, num_timesteps)  # (1, C*H*W, T)

        spike_times = []
        for neuron in range(encoded_flat.shape[1]):
            spike_indices = np.where(encoded_flat[0, neuron, :].numpy() > 0)[0]
            if len(spike_indices) > 0:
                spike_times.append(spike_indices[0])
            else:
                spike_times.append(None)  # No spike

        spike_times_tuple = tuple(spike_times)

        if spike_times_tuple not in spike_patterns:
            spike_patterns[spike_times_tuple] = {
                "encoded": encoded,
                "vertex_x": vertex_x,
            }

    if verbose:
        print(f"Found {len(spike_patterns)} unique spike-time patterns:")
        for i, (times, data) in enumerate(list(spike_patterns.items())[:5]):
            non_none = sum(1 for t in times if t is not None)
            print(
                f"  Pattern {i}: {non_none}/{len(times)} neurons spike"
            )

    # Create TemporalZono with cases
    num_neurons = input_star.dim
    temporal_zono = TemporalZono(
        num_neurons=num_neurons, num_timesteps=num_timesteps, is_symbolic=False
    )

    # For each unique spike pattern, create a case
    for spike_times, data in spike_patterns.items():
        encoded = data["encoded"]
        encoded_flat = encoded.reshape(1, -1, num_timesteps)  # (1, C*H*W, T)

        # Create Stars for each timestep
        for t in range(num_timesteps):
            spikes_t = encoded_flat[0, :, t].numpy()  # (C*H*W,)

            # Create Star for these spike values
            n_pred = input_star.V.shape[1] - 1
            V_spike = np.zeros((num_neurons, n_pred + 1), dtype=np.float64)
            V_spike[:, 0] = spikes_t

            spike_star = Star(
                V=V_spike,
                C=input_star.C,
                d=input_star.d,
                pred_lb=input_star.pred_lb,
                pred_ub=input_star.pred_ub,
            )

            temporal_zono.add_case_at_time(t, spike_star)

    if verbose:
        print(f"✅ Created temporal input with {temporal_zono.total_cases()} total cases")
        print(f"{'='*80}\n")

    return temporal_zono


def symbolic_reachability_analysis(
    container: SNNContainer,
    input_temporal_zono: TemporalZono,
    input_star: Star,
    input_shape: tuple,
    num_timesteps: int,
    verbose: bool = True,
) -> tuple[Star, DecompositionEngine]:
    """
    Compute output reachability using symbolic LIF propagation with case splitting.

    Args:
        container: SNNContainer with CNN model
        input_temporal_zono: Encoded input as TemporalZono
        input_star: Original input star (for engine initialization)
        input_shape: Original spatial shape (C, H, W)
        num_timesteps: Number of time steps
        verbose: Print debug info

    Returns:
        Tuple of (output_star, decomposition_engine)
    """
    if verbose:
        print("=" * 80)
        print("SYMBOLIC REACHABILITY ANALYSIS")
        print("=" * 80)

    # Create decomposition engine
    engine = DecompositionEngine(container, time_steps=num_timesteps)

    # Decompose network using a sample input (needed to initialize layers)
    sample_input_flat = (input_star.state_lb + input_star.state_ub) / 2.0
    sample_input_spatial = sample_input_flat.reshape(input_shape)  # (C, H, W)
    sample_input_tensor = torch.from_numpy(sample_input_spatial).float()
    engine.decompose(sample_input_tensor)

    if verbose:
        print(f"\nNetwork: {len(engine.decomposed_layers)} layers")
        for idx, layer in engine.decomposed_layers.items():
            print(f"  Layer {idx}: {layer.layer_name} ({layer.layer_type})")
        print(
            f"\nInput has {input_temporal_zono.total_cases()} cases across {input_temporal_zono.num_timesteps} timesteps"
        )

    # Propagate symbolically through network
    try:
        output_star = engine.propagate_symbolic_temporal(input_temporal_zono, symbolic=True)

        # For MNIST classification, output is first-to-fire time (not averaged)
        # So we don't need to divide by num_timesteps like the regressor example

        if verbose:
            print(f"\n{'='*80}")
            print(f"SYMBOLIC REACHABILITY COMPLETE")
            print(f"{'='*80}")
            if output_star is not None and output_star.state_lb is not None:
                print(f"Output bounds:")
                print(f"  Lower: {output_star.state_lb}")
                print(f"  Upper: {output_star.state_ub}")
            print(f"{'='*80}\n")

        return output_star, engine

    except Exception as e:
        print(f"\n❌ Symbolic propagation failed: {e}")
        import traceback

        traceback.print_exc()
        raise


def validate_with_sampling(
    model: SNNClassifier,
    input_star: Star,
    input_shape: tuple,
    output_star: Star,
    num_samples: int,
    num_steps: int,
    device: torch.device,
    output_dir: Path,
) -> dict:
    """
    Validate formal bounds by sampling points within input star.

    Args:
        model: Trained SNN model
        input_star: Input star set
        input_shape: Original spatial shape (C, H, W)
        output_star: Output star from symbolic analysis
        num_samples: Number of samples to generate
        num_steps: Number of time steps
        device: Device to run on
        output_dir: Directory to save visualization

    Returns:
        Dictionary with validation results
    """
    print(f"\n{'='*80}")
    print(f"VALIDATION WITH SAMPLING")
    print(f"{'='*80}")
    print(f"Sampling {num_samples} points from input star...")

    lb = input_star.state_lb
    ub = input_star.state_ub

    sample_outputs = []

    # Identify which dimensions actually vary in the Star set
    varying_dims = np.where(np.abs(ub - lb) > 1e-10)[0]
    num_varying = len(varying_dims)

    print(f"  {num_varying} dimensions vary in input star")

    with torch.no_grad():
        for i in range(num_samples):
            # Sample from the Star set properly:
            # Only perturb the varying dimensions, keep others fixed
            sample = lb.copy()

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

            # Compute first spike times (matching formal decoding)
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

    # Extract formal bounds from Star set
    output_star_lb = output_star.state_lb
    output_star_ub = output_star.state_ub

    # Compute empirical bounds
    empirical_lb = sample_outputs.min(axis=0)
    empirical_ub = sample_outputs.max(axis=0)

    # Check containment
    samples_contained = []
    for idx, sample in enumerate(sample_outputs):
        within_lb = np.all(sample >= output_star_lb - 1e-6)
        within_ub = np.all(sample <= output_star_ub + 1e-6)
        samples_contained.append(within_lb and within_ub)

    coverage = 100.0 * np.mean(samples_contained)

    # Check if empirical bounds are contained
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
        f"  Status: {'PASS ✅' if coverage == 100.0 else 'PARTIAL ⚠️' if coverage > 0 else 'FAIL ❌'}"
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
            f"    Class {class_idx}: Formal [{formal_lb:5.1f}, {formal_ub:5.1f}]  "
            f"Empirical [{emp_lb:5.1f}, {emp_ub:5.1f}]  {status}"
        )

    print(f"\n  Over-approximation ratio (mean): {over_approx_ratio.mean():.2f}x")

    # Visualize comparison
    fig, ax = plt.subplots(1, 1, figsize=(14, 7))

    classes = np.arange(10)

    # Plot formal bounds as filled envelope
    ax.fill_between(
        classes,
        output_star_lb,
        output_star_ub,
        alpha=0.3,
        color="red",
        label="Symbolic Formal Bounds",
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

    # Add empirical bounds envelope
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
        f"Output Layer First-to-Fire Time Bounds (SYMBOLIC)\n"
        f"Formal (Symbolic Case Splitting) vs. Empirical ({num_samples} samples) | Coverage: {coverage:.1f}%",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xticks(classes)
    ax.set_ylim(-0.5, num_steps + 0.5)
    ax.invert_yaxis()  # Earlier spikes (lower values) at top
    ax.legend(loc="best", fontsize=10, framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout()
    plt.savefig(
        output_dir / "symbolic_validation_comparison.png", dpi=150, bbox_inches="tight"
    )
    plt.close()
    print(f"\nSaved validation visualization to {output_dir}")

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
        description="MNIST First-to-Fire Star Set Symbolic Reachability"
    )
    parser.add_argument(
        "--image-idx", type=int, default=0, help="Test image index (0-9999)"
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.01,
        help="Perturbation epsilon (keep small for symbolic, e.g., 0.01)",
    )
    parser.add_argument(
        "--num-pixels",
        type=int,
        default=3,
        help="Number of pixels to perturb (keep small, e.g., 3-5)",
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
    device = torch.device("cpu")  # Symbolic analysis on CPU
    num_steps = 25

    # Determine paths based on current working directory
    cwd = Path.cwd()
    if cwd.name == "MNIST_examples":
        # Running from MNIST_examples folder
        output_dir = Path("outputs/symbolic_star_visualization")
        if args.checkpoint is None:
            args.checkpoint = "checkpoints/snn_mnist_best.pth"
    else:
        # Running from project root or elsewhere
        output_dir = Path("examples/MNIST_examples/outputs/symbolic_star_visualization")
        if args.checkpoint is None:
            args.checkpoint = "examples/MNIST_examples/checkpoints/snn_mnist_best.pth"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("MNIST FIRST-TO-FIRE SYMBOLIC STAR SET REACHABILITY")
    print("=" * 80)

    # Step 1: Load model
    model = load_model(args.checkpoint, device)

    # Step 2: Load test image
    image, label = load_test_image(args.image_idx)
    print(f"True label: {label}")

    # Step 3: Create input star set (small perturbation for symbolic)
    input_star, input_shape, perturbed_pixels = create_input_star(
        image, args.epsilon, args.num_pixels
    )

    # Step 4: Create SNNContainer
    print("\nCreating SNNContainer...")
    container = SNNContainer(
        model, encoding_scheme="first-to-fire", time_steps=num_steps
    )

    # Step 5: Encode input star to temporal spike representation
    input_temporal_zono = encode_input_star_to_temporal(
        input_star, input_shape, num_steps, verbose=args.verbose
    )

    # Step 6: Symbolic reachability analysis
    output_star, engine = symbolic_reachability_analysis(
        container,
        input_temporal_zono,
        input_star,
        input_shape,
        num_steps,
        verbose=args.verbose,
    )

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
    )

    # Step 8: Summary report
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Image index: {args.image_idx}, True label: {label}")
    print(f"Epsilon: {args.epsilon}, Perturbed pixels: {args.num_pixels}")
    print(
        f"Formal output bounds: [{output_star.state_lb.min():.3f}, {output_star.state_ub.max():.3f}]"
    )
    print(f"Validation coverage: {validation_results['coverage']:.1f}%")
    print(
        f"Mean over-approximation ratio: {validation_results['over_approx_ratio'].mean():.2f}x"
    )
    print(
        f"\n⚠️  Note: Symbolic analysis is exact but computationally expensive."
    )
    print(
        f"    For larger perturbations, consider using ftf_scnn_star_rep.py (numeric approach)."
    )
    print(f"\nAll visualizations saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
