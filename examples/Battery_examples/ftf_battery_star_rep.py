"""
NASA Battery RUL First-to-Fire Star Set Visualization and Verification

This script demonstrates star set propagation through an SNN regressor
trained on NASA battery data with first-to-fire encoding. It:
1. Loads a trained battery RUL model
2. Creates an input star set around test features
3. Visualizes feature perturbations and spike time distributions
4. Computes star set reachability through FC+LIF layers
5. Validates formal bounds against sampling

Usage:
    python examples/Battery_examples/ftf_battery_star_rep.py [--sample-idx 0] [--epsilon 0.05] [--samples 100]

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
from src.snn_decomp.sets.ftf_star_rep import FTFStarRep
from snn_battery_rul_ftf import SNNBatteryRegressor, encode_first_to_fire


def load_model(checkpoint_path: str, device: torch.device) -> tuple:
    """
    Load trained battery RUL model from checkpoint.

    Args:
        checkpoint_path: Path to .pth checkpoint file
        device: Device to load model on

    Returns:
        Tuple of (model, input_dim, scaler)
    """
    # Load checkpoint (weights_only=False needed for custom objects like scaler)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    input_dim = checkpoint.get("input_dim", 6)  # Default to 6 if not stored
    
    # Initialize model with same hyperparameters as training
    model = SNNBatteryRegressor(input_dim=input_dim, beta=0.95, num_steps=25)

    # Load model weights
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded model from checkpoint (epoch {checkpoint.get('epoch', '?')})")
        scaler = checkpoint.get("scaler", None)
    else:
        model.load_state_dict(checkpoint)
        print(f"Loaded model weights from: {checkpoint_path}")
        scaler = None

    model.to(device)
    model.eval()
    
    return model, input_dim, scaler


def load_test_sample(checkpoint_path: str, sample_idx: int = 0):
    """
    Load a test sample from the dataset used during training.

    Args:
        checkpoint_path: Path to checkpoint with scaler info
        sample_idx: Index of test sample to load

    Returns:
        Tuple of (features, target) where features is (input_dim,)
    """
    from snn_battery_rul_ftf import load_battery_data
    
    # Load dataset
    _, _, test_loader, input_dim, scaler = load_battery_data(
        batch_size=1, validation_split=0.1, test_split=0.15, max_samples=500
    )
    
    # Get sample at index
    for i, (features, target) in enumerate(test_loader):
        if i == sample_idx:
            features_np = features.squeeze(0).numpy()  # (input_dim,)
            target_np = target.item()
            
            print(f"Loaded test sample {sample_idx}:")
            print(f"  Features shape: {features_np.shape}")
            print(f"  Feature range: [{features_np.min():.3f}, {features_np.max():.3f}]")
            print(f"  Target (normalized): {target_np:.3f}")
            
            if scaler is not None:
                target_denorm = target_np * (scaler.y_max - scaler.y_min) + scaler.y_min
                print(f"  Target (RUL): {target_denorm:.2f}")
            
            return features_np, target_np
    
    raise ValueError(f"Sample index {sample_idx} not found in test set")


def create_input_star(features: np.ndarray, epsilon: float) -> Star:
    """
    Create input star set around battery features.

    Args:
        features: Battery features (input_dim,) with values in [0, 1]
        epsilon: Perturbation radius in normalized units

    Returns:
        Input star set
    """
    # Create axis-aligned box around features
    lb = np.clip(features - epsilon, 0.0, 1.0)
    ub = np.clip(features + epsilon, 0.0, 1.0)

    input_star = Star.from_bounds(lb, ub)

    print(f"Created input star set:")
    print(f"  Input dimension: {len(features)}")
    print(f"  Epsilon: {epsilon}")
    print(f"  Bounds: [{lb.min():.3f}, {ub.max():.3f}]")

    return input_star


def visualize_input_perturbations(
    features: np.ndarray,
    lower_bound: np.ndarray,
    upper_bound: np.ndarray,
    output_dir: Path,
):
    """
    Visualize original features and perturbation ranges.

    Args:
        features: Original features (input_dim,)
        lower_bound: Lower bound features (input_dim,)
        upper_bound: Upper bound features (input_dim,)
        output_dir: Directory to save visualization
    """
    input_dim = len(features)
    feature_names = [f"Feature {i+1}" for i in range(input_dim)]

    fig, ax = plt.subplots(1, 1, figsize=(12, 6))

    x = np.arange(input_dim)
    
    # Plot original features
    ax.plot(x, features, "o-", linewidth=2, markersize=8, label="Original", color="blue")
    
    # Plot perturbation envelope
    ax.fill_between(x, lower_bound, upper_bound, alpha=0.3, color="red", label="Perturbation Range")
    
    # Plot bounds
    ax.plot(x, lower_bound, "--", linewidth=1.5, color="darkred", label="Lower Bound")
    ax.plot(x, upper_bound, "--", linewidth=1.5, color="darkred", label="Upper Bound")

    ax.set_xlabel("Feature Index", fontweight="bold")
    ax.set_ylabel("Normalized Feature Value", fontweight="bold")
    ax.set_title("Input Features and Perturbation Bounds", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(feature_names, rotation=45, ha="right")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "input_perturbations.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved input perturbation visualization")


def visualize_spike_time_deltas(
    features: np.ndarray,
    lower_bound: np.ndarray,
    upper_bound: np.ndarray,
    num_steps: int,
    output_dir: Path,
):
    """
    Visualize spike time differences between lower and upper bounds.

    Args:
        features: Original features (input_dim,)
        lower_bound: Lower bound features (input_dim,)
        upper_bound: Upper bound features (input_dim,)
        num_steps: Number of time steps for encoding
        output_dir: Directory to save visualization
    """
    # Convert to tensors
    features_tensor = torch.from_numpy(features).unsqueeze(0)  # (1, input_dim)
    lb_tensor = torch.from_numpy(lower_bound).unsqueeze(0)
    ub_tensor = torch.from_numpy(upper_bound).unsqueeze(0)

    # Encode using first-to-fire
    spikes_orig = encode_first_to_fire(features_tensor, num_steps=num_steps)  # (1, input_dim, T)
    spikes_lb = encode_first_to_fire(lb_tensor, num_steps=num_steps)
    spikes_ub = encode_first_to_fire(ub_tensor, num_steps=num_steps)

    # Extract first spike times per feature
    def get_first_spike_times(spikes):
        # spikes: (1, input_dim, T)
        spikes_np = spikes.squeeze().numpy()  # (input_dim, T)
        first_times = np.argmax(spikes_np, axis=-1)  # (input_dim,)
        # Handle features that never spike
        no_spike_mask = spikes_np.sum(axis=-1) == 0
        first_times[no_spike_mask] = num_steps
        return first_times

    times_orig = get_first_spike_times(spikes_orig)
    times_lb = get_first_spike_times(spikes_lb)
    times_ub = get_first_spike_times(spikes_ub)

    # Compute spike time deltas
    delta_lb = np.abs(times_lb - times_orig)
    delta_ub = np.abs(times_ub - times_orig)
    delta_max = np.maximum(delta_lb, delta_ub)

    # Visualize
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))

    input_dim = len(features)
    x = np.arange(input_dim)

    # Plot 1: Spike times comparison
    axes[0].plot(x, times_orig, "o-", linewidth=2, markersize=8, label="Original", color="blue")
    axes[0].plot(x, times_lb, "s--", linewidth=1.5, markersize=6, label="Lower Bound", color="red", alpha=0.7)
    axes[0].plot(x, times_ub, "^--", linewidth=1.5, markersize=6, label="Upper Bound", color="orange", alpha=0.7)
    axes[0].set_xlabel("Feature Index")
    axes[0].set_ylabel("First Spike Time (steps)")
    axes[0].set_title("First Spike Times Comparison")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].invert_yaxis()  # Earlier spikes at top

    # Plot 2: Spike time deltas
    axes[1].bar(x, delta_max, color="purple", alpha=0.7)
    axes[1].set_xlabel("Feature Index")
    axes[1].set_ylabel("Max Spike Time Delta (steps)")
    axes[1].set_title("Maximum Spike Time Change per Feature")
    axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_dir / "spike_time_delta.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Top-3 features with largest spike time changes:")
    top3_indices = np.argsort(delta_max)[-3:][::-1]
    for i, idx in enumerate(top3_indices, 1):
        print(f"  {i}. Feature {idx}: delta={delta_max[idx]:.1f} steps")


def visualize_layer_by_layer(
    ftf_rep: FTFStarRep,
    epsilon: float,
    output_dir: Path,
):
    """
    Visualize star set propagation through FC+LIF layers.

    Args:
        ftf_rep: FTFStarRep instance with computed reachability
        epsilon: Perturbation epsilon value
        output_dir: Directory to save visualization
    """
    # Get layer activations from FTFStarRep
    if not hasattr(ftf_rep, 'layer_activations') or not ftf_rep.layer_activations:
        print("Warning: No layer activations collected, skipping layer-by-layer visualization")
        return

    layer_activations = ftf_rep.layer_activations
    layer_names = sorted(layer_activations.keys())
    
    num_layers = len(layer_names)
    if num_layers == 0:
        print("Warning: No layers to visualize")
        return
    
    fig, axes = plt.subplots(2, num_layers, figsize=(5 * num_layers, 10))
    if num_layers == 1:
        axes = axes.reshape(2, 1)

    fig.suptitle(
        f"Star Set Propagation Through FC+LIF Layers\nEpsilon: {epsilon:.3f}",
        fontsize=14,
        fontweight="bold",
    )

    for idx, layer_name in enumerate(layer_names):
        activations = layer_activations[layer_name]  # (num_vertices, time, features)
        
        # Determine layer type
        if "lif" in layer_name.lower() or "leaky" in layer_name.lower():
            layer_type = "LIF"
        elif "fc" in layer_name.lower() or "linear" in layer_name.lower():
            layer_type = "Linear"
        else:
            layer_type = layer_name
        
        # Row 1: First spike time distribution
        ax_spatial = axes[0, idx]
        ax_spatial.set_title(
            f"{layer_type} Layer {idx+1}\nFirst Spike Time Bounds",
            fontweight="bold",
        )
        
        num_vertices, T, num_features = activations.shape
        
        # Compute first spike times for each vertex
        first_spike_times = np.full((num_vertices, num_features), T)
        threshold = 0.1 if layer_type == "Linear" else 0.5
        
        for v_idx in range(num_vertices):
            for f_idx in range(num_features):
                activation_trace = activations[v_idx, :, f_idx]
                spike_indices = np.where(activation_trace > threshold)[0]
                if len(spike_indices) > 0:
                    first_spike_times[v_idx, f_idx] = spike_indices[0]
        
        # Get min/max/mean across vertices
        min_vals = first_spike_times.min(axis=0)
        max_vals = first_spike_times.max(axis=0)
        mean_vals = first_spike_times.mean(axis=0)
        
        # Subsample if too many features
        max_features_display = 50
        if num_features > max_features_display:
            subsample_indices = np.linspace(0, num_features - 1, max_features_display, dtype=int)
            feature_indices = subsample_indices
            min_vals = min_vals[subsample_indices]
            max_vals = max_vals[subsample_indices]
            mean_vals = mean_vals[subsample_indices]
        else:
            feature_indices = np.arange(num_features)
        
        # Plot envelope
        ax_spatial.fill_between(
            feature_indices,
            min_vals,
            max_vals,
            alpha=0.3,
            color="blue",
            label="Star set range",
        )
        ax_spatial.plot(feature_indices, mean_vals, "b-", linewidth=2, label="Mean")
        ax_spatial.scatter(feature_indices, min_vals, s=10, color="red", alpha=0.5, label="Min")
        ax_spatial.scatter(feature_indices, max_vals, s=10, color="green", alpha=0.5, label="Max")
        
        ax_spatial.set_xlabel(
            "Neuron Index (subsampled)" if num_features > max_features_display else "Neuron Index"
        )
        ax_spatial.set_ylabel("First Spike Time")
        ax_spatial.set_ylim(-0.5, T + 0.5)
        ax_spatial.grid(True, alpha=0.3)
        ax_spatial.legend(fontsize="small")
        ax_spatial.invert_yaxis()
        
        # Row 2: Temporal evolution
        ax_temporal = axes[1, idx]
        ax_temporal.set_title(
            f"{layer_type} Layer {idx+1}\nTemporal Evolution",
            fontweight="bold",
        )
        
        time_indices = np.arange(T)
        
        # Select up to 5 neurons to visualize
        neurons_to_show = min(5, num_features)
        neuron_subset = np.linspace(0, num_features - 1, neurons_to_show, dtype=int)
        
        for neuron_idx in neuron_subset:
            neuron_traces = activations[:, :, neuron_idx]  # (num_vertices, time)
            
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
    model: SNNBatteryRegressor,
    input_star: Star,
    output_star: Star,
    num_samples: int,
    num_steps: int,
    device: torch.device,
    output_dir: Path,
    scaler=None,
) -> dict:
    """
    Validate formal bounds by sampling points within input star.

    Args:
        model: Trained SNN model
        input_star: Input star set
        output_star: Output star set from reachability computation
        num_samples: Number of samples to generate
        num_steps: Number of time steps
        device: Device to run on
        output_dir: Directory to save visualization
        scaler: Scaler with normalization parameters

    Returns:
        Dictionary with validation results
    """
    print(f"\nValidating with {num_samples} samples...")

    lb = input_star.state_lb
    ub = input_star.state_ub

    sample_outputs = []

    with torch.no_grad():
        for _ in range(num_samples):
            # Sample random point in star set
            sample = np.random.uniform(lb, ub)
            sample_tensor = torch.FloatTensor(sample).unsqueeze(0).to(device)  # (1, input_dim)

            # Encode and forward pass
            sample_encoded = encode_first_to_fire(sample_tensor, num_steps=num_steps)
            out_rec = model(sample_encoded)

            # Decode output (mean over time)
            from snn_battery_rul_ftf import decode_first_to_fire_regression
            prediction = decode_first_to_fire_regression(out_rec, num_steps, training=False)

            sample_outputs.append(prediction.cpu().numpy())

    sample_outputs = np.array(sample_outputs).squeeze()  # (num_samples,)

    # Extract formal bounds from output star
    output_star_lb = output_star.state_lb
    output_star_ub = output_star.state_ub

    # Compute empirical bounds
    empirical_lb = sample_outputs.min()
    empirical_ub = sample_outputs.max()

    # Check containment
    samples_contained = (sample_outputs >= output_star_lb - 1e-6) & (
        sample_outputs <= output_star_ub + 1e-6
    )
    coverage = 100.0 * np.mean(samples_contained)

    # Over-approximation ratio
    formal_range = output_star_ub - output_star_lb
    empirical_range = empirical_ub - empirical_lb
    over_approx_ratio = formal_range / (empirical_range + 1e-10)

    print(f"\nValidation Results:")
    print(f"  Coverage: {coverage:.1f}% ({int(np.sum(samples_contained))}/{num_samples} samples contained)")
    print(f"  Status: {'PASS' if coverage == 100.0 else 'PARTIAL' if coverage > 0 else 'FAIL'}")
    print(f"  Formal bounds: [{output_star_lb[0]:.4f}, {output_star_ub[0]:.4f}]")
    print(f"  Empirical bounds: [{empirical_lb:.4f}, {empirical_ub:.4f}]")
    print(f"  Over-approximation ratio: {over_approx_ratio[0]:.2f}x")

    # Denormalize if scaler is available
    if scaler is not None:
        output_star_lb_denorm = output_star_lb * (scaler.y_max - scaler.y_min) + scaler.y_min
        output_star_ub_denorm = output_star_ub * (scaler.y_max - scaler.y_min) + scaler.y_min
        empirical_lb_denorm = empirical_lb * (scaler.y_max - scaler.y_min) + scaler.y_min
        empirical_ub_denorm = empirical_ub * (scaler.y_max - scaler.y_min) + scaler.y_min
        sample_outputs_denorm = sample_outputs * (scaler.y_max - scaler.y_min) + scaler.y_min
        
        print(f"\nDenormalized Results (RUL):")
        print(f"  Formal bounds: [{output_star_lb_denorm[0]:.2f}, {output_star_ub_denorm[0]:.2f}]")
        print(f"  Empirical bounds: [{empirical_lb_denorm:.2f}, {empirical_ub_denorm:.2f}]")
    else:
        sample_outputs_denorm = sample_outputs

    # Visualize
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))

    # Plot formal bounds as horizontal bands
    ax.axhspan(
        output_star_lb[0],
        output_star_ub[0],
        alpha=0.3,
        color="red",
        label="Formal Bounds (Star Set)",
    )
    ax.axhline(output_star_lb[0], color="darkred", linewidth=2, linestyle="-", label="Formal Lower")
    ax.axhline(output_star_ub[0], color="darkred", linewidth=2, linestyle="--", label="Formal Upper")

    # Plot empirical samples as histogram
    ax.hist(
        sample_outputs,
        bins=30,
        alpha=0.6,
        color="blue",
        label=f"Empirical Samples (n={num_samples})",
        edgecolor="black",
    )

    # Plot empirical bounds
    ax.axvline(empirical_lb, color="blue", linewidth=2, linestyle=":", label="Empirical Min")
    ax.axvline(empirical_ub, color="blue", linewidth=2, linestyle=":", label="Empirical Max")

    ax.set_xlabel("RUL Prediction (normalized)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Frequency", fontsize=12, fontweight="bold")
    ax.set_title(
        f"Output RUL Prediction Bounds\n"
        f"Formal (Star Set) vs. Empirical ({num_samples} samples) | Coverage: {coverage:.1f}%",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend(loc="best", fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_dir / "validation_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved validation visualization")

    return {
        "coverage": coverage,
        "empirical_lb": empirical_lb,
        "empirical_ub": empirical_ub,
        "over_approx_ratio": over_approx_ratio[0],
        "sample_outputs": sample_outputs,
    }


def main():
    parser = argparse.ArgumentParser(
        description="NASA Battery RUL First-to-Fire Star Set Visualization"
    )
    parser.add_argument(
        "--sample-idx", type=int, default=0, help="Test sample index (default: 0)"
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
        help="Path to model checkpoint (defaults to checkpoints/snn_battery_best.pth)",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")

    args = parser.parse_args()

    # Setup
    device = torch.device("cpu")  # Star set computation on CPU
    num_steps = 25

    # Determine paths
    cwd = Path.cwd()
    if cwd.name == "Battery_examples":
        checkpoint_dir = Path("checkpoints")
        output_dir = Path("outputs")
    else:
        checkpoint_dir = Path("examples/Battery_examples/checkpoints")
        output_dir = Path("examples/Battery_examples/outputs")
    
    if args.checkpoint is None:
        args.checkpoint = str(checkpoint_dir / "snn_battery_best.pth")
    
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("NASA BATTERY RUL FIRST-TO-FIRE STAR SET VISUALIZATION")
    print("=" * 80)

    # Step 1: Load model
    model, input_dim, scaler = load_model(args.checkpoint, device)

    # Step 2: Load test sample
    features, target = load_test_sample(args.checkpoint, args.sample_idx)
    print(f"True target (normalized): {target:.4f}")

    # Step 3: Create input star set
    input_star = create_input_star(features, args.epsilon)

    # Step 4: Visualize input perturbations
    lb_features = input_star.state_lb
    ub_features = input_star.state_ub
    visualize_input_perturbations(features, lb_features, ub_features, output_dir)

    # Step 5: Visualize spike time deltas
    visualize_spike_time_deltas(features, lb_features, ub_features, num_steps, output_dir)

    # Step 6: Create SNNContainer and compute reachability
    print("\nCreating SNNContainer...")
    container = SNNContainer(
        model, encoding_scheme="first-to-fire", time_steps=num_steps
    )

    print(f"\nComputing star set reachability...")
    ftf_rep = FTFStarRep(
        container,
        input_star,
        verbose=args.verbose,
        device=device,
    )

    output_star = ftf_rep.compute_reachability()

    print(f"\nOutput star set bounds:")
    print(f"  Lower: {output_star.state_lb}")
    print(f"  Upper: {output_star.state_ub}")

    # Step 6.5: Layer-by-layer visualization
    print(f"\nGenerating layer-by-layer visualization...")
    visualize_layer_by_layer(ftf_rep, args.epsilon, output_dir)

    # Step 7: Validate with sampling
    validation_results = validate_with_sampling(
        model,
        input_star,
        output_star,
        args.samples,
        num_steps,
        device,
        output_dir,
        scaler,
    )

    # Step 8: Summary report
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Sample index: {args.sample_idx}, True target: {target:.4f}")
    print(f"Epsilon: {args.epsilon}")
    print(f"Formal output bounds: [{output_star.state_lb[0]:.4f}, {output_star.state_ub[0]:.4f}]")
    print(f"Validation coverage: {validation_results['coverage']:.1f}%")
    print(f"Over-approximation ratio: {validation_results['over_approx_ratio']:.2f}x")
    print(f"\nAll visualizations saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
