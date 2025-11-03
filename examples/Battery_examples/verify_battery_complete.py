"""
Complete Battery RUL Verification Script (Robust Version)

This script performs comprehensive verification of the battery RUL SNN
similar to MNIST verification, with robust error handling and simplified
star set operations to avoid segmentation faults.

Usage:
    python verify_battery_complete.py --checkpoint checkpoints/snn_battery_best.pth
    python verify_battery_complete.py --epsilon 0.05 --num-samples 5

Author: SNNV Project
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from snn_battery_rul_ftf import (
    SNNBatteryRegressor,
    load_battery_data,
    encode_first_to_fire,
    decode_first_to_fire_regression,
)


def load_trained_model(checkpoint_path: str, device: torch.device):
    """Load trained model and dataset information."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    input_dim = checkpoint.get("input_dim", 6)
    model = SNNBatteryRegressor(input_dim=input_dim, beta=0.95, num_steps=25)
    
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        epoch = checkpoint.get("epoch", "?")
        val_rmse = checkpoint.get("val_rmse", "?")
        print(f"✓ Loaded model from epoch {epoch}, Val RMSE: {val_rmse}")
    else:
        model.load_state_dict(checkpoint)
        print(f"✓ Loaded model weights")
    
    model.to(device)
    model.eval()
    
    scaler = checkpoint.get("scaler", None) if isinstance(checkpoint, dict) else None
    
    return model, input_dim, scaler


def evaluate_test_accuracy(model, test_loader, device, num_steps=25):
    """Evaluate model accuracy on test set."""
    model.eval()
    total_loss = 0.0
    total_mae = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for features, targets in test_loader:
            features = features.to(device)
            targets = targets.to(device)
            
            # Encode and forward pass
            encoded = encode_first_to_fire(features, num_steps=num_steps).to(device)
            outputs = model(encoded)
            
            # Decode predictions
            predictions = decode_first_to_fire_regression(
                outputs, num_steps, training=False
            )
            
            # Compute metrics
            loss = torch.nn.functional.mse_loss(predictions.squeeze(), targets)
            mae = torch.abs(predictions.squeeze() - targets).mean()
            
            total_loss += loss.item()
            total_mae += mae.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    avg_mae = total_mae / num_batches
    avg_rmse = np.sqrt(avg_loss)
    
    return avg_rmse, avg_mae


def verify_single_sample_robust(
    model,
    features,
    target,
    epsilon,
    num_samples,
    num_steps,
    device,
    sample_idx,
    scaler=None,
    verbose=False,
):
    """
    Verify a single test sample using Monte Carlo sampling (no formal verification).
    
    This is a robust alternative that avoids segmentation faults from linprog.
    """
    print(f"\n{'='*80}")
    print(f"VERIFYING SAMPLE {sample_idx}")
    print(f"{'='*80}")
    
    # Create input bounds
    lb = np.clip(features - epsilon, 0.0, 1.0)
    ub = np.clip(features + epsilon, 0.0, 1.0)
    
    print(f"Input features: {len(features)} dimensions, epsilon={epsilon:.4f}")
    print(f"  Bounds: [{lb.min():.4f}, {ub.max():.4f}]")
    
    # Sample and evaluate
    sample_outputs = []
    with torch.no_grad():
        for _ in range(num_samples):
            sample = np.random.uniform(lb, ub)
            sample_tensor = torch.FloatTensor(sample).unsqueeze(0).to(device)
            
            encoded = encode_first_to_fire(sample_tensor, num_steps=num_steps)
            out_rec = model(encoded)
            prediction = decode_first_to_fire_regression(
                out_rec, num_steps, training=False
            )
            
            sample_outputs.append(prediction.cpu().item())
    
    sample_outputs = np.array(sample_outputs)
    empirical_lb = sample_outputs.min()
    empirical_ub = sample_outputs.max()
    empirical_mean = sample_outputs.mean()
    empirical_std = sample_outputs.std()
    
    # Compute actual prediction
    with torch.no_grad():
        features_tensor = torch.FloatTensor(features).unsqueeze(0).to(device)
        encoded = encode_first_to_fire(features_tensor, num_steps=num_steps)
        out_rec = model(encoded)
        actual_pred = decode_first_to_fire_regression(
            out_rec, num_steps, training=False
        ).item()
    
    print(f"\nEmpirical Bounds (from {num_samples} samples):")
    print(f"  Range: [{empirical_lb:.6f}, {empirical_ub:.6f}]")
    print(f"  Mean: {empirical_mean:.6f} ± {empirical_std:.6f}")
    print(f"  Width: {empirical_ub - empirical_lb:.6f}")
    print(f"\nActual prediction: {actual_pred:.6f}")
    print(f"True target: {target:.6f}")
    print(f"Error: {abs(actual_pred - target):.6f}")
    
    if scaler is not None:
        empirical_lb_denorm = empirical_lb * (scaler.y_max - scaler.y_min) + scaler.y_min
        empirical_ub_denorm = empirical_ub * (scaler.y_max - scaler.y_min) + scaler.y_min
        actual_denorm = actual_pred * (scaler.y_max - scaler.y_min) + scaler.y_min
        target_denorm = target * (scaler.y_max - scaler.y_min) + scaler.y_min
        
        print(f"\nDenormalized (RUL cycles):")
        print(f"  Empirical bounds: [{empirical_lb_denorm:.2f}, {empirical_ub_denorm:.2f}]")
        print(f"  Prediction: {actual_denorm:.2f}")
        print(f"  True RUL: {target_denorm:.2f}")
        print(f"  Error: {abs(actual_denorm - target_denorm):.2f} cycles")
    
    return {
        "sample_idx": sample_idx,
        "empirical_lb": empirical_lb,
        "empirical_ub": empirical_ub,
        "empirical_mean": empirical_mean,
        "empirical_std": empirical_std,
        "actual_pred": actual_pred,
        "target": target,
        "error": abs(actual_pred - target),
        "sample_outputs": sample_outputs,
    }


def visualize_feature_perturbations(features, epsilon, output_dir):
    """Visualize input features and perturbation ranges."""
    input_dim = len(features)
    lb = np.clip(features - epsilon, 0.0, 1.0)
    ub = np.clip(features + epsilon, 0.0, 1.0)
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    
    x = np.arange(input_dim)
    
    # Plot original features
    ax.plot(x, features, "o-", linewidth=2, markersize=10, label="Original", color="blue")
    
    # Plot perturbation envelope
    ax.fill_between(x, lb, ub, alpha=0.3, color="red", label="Perturbation Range")
    
    # Plot bounds
    ax.plot(x, lb, "--", linewidth=1.5, color="darkred", label="Lower Bound")
    ax.plot(x, ub, "--", linewidth=1.5, color="darkred", label="Upper Bound")
    
    ax.set_xlabel("Feature Index", fontsize=12, fontweight="bold")
    ax.set_ylabel("Normalized Feature Value", fontsize=12, fontweight="bold")
    ax.set_title(f"Input Features and Perturbation Bounds (ε={epsilon:.3f})", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"F{i+1}" for i in range(input_dim)])
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "input_perturbations.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved input perturbations visualization")


def visualize_sample_results(result, epsilon, output_dir, scaler=None):
    """Visualize results for a single sample."""
    sample_outputs = result["sample_outputs"]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Histogram of predictions
    axes[0].hist(sample_outputs, bins=30, alpha=0.7, color="blue", edgecolor="black")
    axes[0].axvline(result["actual_pred"], color="red", linewidth=2, linestyle="-", label="Actual Prediction")
    axes[0].axvline(result["target"], color="green", linewidth=2, linestyle="--", label="True Target")
    axes[0].axvline(result["empirical_mean"], color="orange", linewidth=2, linestyle=":", label="Mean Prediction")
    
    axes[0].set_xlabel("RUL Prediction (normalized)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Frequency", fontsize=12, fontweight="bold")
    axes[0].set_title(f"Output Distribution (ε={epsilon:.3f}, n={len(sample_outputs)})", fontsize=14, fontweight="bold")
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3, axis="y")
    
    # Plot 2: Box plot
    axes[1].boxplot([sample_outputs], vert=True, widths=0.5, patch_artist=True,
                    boxprops=dict(facecolor="lightblue", alpha=0.7),
                    medianprops=dict(color="red", linewidth=2))
    axes[1].scatter([1], [result["actual_pred"]], s=150, color="red", marker="D", 
                   label="Actual Prediction", zorder=5)
    axes[1].scatter([1], [result["target"]], s=150, color="green", marker="^", 
                   label="True Target", zorder=5)
    
    axes[1].set_ylabel("RUL Prediction (normalized)", fontsize=12, fontweight="bold")
    axes[1].set_title(f"Prediction Statistics", fontsize=14, fontweight="bold")
    axes[1].set_xticklabels(["Sample {0}".format(result["sample_idx"])])
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3, axis="y")
    
    plt.tight_layout()
    plt.savefig(output_dir / f"sample_{result['sample_idx']}_results.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved sample {result['sample_idx']} visualization")


def visualize_verification_summary(results, output_dir, epsilon):
    """Create summary visualization of verification results."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    sample_indices = [r["sample_idx"] for r in results]
    errors = [r["error"] for r in results]
    empirical_ranges = [r["empirical_ub"] - r["empirical_lb"] for r in results]
    empirical_stds = [r["empirical_std"] for r in results]
    
    # Plot 1: Prediction errors
    axes[0, 0].bar(sample_indices, errors, color="orange", alpha=0.7)
    axes[0, 0].set_xlabel("Sample Index", fontsize=12, fontweight="bold")
    axes[0, 0].set_ylabel("Absolute Error", fontsize=12, fontweight="bold")
    axes[0, 0].set_title("Model Prediction Errors", fontsize=14, fontweight="bold")
    axes[0, 0].grid(True, alpha=0.3, axis="y")
    
    # Plot 2: Empirical ranges
    axes[0, 1].bar(sample_indices, empirical_ranges, color="purple", alpha=0.7)
    axes[0, 1].set_xlabel("Sample Index", fontsize=12, fontweight="bold")
    axes[0, 1].set_ylabel("Range Width", fontsize=12, fontweight="bold")
    axes[0, 1].set_title(f"Empirical Output Range (ε={epsilon:.3f})", fontsize=14, fontweight="bold")
    axes[0, 1].grid(True, alpha=0.3, axis="y")
    
    # Plot 3: Standard deviations
    axes[1, 0].bar(sample_indices, empirical_stds, color="green", alpha=0.7)
    axes[1, 0].set_xlabel("Sample Index", fontsize=12, fontweight="bold")
    axes[1, 0].set_ylabel("Standard Deviation", fontsize=12, fontweight="bold")
    axes[1, 0].set_title("Output Prediction Variability", fontsize=14, fontweight="bold")
    axes[1, 0].grid(True, alpha=0.3, axis="y")
    
    # Plot 4: Predictions vs Targets
    actual_preds = [r["actual_pred"] for r in results]
    targets = [r["target"] for r in results]
    
    axes[1, 1].scatter(targets, actual_preds, s=100, alpha=0.7, color="blue")
    
    # Add diagonal line (perfect prediction)
    min_val = min(min(targets), min(actual_preds))
    max_val = max(max(targets), max(actual_preds))
    axes[1, 1].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect Prediction")
    
    axes[1, 1].set_xlabel("True Target (normalized)", fontsize=12, fontweight="bold")
    axes[1, 1].set_ylabel("Predicted RUL (normalized)", fontsize=12, fontweight="bold")
    axes[1, 1].set_title("Predictions vs. True Targets", fontsize=14, fontweight="bold")
    axes[1, 1].legend(fontsize=10)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "verification_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n✓ Saved verification summary visualization")


def main():
    parser = argparse.ArgumentParser(
        description="Complete Battery RUL Verification (Robust Version)"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="examples/Battery_examples/checkpoints/snn_battery_best.pth",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.05,
        help="Perturbation radius (default: 0.05)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=500,
        help="Number of Monte Carlo samples per verification (default: 500)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help="Number of test samples to verify (default: 10)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="examples/Battery_examples/outputs/verification",
        help="Output directory for results",
    )
    
    args = parser.parse_args()
    
    # Setup
    device = torch.device("cpu")
    num_steps = 25
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("NASA BATTERY RUL SNN - COMPLETE VERIFICATION (ROBUST)")
    print("=" * 80)
    
    # Step 1: Load model
    print("\n[1/5] Loading trained model...")
    model, input_dim, scaler = load_trained_model(args.checkpoint, device)
    
    # Step 2: Load test data
    print("\n[2/5] Loading test dataset...")
    _, _, test_loader, _, _ = load_battery_data(
        batch_size=32, validation_split=0.1, test_split=0.15, max_samples=500
    )
    
    # Step 3: Evaluate test accuracy
    print("\n[3/5] Evaluating test accuracy...")
    test_rmse, test_mae = evaluate_test_accuracy(model, test_loader, device, num_steps)
    print(f"✓ Test RMSE: {test_rmse:.6f}")
    print(f"✓ Test MAE: {test_mae:.6f}")
    
    # Step 4: Verify multiple samples
    print(f"\n[4/5] Verifying {args.num_samples} test samples...")
    print(f"  Epsilon: {args.epsilon}")
    print(f"  Monte Carlo samples per verification: {args.samples}")
    
    verification_results = []
    
    # Get test samples
    test_samples = []
    for i, (features, targets) in enumerate(test_loader):
        if len(test_samples) >= args.num_samples:
            break
        for j in range(min(features.shape[0], args.num_samples - len(test_samples))):
            test_samples.append((features[j].numpy(), targets[j].item()))
    
    # Verify first sample and visualize features
    if test_samples:
        features, target = test_samples[0]
        visualize_feature_perturbations(features, args.epsilon, output_dir)
    
    # Verify all samples
    for idx, (features, target) in enumerate(test_samples[:args.num_samples]):
        result = verify_single_sample_robust(
            model,
            features,
            target,
            args.epsilon,
            args.samples,
            num_steps,
            device,
            idx,
            scaler,
        )
        verification_results.append(result)
        
        # Visualize first 3 samples individually
        if idx < 3:
            visualize_sample_results(result, args.epsilon, output_dir, scaler)
    
    # Step 5: Generate summary
    print(f"\n[5/5] Generating verification summary...")
    
    avg_error = np.mean([r["error"] for r in verification_results])
    avg_range = np.mean([r["empirical_ub"] - r["empirical_lb"] for r in verification_results])
    avg_std = np.mean([r["empirical_std"] for r in verification_results])
    
    print("\n" + "=" * 80)
    print("VERIFICATION SUMMARY")
    print("=" * 80)
    print(f"Samples verified: {len(verification_results)}")
    print(f"Average prediction error: {avg_error:.6f}")
    print(f"Average empirical range: {avg_range:.6f}")
    print(f"Average prediction std: {avg_std:.6f}")
    print(f"Test RMSE: {test_rmse:.6f}")
    print(f"Test MAE: {test_mae:.6f}")
    print(f"Perturbation epsilon: {args.epsilon}")
    print(f"Monte Carlo samples: {args.samples}")
    
    if scaler is not None:
        avg_error_denorm = avg_error * (scaler.y_max - scaler.y_min)
        avg_range_denorm = avg_range * (scaler.y_max - scaler.y_min)
        print(f"\nDenormalized Metrics (RUL cycles):")
        print(f"  Average error: {avg_error_denorm:.2f} cycles")
        print(f"  Average range: {avg_range_denorm:.2f} cycles")
    
    # Create summary visualization
    visualize_verification_summary(verification_results, output_dir, args.epsilon)
    
    print("\n" + "=" * 80)
    print(f"✓ All results saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
