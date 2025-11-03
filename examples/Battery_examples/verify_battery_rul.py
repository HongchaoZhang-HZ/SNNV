"""
Complete Verification Script for NASA Battery RUL SNN

This script provides a comprehensive verification workflow for the battery RUL
prediction network, including:
1. Model checkpoint verification
2. Test accuracy evaluation
3. Star set reachability analysis
4. Formal verification with visualization
5. Robustness analysis across multiple samples

Usage:
    python verify_battery_rul.py --checkpoint checkpoints/snn_battery_best.pth
    python verify_battery_rul.py --epsilon 0.1 --samples 200 --num-test-samples 10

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

from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.sets import Star
from src.snn_decomp.sets.ftf_star_rep import FTFStarRep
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


def verify_single_sample(
    model,
    features,
    target,
    epsilon,
    num_samples,
    num_steps,
    device,
    sample_idx,
    output_dir,
    scaler=None,
    verbose=False,
):
    """Verify a single test sample with star set reachability."""
    print(f"\n{'='*80}")
    print(f"VERIFYING SAMPLE {sample_idx}")
    print(f"{'='*80}")
    
    # Create input star set
    lb = np.clip(features - epsilon, 0.0, 1.0)
    ub = np.clip(features + epsilon, 0.0, 1.0)
    input_star = Star.from_bounds(lb, ub)
    
    print(f"Input star: {len(features)} features, epsilon={epsilon:.4f}")
    print(f"  Bounds: [{lb.min():.4f}, {ub.max():.4f}]")
    
    # Create SNNContainer and compute reachability
    container = SNNContainer(
        model, encoding_scheme="first-to-fire", time_steps=num_steps
    )
    
    ftf_rep = FTFStarRep(container, input_star, verbose=verbose, device=device)
    output_star = ftf_rep.compute_reachability()
    
    formal_lb = output_star.state_lb[0]
    formal_ub = output_star.state_ub[0]
    
    print(f"Formal bounds: [{formal_lb:.6f}, {formal_ub:.6f}]")
    
    # Validate with sampling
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
    
    # Check containment
    samples_contained = (sample_outputs >= formal_lb - 1e-6) & (
        sample_outputs <= formal_ub + 1e-6
    )
    coverage = 100.0 * np.mean(samples_contained)
    
    # Over-approximation ratio
    formal_range = formal_ub - formal_lb
    empirical_range = empirical_ub - empirical_lb
    over_approx = formal_range / (empirical_range + 1e-10)
    
    # Compute actual prediction
    with torch.no_grad():
        features_tensor = torch.FloatTensor(features).unsqueeze(0).to(device)
        encoded = encode_first_to_fire(features_tensor, num_steps=num_steps)
        out_rec = model(encoded)
        actual_pred = decode_first_to_fire_regression(
            out_rec, num_steps, training=False
        ).item()
    
    print(f"\nValidation Results:")
    print(f"  Coverage: {coverage:.1f}% ({int(samples_contained.sum())}/{num_samples})")
    print(f"  Status: {'✓ PASS' if coverage == 100.0 else '✗ FAIL'}")
    print(f"  Empirical bounds: [{empirical_lb:.6f}, {empirical_ub:.6f}]")
    print(f"  Over-approximation: {over_approx:.2f}x")
    print(f"  Actual prediction: {actual_pred:.6f}")
    print(f"  True target: {target:.6f}")
    print(f"  Error: {abs(actual_pred - target):.6f}")
    
    if scaler is not None:
        formal_lb_denorm = formal_lb * (scaler.y_max - scaler.y_min) + scaler.y_min
        formal_ub_denorm = formal_ub * (scaler.y_max - scaler.y_min) + scaler.y_min
        actual_denorm = actual_pred * (scaler.y_max - scaler.y_min) + scaler.y_min
        target_denorm = target * (scaler.y_max - scaler.y_min) + scaler.y_min
        
        print(f"\nDenormalized (RUL cycles):")
        print(f"  Formal bounds: [{formal_lb_denorm:.2f}, {formal_ub_denorm:.2f}]")
        print(f"  Prediction: {actual_denorm:.2f}")
        print(f"  True RUL: {target_denorm:.2f}")
    
    return {
        "sample_idx": sample_idx,
        "coverage": coverage,
        "over_approx": over_approx,
        "formal_lb": formal_lb,
        "formal_ub": formal_ub,
        "empirical_lb": empirical_lb,
        "empirical_ub": empirical_ub,
        "actual_pred": actual_pred,
        "target": target,
        "error": abs(actual_pred - target),
    }


def visualize_verification_summary(results, output_dir, epsilon):
    """Create summary visualization of verification results."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    sample_indices = [r["sample_idx"] for r in results]
    coverages = [r["coverage"] for r in results]
    over_approxs = [r["over_approx"] for r in results]
    errors = [r["error"] for r in results]
    
    # Plot 1: Coverage per sample
    axes[0, 0].bar(sample_indices, coverages, color="green", alpha=0.7)
    axes[0, 0].axhline(100, color="red", linestyle="--", label="Target (100%)")
    axes[0, 0].set_xlabel("Sample Index")
    axes[0, 0].set_ylabel("Coverage (%)")
    axes[0, 0].set_title("Verification Coverage per Sample")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3, axis="y")
    
    # Plot 2: Over-approximation ratio
    axes[0, 1].bar(sample_indices, over_approxs, color="blue", alpha=0.7)
    axes[0, 1].set_xlabel("Sample Index")
    axes[0, 1].set_ylabel("Over-approximation Ratio")
    axes[0, 1].set_title("Formal vs Empirical Range Ratio")
    axes[0, 1].grid(True, alpha=0.3, axis="y")
    
    # Plot 3: Prediction errors
    axes[1, 0].bar(sample_indices, errors, color="orange", alpha=0.7)
    axes[1, 0].set_xlabel("Sample Index")
    axes[1, 0].set_ylabel("Absolute Error")
    axes[1, 0].set_title("Model Prediction Errors")
    axes[1, 0].grid(True, alpha=0.3, axis="y")
    
    # Plot 4: Formal bounds ranges
    formal_ranges = [r["formal_ub"] - r["formal_lb"] for r in results]
    axes[1, 1].bar(sample_indices, formal_ranges, color="purple", alpha=0.7)
    axes[1, 1].set_xlabel("Sample Index")
    axes[1, 1].set_ylabel("Formal Range Width")
    axes[1, 1].set_title(f"Reachable Set Size (ε={epsilon:.4f})")
    axes[1, 1].grid(True, alpha=0.3, axis="y")
    
    plt.tight_layout()
    plt.savefig(output_dir / "verification_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n✓ Saved verification summary to: {output_dir / 'verification_summary.png'}")


def main():
    parser = argparse.ArgumentParser(
        description="Complete Verification for Battery RUL SNN"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/snn_battery_best.pth",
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
        default=100,
        help="Number of Monte Carlo samples per verification (default: 100)",
    )
    parser.add_argument(
        "--num-test-samples",
        type=int,
        default=5,
        help="Number of test samples to verify (default: 5)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/verification",
        help="Output directory for results",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    
    args = parser.parse_args()
    
    # Setup
    device = torch.device("cpu")
    num_steps = 25
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("NASA BATTERY RUL SNN - COMPLETE VERIFICATION")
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
    print(f"\n[4/5] Verifying {args.num_test_samples} test samples...")
    print(f"  Epsilon: {args.epsilon}")
    print(f"  Monte Carlo samples: {args.samples}")
    
    verification_results = []
    
    # Get test samples
    test_samples = []
    for i, (features, targets) in enumerate(test_loader):
        if i >= args.num_test_samples:
            break
        for j in range(min(features.shape[0], args.num_test_samples - len(test_samples))):
            test_samples.append((features[j].numpy(), targets[j].item()))
    
    for idx, (features, target) in enumerate(test_samples[:args.num_test_samples]):
        result = verify_single_sample(
            model,
            features,
            target,
            args.epsilon,
            args.samples,
            num_steps,
            device,
            idx,
            output_dir,
            scaler,
            args.verbose,
        )
        verification_results.append(result)
    
    # Step 5: Generate summary
    print(f"\n[5/5] Generating verification summary...")
    
    avg_coverage = np.mean([r["coverage"] for r in verification_results])
    avg_over_approx = np.mean([r["over_approx"] for r in verification_results])
    avg_error = np.mean([r["error"] for r in verification_results])
    pass_rate = 100.0 * sum(1 for r in verification_results if r["coverage"] == 100.0) / len(verification_results)
    
    print("\n" + "=" * 80)
    print("VERIFICATION SUMMARY")
    print("=" * 80)
    print(f"Samples verified: {len(verification_results)}")
    print(f"Pass rate (100% coverage): {pass_rate:.1f}%")
    print(f"Average coverage: {avg_coverage:.1f}%")
    print(f"Average over-approximation: {avg_over_approx:.2f}x")
    print(f"Average prediction error: {avg_error:.6f}")
    print(f"Test RMSE: {test_rmse:.6f}")
    print(f"Test MAE: {test_mae:.6f}")
    
    if pass_rate == 100.0:
        print("\n✓ ALL SAMPLES VERIFIED SUCCESSFULLY!")
    elif pass_rate >= 80.0:
        print(f"\n⚠ {pass_rate:.1f}% of samples verified (>80% threshold)")
    else:
        print(f"\n✗ Only {pass_rate:.1f}% of samples verified (<80% threshold)")
    
    # Create summary visualization
    visualize_verification_summary(verification_results, output_dir, args.epsilon)
    
    print("\n" + "=" * 80)
    print(f"All results saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
