"""
3D Visualization of SNN Regressor Output

This script loads a trained SNN regressor and creates a 3D surface plot
showing the learned function f(x1, x2) = sin(x1) + 0.8*sin(x2 + π/4)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import matplotlib.pyplot as plt
import numpy as np
import torch
from mpl_toolkits.mplot3d import Axes3D

# Import from the training script
from snn_regressor_sin import SNNRegressor, encode_first_to_fire, decode_output, target_function


def load_model(checkpoint_path, device):
    """
    Load trained model from checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on

    Returns:
        Loaded model in eval mode
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model = SNNRegressor(
        beta=checkpoint["config"]["beta"], num_steps=checkpoint["config"]["num_steps"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print(f"Loaded model from {checkpoint_path}")
    print(f"  Epoch: {checkpoint['epoch']}")
    print(f"  Train Loss: {checkpoint['train_loss']:.6f}")
    print(f"  Val Loss: {checkpoint['val_loss']:.6f}")

    return model, checkpoint["config"]


def generate_3d_grid(x_range=(-np.pi, np.pi), resolution=50):
    """
    Generate a grid of points for 3D surface plot.

    Args:
        x_range: Range for both x1 and x2
        resolution: Number of points in each dimension

    Returns:
        X1, X2: Meshgrid arrays
        X_flat: Flattened points for model input
    """
    x1 = np.linspace(x_range[0], x_range[1], resolution)
    x2 = np.linspace(x_range[0], x_range[1], resolution)
    X1, X2 = np.meshgrid(x1, x2)

    # Flatten for model input
    X_flat = np.column_stack([X1.ravel(), X2.ravel()])

    return X1, X2, X_flat


def predict_on_grid(model, X_flat, device, num_steps):
    """
    Generate predictions on a grid of points.

    Args:
        model: Trained SNN model
        X_flat: Flattened grid points (n, 2)
        device: Device for computation
        num_steps: Number of time steps

    Returns:
        Predictions reshaped as 2D grid
    """
    model.eval()

    with torch.no_grad():
        X_tensor = torch.FloatTensor(X_flat).to(device)
        X_spikes = encode_first_to_fire(X_tensor, num_steps=num_steps)
        X_spikes = X_spikes.to(device)

        out_rec = model(X_spikes)
        y_pred = decode_output(out_rec).cpu().numpy()

    return y_pred.ravel()


def plot_3d_comparison(X1, X2, y_true, y_pred, save_path):
    """
    Create 3D surface plot comparing true function and model predictions.

    Args:
        X1, X2: Meshgrid arrays
        y_true: True function values
        y_pred: Model predictions
        save_path: Path to save plot
    """
    fig = plt.figure(figsize=(18, 6))

    # Plot 1: Ground Truth
    ax1 = fig.add_subplot(131, projection="3d")
    surf1 = ax1.plot_surface(
        X1, X2, y_true, cmap="viridis", alpha=0.8, edgecolor="none"
    )
    ax1.set_xlabel("x1")
    ax1.set_ylabel("x2")
    ax1.set_zlabel("f(x1, x2)")
    ax1.set_title("Ground Truth:\nf(x1, x2) = sin(x1) + 0.8·sin(x2 + π/4)")
    fig.colorbar(surf1, ax=ax1, shrink=0.5)

    # Plot 2: SNN Predictions
    ax2 = fig.add_subplot(132, projection="3d")
    surf2 = ax2.plot_surface(
        X1, X2, y_pred, cmap="plasma", alpha=0.8, edgecolor="none"
    )
    ax2.set_xlabel("x1")
    ax2.set_ylabel("x2")
    ax2.set_zlabel("Predicted")
    ax2.set_title("SNN Model Predictions")
    fig.colorbar(surf2, ax=ax2, shrink=0.5)

    # Plot 3: Absolute Error
    error = np.abs(y_true - y_pred)
    ax3 = fig.add_subplot(133, projection="3d")
    surf3 = ax3.plot_surface(X1, X2, error, cmap="Reds", alpha=0.8, edgecolor="none")
    ax3.set_xlabel("x1")
    ax3.set_ylabel("x2")
    ax3.set_zlabel("Absolute Error")
    ax3.set_title("Absolute Error:\n|Ground Truth - Predicted|")
    fig.colorbar(surf3, ax=ax3, shrink=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"3D plot saved to {save_path}")
    plt.close()


def plot_contour_comparison(X1, X2, y_true, y_pred, save_path):
    """
    Create contour plots comparing true function and model predictions.

    Args:
        X1, X2: Meshgrid arrays
        y_true: True function values
        y_pred: Model predictions
        save_path: Path to save plot
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Plot 1: Ground Truth Contour
    contour1 = axes[0].contourf(X1, X2, y_true, levels=20, cmap="viridis")
    axes[0].set_xlabel("x1")
    axes[0].set_ylabel("x2")
    axes[0].set_title("Ground Truth Contour")
    axes[0].set_aspect("equal")
    fig.colorbar(contour1, ax=axes[0])

    # Plot 2: SNN Predictions Contour
    contour2 = axes[1].contourf(X1, X2, y_pred, levels=20, cmap="plasma")
    axes[1].set_xlabel("x1")
    axes[1].set_ylabel("x2")
    axes[1].set_title("SNN Predictions Contour")
    axes[1].set_aspect("equal")
    fig.colorbar(contour2, ax=axes[1])

    # Plot 3: Absolute Error Contour
    error = np.abs(y_true - y_pred)
    contour3 = axes[2].contourf(X1, X2, error, levels=20, cmap="Reds")
    axes[2].set_xlabel("x1")
    axes[2].set_ylabel("x2")
    axes[2].set_title("Absolute Error Contour")
    axes[2].set_aspect("equal")
    fig.colorbar(contour3, ax=axes[2])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Contour plot saved to {save_path}")
    plt.close()


def plot_cross_sections(X1, X2, y_true, y_pred, save_path):
    """
    Create cross-section plots at fixed x1 and x2 values.

    Args:
        X1, X2: Meshgrid arrays
        y_true: True function values
        y_pred: Model predictions
        save_path: Path to save plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    resolution = X1.shape[0]
    mid = resolution // 2

    # Cross-section at x2 = 0
    x1_vals = X1[mid, :]
    axes[0, 0].plot(x1_vals, y_true[mid, :], "b-", linewidth=2, label="Ground Truth")
    axes[0, 0].plot(x1_vals, y_pred[mid, :], "r--", linewidth=2, label="SNN Prediction")
    axes[0, 0].set_xlabel("x1")
    axes[0, 0].set_ylabel("f(x1, 0)")
    axes[0, 0].set_title("Cross-section at x2 ≈ 0")
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # Cross-section at x1 = 0
    x2_vals = X2[:, mid]
    axes[0, 1].plot(x2_vals, y_true[:, mid], "b-", linewidth=2, label="Ground Truth")
    axes[0, 1].plot(x2_vals, y_pred[:, mid], "r--", linewidth=2, label="SNN Prediction")
    axes[0, 1].set_xlabel("x2")
    axes[0, 1].set_ylabel("f(0, x2)")
    axes[0, 1].set_title("Cross-section at x1 ≈ 0")
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # Cross-section at x2 = π/2
    idx_pos = int(3 * resolution / 4)
    x1_vals_pos = X1[idx_pos, :]
    axes[1, 0].plot(
        x1_vals_pos, y_true[idx_pos, :], "b-", linewidth=2, label="Ground Truth"
    )
    axes[1, 0].plot(
        x1_vals_pos, y_pred[idx_pos, :], "r--", linewidth=2, label="SNN Prediction"
    )
    axes[1, 0].set_xlabel("x1")
    axes[1, 0].set_ylabel(f"f(x1, {X2[idx_pos, 0]:.2f})")
    axes[1, 0].set_title(f"Cross-section at x2 ≈ π/2")
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    # Cross-section at x1 = -π/2
    idx_neg = int(resolution / 4)
    x2_vals_neg = X2[:, idx_neg]
    axes[1, 1].plot(
        x2_vals_neg, y_true[:, idx_neg], "b-", linewidth=2, label="Ground Truth"
    )
    axes[1, 1].plot(
        x2_vals_neg, y_pred[:, idx_neg], "r--", linewidth=2, label="SNN Prediction"
    )
    axes[1, 1].set_xlabel("x2")
    axes[1, 1].set_ylabel(f"f({X1[0, idx_neg]:.2f}, x2)")
    axes[1, 1].set_title(f"Cross-section at x1 ≈ -π/2")
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Cross-section plot saved to {save_path}")
    plt.close()


def print_statistics(y_true, y_pred):
    """
    Print error statistics.

    Args:
        y_true: True function values
        y_pred: Model predictions
    """
    error = y_true - y_pred
    abs_error = np.abs(error)

    print("\n" + "=" * 60)
    print("ERROR STATISTICS")
    print("=" * 60)
    print(f"Mean Absolute Error (MAE):  {np.mean(abs_error):.6f}")
    print(f"Root Mean Squared Error:    {np.sqrt(np.mean(error**2)):.6f}")
    print(f"Max Absolute Error:         {np.max(abs_error):.6f}")
    print(f"Min Absolute Error:         {np.min(abs_error):.6f}")
    print(f"Std of Error:               {np.std(error):.6f}")
    print(f"Mean Relative Error:        {np.mean(abs_error / (np.abs(y_true) + 1e-8)):.6f}")
    print("=" * 60 + "\n")


def main():
    """Main visualization function."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate 3D visualization of trained SNN regressor"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/snn_regressor_final.pth",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=50,
        help="Grid resolution (higher = smoother plot but slower)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="checkpoints", help="Output directory for plots"
    )

    args = parser.parse_args()

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    # Load model
    model, config = load_model(args.checkpoint, device)

    # Generate grid
    print(f"Generating {args.resolution}x{args.resolution} grid...")
    X1, X2, X_flat = generate_3d_grid(resolution=args.resolution)

    # Compute ground truth
    print("Computing ground truth...")
    y_true = target_function(X1, X2)

    # Generate predictions
    print("Generating SNN predictions...")
    y_pred = predict_on_grid(model, X_flat, device, config["num_steps"])
    y_pred = y_pred.reshape(X1.shape)

    # Print statistics
    print_statistics(y_true, y_pred)

    # Create visualizations
    print("Creating visualizations...")

    # 3D surface plot
    plot_3d_comparison(
        X1,
        X2,
        y_true,
        y_pred,
        f"{args.output_dir}/snn_3d_surface.png",
    )

    # Contour plot
    plot_contour_comparison(
        X1,
        X2,
        y_true,
        y_pred,
        f"{args.output_dir}/snn_contour.png",
    )

    # Cross-section plots
    plot_cross_sections(
        X1,
        X2,
        y_true,
        y_pred,
        f"{args.output_dir}/snn_cross_sections.png",
    )

    print("\n✓ All visualizations complete!")
    print(f"\nGenerated files in {args.output_dir}/:")
    print("  - snn_3d_surface.png      (3D surface plots)")
    print("  - snn_contour.png         (Contour plots)")
    print("  - snn_cross_sections.png  (Cross-section plots)")


if __name__ == "__main__":
    main()
