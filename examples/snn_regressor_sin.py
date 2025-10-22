"""
SNN Regressor for f(x1, x2) = sin(x1) + 0.8*sin(x2 + π/4)

This example trains a spiking neural network to approximate a 2D sinusoidal function
using first-to-fire encoding and MSE loss.

Network Architecture:
- Input: 2 neurons (x1, x2 encoded as spike times)
- Hidden: 8 LIF neurons
- Output: 1 neuron (decoded from spike time)
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import snntorch as snn
import torch
import torch.nn as nn
from snntorch import spikegen
from torch.utils.data import DataLoader, TensorDataset


class SNNRegressor(nn.Module):
    """
    SNN Regressor with first-to-fire encoding.

    Architecture:
        - 2 input neurons
        - 32 hidden LIF neurons (layer 1)
        - 32 hidden LIF neurons (layer 2)
        - 1 output neuron (linear readout)
    """

    def __init__(self, beta=0.9, num_steps=25):
        """
        Initialize SNN regressor.

        Args:
            beta: Decay rate for LIF neurons
            num_steps: Number of simulation time steps
        """
        super().__init__()

        self.num_steps = num_steps
        self.beta = beta

        # Network layers - 2 hidden layers with 32 neurons each (increased capacity)
        self.fc1 = nn.Linear(2, 32)  # Input to hidden layer 1
        self.lif1 = snn.Leaky(beta=beta)  # Hidden layer 1 neurons

        self.fc2 = nn.Linear(32, 32)  # Hidden layer 1 to hidden layer 2
        self.lif2 = snn.Leaky(beta=beta)  # Hidden layer 2 neurons

        self.fc3 = nn.Linear(32, 1)  # Hidden layer 2 to output (linear readout)

    def forward(self, x):
        """
        Forward pass through the SNN.

        Args:
            x: Input tensor of shape (batch, 2, num_steps)

        Returns:
            out_rec: Output values of shape (num_steps, batch, 1)
        """
        batch_size = x.shape[0]

        # Initialize membrane potentials for LIF layers only
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        # Record outputs
        out_rec = []

        # Simulate over time steps
        for step in range(self.num_steps):
            # Input at current time step
            x_t = x[:, :, step]

            # Hidden layer 1 (with LIF)
            cur1 = self.fc1(x_t)
            spk1, mem1 = self.lif1(cur1, mem1)

            # Hidden layer 2 (with LIF)
            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)

            # Output layer (linear only, no LIF)
            out = self.fc3(spk2)

            out_rec.append(out)

        # Stack over time dimension
        out_rec = torch.stack(out_rec, dim=0)  # (num_steps, batch, 1)

        return out_rec


def target_function(x1, x2):
    """
    Target function: f(x1, x2) = sin(x1) + 0.8*sin(x2 + π/4)

    Args:
        x1: First input variable
        x2: Second input variable

    Returns:
        Function value
    """
    return np.sin(x1) + 0.8 * np.sin(x2 + np.pi / 4)


def generate_dataset(n_samples=1000, x_range=(-np.pi, np.pi), seed=42):
    """
    Generate training dataset.

    Args:
        n_samples: Number of samples
        x_range: Range for input variables
        seed: Random seed

    Returns:
        X: Input features (n_samples, 2)
        y: Target values (n_samples, 1)
    """
    np.random.seed(seed)

    x1 = np.random.uniform(x_range[0], x_range[1], n_samples)
    x2 = np.random.uniform(x_range[0], x_range[1], n_samples)

    X = np.column_stack([x1, x2])
    y = target_function(x1, x2).reshape(-1, 1)

    return X, y


def encode_first_to_fire(x, num_steps=25):
    """
    Encode inputs using first-to-fire (time-to-first-spike) encoding.

    Higher input values fire earlier. Delegates to snntorch.spikegen.latency.
    This version uses binary spikes, not Gaussian pulses.

    Args:
        x: Input values (batch, features)
        num_steps: Number of time steps
        tau: Unused, kept for API compatibility.
        threshold: Unused, kept for API compatibility.

    Returns:
        Spike trains (batch, features, num_steps)
    """
    # Normalize inputs to [0, 1] using fixed global range
    # This matches the training data range and ensures consistent encoding
    ENCODING_MIN = -np.pi
    ENCODING_MAX = np.pi
    x_norm = (x - ENCODING_MIN) / (ENCODING_MAX - ENCODING_MIN)

    # snntorch.spikegen.latency emits spikes with layout (time, batch, features).
    # Use linear=True to match the previous implementation's spike time calculation.
    spikes = spikegen.latency(
        x_norm,
        num_steps=num_steps,
        linear=True,
        normalize=True,
    )

    return spikes.permute(1, 2, 0).contiguous()


def decode_output(out_rec):
    """
    Decode output by averaging over time steps (differentiable).

    Args:
        out_rec: Output values over time (num_steps, batch, 1)

    Returns:
        Decoded values (batch, 1)
    """
    # Average output over all time steps for stable regression
    # This is fully differentiable
    avg_out = torch.mean(out_rec, dim=0)  # (batch, 1)
    return avg_out


def train_epoch(model, dataloader, optimizer, criterion, device):
    """
    Train for one epoch.

    Args:
        model: SNN model
        dataloader: Training data loader
        optimizer: Optimizer
        criterion: Loss function
        device: Device to train on

    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        # Encode input and move to device
        X_batch = encode_first_to_fire(X_batch, num_steps=model.num_steps).to(device)

        # Forward pass
        out_rec = model(X_batch)

        # Decode output by averaging over time
        y_pred = decode_output(out_rec)

        # Compute loss (MSE on raw targets)
        loss = criterion(y_pred, y_batch)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


def evaluate(model, dataloader, criterion, device):
    """
    Evaluate model on validation set.

    Args:
        model: SNN model
        dataloader: Validation data loader
        criterion: Loss function
        device: Device to evaluate on

    Returns:
        Average loss
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            # Encode input and move to device
            X_batch = encode_first_to_fire(X_batch, num_steps=model.num_steps).to(
                device
            )

            # Forward pass
            out_rec = model(X_batch)

            # Decode output by averaging over time
            y_pred = decode_output(out_rec)

            # Compute loss
            loss = criterion(y_pred, y_batch)

            total_loss += loss.item()
            num_batches += 1

    return total_loss / num_batches


def plot_predictions(model, X_test, y_test, device, save_path):
    """
    Plot model predictions vs ground truth.

    Args:
        model: Trained model
        X_test: Test inputs
        y_test: Test targets
        device: Device
        save_path: Path to save plot
    """
    model.eval()

    with torch.no_grad():
        X_test_t = torch.FloatTensor(X_test)
        # Encode input and move to device
        X_test_t = encode_first_to_fire(X_test_t, num_steps=model.num_steps).to(device)

        out_rec = model(X_test_t)
        y_pred = decode_output(out_rec).cpu().numpy()

    # Create scatter plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Predicted vs Actual
    axes[0].scatter(y_test, y_pred, alpha=0.5)
    axes[0].plot(
        [y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2
    )
    axes[0].set_xlabel("Ground Truth")
    axes[0].set_ylabel("Predicted")
    axes[0].set_title("Predicted vs Ground Truth")
    axes[0].grid(True)

    # Residuals
    residuals = y_test - y_pred
    axes[1].scatter(y_test, residuals, alpha=0.5)
    axes[1].axhline(0, color="r", linestyle="--", lw=2)
    axes[1].set_xlabel("Ground Truth")
    axes[1].set_ylabel("Residual")
    axes[1].set_title("Residual Plot")
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    print(f"Prediction plot saved to {save_path}")


def main():
    """Main training loop."""
    # Configuration
    config = {
        "num_epochs": 200,
        "batch_size": 64,
        "learning_rate": 1e-3,
        "beta": 0.95,  # LIF decay rate (higher = longer memory)
        "num_steps": 25,  # Simulation time steps
        "n_train": 8000,
        "n_val": 2000,
        "n_test": 2000,
        "save_interval": 20,  # Save model every N epochs
        "checkpoint_dir": "checkpoints",
    }

    # Create checkpoint directory
    os.makedirs(config["checkpoint_dir"], exist_ok=True)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Generate datasets
    print("Generating datasets...")
    X_train, y_train = generate_dataset(config["n_train"], seed=42)
    X_val, y_val = generate_dataset(config["n_val"], seed=43)
    X_test, y_test = generate_dataset(config["n_test"], seed=44)

    # Create data loaders
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train), torch.FloatTensor(y_train)
    )
    val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val))

    train_loader = DataLoader(
        train_dataset, batch_size=config["batch_size"], shuffle=True
    )
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False)

    # Initialize model
    print("Initializing model...")
    model = SNNRegressor(beta=config["beta"], num_steps=config["num_steps"])
    model = model.to(device)

    # Initialize weights using Xavier initialization
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=1e-4,
        betas=(0.9, 0.999),
    )

    # Learning rate scheduler with warmup and cosine annealing
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["num_epochs"], eta_min=1e-5
    )

    # Training loop
    print(f"\nTraining for {config['num_epochs']} epochs...")
    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    patience = 100
    patience_counter = 0

    for epoch in range(1, config["num_epochs"] + 1):
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        train_losses.append(train_loss)

        # Validate
        val_loss = evaluate(model, val_loader, criterion, device)
        val_losses.append(val_loss)

        # Learning rate scheduling
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:3d}/{config['num_epochs']} | "
            f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | "
            f"LR: {current_lr:.2e}"
        )

        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(
                    f"\nEarly stopping at epoch {epoch} (best val loss: {best_val_loss:.6f})"
                )
                break

        # Save checkpoint every N epochs
        if epoch % config["save_interval"] == 0:
            checkpoint_path = (
                f"{config['checkpoint_dir']}/snn_regressor_epoch_{epoch}.pth"
            )
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "config": config,
                },
                checkpoint_path,
            )
            print(f"  → Checkpoint saved: {checkpoint_path}")

    # Save final model
    final_path = f"{config['checkpoint_dir']}/snn_regressor_final.pth"
    torch.save(
        {
            "epoch": config["num_epochs"],
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_losses[-1],
            "val_loss": val_losses[-1],
            "config": config,
        },
        final_path,
    )
    print(f"\nFinal model saved: {final_path}")

    # Plot training curves
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    loss_plot_path = f"{config['checkpoint_dir']}/training_loss.png"
    plt.savefig(loss_plot_path, dpi=150)
    plt.close()
    print(f"Loss plot saved: {loss_plot_path}")

    # Generate predictions on test set
    print("\nGenerating test predictions...")
    pred_plot_path = f"{config['checkpoint_dir']}/predictions.png"
    plot_predictions(model, X_test, y_test, device, pred_plot_path)

    # Compute final test MSE
    test_dataset = TensorDataset(torch.FloatTensor(X_test), torch.FloatTensor(y_test))
    test_loader = DataLoader(
        test_dataset, batch_size=config["batch_size"], shuffle=False
    )
    test_loss = evaluate(model, test_loader, criterion, device)
    print(f"\nFinal Test MSE: {test_loss:.6f}")

    print("\n✓ Training complete!")


if __name__ == "__main__":
    main()
