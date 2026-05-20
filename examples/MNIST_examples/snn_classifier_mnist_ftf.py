"""
MNIST First-to-Fire Classifier

This example demonstrates a spiking neural network classifier for MNIST using
first-to-fire (latency) encoding for both input and output layers.

Network Architecture:
- Input: 1×28×28 pixels → First-to-fire encoding (25 timesteps)
- Conv1: 1→12 channels, 5×5 kernel, LIF neurons, 2×2 MaxPool
- Conv2: 12→64 channels, 5×5 kernel, LIF neurons, 2×2 MaxPool
- FC: 1024→10 classes (linear readout, no LIF)
- Output: 10 neurons → First-to-fire decoding → predicted class

Encoding Strategy:
- Input: Higher pixel intensity → earlier spike time (snntorch.spikegen.latency)
- Output: Earliest spiking neuron determines predicted class (argmin spike time)

Reference: snnTorch Tutorial 1 (https://snntorch.readthedocs.io/en/latest/tutorials/tutorial_1.html)
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import snntorch as snn
import torch
import torch.nn as nn
import torch.nn.functional as F
from snntorch import spikegen, surrogate
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


class SNNClassifier(nn.Module):
    """
    Convolutional SNN Classifier with first-to-fire encoding.

    Architecture:
        - Conv1: 1→12 channels, 5×5 kernel, LIF, MaxPool2d
        - Conv2: 12→64 channels, 5×5 kernel, LIF, MaxPool2d
        - FC: 1024→10 output neurons (no LIF for spike time readout)
    """

    def __init__(self, beta=0.95, num_steps=25):
        """
        Initialize SNN classifier.

        Args:
            beta: Decay rate for LIF neurons (0 < beta < 1)
            num_steps: Number of simulation time steps
        """
        super().__init__()

        self.num_steps = num_steps
        self.beta = beta

        # Convolutional layers
        # Input: (batch, 1, 28, 28)
        self.conv1 = nn.Conv2d(1, 12, kernel_size=5)  # Output: (batch, 12, 24, 24)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid())
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(12, 64, kernel_size=5)  # Output: (batch, 64, 8, 8)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid())
        self.pool2 = nn.MaxPool2d(2)

        # Fully connected output layer
        # 64 channels × 4×4 spatial = 1024 features
        self.fc = nn.Linear(64 * 4 * 4, 10)  # 10 classes (digits 0-9)

    def forward(self, x):
        """
        Forward pass through the SNN.

        Args:
            x: Input tensor of shape (batch, 1, 28, 28, num_steps)

        Returns:
            out_rec: Output values of shape (num_steps, batch, 10)
        """
        batch_size = x.shape[0]

        # Initialize membrane potentials for LIF layers
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        # Record outputs over time
        out_rec = []

        # Simulate over time steps
        for step in range(self.num_steps):
            # Input at current time step: (batch, 1, 28, 28)
            x_t = x[:, :, :, :, step]

            # Conv1 + LIF1 + Pool1
            cur1 = self.conv1(x_t)
            spk1, mem1 = self.lif1(cur1, mem1)
            spk1 = self.pool1(spk1)

            # Conv2 + LIF2 + Pool2
            cur2 = self.conv2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            spk2 = self.pool2(spk2)

            # Flatten and fully connected output (no LIF)
            spk2_flat = spk2.view(batch_size, -1)
            out = self.fc(spk2_flat)

            out_rec.append(out)

        # Stack over time dimension: (num_steps, batch, 10)
        out_rec = torch.stack(out_rec, dim=0)

        return out_rec


def encode_first_to_fire(images, num_steps=25):
    """
    Encode MNIST images using first-to-fire (latency) encoding.

    Higher pixel intensity → earlier spike time.

    Args:
        images: MNIST images (batch, 1, 28, 28) with values in [0, 1]
        num_steps: Number of time steps

    Returns:
        Spike trains (batch, 1, 28, 28, num_steps)
    """
    # snntorch.spikegen.latency returns (time, batch, channels, height, width)
    # It converts higher values to earlier spike times
    spikes = spikegen.latency(
        images,
        num_steps=num_steps,
        linear=True,  # Linear time encoding
        normalize=True,  # Normalize to use full time range
    )

    # Permute to (batch, channels, height, width, time)
    spikes = spikes.permute(1, 2, 3, 4, 0).contiguous()

    return spikes


def decode_first_to_fire(out_rec, threshold=0.1, temperature=5.0, training=False):
    """
    Decode output by finding first spike time for each class neuron.

    The class with the earliest spike time wins (argmin).

    Args:
        out_rec: Output values over time (num_steps, batch, 10)
        threshold: Threshold for detecting a spike
        temperature: Temperature for softmax (used during training)
        training: If True, return differentiable logits; else return class indices

    Returns:
        If training: differentiable first-to-fire logits (batch, 10) for CE loss
        If not training: predictions (batch,) as class indices
    """
    num_steps, batch_size, num_classes = out_rec.shape

    if training:
        # Differentiable first-to-fire surrogate:
        # 1) Convert output traces to soft spike probabilities at each t
        # 2) Compute probability of FIRST spike at each t
        # 3) Use expected first-spike time as score (earlier is better)
        p_spike = torch.sigmoid((out_rec - threshold) * temperature)  # (T, B, C)

        p_not_before = torch.ones(
            (batch_size, num_classes),
            dtype=out_rec.dtype,
            device=out_rec.device,
        )
        expected_time = torch.zeros(
            (batch_size, num_classes),
            dtype=out_rec.dtype,
            device=out_rec.device,
        )

        for t in range(num_steps):
            p_first_at_t = p_not_before * p_spike[t]
            expected_time = expected_time + float(t) * p_first_at_t
            p_not_before = p_not_before * (1.0 - p_spike[t])

        # If no spike occurs, assign late time penalty num_steps
        expected_time = expected_time + float(num_steps) * p_not_before

        # Earlier spike => higher logit for CE
        logits = -expected_time
        return logits
    else:
        # During inference: use first-to-fire decoding (winner-take-all)
        # Find first spike time for each output neuron
        spike_times = torch.full(
            (batch_size, num_classes),
            num_steps,
            dtype=torch.float32,
            device=out_rec.device,
        )

        # Iterate over time to find first spike
        for t in range(num_steps):
            # Check which neurons haven't spiked yet and spike now
            spiked = (out_rec[t] > threshold) & (spike_times == num_steps)
            spike_times[spiked] = t

        # Class with earliest spike wins
        predictions = torch.argmin(spike_times, dim=1)
        return predictions


def load_mnist_data(batch_size=128, validation_split=0.1):
    """
    Load and preprocess MNIST dataset.

    Args:
        batch_size: Batch size for data loaders
        validation_split: Fraction of training data for validation

    Returns:
        train_loader: Training data loader
        val_loader: Validation data loader
        test_loader: Test data loader
    """
    # MNIST transforms: convert to tensor and normalize to [0, 1]
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0,), (1,)),  # No normalization, keep in [0, 1]
        ]
    )

    # Download MNIST dataset
    train_dataset = datasets.MNIST(
        root="data", train=True, download=True, transform=transform
    )

    test_dataset = datasets.MNIST(
        root="data", train=False, download=True, transform=transform
    )

    # Split training into train and validation
    val_size = int(len(train_dataset) * validation_split)
    train_size = len(train_dataset) - val_size
    train_dataset, val_dataset = random_split(
        train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Set to 0 for compatibility
    )

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )

    print(f"Training samples: {train_size}")
    print(f"Validation samples: {val_size}")
    print(f"Test samples: {len(test_dataset)}")

    return train_loader, val_loader, test_loader


def train_epoch(model, dataloader, optimizer, criterion, device, num_steps):
    """
    Train for one epoch.

    Args:
        model: SNN model
        dataloader: Training data loader
        optimizer: Optimizer
        criterion: Loss function (cross-entropy)
        device: Device to train on
        num_steps: Number of simulation time steps

    Returns:
        avg_loss: Average loss for the epoch
        accuracy: Training accuracy
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        # Encode input using first-to-fire
        images_encoded = encode_first_to_fire(images, num_steps=num_steps)

        # Forward pass
        out_rec = model(images_encoded)

        # Decode output to logits (differentiable)
        logits = decode_first_to_fire(out_rec, training=True)

        # Compute cross-entropy loss
        loss = criterion(logits, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Accumulate metrics
        total_loss += loss.item()
        predictions = decode_first_to_fire(out_rec, training=False)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / len(dataloader)
    accuracy = 100.0 * correct / total

    return avg_loss, accuracy


def evaluate(model, dataloader, criterion, device, num_steps):
    """
    Evaluate model on validation or test set.

    Args:
        model: SNN model
        dataloader: Data loader
        criterion: Loss function
        device: Device to evaluate on
        num_steps: Number of simulation time steps

    Returns:
        avg_loss: Average loss
        accuracy: Accuracy percentage
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            # Encode input
            images_encoded = encode_first_to_fire(images, num_steps=num_steps)

            # Forward pass
            out_rec = model(images_encoded)

            # Decode to logits for loss computation
            logits = decode_first_to_fire(out_rec, training=True)
            loss = criterion(logits, labels)

            # Decode to predictions for accuracy
            predictions = decode_first_to_fire(out_rec, training=False)

            # Accumulate metrics
            total_loss += loss.item()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / len(dataloader)
    accuracy = 100.0 * correct / total

    return avg_loss, accuracy


def plot_training_curves(train_losses, train_accs, val_losses, val_accs, save_path):
    """
    Plot training and validation curves.

    Args:
        train_losses: List of training losses
        train_accs: List of training accuracies
        val_losses: List of validation losses
        val_accs: List of validation accuracies
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curves
    axes[0].plot(train_losses, label="Train Loss", linewidth=2)
    axes[0].plot(val_losses, label="Val Loss", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training and Validation Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy curves
    axes[1].plot(train_accs, label="Train Acc", linewidth=2)
    axes[1].plot(val_accs, label="Val Acc", linewidth=2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Training and Validation Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Training curves saved to {save_path}")


def plot_confusion_matrix(model, dataloader, device, num_steps, save_path):
    """
    Plot confusion matrix for test set.

    Args:
        model: Trained model
        dataloader: Test data loader
        device: Device
        num_steps: Number of simulation time steps
        save_path: Path to save the plot
    """
    model.eval()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            images_encoded = encode_first_to_fire(images, num_steps=num_steps)

            out_rec = model(images_encoded)
            predictions = decode_first_to_fire(out_rec, training=False)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.numpy())

    # Compute confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    # Labels
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=range(10),
        yticklabels=range(10),
        xlabel="Predicted Label",
        ylabel="True Label",
        title="Confusion Matrix",
    )

    # Annotate cells
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Confusion matrix saved to {save_path}")


def plot_sample_predictions(
    model, dataloader, device, num_steps, save_path, num_samples=20
):
    """
    Plot sample predictions with input images.

    Args:
        model: Trained model
        dataloader: Data loader
        device: Device
        num_steps: Number of simulation time steps
        save_path: Path to save the plot
        num_samples: Number of samples to plot
    """
    model.eval()

    # Collect samples
    images_list = []
    labels_list = []
    predictions_list = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            images_encoded = encode_first_to_fire(images, num_steps=num_steps)

            out_rec = model(images_encoded)
            predictions = decode_first_to_fire(out_rec, training=False)

            images_list.append(images.cpu())
            labels_list.append(labels)
            predictions_list.append(predictions.cpu())

            if len(images_list) * images.size(0) >= num_samples:
                break

    # Concatenate
    images_all = torch.cat(images_list, dim=0)[:num_samples]
    labels_all = torch.cat(labels_list, dim=0)[:num_samples]
    predictions_all = torch.cat(predictions_list, dim=0)[:num_samples]

    # Plot
    rows = 4
    cols = 5
    fig, axes = plt.subplots(rows, cols, figsize=(12, 10))
    axes = axes.flatten()

    for i in range(num_samples):
        ax = axes[i]
        img = images_all[i].squeeze().numpy()
        label = labels_all[i].item()
        pred = predictions_all[i].item()

        ax.imshow(img, cmap="gray")
        ax.axis("off")

        # Color code: green if correct, red if incorrect
        color = "green" if pred == label else "red"
        ax.set_title(f"True: {label}, Pred: {pred}", fontsize=10, color=color)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Sample predictions saved to {save_path}")


def main():
    """Main training loop."""
    # Configuration
    config = {
        "num_epochs": 50,
        "batch_size": 128,
        "learning_rate": 1e-3,
        "beta": 0.95,  # LIF decay rate
        "num_steps": 25,  # Simulation timesteps
        "validation_split": 0.1,
        "save_interval": 10,  # Save checkpoint every N epochs
        "checkpoint_dir": "examples/MNIST_examples/checkpoints",
        "output_dir": "examples/MNIST_examples/outputs",
    }

    # Create directories
    os.makedirs(config["checkpoint_dir"], exist_ok=True)
    os.makedirs(config["output_dir"], exist_ok=True)

    # Set device (CUDA > CPU)
    # NOTE: MPS (Apple Metal) is disabled because snntorch's surrogate gradient
    # functions cause segmentation faults on the MPS backend.
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("mps")
    print(f"Using device: {device}")

    # Load data
    print("\nLoading MNIST dataset...")
    train_loader, val_loader, test_loader = load_mnist_data(
        batch_size=config["batch_size"], validation_split=config["validation_split"]
    )

    # Initialize model
    print("\nInitializing model...")
    model = SNNClassifier(beta=config["beta"], num_steps=config["num_steps"])
    model = model.to(device)

    # Initialize weights
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=1e-4
    )

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["num_epochs"], eta_min=1e-5
    )

    # Training loop
    print(f"\nTraining for {config['num_epochs']} epochs...")
    print("-" * 80)

    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    best_val_acc = 0.0
    patience = 20
    patience_counter = 0

    for epoch in range(1, config["num_epochs"] + 1):
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device, config["num_steps"]
        )
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # Validate
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, device, config["num_steps"]
        )
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        # Learning rate step
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        # Print progress
        print(
            f"Epoch {epoch:3d}/{config['num_epochs']} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
            f"LR: {current_lr:.2e}"
        )

        # Early stopping check
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0

            # Save best model
            best_path = f"{config['checkpoint_dir']}/snn_mnist_best.pth"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "config": config,
                },
                best_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(
                    f"\nEarly stopping at epoch {epoch} (best val acc: {best_val_acc:.2f}%)"
                )
                break

        # Save checkpoint periodically
        if epoch % config["save_interval"] == 0:
            checkpoint_path = f"{config['checkpoint_dir']}/snn_mnist_epoch_{epoch}.pth"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "config": config,
                },
                checkpoint_path,
            )
            print(f"  → Checkpoint saved: {checkpoint_path}")

    # Save final model
    final_path = f"{config['checkpoint_dir']}/snn_mnist_final.pth"
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_losses[-1],
            "val_loss": val_losses[-1],
            "val_acc": val_accs[-1],
            "config": config,
        },
        final_path,
    )
    print(f"\nFinal model saved: {final_path}")

    # Load best model for evaluation
    print(f"\nLoading best model (val acc: {best_val_acc:.2f}%)...")
    checkpoint = torch.load(best_path)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Test evaluation
    print("\nEvaluating on test set...")
    test_loss, test_acc = evaluate(
        model, test_loader, criterion, device, config["num_steps"]
    )
    print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.2f}%")

    # Generate visualizations
    print("\nGenerating visualizations...")

    # Training curves
    plot_training_curves(
        train_losses,
        train_accs,
        val_losses,
        val_accs,
        save_path=f"{config['output_dir']}/training_curves.png",
    )

    # Confusion matrix
    plot_confusion_matrix(
        model,
        test_loader,
        device,
        config["num_steps"],
        save_path=f"{config['output_dir']}/confusion_matrix.png",
    )

    # Sample predictions
    plot_sample_predictions(
        model,
        test_loader,
        device,
        config["num_steps"],
        save_path=f"{config['output_dir']}/sample_predictions.png",
        num_samples=20,
    )

    print("\n" + "=" * 80)
    print("Training Complete!")
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"Final Test Accuracy: {test_acc:.2f}%")
    print("=" * 80)


if __name__ == "__main__":
    main()
