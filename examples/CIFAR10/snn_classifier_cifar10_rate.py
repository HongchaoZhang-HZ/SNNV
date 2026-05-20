"""
CIFAR10 Rate-Coding SNN Classifier

Spiking neural network classifier for CIFAR10 using rate-coding:
  - Input: raw pixel values fed as constant current at every timestep
  - LIF neurons can fire multiple times (membrane resets after each spike)
  - Output: spike_count / num_steps (rate readout), class = argmax(rate)

Network Architecture (same conv structure as FTF variant):
    - Conv1: 3->12 channels, 5x5 kernel, LIF, MaxPool2d(2)
  - Conv2: 12->64 channels, 5x5 kernel, LIF, MaxPool2d(2)
  - FC: 1024->10 classes
  - Output: mean over time (rate-based logits)

Usage:
    uv run python examples/CIFAR10/snn_classifier_cifar10_rate.py

Author: SNNV Project
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import snntorch as snn
import torch
import torch.nn as nn
from snntorch import surrogate
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


class RateSNNClassifier(nn.Module):
    """
    Convolutional SNN Classifier with rate-coding.

    Same architecture as SNNClassifier (FTF), but the forward pass
    feeds raw pixel values as constant current at every timestep.
    LIF neurons fire multiple times with membrane reset.
    Output = mean over time (rate-based logits).
    """

    def __init__(self, beta=0.95, num_steps=25):
        super().__init__()
        self.num_steps = num_steps
        self.beta = beta

        self.conv1 = nn.Conv2d(3, 12, kernel_size=5)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid())
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(12, 64, kernel_size=5)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid())
        self.pool2 = nn.MaxPool2d(2)

        # Input is 32x32; two 5x5 convs with stride 1 and 2x2 pooling yield 64x5x5 feature maps.
        self.fc = nn.Linear(64 * 5 * 5, 10)

    def forward(self, x):
        """
        Forward pass with rate-coding: constant current injection.

        Args:
            x: Raw input images (batch, 3, 32, 32) — NOT pre-encoded spikes

        Returns:
            out_rec: Output values (num_steps, batch, 10)
        """
        batch_size = x.shape[0]

        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        out_rec = []

        for step in range(self.num_steps):
            # Rate-coding: feed the SAME raw image as current every timestep
            cur1 = self.conv1(x)
            spk1, mem1 = self.lif1(cur1, mem1)
            spk1 = self.pool1(spk1)

            cur2 = self.conv2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            spk2 = self.pool2(spk2)

            spk2_flat = spk2.view(batch_size, -1)
            out = self.fc(spk2_flat)
            out_rec.append(out)

        return torch.stack(out_rec, dim=0)  # (num_steps, batch, 10)


def load_data(batch_size=128, validation_split=0.1):
    """Load CIFAR with train/val/test splits."""
    # Use standard CIFAR-10 channel-wise normalization
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616),
        ),
    ])

    train_dataset = datasets.CIFAR10(root="data", train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root="data", train=False, download=True, transform=transform)

    val_size = int(len(train_dataset) * validation_split)
    train_size = len(train_dataset) - val_size
    train_dataset, val_dataset = random_split(
        train_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"Training: {train_size}, Validation: {val_size}, Test: {len(test_dataset)}")
    return train_loader, val_loader, test_loader


def train_epoch(model, dataloader, optimizer, criterion, device):
    """Train one epoch with rate-coding (no input encoding needed)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        # Forward: raw images fed directly (rate-coding in forward pass)
        out_rec = model(images)

        # Rate-based logits: mean over time
        logits = out_rec.mean(dim=0)  # (batch, 10)

        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(dataloader), 100.0 * correct / total


def evaluate(model, dataloader, criterion, device):
    """Evaluate with rate-coding decoding."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            out_rec = model(images)
            logits = out_rec.mean(dim=0)
            loss = criterion(logits, labels)

            predictions = logits.argmax(dim=1)

            total_loss += loss.item()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / len(dataloader), 100.0 * correct / total


def plot_training_curves(train_losses, train_accs, val_losses, val_accs, save_path):
    """Plot loss and accuracy curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(train_losses, label="Train Loss", linewidth=2)
    axes[0].plot(val_losses, label="Val Loss", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training and Validation Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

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


def plot_confusion_matrix(model, dataloader, device, save_path):
    """Plot confusion matrix."""
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            out_rec = model(images)
            logits = out_rec.mean(dim=0)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    cm = confusion_matrix(all_labels, all_preds)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(10), yticks=np.arange(10),
        xticklabels=range(10), yticklabels=range(10),
        xlabel="Predicted", ylabel="True", title="Confusion Matrix (Rate-Coding SNN)",
    )

    thresh = cm.max() / 2.0
    for i in range(10):
        for j in range(10):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrix saved to {save_path}")


def main():
    config = {
        "num_epochs": 15,
        "batch_size": 128,
        "learning_rate": 1e-3,
        "beta": 0.95,
        "num_steps": 25,
        "validation_split": 0.25,
    }

    # Paths — work from either project root 
    cwd = Path.cwd()
    if cwd.name == "CIFAR_examples":
        checkpoint_dir = Path("checkpoints")
        output_dir = Path("outputs")
    else:
        checkpoint_dir = Path("examples/CIFAR10/checkpoints")
        output_dir = Path("examples/CIFAR10/outputs")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("mps" if torch.mps.is_available() else "cpu")
    print(f"Device: {device}")

    print("=" * 60)
    print("CIFAR10 RATE-CODING SNN TRAINING")
    print("=" * 60)
    print("device: ", device)
    print(f"Config: {config}")

    # Data
    train_loader, val_loader, test_loader = load_data(
        config["batch_size"], config["validation_split"]
    )

    # Model
    model = RateSNNClassifier(beta=config["beta"], num_steps=config["num_steps"])
    model.to(device)
    print(f"\nModel:\n{model}")

    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["num_epochs"]
    )

    # Training loop
    train_losses, train_accs = [], []
    val_losses, val_accs = [], []
    best_val_acc = 0.0

    for epoch in range(config["num_epochs"]):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(
            f"Epoch {epoch+1:2d}/{config['num_epochs']} | "
            f"Train: loss={train_loss:.4f} acc={train_acc:.1f}% | "
            f"Val: loss={val_loss:.4f} acc={val_acc:.1f}%"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = checkpoint_dir / "snn_cifar10_rate_best.pth"
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "config": config,
            }, save_path)
            print(f"  -> Saved best model (val_acc={val_acc:.1f}%)")

    # Save final model
    torch.save({
        "epoch": config["num_epochs"],
        "model_state_dict": model.state_dict(),
        "config": config,
    }, checkpoint_dir / "snn_cifar10_rate_final.pth")

    # Final test evaluation
    print("\n" + "=" * 60)
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Test accuracy: {test_acc:.1f}%")
    print(f"Best validation accuracy: {best_val_acc:.1f}%")

    # Plots
    plot_training_curves(train_losses, train_accs, val_losses, val_accs,
                         output_dir / "rate_training_curves.png")
    plot_confusion_matrix(model, test_loader, device,
                          output_dir / "rate_confusion_matrix.png")

    print(f"\nCheckpoints saved to: {checkpoint_dir}")
    print(f"Plots saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
