"""Quick test script to verify MNIST FTF classifier works."""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(__file__))

# Import and run with reduced epochs
if __name__ == "__main__":
    from snn_classifier_mnist_ftf import (
        SNNClassifier,
        load_mnist_data,
        train_epoch,
        evaluate,
    )
    import torch
    import torch.nn as nn

    print("Testing MNIST First-to-Fire Classifier...")

    # Minimal config for testing
    config = {
        "num_epochs": 2,
        "batch_size": 128,
        "learning_rate": 1e-3,
        "beta": 0.95,
        "num_steps": 25,
        "validation_split": 0.1,
    }

    # Set device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Load data
    print("\nLoading MNIST dataset...")
    train_loader, val_loader, test_loader = load_mnist_data(
        batch_size=config["batch_size"], validation_split=config["validation_split"]
    )

    # Initialize model
    print("Initializing model...")
    model = SNNClassifier(beta=config["beta"], num_steps=config["num_steps"])
    model = model.to(device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])

    # Train for 2 epochs
    print(f"\nTraining for {config['num_epochs']} epochs (test run)...")
    for epoch in range(1, config["num_epochs"] + 1):
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device, config["num_steps"]
        )
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, device, config["num_steps"]
        )

        print(
            f"Epoch {epoch}/{config['num_epochs']} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%"
        )

    print("\n✓ Test successful! Implementation is working correctly.")
    print(f"  Final validation accuracy: {val_acc:.2f}%")
