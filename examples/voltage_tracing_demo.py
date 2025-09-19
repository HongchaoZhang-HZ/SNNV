#!/usr/bin/env python3
"""
Demo script showing how to use the voltage tracing functionality in ConvSNN.

This script demonstrates:
1. How to enable voltage tracing
2. How to run a forward pass with multiple time steps
3. How to visualize voltage traces for individual neurons
4. How to create heatmaps of all neurons
5. How to print statistics

Usage:
    python voltage_tracing_demo.py
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
from snn_pack.ConvSNN import ConvSNN
from snn_pack.utils import get_data_loaders, get_device
from snn_pack.config import BETA, SPIKE_GRAD, NUM_STEPS
from snntorch import utils as snn_utils


def create_sample_model():
    """Create a sample ConvSNN model for demonstration."""
    input_size = (1, 28, 28)  # MNIST input size
    conv_channels = [8, 16]
    kernel_sizes = [5, 5]
    
    model = ConvSNN(
        input_size=input_size,
        conv_channels=conv_channels,
        kernel_sizes=kernel_sizes,
        beta=BETA,
        spike_grad=SPIKE_GRAD,
        num_classes=10,
        dropout_p=0.3
    )
    
    return model


def demo_voltage_tracing():
    """Main demo function."""
    print("=== ConvSNN Voltage Tracing Demo ===\n")
    
    # Setup
    device = get_device()
    print(f"Using device: {device}")
    
    # Create model
    model = create_sample_model()
    model.to(device)
    model.eval()
    print("Created sample ConvSNN model")
    
    # Get some sample data
    train_loader, test_loader = get_data_loaders(batch_size=2)
    data_iter = iter(test_loader)
    images, labels = next(data_iter)
    images = images.to(device)
    labels = labels.to(device)
    
    print(f"Sample data shape: {images.shape}")
    print(f"Sample labels: {labels.tolist()}")
    
    # Enable voltage tracing
    model.enable_voltage_tracing()
    print("\nVoltage tracing enabled")
    
    # Reset model state and run for multiple time steps
    snn_utils.reset(model)
    print(f"Running forward pass for {NUM_STEPS} time steps...")
    
    # Run multiple time steps to see voltage accumulation
    spike_sum = torch.zeros(images.size(0), 10, device=device)
    for t in range(NUM_STEPS):
        spikes = model(images)
        spike_sum += spikes
        
        # Print progress every 10 steps
        if (t + 1) % 10 == 0:
            print(f"  Completed time step {t + 1}/{NUM_STEPS}")
    
    # Get final predictions
    logits = spike_sum / NUM_STEPS
    _, predictions = logits.max(1)
    print(f"Final predictions: {predictions.tolist()}")
    print(f"Ground truth: {labels.tolist()}")
    
    # Get voltage traces
    voltage_data = model.get_voltage_traces()
    print(f"\nVoltage data collected:")
    print(f"  Shape: {voltage_data['voltage_traces'].shape}")  # [T, B, C]
    print(f"  Time steps: {voltage_data['num_time_steps']}")
    print(f"  Batch size: {voltage_data['batch_size']}")
    
    # Print statistics for all neurons
    print("\n" + "="*50)
    model.print_neuron_statistics()
    
    # Print detailed statistics for a specific neuron
    print("\n" + "="*50)
    model.print_neuron_statistics(neuron_idx=predictions[0].item())  # Most likely prediction
    
    # Visualize individual neurons
    print("\n" + "="*50)
    print("Creating visualizations...")
    
    # Visualize the most active neuron
    most_active_neuron = predictions[0].item()
    print(f"Visualizing neuron {most_active_neuron} (predicted class for first sample)")
    model.visualize_single_neuron(most_active_neuron, save_path=f"neuron_{most_active_neuron}_trace.png")
    
    # Create heatmap of all neurons for first sample
    print("Creating heatmap of all neurons...")
    model.visualize_all_neurons_heatmap(sample_idx=0, save_path="all_neurons_heatmap.png")
    
    # Demonstrate different modes of the main visualize method
    print("\n" + "="*50)
    print("Using the main visualize() method:")
    
    # Single neuron mode
    model.visualize(neuron_idx=0, mode="single")
    
    # Heatmap mode
    model.visualize(mode="heatmap")
    
    # Statistics mode
    model.visualize(neuron_idx=1, mode="stats")
    model.visualize(mode="stats")  # All neurons
    
    # Disable tracing and clean up
    model.disable_voltage_tracing()
    print("\nVoltage tracing disabled")
    
    print("\n=== Demo Complete ===")
    print("Check the current directory for saved visualization files!")


if __name__ == "__main__":
    demo_voltage_tracing()
