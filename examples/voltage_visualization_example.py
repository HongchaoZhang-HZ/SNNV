#!/usr/bin/env python3
"""
Example script demonstrating SNN voltage visualization capabilities.

This script shows how to:
1. Load a trained SNN model
2. Generate voltage traces from the output layer
3. Visualize how membrane potentials accumulate over time steps
4. Analyze voltage dynamics and spiking patterns

Usage:
    python examples/voltage_visualization_example.py
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
from snn_pack.ConvSNN import ConvSNN
from snn_pack.utils import (
    get_device, 
    get_data_loaders, 
    generate_voltage_traces,
    plot_voltage_accumulation,
    analyze_voltage_dynamics,
    demo_voltage_visualization
)
from snn_pack.config import *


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
        num_classes=N_CLASSES,
        dropout_p=0.3
    )
    
    return model


def main():
    """Main demonstration function."""
    print("=" * 60)
    print("SNN Voltage Visualization Demo")
    print("=" * 60)
    
    # Setup device and data
    device = get_device()
    print(f"Using device: {device}")
    
    # Load data
    print("\nLoading MNIST data...")
    train_loader, test_loader = get_data_loaders(batch_size=16)
    
    # Create model
    print("Creating SNN model...")
    model = create_sample_model()
    model.to(device)
    
    # Note: In a real scenario, you would load a trained model here:
    # model.load_state_dict(torch.load('trained_snn_model.pth'))
    print("Note: Using untrained model for demonstration purposes.")
    print("For meaningful results, use a trained model.")
    
    # Demonstrate basic voltage tracing
    print("\n" + "=" * 40)
    print("Basic Voltage Tracing Demo")
    print("=" * 40)
    
    # Get a batch of test data
    data_iter = iter(test_loader)
    images, labels = next(data_iter)
    images, labels = images[:4], labels[:4]  # Use first 4 samples
    
    print(f"Processing batch of {images.size(0)} samples...")
    print(f"True labels: {labels.tolist()}")
    
    # Generate voltage traces
    num_steps = 25  # Shorter for demo
    print(f"Generating voltage traces for {num_steps} time steps...")
    
    voltage_data = generate_voltage_traces(model, images, num_steps, device)
    
    # Analyze voltage dynamics
    print("\nAnalyzing voltage dynamics...")
    stats = analyze_voltage_dynamics(voltage_data, sample_idx=0)
    
    print(f"Sample 0 Analysis:")
    print(f"  Voltage range: [{stats['voltage_min']:.4f}, {stats['voltage_max']:.4f}]")
    print(f"  Mean voltage: {stats['voltage_mean']:.4f}")
    print(f"  Most active neuron: {stats['most_active_neuron']}")
    print(f"  Total spikes: {stats['total_spikes']}")
    print(f"  Voltage growth rate: {stats['voltage_growth_rate']:.6f} V/timestep")
    
    # Create visualization
    print("\nCreating voltage visualization...")
    try:
        plot_voltage_accumulation(
            voltage_data, 
            sample_idx=0,
            figsize=(14, 10),
            save_path="voltage_demo.png"
        )
        print("✓ Visualization created successfully!")
    except Exception as e:
        print(f"⚠ Visualization failed (likely missing matplotlib): {e}")
    
    # Demo the convenience function
    print("\n" + "=" * 40)
    print("Convenience Function Demo")
    print("=" * 40)
    
    try:
        demo_voltage_visualization(
            model=model,
            data_loader=test_loader,
            num_steps=30,
            num_samples=2,
            device=device,
            save_path="voltage_demo_2.png"
        )
    except Exception as e:
        print(f"Demo function failed: {e}")
    
    print("\n" + "=" * 60)
    print("Demo completed!")
    print("\nKey insights from voltage visualization:")
    print("1. Membrane potentials accumulate over time steps")
    print("2. Different neurons show different activation patterns")
    print("3. Spikes reset the membrane potential")
    print("4. The visualization helps understand SNN temporal dynamics")
    print("=" * 60)


if __name__ == "__main__":
    main()
