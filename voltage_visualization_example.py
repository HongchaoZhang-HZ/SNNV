#!/usr/bin/env python3
"""
Example script demonstrating voltage trace visualization for SNN models.

This script shows how to:
1. Load a trained SNN model
2. Generate voltage traces from the output layer
3. Visualize voltage accumulation over time
4. Analyze voltage dynamics and statistics
"""

import torch
import sys
import os
from pathlib import Path

# Add src directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from snn_pack import ConvSNN, get_device, get_data_loaders, get_samples
from snn_pack.utils import generate_voltage_traces, plot_voltage_accumulation, analyze_voltage_dynamics
from snn_pack.config import NUM_STEPS
import snntorch.surrogate as surrogate

def load_model(checkpoint_path: str, device: torch.device) -> ConvSNN:
    """Load a trained ConvSNN model from checkpoint."""
    # Model configuration (should match training configuration)
    model_config = {
        'input_size': (1, 28, 28),
        'conv_channels': [8, 16],
        'kernel_sizes': [5, 5], 
        'beta': 0.5,
        'spike_grad': surrogate.fast_sigmoid(),
        'num_classes': 10
    }
    
    model = ConvSNN(**model_config)
    
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"Model loaded from {checkpoint_path}")
    else:
        print(f"Warning: Checkpoint not found at {checkpoint_path}. Using random weights.")
    
    return model.to(device)

def demonstrate_voltage_visualization():
    """Main demonstration function."""
    print("=== SNN Voltage Visualization Demonstration ===\n")
    
    # Setup
    device = get_device()
    print(f"Using device: {device}")
    
    # Load data
    batch_size = 4  # Small batch for demo
    train_loader, test_loader = get_data_loaders(batch_size)
    
    # Get a few sample images
    num_samples = 2
    images, labels = get_samples(num_samples, test_loader)
    images = images.to(device)
    labels = labels.to(device)
    
    print(f"Sample images shape: {images.shape}")
    print(f"Sample labels: {labels}")
    
    # Load model (try to load from checkpoint, fall back to random if not available)
    checkpoint_path = "checkpoints/conv_snn_full.pth"
    model = load_model(checkpoint_path, device)
    model.eval()
    
    # Generate voltage traces
    print(f"\nGenerating voltage traces over {NUM_STEPS} time steps...")
    num_steps = 25  # Use fewer steps for demo (faster)
    
    voltage_data = generate_voltage_traces(
        model=model,
        images=images,
        num_steps=num_steps,
        device=device
    )
    
    print(f"Voltage traces shape: {voltage_data['voltage_traces'].shape}")
    print(f"Spike traces shape: {voltage_data['spike_traces'].shape}")
    
    # Visualize voltage accumulation for the first sample
    print("\nCreating voltage accumulation plots...")
    
    for sample_idx in range(min(num_samples, 2)):  # Visualize first 2 samples
        print(f"\nSample {sample_idx} (Label: {labels[sample_idx].item()}):")
        
        # Create visualization
        save_path = f"voltage_visualization_sample_{sample_idx}.png"
        plot_voltage_accumulation(
            voltage_data=voltage_data,
            sample_idx=sample_idx,
            save_path=save_path,
            figsize=(15, 10)
        )
        
        # Analyze voltage dynamics
        stats = analyze_voltage_dynamics(voltage_data, sample_idx=sample_idx)
        
        print(f"  Voltage statistics:")
        print(f"    Mean voltage: {stats['voltage_mean']:.4f}")
        print(f"    Voltage range: [{stats['voltage_min']:.4f}, {stats['voltage_max']:.4f}]")
        print(f"    Most active neuron: {stats['most_active_neuron']}")
        print(f"    Total spikes: {stats['total_spikes']}")
        print(f"    Voltage growth rate: {stats['voltage_growth_rate']:.6f}/timestep")
        print(f"    Average spike rate: {stats['average_spike_rate']:.4f} spikes/timestep")
    
    # Compare voltage patterns across samples
    print(f"\n=== Overall Analysis Across All Samples ===")
    overall_stats = analyze_voltage_dynamics(voltage_data, sample_idx=None)
    
    print(f"Overall voltage statistics:")
    print(f"  Mean voltage across all samples: {overall_stats['voltage_mean']:.4f}")
    print(f"  Voltage std deviation: {overall_stats['voltage_std']:.4f}")
    print(f"  Most consistently active neuron: {overall_stats['most_active_neuron']}")
    print(f"  Total spikes across all samples: {overall_stats['total_spikes']}")
    
    print(f"\nPer-neuron average voltages:")
    for i, avg_voltage in enumerate(overall_stats['per_neuron_voltage_mean']):
        total_spikes = overall_stats['spikes_per_neuron'][i]
        print(f"  Neuron {i}: {avg_voltage:.4f}V (spikes: {total_spikes})")
    
    print(f"\n=== Tips for Using These Functions ===")
    print("1. Use generate_voltage_traces() to capture membrane potentials over time")
    print("2. Use plot_voltage_accumulation() to visualize voltage evolution")  
    print("3. Use analyze_voltage_dynamics() to get quantitative insights")
    print("4. For debugging SNN behavior, look for:")
    print("   - Neurons that accumulate voltage but don't spike (threshold issues)")
    print("   - Rapid voltage decay (beta too low)")
    print("   - Lack of voltage accumulation (input too weak)")
    print("   - Unbalanced neuron activity (training issues)")

if __name__ == "__main__":
    try:
        demonstrate_voltage_visualization()
    except Exception as e:
        print(f"Error running demonstration: {e}")
        print("\nMake sure you have:")
        print("1. Installed required dependencies: pip install torch torchvision snntorch matplotlib numpy")
        print("2. A trained model checkpoint (optional)")
        print("3. MNIST dataset will be downloaded automatically")
