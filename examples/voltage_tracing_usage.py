"""
Simple example demonstrating voltage visualization in ConvSNN.

This example creates a ConvSNN model and demonstrates how to:
1. Enable voltage tracing
2. Run the model over multiple time steps
3. Visualize voltage traces and spike patterns
4. Access raw voltage data

No pre-trained model required - uses random input data.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import sys
import os
import snntorch.spikegen as spikegen

# Add src directory to path
sys.path.append('src')

from snn_pack.ConvSNN import ConvSNN
import snntorch.surrogate as surrogate
import snntorch.utils as snn_utils

def main():
    print("=== ConvSNN Voltage Tracing Demo ===\n")
    
    # 1. Create ConvSNN model (same as in main.ipynb)
    input_size = (1, 28, 28)  # MNIST input size
    conv_channels = [8, 16]   # Conv layer output channels
    kernel_sizes = [5, 5]     # Kernel sizes for conv layers
    beta = 0               # LIF decay constant (membrane potential decay)
    alpha = 0.3               # Spike threshold (lower = easier to fire)
    spike_grad = surrogate.fast_sigmoid()  # Spike gradient function
    num_classes = 10          # MNIST has 10 classes

    
    model = ConvSNN(
        input_size=input_size,
        conv_channels=conv_channels,
        kernel_sizes=kernel_sizes,
        beta=beta,
        spike_grad=spike_grad,
        num_classes=num_classes,
        threshold=alpha  
    )
    

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(device)
    print(f"Model moved to device: {device}")
    print(f"Model architecture: {model}\n")
    
    # 2. Enable voltage tracing
    model.enable_voltage_tracing()
    
    # 3. Create input data with higher intensities to encourage spiking
    batch_size = 1
    num_steps = 50          # Increase time steps for more opportunities to spike
    
   
    static_frame = 3.0 + 0.7 * torch.rand(batch_size, 1, 28, 28, device=device)  # Values in [0.3, 1.0]
    
    # Alternative Method 2: Create a simple pattern with high intensity
    # Uncomment the lines below to use a pattern instead of random data
    # static_frame = torch.zeros(batch_size, 1, 28, 28, device=device)
    # static_frame[:, :, 10:18, 10:18] = 0.8  # High intensity square in center
    
    # Poisson rate coding -> spikes with P= pixel_intensity each time step
    # Shape: [T, B, C, H, W]
    spike_train = spikegen.rate(static_frame, num_steps=num_steps)
    
    # Count input spikes to verify we have sufficient stimulation
    total_input_spikes = spike_train.sum().item()
    print(f"Total input spikes generated: {total_input_spikes}")
    print(f"Average spikes per time step: {total_input_spikes / num_steps:.2f}")
    print(f"Spike-train shape: {spike_train.shape}")  # [T, 1, 1, 28, 28]
    
    
    # 4. Set model to evaluation mode and reset states
    model.eval()
    snn_utils.reset(model)
    
    # Optional: Scale up some weights to encourage spiking (Method 3)
    # This artificially increases the chance of neurons reaching threshold
    with torch.no_grad():
        # Scale up the final fully connected layer weights
        model.fc.weight.data *= 2.0  # Double the output layer weights
        if model.fc.bias is not None:
            model.fc.bias.data += 0.5  # Add positive bias to encourage spiking
    
    print(f"Running SNN simulation for {num_steps} time steps...")
    
    # Track spikes during simulation
    total_output_spikes = 0
    
    # 5. Run multiple time steps (voltage accumulates in LIF neurons)
    with torch.no_grad():
        for step in range(num_steps):
            # Get the input for this specific time step: [1, 1, 28, 28]
            current_input = spike_train[step]  # Extract time step from spike train
            
            # Forward pass - this automatically stores voltage data if tracing is enabled
            spikes = model(current_input)
            
            # Count spikes in this time step
            step_spikes = spikes.sum().item()
            total_output_spikes += step_spikes
            
            # Print progress and spike info
            if (step + 1) % 10 == 0:
                print(f"  Step {step + 1}/{num_steps}: {step_spikes} spikes this step, {total_output_spikes} total")
    
    print(f"Simulation completed!")
    print(f"Total output spikes generated: {total_output_spikes}")
    
    # 6. Get voltage data summary
    voltage_data = model.get_voltage_traces()
    print("Voltage data summary:")
    print(f"  Time steps recorded: {voltage_data['num_time_steps']}")
    print(f"  Batch size: {voltage_data['batch_size']}")
    print(f"  Number of output neurons: {voltage_data['num_classes']}")
    print(f"  Voltage traces shape: {voltage_data['voltage_traces'].shape}")
    print(f"  Spike traces shape: {voltage_data['spike_traces'].shape}\n")
    
    # 7. Visualize results
    print("Generating visualizations...")
    
    # Visualize voltage traces for specific neurons (like spike visualization in main.ipynb)
    print("\n1. Single neuron voltage traces:")
    model.visualize_single_neuron(neuron_idx=0)
    
    print("2. All neurons heatmap:")
    model.visualize_all_neurons_heatmap(sample_idx=0)
    
    # 8. Create spike raster plot (similar to main.ipynb)
    print("3. Spike raster plot comparison:")
    voltage_data = model.get_voltage_traces()
    spike_data_sample = voltage_data['spike_traces'][:, 0, :].cpu()  # [T, C]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Create raster plot like in main.ipynb
    spike_array = spike_data_sample.numpy()
    for neuron_idx in range(10):
        spike_times = np.where(spike_array[:, neuron_idx] > 0)[0]
        ax.vlines(spike_times, neuron_idx - 0.4, neuron_idx + 0.4, 
                 colors='red', linewidth=2)
    
    ax.set_xlabel('Time Steps')
    ax.set_ylabel('Output Neurons (Classes 0-9)')
    ax.set_title('SNN Output Spike Train (Generated from Voltage Traces)')
    ax.set_ylim(-0.5, 9.5)
    ax.set_xlim(0, num_steps)
    ax.set_yticks(range(10))
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # 9. Print some statistics
    print("\nVoltage Statistics:")
    voltage_traces = voltage_data['voltage_traces'][:, 0, :].cpu().numpy()  # [T, C]
    spike_traces = voltage_data['spike_traces'][:, 0, :].cpu().numpy()      # [T, C]
    
    for neuron_idx in range(min(5, num_classes)):  # Show stats for first 5 neurons
        mean_voltage = np.mean(voltage_traces[:, neuron_idx])
        max_voltage = np.max(voltage_traces[:, neuron_idx])
        total_spikes = np.sum(spike_traces[:, neuron_idx])
        print(f"  Neuron {neuron_idx}: Mean V={mean_voltage:.4f}, Max V={max_voltage:.4f}, Spikes={int(total_spikes)}")
    
    # 10. Clean up
    print("\nDisabling voltage tracing...")
    model.disable_voltage_tracing()
    
    print("Demo completed successfully!")

if __name__ == "__main__":
    main()
