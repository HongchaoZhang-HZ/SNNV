#!/usr/bin/env python3
"""
Test script for first-to-fire encoding comparison between SNNTorch and decomposed models.

Uses SNNContainer and DecompositionEngine classes to validate decomposition accuracy.
"""

import sys
import torch
import torch.nn as nn
import snntorch as snn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Add src to path for imports
sys.path.append('src')
from snn_decomp import SNNContainer, DecompositionEngine
BETA = 0.8 


class TestMLP(nn.Module):
    """Simple MLP with 2 hidden layers for first-to-fire encoding test."""
    
    def __init__(self, input_size=28, hidden1=14, hidden2=10, output_size=2):
        super().__init__()
        
        # Layer 1: Input -> Hidden1
        self.fc1 = nn.Linear(input_size, hidden1)
        self.lif1 = snn.Leaky(beta=0.5, threshold=1.0, reset_mechanism="subtract") # here betas are diff for layers
        
        # Layer 2: Hidden1 -> Hidden2
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.lif2 = snn.Leaky(beta=BETA, threshold=1.0, reset_mechanism="subtract")
        
        # Layer 3: Hidden2 -> Output
        self.fc3 = nn.Linear(hidden2, output_size)
        
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights for good spiking behavior."""
        for layer in [self.fc1, self.fc2, self.fc3]:
            nn.init.xavier_normal_(layer.weight, gain=2.0)
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0.2)
    
    def forward(self, x, time_steps=25, record_patterns=False):
        """Forward pass with first-to-fire encoding simulation."""
        if x.dim() == 1:
            x = x.unsqueeze(0)
            
        # Initialize membrane potentials
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        
        # Track which neurons have fired (first-to-fire constraint)
        has_fired1 = torch.zeros(x.shape[0], self.fc1.out_features, dtype=torch.bool)
        has_fired2 = torch.zeros(x.shape[0], self.fc2.out_features, dtype=torch.bool)

        # Recording containers
        spk1_rec = []
        spk2_rec = []
        mem1_rec = []
        mem2_rec = []
        
        for t in range(time_steps):
            # Layer 1
            cur1 = self.fc1(x)
            spk1, mem1 = self.lif1(cur1, mem1)
            
            # First-to-fire constraint: neurons that have fired stay silent
            spk1 = torch.where(has_fired1, torch.zeros_like(spk1), spk1)
            has_fired1 = has_fired1 | (spk1 > 0)
            
            # Layer 2  
            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            
            # First-to-fire constraint
            spk2 = torch.where(has_fired2, torch.zeros_like(spk2), spk2)
            has_fired2 = has_fired2 | (spk2 > 0)
            
            if record_patterns:
                spk1_rec.append(spk1)
                spk2_rec.append(spk2)
                mem1_rec.append(mem1.clone())
                mem2_rec.append(mem2.clone())
        
        if record_patterns:
            return {
                'spikes1': torch.stack(spk1_rec, dim=0),
                'spikes2': torch.stack(spk2_rec, dim=0),
                'membrane1': torch.stack(mem1_rec, dim=0),
                'membrane2': torch.stack(mem2_rec, dim=0)
            }
        else:
            return None


def create_test_input(input_size=28, seed=42):
    """Create a test input with normalized values for first-to-fire encoding."""
    torch.manual_seed(seed)
    # Create a random input and normalize to [0, 1] range
    x = torch.randn(input_size).abs()
    x = (x - x.min()) / (x.max() - x.min() + 1e-8)
    return x


def run_snntorch_model(model, input_data, time_steps=25):
    """Run the SNNTorch model with first-to-fire encoding."""
    print("\n" + "="*80)
    print("RUNNING SNNTORCH MODEL WITH FIRST-TO-FIRE ENCODING")
    print("="*80)
    
    model.eval()
    with torch.no_grad():
        result = model(input_data, time_steps=time_steps, record_patterns=True)
    
    spikes1 = result['spikes1'].squeeze()  # [T, N]
    spikes2 = result['spikes2'].squeeze()  # [T, N]
    
    # Calculate first spike times
    first_spike_times1 = []
    first_spike_times2 = []
    
    for neuron_idx in range(spikes1.shape[1]):
        spike_times = torch.where(spikes1[:, neuron_idx] > 0)[0]
        if len(spike_times) > 0:
            first_spike_times1.append(spike_times[0].item())
        else:
            first_spike_times1.append(-1)
    
    for neuron_idx in range(spikes2.shape[1]):
        spike_times = torch.where(spikes2[:, neuron_idx] > 0)[0]
        if len(spike_times) > 0:
            first_spike_times2.append(spike_times[0].item())
        else:
            first_spike_times2.append(-1)
    
    active_neurons1 = sum(1 for t in first_spike_times1 if t >= 0)
    active_neurons2 = sum(1 for t in first_spike_times2 if t >= 0)
    
    print(f"Layer 1: {spikes1.sum().item():.0f} total spikes, "
          f"{active_neurons1}/{spikes1.shape[1]} neurons fired")
    print(f"  First spike times (active neurons): {[t for t in first_spike_times1 if t >= 0]}")
    print(f"Layer 2: {spikes2.sum().item():.0f} total spikes, "
          f"{active_neurons2}/{spikes2.shape[1]} neurons fired")
    print(f"  First spike times (active neurons): {[t for t in first_spike_times2 if t >= 0]}")
    
    return result


def run_decomposed_model(model, input_data, time_steps=25):
    """Run the decomposed model using DecompositionEngine."""
    print("\n" + "="*80)
    print("RUNNING DECOMPOSED MODEL WITH FIRST-TO-FIRE ENCODING")
    print("="*80)
    
    # Create container with first-to-fire encoding
    container = SNNContainer(
        model=model, 
        encoding_scheme="first-to-fire", 
        time_steps=time_steps
    )
    
    print(f"Container created: {len(container)} layers")
    print(f"LIF layers at indices: {container.lif_indices}")
    
    # Create decomposition engine
    engine = DecompositionEngine(container)
    
    # Decompose the input
    decomposed_layers = engine.decompose(input_data)
    
    print(f"\nDecomposition complete: {len(decomposed_layers)} layers")
    
    # Extract spiking patterns and first spike times from LIF layers
    for idx, layer in decomposed_layers.items():
        if layer.is_spiking and layer.spiking_pattern is not None:
            spikes = layer.spiking_pattern.to_dense()
            total_spikes = spikes.sum().item()
            
            # Calculate first spike times
            first_spike_times = []
            for neuron_idx in range(spikes.shape[1]):
                spike_times = torch.where(spikes[:, neuron_idx] > 0)[0]
                if len(spike_times) > 0:
                    first_spike_times.append(spike_times[0].item())
                else:
                    first_spike_times.append(-1)
            
            active_neurons = sum(1 for t in first_spike_times if t >= 0)
            
            print(f"Layer {idx} ({layer.layer_name}): {total_spikes:.0f} total spikes, "
                  f"{active_neurons}/{spikes.shape[1]} neurons fired")
            print(f"  First spike times (active neurons): {[t for t in first_spike_times if t >= 0]}")
    
    return decomposed_layers


def plot_comparison(snntorch_result, decomposed_layers, save_dir="plots"):
    """Create comprehensive comparison plots."""
    Path(save_dir).mkdir(exist_ok=True)
    
    # Extract spike patterns
    orig_spikes1 = snntorch_result['spikes1'].squeeze().detach().cpu().numpy()
    orig_spikes2 = snntorch_result['spikes2'].squeeze().detach().cpu().numpy()
    
    # Find decomposed patterns (layer indices 1 and 3 for LIF layers)
    decomp_spikes1 = None
    decomp_spikes2 = None
    
    for idx, layer in decomposed_layers.items():
        if layer.is_spiking and layer.spiking_pattern is not None:
            spikes = layer.spiking_pattern.to_dense().cpu().numpy()
            if idx == 1:  # First LIF layer
                decomp_spikes1 = spikes
            elif idx == 3:  # Second LIF layer
                decomp_spikes2 = spikes
    
    if decomp_spikes1 is None or decomp_spikes2 is None:
        print("Warning: Could not find decomposed spike patterns")
        return
    
    # Create figure with 2 rows (layers) x 4 columns (original, decomposed, diff, stats)
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle('First-to-Fire Encoding: SNNTorch vs Decomposed Comparison', fontsize=16, fontweight='bold')
    
    # Layer 1 comparison
    plot_layer_comparison(axes[0], orig_spikes1, decomp_spikes1, "Layer 1 (fc1 -> lif1)")
    
    # Layer 2 comparison
    plot_layer_comparison(axes[1], orig_spikes2, decomp_spikes2, "Layer 2 (fc2 -> lif2)")
    
    plt.tight_layout()

    save_path = Path(save_dir) / f'first_to_fire_comparison_{BETA}.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n{'='*80}")
    print(f"Comparison plot saved to {save_path}")
    print("="*80)


def plot_layer_comparison(axes, orig_spikes, decomp_spikes, title):
    """Plot comparison for a single layer."""
    # Original spikes heatmap
    sns.heatmap(orig_spikes.T, ax=axes[0], cbar=True, cmap='Blues', 
                cbar_kws={'label': 'Spike'})
    axes[0].set_title(f'{title} - SNNTorch', fontweight='bold')
    axes[0].set_xlabel('Time Steps')
    axes[0].set_ylabel('Neurons')
    
    # Decomposed spikes heatmap
    sns.heatmap(decomp_spikes.T, ax=axes[1], cbar=True, cmap='Reds',
                cbar_kws={'label': 'Spike'})
    axes[1].set_title(f'{title} - Decomposed', fontweight='bold')
    axes[1].set_xlabel('Time Steps')
    axes[1].set_ylabel('Neurons')
    
    # Difference heatmap
    diff = orig_spikes - decomp_spikes
    sns.heatmap(diff.T, ax=axes[2], cbar=True, cmap='RdBu_r', center=0,
                cbar_kws={'label': 'Difference'})
    axes[2].set_title(f'{title} - Difference', fontweight='bold')
    axes[2].set_xlabel('Time Steps')
    axes[2].set_ylabel('Neurons')
    
    # Statistics
    total_orig = orig_spikes.sum()
    total_decomp = decomp_spikes.sum()
    mse = np.mean(diff**2)
    max_diff = np.abs(diff).max()
    agreement = np.mean(orig_spikes == decomp_spikes)
    
    # Count first-spike times for first-to-fire validation
    orig_first_spikes = []
    decomp_first_spikes = []
    matching_first_spikes = 0
    
    for neuron_idx in range(orig_spikes.shape[1]):
        orig_times = np.where(orig_spikes[:, neuron_idx] > 0)[0]
        decomp_times = np.where(decomp_spikes[:, neuron_idx] > 0)[0]
        
        orig_first = orig_times[0] if len(orig_times) > 0 else -1
        decomp_first = decomp_times[0] if len(decomp_times) > 0 else -1
        
        if orig_first >= 0:
            orig_first_spikes.append(orig_first)
        if decomp_first >= 0:
            decomp_first_spikes.append(decomp_first)
        
        # Check if first spike times match
        if orig_first == decomp_first and orig_first >= 0:
            matching_first_spikes += 1
    
    # Verify first-to-fire constraint (each neuron spikes at most once)
    orig_spikes_per_neuron = orig_spikes.sum(axis=0)
    decomp_spikes_per_neuron = decomp_spikes.sum(axis=0)
    orig_violations = np.sum(orig_spikes_per_neuron > 1)
    decomp_violations = np.sum(decomp_spikes_per_neuron > 1)
    
    stats_text = (
        f"Total Spikes:\n"
        f"  SNNTorch: {total_orig:.0f}\n"
        f"  Decomposed: {total_decomp:.0f}\n"
        f"  Difference: {total_orig - total_decomp:.0f}\n\n"
        f"Neurons Fired:\n"
        f"  SNNTorch: {len(orig_first_spikes)}\n"
        f"  Decomposed: {len(decomp_first_spikes)}\n"
        f"  Matching first spikes: {matching_first_spikes}\n\n"
        f"Error Metrics:\n"
        f"  MSE: {mse:.4f}\n"
        f"  Max |diff|: {max_diff:.2f}\n"
        f"  Agreement: {agreement:.2%}\n\n"
        f"First-to-Fire Validation:\n"
        f"  SNNTorch violations: {orig_violations}\n"
        f"  Decomposed violations: {decomp_violations}\n\n"
        f"First-Spike Timing:\n"
        f"  SNNTorch mean: {np.mean(orig_first_spikes) if orig_first_spikes else 0:.1f}\n"
        f"  Decomp mean: {np.mean(decomp_first_spikes) if decomp_first_spikes else 0:.1f}"
    )
    
    axes[3].text(0.05, 0.95, stats_text, transform=axes[3].transAxes,
                 verticalalignment='top', fontfamily='monospace', fontsize=8)
    axes[3].set_title(f'{title} - Statistics', fontweight='bold')
    axes[3].axis('off')


def main():
    """Main test function."""
    print("="*80)
    print("FIRST-TO-FIRE ENCODING TEST: SNNTORCH VS DECOMPOSED")
    print("="*80)
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Create model
    model = TestMLP()
    print(f"\nModel Architecture:")
    print(f"  Input (28) -> fc1 -> lif1 (14) -> fc2 -> lif2 (10) -> fc3 (2)")
    print(f"  Beta: {BETA}, Threshold: 1.0")
    
    # Create test input
    test_input = create_test_input(input_size=28)
    print(f"\nTest Input:")
    print(f"  Shape: {test_input.shape}")
    print(f"  Range: [{test_input.min():.3f}, {test_input.max():.3f}]")
    
    # Run SNNTorch model
    time_steps = 25
    snntorch_result = run_snntorch_model(model, test_input, time_steps)
    
    # Run decomposed model
    decomposed_layers = run_decomposed_model(model, test_input, time_steps)
    
    # Create comparison plots
    plot_comparison(snntorch_result, decomposed_layers)
    
    print("\n" + "="*80)
    print("TEST COMPLETE - Results saved to plots/first_to_fire_comparison.png")
    print("="*80)


if __name__ == "__main__":
    main()
