#!/usr/bin/env python3
"""
Test script for SNN decomposition validation with higher weight initialization.

Creates a simple MLP with 2 hidden layers (14 and 10 neurons), runs decomposition,
and compares original vs decomposed spiking patterns using heatmaps.
"""

import torch
import torch.nn as nn
import snntorch as snn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

# Add src to path for imports
sys.path.append('src')
from snn_decomp import SNNContainer, DecompositionEngine, SpikingPattern


class TestMLP(nn.Module):
    """Simple MLP with 2 hidden layers for testing decomposition."""
    
    def __init__(self, input_size=28, hidden1=14, hidden2=10, output_size=2, weight_scale=1.0):
        super().__init__()
        
        # Layer 1: Input -> Hidden1
        self.fc1 = nn.Linear(input_size, hidden1)
        self.lif1 = snn.Leaky(beta=0.8, threshold=1.0, reset_mechanism="subtract")
        
        # Layer 2: Hidden1 -> Hidden2
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.lif2 = snn.Leaky(beta=0.7, threshold=1.0, reset_mechanism="subtract")
        
        # Layer 3: Hidden2 -> Output
        self.fc3 = nn.Linear(hidden2, output_size)
        
        # Initialize weights for better spiking behavior
        self.weight_scale = weight_scale
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights to encourage spiking activity."""
        # Use higher weight initialization to promote spiking
        gain = 2.0 * self.weight_scale  # Scale the gain
        bias_val = 0.3 * self.weight_scale  # Scale the bias too
        
        for layer in [self.fc1, self.fc2, self.fc3]:
            nn.init.xavier_uniform_(layer.weight, gain=gain)
            if layer.bias is not None:
                nn.init.constant_(layer.bias, bias_val)
    
    def forward(self, x, time_steps=50, record_patterns=False):
        """Forward pass with optional spike recording."""
        batch_size = x.shape[0] if x.dim() > 1 else 1
        if x.dim() == 1:
            x = x.unsqueeze(0)
            
        # Initialize membrane potentials
        mem1 = self.lif1.reset_mem()
        mem2 = self.lif2.reset_mem()

        # Recording containers
        spk1_rec = []
        spk2_rec = []
        mem1_rec = []
        mem2_rec = []
        out_rec = []
        
        for t in range(time_steps):
            # Layer 1
            cur1 = self.fc1(x)
            spk1, mem1 = self.lif1(cur1, mem1)
            
            # Layer 2  
            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            
            # Output layer (no spiking)
            out = self.fc3(spk2)
            
            if record_patterns:
                spk1_rec.append(spk1.clone())
                spk2_rec.append(spk2.clone())
                mem1_rec.append(mem1.clone())
                mem2_rec.append(mem2.clone())
                out_rec.append(out.clone())
        
        if record_patterns:
            return {
                'spikes1': torch.stack(spk1_rec, dim=0),  # (T, batch, neurons)
                'spikes2': torch.stack(spk2_rec, dim=0),
                'membrane1': torch.stack(mem1_rec, dim=0),
                'membrane2': torch.stack(mem2_rec, dim=0),
                'output': torch.stack(out_rec, dim=0).mean(dim=0)
            }
        else:
            return torch.stack(out_rec, dim=0).mean(dim=0)


def debug_weight_analysis(model):
    """Analyze weight magnitudes to understand spiking behavior."""
    print("\n" + "="*60)
    print("WEIGHT ANALYSIS")
    print("="*60)
    
    for name, param in model.named_parameters():
        if 'weight' in name:
            weight_stats = {
                'mean': param.data.mean().item(),
                'std': param.data.std().item(),
                'min': param.data.min().item(),
                'max': param.data.max().item(),
                'abs_mean': param.data.abs().mean().item()
            }
            print(f"{name}:")
            print(f"  Shape: {tuple(param.shape)}")
            print(f"  Mean: {weight_stats['mean']:.4f}, Std: {weight_stats['std']:.4f}")
            print(f"  Range: [{weight_stats['min']:.4f}, {weight_stats['max']:.4f}]")
            print(f"  Abs Mean: {weight_stats['abs_mean']:.4f}")
            print()


def debug_forward_pass(model, input_sample, time_steps=25):
    """Debug the forward pass to see intermediate values."""
    print("\n" + "="*60)
    print("FORWARD PASS DEBUG")
    print("="*60)
    
    model.eval()
    with torch.no_grad():
        if input_sample.dim() == 1:
            input_sample = input_sample.unsqueeze(0)
            
        # Initialize membrane potentials
        mem1 = model.lif1.reset_mem()
        mem2 = model.lif2.reset_mem()
        
        total_spikes1 = 0
        total_spikes2 = 0
        max_cur1 = 0
        max_cur2 = 0
        
        for t in range(min(5, time_steps)):  # Just check first 5 timesteps
            # Layer 1
            cur1 = model.fc1(input_sample)
            spk1, mem1 = model.lif1(cur1, mem1)
            
            # Layer 2
            cur2 = model.fc2(spk1)
            spk2, mem2 = model.lif2(cur2, mem2)
            
            total_spikes1 += spk1.sum().item()
            total_spikes2 += spk2.sum().item()
            max_cur1 = max(max_cur1, cur1.abs().max().item())
            max_cur2 = max(max_cur2, cur2.abs().max().item())
            
            if t < 3:  # Print details for first 3 timesteps
                print(f"Timestep {t}:")
                print(f"  Input current 1 - Mean: {cur1.mean().item():.4f}, Max: {cur1.max().item():.4f}")
                print(f"  Spikes 1: {spk1.sum().item()}")
                print(f"  Input current 2 - Mean: {cur2.mean().item():.4f}, Max: {cur2.max().item():.4f}")
                print(f"  Spikes 2: {spk2.sum().item()}")
                print()
        
        print(f"Summary (first 5 timesteps):")
        print(f"  Total spikes layer 1: {total_spikes1}")
        print(f"  Total spikes layer 2: {total_spikes2}")
        print(f"  Max current layer 1: {max_cur1:.4f}")
        print(f"  Max current layer 2: {max_cur2:.4f}")
        print()


def create_test_data(num_samples=3, input_size=28):
    """Create test input data."""
    # Generate diverse input patterns to encourage varied spiking
    inputs = []
    for i in range(num_samples):
        if i == 0:
            # High activity pattern
            x = torch.randn(input_size) * 2 + 1
        elif i == 1:
            # Low activity pattern  
            x = torch.randn(input_size) * 0.5
        elif i == 2:
            # Sparse pattern
            x = torch.zeros(input_size)
            x[torch.randperm(input_size)[:input_size//4]] = torch.randn(input_size//4) * 3
        elif i == 3:
            # Bipolar pattern
            x = torch.randn(input_size)
            x[x > 0] *= 2
            x[x < 0] *= 0.5
        else:
            # Random pattern
            x = torch.randn(input_size) * 1.5
        
        inputs.append(x)
    
    return torch.stack(inputs)


def plot_spike_comparison(original_patterns, decomposed_patterns, save_dir="plots"):
    """Create heatmap comparisons of original vs decomposed spike patterns.
    
    Args:
        original_patterns: dict with keys 'spikes1', 'spikes2' from model forward pass
        decomposed_patterns: dict with integer keys (layer indices) from DecompositionEngine
        save_dir: directory to save plots
    """
    Path(save_dir).mkdir(exist_ok=True)
    
    # Create figure with subplots for each layer
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle(f'Spike Pattern Comparison', fontsize=16)
    
    # Get original patterns - squeeze batch dimension if present and detach from computation graph
    orig_spikes1 = original_patterns['spikes1'].squeeze().detach().cpu().numpy()  # (T, neurons)
    orig_spikes2 = original_patterns['spikes2'].squeeze().detach().cpu().numpy()  # (T, neurons)
    
    # Find corresponding decomposed patterns from the layer dictionary
    decomp_spikes1 = np.zeros_like(orig_spikes1)
    decomp_spikes2 = np.zeros_like(orig_spikes2)
    
    # Extract decomposed patterns based on layer index keys
    for layer_idx, layer_obj in decomposed_patterns.items():
        if hasattr(layer_obj, 'spiking_pattern') and layer_obj.spiking_pattern is not None:
            if layer_idx == 1:  # First LIF layer
                decomp_spikes1 = layer_obj.spiking_pattern.to_dense().cpu().numpy()
            elif layer_idx == 3:  # Second LIF layer
                decomp_spikes2 = layer_obj.spiking_pattern.to_dense().cpu().numpy()
    
    # Ensure shapes match
    if decomp_spikes1.shape != orig_spikes1.shape:
        decomp_spikes1 = np.zeros_like(orig_spikes1)
    if decomp_spikes2.shape != orig_spikes2.shape:
        decomp_spikes2 = np.zeros_like(orig_spikes2)
    
    # Plot Layer 1
    sns.heatmap(orig_spikes1.T, ax=axes[0, 0], cbar=True, cmap='Blues')
    axes[0, 0].set_title('Original Layer 1 Spikes')
    axes[0, 0].set_xlabel('Time Steps')
    axes[0, 0].set_ylabel('Neurons')
    
    sns.heatmap(decomp_spikes1.T, ax=axes[0, 1], cbar=True, cmap='Reds')
    axes[0, 1].set_title('Decomposed Layer 1 Spikes')
    axes[0, 1].set_xlabel('Time Steps')
    axes[0, 1].set_ylabel('Neurons')
    
    # Difference heatmap for Layer 1
    diff1 = orig_spikes1 - decomp_spikes1
    sns.heatmap(diff1.T, ax=axes[0, 2], cbar=True, cmap='RdBu_r', center=0)
    axes[0, 2].set_title('Layer 1 Difference (Orig - Decomp)')
    axes[0, 2].set_xlabel('Time Steps')
    axes[0, 2].set_ylabel('Neurons')
    
    # Statistics for Layer 1
    axes[0, 3].text(0.1, 0.8, f'Original spikes: {orig_spikes1.sum():.0f}', transform=axes[0, 3].transAxes)
    axes[0, 3].text(0.1, 0.7, f'Decomposed spikes: {decomp_spikes1.sum():.0f}', transform=axes[0, 3].transAxes)
    axes[0, 3].text(0.1, 0.6, f'Difference: {diff1.sum():.0f}', transform=axes[0, 3].transAxes)
    axes[0, 3].text(0.1, 0.5, f'MSE: {np.mean(diff1**2):.4f}', transform=axes[0, 3].transAxes)
    axes[0, 3].text(0.1, 0.4, f'Max diff: {np.abs(diff1).max():.2f}', transform=axes[0, 3].transAxes)
    axes[0, 3].set_title('Layer 1 Statistics')
    axes[0, 3].axis('off')
    
    # Plot Layer 2
    sns.heatmap(orig_spikes2.T, ax=axes[1, 0], cbar=True, cmap='Blues')
    axes[1, 0].set_title('Original Layer 2 Spikes')
    axes[1, 0].set_xlabel('Time Steps')
    axes[1, 0].set_ylabel('Neurons')
    
    sns.heatmap(decomp_spikes2.T, ax=axes[1, 1], cbar=True, cmap='Reds')
    axes[1, 1].set_title('Decomposed Layer 2 Spikes')
    axes[1, 1].set_xlabel('Time Steps')
    axes[1, 1].set_ylabel('Neurons')
    
    # Difference heatmap for Layer 2
    diff2 = orig_spikes2 - decomp_spikes2
    sns.heatmap(diff2.T, ax=axes[1, 2], cbar=True, cmap='RdBu_r', center=0)
    axes[1, 2].set_title('Layer 2 Difference (Orig - Decomp)')
    axes[1, 2].set_xlabel('Time Steps')
    axes[1, 2].set_ylabel('Neurons')
    
    # Statistics for Layer 2
    axes[1, 3].text(0.1, 0.8, f'Original spikes: {orig_spikes2.sum():.0f}', transform=axes[1, 3].transAxes)
    axes[1, 3].text(0.1, 0.7, f'Decomposed spikes: {decomp_spikes2.sum():.0f}', transform=axes[1, 3].transAxes)
    axes[1, 3].text(0.1, 0.6, f'Difference: {diff2.sum():.0f}', transform=axes[1, 3].transAxes)
    axes[1, 3].text(0.1, 0.5, f'MSE: {np.mean(diff2**2):.4f}', transform=axes[1, 3].transAxes)
    axes[1, 3].text(0.1, 0.4, f'Max diff: {np.abs(diff2).max():.2f}', transform=axes[1, 3].transAxes)
    axes[1, 3].set_title('Layer 2 Statistics')
    axes[1, 3].axis('off')
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/spike_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Heatmap comparison saved to {save_dir}/spike_comparison.png")



def test_weight_scales():
    """Test different weight scales to see their effect on spiking."""
    print("\n" + "="*80)
    print("TESTING DIFFERENT WEIGHT SCALES")
    print("="*80)
    
    scales = [1.0, 2.0, 3.0, 5.0]
    input_data = create_test_data(num_samples=1)
    test_input = input_data[0]
    
    for scale in scales:
        print(f"\n{'='*20} WEIGHT SCALE: {scale} {'='*20}")
        
        # Create model with this scale
        model = TestMLP(weight_scale=scale)
        
        # Analyze weights
        debug_weight_analysis(model)
        
        # Test forward pass
        debug_forward_pass(model, test_input, time_steps=10)
        
        # Count total spikes over longer period
        with torch.no_grad():
            result = model(test_input, time_steps=25, record_patterns=True)
            total_spikes1 = result['spikes1'].sum().item()
            total_spikes2 = result['spikes2'].sum().item()
            
            print(f"FULL SIMULATION (25 steps):")
            print(f"  Layer 1 total spikes: {total_spikes1}")
            print(f"  Layer 2 total spikes: {total_spikes2}")
            print(f"  Layer 1 spike rate: {total_spikes1/(25*14):.2%}")
            print(f"  Layer 2 spike rate: {total_spikes2/(25*10):.2%}")


def main():
    """Main test function."""
   
    # Test different weight scales
    test_weight_scales()
    
    print("\n" + "="*80)
    print("TESTING OPTIMAL SCALE WITH DECOMPOSITION")
    print("="*80)
    
    # Use the best scale found (likely 3.0 or 5.0) for decomposition test
    model = TestMLP(weight_scale=3.0)
    input_data = create_test_data(num_samples=3)
    
    print("Testing with weight scale 3.0...")
    


    # Quick spike count test
    total_original_spikes = 0
    for i, test_input in enumerate(input_data):
        with torch.no_grad():
            result = model(test_input, time_steps=25, record_patterns=True)
            spikes1 = result['spikes1'].sum().item()
            spikes2 = result['spikes2'].sum().item()
            total_original_spikes += spikes1 + spikes2
            print(f"Input {i+1}: Layer1={spikes1}, Layer2={spikes2}")
    
    print(f"Total original spikes across all inputs: {total_original_spikes}")
    
    if total_original_spikes > 100:  # If we have enough spiking activity
        print("Good spiking activity detected! Running decomposition test...")
        
        # Now test decomposition
        try:
            container = SNNContainer(model=model, encoding_scheme="first-to-fire", time_steps=25)
            print("SNNContainer created successfully")
            
            decomp_engine = DecompositionEngine(container)
            print("DecompositionEngine created successfully")

            
            
            # Test decomposition on first input
            test_input = input_data[0]
            decomposed_patterns = decomp_engine.decompose(test_input)
            print("Decomposition completed successfully")
            
            # Compare spike counts
            original_result = model(test_input, time_steps=25, record_patterns=True)
            orig_spikes1 = original_result['spikes1'].sum().item()
            orig_spikes2 = original_result['spikes2'].sum().item()
            
            decomp_spikes1 = decomposed_patterns[1].spiking_pattern.get_spike_count()
            decomp_spikes2 = decomposed_patterns[3].spiking_pattern.get_spike_count()
            plot_spike_comparison(decomposed_patterns=decomposed_patterns , original_patterns=original_result)
            
            print(f"\nSPIKE COUNT COMPARISON:")
            print(f"  Layer 1 - Original: {orig_spikes1}, Decomposed: {decomp_spikes1}")
            print(f"  Layer 2 - Original: {orig_spikes2}, Decomposed: {decomp_spikes2}")
            
        except Exception as e:
            print(f"Error during decomposition: {e}")
            import traceback
            traceback.print_exc()
    
    else:
        print("Still insufficient spiking activity. May need even higher weights or different approach.")


if __name__ == "__main__":
    main()
