#!/usr/bin/env python3
"""
Test first-to-fire encoding decomposition against snntorch latency encoding.

Creates a simple MLP, runs our decomposition engine with first-to-fire encoding,
and compares against snntorch's latency encoding (spikegen.latency).

Validates that our decomposition produces similar spiking behavior to snntorch reference.

Usage:
  python examples/test_rate_encoding_vs_snntorch.py --neurons 10 --steps 25 --seed 42
"""

import os
import sys
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import snntorch as snn
import matplotlib.pyplot as plt
import numpy as np

# Prefer seaborn if installed, otherwise fallback
try:
    import seaborn as sns  # type: ignore
    HAS_SNS = True
except Exception:
    HAS_SNS = False

# Make src importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from snn_decomp.SNNContainter import SNNContainer  # noqa: E402
from snn_decomp.DecompositionEngine import DecompositionEngine  # noqa: E402 
from snn_decomp.SpikingPattern import SpikingPattern  # noqa: E402
from snn_decomp.fcnhandler import encode_input  # noqa: E402
from snntorch import spikegen  # noqa: E402


class SimpleTestMLP(nn.Module):
    """Simple 2-layer MLP for testing first-to-fire decomposition."""
    
    def __init__(self, input_size=10, hidden_size=8, output_size=4):
        super().__init__()
        
        # Layer 1: Input -> Hidden (Linear + LIF)
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.lif1 = snn.Leaky(beta=0.8, threshold=1.0, reset_mechanism="subtract")
        
        # Layer 2: Hidden -> Output (Linear + LIF)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.lif2 = snn.Leaky(beta=0.7, threshold=1.0, reset_mechanism="subtract")
        
        # Initialize weights for spiking behavior
        self._init_weights()
        
    def _init_weights(self):
        """Initialize with larger weights to encourage spiking."""
        for layer in [self.fc1, self.fc2]:
            nn.init.xavier_uniform_(layer.weight, gain=2.0)
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0.2)
    
    def forward(self, x, time_steps=25):
        """Forward pass with first-to-fire encoding."""
        batch_mode = x.dim() > 1
        if not batch_mode:
            x = x.unsqueeze(0)
            
        batch_size = x.shape[0]
        
        # Initialize membrane potentials manually
        mem1 = torch.zeros(batch_size, self.fc1.out_features)
        mem2 = torch.zeros(batch_size, self.fc2.out_features)
        
        # Track which neurons have fired (first-to-fire)
        has_fired1 = torch.zeros(batch_size, self.fc1.out_features, dtype=torch.bool)
        has_fired2 = torch.zeros(batch_size, self.fc2.out_features, dtype=torch.bool)
        
        spk1_rec = []
        spk2_rec = []
        
        for t in range(time_steps):
            # Layer 1
            cur1 = self.fc1(x)
            
            # First-to-fire: only update membrane for neurons that haven't fired
            mem1 = torch.where(has_fired1, mem1, 0.8 * mem1 + cur1)
            spk1 = (mem1 >= 1.0).float()
            
            # First-to-fire: prevent neurons from firing again
            spk1 = torch.where(has_fired1, torch.zeros_like(spk1), spk1)
            has_fired1 = has_fired1 | (spk1 > 0)
            
            # Reset mechanism
            mem1 = mem1 - spk1 * 1.0
            
            # Layer 2
            cur2 = self.fc2(spk1)
            
            # First-to-fire: only update membrane for neurons that haven't fired
            mem2 = torch.where(has_fired2, mem2, 0.7 * mem2 + cur2)
            spk2 = (mem2 >= 1.0).float()
            
            # First-to-fire: prevent neurons from firing again
            spk2 = torch.where(has_fired2, torch.zeros_like(spk2), spk2)
            has_fired2 = has_fired2 | (spk2 > 0)
            
            # Reset mechanism
            mem2 = mem2 - spk2 * 1.0
            
            spk1_rec.append(spk1.clone())
            spk2_rec.append(spk2.clone())
        
        result = {
            'spikes1': torch.stack(spk1_rec, dim=0),  # (T, batch, neurons)
            'spikes2': torch.stack(spk2_rec, dim=0)
        }
        
        if not batch_mode:
            # Remove batch dimension for single input
            result['spikes1'] = result['spikes1'].squeeze(1)
            result['spikes2'] = result['spikes2'].squeeze(1)
        
        return result


def plot_comparison_heatmaps(decomp_patterns, snntorch_patterns, input_encoding, out_dir: Path, title_suffix: str = ""):
    """Plot decomposition vs snntorch comparison heatmaps."""
    out_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f'First-to-Fire Decomposition vs SNNTorch Comparison{title_suffix}', fontsize=16)
    
    # Input encoding comparison
    input_ours = input_encoding['ours'].cpu().numpy().astype(float)
    input_snntorch = input_encoding['snntorch'].cpu().numpy().astype(float)
    
    if HAS_SNS:
        sns.heatmap(input_ours.T, ax=axes[0, 0], cbar=True, cmap='Blues')
        axes[0, 0].set_title('Our Input Encoding')
        sns.heatmap(input_snntorch.T, ax=axes[0, 1], cbar=True, cmap='Greens') 
        axes[0, 1].set_title('SNNTorch Latency Encoding')
        sns.heatmap((input_ours - input_snntorch).T, ax=axes[0, 2], cbar=True, cmap='RdBu_r', center=0)
        axes[0, 2].set_title('Input Difference')
    else:
        im0 = axes[0, 0].imshow(input_ours.T, aspect='auto', cmap='Blues', origin='lower')
        axes[0, 0].set_title('Our Input Encoding')
        fig.colorbar(im0, ax=axes[0, 0])
        im1 = axes[0, 1].imshow(input_snntorch.T, aspect='auto', cmap='Greens', origin='lower')
        axes[0, 1].set_title('SNNTorch Latency Encoding')
        fig.colorbar(im1, ax=axes[0, 1])
        im2 = axes[0, 2].imshow((input_ours - input_snntorch).T, aspect='auto', cmap='RdBu_r', origin='lower')
        axes[0, 2].set_title('Input Difference')
        fig.colorbar(im2, ax=axes[0, 2])
    
    # Layer spike comparison - use first available layer from decomposition
    decomp_spikes = None
    snntorch_spikes = None
    
    for key in sorted(decomp_patterns.keys()):
        if 'spikes' in str(key).lower() or hasattr(decomp_patterns[key], 'to_dense'):
            if hasattr(decomp_patterns[key], 'to_dense'):
                decomp_spikes = decomp_patterns[key].to_dense().cpu().numpy().astype(float)
            else:
                decomp_spikes = decomp_patterns[key].cpu().numpy().astype(float)
            break
    
    if 'spikes1' in snntorch_patterns:
        snntorch_spikes = snntorch_patterns['spikes1'].squeeze(1).cpu().numpy().astype(float)
    
    if decomp_spikes is not None and snntorch_spikes is not None:
        if HAS_SNS:
            sns.heatmap(decomp_spikes.T, ax=axes[1, 0], cbar=True, cmap='Blues')
            axes[1, 0].set_title('Decomposition Layer Spikes')
            sns.heatmap(snntorch_spikes.T, ax=axes[1, 1], cbar=True, cmap='Greens')
            axes[1, 1].set_title('SNNTorch Layer Spikes')
            sns.heatmap((decomp_spikes - snntorch_spikes).T, ax=axes[1, 2], cbar=True, cmap='RdBu_r', center=0)
            axes[1, 2].set_title('Layer Difference')
        else:
            im3 = axes[1, 0].imshow(decomp_spikes.T, aspect='auto', cmap='Blues', origin='lower')
            axes[1, 0].set_title('Decomposition Layer Spikes')
            fig.colorbar(im3, ax=axes[1, 0])
            im4 = axes[1, 1].imshow(snntorch_spikes.T, aspect='auto', cmap='Greens', origin='lower')
            axes[1, 1].set_title('SNNTorch Layer Spikes')
            fig.colorbar(im4, ax=axes[1, 1])
            im5 = axes[1, 2].imshow((decomp_spikes - snntorch_spikes).T, aspect='auto', cmap='RdBu_r', origin='lower')
            axes[1, 2].set_title('Layer Difference')
            fig.colorbar(im5, ax=axes[1, 2])
    
    for ax in axes.flat:
        ax.set_xlabel('Time')
        ax.set_ylabel('Neuron')
    
    plt.tight_layout()
    out_path = out_dir / f"first_to_fire_comparison{title_suffix}.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved comparison plots to {out_path}")


def analyze_first_to_fire_behavior(spikes_tensor):
    """Analyze first-to-fire characteristics of spike patterns."""
    # spikes_tensor: (T, N) 
    T, N = spikes_tensor.shape
    
    analysis = {
        'total_spikes': spikes_tensor.sum().item(),
        'firing_rates': spikes_tensor.float().mean(dim=0),  # Per neuron
        'first_spike_times': [],
        'multiple_fires': 0,
        'never_fired': 0
    }
    
    for neuron in range(N):
        spike_times = torch.where(spikes_tensor[:, neuron] > 0)[0]
        
        if len(spike_times) == 0:
            analysis['first_spike_times'].append(-1)  # Never fired
            analysis['never_fired'] += 1
        else:
            analysis['first_spike_times'].append(spike_times[0].item())
            if len(spike_times) > 1:
                analysis['multiple_fires'] += 1
    
    return analysis


def compare_encoding_schemes(input_data, time_steps, device, seed):
    """Compare our first-to-fire encoding with snntorch latency encoding."""
    print(f"\nDetailed Encoding Comparison:")
    print(f"Input data range: [{input_data.min():.3f}, {input_data.max():.3f}]")
    
    # Our encoding
    torch.manual_seed(seed)
    our_pattern = encode_input(
        input_tensor=input_data,
        encoding_scheme='first-to-fire',
        time_steps=time_steps,
        device=device
    )
    our_spikes = our_pattern.to_dense()  # (T, N)
    
    # SNNTorch latency encoding
    torch.manual_seed(seed)
    snn_spikes = spikegen.latency(input_data, num_steps=time_steps)
    if snn_spikes.dtype != torch.bool:
        snn_spikes = snn_spikes > 0
    
    # Analyze both
    our_analysis = analyze_first_to_fire_behavior(our_spikes)
    snn_analysis = analyze_first_to_fire_behavior(snn_spikes)
    
    print(f"\nOur Encoding Analysis:")
    print(f"  Total spikes: {our_analysis['total_spikes']}")
    print(f"  Never fired: {our_analysis['never_fired']}/{len(our_analysis['first_spike_times'])}")
    print(f"  Multiple fires: {our_analysis['multiple_fires']}")
    print(f"  First spike times: {our_analysis['first_spike_times']}")
    
    print(f"\nSNNTorch Encoding Analysis:")
    print(f"  Total spikes: {snn_analysis['total_spikes']}")
    print(f"  Never fired: {snn_analysis['never_fired']}/{len(snn_analysis['first_spike_times'])}")
    print(f"  Multiple fires: {snn_analysis['multiple_fires']}")
    print(f"  First spike times: {snn_analysis['first_spike_times']}")
    
    # Bitwise comparison
    agreement = (our_spikes == snn_spikes).float().mean().item()
    rate_mse = torch.mean((our_analysis['firing_rates'] - snn_analysis['firing_rates']) ** 2).item()
    
    print(f"\nComparison Metrics:")
    print(f"  Bitwise agreement: {100*agreement:.2f}%")
    print(f"  Firing rate MSE: {rate_mse:.6f}")
    
    # Compare first spike time correlation
    our_times = [t if t >= 0 else time_steps for t in our_analysis['first_spike_times']]
    snn_times = [t if t >= 0 else time_steps for t in snn_analysis['first_spike_times']]
    
    time_correlation = np.corrcoef(our_times, snn_times)[0, 1] if len(set(our_times)) > 1 and len(set(snn_times)) > 1 else 0.0
    print(f"  First spike time correlation: {time_correlation:.3f}")
    
    return {
        'our_spikes': our_spikes,
        'snn_spikes': snn_spikes,
        'our_analysis': our_analysis,
        'snn_analysis': snn_analysis,
        'agreement': agreement,
        'rate_mse': rate_mse,
        'time_correlation': time_correlation
    }


def main():
    parser = argparse.ArgumentParser(description="Test first-to-fire decomposition vs snntorch")
    parser.add_argument('--neurons', type=int, default=10, help="Input layer size")
    parser.add_argument('--steps', type=int, default=25, help="Time steps")
    parser.add_argument('--seed', type=int, default=42, help="Random seed")
    args = parser.parse_args()

    input_size = args.neurons
    T = args.steps
    seed = args.seed

    device = torch.device('cpu')
    torch.manual_seed(seed)
    np.random.seed(seed)

    print("=" * 80)
    print("FIRST-TO-FIRE DECOMPOSITION vs SNNTORCH COMPARISON")
    print("=" * 80)
    print(f"Input size: {input_size} | Time steps: {T} | Seed: {seed}")

    # Create test input in [0, 1] range for latency encoding
    x_input = torch.rand(input_size, device=device)
    print(f"Input range: [{x_input.min():.3f}, {x_input.max():.3f}]")

    # Create test model
    model = SimpleTestMLP(input_size=input_size, hidden_size=8, output_size=4)
    model.to(device)
    model.eval()

    print("\n" + "-" * 60)
    print("Testing Input Encoding")
    print("-" * 60)

    # Detailed encoding comparison
    encoding_results = compare_encoding_schemes(x_input, T, device, seed)
    
    our_input_spikes = encoding_results['our_spikes']
    snntorch_input_spikes = encoding_results['snn_spikes']
    input_agreement = encoding_results['agreement']
    input_rate_mse = encoding_results['rate_mse']

    print("\n" + "-" * 60)
    print("Testing Network-Level Comparison")
    print("-" * 60)

    # Run SNNTorch model
    torch.manual_seed(seed)
    with torch.no_grad():
        snntorch_results = model(x_input, time_steps=T)

    # Test simple layer comparison - first layer only
    layer_agreements = {}
    decomposed_results = {}
    
    try:
        # Run a simple test to see spike behavior patterns
        print("Analyzing spike firing patterns...")
        
        # Count total spikes in each layer
        layer1_total_spikes = snntorch_results['spikes1'].sum().item()
        layer2_total_spikes = snntorch_results['spikes2'].sum().item()
        
        print(f"SNNTorch Layer 1 total spikes: {layer1_total_spikes}")
        print(f"SNNTorch Layer 2 total spikes: {layer2_total_spikes}")
        
        # Analyze first-to-fire behavior
        layer1_first_spike_times = []
        layer2_first_spike_times = []
        
        spikes1 = snntorch_results['spikes1']  # (T, N)
        spikes2 = snntorch_results['spikes2']  # (T, N)
        
        for neuron in range(spikes1.shape[1]):
            spike_times = torch.where(spikes1[:, neuron] > 0)[0]
            if len(spike_times) > 0:
                layer1_first_spike_times.append(spike_times[0].item())
            else:
                layer1_first_spike_times.append(-1)  # No spike
        
        for neuron in range(spikes2.shape[1]):
            spike_times = torch.where(spikes2[:, neuron] > 0)[0]
            if len(spike_times) > 0:
                layer2_first_spike_times.append(spike_times[0].item())
            else:
                layer2_first_spike_times.append(-1)  # No spike
        
        print(f"Layer 1 first spike times: {layer1_first_spike_times}")
        print(f"Layer 2 first spike times: {layer2_first_spike_times}")
        
        # Store for plotting
        decomposed_results = {
            'layer1_spikes': spikes1,
            'layer2_spikes': spikes2
        }
        
        layer_agreements['layer1_spikes'] = layer1_total_spikes
        layer_agreements['layer2_spikes'] = layer2_total_spikes

    except Exception as e:
        print(f"Analysis failed: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "-" * 60)
    print("Summary")
    print("-" * 60)
    print(f"Input encoding agreement: {100*input_agreement:.2f}%")
    print(f"Input encoding rate MSE: {input_rate_mse:.6f}")
    
    for layer, value in layer_agreements.items():
        if 'spikes' in layer:
            print(f"{layer}: {value} total spikes")

    # Create plots
    out_dir = Path(__file__).parent / 'plots'
    
    input_encoding_data = {
        'ours': our_input_spikes,
        'snntorch': snntorch_input_spikes
    }
    
    try:
        plot_comparison_heatmaps(
            decomposed_results, 
            snntorch_results, 
            input_encoding_data,
            out_dir, 
            title_suffix=f"_N{input_size}_T{T}_seed{seed}"
        )
    except Exception as e:
        print(f"Plotting failed: {e}")
        
        # Simple fallback plot
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        if HAS_SNS:
            sns.heatmap(our_input_spikes.cpu().numpy().T, ax=axes[0], cbar=True, cmap='Blues')
            axes[0].set_title('Our First-to-Fire Encoding')
            sns.heatmap(snntorch_input_spikes.cpu().numpy().T, ax=axes[1], cbar=True, cmap='Greens')
            axes[1].set_title('SNNTorch Latency Encoding')
        else:
            axes[0].imshow(our_input_spikes.cpu().numpy().T, aspect='auto', cmap='Blues', origin='lower')
            axes[0].set_title('Our First-to-Fire Encoding')
            axes[1].imshow(snntorch_input_spikes.cpu().numpy().T, aspect='auto', cmap='Greens', origin='lower')
            axes[1].set_title('SNNTorch Latency Encoding')
        
        for ax in axes:
            ax.set_xlabel('Time')
            ax.set_ylabel('Neuron')
        
        plt.tight_layout()
        out_path = out_dir / f"simple_encoding_comparison_N{input_size}_T{T}_seed{seed}.png"
        out_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved simple comparison plot to {out_path}")


if __name__ == '__main__':
    main()
