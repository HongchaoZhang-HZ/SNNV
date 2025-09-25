#!/usr/bin/env python3
"""
Test LIF Analysis Capabilities in DecompositionEngine and DecomposedLayer
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import torch.nn as nn
import snntorch as snn
import numpy as np
from pathlib import Path
import json

from snn_decomp.SNNContainter import SNNContainer
from snn_decomp.DecompositionEngine import DecompositionEngine

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 8)
        self.lif1 = snn.Leaky(beta=0.9, threshold=1.0)
        self.fc2 = nn.Linear(8, 2)

    def forward(self, x, time_steps=25):
        batch_mode = x.dim() > 1
        if not batch_mode:
            x = x.unsqueeze(0)

        spk_rec = []
        mem1 = self.lif1.init_leaky()
        if mem1.numel() == 0:
            mem1 = torch.zeros(8)

        has_fired = torch.zeros(8, dtype=torch.bool)

        for t in range(time_steps):
            cur1 = self.fc1(x)
            mem1 = torch.where(has_fired, mem1, 0.9 * mem1 + cur1)
            spk1 = (mem1 >= 1.0).float()
            spk1 = torch.where(has_fired, torch.zeros_like(spk1), spk1)
            has_fired = has_fired | (spk1 > 0)
            mem1 = mem1 - spk1 * 1.0
            out = self.fc2(spk1)
            spk_rec.append(out)

        avg_output = torch.stack(spk_rec).mean(dim=0)
        if not batch_mode:
            avg_output = avg_output.squeeze(0)
        return avg_output

def main():
    print("=" * 70)
    print("TESTING LIF ANALYSIS CAPABILITIES")
    print("=" * 70)

    # Load model
    model = SimpleMLP()
    checkpoint_path = Path(__file__).parent.parent / "checkpoints" / "simple_mlp_snn.pth"
    model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
    model.eval()

    # Create container and engine
    container = SNNContainer(model=model, time_steps=25, encoding_scheme='first-to-fire')
    engine = DecompositionEngine(container=container, time_steps=25, device=torch.device('cpu'))

    print(f"Model: {model}")
    print(f"Container layers: {container.layer_sequence}")
    print(f"LIF layers: {container.lif_indices}")

    # Test different inputs
    test_inputs = [
        torch.tensor([1.0, -0.5]),
        torch.tensor([-1.0, 1.5]),
        torch.tensor([0.0, 0.0]),
        torch.tensor([2.0, -2.0])
    ]

    print("\n" + "=" * 70)
    print("LIF ANALYSIS FOR DIFFERENT INPUTS")
    print("=" * 70)

    for i, test_input in enumerate(test_inputs):
        print(f"\nINPUT {i+1}: {test_input.numpy()}")
        print("-" * 50)

        # Decompose with membrane recording
        decomposed_layers = engine.decompose(test_input, record_membrane=True)

        # Get the LIF layer (layer 1)
        lif_layer = decomposed_layers[1]

        # Basic info
        print(f"Layer info: {lif_layer}")
        print(f"LIF dynamics: {lif_layer.lif_dynamics}")

        # Detailed LIF analysis
        analysis = lif_layer.analyze_lif_behavior()
        if analysis:
            print(f"Spiking Statistics:")
            for key, value in analysis['spiking_statistics'].items():
                print(f"  {key}: {value}")

            print(f"Temporal Analysis:")
            for key, value in analysis['temporal_analysis'].items():
                if key == 'spike_times':
                    print(f"  {key}: {value}")
                else:
                    print(f"  {key}: {value}")

            print(f"Firing Pattern: {lif_layer.get_firing_pattern_summary()}")

            # Time constants
            time_constants = lif_layer.get_lif_time_constants()
            print(f"Time Constants:")
            for key, value in time_constants.items():
                print(f"  {key}: {value:.4f}")

            # Membrane analysis (if available)
            if 'membrane_analysis' in analysis and analysis['membrane_analysis']:
                print(f"Membrane Analysis:")
                for key, value in analysis['membrane_analysis'].items():
                    print(f"  {key}: {value:.4f}")

    # Test engine-level analysis
    print("\n" + "=" * 70)
    print("ENGINE-LEVEL LIF ANALYSIS")
    print("=" * 70)

    # Analyze all inputs at once
    all_analyses = []
    for test_input in test_inputs:
        decomposed_layers = engine.decompose(test_input, record_membrane=True)
        lif_analysis = engine.analyze_lif_behavior()
        all_analyses.append(lif_analysis)

    # Summary statistics
    print(f"\nSUMMARY ACROSS {len(test_inputs)} INPUTS:")
    print("-" * 30)

    # Collect firing summaries
    firing_summaries = []
    spike_rates = []
    for test_input in test_inputs:
        decomposed_layers = engine.decompose(test_input, record_membrane=False)
        summaries = engine.get_lif_firing_summaries()
        firing_summaries.append(summaries[1] if 1 in summaries else "No firing")

        lif_layer = decomposed_layers[1]
        if lif_layer.spiking_pattern:
            spike_rates.append(lif_layer.spiking_pattern.get_spike_rate())
        else:
            spike_rates.append(0.0)

    print("Firing Patterns:")
    for i, summary in enumerate(firing_summaries):
        print(f"  Input {i+1}: {summary}")

    print(f"\nSpike Rate Statistics:")
    print(f"  Mean: {np.mean(spike_rates):.4f}")
    print(f"  Std:  {np.std(spike_rates):.4f}")
    print(f"  Min:  {np.min(spike_rates):.4f}")
    print(f"  Max:  {np.max(spike_rates):.4f}")

    # Time constants (should be same for all since same model)
    time_constants = engine.get_lif_time_constants()
    if 1 in time_constants:
        print(f"\nLIF Parameters (Layer 1):")
        for key, value in time_constants[1].items():
            print(f"  {key}: {value:.4f}")

    print("\n" + "=" * 70)
    print("LIF ANALYSIS COMPLETE")
    print("=" * 70)

if __name__ == "__main__":
    main()