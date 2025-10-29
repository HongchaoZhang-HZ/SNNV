"""
Debug: Why do 4 encoded input cases collapse to 1 in LIF1?

We encode 4 unique spike-time patterns, but after fc1 (Linear layer),
lif1 finds only 1 unique spike pattern. This script investigates why.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
from snn_regressor_sin import SNNRegressor, encode_first_to_fire
from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.DecompositionEngine import DecompositionEngine
from src.snn_decomp.sets.star import Star
from src.snn_decomp.sets.vertex_enum import enumerate_star_predicate_vertices
from src.snn_decomp.sets.temporal_zono import TemporalZono


def print_header(text):
    print("\n" + "=" * 80)
    print(text)
    print("=" * 80)


def main():
    checkpoint_path = Path("checkpoints/snn_regressor_final.pth")
    num_steps = 25
    anchor = np.array([0.0, 0.0])
    epsilon = 0.25

    print_header("INVESTIGATING WHY 4 CASES COLLAPSE TO 1")

    # Load model
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    beta = config.get("beta", 0.9)

    model = SNNRegressor(beta=beta, num_steps=num_steps)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Create input Star
    input_star = Star.from_bounds(anchor - epsilon, anchor + epsilon)
    vertices_alpha = enumerate_star_predicate_vertices(input_star)

    print(f"\nInput Star: {len(vertices_alpha)} vertices")

    # Step 1: Show the 4 encoded spike patterns
    print_header("STEP 1: Encoded Spike Patterns")

    spike_patterns = {}
    for i, alpha in enumerate(vertices_alpha):
        x = input_star.V[:, 0].copy()
        for j in range(len(alpha)):
            x += input_star.V[:, j + 1] * alpha[j]

        x_tensor = torch.from_numpy(x).float().unsqueeze(0)
        encoded = encode_first_to_fire(x_tensor, num_steps=num_steps)

        spike_times = []
        for neuron in range(2):
            spike_train = encoded[0, neuron, :].numpy()
            spike_idx = np.where(spike_train > 0)[0]
            if len(spike_idx) > 0:
                spike_times.append(spike_idx[0])
            else:
                spike_times.append(None)

        spike_patterns[i] = {
            'x': x,
            'alpha': alpha,
            'spike_times': spike_times,
            'encoded': encoded
        }

        print(f"\nVertex {i}: x={x}, spike_times={spike_times}")

    # Step 2: Pass each encoded pattern through fc1 and accumulate
    print_header("STEP 2: FC1 Output (Effective Synapses)")

    W_fc1 = model.fc1.weight.data.cpu().numpy()
    b_fc1 = model.fc1.bias.data.cpu().numpy()

    print(f"\nfc1: {W_fc1.shape[1]} → {W_fc1.shape[0]}")

    effective_synapses = {}
    for i, data in spike_patterns.items():
        encoded = data['encoded']

        # Accumulate effective synapse over time
        cumulative = np.zeros(W_fc1.shape[0])

        for t in range(num_steps):
            spikes_t = encoded[0, :, t].numpy()
            # fc1 output at time t
            fc1_out_t = W_fc1 @ spikes_t + b_fc1
            cumulative += fc1_out_t

        effective_synapses[i] = cumulative

        print(f"\nVertex {i}: spike_times={data['spike_times']}")
        print(f"  Effective synapse (sum over time):")
        print(f"    Shape: {cumulative.shape}")
        print(f"    Range: [{cumulative.min():.4f}, {cumulative.max():.4f}]")
        print(f"    First 5 values: {cumulative[:5]}")

    # Step 3: Compare effective synapses
    print_header("STEP 3: Are Effective Synapses Different?")

    print(f"\nComparing all 4 effective synapses:")
    for i in range(len(spike_patterns)):
        for j in range(i + 1, len(spike_patterns)):
            diff = np.abs(effective_synapses[i] - effective_synapses[j])
            max_diff = diff.max()
            mean_diff = diff.mean()

            print(f"\nVertex {i} vs Vertex {j}:")
            print(f"  Max difference: {max_diff:.6f}")
            print(f"  Mean difference: {mean_diff:.6f}")
            print(f"  Are they identical? {max_diff < 1e-6}")

    # Step 4: Simulate LIF1 response to each effective synapse
    print_header("STEP 4: LIF1 Response to Effective Synapses")

    print(f"\nSimulating LIF1 with beta={beta:.4f}, threshold=1.0")

    for i, eff_syn in effective_synapses.items():
        # Simulate LIF response
        # Effective synapse is constant across time (like DC current)
        mem = 0.0
        spikes = []

        for t in range(num_steps):
            # LIF dynamics with constant input
            mem = beta * mem + eff_syn / num_steps  # Divide by num_steps to match actual implementation

            # Check for spikes
            spike_count = np.sum(mem >= 1.0)
            spikes.append(spike_count)

            # Reset spiking neurons
            mem = np.where(mem >= 1.0, 0.0, mem)

        total_spikes = sum(spikes)

        print(f"\nVertex {i}:")
        print(f"  Input: spike_times={spike_patterns[i]['spike_times']}")
        print(f"  Effective synapse range: [{eff_syn.min():.4f}, {eff_syn.max():.4f}]")
        print(f"  Total LIF1 spikes over {num_steps} timesteps: {total_spikes}")
        print(f"  Spikes per timestep (first 15): {spikes[:15]}")

    # Step 5: Explanation
    print_header("ANALYSIS")

    print("""
The issue:

1. We encode 4 different input patterns:
   - Pattern 0: both neurons spike at t=13
   - Pattern 1: neuron 0 @ t=13, neuron 1 @ t=11
   - Pattern 2: neuron 0 @ t=11, neuron 1 @ t=13
   - Pattern 3: both neurons spike at t=11

2. These go through fc1 (Linear layer), which computes:
   effective_synapse = sum_t (W @ spikes[t] + b)

3. The effective synapses should be DIFFERENT for each pattern,
   because the spike times are different.

4. If the effective synapses ARE identical (or nearly identical),
   then LIF1 will produce the same spike pattern for all 4 cases.

5. This would explain why "Found 1 unique spike pattern regions"!

Check the comparison above to see if effective synapses are identical.
    """)


if __name__ == "__main__":
    main()
