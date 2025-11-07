"""
Test script: Verify cumulative effective synapse computation.

This tests the new compute_cumulative_effective_synapse() method
to confirm that the 4 input spike patterns produce DIFFERENT
cumulative effective synapses after fc1.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch

from src.snn_decomp.EffectiveSynapses import EffectiveSynapses
from src.snn_decomp.SpikingPattern import SpikingPattern
from snn_regressor_sin import SNNRegressor, encode_first_to_fire


def main():
    print("=" * 80)
    print("TESTING CUMULATIVE EFFECTIVE SYNAPSE COMPUTATION")
    print("=" * 80)

    # Load model
    checkpoint_path = Path("../checkpoints/snn_regressor_final.pth")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    beta = config.get("beta", 0.9)
    num_steps = config.get("num_steps", 25)

    model = SNNRegressor(beta=beta, num_steps=num_steps)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"\nModel loaded: {num_steps} timesteps, beta={beta:.3f}")
    print(f"fc1 weights: {model.fc1.weight.shape}")
    print(f"fc1 bias: {model.fc1.bias.shape}")

    # Define 4 input vertices
    vertices = [
        np.array([-0.25, -0.25]),
        np.array([-0.25, 0.25]),
        np.array([0.25, -0.25]),
        np.array([0.25, 0.25]),
    ]

    print("\n" + "=" * 80)
    print("COMPUTING CUMULATIVE EFFECTIVE SYNAPSES FOR 4 VERTICES")
    print("=" * 80)

    results = []

    for i, vertex in enumerate(vertices):
        print(f"\n{'─' * 80}")
        print(f"Vertex {i}: {vertex}")

        # Encode input
        x_tensor = torch.from_numpy(vertex).float().unsqueeze(0)
        encoded = encode_first_to_fire(x_tensor, num_steps=num_steps)

        # Get spike times
        spike_times = tuple(
            int(encoded[0, neuron, :].argmax().item())
            for neuron in range(encoded.shape[1])
        )
        print(f"  Spike times: {spike_times}")

        # Create SpikingPattern
        spike_pattern_bool = encoded.squeeze(0).bool()  # (neurons, time)
        spike_pattern = SpikingPattern(num_steps, encoded.shape[1], device="cpu")
        spike_pattern.record_spikes(spike_pattern_bool.T)  # Transpose to (time, neurons)

        # Create EffectiveSynapses
        eff_syn = EffectiveSynapses(
            weights=model.fc1.weight,
            presynaptic_pattern=spike_pattern,
            layer_type="linear",
            bias=model.fc1.bias,
        )

        # Compute cumulative effective synapse
        cumulative = eff_syn.compute_cumulative_effective_synapse()

        print(f"  Cumulative effective synapse:")
        print(f"    Mean: {cumulative.mean().item():.6f}")
        print(f"    Std: {cumulative.std().item():.6f}")
        print(f"    Range: [{cumulative.min().item():.6f}, {cumulative.max().item():.6f}]")
        print(f"    First 5 values: {cumulative[:5].detach().numpy()}")
        print(f"    Norm: {torch.linalg.norm(cumulative).item():.6f}")

        results.append({
            "vertex": vertex,
            "spike_times": spike_times,
            "cumulative": cumulative.detach().numpy(),
        })

    print("\n" + "=" * 80)
    print("COMPARISON ANALYSIS")
    print("=" * 80)

    # Compare all pairs
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            cum_i = results[i]["cumulative"]
            cum_j = results[j]["cumulative"]
            diff = np.abs(cum_i - cum_j)
            max_diff = diff.max()
            mean_diff = diff.mean()

            print(f"\nVertex {i} vs Vertex {j}:")
            print(f"  Max absolute difference: {max_diff:.6f}")
            print(f"  Mean absolute difference: {mean_diff:.6f}")
            if max_diff < 1e-6:
                print(f"  ✗ IDENTICAL (within numerical precision)")
            else:
                print(f"  ✓ DIFFERENT")

    print("\n" + "=" * 80)
    print("CONCLUSION")
    print("=" * 80)

    # Check if all are identical
    all_identical = True
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            cum_i = results[i]["cumulative"]
            cum_j = results[j]["cumulative"]
            if np.abs(cum_i - cum_j).max() > 1e-6:
                all_identical = False
                break
        if not all_identical:
            break

    if all_identical:
        print("\n❌ BUG CONFIRMED: All 4 vertices produce IDENTICAL cumulative effective synapses")
        print("   This explains why symbolic case splitting collapses to 1 region.")
        print("   The LIF layer cannot distinguish between the 4 input patterns.")
    else:
        print("\n✅ CORRECT: Vertices produce DIFFERENT cumulative effective synapses")
        print("   The issue must be elsewhere (e.g., in how symbolic propagation handles cases).")

    print("\nDEBUGGING HINT:")
    print("  Check if spike patterns are being created correctly.")
    print("  Verify that bias is added at each spiking timestep.")
    print("  Expected: Patterns with 2 separate spike times should have 2×bias added.")


if __name__ == "__main__":
    main()
