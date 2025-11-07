"""
Debug: Check if spike patterns are being recorded correctly.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch

from src.snn_decomp.SpikingPattern import SpikingPattern
from snn_regressor_sin import encode_first_to_fire


def main():
    num_steps = 25

    # Test vertices
    vertices = [
        np.array([-0.25, -0.25]),  # spike times (13, 13)
        np.array([-0.25, 0.25]),   # spike times (13, 11)
    ]

    print("=" * 80)
    print("DEBUGGING SPIKE PATTERN RECORDING")
    print("=" * 80)

    for i, vertex in enumerate(vertices):
        print(f"\n{'─' * 80}")
        print(f"Vertex {i}: {vertex}")

        # Encode
        x_tensor = torch.from_numpy(vertex).float().unsqueeze(0)
        encoded = encode_first_to_fire(x_tensor, num_steps=num_steps)

        print(f"\nEncoded shape: {encoded.shape} (batch, neurons, time)")

        # Show spike times
        spike_times = []
        for neuron_idx in range(encoded.shape[1]):
            spike_t = encoded[0, neuron_idx, :].argmax().item()
            spike_times.append(spike_t)
            print(f"  Neuron {neuron_idx}: spikes at t={spike_t}")

        # Show spike pattern as matrix
        print(f"\nSpike pattern (neurons × time):")
        spike_matrix = encoded.squeeze(0)  # (neurons, time)
        print(f"  Shape: {spike_matrix.shape}")
        print(f"  Total spikes: {spike_matrix.sum().item()}")

        # Show which timesteps have spikes
        print(f"\n  Timesteps with spikes:")
        for t in range(num_steps):
            spikes_t = spike_matrix[:, t]
            if spikes_t.sum() > 0:
                print(f"    t={t}: {spikes_t.numpy()}")

        # Create SpikingPattern
        spike_pattern_bool = spike_matrix.bool()  # (neurons, time)
        spike_pattern = SpikingPattern(num_steps, spike_matrix.shape[0], device="cpu")

        print(f"\n  Recording spikes into SpikingPattern...")
        print(f"  Input shape to record_spikes: {spike_pattern_bool.T.shape} (time, neurons)")

        spike_pattern.record_spikes(spike_pattern_bool.T)  # Transpose to (time, neurons)

        # Verify recording
        print(f"\n  Verifying recorded pattern:")
        total_recorded = 0
        for t in range(num_steps):
            spikes_t = spike_pattern.get_spikes(t)
            if spikes_t.sum() > 0:
                total_recorded += spikes_t.sum().item()
                print(f"    t={t}: {spikes_t.numpy()}")

        print(f"\n  Total spikes recorded: {total_recorded}")
        print(f"  Expected: {spike_matrix.sum().item()}")

        if abs(total_recorded - spike_matrix.sum().item()) < 0.01:
            print(f"  ✓ Recording correct")
        else:
            print(f"  ✗ Recording MISMATCH!")

    print("\n" + "=" * 80)
    print("MANUAL COMPUTATION OF CUMULATIVE EFFECTIVE SYNAPSE")
    print("=" * 80)

    # Load fc1 weights and bias
    checkpoint_path = Path("../checkpoints/snn_regressor_final.pth")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    from snn_regressor_sin import SNNRegressor
    model = SNNRegressor(beta=0.95, num_steps=25)
    model.load_state_dict(checkpoint["model_state_dict"])

    W = model.fc1.weight.detach().numpy()  # (32, 2)
    b = model.fc1.bias.detach().numpy()    # (32,)

    print(f"\nWeights W: {W.shape}")
    print(f"Bias b: {b.shape}")
    print(f"Bias first 5 values: {b[:5]}")
    print(f"Bias norm: {np.linalg.norm(b):.6f}")

    for i, vertex in enumerate(vertices):
        print(f"\n{'─' * 80}")
        print(f"Vertex {i}: {vertex}")

        # Encode
        x_tensor = torch.from_numpy(vertex).float().unsqueeze(0)
        encoded = encode_first_to_fire(x_tensor, num_steps=num_steps)
        spike_matrix = encoded.squeeze(0).numpy()  # (neurons, time)

        # Get spike times
        spike_times = tuple(
            int(encoded[0, neuron, :].argmax().item())
            for neuron in range(encoded.shape[1])
        )
        print(f"  Spike times: {spike_times}")

        # Manual computation
        cumulative = np.zeros(W.shape[0])
        bias_added_count = 0

        for t in range(num_steps):
            spikes_t = spike_matrix[:, t]
            if spikes_t.sum() > 0:
                print(f"  t={t}: spikes={spikes_t}, W @ spikes + b")
                current = W @ spikes_t + b
                cumulative += current
                bias_added_count += 1
                print(f"    Added bias (count={bias_added_count})")

        print(f"\n  Final cumulative:")
        print(f"    Mean: {cumulative.mean():.6f}")
        print(f"    First 5 values: {cumulative[:5]}")
        print(f"    Bias was added {bias_added_count} times")


if __name__ == "__main__":
    main()
