"""
Debug: Trace through compute_cumulative_effective_synapse() method.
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
    num_steps = 25

    # Load model
    checkpoint_path = Path("../checkpoints/snn_regressor_final.pth")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = SNNRegressor(beta=0.95, num_steps=25)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Test vertex
    vertex = np.array([-0.25, 0.25])  # Should have spike times (13, 11)

    print("=" * 80)
    print(f"TRACING compute_cumulative_effective_synapse()")
    print("=" * 80)
    print(f"\nVertex: {vertex}")

    # Encode
    x_tensor = torch.from_numpy(vertex).float().unsqueeze(0)
    encoded = encode_first_to_fire(x_tensor, num_steps=num_steps)

    print(f"\nEncoded spike times:")
    for neuron_idx in range(encoded.shape[1]):
        spike_t = encoded[0, neuron_idx, :].argmax().item()
        print(f"  Neuron {neuron_idx}: t={spike_t}")

    # Create SpikingPattern
    spike_pattern_bool = encoded.squeeze(0).bool()  # (neurons, time)
    spike_pattern = SpikingPattern(num_steps, encoded.shape[1], device="cpu")
    spike_pattern.record_spikes(spike_pattern_bool.T)  # (time, neurons)

    # Create EffectiveSynapses
    eff_syn = EffectiveSynapses(
        weights=model.fc1.weight,
        presynaptic_pattern=spike_pattern,
        layer_type="linear",
        bias=model.fc1.bias,
    )

    print(f"\nManually tracing the method:")
    print(f"  eff_syn.T = {eff_syn.T}")
    print(f"  eff_syn.weights.shape = {eff_syn.weights.shape}")
    print(f"  eff_syn.bias.shape = {eff_syn.bias.shape}")

    cumulative = torch.zeros(
        eff_syn.weights.shape[0],
        dtype=eff_syn.weights.dtype,
        device=eff_syn.weights.device,
    )

    bias_count = 0
    spike_timesteps = []

    for t in range(eff_syn.T):
        spikes_t = eff_syn.presynaptic_pattern.get_spikes(t).float()

        if spikes_t.sum() > 0:
            spike_timesteps.append(t)
            print(f"  t={t}: spikes={spikes_t.numpy()}")

            current_t = torch.matmul(eff_syn.weights, spikes_t)
            if eff_syn.bias is not None:
                current_t = current_t + eff_syn.bias
                bias_count += 1

            cumulative += current_t

            print(f"    current_t mean: {current_t.mean().item():.6f}")
            print(f"    cumulative mean so far: {cumulative.mean().item():.6f}")

    print(f"\n  Spike timesteps: {spike_timesteps}")
    print(f"  Bias added {bias_count} times")

    print(f"\nFinal cumulative:")
    print(f"  Mean: {cumulative.mean().item():.6f}")
    print(f"  First 5 values: {cumulative[:5].detach().numpy()}")

    # Now call the actual method
    print(f"\n{'─' * 80}")
    print(f"Calling actual compute_cumulative_effective_synapse() method:")
    cumulative_method = eff_syn.compute_cumulative_effective_synapse()

    print(f"  Mean: {cumulative_method.mean().item():.6f}")
    print(f"  First 5 values: {cumulative_method[:5].detach().numpy()}")

    # Compare
    diff = torch.abs(cumulative - cumulative_method).max().item()
    print(f"\nMax difference: {diff:.10f}")

    if diff < 1e-6:
        print("✓ Method implementation matches manual trace")
    else:
        print("✗ Method implementation DIFFERS from manual trace!")


if __name__ == "__main__":
    main()
