"""
Test script to understand the input encoding mismatch.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
from snn_regressor_sin import encode_first_to_fire

print("="*70)
print("ENCODING INVESTIGATION")
print("="*70)

# Training range
ENCODING_MIN = -np.pi
ENCODING_MAX = np.pi
print(f"\nTraining input range: [{ENCODING_MIN:.4f}, {ENCODING_MAX:.4f}]")

# Demo input range
anchor = np.array([0.0, 0.0])
epsilon = 0.05
demo_range = [anchor - epsilon, anchor + epsilon]
print(f"Demo input range: [{demo_range[0]}, {demo_range[1]}]")

print("\n" + "="*70)
print("WHAT HAPPENS WITH LATENCY ENCODING?")
print("="*70)

# Test encoding for demo input vertices
vertices = [
    [-0.05, -0.05],
    [-0.05, 0.05],
    [0.05, -0.05],
    [0.05, 0.05]
]

num_steps = 25

for i, vertex in enumerate(vertices):
    x_tensor = torch.tensor([vertex], dtype=torch.float32)

    # Encode using latency
    encoded = encode_first_to_fire(x_tensor, num_steps=num_steps)

    print(f"\nVertex {i}: x={vertex}")
    print(f"  Encoded shape: {encoded.shape}")

    # encoded is (batch, features, time) based on the output
    # Find spike times for each neuron
    spike_times = []
    for neuron in range(min(2, encoded.shape[1])):
        spike_train = encoded[0, neuron, :].numpy() if encoded.ndim == 3 else encoded[neuron, :].numpy()
        spike_idx = np.where(spike_train > 0)[0]
        if len(spike_idx) > 0:
            spike_times.append(spike_idx[0])
        else:
            spike_times.append(None)

    print(f"  Spike times: {spike_times}")

    # Show first few timesteps
    if encoded.ndim == 3:
        print(f"  First 5 timesteps (neuron 0): {encoded[0, 0, :5].numpy()}")
        print(f"  First 5 timesteps (neuron 1): {encoded[0, 1, :5].numpy()}")

print("\n" + "="*70)
print("COMPARE: RAW INPUT vs ENCODED INPUT")
print("="*70)

print("\nCurrent demo approach (WRONG):")
print("  Input x=[-0.05, 0.05] fed directly as spike at t=0")
print("  fc1 receives: x_t = [-0.05, 0.05] at t=0, then [0, 0] for t>0")
print("  fc1 output: W @ [-0.05, 0.05]^T + b")

print("\nCorrect approach (WITH ENCODING):")
print("  Input x=[-0.05, 0.05] in range [-π, π]")
print("  Normalized: x_norm = (x - (-π)) / (2π) ≈ [0.492, 0.508]")
print("  Encoded as spike times: neuron 0 fires at t≈12, neuron 1 fires at t≈12")
print("  fc1 receives: spike trains over time, not raw values")

# Calculate what normalized values would be
for vertex in vertices:
    x_norm = (np.array(vertex) - ENCODING_MIN) / (ENCODING_MAX - ENCODING_MIN)
    # With linear=True in spikegen.latency, spike time = (1 - x_norm) * (num_steps - 1)
    spike_times_calc = (1 - x_norm) * (num_steps - 1)
    print(f"\n  x={vertex}")
    print(f"    x_norm={x_norm}")
    print(f"    Calculated spike times: {spike_times_calc}")
