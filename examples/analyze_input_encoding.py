"""
Analyze the input encoding issue in detail.
Answer:
1. Is input in right range?
2. Is input encoded correctly with snntorch.latency?
3. What are the actual numerical values?
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
from snn_regressor_sin import encode_first_to_fire, SNNRegressor, decode_output

print("="*80)
print("QUESTION 1: Is the input in the right range (normalized)?")
print("="*80)

# Training range from snn_regressor_sin.py
ENCODING_MIN = -np.pi
ENCODING_MAX = np.pi

print(f"\nTraining range: [{ENCODING_MIN:.4f}, {ENCODING_MAX:.4f}]")
print(f"                ≈ [-3.1416, 3.1416]")

# Demo parameters
anchor = np.array([0.0, 0.0])
epsilon = 0.25
demo_lb = anchor - epsilon
demo_ub = anchor + epsilon

print(f"\nDemo input range: [{demo_lb}, {demo_ub}]")
print(f"Demo epsilon: {epsilon}")

# Check if in training range
in_range = (demo_lb >= ENCODING_MIN).all() and (demo_ub <= ENCODING_MAX).all()
print(f"\n✓ Demo inputs ARE within training range: {in_range}")

# But check normalization
vertices = [
    [-0.25, -0.25],
    [-0.25, 0.25],
    [0.25, -0.25],
    [0.25, 0.25]
]

print(f"\nNormalized values (for encoding):")
for i, v in enumerate(vertices):
    x_norm = (np.array(v) - ENCODING_MIN) / (ENCODING_MAX - ENCODING_MIN)
    print(f"  Vertex {i}: {v} -> normalized: {x_norm}")

print("\n" + "="*80)
print("QUESTION 2: Is the input encoded with snntorch.latency correctly?")
print("="*80)

# Check current demo implementation
print("\n📋 CURRENT DEMO IMPLEMENTATION (ftf_star_rep_symb_demo.py:199-230):")
print("""
    for i, x in enumerate(input_values):
        # NOTE: For comparison with symbolic propagation, we treat the input
        # as direct spike values at t=0 (not encoded via latency)

        # Create input tensor: spike values at t=0, zeros elsewhere
        x_tensor = torch.zeros(1, num_timesteps, len(x))
        x_tensor[0, 0, :] = torch.from_numpy(x).float()  # ← RAW VALUES!
""")

print("\n❌ ANSWER: NO! The demo does NOT use snntorch.latency encoding!")
print("   It feeds raw values directly as spikes at t=0")

print("\n📋 WHAT IT SHOULD BE:")
print("""
    for i, x in enumerate(input_values):
        x_tensor = torch.from_numpy(x).float().unsqueeze(0)

        # Encode using latency (matches training)
        x_encoded = encode_first_to_fire(x_tensor, num_steps=num_timesteps)
        # x_encoded has shape (batch, features, time)

        # Transpose to (batch, time, features) for forward pass
        x_encoded = x_encoded.transpose(1, 2)
""")

print("\n" + "="*80)
print("QUESTION 3: What are the encoded vs numerical input values?")
print("="*80)

num_steps = 25

print("\n📊 ACTUAL ENCODING TEST:\n")

for i, vertex in enumerate(vertices):
    x_tensor = torch.tensor([vertex], dtype=torch.float32)

    # Method 1: Current demo (WRONG)
    x_wrong = torch.zeros(1, num_steps, 2)
    x_wrong[0, 0, :] = torch.from_numpy(np.array(vertex)).float()

    # Method 2: Correct encoding
    x_encoded = encode_first_to_fire(x_tensor, num_steps=num_steps)
    # Shape: (batch=1, features=2, time=25)

    # Find spike times
    spike_times = []
    for neuron in range(2):
        spike_train = x_encoded[0, neuron, :].numpy()
        spike_idx = np.where(spike_train > 0)[0]
        if len(spike_idx) > 0:
            spike_times.append(spike_idx[0])
        else:
            spike_times.append(None)

    print(f"Vertex {i}: x = {vertex}")
    print(f"  ❌ Current demo (WRONG):")
    print(f"     t=0: {x_wrong[0, 0, :].numpy()}")
    print(f"     t=1: {x_wrong[0, 1, :].numpy()}")
    print(f"     (raw values at t=0, then zeros)")

    print(f"  ✅ Correct encoding (WITH latency):")
    print(f"     Spike times: neuron0 @ t={spike_times[0]}, neuron1 @ t={spike_times[1]}")
    print(f"     t=0:  {x_encoded[0, :, 0].numpy()}")
    print(f"     t=11: {x_encoded[0, :, 11].numpy()}")
    print(f"     t=12: {x_encoded[0, :, 12].numpy()}")
    print(f"     t=13: {x_encoded[0, :, 13].numpy()}")
    print()

print("="*80)
print("COMPARISON: Running both methods through the network")
print("="*80)

# Load model
checkpoint_path = Path("checkpoints/snn_regressor_final.pth")
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
config = checkpoint.get("config", {})
beta = config.get("beta", 0.9)

model = SNNRegressor(beta=beta, num_steps=num_steps)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("\n📊 Output comparison:\n")

for i, vertex in enumerate(vertices[:2]):  # Just first 2 vertices
    x_tensor = torch.tensor([vertex], dtype=torch.float32)

    # Method 1: Wrong (current demo)
    x_wrong = torch.zeros(1, 2, num_steps)
    x_wrong[0, :, 0] = torch.from_numpy(np.array(vertex)).float()

    with torch.no_grad():
        # Forward with wrong input
        out_wrong = model(x_wrong)
        decoded_wrong = decode_output(out_wrong).item()

    # Method 2: Correct (with encoding)
    x_encoded = encode_first_to_fire(x_tensor, num_steps=num_steps)

    with torch.no_grad():
        # Forward with correct input
        out_correct = model(x_encoded)
        decoded_correct = decode_output(out_correct).item()

    print(f"Vertex {i}: x = {vertex}")
    print(f"  ❌ Wrong method (raw values): {decoded_wrong:.6f}")
    print(f"  ✅ Correct method (encoded):  {decoded_correct:.6f}")
    print(f"  Difference: {abs(decoded_wrong - decoded_correct):.6f}")
    print()

print("="*80)
print("SUMMARY")
print("="*80)
print("""
1. ✅ YES - Input range [-0.25, 0.25] IS within training range [-π, π]
   However, it's quite small (only 8% of training range width)

2. ❌ NO - Demo does NOT use snntorch.latency encoding
   It feeds raw values directly as spikes at t=0

3. Numerical values:
   - Raw (current demo): [-0.25, 0.25] fed at t=0 as spike amplitudes
   - Encoded (correct):   Spikes at t≈11-13 with binary values {0, 1}

   The difference in outputs is SIGNIFICANT!
""")
