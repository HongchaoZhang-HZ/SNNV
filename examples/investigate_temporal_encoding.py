"""
Investigate how to translate input Star to temporal spike representation.

The key insight:
- Input Star represents raw values x ∈ [-π, π]
- These need to be converted to TEMPORAL spike patterns across t=0..T-1
- For latency encoding: spike_time(x) = (1 - normalize(x)) * (T-1)

This script explores how to represent spike times symbolically as a function of
the Star's predicate variables α.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
from snn_regressor_sin import encode_first_to_fire
from src.snn_decomp.sets.star import Star
from src.snn_decomp.sets.vertex_enum import enumerate_star_predicate_vertices
from src.snn_decomp.sets.temporal_zono import TemporalZono


def print_header(text):
    print("\n" + "=" * 80)
    print(text)
    print("=" * 80)


def analyze_latency_encoding():
    """
    Analyze how latency encoding works for our input range.
    """
    print_header("LATENCY ENCODING ANALYSIS")

    # Encoding parameters (from snn_regressor_sin.py)
    ENCODING_MIN = -np.pi
    ENCODING_MAX = np.pi
    num_steps = 25

    print(f"\nEncoding parameters:")
    print(f"  Training range: [{ENCODING_MIN:.4f}, {ENCODING_MAX:.4f}]")
    print(f"  Num timesteps: {num_steps}")
    print(f"\nEncoding formula:")
    print(f"  x_norm = (x - {ENCODING_MIN:.4f}) / {ENCODING_MAX - ENCODING_MIN:.4f}")
    print(f"  spike_time = (1 - x_norm) * {num_steps - 1}")

    # Test vertices
    test_values = [-0.25, -0.1, 0.0, 0.1, 0.25]

    print(f"\n{'x':<8} {'x_norm':<10} {'spike_time':<12} {'spike_t (int)':<15}")
    print("-" * 50)

    for x in test_values:
        x_norm = (x - ENCODING_MIN) / (ENCODING_MAX - ENCODING_MIN)
        spike_time = (1 - x_norm) * (num_steps - 1)
        spike_t_int = int(np.round(spike_time))

        print(f"{x:<8.2f} {x_norm:<10.6f} {spike_time:<12.2f} {spike_t_int:<15d}")

    print("\n📊 Key observation:")
    print("   For small x near 0, all spike times are around t=12")
    print("   x=-0.25 → t=13, x=0.0 → t=12, x=0.25 → t=11")


def create_temporal_star_from_encoding(input_star, num_steps):
    """
    Convert an input Star (raw values) to a Temporal Star (spike times).

    This is the key transformation we need!

    Args:
        input_star: Star representing raw input values
        num_steps: Number of timesteps

    Returns:
        TemporalZono with spike patterns over time
    """
    print_header("CONVERTING INPUT STAR TO TEMPORAL SPIKE REPRESENTATION")

    ENCODING_MIN = -np.pi
    ENCODING_MAX = np.pi

    print(f"\nInput Star:")
    print(f"  Shape: {input_star.V.shape}")
    print(f"  Bounds: [{input_star.state_lb}, {input_star.state_ub}]")

    # Key challenge: For each neuron, spike time depends on input value
    # For a Star set: x = V[:, 0] + V[:, 1:] @ α
    # So: spike_time(α) = (1 - normalize(x(α))) * (T-1)

    # Strategy: Enumerate vertices and create cases for different spike patterns
    vertices_alpha = enumerate_star_predicate_vertices(input_star)

    print(f"\nEnumerating {len(vertices_alpha)} vertices to determine spike patterns...")

    # For each vertex, compute spike times
    spike_patterns = {}
    for i, alpha in enumerate(vertices_alpha):
        # Evaluate x at this vertex
        x = input_star.V[:, 0].copy()
        for j in range(len(alpha)):
            x += input_star.V[:, j + 1] * alpha[j]

        # Encode to get spike times
        x_tensor = torch.from_numpy(x).float().unsqueeze(0)
        encoded = encode_first_to_fire(x_tensor, num_steps=num_steps)

        # Find spike times for each neuron
        spike_times = []
        for neuron in range(encoded.shape[1]):
            spike_train = encoded[0, neuron, :].numpy()
            spike_idx = np.where(spike_train > 0)[0]
            if len(spike_idx) > 0:
                spike_times.append(spike_idx[0])
            else:
                spike_times.append(None)

        # Create a hashable key for this spike pattern
        pattern_key = tuple(spike_times)

        if pattern_key not in spike_patterns:
            spike_patterns[pattern_key] = {
                'vertices': [],
                'spike_times': spike_times,
                'encoded': encoded
            }

        spike_patterns[pattern_key]['vertices'].append((alpha, x))

        print(f"  Vertex {i}: x={x}, spike_times={spike_times}")

    print(f"\n✅ Found {len(spike_patterns)} unique spike-time patterns")

    for i, (pattern, data) in enumerate(spike_patterns.items()):
        print(f"\n  Pattern {i}: spike_times={data['spike_times']}")
        print(f"    Covers {len(data['vertices'])} vertices")

    # Create TemporalZono with cases for each spike pattern
    temporal_zono = TemporalZono(
        num_neurons=input_star.dim,
        num_timesteps=num_steps,
        is_symbolic=False  # Start with concrete spike times
    )

    # For each unique spike pattern, create a case
    for pattern_idx, (pattern_key, data) in enumerate(spike_patterns.items()):
        spike_times = data['spike_times']
        encoded = data['encoded']

        # Create Stars for each timestep representing this spike pattern
        for t in range(num_steps):
            # Get spikes at timestep t
            spikes_t = encoded[0, :, t].numpy()

            # Create a Star representing these spike values
            # For now, spikes are constant (0 or 1) within this pattern
            n_pred = input_star.V.shape[1] - 1
            V_spike = np.zeros((input_star.dim, n_pred + 1), dtype=np.float64)
            V_spike[:, 0] = spikes_t  # Center = spike values
            # Generators = 0 (spikes are constant in this pattern)

            spike_star = Star(
                V=V_spike,
                C=input_star.C,  # Use input constraints
                d=input_star.d,
                pred_lb=input_star.pred_lb,
                pred_ub=input_star.pred_ub
            )

            # Add as a case
            temporal_zono.add_case_at_time(t, spike_star)

    print(f"\n✅ Created TemporalZono:")
    print(f"   Total cases: {temporal_zono.total_cases()}")
    print(f"   Cases at t=0: {temporal_zono.num_cases_at_time(0)}")

    return temporal_zono, spike_patterns


def verify_temporal_star(temporal_zono, spike_patterns, num_steps):
    """
    Verify that the temporal star correctly represents the spike patterns.
    """
    print_header("VERIFICATION: Temporal Star Representation")

    print(f"\nTemporal Zono structure:")
    print(f"  Use case splitting: {temporal_zono.use_case_splitting}")
    print(f"  Num timesteps: {temporal_zono.num_timesteps}")

    # Show spike patterns at key timesteps
    for t in [0, 11, 12, 13, 14]:
        if t >= num_steps:
            continue

        cases_t = temporal_zono.get_cases_at_time(t)
        print(f"\n  t={t}: {len(cases_t)} cases")

        for case_idx, star in enumerate(cases_t[:3]):  # Show first 3
            spikes = star.V[:, 0]
            if np.any(spikes > 0):
                spike_neurons = np.where(spikes > 0)[0]
                print(f"    Case {case_idx}: Spikes at neurons {spike_neurons}")
            else:
                print(f"    Case {case_idx}: No spikes")


def main():
    # Create test input Star
    anchor = np.array([0.0, 0.0])
    epsilon = 0.25
    input_star = Star.from_bounds(anchor - epsilon, anchor + epsilon)

    num_steps = 25

    print_header("INVESTIGATING TEMPORAL ENCODING FOR SYMBOLIC PROPAGATION")
    print(f"\nGoal: Convert input Star (raw values) → Temporal Star (spike times)")
    print(f"\nInput Star:")
    print(f"  Anchor: {anchor}")
    print(f"  Epsilon: {epsilon}")
    print(f"  Bounds: [{anchor - epsilon}, {anchor + epsilon}]")

    # Analyze encoding
    analyze_latency_encoding()

    # Convert to temporal representation
    temporal_zono, spike_patterns = create_temporal_star_from_encoding(input_star, num_steps)

    # Verify
    verify_temporal_star(temporal_zono, spike_patterns, num_steps)

    print_header("SUMMARY")
    print("""
Key findings:

1. Input Star with 4 vertices produces 4 unique spike-time patterns
   - Each pattern has spikes at different timesteps (t=11-13)

2. We can represent this as a TemporalZono with CASES:
   - Each case represents one spike-time pattern
   - Each case has spike Stars at each timestep t

3. This is exactly what we need for symbolic propagation!
   - Instead of feeding raw values at t=0
   - Feed encoded spike patterns (as cases) across t=0..T-1

4. The symbolic propagation engine already supports cases
   - We just need to encode the INPUT before propagation
   - Then propagate the temporal cases through the network

NEXT STEP: Modify demo to encode input Star before symbolic propagation!
    """)


if __name__ == "__main__":
    main()
