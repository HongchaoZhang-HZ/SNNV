"""
Test that input encoding with Minkowski sum matches explicit enumeration.
"""
import torch
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.snn_decomp.sets import Star
from src.snn_decomp.sets.vertex_enum import enumerate_star_predicate_vertices

# Import encode_first_to_fire from the demo file
import importlib.util
spec = importlib.util.spec_from_file_location("ftf_demo", Path(__file__).parent / "ftf_star_rep_symb_demo.py")
ftf_demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ftf_demo)
encode_first_to_fire = ftf_demo.encode_first_to_fire


def find_spike_time_range(input_star, num_timesteps):
    """
    Find the range of spike times for the input Star.

    Returns:
        (min_times, max_times) - arrays of min/max spike time per neuron
    """
    # Enumerate vertices to find min/max spike times
    vertices_alpha = enumerate_star_predicate_vertices(input_star)

    min_times = np.full(input_star.dim, num_timesteps, dtype=int)
    max_times = np.zeros(input_star.dim, dtype=int)

    for alpha in vertices_alpha:
        # Evaluate x at this vertex
        x = input_star.V[:, 0].copy()
        for j in range(len(alpha)):
            x += input_star.V[:, j + 1] * alpha[j]

        # Encode to get spike times
        x_tensor = torch.from_numpy(x).float().unsqueeze(0)
        encoded = encode_first_to_fire(x_tensor, num_steps=num_timesteps)

        for neuron in range(input_star.dim):
            spikes = torch.where(encoded[0, neuron, :] > 0)[0]
            if len(spikes) > 0:
                spike_time = int(spikes[0])
                min_times[neuron] = min(min_times[neuron], spike_time)
                max_times[neuron] = max(max_times[neuron], spike_time)

    return min_times, max_times


def explicit_enumeration(input_star, num_timesteps):
    """
    Explicitly enumerate all vertices and their encoded spike trains.

    Returns:
        Dict mapping spike_time_tuple -> list of (alpha_vertex, spike_train)
    """
    vertices_alpha = enumerate_star_predicate_vertices(input_star)

    spike_time_to_data = {}

    for alpha in vertices_alpha:
        # Evaluate x at this vertex
        x = input_star.V[:, 0].copy()
        for j in range(len(alpha)):
            x += input_star.V[:, j + 1] * alpha[j]

        # Encode to get spike train
        x_tensor = torch.from_numpy(x).float().unsqueeze(0)
        encoded = encode_first_to_fire(x_tensor, num_steps=num_timesteps)

        # Get spike times
        spike_times = []
        for neuron in range(input_star.dim):
            spikes = torch.where(encoded[0, neuron, :] > 0)[0]
            if len(spikes) > 0:
                spike_times.append(int(spikes[0]))
            else:
                spike_times.append(None)

        spike_time_tuple = tuple(spike_times)

        if spike_time_tuple not in spike_time_to_data:
            spike_time_to_data[spike_time_tuple] = []

        spike_time_to_data[spike_time_tuple].append({
            'alpha': alpha,
            'x': x,
            'spike_train': encoded[0].numpy()
        })

    return spike_time_to_data


def enumerate_all_spike_time_combinations(min_times, max_times):
    """
    Enumerate all integer combinations of spike times.

    Returns:
        List of spike time tuples
    """
    from itertools import product

    ranges = [range(min_t, max_t + 1) for min_t, max_t in zip(min_times, max_times)]
    return list(product(*ranges))


def main():
    print("=" * 70)
    print("TEST: Input Encoding with Minkowski Sum")
    print("=" * 70)

    # Create input Star (2D box)
    anchor = np.array([0.0, 0.0])
    epsilon = 0.25

    # Create Star manually: center at anchor, box with half-width epsilon
    dim = 2
    V = np.zeros((dim, dim + 1))
    V[:, 0] = anchor  # center
    for i in range(dim):
        V[i, i + 1] = epsilon  # generators (half-widths)

    C = np.vstack([np.eye(dim), -np.eye(dim)])
    d = np.ones(2 * dim)

    input_star = Star(
        V=V,
        C=C,
        d=d,
        pred_lb=-np.ones(dim),
        pred_ub=np.ones(dim)
    )
    num_timesteps = 25

    print(f"\nInput Star:")
    print(f"  Dimension: {input_star.dim}")
    print(f"  Bounds: [{input_star.state_lb}, {input_star.state_ub}]")

    # Step 1: Find spike time range
    print(f"\n" + "=" * 70)
    print("STEP 1: Find spike time range")
    print("=" * 70)

    min_times, max_times = find_spike_time_range(input_star, num_timesteps)

    print(f"\nSpike time ranges:")
    for neuron in range(input_star.dim):
        print(f"  Neuron {neuron}: [{min_times[neuron]}, {max_times[neuron]}]")

    # Step 2: Enumerate all spike time combinations
    print(f"\n" + "=" * 70)
    print("STEP 2: Enumerate all integer spike time combinations")
    print("=" * 70)

    all_combinations = enumerate_all_spike_time_combinations(min_times, max_times)
    print(f"\nTotal combinations: {len(all_combinations)}")
    print(f"Combinations: {all_combinations}")

    # Step 3: Explicit vertex enumeration
    print(f"\n" + "=" * 70)
    print("STEP 3: Explicit vertex enumeration")
    print("=" * 70)

    explicit_data = explicit_enumeration(input_star, num_timesteps)

    print(f"\nUnique spike time patterns found: {len(explicit_data)}")
    for spike_times, data_list in explicit_data.items():
        print(f"  Pattern {spike_times}: {len(data_list)} vertices")
        for data in data_list:
            print(f"    α={data['alpha']}, x={data['x']}")

    # Step 4: Verify coverage
    print(f"\n" + "=" * 70)
    print("STEP 4: Verify coverage")
    print("=" * 70)

    missing_combinations = []
    for combo in all_combinations:
        if combo not in explicit_data:
            missing_combinations.append(combo)

    if len(missing_combinations) == 0:
        print(f"\n✅ All {len(all_combinations)} spike time combinations are covered by explicit vertices")
    else:
        print(f"\n❌ Missing {len(missing_combinations)} combinations:")
        for combo in missing_combinations:
            print(f"  {combo}")

    # Step 5: Check if patterns are well-separated
    print(f"\n" + "=" * 70)
    print("STEP 5: Analyze pattern separation")
    print("=" * 70)

    print(f"\nPattern analysis:")
    for spike_times, data_list in sorted(explicit_data.items()):
        x_values = [data['x'] for data in data_list]
        x_min = np.min(x_values, axis=0)
        x_max = np.max(x_values, axis=0)
        print(f"  Pattern {spike_times}:")
        print(f"    Input range: [{x_min}, {x_max}]")
        print(f"    Vertices: {[data['alpha'].tolist() for data in data_list]}")

    print(f"\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Unique patterns (explicit): {len(explicit_data)}")
    print(f"  Total combinations (integer): {len(all_combinations)}")
    print(f"  Coverage: {len(explicit_data) == len(all_combinations)}")


if __name__ == "__main__":
    main()
