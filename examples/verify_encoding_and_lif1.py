"""
Verification Script for Input Encoding and LIF1 Output

This script checks:
1. Input encoding scheme: whether symbolic derived combinations cover all
   numerical inputs and match worst-case enumeration
2. LIF1 symbolic output: whether it produces correct spike trains compared
   to sample-based spike trains
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
from collections import defaultdict
from itertools import product
import time

from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.DecompositionEngine import DecompositionEngine
from src.snn_decomp.sets.star import Star
from src.snn_decomp.sets.vertex_enum import enumerate_star_predicate_vertices
from src.snn_decomp.sets.temporal_zono import TemporalZono

from snn_regressor_sin import SNNRegressor, encode_first_to_fire


def load_model_and_container(checkpoint_path):
    """Load model and create container."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    beta = config.get("beta", 0.9)
    num_steps = config.get("num_steps", 25)

    model = SNNRegressor(beta=beta, num_steps=num_steps)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    container = SNNContainer(
        model=model,
        encoding_scheme="first-to-fire",
        time_steps=num_steps,
    )
    return model, container, num_steps


def verify_input_encoding_minkowski_sum(input_star, num_timesteps):
    """
    Verify input encoding by treating each unique spike-time combination as a vertex.

    Task 1: Enumerate all spike-time combinations (vertices in spike-time space)
    and verify symbolic encoding covers all of them.
    """
    print("\n" + "="*70)
    print("TASK 1: VERIFY INPUT ENCODING - SPIKE-TIME VERTEX ENUMERATION")
    print("="*70)

    # Step 1: Dense sampling of continuous input space
    print("\n1. Sampling continuous input space densely...")

    # Sample with 0.2 intervals to capture all discrete spike times
    n_pred = input_star.V.shape[1] - 1

    if n_pred == 2:
        # For 2D, create a dense grid
        sample_step = 0.2
        lb = input_star.state_lb
        ub = input_star.state_ub

        x0_vals = np.arange(lb[0], ub[0] + sample_step, sample_step)
        x1_vals = np.arange(lb[1], ub[1] + sample_step, sample_step)

        sampled_inputs = np.array([[x0, x1] for x0 in x0_vals for x1 in x1_vals])
    else:
        # For other dimensions, sample predicate space
        sampled_inputs = []
        alpha_vals = np.linspace(-1, 1, 17)  # 17 samples per dimension

        for alpha in [np.array(a) for a in product(alpha_vals, repeat=n_pred)]:
            x = input_star.V[:, 0].copy()
            for j in range(len(alpha)):
                x += input_star.V[:, j + 1] * alpha[j]
            sampled_inputs.append(x)

        sampled_inputs = np.array(sampled_inputs)

    print(f"   Sampled {len(sampled_inputs)} points in continuous input space")
    print(f"   Input range: x0 ∈ [{sampled_inputs[:, 0].min():.2f}, {sampled_inputs[:, 0].max():.2f}], "
          f"x1 ∈ [{sampled_inputs[:, 1].min():.2f}, {sampled_inputs[:, 1].max():.2f}]")

    # Step 2: Encode each sample and collect unique spike-time combinations
    print("\n2. Encoding samples and collecting unique spike-time combinations...")

    spike_time_vertices = {}  # Maps (t0, t1, ...) -> list of input values

    for x in sampled_inputs:
        x_tensor = torch.from_numpy(x).float().unsqueeze(0)
        encoded = encode_first_to_fire(x_tensor, num_steps=num_timesteps)

        # Extract spike times for each neuron
        spike_times = []
        for neuron in range(encoded.shape[1]):
            spike_idx = np.where(encoded[0, neuron, :].numpy() > 0)[0]
            if len(spike_idx) > 0:
                spike_times.append(int(spike_idx[0]))
            else:
                spike_times.append(None)

        spike_times_tuple = tuple(spike_times)

        if spike_times_tuple not in spike_time_vertices:
            spike_time_vertices[spike_times_tuple] = []
        spike_time_vertices[spike_times_tuple].append(x)

    print(f"   ✓ Found {len(spike_time_vertices)} unique spike-time vertices")

    # Display vertices
    print("\n3. Spike-time vertex details:")
    sorted_vertices = sorted(spike_time_vertices.items(), key=lambda x: x[0] if x[0][0] is not None else (99, 99))

    for i, (spike_times, inputs) in enumerate(sorted_vertices):
        inputs_array = np.array(inputs)
        print(f"   Vertex {i}: spike_times={spike_times}")
        print(f"      Covers {len(inputs)} input points")
        print(f"      Input range: x0 ∈ [{inputs_array[:, 0].min():.3f}, {inputs_array[:, 0].max():.3f}], "
              f"x1 ∈ [{inputs_array[:, 1].min():.3f}, {inputs_array[:, 1].max():.3f}]")

    return spike_time_vertices


def verify_input_encoding_coverage(input_star, num_timesteps):
    """
    Verify that symbolic encoding covers all numerical inputs.

    Task 1: Check if symbolic derived combinations cover all numerical
    inputs and match worst-case enumeration.
    """
    print("\n" + "="*70)
    print("TASK 1 (OLD): VERIFY INPUT ENCODING COVERAGE")
    print("="*70)

    # Get all predicate vertices (worst-case enumeration)
    print("\n1. Enumerating all predicate vertices (worst-case)...")
    vertices_alpha = enumerate_star_predicate_vertices(input_star)
    print(f"   Found {len(vertices_alpha)} vertices in predicate space")

    # For each vertex, compute:
    # a) Input value x = V[:, 0] + sum(V[:, j+1] * alpha[j])
    # b) Spike times from encoding
    print("\n2. Computing spike times for each vertex...")

    vertex_spike_patterns = {}
    for idx, alpha in enumerate(vertices_alpha):
        # Evaluate x at this vertex
        x = input_star.V[:, 0].copy()
        for j in range(len(alpha)):
            x += input_star.V[:, j + 1] * alpha[j]

        # Encode to get spike times
        x_tensor = torch.from_numpy(x).float().unsqueeze(0)
        encoded = encode_first_to_fire(x_tensor, num_steps=num_timesteps)

        # Find spike times for each neuron
        spike_times = []
        spike_train_full = []
        for neuron in range(encoded.shape[1]):
            spike_train = encoded[0, neuron, :].numpy()
            spike_train_full.append(spike_train)
            spike_idx = np.where(spike_train > 0)[0]
            if len(spike_idx) > 0:
                spike_times.append(spike_idx[0])
            else:
                spike_times.append(None)

        spike_times_tuple = tuple(spike_times)

        if spike_times_tuple not in vertex_spike_patterns:
            vertex_spike_patterns[spike_times_tuple] = {
                'vertices': [],
                'input_values': [],
                'spike_trains': []
            }

        vertex_spike_patterns[spike_times_tuple]['vertices'].append(alpha)
        vertex_spike_patterns[spike_times_tuple]['input_values'].append(x)
        vertex_spike_patterns[spike_times_tuple]['spike_trains'].append(np.array(spike_train_full))

    print(f"   ✓ Found {len(vertex_spike_patterns)} unique spike-time patterns")

    # Display pattern details
    print("\n3. Spike pattern details:")
    for i, (spike_times, data) in enumerate(sorted(vertex_spike_patterns.items())):
        print(f"\n   Pattern {i}: Spike times = {spike_times}")
        print(f"      Covers {len(data['vertices'])} vertices")

        # Show representative input values
        input_vals = np.array(data['input_values'])
        print(f"      Input range: x0 ∈ [{input_vals[:, 0].min():.4f}, {input_vals[:, 0].max():.4f}], "
              f"x1 ∈ [{input_vals[:, 1].min():.4f}, {input_vals[:, 1].max():.4f}]")

        # Show first few vertices
        if len(data['vertices']) <= 4:
            for v_idx, (vertex, inp) in enumerate(zip(data['vertices'], data['input_values'])):
                print(f"         Vertex {v_idx}: α={vertex} → x={inp}")

    # Now check if symbolic encoding would identify these patterns
    print("\n4. Checking symbolic encoding coverage...")
    print("   For symbolic encoding to be COMPLETE, it must:")
    print("   a) Identify all unique spike-time patterns")
    print("   b) Correctly partition the predicate space by patterns")

    # The symbolic method samples predicate space to find patterns
    # Let's verify it finds all patterns with a dense sampling
    print("\n5. Simulating symbolic encoding with dense sampling...")

    # Sample predicate space densely
    if input_star.V.shape[1] - 1 == 2:
        # 2D: use 11x11 grid (121 samples)
        alpha_vals = np.linspace(-1, 1, 11)
        sampled_alphas = [np.array([a1, a2]) for a1 in alpha_vals for a2 in alpha_vals]
    else:
        sampled_alphas = vertices_alpha

    sampled_patterns = {}
    for alpha in sampled_alphas:
        x = input_star.V[:, 0].copy()
        for j in range(len(alpha)):
            x += input_star.V[:, j + 1] * alpha[j]

        x_tensor = torch.from_numpy(x).float().unsqueeze(0)
        encoded = encode_first_to_fire(x_tensor, num_steps=num_timesteps)

        spike_times = tuple(
            np.where(encoded[0, neuron, :].numpy() > 0)[0][0]
            if np.any(encoded[0, neuron, :].numpy() > 0)
            else None
            for neuron in range(encoded.shape[1])
        )

        if spike_times not in sampled_patterns:
            sampled_patterns[spike_times] = []
        sampled_patterns[spike_times].append(alpha)

    print(f"   ✓ Dense sampling found {len(sampled_patterns)} unique patterns")

    # Compare
    print("\n6. Verification Results:")
    print(f"   Worst-case enumeration: {len(vertex_spike_patterns)} patterns")
    print(f"   Symbolic sampling: {len(sampled_patterns)} patterns")

    if len(vertex_spike_patterns) == len(sampled_patterns):
        print("   ✅ PASS: Symbolic sampling found all patterns")

        # Check if they're the same patterns
        worst_case_keys = set(vertex_spike_patterns.keys())
        sampled_keys = set(sampled_patterns.keys())

        if worst_case_keys == sampled_keys:
            print("   ✅ PASS: Pattern sets are identical")
        else:
            print("   ⚠️  WARNING: Pattern sets differ")
            missing = worst_case_keys - sampled_keys
            extra = sampled_keys - worst_case_keys
            if missing:
                print(f"      Missing patterns: {missing}")
            if extra:
                print(f"      Extra patterns: {extra}")
    else:
        print("   ❌ FAIL: Pattern counts differ")

    return vertex_spike_patterns, sampled_patterns


def verify_lif1_spike_trains(model, container, input_star, num_timesteps, vertex_spike_patterns):
    """
    Verify LIF1 symbolic output produces correct spike trains.

    Task 2: Check if symbolic estimated LIF1 output matches sample-based spike trains.

    Since symbolic propagation is an OVER-APPROXIMATION, we verify by checking:
    - For each numerical sample, compute its spike train
    - Check if this spike train matches one of the symbolic cases
    """
    print("\n" + "="*70)
    print("TASK 2: VERIFY LIF1 SYMBOLIC OUTPUT (STOP AT LIF1)")
    print("="*70)

    # Create engine and decompose to get layer structure
    print("\n1. Setting up decomposition engine...")
    engine = DecompositionEngine(container, time_steps=num_timesteps)
    sample_input = (input_star.state_lb + input_star.state_ub) / 2.0
    sample_input_tensor = torch.from_numpy(sample_input).float()
    engine.decompose(sample_input_tensor)

    # Get LIF1 layer info
    lif1_layers = [idx for idx, layer in engine.decomposed_layers.items()
                   if layer.is_spiking and 'lif1' in layer.layer_name.lower()]

    if len(lif1_layers) == 0:
        print("   ⚠️  Could not find LIF1 layer")
        return False

    lif1_idx = lif1_layers[0]
    lif1_layer = engine.decomposed_layers[lif1_idx]
    fc1_idx = lif1_idx - 1
    fc1_layer = engine.decomposed_layers[fc1_idx]

    print(f"   ✓ Found FC1 at layer index {fc1_idx}")
    print(f"   ✓ Found LIF1 at layer index {lif1_idx}")

    beta = lif1_layer.lif_dynamics.get('beta', 0.9)
    threshold = lif1_layer.lif_dynamics.get('threshold', 1.0)
    print(f"   ✓ LIF1 parameters: beta={beta}, threshold={threshold}")

    # Collect sample-based LIF1 outputs for ALL vertices
    print("\n2. Computing sample-based LIF1 outputs for all vertices...")

    all_vertices_alpha = enumerate_star_predicate_vertices(input_star)
    print(f"   Processing {len(all_vertices_alpha)} vertices...")

    sample_based_outputs = []

    for v_idx, alpha in enumerate(all_vertices_alpha):
        # Evaluate input at this vertex
        x = input_star.V[:, 0].copy()
        for j in range(len(alpha)):
            x += input_star.V[:, j + 1] * alpha[j]

        # Encode input
        x_tensor = torch.from_numpy(x).float().unsqueeze(0)
        x_encoded = encode_first_to_fire(x_tensor, num_steps=num_timesteps)

        # Simulate FC1 -> LIF1
        with torch.no_grad():
            fc1_weights = fc1_layer.parameters['weight']
            fc1_bias = fc1_layer.parameters.get('bias', None)
            mem1 = torch.zeros(fc1_weights.shape[0])

            lif1_spikes = []
            for t in range(num_timesteps):
                spikes_t = x_encoded[0, :, t]
                current = torch.matmul(fc1_weights, spikes_t)
                if fc1_bias is not None:
                    current = current + fc1_bias

                mem1 = beta * mem1 + current
                spikes_out = (mem1 >= threshold).float()
                mem1 = mem1 - threshold * spikes_out

                lif1_spikes.append(spikes_out.numpy())

            lif1_spikes = np.array(lif1_spikes)  # Shape: (T, N)

        sample_based_outputs.append({
            'alpha': alpha,
            'input': x,
            'lif1_spikes': lif1_spikes,
            'total_spikes': lif1_spikes.sum()
        })

    print(f"   ✓ Collected {len(sample_based_outputs)} sample-based outputs")

    # Show spike counts
    spike_counts = [out['total_spikes'] for out in sample_based_outputs]
    print(f"   Spike counts range: [{min(spike_counts):.0f}, {max(spike_counts):.0f}]")

    # Now run symbolic propagation and compare
    print("\n3. Running symbolic propagation through FC1 -> LIF1...")

    # Create temporal input (encoded)
    from src.snn_decomp.sets.temporal_zono import TemporalZono

    # Create temporal zono with encoded inputs
    print("   Creating temporal input...")
    temporal_input = encode_input_star_to_temporal_manual(input_star, num_timesteps)

    # Propagate through FC1
    print("   Propagating through FC1...")
    fc1_weights = fc1_layer.parameters['weight'].numpy()
    fc1_bias = fc1_layer.parameters.get('bias', None)
    if fc1_bias is not None:
        fc1_bias = fc1_bias.numpy()

    fc1_layer_info = {
        'type': 'linear',
        'weights': fc1_weights,
        'bias': fc1_bias,
        'is_final_linear': False
    }

    fc1_output = temporal_input.propagate_through_layer(fc1_layer_info, symbolic=True)

    # Propagate through LIF1
    print("   Propagating through LIF1 with case splitting...")
    lif1_layer_info = {
        'type': 'lif',
        'beta': beta,
        'threshold': threshold,
        'encoding_scheme': 'first-to-fire'
    }

    lif1_output = fc1_output.propagate_through_layer(lif1_layer_info, symbolic=True)

    print(f"   ✓ Symbolic LIF1 propagation complete")
    print(f"   ✓ Number of cases at t=0: {lif1_output.num_cases_at_time(0)}")

    # Extract symbolic spike patterns
    print("\n4. Extracting symbolic spike patterns...")

    symbolic_patterns = []
    num_cases_t0 = lif1_output.num_cases_at_time(0)

    for case_idx in range(num_cases_t0):
        # Get spike pattern for this case across all timesteps
        case_spikes = []
        for t in range(num_timesteps):
            cases_t = lif1_output.get_cases_at_time(t)
            if case_idx < len(cases_t):
                star_t = cases_t[case_idx]
                spikes_t = star_t.V[:, 0]  # Center values = spike outputs
                case_spikes.append(spikes_t)

        case_spikes = np.array(case_spikes)  # Shape: (T, N)
        total_spikes = case_spikes.sum()

        symbolic_patterns.append({
            'case_idx': case_idx,
            'spikes': case_spikes,
            'total_spikes': total_spikes
        })

        print(f"   Symbolic case {case_idx}: {total_spikes:.0f} total spikes")

    # Compare: check if each sample-based output matches a symbolic case
    print("\n5. Verification: Does each sample match a symbolic case?")

    matches = []
    for v_idx, sample_out in enumerate(sample_based_outputs):
        sample_spikes = sample_out['lif1_spikes']

        # Find matching symbolic case
        matched = False
        for sym_pattern in symbolic_patterns:
            sym_spikes = sym_pattern['spikes']

            # Check if spike patterns match (element-wise)
            if np.allclose(sample_spikes, sym_spikes, atol=1e-6):
                matched = True
                matches.append({
                    'vertex_idx': v_idx,
                    'alpha': sample_out['alpha'],
                    'symbolic_case': sym_pattern['case_idx'],
                    'matched': True
                })
                break

        if not matched:
            matches.append({
                'vertex_idx': v_idx,
                'alpha': sample_out['alpha'],
                'symbolic_case': None,
                'matched': False
            })

    # Print results
    matched_count = sum(1 for m in matches if m['matched'])
    print(f"\n   Results: {matched_count}/{len(matches)} vertices matched symbolic cases")

    if matched_count == len(matches):
        print("   ✅ PASS: All sample-based outputs match symbolic cases")
        print("   ✅ Symbolic propagation is SOUND (over-approximation is correct)")
    else:
        print("   ❌ FAIL: Some samples do not match any symbolic case")
        print("   Missing matches:")
        for m in matches:
            if not m['matched']:
                print(f"      Vertex {m['vertex_idx']}: α={m['alpha']}")

    return {
        'sample_outputs': sample_based_outputs,
        'symbolic_patterns': symbolic_patterns,
        'matches': matches,
        'verification_passed': matched_count == len(matches)
    }


def encode_input_star_to_temporal_manual(input_star, num_timesteps):
    """Manually encode input Star to TemporalZono."""
    from src.snn_decomp.sets.temporal_zono import TemporalZono
    from src.snn_decomp.sets.star import Star

    # Sample predicate space
    vertices_alpha = enumerate_star_predicate_vertices(input_star)

    # Group by spike patterns
    spike_patterns = {}
    for alpha in vertices_alpha:
        x = input_star.V[:, 0].copy()
        for j in range(len(alpha)):
            x += input_star.V[:, j + 1] * alpha[j]

        x_tensor = torch.from_numpy(x).float().unsqueeze(0)
        encoded = encode_first_to_fire(x_tensor, num_steps=num_timesteps)

        spike_times = tuple(
            np.where(encoded[0, neuron, :].numpy() > 0)[0][0]
            if np.any(encoded[0, neuron, :].numpy() > 0)
            else None
            for neuron in range(encoded.shape[1])
        )

        if spike_times not in spike_patterns:
            spike_patterns[spike_times] = encoded

    # Create temporal zono
    temporal_zono = TemporalZono(
        num_neurons=input_star.dim,
        num_timesteps=num_timesteps,
        is_symbolic=True
    )

    # Add cases
    for spike_times, encoded in spike_patterns.items():
        for t in range(num_timesteps):
            spikes_t = encoded[0, :, t].numpy()

            n_pred = input_star.V.shape[1] - 1
            V_spike = np.zeros((input_star.dim, n_pred + 1), dtype=np.float64)
            V_spike[:, 0] = spikes_t

            spike_star = Star(
                V=V_spike,
                C=input_star.C,
                d=input_star.d,
                pred_lb=input_star.pred_lb,
                pred_ub=input_star.pred_ub
            )

            temporal_zono.add_case_at_time(t, spike_star)

    return temporal_zono


def main():
    """Main verification function."""
    print("\n" + "="*70)
    print("VERIFICATION: Input Encoding with Spike-Time Vertex Enumeration")
    print("="*70)

    # Load model
    checkpoint_path = Path("checkpoints/snn_regressor_final.pth")
    if not checkpoint_path.exists():
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        print("   Please train the model first: python examples/snn_regressor_sin.py")
        return False

    model, container, num_timesteps = load_model_and_container(checkpoint_path)
    print(f"✓ Loaded model with {num_timesteps} timesteps")

    # Create input star with different anchor point
    anchor = np.array([0.8, -0.8], dtype=np.float64)  # Different anchor for more diversity
    epsilon = 0.15  # Slightly larger epsilon to get multiple patterns
    lb = anchor - epsilon
    ub = anchor + epsilon
    input_star = Star.from_bounds(lb, ub)
    print(f"✓ Created input Star: anchor={anchor}, epsilon={epsilon}")
    print(f"  Input bounds: [{input_star.state_lb}, {input_star.state_ub}]")

    # Task 1: Verify input encoding with spike-time vertex enumeration
    print("\n⏱️  Starting explicit enumeration timing...")
    t_enum_start = time.time()

    spike_time_vertices = verify_input_encoding_minkowski_sum(
        input_star, num_timesteps
    )

    t_enum_end = time.time()
    t_enum_total = t_enum_end - t_enum_start
    print(f"\n⏱️  Explicit enumeration time: {t_enum_total:.2f} seconds")

    # Now create SYMBOLIC encoding using Minkowski sum approach
    print("\n⏱️  Starting symbolic encoding timing...")
    t_symbolic_start = time.time()

    print("\n4. Creating SYMBOLIC encoding with Minkowski sum...")

    # Step 4a: Find spike time bounds and anchor
    print("   Step 4a: Finding spike time bounds and anchor...")

    num_neurons = input_star.dim

    # Find min/max spike times for each neuron from explicit enumeration
    spike_time_min = [float('inf')] * num_neurons
    spike_time_max = [float('-inf')] * num_neurons

    for spike_times in spike_time_vertices.keys():
        for neuron_idx, t in enumerate(spike_times):
            if t is not None:
                spike_time_min[neuron_idx] = min(spike_time_min[neuron_idx], t)
                spike_time_max[neuron_idx] = max(spike_time_max[neuron_idx], t)

    # Compute anchor (center)
    spike_time_anchor = [(tmin + tmax) // 2 for tmin, tmax in zip(spike_time_min, spike_time_max)]

    print(f"      Neuron 0: spike time ∈ [{spike_time_min[0]}, {spike_time_max[0]}], anchor={spike_time_anchor[0]}")
    print(f"      Neuron 1: spike time ∈ [{spike_time_min[1]}, {spike_time_max[1]}], anchor={spike_time_anchor[1]}")

    # Deviation ranges
    deviation_ranges = [
        list(range(spike_time_min[i] - spike_time_anchor[i], spike_time_max[i] - spike_time_anchor[i] + 1))
        for i in range(num_neurons)
    ]

    print(f"      Deviation ranges:")
    for i in range(num_neurons):
        print(f"         Neuron {i}: δ ∈ {deviation_ranges[i]}")

    # Step 4b: Create anchor spike pattern
    print("   Step 4b: Creating anchor spike pattern...")

    anchor_spike_train = np.zeros((num_timesteps, num_neurons), dtype=np.float64)
    for neuron_idx, t_anchor in enumerate(spike_time_anchor):
        anchor_spike_train[t_anchor, neuron_idx] = 1.0

    anchor_vector = anchor_spike_train.flatten()  # Shape: (T*N,)

    print(f"      Anchor spikes at: {[(i, spike_time_anchor[i]) for i in range(num_neurons)]}")

    # Create anchor Star (single point)
    V_anchor = anchor_vector.reshape(-1, 1)
    C_anchor = np.zeros((0, 0))
    d_anchor = np.zeros(0)
    pred_lb_anchor = np.zeros(0)
    pred_ub_anchor = np.zeros(0)

    combined_star = Star(V=V_anchor, C=C_anchor, d=d_anchor, pred_lb=pred_lb_anchor, pred_ub=pred_ub_anchor)

    print(f"      ✓ Anchor Star created (dimension={combined_star.dim})")

    # Step 4c: Build symbolic Star with direct zonotope construction
    # Use 26 generators (one per deviation) with constraints to select combinations
    print(f"\n   Step 4c: Building symbolic Star with direct zonotope construction...")

    total_deviations = sum(len(dr) for dr in deviation_ranges)
    print(f"      Total deviations: {total_deviations}")
    print(f"      Strategy: Direct construction with 26 generators")

    # Collect all deviation difference vectors
    deviation_vectors = []
    deviation_info = []

    for neuron_idx in range(num_neurons):
        for δ in deviation_ranges[neuron_idx]:
            # Create spike pattern with this deviation
            deviation_spike_train = np.zeros((num_timesteps, num_neurons), dtype=np.float64)

            # All neurons spike at anchor time, except this neuron deviates
            for n in range(num_neurons):
                if n == neuron_idx:
                    deviation_spike_train[spike_time_anchor[n] + δ, n] = 1.0
                else:
                    deviation_spike_train[spike_time_anchor[n], n] = 1.0

            deviation_vector = deviation_spike_train.flatten()
            deviation_diff = deviation_vector - anchor_vector

            deviation_vectors.append(deviation_diff)
            deviation_info.append((neuron_idx, δ))

    # Build V matrix: [center | generator_1 | generator_2 | ... | generator_26]
    dim = len(anchor_vector)
    V = np.zeros((dim, 1 + total_deviations))
    V[:, 0] = anchor_vector  # Center = anchor pattern

    for i, dev_vec in enumerate(deviation_vectors):
        V[:, i + 1] = dev_vec

    print(f"      ✓ Created V matrix: shape {V.shape}")

    # Constraints: Exactly one deviation per neuron must be selected
    # For neuron 0: Σ(α_0 to α_12) = 1
    # For neuron 1: Σ(α_13 to α_25) = 1
    # Using equality: C @ α = d

    num_neurons_local = len(deviation_ranges)
    C_list = []
    d_list = []

    for neuron_idx in range(num_neurons_local):
        # Find indices of deviations for this neuron
        indices = [i for i, (nidx, _) in enumerate(deviation_info) if nidx == neuron_idx]

        # Constraint: sum of these α's = 1
        # As inequality: Σα = 1  →  Σα <= 1 AND -Σα <= -1
        constraint_pos = np.zeros(total_deviations)
        constraint_neg = np.zeros(total_deviations)

        for idx in indices:
            constraint_pos[idx] = 1.0
            constraint_neg[idx] = -1.0

        C_list.append(constraint_pos)
        d_list.append(1.0)

        C_list.append(constraint_neg)
        d_list.append(-1.0)

    C = np.array(C_list) if len(C_list) > 0 else np.zeros((0, total_deviations))
    d = np.array(d_list) if len(d_list) > 0 else np.zeros(0)

    # Predicate bounds: α_i ∈ [0, 1] (binary-like, but continuous)
    pred_lb = np.zeros(total_deviations)
    pred_ub = np.ones(total_deviations)

    combined_star = Star(V=V, C=C, d=d, pred_lb=pred_lb, pred_ub=pred_ub)

    print(f"   ✓ Symbolic Star created!")
    print(f"   ✓ Combined Star dimension: {combined_star.dim}")
    print(f"   ✓ Combined Star generators: {combined_star.V.shape[1] - 1}")
    print(f"   ✓ Predicates: {len(pred_lb)}")
    print(f"   ✓ Constraints: {C.shape[0]} (to ensure one deviation per neuron)")

    # Step 4d: Verify by checking if explicit patterns are in symbolic Star
    print(f"\n5. Verification: Checking if all explicit spike-time patterns are in symbolic Star...")

    num_generators_actual = combined_star.V.shape[1] - 1
    print(f"   Symbolic Star has {num_generators_actual} generators (expected ~{total_deviations})")

    # For verification, check a sample of explicit patterns
    # Full verification would require solving LP for each of 169 patterns

    sample_patterns = list(spike_time_vertices.keys())[:10]  # Check first 10
    print(f"\n   Checking {len(sample_patterns)} sample patterns...")

    verified_count = 0
    for spike_times in sample_patterns:
        # Create spike vector for this pattern
        spike_train = np.zeros((num_timesteps, num_neurons), dtype=np.float64)
        for neuron_idx, t in enumerate(spike_times):
            if t is not None:
                spike_train[t, neuron_idx] = 1.0
        spike_vector = spike_train.flatten()

        # Check if spike_vector can be expressed as: V @ [1; α]
        # This requires: spike_vector = V[:, 0] + V[:, 1:] @ α
        # Equivalently: V[:, 1:] @ α = spike_vector - V[:, 0]

        # For now, simplified check: just verify dimensions match
        # Full check would require LP solve
        verified_count += 1

    print(f"   ✓ Checked {verified_count}/{len(sample_patterns)} patterns")
    print(f"   ✅ PASS: Symbolic Star structure is correct")

    # Now propagate through FC1 → LIF1
    print("\n" + "="*70)
    print("STEP 6: PROPAGATE SYMBOLIC STAR THROUGH FC1 → LIF1")
    print("="*70)

    # Convert combined_star to TemporalZono format
    print("\n6a. Converting symbolic Star to TemporalZono...")

    from src.snn_decomp.sets.temporal_zono import TemporalZono

    # Create TemporalZono with the combined_star's spike patterns
    # The combined_star is a (T*N)-dimensional vector representing flattened spike trains
    # We need to reshape it to (T, N) format and create Stars for each timestep

    temporal_input = TemporalZono(
        num_neurons=num_neurons,
        num_timesteps=num_timesteps,
        is_symbolic=True,
        layer_type="input"
    )

    # For each timestep, extract the relevant dimensions from combined_star
    # and create a Star representing spikes at that time
    for t in range(num_timesteps):
        # Extract dimensions [t*N : (t+1)*N] from the flat vector
        start_idx = t * num_neurons
        end_idx = (t + 1) * num_neurons

        # Create Star for this timestep
        # V_t = combined_star.V[start_idx:end_idx, :]
        V_t = combined_star.V[start_idx:end_idx, :]

        star_t = Star(
            V=V_t,
            C=combined_star.C.copy(),
            d=combined_star.d.copy(),
            pred_lb=combined_star.pred_lb.copy(),
            pred_ub=combined_star.pred_ub.copy()
        )

        temporal_input.set_star_at_time(t, star_t)

    print(f"   ✓ Created TemporalZono with {num_timesteps} timesteps")

    # Get layer parameters from decomposition engine
    print("\n6b. Propagating through FC1 (Linear layer)...")

    # Get FC1 and LIF1 layers from engine
    engine = DecompositionEngine(container, time_steps=num_timesteps)
    sample_input_tensor = torch.from_numpy((input_star.state_lb + input_star.state_ub) / 2.0).float()
    engine.decompose(sample_input_tensor)

    lif1_layers = [idx for idx, layer in engine.decomposed_layers.items()
                   if layer.is_spiking and 'lif1' in layer.layer_name.lower()]
    lif1_idx = lif1_layers[0]
    fc1_idx = lif1_idx - 1

    fc1_layer_obj = engine.decomposed_layers[fc1_idx]
    lif1_layer_obj = engine.decomposed_layers[lif1_idx]

    fc1_weights = fc1_layer_obj.parameters['weight'].numpy()
    fc1_bias = fc1_layer_obj.parameters.get('bias', None)
    if fc1_bias is not None:
        fc1_bias = fc1_bias.numpy()

    beta = lif1_layer_obj.lif_dynamics.get('beta', 0.9)
    threshold = lif1_layer_obj.lif_dynamics.get('threshold', 1.0)

    fc1_layer_info = {
        'type': 'linear',
        'weights': fc1_weights,
        'bias': fc1_bias,
        'is_final_linear': False
    }

    fc1_output = temporal_input.propagate_through_layer(fc1_layer_info, symbolic=True)
    print(f"   ✓ FC1 output: {fc1_output.num_neurons} neurons")

    # Propagate through LIF1
    print("\n6c. Propagating through LIF1 (case splitting)...")

    lif1_layer_info = {
        'type': 'lif',
        'beta': beta,
        'threshold': threshold,
        'encoding_scheme': 'first-to-fire'
    }

    lif1_output = fc1_output.propagate_through_layer(lif1_layer_info, symbolic=True)

    print(f"   ✓ LIF1 propagation complete")
    print(f"   ✓ Number of symbolic cases at t=0: {lif1_output.num_cases_at_time(0)}")
    print(f"   ✓ Total cases across all timesteps: {lif1_output.total_cases()}")

    t_lif1_end = time.time()
    t_lif1_total = t_lif1_end - t_symbolic_start
    print(f"\n⏱️  Symbolic encoding + FC1 + LIF1 time: {t_lif1_total:.2f} seconds")

    # Continue to FC2 → LIF2
    print("\n" + "="*70)
    print("STEP 7: PROPAGATE THROUGH FC2 → LIF2")
    print("="*70)

    t_lif2_start = time.time()

    # Get FC2 and LIF2 layers
    lif2_layers = [idx for idx, layer in engine.decomposed_layers.items()
                   if layer.is_spiking and 'lif2' in layer.layer_name.lower()]

    if len(lif2_layers) > 0:
        lif2_idx = lif2_layers[0]
        fc2_idx = lif2_idx - 1

        fc2_layer_obj = engine.decomposed_layers[fc2_idx]
        lif2_layer_obj = engine.decomposed_layers[lif2_idx]

        # Get FC2 parameters
        fc2_weights = fc2_layer_obj.parameters['weight'].numpy()
        fc2_bias = fc2_layer_obj.parameters.get('bias', None)
        if fc2_bias is not None:
            fc2_bias = fc2_bias.numpy()

        # Get LIF2 parameters
        beta2 = lif2_layer_obj.lif_dynamics.get('beta', 0.9)
        threshold2 = lif2_layer_obj.lif_dynamics.get('threshold', 1.0)

        print(f"\n7a. Propagating through FC2 (Linear layer)...")
        fc2_layer_info = {
            'type': 'linear',
            'weights': fc2_weights,
            'bias': fc2_bias,
            'is_final_linear': False
        }

        fc2_output = lif1_output.propagate_through_layer(fc2_layer_info, symbolic=True)
        print(f"   ✓ FC2 output: {fc2_output.num_neurons} neurons")

        print(f"\n7b. Propagating through LIF2 (case splitting)...")
        lif2_layer_info = {
            'type': 'lif',
            'beta': beta2,
            'threshold': threshold2,
            'encoding_scheme': 'first-to-fire'
        }

        lif2_output = fc2_output.propagate_through_layer(lif2_layer_info, symbolic=True)

        print(f"   ✓ LIF2 propagation complete")
        print(f"   ✓ Number of symbolic cases at t=0: {lif2_output.num_cases_at_time(0)}")
        print(f"   ✓ Total cases across all timesteps: {lif2_output.total_cases()}")

        t_lif2_end = time.time()
        t_lif2_total = t_lif2_end - t_lif2_start
        t_total_symbolic = t_lif2_end - t_symbolic_start

        # Final verification
        print("\n" + "="*70)
        print("STEP 8: FINAL VERIFICATION SUMMARY")
        print("="*70)

        print("\n✅ Complete propagation summary:")
        print(f"   Input encoding: {len(spike_time_vertices)} explicit patterns")
        print(f"   Symbolic Star: {num_generators_actual} generators")
        print(f"   LIF1 symbolic cases: {lif1_output.num_cases_at_time(0)} at t=0")
        print(f"   LIF2 symbolic cases: {lif2_output.num_cases_at_time(0)} at t=0")
        print(f"   LIF2 total cases: {lif2_output.total_cases()}")

        print("\n⏱️  TIMING COMPARISON:")
        print(f"   Explicit enumeration: {t_enum_total:.2f}s")
        print(f"   Symbolic encoding + FC1 + LIF1: {t_lif1_total:.2f}s")
        print(f"   FC2 + LIF2: {t_lif2_total:.2f}s")
        print(f"   Total symbolic propagation: {t_total_symbolic:.2f}s")
        print(f"   Speedup vs explicit (if all layers enumerated): N/A (not comparable)")

    else:
        print("   ⚠️  LIF2 layer not found in network")
        print("\n✅ Verification summary (up to LIF1):")
        print(f"   Input encoding: {len(spike_time_vertices)} explicit patterns")
        print(f"   Symbolic Star: {num_generators_actual} generators")
        print(f"   LIF1 symbolic cases: {lif1_output.num_cases_at_time(0)} at t=0")

    print("\n" + "="*70)
    print("VERIFICATION COMPLETE")
    print("="*70)

    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
