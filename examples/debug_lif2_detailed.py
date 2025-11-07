"""
Debug LIF2 propagation in detail.

Check:
1. Effective synapses from LIF1 to LIF2 (fc2 layer)
2. Membrane potential computation in LIF2
3. Spike trains in LIF2
4. Combination of spikes across cases
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch

from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.DecompositionEngine import DecompositionEngine
from src.snn_decomp.sets.star import Star
from src.snn_decomp.sets.temporal_zono import TemporalZono
from snn_regressor_sin import SNNRegressor, encode_first_to_fire


def print_section(title, level=1):
    if level == 1:
        print("\n" + "=" * 80)
        print(title)
        print("=" * 80)
    else:
        print(f"\n{'─' * 80}")
        print(title)
        print(f"{'─' * 80}")


def explicit_simulation_through_lif2(model, vertex, num_steps, verbose=False):
    """Simulate vertex through fc1→lif1→fc2→lif2 explicitly."""
    # Encode input
    x_tensor = torch.from_numpy(vertex).float().unsqueeze(0)
    encoded = encode_first_to_fire(x_tensor, num_steps=num_steps)

    # Forward through fc1→lif1→fc2→lif2
    mem1 = model.lif1.init_leaky()
    mem2 = model.lif2.init_leaky()

    lif1_spikes = []
    fc2_currents = []
    lif2_mem = []
    lif2_spikes = []

    with torch.no_grad():
        for t in range(num_steps):
            x_t = encoded[:, :, t]

            # fc1 → lif1
            cur1 = model.fc1(x_t)
            spk1, mem1 = model.lif1(cur1, mem1)
            lif1_spikes.append(spk1.squeeze(0).cpu().numpy())

            # fc2 → lif2
            cur2 = model.fc2(spk1)
            spk2, mem2 = model.lif2(cur2, mem2)

            fc2_currents.append(cur2.squeeze(0).cpu().numpy())
            lif2_mem.append(mem2.squeeze(0).cpu().numpy())
            lif2_spikes.append(spk2.squeeze(0).cpu().numpy())

    return {
        'lif1_spikes': np.array(lif1_spikes),  # (time, neurons)
        'fc2_currents': np.array(fc2_currents),  # (time, neurons)
        'lif2_mem': np.array(lif2_mem),  # (time, neurons)
        'lif2_spikes': np.array(lif2_spikes),  # (time, neurons)
    }


def symbolic_propagation_to_lif2(engine, case_idx, input_star, num_steps, verbose=False):
    """
    Propagate symbolically through fc1→lif1→fc2→lif2 for a specific case.

    Returns dict with:
        - lif1_output: TemporalZono after lif1
        - fc2_output: TemporalZono after fc2
        - lif2_output: TemporalZono after lif2
    """
    from ftf_star_rep_symb_demo import encode_input_star_to_temporal

    # Encode input
    encoded_input_tzono = encode_input_star_to_temporal(input_star, num_steps, verbose=False)

    # Get weights
    fc1_weights = engine.container.model.fc1.weight.detach().cpu().numpy()
    fc1_bias = engine.container.model.fc1.bias.detach().cpu().numpy()
    fc2_weights = engine.container.model.fc2.weight.detach().cpu().numpy()
    fc2_bias = engine.container.model.fc2.bias.detach().cpu().numpy()
    beta = engine.container.model.lif1.beta.item()
    threshold = 1.0

    # fc1 (Linear)
    fc1_output = encoded_input_tzono._propagate_linear(
        {"weights": fc1_weights, "bias": fc1_bias},
        symbolic=True
    )

    if verbose:
        print(f"  fc1 output: {fc1_output.total_cases()} total cases")

    # Extract only the case we want
    single_case_fc1 = TemporalZono(
        num_neurons=fc1_output.num_neurons,
        num_timesteps=fc1_output.num_timesteps,
        is_symbolic=True,
    )
    single_case_fc1.use_case_splitting = True

    for t in range(num_steps):
        cases_t = fc1_output.get_cases_at_time(t)
        if case_idx < len(cases_t):
            single_case_fc1.add_case_at_time(t, cases_t[case_idx])

    # lif1
    lif1_output = single_case_fc1._propagate_lif(
        layer_info={
            "encoding_scheme": "first-to-fire",
            "beta": beta,
            "threshold": threshold,
        },
        symbolic=True,
    )

    if verbose:
        print(f"  lif1 output: {lif1_output.total_cases()} total cases")

    # fc2 (Linear)
    fc2_output = lif1_output._propagate_linear(
        {"weights": fc2_weights, "bias": fc2_bias},
        symbolic=True
    )

    if verbose:
        print(f"  fc2 output: {fc2_output.total_cases()} total cases")

    # lif2
    lif2_output = fc2_output._propagate_lif(
        layer_info={
            "encoding_scheme": "first-to-fire",
            "beta": beta,
            "threshold": threshold,
        },
        symbolic=True,
    )

    if verbose:
        print(f"  lif2 output: {lif2_output.total_cases()} total cases")

    return {
        'lif1_output': lif1_output,
        'fc2_output': fc2_output,
        'lif2_output': lif2_output,
    }


def extract_spike_train_from_tzono(tzono, case_idx=0):
    """Extract spike train from a TemporalZono."""
    num_steps = tzono.num_timesteps
    num_neurons = tzono.num_neurons
    spike_train = np.zeros((num_steps, num_neurons))

    for t in range(num_steps):
        cases_t = tzono.get_cases_at_time(t)
        if case_idx < len(cases_t):
            spike_train[t, :] = cases_t[case_idx].V[:, 0]

    return spike_train


def compare_spike_trains(symbolic_train, explicit_train, layer_name):
    """Compare symbolic and explicit spike trains."""
    print(f"\n  Spike train comparison for {layer_name}:")

    num_steps, num_neurons = explicit_train.shape

    # Total spikes
    symbolic_total = (symbolic_train > 0.5).sum()
    explicit_total = (explicit_train > 0.5).sum()

    print(f"    Total spikes: Symbolic={symbolic_total}, Explicit={explicit_total}, Diff={abs(symbolic_total - explicit_total)}")

    # Neurons that fired
    symbolic_fired = (symbolic_train > 0.5).any(axis=0).sum()
    explicit_fired = (explicit_train > 0.5).any(axis=0).sum()

    print(f"    Neurons fired: Symbolic={symbolic_fired}/{num_neurons}, Explicit={explicit_fired}/{num_neurons}")

    # First 5 neurons spike times
    print(f"    First 5 neurons spike times:")
    for neuron_idx in range(min(5, num_neurons)):
        symbolic_times = np.where(symbolic_train[:, neuron_idx] > 0.5)[0]
        explicit_times = np.where(explicit_train[:, neuron_idx] > 0.5)[0]

        sym_str = str(list(symbolic_times)) if len(symbolic_times) > 0 else "none"
        exp_str = str(list(explicit_times)) if len(explicit_times) > 0 else "none"

        match = "✓" if np.array_equal(symbolic_times, explicit_times) else "✗"

        print(f"      N{neuron_idx}: Sym={sym_str}, Exp={exp_str} {match}")

    # Exact match
    exact_match = np.allclose(symbolic_train, explicit_train, atol=0.1)
    if exact_match:
        print(f"    ✓ EXACT MATCH")
    else:
        mismatch_count = (np.abs(symbolic_train - explicit_train) > 0.1).sum()
        print(f"    ✗ MISMATCH: {mismatch_count}/{num_steps * num_neurons} elements differ")


def main():
    print_section("LOADING MODEL")

    checkpoint_path = Path("../checkpoints/snn_regressor_final.pth")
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

    engine = DecompositionEngine(container, time_steps=num_steps)

    print(f"Model loaded: {num_steps} timesteps, beta={beta:.3f}")

    print_section("DEFINING TEST VERTICES")

    vertices = [
        np.array([-0.25, -0.25]),  # Case 0
        np.array([-0.25, 0.25]),   # Case 1
        np.array([0.25, -0.25]),   # Case 2
        np.array([0.25, 0.25]),    # Case 3
    ]

    vertex_labels = [
        "[-0.25, -0.25]",
        "[-0.25,  0.25]",
        "[ 0.25, -0.25]",
        "[ 0.25,  0.25]",
    ]

    # Create input Star
    anchor = np.array([0.0, 0.0], dtype=np.float64)
    epsilon = 0.25
    input_star = Star.from_bounds(anchor - epsilon, anchor + epsilon)

    print_section("CHECKING ALL 4 CASES")

    for case_idx, (vertex, label) in enumerate(zip(vertices, vertex_labels)):
        print_section(f"Case {case_idx}: {label}", level=2)

        # ========================================================================
        # ITEM 1: Check effective synapses from LIF1→LIF2 (fc2 currents)
        # ========================================================================
        print(f"\n  [ITEM 1] Effective synapses from LIF1→LIF2 (fc2 layer)")

        # Explicit
        explicit_data = explicit_simulation_through_lif2(model, vertex, num_steps)

        # Cumulative fc2 current (effective synapse)
        explicit_effective_fc2 = explicit_data['fc2_currents'].sum(axis=0)  # Sum over time

        print(f"    Explicit effective synapse (first 5 neurons): {explicit_effective_fc2[:5]}")
        print(f"    Explicit effective synapse mean: {explicit_effective_fc2.mean():.6f}")

        # Symbolic
        symbolic_data = symbolic_propagation_to_lif2(engine, case_idx, input_star, num_steps, verbose=True)

        # Get fc2 output - this should represent the currents
        fc2_output = symbolic_data['fc2_output']

        # For symbolic, check what we have at each timestep
        print(f"    Symbolic fc2 cases at t=0: {fc2_output.num_cases_at_time(0)}")

        if fc2_output.num_cases_at_time(0) > 0:
            # Get first case's values over time and sum
            symbolic_fc2_over_time = []
            for t in range(num_steps):
                cases_t = fc2_output.get_cases_at_time(t)
                if len(cases_t) > 0:
                    symbolic_fc2_over_time.append(cases_t[0].V[:, 0])
                else:
                    symbolic_fc2_over_time.append(np.zeros(fc2_output.num_neurons))

            symbolic_fc2_over_time = np.array(symbolic_fc2_over_time)  # (time, neurons)
            symbolic_effective_fc2 = symbolic_fc2_over_time.sum(axis=0)  # Sum over time

            print(f"    Symbolic effective synapse (first 5 neurons): {symbolic_effective_fc2[:5]}")
            print(f"    Symbolic effective synapse mean: {symbolic_effective_fc2.mean():.6f}")

            # Compare
            diff = np.abs(symbolic_effective_fc2 - explicit_effective_fc2)
            print(f"    Difference: max={diff.max():.6f}, mean={diff.mean():.6f}")

            if diff.max() < 0.1:
                print(f"    ✓ Effective synapses match!")
            else:
                print(f"    ✗ Effective synapses differ significantly")

        # ========================================================================
        # ITEM 2: Membrane potential computation
        # ========================================================================
        print(f"\n  [ITEM 2] Membrane potential in LIF2")

        # Show a few timesteps of membrane potential
        print(f"    Explicit membrane (neuron 0, first 10 timesteps): {explicit_data['lif2_mem'][:10, 0]}")

        # For symbolic, we'd need to extract membrane from the computation
        # This is harder since it's not directly stored
        print(f"    Symbolic membrane: (not directly available - computed via symbolic expressions)")

        # ========================================================================
        # ITEM 3: Spike trains in LIF2
        # ========================================================================
        print(f"\n  [ITEM 3] Spike trains in LIF2")

        # Explicit
        explicit_lif2_spikes = explicit_data['lif2_spikes']

        # Symbolic
        lif2_output = symbolic_data['lif2_output']
        symbolic_lif2_spikes = extract_spike_train_from_tzono(lif2_output, case_idx=0)

        compare_spike_trains(symbolic_lif2_spikes, explicit_lif2_spikes, "LIF2")

    # ========================================================================
    # ITEM 4: Combination of spikes across cases
    # ========================================================================
    print_section("ITEM 4: COMBINATION OF SPIKES ACROSS CASES")

    print(f"\nPropagating all 4 cases together to check combination...")

    from ftf_star_rep_symb_demo import encode_input_star_to_temporal
    encoded_input = encode_input_star_to_temporal(input_star, num_steps, verbose=False)

    # Full propagation
    output_star = engine.propagate_symbolic_temporal(encoded_input, symbolic=True)

    print(f"\nFinal output Star:")
    print(f"  Dimension: {output_star.dim}")
    print(f"  V.shape: {output_star.V.shape}")
    print(f"  Center (V[:, 0]): {output_star.V[:, 0]}")

    # Get bounds
    state_lb, state_ub = output_star.get_bounds()
    print(f"  Bounds: [{state_lb[0]:.6f}, {state_ub[0]:.6f}]")

    # Check individual case outputs
    if hasattr(engine, 'layer_temporal_sets') and len(engine.layer_temporal_sets) > 0:
        print(f"\n  Checking individual case outputs at final layer:")
        last_temp = engine.layer_temporal_sets[-1]
        cases_t0 = last_temp.get_cases_at_time(0)

        print(f"  Number of cases: {len(cases_t0)}")

        case_values = []
        for i, case in enumerate(cases_t0):
            value = case.V[:, 0].mean()  # Mean for decoding
            case_values.append(value)
            print(f"    Case {i}: {value:.6f}")

        if len(case_values) > 1:
            print(f"\n  Case value range: [{min(case_values):.6f}, {max(case_values):.6f}]")
            print(f"  Case value spread: {max(case_values) - min(case_values):.6f}")

            if max(case_values) - min(case_values) < 0.01:
                print(f"  ✗ WARNING: All cases have nearly identical values!")
            else:
                print(f"  ✓ Cases have good variation")

    print_section("SUMMARY")
    print("\n✓ Check if:")
    print("  1. Effective synapses from LIF1→LIF2 match between symbolic and explicit")
    print("  2. Membrane potentials follow correct dynamics")
    print("  3. Spike trains in LIF2 match (at least first spike times)")
    print("  4. Final output combines cases correctly and preserves variation")


if __name__ == "__main__":
    main()
