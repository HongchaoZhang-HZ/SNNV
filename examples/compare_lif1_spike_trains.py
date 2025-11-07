"""
Compare symbolic vs explicit spiking trains at LIF1.

This script propagates the 4 input vertices both symbolically and explicitly
through fc1 and lif1, then compares the resulting spike patterns.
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
from src.snn_decomp.SpikingPattern import SpikingPattern
from snn_regressor_sin import SNNRegressor, encode_first_to_fire


def print_section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def explicit_simulation_lif1(model, vertex, num_steps):
    """Simulate vertex through fc1 and lif1 explicitly."""
    # Encode input
    x_tensor = torch.from_numpy(vertex).float().unsqueeze(0)
    encoded = encode_first_to_fire(x_tensor, num_steps=num_steps)

    # Forward through fc1 and lif1
    mem1 = model.lif1.init_leaky()
    lif1_spikes = []

    with torch.no_grad():
        for t in range(num_steps):
            x_t = encoded[:, :, t]
            cur1 = model.fc1(x_t)
            spk1, mem1 = model.lif1(cur1, mem1)
            lif1_spikes.append(spk1.squeeze(0).cpu().numpy())

    return np.array(lif1_spikes)  # (time, neurons)


def symbolic_lif1_for_case(engine, case_idx, input_star, num_steps, verbose=False):
    """
    Get symbolic spike pattern for a specific input case through lif1.

    Returns:
        spike_train: (time, neurons) array of spike patterns
    """
    from ftf_star_rep_symb_demo import encode_input_star_to_temporal

    # Encode input
    encoded_input_tzono = encode_input_star_to_temporal(input_star, num_steps, verbose=False)

    # Propagate through fc1 (Linear)
    fc1_output = encoded_input_tzono._propagate_linear(
        {"weights": engine.container.model.fc1.weight.detach().cpu().numpy(),
         "bias": engine.container.model.fc1.bias.detach().cpu().numpy()},
        symbolic=True
    )

    # Get the specific case we want
    cases_t0 = fc1_output.get_cases_at_time(0)
    if case_idx >= len(cases_t0):
        raise ValueError(f"Case {case_idx} doesn't exist (only {len(cases_t0)} cases)")

    if verbose:
        print(f"  fc1 output has {len(cases_t0)} cases")
        print(f"  Extracting case {case_idx}")
        print(f"  Case {case_idx} effective synapse (first 5 neurons): {cases_t0[case_idx].V[:5, 0]}")

    # Create a temporary TemporalZono with only this case
    from src.snn_decomp.sets.temporal_zono import TemporalZono
    single_case_tzono = TemporalZono(
        num_neurons=fc1_output.num_neurons,
        num_timesteps=fc1_output.num_timesteps,
        is_symbolic=True,
    )
    single_case_tzono.use_case_splitting = True

    # Copy only this case
    for t in range(num_steps):
        cases_t = fc1_output.get_cases_at_time(t)
        if case_idx < len(cases_t):
            single_case_tzono.add_case_at_time(t, cases_t[case_idx])

    # Propagate through lif1
    beta = engine.container.model.lif1.beta.item()
    threshold = 1.0

    lif1_output = single_case_tzono._propagate_lif(
        layer_info={
            "encoding_scheme": "first-to-fire",
            "beta": beta,
            "threshold": threshold,
        },
        symbolic=True,
    )

    # Extract spike pattern from the output
    # There might be multiple cases if lif1 split further
    lif1_cases = lif1_output.get_cases_at_time(0)

    if verbose:
        print(f"  lif1 output has {len(lif1_cases)} cases")

    # For comparison, use the first case (or combine if multiple)
    if len(lif1_cases) == 0:
        return np.zeros((num_steps, fc1_output.num_neurons))

    # Build spike train from case
    spike_train = np.zeros((num_steps, fc1_output.num_neurons))
    for t in range(num_steps):
        cases_t = lif1_output.get_cases_at_time(t)
        if len(cases_t) > 0:
            # Take first case's spike values
            spike_train[t, :] = cases_t[0].V[:, 0]

    return spike_train


def compare_spike_trains(symbolic_train, explicit_train, vertex_label):
    """Compare symbolic and explicit spike trains."""
    print(f"\n{'─' * 80}")
    print(f"Vertex: {vertex_label}")
    print(f"{'─' * 80}")

    num_steps, num_neurons = explicit_train.shape

    # Total spikes
    symbolic_total = (symbolic_train > 0.5).sum()
    explicit_total = (explicit_train > 0.5).sum()

    print(f"\nTotal spikes:")
    print(f"  Symbolic: {symbolic_total}")
    print(f"  Explicit: {explicit_total}")
    print(f"  Difference: {abs(symbolic_total - explicit_total)}")

    # Neurons that fired
    symbolic_fired = (symbolic_train > 0.5).any(axis=0).sum()
    explicit_fired = (explicit_train > 0.5).any(axis=0).sum()

    print(f"\nNeurons that fired at least once:")
    print(f"  Symbolic: {symbolic_fired}/{num_neurons}")
    print(f"  Explicit: {explicit_fired}/{num_neurons}")

    # Spike times per neuron (first 10 neurons)
    print(f"\nSpike times for first 10 neurons:")
    print(f"  {'Neuron':<8} {'Symbolic':<30} {'Explicit':<30}")
    print(f"  {'-'*8} {'-'*30} {'-'*30}")

    for neuron_idx in range(min(10, num_neurons)):
        symbolic_times = np.where(symbolic_train[:, neuron_idx] > 0.5)[0]
        explicit_times = np.where(explicit_train[:, neuron_idx] > 0.5)[0]

        sym_str = str(list(symbolic_times)) if len(symbolic_times) > 0 else "no spikes"
        exp_str = str(list(explicit_times)) if len(explicit_times) > 0 else "no spikes"

        match = "✓" if np.array_equal(symbolic_times, explicit_times) else "✗"

        print(f"  {neuron_idx:<8} {sym_str:<30} {exp_str:<30} {match}")

    # Exact match check
    exact_match = np.allclose(symbolic_train, explicit_train, atol=0.1)

    if exact_match:
        print(f"\n✓ EXACT MATCH: Symbolic and explicit spike trains are identical")
    else:
        # Compute mismatch statistics
        diff = np.abs(symbolic_train - explicit_train)
        max_diff = diff.max()
        mean_diff = diff.mean()
        mismatch_count = (diff > 0.1).sum()

        print(f"\n✗ MISMATCH:")
        print(f"  Max difference: {max_diff:.4f}")
        print(f"  Mean difference: {mean_diff:.4f}")
        print(f"  Mismatch count: {mismatch_count}/{num_steps * num_neurons}")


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

    print_section("DEFINING 4 INPUT VERTICES")

    vertices = [
        np.array([-0.25, -0.25]),  # spike times (13, 13)
        np.array([-0.25, 0.25]),   # spike times (13, 11)
        np.array([0.25, -0.25]),   # spike times (11, 13)
        np.array([0.25, 0.25]),    # spike times (11, 11)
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

    print_section("COMPARING SPIKE TRAINS FOR EACH VERTEX")

    for case_idx, (vertex, label) in enumerate(zip(vertices, vertex_labels)):
        # Explicit simulation
        explicit_train = explicit_simulation_lif1(model, vertex, num_steps)

        # Symbolic simulation
        try:
            symbolic_train = symbolic_lif1_for_case(
                engine, case_idx, input_star, num_steps, verbose=True
            )
        except Exception as e:
            print(f"\n✗ Error getting symbolic spike train for case {case_idx}: {e}")
            continue

        # Compare
        compare_spike_trains(symbolic_train, explicit_train, label)

    print_section("SUMMARY")
    print("\nIf symbolic and explicit spike trains match:")
    print("  ✓ The symbolic propagation through fc1→lif1 is correct")
    print("  → Problem must be in later layers (fc2, lif2, fc3)")
    print("\nIf they don't match:")
    print("  ✗ The symbolic propagation through fc1→lif1 has issues")
    print("  → Need to debug membrane potential computation or spike region identification")


if __name__ == "__main__":
    main()
