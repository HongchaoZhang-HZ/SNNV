"""
Detailed layer-by-layer comparison: Symbolic vs Explicit

This script compares symbolic and explicit propagation at each layer,
unrolling LIF dynamics timestep by timestep to identify where they diverge.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
from snn_regressor_sin import SNNRegressor, decode_output, encode_first_to_fire
from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.DecompositionEngine import DecompositionEngine
from src.snn_decomp.sets.star import Star
from src.snn_decomp.sets.vertex_enum import enumerate_star_predicate_vertices
from src.snn_decomp.sets.temporal_zono import TemporalZono


def print_header(text):
    print("\n" + "=" * 80)
    print(text)
    print("=" * 80)


def print_subheader(text):
    print("\n" + "-" * 80)
    print(text)
    print("-" * 80)


def load_model(checkpoint_path, num_steps=25):
    """Load the SNN regressor model."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    beta = config.get("beta", 0.9)

    model = SNNRegressor(beta=beta, num_steps=num_steps)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    container = SNNContainer(
        model=model,
        encoding_scheme="first-to-fire",
        time_steps=num_steps,
    )

    return model, container, beta


def explicit_forward_detailed(model, x_raw, num_steps, verbose=True):
    """
    Run explicit forward pass with detailed timestep-by-timestep logging.

    Returns:
        Dictionary with layer activations at each timestep
    """
    if verbose:
        print_header("EXPLICIT FORWARD PASS (WITH ENCODING)")

    # Encode input
    x_tensor = torch.from_numpy(x_raw).float().unsqueeze(0)
    x_encoded = encode_first_to_fire(x_tensor, num_steps=num_steps)

    if verbose:
        print(f"\nInput: {x_raw}")
        spike_times = []
        for neuron in range(x_encoded.shape[1]):
            spike_train = x_encoded[0, neuron, :].numpy()
            spike_idx = np.where(spike_train > 0)[0]
            if len(spike_idx) > 0:
                spike_times.append(spike_idx[0])
            else:
                spike_times.append(None)
        print(f"Encoded spike times: {spike_times}")

    # Initialize
    mem1 = model.lif1.init_leaky()
    mem2 = model.lif2.init_leaky()

    # Storage for detailed logging
    log = {
        'input': [],
        'fc1_out': [],
        'lif1_mem': [],
        'lif1_spk': [],
        'fc2_out': [],
        'lif2_mem': [],
        'lif2_spk': [],
        'fc3_out': []
    }

    # Forward pass timestep by timestep
    for t in range(num_steps):
        # Input at time t
        x_t = x_encoded[:, :, t]
        log['input'].append(x_t.numpy().copy())

        # Layer 1: fc1 (Linear)
        cur1 = model.fc1(x_t)
        log['fc1_out'].append(cur1.detach().numpy().copy())

        # Layer 2: lif1 (LIF)
        spk1, mem1 = model.lif1(cur1, mem1)
        log['lif1_mem'].append(mem1.detach().numpy().copy())
        log['lif1_spk'].append(spk1.detach().numpy().copy())

        # Layer 3: fc2 (Linear)
        cur2 = model.fc2(spk1)
        log['fc2_out'].append(cur2.detach().numpy().copy())

        # Layer 4: lif2 (LIF)
        spk2, mem2 = model.lif2(cur2, mem2)
        log['lif2_mem'].append(mem2.detach().numpy().copy())
        log['lif2_spk'].append(spk2.detach().numpy().copy())

        # Layer 5: fc3 (Linear)
        out = model.fc3(spk2)
        log['fc3_out'].append(out.detach().numpy().copy())

    # Decode final output
    fc3_stack = torch.stack([torch.from_numpy(o) for o in log['fc3_out']], dim=0)
    decoded = decode_output(fc3_stack.unsqueeze(1)).detach().cpu().squeeze().item()

    if verbose:
        print(f"\nFinal decoded output: {decoded:.6f}")

    return log, decoded


def symbolic_forward_detailed(container, input_star, num_steps, verbose=True):
    """
    Run symbolic forward pass with detailed logging.

    Returns:
        Dictionary with symbolic representations at each layer
    """
    if verbose:
        print_header("SYMBOLIC FORWARD PASS (WITHOUT ENCODING)")
        print("\n⚠️  NOTE: Symbolic propagation currently does NOT encode inputs!")
        print("   Input Star is treated as raw values at t=0, not as spike times")

    # Create DecompositionEngine
    engine = DecompositionEngine(container, time_steps=num_steps)

    # Decompose network
    sample_input = (input_star.state_lb + input_star.state_ub) / 2.0
    sample_input_tensor = torch.from_numpy(sample_input).float()
    engine.decompose(sample_input_tensor)

    if verbose:
        print(f"\nInput Star:")
        print(f"  Bounds: [{input_star.state_lb}, {input_star.state_ub}]")
        print(f"  Shape: {input_star.V.shape}")

    # Propagate symbolically
    try:
        output_star = engine.propagate_symbolic_temporal(input_star, symbolic=True)

        # Decode (divide by num_steps to match decoding)
        if output_star is not None and output_star.V is not None:
            output_star.V = output_star.V / num_steps
            output_star.estimate_ranges()

        if verbose:
            print(f"\nSymbolic output:")
            print(f"  Bounds: [{output_star.state_lb}, {output_star.state_ub}]")

        # Get layer temporal sets for detailed inspection
        layer_sets = engine.layer_temporal_sets if hasattr(engine, 'layer_temporal_sets') else {}

        return layer_sets, output_star

    except Exception as e:
        print(f"\n❌ Symbolic propagation failed: {e}")
        import traceback
        traceback.print_exc()
        return {}, None


def compare_at_layer(layer_name, explicit_log, symbolic_sets, num_steps, test_vertex_alpha):
    """
    Compare explicit vs symbolic at a specific layer.
    """
    print_subheader(f"LAYER: {layer_name}")

    if layer_name not in explicit_log:
        print(f"⚠️  No explicit data for {layer_name}")
        return

    explicit_data = explicit_log[layer_name]

    # For LIF layers, show timestep-by-timestep
    if 'lif' in layer_name.lower():
        print(f"\n📊 LIF Layer Dynamics (Unrolled over {num_steps} timesteps):\n")

        # Show key timesteps
        key_timesteps = [0, 5, 10, 11, 12, 13, 15, 20, 24]

        for t in key_timesteps:
            if t >= len(explicit_data):
                break

            data_t = explicit_data[t]

            # Check if spiking
            has_spike = np.any(data_t[0] > 0) if len(data_t.shape) > 1 else np.any(data_t > 0)
            spike_count = np.sum(data_t[0] > 0) if len(data_t.shape) > 1 else np.sum(data_t > 0)

            if 'mem' in layer_name:
                # Membrane potential
                mem_vals = data_t[0] if len(data_t.shape) > 1 else data_t
                mem_max = np.max(mem_vals)
                mem_mean = np.mean(mem_vals)
                print(f"  t={t:2d} | Membrane: max={mem_max:7.4f}, mean={mem_mean:7.4f}")
            else:
                # Spikes
                if spike_count > 0:
                    spike_neurons = np.where(data_t[0] > 0)[0] if len(data_t.shape) > 1 else np.where(data_t > 0)[0]
                    print(f"  t={t:2d} | 🔥 SPIKES: {spike_count} neurons fired! First 5: {spike_neurons[:5]}")
                else:
                    print(f"  t={t:2d} | No spikes")
    else:
        # For non-LIF layers, show summary
        print(f"\n📊 Summary:")

        # Show at key timesteps
        for t in [0, 12, 24]:
            if t < len(explicit_data):
                data_t = explicit_data[t]
                if len(data_t.shape) > 1:
                    vals = data_t[0]
                else:
                    vals = data_t
                print(f"  t={t:2d} | shape={vals.shape}, range=[{vals.min():.4f}, {vals.max():.4f}], mean={vals.mean():.4f}")


def main():
    checkpoint_path = Path("checkpoints/snn_regressor_final.pth")
    num_steps = 25

    # Test parameters
    anchor = np.array([0.0, 0.0])
    epsilon = 0.25

    print_header("DETAILED SYMBOLIC VS EXPLICIT COMPARISON")
    print(f"\nTest parameters:")
    print(f"  Anchor: {anchor}")
    print(f"  Epsilon: {epsilon}")
    print(f"  Input range: [{anchor - epsilon}, {anchor + epsilon}]")
    print(f"  Timesteps: {num_steps}")

    # Load model
    print("\nLoading model...")
    model, container, beta = load_model(checkpoint_path, num_steps)
    print(f"  ✓ Model loaded (beta={beta:.4f})")

    # Create input Star
    input_star = Star.from_bounds(anchor - epsilon, anchor + epsilon)

    # Get test vertex (first vertex: [-0.25, -0.25])
    input_vertices = enumerate_star_predicate_vertices(input_star)
    test_alpha = input_vertices[0]  # [-1, -1]
    test_x = input_star.V[:, 0].copy()
    for j in range(len(test_alpha)):
        test_x += input_star.V[:, j + 1] * test_alpha[j]

    print(f"\nTest vertex:")
    print(f"  Alpha: {test_alpha}")
    print(f"  Input x: {test_x}")

    # Run explicit forward pass
    explicit_log, explicit_output = explicit_forward_detailed(model, test_x, num_steps, verbose=True)

    # Run symbolic forward pass
    symbolic_sets, symbolic_output = symbolic_forward_detailed(container, input_star, num_steps, verbose=True)

    # Compare outputs
    print_header("OUTPUT COMPARISON")
    print(f"\nExplicit output: {explicit_output:.6f}")
    if symbolic_output and symbolic_output.state_lb is not None:
        print(f"Symbolic output: [{symbolic_output.state_lb[0]:.6f}, {symbolic_output.state_ub[0]:.6f}]")
        print(f"Symbolic center: {(symbolic_output.state_lb[0] + symbolic_output.state_ub[0])/2:.6f}")
        error = abs(explicit_output - (symbolic_output.state_lb[0] + symbolic_output.state_ub[0])/2)
        print(f"\nError: {error:.6f}")

    # Detailed layer-by-layer comparison
    print_header("LAYER-BY-LAYER DETAILED COMPARISON")

    print_subheader("INPUT LAYER")
    print(f"\nExplicit: Encoded spike times")
    for t in [0, 11, 12, 13, 14]:
        if t < len(explicit_log['input']):
            inp_t = explicit_log['input'][t][0]
            if np.any(inp_t > 0):
                print(f"  t={t:2d}: {inp_t} 🔥")
            else:
                print(f"  t={t:2d}: {inp_t}")

    print(f"\nSymbolic: Raw values at t=0 only")
    print(f"  Input Star: {test_x}")

    # Layer 0: fc1
    compare_at_layer('fc1_out', explicit_log, symbolic_sets, num_steps, test_alpha)

    # Layer 1: lif1 membrane
    compare_at_layer('lif1_mem', explicit_log, symbolic_sets, num_steps, test_alpha)

    # Layer 1: lif1 spikes
    compare_at_layer('lif1_spk', explicit_log, symbolic_sets, num_steps, test_alpha)

    # Layer 2: fc2
    compare_at_layer('fc2_out', explicit_log, symbolic_sets, num_steps, test_alpha)

    # Layer 3: lif2 membrane
    compare_at_layer('lif2_mem', explicit_log, symbolic_sets, num_steps, test_alpha)

    # Layer 3: lif2 spikes
    compare_at_layer('lif2_spk', explicit_log, symbolic_sets, num_steps, test_alpha)

    # Layer 4: fc3
    compare_at_layer('fc3_out', explicit_log, symbolic_sets, num_steps, test_alpha)

    print_header("ANALYSIS")
    print("""
The key difference:
- Explicit uses ENCODED inputs (spikes at t=11-13)
- Symbolic uses RAW inputs (values at t=0 only)

This causes completely different dynamics throughout the network!
    """)


if __name__ == "__main__":
    main()
