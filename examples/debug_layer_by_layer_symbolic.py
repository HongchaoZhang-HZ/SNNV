"""
Debug script: Layer-by-layer symbolic representation analysis

This script traces a simple 2D input through the SNN regressor network,
showing the symbolic representation at each layer and substituting sample
values to verify correctness.

Goal: Identify where the symbolic case splitting loses information.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import sympy as sp

from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.DecompositionEngine import DecompositionEngine
from src.snn_decomp.sets.star import Star
from src.snn_decomp.sets.vertex_enum import enumerate_star_predicate_vertices
from snn_regressor_sin import SNNRegressor, decode_output


def print_section(title):
    """Print a section header."""
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def print_star_info(name, star, verbose=True):
    """Print information about a Star set."""
    print(f"\n{name}:")
    print(f"  Shape: {star.V.shape} (dim={star.dim}, n_pred={star.V.shape[1]-1})")
    print(f"  Is symbolic: {star.is_symbolic}")

    if verbose:
        print(f"  Center V[:,0]:")
        for i in range(min(5, star.dim)):
            val = star.V[i, 0]
            if isinstance(val, sp.Basic):
                print(f"    [{i}] = {val}")
            else:
                print(f"    [{i}] = {float(val):.6f}")
        if star.dim > 5:
            print(f"    ... ({star.dim} total)")

        if star.V.shape[1] > 1:
            print(f"  Generators V[:,1:]:")
            for i in range(min(3, star.dim)):
                for j in range(min(2, star.V.shape[1]-1)):
                    val = star.V[i, j+1]
                    if isinstance(val, sp.Basic):
                        print(f"    V[{i},{j+1}] = {val}")
                    elif val != 0:
                        print(f"    V[{i},{j+1}] = {float(val):.6f}")

    print(f"  Constraints: {star.C.shape[0]} rows")
    if star.state_lb is not None:
        print(f"  Bounds: [{star.state_lb[:min(3,star.dim)]}, {star.state_ub[:min(3,star.dim)]}]")


def substitute_and_evaluate(star, alpha_values):
    """
    Substitute specific alpha values into a Star and evaluate.

    Returns:
        Evaluated state vector
    """
    if star is None:
        return None

    n_pred = star.V.shape[1] - 1

    # Start with center
    x = star.V[:, 0].copy()

    # Check if symbolic
    if star.is_symbolic:
        # Create substitution dict
        alpha_syms = [sp.Symbol(f"alpha_{i}") for i in range(n_pred)]
        subs_dict = {alpha_syms[i]: float(alpha_values[i]) for i in range(len(alpha_values))}

        # Evaluate center
        x_eval = np.zeros(len(x))
        for i in range(len(x)):
            if isinstance(x[i], sp.Basic):
                x_eval[i] = float(x[i].subs(subs_dict))
            else:
                x_eval[i] = float(x[i])

            # Add generators
            for j in range(n_pred):
                gen = star.V[i, j+1]
                if isinstance(gen, sp.Basic):
                    x_eval[i] += float(gen.subs(subs_dict)) * alpha_values[j]
                else:
                    x_eval[i] += float(gen) * alpha_values[j]

        return x_eval
    else:
        # Numeric evaluation
        for j in range(n_pred):
            x = x + star.V[:, j+1] * alpha_values[j]
        return x.astype(np.float64)


def trace_network_symbolic(checkpoint_path, anchor, epsilon):
    """
    Trace symbolic propagation through network layer by layer.
    """
    print_section("LOADING MODEL")

    # Load model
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

    print(f"Model loaded: {num_steps} timesteps, beta={beta:.3f}")

    print_section("CREATING INPUT STAR")

    # Create input Star
    anchor = np.array(anchor, dtype=np.float64)
    input_star = Star.from_bounds(anchor - epsilon, anchor + epsilon)

    print(f"Input: 2D box around anchor {anchor} with epsilon={epsilon}")
    print_star_info("Input Star", input_star)

    # Get vertices
    input_vertices = enumerate_star_predicate_vertices(input_star)
    print(f"\nInput vertices (alpha values): {len(input_vertices)}")
    for i, alpha in enumerate(input_vertices):
        x = substitute_and_evaluate(input_star, alpha)
        print(f"  Vertex {i}: alpha={alpha} -> x={x}")

    print_section("CREATING DECOMPOSITION ENGINE")

    # Create engine
    engine = DecompositionEngine(container, time_steps=num_steps)
    sample_input = (input_star.state_lb + input_star.state_ub) / 2.0
    sample_input_tensor = torch.from_numpy(sample_input).float()
    engine.decompose(sample_input_tensor)

    print(f"Network layers: {len(engine.decomposed_layers)}")
    for idx, layer in engine.decomposed_layers.items():
        print(f"  Layer {idx}: {layer.layer_name} ({layer.layer_type})")

    print_section("LAYER-BY-LAYER SYMBOLIC PROPAGATION")

    # Manually propagate through each layer
    from src.snn_decomp.sets.temporal_zono import TemporalZono

    # Start with input as temporal zono
    current_tzono = TemporalZono(
        num_neurons=input_star.dim,
        num_timesteps=num_steps,
        is_symbolic=True
    )
    current_tzono.set_star_at_time(0, input_star)

    print("\n" + "-" * 80)
    print("INPUT (t=0)")
    print("-" * 80)
    print_star_info("Star at t=0", current_tzono.get_star_at_time(0))
    print(f"Total cases: {current_tzono.total_cases()}")

    # Test: substitute alpha values and show resulting input values
    print("\nSubstitution test:")
    for i, alpha in enumerate(input_vertices[:2]):  # Show first 2
        x = substitute_and_evaluate(current_tzono.get_star_at_time(0), alpha)
        print(f"  alpha={alpha} -> x={x}")

    # Propagate through each layer
    for layer_idx in sorted(engine.decomposed_layers.keys()):
        layer = engine.decomposed_layers[layer_idx]

        print("\n" + "-" * 80)
        print(f"LAYER {layer_idx}: {layer.layer_name} ({layer.layer_type})")
        print("-" * 80)

        # Create output tzono
        if layer.layer_type == "Linear":
            # Get output dimension from weight matrix
            W_temp = layer.parameters["weight"]
            output_dim = W_temp.shape[0]
        elif layer.layer_type == "Leaky":
            output_dim = current_tzono.num_neurons
        else:
            output_dim = current_tzono.num_neurons

        output_tzono = TemporalZono(
            num_neurons=output_dim,
            num_timesteps=num_steps,
            is_symbolic=True
        )

        # Propagate based on layer type
        if layer.layer_type == "Linear":
            W = layer.parameters["weight"]
            b = layer.parameters.get("bias", None)

            print(f"Linear layer: {W.shape[1]} -> {W.shape[0]}")

            # Create layer_info dict
            layer_info = {
                "weights": W,
                "bias": b
            }

            # Propagate
            output_tzono = current_tzono._propagate_linear(layer_info, symbolic=True)

        elif layer.layer_type == "Leaky":
            beta_val = layer.parameters.get("beta", 0.9)
            threshold = layer.parameters.get("threshold", 1.0)

            print(f"LIF layer: beta={beta_val:.3f}, threshold={threshold}")

            # Use symbolic propagation with case splitting
            output_tzono = current_tzono._propagate_lif_symbolic(
                layer_info={"encoding_scheme": "first-to-fire"},
                output_tzono=output_tzono,
                beta=beta_val,
                threshold=threshold
            )

        # Print output info
        print(f"\nOutput temporal zono:")
        print(f"  Dimensions: {output_tzono.num_neurons}D x {output_tzono.num_timesteps}T")
        print(f"  Use case splitting: {output_tzono.use_case_splitting}")
        print(f"  Total cases: {output_tzono.total_cases()}")

        if output_tzono.use_case_splitting and output_tzono.num_cases_at_time(0) > 0:
            print(f"\nCases at t=0: {output_tzono.num_cases_at_time(0)}")
            for case_idx in range(min(3, output_tzono.num_cases_at_time(0))):
                case_star = output_tzono.get_cases_at_time(0)[case_idx]
                print(f"  Case {case_idx}:")
                print_star_info(f"    Star", case_star, verbose=False)

                # Substitute and show values
                print(f"    Substitution test:")
                for i, alpha in enumerate(input_vertices[:2]):
                    x = substitute_and_evaluate(case_star, alpha)
                    print(f"      alpha={alpha} -> x[0:3]={x[:3]}")
        else:
            star_t0 = output_tzono.get_star_at_time(0)
            if star_t0 is not None:
                print_star_info("Star at t=0", star_t0, verbose=False)

        # Update current
        current_tzono = output_tzono

    print_section("FINAL OUTPUT")

    # Accumulate final output
    if current_tzono.use_case_splitting:
        print("Final layer uses case splitting - need to accumulate")
        # For now, just show the cases
        print(f"Total cases at t=0: {current_tzono.num_cases_at_time(0)}")
    else:
        print("Final layer is temporal stars")
        final_star = current_tzono.accumulate_over_time()
        print_star_info("Accumulated output", final_star)

        # Divide by num_timesteps to match decode_output
        final_star.V = final_star.V / num_steps
        print(f"\nAfter dividing by {num_steps} timesteps:")
        print_star_info("Decoded output", final_star)

    print_section("COMPARISON WITH EXPLICIT SIMULATION")

    # Simulate explicitly for each input vertex
    print("\nExplicit simulation:")
    model.eval()
    with torch.no_grad():
        for i, alpha in enumerate(input_vertices):
            x = substitute_and_evaluate(input_star, alpha)

            # Create spike input at t=0
            x_tensor = torch.zeros(1, num_steps, len(x))
            x_tensor[0, 0, :] = torch.from_numpy(x).float()

            # Forward pass
            mem1 = model.lif1.init_leaky()
            mem2 = model.lif2.init_leaky()

            fc3_outputs = []
            for t in range(num_steps):
                x_t = x_tensor[:, t, :]
                cur1 = model.fc1(x_t)
                spk1, mem1 = model.lif1(cur1, mem1)
                cur2 = model.fc2(spk1)
                spk2, mem2 = model.lif2(cur2, mem2)
                out = model.fc3(spk2)
                fc3_outputs.append(out.squeeze(0))

            fc3_stack = torch.stack(fc3_outputs, dim=0)
            decoded = decode_output(fc3_stack.unsqueeze(1)).detach().cpu().squeeze().item()

            print(f"  Vertex {i}: alpha={alpha} -> input={x} -> output={decoded:.6f}")


def main():
    checkpoint_path = Path("checkpoints/snn_regressor_final.pth")
    anchor = [0.0, 0.0]
    epsilon = 0.05

    trace_network_symbolic(checkpoint_path, anchor, epsilon)


if __name__ == "__main__":
    main()
