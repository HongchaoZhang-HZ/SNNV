"""
Symbolic First-to-Fire Star Representation Demo for SNN Regressor

Applies symbolic LIF propagation with case splitting to the SNN regressor model
and verifies equivalence to explicit vertex enumeration by:
1. Loading the trained SNN regressor model
2. Computing reachability symbolically (using case splitting)
3. Computing reachability explicitly (enumerating all input vertices)
4. Substituting sample values into symbolic expressions
5. Verifying both approaches produce identical results
6. Layer-by-layer visualization of star set propagation

This validates the completeness theorem on a realistic SNN model.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
import argparse

from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.DecompositionEngine import DecompositionEngine
from src.snn_decomp.sets.star import Star
from src.snn_decomp.sets.vertex_enum import enumerate_star_predicate_vertices

# Import from star_snn_regressor
from snn_regressor_sin import SNNRegressor, decode_output, encode_first_to_fire


def load_model_with_container(
    checkpoint_path: Path, encoding_scheme: str = "first-to-fire"
):
    """
    Load the trained SNN regressor and wrap it with SNNContainer.
    """
    checkpoint_path = checkpoint_path.resolve()

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if "model_state_dict" not in checkpoint:
        raise ValueError(
            "Checkpoint does not contain 'model_state_dict'. "
            "Expected dict produced by snn_regressor_sin.py"
        )

    config = checkpoint.get("config", {})
    beta = config.get("beta", 0.9)
    num_steps = config.get("num_steps", 25)

    model = SNNRegressor(beta=beta, num_steps=num_steps)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    container = SNNContainer(
        model=model,
        encoding_scheme=encoding_scheme,
        time_steps=num_steps,
    )
    return model, checkpoint, container


def create_input_star(anchor: np.ndarray, epsilon: float) -> Star:
    """
    Create an axis-aligned Star set around the anchor input.

    Args:
        anchor: Center point of the star (2D)
        epsilon: Half-width of the box perturbation

    Returns:
        Star set representing [anchor - epsilon, anchor + epsilon]
    """
    anchor = anchor.astype(np.float64)
    lb = anchor - epsilon
    ub = anchor + epsilon
    return Star.from_bounds(lb, ub)


def symbolic_reachability_analysis(
    container, input_star, num_timesteps, verbose=True
):
    """
    Compute output reachability using symbolic LIF propagation with case splitting.

    Args:
        container: SNNContainer with trained model
        input_star: Input Star set (symbolic)
        num_timesteps: Number of time steps
        verbose: Print progress

    Returns:
        output_star: Output Star (or accumulated from cases)
        engine: DecompositionEngine (for inspection)
        layer_outputs: Dict mapping layer_idx -> output (for debugging)
    """
    if verbose:
        print("=" * 70)
        print("SYMBOLIC REACHABILITY ANALYSIS (Case Splitting)")
        print("=" * 70)

    # Create DecompositionEngine
    engine = DecompositionEngine(container, time_steps=num_timesteps)

    # Decompose network
    sample_input = (input_star.state_lb + input_star.state_ub) / 2.0
    sample_input_tensor = torch.from_numpy(sample_input).float()
    engine.decompose(sample_input_tensor)

    if verbose:
        print(f"\nInput Star:")
        print(f"  Dimension: {input_star.dim}")
        print(f"  Predicate vars: {input_star.V.shape[1] - 1}")
        print(f"  Bounds: [{input_star.state_lb}, {input_star.state_ub}]")
        print(f"\nNetwork: {len(engine.decomposed_layers)} layers")
        for idx, layer in engine.decomposed_layers.items():
            print(f"  Layer {idx}: {layer.layer_name} ({layer.layer_type})")

    # Manual layer-by-layer propagation with debugging
    layer_outputs = {}

    if verbose:
        print(f"\n{'='*70}")
        print("STEP-BY-STEP LAYER PROPAGATION")
        print(f"{'='*70}\n")

    try:
        from src.snn_decomp.sets.temporal_zono import TemporalZono
        from src.snn_decomp.sets.star import Star

        # Step 1: Encode input to first-to-fire spike times
        if verbose:
            print(f"STEP 1: Input Encoding (First-to-Fire)")
            print(f"-" * 70)

        from snn_regressor_sin import encode_first_to_fire

        # Sample input vertices to get spike time ranges
        input_vertices = []
        for i in range(2 ** input_star.dim):
            alpha = np.array([(i >> j) & 1 for j in range(input_star.dim)]) * 2 - 1
            x = input_star.V[:, 0].copy()
            for j in range(len(alpha)):
                x += input_star.V[:, j + 1] * alpha[j]
            input_vertices.append(x)

        input_vertices = np.array(input_vertices)

        if verbose:
            print(f"  Input vertices: {len(input_vertices)}")
            print(f"    Range: [{input_vertices.min(axis=0)}, {input_vertices.max(axis=0)}]")

        # Encode each vertex and find spike time bounds
        all_spike_times = []
        for x in input_vertices:
            x_tensor = torch.from_numpy(x).float().unsqueeze(0)
            encoded = encode_first_to_fire(x_tensor, num_steps=num_timesteps)
            spike_times = []
            for neuron_idx in range(encoded.shape[1]):
                spike_idx = torch.where(encoded[0, neuron_idx, :] > 0)[0]
                if len(spike_idx) > 0:
                    spike_times.append(spike_idx[0].item())
                else:
                    spike_times.append(num_timesteps)
            all_spike_times.append(spike_times)

        all_spike_times = np.array(all_spike_times)
        spike_time_min = all_spike_times.min(axis=0)
        spike_time_max = all_spike_times.max(axis=0)

        if verbose:
            print(f"  Spike time ranges per neuron:")
            for i in range(len(spike_time_min)):
                print(f"    Neuron {i}: [{spike_time_min[i]}, {spike_time_max[i]}]")

        # Create simple temporal zonotope (box encoding for now)
        num_neurons = input_star.dim
        temporal_input = TemporalZono(num_neurons=num_neurons, num_timesteps=num_timesteps)

        # For each timestep, create Stars representing possible spikes
        for t in range(num_timesteps):
            # Check which neurons spike at this time (deterministically)
            spikes_at_t = []
            for i in range(num_neurons):
                # Only if spike time is exactly t (no uncertainty)
                if spike_time_min[i] == t and spike_time_max[i] == t:
                    spikes_at_t.append(i)

            if len(spikes_at_t) > 0:
                # Create CONSTANT Star (no predicate variables since no uncertainty)
                dim = num_neurons
                V = np.zeros((dim, 1))  # Only center column, no generators
                for neuron_idx in spikes_at_t:
                    V[neuron_idx, 0] = 1.0  # Deterministic spike

                # No predicate variables needed
                star_t = Star(
                    V=V,
                    C=np.array([]).reshape(0, 0),  # No predicates, no constraints
                    d=np.array([]),
                    pred_lb=np.array([]),
                    pred_ub=np.array([])
                )
                temporal_input.set_star_at_time(t, star_t)

        if verbose:
            print(f"  ✅ Input encoding complete")
            print(f"    Created {num_timesteps} temporal Stars\n")

        layer_outputs['input'] = temporal_input
        current_output = temporal_input

        # Step 2-6: Propagate through each layer
        for layer_idx in sorted(engine.decomposed_layers.keys()):
            layer = engine.decomposed_layers[layer_idx]
            layer_name = layer.layer_name
            layer_type = layer.layer_type

            if verbose:
                print(f"STEP {layer_idx + 2}: Layer {layer_idx} - {layer_name} ({layer_type})")
                print(f"-" * 70)
                print(f"  Input: ", end="")
                if hasattr(current_output, 'total_cases'):
                    print(f"{current_output.total_cases()} total cases across {num_timesteps} timesteps")
                else:
                    print(f"TemporalZono with {num_timesteps} timesteps")

            try:
                # Get layer info - extract weights and parameters correctly
                layer_info = {
                    'type': layer_type.lower(),  # Convert to lowercase for compatibility
                    'name': layer_name
                }

                # Add type-specific parameters
                if layer_type == "Linear":
                    layer_info['weights'] = layer.parameters.get('weight')
                    layer_info['bias'] = layer.parameters.get('bias')
                elif layer_type == "Leaky":  # LIF layer
                    layer_info['type'] = 'lif'  # Override to expected name
                    layer_info['beta'] = layer.parameters.get('beta', 0.9)
                    layer_info['threshold'] = layer.parameters.get('threshold', 1.0)
                elif layer_type == "Conv2d":
                    layer_info['weights'] = layer.parameters.get('weight')
                    layer_info['bias'] = layer.parameters.get('bias')
                    layer_info['kernel_size'] = layer.parameters.get('kernel_size')
                    layer_info['stride'] = layer.parameters.get('stride', 1)
                    layer_info['padding'] = layer.parameters.get('padding', 0)

                # Include all parameters for reference
                layer_info['parameters'] = layer.parameters

                # Propagate through this layer
                layer_output = current_output.propagate_through_layer(
                    layer_info, symbolic=True
                )

                if verbose:
                    print(f"  Output: ", end="")
                    if hasattr(layer_output, 'total_cases'):
                        cases = layer_output.total_cases()
                        print(f"{cases} total cases")
                        if cases > 0 and cases <= 10:
                            # Show case details for small numbers
                            for t in range(min(3, num_timesteps)):
                                n_cases_t = layer_output.num_cases_at_time(t) if hasattr(layer_output, 'num_cases_at_time') else 0
                                if n_cases_t > 0:
                                    print(f"    t={t}: {n_cases_t} cases")
                    else:
                        print(f"TemporalZono")
                    print(f"  ✅ Layer {layer_idx} propagation complete\n")

                layer_outputs[layer_idx] = layer_output
                current_output = layer_output

            except Exception as e:
                if verbose:
                    print(f"  ❌ Layer {layer_idx} propagation FAILED: {e}")
                    import traceback
                    traceback.print_exc()
                    print()
                raise

        # Final: Extract output bounds
        if verbose:
            print(f"FINAL: Extracting output bounds")
            print(f"-" * 70)

        # The output should be a TemporalZono with cases
        # For a regressor, we need to average fc3 outputs over all timesteps (like decode_output does)
        if hasattr(current_output, 'temporal_star_cases') and current_output.temporal_star_cases:
            # Collect all Stars from all timesteps
            all_stars = []
            for t in range(num_timesteps):
                cases_t = current_output.get_cases_at_time(t) if hasattr(current_output, 'get_cases_at_time') else []
                for star in cases_t:
                    if star is not None and star.V is not None:
                        all_stars.append(star)

            if len(all_stars) > 0:
                # Debug: print fc3 values at each timestep
                if verbose:
                    print(f"  fc3 outputs at each timestep:")
                    for i, star in enumerate(all_stars):
                        center_val = star.V[0, 0]  # Scalar output
                        print(f"    t={i}: {center_val:.6f}")

                # Average all Stars (equivalent to torch.mean(out_rec, dim=0))
                # Start with the first Star
                avg_V = all_stars[0].V.copy()
                avg_C = all_stars[0].C.copy()
                avg_d = all_stars[0].d.copy()
                avg_pred_lb = all_stars[0].pred_lb.copy()
                avg_pred_ub = all_stars[0].pred_ub.copy()

                # Sum all other Stars
                for star in all_stars[1:]:
                    # Add centers and generators (assuming same constraint structure)
                    avg_V = avg_V + star.V

                # Divide by number of Stars to get average
                avg_V = avg_V / len(all_stars)

                # Create averaged Star
                output_star = Star(
                    V=avg_V,
                    C=avg_C,
                    d=avg_d,
                    pred_lb=avg_pred_lb,
                    pred_ub=avg_pred_ub
                )

                if verbose:
                    print(f"  Averaged {len(all_stars)} Stars")
                    print(f"  Average fc3 output: {avg_V[0, 0]:.6f}")
                    print(f"  Output Star shape: {output_star.V.shape}")
                    print(f"  ✅ Output extraction complete\n")
            else:
                if verbose:
                    print(f"  ⚠️  No Stars extracted from cases")
                output_star = None
        else:
            # Fallback: try to extract bounds directly and average
            if hasattr(current_output, 'get_bounds_over_time'):
                lb_matrix, ub_matrix = current_output.get_bounds_over_time()
                # Average over time dimension (like decode_output)
                lb = lb_matrix.mean(axis=0, keepdims=True)[0]
                ub = ub_matrix.mean(axis=0, keepdims=True)[0]
                output_star = Star.from_bounds(lb, ub)
                if verbose:
                    print(f"  Averaged bounds over {lb_matrix.shape[0]} timesteps")
                    print(f"  ✅ Output extraction complete\n")
            else:
                if verbose:
                    print(f"  ⚠️  Cannot extract bounds")
                output_star = None

        return output_star, engine, layer_outputs

    except Exception as e:
        if verbose:
            print(f"\n❌ Symbolic propagation failed: {e}")
            import traceback
            traceback.print_exc()
        return None, engine, layer_outputs


def explicit_vertex_enumeration(
    model, container, input_star, num_timesteps, verbose=True
):
    """
    Compute output reachability by explicitly enumerating all input vertices
    and simulating each through the network.

    Args:
        model: SNNRegressor model
        container: SNNContainer
        input_star: Input Star set
        num_timesteps: Number of time steps
        verbose: Print progress

    Returns:
        output_vertices: Array of output values (one per input vertex)
        input_values: Array of input values
        input_vertices: Array of predicate vertices (alpha values)
    """
    if verbose:
        print("\n" + "=" * 70)
        print("EXPLICIT VERTEX ENUMERATION")
        print("=" * 70)

    # Enumerate input vertices
    input_vertices = enumerate_star_predicate_vertices(input_star)

    if verbose:
        print(f"\nEnumerating {len(input_vertices)} input vertices...")

    # Evaluate Star at each vertex to get input values
    input_values = []
    for alpha in input_vertices:
        # x = V[:, 0] + sum_j (V[:, j+1] * alpha[j])
        x = input_star.V[:, 0].copy()
        for j in range(len(alpha)):
            x += input_star.V[:, j + 1] * alpha[j]
        input_values.append(x)

    input_values = np.array(input_values)

    if verbose:
        print(
            f"  Input value range: [{input_values.min(axis=0)}, {input_values.max(axis=0)}]"
        )

    # Simulate each input through the network
    output_values = []
    model.eval()
    device = torch.device("cpu")

    with torch.no_grad():
        for i, x in enumerate(input_values):
            # Create input tensor and encode
            x_tensor = torch.from_numpy(x).float().unsqueeze(0).to(device)
            encoded = encode_first_to_fire(x_tensor, num_steps=num_timesteps)

            # Forward pass through the model
            encoded_feat = encoded.squeeze(0).to(device)
            mem1 = model.lif1.init_leaky()
            mem2 = model.lif2.init_leaky()

            fc3_outputs = []
            for t in range(num_timesteps):
                x_t = encoded[:, :, t]
                cur1 = model.fc1(x_t)
                spk1, mem1 = model.lif1(cur1, mem1)
                cur2 = model.fc2(spk1)
                spk2, mem2 = model.lif2(cur2, mem2)
                out = model.fc3(spk2)
                fc3_outputs.append(out.squeeze(0))

            fc3_stack = torch.stack(fc3_outputs, dim=0)
            decoded_output = (
                decode_output(fc3_stack.unsqueeze(1)).detach().cpu().squeeze().item()
            )
            output_values.append(decoded_output)

            if verbose and (i + 1) % 10 == 0 and (i + 1) < len(input_values):
                print(f"  Simulated {i + 1}/{len(input_values)} vertices...")

    output_values = np.array(output_values)

    if verbose:
        print(f"\nExplicit enumeration complete!")
        print(
            f"  Output value range: [{output_values.min():.6f}, {output_values.max():.6f}]"
        )

    return output_values, input_values, input_vertices


def verify_symbolic_equivalence(
    symbolic_output_star, explicit_output_values, input_vertices, verbose=True
):
    """
    Verify that symbolic output matches explicit enumeration by substituting
    predicate values into symbolic expressions.

    Args:
        symbolic_output_star: Output Star from symbolic propagation
        explicit_output_values: Output values from explicit enumeration (scalar per vertex)
        input_vertices: Input predicate vertices (α values)
        verbose: Print verification details

    Returns:
        bool: True if results match within tolerance
    """
    if verbose:
        print("\n" + "=" * 70)
        print("VERIFICATION: Symbolic vs Explicit")
        print("=" * 70)

    if symbolic_output_star is None:
        print("❌ Symbolic output is None - cannot verify")
        return False

    # Check if symbolic output is actually symbolic
    if not symbolic_output_star.is_symbolic:
        print(
            "Warning: Output Star is not symbolic (may have been evaluated numerically)"
        )

    # Try to evaluate symbolic output at each input vertex
    try:
        symbolic_evaluated = []
        for i, alpha in enumerate(input_vertices):
            # Evaluate: x = V[:, 0] + sum_j (V[:, j+1] * alpha[j])
            x = symbolic_output_star.V[:, 0].copy()

            # If symbolic, substitute alpha values
            if symbolic_output_star.is_symbolic:
                import sympy as sp

                # Create substitution dict
                n_pred = symbolic_output_star.V.shape[1] - 1
                alpha_syms = [sp.Symbol(f"alpha_{j}") for j in range(n_pred)]
                subs_dict = {
                    alpha_syms[j]: float(alpha[j]) for j in range(len(alpha))
                }

                # Evaluate each component
                x_eval = np.zeros(len(x))
                for k in range(len(x)):
                    if isinstance(x[k], sp.Basic):
                        x_eval[k] = float(x[k].subs(subs_dict))
                    else:
                        x_eval[k] = float(x[k])
                    # Add generators
                    for j in range(n_pred):
                        gen = symbolic_output_star.V[k, j + 1]
                        if isinstance(gen, sp.Basic):
                            x_eval[k] += float(gen.subs(subs_dict)) * alpha[j]
                        else:
                            x_eval[k] += float(gen) * alpha[j]
                x = x_eval
            else:
                # Numeric evaluation
                n_pred = symbolic_output_star.V.shape[1] - 1
                for j in range(min(n_pred, len(alpha))):
                    x += symbolic_output_star.V[:, j + 1] * alpha[j]

            # For scalar output (regressor), take first element
            symbolic_evaluated.append(x[0] if len(x) > 0 else x)

        symbolic_evaluated = np.array(symbolic_evaluated)

        # Compare
        if verbose:
            print(f"\nSymbolic evaluated at {len(input_vertices)} vertices:")
            print(
                f"  Range: [{symbolic_evaluated.min():.6f}, {symbolic_evaluated.max():.6f}]"
            )
            print(f"\nExplicit enumeration:")
            print(
                f"  Range: [{explicit_output_values.min():.6f}, {explicit_output_values.max():.6f}]"
            )

        # Compute error
        max_error = np.abs(symbolic_evaluated - explicit_output_values).max()
        mean_error = np.abs(symbolic_evaluated - explicit_output_values).mean()

        if verbose:
            print(f"\nError analysis:")
            print(f"  Max absolute error: {max_error:.6e}")
            print(f"  Mean absolute error: {mean_error:.6e}")

        # Check if within tolerance
        tolerance = 1e-4
        matches = max_error < tolerance

        if verbose:
            if matches:
                print(
                    f"\n✅ VERIFICATION PASSED: Symbolic ≡ Explicit (error < {tolerance})"
                )
            else:
                print(
                    f"\n❌ VERIFICATION FAILED: Symbolic ≠ Explicit (error = {max_error} > {tolerance})"
                )

        return matches

    except Exception as e:
        if verbose:
            print(f"\n❌ Error during verification: {e}")
            import traceback

            traceback.print_exc()
        return False


def visualize_layer_by_layer(engine, input_star, save_path="ftf_star_rep_symb_regressor_layers.png"):
    """
    Create layer-by-layer visualization using the engine's built-in method.
    """
    try:
        print(f"\nGenerating layer-by-layer visualization...")
        engine.visualize_layer_by_layer(save_path=save_path, show=False)
        print(f"📊 Layer-by-layer visualization saved to: {save_path}")
        return True
    except Exception as e:
        print(f"⚠️  Could not generate layer-by-layer visualization: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run the complete demo for SNN regressor."""
    parser = argparse.ArgumentParser(
        description="Symbolic reachability analysis for SNN regressor"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/snn_regressor_final.pth"),
        help="Path to trained SNN regressor checkpoint",
    )
    parser.add_argument(
        "--anchor",
        type=float,
        nargs=2,
        default=[0.0, 0.0],
        help="Anchor input point (x1, x2)",
    )
    parser.add_argument(
        "--epsilon", type=float, default=0.1, help="Star set perturbation radius"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ftf_star_rep_symb_regressor.png"),
        help="Output path for visualization",
    )
    parser.add_argument(
        "--show", action="store_true", help="Show plots interactively"
    )

    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("FTF Star Representation: Symbolic Analysis of SNN Regressor")
    print("=" * 70)
    print("\nThis demo applies symbolic LIF propagation with case splitting")
    print("to a trained SNN regressor and verifies equivalence to explicit")
    print("vertex enumeration by substituting samples into symbolic expressions.")
    print("=" * 70)

    # Load model
    print(f"\n1. Loading SNN regressor from {args.checkpoint}...")
    try:
        model, checkpoint, container = load_model_with_container(args.checkpoint)
        num_timesteps = checkpoint.get("config", {}).get("num_steps", 25)
        print(f"   ✓ Model loaded (num_steps={num_timesteps})")
        print(f"   ✓ Network: {len(container)} layers")
    except Exception as e:
        print(f"   ❌ Failed to load model: {e}")
        return False

    # Create input Star
    anchor = np.array(args.anchor, dtype=np.float64)
    print(f"\n2. Creating input Star around anchor {anchor} with ε={args.epsilon}...")
    input_star = create_input_star(anchor, args.epsilon)
    num_vertices = 2 ** input_star.dim  # For box star
    print(f"   ✓ Input Star: {input_star.dim}D box with {num_vertices} vertices")

    # Symbolic reachability
    print("\n3. Computing reachability symbolically (case splitting)...")
    symbolic_output_star, engine, layer_outputs = symbolic_reachability_analysis(
        container, input_star, num_timesteps, verbose=True
    )

    if symbolic_output_star is None:
        print("\n⚠️  Symbolic propagation failed. Skipping verification.")
        print(f"\nLayer-by-layer results:")
        for key, val in layer_outputs.items():
            if val is not None:
                print(f"  ✅ {key}: Success")
            else:
                print(f"  ❌ {key}: Failed")
        return False

    # Explicit enumeration
    print("\n4. Computing reachability explicitly (vertex enumeration)...")
    explicit_output_values, input_values, input_vertices = explicit_vertex_enumeration(
        model, container, input_star, num_timesteps, verbose=True
    )

    # Verify equivalence
    print("\n5. Verifying symbolic ≡ explicit (substitution test)...")
    matches = verify_symbolic_equivalence(
        symbolic_output_star, explicit_output_values, input_vertices, verbose=True
    )

    # Layer-by-layer visualization
    print("\n6. Generating layer-by-layer visualization...")
    viz_success = visualize_layer_by_layer(
        engine, input_star, save_path=str(args.output.with_stem(args.output.stem + "_layers"))
    )

    # Summary
    print("\n" + "=" * 70)
    print("DEMO SUMMARY")
    print("=" * 70)
    print(f"Model: SNN Regressor ({num_timesteps} timesteps)")
    print(f"Input Star: {input_star.dim}D, anchor={anchor}, ε={args.epsilon}")
    print(f"Vertices enumerated: {len(input_vertices)}")
    print(
        f"Output range (explicit): [{explicit_output_values.min():.6f}, {explicit_output_values.max():.6f}]"
    )
    if symbolic_output_star and symbolic_output_star.state_lb is not None:
        print(
            f"Output range (symbolic): [{symbolic_output_star.state_lb[0]:.6f}, {symbolic_output_star.state_ub[0]:.6f}]"
        )
    print(f"Verification: {'✅ PASSED' if matches else '❌ FAILED'}")
    print(f"Layer-by-layer viz: {'✅ Generated' if viz_success else '❌ Failed'}")
    print("=" * 70)

    if matches:
        print(
            "\n🎉 Success! Symbolic propagation with case splitting is COMPLETE & EQUIVALENT"
        )
        print("   to explicit vertex enumeration on the SNN regressor!")
    else:
        print("\n⚠️  Warning: Results don't match. This may be due to:")
        print("   - Network complexity (too many timesteps/neurons for case splitting)")
        print("   - Implementation limitations")
        print("   - Numerical precision issues")

    return matches


if __name__ == "__main__":
    import sys

    success = main()
    sys.exit(0 if success else 1)
