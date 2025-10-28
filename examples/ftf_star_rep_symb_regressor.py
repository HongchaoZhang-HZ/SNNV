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

    # Propagate symbolically
    if verbose:
        print(f"\nPropagating symbolically through {num_timesteps} timesteps...")

    try:
        output_star = engine.propagate_symbolic_temporal(input_star, symbolic=True)

        if verbose:
            print(f"\nSymbolic propagation complete!")
            print(f"  Output Star dimension: {output_star.dim}")
            if output_star.state_lb is not None:
                print(
                    f"  Output bounds: [{output_star.state_lb}, {output_star.state_ub}]"
                )

        return output_star, engine

    except Exception as e:
        print(f"\n❌ Symbolic propagation failed: {e}")
        import traceback

        traceback.print_exc()
        return None, engine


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
                for j in range(len(alpha)):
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
        print(f"   ✓ Network: {len(container.layers)} layers")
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
    symbolic_output_star, engine = symbolic_reachability_analysis(
        container, input_star, num_timesteps, verbose=True
    )

    if symbolic_output_star is None:
        print("\n⚠️  Symbolic propagation failed. Skipping verification.")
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
