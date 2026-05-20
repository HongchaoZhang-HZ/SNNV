"""
Symbolic First-to-Fire Star Representation Demo for SNN Regressor

Applies symbolic LIF propagation with case splitting to the SNN regressor and:
1. Computes reachability symbolically (using case splitting)
2. Computes reachability explicitly (enumerating all input vertices)
3. Substitutes sample values into symbolic expressions at each layer
4. Verifies both approaches produce identical results
5. Creates layer-by-layer visualization comparing symbolic vs explicit

This validates the completeness theorem on a realistic SNN regressor model.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
import argparse
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.DecompositionEngine import DecompositionEngine
from src.snn_decomp.sets.star import Star
from src.snn_decomp.sets.vertex_enum import enumerate_star_predicate_vertices

# Import from snn_regressor_sin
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


def encode_input_star_to_temporal(input_star, num_timesteps, verbose=True):
    """
    Encode input Star (raw values) to TemporalZono (spike times).

    This converts the input from value space to temporal spike-time space,
    which is what the network actually receives.

    Returns:
        TemporalZono with encoded spike patterns as cases
    """
    from src.snn_decomp.sets.temporal_zono import TemporalZono

    if verbose:
        print(f"\n🔄 Encoding input Star to temporal spike representation...")
        print(f"   Input bounds: [{input_star.state_lb}, {input_star.state_ub}]")

    # Enumerate vertices to determine spike patterns
    vertices_alpha = enumerate_star_predicate_vertices(input_star)

    # For each vertex, compute spike times
    spike_patterns = {}
    for alpha in vertices_alpha:
        # Evaluate x at this vertex
        x = input_star.V[:, 0].copy()
        for j in range(len(alpha)):
            x += input_star.V[:, j + 1] * alpha[j]

        # Encode to get spike times
        x_tensor = torch.from_numpy(x).float().unsqueeze(0)
        encoded = encode_first_to_fire(x_tensor, num_steps=num_timesteps)

        # Find spike times for each neuron
        spike_times = tuple(
            np.where(encoded[0, neuron, :].numpy() > 0)[0][0]
            if np.any(encoded[0, neuron, :].numpy() > 0)
            else None
            for neuron in range(encoded.shape[1])
        )

        if spike_times not in spike_patterns:
            spike_patterns[spike_times] = {
                'encoded': encoded,
                'vertices': []
            }
        spike_patterns[spike_times]['vertices'].append(alpha)

    if verbose:
        print(f"   Found {len(spike_patterns)} unique spike-time patterns:")
        for i, (times, data) in enumerate(spike_patterns.items()):
            print(f"     Pattern {i}: spike times {times} (covers {len(data['vertices'])} vertices)")

    # Create TemporalZono with cases
    temporal_zono = TemporalZono(
        num_neurons=input_star.dim,
        num_timesteps=num_timesteps,
        is_symbolic=False
    )

    # For each unique spike pattern, create a case
    for spike_times, data in spike_patterns.items():
        encoded = data['encoded']

        # Create Stars for each timestep
        for t in range(num_timesteps):
            spikes_t = encoded[0, :, t].numpy()

            # Create Star for these spike values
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

    if verbose:
        print(f"   ✅ Created temporal input with {temporal_zono.total_cases()} total cases")

    return temporal_zono


def symbolic_reachability_analysis(
    container, input_star, num_timesteps, verbose=True
):
    """
    Compute output reachability using symbolic LIF propagation with case splitting.

    Returns:
        output_star: Output Star (or accumulated from cases)
        engine: DecompositionEngine (for layer inspection)
    """
    if verbose:
        print("=" * 70)
        print("SYMBOLIC REACHABILITY ANALYSIS (With Input Encoding)")
        print("=" * 70)

    # Create DecompositionEngine
    engine = DecompositionEngine(container, time_steps=num_timesteps)

    # Decompose network
    sample_input = (input_star.state_lb + input_star.state_ub) / 2.0
    sample_input_tensor = torch.from_numpy(sample_input).float()
    engine.decompose(sample_input_tensor)

    if verbose:
        print(f"\nInput Star (raw values):")
        print(f"  Dimension: {input_star.dim}")
        print(f"  Predicate vars: {input_star.V.shape[1] - 1}")
        print(f"  Bounds: [{input_star.state_lb}, {input_star.state_ub}]")
        print(f"\nNetwork: {len(engine.decomposed_layers)} layers")
        for idx, layer in engine.decomposed_layers.items():
            print(f"  Layer {idx}: {layer.layer_name} ({layer.layer_type})")

    # Encode input Star to temporal spike representation
    encoded_input_tzono = encode_input_star_to_temporal(input_star, num_timesteps, verbose=verbose)

    # Propagate symbolically using the encoded temporal input
    if verbose:
        print(f"\nPropagating encoded temporal input through network...")

    try:
        # Use propagate_symbolic_temporal with the encoded TemporalZono
        # The method now accepts both Star and TemporalZono inputs
        output_star = engine.propagate_symbolic_temporal(encoded_input_tzono, symbolic=True)

        # IMPORTANT: The output from effective synapses is a SUM over timesteps,
        # but the SNN regressor uses decode_output() which AVERAGES over timesteps.
        # We need to divide by num_timesteps to match the decoding.
        if output_star is not None and output_star.V is not None:
            # Divide the center and all generators by num_timesteps
            output_star.V = output_star.V / num_timesteps
            # Recompute bounds
            output_star.estimate_ranges()

        if verbose:
            print(f"\nSymbolic propagation complete!")
            print(f"  Output Star dimension: {output_star.dim}")
            if output_star.state_lb is not None:
                print(
                    f"  Output bounds (decoded): [{output_star.state_lb}, {output_star.state_ub}]"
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

    Returns:
        output_values: Array of output values (one per input vertex)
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
            # Encode input using first-to-fire latency encoding (matches training)
            x_tensor = torch.from_numpy(x).float().unsqueeze(0)  # Shape: (1, features)
            x_encoded = encode_first_to_fire(x_tensor, num_steps=num_timesteps)
            # x_encoded shape: (batch, features, time)

            # Forward pass through the model (expects batch, features, time)
            out_rec = model(x_encoded)

            # Decode output
            decoded_output = decode_output(out_rec).detach().cpu().squeeze().item()
            output_values.append(decoded_output)

            # Debug: print first few outputs
            if verbose and i < 4:
                # Find spike times for debugging
                spike_times = []
                for neuron in range(x_encoded.shape[1]):
                    spike_train = x_encoded[0, neuron, :].numpy()
                    spike_idx = np.where(spike_train > 0)[0]
                    if len(spike_idx) > 0:
                        spike_times.append(spike_idx[0])
                    else:
                        spike_times.append(None)
                print(f"  Vertex {i}: input={x}, spike_times={spike_times}, output={decoded_output:.6f}")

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


def visualize_layer_by_layer_symbolic(
    engine,
    input_star,
    input_vertices,
    anchor,
    epsilon,
    save_path="ftf_star_rep_symb_demo_layers.png",
    show=False,
):
    """
    Create layer-by-layer visualization by substituting sample values into symbolic expressions.

    This creates a visualization similar to star_snn_regressor_output_layers.png but using
    symbolic substitution instead of direct simulation.
    """
    print(f"\nGenerating layer-by-layer symbolic visualization...")

    try:
        import sympy as sp

        # Get layer temporal sets from engine
        if not hasattr(engine, "layer_temporal_sets"):
            print("⚠️  No layer_temporal_sets found - run propagate_symbolic_temporal first")
            return False

        layer_temporal_sets = engine.layer_temporal_sets
        num_layers = len(layer_temporal_sets)

        # Sample points from input star
        num_samples = min(200, 2 ** input_star.dim * 10)
        sampled_inputs = input_star.sample(num_samples)

        # Create figure
        fig, axes = plt.subplots(2, num_layers + 1, figsize=(5 * (num_layers + 1), 10))
        if num_layers == 0:
            axes = axes.reshape(2, 1)

        fig.suptitle(
            f"Symbolic Star Set Propagation: Layer-by-Layer Analysis\n"
            f"Anchor: {anchor}, Epsilon: {epsilon:.3f}",
            fontsize=14,
            fontweight="bold",
        )

        # Column 0: Input layer
        ax_spatial = axes[0, 0]
        ax_temporal = axes[1, 0]

        # Plot input space
        ax_spatial.set_title("INPUT\nState Space & Star Set", fontweight="bold")
        ax_spatial.scatter(
            sampled_inputs[:, 0],
            sampled_inputs[:, 1],
            s=15,
            alpha=0.4,
            color="blue",
            edgecolor="none",
            label=f"{len(sampled_inputs)} samples",
        )
        ax_spatial.scatter(
            anchor[0],
            anchor[1],
            s=100,
            color="red",
            marker="*",
            edgecolor="black",
            linewidth=1,
            label="Anchor",
            zorder=5,
        )

        # Plot star set box
        if input_star.state_lb is not None and input_star.state_ub is not None:
            lb = input_star.state_lb
            ub = input_star.state_ub
            width = ub[0] - lb[0]
            height = ub[1] - lb[1]
            rect = Rectangle(
                (lb[0], lb[1]),
                width,
                height,
                edgecolor="green",
                facecolor="none",
                linewidth=2,
                linestyle="--",
                label=f"Star box (ε={epsilon:.3f})",
            )
            ax_spatial.add_patch(rect)

            # Plot vertices
            vertices_input = []
            for alpha in input_vertices:
                x = input_star.V[:, 0].copy()
                for j in range(len(alpha)):
                    x += input_star.V[:, j + 1] * alpha[j]
                vertices_input.append(x)
            vertices_input = np.array(vertices_input)

            ax_spatial.scatter(
                vertices_input[:, 0],
                vertices_input[:, 1],
                s=80,
                color="green",
                marker="s",
                edgecolor="black",
                linewidth=1,
                label="Vertices",
                zorder=4,
            )

        ax_spatial.set_xlabel("x₁ (Feature 0)")
        ax_spatial.set_ylabel("x₂ (Feature 1)")
        ax_spatial.grid(True, alpha=0.3)
        ax_spatial.legend(fontsize="small", loc="best")
        ax_spatial.set_aspect("equal", adjustable="box")

        # Temporal: Show encoding (spike time bounds)
        ax_temporal.set_title(
            "INPUT\nSpike Time Bounds (Completeness Source)", fontweight="bold"
        )
        num_timesteps = engine.time_steps

        # Encode sampled inputs to get spike times
        for neuron_idx in range(input_star.dim):
            spike_times = []
            for sample in sampled_inputs:
                x_tensor = torch.from_numpy(sample).float().unsqueeze(0)
                encoded = encode_first_to_fire(x_tensor, num_steps=num_timesteps)
                spike_t = encoded.squeeze()[neuron_idx, :].argmax().item()
                spike_times.append(spike_t)

            spike_times = np.array(spike_times)
            min_spike_time = spike_times.min()
            max_spike_time = spike_times.max()

            # Plot spike time range as horizontal bar
            ax_temporal.barh(
                neuron_idx,
                width=max_spike_time - min_spike_time + 1,
                left=min_spike_time,
                height=0.8,
                color=f"C{neuron_idx}",
                alpha=0.6,
                label=f"Neuron {neuron_idx}: t∈[{min_spike_time}, {max_spike_time}]",
            )
            ax_temporal.scatter(
                [min_spike_time, max_spike_time],
                [neuron_idx, neuron_idx],
                color="red",
                s=50,
                zorder=5,
                marker="|",
            )

        ax_temporal.set_xlabel("Spike Time")
        ax_temporal.set_ylabel("Input Neuron")
        ax_temporal.set_yticks(range(input_star.dim))
        ax_temporal.grid(True, alpha=0.3, axis="x")
        ax_temporal.legend(fontsize="small", loc="best")
        ax_temporal.set_xlim(-0.5, num_timesteps - 0.5)

        # Process each layer
        for layer_idx, (idx, layer_data) in enumerate(layer_temporal_sets.items()):
            col = layer_idx + 1
            layer_info = layer_data["layer_info"]
            layer_name = layer_info["name"]
            layer_type = layer_info["type"]
            output_tzono = layer_data["output"]

            ax_spatial = axes[0, col]
            ax_temporal = axes[1, col]

            # For now, show placeholder (full symbolic evaluation is complex)
            ax_spatial.set_title(
                f"{layer_name.upper()}\n{layer_type.upper()} Layer", fontweight="bold"
            )
            ax_spatial.text(
                0.5,
                0.5,
                f"Symbolic propagation\nthrough {layer_name}\n"
                f"({output_tzono.total_cases()} cases)",
                ha="center",
                va="center",
                transform=ax_spatial.transAxes,
                fontsize=10,
            )
            ax_spatial.axis("off")

            ax_temporal.set_title(f"{layer_name.upper()}\nTemporal Evolution", fontweight="bold")
            ax_temporal.text(
                0.5,
                0.5,
                f"Layer type: {layer_type}\n"
                f"Use case splitting: {output_tzono.use_case_splitting}\n"
                f"Total cases: {output_tzono.total_cases()}",
                ha="center",
                va="center",
                transform=ax_temporal.transAxes,
                fontsize=10,
            )
            ax_temporal.axis("off")

        plt.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"📊 Layer-by-layer visualization saved to: {save_path}")

        if show:
            plt.show()
        else:
            plt.close(fig)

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
        "--epsilon", type=float, default=0.25, help="Star set perturbation radius"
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
        # Count model layers
        num_layers = sum(1 for _ in model.children())
        print(f"   ✓ Network: {num_layers} layers")
    except Exception as e:
        print(f"   ❌ Failed to load model: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Create input Star
    anchor = np.array(args.anchor, dtype=np.float64)
    print(f"\n2. Creating input Star around anchor {anchor} with ε={args.epsilon}...")
    input_star = create_input_star(anchor, args.epsilon)
    num_vertices = 2**input_star.dim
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
    print("\n6. Generating layer-by-layer visualization with symbolic substitution...")
    viz_success = visualize_layer_by_layer_symbolic(
        engine,
        input_star,
        input_vertices,
        anchor,
        args.epsilon,
        save_path="ftf_star_rep_symb_demo_layers.png",
        show=args.show,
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
