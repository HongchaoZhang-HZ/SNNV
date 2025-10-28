"""
Symbolic First-to-Fire Star Representation Demo

Demonstrates symbolic LIF propagation with case splitting and verifies equivalence
to explicit vertex enumeration by:
1. Computing reachability symbolically (using case splitting)
2. Computing reachability explicitly (enumerating all input vertices)
3. Substituting sample values into symbolic expressions
4. Verifying both approaches produce identical results

This validates the completeness theorem: symbolic + case splitting ≡ explicit enumeration
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch

from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.DecompositionEngine import DecompositionEngine
from src.snn_decomp.sets.star import Star
from src.snn_decomp.sets.vertex_enum import enumerate_star_predicate_vertices


def create_tiny_mlp():
    """Create a tiny 1-layer MLP for demonstration (small enough for case splitting)."""
    import snntorch as snn
    import torch.nn as nn

    class TinyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            # Very small: 2 inputs → 2 outputs (single LIF layer)
            self.fc1 = nn.Linear(2, 2)
            self.lif1 = snn.Leaky(beta=0.9, threshold=1.0)

            # Initialize with small weights for predictable behavior
            with torch.no_grad():
                self.fc1.weight.data = torch.tensor(
                    [[0.5, 0.3], [0.4, 0.6]], dtype=torch.float32
                )
                self.fc1.bias.data = torch.tensor([0.2, 0.3], dtype=torch.float32)

        def forward(self, x):
            # x shape: (batch, time_steps, features)
            batch_size, time_steps, features = x.shape

            # Reset LIF states
            mem1 = self.lif1.init_leaky()

            spk1_rec = []

            for t in range(time_steps):
                cur1 = self.fc1(x[:, t, :])
                spk1, mem1 = self.lif1(cur1, mem1)

                spk1_rec.append(spk1)

            return torch.stack(spk1_rec, dim=1)  # (batch, time_steps, output_dim)

    return TinyMLP()


def create_input_star(epsilon=0.1):
    """
    Create input Star set for 2D input space - SPIKE INPUT (not current).

    For first-to-fire with spike input at t=0:
    - Input represents spike MAGNITUDES (or just binary spikes)
    - In this demo: spike values ∈ [0.5 - ε, 0.5 + ε]²
    - These get fed to Linear layer, producing current to LIF

    Returns Star: x = c + V·α where α ∈ [0, 1]²
    """
    center = np.array([0.5, 0.5])
    generators = np.array([[epsilon, 0.0], [0.0, epsilon]])

    # V = [center | generators]
    V = np.column_stack([center, generators])

    # No additional constraints (box only)
    C = np.zeros((0, 2), dtype=np.float64)
    d = np.zeros(0, dtype=np.float64)

    # Box bounds: α ∈ [0, 1]²
    pred_lb = np.array([0.0, 0.0])
    pred_ub = np.array([1.0, 1.0])

    star = Star(V=V, C=C, d=d, pred_lb=pred_lb, pred_ub=pred_ub)

    # Compute bounds
    star.estimate_ranges()

    return star


def symbolic_reachability_analysis(
    container, input_star, num_timesteps=3, verbose=True
):
    """
    Compute output reachability using symbolic LIF propagation with case splitting.

    Args:
        container: SNNContainer with trained model
        input_star: Input Star set (symbolic)
        num_timesteps: Number of time steps
        verbose: Print progress

    Returns:
        output_star: Output Star (or list of case Stars)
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

    output_star = engine.propagate_symbolic_temporal(input_star, symbolic=True)

    if verbose:
        print(f"\nSymbolic propagation complete!")
        print(f"  Output Star dimension: {output_star.dim}")
        if output_star.state_lb is not None:
            print(f"  Output bounds: [{output_star.state_lb}, {output_star.state_ub}]")

    return output_star, engine


def explicit_vertex_enumeration(container, input_star, num_timesteps=3, verbose=True):
    """
    Compute output reachability by explicitly enumerating all input vertices
    and simulating each through the network.

    Args:
        container: SNNContainer with trained model
        input_star: Input Star set
        num_timesteps: Number of time steps
        verbose: Print progress

    Returns:
        output_vertices: Array of output values (one per input vertex)
        input_vertices: Array of input vertices enumerated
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
    for i, alpha in enumerate(input_vertices):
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
    model = container.model
    model.eval()

    with torch.no_grad():
        for i, x in enumerate(input_values):
            # Create input tensor: (1, time_steps, features)
            # For first-to-fire: encode as spike train (spike at t=0)
            x_tensor = torch.zeros(1, num_timesteps, len(x))
            x_tensor[0, 0, :] = torch.from_numpy(x).float()

            # Forward pass
            output = model(x_tensor)  # (1, time_steps, output_dim)

            # Accumulate output (first-to-fire: sum over time)
            output_accumulated = output.sum(dim=1).squeeze().numpy()  # (output_dim,)
            output_values.append(output_accumulated)

            if verbose and (i + 1) % 10 == 0 and (i + 1) < len(input_values):
                print(f"  Simulated {i + 1}/{len(input_values)} vertices...")

    output_values = np.array(output_values)

    if verbose:
        print(f"\nExplicit enumeration complete!")
        print(
            f"  Output value range: [{output_values.min(axis=0)}, {output_values.max(axis=0)}]"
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
        explicit_output_values: Output values from explicit enumeration
        input_vertices: Input predicate vertices (α values)
        verbose: Print verification details

    Returns:
        bool: True if results match within tolerance
    """
    if verbose:
        print("\n" + "=" * 70)
        print("VERIFICATION: Symbolic vs Explicit")
        print("=" * 70)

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
                subs_dict = {alpha_syms[j]: float(alpha[j]) for j in range(len(alpha))}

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

            symbolic_evaluated.append(x)

        symbolic_evaluated = np.array(symbolic_evaluated)

        # Compare
        if verbose:
            print(f"\nSymbolic evaluated at {len(input_vertices)} vertices:")
            print(
                f"  Range: [{symbolic_evaluated.min(axis=0)}, {symbolic_evaluated.max(axis=0)}]"
            )
            print(f"\nExplicit enumeration:")
            print(
                f"  Range: [{explicit_output_values.min(axis=0)}, {explicit_output_values.max(axis=0)}]"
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
        return False


def visualize_comparison(
    symbolic_output_star, explicit_output_values, input_values, input_vertices
):
    """
    Visualize the comparison between symbolic and explicit approaches.

    Args:
        symbolic_output_star: Output Star from symbolic propagation
        explicit_output_values: Output values from explicit enumeration
        input_values: Input values (evaluated from vertices)
        input_vertices: Input predicate vertices
    """
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Plot 1: Input space
        ax = axes[0]
        ax.scatter(
            input_values[:, 0],
            input_values[:, 1],
            c=np.arange(len(input_values)),
            cmap="viridis",
            s=100,
            alpha=0.6,
        )
        ax.set_xlabel("Input Feature 1")
        ax.set_ylabel("Input Feature 2")
        ax.set_title("Input Vertices")
        ax.grid(True, alpha=0.3)

        # Plot 2: Output space
        ax = axes[1]
        scatter = ax.scatter(
            explicit_output_values[:, 0],
            explicit_output_values[:, 1],
            c=np.arange(len(explicit_output_values)),
            cmap="viridis",
            s=100,
            alpha=0.6,
            label="Explicit Enumeration",
        )

        # If symbolic output is available and numeric, overlay it
        if symbolic_output_star.state_lb is not None:
            # Draw bounding box
            lb = symbolic_output_star.state_lb
            ub = symbolic_output_star.state_ub
            rect = plt.Rectangle(
                (lb[0], lb[1]),
                ub[0] - lb[0],
                ub[1] - lb[1],
                fill=False,
                edgecolor="red",
                linewidth=2,
                label="Symbolic Bounds",
            )
            ax.add_patch(rect)

        ax.set_xlabel("Output Neuron 1")
        ax.set_ylabel("Output Neuron 2")
        ax.set_title("Output Reachable Set")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.colorbar(scatter, ax=ax, label="Vertex Index")
        plt.tight_layout()
        plt.savefig("ftf_star_rep_symb_demo_comparison.png", dpi=150)
        print("\n📊 Visualization saved to: ftf_star_rep_symb_demo_comparison.png")
        plt.show()

    except ImportError:
        print("\nNote: matplotlib not available for visualization")


def main():
    """Run the complete demo."""
    print("\n" + "=" * 70)
    print("FTF Star Representation: Symbolic vs Explicit Demo")
    print("=" * 70)
    print("\nThis demo verifies that symbolic LIF propagation with case splitting")
    print("produces EXACTLY the same results as explicit vertex enumeration.")
    print("=" * 70)

    # Configuration
    epsilon = 0.1  # Input perturbation
    num_timesteps = 3  # Keep small for case splitting

    # Create tiny MLP
    print("\n1. Creating tiny MLP (2 inputs → 3 hidden → 2 outputs)...")
    model = create_tiny_mlp()
    container = SNNContainer(
        model=model,
        time_steps=num_timesteps,
        encoding_scheme="first-to-fire",
    )
    print("   ✓ Model created")

    # Create input Star
    print(f"\n2. Creating input Star with ε={epsilon}...")
    input_star = create_input_star(epsilon=epsilon)
    print(f"   ✓ Input Star: 2D box with {2**2} vertices")

    # Symbolic reachability
    print("\n3. Computing reachability symbolically (case splitting)...")
    symbolic_output_star, engine = symbolic_reachability_analysis(
        container, input_star, num_timesteps=num_timesteps, verbose=True
    )

    # Explicit enumeration
    print("\n4. Computing reachability explicitly (vertex enumeration)...")
    explicit_output_values, input_values, input_vertices = explicit_vertex_enumeration(
        container, input_star, num_timesteps=num_timesteps, verbose=True
    )

    # Verify equivalence
    print("\n5. Verifying symbolic ≡ explicit...")
    matches = verify_symbolic_equivalence(
        symbolic_output_star, explicit_output_values, input_vertices, verbose=True
    )

    # Visualize comparison
    print("\n6. Generating comparison visualization...")
    visualize_comparison(
        symbolic_output_star, explicit_output_values, input_values, input_vertices
    )

    # Layer-by-layer visualization
    print("\n7. Generating layer-by-layer visualization...")
    try:
        engine.visualize_layer_by_layer(
            save_path="ftf_star_rep_symb_demo_layers.png", show=False
        )
        print("📊 Layer-by-layer visualization saved to: ftf_star_rep_symb_demo_layers.png")
    except Exception as e:
        print(f"⚠️  Could not generate layer-by-layer visualization: {e}")

    # Summary
    print("\n" + "=" * 70)
    print("DEMO SUMMARY")
    print("=" * 70)
    print(f"Input Star: {input_star.dim}D, {len(input_vertices)} vertices")
    print(f"Network: 2-layer MLP, {num_timesteps} timesteps")
    print(
        f"Symbolic cases: {engine.layer_temporal_sets.get(1, {}).get('output', None)}"
    )
    print(f"Explicit vertices simulated: {len(explicit_output_values)}")
    print(f"Verification: {'✅ PASSED' if matches else '❌ FAILED'}")
    print("=" * 70)

    if matches:
        print(
            "\n🎉 Success! Symbolic propagation with case splitting is COMPLETE & EQUIVALENT"
        )
        print("   to explicit vertex enumeration, as proven theoretically!")
    else:
        print("\n⚠️  Warning: Results don't match. Check implementation or tolerance.")

    return matches


if __name__ == "__main__":
    import sys

    success = main()
    sys.exit(0 if success else 1)
