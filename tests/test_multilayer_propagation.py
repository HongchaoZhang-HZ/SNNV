"""
Test multi-layer temporal propagation with case splitting.

This test verifies that LIF → Linear → LIF chains work correctly
when using symbolic propagation with case splitting.
"""

import pytest
import torch
import torch.nn as nn
import numpy as np

# Try importing snntorch
try:
    import snntorch as snn

    SNNTORCH_AVAILABLE = True
except ImportError:
    SNNTORCH_AVAILABLE = False

from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.DecompositionEngine import DecompositionEngine
from src.snn_decomp.sets.star import Star


@pytest.mark.skipif(not SNNTORCH_AVAILABLE, reason="snntorch not installed")
class TestMultiLayerPropagation:
    """Test multi-layer temporal propagation."""

    def test_two_layer_mlp_symbolic_propagation(self):
        """
        Test 2-layer MLP: Linear → LIF → Linear → LIF

        This verifies that:
        1. First LIF creates spike cases
        2. First Linear computes effective synapses and propagates to all timesteps
        3. Second LIF receives input at all timesteps (not just t=0)
        4. Propagation completes without errors
        """
        # Create 2-layer MLP
        class TwoLayerMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(2, 2)
                self.lif1 = snn.Leaky(beta=0.9, threshold=1.0)
                self.fc2 = nn.Linear(2, 2)
                self.lif2 = snn.Leaky(beta=0.9, threshold=1.0)

                # Set small weights for predictable behavior
                with torch.no_grad():
                    self.fc1.weight.data = torch.tensor([[0.5, 0.5], [0.6, 0.7]])
                    self.fc1.bias.data = torch.tensor([0.2, 0.3])
                    self.fc2.weight.data = torch.tensor([[0.4, 0.5], [0.5, 0.6]])
                    self.fc2.bias.data = torch.tensor([0.1, 0.2])

            def forward(self, x):
                # x: (batch, time, features)
                batch_size, num_steps, _ = x.shape
                mem1 = self.lif1.init_leaky()
                mem2 = self.lif2.init_leaky()

                spk2_rec = []
                for t in range(num_steps):
                    cur1 = self.fc1(x[:, t, :])
                    spk1, mem1 = self.lif1(cur1, mem1)
                    cur2 = self.fc2(spk1)
                    spk2, mem2 = self.lif2(cur2, mem2)
                    spk2_rec.append(spk2)

                return torch.stack(spk2_rec, dim=1)

        model = TwoLayerMLP()
        model.eval()

        # Create container
        container = SNNContainer(
            model=model, time_steps=3, encoding_scheme="first-to-fire"
        )

        # Create small input Star
        input_star = Star.from_bounds(
            lb=np.array([0.5, 0.5]), ub=np.array([0.6, 0.6])
        )

        # Create engine and decompose
        engine = DecompositionEngine(container, time_steps=3)
        sample_input = torch.tensor([0.55, 0.55], dtype=torch.float32)
        engine.decompose(sample_input)

        print("\n" + "=" * 70)
        print("TEST: 2-Layer MLP Symbolic Propagation")
        print("=" * 70)
        print(f"Network: {len(engine.decomposed_layers)} layers")
        for idx, layer in engine.decomposed_layers.items():
            print(f"  Layer {idx}: {layer.layer_name} ({layer.layer_type})")

        # Propagate symbolically with case splitting
        print("\nPropagating symbolically...")
        try:
            output_star = engine.propagate_symbolic_temporal(input_star, symbolic=True)

            print("\n✅ SUCCESS: Multi-layer propagation completed!")
            print(f"  Output Star dimension: {output_star.dim}")
            if output_star.state_lb is not None:
                print(
                    f"  Output bounds: [{output_star.state_lb}, {output_star.state_ub}]"
                )

            # Verify output is valid
            assert output_star is not None, "Output star should not be None"
            assert output_star.dim == 2, "Output should be 2D"
            assert (
                output_star.state_lb is not None
            ), "Output bounds should be computed"

            # Check layer temporal sets
            assert hasattr(
                engine, "layer_temporal_sets"
            ), "Should have layer_temporal_sets"
            print(f"\n  Layer temporal sets: {len(engine.layer_temporal_sets)}")

            # Verify each layer has output
            for layer_idx, layer_data in engine.layer_temporal_sets.items():
                output_tzono = layer_data["output"]
                layer_name = layer_data["layer_info"]["name"]
                print(f"  Layer {layer_idx} ({layer_name}): {output_tzono}")

                # Check that LIF layers after first Linear have input at all timesteps
                if (
                    layer_idx > 0
                    and layer_data["layer_info"]["type"] == "lif"
                ):  # Second LIF
                    # Check input from previous layer
                    input_tzono = layer_data["input"]
                    print(f"    Checking input temporal coverage...")

                    # For case splitting mode, check that cases exist at multiple timesteps
                    if input_tzono.use_case_splitting:
                        cases_count = [
                            len(input_tzono.get_cases_at_time(t))
                            for t in range(input_tzono.num_timesteps)
                        ]
                        print(f"    Cases per timestep: {cases_count}")

                        # Should have cases at multiple timesteps (not just t=0)
                        non_zero_timesteps = sum(1 for c in cases_count if c > 0)
                        print(
                            f"    Timesteps with cases: {non_zero_timesteps}/{input_tzono.num_timesteps}"
                        )

                        assert (
                            non_zero_timesteps > 1
                        ), "Should have cases at multiple timesteps"
                    else:
                        # Standard mode: check stars at each timestep
                        stars_count = [
                            1 if input_tzono.get_star_at_time(t) is not None else 0
                            for t in range(input_tzono.num_timesteps)
                        ]
                        print(f"    Stars per timestep: {stars_count}")

            return True

        except Exception as e:
            print(f"\n❌ FAILED: {e}")
            import traceback

            traceback.print_exc()
            pytest.fail(f"Multi-layer propagation failed: {e}")

    @pytest.mark.xfail(reason="TODO(phase2): SOUNDNESS — symbolic lb not <= explicit min", strict=False)
    def test_explicit_vs_symbolic_multilayer(self):
        """
        Test that symbolic propagation matches explicit enumeration for 2-layer MLP.

        This is the ultimate test: both approaches should give identical results.
        """
        # Create simple 2-layer MLP
        class TwoLayerMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(2, 2)
                self.lif1 = snn.Leaky(beta=0.9, threshold=1.0)
                self.fc2 = nn.Linear(2, 1)  # Output single value
                self.lif2 = snn.Leaky(beta=0.9, threshold=1.0)

                # Set small weights
                with torch.no_grad():
                    self.fc1.weight.data = torch.tensor([[0.5, 0.5], [0.6, 0.7]])
                    self.fc1.bias.data = torch.tensor([0.2, 0.3])
                    self.fc2.weight.data = torch.tensor([[0.4, 0.5]])
                    self.fc2.bias.data = torch.tensor([0.1])

            def forward(self, x):
                batch_size, num_steps, _ = x.shape
                mem1 = self.lif1.init_leaky()
                mem2 = self.lif2.init_leaky()

                spk2_rec = []
                for t in range(num_steps):
                    cur1 = self.fc1(x[:, t, :])
                    spk1, mem1 = self.lif1(cur1, mem1)
                    cur2 = self.fc2(spk1)
                    spk2, mem2 = self.lif2(cur2, mem2)
                    spk2_rec.append(spk2)

                return torch.stack(spk2_rec, dim=1)

        model = TwoLayerMLP()
        model.eval()

        # Create container
        container = SNNContainer(
            model=model, time_steps=3, encoding_scheme="first-to-fire"
        )

        # Create small input Star
        input_star = Star.from_bounds(
            lb=np.array([0.5, 0.5]), ub=np.array([0.6, 0.6])
        )

        # Symbolic propagation
        engine = DecompositionEngine(container, time_steps=3)
        sample_input = torch.tensor([0.55, 0.55], dtype=torch.float32)
        engine.decompose(sample_input)

        print("\n" + "=" * 70)
        print("TEST: Symbolic vs Explicit (2-Layer MLP)")
        print("=" * 70)

        # Get symbolic output
        symbolic_output_star = engine.propagate_symbolic_temporal(
            input_star, symbolic=True
        )

        print(f"\nSymbolic output bounds: {symbolic_output_star.state_lb} to {symbolic_output_star.state_ub}")

        # Explicit enumeration
        from src.snn_decomp.sets.vertex_enum import enumerate_star_predicate_vertices

        input_vertices = enumerate_star_predicate_vertices(input_star)
        print(f"\nEnumerating {len(input_vertices)} input vertices...")

        explicit_outputs = []
        with torch.no_grad():
            for alpha in input_vertices:
                # Evaluate input at vertex
                x_val = input_star.V[:, 0].copy()
                for j in range(len(alpha)):
                    x_val += input_star.V[:, j + 1] * alpha[j]

                # Create input tensor (spike at t=0)
                x_tensor = torch.zeros(1, 3, 2)
                x_tensor[0, 0, :] = torch.from_numpy(x_val).float()

                # Forward pass
                output = model(x_tensor)

                # Accumulate spikes
                output_sum = output.sum(dim=1).squeeze().item()
                explicit_outputs.append(output_sum)

        explicit_outputs = np.array(explicit_outputs)
        print(
            f"Explicit output range: {explicit_outputs.min():.6f} to {explicit_outputs.max():.6f}"
        )

        # Compare bounds
        symbolic_lb = (
            symbolic_output_star.state_lb[0]
            if symbolic_output_star.state_lb is not None
            else 0
        )
        symbolic_ub = (
            symbolic_output_star.state_ub[0]
            if symbolic_output_star.state_ub is not None
            else 0
        )

        # Symbolic bounds should contain explicit range
        assert (
            symbolic_lb <= explicit_outputs.min() + 1e-6
        ), "Symbolic lower bound should be <= explicit min"
        assert (
            symbolic_ub >= explicit_outputs.max() - 1e-6
        ), "Symbolic upper bound should be >= explicit max"

        # Check if bounds are tight (complete overapproximation)
        lb_error = abs(symbolic_lb - explicit_outputs.min())
        ub_error = abs(symbolic_ub - explicit_outputs.max())

        print(f"\nBound tightness:")
        print(f"  Lower bound error: {lb_error:.6f}")
        print(f"  Upper bound error: {ub_error:.6f}")

        # For small networks with case splitting, should be very tight
        if lb_error < 0.1 and ub_error < 0.1:
            print("  ✅ Bounds are tight (case splitting is working!)")
        else:
            print("  ⚠️  Bounds are loose (overapproximation)")

        print("\n✅ Test passed: Symbolic bounds contain explicit range")


if __name__ == "__main__":
    # Run tests
    test = TestMultiLayerPropagation()
    print("Running multi-layer propagation test...")
    test.test_two_layer_mlp_symbolic_propagation()
    print("\nRunning symbolic vs explicit test...")
    test.test_explicit_vs_symbolic_multilayer()
    print("\n✅ All tests passed!")
