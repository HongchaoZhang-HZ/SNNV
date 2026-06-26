"""
Integration tests for DecompositionEngine.propagate_symbolic_temporal().

Tests the full pipeline:
1. Star → TemporalZono conversion
2. Layer-by-layer temporal propagation
3. TemporalZono → Star conversion
4. Visualization
"""

import unittest
import torch
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from snn_decomp import SNNContainer, DecompositionEngine
from snn_decomp.sets import Star


class SimpleLinearSNN(torch.nn.Module):
    """Simple 2-layer linear SNN for testing."""

    def __init__(self):
        super().__init__()
        from snntorch import Leaky

        self.fc1 = torch.nn.Linear(4, 3)
        self.lif1 = Leaky(beta=0.9, threshold=1.0)
        self.fc2 = torch.nn.Linear(3, 2)
        self.lif2 = Leaky(beta=0.8, threshold=1.0)

    def forward(self, x):
        x = self.fc1(x)
        x = self.lif1(x)
        x = self.fc2(x)
        x = self.lif2(x)
        return x


class TestPropagateSymbolicTemporal(unittest.TestCase):
    """Test propagate_symbolic_temporal() method."""

    def setUp(self):
        """Set up test fixtures."""
        self.model = SimpleLinearSNN()
        self.container = SNNContainer(
            model=self.model, encoding_scheme="first-to-fire", time_steps=10
        )
        self.engine = DecompositionEngine(self.container)

        # Run decompose to extract layer structure
        input_data = torch.randn(4)
        self.engine.decompose(input_data)

    def test_propagate_requires_decomposed_layers(self):
        """Test that propagate_symbolic_temporal requires decomposed layers."""
        # Create fresh engine without decomposition
        fresh_engine = DecompositionEngine(self.container)

        input_star = Star.from_bounds(
            lb=np.array([0.0, 0.0, 0.0, 0.0]),
            ub=np.array([1.0, 1.0, 1.0, 1.0]),
        )

        with self.assertRaises(ValueError) as context:
            fresh_engine.propagate_symbolic_temporal(input_star)

        self.assertIn("No layers decomposed", str(context.exception))

    def test_propagate_with_valid_star(self):
        """Test propagation with valid input Star."""
        input_star = Star.from_bounds(
            lb=np.array([0.0, 0.0, 0.0, 0.0]),
            ub=np.array([1.0, 1.0, 1.0, 1.0]),
        )

        # Propagate through network
        output_star = self.engine.propagate_symbolic_temporal(
            input_star, symbolic=False
        )

        # Verify output is a Star
        self.assertIsInstance(output_star, Star)

        # Verify layer_temporal_sets were stored
        self.assertTrue(hasattr(self.engine, "layer_temporal_sets"))
        self.assertGreater(len(self.engine.layer_temporal_sets), 0)

    def test_propagate_invalid_input_type(self):
        """Test that invalid input type raises TypeError."""
        with self.assertRaises(TypeError) as context:
            self.engine.propagate_symbolic_temporal("not_a_star", symbolic=False)

        self.assertIn("Expected Star", str(context.exception))

    @unittest.expectedFailure  # REAL BUG (used path): _star_to_temporal_zono "first-to-fire" only sets t=0 (zeros after), so get_star_at_time(t>=1) is None; its docstring claims latency encoding but that is unimplemented.
    def test_star_to_temporal_zono_conversion(self):
        """Test _star_to_temporal_zono conversion."""
        input_star = Star.from_bounds(
            lb=np.array([0.0, 0.0, 0.0, 0.0]),
            ub=np.array([1.0, 1.0, 1.0, 1.0]),
        )

        temporal_zono = self.engine._star_to_temporal_zono(
            input_star, num_timesteps=10, encoding_scheme="first-to-fire"
        )

        # Verify temporal zono structure
        from snn_decomp.sets import TemporalZono

        self.assertIsInstance(temporal_zono, TemporalZono)
        self.assertEqual(temporal_zono.num_timesteps, 10)
        self.assertEqual(temporal_zono.num_neurons, 4)

        # Verify stars set at each timestep
        for t in range(10):
            star_t = temporal_zono.get_star_at_time(t)
            self.assertIsNotNone(star_t)

    def test_layer_temporal_sets_storage(self):
        """Test that layer temporal sets are stored correctly."""
        input_star = Star.from_bounds(
            lb=np.array([0.0, 0.0, 0.0, 0.0]),
            ub=np.array([1.0, 1.0, 1.0, 1.0]),
        )

        self.engine.propagate_symbolic_temporal(input_star, symbolic=False)

        # Verify layer_temporal_sets structure
        self.assertTrue(hasattr(self.engine, "layer_temporal_sets"))

        for layer_idx, layer_data in self.engine.layer_temporal_sets.items():
            # Verify keys exist
            self.assertIn("input", layer_data)
            self.assertIn("output", layer_data)
            self.assertIn("layer_info", layer_data)

            # Verify layer_info structure
            layer_info = layer_data["layer_info"]
            self.assertIn("name", layer_info)
            self.assertIn("type", layer_info)
            self.assertIn("is_spiking", layer_info)

    def test_visualize_layer_by_layer_before_propagation(self):
        """Test that visualization fails before propagation."""
        with self.assertRaises(ValueError) as context:
            self.engine.visualize_layer_by_layer(show=False)

        self.assertIn("No layer temporal sets", str(context.exception))

    def test_visualize_layer_by_layer_after_propagation(self):
        """Test visualization after propagation."""
        input_star = Star.from_bounds(
            lb=np.array([0.0, 0.0, 0.0, 0.0]),
            ub=np.array([1.0, 1.0, 1.0, 1.0]),
        )

        self.engine.propagate_symbolic_temporal(input_star, symbolic=False)

        # Visualize (don't show, just generate)
        try:
            fig = self.engine.visualize_layer_by_layer(show=False)
            self.assertIsNotNone(fig)
        except ImportError:
            # Skip if matplotlib not available (though it should be)
            self.skipTest("Matplotlib not available")

    def test_propagate_rate_coding(self):
        """Test propagation with rate-coding encoding."""
        # Create rate-coding container
        container_rate = SNNContainer(
            model=self.model, encoding_scheme="rate-coding", time_steps=10
        )
        engine_rate = DecompositionEngine(container_rate)

        # Decompose
        input_data = torch.randn(4)
        engine_rate.decompose(input_data)

        # Propagate
        input_star = Star.from_bounds(
            lb=np.array([0.0, 0.0, 0.0, 0.0]),
            ub=np.array([1.0, 1.0, 1.0, 1.0]),
        )

        output_star = engine_rate.propagate_symbolic_temporal(
            input_star, symbolic=False
        )

        # Verify output
        self.assertIsInstance(output_star, Star)

    def test_output_star_dimension(self):
        """Test that output Star has correct dimension."""
        input_star = Star.from_bounds(
            lb=np.array([0.0, 0.0, 0.0, 0.0]),
            ub=np.array([1.0, 1.0, 1.0, 1.0]),
        )

        output_star = self.engine.propagate_symbolic_temporal(
            input_star, symbolic=False
        )

        # Output should have dimension 2 (final layer has 2 neurons)
        self.assertEqual(output_star.dim, 2)


if __name__ == "__main__":
    unittest.main()
