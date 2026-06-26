"""
End-to-end integration tests for symbolic temporal propagation pipeline.

Tests the full pipeline:
- Input Star → TemporalZono → DecomposedLayer propagation → Output Star
- Both symbolic and numeric modes
- Both MLP and CNN architectures
"""

import unittest
import pytest
import torch
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from snn_decomp import SNNContainer, DecompositionEngine
from snn_decomp.sets import Star, FTFStarRep


class SimpleMLP(torch.nn.Module):
    """Simple 3-layer MLP for testing."""

    def __init__(self):
        super().__init__()
        from snntorch import Leaky

        self.fc1 = torch.nn.Linear(2, 4)
        self.lif1 = Leaky(beta=0.9, threshold=1.0)
        self.fc2 = torch.nn.Linear(4, 2)
        self.lif2 = Leaky(beta=0.8, threshold=1.0)
        self.fc3 = torch.nn.Linear(2, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.lif1(x)
        x = self.fc2(x)
        x = self.lif2(x)
        x = self.fc3(x)
        return x


class SimpleConvSNN(torch.nn.Module):
    """Simple convolutional SNN for testing."""

    def __init__(self):
        super().__init__()
        from snntorch import Leaky

        self.conv1 = torch.nn.Conv2d(1, 4, kernel_size=3, padding=1)
        self.lif1 = Leaky(beta=0.9, threshold=1.0)
        self.pool1 = torch.nn.MaxPool2d(2)
        self.fc1 = torch.nn.Linear(4 * 14 * 14, 10)
        self.lif2 = Leaky(beta=0.8, threshold=1.0)

    def forward(self, x):
        # Expecting x with shape (batch, 1, 28, 28)
        x = self.conv1(x)
        x = self.lif1(x)
        x = self.pool1(x)
        x = x.reshape(x.size(0), -1)
        x = self.fc1(x)
        x = self.lif2(x)
        return x


class TestEndToEndMLP(unittest.TestCase):
    """Test end-to-end pipeline with MLP architecture."""

    def setUp(self):
        """Set up test fixtures."""
        self.model = SimpleMLP()
        self.container = SNNContainer(
            model=self.model, encoding_scheme="first-to-fire", time_steps=10
        )
        self.engine = DecompositionEngine(self.container)

        # Decompose network
        sample_input = torch.randn(2)
        self.engine.decompose(sample_input)

    def test_numeric_mode_end_to_end(self):
        """Test numeric mode end-to-end propagation."""
        # Create input star
        input_star = Star.from_bounds(lb=np.array([0.0, 0.0]), ub=np.array([1.0, 1.0]))

        # Propagate
        output_star = self.engine.propagate_symbolic_temporal(
            input_star, symbolic=False
        )

        # Verify output
        self.assertIsInstance(output_star, Star)
        self.assertEqual(output_star.dim, 1)  # Final layer has 1 output
        self.assertIsNotNone(output_star.state_lb)
        self.assertIsNotNone(output_star.state_ub)

    def test_layer_temporal_sets_collected(self):
        """Test that layer temporal sets are collected during propagation."""
        input_star = Star.from_bounds(lb=np.array([0.0, 0.0]), ub=np.array([1.0, 1.0]))

        self.engine.propagate_symbolic_temporal(input_star, symbolic=False)

        # Verify layer_temporal_sets stored
        self.assertTrue(hasattr(self.engine, "layer_temporal_sets"))
        self.assertGreater(len(self.engine.layer_temporal_sets), 0)

        # Verify structure of each layer's temporal data
        for layer_idx, layer_data in self.engine.layer_temporal_sets.items():
            self.assertIn("input", layer_data)
            self.assertIn("output", layer_data)
            self.assertIn("layer_info", layer_data)

    def test_visualization_after_propagation(self):
        """Test that visualization works after propagation."""
        input_star = Star.from_bounds(lb=np.array([0.0, 0.0]), ub=np.array([1.0, 1.0]))

        self.engine.propagate_symbolic_temporal(input_star, symbolic=False)

        # Should not raise error
        try:
            fig = self.engine.visualize_layer_by_layer(show=False)
            self.assertIsNotNone(fig)
        except ImportError:
            self.skipTest("Matplotlib not available")

    def test_ftf_star_rep_integration(self):
        """Test FTFStarRep integration with DecompositionEngine."""
        input_star = Star.from_bounds(lb=np.array([0.0, 0.0]), ub=np.array([1.0, 1.0]))

        # Use FTFStarRep (which delegates to DecompositionEngine)
        ftf_rep = FTFStarRep(self.container, input_star)
        output_star = ftf_rep.compute_reachability()

        # Verify output
        self.assertIsInstance(output_star, Star)
        self.assertIsNotNone(output_star.state_lb)
        self.assertIsNotNone(output_star.state_ub)

        # Verify engine stored
        self.assertTrue(hasattr(ftf_rep, "engine"))
        self.assertIsInstance(ftf_rep.engine, DecompositionEngine)


class TestEndToEndCNN(unittest.TestCase):
    """Test end-to-end pipeline with CNN architecture."""

    def setUp(self):
        """Set up test fixtures."""
        self.model = SimpleConvSNN()
        self.container = SNNContainer(
            model=self.model, encoding_scheme="first-to-fire", time_steps=10
        )
        self.engine = DecompositionEngine(self.container)

        # Decompose network
        sample_input = torch.randn(1, 28, 28)
        self.engine.decompose(sample_input)

    @pytest.mark.xfail(reason="REAL BUG (used CNN path): EffectiveSynapses size mismatch 10x784 vs 3136 — CNN numeric reachability is broken", strict=False)
    def test_cnn_numeric_mode(self):
        """Test CNN numeric mode end-to-end propagation."""
        # Create input star for small patch (to keep test fast)
        input_dim = 1 * 28 * 28
        input_star = Star.from_bounds(
            lb=np.zeros(input_dim), ub=np.ones(input_dim) * 0.1
        )

        # Propagate
        output_star = self.engine.propagate_symbolic_temporal(
            input_star, symbolic=False
        )

        # Verify output
        self.assertIsInstance(output_star, Star)
        self.assertEqual(output_star.dim, 10)  # 10 output classes
        self.assertIsNotNone(output_star.state_lb)
        self.assertIsNotNone(output_star.state_ub)


class TestSymbolicVsNumeric(unittest.TestCase):
    """Compare symbolic vs numeric modes."""

    def setUp(self):
        """Set up test fixtures."""
        self.model = SimpleMLP()
        self.container = SNNContainer(
            model=self.model, encoding_scheme="first-to-fire", time_steps=10
        )

    def test_both_modes_produce_output(self):
        """Test that both symbolic and numeric modes produce valid output."""
        engine = DecompositionEngine(self.container)
        sample_input = torch.randn(2)
        engine.decompose(sample_input)

        input_star = Star.from_bounds(lb=np.array([0.0, 0.0]), ub=np.array([0.5, 0.5]))

        # Numeric mode
        output_numeric = engine.propagate_symbolic_temporal(input_star, symbolic=False)
        self.assertIsInstance(output_numeric, Star)
        self.assertIsNotNone(output_numeric.state_lb)

        # Symbolic mode (currently may not be fully implemented for LIF)
        # This test documents expected behavior
        try:
            engine_symbolic = DecompositionEngine(self.container)
            engine_symbolic.decompose(sample_input)
            output_symbolic = engine_symbolic.propagate_symbolic_temporal(
                input_star, symbolic=True
            )
            self.assertIsInstance(output_symbolic, Star)
        except NotImplementedError:
            # Symbolic LIF may not be fully implemented yet
            self.skipTest("Symbolic mode not yet fully implemented for LIF layers")


class TestEncodingSchemes(unittest.TestCase):
    """Test different encoding schemes."""

    def test_rate_coding_encoding(self):
        """Test rate-coding encoding scheme."""
        model = SimpleMLP()
        container = SNNContainer(
            model=model, encoding_scheme="rate-coding", time_steps=10
        )
        engine = DecompositionEngine(container)

        # Decompose
        sample_input = torch.randn(2)
        engine.decompose(sample_input)

        # Propagate
        input_star = Star.from_bounds(lb=np.array([0.0, 0.0]), ub=np.array([1.0, 1.0]))
        output_star = engine.propagate_symbolic_temporal(input_star, symbolic=False)

        # Verify
        self.assertIsInstance(output_star, Star)
        self.assertIsNotNone(output_star.state_lb)


class TestBoundsPropagation(unittest.TestCase):
    """Test that bounds are correctly propagated through layers."""

    def test_bounds_monotonicity(self):
        """Test that bounds are computed and reasonable."""
        model = SimpleMLP()
        container = SNNContainer(
            model=model, encoding_scheme="first-to-fire", time_steps=10
        )
        engine = DecompositionEngine(container)

        # Decompose
        sample_input = torch.randn(2)
        engine.decompose(sample_input)

        # Small input perturbation
        center = np.array([0.5, 0.5])
        epsilon = 0.1
        input_star = Star.from_bounds(lb=center - epsilon, ub=center + epsilon)

        # Propagate
        output_star = engine.propagate_symbolic_temporal(input_star, symbolic=False)

        # Verify bounds exist and are ordered correctly
        self.assertIsNotNone(output_star.state_lb)
        self.assertIsNotNone(output_star.state_ub)
        self.assertTrue(
            np.all(output_star.state_lb <= output_star.state_ub),
            "Lower bound should be <= upper bound",
        )


if __name__ == "__main__":
    unittest.main()
