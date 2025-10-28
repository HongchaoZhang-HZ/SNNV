"""
Unit tests for DecomposedLayer temporal propagation.

Tests the propagate_temporal_zono() method and layer-specific propagation.
"""

import unittest
import torch
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from snn_decomp import DecomposedLayer
from snn_decomp.sets import Star, TemporalZono


class TestDecomposedLayerTemporalPropagation(unittest.TestCase):
    """Test temporal zonotope propagation through DecomposedLayer."""

    def setUp(self):
        """Set up test fixtures."""
        self.num_timesteps = 10
        self.input_dim = 4
        self.output_dim = 3

    def test_linear_layer_propagation(self):
        """Test propagation through Linear layer."""
        # Create a simple linear layer
        weight = torch.randn(self.output_dim, self.input_dim)
        bias = torch.randn(self.output_dim)

        layer = DecomposedLayer(
            layer_idx=0,
            layer_name="fc1",
            layer_type="Linear",
            parameters={"weight": weight, "bias": bias},
            input_shape=(self.input_dim,),
            output_shape=(self.output_dim,),
            is_spiking=False,
        )

        # Create input TemporalZono with a simple Star at each timestep
        input_tzono = TemporalZono(
            num_timesteps=self.num_timesteps,
            num_neurons=self.input_dim,
            is_symbolic=False,
            layer_type="linear",
        )

        # Set stars at each timestep
        for t in range(self.num_timesteps):
            # Simple star: x = [1, 1, 1, 1] + identity matrix * alpha
            V = np.eye(self.input_dim, self.input_dim + 1)
            V[:, 0] = 1.0  # center
            C = np.zeros((0, self.input_dim))
            d = np.zeros(0)
            star = Star(V=V, C=C, d=d)
            input_tzono.set_star_at_time(t, star)

        # Propagate through layer
        output_tzono = layer.propagate_temporal_zono(input_tzono, symbolic=False)

        # Verify output
        self.assertIsInstance(output_tzono, TemporalZono)
        self.assertEqual(output_tzono.num_timesteps, self.num_timesteps)
        self.assertEqual(output_tzono.num_neurons, self.output_dim)

        # Verify intermediate temporal sets stored
        self.assertIsNotNone(layer.intermediate_temporal_sets)
        self.assertEqual(len(layer.intermediate_temporal_sets), 2)
        self.assertEqual(layer.intermediate_temporal_sets[0]["stage"], "input")
        self.assertEqual(layer.intermediate_temporal_sets[1]["stage"], "output")

    def test_lif_layer_propagation_numeric(self):
        """Test propagation through LIF layer (numeric mode)."""
        layer = DecomposedLayer(
            layer_idx=1,
            layer_name="lif1",
            layer_type="Leaky",
            parameters={},
            input_shape=(self.input_dim,),
            output_shape=(self.input_dim,),
            is_spiking=True,
            lif_dynamics={
                "beta": 0.9,
                "threshold": 1.0,
                "encoding_scheme": "rate-coding",
            },
        )

        # Create input TemporalZono
        input_tzono = TemporalZono(
            num_timesteps=self.num_timesteps,
            num_neurons=self.input_dim,
            is_symbolic=False,
            layer_type="lif",
        )

        # Set stars at each timestep
        for t in range(self.num_timesteps):
            V = np.eye(self.input_dim, self.input_dim + 1)
            V[:, 0] = 0.5  # center
            C = np.zeros((0, self.input_dim))
            d = np.zeros(0)
            star = Star(V=V, C=C, d=d)
            input_tzono.set_star_at_time(t, star)

        # Propagate through layer (numeric mode)
        output_tzono = layer.propagate_temporal_zono(input_tzono, symbolic=False)

        # Verify output
        self.assertIsInstance(output_tzono, TemporalZono)
        self.assertEqual(output_tzono.num_timesteps, self.num_timesteps)
        self.assertEqual(output_tzono.num_neurons, self.input_dim)

    def test_lif_layer_missing_dynamics(self):
        """Test LIF layer raises error if lif_dynamics is None."""
        layer = DecomposedLayer(
            layer_idx=1,
            layer_name="lif1",
            layer_type="Leaky",
            parameters={},
            input_shape=(self.input_dim,),
            output_shape=(self.input_dim,),
            is_spiking=True,
            lif_dynamics=None,  # Missing LIF dynamics
        )

        input_tzono = TemporalZono(
            num_timesteps=self.num_timesteps,
            num_neurons=self.input_dim,
            is_symbolic=False,
            layer_type="lif",
        )

        with self.assertRaises(ValueError) as context:
            layer.propagate_temporal_zono(input_tzono, symbolic=False)

        self.assertIn("LIF layer", str(context.exception))
        self.assertIn("no LIF dynamics", str(context.exception))

    def test_unsupported_layer_type(self):
        """Test unsupported layer type raises NotImplementedError."""
        layer = DecomposedLayer(
            layer_idx=2,
            layer_name="unknown",
            layer_type="UnsupportedLayer",
            parameters={},
            input_shape=(self.input_dim,),
            output_shape=(self.output_dim,),
            is_spiking=False,
        )

        input_tzono = TemporalZono(
            num_timesteps=self.num_timesteps,
            num_neurons=self.input_dim,
            is_symbolic=False,
            layer_type="linear",
        )

        with self.assertRaises(NotImplementedError) as context:
            layer.propagate_temporal_zono(input_tzono, symbolic=False)

        self.assertIn("not implemented", str(context.exception).lower())

    def test_invalid_input_type(self):
        """Test invalid input type raises TypeError."""
        layer = DecomposedLayer(
            layer_idx=0,
            layer_name="fc1",
            layer_type="Linear",
            parameters={"weight": torch.randn(3, 4), "bias": torch.randn(3)},
            input_shape=(self.input_dim,),
            output_shape=(self.output_dim,),
            is_spiking=False,
        )

        # Pass invalid input (not TemporalZono)
        with self.assertRaises(TypeError) as context:
            layer.propagate_temporal_zono("not_a_temporal_zono", symbolic=False)

        self.assertIn("Expected TemporalZono", str(context.exception))

    def test_intermediate_storage_accumulation(self):
        """Test that intermediate_temporal_sets accumulates across multiple calls."""
        weight = torch.randn(self.output_dim, self.input_dim)
        bias = torch.randn(self.output_dim)

        layer = DecomposedLayer(
            layer_idx=0,
            layer_name="fc1",
            layer_type="Linear",
            parameters={"weight": weight, "bias": bias},
            input_shape=(self.input_dim,),
            output_shape=(self.output_dim,),
            is_spiking=False,
        )

        # Create input TemporalZono
        input_tzono = TemporalZono(
            num_timesteps=self.num_timesteps,
            num_neurons=self.input_dim,
            is_symbolic=False,
            layer_type="linear",
        )

        for t in range(self.num_timesteps):
            V = np.eye(self.input_dim, self.input_dim + 1)
            V[:, 0] = 1.0
            C = np.zeros((0, self.input_dim))
            d = np.zeros(0)
            star = Star(V=V, C=C, d=d)
            input_tzono.set_star_at_time(t, star)

        # First propagation
        layer.propagate_temporal_zono(input_tzono, symbolic=False)
        self.assertEqual(len(layer.intermediate_temporal_sets), 2)

        # Second propagation
        layer.propagate_temporal_zono(input_tzono, symbolic=False)
        self.assertEqual(
            len(layer.intermediate_temporal_sets), 4
        )  # Accumulated from both calls


if __name__ == "__main__":
    unittest.main()
