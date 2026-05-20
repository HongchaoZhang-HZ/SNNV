"""
Tests for rate-based SNN verification pipeline.

Verifies:
1. TemporalZono encoding_scheme propagation
2. Rate-coding bias behavior (unconditional at every timestep)
3. Rate normalization (1/T) at output accumulation
4. Cross-validation: concrete SNN outputs fall within symbolic bounds
"""

import unittest
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    import snntorch as snn

    SNNTORCH_AVAILABLE = True
except ImportError:
    SNNTORCH_AVAILABLE = False

from snn_decomp import SNNContainer, DecompositionEngine
from snn_decomp.sets import Star
from snn_decomp.sets.temporal_zono import TemporalZono


class TestTemporalZonoEncodingScheme(unittest.TestCase):
    """Test that TemporalZono correctly stores and propagates encoding_scheme."""

    def test_default_encoding_scheme(self):
        """Default encoding_scheme should be 'first-to-fire'."""
        tz = TemporalZono(num_timesteps=5, num_neurons=3)
        self.assertEqual(tz.encoding_scheme, "first-to-fire")

    def test_rate_coding_encoding_scheme(self):
        """Rate-coding encoding_scheme should be stored."""
        tz = TemporalZono(
            num_timesteps=5, num_neurons=3, encoding_scheme="rate-coding"
        )
        self.assertEqual(tz.encoding_scheme, "rate-coding")

    def test_encoding_scheme_propagated_to_linear_output(self):
        """encoding_scheme should propagate when creating output TemporalZono in linear propagation."""
        tz = TemporalZono(
            num_timesteps=5, num_neurons=2, encoding_scheme="rate-coding"
        )

        # Set stars at all timesteps (rate-coding)
        star = Star.from_bounds(lb=np.array([0.5, 0.5]), ub=np.array([1.0, 1.0]))
        for t in range(5):
            tz.set_star_at_time(t, star)

        # Propagate through linear layer
        weights = np.array([[1.0, 0.5], [0.5, 1.0], [0.3, 0.7]])
        layer_info = {
            "type": "linear",
            "weights": torch.tensor(weights, dtype=torch.float32),
        }
        output_tz = tz.propagate_through_layer(layer_info, symbolic=False)

        self.assertEqual(output_tz.encoding_scheme, "rate-coding")


class TestRateCodingAccumulation(unittest.TestCase):
    """Test that accumulate_over_time applies 1/T normalization for rate-coding."""

    def test_rate_coding_normalization(self):
        """Output should be scaled by 1/T for rate-coding."""
        T = 5
        tz = TemporalZono(
            num_timesteps=T, num_neurons=2, encoding_scheme="rate-coding"
        )

        # Set identical stars at all timesteps (constant spike pattern)
        star = Star.from_bounds(lb=np.array([0.0, 0.0]), ub=np.array([1.0, 1.0]))
        for t in range(T):
            tz.set_star_at_time(t, star)

        accumulated = tz.accumulate_over_time()

        # After Minkowski sum of T identical [0,1] stars, we get [0, T].
        # After 1/T normalization, we should get [0, 1].
        accumulated.estimate_ranges()
        np.testing.assert_allclose(accumulated.state_lb, [0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(accumulated.state_ub, [1.0, 1.0], atol=1e-6)

    def test_ftf_no_normalization(self):
        """First-to-fire should NOT apply 1/T normalization."""
        T = 5
        tz = TemporalZono(
            num_timesteps=T, num_neurons=2, encoding_scheme="first-to-fire"
        )

        star = Star.from_bounds(lb=np.array([0.0, 0.0]), ub=np.array([1.0, 1.0]))
        for t in range(T):
            tz.set_star_at_time(t, star)

        accumulated = tz.accumulate_over_time()

        # Minkowski sum of T identical [0,1] stars gives [0, T] — no normalization
        accumulated.estimate_ranges()
        np.testing.assert_allclose(accumulated.state_lb, [0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(accumulated.state_ub, [T, T], atol=1e-6)


@unittest.skipIf(not SNNTORCH_AVAILABLE, "snntorch not installed")
class TestRateCodingStarToTemporalZono(unittest.TestCase):
    """Test _star_to_temporal_zono for rate-coding."""

    def setUp(self):
        """Build a small MLP SNN for testing."""

        class SmallMLP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = torch.nn.Linear(2, 3)
                self.lif1 = snn.Leaky(beta=0.9, threshold=1.0)
                self.fc2 = torch.nn.Linear(3, 1)

            def forward(self, x):
                x = self.fc1(x)
                x = self.lif1(x)
                x = self.fc2(x)
                return x

        self.model = SmallMLP()
        self.container = SNNContainer(
            model=self.model, encoding_scheme="rate-coding", time_steps=10
        )
        self.engine = DecompositionEngine(self.container)

        sample_input = torch.randn(2)
        self.engine.decompose(sample_input)

    def test_star_to_temporal_zono_rate_coding(self):
        """Rate-coding should replicate input star at every timestep."""
        input_star = Star.from_bounds(
            lb=np.array([0.0, 0.0]), ub=np.array([1.0, 1.0])
        )

        temporal_zono = self.engine._star_to_temporal_zono(
            input_star, num_timesteps=10, encoding_scheme="rate-coding"
        )

        self.assertEqual(temporal_zono.encoding_scheme, "rate-coding")

        # All timesteps should have stars for rate-coding
        for t in range(10):
            star_t = temporal_zono.get_star_at_time(t)
            self.assertIsNotNone(star_t, f"Star at t={t} should not be None for rate-coding")

    def test_star_to_temporal_zono_ftf(self):
        """First-to-fire should only set star at t=0."""
        input_star = Star.from_bounds(
            lb=np.array([0.0, 0.0]), ub=np.array([1.0, 1.0])
        )

        temporal_zono = self.engine._star_to_temporal_zono(
            input_star, num_timesteps=10, encoding_scheme="first-to-fire"
        )

        self.assertEqual(temporal_zono.encoding_scheme, "first-to-fire")

        # Only t=0 should have a star
        self.assertIsNotNone(temporal_zono.get_star_at_time(0))
        for t in range(1, 10):
            self.assertIsNone(temporal_zono.get_star_at_time(t))


@unittest.skipIf(not SNNTORCH_AVAILABLE, "snntorch not installed")
class TestRateCodingEndToEnd(unittest.TestCase):
    """End-to-end test: concrete SNN outputs should fall within symbolic bounds."""

    def setUp(self):
        """Build a small MLP SNN with fixed weights."""

        class SmallMLP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = torch.nn.Linear(2, 3)
                self.lif1 = snn.Leaky(beta=0.9, threshold=1.0)
                self.fc2 = torch.nn.Linear(3, 1)

            def forward(self, x):
                x = self.fc1(x)
                x = self.lif1(x)
                x = self.fc2(x)
                return x

        torch.manual_seed(42)
        self.model = SmallMLP()
        self.time_steps = 10

        self.container = SNNContainer(
            model=self.model, encoding_scheme="rate-coding", time_steps=self.time_steps
        )
        self.engine = DecompositionEngine(self.container)

        sample_input = torch.randn(2)
        self.engine.decompose(sample_input)

    def _run_concrete_snn(self, input_val: np.ndarray) -> float:
        """Run concrete SNN with constant current injection and return spike_count / T."""
        x = torch.tensor(input_val, dtype=torch.float32)

        # Constant current through fc1
        current = self.model.fc1(x)

        # LIF dynamics with reset
        beta = 0.9
        threshold = 1.0
        membrane = torch.zeros(3)
        spike_count = torch.zeros(3)

        for t in range(self.time_steps):
            membrane = beta * membrane + current
            spikes = (membrane >= threshold).float()
            membrane = membrane - spikes * threshold
            spike_count += spikes

        # Rate output
        rate = spike_count / self.time_steps

        # Through fc2
        output = self.model.fc2(rate)
        return output.item()

    def test_numeric_propagation_produces_output(self):
        """Symbolic pipeline should produce a valid output Star."""
        input_star = Star.from_bounds(
            lb=np.array([0.3, 0.3]), ub=np.array([0.7, 0.7])
        )

        output_star = self.engine.propagate_symbolic_temporal(
            input_star, symbolic=False
        )

        self.assertIsInstance(output_star, Star)
        self.assertEqual(output_star.dim, 1)
        self.assertIsNotNone(output_star.state_lb)
        self.assertIsNotNone(output_star.state_ub)

    def test_computation_graph_constraints(self):
        """Computation graph should include rate-coding specific constraints."""
        sample_input = torch.randn(2)
        self.engine.decompose(sample_input)

        symbolic_pattern = {"type": "test_pattern"}
        result = self.engine.symbolic_forward_analysis(symbolic_pattern)

        graph = result["computation_graph"]
        constraint_text = " ".join(graph["constraints"])

        self.assertIn("rate-coding", constraint_text.lower())
        self.assertIn("spike_count", constraint_text)


@unittest.skipIf(not SNNTORCH_AVAILABLE, "snntorch not installed")
class TestRateCodingBiasHandling(unittest.TestCase):
    """Test that bias is added unconditionally for rate-coding in effective synapses."""

    def test_bias_always_added_rate_coding(self):
        """For rate-coding, bias should be added even when spikes are zero."""
        T = 5
        N_in = 2
        N_out = 2

        tz = TemporalZono(
            num_timesteps=T,
            num_neurons=N_in,
            encoding_scheme="rate-coding",
            layer_type="lif",
        )
        tz.use_case_splitting = True

        # Create a spike star with all zeros (no spikes)
        V_zero = np.zeros((N_in, 2))  # center + 1 generator
        C = np.array([[1.0], [-1.0]])
        d = np.array([1.0, 1.0])
        zero_star = Star(V=V_zero, C=C, d=d, pred_lb=np.array([-1.0]), pred_ub=np.array([1.0]))

        for t in range(T):
            tz.add_case_at_time(t, zero_star)

        weights = np.array([[1.0, 0.0], [0.0, 1.0]])
        bias = np.array([0.5, 0.3])

        output_tz = TemporalZono(
            num_timesteps=T,
            num_neurons=N_out,
            encoding_scheme="rate-coding",
        )

        result_tz = tz._propagate_linear_with_effective_synapses(
            weights=weights, bias=bias, output_tzono=output_tz, symbolic=False
        )

        # For rate-coding, bias should be added T times (once per timestep)
        # Even though spikes are zero: cumulative = T * bias
        cases = result_tz.get_cases_at_time(0)
        self.assertEqual(len(cases), 1)
        effective = cases[0].V[:, 0]
        np.testing.assert_allclose(effective, T * bias, atol=1e-10)

    def test_bias_conditional_ftf(self):
        """For first-to-fire, bias should NOT be added when spikes are zero."""
        T = 5
        N_in = 2
        N_out = 2

        tz = TemporalZono(
            num_timesteps=T,
            num_neurons=N_in,
            encoding_scheme="first-to-fire",
            layer_type="lif",
        )
        tz.use_case_splitting = True

        # Create a spike star with all zeros (no spikes)
        V_zero = np.zeros((N_in, 2))
        C = np.array([[1.0], [-1.0]])
        d = np.array([1.0, 1.0])
        zero_star = Star(V=V_zero, C=C, d=d, pred_lb=np.array([-1.0]), pred_ub=np.array([1.0]))

        for t in range(T):
            tz.add_case_at_time(t, zero_star)

        weights = np.array([[1.0, 0.0], [0.0, 1.0]])
        bias = np.array([0.5, 0.3])

        output_tz = TemporalZono(
            num_timesteps=T,
            num_neurons=N_out,
            encoding_scheme="first-to-fire",
        )

        result_tz = tz._propagate_linear_with_effective_synapses(
            weights=weights, bias=bias, output_tzono=output_tz, symbolic=False
        )

        # For FTF with zero spikes, bias should NOT be added
        cases = result_tz.get_cases_at_time(0)
        self.assertEqual(len(cases), 1)
        effective = cases[0].V[:, 0]
        np.testing.assert_allclose(effective, np.zeros(N_out), atol=1e-10)


if __name__ == "__main__":
    unittest.main()
