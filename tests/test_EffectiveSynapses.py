import unittest
import torch
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from snn_decomp.SpikingPattern import SpikingPattern
from snn_decomp.EffectiveSynapses import EffectiveSynapses


class TestImportSmokeTest(unittest.TestCase):
    """Smoke test to ensure EffectiveSynapses can be imported."""

    def test_import_effective_synapses(self):
        """Test that EffectiveSynapses class can be imported."""
        from snn_decomp import EffectiveSynapses as ImportedEffectiveSynapses

        self.assertIsNotNone(ImportedEffectiveSynapses)
        self.assertTrue(callable(ImportedEffectiveSynapses))


class TestEffectiveSynapsesLinear(unittest.TestCase):
    def setUp(self):
        self.T = 50
        self.N_in = 20
        self.N_out = 10

        self.weights = torch.randn(self.N_out, self.N_in)
        self.bias = torch.randn(self.N_out)

        spikes = torch.zeros(self.T, self.N_in, dtype=torch.bool)
        spikes[10, [5, 10, 15]] = True
        spikes[20, [2, 8]] = True

        self.pattern = SpikingPattern(self.T, self.N_in)
        self.pattern.record_spikes(spikes)

    def test_initialization(self):
        eff_syn = EffectiveSynapses(
            weights=self.weights, presynaptic_pattern=self.pattern, layer_type="linear"
        )

        self.assertEqual(eff_syn.T, self.T)
        self.assertEqual(eff_syn.N_pre, self.N_in)
        self.assertEqual(eff_syn.layer_type, "linear")

    def test_callable_interface(self):
        eff_syn = EffectiveSynapses(
            weights=self.weights, presynaptic_pattern=self.pattern, layer_type="linear"
        )

        eff_weights_t10 = eff_syn(10)

        self.assertEqual(eff_weights_t10.shape, self.weights.shape)
        self.assertEqual(eff_weights_t10.dtype, torch.float32)

        spike_mask = self.pattern.get_spike_mask(10)
        expected = self.weights * spike_mask.unsqueeze(0).float()
        self.assertTrue(torch.allclose(eff_weights_t10, expected))

    def test_propagate_linear(self):
        eff_syn = EffectiveSynapses(
            weights=self.weights,
            presynaptic_pattern=self.pattern,
            layer_type="linear",
            bias=self.bias,
        )

        current_t10 = eff_syn.propagate(10)

        self.assertEqual(current_t10.shape, (self.N_out,))

        spikes = self.pattern.get_spikes(10).float()
        expected = torch.matmul(self.weights, spikes) + self.bias
        self.assertTrue(torch.allclose(current_t10, expected))

    def test_propagate_with_custom_input(self):
        eff_syn = EffectiveSynapses(
            weights=self.weights, presynaptic_pattern=self.pattern, layer_type="linear"
        )

        custom_input = torch.randn(self.N_in)
        current = eff_syn.propagate(10, input_current=custom_input)

        expected = torch.matmul(self.weights, custom_input)
        self.assertTrue(torch.allclose(current, expected))

    def test_effective_weights_zero_for_no_spikes(self):
        eff_syn = EffectiveSynapses(
            weights=self.weights, presynaptic_pattern=self.pattern, layer_type="linear"
        )

        eff_weights_t5 = eff_syn(5)

        self.assertTrue(torch.all(eff_weights_t5 == 0))

    def test_effective_weights_nonzero_for_spikes(self):
        eff_syn = EffectiveSynapses(
            weights=self.weights, presynaptic_pattern=self.pattern, layer_type="linear"
        )

        eff_weights_t10 = eff_syn(10)

        firing_indices = [5, 10, 15]
        for idx in firing_indices:
            self.assertFalse(torch.all(eff_weights_t10[:, idx] == 0))


class TestEffectiveSynapsesConv2d(unittest.TestCase):
    def setUp(self):
        self.T = 30
        self.in_ch = 8
        self.out_ch = 16
        self.H = 4
        self.W = 4

        self.N = self.in_ch * self.H * self.W

        self.weights = torch.randn(self.out_ch, self.in_ch, 3, 3)
        self.bias = torch.randn(self.out_ch)

        spikes = torch.zeros(self.T, self.N, dtype=torch.bool)
        spikes[10, :32] = True

        self.pattern = SpikingPattern(self.T, self.N)
        self.pattern.record_spikes(spikes)

    def test_initialization_conv2d(self):
        eff_syn = EffectiveSynapses(
            weights=self.weights,
            presynaptic_pattern=self.pattern,
            layer_type="conv2d",
            bias=self.bias,
        )

        self.assertEqual(eff_syn.layer_type, "conv2d")
        self.assertIsNotNone(eff_syn.bias)

    def test_callable_conv2d(self):
        eff_syn = EffectiveSynapses(
            weights=self.weights, presynaptic_pattern=self.pattern, layer_type="conv2d"
        )

        eff_weights = eff_syn(10)

        self.assertEqual(eff_weights.shape, self.weights.shape)

    def test_propagate_conv2d(self):
        eff_syn = EffectiveSynapses(
            weights=self.weights,
            presynaptic_pattern=self.pattern,
            layer_type="conv2d",
            bias=self.bias,
        )

        input_current = torch.randn(self.in_ch, self.H, self.W)
        current = eff_syn.propagate(10, input_current=input_current)

        self.assertEqual(len(current.shape), 3)
        self.assertEqual(current.shape[0], self.out_ch)


class TestEffectiveSynapsesAnalysis(unittest.TestCase):
    def setUp(self):
        self.T = 100
        self.N_in = 30
        self.N_out = 20

        self.weights = torch.randn(self.N_out, self.N_in)

        spikes = torch.zeros(self.T, self.N_in, dtype=torch.bool)
        spikes[10, [5, 10]] = True
        spikes[20, [5, 15]] = True
        spikes[30, [10, 20]] = True

        self.pattern = SpikingPattern(self.T, self.N_in)
        self.pattern.record_spikes(spikes)

    def test_get_active_synapses_over_time(self):
        eff_syn = EffectiveSynapses(
            weights=self.weights, presynaptic_pattern=self.pattern, layer_type="linear"
        )

        active_mask = eff_syn.get_active_synapses_over_time()

        self.assertEqual(active_mask.shape, self.weights.shape)
        self.assertEqual(active_mask.dtype, torch.bool)

        active_indices = [5, 10, 15, 20]
        for idx in active_indices:
            self.assertTrue(active_mask[:, idx].any())

    def test_compute_synapse_utilization(self):
        eff_syn = EffectiveSynapses(
            weights=self.weights, presynaptic_pattern=self.pattern, layer_type="linear"
        )

        stats = eff_syn.compute_synapse_utilization()

        self.assertIn("total_synapses", stats)
        self.assertIn("active_synapses", stats)
        self.assertIn("utilization_rate", stats)

        self.assertEqual(stats["total_synapses"], self.weights.numel())
        self.assertGreater(stats["active_synapses"], 0)
        self.assertGreaterEqual(stats["utilization_rate"], 0.0)
        self.assertLessEqual(stats["utilization_rate"], 1.0)

    def test_utilization_with_no_spikes(self):
        spikes = torch.zeros(self.T, self.N_in, dtype=torch.bool)
        pattern = SpikingPattern(self.T, self.N_in)
        pattern.record_spikes(spikes)

        eff_syn = EffectiveSynapses(
            weights=self.weights, presynaptic_pattern=pattern, layer_type="linear"
        )

        stats = eff_syn.compute_synapse_utilization()

        self.assertEqual(stats["active_synapses"], 0)
        self.assertEqual(stats["utilization_rate"], 0.0)


class TestEffectiveSynapsesEdgeCases(unittest.TestCase):
    def test_invalid_layer_type(self):
        pattern = SpikingPattern(10, 5)
        weights = torch.randn(3, 5)

        with self.assertRaises(ValueError):
            EffectiveSynapses(
                weights=weights, presynaptic_pattern=pattern, layer_type="invalid"
            )

    def test_repr(self):
        pattern = SpikingPattern(10, 5)
        weights = torch.randn(3, 5)

        eff_syn = EffectiveSynapses(
            weights=weights, presynaptic_pattern=pattern, layer_type="linear"
        )

        repr_str = repr(eff_syn)
        self.assertIn("EffectiveSynapses", repr_str)
        self.assertIn("linear", repr_str)


if __name__ == "__main__":
    unittest.main()
