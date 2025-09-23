import unittest
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from snn_decomp import SNNContainer, DecompositionEngine, DecomposedLayer


class SimpleTestSNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from snntorch import Leaky
        self.fc1 = torch.nn.Linear(784, 128)
        self.lif1 = Leaky(beta=0.9, threshold=1.0)
        self.fc2 = torch.nn.Linear(128, 10)
        self.lif2 = Leaky(beta=0.8, threshold=1.0)

    def forward(self, x):
        x = self.fc1(x)
        x = self.lif1(x)
        x = self.fc2(x)
        x = self.lif2(x)
        return x


class TestDecompositionEngine(unittest.TestCase):

    def setUp(self):
        self.model = SimpleTestSNN()
        self.container = SNNContainer(
            model=self.model,
            encoding_scheme="first-to-fire",
            time_steps=25
        )

    def test_initialization(self):
        engine = DecompositionEngine(self.container)

        self.assertEqual(engine.time_steps, 25)
        self.assertEqual(engine.encoding_scheme, "first-to-fire")
        self.assertEqual(len(engine.decomposed_layers), 0)

    def test_decompose_single_input(self):
        engine = DecompositionEngine(self.container)

        input_data = torch.randn(784)
        decomposed = engine.decompose(input_data)

        self.assertIsInstance(decomposed, dict)
        self.assertGreater(len(decomposed), 0)

    def test_get_lif_layers(self):
        engine = DecompositionEngine(self.container)

        input_data = torch.randn(784)
        engine.decompose(input_data)

        lif_layers = engine.get_lif_layers()

        self.assertGreater(len(lif_layers), 0)
        for layer in lif_layers.values():
            self.assertTrue(layer.is_spiking)
            self.assertIsNotNone(layer.spiking_pattern)

    def test_decomposed_layer_structure(self):
        engine = DecompositionEngine(self.container)

        input_data = torch.randn(784)
        engine.decompose(input_data)

        for idx, layer in engine.decomposed_layers.items():
            self.assertIsInstance(layer, DecomposedLayer)
            self.assertEqual(layer.layer_idx, idx)
            self.assertIsNotNone(layer.layer_name)
            self.assertIsNotNone(layer.layer_type)
            self.assertIsInstance(layer.parameters, dict)

    def test_analyze_layer_sparsity(self):
        engine = DecompositionEngine(self.container)

        input_data = torch.randn(784)
        engine.decompose(input_data)

        sparsity = engine.analyze_layer_sparsity()

        self.assertIsInstance(sparsity, dict)
        for idx, rate in sparsity.items():
            self.assertGreaterEqual(rate, 0.0)
            self.assertLessEqual(rate, 1.0)

    def test_repr(self):
        engine = DecompositionEngine(self.container)

        input_data = torch.randn(784)
        engine.decompose(input_data)

        repr_str = repr(engine)
        self.assertIn('DecompositionEngine', repr_str)
        self.assertIn('first-to-fire', repr_str)


class TestEncodingSchemes(unittest.TestCase):

    def setUp(self):
        self.model = SimpleTestSNN()

    def test_first_to_fire_encoding(self):
        container = SNNContainer(
            model=self.model,
            encoding_scheme="first-to-fire",
            time_steps=25
        )
        engine = DecompositionEngine(container)

        input_data = torch.randn(784)
        decomposed = engine.decompose(input_data)

        self.assertGreater(len(decomposed), 0)

    def test_rate_coding_encoding(self):
        container = SNNContainer(
            model=self.model,
            encoding_scheme="rate-coding",
            time_steps=25
        )
        engine = DecompositionEngine(container)

        input_data = torch.rand(784)
        decomposed = engine.decompose(input_data)

        self.assertGreater(len(decomposed), 0)


class TestDecomposedLayer(unittest.TestCase):

    def test_to_dict(self):
        from snn_decomp import SpikingPattern

        pattern = SpikingPattern(10, 5)
        spikes = torch.zeros(10, 5, dtype=torch.bool)
        spikes[3, 2] = True
        pattern.record_spikes(spikes)

        layer = DecomposedLayer(
            layer_idx=1,
            layer_name='lif1',
            layer_type='Leaky',
            parameters={'beta': 0.9, 'threshold': 1.0},
            input_shape=(10, 5),
            output_shape=(10, 5),
            is_spiking=True,
            spiking_pattern=pattern
        )

        layer_dict = layer.to_dict()

        self.assertIn('layer_idx', layer_dict)
        self.assertIn('layer_name', layer_dict)
        self.assertIn('spiking_pattern', layer_dict)
        self.assertEqual(layer_dict['layer_idx'], 1)

    def test_repr(self):
        layer = DecomposedLayer(
            layer_idx=1,
            layer_name='lif1',
            layer_type='Leaky',
            parameters={},
            input_shape=(10, 5),
            output_shape=(10, 5),
            is_spiking=True
        )

        repr_str = repr(layer)
        self.assertIn('DecomposedLayer', repr_str)
        self.assertIn('lif1', repr_str)


if __name__ == '__main__':
    unittest.main()