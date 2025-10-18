import unittest
import torch
import torch.nn as nn
import sys
from pathlib import Path
import tempfile
import os

# Check if snntorch is available
try:
    from snntorch import Leaky

    SNNTORCH_AVAILABLE = True
except ImportError:
    SNNTORCH_AVAILABLE = False
    Leaky = None

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from snn_decomp.SNNContainter import SNNContainer

if SNNTORCH_AVAILABLE:
    from snn_pack.ConvSNN import ConvSNN


class TestImportSmokeTest(unittest.TestCase):
    """Smoke test to ensure SNNContainer can be imported."""

    def test_import_snn_container(self):
        """Test that SNNContainer class can be imported."""
        from snn_decomp import SNNContainer as ImportedSNNContainer

        self.assertIsNotNone(ImportedSNNContainer)
        self.assertTrue(callable(ImportedSNNContainer))

    @unittest.skipIf(not SNNTORCH_AVAILABLE, "snntorch not installed")
    def test_snntorch_available(self):
        """Test that snntorch is available when expected."""
        self.assertTrue(SNNTORCH_AVAILABLE)
        self.assertIsNotNone(Leaky)


@unittest.skipIf(not SNNTORCH_AVAILABLE, "snntorch not installed")
class SimpleTestSNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=5)
        self.lif1 = Leaky(beta=0.9, threshold=1.0)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(128, 10)
        self.lif2 = Leaky(beta=0.8, threshold=1.0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.lif1(x)
        x = self.pool(x)
        x = x.flatten(1)
        x = self.fc(x)
        x = self.lif2(x)
        return x


@unittest.skipIf(not SNNTORCH_AVAILABLE, "snntorch not installed")
class TestSNNContainer(unittest.TestCase):
    def setUp(self):
        self.simple_model = SimpleTestSNN()
        self.container = SNNContainer(
            model=self.simple_model, encoding_scheme="first-to-fire", time_steps=25
        )

    def test_initialization(self):
        self.assertEqual(self.container.encoding_scheme, "first-to-fire")
        self.assertEqual(self.container.time_steps, 25)
        self.assertIsNotNone(self.container.layer_registry)
        self.assertIsInstance(self.container.layer_registry, dict)

    def test_architecture_extraction(self):
        self.assertGreater(len(self.container.layer_registry), 0)
        self.assertEqual(
            len(self.container.layer_sequence), len(self.container.layer_registry)
        )

    def test_lif_layer_identification(self):
        lif_layers = self.container.get_lif_layers()
        self.assertEqual(len(lif_layers), 2)

        for idx, layer_info in lif_layers.items():
            self.assertTrue(layer_info["is_spiking"])
            self.assertEqual(layer_info["type"], "Leaky")
            self.assertIn("beta", layer_info["params"])
            self.assertIn("threshold", layer_info["params"])

    def test_layer_parameter_extraction(self):
        for idx in self.container.layer_sequence:
            layer = self.container[idx]

            if layer["type"] == "Conv2d":
                self.assertIn("weight", layer["params"])
                self.assertIn("kernel_size", layer["params"])
                self.assertIn("stride", layer["params"])
                self.assertIn("padding", layer["params"])

            elif layer["type"] == "Linear":
                self.assertIn("weight", layer["params"])

            elif layer["type"] == "Leaky":
                self.assertIn("beta", layer["params"])
                self.assertIn("threshold", layer["params"])

    def test_get_layer(self):
        layer_0 = self.container.get_layer(0)
        self.assertIsInstance(layer_0, dict)
        self.assertIn("name", layer_0)
        self.assertIn("type", layer_0)
        self.assertIn("params", layer_0)

        with self.assertRaises(KeyError):
            self.container.get_layer(9999)

    def test_mathematical_params(self):
        math_params = self.container.get_mathematical_params()

        self.assertEqual(math_params["encoding_scheme"], "first-to-fire")
        self.assertEqual(math_params["time_steps"], 25)
        self.assertEqual(math_params["num_layers"], len(self.container.layer_registry))
        self.assertEqual(math_params["num_lif_layers"], 2)
        self.assertIsInstance(math_params["layers"], list)

    def test_to_dict_serialization(self):
        serialized = self.container.to_dict()

        self.assertIn("encoding_scheme", serialized)
        self.assertIn("time_steps", serialized)
        self.assertIn("lif_indices", serialized)
        self.assertIn("layer_sequence", serialized)
        self.assertIn("layers", serialized)

        for idx, layer_data in serialized["layers"].items():
            self.assertIn("name", layer_data)
            self.assertIn("type", layer_data)
            self.assertIn("is_spiking", layer_data)
            self.assertIn("params", layer_data)

    def test_dunder_len(self):
        self.assertEqual(len(self.container), len(self.container.layer_registry))
        self.assertIsInstance(len(self.container), int)

    def test_dunder_getitem(self):
        layer = self.container[0]
        self.assertIsInstance(layer, dict)
        self.assertIn("name", layer)

    def test_dunder_iter(self):
        indices = list(self.container)
        self.assertEqual(indices, self.container.layer_sequence)

    def test_dunder_contains(self):
        self.assertTrue(0 in self.container)
        self.assertFalse(9999 in self.container)

    def test_dunder_repr(self):
        repr_str = repr(self.container)
        self.assertIn("SNNContainer", repr_str)
        self.assertIn("layers=", repr_str)
        self.assertIn("lif_layers=", repr_str)
        self.assertIn("encoding=", repr_str)

    def test_dunder_str(self):
        str_output = str(self.container)
        self.assertIn("SNN Architecture Container", str_output)
        self.assertIn("Encoding Scheme:", str_output)
        self.assertIn("Time Steps:", str_output)
        self.assertIn("Total Layers:", str_output)
        self.assertIn("LIF Layers:", str_output)
        self.assertIn("[LIF]", str_output)

    def test_encoding_scheme_variants(self):
        rate_coding_container = SNNContainer(
            model=self.simple_model, encoding_scheme="rate-coding"
        )
        self.assertEqual(rate_coding_container.encoding_scheme, "rate-coding")

        temporal_container = SNNContainer(
            model=self.simple_model, encoding_scheme="temporal-coding", time_steps=50
        )
        self.assertEqual(temporal_container.encoding_scheme, "temporal-coding")
        self.assertEqual(temporal_container.time_steps, 50)

    def test_lif_indices_correct(self):
        for idx in self.container.lif_indices:
            layer = self.container[idx]
            self.assertTrue(layer["is_spiking"])
            self.assertIsInstance(layer["module"], Leaky)


@unittest.skipIf(not SNNTORCH_AVAILABLE, "snntorch not installed")
class TestConvSNNContainer(unittest.TestCase):
    def setUp(self):
        from snntorch import surrogate

        self.conv_snn = ConvSNN(
            input_size=(1, 28, 28),
            conv_channels=[8, 16],
            kernel_sizes=[5, 5],
            beta=0.9,
            spike_grad=surrogate.fast_sigmoid(),
            num_classes=10,
        )
        self.container = SNNContainer(
            model=self.conv_snn, encoding_scheme="first-to-fire", time_steps=25
        )

    def test_convsnn_extraction(self):
        self.assertGreater(len(self.container.layer_registry), 0)
        lif_layers = self.container.get_lif_layers()
        self.assertGreater(len(lif_layers), 0)

    def test_convsnn_mathematical_params(self):
        math_params = self.container.get_mathematical_params()
        self.assertIsNotNone(math_params)
        self.assertGreater(math_params["num_lif_layers"], 0)


@unittest.skipIf(not SNNTORCH_AVAILABLE, "snntorch not installed")
class UnnormalizedSNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.my_conv = nn.Conv2d(1, 8, kernel_size=5)
        self.custom_lif = Leaky(beta=0.9, threshold=1.0)
        self.final_linear = nn.Linear(128, 10)

    def forward(self, x):
        return x


@unittest.skipIf(not SNNTORCH_AVAILABLE, "snntorch not installed")
class TestModelLoader(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.model = SimpleTestSNN()

    def tearDown(self):
        import shutil

        shutil.rmtree(self.temp_dir)

    def test_load_model_from_pt_file(self):
        model_path = os.path.join(self.temp_dir, "test_model.pth")
        save_dict = {
            "model_state_dict": self.model.state_dict(),
            "model_class": SimpleTestSNN,
        }
        torch.save(save_dict, model_path)

        container = SNNContainer(
            model=model_path, encoding_scheme="first-to-fire", time_steps=25
        )

        self.assertIsNotNone(container.model)
        self.assertGreater(len(container.layer_registry), 0)
        self.assertEqual(len(container.lif_indices), 2)

    def test_load_model_from_state_dict(self):
        model_path = os.path.join(self.temp_dir, "test_model_state.pth")

        save_dict = {
            "model_state_dict": self.model.state_dict(),
            "model_class": SimpleTestSNN,
        }
        torch.save(save_dict, model_path)

        container = SNNContainer(
            model=model_path, encoding_scheme="rate-coding", time_steps=30
        )

        self.assertIsNotNone(container.model)
        self.assertEqual(container.encoding_scheme, "rate-coding")
        self.assertEqual(container.time_steps, 30)

    def test_invalid_file_extension(self):
        model_path = os.path.join(self.temp_dir, "test_model.txt")

        with self.assertRaises(ValueError) as context:
            SNNContainer(model=model_path)

        self.assertIn(".pt or .pth", str(context.exception))

    def test_normalize_layer_names(self):
        model_path = os.path.join(self.temp_dir, "unnormalized.pth")
        unnormalized_model = UnnormalizedSNN()
        save_dict = {
            "model_state_dict": unnormalized_model.state_dict(),
            "model_class": UnnormalizedSNN,
        }
        torch.save(save_dict, model_path)

        container = SNNContainer(model=model_path)

        layer_names = [layer["name"] for layer in container.layer_registry.values()]

        self.assertTrue(any("conv" in name for name in layer_names))
        self.assertTrue(any("lif" in name for name in layer_names))
        self.assertTrue(any("fc" in name or "linear" in name for name in layer_names))

    def test_loaded_model_has_correct_params(self):
        model_path = os.path.join(self.temp_dir, "param_test.pth")
        save_dict = {
            "model_state_dict": self.model.state_dict(),
            "model_class": SimpleTestSNN,
        }
        torch.save(save_dict, model_path)

        container = SNNContainer(model=model_path)

        lif_layers = container.get_lif_layers()
        for idx, layer_info in lif_layers.items():
            self.assertIn("beta", layer_info["params"])
            self.assertIn("threshold", layer_info["params"])

        for idx in container.layer_sequence:
            layer = container[idx]
            if layer["type"] == "Conv2d":
                self.assertIn("weight", layer["params"])
                self.assertIsInstance(layer["params"]["weight"], torch.Tensor)


if __name__ == "__main__":
    unittest.main()
