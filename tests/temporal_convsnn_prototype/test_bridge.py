import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
SNN_PACK_TEMPORAL = ROOT / "src" / "snn_pack" / "temporal_convsnn_prototype"
SNN_DECOMP_TEMPORAL_PARENT = ROOT / "src" / "snn_decomp"

sys.path.insert(0, str(SNN_DECOMP_TEMPORAL_PARENT))

from temporal_convsnn_prototype import extract_temporal_convsnn_spec
from temporal_convsnn_prototype.specs import Conv2DSpec, IFLayerSpec, LinearSpec


def _load_model_package():
    package_name = "model_side_temporal_convsnn_prototype"
    if package_name in sys.modules:
        return sys.modules[package_name]

    spec = importlib.util.spec_from_file_location(
        package_name,
        SNN_PACK_TEMPORAL / "__init__.py",
        submodule_search_locations=[str(SNN_PACK_TEMPORAL)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = module
    spec.loader.exec_module(module)
    return module


model_pkg = _load_model_package()
TemporalConvSNNPrototype = model_pkg.TemporalConvSNNPrototype
TemporalConvSNNPrototypeConfig = model_pkg.TemporalConvSNNPrototypeConfig


@pytest.fixture
def model():
    config = TemporalConvSNNPrototypeConfig.mnist_paper_prototype(time_horizon=7)
    return TemporalConvSNNPrototype(config)


class TestTemporalConvSNNBridge:
    @pytest.mark.unit
    def test_extracts_ordered_paper_prototype_spec(self, model):
        spec = extract_temporal_convsnn_spec(model)

        assert spec.model_family == "temporal_convsnn_prototype"
        assert spec.input_shape == (1, 28, 28)
        assert spec.output_shape == (10,)
        assert spec.time_horizon == 7
        assert [layer.name for layer in spec.layers] == ["scnn1", "if1", "scnn2", "if2", "fc"]
        assert [layer.kind for layer in spec.layers] == ["conv2d", "if", "conv2d", "if", "linear"]

    @pytest.mark.unit
    def test_extracts_scnn_layer_shapes_and_parameters(self, model):
        spec = extract_temporal_convsnn_spec(model)
        conv1, if1, conv2, if2, fc = spec.layers

        assert isinstance(conv1, Conv2DSpec)
        assert conv1.input_shape == (1, 28, 28)
        assert conv1.output_shape == (32, 12, 12)
        assert conv1.kernel_size == (5, 5)
        assert conv1.stride == (2, 2)
        assert conv1.padding == (0, 0)
        assert conv1.weight.shape == (32, 1, 5, 5)
        assert conv1.bias is not None
        assert conv1.bias.shape == (32,)

        assert isinstance(if1, IFLayerSpec)
        assert if1.input_shape == conv1.output_shape
        assert if1.output_shape == conv1.output_shape
        assert if1.threshold == pytest.approx(model.config.threshold)

        assert isinstance(conv2, Conv2DSpec)
        assert conv2.input_shape == (32, 12, 12)
        assert conv2.output_shape == (16, 4, 4)
        assert conv2.kernel_size == (5, 5)
        assert conv2.stride == (2, 2)
        assert conv2.weight.shape == (16, 32, 5, 5)
        assert conv2.bias is not None
        assert conv2.bias.shape == (16,)

        assert isinstance(if2, IFLayerSpec)
        assert if2.input_shape == conv2.output_shape
        assert if2.output_shape == conv2.output_shape

        assert isinstance(fc, LinearSpec)
        assert fc.input_features == 16 * 4 * 4
        assert fc.output_features == 10
        assert fc.weight.shape == (10, 16 * 4 * 4)
        assert fc.bias is not None
        assert fc.bias.shape == (10,)

    @pytest.mark.unit
    def test_extracted_parameters_are_detached_clones(self, model):
        spec = extract_temporal_convsnn_spec(model)
        conv1 = spec.layers[0]
        fc = spec.layers[-1]

        assert torch.equal(conv1.weight, model.scnn1.weight)
        assert conv1.weight.data_ptr() != model.scnn1.weight.data_ptr()
        assert conv1.weight.requires_grad is False

        assert torch.equal(fc.bias, model.fc.bias)
        assert fc.bias.data_ptr() != model.fc.bias.data_ptr()
        assert fc.bias.requires_grad is False

    @pytest.mark.unit
    def test_rejects_extra_registered_modules(self, model):
        model.pool = nn.MaxPool2d(2)

        with pytest.raises(ValueError, match="expected children"):
            extract_temporal_convsnn_spec(model)

    @pytest.mark.unit
    def test_rejects_architecture_parameter_mismatch(self, model):
        model.scnn1.stride = (1, 1)

        with pytest.raises(ValueError, match="scnn1 stride mismatch"):
            extract_temporal_convsnn_spec(model)

    @pytest.mark.unit
    def test_rejects_convolution_channel_mismatch(self, model):
        model.scnn2 = nn.Conv2d(31, 16, kernel_size=5, stride=2)

        with pytest.raises(ValueError, match="scnn2 in_channels mismatch"):
            extract_temporal_convsnn_spec(model)

    @pytest.mark.unit
    def test_rejects_linear_shape_mismatch(self, model):
        model.fc = nn.Linear(15, 10)

        with pytest.raises(ValueError, match="fc input feature mismatch"):
            extract_temporal_convsnn_spec(model)

    @pytest.mark.unit
    def test_rejects_time_horizon_mismatch(self, model):
        model.time_horizon = model.config.time_horizon + 1

        with pytest.raises(ValueError, match="time_horizon"):
            extract_temporal_convsnn_spec(model)
