import importlib.util
import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
SNN_PACK_TEMPORAL = ROOT / "src" / "snn_pack" / "temporal_convsnn_prototype"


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


class TestTemporalConvSNNPrototypeConfig:
    @pytest.mark.unit
    def test_mnist_paper_prototype_matches_documented_architecture(self):
        config = TemporalConvSNNPrototypeConfig.mnist_paper_prototype(time_horizon=8)
        assert config.input_channels == 1
        assert config.input_height == 28
        assert config.input_width == 28
        assert config.num_classes == 10
        assert config.layer1.kernel_size == 5
        assert config.layer1.out_channels == 32
        assert config.layer1.stride == 2
        assert config.layer1.bias is True
        assert config.layer2.kernel_size == 5
        assert config.layer2.out_channels == 16
        assert config.layer2.stride == 2
        assert config.layer2.bias is True


class TestTemporalConvSNNPrototypeModel:
    @pytest.fixture
    def config(self):
        return TemporalConvSNNPrototypeConfig.mnist_paper_prototype(time_horizon=6)

    @pytest.fixture
    def model(self, config):
        return TemporalConvSNNPrototype(config)

    @pytest.mark.unit
    def test_model_shapes_follow_stride_two_scnn_architecture(self, model):
        assert model.scnn1.out_channels == 32
        assert model.scnn1.kernel_size == (5, 5)
        assert model.scnn1.stride == (2, 2)
        assert model.scnn2.out_channels == 16
        assert model.scnn2.kernel_size == (5, 5)
        assert model.scnn2.stride == (2, 2)
        assert model.fc.in_features == 16 * 4 * 4
        assert model.fc.out_features == 10

    @pytest.mark.unit
    def test_forward_returns_time_indexed_affine_outputs(self, model, config):
        x = torch.rand(
            2,
            config.input_channels,
            config.input_height,
            config.input_width,
            config.time_horizon,
        )
        out = model(x)
        assert out.shape == (config.time_horizon, 2, config.num_classes)

    @pytest.mark.unit
    def test_forward_rejects_wrong_time_horizon(self, model, config):
        x = torch.rand(
            1,
            config.input_channels,
            config.input_height,
            config.input_width,
            config.time_horizon + 1,
        )
        with pytest.raises(ValueError, match="Expected time horizon"):
            model(x)
