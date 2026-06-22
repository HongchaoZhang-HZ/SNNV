import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SNN_PACK_TEMPORAL = ROOT / "src" / "snn_pack" / "temporal_convsnn_prototype"
SNN_DECOMP_TEMPORAL_PARENT = ROOT / "src" / "snn_decomp"

sys.path.insert(0, str(SNN_DECOMP_TEMPORAL_PARENT))

from temporal_convsnn_prototype import (
    TemporalBounds,
    extract_temporal_convsnn_spec,
    initialize_propagation_state,
)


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
def spec():
    config = TemporalConvSNNPrototypeConfig.mnist_paper_prototype(time_horizon=7)
    model = TemporalConvSNNPrototype(config)
    return extract_temporal_convsnn_spec(model)


class TestTemporalBounds:
    @pytest.mark.unit
    def test_rejects_inverted_bounds(self):
        lower = torch.tensor([1.0])
        upper = torch.tensor([0.0])

        with pytest.raises(ValueError, match="lower must be less"):
            TemporalBounds(lower=lower, upper=upper)


class TestTemporalPropagationState:
    @pytest.mark.unit
    def test_initializes_with_time_indexed_input_bounds(self, spec):
        lower = torch.zeros((2, 1, 28, 28, 7))
        upper = torch.ones((2, 1, 28, 28, 7))

        state = initialize_propagation_state(spec, TemporalBounds(lower=lower, upper=upper))

        assert state.spec is spec
        assert state.input_bounds.shape == (2, 1, 28, 28, 7)
        assert state.layer_bounds == ()

    @pytest.mark.unit
    def test_rejects_wrong_input_shape(self, spec):
        lower = torch.zeros((2, 1, 28, 28))
        upper = torch.ones((2, 1, 28, 28))

        with pytest.raises(ValueError, match="input bounds must have shape"):
            initialize_propagation_state(spec, TemporalBounds(lower=lower, upper=upper))

    @pytest.mark.unit
    def test_appends_layer_bounds_without_mutating_original(self, spec):
        lower = torch.zeros((1, 1, 28, 28, 7))
        upper = torch.ones((1, 1, 28, 28, 7))
        state = initialize_propagation_state(spec, TemporalBounds(lower=lower, upper=upper))

        conv_bounds = TemporalBounds(
            lower=torch.zeros((1, 32, 12, 12, 7)),
            upper=torch.ones((1, 32, 12, 12, 7)),
        )
        next_state = state.append("scnn1", "conv2d", conv_bounds)

        assert state.layer_bounds == ()
        assert len(next_state.layer_bounds) == 1
        assert next_state.layer_bounds[0].layer_name == "scnn1"
        assert next_state.layer_bounds[0].bounds.shape == (1, 32, 12, 12, 7)
