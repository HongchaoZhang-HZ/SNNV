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
    propagate_temporal_convsnn_bounds,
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
def model_and_spec():
    config = TemporalConvSNNPrototypeConfig.mnist_paper_prototype(time_horizon=4)
    model = TemporalConvSNNPrototype(config)
    spec = extract_temporal_convsnn_spec(model)
    return model, spec


class TestTemporalConvSNNPipeline:
    @pytest.mark.unit
    def test_end_to_end_point_bounds_match_model_forward(self, model_and_spec):
        model, spec = model_and_spec
        x = torch.rand((2, *spec.input_shape, spec.time_horizon))
        bounds = TemporalBounds(lower=x, upper=x)

        propagated = propagate_temporal_convsnn_bounds(spec, bounds)
        final_bounds = propagated.layer_bounds[-1].bounds

        expected = model(x).permute(1, 2, 0)

        assert torch.allclose(final_bounds.lower, expected, atol=1e-6, rtol=1e-5)
        assert torch.allclose(final_bounds.upper, expected, atol=1e-6, rtol=1e-5)

    @pytest.mark.unit
    def test_propagation_records_full_layer_trace(self, model_and_spec):
        _, spec = model_and_spec
        lower = torch.zeros((1, *spec.input_shape, spec.time_horizon))
        upper = torch.ones((1, *spec.input_shape, spec.time_horizon))

        propagated = propagate_temporal_convsnn_bounds(
            spec,
            TemporalBounds(lower=lower, upper=upper),
        )

        assert [layer.layer_name for layer in propagated.layer_bounds] == [
            "scnn1",
            "if1",
            "scnn2",
            "if2",
            "fc",
        ]
        assert propagated.layer_bounds[-1].bounds.shape == (1, spec.output_shape[0], spec.time_horizon)
