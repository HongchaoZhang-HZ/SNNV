import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
SNN_PACK_TEMPORAL = ROOT / "src" / "snn_pack" / "temporal_convsnn_prototype"
SNN_DECOMP_TEMPORAL_PARENT = ROOT / "src" / "snn_decomp"

sys.path.insert(0, str(SNN_DECOMP_TEMPORAL_PARENT))

from temporal_convsnn_prototype import (
    TemporalBounds,
    extract_temporal_convsnn_spec,
    initialize_propagation_state,
    propagate_conv2d_bounds,
    propagate_conv2d_layer,
    propagate_if_bounds,
    propagate_if_layer,
    propagate_linear_bounds,
    propagate_linear_layer,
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
SingleSpikeIFNode = model_pkg.SingleSpikeIFNode
TemporalConvSNNPrototype = model_pkg.TemporalConvSNNPrototype
TemporalConvSNNPrototypeConfig = model_pkg.TemporalConvSNNPrototypeConfig


@pytest.fixture
def spec():
    config = TemporalConvSNNPrototypeConfig.mnist_paper_prototype(time_horizon=3)
    model = TemporalConvSNNPrototype(config)
    return extract_temporal_convsnn_spec(model)


class TestConv2DSemantics:
    @pytest.mark.unit
    def test_point_bounds_match_exact_conv_per_timestep(self, spec):
        conv1 = spec.layers[0]
        x = torch.rand((2, 1, 28, 28, spec.time_horizon))
        bounds = TemporalBounds(lower=x, upper=x)

        propagated = propagate_conv2d_bounds(conv1, bounds)

        expected = []
        for step in range(spec.time_horizon):
            expected.append(
                F.conv2d(
                    x[..., step],
                    conv1.weight,
                    bias=conv1.bias,
                    stride=conv1.stride,
                    padding=conv1.padding,
                    dilation=conv1.dilation,
                    groups=conv1.groups,
                )
            )
        expected = torch.stack(expected, dim=-1)

        assert torch.allclose(propagated.lower, expected, atol=1e-6, rtol=1e-5)
        assert torch.allclose(propagated.upper, expected, atol=1e-6, rtol=1e-5)

    @pytest.mark.unit
    def test_interval_propagation_is_conservative_with_mixed_sign_weights(self):
        from temporal_convsnn_prototype.specs import Conv2DSpec

        weight = torch.tensor([[[[1.0, -2.0], [0.5, -1.5]]]], dtype=torch.float32)
        bias = torch.tensor([0.25], dtype=torch.float32)
        layer = Conv2DSpec(
            name="toy_conv",
            kind="conv2d",
            input_shape=(1, 3, 3),
            output_shape=(1, 2, 2),
            in_channels=1,
            out_channels=1,
            kernel_size=(2, 2),
            stride=(1, 1),
            padding=(0, 0),
            dilation=(1, 1),
            groups=1,
            weight=weight,
            bias=bias,
        )
        lower = torch.zeros((1, 1, 3, 3, 1))
        upper = torch.ones((1, 1, 3, 3, 1))

        propagated = propagate_conv2d_bounds(layer, TemporalBounds(lower=lower, upper=upper))

        # For each 2x2 patch, the minimum is reached by maximizing negative
        # terms and minimizing positive terms; the maximum does the opposite.
        assert torch.allclose(propagated.lower[..., 0], torch.full((1, 1, 2, 2), -3.25))
        assert torch.allclose(propagated.upper[..., 0], torch.full((1, 1, 2, 2), 1.75))

    @pytest.mark.unit
    def test_propagate_conv2d_layer_appends_to_state(self, spec):
        conv1 = spec.layers[0]
        lower = torch.zeros((1, 1, 28, 28, spec.time_horizon))
        upper = torch.ones((1, 1, 28, 28, spec.time_horizon))
        state = initialize_propagation_state(spec, TemporalBounds(lower=lower, upper=upper))

        next_state = propagate_conv2d_layer(state, conv1)

        assert len(next_state.layer_bounds) == 1
        assert next_state.layer_bounds[0].layer_name == "scnn1"
        assert next_state.layer_bounds[0].bounds.shape == (1, 32, 12, 12, spec.time_horizon)

    @pytest.mark.unit
    def test_rejects_shape_mismatch(self, spec):
        conv1 = spec.layers[0]
        lower = torch.zeros((1, 2, 28, 28, spec.time_horizon))
        upper = torch.ones((1, 2, 28, 28, spec.time_horizon))

        with pytest.raises(ValueError, match="input shape mismatch"):
            propagate_conv2d_bounds(conv1, TemporalBounds(lower=lower, upper=upper))


class TestIFSemantics:
    @pytest.mark.unit
    def test_point_bounds_match_single_spike_if_forward(self):
        from temporal_convsnn_prototype.specs import IFLayerSpec

        if1 = IFLayerSpec(
            name="toy_if",
            kind="if",
            input_shape=(1, 1, 1),
            output_shape=(1, 1, 1),
            threshold=1.0,
            reset="hard_zero_clamped_after_first_spike",
        )
        current = torch.tensor([[[[[0.4, 0.7, 1.2]]]]], dtype=torch.float32)
        bounds = TemporalBounds(lower=current, upper=current)

        propagated = propagate_if_bounds(if1, bounds)

        node = SingleSpikeIFNode(threshold=if1.threshold)
        state = node.init_state(
            batch_size=1,
            spatial_shape=(1, 1, 1),
            device=current.device,
            dtype=current.dtype,
        )
        expected = []
        for step in range(current.shape[-1]):
            spike, state = node(current[..., step], state)
            expected.append(spike)
        expected = torch.stack(expected, dim=-1)

        assert torch.allclose(propagated.lower, expected)
        assert torch.allclose(propagated.upper, expected)

    @pytest.mark.unit
    def test_definite_spike_clamps_future_outputs_to_zero(self):
        from temporal_convsnn_prototype.specs import IFLayerSpec

        layer = IFLayerSpec(
            name="toy_if",
            kind="if",
            input_shape=(1, 1, 1),
            output_shape=(1, 1, 1),
            threshold=1.0,
            reset="hard_zero_clamped_after_first_spike",
        )
        lower = torch.tensor([[[[[1.2, 2.0, 2.0]]]]], dtype=torch.float32)
        upper = torch.tensor([[[[[1.5, 2.5, 2.5]]]]], dtype=torch.float32)

        propagated = propagate_if_bounds(layer, TemporalBounds(lower=lower, upper=upper))

        assert propagated.lower.tolist() == [[[[[1.0, 0.0, 0.0]]]]]
        assert propagated.upper.tolist() == [[[[[1.0, 0.0, 0.0]]]]]

    @pytest.mark.unit
    def test_propagate_if_layer_appends_to_state(self, spec):
        if1 = spec.layers[1]
        state = initialize_propagation_state(
            spec,
            TemporalBounds(
                lower=torch.zeros((1, *spec.input_shape, spec.time_horizon)),
                upper=torch.ones((1, *spec.input_shape, spec.time_horizon)),
            ),
        )
        if_bounds = TemporalBounds(
            lower=torch.zeros((1, *if1.input_shape, spec.time_horizon)),
            upper=torch.ones((1, *if1.input_shape, spec.time_horizon)),
        )

        next_state = propagate_if_layer(state, if1, bounds=if_bounds)

        assert len(next_state.layer_bounds) == 1
        assert next_state.layer_bounds[0].layer_name == "if1"
        assert next_state.layer_bounds[0].bounds.shape == (1, *if1.output_shape, spec.time_horizon)


class TestLinearSemantics:
    @pytest.mark.unit
    def test_point_bounds_match_exact_linear_per_timestep(self, spec):
        fc = spec.layers[-1]
        x = torch.rand((2, 16, 4, 4, spec.time_horizon))
        bounds = TemporalBounds(lower=x, upper=x)

        propagated = propagate_linear_bounds(fc, bounds)

        expected = []
        for step in range(spec.time_horizon):
            expected.append(F.linear(x[..., step].reshape(2, -1), fc.weight, fc.bias))
        expected = torch.stack(expected, dim=-1)

        assert torch.allclose(propagated.lower, expected, atol=1e-6, rtol=1e-5)
        assert torch.allclose(propagated.upper, expected, atol=1e-6, rtol=1e-5)

    @pytest.mark.unit
    def test_interval_propagation_is_conservative_with_mixed_sign_weights(self):
        from temporal_convsnn_prototype.specs import LinearSpec

        weight = torch.tensor([[1.0, -2.0, 0.5, -1.5]], dtype=torch.float32)
        bias = torch.tensor([0.25], dtype=torch.float32)
        layer = LinearSpec(
            name="toy_fc",
            kind="linear",
            input_features=4,
            output_features=1,
            input_shape=(4,),
            output_shape=(1,),
            weight=weight,
            bias=bias,
        )
        lower = torch.zeros((1, 4, 1), dtype=torch.float32)
        upper = torch.ones((1, 4, 1), dtype=torch.float32)

        propagated = propagate_linear_bounds(layer, TemporalBounds(lower=lower, upper=upper))

        assert torch.allclose(propagated.lower[..., 0], torch.full((1, 1), -3.25))
        assert torch.allclose(propagated.upper[..., 0], torch.full((1, 1), 1.75))

    @pytest.mark.unit
    def test_propagate_linear_layer_appends_to_state(self, spec):
        fc = spec.layers[-1]
        state = initialize_propagation_state(
            spec,
            TemporalBounds(
                lower=torch.zeros((1, *spec.input_shape, spec.time_horizon)),
                upper=torch.ones((1, *spec.input_shape, spec.time_horizon)),
            ),
        )
        fc_bounds = TemporalBounds(
            lower=torch.zeros((1, 16, 4, 4, spec.time_horizon)),
            upper=torch.ones((1, 16, 4, 4, spec.time_horizon)),
        )

        next_state = propagate_linear_layer(state, fc, bounds=fc_bounds)

        assert len(next_state.layer_bounds) == 1
        assert next_state.layer_bounds[0].layer_name == "fc"
        assert next_state.layer_bounds[0].bounds.shape == (1, fc.output_features, spec.time_horizon)
