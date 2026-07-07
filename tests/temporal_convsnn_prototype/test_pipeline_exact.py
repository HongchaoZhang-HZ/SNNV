import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SNN_PACK_TEMPORAL = ROOT / "src" / "snn_pack" / "temporal_convsnn_prototype"
SNN_DECOMP_TEMPORAL_PARENT = ROOT / "src" / "snn_decomp"

sys.path.insert(0, str(SNN_DECOMP_TEMPORAL_PARENT))

from temporal_convsnn_prototype import (
    Conv2DSpec,
    FiringTimePattern,
    IFLayerSpec,
    LinearSpec,
    SpikingStarSet,
    TemporalBounds,
    TemporalConvSNNSpec,
    compile_temporal_bounds_to_input_spiking_star,
    extract_temporal_convsnn_spec,
    propagate_temporal_convsnn_spiking_stars,
    summarize_exact_spiking_star_trace,
)


def _load_star_class():
    spec = importlib.util.spec_from_file_location(
        "direct_star_module_for_exact_pipeline",
        ROOT / "src" / "snn_decomp" / "sets" / "star.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Star


Star = _load_star_class()


def _load_model_package():
    package_name = "model_side_temporal_convsnn_prototype_for_exact_pipeline"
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


def _make_tiny_exact_spec() -> TemporalConvSNNSpec:
    conv = Conv2DSpec(
        name="scnn1",
        kind="conv2d",
        input_shape=(1, 1, 1),
        output_shape=(1, 1, 1),
        in_channels=1,
        out_channels=1,
        kernel_size=(1, 1),
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups=1,
        weight=torch.tensor([[[[1.0]]]]),
        bias=torch.tensor([0.0]),
    )
    if1 = IFLayerSpec(
        name="if1",
        kind="if",
        input_shape=(1, 1, 1),
        output_shape=(1, 1, 1),
        threshold=1.0,
        reset="hard_zero_clamped_after_first_spike",
    )
    fc = LinearSpec(
        name="fc",
        kind="linear",
        input_features=1,
        output_features=1,
        input_shape=(1,),
        output_shape=(1,),
        weight=torch.tensor([[1.0]]),
        bias=torch.tensor([0.0]),
    )
    return TemporalConvSNNSpec(
        model_family="temporal_convsnn_prototype",
        input_shape=(1, 1, 1),
        output_shape=(1,),
        time_horizon=2,
        layers=(conv, if1, fc),
    )


def test_exact_pipeline_records_full_layer_trace():
    spec = _make_tiny_exact_spec()
    input_star = Star.from_bounds(lb=np.array([0.2, 0.9]), ub=np.array([0.2, 0.9]))
    seed_pattern = FiringTimePattern(torch.tensor([0]), time_horizon=spec.time_horizon)
    input_spiking_star = SpikingStarSet(input_star=input_star, patterns=(seed_pattern,))

    propagated = propagate_temporal_convsnn_spiking_stars(spec, input_spiking_star)

    assert [layer.layer_name for layer in propagated.layer_sets] == [
        "scnn1",
        "if1",
        "fc",
    ]
    assert propagated.layer_sets[1].spiking_star_set.patterns[0].firing_times.tolist() == [[[1]]]


def test_exact_pipeline_rejects_unknown_layer_kind():
    class UnknownLayer:
        name = "mystery"
        kind = "mystery"

    spec = TemporalConvSNNSpec(
        model_family="temporal_convsnn_prototype",
        input_shape=(1, 1, 1),
        output_shape=(1,),
        time_horizon=1,
        layers=(UnknownLayer(),),
    )
    input_star = Star.from_bounds(lb=np.array([0.0]), ub=np.array([0.0]))
    pattern = FiringTimePattern(torch.tensor([0]), time_horizon=1)
    input_spiking_star = SpikingStarSet(input_star=input_star, patterns=(pattern,))

    with pytest.raises(ValueError, match="Unsupported layer kind"):
        propagate_temporal_convsnn_spiking_stars(spec, input_spiking_star)


def test_exact_pipeline_runs_full_mnist_prototype_smoke_trace():
    config = TemporalConvSNNPrototypeConfig.mnist_paper_prototype(time_horizon=2)
    model = TemporalConvSNNPrototype(config)
    with torch.no_grad():
        model.scnn1.weight.fill_(0.0)
        model.scnn1.bias.fill_(0.0)
        model.scnn2.weight.fill_(0.0)
        model.scnn2.bias.fill_(0.0)
        model.fc.weight.fill_(0.0)
        model.fc.bias.fill_(0.0)

    spec = extract_temporal_convsnn_spec(model)
    input_bounds = TemporalBounds(
        lower=torch.zeros((1, *spec.input_shape, spec.time_horizon)),
        upper=torch.zeros((1, *spec.input_shape, spec.time_horizon)),
    )
    input_spiking_star = compile_temporal_bounds_to_input_spiking_star(input_bounds)

    propagated = propagate_temporal_convsnn_spiking_stars(spec, input_spiking_star)
    trace = summarize_exact_spiking_star_trace(propagated)

    assert [row["layer_name"] for row in trace] == ["scnn1", "if1", "scnn2", "if2", "fc"]
    assert [row["input_branch_count"] for row in trace] == [1, 1, 1, 1, 1]
    assert [row["output_branch_count"] for row in trace] == [1, 1, 1, 1, 1]
    assert [row["pattern_time_horizon"] for row in trace] == [2, 2, 2, 2, 2]
    assert all(row["runtime_ms"] >= 0.0 for row in trace)
    if_rows = [row for row in trace if row["layer_kind"] == "if"]
    assert [row["candidate_pattern_count"] for row in if_rows] == [1, 1]
    assert [row["surviving_pattern_count"] for row in if_rows] == [1, 1]
