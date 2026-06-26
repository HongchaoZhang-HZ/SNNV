import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SNN_DECOMP_TEMPORAL_PARENT = ROOT / "src" / "snn_decomp"

sys.path.insert(0, str(SNN_DECOMP_TEMPORAL_PARENT))

from temporal_convsnn_prototype import (
    Conv2DSpec,
    FiringTimePattern,
    IFLayerSpec,
    LinearSpec,
    SpikingStarSet,
    TemporalConvSNNSpec,
    propagate_temporal_convsnn_spiking_stars,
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
