import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SNN_DECOMP_TEMPORAL_PARENT = ROOT / "src" / "snn_decomp"

sys.path.insert(0, str(SNN_DECOMP_TEMPORAL_PARENT))

from temporal_convsnn_prototype import (
    FiringTimePattern,
    SpikingStarSet,
    TemporalConvSNNSpec,
    initialize_exact_spiking_star_state,
)


def _load_star_class():
    spec = importlib.util.spec_from_file_location(
        "direct_star_module_for_exact_state",
        ROOT / "src" / "snn_decomp" / "sets" / "star.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Star


Star = _load_star_class()


def _make_spec() -> TemporalConvSNNSpec:
    return TemporalConvSNNSpec(
        model_family="temporal_convsnn_prototype",
        input_shape=(1, 1, 1),
        output_shape=(1,),
        time_horizon=2,
        layers=(),
    )


def test_initialize_exact_spiking_star_state_starts_empty():
    spec = _make_spec()
    input_star = Star.from_bounds(lb=np.array([0.0]), ub=np.array([1.0]))
    pattern = FiringTimePattern(torch.tensor([0]), time_horizon=spec.time_horizon)
    spiking_star = SpikingStarSet(input_star=input_star, patterns=(pattern,))

    state = initialize_exact_spiking_star_state(spec, spiking_star)

    assert state.spec == spec
    assert state.input_spiking_star == spiking_star
    assert state.layer_sets == ()


def test_exact_state_append_records_named_trace():
    spec = _make_spec()
    input_star = Star.from_bounds(lb=np.array([0.0]), ub=np.array([1.0]))
    pattern = FiringTimePattern(torch.tensor([0]), time_horizon=spec.time_horizon)
    spiking_star = SpikingStarSet(input_star=input_star, patterns=(pattern,))
    state = initialize_exact_spiking_star_state(spec, spiking_star)

    next_state = state.append(
        layer_name="if1",
        layer_kind="if",
        spiking_star_set=spiking_star,
    )

    assert len(next_state.layer_sets) == 1
    assert next_state.layer_sets[0].layer_name == "if1"
    assert next_state.layer_sets[0].layer_kind == "if"
    assert next_state.layer_sets[0].spiking_star_set == spiking_star
