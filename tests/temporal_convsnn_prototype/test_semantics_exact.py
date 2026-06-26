import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SNN_DECOMP_TEMPORAL_PARENT = ROOT / "src" / "snn_decomp"

sys.path.insert(0, str(SNN_DECOMP_TEMPORAL_PARENT))

from temporal_convsnn_prototype import (
    Conv2DSpec,
    FiringTimePattern,
    LinearSpec,
    SpikingStarSet,
    propagate_exact_conv2d_layer,
    propagate_exact_linear_layer,
)


def _load_star_class():
    spec = importlib.util.spec_from_file_location(
        "direct_star_module_for_exact_semantics",
        ROOT / "src" / "snn_decomp" / "sets" / "star.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Star


Star = _load_star_class()


def test_propagate_exact_linear_layer_builds_time_slices_per_pattern():
    input_star = Star.from_bounds(lb=np.array([0.0, 1.0]), ub=np.array([1.0, 2.0]))
    patterns = (
        FiringTimePattern(torch.tensor([0]), time_horizon=2),
        FiringTimePattern(torch.tensor([1]), time_horizon=2),
    )
    spiking_star = SpikingStarSet(input_star=input_star, patterns=patterns)
    layer = LinearSpec(
        name="fc",
        kind="linear",
        input_features=1,
        output_features=1,
        input_shape=(1,),
        output_shape=(1,),
        weight=torch.tensor([[2.0]]),
        bias=torch.tensor([0.5]),
    )

    result = propagate_exact_linear_layer(spiking_star, layer)

    assert result.output_set.patterns == patterns
    assert len(result.time_slices) == 2
    assert len(result.time_slices[0]) == 2

    expected_t0 = input_star.affine_map(np.array([[2.0, 0.0]]), np.array([0.5]))
    expected_t1 = input_star.affine_map(np.array([[0.0, 2.0]]), np.array([0.5]))
    np.testing.assert_allclose(result.time_slices[0][0].V, expected_t0.V)
    np.testing.assert_allclose(result.time_slices[0][1].V, expected_t1.V)


def test_propagate_exact_conv2d_layer_matches_single_timestep_affine_image():
    input_star = Star.from_bounds(lb=np.array([0.0, 1.0]), ub=np.array([1.0, 2.0]))
    pattern = FiringTimePattern(torch.tensor([0]), time_horizon=1)
    spiking_star = SpikingStarSet(input_star=input_star, patterns=(pattern,))
    layer = Conv2DSpec(
        name="scnn1",
        kind="conv2d",
        input_shape=(1, 1, 2),
        output_shape=(1, 1, 2),
        in_channels=1,
        out_channels=1,
        kernel_size=(1, 1),
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups=1,
        weight=torch.tensor([[[[3.0]]]]),
        bias=torch.tensor([0.25]),
    )

    result = propagate_exact_conv2d_layer(spiking_star, layer)

    expected = input_star.affine_map(3.0 * np.eye(2), np.array([0.25, 0.25]))
    assert len(result.time_slices) == 1
    assert len(result.time_slices[0]) == 1
    np.testing.assert_allclose(result.time_slices[0][0].V, expected.V)
