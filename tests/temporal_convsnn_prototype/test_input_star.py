import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SNN_PACK_TEMPORAL = ROOT / "src" / "snn_pack" / "temporal_convsnn_prototype"
SNN_DECOMP_TEMPORAL_PARENT = ROOT / "src" / "snn_decomp"

sys.path.insert(0, str(SNN_DECOMP_TEMPORAL_PARENT))

from temporal_convsnn_prototype import (
    build_pixel_perturbation_bounds,
    compile_encoded_input_to_input_spiking_star,
    compile_temporal_bounds_to_input_spiking_star,
    compile_temporal_bounds_to_input_star,
    encode_bounds_to_feasible_times,
    TemporalBounds,
)


def _load_model_package():
    package_name = "model_side_temporal_convsnn_prototype_for_input_star"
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
TTFSInputEncodingConfig = model_pkg.TTFSInputEncodingConfig


def test_compile_temporal_bounds_to_input_star_uses_time_major_flattening():
    bounds = TemporalBounds(
        lower=torch.tensor([[[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]]]),
        upper=torch.tensor([[[[[1.5, 2.5, 3.5], [4.5, 5.5, 6.5]]]]]),
    )

    star = compile_temporal_bounds_to_input_star(bounds)

    np.testing.assert_allclose(star.state_lb, np.array([1.0, 4.0, 2.0, 5.0, 3.0, 6.0]))
    np.testing.assert_allclose(star.state_ub, np.array([1.5, 4.5, 2.5, 5.5, 3.5, 6.5]))


def test_compile_temporal_bounds_to_input_star_collapses_exact_point_to_constant_star():
    bounds = TemporalBounds(
        lower=torch.tensor([[[[[1.0, 2.0]]]]]),
        upper=torch.tensor([[[[[1.0, 2.0]]]]]),
    )

    star = compile_temporal_bounds_to_input_star(bounds)

    assert star.V.shape == (2, 1)
    np.testing.assert_allclose(star.V[:, 0], np.array([1.0, 2.0]))
    assert star.C.shape == (0, 0)
    assert star.d.shape == (0,)


def test_compile_temporal_bounds_to_input_spiking_star_builds_single_seed_pattern():
    bounds = TemporalBounds(
        lower=torch.zeros((1, 1, 2, 1, 3)),
        upper=torch.ones((1, 1, 2, 1, 3)),
    )

    spiking_star = compile_temporal_bounds_to_input_spiking_star(bounds)

    assert spiking_star.num_patterns == 1
    assert spiking_star.patterns[0].firing_times.tolist() == [[[3], [3]]]
    assert spiking_star.patterns[0].time_horizon == 3
    np.testing.assert_allclose(spiking_star.input_star.state_lb, np.zeros(6))
    np.testing.assert_allclose(spiking_star.input_star.state_ub, np.ones(6))


def test_compile_encoded_input_to_input_spiking_star_wraps_existing_input_contract():
    image = torch.tensor([[[0.625]]], dtype=torch.float32)
    pixel_bounds = build_pixel_perturbation_bounds(
        image,
        epsilon=0.0,
        k=1,
        perturbed_flat_indices=torch.tensor([0]),
    )
    config = TTFSInputEncodingConfig(time_horizon=5)
    encoded = encode_bounds_to_feasible_times(pixel_bounds, config)

    spiking_star = compile_encoded_input_to_input_spiking_star(encoded, config)

    np.testing.assert_allclose(spiking_star.input_star.state_lb, np.array([0.0, 0.0, 1.0, 0.0, 0.0]))
    np.testing.assert_allclose(spiking_star.input_star.state_ub, np.array([0.0, 0.0, 1.0, 0.0, 0.0]))
