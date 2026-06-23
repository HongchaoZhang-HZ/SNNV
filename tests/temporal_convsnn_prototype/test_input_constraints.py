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
    PixelPerturbationBounds,
    build_pixel_perturbation_bounds,
    compile_encoded_input_to_temporal_bounds,
    encode_bounds_to_feasible_times,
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
TTFSInputEncodingConfig = model_pkg.TTFSInputEncodingConfig


class TestPixelPerturbationBounds:
    @pytest.mark.unit
    def test_builds_clipped_bounds_for_brightest_non_background_pixels(self):
        image = torch.tensor(
            [[[0.0, 0.4, 0.9], [0.1, 0.0, 0.8]]],
            dtype=torch.float32,
        )

        bounds = build_pixel_perturbation_bounds(image, epsilon=0.25, k=2)

        assert bounds.perturbed_flat_indices.tolist() == [5, 2]
        assert torch.allclose(
            bounds.lower,
            torch.tensor(
                [[[0.0, 0.4, 0.65], [0.1, 0.0, 0.55]]],
                dtype=torch.float32,
            ),
        )
        assert torch.allclose(
            bounds.upper,
            torch.tensor(
                [[[0.0, 0.4, 1.0], [0.1, 0.0, 1.0]]],
                dtype=torch.float32,
            ),
        )


class TestEncodedTemporalInputSet:
    @pytest.mark.unit
    def test_encodes_pixel_bounds_into_feasible_time_masks(self):
        image = torch.tensor([[[0.0, 0.57, 1.0]]], dtype=torch.float32)
        bounds = build_pixel_perturbation_bounds(
            image,
            epsilon=0.19,
            k=1,
            perturbed_flat_indices=torch.tensor([1]),
        )
        config = TTFSInputEncodingConfig(time_horizon=5)

        encoded = encode_bounds_to_feasible_times(bounds, config)

        assert encoded.base_spike_times.tolist() == [[[4, 2, 0]]]
        assert encoded.perturbed_flat_indices.tolist() == [1]
        assert encoded.feasible_time_mask.shape == (1, 5)
        assert encoded.feasible_time_mask[0].tolist() == [False, True, True, False, False]

    @pytest.mark.unit
    def test_round_to_even_boundary_does_not_create_spurious_time_bucket(self):
        image = torch.tensor([[[0.625]]], dtype=torch.float32)
        bounds = build_pixel_perturbation_bounds(
            image,
            epsilon=0.0,
            k=1,
            perturbed_flat_indices=torch.tensor([0]),
        )
        config = TTFSInputEncodingConfig(time_horizon=5)

        encoded = encode_bounds_to_feasible_times(bounds, config)

        assert encoded.base_spike_times.item() == 2
        assert encoded.feasible_time_mask[0].tolist() == [False, False, True, False, False]

    @pytest.mark.unit
    def test_non_default_input_range_matches_executable_encoder(self):
        bounds = PixelPerturbationBounds(
            nominal=torch.tensor([[[0.0, 128.0, 255.0]]], dtype=torch.float32),
            lower=torch.tensor([[[0.0, 108.0, 255.0]]], dtype=torch.float32),
            upper=torch.tensor([[[0.0, 148.0, 255.0]]], dtype=torch.float32),
            perturbed_flat_indices=torch.tensor([1]),
        )
        config = TTFSInputEncodingConfig(
            time_horizon=5,
            input_min=0.0,
            input_max=255.0,
        )

        encoded = encode_bounds_to_feasible_times(bounds, config)

        assert encoded.base_spike_times.tolist() == [[[4, 2, 0]]]
        assert encoded.feasible_time_mask[0].tolist() == [False, False, True, False, False]


class TestEncodedInputCompilation:
    @pytest.mark.unit
    def test_singleton_feasible_time_is_compiled_as_exact_one_hot(self):
        image = torch.tensor([[[0.625]]], dtype=torch.float32)
        bounds = build_pixel_perturbation_bounds(
            image,
            epsilon=0.0,
            k=1,
            perturbed_flat_indices=torch.tensor([0]),
        )
        config = TTFSInputEncodingConfig(time_horizon=5)

        encoded = encode_bounds_to_feasible_times(bounds, config)
        compiled = compile_encoded_input_to_temporal_bounds(encoded, config)

        assert compiled.shape == (1, 1, 1, 1, 5)
        assert compiled.lower.tolist() == [[[[[0.0, 0.0, 1.0, 0.0, 0.0]]]]]
        assert compiled.upper.tolist() == [[[[[0.0, 0.0, 1.0, 0.0, 0.0]]]]]

    @pytest.mark.unit
    def test_non_singleton_pixel_keeps_only_feasible_times_relaxed(self):
        image = torch.tensor([[[0.0, 0.57, 1.0]]], dtype=torch.float32)
        bounds = build_pixel_perturbation_bounds(
            image,
            epsilon=0.19,
            k=1,
            perturbed_flat_indices=torch.tensor([1]),
        )
        config = TTFSInputEncodingConfig(time_horizon=5)

        encoded = encode_bounds_to_feasible_times(bounds, config)
        compiled = compile_encoded_input_to_temporal_bounds(encoded, config)

        assert compiled.shape == (1, 1, 1, 3, 5)
        assert compiled.lower.tolist() == [[[[[0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]]]]]
        assert compiled.upper.tolist() == [[[[[0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]]]]]
