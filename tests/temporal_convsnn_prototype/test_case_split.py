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
    CaseSplitBudgetExceededError,
    build_pixel_perturbation_bounds,
    count_encoded_input_cases,
    encode_bounds_to_feasible_times,
    enumerate_encoded_input_case_bounds,
    verify_case_split_earliest_spike_target,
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
TemporalConvSNNPrototype = model_pkg.TemporalConvSNNPrototype
TemporalConvSNNPrototypeConfig = model_pkg.TemporalConvSNNPrototypeConfig

from temporal_convsnn_prototype import extract_temporal_convsnn_spec


class TestCaseSplitEnumeration:
    @pytest.mark.unit
    def test_single_ambiguous_pixel_enumerates_one_hot_cases(self):
        image = torch.tensor([[[0.0, 0.57, 1.0]]], dtype=torch.float32)
        bounds = build_pixel_perturbation_bounds(
            image,
            epsilon=0.19,
            k=1,
            perturbed_flat_indices=torch.tensor([1]),
        )
        config = TTFSInputEncodingConfig(time_horizon=5)
        encoded = encode_bounds_to_feasible_times(bounds, config)

        assert count_encoded_input_cases(encoded) == 2

        cases = enumerate_encoded_input_case_bounds(encoded, config, max_cases=4)

        assert len(cases) == 2
        assert cases[0].lower.tolist() == [[[[[0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]]]]]
        assert cases[0].upper.tolist() == cases[0].lower.tolist()
        assert cases[1].lower.tolist() == [[[[[0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]]]]]
        assert cases[1].upper.tolist() == cases[1].lower.tolist()

    @pytest.mark.unit
    def test_multiple_ambiguous_pixels_take_cartesian_product(self):
        image = torch.tensor([[[0.57, 0.57]]], dtype=torch.float32)
        bounds = build_pixel_perturbation_bounds(
            image,
            epsilon=0.19,
            k=2,
            perturbed_flat_indices=torch.tensor([0, 1]),
        )
        config = TTFSInputEncodingConfig(time_horizon=5)
        encoded = encode_bounds_to_feasible_times(bounds, config)

        assert count_encoded_input_cases(encoded) == 4
        cases = enumerate_encoded_input_case_bounds(encoded, config, max_cases=4)

        assert len(cases) == 4
        realized = {
            tuple(torch.nonzero(case.lower[0, 0, 0], as_tuple=False)[:, 1].tolist())
            for case in cases
        }
        assert realized == {(1, 1), (1, 2), (2, 1), (2, 2)}

    @pytest.mark.unit
    def test_budget_guard_rejects_excessive_case_count(self):
        image = torch.tensor([[[0.57, 0.57]]], dtype=torch.float32)
        bounds = build_pixel_perturbation_bounds(
            image,
            epsilon=0.19,
            k=2,
            perturbed_flat_indices=torch.tensor([0, 1]),
        )
        config = TTFSInputEncodingConfig(time_horizon=5)
        encoded = encode_bounds_to_feasible_times(bounds, config)

        with pytest.raises(CaseSplitBudgetExceededError, match="exceeds max_cases"):
            enumerate_encoded_input_case_bounds(encoded, config, max_cases=3)


class TestCaseSplitVerification:
    @pytest.fixture
    def trained_like_spec(self):
        torch.manual_seed(0)
        config = TemporalConvSNNPrototypeConfig.mnist_paper_prototype(time_horizon=4)
        model = TemporalConvSNNPrototype(config)
        with torch.no_grad():
            model.scnn1.weight.fill_(0.0)
            model.scnn1.bias.fill_(0.0)
            model.scnn2.weight.fill_(0.0)
            model.scnn2.bias.fill_(0.0)
            model.fc.weight.fill_(0.0)
            model.fc.bias[:] = torch.tensor([1.5] + [0.0] * 9)
        return extract_temporal_convsnn_spec(model)

    @pytest.mark.unit
    def test_case_split_verification_certifies_when_all_branches_preserve_target(self, trained_like_spec):
        image = torch.zeros((1, 28, 28), dtype=torch.float32)
        image[0, 0, 0] = 0.57
        bounds = build_pixel_perturbation_bounds(
            image,
            epsilon=0.19,
            k=1,
            perturbed_flat_indices=torch.tensor([0]),
        )
        config = TTFSInputEncodingConfig(time_horizon=4)
        encoded = encode_bounds_to_feasible_times(bounds, config)

        result = verify_case_split_earliest_spike_target(
            spec=trained_like_spec,
            encoded_input=encoded,
            target_class=0,
            encoding_config=config,
            max_cases=4,
        )

        assert result.branch_count == 2
        assert result.certified is True
        assert result.branch_certified == (True, True)
