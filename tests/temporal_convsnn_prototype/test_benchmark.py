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
    Conv2DSpec,
    IFLayerSpec,
    LinearSpec,
    TemporalConvSNNSpec,
    build_pixel_perturbation_bounds,
    encode_bounds_to_feasible_times,
    extract_temporal_convsnn_spec,
)
from temporal_convsnn_prototype.benchmark import (
    benchmark_encoded_input,
    summarize_exact_profiling_rows,
    summarize_benchmark_rows,
    summarize_property_bab_rows,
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


class TestBenchmarkSummary:
    @pytest.mark.unit
    def test_summarize_benchmark_rows_groups_by_mode_epsilon_and_k(self):
        rows = [
            {
                "mode": "interval",
                "epsilon": 0.1,
                "k": 5,
                "certified": True,
                "runtime_ms": 10.0,
                "branch_count": 1,
                "feasible_case_count": 4,
                "budget_exceeded": False,
            },
            {
                "mode": "interval",
                "epsilon": 0.1,
                "k": 5,
                "certified": False,
                "runtime_ms": 20.0,
                "branch_count": 1,
                "feasible_case_count": 8,
                "budget_exceeded": False,
            },
            {
                "mode": "case_split",
                "epsilon": 0.1,
                "k": 5,
                "certified": True,
                "runtime_ms": 40.0,
                "branch_count": 8,
                "feasible_case_count": 8,
                "budget_exceeded": False,
            },
            {
                "mode": "exact_spiking_star",
                "epsilon": 0.1,
                "k": 5,
                "certified": True,
                "runtime_ms": 25.0,
                "branch_count": 3,
                "feasible_case_count": 8,
                "budget_exceeded": False,
            },
        ]

        summary = summarize_benchmark_rows(rows)

        assert summary == [
            {
                "mode": "case_split",
                "epsilon": 0.1,
                "k": 5,
                "num_samples": 1,
                "certified_count": 1,
                "certified_rate": 1.0,
                "avg_runtime_ms": 40.0,
                "avg_branch_count": 8.0,
                "avg_feasible_case_count": 8.0,
                "budget_exceeded_count": 0,
            },
            {
                "mode": "exact_spiking_star",
                "epsilon": 0.1,
                "k": 5,
                "num_samples": 1,
                "certified_count": 1,
                "certified_rate": 1.0,
                "avg_runtime_ms": 25.0,
                "avg_branch_count": 3.0,
                "avg_feasible_case_count": 8.0,
                "budget_exceeded_count": 0,
            },
            {
                "mode": "interval",
                "epsilon": 0.1,
                "k": 5,
                "num_samples": 2,
                "certified_count": 1,
                "certified_rate": 0.5,
                "avg_runtime_ms": 15.0,
                "avg_branch_count": 1.0,
                "avg_feasible_case_count": 6.0,
                "budget_exceeded_count": 0,
            },
        ]

    @pytest.mark.unit
    def test_summarize_exact_profiling_rows_identifies_if_hotspot_and_worst_sample(self):
        rows = [
            {
                "mode": "exact_spiking_star",
                "sample_index": 3,
                "runtime_ms": 12.0,
                "compile_input_ms": 1.0,
                "propagation_ms": 8.0,
                "certification_ms": 3.0,
                "peak_branch_count": 5,
                "layer_trace": [
                    {
                        "layer_name": "scnn1",
                        "layer_kind": "conv2d",
                        "output_branch_count": 1,
                        "candidate_pattern_count": None,
                        "surviving_pattern_count": None,
                    },
                    {
                        "layer_name": "if1",
                        "layer_kind": "if",
                        "output_branch_count": 5,
                        "candidate_pattern_count": 8,
                        "surviving_pattern_count": 5,
                    },
                    {
                        "layer_name": "if2",
                        "layer_kind": "if",
                        "output_branch_count": 4,
                        "candidate_pattern_count": 4,
                        "surviving_pattern_count": 4,
                    },
                ],
            },
            {
                "mode": "exact_spiking_star",
                "sample_index": 9,
                "runtime_ms": 20.0,
                "compile_input_ms": 2.0,
                "propagation_ms": 15.0,
                "certification_ms": 3.0,
                "peak_branch_count": 7,
                "layer_trace": [
                    {
                        "layer_name": "scnn1",
                        "layer_kind": "conv2d",
                        "output_branch_count": 1,
                        "candidate_pattern_count": None,
                        "surviving_pattern_count": None,
                    },
                    {
                        "layer_name": "if1",
                        "layer_kind": "if",
                        "output_branch_count": 7,
                        "candidate_pattern_count": 10,
                        "surviving_pattern_count": 7,
                    },
                    {
                        "layer_name": "if2",
                        "layer_kind": "if",
                        "output_branch_count": 2,
                        "candidate_pattern_count": 2,
                        "surviving_pattern_count": 2,
                    },
                ],
            },
        ]

        summary = summarize_exact_profiling_rows(rows)

        assert summary["num_samples"] == 2
        assert summary["avg_compile_input_ms"] == 1.5
        assert summary["avg_propagation_ms"] == 11.5
        assert summary["avg_certification_ms"] == 3.0
        assert summary["worst_sample_by_runtime"]["sample_index"] == 9
        assert summary["worst_sample_by_peak_branch_count"]["sample_index"] == 9
        assert summary["hottest_if_layer"]["layer_name"] == "if1"
        assert summary["hottest_if_layer"]["max_candidate_pattern_count"] == 10
        assert summary["hottest_if_layer"]["max_surviving_pattern_count"] == 7

    @pytest.mark.unit
    def test_summarize_property_bab_rows_reports_event_and_search_pressure(self):
        rows = [
            {
                "mode": "property_bab",
                "runtime_ms": 10.0,
                "property_total_event_count": 73,
                "property_pruned_event_count": 70,
                "property_undecided_event_count": 3,
                "property_lp_queries": 0,
                "property_hidden_pattern_enumerations": 0,
            },
            {
                "mode": "property_bab",
                "runtime_ms": 20.0,
                "property_total_event_count": 73,
                "property_pruned_event_count": 60,
                "property_undecided_event_count": 13,
                "property_lp_queries": 0,
                "property_hidden_pattern_enumerations": 0,
            },
        ]

        summary = summarize_property_bab_rows(rows)

        assert summary == {
            "num_samples": 2,
            "avg_runtime_ms": 15.0,
            "avg_total_event_count": 73.0,
            "avg_pruned_event_count": 65.0,
            "avg_undecided_event_count": 8.0,
            "max_undecided_event_count": 13,
            "total_lp_queries": 0,
            "total_hidden_pattern_enumerations": 0,
            "exact_fallback_used_count": 0,
            "max_exact_fallback_branch_count": 0,
        }


class TestBenchmarkEncodedInput:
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
        return extract_temporal_convsnn_spec(model), config.threshold

    @pytest.mark.unit
    def test_case_split_mode_reports_exact_branch_count(self, trained_like_spec):
        spec, threshold = trained_like_spec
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

        row = benchmark_encoded_input(
            spec=spec,
            encoded_input=encoded,
            target_class=0,
            threshold=threshold,
            encoding_config=config,
            epsilon=0.19,
            k=1,
            sample_index=0,
            true_label=0,
            mode="case_split",
            max_cases=4,
        )

        assert row["mode"] == "case_split"
        assert row["certified"] is True
        assert row["branch_count"] == 2
        assert row["feasible_case_count"] == 2
        assert row["budget_exceeded"] is False

    @pytest.mark.unit
    def test_interval_mode_uses_single_branch_summary(self, trained_like_spec):
        spec, threshold = trained_like_spec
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

        row = benchmark_encoded_input(
            spec=spec,
            encoded_input=encoded,
            target_class=0,
            threshold=threshold,
            encoding_config=config,
            epsilon=0.19,
            k=1,
            sample_index=0,
            true_label=0,
            mode="interval",
            max_cases=4,
        )

        assert row["mode"] == "interval"
        assert row["branch_count"] == 1
        assert row["feasible_case_count"] == 2
        assert row["budget_exceeded"] is False

    @pytest.mark.unit
    def test_exact_spiking_star_mode_reports_exact_branch_count_on_tiny_spec(self):
        spec = TemporalConvSNNSpec(
            model_family="temporal_convsnn_prototype",
            input_shape=(1, 1, 1),
            output_shape=(2,),
            time_horizon=2,
            layers=(
                Conv2DSpec(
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
                    weight=torch.tensor([[[[1.1]]]]),
                    bias=torch.tensor([0.0]),
                ),
                IFLayerSpec(
                    name="if1",
                    kind="if",
                    input_shape=(1, 1, 1),
                    output_shape=(1, 1, 1),
                    threshold=1.0,
                    reset="hard_zero_clamped_after_first_spike",
                ),
                LinearSpec(
                    name="fc",
                    kind="linear",
                    input_features=1,
                    output_features=2,
                    input_shape=(1,),
                    output_shape=(2,),
                    weight=torch.tensor([[2.0], [0.0]]),
                    bias=torch.tensor([0.0, 0.0]),
                ),
            ),
        )
        image = torch.tensor([[[0.625]]], dtype=torch.float32)
        bounds = build_pixel_perturbation_bounds(
            image,
            epsilon=0.0,
            k=0,
        )
        encoded = encode_bounds_to_feasible_times(
            bounds,
            TTFSInputEncodingConfig(time_horizon=2, alpha=1.0),
        )

        row = benchmark_encoded_input(
            spec=spec,
            encoded_input=encoded,
            target_class=0,
            threshold=1.0,
            encoding_config=TTFSInputEncodingConfig(time_horizon=2, alpha=1.0),
            epsilon=0.0,
            k=0,
            sample_index=0,
            true_label=0,
            mode="exact_spiking_star",
            max_cases=4,
        )

        assert row["mode"] == "exact_spiking_star"
        assert row["certified"] is True
        assert row["branch_count"] == 1
        assert row["feasible_case_count"] == 1
        assert row["budget_exceeded"] is False
        assert row["compile_input_ms"] >= 0.0
        assert row["propagation_ms"] >= 0.0
        assert row["certification_ms"] >= 0.0
        assert row["peak_branch_count"] == 1
        assert row["max_if_candidate_pattern_count"] == 1
        assert row["max_if_surviving_pattern_count"] == 1
        assert [layer["layer_name"] for layer in row["layer_trace"]] == ["scnn1", "if1", "fc"]

    @pytest.mark.unit
    def test_property_bab_mode_reports_event_pruning_without_pattern_enumeration(self):
        spec = TemporalConvSNNSpec(
            model_family="temporal_convsnn_prototype",
            input_shape=(1, 1, 1),
            output_shape=(2,),
            time_horizon=2,
            layers=(
                Conv2DSpec(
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
                    weight=torch.tensor([[[[1.1]]]]),
                    bias=torch.tensor([0.0]),
                ),
                IFLayerSpec(
                    name="if1",
                    kind="if",
                    input_shape=(1, 1, 1),
                    output_shape=(1, 1, 1),
                    threshold=1.0,
                    reset="hard_zero_clamped_after_first_spike",
                ),
                LinearSpec(
                    name="fc",
                    kind="linear",
                    input_features=1,
                    output_features=2,
                    input_shape=(1,),
                    output_shape=(2,),
                    weight=torch.tensor([[2.0], [0.0]]),
                    bias=torch.tensor([0.0, 0.0]),
                ),
            ),
        )
        image = torch.tensor([[[0.625]]], dtype=torch.float32)
        bounds = build_pixel_perturbation_bounds(image, epsilon=0.0, k=0)
        config = TTFSInputEncodingConfig(time_horizon=2, alpha=1.0)
        encoded = encode_bounds_to_feasible_times(bounds, config)

        row = benchmark_encoded_input(
            spec=spec,
            encoded_input=encoded,
            target_class=0,
            threshold=1.0,
            encoding_config=config,
            epsilon=0.0,
            k=0,
            sample_index=0,
            true_label=0,
            mode="property_bab",
            max_cases=4,
        )

        assert row["mode"] == "property_bab"
        assert row["certified"] is True
        assert row["branch_count"] == 1
        assert row["property_status"] == "certified"
        assert row["property_total_event_count"] == 3
        assert row["property_undecided_event_count"] == 0
        assert row["property_hidden_pattern_enumerations"] == 0

    @pytest.mark.unit
    def test_property_bab_exact_mode_reports_old_exact_fallback_stats(self):
        spec = TemporalConvSNNSpec(
            model_family="temporal_convsnn_prototype",
            input_shape=(1, 1, 1),
            output_shape=(2,),
            time_horizon=2,
            layers=(
                Conv2DSpec(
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
                ),
                IFLayerSpec(
                    name="if1",
                    kind="if",
                    input_shape=(1, 1, 1),
                    output_shape=(1, 1, 1),
                    threshold=1.0,
                    reset="hard_zero_clamped_after_first_spike",
                ),
                LinearSpec(
                    name="fc",
                    kind="linear",
                    input_features=1,
                    output_features=2,
                    input_shape=(1,),
                    output_shape=(2,),
                    weight=torch.tensor([[1.0], [1.0]]),
                    bias=torch.tensor([0.0, 0.0]),
                ),
            ),
        )
        image = torch.tensor([[[0.625]]], dtype=torch.float32)
        bounds = build_pixel_perturbation_bounds(image, epsilon=0.0, k=0)
        config = TTFSInputEncodingConfig(time_horizon=2, alpha=1.0)
        encoded = encode_bounds_to_feasible_times(bounds, config)

        row = benchmark_encoded_input(
            spec=spec,
            encoded_input=encoded,
            target_class=0,
            threshold=1.0,
            encoding_config=config,
            epsilon=0.0,
            k=0,
            sample_index=0,
            true_label=0,
            mode="property_bab_exact",
            max_cases=4,
        )

        assert row["mode"] == "property_bab_exact"
        assert row["property_status"] == "unsafe"
        assert row["certified"] is False
        assert row["property_exact_fallback_used"] is True
        assert row["property_exact_fallback_branch_count"] == 1
        assert row["property_lp_queries"] > 0
        assert row["property_hidden_pattern_enumerations"] > 0
