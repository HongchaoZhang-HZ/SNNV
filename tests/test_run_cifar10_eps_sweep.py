from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from experiments import run_cifar10_eps_sweep as sweep


class _ConstantModel:
    def __init__(self, scores: list[float]):
        self.scores = np.asarray(scores, dtype=np.float64)

    def simulate_with_patterns(self, spike_train: torch.Tensor):
        del spike_train
        empty = np.empty((0, 0), dtype=np.uint8)
        return self.scores.copy(), empty, empty


class _LatencySensitiveModel:
    def simulate_with_patterns(self, spike_train: torch.Tensor):
        active = torch.nonzero(spike_train[0], as_tuple=False).flatten().tolist()
        scores = np.array([0.0, 1.0]) if active == [2] else np.array([1.0, 0.0])
        empty = np.empty((0, 0), dtype=np.uint8)
        return scores, empty, empty


class _NonFiniteModel:
    def simulate_with_patterns(self, spike_train: torch.Tensor):
        del spike_train
        empty = np.empty((0, 0), dtype=np.uint8)
        return np.array([np.nan, 1.0]), empty, empty


class _BoundarySensitiveModel:
    def __init__(self, violating_latency: int):
        self.violating_latency = violating_latency

    def simulate_with_patterns(self, spike_train: torch.Tensor):
        active = torch.nonzero(spike_train[0], as_tuple=False).flatten().tolist()
        latency = active[0] if active else spike_train.shape[1]
        scores = (
            np.array([0.0, 1.0])
            if latency == self.violating_latency
            else np.array([1.0, 0.0])
        )
        empty = np.empty((0, 0), dtype=np.uint8)
        return scores, empty, empty


def test_uniform_non_background_coordinates_is_seeded_and_not_brightness_ranked():
    image = np.array([0.0, 0.9, 0.1, 0.8, 0.2, 0.0])

    chosen_a = sweep.select_uniform_non_background_input_coordinates(image, 2, seed=17)
    chosen_b = sweep.select_uniform_non_background_input_coordinates(image, 2, seed=17)

    assert chosen_a.tolist() == chosen_b.tolist()
    assert len(chosen_a) == 2
    assert set(chosen_a).issubset({1, 2, 3, 4})
    assert chosen_a.tolist() != [1, 3]


def test_sound_joint_gap_never_uses_coordinate_wise_bounds():
    result = {
        "gap_joint": None,
        "lb": np.array([10.0, 0.0]),
        "ub": np.array([10.0, 1.0]),
        "invalid_subproblem": False,
    }
    assert sweep.sound_joint_margin(result, label=0) is None

    result["gap_joint"] = np.array([np.inf, 0.25])
    assert sweep.sound_joint_margin(result, label=0) == pytest.approx(0.25)


@pytest.mark.parametrize(("value", "actual_latency", "spurious_latency"), [(0.75, 1, 0), (0.25, 2, 1)])
def test_quantizer_boundary_drops_spurious_symbolic_latency_cells(
    value, actual_latency, spurious_latency
):
    representatives = sweep.concrete_latency_representatives(value, value, num_steps=3)

    assert set(representatives) == {actual_latency}
    assert representatives[actual_latency]["float32_value"] == value
    outcome = sweep.enumerate_concrete_latencies(
        _BoundarySensitiveModel(spurious_latency),
        np.array([value], dtype=np.float64),
        label=0,
        epsilon=0.0,
        input_coordinates=np.array([0]),
        num_steps=3,
        max_cases=10,
        deadline=None,
    )
    assert outcome["status"] == "C"
    assert outcome["total_concrete_cases"] == 1


def test_float32_endpoint_closure_includes_latency_eight_regression():
    image_value = float(np.float32(68 / 255))
    representatives = sweep.concrete_latency_representatives(
        image_value - 0.1, image_value + 0.1, num_steps=10
    )

    assert set(representatives) == {6, 7, 8}
    assert sweep.latency_from_values(
        torch.tensor([representatives[8]["float32_value"]]), 10
    ).item() == 8
    outcome = sweep.enumerate_concrete_latencies(
        _BoundarySensitiveModel(violating_latency=8),
        np.array([image_value], dtype=np.float64),
        label=0,
        epsilon=0.1,
        input_coordinates=np.array([0]),
        num_steps=10,
        max_cases=10,
        deadline=None,
    )
    assert outcome["status"] == "NR"
    assert outcome["counterexample"]["encoded_coordinate_latencies"] == [8]


def test_production_feasible_latencies_uses_float32_quantizer_contract():
    image_value = float(np.float32(68 / 255))

    assert sweep.feasible_latencies(
        image_value - 0.1, image_value + 0.1, num_steps=10
    ) == [6, 7, 8]


def test_production_feasible_latencies_excludes_codes_without_float32_witnesses():
    lower = np.float32(0.5)
    upper = np.nextafter(lower, np.float32(1.0))

    assert sweep.feasible_latencies(
        float(lower), float(upper), num_steps=33_554_432
    ) == [16_777_214, 16_777_216]


@pytest.mark.parametrize(
    ("lower", "upper", "num_steps"),
    [
        (0.0, 0.0, 10),
        (0.25, 0.25, 3),
        (0.75, 0.75, 3),
        (
            float(np.float32(68 / 255)) - 0.1,
            float(np.float32(68 / 255)) + 0.1,
            10,
        ),
        (
            0.5,
            float(np.nextafter(np.float32(0.5), np.float32(1.0))),
            33_554_432,
        ),
    ],
)
def test_production_feasible_latencies_matches_concrete_witness_oracle(
    lower, upper, num_steps
):
    expected = sorted(
        sweep.concrete_latency_representatives(lower, upper, num_steps=num_steps)
    )

    assert sweep.feasible_latencies(lower, upper, num_steps=num_steps) == expected


def test_adaptive_path_fails_closed_without_joint_margin(monkeypatch):
    monkeypatch.setattr(
        sweep,
        "build_symbolic_relaxation_lp",
        lambda *args, **kwargs: {
            "gap_joint": None,
            "lb": np.array([10.0, 0.0]),
            "ub": np.array([10.0, 1.0]),
            "invalid_subproblem": False,
        },
    )
    outcome = sweep.verify_adaptive_then_concrete(
        _ConstantModel([2.0, 1.0]),
        np.array([0.5], dtype=np.float64),
        label=0,
        epsilon=0.5,
        input_coordinates=np.array([0]),
        num_steps=3,
        max_split_depth=0,
        max_verifier_cases=1,
        max_concrete_cases=1,
        tight_bounds=False,
        split_strategy="selected",
        deadline=None,
    )

    assert outcome["status"] == "U"
    assert outcome["certificate"] is None


def test_adaptive_positive_margin_is_diagnostic_only(monkeypatch):
    monkeypatch.setattr(
        sweep,
        "build_symbolic_relaxation_lp",
        lambda *args, **kwargs: {
            "gap_joint": np.array([np.inf, 0.125]),
            "invalid_subproblem": False,
        },
    )
    outcome = sweep.verify_adaptive_then_concrete(
        _ConstantModel([0.0, 1.0]),
        np.array([0.5], dtype=np.float64),
        label=0,
        epsilon=0.5,
        input_coordinates=np.array([0]),
        num_steps=3,
        max_split_depth=0,
        max_verifier_cases=1,
        max_concrete_cases=1,
        tight_bounds=False,
        split_strategy="selected",
        deadline=None,
    )

    assert outcome["status"] == "NR"
    assert outcome["certificate"] is None
    assert outcome["adaptive_diagnostics"][0]["joint_margin_lower_bound"] == pytest.approx(
        0.125
    )


def test_non_robust_requires_replayable_concrete_latency_vector():
    image = np.array([0.5], dtype=np.float64)
    outcome = sweep.enumerate_concrete_latencies(
        _LatencySensitiveModel(),
        image,
        label=0,
        epsilon=0.5,
        input_coordinates=np.array([0]),
        num_steps=3,
        max_cases=10,
        deadline=None,
    )

    assert outcome["status"] == "NR"
    witness = outcome["counterexample"]
    assert witness["latency_vector"] == [2]
    assert witness["true_vs_violating_margin"] == pytest.approx(-1.0)
    assert witness["violating_competitor"] == 1
    assert witness["argmax_prediction"] == 1
    assert witness["violation_kind"] == "misclassification"
    assert witness["perturbed_input_coordinates"] == [0]
    assert len(witness["perturbed_coordinate_values"]) == 1
    assert witness["encoded_latency_vector"] == witness["latency_vector"]
    assert len(witness["encoded_latency_vector_sha256"]) == 64
    assert len(witness["concrete_input_sha256"]) == 64
    replay = _LatencySensitiveModel().simulate_with_patterns(
        sweep.spike_train_from_latencies(np.asarray(witness["latency_vector"]), 3)
    )[0]
    assert replay.tolist() == witness["scores"]
    parent_validation = sweep.validate_parent_counterexample_replay(
        _LatencySensitiveModel(),
        image,
        label=0,
        input_coordinates=np.array([0]),
        num_steps=3,
        certificate_tolerance=0.0,
        counterexample=witness,
    )
    assert parent_validation["parent_replay_validated"] is True


def test_completed_full_enumeration_certifies_only_positive_joint_margin():
    outcome = sweep.enumerate_concrete_latencies(
        _ConstantModel([2.0, 1.0]),
        np.array([0.5], dtype=np.float64),
        label=0,
        epsilon=0.5,
        input_coordinates=np.array([0]),
        num_steps=3,
        max_cases=10,
        deadline=None,
    )

    assert outcome["status"] == "C"
    assert outcome["certificate"]["kind"] == "exact_full_enumeration_joint_margin"
    assert outcome["certificate"]["joint_margin_lower_bound"] == pytest.approx(1.0)


def test_positive_margin_below_certificate_tolerance_is_unknown():
    outcome = sweep.enumerate_concrete_latencies(
        _ConstantModel([1.0005, 1.0]),
        np.array([0.5], dtype=np.float64),
        label=0,
        epsilon=0.0,
        input_coordinates=np.array([0]),
        num_steps=3,
        max_cases=10,
        deadline=None,
        certificate_tolerance=0.001,
    )

    assert outcome["status"] == "U"
    assert outcome["reason"] == "positive_margin_below_certificate_tolerance"
    assert outcome["counterexample"] is None
    assert outcome["certificate"] is None


def test_zero_margin_is_strict_margin_counterexample_even_with_positive_tolerance():
    outcome = sweep.enumerate_concrete_latencies(
        _ConstantModel([1.0, 1.0]),
        np.array([0.5], dtype=np.float64),
        label=0,
        epsilon=0.0,
        input_coordinates=np.array([0]),
        num_steps=3,
        max_cases=10,
        deadline=None,
        certificate_tolerance=0.001,
    )

    assert outcome["status"] == "NR"
    assert outcome["counterexample"]["true_vs_violating_margin"] == 0.0
    assert outcome["counterexample"]["violation_kind"] == "strict_margin_tie"


def test_nonfinite_concrete_score_is_unknown():
    outcome = sweep.enumerate_concrete_latencies(
        _NonFiniteModel(),
        np.array([0.5], dtype=np.float64),
        label=0,
        epsilon=0.0,
        input_coordinates=np.array([0]),
        num_steps=3,
        max_cases=10,
        deadline=None,
    )

    assert outcome["status"] == "U"
    assert outcome["reason"] == "nonfinite_concrete_scores"
    assert outcome["certificate"] is None
    assert outcome["counterexample"] is None


def test_incomplete_search_without_witness_is_unknown():
    outcome = sweep.enumerate_concrete_latencies(
        _ConstantModel([2.0, 1.0]),
        np.array([0.5], dtype=np.float64),
        label=0,
        epsilon=0.5,
        input_coordinates=np.array([0]),
        num_steps=3,
        max_cases=1,
        deadline=None,
    )

    assert outcome["status"] == "U"
    assert outcome["counterexample"] is None
    assert outcome["certificate"] is None


def test_summary_reports_c_nr_u_counts_without_confidence_intervals():
    records = [
        {"record_type": "case", "case_id": "a", "epsilon": 0.01, "status": "C", "clean_correct": True},
        {"record_type": "case", "case_id": "b", "epsilon": 0.01, "status": "NR", "clean_correct": True},
        {"record_type": "case", "case_id": "c", "epsilon": 0.03, "status": "U", "clean_correct": True},
        {"record_type": "case", "case_id": "d", "epsilon": 0.01, "status": "NR", "clean_correct": False},
        {"record_type": "case", "case_id": "a", "epsilon": 0.01, "status": "C", "clean_correct": True},
        {"record_type": "case", "case_id": "stale", "epsilon": 0.2, "status": "NR", "clean_correct": True},
    ]

    summary = sweep.summarize_records(records, expected_case_ids={"a", "b", "c", "d"})

    assert summary["overall"]["counts"] == {"C": 1, "NR": 1, "U": 1}
    assert summary["by_epsilon"]["0.01"]["counts"] == {"C": 1, "NR": 1, "U": 0}
    assert "confidence" not in json.dumps(summary).lower()
    assert "wilson" not in json.dumps(summary).lower()
    assert summary["excluded_clean_incorrect_records"] == 1
    assert summary["duplicate_current_case_records"] == 1
    assert summary["excluded_unexpected_case_records"] == 1


def test_clean_incorrect_explicit_query_is_rejected():
    with pytest.raises(ValueError, match="clean-incorrect"):
        sweep.require_clean_correct(image_index=12, label=3, prediction=8)


def test_append_jsonl_preserves_existing_records(tmp_path: Path):
    ledger = tmp_path / "cases.jsonl"
    sweep.append_jsonl(ledger, {"case_id": "first"})
    sweep.append_jsonl(ledger, {"case_id": "second"})

    assert [json.loads(line)["case_id"] for line in ledger.read_text().splitlines()] == [
        "first",
        "second",
    ]


def test_resume_requires_exact_contract_and_expected_case_ids():
    contract = {"schema_version": 3, "frozen": {"tau": 1e-9}}
    contract_hash = sweep.canonical_sha256(contract)
    records = [
        {
            "record_type": "run_header",
            "run_contract": contract,
            "run_contract_sha256": contract_hash,
        },
        {
            "record_type": "case",
            "case_id": "expected",
            "run_contract_sha256": contract_hash,
        },
    ]
    sweep.validate_resume_ledger(
        records,
        run_contract=contract,
        run_contract_sha256=contract_hash,
        expected_case_ids={"expected"},
    )

    with pytest.raises(ValueError, match="run-contract hash mismatch"):
        sweep.validate_resume_ledger(
            records,
            run_contract=contract,
            run_contract_sha256="different",
            expected_case_ids={"expected"},
        )
    with pytest.raises(ValueError, match="outside the frozen contract"):
        sweep.validate_resume_ledger(
            [records[0], {**records[1], "case_id": "stale"}],
            run_contract=contract,
            run_contract_sha256=contract_hash,
            expected_case_ids={"expected"},
        )
