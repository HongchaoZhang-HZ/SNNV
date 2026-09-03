from experiments.analyze_scale_campaign import outcome, stability_interval


def test_outcome_contract_keeps_timeout_distinct():
    assert outcome({"conclusion": "certified"}, "adaptive") == "C"
    assert outcome({"conclusion": "not_robust"}, "adaptive") == "NR"
    assert outcome({"conclusion": "unknown", "timed_out": False}, "adaptive") == "U"
    assert outcome({"conclusion": "unknown", "timed_out": True}, "adaptive") == "timeout"
    assert outcome(
        {"conclusion": "unknown", "evaluated_cells": 9, "total_cells": 10},
        "dcs",
    ) == "timeout"


def test_stability_interval_is_seeded_and_contains_constant_mean():
    first = stability_interval([1.0] * 20, seed=7, replicates=100)
    second = stability_interval([1.0] * 20, seed=7, replicates=100)
    assert first == second == [1.0, 1.0]
