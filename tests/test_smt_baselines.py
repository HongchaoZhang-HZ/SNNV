from __future__ import annotations

import pytest

pytest.importorskip("z3", reason="z3-solver is an optional 'smt' extra")

import numpy as np

from experiments.run_smt_baselines import (
    Weights,
    simulate_scores,
    solve_banerjee_smt,
    solve_seong_dcs,
    solve_seong_smt,
    write_tex_rows,
)


def test_simulate_scores_fires_target_once():
    weights = Weights(
        W1=np.array([[2.0, 0.0], [0.0, 0.0]]),
        b1=np.array([0.0, 0.0]),
        W2=np.array([[2.0, 0.0], [0.0, 0.0]]),
        b2=np.array([0.0, 0.0]),
    )
    scores = simulate_scores(
        weights, np.array([0, 3]), beta=0.9, threshold=1.0, num_steps=3
    )
    assert scores[0] > scores[1]


def test_dcs_certifies_when_all_cells_keep_label():
    weights = Weights(
        W1=np.array([[2.0, 0.0], [0.0, 0.0]]),
        b1=np.array([0.0, 0.0]),
        W2=np.array([[2.0, 0.0], [0.0, 0.0]]),
        b2=np.array([0.0, 0.0]),
    )
    instance = {
        "sample_id": 0,
        "image_idx": 0,
        "label": 0,
        "selected_indices": [0],
        "base_latencies": [0, 3],
        "choices": {"0": [0, 1]},
    }
    row = solve_seong_dcs(
        instance, weights,
        {"num_steps": 3, "beta": 0.9, "threshold": 1.0},
        timeout_s=5,
    )
    assert row["status"] == "certified"
    assert row["evaluated_cells"] == 2


@pytest.mark.parametrize("solver", [solve_banerjee_smt, solve_seong_smt])
def test_smt_encoders_certify_same_fixed_pixel_cells(solver):
    weights = Weights(
        W1=np.array([[2.0, 0.0], [0.0, 0.0]]),
        b1=np.array([0.0, 0.0]),
        W2=np.array([[2.0, 0.0], [0.0, 0.0]]),
        b2=np.array([0.0, 0.0]),
    )
    instance = {
        "sample_id": 0,
        "image_idx": 0,
        "label": 0,
        "selected_indices": [0],
        "base_latencies": [0, 3],
        "choices": {"0": [0, 1]},
    }
    row = solver(
        instance, weights,
        {"num_steps": 3, "beta": 0.9, "threshold": 1.0},
        timeout_s=5,
    )
    assert row["status"] == "certified"
    assert row["solver_status"] == "unsat"


def test_write_tex_rows_uses_payload_dataset(tmp_path):
    summary = [{
        "method": "banerjee_smt",
        "resolved_pct": 100.0,
        "certified_pct": 100.0,
        "certified": 1,
        "counterexample": 0,
        "timeout": 0,
        "unknown": 0,
        "median_runtime_s": 0.25,
    }]
    output = tmp_path / "rows.tex"
    write_tex_rows(summary, output, "fashion-mnist")
    assert "& Fashion-MNIST &" in output.read_text()
