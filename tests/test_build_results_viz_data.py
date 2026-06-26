import json
from pathlib import Path
import pytest

from scripts.build_results_viz_data import build_payload

TABLE1 = "experiments/outputs/table1_uniform_k5_eps005_full_depth.json"

ROW_KEYS = {"sample_id", "image_idx", "label", "pred", "pixels",
            "choice_counts", "n_cases", "gap", "certified", "runtime_s", "skipped"}
SUMMARY_KEYS = {"n", "certified_count", "not_robust_count", "certified_pct",
                "median_gap", "median_time_s", "median_cases", "max_cases", "conclusion"}


@pytest.fixture(scope="module")
def payload():
    return build_payload(TABLE1, [])


def test_meta_matches_source(payload):
    src = json.load(open(TABLE1))
    assert payload["meta"]["epsilon"] == src["epsilon"]
    assert payload["meta"]["k"] == src["k"]
    assert payload["meta"]["seed"] == src["seed"]
    assert payload["meta"]["source"].endswith("table1_uniform_k5_eps005_full_depth.json")


def test_all_four_datasets_present(payload):
    names = [d["dataset"] for d in payload["datasets"]]
    assert names == ["MNIST", "Fashion-MNIST", "CIFAR-10", "GTSRB"]


def test_rows_only_contain_known_keys_and_match_source(payload):
    src = json.load(open(TABLE1))
    for out_ds, src_ds in zip(payload["datasets"], src["datasets"]):
        assert len(out_ds["rows"]) == len(src_ds["rows"])
        for out_row, src_row in zip(out_ds["rows"], src_ds["rows"]):
            assert set(out_row).issubset(ROW_KEYS)
            for key in out_row:
                assert out_row[key] == src_row[key]  # verbatim, no invented values


def test_summary_subset_and_verbatim(payload):
    src = json.load(open(TABLE1))
    for out_ds, src_ds in zip(payload["datasets"], src["datasets"]):
        assert set(out_ds["summary"]).issubset(SUMMARY_KEYS)
        for key in out_ds["summary"]:
            assert out_ds["summary"][key] == src_ds["summary"][key]


def test_no_extra_invented_keys_at_top(payload):
    assert set(payload) == {"meta", "datasets", "baselines"}
