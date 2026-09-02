"""Tests for the canonical rebuttal-result merger (synthetic fixtures only)."""

from __future__ import annotations

import hashlib
import json

import pytest

from experiments.aggregate_rebuttal_results import (
    MergeError,
    build_payload,
    load_result_file,
    main,
    merge_result_files,
    serialize_payload,
)


def block(conclusion="certified", time_sec=1.0, timed_out=False, **extra):
    method_block = {"conclusion": conclusion, "time_sec": time_sec, "timed_out": timed_out}
    method_block.update(extra)
    return method_block


def record(setting="19D+1L", eps=0.05, sample_id=0, pixel_seed=0, label=3,
           adaptive=None, full_depth=None, dcs=None, **identity):
    rec = {
        "setting": setting,
        "eps": eps,
        "sample_id": sample_id,
        "pixel_seed": pixel_seed,
        "label": label,
        "adaptive": adaptive,
        "full_depth": full_depth,
        "dcs": dcs,
    }
    rec.update(identity)
    return rec


def write_file(path, records, meta=None):
    path.write_text(json.dumps({"meta": meta or {"experiment": "synthetic"},
                                "records": records}))
    return path


def merge_paths(paths, cap_seconds=None):
    loaded = [load_result_file(p) for p in paths]
    merged = merge_result_files(loaded)
    return build_payload(loaded, merged, cap_seconds)


def test_method_wise_replacement_keeps_base_blocks(tmp_path):
    base = write_file(tmp_path / "base.json", [
        record(sample_id=0,
               adaptive=block("certified", 1.0),
               dcs=block("unknown", 2.0)),
    ])
    patch = write_file(tmp_path / "patch.json", [
        record(sample_id=0,
               adaptive=None,
               full_depth=block("not_robust", 4.0),
               dcs=block("certified", 3.0)),
    ])
    payload = merge_paths([base, patch])
    assert payload["n_queries"] == 1
    merged = payload["records"][0]
    # Base adaptive survives the null patch block; patch replaces dcs and
    # supplies the previously missing full_depth.
    assert merged["adaptive"] == block("certified", 1.0)
    assert merged["full_depth"] == block("not_robust", 4.0)
    assert merged["dcs"] == block("certified", 3.0)
    counts = payload["summary"]["per_method"]
    assert counts["adaptive"]["counts"]["certified"] == 1
    assert counts["full_depth"]["counts"]["not_robust"] == 1
    assert counts["dcs"]["counts"]["certified"] == 1


def test_union_adds_records_only_present_in_later_files(tmp_path):
    base = write_file(tmp_path / "base.json",
                      [record(sample_id=0, adaptive=block())])
    patch = write_file(tmp_path / "patch.json",
                       [record(sample_id=1, dcs=block("unknown"))])
    payload = merge_paths([base, patch])
    assert payload["n_queries"] == 2
    assert [r["sample_id"] for r in payload["records"]] == [0, 1]


def test_duplicate_canonical_key_within_one_file_fails(tmp_path):
    path = write_file(tmp_path / "dup.json", [
        record(sample_id=7, adaptive=block()),
        record(sample_id=7, dcs=block()),
    ])
    with pytest.raises(MergeError, match="duplicate canonical key"):
        merge_result_files([load_result_file(path)])


def test_identity_conflict_across_files_fails_loudly(tmp_path):
    base = write_file(tmp_path / "base.json",
                      [record(sample_id=0, label=3, adaptive=block())])
    patch = write_file(tmp_path / "patch.json",
                       [record(sample_id=0, label=4, dcs=block())])
    with pytest.raises(MergeError, match=r"\['label'\]"):
        merge_result_files([load_result_file(p) for p in [base, patch]])


def test_null_methods_stay_missing_and_are_never_imputed(tmp_path):
    base = write_file(tmp_path / "base.json", [
        record(sample_id=0, adaptive=block("not_robust", 1.5)),
        record(sample_id=1, adaptive=block("certified", 0.5)),
    ])
    payload = merge_paths([base])
    per_method = payload["summary"]["per_method"]
    assert per_method["full_depth"]["counts"] == {
        "missing": 2, "certified": 0, "not_robust": 0, "unknown": 0,
    }
    assert per_method["full_depth"]["n_timed_out"] == 0
    assert per_method["full_depth"]["wall_time_actual"]["n_with_time"] == 0
    assert per_method["full_depth"]["wall_time_actual"]["total_s"] is None
    # No verdict leaks from adaptive into the missing methods.
    for merged in payload["records"]:
        assert merged["full_depth"] is None
        assert merged["dcs"] is None
        assert merged["provenance"]["full_depth"] is None


def test_retained_blocks_are_preserved_verbatim(tmp_path):
    retained = block("unknown", 20.000072, evaluated_cells=115110,
                     total_cells=1099511627776, witness=None)
    # Retained full_depth/dcs blocks carry no timed_out flag at all.
    del retained["timed_out"]
    base = write_file(tmp_path / "base.json",
                      [record(sample_id=0, full_depth=retained)])
    payload = merge_paths([base])
    assert payload["records"][0]["full_depth"] == retained
    counts = payload["summary"]["per_method"]["full_depth"]
    assert counts["counts"]["unknown"] == 1
    assert counts["n_timed_out"] == 0
    assert counts["wall_time_actual"]["total_s"] == pytest.approx(20.000072)


def test_timed_out_counted_separately_from_conclusions(tmp_path):
    base = write_file(tmp_path / "base.json", [
        record(sample_id=0, adaptive=block("unknown", 10.0, timed_out=True)),
        record(sample_id=1, adaptive=block("unknown", 3.0)),
        record(sample_id=2, adaptive=block("certified", 1.0)),
    ])
    summary = merge_paths([base])["summary"]["per_method"]["adaptive"]
    assert summary["counts"] == {
        "missing": 0, "certified": 1, "not_robust": 0, "unknown": 2,
    }
    assert summary["n_timed_out"] == 1


def test_timed_out_with_verdict_is_contradictory(tmp_path):
    path = write_file(tmp_path / "bad.json", [
        record(sample_id=0, adaptive=block("certified", 1.0, timed_out=True)),
    ])
    with pytest.raises(MergeError, match="timed_out"):
        merge_result_files([load_result_file(path)])


def test_unknown_conclusion_vocabulary_fails_loudly(tmp_path):
    path = write_file(tmp_path / "bad.json", [
        record(sample_id=0, dcs=block("counterexample")),
    ])
    with pytest.raises(MergeError, match="allowed conclusions"):
        merge_result_files([load_result_file(path)])


def test_status_alias_is_supported(tmp_path):
    legacy = {"status": "certified", "wall_time_s": 2.5, "timed_out": False}
    base = write_file(tmp_path / "base.json",
                      [record(sample_id=0, adaptive=legacy)])
    payload = merge_paths([base])
    summary = payload["summary"]["per_method"]["adaptive"]
    assert summary["counts"]["certified"] == 1
    assert summary["wall_time_actual"]["total_s"] == pytest.approx(2.5)
    assert payload["records"][0]["adaptive"] == legacy


def test_missing_outcome_field_fails_loudly(tmp_path):
    path = write_file(tmp_path / "bad.json",
                      [record(sample_id=0, adaptive={"time_sec": 1.0})])
    with pytest.raises(MergeError, match="no outcome field"):
        merge_result_files([load_result_file(path)])


def test_conflicting_outcome_fields_fail_loudly(tmp_path):
    path = write_file(tmp_path / "bad.json", [
        record(sample_id=0,
               adaptive={"conclusion": "certified", "status": "unknown",
                         "time_sec": 1.0}),
    ])
    with pytest.raises(MergeError, match="conflicting outcome fields"):
        merge_result_files([load_result_file(path)])


def test_agreeing_outcome_aliases_are_accepted(tmp_path):
    base = write_file(tmp_path / "base.json", [
        record(sample_id=0,
               adaptive={"conclusion": "unknown", "status": "unknown",
                         "time_sec": 1.0}),
    ])
    counts = merge_paths([base])["summary"]["per_method"]["adaptive"]["counts"]
    assert counts["unknown"] == 1


def test_conflicting_wall_time_fields_fail_loudly(tmp_path):
    path = write_file(tmp_path / "bad.json", [
        record(sample_id=0,
               adaptive={"conclusion": "certified", "time_sec": 1.0,
                         "wall_time_s": 2.0}),
    ])
    with pytest.raises(MergeError, match="conflicting wall-time fields"):
        merge_result_files([load_result_file(path)])


def test_agreeing_wall_time_aliases_are_accepted(tmp_path):
    base = write_file(tmp_path / "base.json", [
        record(sample_id=0,
               adaptive={"conclusion": "certified", "time_sec": 1.5,
                         "runtime_s": 1.5}),
    ])
    actual = merge_paths([base])["summary"]["per_method"]["adaptive"]["wall_time_actual"]
    assert actual["total_s"] == pytest.approx(1.5)


def test_actual_versus_clipped_time_summaries(tmp_path):
    base = write_file(tmp_path / "base.json", [
        record(sample_id=0, adaptive=block("certified", 1.0)),
        record(sample_id=1, adaptive=block("unknown", 5.0, timed_out=True)),
        record(sample_id=2, adaptive=None),
    ])
    payload = merge_paths([base], cap_seconds=2.0)
    summary = payload["summary"]["per_method"]["adaptive"]
    actual = summary["wall_time_actual"]
    clipped = summary["wall_time_clipped"]
    # Actual times are never overwritten by the cap.
    assert actual["total_s"] == pytest.approx(6.0)
    assert actual["max_s"] == pytest.approx(5.0)
    assert clipped["cap_seconds"] == pytest.approx(2.0)
    assert clipped["n_clipped"] == 1
    assert clipped["total_s"] == pytest.approx(3.0)
    assert clipped["max_s"] == pytest.approx(2.0)
    # The missing method block contributes no imputed time to either summary.
    assert actual["n_with_time"] == clipped["n_with_time"] == 2
    # Record-level blocks keep their original actual times.
    assert payload["records"][1]["adaptive"]["time_sec"] == pytest.approx(5.0)


def test_no_clipped_summary_without_cap(tmp_path):
    base = write_file(tmp_path / "base.json",
                      [record(sample_id=0, adaptive=block())])
    payload = merge_paths([base])
    assert payload["cap_seconds"] is None
    assert "wall_time_clipped" not in payload["summary"]["per_method"]["adaptive"]


def test_records_are_sorted_by_canonical_key(tmp_path):
    base = write_file(tmp_path / "base.json", [
        record(setting="19D+1L", eps=0.2, sample_id=1, pixel_seed=0, adaptive=block()),
        record(setting="10D+10L", eps=0.2, sample_id=9, pixel_seed=1, adaptive=block()),
        record(setting="19D+1L", eps=0.05, sample_id=2, pixel_seed=0, adaptive=block()),
        record(setting="19D+1L", eps=0.2, sample_id=1, pixel_seed=2, adaptive=block()),
    ])
    payload = merge_paths([base])
    keys = [(r["setting"], r["eps"], r["sample_id"], r["pixel_seed"])
            for r in payload["records"]]
    assert keys == [
        ("10D+10L", 0.2, 9, 1),
        ("19D+1L", 0.05, 2, 0),
        ("19D+1L", 0.2, 1, 0),
        ("19D+1L", 0.2, 1, 2),
    ]


def test_serialization_is_deterministic(tmp_path):
    base = write_file(tmp_path / "base.json", [
        record(sample_id=1, adaptive=block("unknown", 2.0)),
        record(sample_id=0, dcs=block("certified", 1.0)),
    ])
    patch = write_file(tmp_path / "patch.json",
                       [record(sample_id=1, adaptive=block("certified", 9.0))])
    first = serialize_payload(merge_paths([base, patch], cap_seconds=4.0))
    second = serialize_payload(merge_paths([base, patch], cap_seconds=4.0))
    assert first == second


def test_source_hash_provenance_and_superseded_chain(tmp_path):
    paths = []
    for name, conclusion in [("a.json", "unknown"), ("b.json", "unknown"),
                             ("c.json", "certified")]:
        paths.append(write_file(tmp_path / name,
                                [record(sample_id=0, adaptive=block(conclusion))]))
    payload = merge_paths(paths)
    expected_hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    assert [entry["sha256"] for entry in payload["inputs"]] == expected_hashes

    provenance = payload["records"][0]["provenance"]["adaptive"]
    assert provenance["source_path"] == str(paths[2])
    assert provenance["source_sha256"] == expected_hashes[2]
    assert [s["source_path"] for s in provenance["superseded"]] == [str(paths[0]),
                                                                    str(paths[1])]
    assert [s["source_sha256"] for s in provenance["superseded"]] == expected_hashes[:2]


def test_cli_end_to_end_writes_identical_artifacts(tmp_path):
    base = write_file(tmp_path / "base.json", [
        record(sample_id=0, adaptive=block("certified", 1.0),
               dcs=block("unknown", 8.0)),
        record(sample_id=1, adaptive=block("unknown", 2.0, timed_out=True)),
    ])
    patch = write_file(tmp_path / "patch.json",
                       [record(sample_id=1, adaptive=block("not_robust", 6.0))])
    out1 = tmp_path / "canonical1.json"
    out2 = tmp_path / "canonical2.json"
    argv_tail = ["--cap-seconds", "5.0"]
    main([str(base), str(patch), "--output", str(out1), *argv_tail])
    main([str(base), str(patch), "--output", str(out2), *argv_tail])
    assert out1.read_bytes() == out2.read_bytes()

    payload = json.loads(out1.read_text())
    assert payload["schema"] == "rebuttal_canonical_merge_v1"
    assert payload["n_queries"] == 2
    assert payload["merge_policy"]["canonical_key"] == [
        "setting", "eps", "sample_id", "pixel_seed"]
    adaptive = payload["summary"]["per_method"]["adaptive"]
    assert adaptive["counts"] == {
        "missing": 0, "certified": 1, "not_robust": 1, "unknown": 0,
    }
    assert adaptive["n_timed_out"] == 0
    assert adaptive["wall_time_clipped"]["n_clipped"] == 1
    assert payload["records"][1]["adaptive"]["conclusion"] == "not_robust"
    assert payload["records"][1]["provenance"]["adaptive"]["source_path"] == str(patch)


def test_cli_fails_loudly_on_conflict(tmp_path):
    base = write_file(tmp_path / "base.json",
                      [record(sample_id=0, label=3, adaptive=block())])
    patch = write_file(tmp_path / "patch.json",
                       [record(sample_id=0, label=4, adaptive=block())])
    out = tmp_path / "canonical.json"
    with pytest.raises(SystemExit, match="identity/config"):
        main([str(base), str(patch), "--output", str(out)])
    assert not out.exists()
