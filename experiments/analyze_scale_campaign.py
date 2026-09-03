#!/usr/bin/env python3
"""Validate and summarize EXP-SCALE-001 without changing raw results."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np


STRATA = {
    "19d1l-eps020": {"setting": "19D+1L", "epsilon": 0.20},
    "17d3l-eps005": {"setting": "17D+3L", "epsilon": 0.05},
    "17d3l-eps010": {"setting": "17D+3L", "epsilon": 0.10},
}
HARD_STRATA = ("19d1l-eps020", "17d3l-eps010")
BASELINES = ("full_depth", "dcs")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_payload(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload.get("records"), list):
        raise ValueError(f"{path}: missing records list")
    return payload


def outcome(result: dict | None, method: str) -> str:
    if result is None:
        return "error"
    conclusion = result.get("conclusion")
    if conclusion == "certified":
        return "C"
    if conclusion == "not_robust":
        return "NR"
    if conclusion != "unknown":
        return "error"
    if method == "adaptive":
        return "timeout" if result.get("timed_out") else "U"
    total = result.get("total_cells")
    evaluated = result.get("evaluated_cells")
    if isinstance(total, int) and isinstance(evaluated, int) and evaluated < total:
        return "timeout"
    return "U"


def summarize(records: list[dict], method: str) -> dict:
    values = [outcome(record.get(method), method) for record in records]
    counts = Counter(values)
    runtimes = [float(record[method]["time_sec"]) for record in records
                if record.get(method) is not None]
    cells = [int(record["total_cells"]) for record in records]
    return {
        "queries": len(records),
        "images": len({int(record["sample_id"]) for record in records}),
        "counts": {name: counts.get(name, 0)
                   for name in ("C", "NR", "U", "timeout", "error")},
        "resolved_fraction": (
            (counts.get("C", 0) + counts.get("NR", 0)) / len(records)
            if records else None
        ),
        "runtime_s": {
            "median": float(np.median(runtimes)) if runtimes else None,
            "p90": float(np.quantile(runtimes, 0.90)) if runtimes else None,
            "max": max(runtimes) if runtimes else None,
            "total": sum(runtimes),
        },
        "latency_cells": {
            "median": float(np.median(cells)) if cells else None,
            "p90": float(np.quantile(cells, 0.90)) if cells else None,
            "max": max(cells) if cells else None,
        },
    }


def validate_adaptive(root: Path, frame: dict) -> tuple[dict, dict, list[str]]:
    summaries = {}
    indexes = {}
    errors: list[str] = []
    expected_images = frame["selection"]["image_indices"]
    expected_seeds = frame["pixel_seeds"]
    expected_keys = {(int(image_idx), int(seed))
                     for image_idx in expected_images for seed in expected_seeds}
    for stratum, spec in STRATA.items():
        path = root / "adaptive" / f"{stratum}.json"
        if not path.is_file():
            errors.append(f"missing adaptive artifact: {path}")
            continue
        payload = load_payload(path)
        if payload.get("meta", {}).get("image_idxs") != expected_images:
            errors.append(f"{stratum}: image frame mismatch")
        if payload.get("meta", {}).get("pixel_seeds") != expected_seeds:
            errors.append(f"{stratum}: pixel seed mismatch")
        records = payload["records"]
        keys = [(int(row["sample_id"]), int(row["pixel_seed"])) for row in records]
        if len(keys) != len(set(keys)):
            errors.append(f"{stratum}: duplicate adaptive query keys")
        if set(keys) != expected_keys:
            errors.append(
                f"{stratum}: adaptive key coverage {len(set(keys))}/{len(expected_keys)}"
            )
        for row in records:
            if row.get("setting") != spec["setting"]:
                errors.append(f"{stratum}: setting mismatch")
                break
            if not np.isclose(float(row.get("eps")), spec["epsilon"], atol=1e-12):
                errors.append(f"{stratum}: epsilon mismatch")
                break
        summaries[stratum] = summarize(records, "adaptive")
        indexes[stratum] = {(int(row["sample_id"]), int(row["pixel_seed"])): row
                            for row in records}
    return summaries, indexes, errors


def load_baseline_stage(root: Path, stage: str) -> dict[str, list[dict]]:
    result: dict[str, list[dict]] = {}
    for stratum in STRATA:
        paths = sorted((root / stage / stratum).glob("*.json"))
        records: list[dict] = []
        for path in paths:
            records.extend(load_payload(path)["records"])
        result[stratum] = records
    return result


def stability_interval(values: list[float], *, seed: int,
                       replicates: int) -> list[float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        means[index] = np.mean(rng.choice(array, size=len(array), replace=True))
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def analyze_stage(stage_records: dict[str, list[dict]], adaptive_index: dict,
                  *, stage: str, expected: int, bootstrap_seed: int,
                  replicates: int) -> tuple[dict, list[dict], list[str]]:
    analysis = {}
    disagreements: list[dict] = []
    errors: list[str] = []
    for stratum, records in stage_records.items():
        if not records:
            analysis[stratum] = {"status": "pending", "queries": 0}
            continue
        keys = [(int(row["sample_id"]), int(row["pixel_seed"])) for row in records]
        if len(keys) != len(set(keys)):
            errors.append(f"{stage}/{stratum}: duplicate query keys")
        if len(records) != expected:
            errors.append(f"{stage}/{stratum}: query coverage {len(records)}/{expected}")
        if any(seed != 0 for _, seed in keys):
            errors.append(f"{stage}/{stratum}: baseline seed must be 0")
        method_rows = {}
        for method in BASELINES:
            diffs = []
            transitions = Counter()
            for row in records:
                key = (int(row["sample_id"]), int(row["pixel_seed"]))
                adaptive = adaptive_index.get(stratum, {}).get(key)
                if adaptive is None:
                    errors.append(f"{stage}/{stratum}: missing adaptive pair {key}")
                    continue
                adaptive_outcome = outcome(adaptive.get("adaptive"), "adaptive")
                baseline_outcome = outcome(row.get(method), method)
                transitions[f"{adaptive_outcome}->{baseline_outcome}"] += 1
                adaptive_resolved = adaptive_outcome in {"C", "NR"}
                baseline_resolved = baseline_outcome in {"C", "NR"}
                diffs.append(float(adaptive_resolved) - float(baseline_resolved))
                if (adaptive_resolved and baseline_resolved
                        and adaptive_outcome != baseline_outcome):
                    disagreements.append({
                        "stage": stage, "stratum": stratum, "method": method,
                        "sample_id": key[0], "pixel_seed": key[1],
                        "adaptive": adaptive_outcome, "baseline": baseline_outcome,
                    })
            interval = stability_interval(
                diffs, seed=bootstrap_seed + len(method_rows), replicates=replicates
            )
            method_rows[method] = {
                "summary": summarize(records, method),
                "paired_resolved_fraction_difference": (
                    float(np.mean(diffs)) if diffs else None
                ),
                "image_resampling_stability_interval_95": interval,
                "transitions": dict(sorted(transitions.items())),
            }
        analysis[stratum] = {
            "status": "complete" if len(records) == expected else "partial",
            "queries": len(records),
            "methods": method_rows,
        }
    return analysis, disagreements, errors


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--bootstrap-seed", type=int, default=20260902)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    args = parser.parse_args()
    root = args.campaign_root.resolve()
    frame_path = root / "query-frame.json"
    frame = json.loads(frame_path.read_text(encoding="utf-8"))

    adaptive, adaptive_index, errors = validate_adaptive(root, frame)
    stages = {}
    disagreements: list[dict] = []
    for offset, (stage, expected) in enumerate((("screen", 200), ("confirmation", 50))):
        stage_analysis, stage_disagreements, stage_errors = analyze_stage(
            load_baseline_stage(root, stage), adaptive_index,
            stage=stage, expected=expected,
            bootstrap_seed=args.bootstrap_seed + 100 * offset,
            replicates=args.bootstrap_replicates,
        )
        stages[stage] = stage_analysis
        disagreements.extend(stage_disagreements)
        errors.extend(stage_errors)

    h2_checks = []
    for stage in ("screen", "confirmation"):
        for stratum in HARD_STRATA:
            row = stages[stage][stratum]
            for method in BASELINES:
                interval = row.get("methods", {}).get(method, {}).get(
                    "image_resampling_stability_interval_95"
                )
                h2_checks.append({
                    "stage": stage, "stratum": stratum, "method": method,
                    "passed": interval is not None and interval[0] > 0.0,
                })
    complete = all(summary.get("queries") == 1000 for summary in adaptive.values())
    complete = complete and all(
        stages[stage][stratum].get("status") == "complete"
        for stage in stages for stratum in STRATA
    )
    payload = {
        "schema_version": "snnv.exp-scale-analysis.v1",
        "experiment_id": "EXP-SCALE-001",
        "generated_at": datetime.now(UTC).isoformat(),
        "source_files": {
            str(path.relative_to(root)): sha256(path)
            for path in sorted(root.rglob("*.json"))
            if "analysis" not in path.parts and not path.name.endswith(".tmp")
        },
        "adaptive": adaptive,
        "baseline_stages": stages,
        "verdict_disagreements": disagreements,
        "h1_outcome_agreement": (
            "PASS" if complete and not disagreements else
            "FAIL" if disagreements else "PENDING"
        ),
        "h2_bounded_scalability": (
            "SUPPORTED" if complete and all(item["passed"] for item in h2_checks) else
            "NOT_SUPPORTED" if complete else "PENDING"
        ),
        "h2_checks": h2_checks,
        "validation": {"complete": complete, "errors": errors},
        "interpretation_boundary": (
            "Intervals are descriptive image-cluster resampling stability intervals "
            "for the frozen first-clean-correct frame, not population confidence intervals."
        ),
    }
    analysis_path = root / "analysis" / "scale-analysis.json"
    write_atomic(analysis_path, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    lines = [
        "# EXP-SCALE-001 Analysis", "",
        f"- H1 outcome agreement: `{payload['h1_outcome_agreement']}`",
        f"- H2 bounded scalability: `{payload['h2_bounded_scalability']}`",
        f"- Validation complete: `{complete}`", "",
        "## Adaptive", "",
        "| Stratum | Queries | C | NR | U | Timeout | Error | Median s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for stratum in STRATA:
        row = adaptive.get(stratum, {})
        counts = row.get("counts", {})
        runtime = row.get("runtime_s", {})
        lines.append(
            f"| {stratum} | {row.get('queries', 0)} | {counts.get('C', 0)} | "
            f"{counts.get('NR', 0)} | {counts.get('U', 0)} | "
            f"{counts.get('timeout', 0)} | {counts.get('error', 0)} | "
            f"{runtime.get('median', 0):.3f} |"
        )
    lines.extend(["", "## Boundary", "", payload["interpretation_boundary"], ""])
    write_atomic(root / "analysis" / "scale-analysis.md", "\n".join(lines))
    print(analysis_path)
    print(json.dumps(payload["validation"], sort_keys=True))


if __name__ == "__main__":
    main()
