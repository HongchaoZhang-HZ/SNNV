#!/usr/bin/env python3
"""Validate the immutable EXP-PILOT-001 evidence bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


TERMINAL = {"completed", "failed", "timeout", "error"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()

    checks: list[dict] = []
    failures: list[str] = []

    def check(name: str, condition: bool, detail: object) -> None:
        checks.append({"name": name, "passed": bool(condition), "detail": detail})
        if not condition:
            failures.append(name)

    ledger_path = root / "attempts.jsonl"
    ledger = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines()]
    run_ids = [row["run_id"] for row in ledger]
    check("ledger_has_eight_attempts", len(ledger) == 8, len(ledger))
    check("ledger_run_ids_unique", len(set(run_ids)) == len(run_ids), run_ids)
    check("ledger_all_terminal", all(row["status"] in TERMINAL for row in ledger),
          {row["run_id"]: row["status"] for row in ledger})

    for row in ledger:
        run_id = row["run_id"]
        record_path = root / "attempts" / f"{run_id}.json"
        record = read_json(record_path)
        check(f"record_matches_ledger:{run_id}", record == row, str(record_path.relative_to(root)))
        config_path = Path(row["config_path"])
        check(f"config_hash:{run_id}", sha256(config_path) == row["config_sha256"],
              row["config_sha256"])
        if row["artifact_exists"]:
            artifact_path = Path(row["artifact_path"])
            check(f"artifact_hash:{run_id}", sha256(artifact_path) == row["artifact_sha256"],
                  row["artifact_sha256"])

    for dataset, export_rel in {
        "mnist": "exports/mnist/mnist_ftf_mlp_k5_instances.json",
        "fashion-mnist": "exports/fashion/fashion-mnist_ftf_mlp_k5_instances.json",
    }.items():
        export = read_json(root / export_rel)
        instances = export.get("instances", [])
        check(f"export_count:{dataset}", len(instances) == 10, len(instances))
        check(f"export_sample_ids:{dataset}",
              [row.get("sample_id") for row in instances] == list(range(10)),
              [row.get("sample_id") for row in instances])
        check(f"export_full_certified:{dataset}",
              all(row.get("explicit", {}).get("certified") is True for row in instances), 10)
        check(f"export_adaptive_certified:{dataset}",
              all(row.get("adaptive", {}).get("certified") is True for row in instances), 10)

    run_dirs = (
        "mnist-banerjee", "mnist-seong", "mnist-dcs",
        "fashion-banerjee", "fashion-seong", "fashion-dcs",
    )
    for run_dir in run_dirs:
        summary = read_json(root / "runs" / run_dir / "smt_baseline_summary.json")
        rows = summary.get("rows", [])
        check(f"solver_count:{run_dir}", len(rows) == 10, len(rows))
        check(f"solver_sample_ids:{run_dir}",
              sorted(row.get("sample_id") for row in rows) == list(range(10)),
              sorted(row.get("sample_id") for row in rows))

    analysis_path = root / "paired-analysis.json"
    analysis = read_json(analysis_path)
    check("paired_analysis_experiment_id", analysis.get("experiment_id") == "EXP-PILOT-001",
          analysis.get("experiment_id"))
    check("paired_analysis_no_disagreements", analysis.get("paired_disagreements") == [],
          analysis.get("paired_disagreements"))
    check("paired_analysis_bounded_verdict",
          analysis.get("hypothesis_verdict") == "NOT_FALSIFIED_BOUNDED",
          analysis.get("hypothesis_verdict"))

    payload = {
        "schema_version": "snnv.exp-pilot-validation.v1",
        "experiment_id": "EXP-PILOT-001",
        "status": "PASS" if not failures else "FAIL",
        "checks": checks,
        "failures": failures,
        "ledger_sha256": sha256(ledger_path),
        "paired_analysis_sha256": sha256(analysis_path),
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{payload['status']}: {len(checks)} checks; {len(failures)} failures")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
