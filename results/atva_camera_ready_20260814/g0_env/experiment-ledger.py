#!/usr/bin/env python3
"""Validate an append-only computational experiment ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


FINAL_STATUSES = {"success", "failed", "crash", "timeout"}
FAILURE_STATUSES = {"failed", "crash", "timeout"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_config_hash(config: dict[str, Any]) -> str:
    payload = json.dumps(
        config, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def resolve_artifact(root: Path, raw_path: Any) -> tuple[Path | None, str | None]:
    if not isinstance(raw_path, str) or not raw_path:
        return None, "artifact path must be a non-empty string"
    candidate = (root / raw_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None, f"artifact escapes root: {raw_path}"
    return candidate, None


def validate_record_shape(record: Any, index: int) -> list[str]:
    if not isinstance(record, dict):
        return [f"experiments[{index}] must be an object"]
    required = (
        "id",
        "hypothesis",
        "baseline",
        "config",
        "config_hash",
        "status",
        "command",
        "code_commit",
        "environment",
        "budget_seconds",
        "elapsed_seconds",
        "artifacts",
    )
    return [
        f"experiments[{index}] missing {key}" for key in required if key not in record
    ]


def validate_ledger(data: Any, root: Path) -> list[str]:
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["ledger must be a JSON object"]
    if data.get("schema_version") != 1:
        errors.append("schema_version must equal 1")
    records = data.get("experiments")
    if not isinstance(records, list) or not records:
        return errors + ["experiments must be a non-empty array"]

    seen_ids: set[str] = set()
    seen_configs: dict[str, str] = {}
    completed_baselines: set[str] = set()

    for index, record in enumerate(records):
        shape_errors = validate_record_shape(record, index)
        errors.extend(shape_errors)
        if shape_errors:
            continue

        record_id = record.get("id")
        prefix = f"experiment {record_id!r}"
        if not isinstance(record_id, str) or not record_id:
            errors.append(f"experiments[{index}].id must be a non-empty string")
            record_id = f"<index:{index}>"
            prefix = f"experiment {record_id}"
        elif record_id in seen_ids:
            errors.append(f"duplicate experiment id: {record_id}")
        seen_ids.add(record_id)

        if not isinstance(record.get("hypothesis"), str) or not record["hypothesis"]:
            errors.append(f"{prefix}: hypothesis must be non-empty")
        if not isinstance(record.get("baseline"), bool):
            errors.append(f"{prefix}: baseline must be boolean")
        if not isinstance(record.get("config"), dict):
            errors.append(f"{prefix}: config must be an object")
        else:
            actual_config_hash = canonical_config_hash(record["config"])
            if record.get("config_hash") != actual_config_hash:
                errors.append(f"{prefix}: config_hash does not match canonical config")
            previous_id = seen_configs.get(actual_config_hash)
            if previous_id is not None:
                errors.append(
                    f"{prefix}: duplicate configuration already used by {previous_id}"
                )
            else:
                seen_configs[actual_config_hash] = record_id

        status = record.get("status")
        if status not in FINAL_STATUSES:
            errors.append(f"{prefix}: invalid final status {status!r}")
        if status in FAILURE_STATUSES and not record.get("failure_reason"):
            errors.append(f"{prefix}: {status} must retain a failure_reason")

        baseline = record.get("baseline")
        if baseline is True:
            if record.get("baseline_id") not in (None, ""):
                errors.append(f"{prefix}: a baseline cannot reference baseline_id")
            if status == "success":
                completed_baselines.add(record_id)
        elif baseline is False:
            baseline_id = record.get("baseline_id")
            if baseline_id not in completed_baselines:
                errors.append(
                    f"{prefix}: baseline_id must reference an earlier successful baseline"
                )

        budget = record.get("budget_seconds")
        elapsed = record.get("elapsed_seconds")
        if not isinstance(budget, (int, float)) or isinstance(budget, bool) or budget <= 0:
            errors.append(f"{prefix}: budget_seconds must be positive")
        if not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool) or elapsed < 0:
            errors.append(f"{prefix}: elapsed_seconds must be non-negative")
        if (
            isinstance(budget, (int, float))
            and not isinstance(budget, bool)
            and isinstance(elapsed, (int, float))
            and not isinstance(elapsed, bool)
            and elapsed > budget
        ):
            errors.append(f"{prefix}: elapsed_seconds exceeds approved budget")

        for field in ("command", "code_commit"):
            if not isinstance(record.get(field), str) or not record[field]:
                errors.append(f"{prefix}: {field} must be non-empty")
        if not isinstance(record.get("environment"), dict) or not record["environment"]:
            errors.append(f"{prefix}: environment must be a non-empty object")

        artifacts = record.get("artifacts")
        artifact_paths: set[str] = set()
        if not isinstance(artifacts, list) or not artifacts:
            errors.append(f"{prefix}: at least one retained artifact is required")
            artifacts = []
        for artifact_index, artifact in enumerate(artifacts):
            if not isinstance(artifact, dict):
                errors.append(
                    f"{prefix}: artifacts[{artifact_index}] must be an object"
                )
                continue
            raw_path = artifact.get("path")
            candidate, path_error = resolve_artifact(root, raw_path)
            if path_error:
                errors.append(f"{prefix}: {path_error}")
                continue
            assert candidate is not None
            artifact_paths.add(raw_path)
            if not candidate.is_file():
                errors.append(f"{prefix}: missing artifact {raw_path}")
                continue
            expected_hash = artifact.get("sha256")
            if expected_hash != sha256_file(candidate):
                errors.append(f"{prefix}: artifact hash mismatch for {raw_path}")

        metric = record.get("metric")
        if status == "success":
            if not isinstance(metric, dict):
                errors.append(f"{prefix}: success requires an authoritative metric")
            else:
                for field in ("name", "value", "source_path"):
                    if field not in metric:
                        errors.append(f"{prefix}: metric missing {field}")
                if metric.get("source_path") not in artifact_paths:
                    errors.append(
                        f"{prefix}: metric source_path must name a hashed artifact"
                    )

    if not completed_baselines:
        errors.append("ledger has no successful baseline")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="action", required=True)
    validate = subparsers.add_parser("validate")
    validate.add_argument("--ledger", required=True, type=Path)
    validate.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()

    ledger_path = args.ledger.resolve()
    root = args.root.resolve()
    try:
        raw = ledger_path.read_bytes()
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError) as error:
        print(json.dumps({"verdict": "FAIL", "errors": [str(error)]}, indent=2))
        return 1

    errors = validate_ledger(data, root)
    report = {
        "verdict": "PASS" if not errors else "FAIL",
        "ledger_sha256": hashlib.sha256(raw).hexdigest(),
        "experiment_count": len(data.get("experiments", []))
        if isinstance(data, dict)
        else 0,
        "errors": errors,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
