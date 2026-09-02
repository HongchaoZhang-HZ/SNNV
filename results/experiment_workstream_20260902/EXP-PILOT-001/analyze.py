#!/usr/bin/env python3
"""Build the immutable paired analysis for EXP-PILOT-001."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


STATUS_MAP = {
    "certified": "C",
    "counterexample": "NR",
    "unknown": "U",
    "timeout": "timeout",
    "error": "error",
}
RESOLVED = {"C", "NR"}


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def normalize_solver_rows(payload: dict, expected_count: int) -> dict[int, dict]:
    rows = payload.get("rows")
    if not isinstance(rows, list) or len(rows) != expected_count:
        raise ValueError(
            f"expected {expected_count} solver rows, got "
            f"{None if not isinstance(rows, list) else len(rows)}"
        )
    normalized = {}
    for row in rows:
        sample_id = int(row["sample_id"])
        if sample_id in normalized:
            raise ValueError(f"duplicate sample_id {sample_id}")
        raw_status = row["status"]
        if raw_status not in STATUS_MAP:
            raise ValueError(f"unknown solver status {raw_status!r}")
        normalized[sample_id] = {
            "outcome": STATUS_MAP[raw_status],
            "raw_status": raw_status,
            "solver_status": row.get("solver_status"),
            "runtime_s": float(row["runtime_s"]),
            "build_time_s": float(row.get("build_time_s", 0.0)),
            "solve_time_s": float(row.get("solve_time_s", 0.0)),
            "image_idx": int(row["image_idx"]),
            "label": int(row["label"]),
        }
    if sorted(normalized) != list(range(expected_count)):
        raise ValueError("solver rows do not cover the frozen sample_id range")
    return normalized


def summarize(rows: list[dict]) -> dict:
    counts = {name: sum(row["outcome"] == name for row in rows)
              for name in ("C", "NR", "U", "timeout", "error")}
    runtimes = [float(row["runtime_s"]) for row in rows]
    return {
        "counts": counts,
        "coverage": len(rows),
        "runtime_s": {
            "total": float(sum(runtimes)),
            "median": float(statistics.median(runtimes)),
            "max": float(max(runtimes)),
        },
    }


def analyze(root: Path) -> dict:
    datasets = {
        "mnist": {
            "export": root / "exports/mnist/mnist_ftf_mlp_k5_instances.json",
            "runs": {
                "banerjee_smt": root / "runs/mnist-banerjee/smt_baseline_summary.json",
                "seong_smt": root / "runs/mnist-seong/smt_baseline_summary.json",
                "seong_dcs": root / "runs/mnist-dcs/smt_baseline_summary.json",
            },
        },
        "fashion-mnist": {
            "export": root / "exports/fashion/fashion-mnist_ftf_mlp_k5_instances.json",
            "runs": {
                "banerjee_smt": root / "runs/fashion-banerjee/smt_baseline_summary.json",
                "seong_smt": root / "runs/fashion-seong/smt_baseline_summary.json",
                "seong_dcs": root / "runs/fashion-dcs/smt_baseline_summary.json",
            },
        },
    }
    output = {
        "schema_version": "snnv.exp-pilot-paired-analysis.v1",
        "experiment_id": "EXP-PILOT-001",
        "outcome_vocabulary": ["C", "NR", "U", "timeout", "error"],
        "datasets": {},
    }
    all_disagreements = []
    all_unresolved = []

    for dataset, spec in datasets.items():
        exported = read_json(spec["export"])
        instances = exported.get("instances")
        if not isinstance(instances, list) or len(instances) != 10:
            raise ValueError(f"{dataset}: expected ten frozen instances")

        methods: dict[str, dict[int, dict]] = {name: {} for name in (
            "full", "adaptive", "banerjee_smt", "seong_smt", "seong_dcs"
        )}
        for instance in instances:
            sample_id = int(instance["sample_id"])
            identity = {
                "image_idx": int(instance["image_idx"]),
                "label": int(instance["label"]),
            }
            methods["full"][sample_id] = {
                **identity,
                "outcome": "C" if instance["explicit"]["certified"] else "U",
                "runtime_s": float(instance["explicit"]["runtime_s"]),
            }
            methods["adaptive"][sample_id] = {
                **identity,
                "outcome": "C" if instance["adaptive"]["certified"] else "U",
                "runtime_s": float(instance["adaptive"]["runtime_s"]),
            }

        for method, path in spec["runs"].items():
            methods[method] = normalize_solver_rows(read_json(path), len(instances))

        rows = []
        for sample_id, instance in enumerate(instances):
            identity = {
                "sample_id": sample_id,
                "image_idx": int(instance["image_idx"]),
                "label": int(instance["label"]),
                "selected_indices": [int(value) for value in instance["selected_indices"]],
                "cell_count": math.prod(len(values) for values in instance["choices"].values()),
            }
            method_rows = {}
            for method, values in methods.items():
                row = values[sample_id]
                if row["image_idx"] != identity["image_idx"] or row["label"] != identity["label"]:
                    raise ValueError(f"{dataset} sample {sample_id}: identity mismatch in {method}")
                method_rows[method] = row

            dcs_outcome = method_rows["seong_dcs"]["outcome"]
            if dcs_outcome not in RESOLVED:
                raise ValueError(f"{dataset} sample {sample_id}: DCS did not resolve")
            comparisons = {}
            for method, row in method_rows.items():
                if method == "seong_dcs":
                    continue
                outcome = row["outcome"]
                if outcome in RESOLVED:
                    agreement = outcome == dcs_outcome
                    comparisons[method] = {
                        "paired_resolved": True,
                        "agreement": agreement,
                        "runtime_ratio_vs_dcs": (
                            float(row["runtime_s"] / method_rows["seong_dcs"]["runtime_s"])
                            if agreement and method_rows["seong_dcs"]["runtime_s"] > 0.0
                            else None
                        ),
                    }
                    if not agreement:
                        all_disagreements.append({
                            "dataset": dataset, "sample_id": sample_id,
                            "method": method, "method_outcome": outcome,
                            "dcs_outcome": dcs_outcome,
                        })
                else:
                    comparisons[method] = {"paired_resolved": False, "agreement": None,
                                           "runtime_ratio_vs_dcs": None}
                    all_unresolved.append({
                        "dataset": dataset, "sample_id": sample_id,
                        "method": method, "outcome": outcome,
                    })
            rows.append({**identity, "methods": method_rows, "comparisons": comparisons})

        output["datasets"][dataset] = {
            "checkpoint_sha256": exported["provenance"]["checkpoint"]["sha256"],
            "pixel_source_sha256": exported["provenance"]["pixel_source"]["sha256"],
            "rows": rows,
            "method_summaries": {
                method: summarize([values[index] for index in sorted(values)])
                for method, values in methods.items()
            },
        }

    output["paired_disagreements"] = all_disagreements
    output["unresolved_method_rows"] = all_unresolved
    output["hypothesis_verdict"] = (
        "FALSIFIED" if all_disagreements else "NOT_FALSIFIED_BOUNDED"
    )
    output["claim_boundary"] = (
        "The verdict covers only the frozen 10+10, k=5, epsilon=0.05 packet. "
        "Unresolved SMT rows do not support runtime ratios or outcome agreement."
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = analyze(args.root)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
