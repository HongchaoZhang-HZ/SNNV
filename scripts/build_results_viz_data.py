"""Project SNNV benchmark JSON into a compact payload for the results-browser panel.

Copies only fields present in the source files. Never invents values.
Run from the repo root:  python scripts/build_results_viz_data.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

TABLE1_DEFAULT = "experiments/outputs/table1_uniform_k5_eps005_full_depth.json"
OUT_DEFAULT = "site/_static/results_viz/data/results.json"

ROW_KEYS = ["sample_id", "image_idx", "label", "pred", "pixels",
            "choice_counts", "n_cases", "gap", "certified", "runtime_s", "skipped"]
SUMMARY_KEYS = ["n", "certified_count", "not_robust_count", "certified_pct",
                "median_gap", "median_time_s", "median_cases", "max_cases", "conclusion"]
BASELINE_KEYS = ["method", "samples", "resolved", "resolved_pct", "certified",
                 "certified_pct", "counterexample", "timeout", "unknown", "error",
                 "median_runtime_s", "max_runtime_s"]


def _pick(d: dict, keys: list[str]) -> dict:
    return {k: d[k] for k in keys if k in d}


def _dataset_label(path: str) -> str:
    low = path.lower()
    if "fashion" in low: return "Fashion-MNIST"
    if "cifar" in low:   return "CIFAR-10"
    if "gtsrb" in low:   return "GTSRB"
    if "mnist" in low:   return "MNIST"
    return Path(path).parts[-3] if len(Path(path).parts) >= 3 else ""


def build_payload(table1_path: str, smt_summary_paths: list[str]) -> dict:
    with open(table1_path) as f:
        src = json.load(f)
    datasets = []
    for ds in src.get("datasets", []):
        entry = _pick(ds, ["dataset", "arch"])
        entry["summary"] = _pick(ds.get("summary", {}), SUMMARY_KEYS)
        entry["rows"] = [_pick(r, ROW_KEYS) for r in ds.get("rows", [])]
        datasets.append(entry)

    baselines = []
    for p in smt_summary_paths:
        if not os.path.exists(p):
            continue
        with open(p) as f:
            s = json.load(f)
        dataset_key = _dataset_label(p)
        for row in s.get("summary", []):
            entry = _pick(row, BASELINE_KEYS)
            entry["dataset_key"] = dataset_key
            if "timeout_s" in s:
                entry["timeout_s"] = s["timeout_s"]
            baselines.append(entry)

    return {
        "meta": {
            "epsilon": src.get("epsilon"),
            "k": src.get("k"),
            "seed": src.get("seed"),
            "source": table1_path,
        },
        "datasets": datasets,
        "baselines": baselines,
    }


def discover_smt_summaries(root: str = "experiments/outputs/baselines") -> list[str]:
    all_paths = sorted(str(p) for p in Path(root).rglob("smt_baseline_summary.json"))
    # Prefer the canonical table-1 baseline run (matches table1_uniform_k5_eps005_full_depth.json);
    # fall back to all if no table1 run is present.
    table1 = [p for p in all_paths if "table1" in p]
    return table1 if table1 else all_paths


def main() -> None:
    payload = build_payload(TABLE1_DEFAULT, discover_smt_summaries())
    out = Path(OUT_DEFAULT)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    n = sum(len(d["rows"]) for d in payload["datasets"])
    print(f"wrote {out} — {len(payload['datasets'])} datasets, {n} rows, "
          f"{len(payload['baselines'])} baseline entries")


if __name__ == "__main__":
    main()
