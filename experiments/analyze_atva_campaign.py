#!/usr/bin/env python3
"""Build evidence-bound tables and figures for the ATVA camera-ready campaign.

The script reads only retained campaign artifacts. It does not infer missing
outcomes, impute runtimes, or modify paper sources.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


DATASETS = (
    ("mnist", "MNIST"),
    ("fashion-mnist", "Fashion-MNIST"),
    ("cifar10", "CIFAR-10"),
)
STRATEGIES = ("selected", "influence", "choice-influence")
E4_REGIMES = (
    ("19D+1L, eps=0.20", "canonical_19d1l_eps020.json"),
    ("17D+3L, eps=0.05", "canonical_17d3l_eps005.json"),
    ("17D+3L, eps=0.10", "canonical_17d3l_eps010.json"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--campaign-root",
        type=Path,
        default=Path("results/atva_camera_ready_20260814"),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        raise ValueError("Wilson interval requires n > 0")
    p = successes / n
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denominator
    return center - half, center + half


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_e1(campaign: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    rows: list[dict[str, Any]] = []
    sources: dict[str, str] = {}
    for directory, display in DATASETS:
        path = campaign / "e1_scale" / directory / "results.json"
        data = load_json(path)
        queries = [
            row
            for row in data["rows"]
            if row["mode"] == "full" and row["k"] == 5 and row["epsilon"] == 0.05
        ]
        if len(queries) != 1000:
            raise ValueError(f"{display}: expected 1000 exact rows, found {len(queries)}")
        certified = sum(bool(row["certified"]) for row in queries)
        nonrobust = sum(not row["certified"] and float(row["gap"]) <= 0.0 for row in queries)
        unknown = len(queries) - certified - nonrobust
        low, high = wilson_interval(certified, len(queries))
        rows.append(
            {
                "dataset": display,
                "n": len(queries),
                "certified": certified,
                "exact_nonrobust": nonrobust,
                "unknown": unknown,
                "certified_pct": 100.0 * certified / len(queries),
                "wilson95_low_pct": 100.0 * low,
                "wilson95_high_pct": 100.0 * high,
                "median_gap": statistics.median(float(row["gap"]) for row in queries),
                "median_runtime_s": statistics.median(
                    float(row["runtime_s"]) for row in queries
                ),
                "first_selected_index": data["selected_samples"][0]["idx"],
                "last_selected_index": data["selected_samples"][-1]["idx"],
            }
        )
        sources[str(path)] = sha256(path)
    return rows, sources


def analyze_e2(campaign: Path) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    path = campaign / "e2_split" / "paired-analysis.json"
    data = load_json(path)
    rows: list[dict[str, Any]] = []
    for rank_record in data["ranks"]:
        arms = {arm["strategy"]: arm for arm in rank_record["arms"]}
        if set(arms) != set(STRATEGIES):
            raise ValueError(f"rank {rank_record['rank']}: incomplete strategy pairing")
        for strategy in STRATEGIES:
            arm = arms[strategy]
            rows.append(
                {
                    "rank": arm["rank"],
                    "sample": arm["sample"],
                    "strategy": strategy,
                    "outcome": arm["outcome"],
                    "max_depth_reached": arm["max_depth_reached"],
                    "certified_depth": arm["certified_depth"],
                    "solved_subproblems": arm["total_solved_subproblems"],
                    "wall_seconds": arm["wall_seconds"],
                    "last_min_gap": arm["last_min_gap"],
                    "attempt_id": arm["attempt_id"],
                    "result_sha256": arm["result_sha256"],
                }
            )
    if len(rows) != 30:
        raise ValueError(f"E2: expected 30 paired arms, found {len(rows)}")
    by_strategy = {
        strategy: [row for row in rows if row["strategy"] == strategy]
        for strategy in STRATEGIES
    }
    summary = {
        "n_ranks": 10,
        "all_unknown_at_depth_cap_6": all(
            row["outcome"] == "unknown_depth_cap" and row["max_depth_reached"] == 6
            for row in rows
        ),
        "paired_outcome_difference_ranks": data["paired_outcome_difference_ranks"],
        "paired_structural_depth_trajectory_difference_ranks": data[
            "paired_structural_depth_trajectory_difference_ranks"
        ],
        "per_strategy": {
            strategy: {
                "median_wall_seconds": statistics.median(
                    float(row["wall_seconds"]) for row in strategy_rows
                ),
                "median_solved_subproblems": statistics.median(
                    int(row["solved_subproblems"]) for row in strategy_rows
                ),
                "certified": sum(row["outcome"] == "certified" for row in strategy_rows),
            }
            for strategy, strategy_rows in by_strategy.items()
        },
    }
    return rows, summary, {str(path): sha256(path)}


def _single_record(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    data = load_json(path)
    records = data.get("records")
    if not isinstance(records, list) or len(records) != 1:
        raise ValueError(f"expected exactly one record: {path}")
    return data["meta"], records[0]


def analyze_e3(campaign: Path) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    root = campaign / "e3_frontier"
    aggregate_path = root / "aggregate_summary.json"
    aggregate = load_json(aggregate_path)
    correction_path = root / "retained-reference-path-correction.json"
    correction = load_json(correction_path)
    if correction["original_aggregate"]["sha256"] != sha256(aggregate_path):
        raise ValueError("E3 path correction does not bind the retained aggregate")
    if not correction["verification_summary"]["all_exist_and_match"]:
        raise ValueError("E3 retained-reference correction did not validate all controls")
    repo_root = campaign.parents[1]
    for reference in correction["references"]:
        retained_path = repo_root / reference["corrected_campaign_relative_path"]
        if sha256(retained_path) != reference["expected_sha256"]:
            raise ValueError(f"E3 corrected retained reference mismatch: {retained_path}")
    aggregate_rows = aggregate["rows"]
    if len(aggregate_rows) != 10:
        raise ValueError(f"E3: expected 10 retained treatment rows, found {len(aggregate_rows)}")

    baseline_path = root / "baseline_img0_attempt02" / "result.json"
    failed_baseline_path = root / "baseline_img0_attempt01" / "result.json"
    baseline_meta, baseline_record = _single_record(baseline_path)
    failed_meta, failed_record = _single_record(failed_baseline_path)
    if failed_meta.get("lp_backend") != "scipy" or baseline_meta.get("lp_backend") != "highspy":
        raise ValueError("E3 baseline attempts do not preserve the expected backend correction")

    rows: list[dict[str, Any]] = []
    sources: dict[str, str] = {
        str(aggregate_path): sha256(aggregate_path),
        str(correction_path): sha256(correction_path),
        str(baseline_path): sha256(baseline_path),
        str(failed_baseline_path): sha256(failed_baseline_path),
    }
    for aggregate_row in aggregate_rows:
        image_idx = aggregate_row["image_idx"]
        control = aggregate_row["retained_17d3l_reference"]
        result_emitted = bool(aggregate_row["result_emitted"])
        result_path = root / f"treatment_img{image_idx}_attempt02" / "result.json"
        treatment_record: dict[str, Any] | None = None
        treatment_meta: dict[str, Any] | None = None
        if result_emitted:
            treatment_meta, treatment_record = _single_record(result_path)
        elif result_path.exists():
            raise ValueError(f"E3: timeout row unexpectedly emitted a result: {result_path}")

        for source in aggregate_row["sources"].values():
            source_path = campaign / source["path"]
            observed_hash = sha256(source_path)
            if observed_hash != source["sha256"]:
                raise ValueError(f"E3 source hash mismatch: {source_path}")
            sources[str(source_path)] = observed_hash

        rows.append(
            {
                "sample_id": image_idx,
                "pixel_seed": 0,
                "control_setting": "17D+3L",
                "control_outcome": control["conclusion"],
                "control_depth": control["certified_depth"],
                "control_time_s": None,
                "treatment_setting": "15D+5L",
                "treatment_outcome": aggregate_row["conclusion"],
                "treatment_depth": aggregate_row["depth_reached"],
                "treatment_time_s": aggregate_row["adaptive_wall_time_seconds"],
                "treatment_wrapper_time_s": aggregate_row["wrapper_elapsed_seconds"],
                "treatment_timed_out": aggregate_row["status_class"] == "timeout"
                or aggregate_row["internal_timed_out"] is True,
                "treatment_result_emitted": result_emitted,
                "treatment_total_cells": (
                    treatment_record["total_cells"] if treatment_record is not None else None
                ),
                "treatment_lp_backend": (
                    treatment_meta["lp_backend"]
                    if treatment_meta is not None
                    else aggregate["setting"]["lp_backend"]
                ),
            }
        )
    rows.sort(key=lambda row: int(row["sample_id"]))

    baseline_matches = {
        "sample_id": baseline_record["sample_id"] == failed_record["sample_id"],
        "pixel_indices": baseline_record["pixel_indices"] == failed_record["pixel_indices"],
        "outcome": baseline_record["adaptive"]["conclusion"]
        == failed_record["adaptive"]["conclusion"],
        "depth": baseline_record["adaptive"]["depth_reached"]
        == failed_record["adaptive"]["depth_reached"],
        "delta": baseline_record["adaptive"]["delta"]
        == failed_record["adaptive"]["delta"],
    }
    transitions = Counter(
        f"{row['control_outcome']}->{row['treatment_outcome']}" for row in rows
    )
    summary = {
        "n_pairs": len(rows),
        "attempt01_backend": failed_meta["lp_backend"],
        "attempt02_backend": baseline_meta["lp_backend"],
        "baseline_scientific_fields_match": baseline_matches,
        "control_outcomes": dict(Counter(row["control_outcome"] for row in rows)),
        "treatment_outcomes": dict(Counter(row["treatment_outcome"] for row in rows)),
        "paired_transitions": dict(sorted(transitions.items())),
        "directional_reduction_hypothesis_supported": False,
    }
    return rows, summary, sources


def analyze_e4(campaign: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    rows: list[dict[str, Any]] = []
    sources: dict[str, str] = {}
    for regime, filename in E4_REGIMES:
        path = campaign / "e4_analysis" / filename
        data = load_json(path)
        if data["n_queries"] != 300:
            raise ValueError(f"{filename}: expected 300 canonical queries")
        for method, summary in data["summary"]["per_method"].items():
            counts = summary["counts"]
            actual = summary["wall_time_actual"]
            clipped = summary["wall_time_clipped"]
            rows.append(
                {
                    "regime": regime,
                    "method": method,
                    "certified": counts["certified"],
                    "not_robust": counts["not_robust"],
                    "unknown": counts["unknown"],
                    "missing": counts["missing"],
                    "actual_mean_s": actual["mean_s"],
                    "actual_median_s": actual["median_s"],
                    "actual_max_s": actual["max_s"],
                    "clipped_mean_s": clipped["mean_s"],
                    "clipped_at_s": clipped["cap_seconds"],
                    "n_clipped": clipped["n_clipped"],
                }
            )
        sources[str(path)] = sha256(path)
    return rows, sources


def configure_matplotlib() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return plt


def save_figure(fig: Any, output_dir: Path, stem: str) -> None:
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(
        output_dir / f"{stem}.pdf",
        bbox_inches="tight",
        metadata={"Creator": "experiments/analyze_atva_campaign.py"},
    )


def plot_e1(plt: Any, rows: list[dict[str, Any]], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.3, 3.0), constrained_layout=True)
    x = list(range(len(rows)))
    rates = [float(row["certified_pct"]) for row in rows]
    lower = [rate - float(row["wilson95_low_pct"]) for rate, row in zip(rates, rows)]
    upper = [float(row["wilson95_high_pct"]) - rate for rate, row in zip(rates, rows)]
    ax.errorbar(
        x,
        rates,
        yerr=[lower, upper],
        fmt="o",
        color="#4477AA",
        ecolor="#222222",
        markersize=7,
        capsize=4,
        linewidth=1.4,
    )
    ax.set_xticks(x, [str(row["dataset"]) for row in rows])
    ax.set_ylim(60, 100)
    ax.set_ylabel("Certified queries (%)")
    ax.set_title("Exact full-depth verification, k=5, eps=0.05 (n=1000)")
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.7)
    ax.set_axisbelow(True)
    save_figure(fig, output_dir, "e1_certificate_rate")
    plt.close(fig)


def plot_e2(plt: Any, rows: list[dict[str, Any]], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.0), constrained_layout=True)
    styles = {
        "selected": ("#4477AA", "o"),
        "influence": ("#EE6677", "s"),
        "choice-influence": ("#228833", "^"),
    }
    for strategy in STRATEGIES:
        strategy_rows = sorted(
            (row for row in rows if row["strategy"] == strategy),
            key=lambda row: int(row["rank"]),
        )
        color, marker = styles[strategy]
        ax.plot(
            [row["rank"] for row in strategy_rows],
            [row["solved_subproblems"] for row in strategy_rows],
            label=strategy,
            color=color,
            marker=marker,
            linewidth=1.4,
        )
    ax.set_xlabel("Paired sample rank")
    ax.set_ylabel("Solved subproblems through depth 6")
    ax.set_xticks(range(10))
    ax.grid(color="#DDDDDD", linewidth=0.7)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    save_figure(fig, output_dir, "e2_split_solved_subproblems")
    plt.close(fig)


def plot_e3(plt: Any, rows: list[dict[str, Any]], output_dir: Path) -> None:
    from matplotlib.colors import ListedColormap

    outcome_value = {
        "not_robust": 0,
        "unknown": 1,
        "external_timeout": 2,
        "certified": 3,
    }
    matrix = [
        [outcome_value[str(row["control_outcome"])] for row in rows],
        [outcome_value[str(row["treatment_outcome"])] for row in rows],
    ]
    fig, ax = plt.subplots(figsize=(5.5, 1.9), constrained_layout=True)
    cmap = ListedColormap(["#CC6677", "#BBBBBB", "#EECC66", "#228833"])
    ax.imshow(matrix, cmap=cmap, vmin=-0.5, vmax=3.5, aspect="auto")
    ax.set_xticks(range(len(rows)), [str(row["sample_id"]) for row in rows])
    ax.set_yticks([0, 1], ["17D+3L", "15D+5L"])
    ax.set_xlabel("Paired MNIST sample id (pixel seed 0)")
    for y, row_values in enumerate(matrix):
        for x, value in enumerate(row_values):
            label = {0: "N", 1: "U", 2: "T", 3: "C"}[value]
            ax.text(x, y, label, ha="center", va="center", color="#111111", fontsize=8)
    ax.set_title("Adaptive outcomes at k=20, eps=0.10 (C/U/T/N)")
    save_figure(fig, output_dir, "e3_foreground_paired_outcomes")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    campaign = args.campaign_root.resolve()
    output_dir = (args.output_dir or campaign / "analysis").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    e1_rows, e1_sources = analyze_e1(campaign)
    e2_rows, e2_summary, e2_sources = analyze_e2(campaign)
    e3_rows, e3_summary, e3_sources = analyze_e3(campaign)
    e4_rows, e4_sources = analyze_e4(campaign)

    write_csv(output_dir / "e1_scale.csv", e1_rows)
    write_csv(output_dir / "e2_split.csv", e2_rows)
    write_csv(output_dir / "e3_frontier.csv", e3_rows)
    write_csv(output_dir / "e4_regimes.csv", e4_rows)

    summary = {
        "schema": "snnv-atva-campaign-analysis-v1",
        "campaign_root": str(campaign),
        "e1": e1_rows,
        "e2": e2_summary,
        "e3": e3_summary,
        "e4": e4_rows,
        "source_sha256": {
            **e1_sources,
            **e2_sources,
            **e3_sources,
            **e4_sources,
        },
        "statistical_policy": {
            "e1": "Wilson score interval, two-sided 95%, query-level descriptive rate",
            "e2": "paired descriptive analysis only; n=10 and depth-capped outcomes",
            "e3": "paired transition counts only; n=10 exploratory extension",
            "e4": "actual and clipped runtimes reported separately; no cross-cap speedup",
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    plt = configure_matplotlib()
    plot_e1(plt, e1_rows, output_dir)
    plot_e2(plt, e2_rows, output_dir)
    plot_e3(plt, e3_rows, output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
