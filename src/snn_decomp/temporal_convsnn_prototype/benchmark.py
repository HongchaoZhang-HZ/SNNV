from __future__ import annotations

import time
from collections import defaultdict
from typing import Iterable, Literal

import torch

from .case_split import verify_case_split_earliest_spike_target
from .input_constraints import (
    CaseSplitBudgetExceededError,
    EncodedTemporalInputSet,
    build_pixel_perturbation_bounds,
    compile_encoded_input_to_temporal_bounds,
    count_encoded_input_cases,
    encode_bounds_to_feasible_times,
)
from .pipeline import propagate_temporal_convsnn_bounds
from .properties import (
    certify_earliest_spike_target,
    compute_output_first_spike_time_bounds,
)
from .specs import TemporalConvSNNSpec
from .state import TemporalBounds
from .verifier_exact import verify_exact_temporal_bounds_earliest_spike_target
from .verifier_property_bab import verify_property_directed_bab_earliest_spike_target


BenchmarkMode = Literal[
    "interval",
    "case_split",
    "exact_spiking_star",
    "property_bab",
    "property_bab_exact",
]


def predict_temporal_convsnn_label(
    model,
    image: torch.Tensor,
    encoding_config,
    *,
    threshold: float = 1.0,
) -> tuple[int, list[int]]:
    """
    Predict the earliest-spike class for one image using the executable model.
    """

    from snn_pack.temporal_convsnn_prototype import encode_to_spike_trains

    with torch.no_grad():
        spikes = encode_to_spike_trains(image.unsqueeze(0), encoding_config)
        out = model(spikes)
    bounds = TemporalBounds(lower=out.permute(1, 2, 0), upper=out.permute(1, 2, 0))
    first_spike = compute_output_first_spike_time_bounds(bounds, threshold=threshold)
    pred = int(torch.argmin(first_spike.lower[0]).item())
    return pred, [int(v) for v in first_spike.lower[0].tolist()]


def select_correctly_classified_indices(
    model,
    dataset,
    encoding_config,
    *,
    threshold: float = 1.0,
    max_samples: int,
    scan_limit: int | None = None,
) -> list[dict]:
    """
    Collect a deterministic pool of correctly classified dataset indices.
    """

    selected = []
    limit = len(dataset) if scan_limit is None else min(len(dataset), scan_limit)
    for index in range(limit):
        image, label = dataset[index]
        pred, spike_times = predict_temporal_convsnn_label(
            model,
            image,
            encoding_config,
            threshold=threshold,
        )
        if pred == int(label):
            selected.append(
                {
                    "sample_index": index,
                    "true_label": int(label),
                    "predicted_label": pred,
                    "point_first_spike_times": spike_times,
                }
            )
        if len(selected) >= max_samples:
            break
    return selected


def benchmark_encoded_input(
    *,
    spec: TemporalConvSNNSpec,
    encoded_input: EncodedTemporalInputSet,
    target_class: int,
    threshold: float,
    encoding_config,
    epsilon: float,
    k: int,
    sample_index: int,
    true_label: int,
    mode: BenchmarkMode,
    max_cases: int = 64,
) -> dict:
    """
    Benchmark one encoded input under interval or case-split verification.
    """

    feasible_case_count = count_encoded_input_cases(encoded_input)
    multi_choice_pixels = int(
        (encoded_input.feasible_time_mask.sum(dim=1) > 1).sum().item()
    ) if encoded_input.feasible_time_mask.numel() else 0

    if mode == "interval":
        t0 = time.perf_counter()
        bounds = compile_encoded_input_to_temporal_bounds(encoded_input, encoding_config)
        propagated = propagate_temporal_convsnn_bounds(spec, bounds)
        certified = bool(
            certify_earliest_spike_target(
                propagated.layer_bounds[-1].bounds,
                target_class=target_class,
                threshold=threshold,
            ).item()
        )
        runtime_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "sample_index": sample_index,
            "true_label": true_label,
            "target_class": target_class,
            "mode": mode,
            "epsilon": epsilon,
            "k": k,
            "certified": certified,
            "runtime_ms": runtime_ms,
            "branch_count": 1,
            "feasible_case_count": feasible_case_count,
            "multi_choice_pixels": multi_choice_pixels,
            "budget_exceeded": False,
            "compile_input_ms": None,
            "propagation_ms": None,
            "certification_ms": None,
            "peak_branch_count": 1,
            "max_if_candidate_pattern_count": None,
            "max_if_surviving_pattern_count": None,
            "total_if_lp_node_count": None,
            "total_if_pruned_node_count": None,
            "layer_trace": None,
        }

    if mode == "case_split":
        t0 = time.perf_counter()
        try:
            result = verify_case_split_earliest_spike_target(
                spec=spec,
                encoded_input=encoded_input,
                target_class=target_class,
                encoding_config=encoding_config,
                threshold=threshold,
                max_cases=max_cases,
            )
            certified = result.certified
            branch_count = result.branch_count
            budget_exceeded = False
        except CaseSplitBudgetExceededError:
            certified = False
            branch_count = 0
            budget_exceeded = True
        runtime_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "sample_index": sample_index,
            "true_label": true_label,
            "target_class": target_class,
            "mode": mode,
            "epsilon": epsilon,
            "k": k,
            "certified": certified,
            "runtime_ms": runtime_ms,
            "branch_count": branch_count,
            "feasible_case_count": feasible_case_count,
            "multi_choice_pixels": multi_choice_pixels,
            "budget_exceeded": budget_exceeded,
            "compile_input_ms": None,
            "propagation_ms": None,
            "certification_ms": None,
            "peak_branch_count": branch_count,
            "max_if_candidate_pattern_count": None,
            "max_if_surviving_pattern_count": None,
            "total_if_lp_node_count": None,
            "total_if_pruned_node_count": None,
            "layer_trace": None,
        }

    if mode == "exact_spiking_star":
        t0 = time.perf_counter()
        bounds = compile_encoded_input_to_temporal_bounds(encoded_input, encoding_config)
        result = verify_exact_temporal_bounds_earliest_spike_target(
            spec=spec,
            input_bounds=bounds,
            target_class=target_class,
            threshold=threshold,
        )
        runtime_ms = (time.perf_counter() - t0) * 1000.0
        layer_trace = result.trace.layer_trace
        if_rows = [row for row in layer_trace if row["layer_kind"] == "if"]
        return {
            "sample_index": sample_index,
            "true_label": true_label,
            "target_class": target_class,
            "mode": mode,
            "epsilon": epsilon,
            "k": k,
            "certified": result.certified,
            "runtime_ms": runtime_ms,
            "branch_count": result.branch_count,
            "feasible_case_count": feasible_case_count,
            "multi_choice_pixels": multi_choice_pixels,
            "budget_exceeded": False,
            "compile_input_ms": result.trace.compile_input_ms,
            "propagation_ms": result.trace.propagation_ms,
            "certification_ms": result.trace.certification_ms,
            "peak_branch_count": max(int(row["output_branch_count"]) for row in layer_trace),
            "max_if_candidate_pattern_count": (
                None if not if_rows else max(int(row["candidate_pattern_count"]) for row in if_rows)
            ),
            "max_if_surviving_pattern_count": (
                None if not if_rows else max(int(row["surviving_pattern_count"]) for row in if_rows)
            ),
            "total_if_lp_node_count": (
                None if not if_rows else sum(int(row["lp_node_count"]) for row in if_rows)
            ),
            "total_if_pruned_node_count": (
                None if not if_rows else sum(int(row["pruned_node_count"]) for row in if_rows)
            ),
            "layer_trace": list(layer_trace),
        }

    if mode in ("property_bab", "property_bab_exact"):
        t0 = time.perf_counter()
        bounds = compile_encoded_input_to_temporal_bounds(encoded_input, encoding_config)
        result = verify_property_directed_bab_earliest_spike_target(
            spec=spec,
            input_bounds=bounds,
            target_class=target_class,
            threshold=threshold,
            exact_fallback=(mode == "property_bab_exact"),
        )
        runtime_ms = (time.perf_counter() - t0) * 1000.0
        reported_branch_count = max(
            result.stats.visited_nodes,
            result.stats.exact_fallback_branch_count,
        )
        return {
            "sample_index": sample_index,
            "true_label": true_label,
            "target_class": target_class,
            "mode": mode,
            "epsilon": epsilon,
            "k": k,
            "certified": result.certified,
            "runtime_ms": runtime_ms,
            "branch_count": reported_branch_count,
            "feasible_case_count": feasible_case_count,
            "multi_choice_pixels": multi_choice_pixels,
            "budget_exceeded": False,
            "compile_input_ms": None,
            "propagation_ms": result.trace.propagation_ms,
            "certification_ms": result.trace.certification_ms,
            "peak_branch_count": reported_branch_count,
            "max_if_candidate_pattern_count": None,
            "max_if_surviving_pattern_count": None,
            "total_if_lp_node_count": 0,
            "total_if_pruned_node_count": 0,
            "property_status": str(result.status),
            "property_total_event_count": result.stats.total_event_count,
            "property_pruned_event_count": result.stats.pruned_event_count,
            "property_undecided_event_count": result.stats.undecided_event_count,
            "property_lp_queries": result.stats.lp_queries,
            "property_hidden_pattern_enumerations": result.stats.hidden_pattern_enumerations,
            "property_exact_fallback_used": result.stats.exact_fallback_used,
            "property_exact_fallback_branch_count": result.stats.exact_fallback_branch_count,
            "property_exact_fallback_checked_event_count": result.stats.exact_fallback_checked_event_count,
            "property_undecided_events": [
                {
                    "kind": event.kind,
                    "target_class": event.target_class,
                    "competitor": event.competitor,
                    "time": event.time,
                }
                for event in result.trace.undecided_events
            ],
            "layer_trace": None,
        }

    raise ValueError(f"Unsupported benchmark mode: {mode}")


def benchmark_image(
    *,
    spec: TemporalConvSNNSpec,
    image: torch.Tensor,
    true_label: int,
    target_class: int,
    encoding_config,
    threshold: float,
    epsilon: float,
    k: int,
    sample_index: int,
    mode: BenchmarkMode,
    max_cases: int = 64,
) -> dict:
    pixel_bounds = build_pixel_perturbation_bounds(image, epsilon=epsilon, k=k)
    encoded = encode_bounds_to_feasible_times(pixel_bounds, encoding_config)
    return benchmark_encoded_input(
        spec=spec,
        encoded_input=encoded,
        target_class=target_class,
        threshold=threshold,
        encoding_config=encoding_config,
        epsilon=epsilon,
        k=k,
        sample_index=sample_index,
        true_label=true_label,
        mode=mode,
        max_cases=max_cases,
    )


def summarize_benchmark_rows(rows: Iterable[dict]) -> list[dict]:
    grouped: dict[tuple[str, float, int], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["mode"], float(row["epsilon"]), int(row["k"]))].append(row)

    summary = []
    for (mode, epsilon, k), bucket in sorted(grouped.items()):
        num_samples = len(bucket)
        certified_count = sum(int(row["certified"]) for row in bucket)
        summary.append(
            {
                "mode": mode,
                "epsilon": epsilon,
                "k": k,
                "num_samples": num_samples,
                "certified_count": certified_count,
                "certified_rate": certified_count / max(num_samples, 1),
                "avg_runtime_ms": sum(float(row["runtime_ms"]) for row in bucket) / max(num_samples, 1),
                "avg_branch_count": sum(float(row["branch_count"]) for row in bucket) / max(num_samples, 1),
                "avg_feasible_case_count": sum(float(row["feasible_case_count"]) for row in bucket) / max(num_samples, 1),
                "budget_exceeded_count": sum(int(row["budget_exceeded"]) for row in bucket),
            }
        )
    return summary


def summarize_property_bab_rows(rows: Iterable[dict]) -> dict[str, object]:
    property_rows = [
        row for row in rows if row["mode"] in ("property_bab", "property_bab_exact")
    ]
    if len(property_rows) == 0:
        raise ValueError("summarize_property_bab_rows requires at least one property_bab row")

    num_samples = len(property_rows)
    return {
        "num_samples": num_samples,
        "avg_runtime_ms": sum(float(row["runtime_ms"]) for row in property_rows) / num_samples,
        "avg_total_event_count": sum(float(row["property_total_event_count"]) for row in property_rows) / num_samples,
        "avg_pruned_event_count": sum(float(row["property_pruned_event_count"]) for row in property_rows) / num_samples,
        "avg_undecided_event_count": sum(float(row["property_undecided_event_count"]) for row in property_rows) / num_samples,
        "max_undecided_event_count": max(int(row["property_undecided_event_count"]) for row in property_rows),
        "total_lp_queries": sum(int(row["property_lp_queries"]) for row in property_rows),
        "total_hidden_pattern_enumerations": sum(
            int(row["property_hidden_pattern_enumerations"]) for row in property_rows
        ),
        "exact_fallback_used_count": sum(
            int(bool(row.get("property_exact_fallback_used", False))) for row in property_rows
        ),
        "max_exact_fallback_branch_count": max(
            int(row.get("property_exact_fallback_branch_count", 0)) for row in property_rows
        ),
    }


def summarize_exact_profiling_rows(rows: Iterable[dict]) -> dict[str, object]:
    exact_rows = [row for row in rows if row["mode"] == "exact_spiking_star"]
    if len(exact_rows) == 0:
        raise ValueError("summarize_exact_profiling_rows requires at least one exact_spiking_star row")

    num_samples = len(exact_rows)
    worst_runtime_row = max(exact_rows, key=lambda row: float(row["runtime_ms"]))
    worst_branch_row = max(exact_rows, key=lambda row: int(row["peak_branch_count"]))

    if_layer_totals: dict[str, dict[str, float | int]] = {}
    for row in exact_rows:
        layer_trace = row.get("layer_trace") or ()
        for layer in layer_trace:
            if layer["layer_kind"] != "if":
                continue
            record = if_layer_totals.setdefault(
                str(layer["layer_name"]),
                {
                    "layer_name": str(layer["layer_name"]),
                    "occurrences": 0,
                    "avg_candidate_pattern_count_total": 0.0,
                    "avg_surviving_pattern_count_total": 0.0,
                    "max_candidate_pattern_count": 0,
                    "max_surviving_pattern_count": 0,
                    "max_output_branch_count": 0,
                    "avg_lp_node_count_total": 0.0,
                    "max_lp_node_count": 0,
                    "avg_pruned_node_count_total": 0.0,
                    "max_pruned_node_count": 0,
                },
            )
            candidate = int(layer["candidate_pattern_count"])
            surviving = int(layer["surviving_pattern_count"])
            output_branch_count = int(layer["output_branch_count"])
            # Older benchmark rows predate DFS node accounting; treat missing as 0.
            lp_nodes = int(layer.get("lp_node_count") or 0)
            pruned_nodes = int(layer.get("pruned_node_count") or 0)
            record["occurrences"] = int(record["occurrences"]) + 1
            record["avg_candidate_pattern_count_total"] = float(record["avg_candidate_pattern_count_total"]) + candidate
            record["avg_surviving_pattern_count_total"] = float(record["avg_surviving_pattern_count_total"]) + surviving
            record["max_candidate_pattern_count"] = max(int(record["max_candidate_pattern_count"]), candidate)
            record["max_surviving_pattern_count"] = max(int(record["max_surviving_pattern_count"]), surviving)
            record["max_output_branch_count"] = max(int(record["max_output_branch_count"]), output_branch_count)
            record["avg_lp_node_count_total"] = float(record["avg_lp_node_count_total"]) + lp_nodes
            record["max_lp_node_count"] = max(int(record["max_lp_node_count"]), lp_nodes)
            record["avg_pruned_node_count_total"] = float(record["avg_pruned_node_count_total"]) + pruned_nodes
            record["max_pruned_node_count"] = max(int(record["max_pruned_node_count"]), pruned_nodes)

    if_layers = []
    for record in if_layer_totals.values():
        occurrences = max(int(record["occurrences"]), 1)
        if_layers.append(
            {
                "layer_name": record["layer_name"],
                "avg_candidate_pattern_count": float(record["avg_candidate_pattern_count_total"]) / occurrences,
                "avg_surviving_pattern_count": float(record["avg_surviving_pattern_count_total"]) / occurrences,
                "max_candidate_pattern_count": int(record["max_candidate_pattern_count"]),
                "max_surviving_pattern_count": int(record["max_surviving_pattern_count"]),
                "max_output_branch_count": int(record["max_output_branch_count"]),
                "avg_lp_node_count": float(record["avg_lp_node_count_total"]) / occurrences,
                "max_lp_node_count": int(record["max_lp_node_count"]),
                "avg_pruned_node_count": float(record["avg_pruned_node_count_total"]) / occurrences,
                "max_pruned_node_count": int(record["max_pruned_node_count"]),
            }
        )
    if_layers.sort(
        key=lambda row: (
            int(row["max_candidate_pattern_count"]),
            int(row["max_surviving_pattern_count"]),
            int(row["max_output_branch_count"]),
        ),
        reverse=True,
    )

    return {
        "num_samples": num_samples,
        "avg_compile_input_ms": sum(float(row["compile_input_ms"]) for row in exact_rows) / num_samples,
        "avg_propagation_ms": sum(float(row["propagation_ms"]) for row in exact_rows) / num_samples,
        "avg_certification_ms": sum(float(row["certification_ms"]) for row in exact_rows) / num_samples,
        "avg_runtime_ms": sum(float(row["runtime_ms"]) for row in exact_rows) / num_samples,
        "max_peak_branch_count": max(int(row["peak_branch_count"]) for row in exact_rows),
        "worst_sample_by_runtime": {
            "sample_index": int(worst_runtime_row["sample_index"]),
            "runtime_ms": float(worst_runtime_row["runtime_ms"]),
            "peak_branch_count": int(worst_runtime_row["peak_branch_count"]),
        },
        "worst_sample_by_peak_branch_count": {
            "sample_index": int(worst_branch_row["sample_index"]),
            "runtime_ms": float(worst_branch_row["runtime_ms"]),
            "peak_branch_count": int(worst_branch_row["peak_branch_count"]),
        },
        "hottest_if_layer": None if not if_layers else if_layers[0],
        "if_layers": if_layers,
    }
