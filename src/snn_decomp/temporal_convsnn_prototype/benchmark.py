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


BenchmarkMode = Literal["interval", "case_split", "exact_spiking_star"]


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
