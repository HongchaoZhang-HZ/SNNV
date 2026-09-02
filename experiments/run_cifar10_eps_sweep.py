#!/usr/bin/env python3
"""Run a bounded CIFAR-10 epsilon sweep with fail-closed C/NR/U semantics.

The frozen property is strict class margin greater than zero. ``C`` requires
complete corrected concrete enumeration with every joint margin greater than
the numerical acceptance tolerance ``tau``. ``NR`` requires a parent-replayed
reachable latency vector whose true-label margin is non-positive. A positive
minimum margin at or below ``tau`` is ``U``. The legacy adaptive LP and
coordinate-wise output bounds are diagnostics only until its float32 latency
choice construction is repaired.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import multiprocessing
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.ftf_mlp_benchmark import (
    F2FMLP,
    build_symbolic_relaxation_lp,
    build_symbolic_relaxation_lp_split,
    feasible_latencies,
    latency_from_values,
    make_bounds,
    order_split_indices,
    spike_train_from_latencies,
)

STATUS_VALUES = ("C", "NR", "U")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    """Append and fsync one immutable JSON record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid JSONL at {path}:{line_number}") from error
    return records


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def select_uniform_non_background_input_coordinates(
    image_flat: np.ndarray,
    k: int,
    *,
    seed: int,
    threshold: float = 0.0,
) -> np.ndarray:
    """Choose k flattened scalar coordinates uniformly from non-background entries."""
    if k <= 0:
        raise ValueError("k must be positive")
    eligible = np.flatnonzero(np.asarray(image_flat) > threshold)
    if eligible.size < k:
        raise ValueError(
            f"requested {k} coordinates but only {eligible.size} are non-background"
        )
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(eligible, size=k, replace=False).astype(np.int64))


def image_coordinate_seed(coordinate_seed: int, image_index: int) -> int:
    """Derive a stable per-image seed while keeping coordinates fixed across epsilons."""
    state = np.random.SeedSequence([coordinate_seed, image_index]).generate_state(1)
    return int(state[0])


def validate_input_coordinates(indices: np.ndarray, image_size: int, k: int) -> np.ndarray:
    values = np.asarray(indices, dtype=np.int64)
    if values.ndim != 1 or len(values) != k:
        raise ValueError(f"input coordinates must contain exactly k={k} entries")
    if len(np.unique(values)) != len(values):
        raise ValueError("input coordinates must be unique")
    if np.any(values < 0) or np.any(values >= image_size):
        raise ValueError(f"input coordinate outside [0, {image_size})")
    return np.sort(values)


def sound_joint_margin(result: dict[str, Any], label: int) -> float | None:
    """Return only a sound joint-margin lower bound, never a coordinate gap."""
    if result.get("invalid_subproblem", False):
        return None
    raw = result.get("gap_joint")
    if raw is None:
        return None
    margins = np.asarray(raw, dtype=np.float64)
    competitors = np.arange(len(margins)) != int(label)
    if not np.any(competitors) or not np.all(np.isfinite(margins[competitors])):
        return None
    return float(np.min(margins[competitors]))


def _deadline_exceeded(deadline: float | None) -> bool:
    return deadline is not None and time.monotonic() >= deadline


def _strongest_competitor(scores: np.ndarray, label: int) -> tuple[int, float]:
    competitor_indices = [index for index in range(len(scores)) if index != label]
    if not competitor_indices:
        raise ValueError("verification requires at least two output classes")
    competitor = max(competitor_indices, key=lambda index: float(scores[index]))
    return competitor, float(scores[label] - scores[competitor])


def _latency_vector_sha256(latencies: np.ndarray) -> str:
    values = np.asarray(latencies, dtype="<i2")
    return hashlib.sha256(values.tobytes()).hexdigest()


def _input_vector_sha256(values: np.ndarray) -> str:
    concrete = np.asarray(values, dtype="<f4")
    return hashlib.sha256(concrete.tobytes()).hexdigest()


def _encode_float32(value: np.float32, num_steps: int) -> int:
    tensor = torch.from_numpy(np.asarray([value], dtype=np.float32))
    return int(latency_from_values(tensor, num_steps)[0])


def _float32_bits(value: np.float32) -> int:
    return int(np.asarray([value], dtype=np.float32).view(np.uint32)[0])


def _float32_from_bits(bits: int) -> np.float32:
    return np.asarray([bits], dtype=np.uint32).view(np.float32)[0]


def _find_float32_for_latency(
    low: np.float32,
    high: np.float32,
    target_latency: int,
    num_steps: int,
) -> np.float32 | None:
    """Find the first float32 in [low, high] with the target monotone code."""
    low_bits = _float32_bits(low)
    high_bits = _float32_bits(high)
    if low_bits > high_bits:
        raise ValueError("expected a non-negative ordered float32 interval")
    left, right = low_bits, high_bits
    while left < right:
        midpoint = (left + right) // 2
        code = _encode_float32(_float32_from_bits(midpoint), num_steps)
        if code <= target_latency:
            right = midpoint
        else:
            left = midpoint + 1
    candidate = _float32_from_bits(left)
    if _encode_float32(candidate, num_steps) != target_latency:
        return None
    return candidate


def concrete_latency_representatives(
    lower: float,
    upper: float,
    num_steps: int,
) -> dict[int, dict[str, float]]:
    """Map each reachable production latency to real and float32 witnesses.

    A perturbation value is chosen in the closed real interval and then cast to
    float32 by the production path. The legacy symbolic helper is not used: its
    real-arithmetic quantizer boundaries can under-approximate production
    float32 arithmetic. Production codes are monotone, so endpoint codes define
    a complete integer candidate range. A uint32 binary search constructs and
    production-validates one float32 representative for every reachable code.
    """
    if not (0.0 <= lower <= upper <= 1.0):
        raise ValueError(f"expected normalized bounds, got [{lower}, {upper}]")
    low = np.float32(lower)
    high = np.float32(upper)
    late_code = _encode_float32(low, num_steps)
    early_code = _encode_float32(high, num_steps)
    if early_code > late_code:
        raise AssertionError("production latency encoder is not monotone on the interval")
    representatives: dict[int, dict[str, float]] = {}
    for latency in range(early_code, late_code + 1):
        candidate = _find_float32_for_latency(low, high, latency, num_steps)
        if candidate is None:
            continue
        candidate_bits = _float32_bits(candidate)
        if candidate_bits == _float32_bits(low):
            real_precast = lower
        elif candidate_bits == _float32_bits(high):
            real_precast = upper
        elif lower <= float(candidate) <= upper:
            real_precast = float(candidate)
        else:
            raise AssertionError("float32 representative has no in-bound real pre-cast value")
        if np.float32(real_precast).view(np.uint32) != np.float32(candidate).view(np.uint32):
            raise AssertionError("real pre-cast value does not reproduce float32 representative")
        if _encode_float32(np.float32(real_precast), num_steps) != latency:
            raise AssertionError("representative failed production encoder validation")
        representatives[latency] = {
            "real_precast_value": float(real_precast),
            "float32_value": float(candidate),
        }
    if not representatives:
        raise RuntimeError(f"no concrete latency cell in interval [{lower}, {upper}]")
    return representatives


def enumerate_concrete_latencies(
    model: Any,
    image_flat: np.ndarray,
    *,
    label: int,
    epsilon: float,
    input_coordinates: np.ndarray,
    num_steps: int,
    max_cases: int,
    deadline: float | None,
    certificate_tolerance: float = 0.0,
) -> dict[str, Any]:
    """Enumerate concrete reachable latency vectors up to explicit bounds."""
    if max_cases <= 0:
        raise ValueError("max_cases must be positive")
    indices = np.asarray(input_coordinates, dtype=np.int64)
    lower, upper = make_bounds(image_flat, indices, epsilon)
    representatives = [
        concrete_latency_representatives(
            float(lower[index]), float(upper[index]), num_steps
        )
        for index in indices
    ]
    choices = [list(mapping.items()) for mapping in representatives]
    total_cases = math.prod(len(values) for values in choices) if choices else 1
    base_latencies = latency_from_values(
        torch.from_numpy(np.asarray(image_flat)).float(), num_steps
    ).numpy()
    cases_evaluated = 0
    minimum_margin = math.inf

    for combination in itertools.product(*choices):
        if cases_evaluated >= max_cases:
            return {
                "status": "U",
                "reason": "concrete_case_limit",
                "cases_evaluated": cases_evaluated,
                "total_concrete_cases": total_cases,
                "certificate": None,
                "counterexample": None,
            }
        if _deadline_exceeded(deadline):
            return {
                "status": "U",
                "reason": "case_timeout",
                "cases_evaluated": cases_evaluated,
                "total_concrete_cases": total_cases,
                "certificate": None,
                "counterexample": None,
            }

        intended_latencies = np.asarray([item[0] for item in combination], dtype=np.int64)
        real_coordinate_values = np.asarray(
            [item[1]["real_precast_value"] for item in combination], dtype=np.float64
        )
        expected_float32_values = np.asarray(
            [item[1]["float32_value"] for item in combination], dtype=np.float32
        )
        real_input = np.asarray(image_flat, dtype=np.float64).copy()
        real_input[indices] = real_coordinate_values
        concrete_input = real_input.astype(np.float32)
        if not np.array_equal(concrete_input[indices], expected_float32_values):
            raise AssertionError("real pre-cast coordinates changed production float32 values")
        latencies = latency_from_values(torch.from_numpy(concrete_input), num_steps).numpy()
        if not np.array_equal(latencies[indices], intended_latencies):
            raise AssertionError("concrete coordinate values did not replay to intended latencies")
        if np.any(real_input[indices] < lower[indices]) or np.any(
            real_input[indices] > upper[indices]
        ):
            raise AssertionError("real pre-cast coordinate lies outside perturbation bounds")
        scores, _, _ = model.simulate_with_patterns(
            spike_train_from_latencies(latencies, num_steps)
        )
        score_array = np.asarray(scores, dtype=np.float64)
        if not np.all(np.isfinite(score_array)):
            return {
                "status": "U",
                "reason": "nonfinite_concrete_scores",
                "cases_evaluated": cases_evaluated + 1,
                "total_concrete_cases": total_cases,
                "certificate": None,
                "counterexample": None,
                "nonfinite_latency_vector_sha256": _latency_vector_sha256(latencies),
            }
        competitor, margin = _strongest_competitor(score_array, label)
        argmax_prediction = int(np.argmax(score_array))
        cases_evaluated += 1
        minimum_margin = min(minimum_margin, margin)
        if margin <= 0.0:
            latency_list = [int(value) for value in latencies]
            if margin < 0.0:
                violation_kind = "misclassification"
            elif margin == 0.0:
                violation_kind = "strict_margin_tie"
            return {
                "status": "NR",
                "reason": "concrete_reachable_counterexample",
                "cases_evaluated": cases_evaluated,
                "total_concrete_cases": total_cases,
                "certificate": None,
                "counterexample": {
                    "true_label": int(label),
                    "violating_competitor": int(competitor),
                    "argmax_prediction": argmax_prediction,
                    "true_vs_violating_margin": float(margin),
                    "certificate_tolerance": float(certificate_tolerance),
                    "violation_kind": violation_kind,
                    "strict_margin_policy": (
                        "the true-label score must strictly exceed every competitor"
                    ),
                    "reachability_validation": (
                        "real pre-cast coordinates were in bounds; their production "
                        "float32 casts re-encoded to the stored latency vector"
                    ),
                    "construction_validated": True,
                    "scores": [float(value) for value in score_array],
                    "latency_vector": latency_list,
                    "latency_vector_sha256": _latency_vector_sha256(latencies),
                    "encoded_latency_vector": latency_list,
                    "encoded_latency_vector_sha256": _latency_vector_sha256(latencies),
                    "concrete_input_sha256": _input_vector_sha256(concrete_input),
                    "perturbed_input_coordinates": [int(value) for value in indices],
                    "perturbed_coordinate_values": [
                        float(real_input[index]) for index in indices
                    ],
                    "production_float32_coordinate_values": [
                        float(concrete_input[index]) for index in indices
                    ],
                    "encoded_coordinate_latencies": [
                        int(latencies[index]) for index in indices
                    ],
                    "perturbed_coordinate_value_bounds": [
                        [float(lower[index]), float(upper[index])] for index in indices
                    ],
                },
            }

    if not math.isfinite(minimum_margin):
        raise RuntimeError("concrete enumeration produced no reachable latency vector")
    if minimum_margin <= 0.0:
        raise AssertionError("non-positive margin completed without a counterexample")
    if minimum_margin <= certificate_tolerance:
        return {
            "status": "U",
            "reason": "positive_margin_below_certificate_tolerance",
            "cases_evaluated": cases_evaluated,
            "total_concrete_cases": total_cases,
            "minimum_positive_joint_margin": float(minimum_margin),
            "certificate_tolerance": float(certificate_tolerance),
            "certificate": None,
            "counterexample": None,
        }
    return {
        "status": "C",
        "reason": "full_concrete_enumeration_complete",
        "cases_evaluated": cases_evaluated,
        "total_concrete_cases": total_cases,
        "certificate": {
            "kind": "exact_full_enumeration_joint_margin",
            "joint_margin_lower_bound": float(minimum_margin),
            "certificate_tolerance": float(certificate_tolerance),
            "evidence_class": "exact",
            "cell_construction": (
                "all production endpoint-closure latency codes have an in-bound real "
                "pre-cast representative that re-encodes to that code"
            ),
            "cases_evaluated": cases_evaluated,
        },
        "counterexample": None,
    }


def _split_case_count(
    model: Any,
    image_flat: np.ndarray,
    epsilon: float,
    indices: np.ndarray,
    num_steps: int,
    depth: int,
    split_strategy: str,
) -> int:
    lower, upper = make_bounds(image_flat, indices, epsilon)
    ordered = order_split_indices(
        model, indices, lower, upper, num_steps, strategy=split_strategy
    )
    return math.prod(
        len(feasible_latencies(float(lower[index]), float(upper[index]), num_steps))
        for index in ordered[:depth]
    )


def verify_adaptive_then_concrete(
    model: Any,
    image_flat: np.ndarray,
    *,
    label: int,
    epsilon: float,
    input_coordinates: np.ndarray,
    num_steps: int,
    max_split_depth: int,
    max_verifier_cases: int,
    max_concrete_cases: int,
    tight_bounds: bool,
    split_strategy: str,
    deadline: float | None,
    certificate_tolerance: float = 0.0,
) -> dict[str, Any]:
    """Collect legacy adaptive diagnostics, then decide by corrected enumeration."""
    indices = np.asarray(input_coordinates, dtype=np.int64)
    diagnostics = []
    bounded_depth = min(max_split_depth, len(indices))
    stop_reason = "adaptive_depth_exhausted"

    for depth in range(bounded_depth + 1):
        if _deadline_exceeded(deadline):
            stop_reason = "case_timeout"
            break
        case_count = 1 if depth == 0 else _split_case_count(
            model,
            image_flat,
            epsilon,
            indices,
            num_steps,
            depth,
            split_strategy,
        )
        if case_count > max_verifier_cases:
            stop_reason = "verifier_case_limit"
            break
        started = time.perf_counter()
        try:
            if depth == 0:
                # The upstream verifier's legacy keyword names these flattened
                # scalar input/channel coordinates ``pixel_indices``.
                raw = build_symbolic_relaxation_lp(
                    model,
                    image_flat,
                    epsilon,
                    len(indices),
                    num_steps,
                    tight_bounds=tight_bounds,
                    label=label,
                    cert_only=True,
                    pixel_indices=indices,
                )
            else:
                raw = build_symbolic_relaxation_lp_split(
                    model,
                    image_flat,
                    epsilon,
                    len(indices),
                    num_steps,
                    split_depth=depth,
                    label=label,
                    tight_bounds=tight_bounds,
                    parallel_workers=1,
                    cert_only=True,
                    split_strategy=split_strategy,
                    pixel_indices=indices,
                )
            margin = sound_joint_margin(raw, label)
            diagnostics.append(
                {
                    "depth": depth,
                    "split_cases": case_count,
                    "joint_margin_lower_bound": margin,
                    "invalid_subproblem": bool(raw.get("invalid_subproblem", False)),
                    "decision_eligible": False,
                    "legacy_choice_set_underapprox_known": True,
                    "runtime_seconds": time.perf_counter() - started,
                }
            )
        except Exception as error:  # fail closed; concrete replay may still decide the case
            diagnostics.append(
                {
                    "depth": depth,
                    "split_cases": case_count,
                    "joint_margin_lower_bound": None,
                    "error": f"{type(error).__name__}: {error}",
                    "runtime_seconds": time.perf_counter() - started,
                }
            )
            stop_reason = "verifier_error"
            break
        if margin is not None and margin > certificate_tolerance:
            stop_reason = "adaptive_positive_diagnostic_only"
            break

    concrete = enumerate_concrete_latencies(
        model,
        image_flat,
        label=label,
        epsilon=epsilon,
        input_coordinates=indices,
        num_steps=num_steps,
        max_cases=max_concrete_cases,
        deadline=deadline,
        certificate_tolerance=certificate_tolerance,
    )
    concrete["adaptive_diagnostics"] = diagnostics
    if concrete["status"] == "U" and concrete["reason"] == "concrete_case_limit":
        concrete["reason"] = stop_reason + "+concrete_case_limit"
    return concrete


def verify_case(
    model: Any,
    image_flat: np.ndarray,
    *,
    label: int,
    epsilon: float,
    input_coordinates: np.ndarray,
    num_steps: int,
    mode: str,
    max_split_depth: int,
    max_verifier_cases: int,
    max_concrete_cases: int,
    tight_bounds: bool,
    split_strategy: str,
    timeout_seconds: float,
    certificate_tolerance: float,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    if mode == "full":
        result = enumerate_concrete_latencies(
            model,
            image_flat,
            label=label,
            epsilon=epsilon,
            input_coordinates=input_coordinates,
            num_steps=num_steps,
            max_cases=max_concrete_cases,
            deadline=deadline,
            certificate_tolerance=certificate_tolerance,
        )
        result["adaptive_diagnostics"] = []
        return result
    if mode != "adaptive":
        raise ValueError(f"unsupported mode: {mode}")
    return verify_adaptive_then_concrete(
        model,
        image_flat,
        label=label,
        epsilon=epsilon,
        input_coordinates=input_coordinates,
        num_steps=num_steps,
        max_split_depth=max_split_depth,
        max_verifier_cases=max_verifier_cases,
        max_concrete_cases=max_concrete_cases,
        tight_bounds=tight_bounds,
        split_strategy=split_strategy,
        deadline=deadline,
        certificate_tolerance=certificate_tolerance,
    )


def _case_process_entry(connection: Any, model: Any, image: np.ndarray, kwargs: dict) -> None:
    try:
        connection.send({"ok": True, "result": verify_case(model, image, **kwargs)})
    except BaseException as error:
        connection.send({"ok": False, "error": f"{type(error).__name__}: {error}"})
    finally:
        connection.close()


def verify_case_hard_bounded(
    model: Any,
    image_flat: np.ndarray,
    *,
    timeout_seconds: float,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run one case in a killable child so the wall-time bound is hard."""
    methods = multiprocessing.get_all_start_methods()
    context = multiprocessing.get_context("fork" if "fork" in methods else "spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(
        target=_case_process_entry,
        args=(send, model, np.asarray(image_flat), {**kwargs, "timeout_seconds": timeout_seconds}),
    )
    process.start()
    send.close()
    message = None
    if receive.poll(timeout_seconds):
        message = receive.recv()
    receive.close()
    if process.is_alive():
        process.terminate()
    process.join(timeout=5.0)
    if process.is_alive():
        process.kill()
        process.join()
    if message is None:
        return {
            "status": "U",
            "reason": "hard_case_timeout",
            "certificate": None,
            "counterexample": None,
            "adaptive_diagnostics": [],
            "cases_evaluated": 0,
            "total_concrete_cases": None,
        }
    if not message["ok"]:
        return {
            "status": "U",
            "reason": "case_worker_error",
            "error": message["error"],
            "certificate": None,
            "counterexample": None,
            "adaptive_diagnostics": [],
            "cases_evaluated": 0,
            "total_concrete_cases": None,
        }
    return message["result"]


def _count_payload(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {status: sum(record["status"] == status for record in records) for status in STATUS_VALUES}
    total = len(records)
    return {
        "n": total,
        "counts": counts,
        "fractions": {
            status: (counts[status] / total if total else None) for status in STATUS_VALUES
        },
    }


def summarize_records(
    records: list[dict[str, Any]],
    expected_case_ids: set[str] | None = None,
) -> dict[str, Any]:
    all_cases = [record for record in records if record.get("record_type") == "case"]
    expected_filtered = [
        record
        for record in all_cases
        if expected_case_ids is None or record.get("case_id") in expected_case_ids
    ]
    unique_cases: dict[str, dict[str, Any]] = {}
    duplicate_count = 0
    for offset, record in enumerate(expected_filtered):
        case_id = str(record.get("case_id", f"legacy-record-{offset}"))
        if case_id in unique_cases:
            duplicate_count += 1
            continue
        unique_cases[case_id] = record
    deduplicated = list(unique_cases.values())
    cases = [record for record in deduplicated if record.get("clean_correct") is True]
    completed_ids = {
        str(record["case_id"]) for record in deduplicated if record.get("case_id") is not None
    }
    epsilons = sorted({float(record["epsilon"]) for record in cases})
    return {
        "schema_version": 3,
        "query_scope": "clean-correct CIFAR-10 test inputs only",
        "perturbation_unit": "flattened scalar input/channel coordinate",
        "excluded_clean_incorrect_records": len(deduplicated) - len(cases),
        "duplicate_current_case_records": duplicate_count,
        "excluded_unexpected_case_records": len(all_cases) - len(expected_filtered),
        "expected_case_count": (
            len(expected_case_ids) if expected_case_ids is not None else None
        ),
        "completed_expected_case_count": len(completed_ids),
        "missing_expected_case_ids": (
            sorted(expected_case_ids - completed_ids)
            if expected_case_ids is not None
            else None
        ),
        "semantics": {
            "property": "strict true-label joint class margin greater than zero",
            "C": "complete corrected enumeration with every joint margin greater than tau",
            "NR": "parent-replayed reachable latency vector with non-positive joint margin",
            "U": "neither certificate nor replayable counterexample within bounds",
        },
        "overall": _count_payload(cases),
        "by_epsilon": {
            format(epsilon, ".12g"): _count_payload(
                [record for record in cases if float(record["epsilon"]) == epsilon]
            )
            for epsilon in epsilons
        },
    }


def parse_int_list(value: str) -> list[int]:
    values = [part.strip() for part in value.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected a comma-separated integer list")
    try:
        return [int(part) for part in values]
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a comma-separated integer list") from error


def parse_float_list(value: str) -> list[float]:
    values = [part.strip() for part in value.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected a comma-separated float list")
    try:
        parsed = [float(part) for part in values]
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a comma-separated float list") from error
    if any(not math.isfinite(item) or item < 0.0 for item in parsed):
        raise argparse.ArgumentTypeError("epsilons must be finite and non-negative")
    return parsed


def _load_indices_argument(direct: list[int] | None, file_path: Path | None) -> Any:
    if direct is not None:
        return direct
    if file_path is None:
        return None
    return json.loads(file_path.read_text(encoding="utf-8"))


def resolve_input_coordinates(
    specification: Any,
    image_flat: np.ndarray,
    *,
    image_index: int,
    k: int,
    coordinate_seed: int,
    threshold: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    if specification is None:
        derived_seed = image_coordinate_seed(coordinate_seed, image_index)
        indices = select_uniform_non_background_input_coordinates(
            image_flat, k, seed=derived_seed, threshold=threshold
        )
        return indices, {
            "method": "uniform_non_background_without_replacement",
            "base_seed": coordinate_seed,
            "derived_seed": derived_seed,
            "threshold": threshold,
        }
    if isinstance(specification, dict):
        key = str(image_index)
        if key not in specification:
            raise ValueError(f"coordinate mapping has no entry for image {image_index}")
        raw = specification[key]
    elif isinstance(specification, list):
        raw = specification
    else:
        raise ValueError("coordinates must be a JSON list or image-index mapping")
    indices = validate_input_coordinates(np.asarray(raw), len(image_flat), k)
    return indices, {"method": "explicit"}


def load_checkpoint(path: Path, num_steps_override: int | None = None) -> tuple[F2FMLP, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["model_state_dict"]
    if "fc1.weight" not in state or "fc2.weight" not in state or "fc3.weight" in state:
        raise ValueError("checkpoint must be a single-hidden-layer F2FMLP")
    config = dict(checkpoint.get("model_config", {}))
    input_size = int(config.get("input_size", state["fc1.weight"].shape[1]))
    hidden_size = int(config.get("hidden_size", state["fc1.weight"].shape[0]))
    num_classes = int(config.get("num_classes", state["fc2.weight"].shape[0]))
    num_steps = num_steps_override or config.get("num_steps")
    if num_steps is None:
        raise ValueError("checkpoint lacks num_steps; pass --num-steps")
    model_config = {
        "input_size": input_size,
        "hidden_size": hidden_size,
        "num_classes": num_classes,
        "num_steps": int(num_steps),
        "beta": float(config.get("beta", 0.9)),
        "threshold": float(config.get("threshold", 1.0)),
    }
    if input_size != 3 * 32 * 32 or num_classes != 10:
        raise ValueError("checkpoint is not a 3072-input, 10-class CIFAR-10 model")
    model = F2FMLP(**model_config)
    model.load_state_dict(state)
    return model.eval(), model_config


def fingerprint_cifar10_test(dataset: Any) -> str:
    digest = hashlib.sha256()
    data = np.ascontiguousarray(np.asarray(dataset.data))
    targets = np.ascontiguousarray(np.asarray(dataset.targets, dtype="<i8"))
    digest.update(b"CIFAR-10-test\0")
    digest.update(str(data.shape).encode("ascii"))
    digest.update(data.dtype.str.encode("ascii"))
    digest.update(data.tobytes())
    digest.update(targets.tobytes())
    return digest.hexdigest()


def _clean_prediction(model: Any, image_flat: np.ndarray, num_steps: int) -> tuple[int, list[float]]:
    latencies = latency_from_values(torch.from_numpy(image_flat).float(), num_steps).numpy()
    scores, _, _ = model.simulate_with_patterns(
        spike_train_from_latencies(latencies, num_steps)
    )
    score_array = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(score_array)):
        raise ValueError("clean evaluation produced non-finite scores")
    score_list = [float(value) for value in score_array]
    return int(np.argmax(score_list)), score_list


def require_clean_correct(image_index: int, label: int, prediction: int) -> None:
    if prediction != label:
        raise ValueError(
            f"image {image_index} is clean-incorrect: label={label}, prediction={prediction}; "
            "robustness queries require clean-correct inputs"
        )


def validate_parent_counterexample_replay(
    model: Any,
    image_flat: np.ndarray,
    *,
    label: int,
    input_coordinates: np.ndarray,
    num_steps: int,
    certificate_tolerance: float,
    counterexample: dict[str, Any],
) -> dict[str, Any]:
    """Reconstruct child evidence from stored values and replay it in the parent."""
    indices = np.asarray(input_coordinates, dtype=np.int64)
    if counterexample.get("construction_validated") is not True:
        raise ValueError("child evidence lacks construction validation")
    if counterexample.get("perturbed_input_coordinates") != [int(value) for value in indices]:
        raise ValueError("counterexample coordinates do not match the frozen query")
    real_values = np.asarray(counterexample["perturbed_coordinate_values"], dtype=np.float64)
    if len(real_values) != len(indices):
        raise ValueError("counterexample coordinate/value length mismatch")
    value_bounds = np.asarray(
        counterexample["perturbed_coordinate_value_bounds"], dtype=np.float64
    )
    if value_bounds.shape != (len(indices), 2):
        raise ValueError("counterexample coordinate bounds have the wrong shape")
    if np.any(real_values < value_bounds[:, 0]) or np.any(real_values > value_bounds[:, 1]):
        raise ValueError("counterexample real pre-cast value is outside its stored bounds")
    reconstructed_real = np.asarray(image_flat, dtype=np.float64).copy()
    reconstructed_real[indices] = real_values
    reconstructed = reconstructed_real.astype(np.float32)
    stored_float32 = np.asarray(
        counterexample["production_float32_coordinate_values"], dtype=np.float32
    )
    if not np.array_equal(reconstructed[indices], stored_float32):
        raise ValueError("reconstructed float32 coordinate values mismatch")
    if _input_vector_sha256(reconstructed) != counterexample["concrete_input_sha256"]:
        raise ValueError("reconstructed concrete input hash mismatch")
    latencies = latency_from_values(torch.from_numpy(reconstructed), num_steps).numpy()
    if [int(value) for value in latencies] != counterexample["encoded_latency_vector"]:
        raise ValueError("reconstructed encoded latency vector mismatch")
    if _latency_vector_sha256(latencies) != counterexample["encoded_latency_vector_sha256"]:
        raise ValueError("reconstructed encoded latency hash mismatch")
    scores, _, _ = model.simulate_with_patterns(
        spike_train_from_latencies(latencies, num_steps)
    )
    score_array = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(score_array)):
        raise ValueError("parent replay produced non-finite scores")
    stored_scores = np.asarray(counterexample["scores"], dtype=np.float64)
    if not np.array_equal(score_array, stored_scores):
        raise ValueError("parent replay scores differ from child evidence")
    competitor, margin = _strongest_competitor(score_array, label)
    if competitor != int(counterexample["violating_competitor"]):
        raise ValueError("parent replay violating competitor mismatch")
    if int(np.argmax(score_array)) != int(counterexample["argmax_prediction"]):
        raise ValueError("parent replay argmax prediction mismatch")
    if not math.isclose(
        margin,
        float(counterexample["true_vs_violating_margin"]),
        rel_tol=0.0,
        abs_tol=0.0,
    ):
        raise ValueError("parent replay margin mismatch")
    if margin > 0.0:
        raise ValueError("parent replay does not violate the frozen strict-margin property")
    expected_kind = "misclassification" if margin < 0.0 else "strict_margin_tie"
    if counterexample["violation_kind"] != expected_kind:
        raise ValueError("parent replay violation kind mismatch")
    return {
        "parent_replay_validated": True,
        "parent_replay_margin": float(margin),
        "parent_replay_input_sha256": _input_vector_sha256(reconstructed),
    }


def make_case_id(
    identity_fingerprints: dict[str, str],
    image_index: int,
    epsilon: float,
    input_coordinates: np.ndarray,
    verifier_config: dict[str, Any],
) -> str:
    return canonical_sha256(
        {
            "identity_fingerprints": identity_fingerprints,
            "dataset": "CIFAR-10-test",
            "image_index": image_index,
            "epsilon": epsilon,
            "input_coordinates": [int(value) for value in input_coordinates],
            "verifier_config": verifier_config,
        }
    )


def validate_resume_ledger(
    records: list[dict[str, Any]],
    *,
    run_contract: dict[str, Any],
    run_contract_sha256: str,
    expected_case_ids: set[str],
) -> None:
    if not records:
        return
    header = records[0]
    if header.get("record_type") != "run_header":
        raise ValueError("existing ledger does not begin with a run_header")
    if header.get("run_contract_sha256") != run_contract_sha256:
        raise ValueError("existing ledger run-contract hash mismatch")
    if header.get("run_contract") != run_contract:
        raise ValueError("existing ledger run contract differs from the current contract")
    for record in records[1:]:
        if record.get("record_type") != "case":
            raise ValueError("existing ledger contains an unsupported record type")
        if record.get("run_contract_sha256") != run_contract_sha256:
            raise ValueError("existing case has a different run-contract hash")
        if record.get("case_id") not in expected_case_ids:
            raise ValueError("existing ledger contains a case outside the frozen contract")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    image_group = parser.add_mutually_exclusive_group(required=True)
    image_group.add_argument("--image-indices", type=parse_int_list)
    image_group.add_argument("--image-indices-file", type=Path)
    coordinate_group = parser.add_mutually_exclusive_group()
    coordinate_group.add_argument("--input-coordinates", type=parse_int_list)
    coordinate_group.add_argument("--input-coordinates-file", type=Path)
    parser.add_argument("--epsilons", type=parse_float_list, required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--coordinate-seed", type=int, default=0)
    parser.add_argument("--non-background-threshold", type=float, default=0.0)
    parser.add_argument("--mode", choices=["adaptive", "full"], default="adaptive")
    parser.add_argument("--max-split-depth", type=int, default=None)
    parser.add_argument("--max-verifier-cases", type=int, default=10000)
    parser.add_argument("--max-concrete-cases", type=int, default=100000)
    parser.add_argument("--case-timeout-seconds", type=float, default=300.0)
    parser.add_argument("--certificate-tolerance", type=float, default=1e-9)
    parser.add_argument("--tight-bounds", action="store_true")
    parser.add_argument(
        "--split-strategy",
        choices=["selected", "influence", "choice-influence"],
        default="choice-influence",
    )
    parser.add_argument("--num-steps", type=int)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if args.k <= 0:
        raise ValueError("k must be positive")
    if args.max_split_depth is not None and args.max_split_depth < 0:
        raise ValueError("max_split_depth must be non-negative")
    if args.max_verifier_cases <= 0 or args.max_concrete_cases <= 0:
        raise ValueError("case limits must be positive")
    if args.case_timeout_seconds <= 0.0:
        raise ValueError("case_timeout_seconds must be positive")
    if not math.isfinite(args.certificate_tolerance) or args.certificate_tolerance < 0.0:
        raise ValueError("certificate_tolerance must be finite and non-negative")
    if args.threads <= 0:
        raise ValueError("threads must be positive")
    if len(set(args.epsilons)) != len(args.epsilons):
        raise ValueError("epsilons must be unique")


def main() -> int:
    args = parse_args()
    _validate_args(args)
    torch.set_num_threads(args.threads)
    model, model_config = load_checkpoint(args.checkpoint, args.num_steps)
    checkpoint_hash = sha256_file(args.checkpoint)
    num_steps = int(model_config["num_steps"])
    if num_steps < 2:
        raise ValueError("num_steps must be at least two")

    from torchvision import datasets, transforms

    dataset = datasets.CIFAR10(
        root=args.data_root, train=False, download=False, transform=transforms.ToTensor()
    )
    image_specification = _load_indices_argument(args.image_indices, args.image_indices_file)
    image_indices = [int(value) for value in image_specification]
    if len(set(image_indices)) != len(image_indices):
        raise ValueError("image indices must be unique")
    if any(index < 0 or index >= len(dataset) for index in image_indices):
        raise ValueError("image index outside CIFAR-10 test set")
    coordinate_specification = _load_indices_argument(
        args.input_coordinates, args.input_coordinates_file
    )
    split_depth = args.k if args.max_split_depth is None else args.max_split_depth
    verifier_config = {
        "mode": args.mode,
        "k": args.k,
        "perturbation_unit": "flattened_scalar_input_channel_coordinate",
        "num_steps": num_steps,
        "max_split_depth": split_depth,
        "max_verifier_cases": args.max_verifier_cases,
        "max_concrete_cases": args.max_concrete_cases,
        "case_timeout_seconds": args.case_timeout_seconds,
        "certificate_tolerance": args.certificate_tolerance,
        "torch_threads": args.threads,
        "tight_bounds": args.tight_bounds,
        "split_strategy": args.split_strategy,
        "decision_backend": "corrected_concrete_float32_enumeration_only",
        "adaptive_role": "diagnostic_only_until_legacy_choice_set_is_repaired",
    }

    prepared_queries = []
    for image_index in image_indices:
        image, raw_label = dataset[image_index]
        label = int(raw_label)
        image_flat = image.reshape(-1).numpy().astype(np.float64)
        input_coordinates, selection = resolve_input_coordinates(
            coordinate_specification,
            image_flat,
            image_index=image_index,
            k=args.k,
            coordinate_seed=args.coordinate_seed,
            threshold=args.non_background_threshold,
        )
        clean_prediction, clean_scores = _clean_prediction(model, image_flat, num_steps)
        require_clean_correct(image_index, label, clean_prediction)
        prepared_queries.append(
            {
                "image_index": image_index,
                "label": label,
                "image_flat": image_flat,
                "input_coordinates": input_coordinates,
                "coordinate_selection": selection,
                "clean_prediction": clean_prediction,
                "clean_scores": clean_scores,
            }
        )

    dataset_fingerprint = fingerprint_cifar10_test(dataset)
    code_fingerprints = {
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "legacy_verifier_sha256": sha256_file(
            Path(__file__).resolve().with_name("ftf_mlp_benchmark.py")
        ),
    }
    property_specification = {
        "name": "strict_true_label_class_margin",
        "formula": "score[true_label] - max(score[competitor]) > 0",
        "certificate_tolerance_tau": args.certificate_tolerance,
        "certificate_acceptance_rule": "complete-enumeration minimum margin > tau",
        "violation_rule": "concrete margin <= 0",
        "indeterminate_rule": "0 < complete-enumeration minimum margin <= tau gives U",
        "nonfinite_rule": "U",
        "decision_rule": "corrected complete concrete float32 latency-cell enumeration",
    }
    property_fingerprint = canonical_sha256(property_specification)
    identity_fingerprints = {
        "checkpoint_sha256": checkpoint_hash,
        "dataset_sha256": dataset_fingerprint,
        "runner_sha256": code_fingerprints["runner_sha256"],
        "legacy_verifier_sha256": code_fingerprints["legacy_verifier_sha256"],
        "property_sha256": property_fingerprint,
    }
    expected_case_ids = {
        make_case_id(
            identity_fingerprints,
            query["image_index"],
            epsilon,
            query["input_coordinates"],
            verifier_config,
        )
        for query in prepared_queries
        for epsilon in args.epsilons
    }
    run_contract = {
        "schema_version": 3,
        "identity_fingerprints": identity_fingerprints,
        "property": property_specification,
        "model_config": model_config,
        "dataset": "CIFAR-10-test",
        "image_indices": image_indices,
        "epsilons": [float(value) for value in args.epsilons],
        "coordinate_seed": args.coordinate_seed,
        "coordinate_source": (
            "explicit" if coordinate_specification is not None else "uniform_non_background"
        ),
        "non_background_threshold": args.non_background_threshold,
        "resolved_input_coordinates": {
            str(query["image_index"]): [
                int(value) for value in query["input_coordinates"]
            ]
            for query in prepared_queries
        },
        "verifier_config": verifier_config,
        "environment": {
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "python_version": sys.version,
        },
        "expected_case_ids": sorted(expected_case_ids),
    }
    run_contract_sha256 = canonical_sha256(run_contract)

    existing = read_jsonl(args.ledger)
    validate_resume_ledger(
        existing,
        run_contract=run_contract,
        run_contract_sha256=run_contract_sha256,
        expected_case_ids=expected_case_ids,
    )
    completed = {
        record["case_id"]
        for record in existing
        if record.get("record_type") == "case" and "case_id" in record
    }
    if not existing:
        append_jsonl(
            args.ledger,
            {
                "record_type": "run_header",
                "schema_version": 3,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "checkpoint_path": str(args.checkpoint.resolve()),
                "checkpoint_sha256": checkpoint_hash,
                "model_config": model_config,
                "image_indices": image_indices,
                "epsilons": args.epsilons,
                "coordinate_seed": args.coordinate_seed,
                "input_coordinate_source": (
                    "explicit"
                    if coordinate_specification is not None
                    else "uniform_non_background"
                ),
                "coordinate_semantics": (
                    "k flattened scalar input/channel coordinates; not k spatial RGB locations"
                ),
                "verifier_config": verifier_config,
                "run_contract": run_contract,
                "run_contract_sha256": run_contract_sha256,
            },
        )

    for query in prepared_queries:
        image_index = query["image_index"]
        label = query["label"]
        image_flat = query["image_flat"]
        input_coordinates = query["input_coordinates"]
        for epsilon in args.epsilons:
            case_id = make_case_id(
                identity_fingerprints,
                image_index,
                epsilon,
                input_coordinates,
                verifier_config,
            )
            if case_id in completed:
                continue
            started = time.perf_counter()
            outcome = verify_case_hard_bounded(
                model,
                image_flat,
                label=label,
                epsilon=epsilon,
                input_coordinates=input_coordinates,
                num_steps=num_steps,
                mode=args.mode,
                max_split_depth=split_depth,
                max_verifier_cases=args.max_verifier_cases,
                max_concrete_cases=args.max_concrete_cases,
                tight_bounds=args.tight_bounds,
                split_strategy=args.split_strategy,
                timeout_seconds=args.case_timeout_seconds,
                certificate_tolerance=args.certificate_tolerance,
            )
            if outcome["status"] == "NR":
                outcome["counterexample"].update(
                    validate_parent_counterexample_replay(
                        model,
                        image_flat,
                        label=label,
                        input_coordinates=input_coordinates,
                        num_steps=num_steps,
                        certificate_tolerance=args.certificate_tolerance,
                        counterexample=outcome["counterexample"],
                    )
                )
            record = {
                "record_type": "case",
                "schema_version": 3,
                "case_id": case_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "checkpoint_sha256": checkpoint_hash,
                "dataset_sha256": dataset_fingerprint,
                "code_fingerprints": code_fingerprints,
                "property_sha256": property_fingerprint,
                "run_contract_sha256": run_contract_sha256,
                "dataset": "CIFAR-10-test",
                "image_index": image_index,
                "label": label,
                "clean_prediction": query["clean_prediction"],
                "clean_correct": True,
                "clean_scores": query["clean_scores"],
                "epsilon": float(epsilon),
                "k": args.k,
                "perturbation_unit": "flattened_scalar_input_channel_coordinate",
                "input_coordinates": [int(value) for value in input_coordinates],
                "coordinate_values": [
                    float(image_flat[index]) for index in input_coordinates
                ],
                "coordinate_selection": query["coordinate_selection"],
                "verifier_config": verifier_config,
                "runtime_seconds": time.perf_counter() - started,
                **outcome,
            }
            if record["status"] == "NR" and record.get("counterexample") is None:
                raise AssertionError("NR requires a concrete counterexample")
            if record["status"] == "C":
                certificate = record.get("certificate")
                if (
                    certificate is None
                    or certificate["joint_margin_lower_bound"]
                    <= args.certificate_tolerance
                ):
                    raise AssertionError("C requires a positive joint-margin certificate")
            append_jsonl(args.ledger, record)
            completed.add(case_id)
            print(json.dumps(record, sort_keys=True, allow_nan=False), flush=True)

    all_records = read_jsonl(args.ledger)
    summary = summarize_records(all_records, expected_case_ids=expected_case_ids)
    summary.update(
        {
            "checkpoint_sha256": checkpoint_hash,
            "identity_fingerprints": identity_fingerprints,
            "run_contract_sha256": run_contract_sha256,
            "expected_case_ids": sorted(expected_case_ids),
            "ledger_path": str(args.ledger.resolve()),
            "ledger_sha256": sha256_file(args.ledger),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    write_json_atomic(args.summary, summary)
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
