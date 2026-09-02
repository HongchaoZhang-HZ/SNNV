"""Merge retained rebuttal result files into one canonical artifact.

Each input file is a JSON object ``{"meta": {...}, "records": [...]}``. Every
record is identified by the canonical key ``(setting, eps, sample_id,
pixel_seed)`` and carries one optional block per method (``adaptive``,
``full_depth``, ``dcs``). A method block is either ``null`` (the method was not
executed for that query) or an object with:

* ``conclusion`` — the retained authoritative outcome, one of ``certified``,
  ``not_robust``, ``unknown``. The alias ``status`` is also accepted; if both
  are present they must agree, otherwise the merge fails loudly.
* ``timed_out`` — optional bool (default ``false``); a true timeout must carry
  an ``unknown`` conclusion because a timed-out run proves nothing. It is
  reported as a separate ``n_timed_out`` count, never folded into the
  conclusion counts.
* ``time_sec`` — the retained actual wall time (non-negative). The aliases
  ``wall_time_s`` and ``runtime_s`` are also accepted; simultaneously present
  values must agree, otherwise the merge fails loudly.

Method blocks are preserved verbatim in the canonical records.

Merge policy: the first input is the base; later inputs have higher
precedence, but only their **non-null** method blocks replace the matching
base block. All non-method (identity/config) fields of records sharing a
canonical key must agree exactly, otherwise the merge fails loudly. Records
whose key appears only in a later file are added to the union. Every selected
method block keeps the source path and SHA-256 of the file it came from, plus
the list of sources it superseded. No verdict is ever inferred across methods
and missing/null blocks are never imputed.

Usage (paths must always be explicit)::

    uv run python experiments/aggregate_rebuttal_results.py \
        base.json patch1.json patch2.json \
        --output canonical.json [--cap-seconds 3600]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from dataclasses import dataclass
from pathlib import Path

SCHEMA = "rebuttal_canonical_merge_v1"
CANONICAL_KEY_FIELDS = ("setting", "eps", "sample_id", "pixel_seed")
METHOD_FIELDS = ("adaptive", "full_depth", "dcs")
ALLOWED_CONCLUSIONS = ("certified", "not_robust", "unknown")
# First entry of each alias tuple is the retained authoritative field name.
OUTCOME_KEYS = ("conclusion", "status")
WALL_TIME_KEYS = ("time_sec", "wall_time_s", "runtime_s")
RESERVED_RECORD_FIELDS = ("provenance",)


class MergeError(ValueError):
    """Raised whenever the inputs violate the canonical merge contract."""


@dataclass(frozen=True)
class Source:
    """Immutable identity of one input file."""

    path: str
    sha256: str

    def to_json(self) -> dict:
        return {"source_path": self.path, "source_sha256": self.sha256}


@dataclass(frozen=True)
class MethodProvenance:
    """Immutable provenance for one selected method block."""

    source: Source
    superseded: tuple[Source, ...] = ()

    def to_json(self) -> dict:
        return {
            "source_path": self.source.path,
            "source_sha256": self.source.sha256,
            "superseded": [s.to_json() for s in self.superseded],
        }


def _is_real_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def canonical_key(record: dict, context: str) -> tuple[str, float, int, int]:
    """Normalize the canonical key of ``record``; fail loudly if malformed."""
    missing = [f for f in CANONICAL_KEY_FIELDS if f not in record]
    if missing:
        raise MergeError(f"{context}: missing canonical key field(s) {missing}")
    setting = record["setting"]
    if not isinstance(setting, str) or not setting:
        raise MergeError(f"{context}: 'setting' must be a non-empty string, got {setting!r}")
    eps = record["eps"]
    if not _is_real_number(eps):
        raise MergeError(f"{context}: 'eps' must be a number, got {eps!r}")
    key_ints = []
    for field in ("sample_id", "pixel_seed"):
        value = record[field]
        if not isinstance(value, int) or isinstance(value, bool):
            raise MergeError(f"{context}: {field!r} must be an integer, got {value!r}")
        key_ints.append(value)
    return (setting, float(eps), key_ints[0], key_ints[1])


def block_outcome(block: dict) -> str:
    """Resolve the outcome, preferring the retained ``conclusion`` field."""
    for key in OUTCOME_KEYS:
        if block.get(key) is not None:
            return block[key]
    raise MergeError(f"method block {block!r} carries no outcome field")


def block_wall_time(block: dict) -> float | None:
    """Return the recorded actual wall time (retained ``time_sec`` first)."""
    for key in WALL_TIME_KEYS:
        if block.get(key) is not None:
            return float(block[key])
    return None


def validate_method_block(block, method: str, context: str) -> None:
    """Validate one non-null method block; fail loudly on contradictions."""
    if not isinstance(block, dict):
        raise MergeError(f"{context}: method {method!r} must be null or an object, got {block!r}")
    outcomes = {key: block[key] for key in OUTCOME_KEYS if block.get(key) is not None}
    if not outcomes:
        raise MergeError(
            f"{context}: method {method!r} has no outcome field; expected "
            f"'conclusion' (retained) or its alias 'status'"
        )
    if len(set(outcomes.values())) > 1:
        raise MergeError(
            f"{context}: method {method!r} has conflicting outcome fields {outcomes!r}"
        )
    outcome = next(iter(outcomes.values()))
    if outcome not in ALLOWED_CONCLUSIONS:
        raise MergeError(
            f"{context}: method {method!r} has outcome {outcome!r}; "
            f"allowed conclusions are {list(ALLOWED_CONCLUSIONS)}"
        )
    timed_out = block.get("timed_out", False)
    if not isinstance(timed_out, bool):
        raise MergeError(f"{context}: method {method!r} 'timed_out' must be a bool, got {timed_out!r}")
    if timed_out and outcome != "unknown":
        raise MergeError(
            f"{context}: method {method!r} claims timed_out=true with outcome {outcome!r}; "
            "a true timeout cannot carry a verdict"
        )
    times = {}
    for key in WALL_TIME_KEYS:
        value = block.get(key)
        if value is None:
            continue
        if not _is_real_number(value) or value < 0:
            raise MergeError(
                f"{context}: method {method!r} {key!r} must be a non-negative number, got {value!r}"
            )
        times[key] = value
    if len(times) > 1 and len({float(value) for value in times.values()}) > 1:
        raise MergeError(
            f"{context}: method {method!r} has conflicting wall-time fields {times!r}"
        )


def classify_outcome(block: dict | None) -> str:
    """Conclusion-based outcome: missing, certified, not_robust, or unknown."""
    if block is None:
        return "missing"
    return block_outcome(block)


def load_result_file(path: str | Path) -> dict:
    """Load one ``{meta, records[]}`` file and hash its raw bytes."""
    path = Path(path)
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise MergeError(f"{path}: not valid JSON ({exc})") from exc
    if not isinstance(data, dict) or "meta" not in data or "records" not in data:
        raise MergeError(f"{path}: expected an object with 'meta' and 'records'")
    if not isinstance(data["records"], list):
        raise MergeError(f"{path}: 'records' must be an array")
    return {
        "path": str(path),
        "sha256": sha256,
        "meta": data["meta"],
        "records": data["records"],
    }


def merge_result_files(loaded_files: list[dict]) -> dict:
    """Merge loaded files method-block-wise by canonical key.

    Returns ``{key: {"identity": dict, "methods": dict, "provenance": dict}}``.
    """
    if not loaded_files:
        raise MergeError("at least one input file is required")
    merged: dict = {}
    for loaded in loaded_files:
        source = Source(loaded["path"], loaded["sha256"])
        seen_in_file: set = set()
        for index, record in enumerate(loaded["records"]):
            context = f"{loaded['path']} records[{index}]"
            if not isinstance(record, dict):
                raise MergeError(f"{context}: record must be an object, got {record!r}")
            key = canonical_key(record, context)
            if key in seen_in_file:
                raise MergeError(
                    f"{loaded['path']}: duplicate canonical key {key!r} within one file"
                )
            seen_in_file.add(key)
            for reserved in RESERVED_RECORD_FIELDS:
                if reserved in record:
                    raise MergeError(f"{context}: field {reserved!r} is reserved for the merger")
            methods = {m: record.get(m) for m in METHOD_FIELDS}
            for method, block in methods.items():
                if block is not None:
                    validate_method_block(block, method, context)
            identity = {k: v for k, v in record.items() if k not in METHOD_FIELDS}

            if key not in merged:
                merged[key] = {
                    "identity": identity,
                    "methods": methods,
                    "provenance": {
                        m: (MethodProvenance(source) if methods[m] is not None else None)
                        for m in METHOD_FIELDS
                    },
                }
                continue

            entry = merged[key]
            if entry["identity"] != identity:
                differing = sorted(
                    field
                    for field in set(entry["identity"]) | set(identity)
                    if entry["identity"].get(field, "<absent>") != identity.get(field, "<absent>")
                )
                raise MergeError(
                    f"{context}: identity/config fields {differing} disagree with an "
                    f"earlier record for canonical key {key!r}"
                )
            for method, block in methods.items():
                if block is None:
                    continue
                previous = entry["provenance"][method]
                superseded = () if previous is None else previous.superseded + (previous.source,)
                entry["methods"][method] = block
                entry["provenance"][method] = MethodProvenance(source, superseded)
    return merged


def _time_stats(times: list[float], n_missing_time: int) -> dict:
    if not times:
        return {
            "n_with_time": 0,
            "n_missing_time": n_missing_time,
            "total_s": None,
            "mean_s": None,
            "median_s": None,
            "min_s": None,
            "max_s": None,
        }
    return {
        "n_with_time": len(times),
        "n_missing_time": n_missing_time,
        "total_s": sum(times),
        "mean_s": sum(times) / len(times),
        "median_s": statistics.median(times),
        "min_s": min(times),
        "max_s": max(times),
    }


def summarize_methods(merged: dict, cap_seconds: float | None = None) -> dict:
    """Per-method conclusion counts plus actual (and optionally clipped) times.

    ``counts`` follows the authoritative conclusion and is mutually exclusive;
    true ``timed_out`` flags are reported separately as ``n_timed_out``.
    """
    per_method = {}
    for method in METHOD_FIELDS:
        counts = {"missing": 0, "certified": 0, "not_robust": 0, "unknown": 0}
        n_timed_out = 0
        times: list[float] = []
        n_missing_time = 0
        for entry in merged.values():
            block = entry["methods"][method]
            counts[classify_outcome(block)] += 1
            if block is None:
                continue
            if block.get("timed_out", False):
                n_timed_out += 1
            wall_time = block_wall_time(block)
            if wall_time is None:
                n_missing_time += 1
            else:
                times.append(wall_time)
        summary = {
            "counts": counts,
            "n_timed_out": n_timed_out,
            "wall_time_actual": _time_stats(times, n_missing_time),
        }
        if cap_seconds is not None:
            clipped = [min(t, cap_seconds) for t in times]
            summary["wall_time_clipped"] = {
                "cap_seconds": cap_seconds,
                "n_clipped": sum(1 for t in times if t > cap_seconds),
                **_time_stats(clipped, n_missing_time),
            }
        per_method[method] = summary
    return per_method


def _sorted_entries(merged: dict) -> list[tuple[tuple, dict]]:
    return sorted(merged.items(), key=lambda item: item[0])


def build_payload(loaded_files: list[dict], merged: dict,
                  cap_seconds: float | None = None) -> dict:
    """Assemble the canonical artifact (deterministic given the same inputs)."""
    records = []
    for _, entry in _sorted_entries(merged):
        record = dict(entry["identity"])
        for method in METHOD_FIELDS:
            record[method] = entry["methods"][method]
        record["provenance"] = {
            method: (prov.to_json() if prov is not None else None)
            for method, prov in entry["provenance"].items()
        }
        records.append(record)
    return {
        "schema": SCHEMA,
        "merge_policy": {
            "canonical_key": list(CANONICAL_KEY_FIELDS),
            "method_fields": list(METHOD_FIELDS),
            "precedence": (
                "first input is the base; later inputs supersede earlier ones "
                "method-block-by-method-block, and only non-null method blocks replace"
            ),
            "identity": (
                "all non-method record fields must agree exactly across inputs "
                "for the same canonical key; the union of keys is kept"
            ),
            "null_methods": (
                "null/absent method blocks stay missing; results are never "
                "imputed or inferred from another method"
            ),
            "outcomes": (
                "the retained 'conclusion' field is authoritative; the alias "
                "'status' is accepted only when it agrees, and counts report "
                "conclusions with true timed_out flags counted separately as "
                "n_timed_out; method blocks are preserved verbatim"
            ),
            "times": (
                "actual wall time is the retained 'time_sec' field (aliases "
                "wall_time_s/runtime_s must agree when present); "
                "wall_time_actual always reports recorded wall times; "
                "wall_time_clipped is added only when --cap-seconds is given "
                "and never replaces actual times"
            ),
        },
        "inputs": [
            {
                "path": loaded["path"],
                "sha256": loaded["sha256"],
                "n_records": len(loaded["records"]),
                "meta": loaded["meta"],
            }
            for loaded in loaded_files
        ],
        "cap_seconds": cap_seconds,
        "n_queries": len(records),
        "summary": {"per_method": summarize_methods(merged, cap_seconds)},
        "records": records,
    }


def serialize_payload(payload: dict) -> str:
    """Deterministic JSON serialization (sorted keys, fixed layout)."""
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Merge {meta, records[]} rebuttal result files into one canonical "
            "artifact keyed by (setting, eps, sample_id, pixel_seed)."
        )
    )
    parser.add_argument(
        "inputs", nargs="+",
        help="Explicit input file paths in precedence order; the first is the base.",
    )
    parser.add_argument(
        "--output", required=True,
        help="Explicit path of the canonical JSON artifact to write.",
    )
    parser.add_argument(
        "--cap-seconds", type=float, default=None,
        help="Optional cap for the separate clipped-time summary; "
             "actual times are always reported unmodified.",
    )
    args = parser.parse_args(argv)
    if args.cap_seconds is not None and args.cap_seconds <= 0:
        parser.error("--cap-seconds must be positive")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        loaded_files = [load_result_file(path) for path in args.inputs]
        merged = merge_result_files(loaded_files)
        payload = build_payload(loaded_files, merged, args.cap_seconds)
    except MergeError as exc:
        raise SystemExit(f"error: {exc}") from exc
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(serialize_payload(payload))
    print(f"wrote {output} ({payload['n_queries']} queries from {len(loaded_files)} inputs)")


if __name__ == "__main__":
    main()
