from __future__ import annotations

from dataclasses import dataclass

from .input_constraints import EncodedTemporalInputSet, enumerate_encoded_input_case_bounds
from .pipeline import propagate_temporal_convsnn_bounds
from .properties import certify_earliest_spike_target
from .specs import TemporalConvSNNSpec


@dataclass(frozen=True)
class CaseSplitVerificationResult:
    """
    Result of exact input-level case-split verification for one target class.
    """

    branch_count: int
    branch_certified: tuple[bool, ...]
    certified: bool


def verify_case_split_earliest_spike_target(
    *,
    spec: TemporalConvSNNSpec,
    encoded_input: EncodedTemporalInputSet,
    target_class: int,
    encoding_config=None,
    threshold: float = 1.0,
    max_cases: int | None = 64,
) -> CaseSplitVerificationResult:
    """
    Verify the earliest-spike target property across all exact input branches.

    This keeps the current propagation rules unchanged and only tightens the
    input abstraction by enumerating exact TTFS one-hot cases for ambiguous
    feasible spike-time pixels.
    """

    branch_bounds = enumerate_encoded_input_case_bounds(
        encoded_input,
        encoding_config,
        max_cases=max_cases,
    )

    branch_results = []
    for bounds in branch_bounds:
        propagated = propagate_temporal_convsnn_bounds(spec, bounds)
        final_bounds = propagated.layer_bounds[-1].bounds
        certified = bool(
            certify_earliest_spike_target(
                final_bounds,
                target_class=target_class,
                threshold=threshold,
            ).item()
        )
        branch_results.append(certified)

    return CaseSplitVerificationResult(
        branch_count=len(branch_bounds),
        branch_certified=tuple(branch_results),
        certified=all(branch_results),
    )
