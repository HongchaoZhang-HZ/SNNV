from __future__ import annotations

from time import perf_counter

from .pattern_enumeration import Prefilter
from .semantics_exact import (
    propagate_exact_conv2d_layer,
    propagate_exact_if_layer,
    propagate_exact_linear_layer,
)
from .specs import TemporalConvSNNSpec
from .spiking_star import SpikingStarSet
from .state_exact import (
    ExactLayerExecutionStats,
    ExactSpikingStarState,
    initialize_exact_spiking_star_state,
)


def propagate_temporal_convsnn_spiking_stars(
    spec: TemporalConvSNNSpec,
    input_spiking_star: SpikingStarSet,
    prefilter: Prefilter = "box_sound",
) -> ExactSpikingStarState:
    state = initialize_exact_spiking_star_state(spec, input_spiking_star)
    current = input_spiking_star
    pending_currents_by_pattern: tuple[tuple[object, ...], ...] | None = None

    for layer in spec.layers:
        input_branch_count = current.num_patterns
        layer_start = perf_counter()
        execution_stats: ExactLayerExecutionStats | None = None

        if layer.kind == "conv2d":
            result = propagate_exact_conv2d_layer(current, layer)
            current = result.output_set
            pending_currents_by_pattern = result.time_slices
        elif layer.kind == "if":
            if pending_currents_by_pattern is None:
                raise ValueError("IF layer requires exact current stars from a preceding affine layer")
            result = propagate_exact_if_layer(
                spiking_star=current,
                current_stars_by_pattern=pending_currents_by_pattern,
                layer_shape=layer.output_shape,
                time_horizon=spec.time_horizon,
                threshold=layer.threshold,
                prefilter=prefilter,
            )
            current = result.output_set
            pending_currents_by_pattern = None
            execution_stats = ExactLayerExecutionStats(
                input_branch_count=input_branch_count,
                output_branch_count=current.num_patterns,
                runtime_ms=0.0,
                candidate_pattern_count=result.stats.total_candidate_pattern_count,
                surviving_pattern_count=result.stats.total_surviving_pattern_count,
                enumeration_ms=result.stats.enumeration_ms,
                refinement_ms=result.stats.refinement_ms,
                lp_node_count=result.stats.total_lp_node_count,
                pruned_node_count=result.stats.total_pruned_node_count,
            )
        elif layer.kind == "linear":
            result = propagate_exact_linear_layer(current, layer)
            current = result.output_set
            pending_currents_by_pattern = result.time_slices
        else:
            raise ValueError(f"Unsupported layer kind in exact pipeline: {layer.kind}")

        runtime_ms = (perf_counter() - layer_start) * 1000.0
        if execution_stats is None:
            execution_stats = ExactLayerExecutionStats(
                input_branch_count=input_branch_count,
                output_branch_count=current.num_patterns,
                runtime_ms=runtime_ms,
            )
        else:
            execution_stats = ExactLayerExecutionStats(
                input_branch_count=execution_stats.input_branch_count,
                output_branch_count=execution_stats.output_branch_count,
                runtime_ms=runtime_ms,
                candidate_pattern_count=execution_stats.candidate_pattern_count,
                surviving_pattern_count=execution_stats.surviving_pattern_count,
                enumeration_ms=execution_stats.enumeration_ms,
                refinement_ms=execution_stats.refinement_ms,
                lp_node_count=execution_stats.lp_node_count,
                pruned_node_count=execution_stats.pruned_node_count,
            )

        state = state.append(
            layer_name=layer.name,
            layer_kind=layer.kind,
            spiking_star_set=current,
            execution_stats=execution_stats,
        )

    return state


def summarize_exact_spiking_star_trace(
    state: ExactSpikingStarState,
) -> tuple[dict[str, object], ...]:
    return tuple(
        {
            "layer_name": layer.layer_name,
            "layer_kind": layer.layer_kind,
            "branch_count": layer.spiking_star_set.num_patterns,
            "input_branch_count": (
                None if layer.execution_stats is None else layer.execution_stats.input_branch_count
            ),
            "output_branch_count": (
                None if layer.execution_stats is None else layer.execution_stats.output_branch_count
            ),
            "runtime_ms": None if layer.execution_stats is None else layer.execution_stats.runtime_ms,
            "candidate_pattern_count": (
                None if layer.execution_stats is None else layer.execution_stats.candidate_pattern_count
            ),
            "surviving_pattern_count": (
                None if layer.execution_stats is None else layer.execution_stats.surviving_pattern_count
            ),
            "enumeration_ms": None if layer.execution_stats is None else layer.execution_stats.enumeration_ms,
            "refinement_ms": None if layer.execution_stats is None else layer.execution_stats.refinement_ms,
            "lp_node_count": None if layer.execution_stats is None else layer.execution_stats.lp_node_count,
            "pruned_node_count": (
                None if layer.execution_stats is None else layer.execution_stats.pruned_node_count
            ),
            "pattern_time_horizon": layer.spiking_star_set.time_horizon,
        }
        for layer in state.layer_sets
    )
