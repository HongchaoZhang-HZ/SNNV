from __future__ import annotations

from dataclasses import dataclass

from .specs import TemporalConvSNNSpec
from .spiking_star import SpikingStarSet


@dataclass(frozen=True)
class ExactLayerExecutionStats:
    input_branch_count: int
    output_branch_count: int
    runtime_ms: float
    candidate_pattern_count: int | None = None
    surviving_pattern_count: int | None = None
    enumeration_ms: float | None = None
    refinement_ms: float | None = None
    lp_node_count: int | None = None
    pruned_node_count: int | None = None


@dataclass(frozen=True)
class LayerSpikingStarSet:
    layer_name: str
    layer_kind: str
    spiking_star_set: SpikingStarSet
    execution_stats: ExactLayerExecutionStats | None = None


@dataclass(frozen=True)
class ExactSpikingStarState:
    spec: TemporalConvSNNSpec
    input_spiking_star: SpikingStarSet
    layer_sets: tuple[LayerSpikingStarSet, ...]

    def append(
        self,
        *,
        layer_name: str,
        layer_kind: str,
        spiking_star_set: SpikingStarSet,
        execution_stats: ExactLayerExecutionStats | None = None,
    ) -> "ExactSpikingStarState":
        return ExactSpikingStarState(
            spec=self.spec,
            input_spiking_star=self.input_spiking_star,
            layer_sets=(
                *self.layer_sets,
                LayerSpikingStarSet(
                    layer_name=layer_name,
                    layer_kind=layer_kind,
                    spiking_star_set=spiking_star_set,
                    execution_stats=execution_stats,
                ),
            ),
        )


def initialize_exact_spiking_star_state(
    spec: TemporalConvSNNSpec,
    input_spiking_star: SpikingStarSet,
) -> ExactSpikingStarState:
    return ExactSpikingStarState(
        spec=spec,
        input_spiking_star=input_spiking_star,
        layer_sets=(),
    )
