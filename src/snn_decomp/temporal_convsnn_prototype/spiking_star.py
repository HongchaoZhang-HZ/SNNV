from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .firing_time_pattern import FiringTimePattern
from .fixed_pattern_star import (
    FixedIFPatternStarRegion,
    refine_star_to_fixed_if_pattern,
)


@dataclass(frozen=True)
class PatternConditionedAffineMap:
    """
    Affine map associated with one fixed firing-time pattern.
    """

    pattern: FiringTimePattern
    matrix: np.ndarray
    bias: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, FiringTimePattern):
            raise TypeError("pattern must be a FiringTimePattern")

        matrix = np.asarray(self.matrix, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError("matrix must be 2D")
        object.__setattr__(self, "matrix", matrix)

        if self.bias is not None:
            bias = np.asarray(self.bias, dtype=np.float64)
            if bias.shape != (matrix.shape[0],):
                raise ValueError(f"bias shape must be ({matrix.shape[0]},)")
            object.__setattr__(self, "bias", bias)

    def apply(self, input_star):
        return input_star.affine_map(self.matrix, self.bias)


@dataclass(frozen=True)
class SpikingStarSet:
    """
    Paper-style spiking star set for the temporal ConvSNN prototype.

    This wraps a conventional Star input region with a finite set of reachable
    spike-once firing-time patterns, corresponding to `<c, V, P, Sigma>`.
    """

    input_star: object
    patterns: tuple[FiringTimePattern, ...]
    pattern_regions: tuple[FixedIFPatternStarRegion, ...] | None = None

    def __post_init__(self) -> None:
        _validate_star_like(self.input_star)
        patterns = tuple(self.patterns)
        if len(patterns) == 0:
            raise ValueError("patterns must contain at least one firing-time pattern")
        if not all(isinstance(pattern, FiringTimePattern) for pattern in patterns):
            raise TypeError("patterns must contain only FiringTimePattern instances")

        time_horizon = patterns[0].time_horizon
        if any(pattern.time_horizon != time_horizon for pattern in patterns):
            raise ValueError("all patterns must share the same time_horizon")

        object.__setattr__(self, "patterns", patterns)

        if self.pattern_regions is None:
            return

        regions = tuple(self.pattern_regions)
        if len(regions) != len(patterns):
            raise ValueError("pattern_regions length must match patterns length")
        for pattern, region in zip(patterns, regions):
            if not isinstance(region, FixedIFPatternStarRegion):
                raise TypeError("pattern_regions must contain FixedIFPatternStarRegion instances")
            _validate_star_like(region.refined_star)
            if not _same_pattern(pattern, region.pattern):
                raise ValueError("region pattern mismatch")

        object.__setattr__(self, "pattern_regions", regions)

    @classmethod
    def from_pattern_regions(
        cls,
        *,
        input_star: object,
        pattern_regions: tuple[FixedIFPatternStarRegion, ...],
    ) -> "SpikingStarSet":
        regions = tuple(pattern_regions)
        return cls(
            input_star=input_star,
            patterns=tuple(region.pattern for region in regions),
            pattern_regions=regions,
        )

    @classmethod
    def from_fixed_if_patterns(
        cls,
        *,
        input_star: object,
        current_stars: tuple[object, ...],
        patterns: tuple[FiringTimePattern, ...],
        threshold: float = 1.0,
        off_epsilon: float = 0.0,
    ) -> "SpikingStarSet":
        pattern_tuple = tuple(patterns)
        regions = tuple(
            refine_star_to_fixed_if_pattern(
                base_star=input_star,
                current_stars=tuple(current_stars),
                pattern=pattern,
                threshold=threshold,
                off_epsilon=off_epsilon,
            )
            for pattern in pattern_tuple
        )
        return cls(
            input_star=input_star,
            patterns=pattern_tuple,
            pattern_regions=regions,
        )

    @property
    def center(self) -> np.ndarray:
        return self.input_star.V[:, 0]

    @property
    def basis_matrix(self) -> np.ndarray:
        return self.input_star.V[:, 1:]

    @property
    def predicate_matrix(self) -> np.ndarray:
        return self.input_star.C

    @property
    def predicate_bounds(self) -> np.ndarray:
        return self.input_star.d

    @property
    def time_horizon(self) -> int:
        return self.patterns[0].time_horizon

    @property
    def num_patterns(self) -> int:
        return len(self.patterns)

    def exact_affine_images(
        self,
        pattern_maps: tuple[PatternConditionedAffineMap, ...],
    ) -> tuple[object, ...]:
        """
        Apply one exact affine image per fixed reachable pattern.
        """

        maps = tuple(pattern_maps)
        if len(maps) != len(self.patterns):
            raise ValueError("pattern_maps length must match the number of patterns")

        outputs = []
        for idx, (expected_pattern, affine_map) in enumerate(zip(self.patterns, maps)):
            if not _same_pattern(expected_pattern, affine_map.pattern):
                raise ValueError("pattern mismatch between SpikingStarSet and affine map")
            source_star = self._star_for_pattern_index(idx)
            outputs.append(affine_map.apply(source_star))

        return tuple(outputs)

    def _star_for_pattern_index(self, index: int) -> object:
        if self.pattern_regions is None:
            return self.input_star
        return self.pattern_regions[index].refined_star


def _same_pattern(left: FiringTimePattern, right: FiringTimePattern) -> bool:
    return (
        left.time_horizon == right.time_horizon
        and left.shape == right.shape
        and bool((left.firing_times == right.firing_times).all())
    )


def _validate_star_like(value: object) -> None:
    for attr in ("V", "C", "d", "affine_map"):
        if not hasattr(value, attr):
            raise TypeError(f"input_star must provide {attr}")
