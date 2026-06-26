from __future__ import annotations

import importlib.util
import numpy as np
from pathlib import Path
import torch

from .firing_time_pattern import FiringTimePattern
from .input_constraints import (
    EncodedTemporalInputSet,
    compile_encoded_input_to_temporal_bounds,
)
from .spiking_star import SpikingStarSet
from .state import TemporalBounds

_STAR_MODULE_SPEC = importlib.util.spec_from_file_location(
    "temporal_convsnn_prototype_input_star_module",
    Path(__file__).resolve().parents[1] / "sets" / "star.py",
)
_STAR_MODULE = importlib.util.module_from_spec(_STAR_MODULE_SPEC)
_STAR_MODULE_SPEC.loader.exec_module(_STAR_MODULE)
Star = _STAR_MODULE.Star


def compile_temporal_bounds_to_input_star(bounds: TemporalBounds) -> Star:
    _validate_temporal_input_bounds(bounds)
    lower = _flatten_time_major(bounds.lower[0])
    upper = _flatten_time_major(bounds.upper[0])
    if np.allclose(lower, upper):
        return Star(
            V=lower.reshape(-1, 1),
            C=np.zeros((0, 0), dtype=np.float64),
            d=np.zeros((0,), dtype=np.float64),
            pred_lb=np.zeros((0,), dtype=np.float64),
            pred_ub=np.zeros((0,), dtype=np.float64),
            state_lb=lower.copy(),
            state_ub=upper.copy(),
        )
    return Star.from_bounds(lb=lower, ub=upper)


def compile_temporal_bounds_to_input_spiking_star(bounds: TemporalBounds) -> SpikingStarSet:
    input_star = compile_temporal_bounds_to_input_star(bounds)
    input_shape = tuple(bounds.shape[1:4])
    time_horizon = int(bounds.shape[-1])
    seed_pattern = FiringTimePattern(
        firing_times=torch.full(input_shape, fill_value=time_horizon, dtype=torch.long),
        time_horizon=time_horizon,
    )
    return SpikingStarSet(
        input_star=input_star,
        patterns=(seed_pattern,),
    )


def compile_encoded_input_to_input_spiking_star(
    encoded_input: EncodedTemporalInputSet,
    encoding_config=None,
) -> SpikingStarSet:
    bounds = compile_encoded_input_to_temporal_bounds(
        encoded_input,
        encoding_config,
    )
    return compile_temporal_bounds_to_input_spiking_star(bounds)


def _validate_temporal_input_bounds(bounds: TemporalBounds) -> None:
    if len(bounds.shape) != 5:
        raise ValueError("input bounds must have shape (batch, channels, height, width, time)")
    if bounds.shape[0] != 1:
        raise ValueError("exact input-star compilation currently supports batch size 1 only")


def _flatten_time_major(value: torch.Tensor) -> np.ndarray:
    return value.movedim(-1, 0).reshape(-1).detach().cpu().numpy()
