"""
Geometric Sets Package

This package provides geometric set representations for formal verification
and reachability analysis of spiking neural networks.

Classes:
    Star: Convex star sets with affine predicates (x = V·[1; α], C·α ≤ d)
    Zono: Zonotope sets for efficient over-approximation (x = c + V·α, α ∈ [-1,1])
    ImageStar: Star sets with image shape metadata (height, width, channels)
    ImageZono: Zonotope sets with image shape metadata
    TemporalStar: Temporal star sets for spike-based reachability (T × N) - inherits from Star
    TemporalZono: Temporal zonotope for spike-based reachability over time horizon - inherits from Zono
    FTFStarRep: First-to-fire star representation for SNN reachability analysis (MLP)
    FTFStarRepCNN: First-to-fire star representation for CNN SNNs
    SpikeStarSet: (Legacy) Alias for TemporalStar

Type Aliases:
    Box: Tuple of (lower_bounds, upper_bounds) as numpy arrays
"""

from typing import Tuple

import numpy as np

from .image_star import ImageStar
from .image_zono import ImageZono
from .star import Star
from .zono import Zono
from .temporal_star import TemporalStar
from .temporal_zono import TemporalZono
from .ftf_star_rep import FTFStarRep
from .ftf_star_rep_cnn import FTFStarRepCNN

# Legacy import for backward compatibility
from .temporal_star import TemporalStar as SpikeStarSet

# Type alias for bounding boxes
Box = Tuple[np.ndarray, np.ndarray]

__all__ = [
    "Star",
    "Zono",
    "ImageStar",
    "ImageZono",
    "TemporalStar",
    "TemporalZono",
    "FTFStarRep",
    "FTFStarRepCNN",
    "Box",
    "SpikeStarSet",  # Legacy alias
]
