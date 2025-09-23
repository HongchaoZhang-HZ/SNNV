"""
SNN Decomposition Package

This package provides tools for decomposing and analyzing Spiking Neural Networks
for mathematical verification and formal analysis.
"""

from .SNNContainter import SNNContainer
from .SpikingPattern import SpikingPattern
from .EffectiveSynapses import EffectiveSynapses
from .DecomposedLayer import DecomposedLayer
from .DecompositionEngine import DecompositionEngine

__all__ = [
    'SNNContainer',
    'SpikingPattern',
    'EffectiveSynapses',
    'DecomposedLayer',
    'DecompositionEngine'
]