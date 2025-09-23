"""
SNN Decomposition Package

This package provides tools for decomposing and analyzing Spiking Neural Networks
for mathematical verification and formal analysis.
"""

from .SNNContainter import SNNContainer
from .SpikingPattern import SpikingPattern

__all__ = ['SNNContainer', 'SpikingPattern']