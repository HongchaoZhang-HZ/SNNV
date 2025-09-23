"""
Base interface for verification solvers.

Placeholder for future solver integration.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any


class BaseSolverInterface(ABC):
    """
    Abstract base class for solver interfaces.

    Placeholder for Marabou, Z3, Gurobi interfaces.
    """

    @abstractmethod
    def export_query(
        self,
        decomposed_layers: Dict[int, Any],
        property_spec: Dict[str, Any],
        output_path: str
    ) -> None:
        """
        Export verification query to solver format.

        Args:
            decomposed_layers: Dict of DecomposedLayer objects
            property_spec: Verification property specification
            output_path: Output file path

        Raises:
            NotImplementedError: Method not yet implemented
        """
        raise NotImplementedError("Solver interface not yet implemented")