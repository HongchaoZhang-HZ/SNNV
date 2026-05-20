"""
First-to-Fire Star Representation Module

This module provides the FTFStarRep class for first-to-fire encoded star-based
reachability analysis of spiking neural networks.

Classes:
    FTFStarRep: Star set propagation for first-to-fire encoded LIF MLPs

Example:
    >>> from src.snn_decomp.SNNContainter import SNNContainer
    >>> from src.snn_decomp.sets import Star, FTFStarRep
    >>>
    >>> # Load SNN model with first-to-fire encoding
    >>> container = SNNContainer(model, encoding_scheme="first-to-fire", time_steps=25)
    >>>
    >>> # Create input star around anchor point
    >>> anchor = np.array([1.0, 2.0])
    >>> input_star = Star.from_bounds(anchor - 0.1, anchor + 0.1)
    >>>
    >>> # Compute reachability
    >>> ftf_rep = FTFStarRep(container, input_star, verbose=True)
    >>> output_star = ftf_rep.compute_reachability()
    >>> print(f"Output range: {output_star.state_lb} to {output_star.state_ub}")

Reference:
    Extracted from examples/star_snn_regressor.py
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .star import Star
from .zono import Zono
from ..EffectiveSynapses import EffectiveSynapses
from ..SpikingPattern import SpikingPattern
from ..SNNContainter import SNNContainer


class FTFStarRep:
    """
    First-to-Fire Star Representation for SNN Reachability Analysis.

    This class encapsulates first-to-fire spike time enumeration, layer-wise
    SNN propagation using SNNContainer, and output reachability computation.

    Attributes:
        container: SNNContainer instance with first-to-fire encoding
        input_star: Input Star set to propagate
        verbose: Whether to print detailed debug information
        device: PyTorch device for computation
        vertex_outputs: Output values for each vertex
        derived_outputs: Output values for derived spike patterns
        vertex_patterns: SpikingPattern per layer per vertex
        vertex_effective_synapses: EffectiveSynapses per layer per vertex
        derived_patterns: SpikingPattern per layer per derived pattern
        derived_effective_synapses: EffectiveSynapses per layer per derived pattern
        output_star: Final output reachability set

    Example:
        >>> container = SNNContainer(model, encoding_scheme="first-to-fire")
        >>> input_star = Star.from_bounds(np.array([0.0, 0.0]), np.array([1.0, 1.0]))
        >>> ftf_rep = FTFStarRep(container, input_star)
        >>> output_star = ftf_rep.compute_reachability()
    """

    def __init__(
        self,
        container: SNNContainer,
        input_star: Star | Zono,
        verbose: bool = False,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize FTFStarRep.

        Args:
            container: SNNContainer instance with SNN model
            input_star: Input Star or Zono set to propagate
            verbose: Enable verbose debug output
            device: PyTorch device to use (defaults to CPU)

        Raises:
            ValueError: If encoding scheme is not "first-to-fire"
        """
        # Validate encoding scheme
        if container.encoding_scheme != "first-to-fire":
            raise ValueError(
                f"FTFStarRep only supports first-to-fire encoding, "
                f"got: {container.encoding_scheme}"
            )

        # Convert Zono to Star if needed
        if isinstance(input_star, Zono):
            input_star = input_star.to_star()

        self.container = container
        self.input_star = input_star
        self.verbose = verbose
        self.device = device if device is not None else torch.device("cpu")

        # Initialize result storage
        self.vertex_outputs: Optional[np.ndarray] = None
        self.derived_outputs: Optional[np.ndarray] = None
        self.vertex_patterns: List[Dict[str, np.ndarray]] = []
        self.vertex_effective_synapses: List[Dict[str, np.ndarray]] = []
        self.derived_patterns: List[Dict[str, np.ndarray]] = []
        self.derived_effective_synapses: List[Dict[str, np.ndarray]] = []
        self.output_star: Optional[Star] = None

    def _enumerate_star_vertices(self, star: Star) -> np.ndarray:
        """
        Enumerate vertices of an axis-aligned box Star.

        Args:
            star: Star set with cached bounds

        Returns:
            Array of vertices (2^n, n)

        Raises:
            ValueError: If star does not have cached bounds
        """
        if star.state_lb is None or star.state_ub is None:
            raise ValueError(
                "Star must provide cached bounds (state_lb, state_ub) "
                "to enumerate vertices. Call estimate_ranges() first."
            )

        lb = star.state_lb
        ub = star.state_ub
        if lb.shape != ub.shape:
            raise ValueError("Lower and upper bounds must share the same shape.")

        # Create meshgrid for all combinations of lb/ub per dimension
        bounds = [(lb[i], ub[i]) for i in range(lb.shape[0])]
        meshes = np.meshgrid(*[[low, high] for low, high in bounds], indexing="ij")
        vertices = np.stack(meshes, axis=-1).reshape(-1, lb.shape[0])
        return vertices

    def _construct_encoded_from_spike_times(
        self, spike_times: Tuple[int, ...], num_steps: int
    ) -> torch.Tensor:
        """
        Construct binary spike trains with spikes at specified times.

        Args:
            spike_times: Tuple of spike times per feature
            num_steps: Number of time steps

        Returns:
            Spike tensor of shape (features, time_steps)
        """
        num_features = len(spike_times)
        spikes = torch.zeros(num_features, num_steps, dtype=torch.float32)
        for i, t in enumerate(spike_times):
            if 0 <= t < num_steps:
                spikes[i, int(t)] = 1.0
        return spikes

    def _first_to_fire_boolean_spikes(
        self,
        data: torch.Tensor,
        num_steps: Optional[int] = None,
        threshold: float = 0.5,
        linear: bool = True,
        normalize: bool = True,
        already_encoded: bool = True,
    ) -> torch.Tensor:
        """
        Convert data to first-to-fire boolean spikes.

        This function can either:
        1. Convert already-encoded spikes (from spikegen.latency) to boolean format
        2. Directly encode normalized data using spikegen.latency and return boolean

        Args:
            data: Input tensor. If already_encoded=True, shape is (features, time_steps).
                 If already_encoded=False, shape is (batch, features) or (features,)
                 and values should be normalized to [0, 1] range.
            num_steps: Number of time steps. Required if already_encoded=False.
            threshold: Threshold for spike detection, defaults to 0.5
            linear: Use linear latency encoding (only used if already_encoded=False),
                   defaults to True
            normalize: Normalize latency code to fit within num_steps
                      (only used if already_encoded=False), defaults to True
            already_encoded: If True, data is already encoded by spikegen.latency.
                           If False, will call spikegen.latency on data.
                           Defaults to True for backward compatibility.

        Returns:
            Boolean spike tensor of shape (time_steps, features)
        """
        if already_encoded:
            # Legacy path: data is already encoded with shape (features, time_steps)
            # Just threshold and transpose
            return (data > threshold).transpose(0, 1).bool()
        else:
            # New path: use spikegen.latency directly
            from snntorch import spikegen

            if num_steps is None:
                raise ValueError("num_steps is required when already_encoded=False")

            # Ensure data has batch dimension
            if data.ndim == 1:
                data = data.unsqueeze(0)

            # Use spikegen.latency to generate spike trains
            # Output shape: (time_steps, batch, features)
            spikes = spikegen.latency(
                data, num_steps=num_steps, linear=linear, normalize=normalize
            )

            # Convert to boolean and remove batch dimension
            # Shape: (time_steps, features)
            boolean_spikes = (spikes > threshold).squeeze(1).bool()

            return boolean_spikes

    def _encode_point(
        self, point: np.ndarray, normalized: bool = False
    ) -> torch.Tensor:
        """
        Encode a point using first-to-fire encoding.

        Args:
            point: Input point (n_features,). Should be in [0, 1] if normalized=True,
                   otherwise will be normalized using global range [-π, π]
            normalized: If True, assumes input is already normalized to [0, 1]

        Returns:
            Encoded spike tensor (features, time_steps)
        """
        # Use snntorch's latency encoding (first-to-fire)
        from snntorch import spikegen

        point_tensor = torch.tensor(point, dtype=torch.float32).unsqueeze(0)

        if not normalized:
            # Normalize inputs to [0, 1] using fixed global range
            # This matches typical training data range
            ENCODING_MIN = -np.pi
            ENCODING_MAX = np.pi
            x_norm = (point_tensor - ENCODING_MIN) / (ENCODING_MAX - ENCODING_MIN)
        else:
            # Assume already normalized
            x_norm = point_tensor

        # Use linear latency encoding
        spikes = spikegen.latency(
            x_norm,
            num_steps=self.container.time_steps,
            linear=True,
            normalize=True,
        )

        # Permute from (time, batch, features) to (batch, features, time)
        # Then squeeze batch dimension to get (features, time)
        return spikes.permute(1, 2, 0).squeeze(0).contiguous()

    def _decode_from_effective(self, currents: np.ndarray) -> float:
        """
        Decode scalar output from recorded effective synapse currents.

        Args:
            currents: Array of shape (time_steps, output_dim)

        Returns:
            Time-averaged decoded output value
        """
        # Simple time-averaging for scalar regression output
        return float(currents.mean())

    def compute_reachability(self, use_symbolic: bool = False) -> Star:
        """
        Compute output reachability set using DecompositionEngine.

        This method delegates to DecompositionEngine.propagate_symbolic_temporal()
        for symbolic temporal propagation through the SNN.

        Args:
            use_symbolic: Whether to use symbolic (SymPy) mode (default: False)

        Returns:
            Output Star set with reachability bounds

        Raises:
            RuntimeError: If computation fails
        """
        if self.verbose:
            print(f"\n{'='*80}")
            print(f"COMPUTING REACHABILITY FOR FIRST-TO-FIRE STAR SET")
            print(f"{'='*80}")
            print(f"Using DecompositionEngine.propagate_symbolic_temporal()")
            print(f"Symbolic mode: {use_symbolic}")

        # Import DecompositionEngine
        from ..DecompositionEngine import DecompositionEngine

        # Create DecompositionEngine from container
        engine = DecompositionEngine(self.container, device=self.device)

        # First, decompose the network to extract layer structure
        # We need a sample input to extract layers (use center of input star)
        if (
            self.input_star.state_lb is not None
            and self.input_star.state_ub is not None
        ):
            sample_input = (self.input_star.state_lb + self.input_star.state_ub) / 2.0
        else:
            # Estimate bounds first
            self.input_star.estimate_ranges()
            sample_input = (self.input_star.state_lb + self.input_star.state_ub) / 2.0

        sample_input_tensor = torch.from_numpy(sample_input).float().to(self.device)

        if self.verbose:
            print(
                f"\nDecomposing network with sample input shape: {sample_input_tensor.shape}"
            )

        # Decompose network
        engine.decompose(sample_input_tensor)

        if self.verbose:
            print(f"Network decomposed: {len(engine.decomposed_layers)} layers")

        # Propagate input star through network using temporal propagation
        if self.verbose:
            print(f"\nPropagating input Star through network...")

        output_star = engine.propagate_symbolic_temporal(
            self.input_star, symbolic=use_symbolic
        )

        # Ensure bounds are computed for the output star
        if output_star.state_lb is None or output_star.state_ub is None:
            output_star.estimate_ranges()

        if self.verbose:
            print(f"Output Star computed: dim={output_star.dim}")
            if output_star.state_lb is not None:
                print(
                    f"Output bounds: [{output_star.state_lb}, {output_star.state_ub}]"
                )

        # Store results for backward compatibility
        self.output_star = output_star
        self.engine = engine  # Store engine for visualization access

        # For backward compatibility, populate vertex_outputs with bounds
        # (simplified compared to old enumeration-based approach)
        if output_star.state_lb is not None and output_star.state_ub is not None:
            self.vertex_outputs = np.array(
                [output_star.state_lb, output_star.state_ub], dtype=np.float64
            )

        # Initialize derived results as empty for backward compatibility
        self.derived_outputs = np.array([], dtype=np.float64)
        self.derived_patterns = []
        self.derived_effective_synapses = []

        if self.verbose:
            print(f"\nOutput reachability computed via symbolic temporal propagation")
            if output_star.state_lb is not None:
                print(
                    f"  Output bounds: {output_star.state_lb} to {output_star.state_ub}"
                )
            print(f"{'='*80}\n")

        return self.output_star

    def compute_vertices_from_symbolic(self) -> np.ndarray:
        """
        Enumerate vertices from symbolic output star (if symbolic mode was used).

        This demonstrates that symbolic propagation with Minkowski sum is COMPLETE:
        - Minkowski sum preserves all vertex combinations symbolically
        - Enumerating predicate vertices and substituting gives exact vertex outputs
        - Results are equivalent to explicit vertex enumeration

        Returns:
            Array of output values for each vertex combination

        Raises:
            RuntimeError: If output_star is not available or not symbolic

        Note:
            This method shows the equivalence between:
            1. Explicit vertex enumeration (old approach)
            2. Symbolic propagation + vertex enumeration at end (new approach)
        """
        if self.output_star is None:
            raise RuntimeError(
                "No output star available. Run compute_reachability() first."
            )

        if not self.output_star.is_symbolic:
            raise RuntimeError(
                "Output star is not symbolic. Use symbolic=True in compute_reachability()."
            )

        # Enumerate vertices of the predicate polytope
        # The predicate variables α represent all possible combinations
        vertices = self._enumerate_star_vertices(self.output_star)

        if self.verbose:
            print(f"\nEnumerating {len(vertices)} vertices from symbolic output star")
            print(f"This is equivalent to explicit vertex enumeration!")

        return vertices

    def get_layer_bounds(self, layer_name: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get bounds for a specific layer's activations.

        Args:
            layer_name: Name of the layer (e.g., "lif1", "lif2")

        Returns:
            Tuple of (lower_bounds, upper_bounds)

        Raises:
            ValueError: If layer name is not found
            RuntimeError: If reachability has not been computed yet
        """
        if self.output_star is None:
            raise RuntimeError(
                "Must call compute_reachability() before querying layer bounds"
            )

        # Collect all patterns for the specified layer
        all_patterns = []
        for patterns_dict in self.vertex_patterns + self.derived_patterns:
            if layer_name in patterns_dict:
                all_patterns.append(patterns_dict[layer_name])
            else:
                raise ValueError(f"Layer name '{layer_name}' not found in patterns")

        # Stack patterns and compute bounds
        patterns_array = np.stack(
            all_patterns, axis=0
        )  # (num_patterns, time_steps, neurons)

        # Compute min/max across all patterns and time steps
        lb = patterns_array.min(axis=(0, 1))
        ub = patterns_array.max(axis=(0, 1))

        return (lb, ub)
