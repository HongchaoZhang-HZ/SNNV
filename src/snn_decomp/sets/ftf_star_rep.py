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

    def _encode_point(self, point: np.ndarray) -> torch.Tensor:
        """
        Encode a point using first-to-fire encoding.

        Args:
            point: Input point (n_features,)

        Returns:
            Encoded spike tensor (features, time_steps)
        """
        # Use snntorch's latency encoding (first-to-fire)
        from snntorch import spikegen

        # Normalize inputs to [0, 1] using fixed global range
        # This matches typical training data range
        ENCODING_MIN = -np.pi
        ENCODING_MAX = np.pi

        point_tensor = torch.tensor(point, dtype=torch.float32).unsqueeze(0)
        x_norm = (point_tensor - ENCODING_MIN) / (ENCODING_MAX - ENCODING_MIN)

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

    def _simulate_spike_pattern(
        self,
        spike_times: Optional[Tuple[int, ...]] = None,
        point: Optional[np.ndarray] = None,
        encoded_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Simulate a single spike pattern, capturing patterns and effective synapses.

        Args:
            spike_times: Tuple of spike times to construct encoding from
            point: Input point to encode (alternative to spike_times)
            encoded_override: Pre-encoded spike tensor (overrides both above)

        Returns:
            Dictionary containing decoded_output, patterns, and effective_synapses

        Raises:
            ValueError: If neither spike_times, point, nor encoded_override is provided
        """
        model = self.container.model
        num_steps = self.container.time_steps

        # Determine encoding
        if encoded_override is not None:
            if encoded_override.ndim == 2:
                encoded = encoded_override.unsqueeze(0).to(self.device)
            elif encoded_override.ndim == 3:
                encoded = encoded_override.to(self.device)
            else:
                raise ValueError(
                    "encoded_override must have shape (features, T) or (1, features, T)"
                )
        elif spike_times is not None:
            encoded = (
                self._construct_encoded_from_spike_times(spike_times, num_steps)
                .unsqueeze(0)
                .to(self.device)
            )
        elif point is not None:
            # Encode the point using first-to-fire encoding
            encoded = self._encode_point(point).unsqueeze(0).to(self.device)
        else:
            raise ValueError(
                "Must provide either spike_times, point, or encoded_override"
            )

        encoded_feat = encoded.squeeze(0).to(self.device)  # (features, time_steps)
        encoded_steps = encoded_feat.transpose(
            0, 1
        ).contiguous()  # (time_steps, features)

        if self.verbose and spike_times is not None:
            print(f"\nSpike times: {spike_times}")

        # Convert to boolean spikes for SpikingPattern
        input_spike_bool = self._first_to_fire_boolean_spikes(encoded_feat)
        input_pattern = SpikingPattern(
            num_steps, encoded_feat.shape[0], device=self.device
        )
        input_pattern.record_spikes(input_spike_bool.to(self.device))
        # --- START GENERIC REFACTOR ---
        # This part is currently hardcoded and would need to be generalized.
        # The following is a conceptual illustration of a generic loop.

        # Initialize membrane states (assuming LIF layers named lif1, lif2)
        mem1 = model.lif1.init_leaky()
        mem2 = model.lif2.init_leaky()
        # Initialize all membrane states from the container
        mems = {
            idx: layer_info["module"].init_leaky()
            for idx, layer_info in self.container.items()
            if layer_info["is_spiking"]
        }

        # Storage for layer outputs
        fc1_outputs: List[torch.Tensor] = []
        lif1_spikes: List[torch.Tensor] = []
        fc2_outputs: List[torch.Tensor] = []
        lif2_spikes: List[torch.Tensor] = []
        fc3_outputs: List[torch.Tensor] = []
        # Store intermediate spikes and currents for each layer
        layer_spikes = {idx: [] for idx in self.container.keys()}
        layer_currents = {idx: [] for idx in self.container.keys()}
        
        # The input to the first layer is the encoded signal
        previous_spikes = encoded

        # Forward pass through time
        with torch.no_grad():
            for t in range(num_steps):
                x_t = encoded[:, :, t]
                # Get the input spikes for the current time step for the first layer
                current_input = previous_spikes[:, :, t]

                # Layer 1: FC1 -> LIF1
                cur1 = model.fc1(x_t)
                spk1, mem1 = model.lif1(cur1, mem1)
                for idx, layer_info in self.container.items():
                    layer_module = layer_info["module"]
                    layer_type = layer_info["type"]

                # Layer 2: FC2 -> LIF2
                cur2 = model.fc2(spk1)
                spk2, mem2 = model.lif2(cur2, mem2)
                    if layer_type in ["Linear", "Conv2d"]:
                        # This is a linear/affine operation
                        current = layer_module(current_input)
                        layer_currents[idx].append(current.squeeze(0))
                        current_input = current # Pass current to the next (LIF) layer

                # Output layer: FC3
                out = model.fc3(spk2)
                    elif layer_type == "Leaky":
                        # This is a spiking operation
                        spikes, mems[idx] = layer_module(current_input, mems[idx])
                        layer_spikes[idx].append(spikes.squeeze(0))
                        current_input = spikes # Pass spikes to the next (Linear) layer
                    
                    # ... handlers for Flatten, MaxPool2d etc. would go here

                if self.verbose and t < 5:
                    print(
                        f"t={t}: LIF1 {spk1.sum().item():.0f}/{spk1.numel()}, "
                        f"LIF2 {spk2.sum().item():.0f}/{spk2.numel()}"
                    )
                    # This would also need to be generalized
                    pass

                fc1_outputs.append(cur1.squeeze(0))
                lif1_spikes.append(spk1.squeeze(0))
                fc2_outputs.append(cur2.squeeze(0))
                lif2_spikes.append(spk2.squeeze(0))
                fc3_outputs.append(out.squeeze(0))
        # --- END GENERIC REFACTOR ---
        # The rest of the function would need to be adapted to use the
        # generically collected `layer_spikes` and `layer_currents`.
        # This is a simplified example; the actual logic for creating
        # SpikingPattern and EffectiveSynapses would need to be carefully
        # integrated into the generic loop.

        # Stack outputs
        fc1_stack = torch.stack(fc1_outputs, dim=0)
        lif1_stack = torch.stack(lif1_spikes, dim=0).bool()
        fc2_stack = torch.stack(fc2_outputs, dim=0)
        lif2_stack = torch.stack(lif2_spikes, dim=0).bool()
        # For demonstration, let's assume we can extract the final layer's currents
        # This part is still hardcoded for the original MLP structure
        fc3_outputs = layer_currents.get(4, []) # Assuming fc3 is layer 4
        if not fc3_outputs:
             raise RuntimeError("Could not find output layer currents in generic simulation.")
        fc3_stack = torch.stack(fc3_outputs, dim=0)

        # The following part for creating SpikingPattern and EffectiveSynapses
        # would also need to be generalized based on the container's structure.
        # For brevity, we'll reuse the hardcoded part.

        # Convert to boolean spikes for SpikingPattern
        input_spike_bool = self._first_to_fire_boolean_spikes(encoded_feat)
        input_pattern = SpikingPattern(
            num_steps, encoded_feat.shape[0], device=self.device
        )
        input_pattern.record_spikes(input_spike_bool.to(self.device))

        lif1_stack = torch.stack(layer_spikes.get(1, []), dim=0).bool()
        lif2_stack = torch.stack(layer_spikes.get(3, []), dim=0).bool()

        # Create SpikingPatterns for LIF layers
        pattern_lif1 = SpikingPattern(
            num_steps, lif1_stack.shape[1], device=self.device
        )
        pattern_lif1.record_spikes(lif1_stack)

        pattern_lif2 = SpikingPattern(
            num_steps, lif2_stack.shape[1], device=self.device
        )
        pattern_lif2.record_spikes(lif2_stack)

        # Create EffectiveSynapses
        eff_input = EffectiveSynapses(
            weights=model.fc1.weight.detach().cpu(),
            presynaptic_pattern=input_pattern,
            layer_type="linear",
            bias=model.fc1.bias.detach().cpu(),
        )
        eff_hidden = EffectiveSynapses(
            weights=model.fc2.weight.detach().cpu(),
            presynaptic_pattern=pattern_lif1,
            layer_type="linear",
            bias=model.fc2.bias.detach().cpu(),
        )
        eff_output = EffectiveSynapses(
            weights=model.fc3.weight.detach().cpu(),
            presynaptic_pattern=pattern_lif2,
            layer_type="linear",
            bias=model.fc3.bias.detach().cpu(),
        )

        # Compute effective currents at each timestep
        eff_currents_input = []
        eff_currents_hidden = []
        eff_currents_output = []

        with torch.no_grad():
            for t in range(num_steps):
                eff_currents_input.append(
                    eff_input.propagate(t, input_current=encoded_steps[t].cpu())
                    .detach()
                    .cpu()
                    .numpy()
                )
                eff_currents_hidden.append(
                    eff_hidden.propagate(t).detach().cpu().numpy()
                )
                eff_currents_output.append(
                    eff_output.propagate(t).detach().cpu().numpy()
                )

        # Decode output from effective currents (time-averaged)
        fc3_series = fc3_stack.detach().cpu().numpy()
        decoded_output = self._decode_from_effective(
            np.stack(eff_currents_output, axis=0)
        )

        return {
            "decoded_output": decoded_output,
            "pre_output_series": fc3_series,
            "patterns": {
                "input": input_pattern.to_dense().cpu().numpy(),
                "lif1": pattern_lif1.to_dense().cpu().numpy(),
                "lif2": pattern_lif2.to_dense().cpu().numpy(),
            },
            "effective_synapses": {
                "input->lif1": np.stack(eff_currents_input, axis=0),
                "lif1->lif2": np.stack(eff_currents_hidden, axis=0),
                "lif2->output": np.stack(eff_currents_output, axis=0),
            },
        }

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

    def compute_reachability(self) -> Star:
        """
        Compute output reachability set via spike time enumeration.

        This method:
        1. Enumerates vertices of the input star
        2. Simulates each vertex to extract spike time ranges
        3. Enumerates all spike time combinations within ranges
        4. Computes output bounds from all simulations
        5. Returns output Star set

        Returns:
            Output Star set with reachability bounds

        Raises:
            RuntimeError: If computation fails
        """
        if self.verbose:
            print(f"\n{'='*80}")
            print(f"COMPUTING REACHABILITY FOR FIRST-TO-FIRE STAR SET")
            print(f"{'='*80}")

        # Step 1: Enumerate vertices
        vertices = self._enumerate_star_vertices(self.input_star)
        if self.verbose:
            print(f"\nEnumerated {len(vertices)} vertices from input star")

        # Step 2: Simulate vertices and collect results
        vertex_results = []
        for idx, vertex in enumerate(vertices):
            # Encode vertex point and simulate
            encoded = self._encode_point(vertex)
            result = self._simulate_spike_pattern(encoded_override=encoded)
            vertex_results.append(result)

            if self.verbose:
                print(
                    f"Vertex {idx}: {vertex} -> output {result['decoded_output']:.6f}"
                )

        # Store vertex results
        self.vertex_outputs = np.array(
            [res["decoded_output"] for res in vertex_results], dtype=np.float64
        )
        self.vertex_patterns = [res["patterns"] for res in vertex_results]
        self.vertex_effective_synapses = [
            res["effective_synapses"] for res in vertex_results
        ]

        # Step 3: Extract spike time ranges from vertices
        spike_time_matrix = []
        for res in vertex_results:
            # pattern shape: (time_steps, features)
            input_pattern = res["patterns"]["input"]
            first_spike = input_pattern.argmax(axis=0)
            spike_time_matrix.append(first_spike)
        spike_time_matrix = np.stack(spike_time_matrix, axis=0)

        min_times = spike_time_matrix.min(axis=0)
        max_times = spike_time_matrix.max(axis=0)

        if self.verbose:
            print(f"\nSpike time ranges per input feature:")
            for i in range(len(min_times)):
                print(f"  Feature {i}: [{min_times[i]}, {max_times[i]}]")

        # Step 4: Enumerate all spike time combinations
        seen_combos = {tuple(times.tolist()) for times in spike_time_matrix}

        num_inputs = spike_time_matrix.shape[1]
        ranges = [
            range(int(min_times[i]), int(max_times[i]) + 1) for i in range(num_inputs)
        ]

        derived_results = []
        derived_spike_times_list = []

        total_combos = np.prod([len(r) for r in ranges])
        if self.verbose:
            print(f"\nTotal spike time combinations: {total_combos}")
            print(f"Already seen (vertices): {len(seen_combos)}")

        for combo in itertools.product(*ranges):
            if combo in seen_combos:
                continue

            # Construct spike train from spike times
            encoded = self._construct_encoded_from_spike_times(
                combo, self.container.time_steps
            )
            result = self._simulate_spike_pattern(encoded_override=encoded)

            derived_results.append(result)
            derived_spike_times_list.append(combo)
            seen_combos.add(combo)

        # Store derived results
        if len(derived_results) > 0:
            self.derived_outputs = np.array(
                [res["decoded_output"] for res in derived_results], dtype=np.float64
            )
            self.derived_patterns = [res["patterns"] for res in derived_results]
            self.derived_effective_synapses = [
                res["effective_synapses"] for res in derived_results
            ]
        else:
            self.derived_outputs = np.array([], dtype=np.float64)
            self.derived_patterns = []
            self.derived_effective_synapses = []

        if self.verbose:
            print(f"Derived spike patterns: {len(derived_results)}")

        # Step 5: Compute output bounds
        if self.derived_outputs.size > 0:
            all_outputs = np.concatenate([self.vertex_outputs, self.derived_outputs])
        else:
            all_outputs = self.vertex_outputs

        output_lb = np.array([all_outputs.min()], dtype=np.float64)
        output_ub = np.array([all_outputs.max()], dtype=np.float64)

        if self.verbose:
            print(f"\nOutput reachability bounds:")
            print(f"  Min: {output_lb[0]:.6f}")
            print(f"  Max: {output_ub[0]:.6f}")
            print(f"{'='*80}\n")

        # Step 6: Create output star
        self.output_star = Star.from_bounds(output_lb, output_ub)

        return self.output_star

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
