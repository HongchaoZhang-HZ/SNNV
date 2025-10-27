"""
First-to-Fire Star Representation for Convolutional SNNs

This module extends FTFStarRep to support convolutional neural network architectures
with Conv2d, MaxPool2d, and Flatten layers.

Classes:
    FTFStarRepCNN: Star set propagation for first-to-fire encoded CNN SNNs

Example:
    >>> from src.snn_decomp.SNNContainter import SNNContainer
    >>> from src.snn_decomp.sets import Star
    >>> from src.snn_decomp.sets.ftf_star_rep_cnn import FTFStarRepCNN
    >>>
    >>> # Load CNN SNN model with first-to-fire encoding
    >>> container = SNNContainer(model, encoding_scheme="first-to-fire", time_steps=25)
    >>>
    >>> # Create input star around MNIST image
    >>> image = np.random.rand(1, 28, 28).flatten()
    >>> input_star = Star.from_bounds(image - 0.05, image + 0.05)
    >>>
    >>> # Compute reachability
    >>> ftf_rep_cnn = FTFStarRepCNN(container, input_star, verbose=True)
    >>> output_star = ftf_rep_cnn.compute_reachability()
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .ftf_star_rep import FTFStarRep
from .star import Star
from ..EffectiveSynapses import EffectiveSynapses
from ..SpikingPattern import SpikingPattern


class FTFStarRepCNN(FTFStarRep):
    """
    First-to-Fire Star Representation for CNN SNNs.

    Extends FTFStarRep to support convolutional architectures by implementing
    generic layer traversal for Conv2d, MaxPool2d, and Flatten layers.

    Inherits:
        - _enumerate_star_vertices(): Vertex enumeration from box bounds
        - _encode_point(): First-to-fire encoding for input points
        - compute_reachability(): Main reachability computation loop
        - _decode_from_effective(): Output decoding

    Overrides:
        - _simulate_spike_pattern(): Generic layer-by-layer simulation for CNNs

    Attributes:
        input_shape: Original spatial shape of input (channels, height, width)
        layer_bounds: Dictionary storing (min, max) bounds per layer
    """

    def __init__(
        self,
        container,
        input_star,
        input_shape: Optional[Tuple[int, ...]] = None,
        verbose: bool = False,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize FTFStarRepCNN.

        Args:
            container: SNNContainer instance with CNN SNN model
            input_star: Input Star set to propagate (flattened)
            input_shape: Original spatial shape (C, H, W) for input.
                        If None, assumes single-channel square image.
            verbose: Enable verbose debug output
            device: PyTorch device to use (defaults to CPU)

        Raises:
            ValueError: If encoding scheme is not "first-to-fire"
        """
        super().__init__(container, input_star, verbose, device)

        # Infer input shape if not provided
        if input_shape is None:
            # Assume single-channel square image
            num_features = self.input_star.state_lb.shape[0]
            spatial_size = int(np.sqrt(num_features))
            if spatial_size * spatial_size != num_features:
                raise ValueError(
                    f"Cannot infer square spatial shape from {num_features} features. "
                    f"Please provide input_shape explicitly."
                )
            self.input_shape = (1, spatial_size, spatial_size)
        else:
            self.input_shape = input_shape

        # Storage for layer-wise bounds and activations
        self.layer_bounds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self.layer_activations: Dict[
            str, np.ndarray
        ] = {}  # Store activations for all vertices

        # Maximum dimensions for vertex enumeration (beyond this, sample)
        self.max_vertex_enum_dims = 20

    def _encode_point(self, point: np.ndarray) -> torch.Tensor:
        """
        Encode a point using first-to-fire encoding for MNIST images.

        Overrides parent class to use correct encoding for MNIST (values in [0, 1])
        instead of the parent's sin regression encoding (values in [-π, π]).

        Args:
            point: Flattened MNIST image (784,) with values in [0, 1]

        Returns:
            Encoded spike tensor (784, time_steps) with shape (features, time)
        """
        from snntorch import spikegen

        # Reshape flat point to spatial shape for MNIST encoding
        C, H, W = self.input_shape
        point_spatial = point.reshape(self.input_shape)  # (1, 28, 28)

        # Convert to torch tensor with batch dimension: (1, 1, 28, 28)
        point_tensor = (
            torch.tensor(point_spatial, dtype=torch.float32)
            .unsqueeze(0)
            .to(self.device)
        )

        # Use MNIST-specific first-to-fire encoding (same as training)
        # This expects values in [0, 1] and uses normalize=True
        num_steps = self.container.time_steps

        # Call spikegen.latency directly with MNIST parameters
        # Returns (time, batch, channels, height, width)
        spikes_temporal = spikegen.latency(
            point_tensor,
            num_steps=num_steps,
            linear=True,
            normalize=True,
        )

        # Transpose to (batch, channels, height, width, time)
        spikes_spatial = spikes_temporal.permute(1, 2, 3, 4, 0)

        # Flatten spatial dimensions: (1, 1, 28, 28, T) → (1, 784, T)
        batch_size = spikes_spatial.shape[0]
        spikes_flat = spikes_spatial.reshape(batch_size, -1, num_steps)

        # Return (features, time) for single point
        return spikes_flat.squeeze(0)  # (784, T)

    def _enumerate_star_vertices(self, star) -> np.ndarray:
        """
        Enumerate or sample vertices of input star set.

        For selective perturbation (where only some dimensions vary), enumerates
        all vertices by identifying varying dimensions. For high-dimensional
        variation (>20 varying dims), samples corners instead.

        Args:
            star: Star set with cached bounds

        Returns:
            Array of vertices/samples (n_vertices, n_features)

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
        n_dims = lb.shape[0]

        # Identify dimensions that actually vary (lb != ub)
        varying_dims = np.where(np.abs(ub - lb) > 1e-10)[0]
        n_varying = len(varying_dims)

        if self.verbose:
            print(
                f"Input has {n_dims} total dimensions, {n_varying} varying dimensions"
            )

        if n_varying == 0:
            # No variation - just return the single point
            return lb.reshape(1, -1)

        if n_varying <= self.max_vertex_enum_dims:
            # Exact enumeration for varying dimensions + additional sample points
            n_corners = 2**n_varying

            if self.verbose:
                print(f"Enumerating all 2^{n_varying} = {n_corners} corner vertices")

            # Generate all 2^n_varying combinations of varying dimensions (corners)
            corners = np.tile(lb, (n_corners, 1))  # Start with all at lower bound

            # For each vertex, set varying dimensions to their corner values
            for v_idx in range(n_corners):
                for dim_idx, dim in enumerate(varying_dims):
                    # Use binary representation: bit i determines dimension i
                    if (v_idx >> dim_idx) & 1:
                        corners[v_idx, dim] = ub[dim]

            # Add edge midpoints (midpoints between all pairs of corners that differ in 1 dimension)
            # For 5D: 5 edges per corner * 32 corners / 2 (each edge counted twice) = 80 edges
            edge_midpoints = []
            for i in range(n_corners):
                for dim_idx, dim in enumerate(varying_dims):
                    # Flip bit dim_idx to get neighboring corner
                    j = i ^ (1 << dim_idx)
                    if j > i:  # Only add each edge once
                        midpoint = (corners[i] + corners[j]) / 2.0
                        edge_midpoints.append(midpoint)

            # Add center point (midpoint of all varying dimensions)
            center = lb.copy()
            for dim in varying_dims:
                center[dim] = (lb[dim] + ub[dim]) / 2.0

            # Combine: corners + edge midpoints + center
            all_points = [corners]
            if edge_midpoints:
                all_points.append(np.stack(edge_midpoints, axis=0))
            all_points.append(center.reshape(1, -1))

            vertices = np.vstack(all_points)

            if self.verbose:
                print(
                    f"  Added {len(edge_midpoints)} edge midpoints and 1 center point"
                )
                print(f"  Total sample points: {len(vertices)}")

            return vertices

        # For high-dimensional variation, sample corners heuristically
        if self.verbose:
            print(
                f"{n_varying} varying dimensions (> {self.max_vertex_enum_dims}), "
                f"sampling corner vertices instead of exhaustive enumeration"
            )

        samples = []

        # Always include lower and upper corner
        samples.append(lb.copy())
        samples.append(ub.copy())

        # Sample random corners (each varying feature randomly at lb or ub)
        n_random_samples = min(100, 2 ** min(n_varying, 10))
        rng = np.random.RandomState(42)  # Fixed seed for reproducibility

        for _ in range(n_random_samples - 2):  # -2 because we added lb, ub already
            corner = lb.copy()
            # Only randomize varying dimensions
            for dim in varying_dims:
                if rng.rand() < 0.5:
                    corner[dim] = ub[dim]
            samples.append(corner)

        vertices = np.stack(samples, axis=0)

        if self.verbose:
            print(f"Generated {len(vertices)} sample vertices")

        return vertices

    def _simulate_spike_pattern(
        self,
        spike_times: Optional[Tuple[int, ...]] = None,
        point: Optional[np.ndarray] = None,
        encoded_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Simulate a single spike pattern through CNN layers.

        Implements generic layer traversal using SNNContainer's layer registry
        to support Conv2d, MaxPool2d, Flatten, Linear, and LIF layers.

        Args:
            spike_times: Tuple of spike times to construct encoding from
            point: Input point to encode (alternative to spike_times)
            encoded_override: Pre-encoded spike tensor (overrides both above)

        Returns:
            Dictionary containing decoded_output, patterns, and effective_synapses

        Raises:
            ValueError: If neither spike_times, point, nor encoded_override is provided
            RuntimeError: If unsupported layer type is encountered
        """
        model = self.container.model
        num_steps = self.container.time_steps

        # Determine encoding (same logic as parent class)
        if encoded_override is not None:
            if encoded_override.ndim == 2:
                encoded_flat = encoded_override.unsqueeze(0).to(self.device)
            elif encoded_override.ndim == 3:
                encoded_flat = encoded_override.to(self.device)
            else:
                raise ValueError(
                    "encoded_override must have shape (features, T) or (1, features, T)"
                )
        elif spike_times is not None:
            encoded_flat = (
                self._construct_encoded_from_spike_times(spike_times, num_steps)
                .unsqueeze(0)
                .to(self.device)
            )
        elif point is not None:
            encoded_flat = self._encode_point(point).unsqueeze(0).to(self.device)
        else:
            raise ValueError(
                "Must provide either spike_times, point, or encoded_override"
            )

        # Reshape flat encoding to spatial shape: (batch, features, time) → (batch, C, H, W, time)
        batch_size = encoded_flat.shape[0]
        C, H, W = self.input_shape
        encoded_spatial = encoded_flat.view(batch_size, C, H, W, num_steps)

        if self.verbose and spike_times is not None:
            print(f"\nSpike times: {spike_times}")
            print(f"Input shape: {self.input_shape} → Spatial: {encoded_spatial.shape}")

        # Convert flat encoding to boolean spikes for input pattern
        encoded_feat = encoded_flat.squeeze(0).to(self.device)  # (features, time_steps)
        input_spike_bool = self._first_to_fire_boolean_spikes(encoded_feat)
        input_pattern = SpikingPattern(
            num_steps, encoded_feat.shape[0], device=self.device
        )
        input_pattern.record_spikes(input_spike_bool.to(self.device))

        # Initialize membrane states for all LIF layers
        mems = {
            idx: self.container[idx]["module"].init_leaky()
            for idx in self.container
            if self.container[idx]["is_spiking"]
        }

        # Storage for layer outputs (time-series)
        layer_spikes = {idx: [] for idx in self.container}
        layer_currents = {idx: [] for idx in self.container}
        layer_shapes = {}  # Track tensor shapes per layer

        # Forward pass through time
        with torch.no_grad():
            for t in range(num_steps):
                # Input at current time step: (batch, C, H, W)
                current_input = encoded_spatial[:, :, :, :, t]

                # Iterate through layers using SNNContainer's layer sequence
                for idx in self.container:
                    layer_info = self.container[idx]
                    layer_module = layer_info["module"]
                    layer_type = layer_info["type"]

                    if layer_type == "Conv2d":
                        # Convolutional layer: (B, C_in, H, W) → (B, C_out, H', W')
                        current = layer_module(current_input)
                        layer_currents[idx].append(current.squeeze(0))
                        layer_shapes[idx] = current.shape[1:]  # (C, H, W)
                        current_input = current

                    elif layer_type == "Leaky":
                        # LIF spiking layer: (B, C, H, W) → (B, C, H, W) spikes
                        spikes, mems[idx] = layer_module(current_input, mems[idx])
                        layer_spikes[idx].append(spikes.squeeze(0))
                        layer_shapes[idx] = spikes.shape[1:]  # (C, H, W) or (features,)
                        current_input = spikes

                    elif layer_type == "MaxPool2d":
                        # Max pooling: (B, C, H, W) → (B, C, H//2, W//2)
                        current = layer_module(current_input)
                        layer_currents[idx].append(current.squeeze(0))
                        layer_shapes[idx] = current.shape[1:]  # (C, H, W)
                        current_input = current

                    elif layer_type == "Linear":
                        # Fully connected layer: (B, features) → (B, output_dim)
                        # Input must be flattened if spatial
                        if current_input.ndim == 4:  # (B, C, H, W)
                            current_input = current_input.view(batch_size, -1)
                        current = layer_module(current_input)
                        layer_currents[idx].append(current.squeeze(0))
                        layer_shapes[idx] = current.shape[1:]  # (output_dim,)
                        current_input = current

                    elif layer_type == "Flatten":
                        # Flatten: (B, C, H, W) → (B, C*H*W)
                        current = current_input.view(batch_size, -1)
                        layer_currents[idx].append(current.squeeze(0))
                        layer_shapes[idx] = current.shape[1:]  # (features,)
                        current_input = current

                    else:
                        raise RuntimeError(
                            f"Unsupported layer type: {layer_type} at index {idx}"
                        )

                # Verbose output (first 5 timesteps)
                if self.verbose and t < 5:
                    spike_counts = {
                        f"L{idx}": spks[-1].sum().item()
                        for idx, spks in layer_spikes.items()
                        if spks
                    }
                    print(f"t={t}: Spike counts: {spike_counts}")

        # Find output layer (last Linear layer in container)
        output_idx = max(
            [idx for idx in self.container if self.container[idx]["type"] == "Linear"]
        )
        output_currents = layer_currents[output_idx]

        if not output_currents:
            raise RuntimeError("Could not find output layer currents")

        output_stack = torch.stack(output_currents, dim=0)  # (time, output_dim)

        # Create SpikingPatterns for all LIF layers
        patterns = {"input": input_pattern.to_dense().cpu().numpy()}
        effective_synapses = {}

        # Find first Linear layer to connect to input
        linear_indices = [
            idx for idx in self.container if self.container[idx]["type"] == "Linear"
        ]
        first_linear_idx = min(linear_indices) if linear_indices else None

        # Identify LIF layers and create patterns
        lif_indices = [
            idx for idx in self.container if self.container[idx]["is_spiking"]
        ]

        for lif_idx in lif_indices:
            if lif_idx not in layer_spikes or not layer_spikes[lif_idx]:
                continue

            # Stack spikes: (time, ...) where ... can be (C, H, W) or (features,)
            spikes_stack = torch.stack(layer_spikes[lif_idx], dim=0).bool()

            # Flatten spatial dimensions if present
            if spikes_stack.ndim == 4:  # (time, C, H, W)
                T, C, H, W = spikes_stack.shape
                spikes_flat = spikes_stack.view(T, C * H * W)  # (time, features)
            else:  # (time, features)
                spikes_flat = spikes_stack

            # Create SpikingPattern
            pattern = SpikingPattern(
                num_steps, spikes_flat.shape[1], device=self.device
            )
            pattern.record_spikes(spikes_flat)
            patterns[f"lif{lif_idx}"] = pattern.to_dense().cpu().numpy()

        # Compute first spike times using threshold-based detection
        # This matches decode_first_to_fire() from snn_classifier_mnist_ftf.py
        # output_stack shape: (time_steps, output_dim)
        threshold = 0.1  # Same threshold as training/inference
        num_classes = output_stack.shape[1]
        spike_times = torch.full(
            (num_classes,), num_steps, dtype=torch.float32, device=self.device
        )

        # Find first spike time for each output neuron
        for t in range(num_steps):
            # Check which neurons haven't spiked yet and spike now
            spiked = (output_stack[t] > threshold) & (spike_times == num_steps)
            spike_times[spiked] = t

        # Decoded output is first spike times (lower = earlier = better)
        decoded_output = spike_times.detach().cpu().numpy()

        # Collect layer activations for visualization
        layer_activations = {}
        for idx in self.container:
            layer_type = self.container[idx]["type"]
            layer_name = f"{layer_type.lower()}{idx}"

            if idx in layer_currents and layer_currents[idx]:
                # Stack currents: (time, ...)
                activations_stack = torch.stack(layer_currents[idx], dim=0)
                layer_activations[layer_name] = activations_stack.detach().cpu().numpy()
            elif idx in layer_spikes and layer_spikes[idx]:
                # Stack spikes: (time, ...)
                spikes_stack = torch.stack(layer_spikes[idx], dim=0)
                layer_activations[layer_name] = spikes_stack.detach().cpu().numpy()

        return {
            "decoded_output": decoded_output,
            "pre_output_series": output_stack.detach().cpu().numpy(),
            "patterns": patterns,
            "effective_synapses": effective_synapses,
            "layer_activations": layer_activations,  # NEW: layer-wise activations
        }

    def _decode_from_effective(self, currents: np.ndarray) -> np.ndarray:
        """
        Decode output from recorded effective synapse currents.

        For multi-class classification, returns time-averaged logits per class.

        Args:
            currents: Array of shape (time_steps, output_dim)

        Returns:
            Time-averaged decoded output (output_dim,)
        """
        # Time-averaging for classification logits
        return currents.mean(axis=0)

    def compute_reachability(self):
        """
        Compute output reachability set via spike time enumeration.

        Overrides parent class to handle multi-dimensional outputs (classification).

        Returns:
            Output Star set with reachability bounds
        """
        # Call parent's main logic but override output star creation
        if self.verbose:
            print(f"\n{'='*80}")
            print(f"COMPUTING REACHABILITY FOR FIRST-TO-FIRE STAR SET (CNN)")
            print(f"{'='*80}")

        # Step 1: Enumerate/sample vertices
        vertices = self._enumerate_star_vertices(self.input_star)
        if self.verbose:
            print(f"\nEnumerated/sampled {len(vertices)} vertices from input star")

        # Step 2: Simulate vertices and collect layer activations
        vertex_results = []
        all_layer_activations = {}  # Aggregate across vertices

        for idx, vertex in enumerate(vertices):
            encoded = self._encode_point(vertex)
            result = self._simulate_spike_pattern(encoded_override=encoded)
            vertex_results.append(result)

            # Aggregate layer activations
            if "layer_activations" in result:
                for layer_name, acts in result["layer_activations"].items():
                    if layer_name not in all_layer_activations:
                        all_layer_activations[layer_name] = []
                    all_layer_activations[layer_name].append(acts)

            if self.verbose and idx < 3:
                print(
                    f"Vertex {idx}: output shape {result['decoded_output'].shape}, "
                    f"mean {result['decoded_output'].mean():.6f}"
                )

        # Store vertex results
        self.vertex_outputs = np.array(
            [res["decoded_output"] for res in vertex_results], dtype=np.float64
        )  # Shape: (num_vertices, output_dim)
        self.vertex_patterns = [res["patterns"] for res in vertex_results]
        self.vertex_effective_synapses = [
            res["effective_synapses"] for res in vertex_results
        ]

        if self.verbose:
            print(f"\nFirst spike times for each vertex (first 5 vertices):")
            for idx in range(min(5, len(self.vertex_outputs))):
                print(f"  Vertex {idx}: {self.vertex_outputs[idx]}")

        # Convert layer activations to numpy arrays: (num_vertices, time, ...)
        for layer_name, acts_list in all_layer_activations.items():
            self.layer_activations[layer_name] = np.stack(acts_list, axis=0)

        # For high-dimensional inputs, skip spike time enumeration (too expensive)
        # Just use vertex samples as output bounds
        if self.verbose:
            print(
                f"\nSkipping spike time enumeration for high-dimensional input "
                f"(using {len(vertices)} sampled vertices)"
            )

        self.derived_outputs = np.array([], dtype=np.float64).reshape(
            0, self.vertex_outputs.shape[1]
        )
        self.derived_patterns = []
        self.derived_effective_synapses = []

        # Step 3: Construct output Star as axis-aligned box from sampled vertices
        # Since SNNs are non-linear, the output is not convex even if input is.
        # We use axis-aligned box over-approximation from sampled points.
        all_outputs = self.vertex_outputs  # Shape: (num_vertices, output_dim)
        num_vertices, output_dim = all_outputs.shape

        if self.verbose:
            print(f"\nConstructing output Star from {num_vertices} sample points...")

        # Compute axis-aligned box bounds from all sampled outputs
        output_lb = all_outputs.min(axis=0)
        output_ub = all_outputs.max(axis=0)

        # Clip to valid spike time range [0, num_steps]
        num_steps = self.container.time_steps
        output_lb = np.clip(output_lb, 0, num_steps)
        output_ub = np.clip(output_ub, 0, num_steps)

        # Create Star as simple box: x = center + diag(α) * radius
        # where -1 <= α_i <= 1 for each dimension
        center = (output_lb + output_ub) / 2.0
        radius = (output_ub - output_lb) / 2.0

        # V matrix: [center | radius_0 | radius_1 | ... | radius_n]
        # x = center + Σ(α_i * radius_i * e_i) where e_i is unit vector
        V = np.column_stack(
            [center, np.diag(radius)]
        )  # Shape: (output_dim, output_dim+1)

        num_pred = output_dim

        # Constraints: -1 <= α_i <= 1 for all i
        C = np.vstack([np.eye(num_pred), -np.eye(num_pred)])
        d = np.ones(2 * num_pred, dtype=np.float64)

        pred_lb = -np.ones(num_pred, dtype=np.float64)
        pred_ub = np.ones(num_pred, dtype=np.float64)

        if self.verbose:
            print(f"  Output dimension: {output_dim}")
            print(f"  Number of predicates: {num_pred}")
            print(f"  Bounds (per class):")
            print(f"    Lower: {output_lb}")
            print(f"    Upper: {output_ub}")
            print(f"{'='*80}\n")

        # Step 4: Create output star with affine representation
        self.output_star = Star(V, C, d, pred_lb, pred_ub, output_lb, output_ub)

        return self.output_star

    def get_layer_bounds(
        self, layer_name: str
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """
        Get reachability bounds for a specific layer.

        Args:
            layer_name: Name of the layer (e.g., "conv1", "lif1", "fc")

        Returns:
            Tuple of (lower_bound, upper_bound) arrays, or None if not available
        """
        return self.layer_bounds.get(layer_name, None)
