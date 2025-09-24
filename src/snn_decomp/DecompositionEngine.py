"""
DecompositionEngine for SNN layer-wise decomposition.

This module provides the main engine for breaking down SNNs into analyzable components.
"""

from typing import Optional, Dict, Any, Tuple
from pathlib import Path
import torch

from .SNNContainter import SNNContainer
from .SpikingPattern import SpikingPattern
from .EffectiveSynapses import EffectiveSynapses
from .DecomposedLayer import DecomposedLayer
from . import fcnhandler


class DecompositionEngine:
    """
    Engine for decomposing SNNs into layer-wise representations.

    Runs inference and captures spiking patterns and effective synapses for each layer.
    Supports both single input and batch processing.
    """

    def __init__(
        self,
        container: SNNContainer,
        time_steps: Optional[int] = None,
        device: Optional[torch.device] = None
    ) -> None:
        """
        Initialize decomposition engine.

        Args:
            container: SNNContainer with model architecture
            time_steps: Override timesteps (default: from container)
            device: Computation device (default: cpu)
        """
        self.container = container
        self.time_steps = time_steps if time_steps is not None else container.time_steps
        self.encoding_scheme = container.encoding_scheme
        self.device = device if device is not None else torch.device('cpu')

        self.decomposed_layers: Dict[int, DecomposedLayer] = {}
        self.effective_synapses_pairs: Dict[Tuple[int, int], EffectiveSynapses] = {}

    def decompose(
        self,
        input_data: torch.Tensor,
        record_membrane: bool = False
    ) -> Dict[int, DecomposedLayer]:
        """
        Run inference and decompose SNN for single input or batch.

        Args:
            input_data: Input tensor
                - Single: (C, H, W) or (features,)
                - Batch: (B, C, H, W) or (B, features)
            record_membrane: Whether to record membrane potentials

        Returns:
            Dict[layer_idx → DecomposedLayer]
        """
        if input_data.ndim >= 4:
            return self._decompose_batch(input_data, record_membrane)
        else:
            return self._decompose_single(input_data, record_membrane)

    def _decompose_batch(
        self,
        batch_data: torch.Tensor,
        record_membrane: bool = False
    ) -> Dict[int, DecomposedLayer]:
        """
        Decompose batch of inputs.

        Args:
            batch_data: Batch input tensor (B, C, H, W) or (B, features)
            record_membrane: Whether to record membrane potentials

        Returns:
            Dict[layer_idx → DecomposedLayer] with batched patterns
        """
        batch_size = batch_data.shape[0]
        batch_decompositions = []

        for i in range(batch_size):
            single_decomp = self._decompose_single(
                batch_data[i],
                record_membrane
            )
            batch_decompositions.append(single_decomp)

        self.decomposed_layers = batch_decompositions[0]

        return self.decomposed_layers

    def _decompose_single(
        self,
        input_sample: torch.Tensor,
        record_membrane: bool = False
    ) -> Dict[int, DecomposedLayer]:
        """
        Decompose for a single input sample.

        Args:
            input_sample: Single input (C, H, W) or (features,) - RAW continuous input
            record_membrane: Whether to record membrane potentials

        Returns:
            Dict[layer_idx → DecomposedLayer]
        """
        input_sample = input_sample.to(self.device)

        current_activation = input_sample
        current_pattern = None
        decomposed_layers = {}

        for layer_idx in self.container.layer_sequence:
            layer_info = self.container[layer_idx]
            layer_type = layer_info['type']
            layer_params = layer_info['params']
            layer_name = layer_info['name']

            if layer_info['is_spiking']:
                if current_activation is None:
                    if current_pattern is None:
                        raise ValueError(f"LIF layer {layer_idx} has no input current or pattern")

                    prev_layer_idx = layer_idx - 1
                    prev_layer_info = self.container[prev_layer_idx]

                    eff_syn = EffectiveSynapses(
                        weights=prev_layer_info['params']['weight'],
                        presynaptic_pattern=current_pattern,
                        layer_type='linear' if 'Linear' in prev_layer_info['type'] else 'conv2d',
                        bias=prev_layer_info['params'].get('bias')
                    )

                    output_pattern = fcnhandler.propagate_through_lif(
                        eff_syn=eff_syn,
                        lif_params=layer_params,
                        time_steps=self.time_steps,
                        record_membrane=record_membrane,
                        device=self.device,
                        encoding_scheme=self.encoding_scheme
                    )

                    self.effective_synapses_pairs[(prev_layer_idx, layer_idx)] = eff_syn
                else:
                    output_pattern = fcnhandler.propagate_lif_with_current(
                        input_current=current_activation,
                        lif_params=layer_params,
                        time_steps=self.time_steps,
                        record_membrane=record_membrane,
                        device=self.device,
                        encoding_scheme=self.encoding_scheme
                    )

                decomposed_layers[layer_idx] = DecomposedLayer(
                    layer_idx=layer_idx,
                    layer_name=layer_name,
                    layer_type=layer_type,
                    parameters=layer_params,
                    spiking_pattern=output_pattern,
                    input_shape=(),
                    output_shape=tuple(output_pattern.to_dense().shape),
                    is_spiking=True,
                    device=self.device
                )

                current_pattern = output_pattern
                current_activation = None

            else:
                if current_activation is not None:
                    if 'Conv' in layer_type:
                        current_activation = fcnhandler.handle_conv2d(
                            current_activation, layer_params, self.device
                        )
                    elif 'Linear' in layer_type:
                        current_activation = fcnhandler.handle_linear(
                            current_activation, layer_params, self.device
                        )
                    elif 'Pool' in layer_type:
                        current_activation = fcnhandler.handle_pooling(
                            current_activation, layer_type, layer_params, self.device
                        )

                decomposed_layers[layer_idx] = DecomposedLayer(
                    layer_idx=layer_idx,
                    layer_name=layer_name,
                    layer_type=layer_type,
                    parameters=layer_params,
                    spiking_pattern=None,
                    input_shape=(),
                    output_shape=tuple(current_activation.shape) if current_activation is not None else (),
                    is_spiking=False,
                    device=self.device
                )

        self.decomposed_layers = decomposed_layers
        return decomposed_layers

    def _encode_input(self, input_tensor: torch.Tensor) -> SpikingPattern:
        """
        Encode input to initial spiking pattern.

        Args:
            input_tensor: Input data

        Returns:
            SpikingPattern for input layer
        """
        return fcnhandler.encode_input(
            input_tensor=input_tensor,
            encoding_scheme=self.encoding_scheme,
            time_steps=self.time_steps,
            device=self.device
        )

    def get_layer(self, layer_idx: int) -> DecomposedLayer:
        """
        Get decomposed layer by index.

        Args:
            layer_idx: Layer index

        Returns:
            DecomposedLayer

        Raises:
            KeyError: If layer not found
        """
        if layer_idx not in self.decomposed_layers:
            raise KeyError(f"Layer {layer_idx} not found in decomposition")
        return self.decomposed_layers[layer_idx]

    def get_lif_layers(self) -> Dict[int, DecomposedLayer]:
        """
        Get all LIF layers.

        Returns:
            Dict of LIF layers only
        """
        return {
            idx: layer for idx, layer in self.decomposed_layers.items()
            if layer.is_spiking
        }

    def get_effective_synapses(
        self,
        source_idx: int,
        target_idx: int
    ) -> EffectiveSynapses:
        """
        Get effective synapses for layer pair.

        Args:
            source_idx: Source layer index
            target_idx: Target layer index

        Returns:
            EffectiveSynapses

        Raises:
            KeyError: If pair not found
        """
        key = (source_idx, target_idx)
        if key not in self.effective_synapses_pairs:
            raise KeyError(f"Effective synapses for {key} not found")
        return self.effective_synapses_pairs[key]

    def analyze_layer_sparsity(self) -> Dict[int, float]:
        """
        Compute spike sparsity per LIF layer.

        Returns:
            Dict[layer_idx → spike_rate]
        """
        sparsity = {}
        for idx, layer in self.get_lif_layers().items():
            if layer.spiking_pattern is not None:
                sparsity[idx] = layer.spiking_pattern.get_spike_rate()
        return sparsity

    def save(
        self,
        filepath: str,
        format: str = 'pt',
        include_patterns: bool = True
    ) -> None:
        """
        Save decomposed SNN to file.

        Args:
            filepath: Output path
            format: 'pt' (PyTorch) or 'npz' (NumPy)
            include_patterns: Whether to save spiking patterns
        """
        save_data = {
            'metadata': {
                'encoding_scheme': self.encoding_scheme,
                'time_steps': self.time_steps,
                'layer_sequence': self.container.layer_sequence,
                'num_layers': len(self.decomposed_layers)
            },
            'layers': {},
            'effective_synapses_pairs': list(self.effective_synapses_pairs.keys())
        }

        for idx, layer in self.decomposed_layers.items():
            layer_dict = layer.to_dict()
            if not include_patterns:
                layer_dict.pop('spiking_pattern', None)
            save_data['layers'][idx] = layer_dict

        if format == 'pt':
            torch.save(save_data, filepath)
        else:
            raise ValueError(f"Unsupported format: {format}")

    @classmethod
    def load(cls, filepath: str) -> 'DecompositionEngine':
        """
        Load decomposed SNN from file.

        Args:
            filepath: Input file path

        Returns:
            DecompositionEngine instance

        Raises:
            NotImplementedError: Loading not yet fully implemented
        """
        raise NotImplementedError("Loading decomposition not yet implemented")

    def visualize_decomposition(
        self,
        layer_idx: Optional[int] = None,
        show_spikes: bool = True
    ) -> None:
        """
        Visualize decomposed layers.

        Args:
            layer_idx: Specific layer (None = all)
            show_spikes: Include spike raster plots

        Raises:
            NotImplementedError: Visualization not yet implemented
        """
        raise NotImplementedError("Visualization not yet implemented")

    def export_verification_query(
        self,
        property_spec: Dict[str, Any],
        output_path: str
    ) -> None:
        """
        Generate verification query for solver.

        Args:
            property_spec: Property specification
            output_path: Query file path

        Raises:
            NotImplementedError: Solver export not yet implemented
        """
        raise NotImplementedError("Solver export not yet implemented")

    def __repr__(self) -> str:
        """String representation."""
        num_lif = len(self.get_lif_layers())
        return (
            f"DecompositionEngine(layers={len(self.decomposed_layers)}, "
            f"lif_layers={num_lif}, encoding={self.encoding_scheme}, T={self.time_steps})"
        )