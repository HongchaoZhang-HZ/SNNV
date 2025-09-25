"""
DecompositionEngine for SNN layer-wise decomposition.

This module provides the main engine for breaking down SNNs into analyzable components.
"""

from typing import Optional, Dict, Any, Tuple, Union, List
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

                # Prepare LIF dynamics information
                lif_dynamics = {
                    'beta': layer_params.get('beta', 0.9),
                    'threshold': layer_params.get('threshold', 1.0),
                    'encoding_scheme': self.encoding_scheme,
                    'time_steps': self.time_steps,
                    'reset_mechanism': layer_params.get('reset_mechanism', 'subtract'),
                    'reset_value': layer_params.get('reset_mechanism_val', 0),
                    'has_effective_synapses': current_activation is None,
                    'input_type': 'pattern' if current_activation is None else 'current'
                }

                decomposed_layers[layer_idx] = DecomposedLayer(
                    layer_idx=layer_idx,
                    layer_name=layer_name,
                    layer_type=layer_type,
                    parameters=layer_params,
                    spiking_pattern=output_pattern,
                    input_shape=(),
                    output_shape=tuple(output_pattern.to_dense().shape),
                    is_spiking=True,
                    device=self.device,
                    lif_dynamics=lif_dynamics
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

    def analyze_lif_behavior(self, layer_idx: Optional[int] = None) -> Dict[int, Dict[str, Any]]:
        """
        Analyze LIF behavior for all or specific LIF layers.

        Args:
            layer_idx: Specific layer index, None for all LIF layers

        Returns:
            Dict[layer_idx → LIF analysis results]
        """
        results = {}
        lif_layers = self.get_lif_layers()

        if layer_idx is not None:
            if layer_idx in lif_layers:
                analysis = lif_layers[layer_idx].analyze_lif_behavior()
                if analysis is not None:
                    results[layer_idx] = analysis
        else:
            for idx, layer in lif_layers.items():
                analysis = layer.analyze_lif_behavior()
                if analysis is not None:
                    results[idx] = analysis

        return results

    def get_lif_firing_summaries(self) -> Dict[int, str]:
        """
        Get human-readable firing pattern summaries for all LIF layers.

        Returns:
            Dict[layer_idx → firing pattern summary]
        """
        summaries = {}
        for idx, layer in self.get_lif_layers().items():
            summary = layer.get_firing_pattern_summary()
            if summary is not None:
                summaries[idx] = summary
        return summaries

    def get_lif_time_constants(self) -> Dict[int, Dict[str, float]]:
        """
        Get LIF time constants for all LIF layers.

        Returns:
            Dict[layer_idx → time constants dict]
        """
        time_constants = {}
        for idx, layer in self.get_lif_layers().items():
            constants = layer.get_lif_time_constants()
            if constants is not None:
                time_constants[idx] = constants
        return time_constants

    def symbolic_forward_analysis(self, symbolic_spiking_pattern: Any) -> Any:
        """
        Perform symbolic forward propagation through the entire SNN for SMT solver compatibility.

        This function takes a symbolic spiking pattern as input and symbolically computes
        the propagation through all layers until the final output layer, returning
        everything in SMT solver accepted form.

        Args:
            symbolic_spiking_pattern: SMT solver accepted symbolic representation of
                                    initial spiking pattern [time_steps, num_input_neurons]

        Returns:
            SMT solver accepted symbolic representation of final network output

        Note:
            This function maintains symbolic computation throughout, making it suitable
            for SMT-based verification and analysis.
        """
        if not self.decomposed_layers:
            raise ValueError("No decomposed layers available. Run decompose() first.")

        # Initialize symbolic computation chain
        symbolic_computation = {
            'type': 'symbolic_snn_forward_pass',
            'encoding_scheme': self.encoding_scheme,
            'time_steps': self.time_steps,
            'device': str(self.device),
            'input_pattern': symbolic_spiking_pattern,
            'layer_computations': [],
            'intermediate_results': {},
            'final_output': None,
            'computation_graph': []
        }

        current_symbolic_pattern = symbolic_spiking_pattern
        current_layer_idx = None

        # Process each layer in sequence
        for layer_idx in self.container.layer_sequence:
            layer = self.decomposed_layers.get(layer_idx)
            if layer is None:
                continue

            layer_computation = {
                'layer_idx': layer_idx,
                'layer_name': layer.layer_name,
                'layer_type': layer.layer_type,
                'is_spiking': layer.is_spiking,
                'input_pattern': current_symbolic_pattern,
                'symbolic_operations': [],
                'output_pattern': None
            }

            if layer.is_spiking:
                # For spiking layers (LIF), use the layer's symbolic effective synapses computation
                symbolic_effective_synapses = layer.compute_symbolic_effective_synapses(current_symbolic_pattern)

                # Create symbolic output pattern for this LIF layer
                symbolic_output_pattern = {
                    'type': 'symbolic_spiking_pattern',
                    'layer_idx': layer_idx,
                    'source_layer_idx': current_layer_idx,
                    'time_steps': self.time_steps,
                    'num_neurons': layer.output_shape[1] if layer.output_shape else 1,
                    'encoding_scheme': self.encoding_scheme,
                    'effective_synapses': symbolic_effective_synapses,
                    'computation_chain': symbolic_effective_synapses['symbolic_operations']
                }

                layer_computation['symbolic_operations'] = symbolic_effective_synapses['symbolic_operations']
                layer_computation['effective_synapses'] = symbolic_effective_synapses
                layer_computation['output_pattern'] = symbolic_output_pattern

                # Update current pattern for next layer
                current_symbolic_pattern = symbolic_output_pattern
                current_layer_idx = layer_idx

            else:
                # For non-spiking layers (Linear, Conv), create symbolic linear operations
                symbolic_linear_ops = self._create_symbolic_linear_operations(
                    layer, current_symbolic_pattern
                )

                # Create symbolic output for non-spiking layer
                symbolic_output = {
                    'type': 'symbolic_linear_output',
                    'layer_idx': layer_idx,
                    'source_layer_idx': current_layer_idx,
                    'layer_type': layer.layer_type,
                    'input_pattern': current_symbolic_pattern,
                    'operations': symbolic_linear_ops,
                    'output_shape': layer.output_shape
                }

                layer_computation['symbolic_operations'] = symbolic_linear_ops
                layer_computation['output_pattern'] = symbolic_output

                # For final layer, this becomes the final output
                if layer_idx == self.container.layer_sequence[-1]:
                    symbolic_computation['final_output'] = symbolic_output

            # Add layer computation to overall computation
            symbolic_computation['layer_computations'].append(layer_computation)
            symbolic_computation['intermediate_results'][layer_idx] = layer_computation['output_pattern']

        # Create computation graph for SMT solver
        symbolic_computation['computation_graph'] = self._create_symbolic_computation_graph(
            symbolic_computation['layer_computations']
        )

        return symbolic_computation

    def _create_symbolic_linear_operations(self, layer: 'DecomposedLayer', input_pattern: Any) -> List[Dict[str, Any]]:
        """
        Create symbolic operations for linear (non-spiking) layers.

        Args:
            layer: DecomposedLayer instance
            input_pattern: Input symbolic pattern

        Returns:
            List of symbolic operations for linear computation
        """
        operations = []

        if layer.layer_type in ['Linear', 'linear']:
            # Linear layer: y = Wx + b
            operations.append({
                'operation': 'linear_transformation',
                'layer_type': 'linear',
                'formula': 'output = input * weight.T + bias',
                'inputs': {
                    'input': input_pattern,
                    'weight': self._convert_tensor_to_symbolic(layer.parameters.get('weight')),
                    'bias': self._convert_tensor_to_symbolic(layer.parameters.get('bias'))
                },
                'output_shape': list(layer.output_shape) if layer.output_shape else [1],
                'symbolic_constraints': [
                    'output.shape == [input_neurons]',
                    'weight.shape == [output_neurons, input_neurons]',
                    'bias.shape == [output_neurons] (if present)'
                ]
            })

        elif layer.layer_type in ['Conv2d', 'conv2d']:
            # Convolutional layer
            operations.append({
                'operation': 'convolution_2d',
                'layer_type': 'conv2d',
                'formula': 'output = conv2d(input, weight, bias, stride, padding)',
                'inputs': {
                    'input': input_pattern,
                    'weight': self._convert_tensor_to_symbolic(layer.parameters.get('weight')),
                    'bias': self._convert_tensor_to_symbolic(layer.parameters.get('bias'))
                },
                'parameters': {
                    'stride': layer.parameters.get('stride', 1),
                    'padding': layer.parameters.get('padding', 0),
                    'dilation': layer.parameters.get('dilation', 1)
                },
                'output_shape': list(layer.output_shape) if layer.output_shape else [1],
                'symbolic_constraints': [
                    'output.shape computed from conv2d output dimensions',
                    'weight.shape == [out_channels, in_channels, kernel_h, kernel_w]'
                ]
            })

        else:
            # Generic layer operation
            operations.append({
                'operation': 'generic_layer',
                'layer_type': layer.layer_type,
                'formula': f'{layer.layer_type}_operation(input)',
                'inputs': {'input': input_pattern},
                'parameters': layer.parameters,
                'output_shape': list(layer.output_shape) if layer.output_shape else [1]
            })

        return operations

    def _convert_tensor_to_symbolic(self, tensor: Optional[torch.Tensor]) -> Optional[Dict[str, Any]]:
        """
        Convert PyTorch tensor to symbolic representation.

        Args:
            tensor: PyTorch tensor or None

        Returns:
            Symbolic tensor representation or None
        """
        if tensor is None:
            return None

        return {
            'type': 'symbolic_tensor',
            'shape': list(tensor.shape),
            'values': tensor.tolist(),
            'dtype': str(tensor.dtype),
            'requires_grad': tensor.requires_grad if hasattr(tensor, 'requires_grad') else False
        }

    def _create_symbolic_computation_graph(self, layer_computations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Create symbolic computation graph for SMT solver.

        Args:
            layer_computations: List of layer computation descriptions

        Returns:
            Symbolic computation graph
        """
        computation_graph = {
            'type': 'symbolic_computation_graph',
            'nodes': [],
            'edges': [],
            'execution_order': [],
            'dependencies': {},
            'constraints': []
        }

        # Create nodes for each layer
        for i, layer_comp in enumerate(layer_computations):
            node = {
                'node_id': layer_comp['layer_idx'],
                'node_type': 'spiking_layer' if layer_comp['is_spiking'] else 'linear_layer',
                'layer_name': layer_comp['layer_name'],
                'operations': layer_comp['symbolic_operations'],
                'input_dependencies': [layer_computations[i-1]['layer_idx']] if i > 0 else [],
                'output_consumers': [layer_computations[i+1]['layer_idx']] if i < len(layer_computations)-1 else []
            }
            computation_graph['nodes'].append(node)
            computation_graph['execution_order'].append(layer_comp['layer_idx'])

        # Create edges between layers
        for i in range(len(layer_computations) - 1):
            edge = {
                'source': layer_computations[i]['layer_idx'],
                'target': layer_computations[i+1]['layer_idx'],
                'data_type': 'spiking_pattern' if layer_computations[i]['is_spiking'] else 'continuous_tensor'
            }
            computation_graph['edges'].append(edge)

        # Add global constraints
        computation_graph['constraints'] = [
            'All spiking patterns must be binary (0 or 1)',
            'Time dimension must be consistent across all layers',
            f'Encoding scheme: {self.encoding_scheme}',
            f'Time steps: {self.time_steps}',
            'First-to-fire constraint: each neuron can spike at most once' if self.encoding_scheme == 'first-to-fire' else None
        ]
        computation_graph['constraints'] = [c for c in computation_graph['constraints'] if c is not None]

        return computation_graph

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