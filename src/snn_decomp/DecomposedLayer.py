"""
DecomposedLayer dataclass for storing layer-wise decomposition results.

This module provides a container for decomposed layer information including
parameters, spiking patterns, and metadata.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Tuple
import torch

from .SpikingPattern import SpikingPattern


@dataclass
class DecomposedLayer:
    """
    Container for a single decomposed layer.

    Stores layer parameters, spiking patterns, and metadata for independent analysis.
    """

    layer_idx: int
    layer_name: str
    layer_type: str
    parameters: Dict[str, Any]
    input_shape: Tuple[int, ...]
    output_shape: Tuple[int, ...]
    is_spiking: bool
    device: torch.device = field(default_factory=lambda: torch.device('cpu'))
    spiking_pattern: Optional[SpikingPattern] = None

    def to_dict(self) -> Dict[str, Any]:
        """
        Serialize to dictionary.

        Returns:
            Dictionary representation of the layer
        """
        result = {
            'layer_idx': self.layer_idx,
            'layer_name': self.layer_name,
            'layer_type': self.layer_type,
            'input_shape': self.input_shape,
            'output_shape': self.output_shape,
            'is_spiking': self.is_spiking,
            'device': str(self.device),
            'parameters': {}
        }

        for key, value in self.parameters.items():
            if isinstance(value, torch.Tensor):
                result['parameters'][key] = {
                    'type': 'tensor',
                    'shape': tuple(value.shape),
                    'dtype': str(value.dtype)
                }
            else:
                result['parameters'][key] = value

        if self.spiking_pattern is not None:
            result['spiking_pattern'] = self.spiking_pattern.to_dict()

        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DecomposedLayer':
        """
        Deserialize from dictionary.

        Args:
            data: Dictionary representation

        Returns:
            DecomposedLayer instance
        """
        spiking_pattern = None
        if 'spiking_pattern' in data and data['spiking_pattern'] is not None:
            pattern_data = data['spiking_pattern']
            spiking_pattern = SpikingPattern(
                num_timesteps=pattern_data['num_timesteps'],
                num_neurons=pattern_data['num_neurons']
            )

        return cls(
            layer_idx=data['layer_idx'],
            layer_name=data['layer_name'],
            layer_type=data['layer_type'],
            parameters=data['parameters'],
            input_shape=tuple(data['input_shape']),
            output_shape=tuple(data['output_shape']),
            is_spiking=data['is_spiking'],
            device=torch.device(data.get('device', 'cpu')),
            spiking_pattern=spiking_pattern
        )

    def __repr__(self) -> str:
        """String representation."""
        spike_info = ""
        if self.spiking_pattern is not None:
            spike_info = f", spike_rate={self.spiking_pattern.get_spike_rate():.2%}"

        return (
            f"DecomposedLayer(idx={self.layer_idx}, name='{self.layer_name}', "
            f"type={self.layer_type}, is_spiking={self.is_spiking}{spike_info})"
        )