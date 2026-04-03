"""
DecomposedLayer dataclass for storing layer-wise decomposition results.

This module provides a container for decomposed layer information including
parameters, spiking patterns, and metadata.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Tuple, List, Union
import torch
import numpy as np

from .SpikingPattern import SpikingPattern


@dataclass
class DecomposedLayer:
    """
    Container for a single decomposed layer.

    Stores layer parameters, spiking patterns, and metadata for independent analysis.
    For LIF layers, also stores LIF dynamics information for analysis.
    """

    layer_idx: int
    layer_name: str
    layer_type: str
    parameters: Dict[str, Any]
    input_shape: Tuple[int, ...]
    output_shape: Tuple[int, ...]
    is_spiking: bool
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    spiking_pattern: Optional[SpikingPattern] = None

    # LIF-specific information for analysis
    lif_dynamics: Optional[Dict[str, Any]] = None

    # Temporal set storage for visualization (set during propagate_temporal_zono)
    intermediate_temporal_sets: Optional[List[Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """
        Serialize to dictionary.

        Returns:
            Dictionary representation of the layer
        """
        result = {
            "layer_idx": self.layer_idx,
            "layer_name": self.layer_name,
            "layer_type": self.layer_type,
            "input_shape": self.input_shape,
            "output_shape": self.output_shape,
            "is_spiking": self.is_spiking,
            "device": str(self.device),
            "parameters": {},
        }

        for key, value in self.parameters.items():
            if isinstance(value, torch.Tensor):
                result["parameters"][key] = {
                    "type": "tensor",
                    "shape": tuple(value.shape),
                    "dtype": str(value.dtype),
                }
            else:
                result["parameters"][key] = value

        if self.spiking_pattern is not None:
            result["spiking_pattern"] = self.spiking_pattern.to_dict()

        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DecomposedLayer":
        """
        Deserialize from dictionary.

        Args:
            data: Dictionary representation

        Returns:
            DecomposedLayer instance
        """
        spiking_pattern = None
        if "spiking_pattern" in data and data["spiking_pattern"] is not None:
            pattern_data = data["spiking_pattern"]
            spiking_pattern = SpikingPattern(
                num_timesteps=pattern_data["num_timesteps"],
                num_neurons=pattern_data["num_neurons"],
            )

        return cls(
            layer_idx=data["layer_idx"],
            layer_name=data["layer_name"],
            layer_type=data["layer_type"],
            parameters=data["parameters"],
            input_shape=tuple(data["input_shape"]),
            output_shape=tuple(data["output_shape"]),
            is_spiking=data["is_spiking"],
            device=torch.device(data.get("device", "cpu")),
            spiking_pattern=spiking_pattern,
        )

    def analyze_lif_behavior(self) -> Optional[Dict[str, Any]]:
        """
        Analyze LIF neuron behavior and dynamics.

        Returns:
            Dictionary with LIF analysis results, None if not a spiking layer
        """
        if not self.is_spiking or self.lif_dynamics is None:
            return None

        analysis = {
            "parameters": {
                "beta": self.lif_dynamics.get("beta", 0.9),
                "threshold": self.lif_dynamics.get("threshold", 1.0),
                "encoding_scheme": self.lif_dynamics.get(
                    "encoding_scheme", "rate-coding"
                ),
                "time_steps": self.lif_dynamics.get("time_steps", 25),
            },
            "spiking_statistics": {},
            "temporal_analysis": {},
            "membrane_analysis": {},
        }

        if self.spiking_pattern is not None:
            spikes = self.spiking_pattern.to_dense()  # [time_steps, num_neurons]

            # Spiking statistics
            analysis["spiking_statistics"] = {
                "total_spikes": spikes.sum().item(),
                "spike_rate": self.spiking_pattern.get_spike_rate(),
                "active_neurons": (spikes.sum(dim=0) > 0).sum().item(),
                "silent_neurons": (spikes.sum(dim=0) == 0).sum().item(),
                "neurons_per_timestep": spikes.sum(dim=1).float().mean().item(),
                "max_simultaneous_spikes": spikes.sum(dim=1).max().item(),
            }

            # Temporal analysis
            spike_times = []
            for neuron_idx in range(spikes.shape[1]):
                neuron_spikes = torch.where(spikes[:, neuron_idx])[0]
                if len(neuron_spikes) > 0:
                    spike_times.append(neuron_spikes[0].item())  # First spike time
                else:
                    spike_times.append(-1)  # Never fired

            firing_neurons = [t for t in spike_times if t >= 0]
            analysis["temporal_analysis"] = {
                "spike_times": spike_times,
                "first_spike_time": min(firing_neurons) if firing_neurons else -1,
                "last_spike_time": max(firing_neurons) if firing_neurons else -1,
                "firing_duration": (max(firing_neurons) - min(firing_neurons) + 1)
                if len(firing_neurons) > 1
                else 0,
                "early_spikes": sum(1 for t in firing_neurons if t < 5),
                "late_spikes": sum(1 for t in firing_neurons if t >= 20),
            }

            # Membrane analysis (if available)
            if self.spiking_pattern.membrane_data is not None:
                membrane = (
                    self.spiking_pattern.membrane_data
                )  # [time_steps, num_neurons]
                analysis["membrane_analysis"] = {
                    "max_membrane": membrane.max().item(),
                    "min_membrane": membrane.min().item(),
                    "mean_membrane": membrane.mean().item(),
                    "threshold_crossings": (
                        membrane >= analysis["parameters"]["threshold"]
                    )
                    .sum()
                    .item(),
                    "subthreshold_activity": (membrane > 0).sum().item()
                    - analysis["spiking_statistics"]["total_spikes"],
                }

        return analysis

    def get_firing_pattern_summary(self) -> Optional[str]:
        """
        Get a human-readable summary of the firing pattern.

        Returns:
            String description of firing pattern, None if not spiking
        """
        if not self.is_spiking or self.spiking_pattern is None:
            return None

        spikes = self.spiking_pattern.to_dense()
        total_spikes = spikes.sum().item()

        if total_spikes == 0:
            return "Silent layer - no spikes"

        # Get spike times per neuron
        spike_times = []
        for neuron_idx in range(spikes.shape[1]):
            neuron_spikes = torch.where(spikes[:, neuron_idx])[0]
            if len(neuron_spikes) > 0:
                spike_times.append(neuron_spikes[0].item())
            else:
                spike_times.append(-1)

        firing_neurons = [t for t in spike_times if t >= 0]

        if len(firing_neurons) == 0:
            return "Silent layer - no active neurons"
        elif len(firing_neurons) == 1:
            return f"Single neuron firing at t={firing_neurons[0]}"
        elif len(set(firing_neurons)) == 1:
            return f"Synchronous firing - {len(firing_neurons)} neurons at t={firing_neurons[0]}"
        elif firing_neurons == sorted(firing_neurons):
            return f"Sequential firing - {len(firing_neurons)} neurons from t={min(firing_neurons)} to t={max(firing_neurons)}"
        else:
            return f"Mixed firing - {len(firing_neurons)} neurons with varied timing"

    def get_lif_time_constants(self) -> Optional[Dict[str, float]]:
        """
        Calculate LIF time constants and characteristic times.

        Returns:
            Dictionary with time constants, None if not LIF layer
        """
        if not self.is_spiking or self.lif_dynamics is None:
            return None

        beta = self.lif_dynamics.get("beta", 0.9)
        threshold = self.lif_dynamics.get("threshold", 1.0)

        # Time constant calculation: τ = -dt / ln(β)
        # Assuming dt = 1 (discrete time steps)
        tau_membrane = -1.0 / np.log(beta) if beta > 0 and beta < 1 else float("inf")

        return {
            "tau_membrane": tau_membrane,  # Membrane time constant
            "beta": beta,  # Leak factor
            "threshold": threshold,  # Firing threshold
            "decay_per_step": 1 - beta,  # Membrane decay per timestep
            "half_life": np.log(2) * tau_membrane
            if tau_membrane != float("inf")
            else float("inf"),
        }

    def compute_symbolic_effective_synapses(self, symbolic_spiking_pattern: Any) -> Any:
        """
        Compute effective synapses symbolically for SMT solver compatibility.

        Args:
            symbolic_spiking_pattern: SMT solver accepted symbolic representation of
                                    spiking pattern [time_steps, num_neurons]

        Returns:
            SMT solver accepted symbolic effective synapses representation

        Note:
            This function assumes the symbolic_spiking_pattern follows the same
            structure as our SpikingPattern but in symbolic form.
            The actual SMT operations depend on the specific SMT solver being used.
        """
        if not self.is_spiking:
            raise ValueError(f"Layer {self.layer_idx} is not a spiking layer")

        # Get layer parameters for symbolic computation
        beta = self.lif_dynamics.get("beta", 0.9) if self.lif_dynamics else 0.9
        threshold = (
            self.lif_dynamics.get("threshold", 1.0) if self.lif_dynamics else 1.0
        )
        time_steps = (
            self.lif_dynamics.get("time_steps", 25) if self.lif_dynamics else 25
        )
        encoding_scheme = (
            self.lif_dynamics.get("encoding_scheme", "rate-coding")
            if self.lif_dynamics
            else "rate-coding"
        )

        # Create symbolic effective synapses structure
        # This is a placeholder structure that should be compatible with SMT solvers
        symbolic_effective_synapses = {
            "type": "symbolic_effective_synapses",
            "layer_idx": self.layer_idx,
            "layer_name": self.layer_name,
            "layer_type": self.layer_type,
            "parameters": {
                "beta": beta,
                "threshold": threshold,
                "time_steps": time_steps,
                "encoding_scheme": encoding_scheme,
            },
            "input_pattern": symbolic_spiking_pattern,
            "weights": self._get_symbolic_weights(),
            "bias": self._get_symbolic_bias(),
            "computation_type": "symbolic",
            "symbolic_operations": self._generate_symbolic_operations(
                symbolic_spiking_pattern
            ),
        }

        return symbolic_effective_synapses

    def _get_symbolic_weights(self) -> Any:
        """
        Get weights in SMT symbolic form.

        Returns:
            SMT compatible symbolic weights representation
        """
        if "weight" in self.parameters:
            # Convert PyTorch weights to symbolic representation
            # This is a placeholder - actual implementation depends on SMT solver
            weights = self.parameters["weight"]
            return {
                "type": "symbolic_tensor",
                "shape": list(weights.shape),
                "values": weights.tolist(),  # Convert to list for SMT compatibility
                "dtype": "float32",
            }
        return None

    def _get_symbolic_bias(self) -> Any:
        """
        Get bias in SMT symbolic form.

        Returns:
            SMT compatible symbolic bias representation
        """
        if "bias" in self.parameters and self.parameters["bias"] is not None:
            bias = self.parameters["bias"]
            return {
                "type": "symbolic_tensor",
                "shape": list(bias.shape),
                "values": bias.tolist(),
                "dtype": "float32",
            }
        return None

    def _generate_symbolic_operations(
        self, symbolic_spiking_pattern: Any
    ) -> List[Dict[str, Any]]:
        """
        Generate symbolic operations for effective synapses computation.

        Args:
            symbolic_spiking_pattern: Input symbolic pattern

        Returns:
            List of symbolic operations compatible with SMT solvers
        """
        operations = []

        # Get parameters
        beta = self.lif_dynamics.get("beta", 0.9) if self.lif_dynamics else 0.9
        threshold = (
            self.lif_dynamics.get("threshold", 1.0) if self.lif_dynamics else 1.0
        )
        time_steps = (
            self.lif_dynamics.get("time_steps", 25) if self.lif_dynamics else 25
        )
        encoding_scheme = (
            self.lif_dynamics.get("encoding_scheme", "rate-coding")
            if self.lif_dynamics
            else "rate-coding"
        )

        # Define symbolic operations for effective synapses computation
        # This follows the same logic as in fcnhandler but in symbolic form

        # 1. Initialize symbolic variables
        operations.append(
            {
                "operation": "initialize",
                "variables": {
                    "membrane": {
                        "type": "symbolic_tensor",
                        "shape": [self.output_shape[1]] if self.output_shape else [1],
                    },
                    "has_fired": {
                        "type": "symbolic_tensor",
                        "shape": [self.output_shape[1]] if self.output_shape else [1],
                        "dtype": "bool",
                    },
                    "output_spikes": {
                        "type": "symbolic_tensor",
                        "shape": [time_steps, self.output_shape[1]]
                        if self.output_shape
                        else [time_steps, 1],
                    },
                },
            }
        )

        # 2. Time loop operations (symbolic)
        for t in range(time_steps):
            # Compute current input at timestep t
            operations.append(
                {
                    "operation": "compute_current",
                    "timestep": t,
                    "formula": "current[t] = weights * input_pattern[t] + bias",
                    "inputs": ["input_pattern", "weights", "bias"],
                    "output": f"current_{t}",
                }
            )

            # Update membrane potential
            if encoding_scheme == "first-to-fire":
                operations.append(
                    {
                        "operation": "update_membrane_first_to_fire",
                        "timestep": t,
                        "formula": "membrane = where(has_fired, membrane, beta * membrane + current)",
                        "parameters": {"beta": beta},
                        "inputs": [f"current_{t}", "membrane", "has_fired"],
                        "output": f"membrane_{t}",
                    }
                )
            else:
                operations.append(
                    {
                        "operation": "update_membrane_rate_coding",
                        "timestep": t,
                        "formula": "membrane = beta * membrane + current",
                        "parameters": {"beta": beta},
                        "inputs": [f"current_{t}", "membrane"],
                        "output": f"membrane_{t}",
                    }
                )

            # Compute spikes
            operations.append(
                {
                    "operation": "compute_spikes",
                    "timestep": t,
                    "formula": "spikes = (membrane >= threshold)",
                    "parameters": {"threshold": threshold},
                    "inputs": [f"membrane_{t}"],
                    "output": f"spikes_{t}",
                }
            )

            # Handle first-to-fire constraint
            if encoding_scheme == "first-to-fire":
                operations.append(
                    {
                        "operation": "apply_first_to_fire",
                        "timestep": t,
                        "formula": "spikes = where(has_fired, 0, spikes); has_fired = has_fired | (spikes > 0)",
                        "inputs": [f"spikes_{t}", "has_fired"],
                        "outputs": [f"spikes_{t}_final", f"has_fired_{t}"],
                    }
                )

            # Reset membrane
            operations.append(
                {
                    "operation": "reset_membrane",
                    "timestep": t,
                    "formula": "membrane = membrane - spikes * threshold",
                    "parameters": {"threshold": threshold},
                    "inputs": [
                        f"membrane_{t}",
                        f"spikes_{t}_final"
                        if encoding_scheme == "first-to-fire"
                        else f"spikes_{t}",
                    ],
                    "output": f"membrane_{t}_final",
                }
            )

        # 3. Final output aggregation
        operations.append(
            {
                "operation": "aggregate_output",
                "formula": "output = stack([spikes_0, spikes_1, ..., spikes_T])",
                "inputs": [
                    f"spikes_{t}_final"
                    if encoding_scheme == "first-to-fire"
                    else f"spikes_{t}"
                    for t in range(time_steps)
                ],
                "output": "symbolic_effective_synapses_output",
            }
        )

        return operations

    def propagate_temporal_zono(
        self, input_tzono, symbolic: bool = False, is_final_linear: bool = False
    ):
        """
        Propagate temporal zonotope through this layer.

        Args:
            input_tzono: Input TemporalZono
            symbolic: Whether to use symbolic computation

        Returns:
            Output TemporalZono after layer propagation

        Raises:
            NotImplementedError: If layer type not supported yet
        """
        # Import here to avoid circular dependency
        from .sets.temporal_zono import TemporalZono

        if not isinstance(input_tzono, TemporalZono):
            raise TypeError(f"Expected TemporalZono, got {type(input_tzono)}")

        # Store input temporal set for visualization
        if self.intermediate_temporal_sets is None:
            self.intermediate_temporal_sets = []
        self.intermediate_temporal_sets.append(
            {"stage": "input", "temporal_zono": input_tzono}
        )

        # Dispatch to layer-specific method
        if self.layer_type in ["Linear", "linear"]:
            output_tzono = self._propagate_linear(input_tzono, symbolic, is_final_linear)
        elif self.layer_type in ["Conv2d", "conv2d"]:
            output_tzono = self._propagate_conv2d(input_tzono, symbolic)
        elif self.layer_type in ["Leaky", "leaky", "LIF", "lif"]:
            output_tzono = self._propagate_lif(input_tzono, symbolic)
        elif self.layer_type in ["MaxPool2d", "maxpool2d"]:
            output_tzono = self._propagate_maxpool(input_tzono, symbolic)
        else:
            raise NotImplementedError(
                f"Temporal propagation not implemented for layer type: {self.layer_type}"
            )

        # Store output temporal set for visualization
        self.intermediate_temporal_sets.append(
            {"stage": "output", "temporal_zono": output_tzono}
        )

        return output_tzono

    def _propagate_linear(
        self, input_tzono, symbolic: bool = False, is_final_linear: bool = False
    ):
        """
        Propagate through Linear layer.

        Args:
            input_tzono: Input TemporalZono
            symbolic: Whether to use symbolic computation

        Returns:
            Output TemporalZono
        """
        # Prepare layer info for TemporalZono propagation
        layer_info = {
            "type": "linear",
            "weights": self.parameters.get("weight"),
            "bias": self.parameters.get("bias"),
            "is_final_linear": is_final_linear,
        }

        # Delegate to TemporalZono's propagation method
        return input_tzono.propagate_through_layer(layer_info, symbolic=symbolic)

    def _propagate_conv2d(self, input_tzono, symbolic: bool = False):
        """
        Propagate through Conv2d layer.

        Args:
            input_tzono: Input TemporalZono
            symbolic: Whether to use symbolic computation

        Returns:
            Output TemporalZono

        Note:
            Spatial convolution with temporal propagation.
            For now, delegates to TemporalZono which raises NotImplementedError.
        """
        layer_info = {
            "type": "conv2d",
            "weights": self.parameters.get("weight"),
            "bias": self.parameters.get("bias"),
            "stride": self.parameters.get("stride", 1),
            "padding": self.parameters.get("padding", 0),
        }

        return input_tzono.propagate_through_layer(layer_info, symbolic=symbolic)

    def _propagate_lif(self, input_tzono, symbolic: bool = False):
        """
        Propagate through LIF layer.

        Args:
            input_tzono: Input TemporalZono
            symbolic: Whether to use symbolic computation

        Returns:
            Output TemporalZono

        Note:
            For numeric mode: Simulates vertices and constructs output Star.
            For symbolic mode: Propagates SymPy expressions through LIF dynamics.
        """
        if self.lif_dynamics is None:
            raise ValueError(f"LIF layer {self.layer_idx} has no LIF dynamics info")

        layer_info = {
            "type": "lif",
            "beta": self.lif_dynamics.get("beta", 0.9),
            "threshold": self.lif_dynamics.get("threshold", 1.0),
            "encoding_scheme": self.lif_dynamics.get("encoding_scheme", "rate-coding"),
            "relaxed": self.lif_dynamics.get("relaxed", False),
        }

        return input_tzono.propagate_through_layer(layer_info, symbolic=symbolic)

    def _propagate_maxpool(self, input_tzono, symbolic: bool = False):
        """
        Propagate through MaxPool2d layer.

        Args:
            input_tzono: Input TemporalZono
            symbolic: Whether to use symbolic computation

        Returns:
            Output TemporalZono

        Note:
            Deferred to later implementation.
        """
        layer_info = {
            "type": "maxpool2d",
            "kernel_size": self.parameters.get("kernel_size", 2),
            "stride": self.parameters.get("stride", 2),
        }

        return input_tzono.propagate_through_layer(layer_info, symbolic=symbolic)

    def __repr__(self) -> str:
        """String representation."""
        spike_info = ""
        if self.spiking_pattern is not None:
            spike_info = f", spike_rate={self.spiking_pattern.get_spike_rate():.2%}"

        lif_info = ""
        if self.lif_dynamics is not None:
            lif_info = f", lif_params=β{self.lif_dynamics.get('beta', '?')}_θ{self.lif_dynamics.get('threshold', '?')}"

        return (
            f"DecomposedLayer(idx={self.layer_idx}, name='{self.layer_name}', "
            f"type={self.layer_type}, is_spiking={self.is_spiking}{spike_info}{lif_info})"
        )
