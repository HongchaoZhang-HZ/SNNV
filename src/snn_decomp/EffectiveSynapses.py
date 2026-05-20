"""
EffectiveSynapses class for on-demand synaptic propagation computation.

This module provides callable computation of effective synaptic weights based on
spiking patterns, enabling memory-efficient SNN decomposition.

Supports symbolic expressions via Star sets for formal verification.
"""

from typing import Optional, Dict, Any, Union
import torch
import numpy as np

try:
    import sympy as sp

    SYMPY_AVAILABLE = True
except ImportError:
    SYMPY_AVAILABLE = False
    sp = None

from .SpikingPattern import SpikingPattern


class EffectiveSynapses:
    """
    Callable class for on-demand effective weight computation.

    Does NOT store effective weights - computes W*P[t] when called.
    Acts as a function: eff_syn(timestep) -> effective_weights
    """

    def __init__(
        self,
        weights: torch.Tensor,
        presynaptic_pattern: SpikingPattern,
        layer_type: str = "linear",
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Initialize effective synapse callable.

        Args:
            weights: Weight tensor
                - Linear: (out_features, in_features)
                - Conv2d: (out_channels, in_channels, kH, kW)
            presynaptic_pattern: SpikingPattern from source layer
            layer_type: 'linear' or 'conv2d'
            bias: Optional bias tensor
        """
        self.weights = weights
        self.bias = bias
        self.presynaptic_pattern = presynaptic_pattern
        self.layer_type = layer_type.lower()

        self.T = presynaptic_pattern.num_timesteps
        self.N_pre = presynaptic_pattern.num_neurons

        if self.layer_type not in ["linear", "conv2d"]:
            raise ValueError(
                f"Unsupported layer_type: {layer_type}. Must be 'linear' or 'conv2d'"
            )

    def __call__(self, timestep: int) -> torch.Tensor:
        """
        Compute effective weights at timestep t (W masked by P[t]).

        Makes EffectiveSynapses callable: eff_syn(t) returns W*P[t]

        Args:
            timestep: Time index

        Returns:
            Effective weight matrix (float) with same shape as W
            - Zero rows/columns for non-spiking presynaptic neurons
            - Full weights for spiking presynaptic neurons
        """
        spike_mask = self.presynaptic_pattern.get_spike_mask(timestep)

        if self.layer_type == "linear":
            return self.weights * spike_mask.unsqueeze(0).float()

        elif self.layer_type == "conv2d":
            in_channels = self.weights.shape[1]
            channel_mask = spike_mask.view(in_channels, -1).any(dim=1)
            return self.weights * channel_mask.view(1, -1, 1, 1).float()

    def propagate(
        self, timestep: int, input_current: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute synaptic current to next layer at timestep t.

        This is what feeds into the LIF membrane potential.

        Args:
            timestep: Time index
            input_current: Optional pre-computed input (default: binary spikes)

        Returns:
            Synaptic current (out_features,) for Linear or (out_ch, H, W) for Conv2d
        """
        spikes = self.presynaptic_pattern.get_spikes(timestep)

        if input_current is None:
            input_current = spikes.float()

        if self.layer_type == "linear":
            current = torch.matmul(self.weights, input_current)

        elif self.layer_type == "conv2d":
            current = torch.nn.functional.conv2d(
                input_current.unsqueeze(0), self.weights, bias=self.bias
            ).squeeze(0)

        else:
            raise ValueError(f"Unsupported layer_type: {self.layer_type}")

        if self.bias is not None and self.layer_type == "linear":
            current = current + self.bias

        return current

    def propagate_star(self, spike_star, timestep: int):
        """
        Propagate a Star set through synaptic weights.

        Computes: I[t] = W · spike_star[t] + b
        where spike_star is a Star representing spiking states.

        Args:
            spike_star: Star set representing presynaptic spikes (from TemporalStar)
            timestep: Time index

        Returns:
            Star set representing synaptic currents

        Raises:
            ImportError: If Star class not available
        """
        # Import here to avoid circular dependency
        from .sets.star import Star

        if not isinstance(spike_star, Star):
            raise TypeError(f"Expected Star, got {type(spike_star)}")

        if self.layer_type != "linear":
            raise NotImplementedError(
                "Symbolic Star propagation only supported for linear layers"
            )

        # Convert weights to numpy
        W = self.weights.detach().cpu().numpy()
        b = self.bias.detach().cpu().numpy() if self.bias is not None else None

        # Apply affine map: I = W · x + b
        current_star = spike_star.affine_map(W, b)

        return current_star

    def get_active_synapses_over_time(self) -> torch.Tensor:
        """
        Track which synapses were active at ANY timestep.

        Warning: Iterates through all T timesteps - expensive!

        Returns:
            Binary mask same shape as W
        """
        active_mask = torch.zeros_like(self.weights, dtype=torch.bool)

        for t in range(self.T):
            eff_weights = self(t)
            active_mask |= eff_weights != 0

        return active_mask

    def compute_synapse_utilization(self) -> Dict[str, Any]:
        """
        Compute statistics on synapse usage over entire time series.

        Warning: Expensive - computes effective weights for all timesteps.

        Returns:
            Dictionary with:
                - total_synapses: int
                - active_synapses: int
                - utilization_rate: float
        """
        total_synapses = self.weights.numel()
        active_mask = self.get_active_synapses_over_time()
        active_synapses = active_mask.sum().item()

        return {
            "total_synapses": total_synapses,
            "active_synapses": active_synapses,
            "utilization_rate": active_synapses / total_synapses
            if total_synapses > 0
            else 0.0,
        }

    def compute_cumulative_effective_synapse(
        self, input_pattern: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute cumulative effective synapse over all timesteps.

        This computes: sum_t (W @ spike[t] + b)

        Args:
            input_pattern: Optional (T, N_pre) spike pattern tensor.
                          If None, uses self.presynaptic_pattern

        Returns:
            Cumulative effective synapse (output_dim,) tensor
        """
        if self.layer_type != "linear":
            raise NotImplementedError(
                "Cumulative effective synapse only supported for linear layers"
            )

        cumulative = torch.zeros(
            self.weights.shape[0], dtype=self.weights.dtype, device=self.weights.device
        )

        for t in range(self.T):
            if input_pattern is not None:
                # Use provided spike pattern
                spikes_t = input_pattern[t, :]
            else:
                # Use stored spiking pattern
                spikes_t = self.presynaptic_pattern.get_spikes(t).float()

            # Compute synaptic current at timestep t
            current_t = torch.matmul(self.weights, spikes_t)

            # Only add bias if there are actual spikes at this timestep
            if self.bias is not None and spikes_t.sum() > 0:
                current_t = current_t + self.bias

            cumulative += current_t

        return cumulative

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"EffectiveSynapses(layer_type={self.layer_type}, "
            f"weight_shape={tuple(self.weights.shape)}, "
            f"T={self.T}, N_pre={self.N_pre})"
        )
