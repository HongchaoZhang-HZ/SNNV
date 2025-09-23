"""
Function handlers for layer-specific operations in SNN decomposition.

This module provides handlers for encoding inputs and processing different layer types.
"""

from typing import Optional, Dict, Any
import torch

from .SpikingPattern import SpikingPattern
from .EffectiveSynapses import EffectiveSynapses


def encode_input(
    input_tensor: torch.Tensor,
    encoding_scheme: str,
    time_steps: int,
    device: torch.device
) -> SpikingPattern:
    """
    Encode input to initial spiking pattern.

    Args:
        input_tensor: Input data (no batch dim)
        encoding_scheme: 'first-to-fire', 'rate-coding', or 'temporal-coding'
        time_steps: Number of timesteps
        device: Computation device

    Returns:
        SpikingPattern for input layer
    """
    input_flat = input_tensor.flatten()
    num_neurons = input_flat.numel()

    if encoding_scheme == "first-to-fire":
        normalized = (input_flat - input_flat.min()) / (input_flat.max() - input_flat.min() + 1e-8)
        spike_times = (normalized * (time_steps - 1)).long()

        spikes = torch.zeros(time_steps, num_neurons, dtype=torch.bool, device=device)
        for neuron_idx, t in enumerate(spike_times):
            if 0 <= t < time_steps:
                spikes[t, neuron_idx] = True

        pattern = SpikingPattern(time_steps, num_neurons, device=device)
        pattern.record_spikes(spikes)
        return pattern

    elif encoding_scheme == "rate-coding":
        normalized = torch.clamp(input_flat, 0, 1)
        rand_vals = torch.rand(time_steps, num_neurons, device=device)
        spikes = rand_vals < normalized.unsqueeze(0)

        pattern = SpikingPattern(time_steps, num_neurons, device=device)
        pattern.record_spikes(spikes)
        return pattern

    elif encoding_scheme == "temporal-coding":
        raise NotImplementedError("Temporal coding not yet implemented")

    else:
        raise ValueError(f"Unknown encoding scheme: {encoding_scheme}")


def propagate_through_lif(
    eff_syn: EffectiveSynapses,
    lif_params: Dict[str, Any],
    time_steps: int,
    record_membrane: bool = False,
    device: torch.device = None
) -> SpikingPattern:
    """
    Propagate through LIF layer using effective synapses.

    Args:
        eff_syn: EffectiveSynapses callable
        lif_params: Dict with 'beta', 'threshold', 'reset_mechanism'
        time_steps: Number of timesteps
        record_membrane: Whether to record voltages
        device: Computation device

    Returns:
        SpikingPattern of postsynaptic layer
    """
    beta = lif_params.get('beta', 0.9)
    threshold = lif_params.get('threshold', 1.0)

    if eff_syn.layer_type == 'linear':
        N_post = eff_syn.weights.shape[0]
    elif eff_syn.layer_type == 'conv2d':
        N_post = eff_syn.weights.shape[0]
    else:
        raise ValueError(f"Unsupported layer type: {eff_syn.layer_type}")

    if device is None:
        device = eff_syn.weights.device

    membrane = torch.zeros(N_post, device=device)

    all_spikes = torch.zeros(time_steps, N_post, dtype=torch.bool, device=device)
    all_membranes = None
    if record_membrane:
        all_membranes = torch.zeros(time_steps, N_post, dtype=torch.float32, device=device)

    for t in range(time_steps):
        current = eff_syn.propagate(t)

        if current.ndim > 1:
            current = current.flatten()

        membrane = beta * membrane + current

        spikes = (membrane >= threshold).float()

        membrane = membrane * (1 - spikes)

        all_spikes[t] = spikes.bool()
        if record_membrane:
            all_membranes[t] = membrane.clone()

    output_pattern = SpikingPattern(time_steps, N_post, device=device)
    output_pattern.record_spikes(all_spikes)

    if record_membrane:
        output_pattern.record_membrane(all_membranes)

    return output_pattern


def handle_conv2d(
    input_tensor: torch.Tensor,
    layer_params: Dict[str, Any],
    device: torch.device
) -> torch.Tensor:
    """
    Handle Conv2d layer (non-spiking).

    Args:
        input_tensor: Input tensor
        layer_params: Layer parameters
        device: Computation device

    Returns:
        Output tensor
    """
    weight = layer_params['weight'].to(device)
    bias = layer_params.get('bias')
    if bias is not None:
        bias = bias.to(device)

    stride = layer_params.get('stride', 1)
    padding = layer_params.get('padding', 0)
    dilation = layer_params.get('dilation', 1)

    if input_tensor.ndim == 1:
        raise ValueError("Conv2d requires spatial input, got 1D tensor")

    if input_tensor.ndim == 3:
        input_tensor = input_tensor.unsqueeze(0)

    output = torch.nn.functional.conv2d(
        input_tensor,
        weight,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation
    )

    return output.squeeze(0)


def handle_linear(
    input_tensor: torch.Tensor,
    layer_params: Dict[str, Any],
    device: torch.device
) -> torch.Tensor:
    """
    Handle Linear layer (non-spiking).

    Args:
        input_tensor: Input tensor
        layer_params: Layer parameters
        device: Computation device

    Returns:
        Output tensor
    """
    weight = layer_params['weight'].to(device)
    bias = layer_params.get('bias')
    if bias is not None:
        bias = bias.to(device)

    if input_tensor.ndim > 1:
        input_tensor = input_tensor.flatten()

    output = torch.nn.functional.linear(input_tensor, weight, bias)

    return output


def handle_pooling(
    input_tensor: torch.Tensor,
    layer_type: str,
    layer_params: Dict[str, Any],
    device: torch.device
) -> torch.Tensor:
    """
    Handle pooling layer (MaxPool, AvgPool).

    Args:
        input_tensor: Input tensor
        layer_type: 'MaxPool2d' or 'AvgPool2d'
        layer_params: Layer parameters
        device: Computation device

    Returns:
        Output tensor
    """
    kernel_size = layer_params.get('kernel_size', 2)
    stride = layer_params.get('stride')
    padding = layer_params.get('padding', 0)

    if input_tensor.ndim == 3:
        input_tensor = input_tensor.unsqueeze(0)

    if 'MaxPool' in layer_type:
        output = torch.nn.functional.max_pool2d(
            input_tensor,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        )
    elif 'AvgPool' in layer_type:
        output = torch.nn.functional.avg_pool2d(
            input_tensor,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        )
    else:
        raise ValueError(f"Unsupported pooling type: {layer_type}")

    return output.squeeze(0)