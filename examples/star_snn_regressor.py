"""
Star-set reachability demo for the SNN regressor.

This example loads the trained sinusoidal SNN regressor, wraps it with
``SNNContainer`` for architecture inspection, then:
    1. Builds a small Star set around an anchor input point
    2. Enumerates the star's vertices and simulates each point exactly
       while recording SpikingPattern and EffectiveSynapses data per layer
    3. Compares the vertex-derived output interval with Monte Carlo samples
       drawn from the same star
    4. Visualizes how the exact star envelope aligns with sampled outputs

Run with:
    uv run python examples/star_snn_regressor.py --show
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import itertools

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import torch
from matplotlib.patches import Rectangle

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snn_regressor_sin import SNNRegressor, decode_output, encode_first_to_fire
from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.sets import Star
from src.snn_decomp.EffectiveSynapses import EffectiveSynapses
from src.snn_decomp.SpikingPattern import SpikingPattern

STATE_SPACE_RANGE = (-np.pi, np.pi)


@dataclass
class StarReachabilityResult:
    """Container for reachability artifacts used during plotting."""

    input_star: Star
    anchor_point: np.ndarray
    anchor_output: float
    anchor_patterns: Dict[str, np.ndarray]
    anchor_effective_synapses: Dict[str, np.ndarray]
    vertex_points: np.ndarray
    vertex_outputs: np.ndarray
    vertex_patterns: List[Dict[str, np.ndarray]]
    vertex_effective_synapses: List[Dict[str, np.ndarray]]
    derived_spike_times: List[Tuple[int, ...]]
    derived_outputs: np.ndarray
    derived_effective_synapses: List[Dict[str, np.ndarray]]
    derived_patterns: List[Dict[str, np.ndarray]]
    sampled_inputs: np.ndarray
    sampled_outputs: np.ndarray
    vertex_range: Tuple[float, float]
    sample_range: Tuple[float, float]


def _load_checkpoint(checkpoint_path: Path) -> dict:
    """Load checkpoint dictionary with torch while keeping it on CPU."""

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # torch.load is required; keep this isolated for easier mocking/testing.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in checkpoint:
        raise ValueError(
            "Checkpoint does not contain 'model_state_dict'. "
            "Expected dict produced by snn_regressor_sin.py"
        )
    return checkpoint


def load_model_with_container(
    checkpoint_path: Path, encoding_scheme: str = "first-to-fire"
) -> tuple[SNNRegressor, dict, SNNContainer]:
    """
    Load the trained SNN regressor and wrap it with SNNContainer.

    The stored checkpoint only contains a state_dict, so we rebuild the
    ``SNNRegressor`` architecture using the saved configuration before
    creating the container. We still attempt to load directly through the
    container API for completeness.
    """

    checkpoint_path = checkpoint_path.resolve()

    try:
        container = SNNContainer(
            str(checkpoint_path), encoding_scheme=encoding_scheme, time_steps=None
        )
        model = container.model  # type: ignore[attr-defined]
        checkpoint = {"config": {"num_steps": container.time_steps}}
        return model, checkpoint, container
    except Exception as exc:
        print(
            "Direct SNNContainer loading failed; reconstructing model "
            f"from state_dict ({exc})."
        )
        checkpoint = _load_checkpoint(checkpoint_path)

    config = checkpoint.get("config", {})
    beta = config.get("beta", 0.9)
    num_steps = config.get("num_steps", 25)

    model = SNNRegressor(beta=beta, num_steps=num_steps)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    container = SNNContainer(
        model=model,
        encoding_scheme=encoding_scheme,
        time_steps=num_steps,
    )
    return model, checkpoint, container


def build_input_star(anchor: np.ndarray, epsilon: float) -> Star:
    """Create an axis-aligned Star set around the anchor input."""

    anchor = anchor.astype(np.float64)
    lb = anchor - epsilon
    ub = anchor + epsilon
    return Star.from_bounds(lb, ub)


def enumerate_star_vertices(star: Star) -> np.ndarray:
    """Enumerate vertices of an axis-aligned box Star."""

    if star.state_lb is None or star.state_ub is None:
        raise ValueError("Star must provide cached bounds to enumerate vertices.")

    lb = star.state_lb
    ub = star.state_ub
    if lb.shape != ub.shape:
        raise ValueError("Lower and upper bounds must share the same shape.")

    bounds = [(lb[i], ub[i]) for i in range(lb.shape[0])]
    meshes = np.meshgrid(*[[low, high] for low, high in bounds], indexing="ij")
    vertices = np.stack(meshes, axis=-1).reshape(-1, lb.shape[0])
    return vertices



def construct_encoded_from_spike_times(
    spike_times: Tuple[int, ...],
    num_steps: int,
    sigma: float = 1.5,  # Kept for signature compatibility, but unused
) -> torch.Tensor:
    """Construct binary spike trains with spikes at specified times."""

    num_features = len(spike_times)
    spikes = torch.zeros(num_features, num_steps, dtype=torch.float32)
    for i, t in enumerate(spike_times):
        if 0 <= t < num_steps:
            spikes[i, int(t)] = 1.0
    return spikes  # (features, time_steps)


def _first_to_fire_boolean_spikes(encoded: torch.Tensor) -> torch.Tensor:
    """
    Convert first-to-fire encoded spikes to boolean format.

    Args:
        encoded: Spike tensor of shape (features, time_steps)

    Returns:
        Boolean spike tensor of shape (time_steps, features)
    """
    # The encoding produces binary spikes (0 or 1)
    # Convert to boolean and transpose to (time_steps, features)
    return (encoded > 0.5).transpose(0, 1).bool()


def simulate_point_with_effective_synapses(
    model: SNNRegressor,
    container: SNNContainer,
    point: Optional[np.ndarray],
    device: torch.device,
    *,
    encoded_override: Optional[torch.Tensor] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Simulate a single input point, capturing spiking patterns and effective
    synaptic currents at every time step.
    """

    num_steps = container.time_steps or model.num_steps  # type: ignore[attr-defined]

    if encoded_override is not None:
        if encoded_override.ndim == 2:
            encoded = encoded_override.unsqueeze(0).to(device)
        elif encoded_override.ndim == 3:
            encoded = encoded_override.to(device)
        else:
            raise ValueError(
                "encoded_override must have shape (features, T) or (1, features, T)"
            )
    else:
        if point is None:
            raise ValueError("point must be provided when encoded_override is None")
        point_tensor = torch.tensor(point, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            encoded = encode_first_to_fire(point_tensor, num_steps=num_steps)

    encoded_feat = encoded.squeeze(0).to(device)  # (features, time_steps)
    encoded_steps = encoded_feat.transpose(0, 1).contiguous()  # (time_steps, features)

    if verbose and point is not None:
        print(f"\n{'='*80}")
        print(f"DETAILED STEP-BY-STEP SIMULATION")
        print(f"{'='*80}")
        print(f"\n[STEP 0] Raw Input:")
        print(f"  Input point: {point}")
        print(f"  Shape: {point.shape}")

        print(f"\n[STEP 1] First-to-Fire Encoding:")
        spike_times = encoded_feat.argmax(dim=1).cpu().numpy()
        print(f"  Spike times for each feature: {spike_times}")
        print(f"  Encoded shape: {encoded_feat.shape} (features x time_steps)")
        for feat_idx in range(encoded_feat.shape[0]):
            spike_t = spike_times[feat_idx]
            print(f"    Feature {feat_idx}: spikes at t={spike_t}")

    input_spike_bool = _first_to_fire_boolean_spikes(encoded_feat)
    input_pattern = SpikingPattern(num_steps, encoded_feat.shape[0], device=device)
    input_pattern.record_spikes(input_spike_bool.to(device))

    mem1 = model.lif1.init_leaky()
    mem2 = model.lif2.init_leaky()

    fc1_outputs: List[torch.Tensor] = []
    lif1_spikes: List[torch.Tensor] = []
    fc2_outputs: List[torch.Tensor] = []
    lif2_spikes: List[torch.Tensor] = []
    fc3_outputs: List[torch.Tensor] = []

    with torch.no_grad():
        for t in range(num_steps):
            x_t = encoded[:, :, t]

            cur1 = model.fc1(x_t)
            spk1, mem1 = model.lif1(cur1, mem1)

            cur2 = model.fc2(spk1)
            spk2, mem2 = model.lif2(cur2, mem2)

            out = model.fc3(spk2)

            if verbose and point is not None and t < 5:  # Show first 5 timesteps
                print(f"\n[TIMESTEP t={t}]")
                print(f"  Input spikes: {x_t.squeeze().cpu().numpy()}")
                print(f"  FC1 (Linear):")
                print(f"    Current (before LIF): mean={cur1.mean().item():.4f}, "
                      f"std={cur1.std().item():.4f}, "
                      f"range=[{cur1.min().item():.4f}, {cur1.max().item():.4f}]")
                print(f"  LIF1 (Leaky Integrate-and-Fire):")
                print(f"    Membrane potential: mean={mem1.mean().item():.4f}, "
                      f"std={mem1.std().item():.4f}")
                print(f"    Spikes: {spk1.sum().item():.0f}/{spk1.numel()} neurons fired")
                print(f"  FC2 (Linear):")
                print(f"    Current (before LIF): mean={cur2.mean().item():.4f}, "
                      f"std={cur2.std().item():.4f}, "
                      f"range=[{cur2.min().item():.4f}, {cur2.max().item():.4f}]")
                print(f"  LIF2 (Leaky Integrate-and-Fire):")
                print(f"    Membrane potential: mean={mem2.mean().item():.4f}, "
                      f"std={mem2.std().item():.4f}")
                print(f"    Spikes: {spk2.sum().item():.0f}/{spk2.numel()} neurons fired")
                print(f"  FC3 (Output Linear):")
                print(f"    Output: {out.squeeze().item():.6f}")

            fc1_outputs.append(cur1.squeeze(0))
            lif1_spikes.append(spk1.squeeze(0))
            fc2_outputs.append(cur2.squeeze(0))
            lif2_spikes.append(spk2.squeeze(0))
            fc3_outputs.append(out.squeeze(0))

    fc1_stack = torch.stack(fc1_outputs, dim=0)
    lif1_stack = torch.stack(lif1_spikes, dim=0).bool()
    fc2_stack = torch.stack(fc2_outputs, dim=0)
    lif2_stack = torch.stack(lif2_spikes, dim=0).bool()
    fc3_stack = torch.stack(fc3_outputs, dim=0)

    pattern_lif1 = SpikingPattern(num_steps, lif1_stack.shape[1], device=device)
    pattern_lif1.record_spikes(lif1_stack)

    pattern_lif2 = SpikingPattern(num_steps, lif2_stack.shape[1], device=device)
    pattern_lif2.record_spikes(lif2_stack)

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

    fc3_series = fc3_stack.detach().cpu().numpy()
    decoded_output = (
        decode_output(fc3_stack.unsqueeze(1)).detach().cpu().squeeze().item()
    )

    if verbose and point is not None:
        print(f"\n[FINAL OUTPUT]")
        print(f"  FC3 outputs over time (first 5): {fc3_series[:5].flatten()}")
        print(f"  FC3 outputs statistics:")
        print(f"    Mean: {fc3_series.mean():.6f}")
        print(f"    Std: {fc3_series.std():.6f}")
        print(f"    Range: [{fc3_series.min():.6f}, {fc3_series.max():.6f}]")
        print(f"  Decoded output (time-averaged): {decoded_output:.6f}")

        print(f"\n[SPIKING PATTERNS]")
        for layer_name in ["input", "lif1", "lif2"]:
            pattern = input_pattern if layer_name == "input" else (pattern_lif1 if layer_name == "lif1" else pattern_lif2)
            pattern_dense = pattern.to_dense().cpu().numpy()
            total_spikes = pattern_dense.sum()
            neurons_fired = (pattern_dense.sum(axis=0) > 0).sum()
            print(f"  {layer_name}:")
            print(f"    Total spikes: {total_spikes:.0f}")
            print(f"    Neurons that fired: {neurons_fired}/{pattern_dense.shape[1]}")

        print(f"\n[EFFECTIVE SYNAPSES]")
        eff_input_currents = np.stack(eff_currents_input, axis=0)
        eff_hidden_currents = np.stack(eff_currents_hidden, axis=0)
        eff_output_currents = np.stack(eff_currents_output, axis=0)
        print(f"  input->lif1: shape={eff_input_currents.shape}")
        print(f"    L2 norms per timestep (first 5): {np.linalg.norm(eff_input_currents[:5], axis=1)}")
        print(f"  lif1->lif2: shape={eff_hidden_currents.shape}")
        print(f"    L2 norms per timestep (first 5): {np.linalg.norm(eff_hidden_currents[:5], axis=1)}")
        print(f"  lif2->output: shape={eff_output_currents.shape}")
        print(f"    Values per timestep (first 5): {eff_output_currents[:5].flatten()}")
        print(f"{'='*80}\n")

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


def decode_from_effective(currents: np.ndarray) -> float:
    """
    Decode scalar output from recorded effective synapse currents.

    Args:
        currents: Array of shape (time_steps, output_dim)
    """

    tensor = torch.from_numpy(currents.astype(np.float32))
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(-1)

    with torch.no_grad():
        decoded = decode_output(tensor.unsqueeze(1))

    return float(decoded.squeeze().item())


def sample_network_outputs(
    model: SNNRegressor,
    container: SNNContainer,
    points: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Evaluate the SNN on each point using the exact propagation pipeline."""

    outputs = []
    for point in points:
        result = simulate_point_with_effective_synapses(model, container, point, device)
        outputs.append(decode_from_effective(result["effective_synapses"]["lif2->output"]))
    return np.array(outputs, dtype=np.float64)


def collect_layer_activations(
    model: SNNRegressor,
    container: SNNContainer,
    points: np.ndarray,
    device: torch.device,
    num_steps: int,
) -> Dict[str, np.ndarray]:
    """
    Collect activations at each layer for all sample points.

    Returns:
        Dictionary mapping layer names to activation arrays of shape
        (num_samples, layer_dim, time_steps)
    """
    num_samples = len(points)
    input_dim = points.shape[1]

    # Initialize storage for each layer
    layer_activations = {
        'input': np.zeros((num_samples, input_dim, num_steps)),
        'fc1': np.zeros((num_samples, 32, num_steps)),
        'lif1': np.zeros((num_samples, 32, num_steps)),
        'fc2': np.zeros((num_samples, 32, num_steps)),
        'lif2': np.zeros((num_samples, 32, num_steps)),
        'fc3': np.zeros((num_samples, 1, num_steps)),
    }

    model = model.to(device)
    model.eval()

    for sample_idx, point in enumerate(points):
        point_tensor = torch.tensor(point, dtype=torch.float32, device=device).unsqueeze(0)

        with torch.no_grad():
            encoded = encode_first_to_fire(point_tensor, num_steps=num_steps)

        # Store input encoding
        layer_activations['input'][sample_idx] = encoded.squeeze(0).cpu().numpy()

        encoded_feat = encoded.squeeze(0).to(device)
        mem1 = model.lif1.init_leaky()
        mem2 = model.lif2.init_leaky()

        with torch.no_grad():
            for t in range(num_steps):
                x_t = encoded[:, :, t]

                cur1 = model.fc1(x_t)
                spk1, mem1 = model.lif1(cur1, mem1)

                cur2 = model.fc2(spk1)
                spk2, mem2 = model.lif2(cur2, mem2)

                out = model.fc3(spk2)

                # Store activations at this timestep
                layer_activations['fc1'][sample_idx, :, t] = cur1.squeeze(0).cpu().numpy()
                layer_activations['lif1'][sample_idx, :, t] = spk1.squeeze(0).cpu().numpy()
                layer_activations['fc2'][sample_idx, :, t] = cur2.squeeze(0).cpu().numpy()
                layer_activations['lif2'][sample_idx, :, t] = spk2.squeeze(0).cpu().numpy()
                layer_activations['fc3'][sample_idx, :, t] = out.squeeze(0).cpu().numpy()

    return layer_activations


def verify_soundness(
    vertex_range: Tuple[float, float],
    sampled_outputs: np.ndarray,
    tolerance: float = 1e-6,
) -> Dict[str, Any]:
    """
    Verify if the star set provides a sound (complete) overapproximation.

    A sound overapproximation means all sampled outputs should be contained
    within the vertex-derived range (with small numerical tolerance).

    Args:
        vertex_range: (min, max) output range from vertex enumeration
        sampled_outputs: Array of sampled outputs from the star set
        tolerance: Numerical tolerance for boundary checks

    Returns:
        Dictionary with verification results including:
        - is_sound: Whether all samples are contained
        - violations: Number of samples outside the range
        - max_violation: Maximum distance outside the range
    """
    vmin, vmax = vertex_range

    # Check for violations (samples outside the vertex range)
    below_min = sampled_outputs < (vmin - tolerance)
    above_max = sampled_outputs > (vmax + tolerance)

    violations_below = below_min.sum()
    violations_above = above_max.sum()
    total_violations = violations_below + violations_above

    # Calculate maximum violation distance
    if violations_below > 0:
        max_violation_below = (vmin - sampled_outputs[below_min]).max()
    else:
        max_violation_below = 0.0

    if violations_above > 0:
        max_violation_above = (sampled_outputs[above_max] - vmax).max()
    else:
        max_violation_above = 0.0

    max_violation = max(max_violation_below, max_violation_above)

    is_sound = (total_violations == 0)

    # Calculate coverage metrics
    sample_min = sampled_outputs.min()
    sample_max = sampled_outputs.max()
    sample_range_width = sample_max - sample_min
    vertex_range_width = vmax - vmin

    # Tightness: how much of the vertex range is actually covered by samples
    if vertex_range_width > 0:
        tightness = sample_range_width / vertex_range_width
    else:
        tightness = 1.0 if sample_range_width == 0 else float('inf')

    return {
        "is_sound": is_sound,
        "total_violations": int(total_violations),
        "violations_below": int(violations_below),
        "violations_above": int(violations_above),
        "max_violation": float(max_violation),
        "vertex_range": vertex_range,
        "sample_range": (float(sample_min), float(sample_max)),
        "tightness": float(tightness),
        "num_samples": len(sampled_outputs),
    }


def compute_reachability(
    model: SNNRegressor,
    container: SNNContainer,
    anchor: np.ndarray,
    epsilon: float,
    n_samples: int,
    verbose: bool = False,
) -> StarReachabilityResult:
    """Perform star-set propagation and Monte Carlo sampling."""

    device = torch.device("cpu")

    model = model.to(device)
    model.eval()

    input_star = build_input_star(anchor, epsilon)

    # Simulate anchor point with verbose output if requested
    anchor_result = simulate_point_with_effective_synapses(
        model=model,
        container=container,
        point=anchor,
        device=device,
        verbose=verbose,
    )
    anchor_output = decode_from_effective(
        anchor_result["effective_synapses"]["lif2->output"]
    )

    vertices = enumerate_star_vertices(input_star)
    vertex_results = [
        simulate_point_with_effective_synapses(model, container, vertex, device)
        for vertex in vertices
    ]

    vertex_outputs = np.array(
        [
            decode_from_effective(res["effective_synapses"]["lif2->output"])
            for res in vertex_results
        ],
        dtype=np.float64,
    )

    # Derive additional spike patterns between vertex extremes
    input_patterns = [res["patterns"]["input"] for res in vertex_results]
    spike_time_matrix = []
    for pattern in input_patterns:
        # pattern shape: (time_steps, features)
        first_spike = pattern.argmax(axis=0)
        spike_time_matrix.append(first_spike)
    spike_time_matrix = np.stack(spike_time_matrix, axis=0)

    min_times = spike_time_matrix.min(axis=0)
    max_times = spike_time_matrix.max(axis=0)

    seen_combos = {tuple(times.tolist()) for times in spike_time_matrix}
    anchor_input_pattern = anchor_result["patterns"]["input"]
    seen_combos.add(tuple(anchor_input_pattern.argmax(axis=0).tolist()))

    derived_spike_times: List[Tuple[int, ...]] = []
    derived_outputs_list: List[float] = []
    derived_effective_synapses: List[Dict[str, np.ndarray]] = []
    derived_patterns: List[np.ndarray] = []

    num_steps = container.time_steps or model.num_steps  # type: ignore[attr-defined]
    num_inputs = spike_time_matrix.shape[1]

    ranges = [range(int(min_times[i]), int(max_times[i]) + 1) for i in range(num_inputs)]

    for combo in itertools.product(*ranges):
        if combo in seen_combos:
            continue

        encoded = construct_encoded_from_spike_times(combo, num_steps).to(device)
        combo_result = simulate_point_with_effective_synapses(
            model=model,
            container=container,
            point=None,
            device=device,
            encoded_override=encoded,
        )

        output_value = decode_from_effective(
            combo_result["effective_synapses"]["lif2->output"]
        )

        derived_spike_times.append(tuple(int(t) for t in combo))
        derived_outputs_list.append(output_value)
        derived_effective_synapses.append(combo_result["effective_synapses"])
        derived_patterns.append(combo_result["patterns"])
        seen_combos.add(tuple(int(t) for t in combo))

    derived_outputs = np.array(derived_outputs_list, dtype=np.float64)

    if derived_outputs.size > 0:
        all_outputs = np.concatenate([vertex_outputs, derived_outputs])
    else:
        all_outputs = vertex_outputs

    vertex_range = (float(all_outputs.min()), float(all_outputs.max()))

    sampled_inputs = input_star.sample(n_samples)
    sampled_outputs = sample_network_outputs(model, container, sampled_inputs, device)
    sample_range = (float(sampled_outputs.min()), float(sampled_outputs.max()))

    # Collect layer-wise activations for all sampled points
    layer_activations = collect_layer_activations(
        model, container, sampled_inputs, device, num_steps
    )

    result = StarReachabilityResult(
        input_star=input_star,
        anchor_point=anchor,
        anchor_output=anchor_output,
        anchor_patterns={
            name: array for name, array in anchor_result["patterns"].items()
        },
        anchor_effective_synapses={
            name: array for name, array in anchor_result["effective_synapses"].items()
        },
        vertex_points=vertices,
        vertex_outputs=vertex_outputs,
        vertex_patterns=[res["patterns"] for res in vertex_results],
        vertex_effective_synapses=[
            res["effective_synapses"] for res in vertex_results
        ],
        derived_spike_times=derived_spike_times,
        derived_outputs=derived_outputs,
        derived_effective_synapses=derived_effective_synapses,
        derived_patterns=derived_patterns,
        sampled_inputs=sampled_inputs,
        sampled_outputs=sampled_outputs,
        vertex_range=vertex_range,
        sample_range=sample_range,
    )

    # Store layer activations as an attribute (not part of the dataclass)
    result.layer_activations = layer_activations  # type: ignore[attr-defined]

    return result


def plot_layer_by_layer_star_propagation(
    result: StarReachabilityResult,
    layer_activations: Dict[str, np.ndarray],
    output_path: Path,
    show: bool,
) -> None:
    """
    Visualize star set propagation through network layers.

    Args:
        result: Star reachability result for a single anchor
        layer_activations: Dictionary mapping layer names to activation arrays
                          Each array has shape (num_samples, layer_dim, time_steps)
        output_path: Path to save the figure
        show: Whether to display the figure
    """
    # Create figure with subplots for each layer
    layer_names = [k for k in ['input', 'fc1', 'lif1', 'fc2', 'lif2', 'fc3'] if k in layer_activations]
    num_layers = len(layer_names)

    fig, axes = plt.subplots(2, num_layers, figsize=(5 * num_layers, 10))
    if num_layers == 1:
        axes = axes.reshape(2, 1)

    epsilon_val = result.input_star.state_ub[0] - result.anchor_point[0] if result.input_star.state_ub is not None else 0.0
    fig.suptitle(f"Star Set Propagation: Spike Time Bounds Analysis\nAnchor: {result.anchor_point}, Epsilon: {epsilon_val:.3f}",
                 fontsize=14, fontweight='bold')

    for idx, layer_name in enumerate(layer_names):
        col_idx = idx
        activations = layer_activations[layer_name]  # (num_samples, neurons, time_steps)

        # Row 1: Spatial distribution (or state space for INPUT layer)
        ax_spatial = axes[0, col_idx]

        # Special handling for INPUT layer: show state space with star box
        if layer_name == 'input':
            ax_spatial.set_title("INPUT\nState Space & Star Set", fontweight='bold')

            # Get sampled points from the star set
            sampled_points = result.sampled_inputs  # (num_samples, 2)

            # Plot sampled points
            ax_spatial.scatter(sampled_points[:, 0], sampled_points[:, 1],
                             s=15, alpha=0.4, color='blue', edgecolor='none',
                             label=f'{len(sampled_points)} samples')

            # Plot anchor point
            ax_spatial.scatter(result.anchor_point[0], result.anchor_point[1],
                             s=100, color='red', marker='*', edgecolor='black',
                             linewidth=1, label='Anchor', zorder=5)

            # Plot star set box (from bounds)
            if result.input_star.state_lb is not None and result.input_star.state_ub is not None:
                lb = result.input_star.state_lb
                ub = result.input_star.state_ub

                # Draw rectangle
                from matplotlib.patches import Rectangle
                width = ub[0] - lb[0]
                height = ub[1] - lb[1]
                rect = Rectangle((lb[0], lb[1]), width, height,
                               edgecolor='green', facecolor='none',
                               linewidth=2, linestyle='--',
                               label=f'Star box (ε={epsilon_val:.3f})')
                ax_spatial.add_patch(rect)

                # Plot vertices
                vertices = result.vertex_points
                ax_spatial.scatter(vertices[:, 0], vertices[:, 1],
                                 s=80, color='green', marker='s', edgecolor='black',
                                 linewidth=1, label='Vertices', zorder=4)

            ax_spatial.set_xlabel('x₁ (Feature 0)')
            ax_spatial.set_ylabel('x₂ (Feature 1)')
            ax_spatial.grid(True, alpha=0.3)
            ax_spatial.legend(fontsize='small', loc='best')
            ax_spatial.set_aspect('equal', adjustable='box')

        elif layer_name in ['lif1', 'lif2']:
            # Special handling for LIF layers: show first spike time
            ax_spatial.set_title(f"{layer_name.upper()}\nFirst Spike Time", fontweight='bold')

            # Compute first spike times for each neuron in each sample
            # Shape: (num_samples, num_neurons)
            num_samples = activations.shape[0]
            num_neurons = activations.shape[1]
            first_spike_times = np.full((num_samples, num_neurons), 25.0)  # Default: no spike = 25

            for sample_idx in range(num_samples):
                for neuron_idx in range(num_neurons):
                    spike_train = activations[sample_idx, neuron_idx, :]  # (time_steps,)
                    spike_indices = np.where(spike_train > 0.5)[0]
                    if len(spike_indices) > 0:
                        first_spike_times[sample_idx, neuron_idx] = spike_indices[0]

            # Get min/max/mean first spike times across samples for each neuron
            min_vals = first_spike_times.min(axis=0)
            max_vals = first_spike_times.max(axis=0)
            mean_vals = first_spike_times.mean(axis=0)

            neuron_indices = np.arange(num_neurons)

            # Plot envelope
            ax_spatial.fill_between(neuron_indices, min_vals, max_vals,
                                    alpha=0.3, color='blue', label='Star set range')
            ax_spatial.plot(neuron_indices, mean_vals, 'b-', linewidth=2, label='Mean')
            ax_spatial.scatter(neuron_indices, min_vals, s=20, color='red', alpha=0.5, label='Min')
            ax_spatial.scatter(neuron_indices, max_vals, s=20, color='green', alpha=0.5, label='Max')

            ax_spatial.set_xlabel('Neuron Index')
            ax_spatial.set_ylabel('First Spike Time')
            ax_spatial.set_ylim(-0.5, 25.5)
            ax_spatial.grid(True, alpha=0.3)
            ax_spatial.legend(fontsize='small')
            ax_spatial.invert_yaxis()  # Earlier spikes (lower values) at top

        else:
            # For FC layers: keep time-averaged activation
            ax_spatial.set_title(f"{layer_name.upper()}\nTime-averaged Activation", fontweight='bold')

            # Average over time
            time_avg = activations.mean(axis=2)  # (num_samples, neurons)

            # Get min/max envelope across samples for each neuron
            min_vals = time_avg.min(axis=0)
            max_vals = time_avg.max(axis=0)
            mean_vals = time_avg.mean(axis=0)

            neuron_indices = np.arange(len(mean_vals))

            ax_spatial.fill_between(neuron_indices, min_vals, max_vals,
                                    alpha=0.3, color='blue', label='Star set range')
            ax_spatial.plot(neuron_indices, mean_vals, 'b-', linewidth=2, label='Mean')
            ax_spatial.scatter(neuron_indices, min_vals, s=20, color='red', alpha=0.5, label='Min')
            ax_spatial.scatter(neuron_indices, max_vals, s=20, color='green', alpha=0.5, label='Max')

            ax_spatial.set_xlabel('Neuron Index')
            ax_spatial.set_ylabel('Time-averaged Activation')
            ax_spatial.grid(True, alpha=0.3)
            ax_spatial.legend(fontsize='small')

        # Row 2: Temporal evolution (pick a subset of neurons to show)
        ax_temporal = axes[1, col_idx]

        time_steps = activations.shape[2]
        time_indices = np.arange(time_steps)

        # Special handling for INPUT layer: show spike time bounds
        if layer_name == 'input':
            ax_temporal.set_title(f"{layer_name.upper()}\nSpike Time Bounds (Completeness Source)", fontweight='bold')

            num_neurons = activations.shape[1]

            # For each neuron, find the spike time range
            for neuron_idx in range(num_neurons):
                neuron_spikes = activations[:, neuron_idx, :]  # (num_samples, time_steps)

                # Find spike times for each sample
                spike_times = []
                for sample_idx in range(neuron_spikes.shape[0]):
                    spike_t = neuron_spikes[sample_idx, :].argmax()
                    spike_times.append(spike_t)

                spike_times = np.array(spike_times)
                min_spike_time = spike_times.min()
                max_spike_time = spike_times.max()

                # Plot the spike time range as a horizontal bar
                ax_temporal.barh(neuron_idx, width=max_spike_time - min_spike_time + 1,
                               left=min_spike_time, height=0.8,
                               color=f'C{neuron_idx}', alpha=0.6,
                               label=f'Neuron {neuron_idx}: t∈[{min_spike_time}, {max_spike_time}]')

                # Mark min and max with dots
                ax_temporal.scatter([min_spike_time, max_spike_time], [neuron_idx, neuron_idx],
                                  color='red', s=50, zorder=5, marker='|')

            ax_temporal.set_xlabel('Spike Time')
            ax_temporal.set_ylabel('Input Neuron')
            ax_temporal.set_yticks(range(num_neurons))
            ax_temporal.grid(True, alpha=0.3, axis='x')
            ax_temporal.legend(fontsize='small', loc='best')
            ax_temporal.set_xlim(-0.5, time_steps - 0.5)

            # Add annotation about completeness
            unique_combos_count = 1
            for neuron_idx in range(num_neurons):
                neuron_spikes = activations[:, neuron_idx, :]
                spike_times = [neuron_spikes[i, :].argmax() for i in range(neuron_spikes.shape[0])]
                unique_times = len(set(spike_times))
                unique_combos_count *= unique_times

            ax_temporal.text(0.98, 0.02,
                           f'Total spike time combinations: {unique_combos_count}\n'
                           f'→ Completeness via enumeration',
                           transform=ax_temporal.transAxes,
                           fontsize=9, ha='right', va='bottom',
                           bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
        else:
            ax_temporal.set_title(f"{layer_name.upper()}\nTemporal Evolution", fontweight='bold')

            # Select up to 5 neurons to visualize
            num_neurons = activations.shape[1]
            neuron_subset = np.linspace(0, num_neurons - 1, min(5, num_neurons), dtype=int)

            for neuron_idx in neuron_subset:
                neuron_traces = activations[:, neuron_idx, :]  # (num_samples, time_steps)

                min_trace = neuron_traces.min(axis=0)
                max_trace = neuron_traces.max(axis=0)
                mean_trace = neuron_traces.mean(axis=0)

                color = f'C{neuron_idx % 10}'
                ax_temporal.fill_between(time_indices, min_trace, max_trace,
                                        alpha=0.2, color=color)
                ax_temporal.plot(time_indices, mean_trace, color=color,
                               linewidth=1.5, label=f'Neuron {neuron_idx}')

            ax_temporal.set_xlabel('Time Step')
            ax_temporal.set_ylabel('Activation')
            ax_temporal.grid(True, alpha=0.3)
            ax_temporal.legend(fontsize='small', loc='best')

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Layer-by-layer visualization saved to: {output_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_results(
    results: List[StarReachabilityResult], output_path: Path, show: bool
) -> None:
    """Create visualization comparing multiple anchors' star envelopes and samples."""

    fig = plt.figure(figsize=(18, 5))
    ax_inputs = fig.add_subplot(131)
    ax_outputs = fig.add_subplot(132)
    ax_anchor2_3d = fig.add_subplot(133, projection='3d')

    # Left: entire state space with anchor highlights
    state_min, state_max = STATE_SPACE_RANGE
    state_rect = Rectangle(
        (state_min, state_min),
        width=state_max - state_min,
        height=state_max - state_min,
        edgecolor="black",
        facecolor="none",
        linestyle="--",
        linewidth=1.2,
        label="State space",
    )
    ax_inputs.add_patch(state_rect)

    for idx, res in enumerate(results):
        color = f"C{idx % 10}"
        anchor = res.anchor_point
        ax_inputs.scatter(
            anchor[0],
            anchor[1],
            color=color,
            marker="o",
            s=40,
            label=f"Anchor {idx + 1}",
        )

        star_lb = res.input_star.state_lb
        star_ub = res.input_star.state_ub
        if star_lb is not None and star_ub is not None:
            width = star_ub[0] - star_lb[0]
            height = star_ub[1] - star_lb[1]
            star_patch = Rectangle(
                (star_lb[0], star_lb[1]),
                width=width,
                height=height,
                edgecolor=color,
                facecolor="none",
                linestyle=":",
                linewidth=1.5,
            )
            ax_inputs.add_patch(star_patch)

            boundary = np.array(
                [
                    [star_lb[0], star_lb[1]],
                    [star_ub[0], star_lb[1]],
                    [star_ub[0], star_ub[1]],
                    [star_lb[0], star_ub[1]],
                    [star_lb[0], star_lb[1]],
                ]
            )
            ax_inputs.plot(
                boundary[:, 0],
                boundary[:, 1],
                color=color,
                linewidth=1.8,
                alpha=0.9,
            )

        if res.sampled_inputs.size > 0:
            ax_inputs.scatter(
                res.sampled_inputs[:, 0],
                res.sampled_inputs[:, 1],
                s=12,
                alpha=0.25,
                color="tab:orange",
                edgecolor="none",
                label="Sampled inputs" if idx == 0 else "",
            )

    ax_inputs.set_title("State Space with Anchor Stars")
    ax_inputs.set_xlim(state_min - 0.1, state_max + 0.1)
    ax_inputs.set_ylim(state_min - 0.1, state_max + 0.1)
    ax_inputs.set_xlabel("x1")
    ax_inputs.set_ylabel("x2")
    ax_inputs.legend(loc="upper right", fontsize="small")
    ax_inputs.grid(True, linestyle="--", alpha=0.3)

    # Right: output comparison per anchor with separated x-axis regions
    ax_outputs.set_title("Output Alignment per Anchor")
    current_offset = 0
    x_max_seen = 0

    for idx, res in enumerate(results):
        color = f"C{idx % 10}"
        vertex_count = res.vertex_outputs.shape[0]
        derived_count = res.derived_outputs.shape[0]
        sample_count = res.sampled_outputs.shape[0]

        block_start = current_offset
        vertex_x = block_start + np.arange(vertex_count)
        derived_x = (
            block_start + vertex_count + np.arange(derived_count) + (1 if derived_count else 0)
        )
        sample_offset = vertex_count + derived_count + 2
        sample_x = block_start + sample_offset + np.arange(sample_count)

        ax_outputs.scatter(
            sample_x,
            res.sampled_outputs,
            s=12,
            alpha=0.6,
            color=color,
            label=f"Samples (anchor {idx + 1})",
        )
        ax_outputs.scatter(
            vertex_x,
            res.vertex_outputs,
            color=color,
            marker="x",
            s=60,
            label=f"Vertices (anchor {idx + 1})",
        )

        # if derived_count > 0:
        #     ax_outputs.scatter(
        #         derived_x,
        #         res.derived_outputs,
        #         color=color,
        #         marker="^",
        #         s=50,
        #         label=f"Derived spikes (anchor {idx + 1})",
        #     )

        # Highlight vertex output envelope
        envelope_start = vertex_x[0] if vertex_x.size else block_start
        envelope_end = envelope_start
        if vertex_x.size:
            envelope_end = vertex_x[-1]
        if derived_count > 0:
            envelope_end = derived_x[-1]
        if sample_count > 0:
            envelope_end = sample_x[-1]
        ax_outputs.fill_between(
            [envelope_start, envelope_end],
            res.vertex_range[0],
            res.vertex_range[1],
            color=color,
            alpha=0.15,
        )

        ax_outputs.hlines(
            res.anchor_output,
            envelope_start,
            envelope_end,
            colors=color,
            linestyles="--",
            linewidth=1.2,
            label=f"Anchor output (anchor {idx + 1})",
        )

        current_offset = envelope_end + 5
        x_max_seen = max(x_max_seen, current_offset)

    ax_outputs.set_xlabel("Evaluation Index (per anchor segment)")
    ax_outputs.set_ylabel("f(x)")
    ax_outputs.set_xlim(-1, x_max_seen)
    ax_outputs.grid(True, linestyle="--", alpha=0.3)
    ax_outputs.legend(loc="upper right", fontsize="small")

    # Right: 3D visualization of Anchor 2's input samples and their outputs
    if len(results) >= 2:
        anchor2 = results[1]  # Index 1 is Anchor 2

        # Plot sampled inputs and their outputs in 3D (x1, x2, f(x))
        ax_anchor2_3d.scatter(
            anchor2.sampled_inputs[:, 0],
            anchor2.sampled_inputs[:, 1],
            anchor2.sampled_outputs,
            c=anchor2.sampled_outputs,
            cmap='viridis',
            s=20,
            alpha=0.6,
            label='Sampled outputs'
        )

        # Plot vertices in 3D
        ax_anchor2_3d.scatter(
            anchor2.vertex_points[:, 0],
            anchor2.vertex_points[:, 1],
            anchor2.vertex_outputs,
            c='red',
            marker='x',
            s=100,
            linewidths=2,
            label='Vertex outputs'
        )

        # Plot anchor point
        ax_anchor2_3d.scatter(
            [anchor2.anchor_point[0]],
            [anchor2.anchor_point[1]],
            [anchor2.anchor_output],
            c='orange',
            marker='o',
            s=150,
            edgecolors='black',
            linewidths=2,
            label='Anchor output'
        )

        # Draw the input star boundary (projected onto the output surface)
        if anchor2.input_star.state_lb is not None and anchor2.input_star.state_ub is not None:
            # Create boundary edges of the input star box
            boundary_vertices = anchor2.vertex_points
            # Draw edges connecting vertices at min/max boundaries
            # Bottom face (connecting 4 vertices)
            edges = [
                (boundary_vertices[0], boundary_vertices[1]),
                (boundary_vertices[1], boundary_vertices[3]),
                (boundary_vertices[3], boundary_vertices[2]),
                (boundary_vertices[2], boundary_vertices[0]),
            ]

            for v1, v2 in edges:
                ax_anchor2_3d.plot(
                    [v1[0], v2[0]],
                    [v1[1], v2[1]],
                    [anchor2.vertex_outputs[np.where((boundary_vertices == v1).all(axis=1))[0][0]],
                     anchor2.vertex_outputs[np.where((boundary_vertices == v2).all(axis=1))[0][0]]],
                    'r--',
                    alpha=0.5,
                    linewidth=1
                )

        ax_anchor2_3d.set_xlabel('x1')
        ax_anchor2_3d.set_ylabel('x2')
        ax_anchor2_3d.set_zlabel('f(x)')
        ax_anchor2_3d.set_title('Anchor 2: SNN Output Set\n(Input Star → Output Mapping)')
        ax_anchor2_3d.legend(loc='upper left', fontsize='small')
        ax_anchor2_3d.view_init(elev=20, azim=45)
    else:
        ax_anchor2_3d.text(0.5, 0.5, 0.5, 'Need at least 2 anchors\nto visualize Anchor 2',
                           ha='center', va='center', transform=ax_anchor2_3d.transAxes)
        ax_anchor2_3d.set_title('Anchor 2: Not Available')

    fig.suptitle("Star vs. Sample Reachability for Multiple Anchors", fontsize=14)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    if show:
        plt.show()
    else:
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    """CLI argument parsing."""

    parser = argparse.ArgumentParser(
        description="Propagate a Star perturbation through the trained SNN regressor"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/snn_regressor_final.pth"),
        help="Path to the trained SNN checkpoint saved by snn_regressor_sin.py",
    )
    parser.add_argument(
        "--anchor",
        type=float,
        nargs=2,
        default=None,
        metavar=("X1", "X2"),
        help="Optional anchor input point (x1, x2) to include among sampled anchors",
    )
    parser.add_argument(
        "--num-anchors",
        type=int,
        default=5,
        help="Total number of anchor points to evaluate (including any provided anchor)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for anchor sampling",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.25,
        help="Half-width of the perturbation box for each input dimension",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=200,
        help="Number of Monte Carlo samples drawn from the input Star",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("examples/star_snn_regressor_output.png"),
        help="Path to save the visualization figure",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the plot window in addition to saving it",
    )
    return parser.parse_args()


def choose_anchors(num_anchors: int, provided_anchor: Optional[Tuple[float, float]], seed: int, epsilon: float) -> List[np.ndarray]:
    """Sample anchor points within the global state space range."""

    anchors: List[np.ndarray] = []
    if provided_anchor is not None:
        anchors.append(np.array(provided_anchor, dtype=np.float64))

    rng = np.random.default_rng(seed)
    state_min, state_max = STATE_SPACE_RANGE

    pad = float(epsilon)
    low = state_min + pad
    high = state_max - pad

    while len(anchors) < num_anchors:
        sample = rng.uniform(low, high, size=2)
        anchors.append(sample.astype(np.float64))

    return anchors


def main() -> None:
    args = parse_args()

    anchors = choose_anchors(args.num_anchors, args.anchor, args.seed, args.epsilon)
    model, checkpoint, container = load_model_with_container(args.checkpoint)

    print(container)
    print("\nLoaded checkpoint configuration keys:", list(checkpoint.get("config", {})))

    results: List[StarReachabilityResult] = []

    for idx, anchor in enumerate(anchors):
        print(f"\n=== Anchor {idx + 1} / {len(anchors)} ===")
        print(f"Anchor point: {anchor}")

        # Enable verbose mode for the first anchor only
        verbose = (idx == 0)

        result = compute_reachability(
            model=model,
            container=container,
            anchor=anchor,
            epsilon=args.epsilon,
            n_samples=args.samples,
            verbose=verbose,
        )

        print(f"\n  Anchor output: {result.anchor_output:.4f}")
        print(
            f"  Vertex output range: {result.vertex_range[0]:.4f} to {result.vertex_range[1]:.4f}"
        )
        print(
            f"  Sampled output range: {result.sample_range[0]:.4f} to {result.sample_range[1]:.4f}"
        )

        # Verify soundness
        soundness = verify_soundness(result.vertex_range, result.sampled_outputs)
        print(f"\n  [SOUNDNESS VERIFICATION]")
        print(f"    Is sound (complete): {soundness['is_sound']}")
        if soundness['is_sound']:
            print(f"    ✓ All {soundness['num_samples']} samples are contained in vertex range")
        else:
            print(f"    ✗ Violations detected: {soundness['total_violations']}/{soundness['num_samples']}")
            print(f"      Below minimum: {soundness['violations_below']}")
            print(f"      Above maximum: {soundness['violations_above']}")
            print(f"      Max violation distance: {soundness['max_violation']:.6f}")
        print(f"    Tightness (sample_width/vertex_width): {soundness['tightness']:.4f}")
        print(f"    Vertex range width: {result.vertex_range[1] - result.vertex_range[0]:.6f}")
        print(f"    Sample range width: {result.sample_range[1] - result.sample_range[0]:.6f}")

        print("\n  Star vertices and decoded outputs:")
        for vertex, output in zip(result.vertex_points, result.vertex_outputs):
            print(f"    {vertex}: {output:.4f}")

        print("  LIF activation summary:")
        for layer_name, pattern in result.anchor_patterns.items():
            if layer_name == "input":
                continue
            total_neurons = pattern.shape[1]
            fired = pattern.any(axis=0).sum()
            print(f"    {layer_name}: {fired}/{total_neurons} neurons fired at least once")

        print("  Effective synapse current norms (per timestep):")
        for key, currents in result.anchor_effective_synapses.items():
            norms = np.linalg.norm(currents, axis=1)
            print(f"    {key}: {np.round(norms, 3)}")

        results.append(result)

    # Create layer-by-layer visualization for the first anchor
    if len(results) > 0 and hasattr(results[0], 'layer_activations'):
        layer_viz_path = args.output.parent / (args.output.stem + "_layers" + args.output.suffix)
        plot_layer_by_layer_star_propagation(
            results[0],
            results[0].layer_activations,  # type: ignore[attr-defined]
            layer_viz_path,
            args.show
        )
        print(f"\nLayer-by-layer visualization saved to: {layer_viz_path}")

    plot_results(results, args.output, args.show)
    print(f"Standard visualization saved to: {args.output}")


if __name__ == "__main__":
    main()
