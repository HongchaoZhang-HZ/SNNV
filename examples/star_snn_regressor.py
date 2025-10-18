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


def _first_to_fire_boolean_spikes(encoded: torch.Tensor) -> torch.Tensor:
    """
    Convert first-to-fire encoded Gaussian pulses into single-spike booleans.

    Args:
        encoded: Tensor of shape (features, time_steps)

    Returns:
        Boolean tensor of shape (time_steps, features) with exactly one spike
        per feature at the peak time index.
    """

    num_features, _ = encoded.shape
    spike_times = torch.argmax(encoded, dim=1)

    bool_spikes = torch.zeros(encoded.shape[1], num_features, dtype=torch.bool)
    feature_indices = torch.arange(num_features)
    bool_spikes[spike_times, feature_indices] = True
    return bool_spikes


def construct_encoded_from_spike_times(
    spike_times: Tuple[int, ...],
    num_steps: int,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Construct gaussian spike trains centered at specified times."""

    spike_tensor = torch.tensor(spike_times, dtype=torch.float32).unsqueeze(1)
    time_indices = torch.arange(num_steps, dtype=torch.float32).unsqueeze(0)
    encoded = torch.exp(-((time_indices - spike_tensor) ** 2) / (2 * sigma**2))
    return encoded  # (features, time_steps)


def simulate_point_with_effective_synapses(
    model: SNNRegressor,
    container: SNNContainer,
    point: Optional[np.ndarray],
    device: torch.device,
    *,
    encoded_override: Optional[torch.Tensor] = None,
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


def compute_reachability(
    model: SNNRegressor,
    container: SNNContainer,
    anchor: np.ndarray,
    epsilon: float,
    n_samples: int,
) -> StarReachabilityResult:
    """Perform star-set propagation and Monte Carlo sampling."""

    device = torch.device("cpu")

    model = model.to(device)
    model.eval()

    input_star = build_input_star(anchor, epsilon)
    anchor_result = simulate_point_with_effective_synapses(
        model=model,
        container=container,
        point=anchor,
        device=device,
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

    return StarReachabilityResult(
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

        if derived_count > 0:
            ax_outputs.scatter(
                derived_x,
                res.derived_outputs,
                color=color,
                marker="^",
                s=50,
                label=f"Derived spikes (anchor {idx + 1})",
            )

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

        result = compute_reachability(
            model=model,
            container=container,
            anchor=anchor,
            epsilon=args.epsilon,
            n_samples=args.samples,
        )

        print(f"  Anchor output: {result.anchor_output:.4f}")
        print(
            f"  Vertex output range: {result.vertex_range[0]:.4f} to {result.vertex_range[1]:.4f}"
        )
        print(
            f"  Sampled output range: {result.sample_range[0]:.4f} to {result.sample_range[1]:.4f}"
        )

        print("  Star vertices and decoded outputs:")
        for vertex, output in zip(result.vertex_points, result.vertex_outputs):
            print(f"    {vertex}: {output:.4f}")

        if len(result.derived_spike_times) > 0:
            print("  Derived spike patterns and outputs:")
            for spike_times, output in zip(result.derived_spike_times, result.derived_outputs):
                print(f"    spikes={spike_times}: {output:.4f}")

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

    plot_results(results, args.output, args.show)
    print(f"\nVisualization saved to: {args.output}")


if __name__ == "__main__":
    main()
