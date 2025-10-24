"""
FTFStarRep Demo - Reachability Analysis using the FTFStarRep Class

This example demonstrates how to use the FTFStarRep class to compute
reachability for first-to-fire encoded SNNs. It uses the same trained
SNN regressor as star_snn_regressor.py and compares the results.

Run with:
    uv run python examples/ftf_star_rep_demo.py --show

Compare with original:
    uv run python examples/star_snn_regressor.py --samples 500 --show --epsilon 0.2
    uv run python examples/ftf_star_rep_demo.py --samples 500 --show --epsilon 0.2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from src.snn_decomp.sets import Star, FTFStarRep

STATE_SPACE_RANGE = (-np.pi, np.pi)


def load_model_with_container(
    checkpoint_path: Path, encoding_scheme: str = "first-to-fire"
) -> tuple[SNNRegressor, dict, SNNContainer]:
    """Load the trained SNN regressor and wrap it with SNNContainer."""
    checkpoint_path = checkpoint_path.resolve()

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in checkpoint:
        raise ValueError(
            "Checkpoint does not contain 'model_state_dict'. "
            "Expected dict produced by snn_regressor_sin.py"
        )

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


def sample_network_outputs(
    model: SNNRegressor, points: np.ndarray, num_steps: int, device: torch.device
) -> np.ndarray:
    """Evaluate the SNN on each point to get ground truth outputs."""
    outputs = []
    model = model.to(device)
    model.eval()

    for point in points:
        point_tensor = torch.tensor(
            point, dtype=torch.float32, device=device
        ).unsqueeze(0)

        with torch.no_grad():
            encoded = encode_first_to_fire(point_tensor, num_steps=num_steps)

        encoded_feat = encoded.squeeze(0).to(device)
        mem1 = model.lif1.init_leaky()
        mem2 = model.lif2.init_leaky()

        fc3_outputs = []
        with torch.no_grad():
            for t in range(num_steps):
                x_t = encoded[:, :, t]

                cur1 = model.fc1(x_t)
                spk1, mem1 = model.lif1(cur1, mem1)

                cur2 = model.fc2(spk1)
                spk2, mem2 = model.lif2(cur2, mem2)

                out = model.fc3(spk2)
                fc3_outputs.append(out.squeeze(0))

        fc3_stack = torch.stack(fc3_outputs, dim=0)
        decoded = decode_output(fc3_stack.unsqueeze(1)).detach().cpu().squeeze().item()
        outputs.append(decoded)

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
        "input": np.zeros((num_samples, input_dim, num_steps)),
        "fc1": np.zeros((num_samples, 32, num_steps)),
        "lif1": np.zeros((num_samples, 32, num_steps)),
        "fc2": np.zeros((num_samples, 32, num_steps)),
        "lif2": np.zeros((num_samples, 32, num_steps)),
        "fc3": np.zeros((num_samples, 1, num_steps)),
    }

    model = model.to(device)
    model.eval()

    for sample_idx, point in enumerate(points):
        point_tensor = torch.tensor(
            point, dtype=torch.float32, device=device
        ).unsqueeze(0)

        with torch.no_grad():
            encoded = encode_first_to_fire(point_tensor, num_steps=num_steps)

        # Store input encoding
        layer_activations["input"][sample_idx] = encoded.squeeze(0).cpu().numpy()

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
                layer_activations["fc1"][sample_idx, :, t] = (
                    cur1.squeeze(0).cpu().numpy()
                )
                layer_activations["lif1"][sample_idx, :, t] = (
                    spk1.squeeze(0).cpu().numpy()
                )
                layer_activations["fc2"][sample_idx, :, t] = (
                    cur2.squeeze(0).cpu().numpy()
                )
                layer_activations["lif2"][sample_idx, :, t] = (
                    spk2.squeeze(0).cpu().numpy()
                )
                layer_activations["fc3"][sample_idx, :, t] = (
                    out.squeeze(0).cpu().numpy()
                )

    return layer_activations


def compute_reachability_with_ftf_star_rep(
    model: SNNRegressor,
    container: SNNContainer,
    anchor: np.ndarray,
    epsilon: float,
    n_samples: int,
    verbose: bool = False,
) -> dict:
    """
    Compute reachability using FTFStarRep class.

    Returns:
        Dictionary containing:
        - input_star: Input Star set
        - output_star: Output Star set from FTFStarRep
        - ftf_rep: FTFStarRep instance with all results
        - anchor_point: Anchor point
        - anchor_output: Anchor point output value
        - vertex_points: Vertex coordinates
        - sampled_inputs: Sampled input points
        - sampled_outputs: Sampled output values
        - vertex_range: (min, max) from FTFStarRep
        - sample_range: (min, max) from samples
        - layer_activations: Layer-wise activation data
    """
    device = torch.device("cpu")
    model = model.to(device)
    model.eval()

    # Create input star
    anchor = anchor.astype(np.float64)
    input_star = Star.from_bounds(anchor - epsilon, anchor + epsilon)

    if verbose:
        print(f"\n{'='*80}")
        print(f"COMPUTING REACHABILITY USING FTFStarRep")
        print(f"{'='*80}")
        print(f"Anchor: {anchor}")
        print(f"Epsilon: {epsilon}")
        print(f"Input star bounds: [{input_star.state_lb}, {input_star.state_ub}]")

    # Compute anchor output separately (like the original)
    anchor_outputs = sample_network_outputs(
        model, anchor.reshape(1, -1), container.time_steps, device
    )
    anchor_output = float(anchor_outputs[0])

    # Create FTFStarRep instance and compute reachability
    ftf_rep = FTFStarRep(container, input_star, verbose=verbose, device=device)
    output_star = ftf_rep.compute_reachability()

    # Get vertex coordinates
    vertex_points = ftf_rep._enumerate_star_vertices(input_star)

    # Get vertex outputs range
    if ftf_rep.derived_outputs.size > 0:
        all_outputs = np.concatenate([ftf_rep.vertex_outputs, ftf_rep.derived_outputs])
    else:
        all_outputs = ftf_rep.vertex_outputs

    vertex_range = (float(all_outputs.min()), float(all_outputs.max()))

    if verbose:
        print(f"\n[FTFStarRep Results]")
        print(f"  Anchor output: {anchor_output:.6f}")
        print(f"  Vertex outputs: {ftf_rep.vertex_outputs}")
        print(f"  Derived outputs count: {len(ftf_rep.derived_outputs)}")
        print(f"  Vertex range: [{vertex_range[0]:.6f}, {vertex_range[1]:.6f}]")
        print(
            f"  Output star bounds: [{output_star.state_lb[0]:.6f}, {output_star.state_ub[0]:.6f}]"
        )

    # Sample the input star for comparison
    sampled_inputs = input_star.sample(n_samples)
    sampled_outputs = sample_network_outputs(
        model, sampled_inputs, container.time_steps, device
    )
    sample_range = (float(sampled_outputs.min()), float(sampled_outputs.max()))

    # Collect layer activations
    layer_activations = collect_layer_activations(
        model, container, sampled_inputs, device, container.time_steps
    )

    if verbose:
        print(f"\n[Sampling Results]")
        print(f"  Sampled {n_samples} points")
        print(f"  Sample range: [{sample_range[0]:.6f}, {sample_range[1]:.6f}]")

        # Verify soundness
        is_sound = (
            sampled_outputs.min() >= vertex_range[0] - 1e-6
            and sampled_outputs.max() <= vertex_range[1] + 1e-6
        )
        print(f"\n[SOUNDNESS CHECK]")
        print(f"  Is sound (all samples in vertex range): {is_sound}")
        if not is_sound:
            violations_below = (sampled_outputs < vertex_range[0] - 1e-6).sum()
            violations_above = (sampled_outputs > vertex_range[1] + 1e-6).sum()
            print(f"  Violations below: {violations_below}")
            print(f"  Violations above: {violations_above}")
        print(f"{'='*80}\n")

    return {
        "input_star": input_star,
        "output_star": output_star,
        "ftf_rep": ftf_rep,
        "anchor_point": anchor,
        "anchor_output": anchor_output,
        "vertex_points": vertex_points,
        "sampled_inputs": sampled_inputs,
        "sampled_outputs": sampled_outputs,
        "vertex_range": vertex_range,
        "sample_range": sample_range,
        "layer_activations": layer_activations,
    }


def plot_layer_by_layer_star_propagation(
    result: dict,
    layer_activations: Dict[str, np.ndarray],
    output_path: Path,
    show: bool,
) -> None:
    """
    Visualize star set propagation through network layers.

    Args:
        result: Reachability result dictionary for a single anchor
        layer_activations: Dictionary mapping layer names to activation arrays
                          Each array has shape (num_samples, layer_dim, time_steps)
        output_path: Path to save the figure
        show: Whether to display the figure
    """
    # Create figure with subplots for each layer
    layer_names = [
        k
        for k in ["input", "fc1", "lif1", "fc2", "lif2", "fc3"]
        if k in layer_activations
    ]
    num_layers = len(layer_names)

    fig, axes = plt.subplots(2, num_layers, figsize=(5 * num_layers, 10))
    if num_layers == 1:
        axes = axes.reshape(2, 1)

    input_star = result["input_star"]
    anchor_point = result["anchor_point"]
    epsilon_val = (
        input_star.state_ub[0] - anchor_point[0]
        if input_star.state_ub is not None
        else 0.0
    )
    fig.suptitle(
        f"Star Set Propagation: Spike Time Bounds Analysis\nAnchor: {anchor_point}, Epsilon: {epsilon_val:.3f}",
        fontsize=14,
        fontweight="bold",
    )

    for idx, layer_name in enumerate(layer_names):
        col_idx = idx
        activations = layer_activations[
            layer_name
        ]  # (num_samples, neurons, time_steps)

        # Row 1: Spatial distribution (or state space for INPUT layer)
        ax_spatial = axes[0, col_idx]

        # Special handling for INPUT layer: show state space with star box
        if layer_name == "input":
            ax_spatial.set_title("INPUT\nState Space & Star Set", fontweight="bold")

            # Get sampled points from the star set
            sampled_points = result["sampled_inputs"]  # (num_samples, 2)

            # Plot sampled points
            ax_spatial.scatter(
                sampled_points[:, 0],
                sampled_points[:, 1],
                s=15,
                alpha=0.4,
                color="blue",
                edgecolor="none",
                label=f"{len(sampled_points)} samples",
            )

            # Plot anchor point
            ax_spatial.scatter(
                anchor_point[0],
                anchor_point[1],
                s=100,
                color="red",
                marker="*",
                edgecolor="black",
                linewidth=1,
                label="Anchor",
                zorder=5,
            )

            # Plot star set box (from bounds)
            if input_star.state_lb is not None and input_star.state_ub is not None:
                lb = input_star.state_lb
                ub = input_star.state_ub

                # Draw rectangle
                width = ub[0] - lb[0]
                height = ub[1] - lb[1]
                rect = Rectangle(
                    (lb[0], lb[1]),
                    width,
                    height,
                    edgecolor="green",
                    facecolor="none",
                    linewidth=2,
                    linestyle="--",
                    label=f"Star box (ε={epsilon_val:.3f})",
                )
                ax_spatial.add_patch(rect)

                # Plot vertices
                vertices = result["vertex_points"]
                ax_spatial.scatter(
                    vertices[:, 0],
                    vertices[:, 1],
                    s=80,
                    color="green",
                    marker="s",
                    edgecolor="black",
                    linewidth=1,
                    label="Vertices",
                    zorder=4,
                )

            ax_spatial.set_xlabel("x₁ (Feature 0)")
            ax_spatial.set_ylabel("x₂ (Feature 1)")
            ax_spatial.grid(True, alpha=0.3)
            ax_spatial.legend(fontsize="small", loc="best")
            ax_spatial.set_aspect("equal", adjustable="box")

        elif layer_name in ["lif1", "lif2"]:
            # Special handling for LIF layers: show first spike time
            ax_spatial.set_title(
                f"{layer_name.upper()}\nFirst Spike Time", fontweight="bold"
            )

            # Compute first spike times for each neuron in each sample
            # Shape: (num_samples, num_neurons)
            num_samples = activations.shape[0]
            num_neurons = activations.shape[1]
            first_spike_times = np.full(
                (num_samples, num_neurons), 25.0
            )  # Default: no spike = 25

            for sample_idx in range(num_samples):
                for neuron_idx in range(num_neurons):
                    spike_train = activations[
                        sample_idx, neuron_idx, :
                    ]  # (time_steps,)
                    spike_indices = np.where(spike_train > 0.5)[0]
                    if len(spike_indices) > 0:
                        first_spike_times[sample_idx, neuron_idx] = spike_indices[0]

            # Get min/max/mean first spike times across samples for each neuron
            min_vals = first_spike_times.min(axis=0)
            max_vals = first_spike_times.max(axis=0)
            mean_vals = first_spike_times.mean(axis=0)

            neuron_indices = np.arange(num_neurons)

            # Plot envelope
            ax_spatial.fill_between(
                neuron_indices,
                min_vals,
                max_vals,
                alpha=0.3,
                color="blue",
                label="Star set range",
            )
            ax_spatial.plot(neuron_indices, mean_vals, "b-", linewidth=2, label="Mean")
            ax_spatial.scatter(
                neuron_indices, min_vals, s=20, color="red", alpha=0.5, label="Min"
            )
            ax_spatial.scatter(
                neuron_indices, max_vals, s=20, color="green", alpha=0.5, label="Max"
            )

            ax_spatial.set_xlabel("Neuron Index")
            ax_spatial.set_ylabel("First Spike Time")
            ax_spatial.set_ylim(-0.5, 25.5)
            ax_spatial.grid(True, alpha=0.3)
            ax_spatial.legend(fontsize="small")
            ax_spatial.invert_yaxis()  # Earlier spikes (lower values) at top

        else:
            # For FC layers: keep time-averaged activation
            ax_spatial.set_title(
                f"{layer_name.upper()}\nTime-averaged Activation", fontweight="bold"
            )

            # Average over time
            time_avg = activations.mean(axis=2)  # (num_samples, neurons)

            # Get min/max envelope across samples for each neuron
            min_vals = time_avg.min(axis=0)
            max_vals = time_avg.max(axis=0)
            mean_vals = time_avg.mean(axis=0)

            neuron_indices = np.arange(len(mean_vals))

            ax_spatial.fill_between(
                neuron_indices,
                min_vals,
                max_vals,
                alpha=0.3,
                color="blue",
                label="Star set range",
            )
            ax_spatial.plot(neuron_indices, mean_vals, "b-", linewidth=2, label="Mean")
            ax_spatial.scatter(
                neuron_indices, min_vals, s=20, color="red", alpha=0.5, label="Min"
            )
            ax_spatial.scatter(
                neuron_indices, max_vals, s=20, color="green", alpha=0.5, label="Max"
            )

            ax_spatial.set_xlabel("Neuron Index")
            ax_spatial.set_ylabel("Time-averaged Activation")
            ax_spatial.grid(True, alpha=0.3)
            ax_spatial.legend(fontsize="small")

        # Row 2: Temporal evolution (pick a subset of neurons to show)
        ax_temporal = axes[1, col_idx]

        time_steps = activations.shape[2]
        time_indices = np.arange(time_steps)

        # Special handling for INPUT layer: show spike time bounds
        if layer_name == "input":
            ax_temporal.set_title(
                f"{layer_name.upper()}\nSpike Time Bounds (Completeness Source)",
                fontweight="bold",
            )

            num_neurons = activations.shape[1]

            # For each neuron, find the spike time range
            for neuron_idx in range(num_neurons):
                neuron_spikes = activations[
                    :, neuron_idx, :
                ]  # (num_samples, time_steps)

                # Find spike times for each sample
                spike_times = []
                for sample_idx in range(neuron_spikes.shape[0]):
                    spike_t = neuron_spikes[sample_idx, :].argmax()
                    spike_times.append(spike_t)

                spike_times = np.array(spike_times)
                min_spike_time = spike_times.min()
                max_spike_time = spike_times.max()

                # Plot the spike time range as a horizontal bar
                ax_temporal.barh(
                    neuron_idx,
                    width=max_spike_time - min_spike_time + 1,
                    left=min_spike_time,
                    height=0.8,
                    color=f"C{neuron_idx}",
                    alpha=0.6,
                    label=f"Neuron {neuron_idx}: t∈[{min_spike_time}, {max_spike_time}]",
                )

                # Mark min and max with dots
                ax_temporal.scatter(
                    [min_spike_time, max_spike_time],
                    [neuron_idx, neuron_idx],
                    color="red",
                    s=50,
                    zorder=5,
                    marker="|",
                )

            ax_temporal.set_xlabel("Spike Time")
            ax_temporal.set_ylabel("Input Neuron")
            ax_temporal.set_yticks(range(num_neurons))
            ax_temporal.grid(True, alpha=0.3, axis="x")
            ax_temporal.legend(fontsize="small", loc="best")
            ax_temporal.set_xlim(-0.5, time_steps - 0.5)

            # Add annotation about completeness
            unique_combos_count = 1
            for neuron_idx in range(num_neurons):
                neuron_spikes = activations[:, neuron_idx, :]
                spike_times = [
                    neuron_spikes[i, :].argmax() for i in range(neuron_spikes.shape[0])
                ]
                unique_times = len(set(spike_times))
                unique_combos_count *= unique_times

            ax_temporal.text(
                0.98,
                0.02,
                f"Total spike time combinations: {unique_combos_count}\n"
                f"→ Completeness via enumeration",
                transform=ax_temporal.transAxes,
                fontsize=9,
                ha="right",
                va="bottom",
                bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.5),
            )
        else:
            ax_temporal.set_title(
                f"{layer_name.upper()}\nTemporal Evolution", fontweight="bold"
            )

            # Select up to 5 neurons to visualize
            num_neurons = activations.shape[1]
            neuron_subset = np.linspace(
                0, num_neurons - 1, min(5, num_neurons), dtype=int
            )

            for neuron_idx in neuron_subset:
                neuron_traces = activations[
                    :, neuron_idx, :
                ]  # (num_samples, time_steps)

                min_trace = neuron_traces.min(axis=0)
                max_trace = neuron_traces.max(axis=0)
                mean_trace = neuron_traces.mean(axis=0)

                color = f"C{neuron_idx % 10}"
                ax_temporal.fill_between(
                    time_indices, min_trace, max_trace, alpha=0.2, color=color
                )
                ax_temporal.plot(
                    time_indices,
                    mean_trace,
                    color=color,
                    linewidth=1.5,
                    label=f"Neuron {neuron_idx}",
                )

            ax_temporal.set_xlabel("Time Step")
            ax_temporal.set_ylabel("Activation")
            ax_temporal.grid(True, alpha=0.3)
            ax_temporal.legend(fontsize="small", loc="best")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Layer-by-layer visualization saved to: {output_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_results(results: List[dict], output_path: Path, show: bool) -> None:
    """Create visualization comparing multiple anchors' star envelopes and samples."""

    fig = plt.figure(figsize=(18, 5))
    ax_inputs = fig.add_subplot(131)
    ax_outputs = fig.add_subplot(132)
    ax_anchor2_3d = fig.add_subplot(133, projection="3d")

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
        anchor = res["anchor_point"]
        ax_inputs.scatter(
            anchor[0],
            anchor[1],
            color=color,
            marker="o",
            s=40,
            label=f"Anchor {idx + 1}",
        )

        input_star = res["input_star"]
        star_lb = input_star.state_lb
        star_ub = input_star.state_ub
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

        sampled_inputs = res["sampled_inputs"]
        if sampled_inputs.size > 0:
            ax_inputs.scatter(
                sampled_inputs[:, 0],
                sampled_inputs[:, 1],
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

    # Middle: output comparison per anchor with separated x-axis regions
    ax_outputs.set_title("Output Alignment per Anchor")
    current_offset = 0
    x_max_seen = 0

    for idx, res in enumerate(results):
        color = f"C{idx % 10}"
        ftf_rep = res["ftf_rep"]
        vertex_outputs = ftf_rep.vertex_outputs
        derived_outputs = ftf_rep.derived_outputs
        vertex_count = vertex_outputs.shape[0]
        derived_count = derived_outputs.shape[0]
        sampled_outputs = res["sampled_outputs"]
        sample_count = sampled_outputs.shape[0]

        block_start = current_offset
        vertex_x = block_start + np.arange(vertex_count)
        derived_x = (
            block_start
            + vertex_count
            + np.arange(derived_count)
            + (1 if derived_count else 0)
        )
        sample_offset = vertex_count + derived_count + 2
        sample_x = block_start + sample_offset + np.arange(sample_count)

        ax_outputs.scatter(
            sample_x,
            sampled_outputs,
            s=12,
            alpha=0.6,
            color=color,
            label=f"Samples (anchor {idx + 1})",
        )
        ax_outputs.scatter(
            vertex_x,
            vertex_outputs,
            color=color,
            marker="x",
            s=60,
            label=f"Vertices (anchor {idx + 1})",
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

        vertex_range = res["vertex_range"]
        ax_outputs.fill_between(
            [envelope_start, envelope_end],
            vertex_range[0],
            vertex_range[1],
            color=color,
            alpha=0.15,
        )

        anchor_output = res["anchor_output"]
        ax_outputs.hlines(
            anchor_output,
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
            anchor2["sampled_inputs"][:, 0],
            anchor2["sampled_inputs"][:, 1],
            anchor2["sampled_outputs"],
            c=anchor2["sampled_outputs"],
            cmap="viridis",
            s=20,
            alpha=0.6,
            label="Sampled outputs",
        )

        # Plot vertices in 3D
        vertex_points = anchor2["vertex_points"]
        vertex_outputs = anchor2["ftf_rep"].vertex_outputs
        ax_anchor2_3d.scatter(
            vertex_points[:, 0],
            vertex_points[:, 1],
            vertex_outputs,
            c="red",
            marker="x",
            s=100,
            linewidths=2,
            label="Vertex outputs",
        )

        # Plot anchor point
        anchor_point = anchor2["anchor_point"]
        anchor_output = anchor2["anchor_output"]
        ax_anchor2_3d.scatter(
            [anchor_point[0]],
            [anchor_point[1]],
            [anchor_output],
            c="orange",
            marker="o",
            s=150,
            edgecolors="black",
            linewidths=2,
            label="Anchor output",
        )

        # Draw the input star boundary (projected onto the output surface)
        input_star = anchor2["input_star"]
        if input_star.state_lb is not None and input_star.state_ub is not None:
            # Create boundary edges of the input star box
            boundary_vertices = vertex_points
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
                    [
                        vertex_outputs[
                            np.where((boundary_vertices == v1).all(axis=1))[0][0]
                        ],
                        vertex_outputs[
                            np.where((boundary_vertices == v2).all(axis=1))[0][0]
                        ],
                    ],
                    "r--",
                    alpha=0.5,
                    linewidth=1,
                )

        ax_anchor2_3d.set_xlabel("x1")
        ax_anchor2_3d.set_ylabel("x2")
        ax_anchor2_3d.set_zlabel("f(x)")
        ax_anchor2_3d.set_title(
            "Anchor 2: SNN Output Set\n(Input Star → Output Mapping)"
        )
        ax_anchor2_3d.legend(loc="upper left", fontsize="small")
        ax_anchor2_3d.view_init(elev=20, azim=45)
    else:
        ax_anchor2_3d.text(
            0.5,
            0.5,
            0.5,
            "Need at least 2 anchors\nto visualize Anchor 2",
            ha="center",
            va="center",
            transform=ax_anchor2_3d.transAxes,
        )
        ax_anchor2_3d.set_title("Anchor 2: Not Available")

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
        description="Compute reachability using FTFStarRep class"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/snn_regressor_final.pth"),
        help="Path to the trained SNN checkpoint",
    )
    parser.add_argument(
        "--anchor",
        type=float,
        nargs=2,
        default=None,
        metavar=("X1", "X2"),
        help="Optional anchor input point (x1, x2)",
    )
    parser.add_argument(
        "--num-anchors",
        type=int,
        default=5,
        help="Total number of anchor points to evaluate",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Random seed for anchor sampling"
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.25,
        help="Half-width of the perturbation box",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=200,
        help="Number of Monte Carlo samples",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("examples/star_snn_regressor_output.png"),
        help="Path to save the visualization",
    )
    parser.add_argument("--show", action="store_true", help="Display the plot window")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    return parser.parse_args()


def choose_anchors(
    num_anchors: int,
    provided_anchor: Optional[Tuple[float, float]],
    seed: int,
    epsilon: float,
) -> List[np.ndarray]:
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

    print("=" * 80)
    print("FTFStarRep Demo: Reachability Analysis for First-to-Fire SNNs")
    print("=" * 80)

    # Load model
    model, checkpoint, container = load_model_with_container(args.checkpoint)
    print(f"\n[Model Info]")
    print(f"  Architecture: {container}")
    print(f"  Encoding: {container.encoding_scheme}")
    print(f"  Time steps: {container.time_steps}")

    # Choose anchors
    anchors = choose_anchors(args.num_anchors, args.anchor, args.seed, args.epsilon)
    print(f"\n[Computation Settings]")
    print(f"  Number of anchors: {len(anchors)}")
    print(f"  Epsilon (star radius): {args.epsilon}")
    print(f"  Samples per anchor: {args.samples}")

    # Compute reachability for each anchor
    results: List[dict] = []
    for idx, anchor in enumerate(anchors):
        print(f"\n{'='*80}")
        print(f"Anchor {idx + 1} / {len(anchors)}: {anchor}")
        print(f"{'='*80}")

        # Enable verbose for first anchor only
        verbose = args.verbose or (idx == 0 and args.verbose)

        result = compute_reachability_with_ftf_star_rep(
            model=model,
            container=container,
            anchor=anchor,
            epsilon=args.epsilon,
            n_samples=args.samples,
            verbose=verbose,
        )

        # Print summary
        print(f"\n[Summary for Anchor {idx + 1}]")
        print(f"  Anchor: {anchor}")
        print(
            f"  Vertex range: [{result['vertex_range'][0]:.6f}, {result['vertex_range'][1]:.6f}]"
        )
        print(
            f"  Sample range: [{result['sample_range'][0]:.6f}, {result['sample_range'][1]:.6f}]"
        )

        # Check soundness
        sampled_outputs = result["sampled_outputs"]
        vertex_range = result["vertex_range"]
        is_sound = (
            sampled_outputs.min() >= vertex_range[0] - 1e-6
            and sampled_outputs.max() <= vertex_range[1] + 1e-6
        )
        print(f"  Soundness: {'✓ PASS' if is_sound else '✗ FAIL'}")

        vertex_width = vertex_range[1] - vertex_range[0]
        sample_width = result["sample_range"][1] - result["sample_range"][0]
        tightness = sample_width / vertex_width if vertex_width > 0 else 1.0
        print(f"  Tightness: {tightness:.4f} (sample_width/vertex_width)")

        results.append(result)

    # Create layer-by-layer visualization for the first anchor
    if len(results) > 0 and "layer_activations" in results[0]:
        layer_viz_path = args.output.parent / (
            args.output.stem + "_layers" + args.output.suffix
        )
        plot_layer_by_layer_star_propagation(
            results[0], results[0]["layer_activations"], layer_viz_path, args.show
        )

    # Create standard visualization
    print(f"\n{'='*80}")
    print("Creating standard visualization...")
    print(f"{'='*80}")
    plot_results(results, args.output, args.show)
    print(f"Standard visualization saved to: {args.output}")

    print(f"\n{'='*80}")
    print("DONE!")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
