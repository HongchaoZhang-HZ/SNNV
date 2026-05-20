"""
MNIST Rate-Coding Encoding-Specific Reachability Analysis (Experiment 5.3)

This script analyzes how perturbation uncertainty propagates layer-by-layer in a
rate-coded SNN. For each spiking layer, it computes per-neuron firing-rate
lower/upper limits over all enumerated vertices and visualizes them using
error-bar style ranges (center point + asymmetric lower/upper bounds).

Outputs:
- layerwise_neuron_rate_bounds.csv
- layerwise_neuron_rate_bounds.json
- layerwise_summary.csv
- layerwise_bounds_errorbars.png
- layerwise_bounds_propagation_summary.png

Usage:
    uv run python examples/MNIST_examples/rate_scnn_layerwise_reachability_analysis.py \
        --image-idx 0 \
        --num-perturb-pixels 10 \
        --epsilon-value 5
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

# Add repo src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from rate_scnn_star_rep import (  # noqa: E402
    create_input_star_random,
    enumerate_star_vertices,
    load_test_image,
)
from mnist_classifier_rate_small import RateSNNClassifier  # noqa: E402


LAYER_ORDER = ["lif1", "lif2", "output_rate"]
SPIKING_LAYERS = {"lif1", "lif2", "output_rate"}


def load_small_rate_model(checkpoint_path: str, device: torch.device) -> RateSNNClassifier:
    """Load the small FC-LIF-FC-LIF-FC MNIST rate-coded model."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
    beta = config.get("beta", 0.95)
    num_steps = config.get("num_steps", 25)

    model = RateSNNClassifier(beta=beta, num_steps=num_steps)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        print(
            "Loaded small rate model "
            f"(epoch {checkpoint.get('epoch', '?')}, val_acc={checkpoint.get('val_acc', '?')}%)"
        )
    else:
        model.load_state_dict(checkpoint)
        print(f"Loaded model weights from: {checkpoint_path}")

    model.to(device)
    model.eval()
    return model


def simulate_small_rate_coding(
    model: RateSNNClassifier,
    image_flat: np.ndarray,
    input_shape: tuple,
    num_steps: int,
    device: torch.device,
) -> dict:
    """Simulate small FC-LIF-FC-LIF-FC SNN and collect per-layer activations."""
    x = torch.tensor(image_flat.reshape(input_shape), dtype=torch.float32)
    x = x.unsqueeze(0).to(device)
    x = x.view(1, -1)

    mem1 = model.lif1.init_leaky()
    mem2 = model.lif2.init_leaky()

    output_spike_count = torch.zeros(10, device=device)
    layer_activations = {
        "fc1": [],
        "lif1": [],
        "fc2": [],
        "lif2": [],
        "fc_out": [],
    }

    with torch.no_grad():
        for _ in range(num_steps):
            cur1 = model.fc1(x)   # (1, 100)
            spk1, mem1 = model.lif1(cur1, mem1)

            cur2 = model.fc2(spk1)  # (1, 28)
            spk2, mem2 = model.lif2(cur2, mem2)

            out = model.fc_out(spk2)  # (1, 10)

            layer_activations["fc1"].append(cur1.squeeze(0).cpu().numpy())
            layer_activations["lif1"].append(spk1.squeeze(0).cpu().numpy())
            layer_activations["fc2"].append(cur2.squeeze(0).cpu().numpy())
            layer_activations["lif2"].append(spk2.squeeze(0).cpu().numpy())
            layer_activations["fc_out"].append(out.squeeze(0).cpu().numpy())

            output_spike_count += (out.squeeze(0) > 0.1).float()

    spike_rates = (output_spike_count / num_steps).cpu().numpy()

    for key in layer_activations:
        layer_activations[key] = np.stack(layer_activations[key], axis=0)  # (T, features)

    return {
        "spike_rates": spike_rates,
        "layer_activations": layer_activations,
    }


def compute_reachability_rate_small(
    model: RateSNNClassifier,
    input_star,
    input_shape: tuple,
    num_steps: int,
    device: torch.device,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Compute explicit vertex reachability for small rate-coded architecture.

    Returns:
        output_lb, output_ub, vertex_outputs, all_layer_activations
    """
    vertices = enumerate_star_vertices(input_star)
    print(f"Enumerating {len(vertices)} vertices...")

    vertex_outputs = []
    all_layer_activations = {}

    for idx, vertex in enumerate(vertices):
        result = simulate_small_rate_coding(model, vertex, input_shape, num_steps, device)
        vertex_outputs.append(result["spike_rates"])

        for layer_name, acts in result["layer_activations"].items():
            all_layer_activations.setdefault(layer_name, []).append(acts)

        if verbose and idx < 3:
            print(f"  Vertex {idx}: output rates={result['spike_rates']}")

    vertex_outputs = np.stack(vertex_outputs, axis=0)  # (V, 10)
    for layer_name in all_layer_activations:
        all_layer_activations[layer_name] = np.stack(all_layer_activations[layer_name], axis=0)  # (V, T, F)

    output_lb = vertex_outputs.min(axis=0)
    output_ub = vertex_outputs.max(axis=0)

    print("Output bounds (spike rates):")
    print(f"  Lower: {output_lb}")
    print(f"  Upper: {output_ub}")

    return output_lb, output_ub, vertex_outputs, all_layer_activations


def convert_epsilon_value(epsilon_value: int, use_raw_epsilon: bool) -> float:
    """Convert integer pixel-delta epsilon to verifier epsilon."""
    if use_raw_epsilon:
        return float(epsilon_value)
    return float(epsilon_value) / 255.0


def compute_layer_firing_rate_bounds(
    all_layer_activations: dict,
    vertex_outputs: np.ndarray,
) -> dict:
    """
    Compute per-layer per-neuron firing-rate lower/upper limits across vertices.

    For hidden spiking layers (lif/pool), firing rate per neuron is computed as:
        firing_rate = spike_count / T
    for each vertex.

    For output_rate, value is final output spike-rate per class.
    """
    layer_bounds = {}

    for layer_name in LAYER_ORDER:
        if layer_name == "output_rate":
            feats = np.asarray(vertex_outputs, dtype=float)  # (V, classes)
            lb = feats.min(axis=0)
            ub = feats.max(axis=0)
            center = np.clip(feats.mean(axis=0), lb, ub)
            width = ub - lb
            layer_bounds[layer_name] = {
                "neuron_lb": lb,
                "neuron_ub": ub,
                "neuron_center": center,
                "neuron_width": width,
                "num_neurons": int(len(lb)),
                "num_vertices": int(feats.shape[0]),
                "source": "output_spike_rate_per_class",
            }
            continue

        if layer_name not in all_layer_activations:
            continue

        acts = np.asarray(all_layer_activations[layer_name], dtype=float)
        # Expected shape: (num_vertices, time, ...)
        if acts.ndim < 3:
            continue

        num_vertices = acts.shape[0]
        num_steps = acts.shape[1]
        feats = acts.reshape(num_vertices, num_steps, -1)  # (V, T, F)

        # Per-vertex, per-neuron firing rate
        feat_vals = (feats > 0.5).mean(axis=1)  # (V, F)

        lb = feat_vals.min(axis=0)
        ub = feat_vals.max(axis=0)
        center = np.clip(feat_vals.mean(axis=0), lb, ub)
        width = ub - lb

        layer_bounds[layer_name] = {
            "neuron_lb": lb,
            "neuron_ub": ub,
            "neuron_center": center,
            "neuron_width": width,
            "num_neurons": int(feat_vals.shape[1]),
            "num_vertices": int(num_vertices),
            "source": "spike_rate_per_neuron",
        }

    return layer_bounds


def sample_points_from_input_star(
    input_star,
    num_samples: int,
    seed: int,
) -> np.ndarray:
    """Uniformly sample points inside the axis-aligned bounds of input star."""
    lb = np.asarray(input_star.state_lb, dtype=float)
    ub = np.asarray(input_star.state_ub, dtype=float)

    rng = np.random.default_rng(seed)
    varying_dims = np.where(np.abs(ub - lb) > 1e-12)[0]

    samples = np.tile(lb, (num_samples, 1))
    for dim in varying_dims:
        samples[:, dim] = rng.uniform(lb[dim], ub[dim], size=num_samples)

    return samples


def compute_single_sample_layer_values(
    sample_result: dict,
) -> dict[str, np.ndarray]:
    """
    Compute per-neuron values for one concrete sample in the same space as bounds.

    Hidden spiking layers: firing rate per neuron (spike_count / T).
    Output layer: output spike rates per class.
    """
    vals = {}

    # Hidden LIF layers from recorded activations (T, features)
    for layer_name in ["lif1", "lif2"]:
        acts = np.asarray(sample_result["layer_activations"][layer_name], dtype=float)  # (T, F)
        vals[layer_name] = (acts > 0.5).mean(axis=0)

    # Output layer value is already spike-rate per class
    vals["output_rate"] = np.asarray(sample_result["spike_rates"], dtype=float)

    return vals


def verify_dense_sample_containment(
    model: RateSNNClassifier,
    input_shape: tuple,
    layer_bounds: dict,
    sampled_points: np.ndarray,
    num_steps: int,
    device: torch.device,
    tol: float = 1e-8,
) -> tuple[list[dict], dict]:
    """
    Verify sampled concrete points lie within computed layer/output bounds.

    A sample is globally contained iff all neuron values in each tracked layer
    are within [lb, ub] +/- tol.
    """
    tracked_layers = [name for name in LAYER_ORDER if name in layer_bounds]

    per_sample_rows: list[dict] = []
    layer_in_counts = {name: 0 for name in tracked_layers}
    global_in_count = 0

    for i, sample in enumerate(sampled_points):
        result = simulate_small_rate_coding(
            model=model,
            image_flat=sample,
            input_shape=input_shape,
            num_steps=num_steps,
            device=device,
        )
        sample_vals = compute_single_sample_layer_values(result)

        per_layer_ok = {}
        per_layer_max_violation = {}

        for layer_name in tracked_layers:
            lb = np.asarray(layer_bounds[layer_name]["neuron_lb"], dtype=float)
            ub = np.asarray(layer_bounds[layer_name]["neuron_ub"], dtype=float)
            vals = np.asarray(sample_vals[layer_name], dtype=float)

            lower_violation = np.maximum(lb - vals, 0.0)
            upper_violation = np.maximum(vals - ub, 0.0)
            max_violation = float(max(np.max(lower_violation), np.max(upper_violation)))

            ok = bool(np.all(vals >= (lb - tol)) and np.all(vals <= (ub + tol)))
            per_layer_ok[layer_name] = ok
            per_layer_max_violation[layer_name] = max_violation

            if ok:
                layer_in_counts[layer_name] += 1

        global_ok = bool(all(per_layer_ok.values()))
        if global_ok:
            global_in_count += 1

        row = {
            "sample_index": i,
            "global_in": global_ok,
        }
        for layer_name in tracked_layers:
            row[f"{layer_name}_in"] = per_layer_ok[layer_name]
            row[f"{layer_name}_max_violation"] = per_layer_max_violation[layer_name]
        per_sample_rows.append(row)

    num_samples = len(sampled_points)
    summary = {
        "num_samples": int(num_samples),
        "global_in_count": int(global_in_count),
        "global_in_percent": float(100.0 * global_in_count / max(1, num_samples)),
        "layer_in_count": {k: int(v) for k, v in layer_in_counts.items()},
        "layer_in_percent": {
            k: float(100.0 * v / max(1, num_samples))
            for k, v in layer_in_counts.items()
        },
    }

    return per_sample_rows, summary


def save_dense_sample_containment(
    per_sample_rows: list[dict],
    summary: dict,
    output_dir: Path,
):
    """Save dense-sampling containment details and summary."""
    csv_path = output_dir / "dense_sample_containment.csv"
    json_path = output_dir / "dense_sample_containment_summary.json"

    if per_sample_rows:
        fieldnames = list(per_sample_rows[0].keys())
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in per_sample_rows:
                out = {}
                for k, v in row.items():
                    if isinstance(v, bool):
                        out[k] = int(v)
                    elif isinstance(v, float):
                        out[k] = f"{v:.8f}"
                    else:
                        out[k] = v
                writer.writerow(out)

    with json_path.open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved dense-sampling containment CSV: {csv_path}")
    print(f"Saved dense-sampling containment summary: {json_path}")


def select_plot_indices(num_features: int, max_features_plot: int) -> np.ndarray:
    """Select feature indices for plotting; max_features_plot<=0 means all."""
    if max_features_plot <= 0 or num_features <= max_features_plot:
        return np.arange(num_features)
    return np.linspace(0, num_features - 1, max_features_plot, dtype=int)


def draw_layer_errorbar_panel(
    ax: plt.Axes,
    layer_name: str,
    layer_data: dict,
    max_features_plot: int,
):
    """Draw a single layer panel with error-bar style firing-rate bounds."""
    lb = np.asarray(layer_data["neuron_lb"], dtype=float)
    ub = np.asarray(layer_data["neuron_ub"], dtype=float)
    center = np.asarray(layer_data["neuron_center"], dtype=float)

    selected_idx = select_plot_indices(len(lb), max_features_plot)
    lb_sel = lb[selected_idx]
    ub_sel = ub[selected_idx]
    center_sel = center[selected_idx]

    lower_err = np.maximum(center_sel - lb_sel, 0.0)
    upper_err = np.maximum(ub_sel - center_sel, 0.0)

    classes = selected_idx

    ax.errorbar(
        classes,
        center_sel,
        yerr=[lower_err, upper_err],
        fmt="o",
        color="navy",
        ecolor="crimson",
        elinewidth=2.0,
        capsize=5,
        capthick=1.5,
        markersize=5,
        markerfacecolor="white",
        markeredgewidth=1.5,
        label="Formal bounds",
        zorder=3,
    )

    ax.vlines(
        classes,
        lb_sel,
        ub_sel,
        colors="lightcoral",
        linewidth=3,
        alpha=0.2,
        zorder=1,
    )

    ax.plot(
        classes,
        lb_sel,
        linestyle="None",
        marker="_",
        color="crimson",
        markersize=12,
        markeredgewidth=1.5,
        label="Lower / upper",
        zorder=4,
    )
    ax.plot(
        classes,
        ub_sel,
        linestyle="None",
        marker="_",
        color="crimson",
        markersize=12,
        markeredgewidth=1.5,
        zorder=4,
    )

    ax.set_title(
        f"{layer_name} | neurons={layer_data['num_neurons']} (showing {len(selected_idx)})",
        fontsize=10,
        fontweight="bold",
    )
    if max_features_plot > 0 and len(selected_idx) < len(lb):
        ax.set_xlabel("Neuron index (subsampled)")
    else:
        ax.set_xlabel("Neuron index")
    ax.set_xticks(classes)
    if len(classes) > 30:
        step = max(1, len(classes) // 15)
        shown = classes[::step]
        ax.set_xticks(shown)
    ax.set_xticklabels([str(int(v)) for v in ax.get_xticks()], rotation=45, ha="right")
    ax.set_ylabel("Firing rate (spike_count / T)")
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")

    ax.set_ylim(-0.05, 1.05)


def plot_layerwise_errorbars(
    layer_bounds: dict,
    output_dir: Path,
    max_features_plot: int,
    epsilon: float,
    epsilon_value: int,
    sample_idx: int,
):
    """Plot per-layer bounds with error-bar style ranges."""
    layer_names = [name for name in LAYER_ORDER if name in layer_bounds]
    n = len(layer_names)

    cols = 2
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 4.5 * rows))
    axes = np.array(axes).reshape(-1)

    for i, layer_name in enumerate(layer_names):
        draw_layer_errorbar_panel(
            ax=axes[i],
            layer_name=layer_name,
            layer_data=layer_bounds[layer_name],
            max_features_plot=max_features_plot,
        )

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle(
        f"Layer-wise Reachability Bounds (Rate-Coding) | sample={sample_idx} | "
        f"eps={epsilon:.6f} (Δ={epsilon_value})",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = output_dir / "layerwise_bounds_errorbars.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved layer-wise errorbar plot to: {out_path}")


def plot_propagation_summary(
    layer_bounds: dict,
    output_dir: Path,
    epsilon: float,
    epsilon_value: int,
    sample_idx: int,
):
    """Plot summary of firing-rate bound evolution across layers."""
    layer_names = [name for name in LAYER_ORDER if name in layer_bounds]

    mean_lb = [float(np.mean(layer_bounds[name]["neuron_lb"])) for name in layer_names]
    mean_ub = [float(np.mean(layer_bounds[name]["neuron_ub"])) for name in layer_names]
    mean_center = [float(np.mean(layer_bounds[name]["neuron_center"])) for name in layer_names]
    mean_width = [float(np.mean(layer_bounds[name]["neuron_width"])) for name in layer_names]

    classes = np.arange(len(layer_names))
    lower_err = np.maximum(np.array(mean_center) - np.array(mean_lb), 0.0)
    upper_err = np.maximum(np.array(mean_ub) - np.array(mean_center), 0.0)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.errorbar(
        classes,
        mean_center,
        yerr=[lower_err, upper_err],
        fmt="o",
        color="navy",
        ecolor="crimson",
        elinewidth=2.5,
        capsize=8,
        capthick=2,
        markersize=8,
        markerfacecolor="white",
        markeredgewidth=2,
        label="Mean layer bounds",
        zorder=3,
    )
    ax.vlines(
        classes,
        mean_lb,
        mean_ub,
        colors="lightcoral",
        linewidth=5,
        alpha=0.18,
        zorder=1,
    )
    ax.plot(
        classes,
        mean_lb,
        linestyle="None",
        marker="_",
        color="crimson",
        markersize=18,
        markeredgewidth=2,
        label="Lower / upper mean",
        zorder=4,
    )
    ax.plot(
        classes,
        mean_ub,
        linestyle="None",
        marker="_",
        color="crimson",
        markersize=18,
        markeredgewidth=2,
        zorder=4,
    )
    ax.set_xticks(classes)
    ax.set_xticklabels(layer_names, rotation=25, ha="right")
    ax.set_ylabel("Mean neuron firing rate")
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    ax.legend(loc="best", fontsize=9)

    ax.set_title(
        f"Propagation Summary Across Layers | sample={sample_idx} | "
        f"eps={epsilon:.6f} (Δ={epsilon_value})",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    out_path = output_dir / "layerwise_bounds_propagation_summary.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved propagation summary plot to: {out_path}")


def plot_lif_stacked_neuron_errorbars(
    layer_bounds: dict,
    output_dir: Path,
    epsilon: float,
    epsilon_value: int,
    sample_idx: int,
):
    """
    Plot stacked per-neuron firing-rate bounds for lif1 and lif2.

    This uses full per-neuron x-axis (no averaging across neurons), with
    error-bar style ranges from vertex-induced perturbation variation.
    """
    required_layers = ["lif1", "lif2"]
    present_layers = [name for name in required_layers if name in layer_bounds]
    if len(present_layers) < 2:
        print("Skipping lif stacked plot: lif1/lif2 bounds unavailable.")
        return

    fig, axes = plt.subplots(2, 1, figsize=(18, 10), sharex=False)

    for ax, layer_name in zip(axes, required_layers):
        layer_data = layer_bounds[layer_name]
        lb = np.asarray(layer_data["neuron_lb"], dtype=float)
        ub = np.asarray(layer_data["neuron_ub"], dtype=float)
        center = np.asarray(layer_data["neuron_center"], dtype=float)

        classes = np.arange(len(lb))
        lower_err = np.maximum(center - lb, 0.0)
        upper_err = np.maximum(ub - center, 0.0)

        ax.errorbar(
            classes,
            center,
            yerr=[lower_err, upper_err],
            fmt="o",
            color="navy",
            ecolor="crimson",
            elinewidth=2.0,
            capsize=4,
            capthick=1.3,
            markersize=3.5,
            markerfacecolor="white",
            markeredgewidth=1.2,
            label="Formal bounds",
            zorder=3,
        )

        ax.vlines(
            classes,
            lb,
            ub,
            colors="lightcoral",
            linewidth=2.5,
            alpha=0.18,
            zorder=1,
        )

        ax.plot(
            classes,
            lb,
            linestyle="None",
            marker="_",
            color="crimson",
            markersize=8,
            markeredgewidth=1.5,
            label="Lower / upper",
            zorder=4,
        )
        ax.plot(
            classes,
            ub,
            linestyle="None",
            marker="_",
            color="crimson",
            markersize=8,
            markeredgewidth=1.5,
            zorder=4,
        )

        ax.set_title(
            f"{layer_name}: per-neuron firing-rate bounds (neurons={len(lb)})",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_ylabel("Firing rate (spike_count / T)")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, axis="y", alpha=0.3, linestyle="--")
        ax.legend(loc="best", fontsize=9)

        # Show sparse ticks for readability while preserving full neuron index axis
        if len(classes) > 0:
            tick_step = max(1, len(classes) // 20)
            shown_ticks = classes[::tick_step]
            ax.set_xticks(shown_ticks)
            ax.set_xticklabels([str(int(v)) for v in shown_ticks], rotation=45, ha="right")

    axes[-1].set_xlabel("Neuron index")
    fig.suptitle(
        f"LIF Layer Neuron-wise Firing-Rate Bounds | sample={sample_idx} | "
        f"eps={epsilon:.6f} (Δ={epsilon_value})",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = output_dir / "layerwise_lif_stacked_errorbars.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved LIF stacked errorbar plot to: {out_path}")


def save_layer_bounds(layer_bounds: dict, output_dir: Path):
    """Save per-neuron firing-rate bounds and layer summaries to CSV/JSON."""
    csv_path = output_dir / "layerwise_neuron_rate_bounds.csv"
    json_path = output_dir / "layerwise_neuron_rate_bounds.json"
    summary_csv = output_dir / "layerwise_summary.csv"

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "layer",
            "neuron_index",
            "lower_bound",
            "center",
            "upper_bound",
            "width",
        ])

        for layer_name in LAYER_ORDER:
            if layer_name not in layer_bounds:
                continue
            lb = np.asarray(layer_bounds[layer_name]["neuron_lb"], dtype=float)
            ub = np.asarray(layer_bounds[layer_name]["neuron_ub"], dtype=float)
            center = np.asarray(layer_bounds[layer_name]["neuron_center"], dtype=float)
            width = np.asarray(layer_bounds[layer_name]["neuron_width"], dtype=float)

            for i in range(len(lb)):
                writer.writerow([
                    layer_name,
                    i,
                    f"{lb[i]:.6f}",
                    f"{center[i]:.6f}",
                    f"{ub[i]:.6f}",
                    f"{width[i]:.6f}",
                ])

    json_rows = []
    summary_rows = []
    for layer_name in LAYER_ORDER:
        if layer_name not in layer_bounds:
            continue

        lb = np.asarray(layer_bounds[layer_name]["neuron_lb"], dtype=float)
        ub = np.asarray(layer_bounds[layer_name]["neuron_ub"], dtype=float)
        center = np.asarray(layer_bounds[layer_name]["neuron_center"], dtype=float)
        width = np.asarray(layer_bounds[layer_name]["neuron_width"], dtype=float)

        json_rows.append({
            "layer": layer_name,
            "num_neurons": int(layer_bounds[layer_name]["num_neurons"]),
            "num_vertices": int(layer_bounds[layer_name]["num_vertices"]),
            "source": layer_bounds[layer_name]["source"],
            "neuron_lb": [round(v, 6) for v in lb.tolist()],
            "neuron_center": [round(v, 6) for v in center.tolist()],
            "neuron_ub": [round(v, 6) for v in ub.tolist()],
        })

        summary_rows.append({
            "layer": layer_name,
            "num_neurons": int(layer_bounds[layer_name]["num_neurons"]),
            "num_vertices": int(layer_bounds[layer_name]["num_vertices"]),
            "source": layer_bounds[layer_name]["source"],
            "mean_lb": float(np.mean(lb)),
            "mean_center": float(np.mean(center)),
            "mean_ub": float(np.mean(ub)),
            "mean_width": float(np.mean(width)),
            "max_width": float(np.max(width)),
        })

    with json_path.open("w") as f:
        json.dump(json_rows, f, indent=2)

    with summary_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "layer",
                "num_neurons",
                "num_vertices",
                "source",
                "mean_lb",
                "mean_center",
                "mean_ub",
                "mean_width",
                "max_width",
            ],
        )
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({
                "layer": row["layer"],
                "num_neurons": row["num_neurons"],
                "num_vertices": row["num_vertices"],
                "source": row["source"],
                "mean_lb": f"{row['mean_lb']:.6f}",
                "mean_center": f"{row['mean_center']:.6f}",
                "mean_ub": f"{row['mean_ub']:.6f}",
                "mean_width": f"{row['mean_width']:.6f}",
                "max_width": f"{row['max_width']:.6f}",
            })

    print(f"Saved neuron-rate bounds to: {csv_path} and {json_path}")
    print(f"Saved layer summary to: {summary_csv}")



def main():
    parser = argparse.ArgumentParser(
        description="Experiment 5.3: layer-wise rate-coding reachability analysis"
    )
    parser.add_argument("--image-idx", type=int, default=0, help="MNIST test image index")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint path")
    parser.add_argument(
        "--epsilon-value",
        type=int,
        default=5,
        help="Pixel-delta epsilon (e.g., 1, 3, 5)",
    )
    parser.add_argument(
        "--use-raw-epsilon",
        action="store_true",
        help="Interpret epsilon-value directly, instead of delta/255",
    )
    parser.add_argument(
        "--num-perturb-pixels",
        type=int,
        default=10,
        help="Number of random non-background perturbed pixels",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for pixel selection")
    parser.add_argument(
        "--max-features-plot",
        type=int,
        default=0,
        help="Max neurons shown per layer in error-bar plots (<=0 shows all)",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose reachability output")
    parser.add_argument(
        "--num-dense-samples",
        type=int,
        default=100,
        help="Number of dense random samples drawn inside input epsilon bounds",
    )
    parser.add_argument(
        "--containment-tol",
        type=float,
        default=1e-8,
        help="Numerical tolerance for in-bound containment checks",
    )
    args = parser.parse_args()

    epsilon = convert_epsilon_value(args.epsilon_value, args.use_raw_epsilon)
    device = torch.device("cpu")

    cwd = Path.cwd()
    if cwd.name == "MNIST_examples":
        output_dir = Path("outputs/rate_star_layerwise_reachability")
        if args.checkpoint is None:
            args.checkpoint = "checkpoints/snn_mnist_rate_best_small.pth"
    else:
        output_dir = Path("examples/MNIST_examples/outputs/rate_star_layerwise_reachability")
        if args.checkpoint is None:
            args.checkpoint = "examples/MNIST_examples/checkpoints/snn_mnist_rate_best_small.pth"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 90)
    print("EXPERIMENT 5.3: ENCODING-SPECIFIC REACHABILITY (RATE-CODING)")
    print(f"Image index: {args.image_idx}")
    print(f"Epsilon delta: {args.epsilon_value}")
    print(f"Epsilon used: {epsilon:.6f}")
    print(f"Perturbed pixels: {args.num_perturb_pixels} | seed={args.seed}")
    print("=" * 90)

    model = load_small_rate_model(args.checkpoint, device)
    num_steps = getattr(model, "num_steps", 25)

    image, label = load_test_image(args.image_idx)
    print(f"Loaded test image idx={args.image_idx}, true label={label}")

    input_star, input_shape, _ = create_input_star_random(
        image=image,
        epsilon=epsilon,
        num_perturb_pixels=args.num_perturb_pixels,
        seed=args.seed,
    )

    output_lb, output_ub, vertex_outputs, all_layer_activations = compute_reachability_rate_small(
        model=model,
        input_star=input_star,
        input_shape=input_shape,
        num_steps=num_steps,
        device=device,
        verbose=args.verbose,
    )

    layer_bounds = compute_layer_firing_rate_bounds(
        all_layer_activations=all_layer_activations,
        vertex_outputs=vertex_outputs,
    )

    save_layer_bounds(layer_bounds, output_dir)
    plot_layerwise_errorbars(
        layer_bounds=layer_bounds,
        output_dir=output_dir,
        max_features_plot=args.max_features_plot,
        epsilon=epsilon,
        epsilon_value=args.epsilon_value,
        sample_idx=args.image_idx,
    )
    plot_propagation_summary(
        layer_bounds=layer_bounds,
        output_dir=output_dir,
        epsilon=epsilon,
        epsilon_value=args.epsilon_value,
        sample_idx=args.image_idx,
    )
    plot_lif_stacked_neuron_errorbars(
        layer_bounds=layer_bounds,
        output_dir=output_dir,
        epsilon=epsilon,
        epsilon_value=args.epsilon_value,
        sample_idx=args.image_idx,
    )

    # Dense sampling verification: check concrete points remain in computed bounds
    sampled_points = sample_points_from_input_star(
        input_star=input_star,
        num_samples=args.num_dense_samples,
        seed=args.seed + 12345,
    )
    per_sample_rows, containment_summary = verify_dense_sample_containment(
        model=model,
        input_shape=input_shape,
        layer_bounds=layer_bounds,
        sampled_points=sampled_points,
        num_steps=num_steps,
        device=device,
        tol=args.containment_tol,
    )
    save_dense_sample_containment(
        per_sample_rows=per_sample_rows,
        summary=containment_summary,
        output_dir=output_dir,
    )

    print("\nOutput layer bounds:")
    print(f"  Lower: {np.asarray(output_lb, dtype=float)}")
    print(f"  Upper: {np.asarray(output_ub, dtype=float)}")
    print("\nDense-sampling containment:")
    print(
        f"  Global in-bounds: {containment_summary['global_in_count']}/"
        f"{containment_summary['num_samples']} "
        f"({containment_summary['global_in_percent']:.1f}%)"
    )
    for layer_name in [name for name in LAYER_ORDER if name in layer_bounds]:
        c = containment_summary["layer_in_count"][layer_name]
        p = containment_summary["layer_in_percent"][layer_name]
        print(f"  {layer_name}: {c}/{containment_summary['num_samples']} ({p:.1f}%)")
    print(f"\nAll outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
