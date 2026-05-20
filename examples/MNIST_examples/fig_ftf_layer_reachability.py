"""
Publication figure: Layer-by-layer reachable set propagation — FTF CNN.

Generates a vertically stacked 6-panel figure matching Prompt 2A:
  Panel 1: Input image with perturbed pixels
  Panel 2: After Conv1 + LIF1 — spatial spike-time heatmap (1 channel)
  Panel 3: After MaxPool1 — downsampled heatmap (1 channel)
  Panel 4: After Conv2 + LIF2 — 4 representative channels (2×2 grid)
  Panel 5: After MaxPool2 — 1-D bar chart of 1024-dim spike-time ranges
  Panel 6: FC output — 10 class bars with [earliest, latest] spike time

Usage:
    uv run python examples/MNIST_examples/fig_ftf_layer_reachability.py
    uv run python examples/MNIST_examples/fig_ftf_layer_reachability.py --epsilon 0.03 --k 5
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import numpy as np
import torch
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.sets import Star
from src.snn_decomp.sets.ftf_star_rep_cnn import FTFStarRepCNN
from snn_classifier_mnist_ftf import SNNClassifier, encode_first_to_fire

# ── style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 9,
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.0,
})

# Spike-time colour map: yellow (early) → blue (late) → black (never)
_spike_colors = plt.cm.YlGnBu_r(np.linspace(0, 1, 256))
_spike_colors[-1] = [0, 0, 0, 1]  # black for "never fires"
SPIKE_CMAP = mcolors.ListedColormap(_spike_colors)

COL_VERIFIED = "#2ca02c"
COL_GRAY = "#b0b0b0"
COL_RANGE_FILL = "#4C72B0"
COL_RANGE_EDGE = "#1f4e79"


# ═══════════════════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def load_model(ckpt, device):
    m = SNNClassifier(beta=0.95, num_steps=25)
    d = torch.load(ckpt, map_location=device)
    m.load_state_dict(d["model_state_dict"] if isinstance(d, dict) and "model_state_dict" in d else d)
    return m.to(device).eval()


def load_test_image(idx):
    ds = datasets.MNIST("data", train=False, download=True, transform=transforms.ToTensor())
    img, lab = ds[idx]
    return img.numpy(), lab


def create_input_star(image, eps, k):
    flat = image.flatten()
    nonbg = np.where(flat > 0)[0]
    brightest = nonbg[np.argsort(flat[nonbg])[-k:]]
    lb, ub = flat.copy(), flat.copy()
    for i in brightest:
        lb[i] = np.clip(flat[i] - eps, 0, 1)
        ub[i] = np.clip(flat[i] + eps, 0, 1)
    star = Star.from_bounds(lb, ub)
    coords = [(i // 28, i % 28) for i in brightest]
    return star, image.shape, coords, brightest


def first_spike_times(acts, T, threshold=0.5):
    """Return (V, N) array of first-spike timestep from (V, T, ...) activations."""
    if acts.ndim == 5:
        V, T_, C, H, W = acts.shape
        a = acts.reshape(V, T_, C * H * W)
    elif acts.ndim == 3:
        a = acts
    else:
        raise ValueError(acts.shape)
    V, T_, N = a.shape
    fst = np.full((V, N), T, dtype=np.float32)
    for v in range(V):
        for n in range(N):
            idx = np.where(a[v, :, n] > threshold)[0]
            if len(idx):
                fst[v, n] = idx[0]
    return fst


def pick_best_channel(fst, spatial_shape):
    """Pick the channel with most spike-time variation."""
    C, H, W = spatial_shape
    mean_2d = fst.mean(axis=0).reshape(C, H, W)
    var = mean_2d.std(axis=(1, 2))
    return int(np.argmax(var))


# ═══════════════════════════════════════════════════════════════════════════════
#  Figure builder  (Prompt 2A layout — 6 vertical panels)
# ═══════════════════════════════════════════════════════════════════════════════

def build_figure(
    image, perturbed_coords, layer_acts, vertex_outputs,
    T, eps, k, label, save_path,
):
    # ── classify layers by index ──────────────────────────────────────────────
    import re

    def _layer_index(name: str) -> int:
        """Extract the trailing integer from names like 'conv2d3' → 3, 'leaky1' → 1."""
        m = re.search(r"(\d+)$", name)
        return int(m.group(1)) if m else 0

    sorted_names = sorted(layer_acts.keys(), key=_layer_index)
    layers = []  # (name, kind, acts)
    for n in sorted_names:
        a = layer_acts[n]
        if "leaky" in n:
            layers.append((n, "LIF", a))
        elif "conv" in n:
            layers.append((n, "Conv", a))
        elif "maxpool" in n:
            layers.append((n, "Pool", a))
        elif "linear" in n:
            layers.append((n, "Linear", a))
        elif "flatten" in n:
            layers.append((n, "Flatten", a))
        else:
            layers.append((n, n, a))

    # ── identify the 5 intermediate panels ────────────────────────────────────
    # We expect: Conv0, LIF1, Pool2, Conv3, LIF4, Pool5, Linear6
    # Merge Conv+LIF pairs; keep pools and linear separate.
    panels = []  # (title, kind, fst, spatial_shape_or_None, acts)
    i = 0
    while i < len(layers):
        name, kind, acts = layers[i]
        if kind == "Conv" and i + 1 < len(layers) and layers[i + 1][1] == "LIF":
            lif_name, _, lif_acts = layers[i + 1]
            sp = lif_acts.shape[2:] if lif_acts.ndim == 5 else None
            fst = first_spike_times(lif_acts, T, 0.5)
            # Infer conv params from shape
            if lif_acts.ndim == 5:
                _, _, C_out, H_out, W_out = lif_acts.shape
                panels.append((f"Conv(to {C_out}, {H_out}x{W_out}) + LIF", "conv_lif", fst, sp, lif_acts))
            else:
                panels.append(("Conv + LIF", "conv_lif", fst, sp, lif_acts))
            i += 2
        elif kind == "Pool":
            sp = acts.shape[2:] if acts.ndim == 5 else None
            fst = first_spike_times(acts, T, 0.1)
            if acts.ndim == 5:
                _, _, C, H, W = acts.shape
                panels.append((f"MaxPool {C}x{H}x{W}", "pool", fst, sp, acts))
            else:
                panels.append(("MaxPool", "pool", fst, sp, acts))
            i += 1
        elif kind == "Linear":
            fst = first_spike_times(acts, T, 0.1)
            panels.append(("FC output", "linear", fst, None, acts))
            i += 1
        elif kind == "Flatten":
            i += 1  # skip
        else:
            i += 1

    num_vertices = vertex_outputs.shape[0]

    # vertex-wise robustness: predicted = class with lowest upper bound (fires earliest in worst case)
    winners = np.argmin(vertex_outputs, axis=1)
    predicted = int(np.argmin(vertex_outputs.max(axis=0)))  # lowest ub = tightest earliest spike
    robust = bool(np.all(winners == predicted))
    win_pct = 100 * np.mean(winners == predicted)

    # ── figure layout: 6 rows (input + 5 panels merged into fewer if needed) ─
    # Row heights: input image row is shorter, middle rows are uniform, output row wider
    n_rows = 1 + len(panels)  # input panel + each layer panel

    # For Conv2+LIF2, we need a taller row (2x2 grid), so allocate more height
    row_heights = []
    for idx in range(n_rows):
        if idx == 0:
            row_heights.append(1.2)   # input
        elif idx <= len(panels):
            p_kind = panels[idx - 1][1]
            if p_kind == "conv_lif" and panels[idx - 1][3] is not None and panels[idx - 1][3][0] > 12:
                row_heights.append(2.2)  # Conv2+LIF2 gets 2x2 grid
            elif p_kind == "linear":
                row_heights.append(1.5)  # output panel
            else:
                row_heights.append(1.2)

    fig_height = sum(row_heights) * 2.0 + 2.0
    fig = plt.figure(figsize=(10.0, fig_height))
    gs = gridspec.GridSpec(n_rows, 1, height_ratios=row_heights, hspace=0.65)

    # ── Panel 0: Input ────────────────────────────────────────────────────────
    gs_input = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0],
                                                width_ratios=[1, 1.2], wspace=0.3)
    ax_in = fig.add_subplot(gs_input[0])
    ax_in.imshow(image[0], cmap="gray", vmin=0, vmax=1)
    for y, x in perturbed_coords:
        ax_in.plot(x, y, "s", color="red", markersize=8,
                   markerfacecolor="none", markeredgewidth=1.8)
        ax_in.plot([x - 0.4, x + 0.4], [y, y], color="red", lw=1.8)
    ax_in.set_title(f"Input Star ($\\varepsilon$={eps}, k={k} pixels)",
                    fontweight="bold", fontsize=12)
    ax_in.set_xlabel("Pixel x")
    ax_in.set_ylabel("Pixel y")

    # Description text panel
    ax_desc = fig.add_subplot(gs_input[1])
    ax_desc.axis("off")
    desc_text = (
        f"MNIST digit {label} (28x28 grayscale)\n"
        f"Red squares: {k} brightest pixels perturbed\n"
        f"Perturbation: each pixel $x_k \\in [x_k - {eps},\\, x_k + {eps}]$\n"
        f"FTF encoding: $t_k = \\lceil(1 - x_k)(T-1)\\rceil + 1$\n"
        f"Brighter pixels fire earlier (lower $t_k$)\n"
        f"Total vertices enumerated: $2^{{{k}}}$ = {2**k} corners\n"
        f"+ edge midpoints + center = {num_vertices} total"
    )
    ax_desc.text(0.05, 0.5, desc_text, transform=ax_desc.transAxes,
                 fontsize=9.5, va="center", ha="left",
                 bbox=dict(boxstyle="round,pad=0.5", facecolor="#f0f4fa",
                           edgecolor="#a0b0c0", alpha=0.9),
                 linespacing=1.6)

    # ── Layer panels ──────────────────────────────────────────────────────────
    for p_idx, (title, kind, fst, spatial, acts) in enumerate(panels):
        row = p_idx + 1
        V_pts = fst.shape[0]
        N_feat = fst.shape[1]
        min_t = fst.min(axis=0)
        max_t = fst.max(axis=0)
        mean_t = fst.mean(axis=0)
        range_t = max_t - min_t

        if kind == "conv_lif" and spatial is not None:
            C, H, W = spatial

            if C <= 16:
                # ── Panel 2/3 style: single-channel heatmap + uncertainty + desc ──
                ch = pick_best_channel(fst, spatial)
                mean_map = mean_t.reshape(C, H, W)[ch]
                range_map = range_t.reshape(C, H, W)[ch]

                gs_inner = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[row],
                                                           width_ratios=[1, 1, 0.05, 0.8], wspace=0.2)
                ax_mean = fig.add_subplot(gs_inner[0])
                im1 = ax_mean.imshow(mean_map, cmap=SPIKE_CMAP, vmin=0, vmax=T,
                                     interpolation="nearest")
                ax_mean.set_title(f"{title}\nch {ch}: mean spike time", fontsize=10)
                ax_mean.set_xticks([]); ax_mean.set_yticks([])

                ax_range = fig.add_subplot(gs_inner[1])
                im2 = ax_range.imshow(range_map, cmap="Reds", vmin=0,
                                      vmax=max(range_map.max(), 1),
                                      interpolation="nearest")
                ax_range.set_title(f"Spike-time range\n($t_{{max}} - t_{{min}}$)", fontsize=10)
                ax_range.set_xticks([]); ax_range.set_yticks([])

                ax_cb = fig.add_subplot(gs_inner[2])
                ax_cb.axis("off")
                plt.colorbar(im1, ax=ax_mean, fraction=0.046, pad=0.04, label="Time step")
                plt.colorbar(im2, ax=ax_range, fraction=0.046, pad=0.04, label="Range")

                # Description sidebar
                ax_info = fig.add_subplot(gs_inner[3])
                ax_info.axis("off")
                n_active = int(np.sum(mean_t.mean(axis=0) < T))
                n_total = N_feat
                pct_var = 100 * np.mean(range_t > 0)
                info_text = (
                    f"Output: {C}x{H}x{W} ({n_total} neurons)\n"
                    f"Active neurons: {n_active}/{n_total}\n"
                    f"Neurons with variation: {pct_var:.1f}%\n"
                    f"Yellow = early spike (t~1)\n"
                    f"Blue = late spike (t~{T})\n"
                    f"Black = never fires\n"
                    f"Red intensity = uncertainty\n"
                    f"due to input perturbation"
                )
                ax_info.text(0.05, 0.5, info_text, transform=ax_info.transAxes,
                             fontsize=8.5, va="center", ha="left",
                             bbox=dict(boxstyle="round,pad=0.4", facecolor="#faf5f0",
                                       edgecolor="#c0a080", alpha=0.85),
                             linespacing=1.5)

            else:
                # ── Panel 4 style: Conv2+LIF2 with many channels -- 2x2 grid + desc ──
                gs_outer = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[row],
                                                            width_ratios=[3, 1], wspace=0.15)
                gs_inner = gridspec.GridSpecFromSubplotSpec(2, 4, subplot_spec=gs_outer[0],
                                                           wspace=0.25, hspace=0.5)
                mean_per_ch = mean_t.reshape(C, H, W)
                range_per_ch = range_t.reshape(C, H, W)
                ch_var = mean_per_ch.std(axis=(1, 2))
                top4 = np.argsort(ch_var)[-4:][::-1]

                range_vmax = max(range_per_ch[top4].max(), 1)

                # Top row: mean spike time
                for grid_idx, ch in enumerate(top4):
                    ax_ch = fig.add_subplot(gs_inner[0, grid_idx])
                    im = ax_ch.imshow(mean_per_ch[ch], cmap=SPIKE_CMAP, vmin=0, vmax=T,
                                      interpolation="nearest")
                    ax_ch.set_title(f"ch {ch} mean", fontsize=8.5)
                    ax_ch.set_xticks([]); ax_ch.set_yticks([])

                # Bottom row: range
                for grid_idx, ch in enumerate(top4):
                    ax_ch = fig.add_subplot(gs_inner[1, grid_idx])
                    im = ax_ch.imshow(range_per_ch[ch], cmap="Reds", vmin=0,
                                      vmax=range_vmax, interpolation="nearest")
                    ax_ch.set_title(f"ch {ch} range", fontsize=8.5)
                    ax_ch.set_xticks([]); ax_ch.set_yticks([])

                # Outer title
                fig.text(0.42, gs[row].get_position(fig).y1 + 0.005,
                         f"{title} -- 4 most variable channels",
                         ha="center", fontsize=10, fontweight="bold")

                # Description sidebar
                ax_info = fig.add_subplot(gs_outer[1])
                ax_info.axis("off")
                n_active = int(np.sum(mean_t.mean(axis=0) < T))
                pct_var = 100 * np.mean(range_t > 0)
                info_text = (
                    f"Output: {C}x{H}x{W}\n"
                    f"({C*H*W} neurons total)\n"
                    f"Active: {n_active}/{C*H*W}\n"
                    f"With variation: {pct_var:.1f}%\n\n"
                    f"Top row: mean first-spike\n"
                    f"time across all vertices\n"
                    f"Bottom row: spike-time\n"
                    f"range (uncertainty width)\n\n"
                    f"Showing 4 of {C} channels\n"
                    f"with highest spatial variance"
                )
                ax_info.text(0.05, 0.5, info_text, transform=ax_info.transAxes,
                             fontsize=8.5, va="center", ha="left",
                             bbox=dict(boxstyle="round,pad=0.4", facecolor="#f0faf0",
                                       edgecolor="#80c080", alpha=0.85),
                             linespacing=1.4)

        elif kind == "pool":
            if spatial is not None and len(spatial) == 3:
                C, H, W = spatial
                total_feat = C * H * W
                if H >= 4 and W >= 4:  # spatial heatmap whenever spatial dims are meaningful
                    ch = pick_best_channel(fst, spatial)
                    gs_inner = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[row],
                                                               width_ratios=[1, 1, 0.05, 0.8], wspace=0.2)
                    ax_mean = fig.add_subplot(gs_inner[0])
                    mean_map = mean_t.reshape(C, H, W)[ch]
                    im1 = ax_mean.imshow(mean_map, cmap=SPIKE_CMAP, vmin=0, vmax=T,
                                         interpolation="nearest")
                    ax_mean.set_title(f"{title}\nch {ch}: mean spike time", fontsize=10)
                    ax_mean.set_xticks([]); ax_mean.set_yticks([])

                    ax_range = fig.add_subplot(gs_inner[1])
                    range_map = range_t.reshape(C, H, W)[ch]
                    im2 = ax_range.imshow(range_map, cmap="Reds", vmin=0,
                                          vmax=max(range_map.max(), 1),
                                          interpolation="nearest")
                    ax_range.set_title("Spike-time range", fontsize=10)
                    ax_range.set_xticks([]); ax_range.set_yticks([])

                    ax_cb = fig.add_subplot(gs_inner[2])
                    ax_cb.axis("off")
                    plt.colorbar(im1, ax=ax_mean, fraction=0.046, pad=0.04, label="t")
                    plt.colorbar(im2, ax=ax_range, fraction=0.046, pad=0.04, label="$\\Delta t$")

                    # Description sidebar
                    ax_info = fig.add_subplot(gs_inner[3])
                    ax_info.axis("off")
                    pct_tight = 100 * np.mean(range_t == 0)
                    info_text = (
                        f"MaxPool2d(2x2, stride 2)\n"
                        f"Spatial: {H}x{W} per channel\n"
                        f"{C} channels, {C*H*W} neurons\n"
                        f"Tight (no variation): {pct_tight:.0f}%\n\n"
                        f"Pooling preserves the\n"
                        f"spike-time ordering from\n"
                        f"the preceding LIF layer"
                    )
                    ax_info.text(0.05, 0.5, info_text, transform=ax_info.transAxes,
                                 fontsize=8.5, va="center", ha="left",
                                 bbox=dict(boxstyle="round,pad=0.4", facecolor="#f5f0fa",
                                           edgecolor="#a080c0", alpha=0.85),
                                 linespacing=1.4)
                else:
                    # Large pool (e.g. Pool2 64x4x4=1024) -- 1D bar chart
                    gs_inner = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[row],
                                                               width_ratios=[3, 1], wspace=0.15)
                    ax = fig.add_subplot(gs_inner[0])
                    n_show = min(N_feat, 400)
                    if N_feat > n_show:
                        idx = np.linspace(0, N_feat - 1, n_show, dtype=int)
                    else:
                        idx = np.arange(N_feat)
                    bar_h = np.maximum(range_t[idx], 0.3)
                    ax.bar(np.arange(len(idx)), bar_h, bottom=min_t[idx],
                           width=1.0, color=COL_RANGE_FILL, edgecolor="none", alpha=0.7)
                    ax.set_title(f"{title}  ({N_feat}-dim flattened)", fontsize=10)
                    ax.set_xlabel("Neuron index")
                    ax.set_ylabel("Spike time (steps)")
                    ax.set_ylim(-0.5, T + 0.5)
                    ax.invert_yaxis()
                    ax.grid(True, axis="y", alpha=0.15, lw=0.4)

                    # Description sidebar
                    ax_info = fig.add_subplot(gs_inner[1])
                    ax_info.axis("off")
                    pct_tight = 100 * np.mean(range_t == 0)
                    pct_active = 100 * np.mean(mean_t.mean(axis=0) < T)
                    info_text = (
                        f"Each bar = [min, max] spike\n"
                        f"time across {V_pts} vertices\n\n"
                        f"Tight (zero range): {pct_tight:.0f}%\n"
                        f"Active (fires before T): {pct_active:.0f}%\n\n"
                        f"Most neurons produce\n"
                        f"identical spike times across\n"
                        f"all vertices -- only neurons\n"
                        f"connected to perturbed\n"
                        f"pixels show variation"
                    )
                    ax_info.text(0.05, 0.5, info_text, transform=ax_info.transAxes,
                                 fontsize=8.5, va="center", ha="left",
                                 bbox=dict(boxstyle="round,pad=0.4", facecolor="#f5f0fa",
                                           edgecolor="#a080c0", alpha=0.85),
                                 linespacing=1.4)
            else:
                ax = fig.add_subplot(gs[row])
                n_show = min(N_feat, 400)
                idx = np.linspace(0, N_feat - 1, n_show, dtype=int) if N_feat > n_show else np.arange(N_feat)
                ax.bar(np.arange(len(idx)), range_t[idx], bottom=min_t[idx],
                       width=1.0, color=COL_RANGE_FILL, edgecolor="none", alpha=0.7)
                ax.set_title(f"{title}  ({N_feat}-dim)", fontsize=10)
                ax.set_xlabel("Neuron index")
                ax.set_ylabel("Spike time")
                ax.set_ylim(-0.5, T + 0.5)
                ax.invert_yaxis()
                ax.grid(True, axis="y", alpha=0.15, lw=0.4)

        elif kind == "linear":
            # ── FC output panel with description sidebar ──────────────────────
            gs_inner = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[row],
                                                       width_ratios=[3, 1], wspace=0.15)
            ax = fig.add_subplot(gs_inner[0])
            out_lb = vertex_outputs.min(axis=0)
            out_ub = vertex_outputs.max(axis=0)
            out_mean = vertex_outputs.mean(axis=0)
            classes = np.arange(len(out_lb))
            bar_h = out_ub - out_lb

            colors = [COL_VERIFIED if c == predicted else COL_GRAY for c in classes]
            ax.bar(classes, bar_h, bottom=out_lb, color=colors,
                   edgecolor="black", linewidth=0.6, alpha=0.85, zorder=2)
            ax.scatter(classes, out_mean, s=25, color="black", zorder=4, marker="d",
                       label="Mean")

            ax.annotate(
                f"Class {predicted}\nfires first",
                xy=(predicted, out_ub[predicted]),
                xytext=(predicted + 1.5, out_ub[predicted] + 3),
                fontsize=9, fontweight="bold", color=COL_VERIFIED,
                arrowprops=dict(arrowstyle="->", color=COL_VERIFIED, lw=1.4),
                ha="center",
            )

            status_str = "VERIFIED ROBUST" if robust else f"class {predicted} wins at {win_pct:.0f}% of vertices"
            ax.set_title(f"FC(10) Output  --  {status_str}", fontsize=11,
                         color=COL_VERIFIED if robust else "#cc6600")
            ax.set_xticks(classes)
            ax.set_xticklabels([str(c) for c in classes])
            ax.set_xlabel("Output class")
            ax.set_ylabel("First spike time (steps)")
            ax.set_ylim(-1, T + 1)
            ax.invert_yaxis()
            ax.legend(loc="lower right", fontsize=9)
            ax.grid(True, axis="y", alpha=0.15, lw=0.4)

            # Description sidebar
            ax_info = fig.add_subplot(gs_inner[1])
            ax_info.axis("off")
            gap = out_lb[predicted] - np.sort(out_ub)[0] if predicted != np.argmin(out_ub) else out_lb[predicted] - np.sort(out_ub)[1]
            runner_up = np.argsort(out_ub)
            runner_up = runner_up[runner_up != predicted][0] if len(runner_up) > 1 else -1
            info_text = (
                f"Verification result:\n"
                f"{'ROBUST' if robust else 'NOT ROBUST'}\n\n"
                f"Class {predicted} fires earliest\n"
                f"across all {num_vertices} vertices\n\n"
                f"FTF readout:\n"
                f"predicted = argmin_c(t_c)\n"
                f"Lower bound (best case):\n"
                f"  class {predicted}: t = {out_lb[predicted]:.0f}\n"
                f"Upper bound (worst case):\n"
                f"  class {predicted}: t = {out_ub[predicted]:.0f}\n\n"
                f"Green = predicted class\n"
                f"Gray = other classes"
            )
            ax_info.text(0.05, 0.5, info_text, transform=ax_info.transAxes,
                         fontsize=8.5, va="center", ha="left",
                         bbox=dict(boxstyle="round,pad=0.4",
                                   facecolor="#e8f5e9" if robust else "#fff3e0",
                                   edgecolor=COL_VERIFIED if robust else "#cc6600",
                                   alpha=0.9),
                         linespacing=1.4)

    # ── bottom annotation ─────────────────────────────────────────────────────
    fig.text(0.5, -0.01,
             f"Architecture: Conv(1 to 12, 5x5) + LIF + Pool(2) + Conv(12 to 64, 5x5) + LIF + Pool(2) + FC(1024 to 10)  |  "
             f"LIF: beta=0.95, theta=1.0  |  T={T} steps  |  eps={eps}  |  {k} pixels  |  "
             f"{num_vertices} vertices",
             ha="center", fontsize=9, color="gray")

    fig.suptitle(
        "Layer-by-Layer Reachable Set Propagation -- First-to-Fire CNN on MNIST",
        fontsize=14, fontweight="bold", y=1.01,
    )

    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"Saved → {save_path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-idx", type=int, default=0)
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--output", type=str, default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    device = torch.device("cpu")
    T = 25
    script_dir = Path(__file__).parent

    if args.checkpoint is None:
        args.checkpoint = str(script_dir / "checkpoints" / "snn_mnist_best.pth")
    if args.output is None:
        out_dir = script_dir / "outputs" / "figures"
        out_dir.mkdir(parents=True, exist_ok=True)
        args.output = str(out_dir / "ftf_layer_reachability.png")

    print("=" * 70)
    print("FTF CNN  —  Layer-by-Layer Reachable Set Figure (Prompt 2A)")
    print("=" * 70)

    # 1. Model
    print("[1/4] Loading model …")
    model = load_model(args.checkpoint, device)

    # 2. Input
    print("[2/4] Preparing input star …")
    image, label = load_test_image(args.image_idx)
    star, shape, coords, indices = create_input_star(image, args.epsilon, args.k)
    print(f"       digit={label}, ε={args.epsilon}, k={args.k}, "
          f"vertices=2^{args.k}={2**args.k} + midpoints")

    # 3. Reachability
    print("[3/4] Running FTF pipeline …")
    container = SNNContainer(model, encoding_scheme="first-to-fire", time_steps=T)
    ftf = FTFStarRepCNN(container, star, input_shape=shape,
                        verbose=args.verbose, device=device)
    output_star = ftf.compute_reachability()

    for c in range(10):
        print(f"       Class {c}: [{output_star.state_lb[c]:.0f}, {output_star.state_ub[c]:.0f}]")
    winners = np.argmin(ftf.vertex_outputs, axis=1)
    predicted = int(np.argmin(output_star.state_ub))
    print(f"       Predicted: {predicted}  |  "
          f"Wins {100*np.mean(winners==predicted):.1f}% of {len(winners)} vertices")

    # 4. Figure
    print("[4/4] Building figure …")
    build_figure(
        image=image,
        perturbed_coords=coords,
        layer_acts=ftf.layer_activations,
        vertex_outputs=ftf.vertex_outputs,
        T=T, eps=args.epsilon, k=args.k, label=label,
        save_path=Path(args.output),
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
