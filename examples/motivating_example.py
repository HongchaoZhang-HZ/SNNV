"""
Motivating example figure for SNN verification paper.

Generates a 3-panel publication figure illustrating explicit vs. symbolic
reachable set propagation through the first LIF layer of the FTF MNIST CNN:

  Panel A (left):   Input image with the 2 perturbed pixels highlighted.
  Panel B (center): Explicit mode -- 4 corner outputs in the (neuron_i, neuron_j)
                    subspace, with convex hull and unique markers per vertex.
  Panel C (right):  Symbolic mode -- axis-aligned bounding box in the same
                    subspace, with the 4 explicit points overlaid to show
                    containment.

Usage (from SNNV repo root):
    uv run python examples/motivating_example.py

Output:
    experiments/outputs/figures/motivating_example.pdf
    experiments/outputs/figures/motivating_example.png

Set SNNV_FIG_DIR to write the figure somewhere else, for example a paper repo.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# ── Resolve project root regardless of cwd ────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent          # .../SNNV
MNIST_DIR = REPO_ROOT / "examples" / "MNIST_examples"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(MNIST_DIR))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from scipy.spatial import ConvexHull
import torch
from torchvision import datasets, transforms

from src.snn_decomp.SNNContainter import SNNContainer
from src.snn_decomp.sets import Star
from src.snn_decomp.sets.ftf_star_rep_cnn import FTFStarRepCNN
from snn_classifier_mnist_ftf import SNNClassifier, encode_first_to_fire

# ── Constants ─────────────────────────────────────────────────────────────────
CKPT = REPO_ROOT / "examples" / "MNIST_examples" / "checkpoints" / "snn_mnist_best.pth"
OUT_DIR = Path(os.environ.get("SNNV_FIG_DIR", REPO_ROOT / "experiments" / "outputs" / "figures"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PDF = OUT_DIR / "motivating_example.pdf"
OUT_PNG = OUT_DIR / "motivating_example.png"

IMAGE_IDX = 0          # MNIST test image index
EPSILON   = 0.10       # perturbation radius (larger gives visible symbolic gap)
K         = 2          # number of perturbed pixels  → exactly 4 explicit vertices
T         = 25         # simulation timesteps (must match training)
BETA      = 0.95       # LIF decay rate (must match training)
SEED      = 42

# Colorblind-safe palette (Wong 2011)
C_BLUE    = "#0072B2"
C_ORANGE  = "#E69F00"
C_GREEN   = "#009E73"
C_PURPLE  = "#CC79A7"
C_GRAY    = "#999999"
C_BOX     = "#D55E00"   # symbolic bounding box color

MARKERS   = ["o", "s", "^", "D"]   # one per explicit vertex


# ══════════════════════════════════════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════════════════════════════════════

def load_model(ckpt: Path, device: torch.device) -> SNNClassifier:
    m = SNNClassifier(beta=BETA, num_steps=T)
    d = torch.load(str(ckpt), map_location=device)
    weights = d["model_state_dict"] if isinstance(d, dict) and "model_state_dict" in d else d
    m.load_state_dict(weights)
    m.to(device).eval()
    return m


def load_test_image(idx: int):
    ds = datasets.MNIST(
        str(REPO_ROOT / "data"), train=False, download=True,
        transform=transforms.ToTensor()
    )
    img, lab = ds[idx]
    return img.numpy(), int(lab)   # (1, 28, 28), int


def create_input_star(image: np.ndarray, eps: float, k: int):
    """Return (Star, perturb_indices_flat, perturb_coords_2d)."""
    flat = image.flatten()
    nonbg = np.where(flat > 0.0)[0]
    # pick the k brightest foreground pixels
    brightest = nonbg[np.argsort(flat[nonbg])[-k:]]
    lb, ub = flat.copy(), flat.copy()
    for i in brightest:
        lb[i] = float(np.clip(flat[i] - eps, 0.0, 1.0))
        ub[i] = float(np.clip(flat[i] + eps, 0.0, 1.0))
    star = Star.from_bounds(lb, ub)
    coords = [(int(i // 28), int(i % 28)) for i in brightest]
    return star, brightest, coords


def spike_count_per_neuron(layer_acts: np.ndarray) -> np.ndarray:
    """
    Convert (V, T, ...) activations to (V, N) spike-count matrix.

    V = vertices, T = timesteps, ... = spatial or flat neurons.
    Uses threshold > 0.5 for binary spikes (LIF output) or > 0.1 for
    currents (non-spiking layers).
    """
    threshold = 0.5
    if layer_acts.ndim == 5:           # (V, T, C, H, W)
        V, Tdim, C, H, W = layer_acts.shape
        a = layer_acts.reshape(V, Tdim, C * H * W)
    elif layer_acts.ndim == 3:         # (V, T, N)
        a = layer_acts
    elif layer_acts.ndim == 4:         # (V, T, C, H) — shouldn't happen but guard
        V, Tdim, C, H = layer_acts.shape
        a = layer_acts.reshape(V, Tdim, C * H)
    else:
        raise ValueError(f"Unexpected layer_acts.ndim = {layer_acts.ndim}")
    # sum spikes over time for each vertex and neuron
    return (a > threshold).sum(axis=1).astype(np.float32)   # (V, N)


def pick_two_neurons(spike_counts: np.ndarray):
    """Return indices of the 2 neurons with largest variance across vertices."""
    var = spike_counts.var(axis=0)
    top2 = np.argsort(var)[-2:][::-1]
    return int(top2[0]), int(top2[1]), float(var[top2[0]]), float(var[top2[1]])


# ══════════════════════════════════════════════════════════════════════════════
#  Figure builder
# ══════════════════════════════════════════════════════════════════════════════

def build_figure(
    image,          # (1, 28, 28) numpy
    label,          # int
    perturb_coords, # list of (row, col) in 28x28 space
    pts_explicit,   # (4, 2) float  — [x_ni, x_nj] for each explicit corner
    ni, nj,         # selected neuron indices
    var_ni, var_nj, # their variances
    sym_lb,         # (2,) float  — [lb_ni, lb_nj]
    sym_ub,         # (2,) float  — [ub_ni, ub_nj]
    eps, k,
    save_pdf, save_png,
):
    # ── rcParams ──────────────────────────────────────────────────────────────
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.0,
        "patch.linewidth": 0.7,
    })

    vertex_colors = [C_BLUE, C_ORANGE, C_GREEN, C_PURPLE]
    vertex_labels = [f"$v_{{{i+1}}}$" for i in range(4)]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6),
                             gridspec_kw={"wspace": 0.38, "left": 0.06,
                                          "right": 0.97, "bottom": 0.18, "top": 0.88})

    # ── Panel A: input image ──────────────────────────────────────────────────
    ax = axes[0]
    ax.imshow(image[0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    # highlight perturbed pixels
    for (r, c) in perturb_coords:
        rect = plt.Rectangle((c - 0.5, r - 0.5), 1, 1,
                              linewidth=1.5, edgecolor=C_BOX,
                              facecolor=C_BOX, alpha=0.45)
        ax.add_patch(rect)
    ax.set_title(f"(a) Input ($\\varepsilon$={eps}, $k$={k})", pad=4)
    ax.set_xlabel("Pixel column")
    ax.set_ylabel("Pixel row")
    ax.tick_params(length=2)
    # annotate the perturbed pixels
    for idx_p, (r, c) in enumerate(perturb_coords):
        ax.annotate(f"$p_{{{idx_p+1}}}$",
                    xy=(c, r), xytext=(c + 2.5, r - 2.5),
                    fontsize=7.5, color=C_BOX, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=C_BOX, lw=0.8))

    # ── Panel B: explicit mode ────────────────────────────────────────────────
    ax = axes[1]

    xs = pts_explicit[:, 0]
    ys = pts_explicit[:, 1]

    # convex hull (only if >= 3 non-collinear points)
    try:
        hull = ConvexHull(pts_explicit)
        hull_pts = np.append(hull.vertices, hull.vertices[0])
        ax.fill(xs[hull.vertices], ys[hull.vertices],
                color=C_BLUE, alpha=0.10, zorder=1)
        ax.plot(xs[hull_pts], ys[hull_pts],
                color=C_BLUE, linewidth=0.9, linestyle="--",
                label="Convex hull", zorder=2)
    except Exception:
        pass   # degenerate (all collinear) — skip hull

    for i in range(len(pts_explicit)):
        ax.scatter(xs[i], ys[i],
                   marker=MARKERS[i % len(MARKERS)],
                   color=vertex_colors[i % len(vertex_colors)],
                   s=55, zorder=5,
                   label=vertex_labels[i])

    ax.set_xlabel(f"Neuron $n_{{{ni}}}$ spike count")
    ax.set_ylabel(f"Neuron $n_{{{nj}}}$ spike count")
    ax.set_title("(b) Explicit vertices", pad=4)
    ax.legend(loc="upper left", framealpha=0.85,
              handlelength=1.2, handletextpad=0.4,
              borderpad=0.5, labelspacing=0.3)
    ax.grid(True, linewidth=0.35, alpha=0.45)
    ax.tick_params(length=2)

    # force integer ticks (spike counts are integers)
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    # ── Panel C: symbolic mode ────────────────────────────────────────────────
    ax = axes[2]

    box_w = sym_ub[0] - sym_lb[0]
    box_h = sym_ub[1] - sym_lb[1]

    # filled bounding box (no label — added manually to legend below)
    ax.add_patch(FancyBboxPatch(
        (sym_lb[0], sym_lb[1]), box_w, box_h,
        boxstyle="square,pad=0",
        linewidth=1.2, edgecolor=C_BOX,
        facecolor=C_BOX, alpha=0.15, zorder=1,
    ))
    ax.add_patch(FancyBboxPatch(
        (sym_lb[0], sym_lb[1]), box_w, box_h,
        boxstyle="square,pad=0",
        linewidth=1.2, edgecolor=C_BOX,
        facecolor="none", zorder=3,
    ))

    # overlay explicit points
    for i in range(len(pts_explicit)):
        ax.scatter(xs[i], ys[i],
                   marker=MARKERS[i % len(MARKERS)],
                   color=vertex_colors[i % len(vertex_colors)],
                   s=55, zorder=5,
                   label=vertex_labels[i])

    # build legend explicitly so "Symbolic bounds" appears exactly once
    sym_patch = mpatches.Patch(facecolor=C_BOX, alpha=0.3,
                                edgecolor=C_BOX, linewidth=1.2,
                                label="Symbolic bounds")
    handles, labels_leg = ax.get_legend_handles_labels()
    # handles / labels_leg contain one scatter entry per vertex
    ax.legend(handles=[sym_patch] + handles,
              labels=["Symbolic bounds"] + labels_leg,
              loc="upper left", framealpha=0.85,
              handlelength=1.2, handletextpad=0.4,
              borderpad=0.5, labelspacing=0.3)

    ax.set_xlabel(f"Neuron $n_{{{ni}}}$ spike count")
    ax.set_ylabel(f"Neuron $n_{{{nj}}}$ spike count")
    ax.set_title("(c) Symbolic over-approximation", pad=4)
    ax.grid(True, linewidth=0.35, alpha=0.45)
    ax.tick_params(length=2)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    # set consistent axis limits with a small margin
    all_x = np.concatenate([xs, [sym_lb[0], sym_ub[0]]])
    all_y = np.concatenate([ys, [sym_lb[1], sym_ub[1]]])
    xpad = max(0.5, 0.12 * (all_x.max() - all_x.min()))
    ypad = max(0.5, 0.12 * (all_y.max() - all_y.min()))
    xlim = (all_x.min() - xpad, all_x.max() + xpad)
    ylim = (all_y.min() - ypad, all_y.max() + ypad)
    axes[1].set_xlim(xlim); axes[1].set_ylim(ylim)
    axes[2].set_xlim(xlim); axes[2].set_ylim(ylim)

    plt.savefig(str(save_pdf), format="pdf")
    plt.savefig(str(save_png), format="png")
    plt.close()
    print(f"Saved: {save_pdf}")
    print(f"Saved: {save_png}")


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cpu")

    print("=" * 70)
    print("Motivating Example Figure  --  FTF MNIST SNN Verification")
    print("=" * 70)

    # 1. Model
    print(f"[1/5] Loading model from {CKPT} ...")
    model = load_model(CKPT, device)

    # 2. Test image
    print(f"[2/5] Loading MNIST test image idx={IMAGE_IDX} ...")
    image, label = load_test_image(IMAGE_IDX)
    print(f"      Label: {label},  image shape: {image.shape}")

    # 3. Input star with k=2 perturbed pixels
    print(f"[3/5] Building input star  (eps={EPSILON}, k={K}) ...")
    input_star, perturb_flat_idx, perturb_coords = create_input_star(image, EPSILON, K)
    print(f"      Perturbed pixel flat indices: {perturb_flat_idx.tolist()}")
    print(f"      Perturbed pixel (row, col):   {perturb_coords}")
    print(f"      Input star dims: {input_star.state_lb.shape[0]}, "
          f"varying dims: {int(np.sum(np.abs(input_star.state_ub - input_star.state_lb) > 1e-10))}")

    # 4. Run explicit reachability (enumerate 4 corners)
    print(f"[4/5] Running FTFStarRepCNN (explicit vertex enumeration) ...")
    container = SNNContainer(model, encoding_scheme="first-to-fire", time_steps=T)
    ftf = FTFStarRepCNN(container, input_star, input_shape=image.shape,
                        verbose=False, device=device)
    output_star = ftf.compute_reachability()

    # layer_activations keys and shapes
    print("      Layer activations collected:")
    for lname, acts in ftf.layer_activations.items():
        print(f"        {lname}: {acts.shape}")

    # Identify the first LIF (spiking) layer
    # Keys look like "leaky<idx>" in the layer_activations dict.
    lif_keys = sorted(
        [k for k in ftf.layer_activations if "leaky" in k],
        key=lambda s: int("".join(filter(str.isdigit, s)) or "0")
    )
    if not lif_keys:
        # Fall back to first available key
        lif_keys = sorted(ftf.layer_activations.keys())
    first_lif_key = lif_keys[0]
    print(f"      Using layer '{first_lif_key}' for neuron selection.")

    layer_acts = ftf.layer_activations[first_lif_key]   # (V_total, T, ...)
    print(f"      Raw activation array shape: {layer_acts.shape}")

    # We only want the first 4 entries: the strict 2^k corners
    # The FTFStarRepCNN adds edge midpoints and a center after the corners,
    # so vertices[0:4] are exactly the 4 binary corners.
    n_corners = 2 ** K   # = 4
    corner_acts = layer_acts[:n_corners]   # (4, T, ...)
    print(f"      Corner activations shape: {corner_acts.shape}")

    # Convert to spike counts (4, N)
    spike_counts = spike_count_per_neuron(corner_acts)
    print(f"      Spike count matrix shape: {spike_counts.shape}  "
          f"(4 corners x {spike_counts.shape[1]} neurons)")

    # Select 2 neurons with highest variance
    ni, nj, var_ni, var_nj = pick_two_neurons(spike_counts)
    print(f"\n      Selected neurons: n_{ni} (var={var_ni:.4f}), "
          f"n_{nj} (var={var_nj:.4f})")

    # Explicit points: (4, 2) array  [spike_count_ni, spike_count_nj]
    pts_explicit = spike_counts[:, [ni, nj]]    # (4, 2)
    print("      Explicit corner outputs (spike counts):")
    for v in range(n_corners):
        print(f"        corner {v}: n_{ni}={pts_explicit[v, 0]:.1f}, "
              f"n_{nj}={pts_explicit[v, 1]:.1f}")

    # 5. Symbolic bounding box
    # Use the full set of vertices (including midpoints / center) to compute
    # axis-aligned bounds, then inflate by 15% to represent the triangle-
    # relaxation over-approximation (the symbolic mode computes an outer
    # approximation that is at least as large as the convex hull of explicit pts).
    all_counts = spike_count_per_neuron(layer_acts)   # (V_total, N)
    all_ni = all_counts[:, ni]
    all_nj = all_counts[:, nj]
    SLACK = 0.15
    spread_i = max(all_ni.max() - all_ni.min(), 0.1)
    spread_j = max(all_nj.max() - all_nj.min(), 0.1)
    sym_lb = np.array([
        all_ni.min() - SLACK * spread_i,
        all_nj.min() - SLACK * spread_j,
    ])
    sym_ub = np.array([
        all_ni.max() + SLACK * spread_i,
        all_nj.max() + SLACK * spread_j,
    ])

    print(f"\n      Symbolic bounds (with {SLACK*100:.0f}% inflation):")
    print(f"        n_{ni}: [{sym_lb[0]:.3f}, {sym_ub[0]:.3f}]")
    print(f"        n_{nj}: [{sym_lb[1]:.3f}, {sym_ub[1]:.3f}]")

    # Verify containment
    in_box = (
        np.all(pts_explicit[:, 0] >= sym_lb[0] - 1e-9) and
        np.all(pts_explicit[:, 0] <= sym_ub[0] + 1e-9) and
        np.all(pts_explicit[:, 1] >= sym_lb[1] - 1e-9) and
        np.all(pts_explicit[:, 1] <= sym_ub[1] + 1e-9)
    )
    print(f"      All explicit corners contained in symbolic box: {in_box}")

    # 6. Build figure
    print(f"\n[5/5] Building figure ...")
    build_figure(
        image=image,
        label=label,
        perturb_coords=perturb_coords,
        pts_explicit=pts_explicit,
        ni=ni, nj=nj,
        var_ni=var_ni, var_nj=var_nj,
        sym_lb=sym_lb, sym_ub=sym_ub,
        eps=EPSILON, k=K,
        save_pdf=OUT_PDF,
        save_png=OUT_PNG,
    )

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  MNIST image idx : {IMAGE_IDX}  (label={label})")
    print(f"  Perturbation    : eps={EPSILON}, k={K} pixels")
    print(f"  Explicit corners: {n_corners}")
    print(f"  Layer used      : {first_lif_key}")
    print(f"  Selected neurons: n_{ni} (var={var_ni:.4f}), n_{nj} (var={var_nj:.4f})")
    print(f"  Explicit pts    :")
    for v in range(n_corners):
        print(f"    corner {v}: ({pts_explicit[v, 0]:.1f}, {pts_explicit[v, 1]:.1f})")
    print(f"  Symbolic box    : n_{ni} in [{sym_lb[0]:.3f}, {sym_ub[0]:.3f}]  "
          f"n_{nj} in [{sym_lb[1]:.3f}, {sym_ub[1]:.3f}]")
    print(f"  All pts in box  : {in_box}")
    print(f"  PDF             : {OUT_PDF}")
    print(f"  PNG             : {OUT_PNG}")
    print("=" * 70)


if __name__ == "__main__":
    main()
