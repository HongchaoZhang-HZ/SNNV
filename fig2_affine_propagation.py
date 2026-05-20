"""
Figure 2: affine_propagation
Pure matplotlib. 2-panel: hexagonal star set before and after W·x + b.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
from matplotlib.patheffects import withStroke

FIGS_DIR = "/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SAIV-SNN-draft/figs"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.linewidth": 0.8,
})

# ── geometry ──────────────────────────────────────────────────────────────────
# Hexagonal irregular polygon: 6 vertices
verts_in = np.array([
    [ 1.5,  0.0],
    [ 0.8,  1.2],
    [-0.8,  1.2],
    [-1.5,  0.0],
    [-0.8, -1.2],
    [ 0.8, -1.2],
])

W = np.array([[1.5, 0.5],
              [-0.3, 1.2]])
b = np.array([0.2, -0.1])
center_in = np.array([0.0, 0.0])

verts_out = (W @ verts_in.T).T + b
center_out = W @ center_in + b

# ── shared axis limits ────────────────────────────────────────────────────────
all_pts = np.vstack([verts_in, verts_out])
pad = 0.6
xlim = (all_pts[:, 0].min() - pad, all_pts[:, 0].max() + pad)
ylim = (all_pts[:, 1].min() - pad, all_pts[:, 1].max() + pad)

# ── figure layout ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(8.0, 3.8))
# 3 columns: left panel, arrow space, right panel
gs = fig.add_gridspec(1, 3, width_ratios=[1, 0.22, 1], wspace=0.05)
ax_L = fig.add_subplot(gs[0])
ax_M = fig.add_subplot(gs[1])  # arrow
ax_R = fig.add_subplot(gs[2])

BLUE_FILL = "#AEC6E8"
BLUE_EDGE = "#1F6BB0"
ORG_FILL  = "#FAD29C"
ORG_EDGE  = "#C8620A"

def draw_polygon(ax, verts, facecolor, edgecolor, label_text,
                 center, annotation_text, predicate_xy, predicate_arrow_xy):
    from matplotlib.patches import Polygon as MplPolygon
    poly = MplPolygon(verts, closed=True, facecolor=facecolor,
                      edgecolor=edgecolor, linewidth=1.6, alpha=0.80, zorder=2)
    ax.add_patch(poly)
    ax.plot(*center, "o", color=edgecolor, markersize=5, zorder=4)

    # Set label at centroid + slight offset
    cx, cy = verts.mean(axis=0)
    ax.text(cx, cy + 0.05, label_text, ha="center", va="center",
            fontsize=12, fontweight="bold", color=edgecolor, zorder=5,
            style="italic",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                      edgecolor="none", alpha=0.7))

    # Predicate annotation box + arrow
    px, py = predicate_xy
    pax, pay = predicate_arrow_xy
    ax.annotate(
        "Predicate $P$\nunchanged",
        xy=(pax, pay), xytext=(px, py),
        fontsize=8.5,
        arrowprops=dict(arrowstyle="->", color="gray", lw=1.0,
                        connectionstyle="arc3,rad=0.2"),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                  edgecolor="gray", alpha=0.88, linewidth=0.7),
        ha="center", va="center", zorder=6,
    )


# ── Left panel ────────────────────────────────────────────────────────────────
draw_polygon(
    ax_L, verts_in,
    facecolor=BLUE_FILL, edgecolor=BLUE_EDGE,
    label_text=r"$[\![\Theta_{\mathrm{in}}]\!]$",
    center=center_in,
    annotation_text="",
    predicate_xy=(-0.1, -1.65),
    predicate_arrow_xy=(verts_in[4, 0] * 0.7, verts_in[4, 1] * 0.8),
)
ax_L.set_xlim(*xlim); ax_L.set_ylim(*ylim)
ax_L.set_xlabel("Neuron $j$"); ax_L.set_ylabel("Neuron $k$")
ax_L.set_title("Before", pad=5)
ax_L.set_aspect("equal")
ax_L.tick_params(direction="in", top=True, right=True)

# ── Middle arrow panel ─────────────────────────────────────────────────────────
ax_M.axis("off")
ax_M.set_xlim(0, 1); ax_M.set_ylim(0, 1)
ax_M.annotate(
    "", xy=(0.92, 0.5), xytext=(0.08, 0.5),
    xycoords="axes fraction", textcoords="axes fraction",
    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.8,
                    mutation_scale=16),
)
ax_M.text(0.5, 0.62, r"$W \cdot x + b$",
          transform=ax_M.transAxes, ha="center", va="bottom", fontsize=10.5,
          fontstyle="italic")

# ── Right panel ───────────────────────────────────────────────────────────────
draw_polygon(
    ax_R, verts_out,
    facecolor=ORG_FILL, edgecolor=ORG_EDGE,
    label_text=r"$[\![W\!\cdot\!\Theta_{\mathrm{in}} + b]\!]$",
    center=center_out,
    annotation_text="",
    predicate_xy=(verts_out[:, 0].max() - 0.3, verts_out[:, 1].min() - 0.5),
    predicate_arrow_xy=(verts_out[4, 0] * 0.85 + b[0] * 0.15,
                        verts_out[4, 1] * 0.85 + b[1] * 0.15),
)
ax_R.set_xlim(*xlim); ax_R.set_ylim(*ylim)
ax_R.set_xlabel("Neuron $j$"); ax_R.set_ylabel("Neuron $k$")
ax_R.set_title("After", pad=5)
ax_R.set_aspect("equal")
ax_R.tick_params(direction="in", top=True, right=True)

plt.tight_layout(pad=0.5)

import os
for ext in ["pdf", "png"]:
    out = os.path.join(FIGS_DIR, f"affine_propagation.{ext}")
    plt.savefig(out, dpi=300 if ext == "png" else None)
    print(f"Saved {out}")
plt.close()
