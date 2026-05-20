"""
Figure 3: lif_comparison
2x2 grid: case-split vs symbolic, before and after LIF.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon as MplPolygon, FancyArrowPatch
from matplotlib.patches import Rectangle

FIGS_DIR = "/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SAIV-SNN-draft/figs"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.linewidth": 0.8,
})

# ── parameters ────────────────────────────────────────────────────────────────
LB, UB, THETA = 0.0, 1.0, 0.5

# Color conventions: blues for case-split, oranges for symbolic
BLUE_FILL  = "#AEC6E8"
BLUE_EDGE  = "#1F6BB0"
ORG_FILL   = "#FAD29C"
ORG_EDGE   = "#C8620A"
GRAY_LIGHT = "#DDDDDD"
GRAY_EDGE  = "#888888"

# 4 quadrant colors (blues family)
Q_COLORS = ["#6BAED6", "#2171B5", "#084594", "#9ECAE1"]  # (0,0),(0,1),(1,0),(1,1)
Q_LABELS = [r"$\sigma\!=\!(0,0)$", r"$\sigma\!=\!(0,1)$",
            r"$\sigma\!=\!(1,0)$", r"$\sigma\!=\!(1,1)$"]
# quadrant corners in (U_j, U_k) space
Q_CORNERS_U = [(0, 0, 0.5, 0.5), (0, 0.5, 0.5, 1),
               (0.5, 0, 1, 1-1e-9), (0.5, 0.5, 1, 1)]  # xmin,ymin,xmax,ymax

# ── figure layout ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(8.5, 7.0))
# Leave row 0: top, row 1: arrow row, row 2: bottom
# But we fold arrows between row0 and row1 panels
# Simpler: 3 rows (top-panels, arrow-labels, bottom-panels), 2 cols
gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 0.25, 1.0],
                      hspace=0.08, wspace=0.32)

ax_TL = fig.add_subplot(gs[0, 0])  # top-left: before LIF, case-split
ax_TR = fig.add_subplot(gs[0, 1])  # top-right: before LIF, symbolic
ax_BL = fig.add_subplot(gs[2, 0])  # bottom-left: after LIF, case-split
ax_BR = fig.add_subplot(gs[2, 1])  # bottom-right: after LIF, symbolic
ax_AL = fig.add_subplot(gs[1, 0])  # arrow left
ax_AR = fig.add_subplot(gs[1, 1])  # arrow right

# ── column headers ────────────────────────────────────────────────────────────
fig.text(0.275, 0.975, "Case-split (Explicit)",
         ha="center", va="top", fontsize=11, fontweight="bold", color=BLUE_EDGE)
fig.text(0.725, 0.975, "Triangle Relaxation (Symbolic)",
         ha="center", va="top", fontsize=11, fontweight="bold", color=ORG_EDGE)

# ═════════════════════════════════════════════════════════════════════════════
# TOP-LEFT: Before LIF — case-split (input rectangle + 4 quadrant labels)
# ═════════════════════════════════════════════════════════════════════════════
ax = ax_TL
rect = Rectangle((LB, LB), UB - LB, UB - LB,
                 facecolor=GRAY_LIGHT, edgecolor=GRAY_EDGE, linewidth=1.2)
ax.add_patch(rect)

# Dashed threshold lines
ax.axvline(THETA, color="silver", lw=1.0, ls="--", zorder=2)
ax.axhline(THETA, color="silver", lw=1.0, ls="--", zorder=2)

# 4 quadrant labels
offsets_x = [0.18, 0.18, 0.72, 0.72]
offsets_y = [0.18, 0.72, 0.18, 0.72]
for lbl, ox, oy, col in zip(Q_LABELS, offsets_x, offsets_y, Q_COLORS):
    ax.text(ox, oy, lbl, ha="center", va="center", fontsize=8.0,
            color="white", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor=col,
                      edgecolor="none", alpha=0.88))

ax.text(0.50, 1.09, r"Input star $[\![\Theta]\!]$",
        ha="center", va="bottom", transform=ax.transAxes, fontsize=9.0)

ax.set_xlim(-0.12, 1.12); ax.set_ylim(-0.12, 1.12)
ax.set_xlabel(r"Membrane $U_j$")
ax.set_ylabel(r"Membrane $U_k$")
ax.tick_params(direction="in", top=True, right=True)
ax.set_aspect("equal")

# ═════════════════════════════════════════════════════════════════════════════
# TOP-RIGHT: Before LIF — symbolic (same rectangle + triangle boundaries)
# ═════════════════════════════════════════════════════════════════════════════
ax = ax_TR
rect2 = Rectangle((LB, LB), UB - LB, UB - LB,
                  facecolor=ORG_FILL, edgecolor=ORG_EDGE, linewidth=1.2, alpha=0.7)
ax.add_patch(rect2)

# Threshold dashed lines
ax.axvline(THETA, color="silver", lw=1.0, ls="--", zorder=2)
ax.axhline(THETA, color="silver", lw=1.0, ls="--", zorder=2)

# Triangle relaxation boundary lines for neuron j (vertical direction):
# Upper facet of triangle: sigma_j = U_j / theta  => U_j = sigma_j * theta
# But in U-space (x-axis): the "upper" constraint is drawn as a line.
# The triangle in (U, sigma) space has corners (lb,0), (theta,1), (ub,1-clip).
# In U-space (here just the membrane space), the relevant boundaries are:
# left facet:  lower constraint sigma >= (U - theta)/(ub - theta) [for U in (theta, ub)]
# right facet: upper constraint sigma <= U/theta  [for U in (0, theta)]
# Here we visualize the triangle edges projected onto the (U_j, U_k) axes:
# For j-axis: two slanted lines at U_j = 0 (lower-left) and U_j = theta (right)
#  line 1: from (0,0) to (theta, theta) in (U_j, U_k) space — shared lower bound
#  line 2: from (theta, theta) to (ub, ub) — shared upper bound

# Visualize for both neurons: draw triangle boundary lines for each axis
# For j: boundaries are at fixed U_k values → draw as horizontal spans
# For k: boundaries at fixed U_j values → draw as vertical spans
# Triangle: for a neuron with lb=0, ub=1, theta=0.5:
#   upper constraint: sigma <= U/theta  (when U in [0, theta]: sigma in [0,1])
#   lower constraint: sigma >= (U - theta)/(ub - theta) = (U - 0.5)/0.5 = 2U-1 (when U in [0.5,1])
# Draw these as lines across the full membrane square:

# Upper triangle boundary for U_j (vertical dashed colored line at the "slope"):
# Equivalently, the triangle boundary in 1D: two line segments:
#   (0,0) to (0.5, 1) — upper slope
#   (0.5, 0) to (1, 1) — lower slope  [sigma_lb = 2U-1]
# We project these onto U-space: draw as slanted colored dashed lines

# For j-axis: boundary lines appear as vertical bands
# Cleaner: draw two slanted dashed lines for EACH neuron axis

# Neuron j boundaries (horizontal lines in the 2D U-space at the triangle edges):
u_vals = np.array([0.0, 0.5, 1.0])
for col, ls, lbl in [("#1F6BB0", (0,(5,3)), r"$\sigma_j \leq U_j/\theta$"),
                     ("#CC3300", (0,(3,3)), r"$\sigma_j \geq (U_j-\theta)/(u_j-\theta)$")]:
    if ls == (0,(5,3)):
        # upper bound: at U_j=0, sigma_j=0; at U_j=0.5, sigma_j=1 → draw a vertical line at U_j in 0..0.5
        # In 2D U-space, this is a vertical line at the boundary of the "upper triangle" —
        # visually: a line from (0, 0) to (0.5, 0) and (0.5, 0) to (0.5, 1) doesn't make sense in 2D.
        # Instead, just overlay them as a dashed reference at the threshold
        ax.plot([THETA, THETA], [-0.12, 1.12], color=col, lw=1.2,
                linestyle=(0, (5, 3)), zorder=3, label=lbl, alpha=0.85)
    else:
        ax.plot([-0.12, 1.12], [THETA, THETA], color=col, lw=1.2,
                linestyle=(0, (3, 3)), zorder=3, label=lbl, alpha=0.85)

# Draw diagonal "slope" lines representing the triangle constraints
# Upper slope for j: sigma_j = U_j/0.5 → as U_j goes 0 to 0.5, slope=2
#   draw as a line from (0,0) to (0.5,1) but in U_j direction across U_k range
#   represent by a line segment at U_j in [0, 0.5]: from (0, 0) to (0.5, 1)? No, it's 1D.
# Let's just draw these as diagonal annotations in the membrane space:
# For j: draw a slanted arrow from (0, 0.8) to (0.5, 0.8) labeled "upper"
# Actually, the cleanest way: draw two colored dashed diagonal lines showing the triangle slopes
# "projected" onto the membrane square. The triangle in 1D for j has slopes that map
# to a region; indicate this with two lines colored differently for j and k.

# j-neuron triangle boundary as diagonal lines across the square
u_plot = np.array([0.0, 0.5])
sigma_upper = u_plot / THETA  # = 2*u: at u=0 -> 0, at u=0.5 -> 1
# Plot as a strip: bottom of square at the upper triangle slope for j
ax.plot(u_plot, [0.0, 1.0], color="#1F6BB0", lw=1.5, ls=(0, (4, 2)),
        zorder=4, label=r"j: $\sigma = U_j/\theta$ (upper)")
u_plot2 = np.array([0.5, 1.0])
sigma_lower = (u_plot2 - THETA) / (UB - THETA)
ax.plot(u_plot2, [0.0, 1.0], color="#FF8C00", lw=1.5, ls=(0, (2, 2)),
        zorder=4, label=r"j: $\sigma = (U_j{-}\theta)/(u{-}\theta)$ (lower)")

# k-neuron triangle boundaries (horizontal analog)
ax.plot([0.0, 1.0], u_plot, color="#1F6BB0", lw=1.5, ls=(0, (4, 2)), zorder=4)
ax.plot([0.0, 1.0], u_plot2, color="#FF8C00", lw=1.5, ls=(0, (2, 2)), zorder=4)

ax.text(0.50, 1.09, r"Input star $[\![\Theta]\!]$",
        ha="center", va="bottom", transform=ax.transAxes, fontsize=9.0)

# Small legend for the boundary lines
leg_handles = [
    mpatches.Patch(facecolor="#1F6BB0", edgecolor="none",
                   label=r"Upper: $\sigma = U/\theta$"),
    mpatches.Patch(facecolor="#FF8C00", edgecolor="none",
                   label=r"Lower: $\sigma = (U{-}\theta)/(u{-}\theta)$"),
]
ax.legend(handles=leg_handles, loc="lower right", fontsize=7.5,
          framealpha=0.88, edgecolor="gray", handlelength=1.2)

ax.set_xlim(-0.12, 1.12); ax.set_ylim(-0.12, 1.12)
ax.set_xlabel(r"Membrane $U_j$")
ax.set_ylabel(r"Membrane $U_k$")
ax.tick_params(direction="in", top=True, right=True)
ax.set_aspect("equal")

# ═════════════════════════════════════════════════════════════════════════════
# ARROW rows
# ═════════════════════════════════════════════════════════════════════════════
for ax_a, lbl in [(ax_AL, r"LIF: $s = \mathbf{1}\{U \geq \theta\}$"),
                  (ax_AR, r"LIF: $s \in [0,1]$, triangle")]:
    ax_a.axis("off")
    ax_a.set_xlim(0, 1); ax_a.set_ylim(0, 1)
    ax_a.annotate("", xy=(0.5, 0.05), xytext=(0.5, 0.95),
                  xycoords="axes fraction", textcoords="axes fraction",
                  arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5,
                                  mutation_scale=14))
    ax_a.text(0.5, 0.50, lbl, ha="center", va="center",
              transform=ax_a.transAxes, fontsize=9.5, fontstyle="italic",
              bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                        edgecolor="none", alpha=0.85))

# ═════════════════════════════════════════════════════════════════════════════
# BOTTOM-LEFT: After LIF — case-split (4 isolated points)
# ═════════════════════════════════════════════════════════════════════════════
ax = ax_BL
ax.set_facecolor("white")

# dashed bounding box indicating discrete nature
bbox_rect = Rectangle((-0.15, -0.15), 1.30, 1.30,
                       facecolor="none", edgecolor="gray",
                       linewidth=1.0, linestyle="--", zorder=1)
ax.add_patch(bbox_rect)

# 4 isolated points at corners of sigma space
corner_sigma = [(0, 0), (0, 1), (1, 0), (1, 1)]
for (sj, sk), col, lbl in zip(corner_sigma, Q_COLORS, Q_LABELS):
    ax.plot(sj, sk, "o", color=col, markersize=12, zorder=4,
            markeredgecolor="white", markeredgewidth=0.7)
    offset_x = 0.12 if sj < 0.5 else -0.12
    offset_y = 0.12 if sk < 0.5 else -0.12
    ha = "left" if sj < 0.5 else "right"
    va = "bottom" if sk < 0.5 else "top"
    ax.text(sj + offset_x, sk + offset_y, lbl,
            ha=ha, va=va, fontsize=8.0, color=col, fontweight="bold")

ax.set_title("4 sub-stars ($K=4$ patterns)", pad=4)
ax.set_xlim(-0.4, 1.4); ax.set_ylim(-0.4, 1.4)
ax.set_xlabel(r"Activation $\sigma_j$")
ax.set_ylabel(r"Activation $\sigma_k$")
ax.tick_params(direction="in", top=True, right=True)
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_aspect("equal")
# No grid lines per spec

# ═════════════════════════════════════════════════════════════════════════════
# BOTTOM-RIGHT: After LIF — symbolic (continuous region ~ [0,1]^2 with cut corners)
# ═════════════════════════════════════════════════════════════════════════════
ax = ax_BR

# The triangle relaxation for one neuron (lb=0, ub=1, theta=0.5) produces:
#   sigma in [0, 1] with the triangle:
#     sigma <= U/theta  (for U in [0, theta])
#     sigma >= (U - theta)/(ub - theta) (for U in [theta, ub])
# The feasible (sigma_j, sigma_k) region after projection is roughly [0,1]^2
# but the two constraints couple sigma to U.
# For the figure: show [0,1]^2 with very slight corner trimming
# (pure symbolic outer approximation is exactly [0,1]^2 for product triangle;
#  show it as filled square with dot-marked corners)

# Full [0,1]^2 orange region
rect_sym = Rectangle((0, 0), 1.0, 1.0,
                      facecolor=ORG_FILL, edgecolor=ORG_EDGE,
                      linewidth=1.5, alpha=0.82, zorder=2)
ax.add_patch(rect_sym)

# Mark corners as contained
for sj, sk in [(0, 0), (0, 1), (1, 0), (1, 1)]:
    ax.plot(sj, sk, "o", color=ORG_EDGE, markersize=7, zorder=4,
            markeredgecolor="white", markeredgewidth=0.7)

ax.text(0.50, 0.50, r"Single augmented star" + "\n" + r"$[\![\Theta_{\mathrm{rel}}]\!]$",
        ha="center", va="center", fontsize=9.5, color=ORG_EDGE, fontweight="bold",
        zorder=5)

ax.set_title(r"1 augmented star (triangle relax.)", pad=4)
ax.set_xlim(-0.18, 1.18); ax.set_ylim(-0.18, 1.18)
ax.set_xlabel(r"Activation $\sigma_j$")
ax.set_ylabel(r"Activation $\sigma_k$")
ax.tick_params(direction="in", top=True, right=True)
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_aspect("equal")
# No grid lines per spec

# ── final spacing ─────────────────────────────────────────────────────────────
plt.tight_layout(pad=0.5, rect=[0, 0, 1, 0.97])

import os
for ext in ["pdf", "png"]:
    out = os.path.join(FIGS_DIR, f"lif_comparison.{ext}")
    plt.savefig(out, dpi=300 if ext == "png" else None)
    print(f"Saved {out}")
plt.close()
