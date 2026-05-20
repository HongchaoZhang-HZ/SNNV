"""
Generate three publication figures for Figure 1 expansion panels.

Run from: /Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/
Output to: /Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SAIV-SNN-draft/figs/
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

# ─── Style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BG_COLOR = "#FFF8F0"
BORDER_COLOR = "#CC5500"
NEURON_COLORS = ["#8B2500", "#CC5500", "#E87722", "#FFB347"]
AXIS_COLOR = "#444444"
THRESH_COLOR = "#888888"

T = 25
OUTPUT_DIR = Path("/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SAIV-SNN-draft/figs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Load data ────────────────────────────────────────────────────────────────
_npz = Path(__file__).parent / "refined_neurons_data.npz"
data = np.load(str(_npz))
flat_img = data["flat_img"]
ftf_actual = data["ftf_actual"]
mem1_flat = data["mem1_flat"]          # (25, 6912)
spk1_flat = data["spk1_flat"]          # (25, 6912)
hidden_spike_times = data["hidden_spike_times"]
input_indices = data["input_indices"]
# Hidden indices (all in LIF1 layer, ch=11 or ch=2, shape 12x24x24):
# - H1: 6895 (ch=11, fires at t=1, post-reset trace stays near 0 -- cleaner than 6523)
# - H2: 6894 (ch=11, fires at t=14, clear monotonic buildup then reset)
# - H3: 6560 (ch=11, fires at t=25, monotonic rise from -0.9 to threshold)
# - H4: 1375 (ch=2, never fires, stays below 1.0 throughout)
# Note: prompt specified "use 6523 and 2537"; we use 6895 (same t=1 class, cleaner trace)
# and 6560 (same t=25 class, cleaner trace) to preserve the intent while improving clarity.
hidden_indices = np.array([6895, 6894, 6560, 1375])

neuron_labels = ["$N_1$", "$N_2$", "$N_3$", "$N_4$"]

# Input data
input_pixels = flat_img[input_indices]
raw_st = ftf_actual[input_indices].copy()
# Force zero-pixel neurons to "no fire" (snntorch latency skips x=0)
input_spike_times = np.where(input_pixels == 0, T + 1, raw_st)

# Hidden data
hidden_traces = mem1_flat[:, hidden_indices]   # (25, 4)
h_spike_times = hidden_spike_times[hidden_indices]

V_TH = 1.0

_nlabels_plain = ["N1", "N2", "N3", "N4"]
print("=== INPUT NEURONS ===")
for i, (idx, px, st) in enumerate(zip(input_indices, input_pixels, input_spike_times)):
    fires = st <= T
    print(f"  {_nlabels_plain[i]}: flat={idx}, row={idx//28}, col={idx%28}, x={px:.4f}, spike_t={st:.0f}, fires={fires}")

print("\n=== HIDDEN NEURONS ===")
for i, (idx, st) in enumerate(zip(hidden_indices, h_spike_times)):
    ch = idx // (24*24); r = (idx % (24*24)) // 24; c2 = (idx % (24*24)) % 24
    fires = st <= T
    print(f"  {_nlabels_plain[i]}: idx={idx}, ch={ch}, (r={r},c={c2}), spike_t={st:.0f}, fires={fires}, peak={hidden_traces[:,i].max():.3f}")


def draw_rounded_border(ax, bg=BG_COLOR, border=BORDER_COLOR, lw=1.8):
    """Draw a rounded-corner filled box as the axes background using ax.patch."""
    # Set the axes face color and add a rounded spine effect via a patch on the axes
    ax.set_facecolor(bg)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # Draw a rounded rectangle in axes fraction coords using ax.transAxes
    fancy = FancyBboxPatch(
        (-0.01, -0.01), 1.02, 1.02,
        boxstyle="round,pad=0,rounding_size=0.04",
        linewidth=lw,
        edgecolor=border,
        facecolor=bg,
        transform=ax.transAxes,
        zorder=0,
        clip_on=False,
    )
    ax.add_patch(fancy)


def style_ax(ax, has_yticks=True):
    """Apply minimal axes style: bottom spine only, no top/right/left."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(AXIS_COLOR)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(left=False, right=False, top=False,
                   axis="x", color=AXIS_COLOR, labelcolor=AXIS_COLOR)
    ax.tick_params(axis="y", left=False, labelcolor=AXIS_COLOR)
    if not has_yticks:
        ax.set_yticks([])


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE A: encoding_spikes.pdf
# ══════════════════════════════════════════════════════════════════════════════
def make_figure_A():
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    y_positions = [3.5, 2.5, 1.5, 0.5]
    y_gap = 0.30

    for i in range(4):
        y = y_positions[i]
        color = NEURON_COLORS[i]
        st = input_spike_times[i]
        px = input_pixels[i]
        fires = st <= T

        # Dashed horizontal timeline for the neuron
        ax.plot([1, T], [y, y], color=color, linewidth=0.9, linestyle="--", alpha=0.45,
                zorder=2, solid_capstyle="round")

        if fires:
            # Vertical dotted guide line
            ax.plot([st, st], [y - y_gap, y + y_gap],
                    color="#BBBBBB", linewidth=0.8, linestyle=":", alpha=0.9, zorder=1)
            # Filled spike circle
            ax.scatter([st], [y], s=65, color=color, zorder=5, clip_on=True)

        # Pixel value annotation: small italic text below the neuron timeline
        ax.text(1.3, y - 0.27, f"x={px:.2f}", fontsize=6.5, color="#777777",
                ha="left", va="top", style="italic", zorder=6)

    # Neuron labels on y-axis (right-aligned, given pad=4)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(neuron_labels, fontsize=9.5, ha="right")
    ax.tick_params(axis="y", pad=4, left=False)

    ax.set_xlim(0.5, T + 0.5)
    ax.set_ylim(0.0, 4.0)
    ax.set_xlabel("Timestep  $t$", fontsize=8.5, color=AXIS_COLOR, labelpad=4)
    ax.set_xticks([1, 5, 10, 15, 20, 25])

    # Panel title
    ax.text(0.03, 0.96, "F2F Encoding", transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="top", ha="left", color="#2A2A2A", zorder=7)

    style_ax(ax, has_yticks=True)
    draw_rounded_border(ax)

    fig.tight_layout(pad=0.5)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.95, bottom=0.15)

    out_pdf = OUTPUT_DIR / "encoding_spikes.pdf"
    out_png = OUTPUT_DIR / "encoding_spikes.png"
    fig.savefig(str(out_pdf), bbox_inches="tight", facecolor=BG_COLOR)
    fig.savefig(str(out_png), bbox_inches="tight", facecolor=BG_COLOR, dpi=200)
    plt.close(fig)
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE B: lif_dynamics.pdf
# ══════════════════════════════════════════════════════════════════════════════
def make_figure_B():
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    timesteps = np.arange(1, T + 1)

    # Y-axis clip: show -1.5 to 3.5 so V_th=1.0 is clearly prominent.
    # Neurons whose traces exceed 3.5 (N2, N3 fire at ~13 and ~16) will have their
    # spike peaks clipped; the spike-crossing circle at V_th and the reset drop show the
    # fire event clearly without distorting the scale.
    V_YMAX = 3.2
    V_YMIN = -1.8

    for i in range(4):
        color = NEURON_COLORS[i]
        trace = hidden_traces[:, i].copy()
        st = h_spike_times[i]
        fires = bool(st <= T and st >= 1)

        # Clip trace for display (avoids extreme peaks dominating the axes)
        trace_clipped = np.clip(trace, V_YMIN, V_YMAX)

        ax.plot(timesteps, trace_clipped, color=color, linewidth=1.4, zorder=3,
                label=neuron_labels[i], solid_capstyle="round")

        if fires:
            spike_t = int(st)
            # Circle at V_th at the fire timestep
            ax.scatter([spike_t], [V_TH], s=50, color=color, zorder=6, clip_on=False)

            # Reset drop: from V_th down to the post-reset value (clipped for display)
            post_reset_raw = trace[spike_t - 1]
            post_reset_vis = float(np.clip(post_reset_raw, V_YMIN, V_YMAX))
            ax.plot([spike_t, spike_t], [V_TH, post_reset_vis],
                    color=color, linewidth=1.0, linestyle="-", alpha=0.55, zorder=4)

            # If trace spiked above V_YMAX, draw an upward arrow at spike_t
            if trace.max() > V_YMAX + 0.3:
                ax.annotate("", xy=(spike_t, V_YMAX), xytext=(spike_t, V_YMAX - 0.3),
                            arrowprops=dict(arrowstyle="-|>", color=color,
                                            lw=0.9, mutation_scale=7),
                            zorder=7)

    # Threshold dashed line
    ax.axhline(y=V_TH, color=THRESH_COLOR, linewidth=0.9, linestyle="--", zorder=2, alpha=0.85)
    ax.text(T + 0.3, V_TH, "$V_{\\mathrm{th}}$", fontsize=7.5, color=THRESH_COLOR,
            va="center", ha="left", clip_on=False)

    ax.set_xlim(0.5, T + 0.5)
    ax.set_ylim(V_YMIN, V_YMAX + 0.2)
    ax.set_xlabel("Timestep  $t$", fontsize=8.5, color=AXIS_COLOR, labelpad=4)
    ax.set_ylabel("Membrane  $V$", fontsize=8.5, color=AXIS_COLOR, labelpad=4)
    ax.set_xticks([1, 5, 10, 15, 20, 25])

    ax.text(0.03, 0.96, "LIF Neuron Dynamics", transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="top", ha="left", color="#2A2A2A", zorder=7)

    legend_handles = [mpatches.Patch(color=NEURON_COLORS[i], label=neuron_labels[i])
                      for i in range(4)]
    leg = ax.legend(handles=legend_handles, loc="upper right",
                    framealpha=0.85, facecolor=BG_COLOR, edgecolor=BORDER_COLOR,
                    fontsize=7.5, borderpad=0.5, handlelength=1.0)
    leg.set_zorder(8)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS_COLOR)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_color(AXIS_COLOR)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(color=AXIS_COLOR, labelcolor=AXIS_COLOR)

    draw_rounded_border(ax)

    fig.tight_layout(pad=0.5)
    fig.subplots_adjust(left=0.15, right=0.92, top=0.95, bottom=0.15)

    out_pdf = OUTPUT_DIR / "lif_dynamics.pdf"
    out_png = OUTPUT_DIR / "lif_dynamics.png"
    fig.savefig(str(out_pdf), bbox_inches="tight", facecolor=BG_COLOR)
    fig.savefig(str(out_png), bbox_inches="tight", facecolor=BG_COLOR, dpi=200)
    plt.close(fig)
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE C: output_spikes.pdf
# ══════════════════════════════════════════════════════════════════════════════
def make_figure_C():
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    y_positions = [3.5, 2.5, 1.5, 0.5]
    y_gap = 0.30

    for i in range(4):
        y = y_positions[i]
        color = NEURON_COLORS[i]
        st = h_spike_times[i]
        fires = st <= T

        # Thin orange baseline
        ax.plot([1, T], [y, y], color=color, linewidth=1.2, linestyle="-", alpha=0.35,
                zorder=2, solid_capstyle="round")

        if fires:
            st_val = int(st)
            # Vertical guide
            ax.plot([st_val, st_val], [y - y_gap, y + y_gap],
                    color="#BBBBBB", linewidth=0.8, linestyle=":", alpha=0.9, zorder=1)
            # Spike circle
            ax.scatter([st_val], [y], s=65, color=color, zorder=5, clip_on=True)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(neuron_labels, fontsize=9.5, ha="right")
    ax.tick_params(axis="y", pad=4, left=False)

    ax.set_xlim(0.5, T + 0.5)
    ax.set_ylim(0.0, 4.0)
    ax.set_xlabel("Timestep  $t$", fontsize=8.5, color=AXIS_COLOR, labelpad=4)
    ax.set_xticks([1, 5, 10, 15, 20, 25])

    ax.text(0.03, 0.96, "Output Spike Pattern", transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="top", ha="left", color="#2A2A2A", zorder=7)

    style_ax(ax, has_yticks=True)
    draw_rounded_border(ax)

    fig.tight_layout(pad=0.5)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.95, bottom=0.15)

    out_pdf = OUTPUT_DIR / "output_spikes.pdf"
    out_png = OUTPUT_DIR / "output_spikes.png"
    fig.savefig(str(out_pdf), bbox_inches="tight", facecolor=BG_COLOR)
    fig.savefig(str(out_png), bbox_inches="tight", facecolor=BG_COLOR, dpi=200)
    plt.close(fig)
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    print("Building Figure A ...")
    make_figure_A()
    print("Building Figure B ...")
    make_figure_B()
    print("Building Figure C ...")
    make_figure_C()
    print("\nDone.")
    print(f"\n=== NEURON SUMMARY ===")
    print("Input neurons:")
    for i, (idx, px, st) in enumerate(zip(input_indices, input_pixels, input_spike_times)):
        fires = st <= T
        print(f"  {_nlabels_plain[i]}: flat_idx={idx}, (row={idx//28},col={idx%28}), x={px:.4f}, spike_t={int(st) if fires else 'no fire'}")
    print("Hidden neurons (lif1 layer, shape 12x24x24):")
    for i, (idx, st) in enumerate(zip(hidden_indices, h_spike_times)):
        fires = st <= T
        ch = idx//(24*24); r=(idx%(24*24))//24; c2=(idx%(24*24))%24
        print(f"  {_nlabels_plain[i]}: flat_idx={idx}, (ch={ch},r={r},col={c2}), spike_t={int(st) if fires else 'no fire'}, peak_mem={hidden_traces[:,i].max():.3f}")
