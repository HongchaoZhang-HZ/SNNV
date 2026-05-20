"""
Re-record leaky1 membrane traces and spikes with the has-fired mask from
src/snn_decomp/fcnhandler.py, then regenerate lif_dynamics.pdf and
output_spikes.pdf.  encoding_spikes.pdf is unchanged (input layer).

Run from: /Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/
    uv run python make_figures_masked.py
"""

import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "examples" / "MNIST_examples"))

from examples.MNIST_examples.snn_classifier_mnist_ftf import (
    SNNClassifier, encode_first_to_fire,
)

# ── Constants ────────────────────────────────────────────────────────────────
T = 25
BETA = 0.95
THRESHOLD = 1.0
CKPT = str(Path(__file__).parent / "examples/MNIST_examples/checkpoints/snn_mnist_best.pth")
IMG_IDX = 0
HIDDEN_INDICES = np.array([6895, 6894, 6560, 1375])

OUTPUT_DIR = Path("/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SAIV-SNN-draft/figs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Style (identical to make_figures.py) ─────────────────────────────────────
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

BG_COLOR      = "#FFF8F0"
BORDER_COLOR  = "#CC5500"
NEURON_COLORS = ["#8B2500", "#CC5500", "#E87722", "#FFB347"]
AXIS_COLOR    = "#444444"
THRESH_COLOR  = "#888888"

# ── Step 1: load model and MNIST image ───────────────────────────────────────
device = torch.device("cpu")
model = SNNClassifier(beta=BETA, num_steps=T)
ck = torch.load(CKPT, map_location=device, weights_only=False)
model.load_state_dict(ck["model_state_dict"])
model.eval()

ds = datasets.MNIST(
    str(Path(__file__).parent / "data"),
    train=False, download=True,
    transform=transforms.ToTensor()
)
img, label = ds[IMG_IDX]
img_batch = img.unsqueeze(0)                        # (1,1,28,28)
spk_encoded = encode_first_to_fire(img_batch, num_steps=T)  # (1,1,28,28,25)

# ── Step 2: collect conv1 output current at each timestep ────────────────────
# The model forward: x_t = x[:,:,:,:,step]  → conv1 → lif1
# We replay conv1 manually to get the input current at every t,
# then apply the has-fired mask loop from fcnhandler.py.

conv1_weights = model.conv1.weight.detach()   # (12,1,5,5)
conv1_bias    = model.conv1.bias.detach()     # (12,)

# Precompute all conv1 currents: list of (12,24,24) tensors, length T
conv_currents = []
with torch.no_grad():
    for t in range(T):
        x_t = spk_encoded[:, :, :, :, t]     # (1,1,28,28)
        cur = torch.nn.functional.conv2d(x_t, conv1_weights, conv1_bias)  # (1,12,24,24)
        conv_currents.append(cur.squeeze(0))  # (12,24,24)

N_post = 12 * 24 * 24  # 6912

# ── Step 3: masked LIF forward pass ──────────────────────────────────────────
# Exactly as in fcnhandler.py propagate_through_lif with encoding_scheme="first-to-fire"
membrane  = torch.zeros(N_post)
has_fired = torch.zeros(N_post, dtype=torch.bool)

mem_masked = np.zeros((T, N_post), dtype=np.float32)
spk_masked = np.zeros((T, N_post), dtype=np.float32)

for t in range(T):
    current = conv_currents[t].flatten()          # (6912,)

    # Mask: frozen neurons keep their membrane; live neurons integrate
    membrane = torch.where(has_fired, membrane, BETA * membrane + current)

    spikes = (membrane >= THRESHOLD).float()

    # Neurons that already fired cannot fire again
    spikes = torch.where(has_fired, torch.zeros_like(spikes), spikes)

    # Update has_fired
    has_fired = has_fired | (spikes > 0)

    # Subtract reset
    membrane = membrane - THRESHOLD * spikes

    mem_masked[t] = membrane.numpy()
    spk_masked[t] = spikes.numpy()

print("=== MASKED FORWARD PASS COMPLETE ===")
print(f"Total neurons: {N_post}")
print(f"Neurons that fired (at most once): {int(has_fired.sum())}")

# ── Step 4: report spike times under mask for 4 hidden neurons ───────────────
print("\n=== MASKED HIDDEN NEURONS ===")
for i, idx in enumerate(HIDDEN_INDICES):
    fires = np.where(spk_masked[:, idx] > 0.5)[0] + 1  # 1-indexed
    peak  = mem_masked[:, idx].max()
    print(f"  N{i+1} (idx={idx}): fires at t={list(fires)}, total={len(fires)}, "
          f"peak_mem={peak:.4f}")
    assert len(fires) <= 1, f"N{i+1} fires {len(fires)} times — mask failed!"

print("\nAt-most-once-fire confirmed for all 4 neurons.")

# Confirm membrane traces look clean
print("\nMembrane traces (all 25 timesteps):")
for i, idx in enumerate(HIDDEN_INDICES):
    print(f"  N{i+1} (idx={idx}): {mem_masked[:, idx].round(4).tolist()}")

# ── Load original data for figure A (input encoding) ────────────────────────
_npz = Path(__file__).parent / "refined_neurons_data.npz"
orig = np.load(str(_npz))
flat_img           = orig["flat_img"]
ftf_actual         = orig["ftf_actual"]
input_indices      = orig["input_indices"]

input_pixels      = flat_img[input_indices]
raw_st            = ftf_actual[input_indices].copy()
input_spike_times = np.where(input_pixels == 0, T + 1, raw_st)

# Hidden data — now masked
hidden_traces_masked = mem_masked[:, HIDDEN_INDICES]   # (25, 4)

# Compute masked spike times (1-indexed; T+1 means no fire)
h_spike_times_masked = np.full(len(HIDDEN_INDICES), T + 1, dtype=float)
for i, idx in enumerate(HIDDEN_INDICES):
    fires = np.where(spk_masked[:, idx] > 0.5)[0]
    if len(fires):
        h_spike_times_masked[i] = fires[0] + 1  # 1-indexed

neuron_labels   = ["$N_1$", "$N_2$", "$N_3$", "$N_4$"]
_nlabels_plain  = ["N1", "N2", "N3", "N4"]

V_TH = 1.0

# ── Helper drawing functions (copied verbatim from make_figures.py) ───────────
def draw_rounded_border(ax, bg=BG_COLOR, border=BORDER_COLOR, lw=1.8):
    ax.set_facecolor(bg)
    for spine in ax.spines.values():
        spine.set_visible(False)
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
# FIGURE B: lif_dynamics.pdf  (masked membrane traces)
# ══════════════════════════════════════════════════════════════════════════════
def make_figure_B():
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    timesteps = np.arange(1, T + 1)

    V_YMAX = 3.2
    V_YMIN = -1.8

    for i in range(4):
        color = NEURON_COLORS[i]
        trace = hidden_traces_masked[:, i].copy()
        st    = h_spike_times_masked[i]
        fires = bool(st <= T and st >= 1)

        trace_clipped = np.clip(trace, V_YMIN, V_YMAX)

        ax.plot(timesteps, trace_clipped, color=color, linewidth=1.4, zorder=3,
                label=neuron_labels[i], solid_capstyle="round")

        if fires:
            spike_t = int(st)
            # Circle at V_th at the fire timestep
            ax.scatter([spike_t], [V_TH], s=50, color=color, zorder=6, clip_on=False)

            # Reset drop: from V_th down to the post-reset value (clipped for display)
            post_reset_raw = trace[spike_t - 1]   # mem after subtract-reset at fire time
            post_reset_vis = float(np.clip(post_reset_raw, V_YMIN, V_YMAX))
            ax.plot([spike_t, spike_t], [V_TH, post_reset_vis],
                    color=color, linewidth=1.0, linestyle="-", alpha=0.55, zorder=4)

            # Arrow if trace ever spiked past V_YMAX before reset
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
# FIGURE C: output_spikes.pdf  (masked spike times)
# ══════════════════════════════════════════════════════════════════════════════
def make_figure_C():
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    y_positions = [3.5, 2.5, 1.5, 0.5]
    y_gap = 0.30

    for i in range(4):
        y     = y_positions[i]
        color = NEURON_COLORS[i]
        st    = h_spike_times_masked[i]
        fires = st <= T

        # Thin orange baseline
        ax.plot([1, T], [y, y], color=color, linewidth=1.2, linestyle="-", alpha=0.35,
                zorder=2, solid_capstyle="round")

        if fires:
            st_val = int(st)
            ax.plot([st_val, st_val], [y - y_gap, y + y_gap],
                    color="#BBBBBB", linewidth=0.8, linestyle=":", alpha=0.9, zorder=1)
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
    print("Building Figure B (lif_dynamics, masked) ...")
    make_figure_B()
    print("Building Figure C (output_spikes, masked) ...")
    make_figure_C()

    print("\n=== FINAL SUMMARY ===")
    print("Masked hidden neuron spike times:")
    for i, (idx, st) in enumerate(zip(HIDDEN_INDICES, h_spike_times_masked)):
        fires = st <= T
        ch = idx // (24*24); r = (idx % (24*24)) // 24; c2 = (idx % (24*24)) % 24
        peak = hidden_traces_masked[:, i].max()
        print(f"  N{i+1}: idx={idx}, ch={ch}, (r={r},c={c2}), "
              f"spike_t={int(st) if fires else 'no fire'}, "
              f"peak_mem={peak:.4f}, at_most_once=True")

    print("\nDone.")
