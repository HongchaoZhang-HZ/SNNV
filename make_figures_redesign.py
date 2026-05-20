"""
Redesigned figures for SAIV-SNN-draft paper.
Equal 3.2x3.2in, white background, 4-color scheme, updated fonts/spines.

Run from: /Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/
    uv run python make_figures_redesign.py
"""

import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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

HIDDEN_INDICES = np.array([199, 6894, 6560, 1375])
INPUT_INDICES  = np.array([230, 381, 384, 392])

OUTPUT_DIR = Path("/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SAIV-SNN-draft/figs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── New design constants ──────────────────────────────────────────────────────
NEURON_COLORS = ['#2166AC', '#D62728', '#2CA02C', '#9467BD']  # blue, red, green, purple
AXIS_COLOR    = '#333333'
THRESH_COLOR  = '#888888'
SPINE_COLOR   = '#AAAAAA'
SPINE_LW      = 0.8

LABEL_SIZE  = 13
TICK_SIZE   = 11
LEGEND_SIZE = 11
TITLE_SIZE  = 13

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": TICK_SIZE,
    "axes.titlesize": TITLE_SIZE,
    "axes.labelsize": LABEL_SIZE,
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "legend.fontsize": LEGEND_SIZE,
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ── Load model and data ───────────────────────────────────────────────────────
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
img_batch = img.unsqueeze(0)
spk_encoded = encode_first_to_fire(img_batch, num_steps=T)

conv1_weights = model.conv1.weight.detach()
conv1_bias    = model.conv1.bias.detach()

conv_currents = []
with torch.no_grad():
    for t in range(T):
        x_t = spk_encoded[:, :, :, :, t]
        cur = torch.nn.functional.conv2d(x_t, conv1_weights, conv1_bias)
        conv_currents.append(cur.squeeze(0))

N_post = 12 * 24 * 24

membrane  = torch.zeros(N_post)
has_fired = torch.zeros(N_post, dtype=torch.bool)
mem_masked = np.zeros((T, N_post), dtype=np.float32)
spk_masked = np.zeros((T, N_post), dtype=np.float32)

for t in range(T):
    current = conv_currents[t].flatten()
    membrane = torch.where(has_fired, membrane, BETA * membrane + current)
    spikes = (membrane >= THRESHOLD).float()
    spikes = torch.where(has_fired, torch.zeros_like(spikes), spikes)
    has_fired = has_fired | (spikes > 0)
    membrane = membrane - THRESHOLD * spikes
    mem_masked[t] = membrane.numpy()
    spk_masked[t] = spikes.numpy()

_npz = Path(__file__).parent / "refined_neurons_data.npz"
orig = np.load(str(_npz))
flat_img   = orig["flat_img"]
ftf_actual = orig["ftf_actual"]

input_pixels      = flat_img[INPUT_INDICES]
raw_st            = ftf_actual[INPUT_INDICES].copy()
input_spike_times = np.where(input_pixels == 0, T + 1, raw_st)

hidden_traces_masked = mem_masked[:, HIDDEN_INDICES]   # (25, 4)
h_spike_times_masked = np.full(len(HIDDEN_INDICES), T + 1, dtype=float)
for i, idx in enumerate(HIDDEN_INDICES):
    fires = np.where(spk_masked[:, idx] > 0.5)[0]
    if len(fires):
        h_spike_times_masked[i] = fires[0] + 1

neuron_labels = ["$N_1$", "$N_2$", "$N_3$", "$N_4$"]
V_TH = 1.0

print("Hidden spike times:", h_spike_times_masked)
print("Input spike times: ", input_spike_times)
print("Input pixels:      ", input_pixels)


def _set_spines(ax):
    """Thin gray border on all four sides."""
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(SPINE_COLOR)
        spine.set_linewidth(SPINE_LW)
    ax.tick_params(which='both', color=SPINE_COLOR)


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE A: encoding_spikes.pdf  — timeline style matching output_spikes
# ══════════════════════════════════════════════════════════════════════════════
def make_figure_A():
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    y_positions = [3.5, 2.5, 1.5, 0.5]
    y_gap = 0.28

    for i in range(4):
        y     = y_positions[i]
        color = NEURON_COLORS[i]
        st    = input_spike_times[i]
        fires = (st <= T)

        # Solid thin colored timeline
        ax.plot([1, T], [y, y], color=color, linewidth=1.0, alpha=0.4,
                solid_capstyle='round', zorder=2)

        if fires:
            st_val = int(st)
            # Thin vertical dotted gray drop line
            ax.plot([st_val, st_val], [y - y_gap, y + y_gap],
                    color='#BBBBBB', linewidth=0.8, linestyle=':', alpha=0.9, zorder=1)
            # Filled dot
            ax.scatter([st_val], [y], s=55, color=color, zorder=5, clip_on=True)

    # Y-axis: neuron labels
    ax.set_yticks(y_positions)
    ax.set_yticklabels(neuron_labels, fontsize=TICK_SIZE, ha='right')
    ax.tick_params(axis='y', pad=4, left=False, length=0)

    # Pixel value annotations to the right of each ytick label
    # Place them just to the right of the left spine using axes-fraction coords
    for i, y in enumerate(y_positions):
        pv = input_pixels[i]
        pv_str = f"x={pv:.2f}" if pv > 0 else "x=0"
        # Convert y data coord to axes coord
        ax.annotate(pv_str,
                    xy=(0, y), xycoords=('axes fraction', 'data'),
                    xytext=(-8, 0), textcoords='offset points',
                    fontsize=10, color='#888888',
                    va='center', ha='right', annotation_clip=False)

    ax.set_xlim(0.5, T + 0.5)
    ax.set_ylim(0.0, 4.0)
    ax.set_xlabel("Timestep $t$", fontsize=LABEL_SIZE, color=AXIS_COLOR, labelpad=4)
    ax.set_xticks([1, 5, 10, 15, 20, 25])
    ax.tick_params(axis='x', color=SPINE_COLOR, labelcolor=AXIS_COLOR)
    ax.tick_params(axis='y', labelcolor=AXIS_COLOR)

    ax.set_title("F2F Encoding", fontsize=TITLE_SIZE, fontweight='bold', pad=6)

    _set_spines(ax)

    fig.tight_layout(pad=0.6)
    # Extra left margin for pixel annotations
    fig.subplots_adjust(left=0.22, right=0.97, top=0.91, bottom=0.15)

    out_pdf = OUTPUT_DIR / "encoding_spikes.pdf"
    out_png = OUTPUT_DIR / "encoding_spikes.png"
    fig.savefig(str(out_pdf), bbox_inches='tight', facecolor='white')
    fig.savefig(str(out_png), bbox_inches='tight', facecolor='white', dpi=200)
    plt.close(fig)
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE B: lif_dynamics.pdf
# ══════════════════════════════════════════════════════════════════════════════
def make_figure_B():
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    timesteps = np.arange(1, T + 1)
    V_YMAX = 1.5
    V_YMIN = -1.8

    for i in range(4):
        color = NEURON_COLORS[i]
        trace = hidden_traces_masked[:, i].copy()
        st    = h_spike_times_masked[i]
        fires = bool(st <= T and st >= 1)

        trace_clipped = np.clip(trace, V_YMIN, V_YMAX)

        ax.plot(timesteps, trace_clipped, color=color, linewidth=1.4, zorder=3,
                label=neuron_labels[i], solid_capstyle='round')

        if fires:
            spike_t = int(st)
            # Dot at threshold crossing
            ax.scatter([spike_t], [V_TH], s=50, color=color, zorder=6, clip_on=True)

            # Drop line from V_th to post-reset value (neuron color)
            post_reset_raw = trace[spike_t - 1]
            post_reset_vis = float(np.clip(post_reset_raw, V_YMIN, V_YMAX))
            ax.plot([spike_t, spike_t], [V_TH, post_reset_vis],
                    color=color, linewidth=1.0, linestyle='-', alpha=0.55, zorder=4)

            # Upward arrow annotation if trace went off scale before firing
            if trace.max() > V_YMAX + 0.05:
                ax.annotate("", xy=(spike_t, V_YMAX), xytext=(spike_t, V_YMAX - 0.25),
                            arrowprops=dict(arrowstyle="-|>", color=color,
                                            lw=0.9, mutation_scale=7),
                            zorder=7)

    # Threshold line
    ax.axhline(y=V_TH, color=THRESH_COLOR, linewidth=0.9, linestyle='--',
               zorder=2, alpha=0.85)
    ax.text(T + 0.4, V_TH, r"$V_{\mathrm{th}}$", fontsize=TICK_SIZE,
            color=THRESH_COLOR, va='center', ha='left', clip_on=False)

    ax.set_xlim(0.5, T + 0.5)
    ax.set_ylim(V_YMIN, V_YMAX + 0.1)
    ax.set_xlabel("Timestep $t$", fontsize=LABEL_SIZE, color=AXIS_COLOR, labelpad=4)
    ax.set_ylabel("Membrane $V$", fontsize=LABEL_SIZE, color=AXIS_COLOR, labelpad=4)
    ax.set_xticks([1, 5, 10, 15, 20, 25])
    ax.tick_params(color=SPINE_COLOR, labelcolor=AXIS_COLOR)

    ax.set_title("LIF Dynamics", fontsize=TITLE_SIZE, fontweight='bold', pad=6)

    # Legend top-left, no box
    leg = ax.legend(loc='upper left', frameon=False, fontsize=LEGEND_SIZE,
                    borderpad=0.3, handlelength=1.2, labelspacing=0.3)
    leg.set_zorder(8)

    _set_spines(ax)

    fig.tight_layout(pad=0.6)
    fig.subplots_adjust(left=0.18, right=0.91, top=0.91, bottom=0.15)

    out_pdf = OUTPUT_DIR / "lif_dynamics.pdf"
    out_png = OUTPUT_DIR / "lif_dynamics.png"
    fig.savefig(str(out_pdf), bbox_inches='tight', facecolor='white')
    fig.savefig(str(out_png), bbox_inches='tight', facecolor='white', dpi=200)
    plt.close(fig)
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE C: output_spikes.pdf
# ══════════════════════════════════════════════════════════════════════════════
def make_figure_C():
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    y_positions = [3.5, 2.5, 1.5, 0.5]
    y_gap = 0.28

    for i in range(4):
        y     = y_positions[i]
        color = NEURON_COLORS[i]
        st    = h_spike_times_masked[i]
        fires = (st <= T)

        # Solid thin colored timeline
        ax.plot([1, T], [y, y], color=color, linewidth=1.0, alpha=0.4,
                solid_capstyle='round', zorder=2)

        if fires:
            st_val = int(st)
            # Thin vertical dotted gray drop line
            ax.plot([st_val, st_val], [y - y_gap, y + y_gap],
                    color='#BBBBBB', linewidth=0.8, linestyle=':', alpha=0.9, zorder=1)
            # Filled dot
            ax.scatter([st_val], [y], s=65, color=color, zorder=5, clip_on=True)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(neuron_labels, fontsize=TICK_SIZE, ha='right')
    ax.tick_params(axis='y', pad=4, left=False, length=0)

    ax.set_xlim(0.5, T + 0.5)
    ax.set_ylim(0.0, 4.0)
    ax.set_xlabel("Timestep $t$", fontsize=LABEL_SIZE, color=AXIS_COLOR, labelpad=4)
    ax.set_xticks([1, 5, 10, 15, 20, 25])
    ax.tick_params(axis='x', color=SPINE_COLOR, labelcolor=AXIS_COLOR)
    ax.tick_params(axis='y', labelcolor=AXIS_COLOR)

    ax.set_title("Output Spikes", fontsize=TITLE_SIZE, fontweight='bold', pad=6)

    _set_spines(ax)

    fig.tight_layout(pad=0.6)
    fig.subplots_adjust(left=0.16, right=0.97, top=0.91, bottom=0.15)

    out_pdf = OUTPUT_DIR / "output_spikes.pdf"
    out_png = OUTPUT_DIR / "output_spikes.png"
    fig.savefig(str(out_pdf), bbox_inches='tight', facecolor='white')
    fig.savefig(str(out_png), bbox_inches='tight', facecolor='white', dpi=200)
    plt.close(fig)
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    print("\nBuilding Figure A (encoding_spikes) ...")
    make_figure_A()
    print("Building Figure B (lif_dynamics) ...")
    make_figure_B()
    print("Building Figure C (output_spikes) ...")
    make_figure_C()
    print("\nDone.")
