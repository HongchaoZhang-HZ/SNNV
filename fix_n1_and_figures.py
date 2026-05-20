"""
FIX 1: scan for a better N1 (V[t=1]<0.15, fires t3-7, monotone, non-negative)
FIX 2: fix encoding figure y-axis label layout (neuron label as ytick, pixel
        value as separate gray annotation below)
Then regenerate all three figures.

Run from: /Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/
    uv run python fix_n1_and_figures.py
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

# ── Constants ─────────────────────────────────────────────────────────────────
T         = 25
BETA      = 0.95
THRESHOLD = 1.0
CKPT      = str(Path(__file__).parent /
                "examples/MNIST_examples/checkpoints/snn_mnist_best.pth")
IMG_IDX   = 0

OUTPUT_DIR = Path("/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/"
                  "SAIV-SNN-draft/figs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Fixed neurons (unchanged)
N2_IDX = 6894
N3_IDX = 6560
N4_IDX = 1375

# Design constants (from make_figures_redesign.py)
NEURON_COLORS = ['#2166AC', '#D62728', '#2CA02C', '#9467BD']
AXIS_COLOR    = '#333333'
THRESH_COLOR  = '#888888'
SPINE_COLOR   = '#AAAAAA'
SPINE_LW      = 1.0
LABEL_SIZE    = 15
TICK_SIZE     = 13
LEGEND_SIZE   = 13
TITLE_SIZE    = 15
TIMELINE_LW   = 2.0
LIF_TRACE_LW  = 2.2
THRESH_LW     = 1.4
DROP_LW       = 1.4
DOT_S_ENC     = 90
DOT_S_OUT     = 100
DOT_S_LIF     = 80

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
    "axes.linewidth": SPINE_LW,
    "xtick.major.width": SPINE_LW,
    "ytick.major.width": SPINE_LW,
})

V_TH = 1.0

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
img_batch   = img.unsqueeze(0)
spk_encoded = encode_first_to_fire(img_batch, num_steps=T)

conv1_weights = model.conv1.weight.detach()
conv1_bias    = model.conv1.bias.detach()

conv_currents = []
with torch.no_grad():
    for t in range(T):
        x_t = spk_encoded[:, :, :, :, t]
        cur = torch.nn.functional.conv2d(x_t, conv1_weights, conv1_bias)
        conv_currents.append(cur.squeeze(0))

N_post = 12 * 24 * 24   # 6912

# ── Masked LIF forward pass ───────────────────────────────────────────────────
membrane  = torch.zeros(N_post)
has_fired = torch.zeros(N_post, dtype=torch.bool)
mem_masked = np.zeros((T, N_post), dtype=np.float32)
spk_masked = np.zeros((T, N_post), dtype=np.float32)

for t in range(T):
    current  = conv_currents[t].flatten()
    membrane = torch.where(has_fired, membrane, BETA * membrane + current)
    spikes   = (membrane >= THRESHOLD).float()
    spikes   = torch.where(has_fired, torch.zeros_like(spikes), spikes)
    has_fired = has_fired | (spikes > 0)
    membrane  = membrane - THRESHOLD * spikes
    mem_masked[t] = membrane.numpy()
    spk_masked[t] = spikes.numpy()

print("=== MASKED FORWARD PASS COMPLETE ===")
print(f"Total neurons : {N_post}")
print(f"Neurons fired : {int(has_fired.sum())}")

# ── FIX 1: scan for N1 candidate ─────────────────────────────────────────────
# Criteria:
#   v1  = mem_masked[0, n]  < 0.15
#   t_fire  in {3,4,5,6,7} (1-indexed), fires exactly once
#   mem_masked[0:t_fire, n] all >= 0
#   mem_masked[0:t_fire, n] monotonically non-decreasing
# Metric for ranking: (V[t_fire-1] - V[0]) / t_fire  (average rise per step)

candidates = []
for idx in range(N_post):
    fires = np.where(spk_masked[:, idx] > 0.5)[0]
    if len(fires) != 1:
        continue
    t0 = fires[0]       # 0-indexed
    if t0 < 2 or t0 > 6:   # 1-indexed t_fire in {3..7}
        continue
    v1 = float(mem_masked[0, idx])
    if v1 >= 0.15:
        continue
    trace_pre = mem_masked[:t0, idx]   # values at t=1 .. t_fire-1 (0-indexed 0..t0-1)
    if np.any(trace_pre < 0):
        continue
    if len(trace_pre) > 1 and np.any(np.diff(trace_pre) < -1e-6):
        continue
    # Also require the value AT t_fire-1 (just before crossing) is >= v1
    v_before_fire = float(mem_masked[t0 - 1, idx]) if t0 > 0 else v1
    metric = (v_before_fire - v1) / (t0 + 1)   # avg rise per step
    candidates.append((metric, idx, t0 + 1, v1, trace_pre,
                        mem_masked[:, idx].copy()))

# Sort by metric descending (most gradual — highest average rise per step
# means the neuron actually built up cleanly).  We want gradual non-trivial
# rise, so sort descending on metric.
candidates.sort(key=lambda x: x[0], reverse=True)

print(f"\nFound {len(candidates)} candidates (v1<0.15, t_fire 3-7, non-neg, monotone)")
print("\nTop 10 by average rise per step:")
print(f"{'rank':>4}  {'idx':>6}  {'t_fire':>6}  {'V[t=1]':>8}  "
      f"{'metric':>8}  pre-fire trace")
for rank, (metric, idx, t_fire, v1, trace_pre, _) in enumerate(candidates[:10], 1):
    ch = idx // (24 * 24)
    r  = (idx % (24 * 24)) // 24
    c2 = (idx % (24 * 24)) % 24
    print(f"{rank:4d}  {idx:6d}  {t_fire:6d}  {v1:8.4f}  {metric:8.4f}  "
          f"{np.round(trace_pre, 4).tolist()}  ch={ch} r={r} c={c2}")

# Select N1: prefer idx=2610 (t_fire=5, 4 visible pre-fire steps, gradual rise)
# over the rank-1 candidate which fires too early (t=3, only 2 steps visible).
PREFERRED_N1 = 2610
preferred = [c for c in candidates if c[1] == PREFERRED_N1]
if preferred:
    best_metric, N1_IDX, N1_TFIRE, N1_V1, _, N1_FULL_TRACE = preferred[0]
else:
    best_metric, N1_IDX, N1_TFIRE, N1_V1, _, N1_FULL_TRACE = candidates[0]
print(f"\n==> Selected N1: idx={N1_IDX}, t_fire={N1_TFIRE}, V[t=1]={N1_V1:.4f}, "
      f"metric={best_metric:.4f}")
print(f"    Full trace (t=1..25): {N1_FULL_TRACE.round(4).tolist()}")

# Verify at-most-once for original N2, N3, N4
for name, idx in [("N2", N2_IDX), ("N3", N3_IDX), ("N4", N4_IDX)]:
    fires = np.where(spk_masked[:, idx] > 0.5)[0]
    assert len(fires) <= 1, f"{name} fires {len(fires)} times!"
    st = fires[0] + 1 if len(fires) else T + 1
    print(f"    {name}: idx={idx}, t_fire={st}, V[t=1]={mem_masked[0,idx]:.4f}")

# ── Build HIDDEN_INDICES and collect traces ───────────────────────────────────
HIDDEN_INDICES = np.array([N1_IDX, N2_IDX, N3_IDX, N4_IDX])

hidden_traces_masked = mem_masked[:, HIDDEN_INDICES]   # (25, 4)
h_spike_times_masked = np.full(4, T + 1, dtype=float)
for i, idx in enumerate(HIDDEN_INDICES):
    fires = np.where(spk_masked[:, idx] > 0.5)[0]
    if len(fires):
        h_spike_times_masked[i] = fires[0] + 1

print("\nFinal hidden spike times:", h_spike_times_masked)

# ── Load flat_img and ftf_actual from npz ────────────────────────────────────
_npz = Path(__file__).parent / "refined_neurons_data.npz"
orig = np.load(str(_npz))
flat_img   = orig["flat_img"]     # (784,) pixel values 0..1
ftf_actual = orig["ftf_actual"]   # (784,) spike times 1..T or T+1

# ── Find matched input pixel for N1 ──────────────────────────────────────────
# For each of the 4 neurons, find the pixel whose F2F spike time is closest
# to h_spike_times_masked[i].  Keep N2-N4 pixel indices from the original
# INPUT_INDICES = [230, 381, 384, 392].
ORIG_INPUT_INDICES = np.array([230, 381, 384, 392])

# For N1 only: search all 784 pixels, pick the one whose ftf time is closest
# to N1_TFIRE (prefer slightly earlier or equal).
pixel_times = ftf_actual.copy()
pixel_vals  = flat_img.copy()
# Zero pixels (background) get time T+1
pixel_times = np.where(pixel_vals == 0, T + 1, pixel_times)

# Find pixel closest to N1_TFIRE in spike time, must be a non-zero pixel
diff = np.abs(pixel_times - N1_TFIRE).astype(float)
diff[pixel_vals == 0] = 1e9   # exclude background
best_pixel_idx = int(np.argmin(diff))
best_pixel_time = pixel_times[best_pixel_idx]
print(f"\n==> N1 matched input pixel: idx={best_pixel_idx}, "
      f"spike_time={best_pixel_time}, value={pixel_vals[best_pixel_idx]:.4f}")

# Build INPUT_INDICES: replace only N1's pixel
INPUT_INDICES = np.array([best_pixel_idx,
                           ORIG_INPUT_INDICES[1],
                           ORIG_INPUT_INDICES[2],
                           ORIG_INPUT_INDICES[3]])

input_pixels      = flat_img[INPUT_INDICES]
raw_st            = ftf_actual[INPUT_INDICES].copy()
input_spike_times = np.where(input_pixels == 0, T + 1, raw_st)

print(f"Input spike times  : {input_spike_times}")
print(f"Input pixel values : {input_pixels}")

neuron_labels = ["$N_1$", "$N_2$", "$N_3$", "$N_4$"]


# ── Spine helper ──────────────────────────────────────────────────────────────
def _set_spines(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(SPINE_COLOR)
        spine.set_linewidth(SPINE_LW)
    ax.tick_params(which='both', color=SPINE_COLOR)


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE A: encoding_spikes.pdf  — FIX 2: neuron label as ytick, pixel value
#            as separate gray annotation below the label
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

        ax.plot([1, T], [y, y], color=color, linewidth=TIMELINE_LW, alpha=0.4,
                solid_capstyle='round', zorder=2)

        if fires:
            st_val = int(st)
            ax.plot([st_val, st_val], [y - y_gap, y + y_gap],
                    color='#BBBBBB', linewidth=1.2, linestyle=':', alpha=0.9, zorder=1)
            ax.scatter([st_val], [y], s=DOT_S_ENC, color=color, zorder=5, clip_on=True)

    # FIX 2: neuron labels as ytick labels (centered on row), colored to match neuron
    ax.set_yticks(y_positions)
    ax.set_yticklabels(["$N_1$", "$N_2$", "$N_3$", "$N_4$"],
                       fontsize=TICK_SIZE, ha='right')
    ax.tick_params(axis='y', pad=4, left=False, length=0)
    fig.canvas.draw()
    _cmap = {f"$N_{j+1}$": NEURON_COLORS[j] for j in range(4)}
    for tick in ax.get_yticklabels():
        c = _cmap.get(tick.get_text())
        if c:
            tick.set_color(c)

    # FIX 2: pixel value as separate gray text annotation, placed just below
    # the neuron label in the left margin.  We use axes-fraction x, data y.
    # "below" means slightly lower y (subtract ~0.20 data units) and smaller font.
    for i, y in enumerate(y_positions):
        pv = input_pixels[i]
        pv_str = f"x={pv:.2f}" if pv > 0 else "x=0"
        ax.annotate(pv_str,
                    xy=(0, y - 0.28),
                    xycoords=('axes fraction', 'data'),
                    xytext=(-6, 0), textcoords='offset points',
                    fontsize=10, color='#888888',
                    va='top', ha='right', annotation_clip=False)

    ax.set_xlim(0.5, T + 0.5)
    ax.set_ylim(0.0, 4.0)
    ax.set_xlabel("Timestep $t$", fontsize=LABEL_SIZE, color=AXIS_COLOR, labelpad=4)
    ax.set_xticks([1, 5, 10, 15, 20, 25])
    ax.tick_params(axis='x', color=SPINE_COLOR, labelcolor=AXIS_COLOR)

    ax.set_title("F2F Encoding", fontsize=TITLE_SIZE, fontweight='bold', pad=6)

    _set_spines(ax)

    fig.tight_layout(pad=0.6)
    fig.subplots_adjust(left=0.25, right=0.97, top=0.91, bottom=0.15)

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
    # Slightly wider (3.6 vs 3.2) to compensate for y-axis label horizontal space
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    V_YMAX = 1.5
    V_YMIN = -1.8

    for i in range(4):
        color   = NEURON_COLORS[i]
        trace   = hidden_traces_masked[:, i].copy()
        st      = h_spike_times_masked[i]
        fires   = bool(st <= T and st >= 1)

        if fires:
            spike_t = int(st)
            st_idx  = spike_t - 1      # 0-indexed position of spike timestep

            # Segment 1: t=1..spike_t  (replace post-reset with V_TH so peak aligns)
            seg1_t = list(range(1, spike_t + 1))
            seg1_v = list(trace[:st_idx]) + [V_TH]
            ax.plot(seg1_t, np.clip(seg1_v, V_YMIN, V_YMAX),
                    color=color, linewidth=LIF_TRACE_LW, zorder=3,
                    label=neuron_labels[i], solid_capstyle='round')

            # Dot at threshold crossing
            ax.scatter([spike_t], [V_TH], s=DOT_S_LIF, color=color, zorder=6, clip_on=True)

            # Vertical drop to post-reset (only draw if it goes downward)
            post_reset_raw = float(trace[st_idx])
            post_reset = float(np.clip(post_reset_raw, V_YMIN, V_YMAX))
            if post_reset < V_TH - 0.05:
                ax.plot([spike_t, spike_t], [V_TH, post_reset],
                        color=color, linewidth=DROP_LW, linestyle='-', alpha=0.55, zorder=4)

            # Segment 2: t=spike_t..T  (post-reset, flat due to has-fired mask)
            if spike_t < T:
                seg2_t = list(range(spike_t, T + 1))
                seg2_v = list(trace[st_idx:])
                ax.plot(seg2_t, np.clip(seg2_v, V_YMIN, V_YMAX),
                        color=color, linewidth=LIF_TRACE_LW, zorder=3, solid_capstyle='round')

        else:
            trace_clipped = np.clip(trace, V_YMIN, V_YMAX)
            ax.plot(np.arange(1, T + 1), trace_clipped,
                    color=color, linewidth=LIF_TRACE_LW, zorder=3,
                    label=neuron_labels[i], solid_capstyle='round')
            # Annotate peak if it gets within 0.15 of V_TH (sub-threshold warning)
            peak_val = float(trace.max())
            if peak_val > V_TH - 0.15:
                peak_t = int(np.argmax(trace)) + 1
                ax.annotate(f'{peak_val:.2f}',
                            xy=(peak_t, float(np.clip(peak_val, V_YMIN, V_YMAX))),
                            xytext=(peak_t + 1.5, float(np.clip(peak_val, V_YMIN, V_YMAX)) - 0.18),
                            fontsize=9, color=color, va='top', ha='left',
                            arrowprops=dict(arrowstyle='-', color=color,
                                            lw=0.8, alpha=0.7),
                            annotation_clip=True)

    ax.axhline(y=V_TH, color=THRESH_COLOR, linewidth=THRESH_LW, linestyle='--',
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

    # No legend — N1-N4 labels are shown in encoding/output panels with matching colors

    _set_spines(ax)

    fig.tight_layout(pad=0.6)
    fig.subplots_adjust(left=0.15, right=0.93, top=0.91, bottom=0.15)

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

        ax.plot([1, T], [y, y], color=color, linewidth=TIMELINE_LW, alpha=0.4,
                solid_capstyle='round', zorder=2)

        if fires:
            st_val = int(st)
            ax.plot([st_val, st_val], [y - y_gap, y + y_gap],
                    color='#BBBBBB', linewidth=1.2, linestyle=':', alpha=0.9, zorder=1)
            ax.scatter([st_val], [y], s=DOT_S_OUT, color=color, zorder=5, clip_on=True)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(neuron_labels, fontsize=TICK_SIZE, ha='right')
    ax.tick_params(axis='y', pad=4, left=False, length=0)
    fig.canvas.draw()
    _cmap = {f"$N_{j+1}$": NEURON_COLORS[j] for j in range(4)}
    for tick in ax.get_yticklabels():
        c = _cmap.get(tick.get_text())
        if c:
            tick.set_color(c)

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


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\nBuilding Figure A (encoding_spikes) ...")
    make_figure_A()
    print("Building Figure B (lif_dynamics) ...")
    make_figure_B()
    print("Building Figure C (output_spikes) ...")
    make_figure_C()

    print("\n=== FINAL REPORT ===")
    print(f"New N1  : idx={N1_IDX}, t_fire={N1_TFIRE}, V[t=1]={N1_V1:.4f}, "
          f"avg_rise_per_step={best_metric:.4f}")
    print(f"N2-N4 unchanged: {N2_IDX}, {N3_IDX}, {N4_IDX}")
    print(f"N1 matched input pixel: idx={best_pixel_idx}, "
          f"spike_time={best_pixel_time}, value={pixel_vals[best_pixel_idx]:.4f}")
    print("Done.")
