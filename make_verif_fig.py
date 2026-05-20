"""
make_verif_fig.py
Two-row verification figure.
  Row 1: SNN network schematic (highlighted hidden neurons) + F2F score range
  Row 2: F2F Encoding | LIF Dynamics (N1) | Hidden Spikes
         Explicit = 3 colored trajectories; Symbolic = shaded envelope

Run from: /Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/
  uv run python make_verif_fig.py
"""

import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).parent))
from examples.MNIST_examples.snn_classifier_mnist_ftf import (
    SNNClassifier, encode_first_to_fire,
)

# ── Constants ──────────────────────────────────────────────────────────────────
T         = 25
BETA      = 0.95
V_TH      = 1.0
CKPT      = str(Path(__file__).parent /
                "examples/MNIST_examples/checkpoints/snn_mnist_best.pth")
IMG_IDX   = 0

OUTPUT_DIR = Path("/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/"
                  "SAIV-SNN-draft/figs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PREFERRED_N1 = 2610
N2_IDX = 6894
N3_IDX = 6560
N4_IDX = 1375

# Input pixels in N1's receptive field (rows 12-16, cols 18-22).
# p1 = perturbed pixel (w=+0.87, ftf=3 nominal)
# p2 = strong early positive (w=+0.65, ftf=1)
# p3 = strong negative (w=-0.90, ftf=3)
# p4 = late negative (w=-1.39, ftf=7)
INPUT_PIX_FIXED = np.array([354, 355, 383, 438])
PERTURB_PIX_IDX = 354    # p1 — perturbing this changes N1's fire time

NEURON_COLORS = ['#2166AC', '#D62728', '#2CA02C', '#9467BD']
CASE_COLORS   = ['#E6550D', '#636363', '#3182BD']   # +ε, nominal, -ε
CASE_LABELS   = [r'$x_1{+}\varepsilon$', r'$x_1$', r'$x_1{-}\varepsilon$']
SYM_FILL      = '#C994C7'
SYM_EDGE      = '#7B2D8B'
SYM_ALPHA     = 0.30
EPSILONS      = [+0.05, 0.0, -0.05]

AXIS_COLOR  = '#333333'
SPINE_COLOR = '#AAAAAA'
SPINE_LW    = 0.9
LABEL_SIZE  = 12
TICK_SIZE   = 10
TITLE_SIZE  = 12
TIMELINE_LW = 1.8
TRACE_LW    = 2.0

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": TICK_SIZE,
    "axes.titlesize": TITLE_SIZE,
    "axes.labelsize": LABEL_SIZE,
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": SPINE_LW,
})

# ── Load model and data ────────────────────────────────────────────────────────
device = torch.device("cpu")
model  = SNNClassifier(beta=BETA, num_steps=T)
ck     = torch.load(CKPT, map_location=device, weights_only=False)
model.load_state_dict(ck["model_state_dict"])
model.eval()

ds = datasets.MNIST(
    str(Path(__file__).parent / "data"), train=False, download=True,
    transform=transforms.ToTensor()
)
img, label = ds[IMG_IDX]
flat_img = img.numpy().flatten()
print(f"Label: {label}")


# ── Masked LIF forward through conv1 only ─────────────────────────────────────
def masked_lif_pass(spk_encoded):
    w = model.conv1.weight.detach()
    b = model.conv1.bias.detach()
    N_post = 12 * 24 * 24
    mem   = torch.zeros(N_post)
    fired = torch.zeros(N_post, dtype=torch.bool)
    mem_out = np.zeros((T, N_post), np.float32)
    spk_out = np.zeros((T, N_post), np.float32)
    for t in range(T):
        cur = torch.nn.functional.conv2d(
            spk_encoded[:, :, :, :, t], w, b).squeeze(0).flatten()
        mem   = torch.where(fired, mem, BETA * mem + cur)
        spk   = (mem >= V_TH).float()
        spk   = torch.where(fired, torch.zeros_like(spk), spk)
        fired = fired | (spk > 0)
        mem   = mem - V_TH * spk
        mem_out[t] = mem.numpy()
        spk_out[t] = spk.numpy()
    return mem_out, spk_out


# ── Identify N1 (nominal pass) ─────────────────────────────────────────────────
spk_nom = encode_first_to_fire(img.unsqueeze(0), num_steps=T)
mem_nom, spk_nom_arr = masked_lif_pass(spk_nom)

candidates = []
for idx in range(12 * 24 * 24):
    fires = np.where(spk_nom_arr[:, idx] > 0.5)[0]
    if len(fires) != 1:
        continue
    t0 = fires[0]
    if t0 < 2 or t0 > 6:
        continue
    v1 = float(mem_nom[0, idx])
    if v1 >= 0.15:
        continue
    trace_pre = mem_nom[:t0, idx]
    if np.any(trace_pre < 0) or (len(trace_pre) > 1 and np.any(np.diff(trace_pre) < -1e-6)):
        continue
    v_before = float(mem_nom[t0 - 1, idx]) if t0 > 0 else v1
    metric = (v_before - v1) / (t0 + 1)
    candidates.append((metric, idx, t0 + 1, v1, mem_nom[:, idx].copy()))

candidates.sort(key=lambda x: x[0], reverse=True)
preferred = [c for c in candidates if c[1] == PREFERRED_N1]
_, N1_IDX, N1_TFIRE, _, _ = preferred[0] if preferred else candidates[0]
HIDDEN_INDICES = np.array([N1_IDX, N2_IDX, N3_IDX, N4_IDX])

NOM_PIXEL_VAL = float(flat_img[PERTURB_PIX_IDX])
INPUT_INDICES = INPUT_PIX_FIXED.copy()

print(f"N1_IDX={N1_IDX}, N1_TFIRE={N1_TFIRE}")
print(f"Perturb pixel: idx={PERTURB_PIX_IDX}, val={NOM_PIXEL_VAL:.4f}")


# ── Run 3 perturbation cases ───────────────────────────────────────────────────
case_results = []
for eps in EPSILONS:
    mod = img.clone()
    mod.view(-1)[PERTURB_PIX_IDX] = float(np.clip(NOM_PIXEL_VAL + eps, 0.0, 1.0))
    spk_enc = encode_first_to_fire(mod.unsqueeze(0), num_steps=T)

    # Input spike times for 4 representative pixels
    enc_f = spk_enc.numpy()[0, 0].reshape(784, T)
    in_st = np.full(4, float(T + 1))
    for j, px in enumerate(INPUT_INDICES):
        fires = np.where(enc_f[px] > 0.5)[0]
        if len(fires):
            in_st[j] = fires[0] + 1

    mem_c, spk_c = masked_lif_pass(spk_enc)

    n1_trace = mem_c[:, N1_IDX].copy()
    n1_f = np.where(spk_c[:, N1_IDX] > 0.5)[0]
    n1_out_t = float(n1_f[0] + 1) if len(n1_f) else float(T + 1)

    h_st = np.full(4, float(T + 1))
    for j, idx in enumerate(HIDDEN_INDICES):
        fj = np.where(spk_c[:, idx] > 0.5)[0]
        if len(fj):
            h_st[j] = fj[0] + 1

    with torch.no_grad():
        out_rec = model(spk_enc).squeeze(1).numpy()   # (T, 10)
    score_t = np.full(10, float(T))
    for c in range(10):
        for t in range(T):
            if out_rec[t, c] > 0.1:
                score_t[c] = float(t)
                break
    scores = np.where(score_t < T, T + 1 - score_t, 0.0)

    case_results.append(dict(eps=eps, in_st=in_st, n1_trace=n1_trace,
                              n1_out_t=n1_out_t, h_st=h_st, scores=scores))
    print(f"  ε={eps:+.2f}: in_t={in_st[0]:.0f}, hid_t={n1_out_t:.0f}, "
          f"score[{label}]={scores[label]:.2f}, pred={int(np.argmax(scores))}")


# ── Helpers ────────────────────────────────────────────────────────────────────
def _set_spines(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(SPINE_COLOR)
        spine.set_linewidth(SPINE_LW)
    ax.tick_params(which='both', color=SPINE_COLOR)


def _color_yticks(ax, fig_ref, prefix='N'):
    fig_ref.canvas.draw()
    cmap = {f"${prefix}_{j+1}$": NEURON_COLORS[j] for j in range(4)}
    for tick in ax.get_yticklabels():
        c = cmap.get(tick.get_text())
        if c:
            tick.set_color(c)


# ══════════════════════════════════════════════════════════════════════════════
# Shared geometry (used by all 3 panels)
# ══════════════════════════════════════════════════════════════════════════════
y_pos = [3.5, 2.5, 1.5, 0.5]
y_gap = 0.25
V_LO, V_HI = -0.35, 1.55
ts = np.arange(1, T + 1)

def _viz_trace(res):
    tr = res['n1_trace'].copy()
    st = res['n1_out_t']
    if st <= T:
        tr[int(st) - 1] = V_TH
    return tr

all_tr      = np.array([_viz_trace(r) for r in case_results])
n1_in_times = [r['in_st'][0] for r in case_results]
n1_h_fires  = [r['h_st'][0] for r in case_results if r['h_st'][0] <= T]
ht_lo = min(n1_h_fires) if n1_h_fires else T
ht_hi = max(n1_h_fires) if n1_h_fires else T
nom   = case_results[1]   # ε=0 nominal case


# ══════════════════════════════════════════════════════════════════════════════
# Generate 3 combined panel PDFs (explicit + symbolic overlaid, legend inside)
# ══════════════════════════════════════════════════════════════════════════════

# ── Panel 1: F2F Encoding ─────────────────────────────────────────────────────
fig1, ax = plt.subplots(figsize=(3.2, 3.2))
fig1.patch.set_facecolor('white')
ax.set_facecolor('white')

# Timeline lines
for i in range(4):
    ax.plot([1, T], [y_pos[i], y_pos[i]],
            color=NEURON_COLORS[i], lw=TIMELINE_LW, alpha=0.35,
            solid_capstyle='round', zorder=1)

# Symbolic span for N1
t_lo_in, t_hi_in = min(n1_in_times), max(n1_in_times)
if t_hi_in > t_lo_in:
    ax.fill_betweenx([y_pos[0] - y_gap * 1.8, y_pos[0] + y_gap * 1.8],
                      t_lo_in - 0.2, t_hi_in + 0.2,
                      color=SYM_FILL, alpha=SYM_ALPHA * 3, zorder=2)

# Explicit: 3 colored dots for N1 (one per ε case)
for ri, res in enumerate(case_results):
    st = res['in_st'][0]
    if st <= T:
        ax.scatter([st], [y_pos[0]], s=55, color=CASE_COLORS[ri], zorder=5, clip_on=True)

# Fixed dots for N2-N4
for j in range(1, 4):
    st = nom['in_st'][j]
    if st <= T:
        ax.scatter([st], [y_pos[j]], s=55, color=NEURON_COLORS[j], zorder=5, clip_on=True)

ax.set_yticks(y_pos)
ax.set_yticklabels([f"$N_{j+1}$" for j in range(4)], fontsize=TICK_SIZE, ha='right')
ax.tick_params(axis='y', pad=4, left=False, length=0)
_color_yticks(ax, fig1, prefix='N')
ax.set_xlim(0.5, T + 0.5); ax.set_ylim(0.0, 4.0)
ax.set_xlabel("Timestep $t$", fontsize=LABEL_SIZE, color=AXIS_COLOR, labelpad=3)
ax.set_xticks([1, 5, 10, 15, 20, 25])
ax.tick_params(axis='x', color=SPINE_COLOR, labelcolor=AXIS_COLOR)
ax.set_title(r"F2F Encoding (inputs to $N_1$)", fontsize=TITLE_SIZE,
             fontweight='bold', pad=4)
_set_spines(ax)

handles = ([mpatches.Patch(color=CASE_COLORS[i], label=CASE_LABELS[i])
            for i in range(3)] +
           [mpatches.Patch(facecolor=SYM_FILL, alpha=0.7, label='Reachable')])
ax.legend(handles=handles, fontsize=7, loc='lower right',
          framealpha=0.85, ncol=2, handlelength=1.2, columnspacing=0.8)

fig1.tight_layout(pad=0.5)
p1_pdf = OUTPUT_DIR / "verif_encoding.pdf"
fig1.savefig(str(p1_pdf), bbox_inches='tight', facecolor='white')
fig1.savefig(str(p1_pdf.with_suffix('.png')), bbox_inches='tight', facecolor='white', dpi=200)
plt.close(fig1)
print(f"Saved: {p1_pdf}")


# ── Panel 2: LIF Dynamics ─────────────────────────────────────────────────────
fig2, ax = plt.subplots(figsize=(3.6, 3.2))
fig2.patch.set_facecolor('white')
ax.set_facecolor('white')

# Symbolic envelope (drawn first, behind traces)
ax.fill_between(ts,
                np.clip(all_tr.min(axis=0), V_LO, V_HI),
                np.clip(all_tr.max(axis=0), V_LO, V_HI),
                color=SYM_FILL, alpha=SYM_ALPHA * 3, zorder=2)

# Explicit traces (drawn on top)
for ri, res in enumerate(case_results):
    trace = res['n1_trace'].copy()
    st    = res['n1_out_t']
    color = CASE_COLORS[ri]
    if st <= T:
        st_i = int(st) - 1
        s1_t = list(range(1, int(st) + 1))
        s1_v = list(trace[:st_i]) + [V_TH]
        ax.plot(s1_t, np.clip(s1_v, V_LO, V_HI),
                color=color, lw=TRACE_LW, zorder=3 + ri, solid_capstyle='round')
        ax.scatter([int(st)], [V_TH], s=45, color=color, zorder=6 + ri, clip_on=True)
        post = float(np.clip(float(trace[st_i]), V_LO, V_HI))
        if post < V_TH - 0.05:
            ax.plot([int(st), int(st)], [V_TH, post],
                    color=color, lw=1.2, alpha=0.6, zorder=4 + ri)
        if int(st) < T:
            ax.plot(list(range(int(st), T + 1)),
                    np.clip(list(trace[st_i:]), V_LO, V_HI),
                    color=color, lw=TRACE_LW, zorder=3 + ri, solid_capstyle='round')
    else:
        ax.plot(ts, np.clip(trace, V_LO, V_HI),
                color=color, lw=TRACE_LW, zorder=3 + ri, solid_capstyle='round')

ax.axhline(y=V_TH, color='#888888', lw=1.4, linestyle='--', alpha=0.85, zorder=1)
ax.text(T + 0.4, V_TH, r"$V_{\mathrm{th}}$",
        fontsize=TICK_SIZE - 1, color='#888888', va='center', ha='left', clip_on=False)
ax.set_xlim(0.5, T + 0.5); ax.set_ylim(V_LO, V_HI + 0.1)
ax.set_xlabel("Timestep $t$", fontsize=LABEL_SIZE, color=AXIS_COLOR, labelpad=3)
ax.set_ylabel(r"Membrane $V$", fontsize=LABEL_SIZE, color=AXIS_COLOR, labelpad=3)
ax.set_xticks([1, 5, 10, 15, 20, 25])
ax.tick_params(color=SPINE_COLOR, labelcolor=AXIS_COLOR)
ax.set_title(r"LIF Dynamics  ($N_1$)", fontsize=TITLE_SIZE, fontweight='bold', pad=4)
_set_spines(ax)

handles = ([mpatches.Patch(color=CASE_COLORS[i], label=CASE_LABELS[i])
            for i in range(3)] +
           [mpatches.Patch(facecolor=SYM_FILL, alpha=0.7, label='Reachable')])
ax.legend(handles=handles, fontsize=7, loc='upper right',
          framealpha=0.85, ncol=2, handlelength=1.2, columnspacing=0.8)

fig2.tight_layout(pad=0.5)
p2_pdf = OUTPUT_DIR / "verif_lif.pdf"
fig2.savefig(str(p2_pdf), bbox_inches='tight', facecolor='white')
fig2.savefig(str(p2_pdf.with_suffix('.png')), bbox_inches='tight', facecolor='white', dpi=200)
plt.close(fig2)
print(f"Saved: {p2_pdf}")


# ── Panel 3: Hidden Spikes ────────────────────────────────────────────────────
fig3, ax = plt.subplots(figsize=(3.2, 3.2))
fig3.patch.set_facecolor('white')
ax.set_facecolor('white')

# Timeline lines
for i in range(4):
    ax.plot([1, T], [y_pos[i], y_pos[i]],
            color=NEURON_COLORS[i], lw=TIMELINE_LW, alpha=0.35,
            solid_capstyle='round', zorder=1)

# Symbolic span for N1
if ht_hi > ht_lo:
    ax.fill_betweenx([y_pos[0] - y_gap * 1.8, y_pos[0] + y_gap * 1.8],
                      ht_lo - 0.2, ht_hi + 0.2,
                      color=SYM_FILL, alpha=SYM_ALPHA * 3, zorder=2)

# Explicit: 3 colored dots for N1, nominal for N2-N4
for ri, res in enumerate(case_results):
    st = res['h_st'][0]
    if st <= T:
        ax.scatter([int(st)], [y_pos[0]], s=55,
                   color=CASE_COLORS[ri], zorder=5, clip_on=True)
for j in range(1, 4):
    st = nom['h_st'][j]
    if st <= T:
        ax.scatter([int(st)], [y_pos[j]], s=55,
                   color=NEURON_COLORS[j], zorder=5, clip_on=True)

ax.set_yticks(y_pos)
ax.set_yticklabels([f"$N_{j+1}$" for j in range(4)], fontsize=TICK_SIZE, ha='right')
ax.tick_params(axis='y', pad=4, left=False, length=0)
_color_yticks(ax, fig3, prefix='N')
ax.set_xlim(0.5, T + 0.5); ax.set_ylim(0.0, 4.0)
ax.set_xlabel("Timestep $t$", fontsize=LABEL_SIZE, color=AXIS_COLOR, labelpad=3)
ax.set_xticks([1, 5, 10, 15, 20, 25])
ax.tick_params(axis='x', color=SPINE_COLOR, labelcolor=AXIS_COLOR)
ax.set_title("Hidden Spikes", fontsize=TITLE_SIZE, fontweight='bold', pad=4)
_set_spines(ax)

handles = ([mpatches.Patch(color=CASE_COLORS[i], label=CASE_LABELS[i])
            for i in range(3)] +
           [mpatches.Patch(facecolor=SYM_FILL, alpha=0.7, label='Reachable')])
ax.legend(handles=handles, fontsize=7, loc='lower right',
          framealpha=0.85, ncol=2, handlelength=1.2, columnspacing=0.8)

fig3.tight_layout(pad=0.5)
p3_pdf = OUTPUT_DIR / "verif_spikes.pdf"
fig3.savefig(str(p3_pdf), bbox_inches='tight', facecolor='white')
fig3.savefig(str(p3_pdf.with_suffix('.png')), bbox_inches='tight', facecolor='white', dpi=200)
plt.close(fig3)
print(f"Saved: {p3_pdf}")
print("\nDone. Compile figs/verification_fig.tex for the full figure.")
