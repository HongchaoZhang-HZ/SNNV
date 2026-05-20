"""
Figure 1: spike_pattern_range
Grid scan over 2-pixel perturbation space, coloring by spike-pattern fingerprint
(neuron 6523, neuron 2537 spike counts at leaky1).
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).parent / "examples" / "MNIST_examples"))
from snn_classifier_mnist_ftf import SNNClassifier, encode_first_to_fire

# ── style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.linewidth": 0.8,
})

FIGS_DIR = Path("/Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SAIV-SNN-draft/figs")
CKPT = Path(__file__).parent / "examples/MNIST_examples/checkpoints/snn_mnist_best.pth"

# ── load model ────────────────────────────────────────────────────────────────
device = torch.device("cpu")
model = SNNClassifier(beta=0.95, num_steps=25)
ckpt = torch.load(CKPT, map_location="cpu")
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# ── load test image ───────────────────────────────────────────────────────────
ds = datasets.MNIST("data", train=False, download=True, transform=transforms.ToTensor())
img, label = ds[0]
assert label == 7, f"Expected digit 7, got {label}"
img_flat = img.flatten().numpy()  # (784,)

FLAT_IDX = [272, 355]
EPS = 0.1
N_GRID = 30
T = 25
N6523, N2537 = 6523, 2537

def run_forward(delta1, delta2):
    """Given perturbation deltas, return (count_n6523, count_n2537)."""
    flat = img_flat.copy()
    flat[FLAT_IDX[0]] = np.clip(flat[FLAT_IDX[0]] + delta1, 0.0, 1.0)
    flat[FLAT_IDX[1]] = np.clip(flat[FLAT_IDX[1]] + delta2, 0.0, 1.0)
    x = torch.tensor(flat, dtype=torch.float32).reshape(1, 1, 28, 28)
    spk_enc = encode_first_to_fire(x, T)  # (1,1,28,28,25)

    mem1 = model.lif1.init_leaky()
    spk_counts = torch.zeros(12 * 24 * 24)  # leaky1 output: 12 channels, 24x24
    for step in range(T):
        x_t = spk_enc[:, :, :, :, step]
        cur1 = model.conv1(x_t)
        spk1, mem1 = model.lif1(cur1, mem1)
        spk_counts += spk1.squeeze(0).reshape(-1).detach()

    c6523 = int(spk_counts[N6523].item())
    c2537 = int(spk_counts[N2537].item())
    return (c6523, c2537)

# ── scan grid ─────────────────────────────────────────────────────────────────
deltas = np.linspace(-EPS, EPS, N_GRID)
pattern_grid = np.empty((N_GRID, N_GRID), dtype=object)
for i, d1 in enumerate(deltas):
    for j, d2 in enumerate(deltas):
        pattern_grid[i, j] = run_forward(d1, d2)

print("Grid scan complete. Unique patterns:")
unique_patterns = sorted(set(pattern_grid.flatten().tolist()), key=lambda x: (x[0], x[1]))
print(unique_patterns)

# ── assign colors ─────────────────────────────────────────────────────────────
# Colorblind-safe palette (Tol bright / IBM Design)
PALETTE = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#BBBBBB"]
pattern_to_idx = {p: k for k, p in enumerate(unique_patterns)}
n_patterns = len(unique_patterns)
print(f"Number of distinct patterns: {n_patterns}")

# Build color array
color_idx = np.zeros((N_GRID, N_GRID), dtype=int)
for i in range(N_GRID):
    for j in range(N_GRID):
        color_idx[i, j] = pattern_to_idx[pattern_grid[i, j]]

# ── figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5.0, 4.5))

# Pcolormesh for filled regions
cmap = matplotlib.colors.ListedColormap(PALETTE[:n_patterns])
bounds = np.arange(-0.5, n_patterns + 0.5)
norm = matplotlib.colors.BoundaryNorm(bounds, cmap.N)

# Note: color_idx rows=d1 (x-axis), cols=d2 (y-axis), need to transpose for imshow
im = ax.imshow(
    color_idx.T,
    origin="lower",
    extent=[-EPS, EPS, -EPS, EPS],
    cmap=cmap,
    norm=norm,
    aspect="auto",
    interpolation="nearest",
    alpha=0.82,
)

# Contour lines at pattern boundaries
ax.contour(
    deltas, deltas, color_idx.T,
    levels=np.arange(0.5, n_patterns, 1.0),
    colors="k",
    linewidths=0.9,
    linestyles="-",
    alpha=0.55,
)

# 4 corners with star markers
corner_deltas = [(-EPS, -EPS), (-EPS, EPS), (EPS, -EPS), (EPS, EPS)]
for cd1, cd2 in corner_deltas:
    ax.plot(cd1, cd2, marker="*", color="white", markersize=13, zorder=5,
            markeredgecolor="black", markeredgewidth=0.6)

# Axes labels
ax.set_xlabel(r"$\Delta p_1$ (pixel 272 perturbation)", labelpad=4)
ax.set_ylabel(r"$\Delta p_2$ (pixel 355 perturbation)", labelpad=4)
ax.set_xlim(-EPS, EPS)
ax.set_ylim(-EPS, EPS)
ax.tick_params(direction="in", top=True, right=True)

# Legend
patches = [
    mpatches.Patch(
        facecolor=PALETTE[k],
        edgecolor="black",
        linewidth=0.5,
        label=r"$(\hat{s}_{%d},\,\hat{s}_{%d})=%s$" % (N6523, N2537, str(p)),
    )
    for k, p in enumerate(unique_patterns)
]
ax.legend(handles=patches, loc="upper left", fontsize=8.5,
          framealpha=0.9, edgecolor="gray", handlelength=1.2, borderpad=0.6)

# ★ annotation
ax.text(0.97, 0.03, r"$\bigstar$ = $\pm\varepsilon$ corners",
        transform=ax.transAxes, fontsize=8.5, ha="right", va="bottom",
        color="black")

plt.tight_layout(pad=0.4)
for ext in ["pdf", "png"]:
    out = FIGS_DIR / f"spike_pattern_range.{ext}"
    plt.savefig(out, dpi=300 if ext == "png" else None)
    print(f"Saved {out}")
plt.close()
