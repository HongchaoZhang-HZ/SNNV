"""
Refine neuron selection for the publication figures.
"""
import sys
from pathlib import Path
import numpy as np
import torch
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "examples" / "MNIST_examples"))

from examples.MNIST_examples.snn_classifier_mnist_ftf import (
    SNNClassifier, encode_first_to_fire,
)

T = 25
CKPT = "examples/MNIST_examples/checkpoints/snn_mnist_best.pth"
IMG_IDX = 0

device = torch.device("cpu")
model = SNNClassifier(beta=0.95, num_steps=T)
ck = torch.load(CKPT, map_location=device)
model.load_state_dict(ck["model_state_dict"])
model.eval()

ds = datasets.MNIST("data", train=False, download=True, transform=transforms.ToTensor())
img, label = ds[IMG_IDX]
flat = img.squeeze().numpy().flatten()

img_batch = img.unsqueeze(0)
spk_encoded = encode_first_to_fire(img_batch, num_steps=T)
spk_flat_input = spk_encoded[0, 0, :, :, :].reshape(784, T).numpy()
ftf_actual = np.full(784, T+1, dtype=float)
for i in range(784):
    idxs = np.where(spk_flat_input[i] > 0.5)[0]
    if len(idxs):
        ftf_actual[i] = idxs[0] + 1

# ── Better input neuron selection ─────────────────────────────────────────────
# We want: t~3, t~11, t~20, NO fire (pixel=0)
# There are 116 nonzero pixels, so 784-116=668 zero pixels

zero_pixels = np.where(flat == 0)[0]
print(f"Zero pixels available (no fire): {len(zero_pixels)}")
# Pick a zero pixel near center of image
center_dists = np.abs(zero_pixels - 392)
n4_idx = zero_pixels[np.argmin(center_dists)]
print(f"N4 (no-fire): flat={n4_idx}, row={n4_idx//28}, col={n4_idx%28}, x={flat[n4_idx]:.4f}")

# Pick N1: very early, t=2 or t=3
n1_cands = np.where((ftf_actual >= 2) & (ftf_actual <= 4))[0]
print(f"\nN1 candidates (t=2-4): {n1_cands[:8]}")
for i in n1_cands[:8]:
    print(f"  flat={i}, row={i//28}, col={i%28}, x={flat[i]:.4f}, t={ftf_actual[i]:.0f}")

# Pick one near center of image (row 10-20, col 10-20) for visual interest
n1_center_score = np.abs(n1_cands - 350)
n1_idx = n1_cands[np.argmin(n1_center_score)]
# Also just check pixel 230 (good candidate: x=0.87, t=4)
print(f"  Selected N1: flat={n1_idx}, row={n1_idx//28}, col={n1_idx%28}, x={flat[n1_idx]:.4f}, t={ftf_actual[n1_idx]:.0f}")

# Pick N2: t=10-13
n2_cands = np.where((ftf_actual >= 10) & (ftf_actual <= 13))[0]
print(f"\nN2 candidates (t=10-13): {n2_cands}")
for i in n2_cands:
    print(f"  flat={i}, row={i//28}, col={i%28}, x={flat[i]:.4f}, t={ftf_actual[i]:.0f}")
n2_center = np.abs(n2_cands - 350)
n2_idx = n2_cands[np.argmin(n2_center)]
print(f"  Selected N2: flat={n2_idx}, row={n2_idx//28}, col={n2_idx%28}, x={flat[n2_idx]:.4f}, t={ftf_actual[n2_idx]:.0f}")

# Pick N3: t=19-22
n3_cands = np.where((ftf_actual >= 19) & (ftf_actual <= 22))[0]
print(f"\nN3 candidates (t=19-22): {n3_cands[:8]}")
for i in n3_cands[:8]:
    print(f"  flat={i}, row={i//28}, col={i%28}, x={flat[i]:.4f}, t={ftf_actual[i]:.0f}")
n3_center = np.abs(n3_cands - 350)
n3_idx = n3_cands[np.argmin(n3_center)]
print(f"  Selected N3: flat={n3_idx}, row={n3_idx//28}, col={n3_idx%28}, x={flat[n3_idx]:.4f}, t={ftf_actual[n3_idx]:.0f}")

print(f"\n=== FINAL INPUT NEURONS ===")
for name, idx in [("N1(early t~3)", n1_idx), ("N2(mid t~11)", n2_idx),
                   ("N3(late t~20)", n3_idx), ("N4(no fire)", n4_idx)]:
    print(f"  {name}: flat={idx}, (row={idx//28}, col={idx%28}), x={flat[idx]:.4f}, spike_t={ftf_actual[idx]:.0f}")

# ── Hidden neuron selection: use 6523, 2537, and 2 others ─────────────────────
# Load membrane data
data = np.load("explore_neurons_data.npz")
mem1_flat = data["mem1_flat"]
spk1_flat_hidden = data["spk1_flat"]
hidden_spike_times = data["hidden_spike_times"]
mem_peak = mem1_flat.max(axis=0)
N_hidden = mem1_flat.shape[1]

# Check specific neurons
for idx in [6523, 2537]:
    trace = mem1_flat[:, idx]
    print(f"\nNeuron {idx}: spike_t={hidden_spike_times[idx]:.0f}, peak={mem_peak[idx]:.4f}")
    print(f"  trace: {trace.round(3).tolist()}")

# The prompt mentions using 6523 and 2537 from previous experiment
# 6523: spike_t=1 (early), 2537: spike_t=25 (late)
# We need: early (~t=1-5), mid (~t=8-16), late (~t=17-25), no-fire
# Assign: 6523 → H1 (early, t=1), 2537 → H3 or H4

# Check which group 6523 and 2537 belong to:
# 6523: t=1 → early
# 2537: t=25 → late (fires at t=25 -- could be "late-fire")

# For H2 (mid), find a good candidate
h_mid = np.where((hidden_spike_times >= 8) & (hidden_spike_times <= 16))[0]
print(f"\nMid-fire candidates (t=8-16): top 5 by peak mem:")
top_mid = h_mid[np.argsort(mem_peak[h_mid])[::-1][:8]]
for h in top_mid:
    c = h // (24*24); r = (h % (24*24)) // 24; col = (h % (24*24)) % 24
    print(f"  idx={h:5d}, ch={c}, (r={r},col={col}), t={hidden_spike_times[h]:.0f}, peak={mem_peak[h]:.4f}")

# For H4 (no-fire), we already found best candidate at 1375 or find another
h_nofire = np.where(hidden_spike_times > T)[0]
print(f"\nNo-fire candidates: top 5 by most interesting trace (highest std):")
trace_std = mem1_flat.std(axis=0)
top_nofire = h_nofire[np.argsort(trace_std[h_nofire])[::-1][:8]]
for h in top_nofire:
    c = h // (24*24); r = (h % (24*24)) // 24; col = (h % (24*24)) % 24
    print(f"  idx={h:5d}, ch={c}, (r={r},col={col}), t={hidden_spike_times[h]:.0f}, peak={mem_peak[h]:.4f}, std={trace_std[h]:.4f}")

# Also check h_late that fires at t=25 specifically - these will show threshold-crossing at t=25
h_at25 = np.where(hidden_spike_times == 25)[0]
print(f"\nFires exactly at t=25: {len(h_at25)} neurons. Top 3 by trace std:")
top25 = h_at25[np.argsort(trace_std[h_at25])[::-1][:3]]
for h in top25:
    c = h // (24*24); r = (h % (24*24)) // 24; col = (h % (24*24)) % 24
    trace = mem1_flat[:, h]
    print(f"  idx={h}, ch={c}, (r={r},col={col}), peak={mem_peak[h]:.4f}, std={trace_std[h]:.4f}")
    print(f"  trace: {trace.round(3).tolist()}")

# ── Final hidden selection: 6523 (t=1), top mid, 2537 (t=25), top no-fire ────
h1 = 6523  # early, t=1
h2 = int(top_mid[0])  # mid-fire
h3 = 2537  # late, t=25
h4 = int(top_nofire[0])  # no-fire

# Print their full traces
print(f"\n=== FINAL HIDDEN NEURONS (full traces) ===")
for name, idx in [("H1", h1), ("H2", h2), ("H3", h3), ("H4", h4)]:
    trace = mem1_flat[:, idx]
    spk = spk1_flat_hidden[:, idx]
    st = hidden_spike_times[idx]
    c = idx // (24*24); r = (idx % (24*24)) // 24; col = (idx % (24*24)) % 24
    print(f"  {name}(idx={idx}): ch={c}, (r={r},col={col}), spike_t={st:.0f}, peak={mem_peak[idx]:.4f}")
    print(f"    trace: {trace.round(3).tolist()}")

# Save refined selection
np.savez(
    "refined_neurons_data.npz",
    flat_img=flat,
    ftf_actual=ftf_actual,
    mem1_flat=mem1_flat,
    spk1_flat=spk1_flat_hidden,
    hidden_spike_times=hidden_spike_times,
    input_indices=np.array([n1_idx, n2_idx, n3_idx, n4_idx]),
    hidden_indices=np.array([h1, h2, h3, h4]),
)
print("\nRefined data saved to refined_neurons_data.npz")
