"""
Exploration script: find 4 input + 4 hidden neurons with diverse timing for Figure 1 expansion.
Run from /Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/
"""

import sys
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "examples" / "MNIST_examples"))

from examples.MNIST_examples.snn_classifier_mnist_ftf import (
    SNNClassifier,
    encode_first_to_fire,
)

T = 25
CKPT = "examples/MNIST_examples/checkpoints/snn_mnist_best.pth"
IMG_IDX = 0

# ── Load model ────────────────────────────────────────────────────────────────
device = torch.device("cpu")
model = SNNClassifier(beta=0.95, num_steps=T)
ck = torch.load(CKPT, map_location=device)
model.load_state_dict(ck["model_state_dict"])
model.eval()
print(f"Model loaded. Val acc in checkpoint: {ck.get('val_acc', 'N/A')}")

# ── Load test image index 0 ───────────────────────────────────────────────────
ds = datasets.MNIST("data", train=False, download=True, transform=transforms.ToTensor())
img, label = ds[IMG_IDX]
print(f"Image index={IMG_IDX}, label={label}")
flat = img.squeeze().numpy().flatten()  # (784,)
print(f"Pixel stats: min={flat.min():.3f}, max={flat.max():.3f}, nonzero={np.sum(flat>0)}")

# ── F2F encoding ──────────────────────────────────────────────────────────────
# snntorch.spikegen.latency: higher pixel value → earlier spike
# Per the formula: spike at t = ceil(T*(1-x_i)) using normalize=True, linear=True
# For each pixel x_i in [0,1]:
#   spike_time = ceil((1-x_i) * T)  (1-indexed within 1..T)
# We compute manually to inspect all 784
spike_times_all = np.full(784, T+1, dtype=float)  # T+1 = "no spike"
for i, px in enumerate(flat):
    if px > 0:
        t = int(np.ceil((1.0 - px) * T))
        t = max(1, min(t, T))
        spike_times_all[i] = t

# Also use actual snntorch encoding to be ground-truth
img_batch = img.unsqueeze(0)  # (1,1,28,28)
spk_encoded = encode_first_to_fire(img_batch, num_steps=T)  # (1,1,28,28,T)
spk_flat = spk_encoded[0, 0, :, :, :].reshape(784, T).numpy()  # (784, T)
# first spike time from actual encoding
ftf_actual = np.full(784, T+1, dtype=float)
for i in range(784):
    idxs = np.where(spk_flat[i] > 0.5)[0]
    if len(idxs):
        ftf_actual[i] = idxs[0] + 1  # 1-indexed

print("\n--- F2F spike times (first 20 nonzero pixels) ---")
nonzero = np.where(flat > 0)[0]
for i in nonzero[:20]:
    print(f"  pixel {i:4d}: x={flat[i]:.3f}, manual_t={spike_times_all[i]:.0f}, actual_t={ftf_actual[i]:.0f}")

# ── Find 4 diverse input neurons ──────────────────────────────────────────────
# We want: early (~3-5), mid-early (~10-12), mid-late (~18-20), no-fire or T
# Filter by actual firing time
fires_early = np.where((ftf_actual >= 1) & (ftf_actual <= 6))[0]
fires_mid_early = np.where((ftf_actual >= 9) & (ftf_actual <= 13))[0]
fires_mid_late = np.where((ftf_actual >= 17) & (ftf_actual <= 22))[0]
no_fire = np.where(ftf_actual > T)[0]  # never fires in T steps (pixel=0)

print(f"\nEarly firing (t=1-6): {len(fires_early)} pixels, mid-early (t=9-13): {len(fires_mid_early)}, mid-late (t=17-22): {len(fires_mid_late)}, no-fire: {len(no_fire)}")

# Pick one from each group; prefer pixels from mid-image (more interesting)
def pick_one(group, preferred_center=350, n=784):
    if len(group) == 0:
        return None
    center_dists = np.abs(group - preferred_center)
    return group[np.argmin(center_dists)]

n1_idx = pick_one(fires_early)
n2_idx = pick_one(fires_mid_early)
n3_idx = pick_one(fires_mid_late)
n4_idx = pick_one(no_fire) if len(no_fire) > 0 else fires_early[-1]

print(f"\nSelected input pixels:")
for name, idx in [("N1(early)", n1_idx), ("N2(mid-early)", n2_idx), ("N3(mid-late)", n3_idx), ("N4(no/late)", n4_idx)]:
    if idx is not None:
        row, col = idx // 28, idx % 28
        print(f"  {name}: flat_idx={idx}, (row={row}, col={col}), x={flat[idx]:.4f}, spike_t={ftf_actual[idx]:.0f}")

# Show several options for each group to allow manual selection
print("\n--- More options for each group ---")
for grp_name, grp in [("early (t=1-6)", fires_early[:10]), ("mid-early (t=9-13)", fires_mid_early[:10]),
                       ("mid-late (t=17-22)", fires_mid_late[:10]), ("no-fire (first 10)", no_fire[:10])]:
    print(f"  {grp_name}:")
    for i in grp:
        print(f"    flat_idx={i}, x={flat[i]:.4f}, t={ftf_actual[i]:.0f}")

# ── Run model forward with hooks to capture membrane potentials ───────────────
# We need membrane potentials at EACH timestep for lif1
mem1_over_time = []  # will be list of (batch, 12, 24, 24) per timestep
spk1_over_time = []

def forward_with_hooks(model, x_encoded):
    batch_size = x_encoded.shape[0]
    mem1 = model.lif1.init_leaky()
    mem2 = model.lif2.init_leaky()
    out_rec = []
    mem1_list = []
    spk1_list = []

    for step in range(model.num_steps):
        x_t = x_encoded[:, :, :, :, step]
        cur1 = model.conv1(x_t)
        spk1, mem1 = model.lif1(cur1, mem1)
        spk1_pooled = model.pool1(spk1)

        cur2 = model.conv2(spk1_pooled)
        spk2, mem2 = model.lif2(cur2, mem2)
        spk2_pooled = model.pool2(spk2)

        spk2_flat = spk2_pooled.view(batch_size, -1)
        out = model.fc(spk2_flat)
        out_rec.append(out)

        # Record mem1 (before pooling): (batch, 12, 24, 24)
        mem1_list.append(mem1.detach().clone())
        spk1_list.append(spk1.detach().clone())

    return torch.stack(out_rec, 0), mem1_list, spk1_list

with torch.no_grad():
    spk_encoded_batch = encode_first_to_fire(img_batch, num_steps=T)
    out_rec, mem1_list, spk1_list = forward_with_hooks(model, spk_encoded_batch)

# Stack: (T, batch, 12, 24, 24) -> (T, 12, 24, 24) after removing batch dim
mem1_arr = torch.stack(mem1_list, 0).squeeze(1).numpy()  # (T, 12, 24, 24)
spk1_arr = torch.stack(spk1_list, 0).squeeze(1).numpy()  # (T, 12, 24, 24)

print(f"\nmem1_arr shape: {mem1_arr.shape}")  # (25, 12, 24, 24)

# Flatten spatial: (T, 12*24*24) = (T, 6912)
N_hidden = 12 * 24 * 24
mem1_flat = mem1_arr.reshape(T, N_hidden)  # (T, N_hidden)
spk1_flat = spk1_arr.reshape(T, N_hidden)   # (T, N_hidden)

# First spike times for hidden neurons
hidden_spike_times = np.full(N_hidden, T+1, dtype=float)
for n in range(N_hidden):
    idxs = np.where(spk1_flat[:, n] > 0.5)[0]
    if len(idxs):
        hidden_spike_times[n] = idxs[0] + 1  # 1-indexed

# Peak membrane potential per neuron
mem_peak = mem1_flat.max(axis=0)  # (N_hidden,)

print(f"\nHidden layer stats:")
print(f"  Total hidden neurons: {N_hidden}")
print(f"  Neurons that fire: {np.sum(hidden_spike_times <= T)}")
print(f"  Membrane peak stats: min={mem_peak.min():.3f}, max={mem_peak.max():.3f}, mean={mem_peak.mean():.3f}")

# ── Find 4 diverse hidden neurons ─────────────────────────────────────────────
# Target: early-fire, mid-fire, late-fire, no-fire -- with diverse membrane traces
h_early = np.where((hidden_spike_times >= 1) & (hidden_spike_times <= 6))[0]
h_mid = np.where((hidden_spike_times >= 8) & (hidden_spike_times <= 16))[0]
h_late = np.where((hidden_spike_times >= 17) & (hidden_spike_times <= T))[0]
h_nofire = np.where(hidden_spike_times > T)[0]

print(f"  Early-fire (t=1-6): {len(h_early)}")
print(f"  Mid-fire (t=8-16): {len(h_mid)}")
print(f"  Late-fire (t=17-25): {len(h_late)}")
print(f"  No-fire: {len(h_nofire)}")

# For the specific indices 6523 and 2537 mentioned in the prompt
print(f"\nNeuron 6523: spike_t={hidden_spike_times[6523]:.0f}, peak_mem={mem_peak[6523]:.4f}")
print(f"Neuron 2537: spike_t={hidden_spike_times[2537]:.0f}, peak_mem={mem_peak[2537]:.4f}")

# Pick diverse neurons - maximize variance in membrane trajectory
# For each group, pick one that has the most "interesting" trajectory (highest peak + clear shape)
def pick_diverse(group, n_top=3):
    if len(group) == 0:
        return None
    # Rank by peak membrane potential (most active neurons are most interesting)
    sorted_by_peak = group[np.argsort(mem_peak[group])[::-1]]
    return sorted_by_peak[:n_top]

h1_candidates = pick_diverse(h_early, 5)
h2_candidates = pick_diverse(h_mid, 5)
h3_candidates = pick_diverse(h_late, 5)
h4_candidates = pick_diverse(h_nofire, 5)

print("\n--- Hidden neuron candidates ---")
for name, cands in [("H1(early-fire)", h1_candidates), ("H2(mid-fire)", h2_candidates),
                     ("H3(late-fire)", h3_candidates), ("H4(no-fire)", h4_candidates)]:
    print(f"  {name}:")
    if cands is not None:
        for h in cands:
            c, r, col = h // (24*24), (h % (24*24)) // 24, (h % (24*24)) % 24
            print(f"    idx={h:5d}, (ch={c}, r={r}, col={col}), spike_t={hidden_spike_times[h]:.0f}, peak={mem_peak[h]:.4f}, trace_std={mem1_flat[:,h].std():.4f}")

# Final selection
if h1_candidates is not None and len(h1_candidates) > 0:
    h1 = int(h1_candidates[0])
else:
    h1 = 6523
if h2_candidates is not None and len(h2_candidates) > 0:
    h2 = int(h2_candidates[0])
else:
    h2 = 2537
if h3_candidates is not None and len(h3_candidates) > 0:
    h3 = int(h3_candidates[0])
else:
    h3 = int(h_late[0]) if len(h_late) > 0 else 0
if h4_candidates is not None and len(h4_candidates) > 0:
    # pick one with highest peak (most active non-fire)
    h4 = int(h4_candidates[0])
else:
    h4 = int(h_nofire[0])

# Check if neurons 6523 and 2537 should be used as specified
# Use them if they fall in early/mid groups
print(f"\n=== FINAL SELECTION ===")
selected_hidden = [h1, h2, h3, h4]
for i, h in enumerate(selected_hidden):
    trace = mem1_flat[:, h]
    st = hidden_spike_times[h]
    print(f"  H{i+1}: idx={h}, spike_t={st:.0f}, peak={mem_peak[h]:.4f}, trace={trace[:5].round(4).tolist()}...")

print(f"\n=== INPUT NEURON SUMMARY ===")
for name, idx in [("N1", n1_idx), ("N2", n2_idx), ("N3", n3_idx), ("N4", n4_idx)]:
    if idx is not None:
        print(f"  {name}: flat={idx}, x={flat[idx]:.4f}, spike_t={ftf_actual[idx]:.0f}")

# Save data for plotting script
np.savez(
    "explore_neurons_data.npz",
    flat_img=flat,
    ftf_actual=ftf_actual,
    mem1_flat=mem1_flat,
    spk1_flat=spk1_flat,
    hidden_spike_times=hidden_spike_times,
    input_indices=np.array([n1_idx, n2_idx, n3_idx, n4_idx]),
    hidden_indices=np.array(selected_hidden),
)
print("\nData saved to explore_neurons_data.npz")
