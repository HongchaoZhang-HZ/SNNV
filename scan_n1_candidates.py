"""
Scan all leaky1 neurons for a better N1 candidate.
Criteria:
  1. Fires exactly once at timestep t in {3,4,5,6,7} (1-indexed)
  2. mem[0:t_fire] all >= 0 (no negative dips before firing)
  3. mem[0:t_fire] is monotonically non-decreasing

Run from: /Users/ericzhang/Dropbox/Mac (2)/Documents/GitHub/SNNV/
    uv run python scan_n1_candidates.py
"""

import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "examples" / "MNIST_examples"))

from examples.MNIST_examples.snn_classifier_mnist_ftf import (
    SNNClassifier, encode_first_to_fire,
)
from torchvision import datasets, transforms

T = 25
BETA = 0.95
THRESHOLD = 1.0
CKPT = str(Path(__file__).parent / "examples/MNIST_examples/checkpoints/snn_mnist_best.pth")
IMG_IDX = 0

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

N_post = 12 * 24 * 24  # 6912

# Masked LIF forward pass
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

print("Forward pass complete.")
print(f"Total neurons: {N_post}")
print(f"Neurons that fired: {int(has_fired.sum())}")

# ── Scan for candidates ──────────────────────────────────────────────────────
candidates = []
for idx in range(N_post):
    fires = np.where(spk_masked[:, idx] > 0.5)[0]
    # Must fire exactly once
    if len(fires) != 1:
        continue
    t_fire = fires[0]  # 0-indexed
    # Must fire at t in {3,4,5,6,7} (1-indexed) => 0-indexed {2,3,4,5,6}
    if t_fire < 2 or t_fire > 6:
        continue
    trace_before = mem_masked[:t_fire, idx]  # values before firing
    # Must all be non-negative
    if np.any(trace_before < 0):
        continue
    # Must be monotonically non-decreasing
    if len(trace_before) > 1 and np.any(np.diff(trace_before) < 0):
        continue
    candidates.append((idx, t_fire + 1, trace_before, mem_masked[:, idx]))

print(f"\nFound {len(candidates)} candidates (fire t in 3-7, non-neg, monotone)")
print("\nFirst 20 candidates:")
for idx, t_fire, trace_before, full_trace in candidates[:20]:
    ch = idx // (24*24)
    r  = (idx % (24*24)) // 24
    c2 = (idx % (24*24)) % 24
    print(f"  idx={idx:5d}  t_fire={t_fire}  ch={ch:2d} r={r:2d} c={c2:2d}  "
          f"pre-fire mem: {np.round(trace_before, 4).tolist()}  "
          f"peak={full_trace.max():.4f}")

# Also show candidates firing at t=3,4,5 specifically
print("\n--- Candidates firing at t=3, 4, or 5 ---")
early = [(idx, t_fire, tb, ft) for idx, t_fire, tb, ft in candidates if t_fire <= 5]
print(f"Count: {len(early)}")
for idx, t_fire, trace_before, full_trace in early[:20]:
    ch = idx // (24*24)
    r  = (idx % (24*24)) // 24
    c2 = (idx % (24*24)) % 24
    print(f"  idx={idx:5d}  t_fire={t_fire}  ch={ch:2d} r={r:2d} c={c2:2d}  "
          f"pre-fire mem: {np.round(trace_before, 4).tolist()}  "
          f"post-reset: {full_trace[t_fire-1]:.4f}  "
          f"stays flat after? {np.all(np.abs(np.diff(full_trace[t_fire:])) < 0.0001)}")
