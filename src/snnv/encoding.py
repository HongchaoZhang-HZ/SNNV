"""First-to-fire (F2F) latency encoding and input-set helpers.

A normalized pixel value ``x in [0, 1]`` fires exactly once, at

    t = floor((T - 1) * (1 - x) + 0.5),      clipped to [0, T - 1],

while a pixel with ``x <= 0`` never fires and is given the sentinel latency
``T`` ("silent").  Brighter pixels therefore fire earlier.

:func:`feasible_latencies` inverts that encoding on an interval: it lists every
latency an ``L-inf`` perturbed pixel can take, which is what the verifier
enumerates over.  The verifier and the experiments import the encoding from
here, so the two cannot drift apart.
"""

from __future__ import annotations

import numpy as np
import torch


def latency_from_values(values: torch.Tensor, num_steps: int) -> torch.Tensor:
    """Encode normalized pixels to 0-based latency; zero pixels stay silent."""
    z = torch.floor((num_steps - 1) * (1.0 - values) + 0.5).long()
    z = torch.clamp(z, 0, num_steps - 1)
    silent = values <= 0
    z[silent] = num_steps
    return z


def encode_batch(images: torch.Tensor, num_steps: int) -> torch.Tensor:
    """Encode a batch of images to spike trains shaped (B, input_size, T)."""
    flat = images.view(images.shape[0], -1)
    lat = latency_from_values(flat, num_steps)
    spikes = torch.zeros(flat.shape[0], flat.shape[1], num_steps, device=flat.device)
    for t in range(num_steps):
        spikes[:, :, t] = (lat == t).float()
    return spikes


def spike_train_from_latencies(latencies: np.ndarray, num_steps: int) -> torch.Tensor:
    """Build one sample's spike train shaped (input_size, T) from latencies."""
    spikes = np.zeros((latencies.shape[0], num_steps), dtype=np.float32)
    finite = latencies < num_steps
    spikes[np.where(finite)[0], latencies[finite]] = 1.0
    return torch.from_numpy(spikes)


def feasible_latencies(lb: float, ub: float, num_steps: int) -> list[int]:
    """List every latency reachable by a pixel confined to ``[lb, ub]``."""
    vals = []
    if lb <= 0.0:
        vals.append(num_steps)
    lo = max(lb, np.nextafter(0.0, 1.0))
    hi = ub
    if hi <= 0.0:
        return vals
    for t in range(num_steps):
        # floor((T-1)(1-x)+0.5)=t
        x_low = 1.0 - (t + 0.5) / (num_steps - 1)
        x_high = 1.0 - (t - 0.5) / (num_steps - 1)
        x_low = max(0.0, x_low)
        x_high = min(1.0, x_high)
        if max(lo, x_low) <= min(hi, x_high):
            vals.append(t)
    return sorted(set(vals))


def select_pixels(image_flat: np.ndarray, k: int) -> np.ndarray:
    """Pick the ``k`` brightest non-background pixels as the perturbed set."""
    non_bg = np.where(image_flat > 0)[0]
    if len(non_bg) <= k:
        return non_bg
    return non_bg[np.argsort(image_flat[non_bg])[-k:]]


def make_bounds(image_flat: np.ndarray, indices: np.ndarray, epsilon: float):
    """Return per-pixel ``(lb, ub)`` for an ``L-inf`` ball on ``indices``."""
    lb = image_flat.copy()
    ub = image_flat.copy()
    for idx in indices:
        lb[idx] = np.clip(image_flat[idx] - epsilon, 0.0, 1.0)
        ub[idx] = np.clip(image_flat[idx] + epsilon, 0.0, 1.0)
    return lb, ub
