"""The first-to-fire (F2F) fully connected SNN verified by this package.

``F2FMLP`` is a stack of ``Linear + snnTorch Leaky`` layers in which every
neuron may spike **at most once** (the first-to-fire restriction).  Class
scores decode the output layer's firing times, ``y_c = sum_t (T - t) * s_c[t]``,
so an earlier output spike means a higher score.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

import snntorch as snn
from snntorch import surrogate


class F2FMLP(nn.Module):
    """One-hidden-layer F2F SNN for flattened image classification."""

    def __init__(self, input_size: int = 784, hidden_size: int = 64,
                 num_classes: int = 10, beta=0.9,
                 threshold=1.0, num_steps: int = 10,
                 hidden_sizes=None):
        super().__init__()
        # Backward compatible: ``hidden_size`` (int) gives one hidden layer;
        # ``hidden_sizes`` (list) overrides it for N>=1 hidden layers. ``beta`` and
        # ``threshold`` may be a scalar (shared) or a per-layer list. Submodules keep
        # the fc{i}/lif{i} names so existing 2-layer checkpoints load unchanged.
        if hidden_sizes is None:
            hidden_sizes = [hidden_size]
        elif isinstance(hidden_sizes, int):
            hidden_sizes = [hidden_sizes]
        sizes = [input_size, *hidden_sizes, num_classes]
        n_layers = len(sizes) - 1
        betas = [beta] * n_layers if isinstance(beta, (int, float)) else list(beta)
        thresholds = ([threshold] * n_layers if isinstance(threshold, (int, float))
                      else list(threshold))
        if len(betas) != n_layers or len(thresholds) != n_layers:
            raise ValueError(f"beta/threshold must be scalar or length-{n_layers} lists")
        self.num_steps = num_steps
        self.num_classes = num_classes
        self._linears = []
        self._lifs = []
        for i in range(n_layers):
            lin = nn.Linear(sizes[i], sizes[i + 1])
            lif = snn.Leaky(beta=betas[i], threshold=thresholds[i],
                            spike_grad=surrogate.fast_sigmoid())
            setattr(self, f"fc{i+1}", lin)
            setattr(self, f"lif{i+1}", lif)
            self._linears.append(lin)
            self._lifs.append(lif)

    def forward(self, spike_train: torch.Tensor) -> torch.Tensor:
        """Return F2F class scores from spike train shaped (B, input_size, T)."""
        batch_size = spike_train.shape[0]
        device = spike_train.device
        mems = [lif.init_leaky() for lif in self._lifs]
        fired = [torch.zeros(batch_size, lin.out_features, device=device)
                 for lin in self._linears]
        scores = torch.zeros(batch_size, self.num_classes, device=device)

        for t in range(self.num_steps):
            x = spike_train[:, :, t]
            for i, (lin, lif) in enumerate(zip(self._linears, self._lifs)):
                spk_raw, mems[i] = lif(lin(x), mems[i])
                spk = spk_raw * (1.0 - fired[i])
                fired[i] = torch.clamp(fired[i] + spk, 0.0, 1.0)
                x = spk
            scores = scores + float(self.num_steps - t) * x  # x = last-layer spikes

        return scores

    @torch.no_grad()
    def simulate_with_patterns(self, spike_train: torch.Tensor):
        """Return scores and the first-hidden / output spike patterns for one sample.

        For backward compatibility the returned pair is (first-hidden, last/output)
        spike trains; intermediate layers (N>2) are not returned here.
        """
        if spike_train.ndim == 2:
            spike_train = spike_train.unsqueeze(0)
        batch_size = spike_train.shape[0]
        device = spike_train.device
        mems = [lif.init_leaky() for lif in self._lifs]
        fired = [torch.zeros(batch_size, lin.out_features, device=device)
                 for lin in self._linears]
        scores = torch.zeros(batch_size, self.num_classes, device=device)
        layer_spikes = [[] for _ in self._lifs]

        for t in range(self.num_steps):
            x = spike_train[:, :, t]
            for i, (lin, lif) in enumerate(zip(self._linears, self._lifs)):
                spk_raw, mems[i] = lif(lin(x), mems[i])
                spk = spk_raw * (1.0 - fired[i])
                fired[i] = torch.clamp(fired[i] + spk, 0.0, 1.0)
                layer_spikes[i].append(spk.detach().cpu().numpy()[0])
                x = spk
            scores = scores + float(self.num_steps - t) * x

        stacked = [np.stack(s, axis=0).astype(np.uint8) for s in layer_spikes]
        return scores.detach().cpu().numpy()[0], stacked[0], stacked[-1]
