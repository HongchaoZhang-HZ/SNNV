"""Import a Neuromorphic Intermediate Representation (NIR) graph into SNNV.

This bridges the open-neuromorphic ecosystem (snnTorch, Norse, Sinabs, Lava, ...)
to SNNV's first-to-fire (F2F) LIF verifier: a NIR ``.nir`` graph (or an in-memory
``nir.NIRGraph``) is converted to an snnTorch ``nn.Module`` with the same
structure/forward convention as ``experiments/ftf_mlp_benchmark.F2FMLP``, then
wrapped in an :class:`SNNContainer` ready for ``FTFStarRep`` / verification.

Verifiable scope. SNNV only verifies **first-to-fire (F2F) LIF** SNNs. This importer
brings in the *network* (linear weights + first-order LIF/IF neurons); SNNV then
applies its own F2F encode/decode. It does **not** turn a non-F2F model into an F2F
one: a NIR model trained for rate or current-based dynamics is outside SNNV's
verifiable type and is *not* soundly certified by importing it. We claim only the
F2F-LIF subset and leave the rest unsupported (rather than silently approximating).
``CubaLIF``/``LI`` (current-/2nd-order), ``Threshold``/``Scale``, ``Conv2d``,
``SumPool2d``, and branching/recurrent graphs raise :class:`NotImplementedError`.

Scope (MVP): feed-forward multilayer perceptrons — ``Input``, ``Affine``/``Linear``,
``LIF``/``IF``, ``Output``.

Discretization. NIR LIF is continuous-time (``tau, r, v_leak, v_threshold``).
SNNV is discrete: ``V[t] = beta*V[t-1] + (W s[t] + b) - V_th*s[t-1]``. With
forward-Euler step ``dt`` and ``v_leak = 0`` the continuous LIF
``tau dV/dt = -V + r*I`` discretises to ``V[t] = beta*V[t-1] + (1-beta)*r*I[t]``
with ``beta = 1 - dt/tau``. We fold the input scale ``(1-beta)*r`` into the
*preceding* linear layer's weight and bias, keeping ``threshold = v_threshold``
and a subtract reset (the convention SNNV's verifier and paper use). This matches
nirtorch's discretisation up to its weight/threshold rescaling, while producing
the clean scalar-``beta`` / ``threshold = 1`` layers SNNV expects.

Open semantic choices are documented in ``docs/superpowers/...`` and surfaced as
TODO/QUESTION comments; see the project report.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

try:  # nir is an optional dependency (extra: snnv[nir])
    import nir
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        "NIR import requires the 'nir' package. Install with: pip install nir "
        "(or `uv pip install nir`)."
    ) from exc

import snntorch as snn
from snntorch import surrogate

from .SNNContainter import SNNContainer

NIRSource = Union[str, "nir.NIRGraph"]


def _as_graph(source: NIRSource) -> "nir.NIRGraph":
    """Accept a path to a ``.nir`` file or an in-memory graph."""
    if isinstance(source, str):
        return nir.read(source)
    if isinstance(source, nir.NIRGraph):
        return source
    raise TypeError(f"expected a .nir path or nir.NIRGraph, got {type(source)!r}")


def _scalar(name: str, arr: Any, node_key: str, *, atol: float = 1e-6) -> float:
    """Collapse a per-neuron NIR parameter to a scalar, requiring (near-)uniformity.

    SNNV represents one beta / threshold per layer (``module.beta.item()``), so a
    heterogeneous NIR layer cannot be represented exactly. We take the mean and
    warn rather than crash; exact per-neuron support is a verifier extension.
    """
    a = np.asarray(arr, dtype=np.float64).ravel()
    if a.size == 0:
        raise ValueError(f"node {node_key!r}: empty {name}")
    spread = float(a.max() - a.min())
    if spread > atol:
        import warnings
        warnings.warn(
            f"node {node_key!r}: non-uniform {name} (spread={spread:.3g}); "
            f"using mean={a.mean():.4g}. SNNV uses one {name} per layer.",
            stacklevel=2,
        )
    return float(a.mean())


def _topo_chain(graph: "nir.NIRGraph") -> List[str]:
    """Return node keys along the single feed-forward path Input -> ... -> Output.

    Raises NotImplementedError on branching / merging (out-degree or in-degree > 1),
    which the MVP does not support.
    """
    succ: Dict[str, List[str]] = {k: [] for k in graph.nodes}
    indeg: Dict[str, int] = {k: 0 for k in graph.nodes}
    for src, dst in graph.edges:
        succ[src].append(dst)
        indeg[dst] += 1
    starts = [k for k in graph.nodes if indeg[k] == 0] or \
             [k for k, n in graph.nodes.items() if isinstance(n, nir.Input)]
    if len(starts) != 1:
        raise NotImplementedError(
            f"expected exactly one input/source node, found {starts!r}"
        )
    chain, cur, seen = [], starts[0], set()
    while cur is not None:
        if cur in seen:
            raise NotImplementedError("cyclic NIR graph is not supported")
        seen.add(cur)
        chain.append(cur)
        nxt = succ.get(cur, [])
        if len(nxt) > 1:
            raise NotImplementedError(
                f"node {cur!r} branches to {nxt!r}; only linear chains are supported"
            )
        cur = nxt[0] if nxt else None
    return chain


def _affine_params(node: Any, key: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (weight[out,in], bias[out]) for an Affine/Linear node."""
    w = np.asarray(node.weight, dtype=np.float64)
    if w.ndim != 2:
        raise NotImplementedError(f"node {key!r}: only 2-D (dense) weights supported")
    raw_bias = getattr(node, "bias", None)   # nir.Linear has no bias; Affine.bias may be None
    if raw_bias is None:
        b = np.zeros(w.shape[0], dtype=np.float64)
    else:
        b = np.asarray(raw_bias, dtype=np.float64)
        if np.ndim(b) == 0:
            b = np.zeros(w.shape[0], dtype=np.float64)
    return w, b.ravel()


def nir_to_torch_module(
    graph: "nir.NIRGraph",
    *,
    dt: float = 1e-4,
    num_steps: int = 25,
    reset_mechanism: str = "subtract",
) -> nn.Module:
    """Convert a feed-forward NIR MLP graph into an SNNV-consumable nn.Module.

    Each (Affine|Linear) -> (LIF|IF) pair becomes an ``nn.Linear`` followed by an
    ``snntorch.Leaky`` (see module docstring for the discretisation).
    """
    chain = _topo_chain(graph)
    linears: List[nn.Linear] = []
    lifs: List[snn.Leaky] = []
    pending_affine: Tuple[np.ndarray, np.ndarray] | None = None

    for key in chain:
        node = graph.nodes[key]
        if isinstance(node, (nir.Input, nir.Output)):
            continue
        if isinstance(node, nir.Flatten):
            continue  # F2F input is already flat; record as a no-op
        if isinstance(node, (nir.Affine, nir.Linear)):
            if pending_affine is not None:
                raise NotImplementedError(
                    "two linear layers in a row without a neuron between them"
                )
            pending_affine = _affine_params(node, key)
            continue
        if isinstance(node, (nir.LIF, nir.IF)):
            if pending_affine is None:
                raise NotImplementedError(
                    f"neuron {key!r} not preceded by a linear layer (unsupported)"
                )
            w, b = pending_affine
            pending_affine = None
            vth = _scalar("v_threshold", node.v_threshold, key)
            r = _scalar("r", getattr(node, "r", 1.0), key)
            if isinstance(node, nir.LIF):
                if abs(_scalar("v_leak", getattr(node, "v_leak", 0.0), key)) > 1e-6:
                    raise NotImplementedError(
                        f"node {key!r}: non-zero v_leak (SNNV verifies only v_leak=0 "
                        f"LIF; a leaky-toward-nonzero model is out of scope, not "
                        f"silently approximated)."
                    )
                tau = _scalar("tau", node.tau, key)
                beta = float(np.clip(1.0 - dt / tau, 0.0, 0.9999))
            else:  # IF: no leak -> beta = 1
                beta = 1.0
            w_scale = (1.0 - beta) * r if beta < 1.0 else r
            lin = nn.Linear(w.shape[1], w.shape[0])
            with torch.no_grad():
                lin.weight.copy_(torch.tensor(w_scale * w, dtype=torch.float32))
                lin.bias.copy_(torch.tensor(w_scale * b, dtype=torch.float32))
            leaky = snn.Leaky(
                beta=beta, threshold=vth,
                spike_grad=surrogate.fast_sigmoid(),
                reset_mechanism=reset_mechanism,
            )
            linears.append(lin)
            lifs.append(leaky)
            continue
        raise NotImplementedError(
            f"NIR node type {type(node).__name__!r} (key {key!r}) is not supported "
            f"by the MVP importer (supported: Input, Affine, Linear, LIF, IF, "
            f"Flatten, Output)."
        )

    if pending_affine is not None:
        raise NotImplementedError("trailing linear layer without a following neuron")
    if not linears:
        raise ValueError("no (Affine -> LIF) layers found in the NIR graph")
    return _ImportedF2FNet(linears, lifs, num_steps)


class _ImportedF2FNet(nn.Module):
    """Generic first-to-fire LIF MLP, structurally matching benchmark ``F2FMLP``.

    Submodules are stored in a single interleaved ``ModuleList`` so that
    ``named_modules`` yields ``Linear, Leaky, Linear, Leaky, ...`` in order, which
    is how :class:`SNNContainer` recovers the layer sequence.
    """

    def __init__(self, linears: List[nn.Linear], lifs: List[snn.Leaky], num_steps: int):
        super().__init__()
        # Register as fc1, lif1, fc2, lif2, ... (interleaved) exactly like the
        # benchmark F2FMLP, so SNNContainer recovers the layer order and the
        # paper verifier sees a familiar structure (no ModuleList wrapper node).
        self._linears: List[nn.Linear] = []
        self._lifs: List[snn.Leaky] = []
        for i, (lin, lif) in enumerate(zip(linears, lifs), start=1):
            setattr(self, f"fc{i}", lin)
            setattr(self, f"lif{i}", lif)
            self._linears.append(lin)
            self._lifs.append(lif)
        self.num_steps = num_steps
        self.num_classes = linears[-1].out_features

    def forward(self, spike_train: torch.Tensor) -> torch.Tensor:
        """F2F class scores from a spike train shaped (B, input_size, T)."""
        device = spike_train.device
        b = spike_train.shape[0]
        mems = [lif.init_leaky() for lif in self._lifs]
        fired = [torch.zeros(b, lin.out_features, device=device) for lin in self._linears]
        scores = torch.zeros(b, self.num_classes, device=device)
        for t in range(self.num_steps):
            x = spike_train[:, :, t]
            for i, (lin, lif) in enumerate(zip(self._linears, self._lifs)):
                spk_raw, mems[i] = lif(lin(x), mems[i])
                spk = spk_raw * (1.0 - fired[i])
                fired[i] = torch.clamp(fired[i] + spk, 0.0, 1.0)
                x = spk
            scores = scores + float(self.num_steps - t) * x
        return scores

    @torch.no_grad()
    def simulate_with_patterns(self, spike_train: torch.Tensor):
        """Exact F2F scores + (first-hidden, output) spike patterns for one sample.

        Matches benchmark ``F2FMLP.simulate_with_patterns`` so the imported network
        can be verified by the paper LP verifier (which reads ``_linears``/``_lifs``
        and calls this on the full-split path).
        """
        if spike_train.ndim == 2:
            spike_train = spike_train.unsqueeze(0)
        b = spike_train.shape[0]
        device = spike_train.device
        mems = [lif.init_leaky() for lif in self._lifs]
        fired = [torch.zeros(b, lin.out_features, device=device) for lin in self._linears]
        scores = torch.zeros(b, self.num_classes, device=device)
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


def from_nir(
    source: NIRSource,
    *,
    dt: float = 1e-4,
    time_steps: int = 25,
    encoding_scheme: str = "first-to-fire",
    reset_mechanism: str = "subtract",
) -> SNNContainer:
    """Import a NIR graph (path or ``nir.NIRGraph``) as an SNNV ``SNNContainer``.

    Parameters
    ----------
    source : str | nir.NIRGraph
        Path to a ``.nir`` file or an in-memory graph.
    dt : float
        Forward-Euler time step used to discretise continuous LIF (``beta = 1 - dt/tau``).
        NIR does not fix a simulation step, so set ``dt`` to the source framework's step
        to reproduce the original F2F model; the default ``1e-4`` matches snnTorch's NIR
        convention (so a snnTorch-exported F2F model round-trips). Smaller ``dt`` gives
        ``beta`` closer to 1 (less leaky).
    time_steps : int
        F2F time horizon ``T`` for verification (also not specified by NIR).
    encoding_scheme : str
        Must be ``"first-to-fire"`` — the only scheme SNNV verifies. Any other
        value is rejected (rate/other encodings are out of scope, left unchecked).
    reset_mechanism : str
        ``"subtract"`` (SNNV/paper default) or ``"zero"``.
    """
    if encoding_scheme != "first-to-fire":
        raise NotImplementedError(
            f"SNNV verifies only first-to-fire networks; got "
            f"encoding_scheme={encoding_scheme!r} (out of scope, not approximated)."
        )
    graph = _as_graph(source)
    module = nir_to_torch_module(
        graph, dt=dt, num_steps=time_steps, reset_mechanism=reset_mechanism
    )
    module.eval()
    return SNNContainer(module, encoding_scheme=encoding_scheme, time_steps=time_steps)
