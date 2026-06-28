"""Export a SNNV first-to-fire (F2F) LIF model to a NIR graph (SNNV -> NIR).

This is the reverse of :mod:`snn_decomp.nir_import`. It emits the *network* —
``nn.Linear`` -> ``nir.Affine`` and ``snntorch.Leaky`` (our F2F LIF) -> ``nir.LIF``
with ``tau = dt/(1-beta)``, ``r = 1/(1-beta)`` (so the input gain is 1), ``v_leak = 0``,
``v_threshold = theta``, ``v_reset = 0`` — the exact inverse of the import mapping, so
``to_nir`` followed by ``from_nir`` (same ``dt``) reproduces the model.

Scope / honesty. NIR is a *model*-exchange format. It has **no vocabulary** for the
parts that make SNNV first-to-fire: the latency input encoding, the first-spike
score decoding, and the single-spike (has-fired) rule. Those are recorded only in
the graph's free-form ``metadata`` (``encoding="first-to-fire"`` etc.) — a generic
NIR backend will ignore them and run the model as an ordinary (multi-spike) LIF
network. The exported file is therefore a faithful *network*, not a faithful F2F
*system*; a consumer must re-impose the F2F protocol to match SNNV's semantics.
Verification results (star sets, reachable bounds, certificates) are not models and
are not exportable to NIR.

Supported: feed-forward MLPs of ``nn.Linear`` + ``snntorch.Leaky`` (beta<1 -> ``LIF``,
beta==1 -> ``IF``). Conv/pool and 2nd-order neurons (``Synaptic``/``Alpha``) raise
:class:`NotImplementedError` (outside SNNV's verifiable F2F-LIF type).
"""
from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np
import torch.nn as nn

try:  # nir is an optional dependency (extra: snnv[nir])
    import nir
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "NIR export requires the 'nir' package. Install with: pip install nir."
    ) from exc

import snntorch as snn


def _as_module(model: Any) -> nn.Module:
    """Accept an nn.Module or an SNNContainer (use its wrapped .model)."""
    inner = getattr(model, "model", None)
    if isinstance(inner, nn.Module):
        return inner
    if isinstance(model, nn.Module):
        return model
    raise TypeError(f"expected an nn.Module or SNNContainer, got {type(model)!r}")


def _scalar(t: Any) -> float:
    """Collapse a (possibly per-neuron) Leaky parameter to a scalar (SNNV uses one/layer)."""
    a = t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
    return float(np.asarray(a, dtype=np.float64).ravel().mean())


def _ordered_pairs(model: nn.Module) -> List[Tuple[nn.Linear, snn.Leaky]]:
    """Ordered (Linear, Leaky) pairs from the module, matching the F2FMLP structure."""
    pairs: List[Tuple[nn.Linear, snn.Leaky]] = []
    pending: nn.Linear | None = None
    for _, m in model.named_modules():
        if isinstance(m, (snn.Synaptic, getattr(snn, "Alpha", ()))):
            raise NotImplementedError(
                f"{type(m).__name__} is a 2nd-order neuron, outside SNNV's F2F-LIF type"
            )
        if isinstance(m, nn.Conv2d):
            raise NotImplementedError(
                "Conv2d export is not supported yet (F2F-CNN export is future work)"
            )
        if isinstance(m, nn.Linear):
            if pending is not None:
                raise NotImplementedError("two linear layers without a neuron between them")
            pending = m
        elif isinstance(m, snn.Leaky):
            if pending is None:
                raise NotImplementedError("a Leaky neuron without a preceding linear layer")
            pairs.append((pending, m))
            pending = None
    if pending is not None:
        raise NotImplementedError("trailing linear layer without a following neuron")
    if not pairs:
        raise ValueError("no (Linear -> Leaky) layers found to export")
    return pairs


def to_nir(model: Any, *, dt: float = 1e-4, time_steps: int | None = None,
           reset_mechanism: str = "subtract") -> "nir.NIRGraph":
    """Export a SNNV F2F LIF model (nn.Module or SNNContainer) to a ``nir.NIRGraph``.

    Parameters
    ----------
    model : nn.Module | SNNContainer
        A feed-forward F2F MLP (nn.Linear + snntorch.Leaky), e.g. a benchmark
        ``F2FMLP`` or an imported network.
    dt : float
        Time step used for ``tau = dt/(1-beta)`` (inverse of the import discretisation).
        Use the same ``dt`` on import to round-trip exactly. Default 1e-4 (snnTorch convention).
    time_steps : int, optional
        F2F horizon ``T`` to record in metadata (NIR itself has no horizon).
    reset_mechanism : str
        Recorded in metadata; NIR LIF always uses ``v_reset`` (here 0). Under F2F's
        single-spike rule this is equivalent to SNNV's subtract reset.
    """
    module = _as_module(model)
    pairs = _ordered_pairs(module)

    nodes: dict[str, Any] = {"input": nir.Input(input_type=np.array([pairs[0][0].in_features]))}
    edges: List[Tuple[str, str]] = []
    prev = "input"
    for i, (lin, lif) in enumerate(pairs, start=1):
        w = lin.weight.detach().cpu().numpy().astype(np.float64)              # (out, in)
        b = (lin.bias.detach().cpu().numpy().astype(np.float64)
             if lin.bias is not None else np.zeros(w.shape[0], dtype=np.float64))
        out = w.shape[0]
        fc, nl = f"fc{i}", f"lif{i}"
        nodes[fc] = nir.Affine(weight=w, bias=b)
        beta, theta = _scalar(lif.beta), _scalar(lif.threshold)
        if beta >= 1.0 - 1e-9:                                                # no leak -> IF
            nodes[nl] = nir.IF(r=np.ones(out), v_threshold=np.full(out, theta),
                               v_reset=np.zeros(out))
        else:
            tau, r = dt / (1.0 - beta), 1.0 / (1.0 - beta)
            nodes[nl] = nir.LIF(tau=np.full(out, tau), r=np.full(out, r),
                                v_leak=np.zeros(out), v_threshold=np.full(out, theta),
                                v_reset=np.zeros(out))
        edges += [(prev, fc), (fc, nl)]
        prev = nl
    nodes["output"] = nir.Output(output_type=np.array([pairs[-1][0].out_features]))
    edges.append((prev, "output"))

    graph = nir.NIRGraph(nodes=nodes, edges=edges)
    # Metadata mirrors SNNV's own vocabulary (SNNContainer: encoding_scheme, time_steps,
    # reset_mechanism) and cites the exact F2F conventions from ftf_mlp_benchmark, so the
    # tag round-trips back into SNNV unchanged. NIR has no node for any of these.
    graph.metadata = {
        "framework": "SNNV",
        "encoding_scheme": "first-to-fire",
        "latency": "t = round((T-1)*(1-x)); x<=0 -> silent",  # ftf_mlp_benchmark.latency_from_values
        "decode": "score y_c = sum_t (T-t)*s_c[t]",           # first finite spike -> y_c = T-t
        "single_spike": True,
        "reset_mechanism": reset_mechanism,
        "dt": float(dt),
        "beta_formula": "beta = 1 - dt/tau",
        "note": "NIR carries the network only; the F2F encode/decode/single-spike are SNNV "
                "conventions (not NIR primitives) and must be re-imposed to reproduce semantics.",
    }
    if time_steps is not None:
        graph.metadata["time_steps"] = int(time_steps)
    return graph


def write_nir(model: Any, path: str, **kwargs: Any) -> "nir.NIRGraph":
    """Export ``model`` and write it to a ``.nir`` file; returns the graph."""
    graph = to_nir(model, **kwargs)
    nir.write(path, graph)
    return graph
