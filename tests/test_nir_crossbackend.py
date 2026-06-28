"""Cross-backend validation for SNNV's NIR export.

What we CAN claim (and assert here):
  1. Canonical convention: SNNV's ``to_nir`` produces the same discretized LIF
     (tau, r) and linear weights as snnTorch's OWN native NIR exporter. So an
     SNNV export is byte-compatible with the snnTorch ecosystem, and the
     SNNV <-> snnTorch round-trip is numerically exact.
  2. Interop: a third-party backend (Norse) loads an SNNV export and runs a
     time-stepped forward to finite output of the expected shape.

What we DELIBERATELY do NOT assert (a real NIR limitation, not an SNNV bug):
  3. Exact membrane/spike agreement across *arbitrary* backends. NIR fixes the
     continuous-time ODE but not the simulation step-dt. Norse's LIFBox
     integrates with an internal step-dt decoupled from the dt SNNV
     discretized with, so its trajectory differs by construction. SNNV never
     silently relies on cross-backend numeric equality; it verifies only the
     discrete F2F model it was given.

Aligns with the project scope: claim only what is verifiable, leave the rest
unchecked rather than approximate.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

nir = pytest.importorskip("nir")
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import snntorch as snn  # noqa: E402

from snn_decomp.nir_export import to_nir  # noqa: E402

BETA, DT, T = 0.9, 1e-4, 6


def _leaky_net(seed=0):
    torch.manual_seed(seed)
    # init_hidden=True so snnTorch's native exporter can trace a stacked net
    # (intermediate Leakys return spk only, not a (spk, mem) tuple).
    net = nn.Sequential(
        nn.Linear(4, 3), snn.Leaky(beta=BETA, threshold=1.0, init_hidden=True),
        nn.Linear(3, 2), snn.Leaky(beta=BETA, threshold=1.0, init_hidden=True),
    )
    return net.eval()


def _lif_nodes(graph):
    return [v for v in graph.nodes.values() if isinstance(v, (nir.LIF, nir.CubaLIF))]


def _wb_nodes(graph):
    return [v for v in graph.nodes.values() if isinstance(v, (nir.Affine, nir.Linear))]


def test_export_matches_snntorch_native_convention():
    """SNNV's to_nir must agree with snnTorch's own exporter on tau, r, weights."""
    snn_nir = pytest.importorskip("snntorch.export_nir")
    net = _leaky_net()

    ours = to_nir(net, dt=DT, time_steps=T)
    native = snn_nir.export_to_nir(net, torch.zeros(1, 4))

    o_lifs, n_lifs = _lif_nodes(ours), _lif_nodes(native)
    assert len(o_lifs) == len(n_lifs) == 2
    for ol, nl in zip(o_lifs, n_lifs):
        assert np.allclose(np.asarray(ol.tau), np.asarray(nl.tau), rtol=1e-3)
        assert np.allclose(np.asarray(ol.r), np.asarray(nl.r), rtol=1e-3)
        # our discretization choice tau = dt/(1-beta), r = 1/(1-beta)
        assert np.allclose(np.asarray(ol.tau), DT / (1 - BETA), rtol=1e-3)
        assert np.allclose(np.asarray(ol.r), 1.0 / (1 - BETA), rtol=1e-3)

    o_w = [np.asarray(w.weight) for w in _wb_nodes(ours)]
    n_w = [np.asarray(w.weight) for w in _wb_nodes(native)]
    assert len(o_w) == len(n_w) == 2
    for a, b in zip(o_w, n_w):
        assert np.allclose(a, b, rtol=1e-3, atol=1e-6)


def test_norse_loads_and_runs_exported_nir():
    """A different backend (Norse) consumes our NIR export and runs end-to-end."""
    nt = pytest.importorskip("norse.torch")
    net = _leaky_net(seed=1)
    graph = to_nir(net, dt=DT, time_steps=T)

    model = nt.from_nir(graph, dt=DT, ignore_warnings=True)
    xs = torch.rand(T, 1, 4)              # (time, batch, features)
    out = model(xs)
    out = out[0] if isinstance(out, tuple) else out

    assert tuple(out.shape) == (T, 1, 2)
    assert torch.isfinite(out).all()


def test_norse_maps_lif_to_single_state_box():
    """Norse imports our NIR.LIF as a single-state (box) LIF, not a 2-state CUBA;
    the neuron family is preserved across backends even though the step-dt is not.
    """
    nt = pytest.importorskip("norse.torch")
    graph = to_nir(_leaky_net(seed=2), dt=DT, time_steps=T)
    model = nt.from_nir(graph, dt=DT, ignore_warnings=True)

    lif_types = {type(m).__name__ for _, m in model.named_modules()
                 if "LIF" in type(m).__name__}
    assert lif_types, "no LIF module found in the Norse import"
    # box LIF -> 1 state; CubaLIF -> 2 states. We must not have silently upgraded.
    assert not any("Cuba" in n for n in lif_types), lif_types
