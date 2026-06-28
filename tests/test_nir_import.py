"""Tests for the NIR -> SNNV importer (src/snn_decomp/nir_import.py).

Skipped automatically when the optional `nir` package is not installed.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

nir = pytest.importorskip("nir")
from snn_decomp.nir_import import from_nir, nir_to_torch_module  # noqa: E402


def _lif(n, tau=0.02, vth=1.0, r=1.0):
    return nir.LIF(
        tau=np.full(n, tau), r=np.full(n, r), v_leak=np.zeros(n),
        v_threshold=np.full(n, vth), v_reset=np.zeros(n),
    )


def _toy_mlp(W1, W2, b1=None, b2=None, tau=0.02, vth=1.0):
    h, i = W1.shape
    o, _ = W2.shape
    b1 = np.zeros(h, np.float32) if b1 is None else b1
    b2 = np.zeros(o, np.float32) if b2 is None else b2
    nodes = {
        "in": nir.Input(input_type=np.array([i])),
        "fc1": nir.Affine(weight=W1, bias=b1), "lif1": _lif(h, tau, vth),
        "fc2": nir.Affine(weight=W2, bias=b2), "lif2": _lif(o, tau, vth),
        "out": nir.Output(output_type=np.array([o])),
    }
    edges = [("in", "fc1"), ("fc1", "lif1"), ("lif1", "fc2"), ("fc2", "lif2"), ("lif2", "out")]
    return nir.NIRGraph(nodes=nodes, edges=edges)


def test_from_nir_builds_container_with_correct_layers_and_params():
    W1 = np.random.randn(4, 3).astype(np.float32)
    W2 = np.random.randn(2, 4).astype(np.float32)
    dt, tau, vth = 1e-3, 0.02, 1.0
    c = from_nir(_toy_mlp(W1, W2, tau=tau, vth=vth), dt=dt, time_steps=8)

    linear = [i for i in c.layer_registry.values() if i["type"] == "Linear"]
    leaky = [i for i in c.layer_registry.values() if i["type"] == "Leaky"]
    assert len(linear) == 2 and len(leaky) == 2
    assert len(c.lif_indices) == 2

    beta_exp = 1.0 - dt / tau                       # forward-Euler discretisation
    for lyr in leaky:
        assert lyr["params"]["beta"] == pytest.approx(beta_exp, abs=1e-6)
        assert lyr["params"]["threshold"] == pytest.approx(vth)
        assert lyr["params"]["reset_mechanism"] == "subtract"

    # the (1-beta)*r input gain is folded into the FIRST linear's weights
    w_scale = (1.0 - beta_exp) * 1.0
    fc1 = linear[0]["params"]["weight"].cpu().numpy()
    assert np.allclose(fc1, w_scale * W1, atol=1e-5)


def test_imported_module_runs_forward():
    W1 = np.random.randn(5, 3).astype(np.float32)
    W2 = np.random.randn(2, 5).astype(np.float32)
    T = 6
    mod = nir_to_torch_module(_toy_mlp(W1, W2), dt=1e-3, num_steps=T)
    import torch
    spike_train = (torch.rand(1, 3, T) > 0.5).float()   # (B, in, T)
    scores = mod(spike_train)
    assert scores.shape == (1, 2)
    assert torch.isfinite(scores).all()


def test_nir_file_roundtrip(tmp_path):
    W1 = np.random.randn(4, 3).astype(np.float32)
    W2 = np.random.randn(2, 4).astype(np.float32)
    g = _toy_mlp(W1, W2)
    path = str(tmp_path / "toy.nir")
    nir.write(path, g)
    c = from_nir(path, dt=1e-3, time_steps=8)
    assert len(c.lif_indices) == 2


def test_conv2d_is_unsupported():
    nodes = {
        "in": nir.Input(input_type=np.array([1, 8, 8])),
        "conv": nir.Conv2d(input_shape=(8, 8), weight=np.random.randn(2, 1, 3, 3).astype(np.float32),
                           stride=1, padding=0, dilation=1, groups=1, bias=np.zeros(2, np.float32)),
        "lif": _lif(2),
        "out": nir.Output(output_type=np.array([2, 6, 6])),
    }
    edges = [("in", "conv"), ("conv", "lif"), ("lif", "out")]
    g = nir.NIRGraph(nodes=nodes, edges=edges, type_check=False)
    with pytest.raises(NotImplementedError):
        nir_to_torch_module(g, dt=1e-3, num_steps=8)


def test_branching_graph_is_unsupported():
    W = np.random.randn(2, 3).astype(np.float32)
    nodes = {
        "in": nir.Input(input_type=np.array([3])),
        "fcA": nir.Affine(weight=W, bias=np.zeros(2, np.float32)),
        "fcB": nir.Affine(weight=W, bias=np.zeros(2, np.float32)),
        "out": nir.Output(output_type=np.array([2])),
    }
    edges = [("in", "fcA"), ("in", "fcB"), ("fcA", "out"), ("fcB", "out")]  # branch at "in"
    g = nir.NIRGraph(nodes=nodes, edges=edges)
    with pytest.raises(NotImplementedError):
        nir_to_torch_module(g, dt=1e-3, num_steps=8)


def test_nonzero_v_leak_is_rejected():
    """A leaky-toward-nonzero LIF is a different ODE than SNNV's v_leak=0 model;
    it must be rejected, not silently imported with v_leak dropped."""
    W1 = np.random.randn(4, 3).astype(np.float32)
    W2 = np.random.randn(2, 4).astype(np.float32)
    g = _toy_mlp(W1, W2)
    g.nodes["lif1"] = nir.LIF(
        tau=np.full(4, 0.02), r=np.ones(4), v_leak=np.full(4, 0.3),  # non-zero leak
        v_threshold=np.ones(4), v_reset=np.zeros(4),
    )
    with pytest.raises(NotImplementedError, match="v_leak"):
        nir_to_torch_module(g, dt=1e-3, num_steps=8)


def test_non_f2f_encoding_is_rejected():
    """SNNV verifies only first-to-fire; from_nir must reject other encodings."""
    g = _toy_mlp(np.random.randn(4, 3).astype(np.float32),
                 np.random.randn(2, 4).astype(np.float32))
    with pytest.raises(NotImplementedError, match="first-to-fire"):
        from_nir(g, dt=1e-3, time_steps=8, encoding_scheme="rate-coding")
