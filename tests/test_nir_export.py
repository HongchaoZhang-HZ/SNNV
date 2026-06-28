"""Tests for the SNNV -> NIR exporter (src/snn_decomp/nir_export.py).

Skipped automatically when the optional `nir` package is not installed.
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

from snn_decomp.nir_export import to_nir, write_nir  # noqa: E402
from snn_decomp.nir_import import from_nir  # noqa: E402


def _model(beta=0.9, vth=1.0):
    return nn.Sequential(
        nn.Linear(3, 4), snn.Leaky(beta=beta, threshold=vth),
        nn.Linear(4, 2), snn.Leaky(beta=beta, threshold=vth),
    )


def test_to_nir_structure_and_lif_fields():
    dt, beta, vth = 1e-4, 0.9, 1.0
    g = to_nir(_model(beta, vth), dt=dt, time_steps=25)

    types = {k: type(v).__name__ for k, v in g.nodes.items()}
    assert types == {"input": "Input", "fc1": "Affine", "lif1": "LIF",
                     "fc2": "Affine", "lif2": "LIF", "output": "Output"}
    lif = g.nodes["lif1"]
    assert np.allclose(np.unique(lif.tau), dt / (1 - beta))
    assert np.allclose(np.unique(lif.r), 1 / (1 - beta))
    assert np.allclose(np.unique(lif.v_leak), 0.0)
    assert np.allclose(np.unique(lif.v_threshold), vth)
    assert np.allclose(np.unique(lif.v_reset), 0.0)
    assert g.metadata["encoding_scheme"] == "first-to-fire"
    assert g.metadata["single_spike"] is True
    assert g.metadata["time_steps"] == 25


def test_file_roundtrip_preserves_metadata(tmp_path):
    path = str(tmp_path / "m.nir")
    write_nir(_model(), path, dt=1e-4, time_steps=10)
    g = nir.read(path)
    assert set(g.nodes) == {"input", "fc1", "lif1", "fc2", "lif2", "output"}
    assert g.metadata["encoding_scheme"] == "first-to-fire"


def test_export_then_import_is_identity():
    """to_nir followed by from_nir (same dt) reproduces beta, threshold, and weights."""
    dt, beta, vth = 1e-4, 0.9, 1.0
    model = _model(beta, vth)
    W1 = model[0].weight.detach().numpy().copy()
    g = to_nir(model, dt=dt)
    c = from_nir(g, dt=dt, time_steps=8)

    leaky = [i for i in c.layer_registry.values() if i["type"] == "Leaky"]
    linear = [i for i in c.layer_registry.values() if i["type"] == "Linear"]
    assert len(leaky) == 2 and len(linear) == 2
    for lyr in leaky:
        assert lyr["params"]["beta"] == pytest.approx(beta, abs=1e-6)
        assert lyr["params"]["threshold"] == pytest.approx(vth, abs=1e-6)
    # r = 1/(1-beta) makes the import w_scale exactly 1 -> weights unchanged
    fc1 = linear[0]["params"]["weight"].cpu().numpy()
    assert np.allclose(fc1, W1, atol=1e-5)


def test_if_neuron_exports_as_nir_if():
    model = nn.Sequential(nn.Linear(3, 2), snn.Leaky(beta=1.0, threshold=1.0))
    g = to_nir(model, dt=1e-4)
    assert type(g.nodes["lif1"]).__name__ == "IF"


def test_conv_export_is_unsupported():
    model = nn.Sequential(nn.Conv2d(1, 2, 3), snn.Leaky(beta=0.9))
    with pytest.raises(NotImplementedError):
        to_nir(model, dt=1e-4)
