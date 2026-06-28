"""Regression guard for the paper LP verifier (ftf_mlp_benchmark).

Pins the verifier's output on fixed 2-layer cases so the N-layer / per-layer-beta
generalization cannot silently change published results. These numbers were captured
from the verifier BEFORE the generalization; the generalized verifier must reproduce
them exactly on the 2-layer single-beta path.

Covers both the symbolic LP (depth 0) and the adaptive split path (depth > 0).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "experiments"))

torch = pytest.importorskip("torch")
import ftf_mlp_benchmark as B  # noqa: E402

IMG = np.array([0.8, 0.5, 0.2, 0.9, 0.1, 0.6], dtype=np.float64)
PIX = np.array([0, 1, 3])


def _model():
    torch.manual_seed(7)
    np.random.seed(7)
    m = B.F2FMLP(input_size=6, hidden_size=4, num_classes=3,
                 beta=0.9, threshold=1.0, num_steps=6)
    m.eval()
    return m


def test_paper_verifier_depth0_certified():
    r = B.verify_symbolic_sample(_model(), IMG, label=0, epsilon=0.1, k=3,
                                 num_steps=6, pixel_indices=PIX)
    assert r["certified"] is True
    assert r["depth_reached"] == 0 and r["n_cases"] == 1
    assert r["gap"] == pytest.approx(0.207312, abs=1e-4)
    assert np.allclose(r["lb"], [0.207312, 0.0, 0.0], atol=1e-4)
    assert np.allclose(r["ub"], [2.0, 0.0, 0.0], atol=1e-4)


def test_paper_verifier_split_path_not_certified():
    r = B.verify_symbolic_sample(_model(), IMG, label=1, epsilon=0.15, k=3,
                                 num_steps=6, pixel_indices=PIX)
    assert r["certified"] is False
    assert r["depth_reached"] == 3 and r["n_cases"] == 12
    assert r["gap"] == pytest.approx(-1.0, abs=1e-6)
    assert np.allclose(r["lb"], [1.0, 0.0, 0.0], atol=1e-4)
    assert np.allclose(r["ub"], [1.0, 0.0, 0.0], atol=1e-4)
