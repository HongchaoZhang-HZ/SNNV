"""A NIR-imported network verifies through the PAPER LP verifier (not just legacy).

nir_to_torch_module produces a module with ._linears/._lifs/.simulate_with_patterns,
which is exactly what build_symbolic_relaxation_lp / verify_symbolic_sample consume.
This checks it runs end-to-end and that the LP bounds enclose the exact reachable
scores of the imported net.
"""
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "experiments"))

nir = pytest.importorskip("nir")
import torch  # noqa: E402
import ftf_mlp_benchmark as B  # noqa: E402
from snn_decomp.nir_import import nir_to_torch_module  # noqa: E402

IMG = np.array([0.8, 0.5, 0.2, 0.9, 0.1, 0.6], dtype=np.float64)
PIX = np.array([0, 1, 3])
T = 6


def _graph(seed=0, scale=5.0):
    rng = np.random.default_rng(seed)
    # tau/r chosen so the import gain w_scale=(dt/tau)*r = 1 (clean round-trip); scaled
    # weights make the net actually fire so verification is non-trivial.
    def lif(n):
        return nir.LIF(tau=np.full(n, 1e-3), r=np.full(n, 10.0), v_leak=np.zeros(n),
                       v_threshold=np.ones(n), v_reset=np.zeros(n))
    W1 = (rng.standard_normal((4, 6)) * scale).astype(np.float32)
    W2 = (rng.standard_normal((3, 4)) * scale).astype(np.float32)
    nodes = {
        "in": nir.Input(input_type=np.array([6])),
        "fc1": nir.Affine(weight=W1, bias=np.zeros(4, np.float32)), "lif1": lif(4),
        "fc2": nir.Affine(weight=W2, bias=np.zeros(3, np.float32)), "lif2": lif(3),
        "out": nir.Output(output_type=np.array([3])),
    }
    edges = [("in", "fc1"), ("fc1", "lif1"), ("lif1", "fc2"), ("fc2", "lif2"), ("lif2", "out")]
    return nir.NIRGraph(nodes=nodes, edges=edges)


def _exact_scores(model, img, indices, eps, num_steps):
    lb_x, ub_x = B.make_bounds(img, np.asarray(indices), eps)
    choices = {int(p): B.feasible_latencies(float(lb_x[p]), float(ub_x[p]), num_steps)
               for p in indices}
    base = B.latency_from_values(torch.from_numpy(img).float(), num_steps).numpy()
    out = []
    for combo in product(*[choices[int(p)] for p in indices]):
        lats = base.copy()
        for p, lat in zip(indices, combo):
            lats[int(p)] = lat
        out.append(model.simulate_with_patterns(B.spike_train_from_latencies(lats, num_steps))[0])
    return np.array(out, dtype=np.float64)


def test_nir_import_verifies_through_paper_verifier():
    model = nir_to_torch_module(_graph(), dt=1e-4, num_steps=T)
    r = B.verify_symbolic_sample(model, IMG, label=0, epsilon=0.05, k=3,
                                 num_steps=T, pixel_indices=PIX)
    assert np.isfinite(r["gap"]) and r["lb"] is not None and r["ub"] is not None


def test_nir_import_paper_lp_is_sound():
    model = nir_to_torch_module(_graph(seed=1), dt=1e-4, num_steps=T)
    res = B.build_symbolic_relaxation_lp(model, IMG, epsilon=0.1, k=3, num_steps=T,
                                         label=0, pixel_indices=PIX)
    lb, ub = np.asarray(res["lb"]), np.asarray(res["ub"])
    exact = _exact_scores(model, IMG, PIX, 0.1, T)
    assert exact.size and exact.max() > 0          # the imported net actually fires
    assert np.all(exact >= lb - 1e-6) and np.all(exact <= ub + 1e-6)
