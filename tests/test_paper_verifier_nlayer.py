"""Soundness tests for the generalized paper verifier (N layers + per-layer beta).

The 2-layer single-beta path is pinned by test_paper_verifier_regression. Here we
check the NEW capability: the symbolic LP bounds must ENCLOSE the exact reachable
class scores (obtained by full latency enumeration) for a 3-layer net with a
different beta/threshold per layer, and per-layer beta must actually be used.
"""
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "experiments"))

torch = pytest.importorskip("torch")
import ftf_mlp_benchmark as B  # noqa: E402

IMG = np.array([0.8, 0.5, 0.2, 0.9, 0.1, 0.6], dtype=np.float64)
PIX = np.array([0, 1, 3])
T = 6


def _exact_reachable_scores(model, img, indices, eps, num_steps):
    """All class-score vectors over the feasible latency combinations of the box."""
    lb_x, ub_x = B.make_bounds(img, np.asarray(indices), eps)
    choices = {int(p): B.feasible_latencies(float(lb_x[p]), float(ub_x[p]), num_steps)
               for p in indices}
    base = B.latency_from_values(torch.from_numpy(img).float(), num_steps).numpy()
    out = []
    for combo in product(*[choices[int(p)] for p in indices]):
        lats = base.copy()
        for p, lat in zip(indices, combo):
            lats[int(p)] = lat
        st = B.spike_train_from_latencies(lats, num_steps)
        out.append(model.simulate_with_patterns(st)[0])
    return np.array(out, dtype=np.float64)


def test_nlayer_per_layer_beta_lp_is_sound():
    torch.manual_seed(11)
    model = B.F2FMLP(input_size=6, hidden_sizes=[5, 4], num_classes=3,
                     beta=[0.9, 0.85, 0.8], threshold=[1.0, 1.0, 0.9], num_steps=T)
    model.eval()
    assert len(model._lifs) == 3                      # genuinely 3 LIF layers
    assert [round(float(l.beta), 2) for l in model._lifs] == [0.9, 0.85, 0.8]

    res = B.build_symbolic_relaxation_lp(model, IMG, epsilon=0.1, k=3, num_steps=T,
                                         label=0, pixel_indices=PIX)
    lb, ub = np.asarray(res["lb"]), np.asarray(res["ub"])
    assert np.all(lb <= ub + 1e-9)

    exact = _exact_reachable_scores(model, IMG, PIX, 0.1, T)
    # SOUND: every exact reachable score lies within the LP enclosure.
    assert np.all(exact >= lb - 1e-6), f"LP lower bound unsound\n{exact.min(0)}\n{lb}"
    assert np.all(exact <= ub + 1e-6), f"LP upper bound unsound\n{exact.max(0)}\n{ub}"


def _accumulation_model(beta_out):
    """2->2->2 net where each output needs TWO hidden spikes summed to cross theta,
    so the output-layer decay beta_out determines whether it fires."""
    m = B.F2FMLP(input_size=2, hidden_size=2, num_classes=2,
                 beta=[0.9, beta_out], threshold=1.0, num_steps=T)
    with torch.no_grad():
        m.fc1.weight.copy_(torch.tensor([[5.0, 0.0], [0.0, 5.0]]))  # hidden i fires from input i
        m.fc1.bias.zero_()
        m.fc2.weight.copy_(torch.full((2, 2), 0.6))   # single hidden spike (0.6) < theta=1
        m.fc2.bias.zero_()
    m.eval()
    return m


def test_per_layer_beta_used():
    """Per-layer beta must change the exact F2F output (the verifier's full-split path).

    Accumulation regime: a single hidden spike (0.6) is sub-threshold; two summed with
    the output decay cross theta only for large beta_out:
      beta_out=0.9: 0.6 + 0.9*0.6 = 1.14 >= 1  -> output fires (score 4)
      beta_out=0.4: 0.6 + 0.4*0.6 = 0.84 < 1   -> output never fires (score 0)
    """
    img = np.array([0.9, 0.7], dtype=np.float64)        # inputs fire at t=1, t=2
    lats = B.latency_from_values(torch.from_numpy(img).float(), T).numpy()
    st = B.spike_train_from_latencies(lats, T)
    s_hi = _accumulation_model(0.9).simulate_with_patterns(st)[0]
    s_lo = _accumulation_model(0.4).simulate_with_patterns(st)[0]
    assert s_hi[0] > 0 and s_lo[0] == 0, f"expected beta-dependent firing, got {s_hi}, {s_lo}"
    assert not np.allclose(s_hi, s_lo), "per-layer beta not used"


def test_nlayer_verify_runs_end_to_end():
    torch.manual_seed(5)
    model = B.F2FMLP(input_size=6, hidden_sizes=[5, 4], num_classes=3,
                     beta=[0.9, 0.85, 0.8], threshold=1.0, num_steps=T)
    model.eval()
    r = B.verify_symbolic_sample(model, IMG, label=0, epsilon=0.05, k=3,
                                 num_steps=T, pixel_indices=PIX)
    assert np.isfinite(r["gap"])
    assert r["lb"] is not None and r["ub"] is not None
