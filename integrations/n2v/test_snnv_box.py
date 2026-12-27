"""Offline tests for the candidate N2V ``Box`` adapter.

Run from the repository root with ``snnv``, ``n2v`` and ``torch`` importable::

    python -m pytest integrations/n2v/test_snnv_box.py

Nothing is downloaded and nothing is trained.  The imports below are plain, so
a missing or broken dependency fails this explicitly invoked module instead of
silently skipping it.  Only adapter behaviour is asserted: no test reads
``certified`` as evidence that an (untrained) prediction is correct.
"""

from __future__ import annotations

import types

import numpy as np
import pytest
import torch
from n2v.sets import Box

import snnv
from integrations.n2v import snnv_box
from snnv.encoding import make_bounds

IMG = np.array([0.8, 0.5, 0.2, 0.9, 0.1, 0.6], dtype=np.float64)
PIX = np.array([0, 1, 3])
EPS = 0.1


def _model():
    """A small untrained F2F MLP, seeded without touching the global RNG."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        m = snnv.F2FMLP(input_size=6, hidden_size=4, num_classes=3,
                        beta=0.9, threshold=1.0, num_steps=6)
    m.eval()
    return m


def _silent_model():
    """A 2-2-2 F2F MLP with every weight and bias zeroed, so it never fires."""
    with torch.random.fork_rng(devices=[]):
        m = snnv.F2FMLP(2, 2, 2, num_steps=3)
    with torch.no_grad():
        for lin in m._linears:
            lin.weight.zero_()
            lin.bias.zero_()
    m.eval()
    return m


# ── input_box ────────────────────────────────────────────────────────────────

def test_input_box_is_make_bounds_as_float64_columns():
    box = snnv_box.input_box(IMG, PIX, EPS)
    lb, ub = make_bounds(IMG, PIX, EPS)

    assert isinstance(box, Box)
    assert box.lb.shape == (6, 1) and box.ub.shape == (6, 1)
    assert box.lb.dtype == np.float64 and box.ub.dtype == np.float64
    assert np.array_equal(box.lb, lb.reshape(-1, 1))
    assert np.array_equal(box.ub, ub.reshape(-1, 1))
    # Unperturbed pixels stay pinned to the nominal value.
    for i in (2, 4, 5):
        assert box.lb[i, 0] == IMG[i] == box.ub[i, 0]


def test_input_box_clips_to_unit_interval():
    box = snnv_box.input_box(IMG, [0, 3, 4], 0.5)
    assert box.ub[0, 0] == 1.0 and box.ub[3, 0] == 1.0  # 1.3 / 1.4 clipped
    assert box.lb[4, 0] == 0.0                          # -0.4 clipped
    assert box.lb[0, 0] == 0.8 - 0.5                    # untouched below 1


def test_input_box_is_insensitive_to_index_order():
    forward = snnv_box.input_box(IMG, [0, 1, 3], EPS)
    shuffled = snnv_box.input_box(IMG, [3, 1, 0], EPS)
    assert np.array_equal(forward.lb, shuffled.lb)
    assert np.array_equal(forward.ub, shuffled.ub)


def test_input_box_keeps_float32_endpoint_semantics():
    img32 = IMG.astype(np.float32)
    box32 = snnv_box.input_box(img32, PIX, EPS)
    lb32, ub32 = make_bounds(img32, np.asarray(PIX), EPS)
    assert lb32.dtype == np.float32 and ub32.dtype == np.float32
    assert np.array_equal(box32.lb, lb32.astype(np.float64).reshape(-1, 1))
    assert np.array_equal(box32.ub, ub32.astype(np.float64).reshape(-1, 1))

    # Single precision in, single-precision endpoints out (widened exactly) ...
    endpoints32 = np.concatenate([box32.lb, box32.ub])
    assert np.all(endpoints32.astype(np.float32).astype(np.float64) == endpoints32)
    # ... while the float64 image keeps double-precision endpoints that are not
    # float32 values, so the two dtypes really do give different domains.
    box64 = snnv_box.input_box(IMG, PIX, EPS)
    endpoints64 = np.concatenate([box64.lb, box64.ub])
    assert not np.all(endpoints64.astype(np.float32).astype(np.float64) == endpoints64)
    assert not np.array_equal(box32.lb, box64.lb)


@pytest.mark.parametrize("image, indices, epsilon", [
    (IMG, PIX, -0.1),                      # negative radius
    (IMG, PIX, float("inf")),              # non-finite radius
    (IMG, PIX, float("nan")),              # non-finite radius
    (np.zeros(0), [], 0.1),                # empty image
    (IMG, [1, 1], 0.1),                    # repeated pixel
    (IMG, [6], 0.1),                       # index out of range
    (IMG, [-1], 0.1),                      # negative index
    (np.array([0.5, 1.5]), [0], 0.1),      # image outside [0, 1]
    (np.array([0.5, np.nan]), [0], 0.1),   # non-finite pixel
])
def test_input_box_rejects_invalid_inputs(image, indices, epsilon):
    with pytest.raises((ValueError, TypeError)):
        snnv_box.input_box(image, indices, epsilon)


def test_input_box_rejects_boolean_mask_as_indices():
    with pytest.raises(TypeError):
        snnv_box.input_box(IMG, np.array([True, False, True, False, False, False]), EPS)


# ── verify_box ───────────────────────────────────────────────────────────────

def test_verify_box_delegates_to_snnv_verify():
    model = _model()
    box = snnv_box.input_box(IMG, PIX, EPS)
    adapted = snnv_box.verify_box(model, box, image=IMG, pixel_indices=PIX, epsilon=EPS)
    direct = snnv.verify(model, IMG, PIX, EPS)

    assert adapted["prediction"] == direct["prediction"]
    assert adapted["certified"] == direct["certified"]
    assert adapted["gap"] == pytest.approx(direct["gap"], abs=1e-9)
    assert adapted["depth_reached"] == direct["depth_reached"]
    assert adapted["pixel_indices"] == direct["pixel_indices"] == [0, 1, 3]
    assert adapted["num_steps"] == 6
    # Nothing is added or reinterpreted on the way back.
    assert set(adapted) == set(direct)
    assert "true_label" not in adapted and "correct" not in adapted


def test_verify_box_on_silent_model_reports_zero_gap_and_shifted_center():
    image = np.array([0.0, 0.8])
    box = snnv_box.input_box(image, [0], 0.1)
    result = snnv_box.verify_box(_silent_model(), box, image=image,
                                 pixel_indices=[0], epsilon=0.1, true_label=0)
    assert result["gap"] == 0.0
    assert not result["certified"]        # gap <= 0 stays unknown, never certified
    assert result["correct"]              # correctness is reported, not certified
    # The clipped box center is not the nominal image: [0, 0.1] has center 0.05.
    assert box.center[0, 0] == 0.05 and box.center[0, 0] != image[0]


def test_verify_box_keeps_caller_index_order_and_optional_true_label():
    model = _model()
    order = [3, 1, 0]
    box = snnv_box.input_box(IMG, order, EPS)
    result = snnv_box.verify_box(model, box, image=IMG, pixel_indices=order,
                                 epsilon=EPS, true_label=2)
    assert result["pixel_indices"] == order           # order preserved, not sorted
    assert result["true_label"] == 2
    assert result["correct"] == (result["prediction"] == 2)


def test_verify_box_rejects_one_ulp_change():
    model = _model()
    box = snnv_box.input_box(IMG, PIX, EPS)
    ub = box.ub.copy()
    ub[1, 0] = np.nextafter(ub[1, 0], 2.0)           # one ULP wider
    with pytest.raises(ValueError, match=r"box\.ub\[1\]"):
        snnv_box.verify_box(model, Box(box.lb.copy(), ub),
                            image=IMG, pixel_indices=PIX, epsilon=EPS)


def test_verify_box_rejects_shrunk_widened_and_wrong_triples():
    model = _model()
    box = snnv_box.input_box(IMG, PIX, EPS)

    shrunk_lb = box.lb.copy()
    shrunk_lb[0, 0] += 0.01
    with pytest.raises(ValueError, match=r"box\.lb\[0\]"):
        snnv_box.verify_box(model, Box(shrunk_lb, box.ub.copy()),
                            image=IMG, pixel_indices=PIX, epsilon=EPS)

    # A box built for a different radius / different pixels is not accepted.
    with pytest.raises(ValueError):
        snnv_box.verify_box(model, box, image=IMG, pixel_indices=PIX, epsilon=0.2)
    with pytest.raises(ValueError):
        snnv_box.verify_box(model, box, image=IMG, pixel_indices=[0, 1, 2], epsilon=EPS)
    with pytest.raises(ValueError):
        snnv_box.verify_box(model, box, image=IMG * 0.5, pixel_indices=PIX, epsilon=EPS)


def test_verify_box_rejects_wrong_shape_and_wrong_set_type():
    model = _model()
    small = snnv_box.input_box(IMG[:5], [0, 1, 3], EPS)
    with pytest.raises(ValueError, match="rows"):
        snnv_box.verify_box(model, small, image=IMG, pixel_indices=PIX, epsilon=EPS)

    box = snnv_box.input_box(IMG, PIX, EPS)
    look_alike = types.SimpleNamespace(lb=box.lb.copy(), ub=box.ub.copy())
    with pytest.raises(TypeError, match="n2v.sets.Box"):
        snnv_box.verify_box(model, look_alike, image=IMG, pixel_indices=PIX, epsilon=EPS)

    class StarLikeBox(Box):  # a subclass may mean something else entirely
        pass

    with pytest.raises(TypeError, match="n2v.sets.Box"):
        snnv_box.verify_box(model, StarLikeBox(box.lb.copy(), box.ub.copy()),
                            image=IMG, pixel_indices=PIX, epsilon=EPS)


def test_verify_box_requires_explicit_domain_and_forwards_no_extra_keywords():
    model = _model()
    box = snnv_box.input_box(IMG, PIX, EPS)
    with pytest.raises(TypeError):  # image/pixel_indices/epsilon are required ...
        snnv_box.verify_box(model, box)
    with pytest.raises(TypeError):  # ... and keyword-only, never positional
        snnv_box.verify_box(model, box, IMG, PIX, EPS)
    with pytest.raises(TypeError):  # no arbitrary keyword forwarding
        snnv_box.verify_box(model, box, image=IMG, pixel_indices=PIX, epsilon=EPS,
                            num_steps=3)


def test_verify_box_does_not_alias_the_caller_arrays():
    model = _model()
    image = IMG.copy()
    indices = PIX.copy()
    box = snnv_box.input_box(image, indices, EPS)
    lb_before, ub_before = box.lb.copy(), box.ub.copy()

    snnv_box.verify_box(model, box, image=image, pixel_indices=indices, epsilon=EPS)

    # Owned snapshots: the call leaves the caller's image, indices and box alone.
    assert np.array_equal(image, IMG)
    assert np.array_equal(indices, PIX)
    assert np.array_equal(box.lb, lb_before) and np.array_equal(box.ub, ub_before)
