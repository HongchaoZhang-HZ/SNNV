"""Verification entry points for first-to-fire (F2F) SNNs.

Three layers, from lowest to highest:

* :func:`verify_sample` — explicit enumeration of every feasible latency
  combination (exact, and exponential in the number of perturbed pixels).
* :func:`verify_symbolic_sample` — the paper verifier: the triangle-relaxed LP
  at ``split_depth=0``, automatically case-split deeper until the sample is
  certified or the depth budget is spent.
* :func:`verify` — the small user-facing API: a trained model, one normalized
  image, the pixel indices to perturb and an ``epsilon``.

``verify_sample``/``verify_symbolic_sample`` are the benchmark's original
functions, moved here unchanged; :func:`verify` only wraps them.

Everything here runs on the CPU: the exact simulations build CPU spike trains
and the LPs are solved by scipy/HiGHS, so the model must be on the CPU.
"""

from __future__ import annotations

import itertools
import time

import numpy as np
import torch

from .encoding import (
    feasible_latencies,
    latency_from_values,
    make_bounds,
    select_pixels,
    spike_train_from_latencies,
)
from .relaxation import (
    _gap_from_result,
    build_symbolic_relaxation_lp,
    build_symbolic_relaxation_lp_split,
)


def verify_sample(model, image_flat: np.ndarray, label: int, epsilon: float,
                  k: int, num_steps: int, mode: str = "full"):
    indices = select_pixels(image_flat, k)
    lb, ub = make_bounds(image_flat, indices, epsilon)
    base_lat = latency_from_values(torch.from_numpy(image_flat).float(), num_steps).numpy()

    if mode == "full":
        choices = [feasible_latencies(float(lb[i]), float(ub[i]), num_steps) for i in indices]
        latency_vectors = itertools.product(*choices)
        n_lambda = int(np.prod([len(c) for c in choices], dtype=np.int64)) if choices else 1
    elif mode == "endpoint":
        low_lat = base_lat.copy()
        high_lat = base_lat.copy()
        low_all = latency_from_values(torch.from_numpy(lb).float(), num_steps).numpy()
        high_all = latency_from_values(torch.from_numpy(ub).float(), num_steps).numpy()
        low_lat[indices] = low_all[indices]
        high_lat[indices] = high_all[indices]
        latency_vectors = [low_lat[indices], high_lat[indices]]
        n_lambda = 2
    else:
        raise ValueError(mode)

    outputs = []
    patterns = set()
    t0 = time.perf_counter()
    for combo in latency_vectors:
        lat = base_lat.copy()
        lat[indices] = np.array(combo, dtype=np.int64)
        spike_train = spike_train_from_latencies(lat, num_steps)
        score, hidden, output = model.simulate_with_patterns(spike_train)
        outputs.append(score)
        patterns.add((hidden.tobytes(), output.tobytes()))
    runtime = time.perf_counter() - t0

    Y = np.stack(outputs, axis=0)
    lb_y = Y.min(axis=0)
    ub_y = Y.max(axis=0)
    gap = float(lb_y[label] - np.max(np.delete(ub_y, label)))
    certified = gap > 0.0
    width = float(np.mean(ub_y - lb_y))
    return {
        "epsilon": float(epsilon),
        "k": int(k),
        "label": int(label),
        "mode": mode,
        "n_lambda": n_lambda,
        "n_patterns": len(patterns),
        "gap": gap,
        "certified": certified,
        "bound_width": width,
        "runtime_s": runtime,
        "lb": lb_y.tolist(),
        "ub": ub_y.tolist(),
    }


def verify_symbolic_sample(model, image_flat: np.ndarray, label: int, epsilon: float,
                           k: int, num_steps: int,
                           tight_bounds: bool = False,
                           split_depth: int = 0,
                           parallel_workers: int = 1,
                           cert_only: bool = False,
                           parallel_backend: str = "thread",
                           split_strategy: str = "selected",
                           pixel_indices: np.ndarray | None = None):
    """Verify with adaptive case splitting: increase depth until certified or depth reached.

    split_depth=0 uses the pure symbolic LP.  If gap≤0, automatically retries at
    split_depth=1,2,... up to k.  At depth=k every perturbed pixel is pinned and
    each cell is simulated exactly, so the bounds are then as tight as the full
    latency enumeration — which still reports "unknown" for a sample that is
    genuinely not robust.
    """
    t0 = time.perf_counter()
    max_depth = split_depth if split_depth > 0 else k  # adaptive up to k
    depth_reached = 0
    for depth in range(max_depth + 1):
        depth_reached = depth
        if depth == 0:
            result = build_symbolic_relaxation_lp(
                model, image_flat, epsilon, k, num_steps, tight_bounds=tight_bounds,
                label=label, cert_only=cert_only, pixel_indices=pixel_indices,
            )
        else:
            result = build_symbolic_relaxation_lp_split(
                model, image_flat, epsilon, k, num_steps,
                split_depth=depth, label=label, tight_bounds=tight_bounds,
                parallel_workers=parallel_workers, cert_only=cert_only,
                parallel_backend=parallel_backend,
                split_strategy=split_strategy,
                pixel_indices=pixel_indices,
            )
        gap = _gap_from_result(result, label)
        if gap > 0.0:
            break  # certified — no need to split further
    runtime = time.perf_counter() - t0
    lb_y = result["lb"]
    ub_y = result["ub"]
    if lb_y is None or ub_y is None:
        bound_width = float("nan")
        lb_list = None
        ub_list = None
    else:
        bound_width = float(np.mean(ub_y - lb_y))
        lb_list = lb_y.tolist()
        ub_list = ub_y.tolist()
    return {
        "epsilon": float(epsilon),
        "k": int(k),
        "label": int(label),
        "mode": "symbolic",
        "tight_bounds": bool(tight_bounds),
        "gap": gap,
        "certified": gap > 0.0,
        "bound_width": bound_width,
        "runtime_s": runtime,
        "lp_runtime_s": result["runtime_s"],
        "depth_reached": int(depth_reached),
        "max_depth": int(max_depth),
        "n_cases": int(result.get("n_cases", 1)),
        "n_lambda": result["n_lp_variables"],
        "n_patterns": result["n_lp_constraints"],
        "n_input_vars": result["n_input_vars"],
        "n_hidden_spike_vars": result["n_hidden_spike_vars"],
        "n_output_spike_vars": result["n_output_spike_vars"],
        "n_lp_variables": result["n_lp_variables"],
        "n_lp_constraints": result["n_lp_constraints"],
        "lb": lb_list,
        "ub": ub_list,
    }


# ── Small user-facing API ──────────────────────────────────────────────────────

def _as_image_flat(image) -> np.ndarray:
    """Flatten and validate one normalized image.

    Accepts a torch tensor, a numpy array or a nested sequence, and returns an
    owned, contiguous 1-D copy, so the caller's image is never aliased or
    modified.  ``float32`` input stays ``float32``; everything else that is
    real-valued becomes ``float64``.
    """
    if isinstance(image, torch.Tensor):
        flat = image.detach().cpu().reshape(-1).numpy()
    else:
        flat = np.asarray(image).reshape(-1)
    if np.iscomplexobj(flat):
        raise TypeError("image must be real-valued, not complex")
    if not (np.issubdtype(flat.dtype, np.floating)
            or np.issubdtype(flat.dtype, np.integer)
            or flat.dtype == np.bool_):
        raise TypeError(f"image must be numeric, got dtype {flat.dtype}")
    # Keep single precision single; widen half precision and integers to double.
    dtype = np.float32 if flat.dtype == np.float32 else np.float64
    flat = np.array(flat, dtype=dtype, copy=True, order="C")
    if not np.all(np.isfinite(flat)):
        raise ValueError("image must be finite: no NaN or infinite pixel values")
    if flat.size and (float(flat.min()) < 0.0 or float(flat.max()) > 1.0):
        raise ValueError(
            "image must be normalized to [0, 1]; "
            f"got values in [{float(flat.min())}, {float(flat.max())}]"
        )
    return flat


def _as_pixel_indices(pixel_indices, input_size: int) -> np.ndarray:
    """Validate explicit pixel indices; the caller's order is preserved."""
    if pixel_indices is None:
        raise ValueError("pixel_indices is required: pass the pixels to perturb")
    if isinstance(pixel_indices, torch.Tensor):
        pixel_indices = pixel_indices.detach().cpu().numpy()
    # reshape(-1) also turns a single integer index into a one-element vector.
    raw = np.asarray(pixel_indices).reshape(-1)
    if raw.size == 0:
        return np.zeros(0, dtype=int)
    if raw.dtype == np.bool_:
        # A boolean mask would silently become the indices 0/1.
        raise TypeError("pixel_indices must be integer indices, not a boolean mask")
    if np.issubdtype(raw.dtype, np.floating):
        if not np.all(np.isfinite(raw)) or not np.all(raw == np.floor(raw)):
            raise ValueError("pixel_indices must be whole numbers")
    elif not np.issubdtype(raw.dtype, np.integer):
        raise TypeError("pixel_indices must be integers")
    indices = raw.astype(int)
    if int(indices.min()) < 0 or int(indices.max()) >= input_size:
        raise ValueError(
            f"pixel_indices must lie in [0, {input_size}) for this model"
        )
    if np.unique(indices).size != indices.size:
        raise ValueError("pixel_indices must not repeat a pixel")
    return indices


def _model_layers(model):
    linears = getattr(model, "_linears", None)
    lifs = getattr(model, "_lifs", None)
    if not linears or not lifs:
        raise TypeError(
            "verify() expects an F2FMLP-style model exposing ._linears and ._lifs"
        )
    return linears, lifs


def predict(model, image) -> int:
    """Return the F2F class prediction for one unperturbed normalized image.

    The simulation horizon is always the model's own ``num_steps``: a different
    horizon would describe a different network.  CPU only.
    """
    _model_layers(model)
    num_steps = int(model.num_steps)
    image_flat = _as_image_flat(image)
    latencies = latency_from_values(torch.from_numpy(image_flat).float(), num_steps).numpy()
    spike_train = spike_train_from_latencies(latencies, num_steps)
    scores, _, _ = model.simulate_with_patterns(spike_train)
    return int(np.argmax(np.asarray(scores)))


def verify(model, image, pixel_indices, epsilon, *,
           split_depth: int = 0,
           tight_bounds: bool = False,
           parallel_workers: int = 1,
           parallel_backend: str = "thread",
           split_strategy: str = "selected",
           cert_only: bool = False,
           true_label: int | None = None) -> dict:
    """Certify that perturbing ``pixel_indices`` by ``epsilon`` cannot flip the prediction.

    Model and image must be on the CPU: the simulations build CPU spike trains
    and the LPs are solved by scipy/HiGHS.  The simulation horizon is always the
    model's own ``num_steps``; it cannot be overridden, because a different
    horizon would certify a different network.

    Args:
        model: A trained :class:`~snnv.model.F2FMLP` (or any module exposing the
            same ``_linears``/``_lifs``/``num_steps`` structure).
        image: One normalized image in ``[0, 1]``, any shape; it is flattened to
            the model's input size.  A torch tensor, numpy array or nested
            sequence all work.  Non-finite, out-of-range or complex values are
            rejected; ``float32`` input keeps single precision.
        pixel_indices: Flat indices of the pixels allowed to move — a single
            integer, or any sequence/array of distinct integers in
            ``[0, input_size)``.  Explicit and order-preserving: the order is
            the splitting order for the default ``split_strategy="selected"``.
            Pass ``[]`` for no perturbation.
        epsilon: ``L-inf`` radius applied to those pixels, clipped to ``[0, 1]``.
        split_depth: ``0`` (default) splits adaptively up to one split per
            perturbed pixel; a positive value caps the depth instead.
        tight_bounds: Bound each membrane potential with an LP instead of
            AMO-aware interval arithmetic (tighter, much slower).
        parallel_workers / parallel_backend: Workers for the per-cell LPs of a
            split, over ``"thread"`` (default) or ``"process"``.
        cert_only: Skip the per-class output bounds and solve only the pairwise
            margin LPs (faster; ``lb``/``ub`` are then ``None``).
        true_label: Optional ground-truth label.  It never affects the
            certificate; it only adds ``true_label``/``correct`` to the result.

    Returns:
        A dict whose primary fields are

        * ``prediction`` — the class predicted for the *unperturbed* image; this
          is the reference class the certificate is about.
        * ``certified`` — True iff ``gap > 0``, i.e. no admissible perturbation
          can make another class score at least as high: the prediction is
          provably stable.  Certification is about stability only, never about
          the prediction being right; compare ``prediction`` with
          ``true_label``/``correct`` for that.
        * ``gap`` — the worst-case margin ``min_{c != prediction} min (y_pred -
          y_c)`` over the relaxed reachable set.  It is a sound lower bound, so
          ``gap > 0`` is a proof and ``gap <= 0`` is "unknown", not a
          counterexample.
        * ``depth_reached`` — the splitting depth that produced the result
          (``0`` = the plain relaxation certified it).

        plus ``pixel_indices``, ``num_steps`` and the bookkeeping of
        :func:`verify_symbolic_sample` (``lb``/``ub``, ``bound_width``,
        ``runtime_s``, ``n_lp_variables``, ``n_cases``, …).
    """
    linears, _ = _model_layers(model)
    num_steps = int(model.num_steps)
    if num_steps < 2:
        raise ValueError("num_steps must be at least 2 for latency encoding")

    image_flat = _as_image_flat(image)
    input_size = int(linears[0].in_features)
    if image_flat.shape[0] != input_size:
        raise ValueError(
            f"image has {image_flat.shape[0]} values but the model expects {input_size}"
        )

    epsilon = float(epsilon)
    if not np.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError("epsilon must be a finite, non-negative radius")
    indices = _as_pixel_indices(pixel_indices, input_size)

    # Reference class: what the model predicts on the unperturbed image.
    prediction = predict(model, image_flat)

    result = verify_symbolic_sample(
        model, image_flat, prediction, epsilon, int(indices.size), num_steps,
        tight_bounds=tight_bounds, split_depth=split_depth,
        parallel_workers=parallel_workers, cert_only=cert_only,
        parallel_backend=parallel_backend, split_strategy=split_strategy,
        pixel_indices=indices,
    )
    result.update({
        "prediction": prediction,
        "pixel_indices": [int(i) for i in indices],
        "num_steps": num_steps,
    })
    if true_label is not None:
        # Correctness is reported separately: it is not part of the certificate.
        result["true_label"] = int(true_label)
        result["correct"] = prediction == int(true_label)
    return result
