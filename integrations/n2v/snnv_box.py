"""Candidate N2V ``Box`` adapter for the SNNV first-to-fire (F2F) verifier.

:func:`input_box` turns ``(image, pixel_indices, epsilon)`` into the real
:class:`n2v.sets.Box` that :func:`snnv.encoding.make_bounds` describes, and
:func:`verify_box` re-derives that domain from the explicitly supplied triple,
refuses any box that is not exactly it, then calls :func:`snnv.verify`.  The
triple stays required because clipped endpoints hide the center and radius.
"""

from __future__ import annotations

import importlib.util

import numpy as np

from snnv import verify as _snnv_verify
from snnv.encoding import make_bounds
from snnv.verifier import _as_image_flat, _as_pixel_indices

__all__ = ["input_box", "verify_box"]


def _box_class():
    """Return :class:`n2v.sets.Box`, imported lazily."""
    if importlib.util.find_spec("n2v") is None:
        raise ImportError(
            "this adapter needs the n2v package: install N2V alongside snnv "
            "(both must be importable in the same environment)"
        )
    # Unguarded, so a broken install or missing transitive dependency raises
    # its own ImportError instead of being reported as "N2V is not installed".
    from n2v.sets import Box
    return Box


def _domain(image, pixel_indices, epsilon):
    """Validate the triple with SNNV's own validators, which give owned copies."""
    image_flat = _as_image_flat(image)
    if image_flat.size == 0:
        raise ValueError("image must contain at least one pixel")
    indices = _as_pixel_indices(pixel_indices, int(image_flat.size))
    eps = float(epsilon)
    if not np.isfinite(eps) or eps < 0.0:
        raise ValueError("epsilon must be a finite, non-negative radius")
    # make_bounds runs in the image dtype, so a float32 image keeps
    # single-precision endpoints before the exact widening to float64 columns.
    lb, ub = make_bounds(image_flat, indices, eps)
    cols = [np.ascontiguousarray(v, dtype=np.float64).reshape(-1, 1) for v in (lb, ub)]
    return image_flat, indices, eps, cols[0], cols[1]


def input_box(image, pixel_indices, epsilon):
    """Return the ``Box`` for SNNV's clipped ``L-inf`` domain, as ``(n, 1)`` columns."""
    _, _, _, lb_col, ub_col = _domain(image, pixel_indices, epsilon)
    return _box_class()(lb_col, ub_col)


def _valid_column(box, name: str, size: int) -> np.ndarray:
    """Return ``box.<name>`` if it is a finite float64 ``(size, 1)`` column."""
    try:
        values = getattr(box, name)
    except AttributeError as exc:
        raise TypeError(f"box has no .{name} attribute") from exc
    if not isinstance(values, np.ndarray):
        raise TypeError(f"box.{name} must be a numpy array, got {type(values).__name__}")
    if values.ndim != 2 or values.shape[1] != 1:
        raise ValueError(f"box.{name} must have shape (n, 1), got {values.shape}")
    if values.dtype != np.float64:
        raise TypeError(f"box.{name} must be float64, got {values.dtype}")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"box.{name} must be finite: no NaN or infinite endpoint")
    if values.shape[0] != size:
        raise ValueError(
            f"box.{name} has {values.shape[0]} rows but the image has {size} pixels")
    return values


def _require_exact(box, lb_col: np.ndarray, ub_col: np.ndarray) -> None:
    """Reject any box whose endpoints are not exactly the expected domain."""
    if type(box) is not _box_class():
        raise TypeError(
            "box must be a native n2v.sets.Box; subclasses and other set types "
            f"(e.g. stars) are rejected, got {type(box).__name__}")
    for name, expected in (("lb", lb_col), ("ub", ub_col)):
        actual = _valid_column(box, name, lb_col.shape[0])
        if np.array_equal(actual, expected):
            continue
        row = int(np.nonzero(actual != expected)[0][0])
        raise ValueError(
            f"box.{name}[{row}] = {float(actual[row, 0])!r} does not match the "
            f"input domain value {float(expected[row, 0])!r} for the given "
            "image/pixel_indices/epsilon; verify_box accepts only the exact box "
            "input_box() builds from the same triple (no tolerance, no widening)")


def verify_box(model, box, *, image, pixel_indices, epsilon,
               split_depth: int = 0, tight_bounds: bool = False,
               parallel_workers: int = 1, parallel_backend: str = "thread",
               split_strategy: str = "selected", cert_only: bool = False,
               true_label: int | None = None) -> dict:
    """Verify the domain described by ``box`` via :func:`snnv.verify`.

    ``box`` must be what :func:`input_box` builds from the same keyword-only
    triple.  The closed keyword list is forwarded verbatim and the result dict
    comes back unchanged, ``certified`` included.
    """
    image_flat, indices, eps, lb_col, ub_col = _domain(image, pixel_indices, epsilon)
    _require_exact(box, lb_col, ub_col)
    # Owned snapshots: the verifier sees exactly the domain that was checked.
    return _snnv_verify(
        model, image_flat.copy(), indices.copy(), eps,
        split_depth=split_depth, tight_bounds=tight_bounds,
        parallel_workers=parallel_workers, parallel_backend=parallel_backend,
        split_strategy=split_strategy, cert_only=cert_only, true_label=true_label,
    )
