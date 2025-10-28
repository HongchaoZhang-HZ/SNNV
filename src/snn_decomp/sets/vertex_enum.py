"""
Vertex Enumeration Utilities for Star Sets

Provides utilities for enumerating vertices of Star sets in predicate space.
Used for symbolic LIF propagation to sample predicate space and identify
spike pattern regions.
"""

import numpy as np
from typing import List, Optional
from .star import Star


def enumerate_star_predicate_vertices(
    star: Star, max_vertices: int = 1000
) -> np.ndarray:
    """
    Enumerate vertices of Star's predicate polytope.

    For Star: x = V·[1; α] where C·α ≤ d
    This function enumerates vertices of the predicate polytope defined by:
        - C·α ≤ d
        - pred_lb ≤ α ≤ pred_ub

    Args:
        star: Star set with predicate constraints
        max_vertices: Maximum number of vertices to enumerate (safety limit)

    Returns:
        Array of predicate vertices, shape (n_vertices, n_predicates)

    Raises:
        ValueError: If star has no predicate variables
        RuntimeError: If too many vertices (> max_vertices)

    Note:
        For box constraints (axis-aligned bounds), this is efficient.
        For general polytopes, this uses vertex enumeration which can be expensive.
    """
    # Number of predicate variables
    n_pred = star.V.shape[1] - 1

    if n_pred == 0:
        # No predicate variables - just return empty
        return np.array([[]])

    # Check if we have simple box constraints (most common case)
    if _is_box_constrained(star):
        return _enumerate_box_vertices(star)
    else:
        # General polytope - use vertex enumeration
        return _enumerate_polytope_vertices(star, max_vertices)


def _is_box_constrained(star: Star) -> bool:
    """
    Check if Star has simple box constraints (axis-aligned bounds).

    Box constraints: pred_lb ≤ α ≤ pred_ub (no coupling between predicates)
    """
    n_pred = star.V.shape[1] - 1

    # If no additional constraints beyond bounds, it's a box
    if star.C.shape[0] == 0:
        return True

    # Check if C matrix is diagonal (each constraint affects only one predicate)
    # This is a heuristic - could be improved
    for i in range(star.C.shape[0]):
        non_zero = np.count_nonzero(star.C[i, :])
        if non_zero > 1:
            return False

    return True


def _enumerate_box_vertices(star: Star) -> np.ndarray:
    """
    Enumerate vertices of axis-aligned box in predicate space.

    For box [lb, ub]^n, vertices are all 2^n corner points.
    """
    n_pred = star.V.shape[1] - 1

    # Get bounds
    if star.pred_lb is None or star.pred_ub is None:
        # Default bounds: [0, 1]
        lb = np.zeros(n_pred)
        ub = np.ones(n_pred)
    else:
        lb = star.pred_lb
        ub = star.pred_ub

    # Handle infinite bounds
    lb = np.where(np.isinf(lb), 0.0, lb)
    ub = np.where(np.isinf(ub), 1.0, ub)

    # Generate all 2^n corner points
    bounds = [(lb[i], ub[i]) for i in range(n_pred)]
    meshes = np.meshgrid(*[[low, high] for low, high in bounds], indexing="ij")
    vertices = np.stack(meshes, axis=-1).reshape(-1, n_pred)

    return vertices


def _enumerate_polytope_vertices(star: Star, max_vertices: int) -> np.ndarray:
    """
    Enumerate vertices of general polytope using vertex enumeration.

    Uses scipy's ConvexHull or pypoman for vertex enumeration.
    Falls back to box approximation if polytope vertex enumeration fails.

    Args:
        star: Star set
        max_vertices: Safety limit

    Returns:
        Array of vertices

    Note:
        This can be expensive for high-dimensional polytopes.
        Consider using sampling instead for large problems.
    """
    try:
        # Try using pypoman if available
        import pypoman

        # Convert C·α ≤ d to standard form
        A = star.C
        b = star.d

        # Add box constraints if present
        n_pred = star.V.shape[1] - 1
        if star.pred_lb is not None:
            # α >= lb → -α <= -lb
            A = np.vstack([A, -np.eye(n_pred)])
            b = np.concatenate([b, -star.pred_lb])
        if star.pred_ub is not None:
            # α <= ub
            A = np.vstack([A, np.eye(n_pred)])
            b = np.concatenate([b, star.pred_ub])

        # Enumerate vertices
        vertices = pypoman.compute_polytope_vertices(A, b)
        vertices = np.array(vertices)

        if len(vertices) > max_vertices:
            raise RuntimeError(
                f"Too many vertices: {len(vertices)} > {max_vertices}. "
                f"Consider using sampling or increasing max_vertices."
            )

        return vertices

    except (ImportError, Exception) as e:
        # Fallback: use box approximation
        print(
            f"Warning: Polytope vertex enumeration failed ({e}). "
            f"Falling back to box approximation."
        )
        return _enumerate_box_vertices(star)


def sample_predicate_space(
    star: Star, n_samples: int = 100, method: str = "uniform"
) -> np.ndarray:
    """
    Sample points from Star's predicate space (alternative to vertex enumeration).

    Useful when vertex enumeration is too expensive.

    Args:
        star: Star set
        n_samples: Number of samples to generate
        method: Sampling method ("uniform", "grid", "random")

    Returns:
        Array of sampled predicate values, shape (n_samples, n_predicates)
    """
    n_pred = star.V.shape[1] - 1

    if n_pred == 0:
        return np.array([[]])

    # Get bounds
    if star.pred_lb is None or star.pred_ub is None:
        lb = np.zeros(n_pred)
        ub = np.ones(n_pred)
    else:
        lb = star.pred_lb
        ub = star.pred_ub

    # Handle infinite bounds
    lb = np.where(np.isinf(lb), 0.0, lb)
    ub = np.where(np.isinf(ub), 1.0, ub)

    if method == "uniform" or method == "random":
        # Random uniform sampling
        samples = np.random.uniform(lb, ub, size=(n_samples, n_pred))

        # Filter samples that satisfy constraints C·α ≤ d
        valid_samples = []
        for sample in samples:
            if _satisfies_constraints(sample, star.C, star.d):
                valid_samples.append(sample)

        if len(valid_samples) == 0:
            raise RuntimeError("No valid samples found. Check constraints.")

        return np.array(valid_samples)

    elif method == "grid":
        # Grid sampling
        points_per_dim = int(np.ceil(n_samples ** (1.0 / n_pred)))
        grids = [np.linspace(lb[i], ub[i], points_per_dim) for i in range(n_pred)]
        meshes = np.meshgrid(*grids, indexing="ij")
        grid_points = np.stack(meshes, axis=-1).reshape(-1, n_pred)

        # Filter valid points
        valid_samples = []
        for sample in grid_points:
            if _satisfies_constraints(sample, star.C, star.d):
                valid_samples.append(sample)

        if len(valid_samples) == 0:
            raise RuntimeError("No valid samples found. Check constraints.")

        return np.array(valid_samples[:n_samples])

    else:
        raise ValueError(f"Unknown sampling method: {method}")


def _satisfies_constraints(alpha: np.ndarray, C: np.ndarray, d: np.ndarray) -> bool:
    """Check if α satisfies constraints C·α ≤ d."""
    if C.shape[0] == 0:
        return True
    return np.all(C @ alpha <= d + 1e-6)  # Small tolerance for numerical errors
