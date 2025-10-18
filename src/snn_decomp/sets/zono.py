"""
Zonotope Implementation

Provides the Zono class for representing zonotopes as Z = c + V·α with α ∈ [-1, 1]^m.
"""

import warnings
from typing import Optional, Tuple

import numpy as np


class Zono:
    """
    Zonotope set representation.

    A Zonotope represents points x = c + V·α where α ∈ [-1, 1]^m.
    This provides symmetric interval-based geometric sets with efficient operations.

    Attributes:
        c (np.ndarray): Center vector of shape (n,)
        V (np.ndarray): Generator matrix of shape (n, m)
        dim (int): Dimension n
        num_generators (int): Number of generators m
    """

    def __init__(self, c: Optional[np.ndarray] = None, V: Optional[np.ndarray] = None):
        """
        Initialize a Zonotope.

        Args:
            c: Center vector (n,), defaults to zero
            V: Generator matrix (n, m), defaults to empty

        Raises:
            ValueError: If dimensions are incompatible
        """
        if c is None and V is None:
            raise ValueError("Must provide at least one of c or V")

        # Convert to numpy if torch tensor
        c = self._to_numpy(c)
        V = self._to_numpy(V)

        # Handle default values
        if c is None:
            if V.ndim != 2:
                raise ValueError(f"V must be 2D array, got shape {V.shape}")
            c = np.zeros(V.shape[0], dtype=np.float64)

        if V is None:
            if c.ndim != 1:
                raise ValueError(f"c must be 1D array, got shape {c.shape}")
            V = np.zeros((c.shape[0], 0), dtype=np.float64)

        # Validate dimensions
        if c.ndim != 1:
            raise ValueError(f"c must be 1D array, got shape {c.shape}")
        if V.ndim != 2:
            raise ValueError(f"V must be 2D array, got shape {V.shape}")
        if V.shape[0] != c.shape[0]:
            raise ValueError(
                f"c shape {c.shape} incompatible with V shape {V.shape}: "
                f"expected V.shape[0] == {c.shape[0]}"
            )

        # Preserve dtype if already float32/float64, otherwise convert to float64
        if c.dtype in [np.float32, np.float64]:
            self.c = c
            self.V = V
        else:
            self.c = c.astype(np.float64)
            self.V = V.astype(np.float64)

        self.dim = c.shape[0]
        self.num_generators = V.shape[1]

    @staticmethod
    def _to_numpy(arr):
        """Convert array-like (including torch tensors) to numpy array."""
        if arr is None:
            return None
        if hasattr(arr, "cpu"):  # PyTorch tensor
            return arr.cpu().numpy()
        return np.asarray(arr)

    @classmethod
    def from_bounds(cls, lb: np.ndarray, ub: np.ndarray) -> "Zono":
        """
        Create a Zonotope from axis-aligned box bounds.

        Args:
            lb: Lower bounds (n,)
            ub: Upper bounds (n,)

        Returns:
            Zono representing the box [lb, ub]
        """
        lb = cls._to_numpy(lb)
        ub = cls._to_numpy(ub)

        if lb.shape != ub.shape:
            raise ValueError(f"lb shape {lb.shape} != ub shape {ub.shape}")
        if lb.ndim != 1:
            raise ValueError(f"lb must be 1D, got shape {lb.shape}")

        center = (lb + ub) / 2
        radius = (ub - lb) / 2

        # Generators are diagonal
        V = np.diag(radius)

        return cls(center, V)

    def affine_map(self, W: np.ndarray, b: Optional[np.ndarray] = None) -> "Zono":
        """
        Apply affine transformation W·x + b to the zonotope.

        Args:
            W: Weight matrix (m, n)
            b: Bias vector (m,), optional

        Returns:
            Transformed Zono

        Raises:
            ValueError: If dimensions are incompatible
        """
        W = self._to_numpy(W)
        if b is not None:
            b = self._to_numpy(b)

        if W.ndim != 2:
            raise ValueError(f"W must be 2D, got shape {W.shape}")
        if W.shape[1] != self.dim:
            raise ValueError(
                f"W shape {W.shape} incompatible with zonotope dimension {self.dim}"
            )

        # c' = W·c + b, V' = W·V
        c_new = W @ self.c
        if b is not None:
            if b.shape != (W.shape[0],):
                raise ValueError(f"b shape {b.shape} != ({W.shape[0]},)")
            c_new += b

        V_new = W @ self.V

        return Zono(c_new, V_new)

    def minkowski_sum(self, other: "Zono") -> "Zono":
        """
        Compute Minkowski sum of two zonotopes.

        Args:
            other: Another Zono

        Returns:
            Zono representing {x1 + x2 | x1 ∈ self, x2 ∈ other}

        Raises:
            ValueError: If dimensions don't match
        """
        if other.dim != self.dim:
            raise ValueError(
                f"Zonotope dimensions must match: {self.dim} != {other.dim}"
            )

        # c' = c1 + c2, V' = [V1 | V2]
        c_new = self.c + other.c
        V_new = np.column_stack([self.V, other.V])

        return Zono(c_new, V_new)

    def get_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get axis-aligned bounding box bounds.

        Returns:
            (lb, ub) tuple of numpy arrays
        """
        # For each dimension i: lb_i = c_i - sum|V_{i,j}|, ub_i = c_i + sum|V_{i,j}|
        radius = np.sum(np.abs(self.V), axis=1)
        lb = self.c - radius
        ub = self.c + radius

        return (lb, ub)

    def get_box(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get axis-aligned bounding box (alias for get_bounds).

        Returns:
            (lb, ub) tuple of numpy arrays
        """
        return self.get_bounds()

    def get_ranges(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get axis-aligned ranges (alias for get_bounds).

        Returns:
            (lb, ub) tuple of numpy arrays
        """
        return self.get_bounds()

    def get_range(self, i: int) -> Tuple[float, float]:
        """
        Get bounds for a single dimension.

        Args:
            i: Dimension index

        Returns:
            (lb, ub) for dimension i
        """
        if i < 0 or i >= self.dim:
            raise ValueError(f"Dimension {i} out of range [0, {self.dim})")

        radius = np.sum(np.abs(self.V[i, :]))
        lb = self.c[i] - radius
        ub = self.c[i] + radius

        return (lb, ub)

    def contains(self, x: np.ndarray) -> bool:
        """
        Check if point x is contained in the zonotope.

        Args:
            x: Point to check (n,)

        Returns:
            True if x is in the zonotope, False otherwise
        """
        x = self._to_numpy(x)
        if x.shape != (self.dim,):
            raise ValueError(f"x shape {x.shape} != ({self.dim},)")

        # Check if |x - c|_i <= sum|V_{i,j}| for all i
        diff = np.abs(x - self.c)
        radius = np.sum(np.abs(self.V), axis=1)

        return np.all(diff <= radius + 1e-9)

    def to_star(self):
        """
        Convert zonotope to Star set with box constraints α ∈ [-1, 1]^m.

        Returns:
            Star instance
        """
        from .star import Star

        # V_star = [c | V]
        V_star = np.column_stack([self.c, self.V])

        # Constraints: -1 <= α_j <= 1 for all j
        m = self.num_generators
        C = np.vstack([np.eye(m), -np.eye(m)])
        d = np.ones(2 * m, dtype=np.float64)

        pred_lb = -np.ones(m, dtype=np.float64)
        pred_ub = np.ones(m, dtype=np.float64)

        lb, ub = self.get_bounds()

        return Star(V_star, C, d, pred_lb, pred_ub, lb, ub, outer_zono=self)

    def convex_hull(self, other: "Zono") -> "Zono":
        """
        Compute over-approximation of convex hull of two zonotopes.

        Args:
            other: Another Zono

        Returns:
            Zono over-approximating conv(self ∪ other)

        Raises:
            ValueError: If dimensions don't match
        """
        if other.dim != self.dim:
            raise ValueError(
                f"Zonotope dimensions must match: {self.dim} != {other.dim}"
            )

        # Over-approximation: c' = (c1 + c2)/2, V' = [V1 | V2 | (c1 - c2)/2]
        c_new = (self.c + other.c) / 2
        diff_gen = ((self.c - other.c) / 2).reshape(-1, 1)
        V_new = np.column_stack([self.V, other.V, diff_gen])

        return Zono(c_new, V_new)

    def convex_hull_with_linear_transform(self, L: np.ndarray) -> "Zono":
        """
        Compute over-approximation of conv(Z, L·Z).

        Args:
            L: Transformation matrix (n, n)

        Returns:
            Zono over-approximating conv(Z ∪ L·Z)

        Raises:
            ValueError: If L dimensions are incompatible
        """
        L = self._to_numpy(L)
        if L.shape != (self.dim, self.dim):
            raise ValueError(f"L shape {L.shape} must be ({self.dim}, {self.dim})")

        # Transform zonotope
        Z_transformed = self.affine_map(L)

        # Compute hull
        return self.convex_hull(Z_transformed)

    def order_reduction_box(self, n_max: int) -> "Zono":
        """
        Reduce number of generators to n_max by keeping largest and boxing others.

        Args:
            n_max: Maximum number of generators to keep

        Returns:
            Reduced Zono with at most n_max generators

        Raises:
            ValueError: If n_max < 0
        """
        if n_max < 0:
            raise ValueError(f"n_max must be non-negative, got {n_max}")

        if self.num_generators <= n_max:
            return Zono(self.c.copy(), self.V.copy())

        # Compute L2 norm of each generator
        gen_norms = np.linalg.norm(self.V, axis=0)

        # Keep n_max largest generators
        indices = np.argsort(gen_norms)[-n_max:] if n_max > 0 else []

        if n_max > 0:
            V_kept = self.V[:, indices]
        else:
            V_kept = np.zeros((self.dim, 0), dtype=np.float64)

        # Box remaining generators
        removed_indices = (
            np.argsort(gen_norms)[:-n_max]
            if n_max > 0
            else np.arange(self.num_generators)
        )
        if len(removed_indices) > 0:
            V_removed = self.V[:, removed_indices]
            # Over-approximate with axis-aligned box
            box_radius = np.sum(np.abs(V_removed), axis=1)
            V_box = np.diag(box_radius)
            V_new = np.column_stack([V_kept, V_box])
        else:
            V_new = V_kept

        return Zono(self.c.copy(), V_new)

    def get_interval_hull(self) -> "Zono":
        """
        Get axis-aligned interval hull (box zonotope).

        Returns:
            Zono with axis-aligned generators only
        """
        lb, ub = self.get_bounds()
        return Zono.from_bounds(lb, ub)

    def get_oriented_box(self) -> "Zono":
        """
        Get oriented bounding box via SVD.

        Returns:
            Zono aligned with principal directions of generators
        """
        if self.num_generators == 0:
            # No generators, return interval hull
            return self.get_interval_hull()

        # SVD of generator matrix: V = U·S·Vt
        U, S, Vt = np.linalg.svd(self.V, full_matrices=False)

        # Oriented generators: columns of U scaled by row sums of |S·Vt|
        oriented_radius = np.sum(np.abs(S[:, None] * Vt), axis=1)
        V_oriented = U * oriented_radius[None, :]

        return Zono(self.c.copy(), V_oriented)

    def get_vertices(self) -> np.ndarray:
        """
        Enumerate all 2^m vertices of the zonotope.

        Args:
            None

        Returns:
            Array of shape (2^m, n) with all vertices

        Raises:
            ValueError: If m > 25 (too many vertices)

        Warnings:
            Warns if m > 20
        """
        m = self.num_generators

        if m > 25:
            raise ValueError(
                f"Too many generators ({m}) to enumerate vertices. "
                f"Maximum is 25 (2^25 ≈ 33M vertices). "
                f"Consider using order_reduction_box() first."
            )

        if m > 20:
            warnings.warn(
                f"Enumerating {2**m} vertices from {m} generators may use significant memory.",
                UserWarning,
            )

        # Generate all combinations of α ∈ {-1, 1}^m
        num_vertices = 2**m
        vertices = np.zeros((num_vertices, self.dim), dtype=np.float64)

        for i in range(num_vertices):
            # Binary representation of i gives α values
            alpha = np.array(
                [(1 if (i >> j) & 1 else -1) for j in range(m)], dtype=np.float64
            )
            vertices[i] = self.c + self.V @ alpha

        return vertices

    def intersect_half_space(self, H: np.ndarray, g: float):
        """
        Intersect zonotope with half-space H·x ≤ g.

        This converts to Star and performs the intersection there.

        Args:
            H: Hyperplane normal (n,)
            g: Bound scalar

        Returns:
            Star set (not Zono)
        """
        star = self.to_star()
        return star.intersect_half_space(H, g)

    def to_image_zono(self, h: int, w: int, c: int):
        """
        Convert to ImageZono with image dimensions.

        Args:
            h: Height
            w: Width
            c: Channels

        Returns:
            ImageZono instance

        Raises:
            ValueError: If h*w*c != dim
        """
        if h * w * c != self.dim:
            raise ValueError(
                f"Image dimensions {h}x{w}x{c} = {h*w*c} != zonotope dimension {self.dim}"
            )

        from .image_zono import ImageZono

        return ImageZono(self.c.copy(), self.V.copy(), h, w, c)

    def to_image_star(self, h: int, w: int, c: int):
        """
        Convert to ImageStar with image dimensions.

        Args:
            h: Height
            w: Width
            c: Channels

        Returns:
            ImageStar instance

        Raises:
            ValueError: If h*w*c != dim
        """
        star = self.to_star()
        return star.to_image_star(h, w, c)

    def change_vars_precision(self, precision: str) -> "Zono":
        """
        Change numerical precision of center and generators.

        Args:
            precision: 'float32' or 'float64'

        Returns:
            New Zono with specified precision

        Raises:
            ValueError: If precision not in ['float32', 'float64']
        """
        if precision not in ["float32", "float64"]:
            raise ValueError(
                f"precision must be 'float32' or 'float64', got '{precision}'"
            )

        dtype = np.float32 if precision == "float32" else np.float64

        return Zono(self.c.astype(dtype), self.V.astype(dtype))
