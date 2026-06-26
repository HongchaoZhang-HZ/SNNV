"""
Star Set Implementation

Provides the Star class for representing convex polytopes in affine form
x = V·[1; α] subject to linear constraints C·α ≤ d.

Supports symbolic expressions via SymPy for formal verification workflows.
"""

import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Tuple, Union, Dict, Any

import numpy as np

from .lp_solve import robust_solve_bound

# Optional SymPy support for symbolic expressions
try:
    import sympy as sp

    SYMPY_AVAILABLE = True
except ImportError:
    SYMPY_AVAILABLE = False
    sp = None


class Star:
    """
    Convex Star set representation with optional symbolic expression support.

    A Star set represents points x = V·[1; α] where α satisfies C·α ≤ d.
    This provides an affine representation with linear constraints on predicate variables.

    Supports symbolic expressions (SymPy) in V for formal verification workflows.
    When symbolic mode is active, V is stored as dtype=object containing SymPy expressions.

    Attributes:
        V (np.ndarray): Generator matrix of shape (n, m+1), where V[:, 0] is the center
                        dtype=float64 for numeric mode, dtype=object for symbolic mode
        C (np.ndarray): Constraint coefficient matrix of shape (p, m)
        d (np.ndarray): Constraint bounds of shape (p,)
        pred_lb (np.ndarray): Lower bounds on predicate variables α, shape (m,)
        pred_ub (np.ndarray): Upper bounds on predicate variables α, shape (m,)
        state_lb (Optional[np.ndarray]): Cached lower bounds on state variables x, shape (n,)
        state_ub (Optional[np.ndarray]): Cached upper bounds on state variables x, shape (n,)
        outer_zono: Optional outer zonotope approximation
        is_symbolic (bool): True if V contains SymPy expressions
    """

    def __init__(
        self,
        V: np.ndarray,
        C: np.ndarray,
        d: np.ndarray,
        pred_lb: Optional[np.ndarray] = None,
        pred_ub: Optional[np.ndarray] = None,
        state_lb: Optional[np.ndarray] = None,
        state_ub: Optional[np.ndarray] = None,
        outer_zono=None,
    ):
        """
        Initialize a Star set.

        Args:
            V: Generator matrix (n, m+1)
            C: Constraint coefficients (p, m)
            d: Constraint bounds (p,)
            pred_lb: Lower bounds on predicates α (m,), defaults to unbounded
            pred_ub: Upper bounds on predicates α (m,), defaults to unbounded
            state_lb: Cached state lower bounds (n,), optional
            state_ub: Cached state upper bounds (n,), optional
            outer_zono: Outer zonotope approximation, optional

        Raises:
            ValueError: If dimensions are incompatible or constraints are invalid
        """
        # Convert to numpy if torch tensor
        V = self._to_numpy(V)
        C = self._to_numpy(C)
        d = self._to_numpy(d)

        if V.ndim != 2:
            raise ValueError(f"V must be 2D array, got shape {V.shape}")
        if C.ndim != 2:
            raise ValueError(f"C must be 2D array, got shape {C.shape}")
        if d.ndim != 1:
            raise ValueError(f"d must be 1D array, got shape {d.shape}")

        n, m_plus_1 = V.shape
        m = m_plus_1 - 1

        if C.shape[1] != m:
            raise ValueError(
                f"C shape {C.shape} incompatible with V shape {V.shape}: "
                f"expected C.shape[1] == {m}"
            )
        if C.shape[0] != d.shape[0]:
            raise ValueError(
                f"C shape {C.shape} incompatible with d shape {d.shape}: "
                f"expected C.shape[0] == d.shape[0]"
            )

        # Detect symbolic mode by checking for SymPy expressions in V
        self._is_symbolic = self._detect_symbolic(V)

        if self._is_symbolic:
            # Store as object array to preserve symbolic expressions
            self.V = V if V.dtype == object else V.astype(object)
        else:
            self.V = V.astype(np.float64)

        self.C = C.astype(np.float64)
        self.d = d.astype(np.float64)
        self.dim = n
        self.num_pred = m
        self.num_constraints = C.shape[0]

        # Largest constraint slack used by the most recent robust LP solve
        # (0.0 when solved exactly). Lets callers audit numerical rescues.
        self._last_lp_slack = 0.0

        # Predicate bounds
        if pred_lb is None:
            self.pred_lb = np.full(m, -np.inf, dtype=np.float64)
        else:
            pred_lb = self._to_numpy(pred_lb)
            if pred_lb.shape != (m,):
                raise ValueError(f"pred_lb shape {pred_lb.shape} != ({m},)")
            self.pred_lb = pred_lb.astype(np.float64)

        if pred_ub is None:
            self.pred_ub = np.full(m, np.inf, dtype=np.float64)
        else:
            pred_ub = self._to_numpy(pred_ub)
            if pred_ub.shape != (m,):
                raise ValueError(f"pred_ub shape {pred_ub.shape} != ({m},)")
            self.pred_ub = pred_ub.astype(np.float64)

        # State bounds (cached)
        if state_lb is not None:
            state_lb = self._to_numpy(state_lb)
            if state_lb.shape != (n,):
                raise ValueError(f"state_lb shape {state_lb.shape} != ({n},)")
            self.state_lb = state_lb.astype(np.float64)
        else:
            self.state_lb = None

        if state_ub is not None:
            state_ub = self._to_numpy(state_ub)
            if state_ub.shape != (n,):
                raise ValueError(f"state_ub shape {state_ub.shape} != ({n},)")
            self.state_ub = state_ub.astype(np.float64)
        else:
            self.state_ub = None

        self.outer_zono = outer_zono

    @property
    def is_symbolic(self) -> bool:
        """True if V contains SymPy symbolic expressions."""
        return self._is_symbolic

    @staticmethod
    def _to_numpy(arr):
        """Convert array-like (including torch tensors) to numpy array."""
        if arr is None:
            return None
        if hasattr(arr, "cpu"):  # PyTorch tensor
            return arr.cpu().numpy()
        return np.asarray(arr)

    @staticmethod
    def _detect_symbolic(V: np.ndarray) -> bool:
        """
        Detect if V contains SymPy symbolic expressions.

        Args:
            V: Generator matrix to check

        Returns:
            True if V contains at least one SymPy expression
        """
        if not SYMPY_AVAILABLE:
            return False

        # Check if V has object dtype (possible symbolic)
        if V.dtype != object:
            return False

        # Check if any element is a SymPy expression
        flat = V.flat
        for elem in flat:
            if isinstance(elem, sp.Basic):
                return True

        return False

    def _check_symbolic_operation(self, operation_name: str):
        """
        Raise error if attempting unsupported operation in symbolic mode.

        Args:
            operation_name: Name of the operation being attempted

        Raises:
            ValueError: If in symbolic mode and operation is not supported
        """
        if self.is_symbolic:
            raise ValueError(
                f"Cannot perform {operation_name} on symbolic Star. "
                f"Call to_numeric() first to evaluate symbolic expressions."
            )

    @classmethod
    def from_bounds(cls, lb: np.ndarray, ub: np.ndarray) -> "Star":
        """
        Create a Star from axis-aligned box bounds.

        Args:
            lb: Lower bounds (n,)
            ub: Upper bounds (n,)

        Returns:
            Star representing the box [lb, ub]
        """
        lb = cls._to_numpy(lb)
        ub = cls._to_numpy(ub)

        if lb.shape != ub.shape:
            raise ValueError(f"lb shape {lb.shape} != ub shape {ub.shape}")
        if lb.ndim != 1:
            raise ValueError(f"lb must be 1D, got shape {lb.shape}")

        n = lb.shape[0]
        center = (lb + ub) / 2
        radius = (ub - lb) / 2

        # V = [center | diag(radius)]
        V = np.column_stack([center, np.diag(radius)])

        # Constraints: -1 <= α <= 1
        C = np.vstack([np.eye(n), -np.eye(n)])
        d = np.ones(2 * n, dtype=np.float64)

        pred_lb = -np.ones(n, dtype=np.float64)
        pred_ub = np.ones(n, dtype=np.float64)

        return cls(V, C, d, pred_lb, pred_ub, lb, ub)

    def substitute(self, subs_dict: Dict[Any, Any]) -> "Star":
        """
        Substitute symbolic variables with values or other expressions.

        Args:
            subs_dict: Dictionary mapping SymPy symbols to replacement values/expressions

        Returns:
            New Star with substituted expressions

        Raises:
            ImportError: If SymPy is not available
            ValueError: If not in symbolic mode
        """
        if not SYMPY_AVAILABLE:
            raise ImportError("SymPy is required for symbolic operations")

        if not self.is_symbolic:
            raise ValueError("Cannot substitute on non-symbolic Star")

        # Substitute in V matrix
        V_new = np.empty_like(self.V, dtype=object)
        for i in range(self.V.shape[0]):
            for j in range(self.V.shape[1]):
                elem = self.V[i, j]
                if isinstance(elem, sp.Basic):
                    V_new[i, j] = elem.subs(subs_dict)
                else:
                    V_new[i, j] = elem

        return Star(
            V_new,
            self.C.copy(),
            self.d.copy(),
            self.pred_lb.copy(),
            self.pred_ub.copy(),
            outer_zono=None,
        )

    def to_numeric(self, alpha_values: Optional[np.ndarray] = None) -> "Star":
        """
        Evaluate symbolic expressions to obtain numeric Star.

        Args:
            alpha_values: Optional values for predicate variables (m,)
                         If None, uses midpoint of pred_lb and pred_ub

        Returns:
            Numeric Star with evaluated expressions

        Raises:
            ImportError: If SymPy is not available
            ValueError: If not in symbolic mode
        """
        if not SYMPY_AVAILABLE:
            raise ImportError("SymPy is required for symbolic operations")

        if not self.is_symbolic:
            # Already numeric, return copy
            return Star(
                self.V.copy(),
                self.C.copy(),
                self.d.copy(),
                self.pred_lb.copy(),
                self.pred_ub.copy(),
                self.state_lb.copy() if self.state_lb is not None else None,
                self.state_ub.copy() if self.state_ub is not None else None,
                self.outer_zono,
            )

        # Determine alpha values
        if alpha_values is None:
            # Use midpoint
            alpha_values = (self.pred_lb + self.pred_ub) / 2
        elif alpha_values.shape != (self.num_pred,):
            raise ValueError(
                f"alpha_values shape {alpha_values.shape} != ({self.num_pred},)"
            )

        # Create substitution dictionary using generic alpha symbols
        # Assumes symbolic expressions use sp.Symbol('alpha_0'), sp.Symbol('alpha_1'), etc.
        subs_dict = {
            sp.Symbol(f"alpha_{i}"): float(alpha_values[i])
            for i in range(self.num_pred)
        }

        # Evaluate V matrix
        V_new = np.zeros_like(self.V, dtype=np.float64)
        for i in range(self.V.shape[0]):
            for j in range(self.V.shape[1]):
                elem = self.V[i, j]
                if isinstance(elem, sp.Basic):
                    try:
                        V_new[i, j] = float(elem.subs(subs_dict))
                    except (TypeError, ValueError):
                        # If still symbolic after substitution, evaluate numerically
                        V_new[i, j] = float(elem.evalf(subs=subs_dict))
                else:
                    V_new[i, j] = float(elem)

        return Star(
            V_new,
            self.C.copy(),
            self.d.copy(),
            self.pred_lb.copy(),
            self.pred_ub.copy(),
            outer_zono=None,
        )

    def affine_map(self, W: np.ndarray, b: Optional[np.ndarray] = None) -> "Star":
        """
        Apply affine transformation W·x + b to the star set.

        Supports symbolic expressions: applies W to symbolic centers/generators element-wise.

        Args:
            W: Weight matrix (m, n)
            b: Bias vector (m,), optional

        Returns:
            Transformed Star set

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
                f"W shape {W.shape} incompatible with star dimension {self.dim}"
            )

        # V' = W · V (works for both numeric and symbolic)
        if self.is_symbolic:
            # For symbolic mode, perform matrix multiplication element-wise
            # This preserves SymPy expressions
            V_new = np.empty((W.shape[0], self.V.shape[1]), dtype=object)
            for i in range(W.shape[0]):
                for j in range(self.V.shape[1]):
                    # V_new[i, j] = sum(W[i, k] * self.V[k, j] for k in range(W.shape[1]))
                    elem = sum(W[i, k] * self.V[k, j] for k in range(W.shape[1]))
                    # Simplify if SymPy expression
                    if SYMPY_AVAILABLE and isinstance(elem, sp.Basic):
                        V_new[i, j] = sp.simplify(elem)
                    else:
                        V_new[i, j] = elem
        else:
            V_new = W @ self.V

        # Add bias to center if provided
        if b is not None:
            if b.shape != (W.shape[0],):
                raise ValueError(f"b shape {b.shape} != ({W.shape[0]},)")
            if self.is_symbolic:
                for i in range(len(b)):
                    V_new[i, 0] = V_new[i, 0] + b[i]
                    if SYMPY_AVAILABLE and isinstance(V_new[i, 0], sp.Basic):
                        V_new[i, 0] = sp.simplify(V_new[i, 0])
            else:
                V_new[:, 0] += b

        # Constraints remain unchanged
        return Star(
            V_new,
            self.C.copy(),
            self.d.copy(),
            self.pred_lb.copy(),
            self.pred_ub.copy(),
            outer_zono=None,  # Invalidate cached zonotope
        )

    def _solve_lp(
        self, f: np.ndarray, minimize: bool = True, lp_solver: str = "default"
    ) -> Optional[float]:
        """
        Solve LP: min/max f^T·α subject to C·α ≤ d and pred_lb ≤ α ≤ pred_ub.

        Args:
            f: Objective coefficient vector (m,)
            minimize: If True, minimize; else maximize
            lp_solver: Solver name ('default' uses scipy HiGHS)

        Returns:
            Optimal objective value, or None if infeasible

        Raises:
            ValueError: If attempting LP on symbolic Star
        """
        self._check_symbolic_operation("LP solving")

        if lp_solver not in ["default", "scipy", "scipy-highs"]:
            raise NotImplementedError(f"LP solver '{lp_solver}' not implemented")

        # Bounds: pred_lb <= α <= pred_ub
        bounds = list(zip(self.pred_lb, self.pred_ub))

        # Robust solve: a small input perturbation can make C·α ≤ d numerically
        # thin, which HiGHS reports as infeasible even when the set is non-empty.
        # robust_solve_bound solves exactly when possible and otherwise rescues
        # the bound with a minimal, sound, scale-aware relaxation (recorded in
        # slack_used). See lp_solve.py.
        A_ub = self.C if self.C.shape[0] > 0 else None
        b_ub = self.d if self.C.shape[0] > 0 else None

        result = robust_solve_bound(
            f,
            bounds,
            A_ub=A_ub,
            b_ub=b_ub,
            maximize=not minimize,
            warn_context="Star._solve_lp",
        )
        self._last_lp_slack = result.slack_used

        if result.status == "optimal":
            return result.value
        return None

    def get_range(self, i: int, lp_solver: str = "default") -> Tuple[float, float]:
        """
        Compute exact bounds for dimension i via LP.

        Args:
            i: Dimension index
            lp_solver: LP solver to use

        Returns:
            (min_i, max_i) for dimension i

        Raises:
            ValueError: If LP is infeasible
        """
        if i < 0 or i >= self.dim:
            raise ValueError(f"Dimension {i} out of range [0, {self.dim})")

        # Special case: constant Star (no predicate variables)
        # V shape is (dim, 1), so no generators
        if self.V.shape[1] == 1:
            # Constant value, min = max = center
            val = self.V[i, 0]
            return (val, val)

        # x_i = V[i, 0] + V[i, 1:] · α
        # Objective: V[i, 1:] (generators for dimension i)
        f = self.V[i, 1:]

        min_val = self._solve_lp(f, minimize=True, lp_solver=lp_solver)
        max_val = self._solve_lp(f, minimize=False, lp_solver=lp_solver)

        if min_val is None or max_val is None:
            # robust_solve_bound only returns None after exact solves AND a
            # progressive scale-aware relaxation all fail — i.e. the set is
            # genuinely (not merely numerically) empty.
            raise ValueError(
                "Star set has genuinely infeasible constraints "
                "(empty after robust relaxation)"
            )

        # Add center offset
        min_val += self.V[i, 0]
        max_val += self.V[i, 0]

        return (min_val, max_val)

    def estimate_range(self, i: int) -> Tuple[float, float]:
        """
        Estimate bounds for dimension i using predicate bounds (fast, no LP).

        Args:
            i: Dimension index

        Returns:
            (min_est, max_est) over-approximation for dimension i
        """
        if i < 0 or i >= self.dim:
            raise ValueError(f"Dimension {i} out of range [0, {self.dim})")

        center = self.V[i, 0]
        generators = self.V[i, 1:]

        # Interval arithmetic: center + sum of generator ranges
        lb_contrib = np.where(
            generators >= 0, generators * self.pred_lb, generators * self.pred_ub
        )
        ub_contrib = np.where(
            generators >= 0, generators * self.pred_ub, generators * self.pred_lb
        )

        min_est = center + np.sum(lb_contrib)
        max_est = center + np.sum(ub_contrib)

        return (min_est, max_est)

    def estimate_ranges(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Estimate bounds for all dimensions using predicate bounds.

        Returns:
            (lb, ub) arrays of shape (n,)

        Side Effects:
            Updates self.state_lb and self.state_ub
        """
        center = self.V[:, 0]
        generators = self.V[:, 1:]

        # Vectorized interval arithmetic
        lb_contrib = np.where(
            generators >= 0,
            generators * self.pred_lb[None, :],
            generators * self.pred_ub[None, :],
        )
        ub_contrib = np.where(
            generators >= 0,
            generators * self.pred_ub[None, :],
            generators * self.pred_lb[None, :],
        )

        lb = center + np.sum(lb_contrib, axis=1)
        ub = center + np.sum(ub_contrib, axis=1)

        self.state_lb = lb
        self.state_ub = ub

        return (lb, ub)

    def _get_ranges_parallel(
        self, lp_solver: str = "default", n_workers: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute exact ranges in parallel using ThreadPoolExecutor.

        Args:
            lp_solver: LP solver to use
            n_workers: Number of worker threads (None = auto-detect)

        Returns:
            (lb, ub) arrays of shape (n,)
        """
        import os

        if n_workers is None:
            n_workers = os.cpu_count()

        def solve_dim(i):
            return self.get_range(i, lp_solver)

        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            results = list(executor.map(solve_dim, range(self.dim)))

        lb = np.array([r[0] for r in results], dtype=np.float64)
        ub = np.array([r[1] for r in results], dtype=np.float64)

        return (lb, ub)

    def get_ranges(
        self,
        lp_solver: str = "default",
        parallel: Optional[bool] = None,
        n_workers: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute exact bounds for all dimensions via LP.

        Args:
            lp_solver: LP solver to use
            parallel: If True, use parallel solving; if None, auto-decide
            n_workers: Number of worker threads (for parallel mode)

        Returns:
            (lb, ub) arrays of shape (n,)
        """
        if parallel is None:
            parallel = self.dim > 10  # Auto-enable for large dimensions

        if parallel:
            return self._get_ranges_parallel(lp_solver, n_workers)
        else:
            lb = np.zeros(self.dim, dtype=np.float64)
            ub = np.zeros(self.dim, dtype=np.float64)
            for i in range(self.dim):
                lb[i], ub[i] = self.get_range(i, lp_solver)
            return (lb, ub)

    def get_box(self, lp_solver: str = "default") -> Tuple[np.ndarray, np.ndarray]:
        """
        Get exact axis-aligned bounding box via LP.

        Args:
            lp_solver: LP solver to use

        Returns:
            (lb, ub) tuple of numpy arrays
        """
        return self.get_ranges(lp_solver=lp_solver)

    def is_empty_set(self, lp_solver: str = "default") -> bool:
        """
        Check if the star set is empty (infeasible constraints).

        Args:
            lp_solver: LP solver to use

        Returns:
            True if constraints are infeasible, False otherwise
        """
        # Try to solve a feasibility LP (minimize 0)
        f = np.zeros(self.num_pred, dtype=np.float64)
        result = self._solve_lp(f, minimize=True, lp_solver=lp_solver)
        return result is None

    def contains(self, x: np.ndarray, lp_solver: str = "default") -> bool:
        """
        Check if point x is contained in the star set.

        Args:
            x: Point to check (n,)
            lp_solver: LP solver to use

        Returns:
            True if x is in the star set, False otherwise
        """
        x = self._to_numpy(x)
        if x.shape != (self.dim,):
            raise ValueError(f"x shape {x.shape} != ({self.dim},)")

        # Check if exists α such that V·[1; α] = x and C·α ≤ d
        # Equivalently: V[:, 1:] · α = x - V[:, 0] and C·α ≤ d

        target = x - self.V[:, 0]
        generators = self.V[:, 1:]

        # If m < n, system is underdetermined; use least-squares to check feasibility
        # If m >= n, solve linear system

        try:
            # Solve generators · α = target for α
            if self.num_pred >= self.dim:
                # Over-determined or square system
                alpha, residual, rank, _ = np.linalg.lstsq(
                    generators, target, rcond=None
                )
                if residual.size > 0 and residual[0] > 1e-6:
                    return False  # No exact solution
            else:
                # Under-determined: use minimum norm solution
                alpha = np.linalg.lstsq(generators, target, rcond=None)[0]

            # Check if alpha satisfies constraints
            if np.any(self.C @ alpha > self.d + 1e-6):
                return False
            if np.any(alpha < self.pred_lb - 1e-6) or np.any(
                alpha > self.pred_ub + 1e-6
            ):
                return False

            return True

        except np.linalg.LinAlgError:
            return False

    def intersect_half_space(self, H: np.ndarray, g: float) -> "Star":
        """
        Intersect star with half-space H·x ≤ g.

        Args:
            H: Hyperplane normal (n,)
            g: Bound scalar

        Returns:
            New Star with added constraint

        Raises:
            ValueError: If dimensions are incompatible
        """
        H = self._to_numpy(H)
        if H.shape != (self.dim,):
            raise ValueError(f"H shape {H.shape} != ({self.dim},)")

        # H·x ≤ g where x = V·[1; α]
        # H·V·[1; α] ≤ g
        # H·V[:, 0] + H·V[:, 1:]·α ≤ g
        # H·V[:, 1:]·α ≤ g - H·V[:, 0]

        H_alpha = H @ self.V[:, 1:]  # (m,)
        g_alpha = g - H @ self.V[:, 0]  # scalar

        # Add new constraint
        C_new = np.vstack([self.C, H_alpha.reshape(1, -1)])
        d_new = np.append(self.d, g_alpha)

        return Star(
            self.V.copy(),
            C_new,
            d_new,
            self.pred_lb.copy(),
            self.pred_ub.copy(),
        )

    def minkowski_sum(self, other: "Star", tolerance: float = 1e-9) -> "Star":
        """
        Compute Minkowski sum of two star sets (over-approximation).

        Optimized for identical constraints case (common when deriving from same input Star):
        - If norm(C1 - C2) + norm(d1 - d2) < tolerance, use element-wise generator addition
        - Otherwise, use block-diagonal constraint stacking

        Based on MATLAB NNV Star implementation.

        Args:
            other: Another Star set
            tolerance: Threshold for detecting identical constraints (default: 1e-9)

        Returns:
            Star representing {x1 + x2 | x1 ∈ self, x2 ∈ other}

        Raises:
            ValueError: If dimensions don't match
        """
        if other.dim != self.dim:
            raise ValueError(f"Star dimensions must match: {self.dim} != {other.dim}")

        c1 = self.V[:, 0]
        c2 = other.V[:, 0]

        # Add centers (works for both numeric and symbolic)
        if self.is_symbolic or other.is_symbolic:
            c_new = np.empty(self.dim, dtype=object)
            for i in range(self.dim):
                c_new[i] = c1[i] + c2[i]
                if SYMPY_AVAILABLE and isinstance(c_new[i], sp.Basic):
                    c_new[i] = sp.simplify(c_new[i])
        else:
            c_new = c1 + c2

        V1_gen = self.V[:, 1:]
        V2_gen = other.V[:, 1:]

        # Check if constraints are identical (optimized case)
        identical_constraints = False
        if (
            self.num_pred == other.num_pred
            and self.num_constraints == other.num_constraints
        ):
            # Check constraint matrices and bounds. Use np.allclose (not a norm
            # of the difference): predicate bounds are routinely +-inf for
            # unbounded predicates, and inf - inf = nan would make the norm nan,
            # so identical (both-inf) bounds were never detected as identical and
            # the optimization was silently skipped. np.allclose treats matching
            # infinities as equal and compares finite entries within tolerance.
            identical_constraints = (
                np.allclose(self.C, other.C, rtol=0.0, atol=tolerance)
                and np.allclose(self.d, other.d, rtol=0.0, atol=tolerance)
                and np.allclose(self.pred_lb, other.pred_lb, rtol=0.0, atol=tolerance)
                and np.allclose(self.pred_ub, other.pred_ub, rtol=0.0, atol=tolerance)
            )

        if identical_constraints:
            # Optimized case: Same constraints, add generators element-wise
            # V_new = [c1 + c2, V1 + V2], C unchanged
            if self.is_symbolic or other.is_symbolic:
                V_gen_new = np.empty_like(V1_gen, dtype=object)
                for i in range(V1_gen.shape[0]):
                    for j in range(V1_gen.shape[1]):
                        V_gen_new[i, j] = V1_gen[i, j] + V2_gen[i, j]
                        if SYMPY_AVAILABLE and isinstance(V_gen_new[i, j], sp.Basic):
                            V_gen_new[i, j] = sp.simplify(V_gen_new[i, j])
            else:
                V_gen_new = V1_gen + V2_gen

            V_new = np.column_stack([c_new, V_gen_new])

            # Constraints unchanged
            return Star(
                V_new,
                self.C.copy(),
                self.d.copy(),
                self.pred_lb.copy(),
                self.pred_ub.copy(),
            )
        else:
            # General case: Different constraints, use block-diagonal stacking
            # V_new = [c1 + c2 | V1 | V2], C_new = diag(C1, C2)
            V_new = np.column_stack([c_new, V1_gen, V2_gen])

            # Block-diagonal constraints
            m1 = self.num_pred
            m2 = other.num_pred
            C1_padded = np.column_stack([self.C, np.zeros((self.num_constraints, m2))])
            C2_padded = np.column_stack(
                [np.zeros((other.num_constraints, m1)), other.C]
            )
            C_new = np.vstack([C1_padded, C2_padded])
            d_new = np.concatenate([self.d, other.d])

            # Predicate bounds
            pred_lb_new = np.concatenate([self.pred_lb, other.pred_lb])
            pred_ub_new = np.concatenate([self.pred_ub, other.pred_ub])

            return Star(V_new, C_new, d_new, pred_lb_new, pred_ub_new)

    def convex_hull(self, other: "Star") -> "Star":
        """
        Compute over-approximation of convex hull of two stars.

        Args:
            other: Another Star set

        Returns:
            Star over-approximating conv(self ∪ other)

        Raises:
            ValueError: If dimensions don't match
        """
        if other.dim != self.dim:
            raise ValueError(f"Star dimensions must match: {self.dim} != {other.dim}")

        # Over-approximation: add λ ∈ [-1, 1] as additional predicate
        # hull ⊇ {λ·x1 + (1-λ)·x2 | x1 ∈ self, x2 ∈ other, λ ∈ [0, 1]}
        # We use wider range [-1, 1] for simplicity

        c1 = self.V[:, 0]
        c2 = other.V[:, 0]

        # New center: midpoint
        c_new = (c1 + c2) / 2

        # New generators: [V1_gen | V2_gen | (c1 - c2) / 2]
        V1_gen = self.V[:, 1:]
        V2_gen = other.V[:, 1:]
        diff_gen = ((c1 - c2) / 2).reshape(-1, 1)

        V_new = np.column_stack([c_new, V1_gen, V2_gen, diff_gen])

        # Block-diagonal constraints for α1, α2, plus λ ∈ [-1, 1]
        m1 = self.num_pred
        m2 = other.num_pred

        C1_padded = np.column_stack([self.C, np.zeros((self.num_constraints, m2 + 1))])
        C2_padded = np.column_stack(
            [
                np.zeros((other.num_constraints, m1)),
                other.C,
                np.zeros((other.num_constraints, 1)),
            ]
        )

        # Constraints for λ: -1 <= λ <= 1
        C_lambda = np.array([[0.0] * (m1 + m2) + [1.0], [0.0] * (m1 + m2) + [-1.0]])

        C_new = np.vstack([C1_padded, C2_padded, C_lambda])
        d_new = np.concatenate([self.d, other.d, [1.0, 1.0]])

        # Predicate bounds
        pred_lb_new = np.concatenate([self.pred_lb, other.pred_lb, [-1.0]])
        pred_ub_new = np.concatenate([self.pred_ub, other.pred_ub, [1.0]])

        return Star(V_new, C_new, d_new, pred_lb_new, pred_ub_new)

    def sample(self, N: int) -> np.ndarray:
        """
        Sample N points from the star set using rejection sampling.

        Args:
            N: Number of samples

        Returns:
            Array of shape (N, n) with sampled points

        Raises:
            RuntimeError: If acceptance rate is too low
        """
        if self.state_lb is None or self.state_ub is None:
            self.estimate_ranges()

        samples = []
        attempts = 0
        max_attempts = N * 1000

        while len(samples) < N and attempts < max_attempts:
            # Sample uniformly in estimated box
            x = np.random.uniform(self.state_lb, self.state_ub)
            attempts += 1

            if self.contains(x):
                samples.append(x)

        if len(samples) < N:
            warnings.warn(
                f"Only generated {len(samples)}/{N} samples after {attempts} attempts. "
                f"Consider calling estimate_ranges() to tighten bounds first.",
                UserWarning,
            )

        if not samples:
            raise RuntimeError("Failed to generate any samples")

        return np.array(samples, dtype=np.float64)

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
        if h * w * c != self.dim:
            raise ValueError(
                f"Image dimensions {h}x{w}x{c} = {h*w*c} != star dimension {self.dim}"
            )

        from .image_star import ImageStar

        return ImageStar(
            self.V.copy(),
            self.C.copy(),
            self.d.copy(),
            self.pred_lb.copy(),
            self.pred_ub.copy(),
            h,
            w,
            c,
        )
