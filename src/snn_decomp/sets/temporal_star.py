"""
Temporal Star Implementation

Provides the TemporalStar class for representing star sets extended over time horizon.
This enables symbolic reachability analysis through temporal dynamics of SNNs.

TemporalStar inherits from Star and extends it to the temporal dimension.
"""

from typing import List, Optional, Dict, Any
import numpy as np

from .lp_solve import robust_is_feasible

try:
    import sympy as sp

    SYMPY_AVAILABLE = True
except ImportError:
    SYMPY_AVAILABLE = False
    sp = None

from .star import Star


class TemporalStar(Star):
    """
    Star set extended over time horizon for spike-based reachability.

    Inherits from Star and extends it with temporal dimension (T × N).
    Represents temporal evolution of star sets through SNN layers:
    - Each timestep t has an associated Star representing reachable states
    - Supports symbolic expressions for spike times and membrane potentials
    - Tracks LIF dynamics symbolically through effective synapses

    Attributes (inherited from Star):
        V, C, d, pred_lb, pred_ub, state_lb, state_ub: Star attributes

    Attributes (new for TemporalStar):
        num_timesteps: Number of time steps (T)
        num_neurons: Number of neurons (N)
        temporal_stars: List of Star sets, one per timestep
    """

    def __init__(
        self,
        num_timesteps: int,
        num_neurons: int,
        initial_star: Optional[Star] = None,
    ):
        """
        Initialize TemporalStar.

        Args:
            num_timesteps: Total number of time steps
            num_neurons: Number of neurons in the layer
            initial_star: Optional initial Star set (t=0)

        Note:
            The base Star is initialized with a minimal representation.
            Actual temporal stars are stored in temporal_stars list.
        """
        # Initialize base Star with minimal representation
        # We use a trivial Star: x = V*[1] = 0 vector (no generators, no constraints)
        V_base = np.zeros((num_neurons, 1), dtype=np.float64)
        C_base = np.zeros((0, 0), dtype=np.float64)
        d_base = np.zeros(0, dtype=np.float64)

        super().__init__(V=V_base, C=C_base, d=d_base)

        # Temporal-specific attributes
        self.num_timesteps = num_timesteps
        self.num_neurons = num_neurons

        # Initialize temporal stars (one per timestep)
        self.temporal_stars: List[Optional[Star]] = [None] * num_timesteps
        self.temporal_spike_regions: List[Optional[List[Star]]] = [None] * num_timesteps

        if initial_star is not None:
            if initial_star.dim != num_neurons:
                raise ValueError(
                    f"Initial star dimension {initial_star.dim} "
                    f"!= num_neurons {num_neurons}"
                )
            self.temporal_stars[0] = initial_star
            # Update base Star to match initial star
            self.V = initial_star.V
            self.C = initial_star.C
            self.d = initial_star.d
            self._is_symbolic = initial_star.is_symbolic

        self._is_symbolic = (
            initial_star.is_symbolic if initial_star is not None else False
        )

    @property
    def is_symbolic(self) -> bool:
        """True if any temporal star contains symbolic expressions."""
        return self._is_symbolic

    def set_star_at_time(self, t: int, star: Star):
        """
        Set star set at specific timestep.

        Args:
            t: Timestep index
            star: Star set for this timestep

        Raises:
            ValueError: If t out of range or star dimension mismatch
        """
        if t < 0 or t >= self.num_timesteps:
            raise ValueError(f"Timestep {t} out of range [0, {self.num_timesteps})")

        if star.dim != self.num_neurons:
            raise ValueError(
                f"Star dimension {star.dim} != num_neurons {self.num_neurons}"
            )

        self.temporal_stars[t] = star

        # Update symbolic flag
        if star.is_symbolic:
            self._is_symbolic = True

        # Update base Star to most recent timestep
        self.V = star.V
        self.C = star.C
        self.d = star.d

    def get_star_at_time(self, t: int) -> Optional[Star]:
        """
        Get star set at specific timestep.

        Args:
            t: Timestep index

        Returns:
            Star set at timestep t, or None if not yet computed
        """
        if t < 0 or t >= self.num_timesteps:
            raise ValueError(f"Timestep {t} out of range [0, {self.num_timesteps})")
        return self.temporal_stars[t]

    def compute_spike_star(
        self,
        threshold: float = 1.0,
        symbolic: bool = False,
        max_symbolic_branches: int = 64,
        strict_epsilon: float = 1e-9,
    ) -> "TemporalStar":
        """
        Compute spike star set by thresholding membrane potentials.

        For LIF neurons, spike occurs when U[t] >= threshold

        Args:
            threshold: Spike threshold (typically 1.0 for LIF)
            symbolic: If True, keeps symbolic spike conditions
            max_symbolic_branches: Maximum branch count for exact symbolic splitting
            strict_epsilon: Strictness margin for off-branch inequality (U <= theta-eps)

        Returns:
            New TemporalStar with binary spike indicators
        """
        spike_star_set = TemporalStar(self.num_timesteps, self.num_neurons)

        for t in range(self.num_timesteps):
            membrane_star = self.temporal_stars[t]
            if membrane_star is None:
                continue

            if symbolic and membrane_star.is_symbolic:
                region_stars = self._compute_symbolic_spike_regions(
                    membrane_star=membrane_star,
                    threshold=threshold,
                    max_symbolic_branches=max_symbolic_branches,
                    strict_epsilon=strict_epsilon,
                )
                spike_star_set.temporal_spike_regions[t] = region_stars

                if region_stars is None:
                    merged_spike_star = self._build_relaxed_spike_star_from_bounds(
                        membrane_star=membrane_star,
                        threshold=threshold,
                    )
                else:
                    merged_spike_star = self._merge_spike_region_stars(region_stars)

                spike_star_set.set_star_at_time(t, merged_spike_star)
            else:
                # Numeric/relaxed case: build a threshold-aware over-approximate spike star
                relaxed_spike_star = self._build_relaxed_spike_star_from_bounds(
                    membrane_star=membrane_star,
                    threshold=threshold,
                )
                spike_star_set.set_star_at_time(t, relaxed_spike_star)

        return spike_star_set

    def _as_float_vector(self, values: np.ndarray, context: str) -> np.ndarray:
        """Convert vector-like values to float64, raising clear errors on failure."""
        try:
            return np.asarray([float(v) for v in values], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Cannot convert {context} to numeric float values. "
                f"This first symbolic thresholding implementation expects affine numeric coefficients."
            ) from exc

    def _get_membrane_bounds(self, membrane_star: Star) -> tuple[np.ndarray, np.ndarray]:
        """
        Get membrane bounds, preferring cached bounds and otherwise estimating
        via interval arithmetic on affine coefficients.
        """
        if membrane_star.state_lb is not None and membrane_star.state_ub is not None:
            return membrane_star.state_lb.copy(), membrane_star.state_ub.copy()

        center = self._as_float_vector(membrane_star.V[:, 0], "membrane star centers")

        if membrane_star.V.shape[1] == 1:
            lb = center.copy()
            ub = center.copy()
            membrane_star.state_lb = lb
            membrane_star.state_ub = ub
            return lb, ub

        generators = np.asarray(
            [
                [float(membrane_star.V[i, j]) for j in range(1, membrane_star.V.shape[1])]
                for i in range(membrane_star.dim)
            ],
            dtype=np.float64,
        )

        pred_lb = membrane_star.pred_lb
        pred_ub = membrane_star.pred_ub

        lb_contrib = np.where(
            generators >= 0,
            generators * pred_lb[None, :],
            generators * pred_ub[None, :],
        )
        ub_contrib = np.where(
            generators >= 0,
            generators * pred_ub[None, :],
            generators * pred_lb[None, :],
        )

        lb = center + np.sum(lb_contrib, axis=1)
        ub = center + np.sum(ub_contrib, axis=1)

        membrane_star.state_lb = lb
        membrane_star.state_ub = ub
        return lb, ub

    def _build_threshold_constraint(
        self,
        membrane_star: Star,
        neuron_idx: int,
        threshold: float,
        spike_on: bool,
        strict_epsilon: float,
    ) -> tuple[np.ndarray, float]:
        """
        Build a linear constraint over predicates for one neuron's threshold decision.

        For membrane row U_i = c_i + g_i · alpha:
        - spike_on=True  => U_i >= threshold  => -g_i · alpha <= c_i - threshold
        - spike_on=False => U_i <= threshold-e =>  g_i · alpha <= threshold-e-c_i
        """
        num_pred = membrane_star.V.shape[1] - 1
        center_i = float(membrane_star.V[neuron_idx, 0])

        if num_pred == 0:
            coeffs = np.zeros(0, dtype=np.float64)
        else:
            coeffs = np.asarray(
                [float(membrane_star.V[neuron_idx, j]) for j in range(1, num_pred + 1)],
                dtype=np.float64,
            )

        if spike_on:
            return -coeffs, center_i - threshold

        return coeffs, (threshold - strict_epsilon) - center_i

    def _is_constraint_system_feasible(
        self,
        C: np.ndarray,
        d: np.ndarray,
        pred_lb: np.ndarray,
        pred_ub: np.ndarray,
    ) -> bool:
        """Feasibility check for C·alpha <= d with box predicate bounds.

        Uses the relaxation-aware robust check so a numerically-empty (but
        mathematically non-empty) branch is not falsely declared infeasible.
        Dropping a real branch here would lose reachable states, so treating
        such branches as feasible is the sound (over-approximating) choice.
        """
        num_pred = pred_lb.shape[0]

        if num_pred == 0:
            if C.shape[0] == 0:
                return True
            return bool(np.all(d >= -1e-10))

        bounds = list(zip(pred_lb, pred_ub))
        feasible, _ = robust_is_feasible(
            bounds,
            A_ub=C if C.shape[0] > 0 else None,
            b_ub=d if d.shape[0] > 0 else None,
            n_vars=num_pred,
            warn_context="TemporalStar branch feasibility",
        )
        return feasible

    def _build_constant_spike_star(
        self,
        spike_pattern: np.ndarray,
        source_star: Star,
        C: np.ndarray,
        d: np.ndarray,
    ) -> Star:
        """Create a Star with constant binary spike center and zero generators."""
        num_pred = source_star.V.shape[1] - 1
        V_spike = np.zeros((self.num_neurons, num_pred + 1), dtype=np.float64)
        V_spike[:, 0] = spike_pattern.astype(np.float64)

        return Star(
            V=V_spike,
            C=C,
            d=d,
            pred_lb=source_star.pred_lb.copy(),
            pred_ub=source_star.pred_ub.copy(),
            state_lb=spike_pattern.astype(np.float64),
            state_ub=spike_pattern.astype(np.float64),
        )

    def _build_relaxed_spike_star_from_bounds(
        self,
        membrane_star: Star,
        threshold: float,
    ) -> Star:
        """
        Build threshold-aware relaxed spike Star using only membrane bounds.

        Definite-off neurons map to 0, definite-on neurons map to 1, ambiguous map to [0, 1].
        """
        lb, ub = self._get_membrane_bounds(membrane_star)

        spike_lb = np.zeros(self.num_neurons, dtype=np.float64)
        spike_ub = np.zeros(self.num_neurons, dtype=np.float64)

        definite_on = lb >= threshold
        definite_off = ub < threshold
        ambiguous = ~(definite_on | definite_off)

        spike_lb[definite_on] = 1.0
        spike_ub[definite_on] = 1.0
        spike_lb[definite_off] = 0.0
        spike_ub[definite_off] = 0.0
        spike_lb[ambiguous] = 0.0
        spike_ub[ambiguous] = 1.0

        return Star.from_bounds(spike_lb, spike_ub)

    def _compute_symbolic_spike_regions(
        self,
        membrane_star: Star,
        threshold: float,
        max_symbolic_branches: int,
        strict_epsilon: float,
    ) -> Optional[List[Star]]:
        """
        Enumerate feasible threshold branches for symbolic membrane stars.

        Returns:
            List of exact constant spike Stars for feasible branches, or None if
            branch count exceeds max_symbolic_branches (caller should use relaxed fallback).
        """
        lb, ub = self._get_membrane_bounds(membrane_star)

        definite_on = lb >= threshold
        definite_off = ub < threshold
        ambiguous_indices = [
            i
            for i in range(self.num_neurons)
            if not definite_on[i] and not definite_off[i]
        ]

        num_ambiguous = len(ambiguous_indices)
        branch_count = 2**num_ambiguous
        if branch_count > max_symbolic_branches:
            return None

        region_stars: List[Star] = []

        for branch_idx in range(branch_count):
            spike_pattern = np.zeros(self.num_neurons, dtype=np.float64)
            spike_pattern[definite_on] = 1.0

            C_rows = [membrane_star.C.copy()] if membrane_star.C.shape[0] > 0 else []
            d_vals = [membrane_star.d.copy()] if membrane_star.d.shape[0] > 0 else []

            for local_idx, neuron_idx in enumerate(ambiguous_indices):
                spike_on = ((branch_idx >> local_idx) & 1) == 1
                if spike_on:
                    spike_pattern[neuron_idx] = 1.0

                coeffs, bound = self._build_threshold_constraint(
                    membrane_star=membrane_star,
                    neuron_idx=neuron_idx,
                    threshold=threshold,
                    spike_on=spike_on,
                    strict_epsilon=strict_epsilon,
                )
                C_rows.append(coeffs[None, :])
                d_vals.append(np.array([bound], dtype=np.float64))

            C_new = (
                np.vstack(C_rows)
                if len(C_rows) > 0
                else np.zeros((0, membrane_star.V.shape[1] - 1), dtype=np.float64)
            )
            d_new = (
                np.concatenate(d_vals)
                if len(d_vals) > 0
                else np.zeros(0, dtype=np.float64)
            )

            if not self._is_constraint_system_feasible(
                C=C_new,
                d=d_new,
                pred_lb=membrane_star.pred_lb,
                pred_ub=membrane_star.pred_ub,
            ):
                continue

            region_star = self._build_constant_spike_star(
                spike_pattern=spike_pattern,
                source_star=membrane_star,
                C=C_new,
                d=d_new,
            )
            region_stars.append(region_star)

        return region_stars

    def _merge_spike_region_stars(self, region_stars: List[Star]) -> Star:
        """
        Merge per-region spike stars into one Star for API compatibility.

        If only one region exists, keep it exact. Otherwise return a box
        over-approximating union of constant spike patterns.
        """
        if len(region_stars) == 0:
            return Star.from_bounds(
                np.zeros(self.num_neurons, dtype=np.float64),
                np.zeros(self.num_neurons, dtype=np.float64),
            )

        if len(region_stars) == 1:
            return region_stars[0]

        patterns = np.stack(
            [
                np.asarray([float(v) for v in region_star.V[:, 0]], dtype=np.float64)
                for region_star in region_stars
            ],
            axis=0,
        )
        spike_lb = patterns.min(axis=0)
        spike_ub = patterns.max(axis=0)
        return Star.from_bounds(spike_lb, spike_ub)

    def accumulate_over_time(self) -> Star:
        """
        Accumulate all temporal stars into single Star via Minkowski sum.

        Returns:
            Star representing union of all reachable states across time

        Raises:
            RuntimeError: If no temporal stars have been set
        """
        non_none_stars = [s for s in self.temporal_stars if s is not None]

        if len(non_none_stars) == 0:
            raise RuntimeError("No temporal stars to accumulate")

        # Start with first star
        accumulated = non_none_stars[0]

        # Add all subsequent stars via Minkowski sum
        for star in non_none_stars[1:]:
            accumulated = accumulated.minkowski_sum(star)

        return accumulated

    def get_bounds_over_time(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute lower and upper bounds for each neuron across all time.

        Returns:
            Tuple of (lb, ub) arrays of shape (num_neurons,)
        """
        all_lbs = []
        all_ubs = []

        for t in range(self.num_timesteps):
            star = self.temporal_stars[t]
            if star is None:
                continue

            if star.state_lb is not None and star.state_ub is not None:
                all_lbs.append(star.state_lb)
                all_ubs.append(star.state_ub)
            else:
                # Estimate ranges
                lb, ub = star.estimate_ranges()
                all_lbs.append(lb)
                all_ubs.append(ub)

        if len(all_lbs) == 0:
            return (
                np.zeros(self.num_neurons),
                np.zeros(self.num_neurons),
            )

        # Take min of lbs and max of ubs across time
        lb_overall = np.min(np.stack(all_lbs, axis=0), axis=0)
        ub_overall = np.max(np.stack(all_ubs, axis=0), axis=0)

        return (lb_overall, ub_overall)

    def to_dict(self) -> Dict[str, Any]:
        """
        Serialize to dictionary representation.

        Returns:
            Dictionary with timesteps and star representations
        """
        return {
            "num_timesteps": self.num_timesteps,
            "num_neurons": self.num_neurons,
            "is_symbolic": self.is_symbolic,
            "temporal_stars": [
                {
                    "timestep": t,
                    "has_star": self.temporal_stars[t] is not None,
                    "is_symbolic": (
                        self.temporal_stars[t].is_symbolic
                        if self.temporal_stars[t] is not None
                        else False
                    ),
                }
                for t in range(self.num_timesteps)
            ],
            "temporal_spike_regions": [
                {
                    "timestep": t,
                    "num_regions": (
                        len(self.temporal_spike_regions[t])
                        if self.temporal_spike_regions[t] is not None
                        else 0
                    ),
                }
                for t in range(self.num_timesteps)
            ],
        }

    def __repr__(self) -> str:
        """String representation."""
        num_set = sum(1 for s in self.temporal_stars if s is not None)
        return (
            f"TemporalStar(T={self.num_timesteps}, N={self.num_neurons}, "
            f"set_timesteps={num_set}/{self.num_timesteps}, "
            f"symbolic={self.is_symbolic})"
        )
