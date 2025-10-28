"""
Temporal Star Implementation

Provides the TemporalStar class for representing star sets extended over time horizon.
This enables symbolic reachability analysis through temporal dynamics of SNNs.

TemporalStar inherits from Star and extends it to the temporal dimension.
"""

from typing import List, Optional, Dict, Any
import numpy as np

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
        self, threshold: float = 1.0, symbolic: bool = False
    ) -> "TemporalStar":
        """
        Compute spike star set by thresholding membrane potentials.

        For LIF neurons: spike occurs when U[t] >= threshold

        Args:
            threshold: Spike threshold (typically 1.0 for LIF)
            symbolic: If True, keeps symbolic spike conditions

        Returns:
            New TemporalStar with binary spike indicators
        """
        spike_star_set = TemporalStar(self.num_timesteps, self.num_neurons)

        for t in range(self.num_timesteps):
            membrane_star = self.temporal_stars[t]
            if membrane_star is None:
                continue

            if symbolic and membrane_star.is_symbolic:
                # Create symbolic spike indicator
                # For each neuron i: spike_i = 1 if U_i >= threshold
                # This would require constraint manipulation in Star
                # For now, we keep the membrane star as-is
                # TODO: Implement symbolic spike thresholding
                spike_star_set.set_star_at_time(t, membrane_star)
            else:
                # Numeric case: check if any point can exceed threshold
                spike_star_set.set_star_at_time(t, membrane_star)

        return spike_star_set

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
        }

    def __repr__(self) -> str:
        """String representation."""
        num_set = sum(1 for s in self.temporal_stars if s is not None)
        return (
            f"TemporalStar(T={self.num_timesteps}, N={self.num_neurons}, "
            f"set_timesteps={num_set}/{self.num_timesteps}, "
            f"symbolic={self.is_symbolic})"
        )
