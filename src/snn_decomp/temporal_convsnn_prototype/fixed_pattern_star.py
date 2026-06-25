from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .firing_time_pattern import FiringTimePattern


@dataclass(frozen=True)
class FixedIFPatternStarRegion:
    """
    Star predicate region realizing one fixed IF firing-time pattern.
    """

    pattern: FiringTimePattern
    refined_star: object
    pre_reset_membrane_stars: tuple[object, ...]
    spike_stars: tuple[object, ...]


def refine_star_to_fixed_if_pattern(
    *,
    base_star: object,
    current_stars: tuple[object, ...],
    pattern: FiringTimePattern,
    threshold: float = 1.0,
    off_epsilon: float = 0.0,
) -> FixedIFPatternStarRegion:
    """
    Add linear threshold constraints for a fixed spike-once IF pattern.

    `base_star` supplies the predicate space to refine. `current_stars[t]`
    supplies affine input currents at timestep `t` over the same predicates.
    """

    _validate_star_like(base_star)
    currents = tuple(current_stars)
    _validate_current_stars(currents, pattern, base_star)

    threshold = float(threshold)
    off_bound = threshold - float(off_epsilon)
    num_neurons = int(pattern.firing_times.numel())
    num_pred = int(base_star.V.shape[1] - 1)
    star_cls = type(base_star)

    cumulative_v = np.zeros((num_neurons, num_pred + 1), dtype=np.float64)
    fired = np.zeros(num_neurons, dtype=bool)
    firing_times = pattern.firing_times.reshape(-1).cpu().numpy()

    c_rows: list[np.ndarray] = []
    d_vals: list[float] = []
    membrane_stars = []
    spike_stars = []

    for timestep, current_star in enumerate(currents):
        current_v = np.asarray(current_star.V, dtype=np.float64)
        active = ~fired
        cumulative_v[active] = cumulative_v[active] + current_v[active]
        cumulative_v[~active] = 0.0

        membrane_v = cumulative_v.copy()
        membrane_stars.append(
            star_cls(
                V=membrane_v,
                C=base_star.C.copy(),
                d=base_star.d.copy(),
                pred_lb=base_star.pred_lb.copy(),
                pred_ub=base_star.pred_ub.copy(),
            )
        )

        spike_center = (firing_times == timestep).astype(np.float64)
        spike_v = np.zeros((num_neurons, num_pred + 1), dtype=np.float64)
        spike_v[:, 0] = spike_center
        spike_stars.append(
            star_cls(
                V=spike_v,
                C=base_star.C.copy(),
                d=base_star.d.copy(),
                pred_lb=base_star.pred_lb.copy(),
                pred_ub=base_star.pred_ub.copy(),
            )
        )

        for neuron_idx in range(num_neurons):
            fire_time = int(firing_times[neuron_idx])
            if timestep < fire_time:
                coeffs, bound = _upper_constraint(
                    membrane_v[neuron_idx],
                    bound=off_bound,
                )
                c_rows.append(coeffs)
                d_vals.append(bound)
            elif timestep == fire_time and fire_time < pattern.time_horizon:
                coeffs, bound = _lower_constraint(
                    membrane_v[neuron_idx],
                    bound=threshold,
                )
                c_rows.append(coeffs)
                d_vals.append(bound)

        fired = fired | (firing_times == timestep)

    if c_rows:
        c_added = np.vstack(c_rows)
        d_added = np.asarray(d_vals, dtype=np.float64)
        c_new = np.vstack([base_star.C, c_added])
        d_new = np.concatenate([base_star.d, d_added])
    else:
        c_new = base_star.C.copy()
        d_new = base_star.d.copy()

    refined_star = star_cls(
        V=base_star.V.copy(),
        C=c_new,
        d=d_new,
        pred_lb=base_star.pred_lb.copy(),
        pred_ub=base_star.pred_ub.copy(),
    )

    constrained_membrane_stars = tuple(
        star_cls(
            V=star.V.copy(),
            C=c_new.copy(),
            d=d_new.copy(),
            pred_lb=base_star.pred_lb.copy(),
            pred_ub=base_star.pred_ub.copy(),
        )
        for star in membrane_stars
    )
    constrained_spike_stars = tuple(
        star_cls(
            V=star.V.copy(),
            C=c_new.copy(),
            d=d_new.copy(),
            pred_lb=base_star.pred_lb.copy(),
            pred_ub=base_star.pred_ub.copy(),
        )
        for star in spike_stars
    )

    return FixedIFPatternStarRegion(
        pattern=pattern,
        refined_star=refined_star,
        pre_reset_membrane_stars=constrained_membrane_stars,
        spike_stars=constrained_spike_stars,
    )


def _upper_constraint(row_v: np.ndarray, *, bound: float) -> tuple[np.ndarray, float]:
    center = float(row_v[0])
    coeffs = np.asarray(row_v[1:], dtype=np.float64)
    return coeffs, float(bound) - center


def _lower_constraint(row_v: np.ndarray, *, bound: float) -> tuple[np.ndarray, float]:
    center = float(row_v[0])
    coeffs = np.asarray(row_v[1:], dtype=np.float64)
    return -coeffs, center - float(bound)


def _validate_current_stars(
    current_stars: tuple[object, ...],
    pattern: FiringTimePattern,
    base_star: object,
) -> None:
    if len(current_stars) != pattern.time_horizon:
        raise ValueError("current_stars length must match pattern.time_horizon")

    num_neurons = int(pattern.firing_times.numel())
    num_pred = int(base_star.V.shape[1] - 1)
    for idx, current_star in enumerate(current_stars):
        _validate_star_like(current_star)
        if current_star.V.shape != (num_neurons, num_pred + 1):
            raise ValueError(
                "current star shape mismatch at timestep "
                f"{idx}: expected {(num_neurons, num_pred + 1)}, got {current_star.V.shape}"
            )


def _validate_star_like(value: object) -> None:
    for attr in ("V", "C", "d", "pred_lb", "pred_ub", "is_empty_set"):
        if not hasattr(value, attr):
            raise TypeError(f"star object must provide {attr}")
