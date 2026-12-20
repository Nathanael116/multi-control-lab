"""Evaluate the performance of closed-loop trajectories."""

from dataclasses import dataclass

import numpy as np

from src.config import DT, TOLERANCE, TORQUE_WEIGHT
from src.core import FloatArray
from src.core.system import scaled_state


@dataclass(frozen=True)
class PerformanceMetrics:
    """Performance measures for upright regulation.

    control_energy is the time integral of squared torque, a measure of
    control effort. Mechanical work has different units.
    """

    final_error: float
    peak_input: float
    control_energy: float
    cumulative_cost: float
    settling_time: float | None
    success: bool


def evaluate(
    states: FloatArray,
    inputs: FloatArray,
    tolerance: float = TOLERANCE,
) -> PerformanceMetrics:
    """Evaluate a completed trajectory against a target at the origin.

    Parameters
    ----------
    states : ndarray of shape (steps + 1, 2)
        Sampled states, including the initial and final states.
    inputs : ndarray of shape (steps, n_inputs)
        Each row contains the control input for one state transition.
    tolerance : float, optional
        Target radius in scaled angle and angular velocity coordinates.

    Returns
    -------
    PerformanceMetrics
        The peak input is the largest Euclidean norm of any input row.
        Settling time is the earliest time in seconds from which all remaining
        states stay within tolerance. If the final state is outside the target
        region, success is False and settling time is None.
    """
    # A missing final state would silently change both cost and settling time.
    assert states.ndim == inputs.ndim == 2 and len(states) == len(inputs) + 1
    assert np.isfinite(states).all() and np.isfinite(inputs).all()
    assert np.isfinite(tolerance) and tolerance >= 0

    # Reduce each time step to one magnitude, regardless of the channel count.
    state_norms = np.linalg.norm(scaled_state(states), axis=1)
    input_norms = np.linalg.norm(inputs, axis=1)

    final_error = float(state_norms[-1])
    peak_input = float(np.max(input_norms, initial=0.0))

    # Pair each input with the state before the transition. Exclude terminal cost.
    control_energy = float(DT * np.sum(input_norms**2))
    cumulative_cost = float(DT * np.sum(state_norms[:-1]**2) + TORQUE_WEIGHT * control_energy)

    success = bool(final_error <= tolerance)

    outside_indices = np.flatnonzero(state_norms > tolerance)

    settling_time = None
    if success:
        # The first settled sample follows the last excursion, if any.
        first = outside_indices[-1] + 1 if outside_indices.size else 0
        settling_time = float(first * DT)

    return PerformanceMetrics(
        final_error=final_error,
        peak_input=peak_input,
        control_energy=control_energy,
        cumulative_cost=cumulative_cost,
        settling_time=settling_time,
        success=success,
    )
