"""Shared discrete dynamics of a torque-driven inverted pendulum."""

from math import sin
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.config import DAMPING, DT, GRAVITY, LENGTH, STATE_SCALE

FloatArray: TypeAlias = NDArray[np.float64]


def scaled_state(x: FloatArray) -> FloatArray:
    """Scale an angle and angular velocity, or a trajectory of state rows."""

    return x / STATE_SCALE


def system_step(x: FloatArray, u: float, mass: float) -> FloatArray:
    """Advance the pendulum by one semi-implicit Euler step.

    The unwrapped angle is zero at the upright equilibrium. Positive torque
    increases angular velocity. The plant uses the true mass in kg and the
    predictor uses the nominal mass.
    """

    theta, omega = x
    inertia = mass * LENGTH**2
    acceleration = GRAVITY / LENGTH * sin(theta) + (u - DAMPING * omega) / inertia

    # Update velocity first, then use that velocity to advance the angle.
    omega_next = omega + DT * acceleration
    theta_next = theta + DT * omega_next
    return np.array([theta_next, omega_next])
