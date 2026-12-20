"""Robust proportional-derivative feedback for upright balance."""

import numpy as np

from src.config import KD, KP, U_MAX, U_MIN
from src.core import Controller, FloatArray


class RobustController(Controller):
    """Apply fixed gains over the entire mass interval.

    The gains multiply the angle in rad and the angular velocity in rad/s.
    The local certificate covers the default gains and sampling interval
    inside the terminal ellipsoid. Larger initial errors may saturate the motor.
    """

    def __init__(self, kp: float = KP, kd: float = KD) -> None:
        self.kp = kp
        self.kd = kd

    def __call__(self, x: FloatArray) -> float:
        """Compute a bounded restoring torque without measuring the mass."""

        theta, omega = x
        torque = -self.kp * theta - self.kd * omega
        return float(np.clip(torque, U_MIN, U_MAX))
