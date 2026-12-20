"""Estimate the prediction mass from the first informative transition."""

import numpy as np

from src import config
from src.controllers.nmpc import NMPCController
from src.core import FloatArray


def inverse_mass(theta, omega, torque, next_omega):
    """Invert an informative transition, for scalar or batched measurements."""

    acceleration = (next_omega - omega) / config.DT
    gravity = config.GRAVITY / config.LENGTH * np.sin(theta)
    return config.LENGTH**2 * (acceleration - gravity) / (torque - config.DAMPING * omega)


def projected_mass(rho):
    """Apply the known inverse-mass interval before taking the reciprocal."""

    return 1 / np.clip(rho, 1 / config.MASS_MAX, 1 / config.MASS_MIN)


def estimate_mass(x: FloatArray, u: float, next_state: FloatArray) -> float | None:
    """Skip uninformative transitions and enforce the known mass range."""

    net = u - config.DAMPING * x[1]
    if abs(net) <= 1e-10:
        return None
    return float(projected_mass(inverse_mass(x[0], x[1], u, next_state[1])))


class IdentifyingNMPC(NMPCController):
    """Start a new instance per trajectory. Only measured states enter the controller."""

    def __init__(self) -> None:
        super().__init__()
        self.previous: tuple[FloatArray, float] | None = None
        self.step = 0
        self.identified_at: int | None = None

    def __call__(self, x: FloatArray) -> float:
        if self.identified_at is None and self.previous is not None:
            last, torque = self.previous
            mass = estimate_mass(last, torque, x)
            if mass is not None:
                self.prediction_mass = mass
                self.identified_at = self.step
        u = super().__call__(x)
        self.previous = x.copy(), u
        self.step += 1
        return u
