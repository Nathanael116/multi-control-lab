"""Check the PD law and the common local certificate."""

from itertools import product

import numpy as np
import pytest

from src import config
from src.controllers import RobustController
from src.core import Controller
from src.core.simulation import simulate
from src.core.system import scaled_state


@pytest.mark.parametrize(
    "state, expected",
    [
        ([0.0, 0.0], 0.0),
        ([0.15, -0.5], 0.0),
        ([0.2, 0.3], -5.8),
        ([-0.2, -0.3], 5.8),
        ([0.6, 1.0], -8.0),
        ([-0.6, -1.0], 8.0),
    ],
)
def test_default_feedback(state, expected):
    controller = RobustController()
    x = np.array(state)
    u = controller(x)
    assert isinstance(controller, Controller)
    assert isinstance(u, float)
    assert u == pytest.approx(expected)
    np.testing.assert_array_equal(x, state)


def test_custom_gains():
    controller = RobustController(kp=18.0, kd=5.0)
    assert controller(np.array([0.2, 0.3])) == pytest.approx(-5.1)


def test_terminal_certificate():
    """Check the unsaturated ellipsoid and both matrix inequalities at all vertices."""

    P = np.array(config.TERMINAL_MATRIX)
    level = config.TERMINAL_LEVEL
    h = config.DT
    scale = config.STATE_SCALE[1]
    gain = np.array([config.KP, config.KD * scale])
    cost = h * (np.eye(2) + config.TORQUE_WEIGHT * np.outer(gain, gain))

    assert np.linalg.eigvalsh(P).min() > 0
    assert np.linalg.eigvalsh(P).max() * 0.25**2 <= level
    assert level * (gain @ np.linalg.solve(P, gain)) < config.U_MAX**2
    assert config.U_MIN == -config.U_MAX
    max_theta = np.sqrt(level * np.linalg.inv(P)[0, 0])
    assert max_theta < np.pi and np.sin(max_theta) / max_theta >= 0.95

    for mass, sinc in product((config.MASS_MIN, config.MASS_MAX), (0.95, 1.0)):
        inertia = mass * config.LENGTH**2
        a = h * (config.GRAVITY / config.LENGTH * sinc - config.KP / inertia) / scale
        b = 1 - h * (config.KD + config.DAMPING) / inertia
        A = np.array([[1 + h * scale * a, h * scale * b], [a, b]])
        assert np.linalg.eigvalsh(0.76 * P - A.T @ P @ A).min() > 0
        decrease = config.TERMINAL_WEIGHT * (P - A.T @ P @ A)
        assert np.linalg.eigvalsh(decrease - cost).min() > 0.15


@pytest.mark.parametrize("mass", [0.8, 0.9, 1.0, 1.1, 1.2])
def test_closed_loop_on_ellipsoid(mass):
    """Exercise the same bounds with actual nonlinear transitions."""

    P = np.array(config.TERMINAL_MATRIX)
    for angle in np.arange(12) * np.pi / 6:
        d = np.array([np.cos(angle), np.sin(angle)])
        x0 = d * np.sqrt(config.TERMINAL_LEVEL / (d @ P @ d)) * config.STATE_SCALE
        states, inputs = simulate(RobustController(), x0, mass)
        y = scaled_state(states)
        v = np.sum((y @ P) * y, axis=1)
        assert states.shape == (51, 2) and inputs.shape == (50, 1)
        assert np.all(np.abs(inputs) < config.U_MAX)
        assert np.all(v[1:] <= 0.76 * v[:-1] + 1e-14)
