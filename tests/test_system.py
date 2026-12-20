"""Check units, symmetry and physical signs of the discrete pendulum."""

import numpy as np
import pytest

from src.core.system import scaled_state, system_step


@pytest.mark.parametrize(
    "torque, mass, expected",
    [
        (0.0, 1.0, [0.24888946135099552, 0.48889461350995506]),
        (-5.8, 0.8, [0.17623946135099552, -0.23760538649004487]),
        (-5.8, 1.0, [0.19088946135099552, -0.09110538649004490]),
        (-5.8, 1.2, [0.20065612801766220, 0.00656128017662172]),
    ],
)
def test_system_step(torque, mass, expected):
    """Check the new angular velocity and its use in the angle update."""

    x = np.array([0.2, 0.3])
    actual = system_step(x, torque, mass)
    assert actual.shape == (2,)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(x, [0.2, 0.3])
    assert not np.shares_memory(actual, x)


@pytest.mark.parametrize("mass", [0.8, 1.0, 1.2])
def test_equilibria_and_symmetry(mass):
    origin = np.zeros(2)
    np.testing.assert_array_equal(system_step(origin, 0.0, mass), origin)
    x = np.array([0.45, -0.3])
    np.testing.assert_allclose(system_step(-x, -1.7, mass), -system_step(x, 1.7, mass))
    # A constant opposing torque can balance gravity at a nonzero angle.
    offset = np.array([0.35, 0.0])
    np.testing.assert_allclose(
        system_step(offset, -mass * 9.81 * np.sin(0.35), mass), offset, atol=1e-14
    )


def test_angle_is_unwrapped_and_velocity_is_scaled():
    x = np.array([2 * np.pi, 0.0])
    np.testing.assert_allclose(system_step(x, 0.0, 1.0), x, atol=1e-14)
    np.testing.assert_allclose(scaled_state(np.array([0.2, 0.3])), [0.2, 0.1])
