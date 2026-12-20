"""Test closed-loop simulation without running a batch experiment."""

import numpy as np
import pytest

from src.core.simulation import Controller, SimulationError, simulate
from src.core.system import FloatArray


class ConstantController(Controller):
    """Apply the same input at every step."""

    def __init__(self, u: float):
        self.u = u

    def __call__(self, x: FloatArray) -> float:
        return self.u


class FeedbackController(Controller):
    """Use a simple feedback law to check which state the controller sees."""

    def __call__(self, x: FloatArray) -> float:
        return -1.5 * (x[0] + x[1])


def test_zero_input_trajectory():
    """An unsupported pendulum accelerates away from the upright position."""

    x0 = np.array([0.1, 0.0])
    states, inputs = simulate(ConstantController(0.0), x0, mass=1.0)
    assert states.shape == (51, 2)
    assert inputs.shape == (50, 1)
    np.testing.assert_array_equal(inputs, np.zeros((50, 1)))
    np.testing.assert_array_equal(x0, [0.1, 0.0])
    assert states[1, 0] > states[0, 0]
    assert states[1, 1] == pytest.approx(0.981 * np.sin(0.1))
    np.testing.assert_allclose(np.diff(states[:, 0]), 0.1 * states[1:, 1], atol=1e-14)


def test_zero_steps():
    """A zero-step run contains only the initial state and no inputs."""
    x0 = np.array([0.16, 0.12])
    states, inputs = simulate(ConstantController(0.0), x0, mass=1.0, steps=0)

    np.testing.assert_array_equal(states, [[0.16, 0.12]])
    assert inputs.shape == (0, 1)


@pytest.mark.parametrize("mass", [0.8, 1.0, 1.2])
def test_feedback_uses_current_state(mass):
    """The first command is independent of the true inertia."""

    x0 = np.array([0.2, 0.3])
    states, inputs = simulate(FeedbackController(), x0, mass, steps=5)
    assert states.shape == (6, 2)
    assert inputs.shape == (5, 1)
    assert np.isfinite(states).all() and np.isfinite(inputs).all()
    assert inputs[0, 0] == pytest.approx(-0.75)
    assert states[1, 1] == pytest.approx(0.3 + 0.1 * (9.81 * np.sin(0.2) - 0.81 / mass))
    np.testing.assert_allclose(inputs[:, 0], -1.5 * states[:-1].sum(axis=1))


@pytest.mark.parametrize("u", [-8.0, 8.0])
def test_input_bounds_are_inclusive(u):
    """Both endpoints of the admissible input interval are valid."""
    _, inputs = simulate(ConstantController(u), np.zeros(2), mass=1.0, steps=1)
    np.testing.assert_array_equal(inputs, [[u]])


@pytest.mark.parametrize("u", [-8.1, 8.1, np.nan, np.inf])
def test_invalid_input_reports_step(u):
    """Identify the step where the controller produces an invalid input."""
    with pytest.raises(SimulationError, match="step 0"):
        simulate(ConstantController(u), np.zeros(2), mass=1.0, steps=1)


def test_nonfinite_initial_state():
    """Reject a non-finite initial state before calling the controller."""
    with pytest.raises(AssertionError, match="initial state"):
        simulate(ConstantController(0.0), np.array([np.nan, 0.0]), mass=1.0, steps=1)
