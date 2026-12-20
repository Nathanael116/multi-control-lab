"""Test how closed-loop trajectories are scored."""

import numpy as np
import pytest

from src.config import DT
from src.controllers import RobustController
from src.core.metrics import evaluate
from src.core.simulation import simulate


@pytest.mark.parametrize(
    "errors, expected_step",
    [
        pytest.param([0.01, 0.02, 0.01], 0, id="always-inside"),
        pytest.param([0.03, 0.02], 1, id="on-boundary-at-end"),
        pytest.param([0.1, 0.01, 0.03, 0.01, 0.0], 3, id="leave-and-reenter"),
        pytest.param([0.0, 0.03, 0.02], 2, id="leave-after-initial-success"),
        pytest.param([0.04, 0.03], None, id="never-inside"),
        pytest.param([0.03, 0.01, 0.04], None, id="outside-at-end"),
    ],
)
def test_settling_time(errors, expected_step):
    """Check the first in-tolerance sample after the last excursion."""
    states = np.column_stack((errors, np.zeros(len(errors))))
    inputs = np.zeros((len(errors) - 1, 1))

    metrics = evaluate(states, inputs)

    assert metrics.success is (expected_step is not None)
    if expected_step is None:
        assert metrics.settling_time is None
    else:
        assert metrics.settling_time == pytest.approx(expected_step * DT)


def test_custom_tolerance():
    """Use the Euclidean distance and include the tolerance boundary."""
    states = np.array([[0.04, 0.12], [0.03, 0.12]])
    metrics = evaluate(states, np.zeros((1, 1)), tolerance=0.05)

    assert metrics.success is True
    assert metrics.settling_time == pytest.approx(DT)
    assert metrics.final_error == pytest.approx(0.05)


@pytest.mark.parametrize("initial_error, success", [(0.01, True), (0.1, False)])
def test_zero_steps(initial_error, success):
    """An empty input sequence has zero peak, energy and stage cost."""
    states = np.array([[initial_error, 0.0]])
    metrics = evaluate(states, np.empty((0, 1)))

    assert metrics.success is success
    assert metrics.settling_time == (0.0 if success else None)
    assert metrics.final_error == pytest.approx(initial_error)
    assert metrics.peak_input == 0.0
    assert metrics.control_energy == 0.0
    assert metrics.cumulative_cost == 0.0


def test_vector_inputs():
    """Use the largest per-step vector norm and sum energy over all channels."""
    states = np.array([[0.3, 1.2], [0.1, 0.0], [0.6, 2.4]])
    inputs = np.array([[-0.3, 0.4], [0.0, -0.45]])

    metrics = evaluate(states, inputs)

    assert np.isscalar(metrics.peak_input)
    assert metrics.peak_input == pytest.approx(0.5)
    assert metrics.control_energy == pytest.approx(DT * (0.5**2 + 0.45**2))
    # The terminal state affects the final error but is excluded from the stage cost.
    assert metrics.final_error == pytest.approx(1.0)
    assert metrics.cumulative_cost == pytest.approx(DT * (0.25 + 0.01 + 0.005 * (0.25 + 0.2025)))


def test_nominal_robust_trajectory():
    """Check all six metrics for a 50-step run with the default controller."""
    x0 = np.array([0.2, 0.3])
    states, inputs = simulate(RobustController(), x0, mass=1.0, steps=50)

    metrics = evaluate(states, inputs)

    assert metrics.success is True
    assert metrics.settling_time == pytest.approx(1.4)
    assert metrics.final_error == pytest.approx(8.31611907202933e-06)
    assert np.isscalar(metrics.peak_input)
    assert metrics.peak_input == pytest.approx(5.8)
    assert metrics.control_energy == pytest.approx(5.17505030977794)
    assert metrics.cumulative_cost == pytest.approx(0.04710961872651269)


@pytest.mark.parametrize(
    "states, inputs, tolerance",
    [
        (np.zeros((2, 2)), np.zeros(1), 0.02),
        (np.zeros((3, 2)), np.zeros((1, 1)), 0.02),
        (np.array([[np.nan, 0.0]]), np.empty((0, 1)), 0.02),
        (np.zeros((2, 2)), np.array([[np.inf]]), 0.02),
        (np.zeros((2, 2)), np.zeros((1, 1)), -0.01),
    ],
    ids=["flat-input", "length-mismatch", "invalid-state", "invalid-input", "negative-radius"],
)
def test_invalid_trajectory_or_tolerance(states, inputs, tolerance):
    """Reject malformed data before computing a score."""
    with pytest.raises(AssertionError):
        evaluate(states, inputs, tolerance)
