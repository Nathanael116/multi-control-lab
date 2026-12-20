"""Check the pendulum prediction, objective, derivatives and applied torque."""

import numpy as np
import pytest

from src.controllers import NMPCController, RobustController
from src.core.metrics import evaluate
from src.core.simulation import simulate
from src.core.system import scaled_state
from src.experiment import run_experiment


def test_prediction_and_terminal_cost():
    """Use a scalar expansion independent of the matrix implementation."""

    controller = NMPCController(horizon=1)
    x = np.array([0.2, 0.3])
    inputs = np.array([-5.8])
    states = controller.predict(x, inputs)
    np.testing.assert_allclose(states[1], [0.19088946135099552, -0.0911053864900449])
    a, b = states[1] / [1.0, 3.0]
    stage = 0.1 * (0.2**2 + 0.1**2 + 0.005 * 5.8**2)
    expected = stage + 2 * (a**2 + a * b + b**2)
    assert controller.objective(inputs, x) == pytest.approx(expected)
    assert evaluate(states, inputs[:, None]).cumulative_cost == pytest.approx(stage)


@pytest.mark.parametrize("horizon, weight", [(1, 0.0), (5, 1.5), (8, 1.0)])
def test_objective_gradient(horizon, weight):
    """Compare the analytic gradient to central differences."""

    nmpc = NMPCController(horizon, weight)
    x = np.array([0.18, -0.4])
    inputs = np.linspace(-4, 1, horizon)
    cost, gradient = nmpc.cost_and_gradient(inputs, x)
    assert cost == pytest.approx(nmpc.objective(inputs, x))
    eps = 1e-5
    numerical = [
        (nmpc.objective(inputs + e, x) - nmpc.objective(inputs - e, x)) / (2 * eps)
        for e in eps * np.eye(horizon)
    ]
    np.testing.assert_allclose(gradient, numerical, atol=1e-8, rtol=1e-6)


def test_receding_horizon():
    controller = NMPCController()
    x = np.array([0.2, 0.3])
    plan = controller.solve(x)
    assert plan.x.shape == (8,)
    assert plan.fun < controller.objective(controller.initial_guess(x), x)
    assert controller(np.zeros(2)) == pytest.approx(0.0)
    assert controller(np.array([-0.45, -0.6])) == pytest.approx(8.0)

    low, u_low = simulate(controller, x, 0.8, steps=2)
    high, u_high = simulate(controller, x, 1.2, steps=2)
    assert u_low[0, 0] == pytest.approx(plan.x[0])
    assert u_high[0, 0] == pytest.approx(plan.x[0])
    assert not np.allclose(low[1], high[1])
    assert u_low[1, 0] == pytest.approx(controller(low[1]))
    assert u_low[1, 0] != pytest.approx(plan.x[1])


def test_nominal_shifted_plan():
    """Check one feasible shift without assuming SLSQP proves optimality."""

    controller = NMPCController()
    x = np.array([0.2, 0.3])
    result = controller.solve(x)
    states = controller.predict(x, result.x)
    terminal = scaled_state(states[-1])
    assert terminal @ controller.terminal_matrix @ terminal <= 0.25
    shifted = np.append(result.x[1:], RobustController()(states[-1]))
    first_cost = evaluate(states[:2], result.x[:1, None]).cumulative_cost
    assert controller.objective(shifted, states[1]) <= result.fun - first_cost + 1e-12


def test_iteration_limit():
    """A failed optimization must not receive a closed-loop score."""

    result = run_experiment(NMPCController(maxiter=1), np.array([0.2, 0.3]), 1.0)
    assert result.metrics is None
    assert "step 0" in result.error and "status" in result.error
    assert result.states.shape == (1, 2)
    assert result.inputs.shape == (0, 1)
