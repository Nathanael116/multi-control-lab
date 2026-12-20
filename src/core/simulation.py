"""Simulate closed-loop trajectories of the uncertain inverted pendulum."""

from abc import ABC, abstractmethod

import numpy as np

from src.config import SIM_STEPS, U_MAX, U_MIN
from src.core.system import FloatArray, system_step


class Controller(ABC):
    """Define the common interface for state-feedback controllers."""

    @abstractmethod
    def __call__(self, x: FloatArray) -> float:
        """Compute a scalar control input from the current state."""
        ...


class SimulationError(RuntimeError):
    """Keep the valid part of a trajectory if a control update fails."""

    def __init__(self, reason: str, states: FloatArray, inputs: FloatArray):
        self.step = len(inputs)
        self.states = states
        self.inputs = inputs
        super().__init__(f"Control step {self.step}: {reason}")


def simulate(
    controller: Controller,
    x0: FloatArray,
    mass: float,
    steps: int = SIM_STEPS,
) -> tuple[FloatArray, FloatArray]:
    """Simulate a closed-loop trajectory under a given controller.

    The pendulum mass remains fixed throughout the simulation.
    The controller receives only the current state.

    Parameters
    ----------
    controller : Controller
        State-feedback controller used at each time step.
    x0 : ndarray of shape (2,)
        Initial angle in rad and angular velocity in rad/s.
    mass : float
        True pendulum mass in kg, fixed for the entire trajectory.
    steps : int, optional
        Number of control updates. Defaults to SIM_STEPS.

    Returns
    -------
    states : ndarray of shape (steps + 1, 2)
        State trajectory, including the initial and final states.
    inputs : ndarray of shape (steps, 1)
        Column vector of applied torques in N m.
    """
    assert np.isfinite(x0).all(), f"Non-finite initial state: {x0}"

    states = np.zeros((steps + 1, 2))
    inputs = np.zeros((steps, 1))
    states[0] = x0

    for k in range(steps):
        try:
            u = controller(states[k])
            if not U_MIN <= u <= U_MAX:
                raise RuntimeError(f"Invalid control input {u}")

            # Input k drives the transition from state k to state k + 1.
            inputs[k, 0] = u
            states[k + 1] = system_step(states[k], u, mass)
            if not np.isfinite(states[k + 1]).all():
                raise RuntimeError("Non-finite next state")
        except RuntimeError as error:
            raise SimulationError(str(error), states[:k + 1], inputs[:k]) from error

    return states, inputs
