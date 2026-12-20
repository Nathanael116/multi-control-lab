"""Nominal nonlinear MPC for upright pendulum regulation."""

from math import cos

import numpy as np
from scipy.optimize import OptimizeResult, minimize

from src import config
from src.controllers.robust import RobustController
from src.core import Controller, FloatArray
from src.core.system import scaled_state, system_step


class NMPCController(Controller):
    """Replan a bounded torque sequence with a fixed prediction mass per solve.

    The terminal weight multiplies a quadratic form in scaled coordinates.
    The local NMPC guarantee assumes the nominal plant and global optima.
    SLSQP reports numerical convergence only.
    """

    def __init__(
        self,
        horizon: int = config.HORIZON,
        terminal_weight: float = config.TERMINAL_WEIGHT,
        ftol: float = config.FTOL,
        maxiter: int = config.MAXITER,
    ) -> None:
        # An identifying controller can update this estimate between solves.
        self.prediction_mass = config.MASS_NOMINAL
        self.horizon = horizon
        self.terminal_weight = terminal_weight
        self.ftol = ftol
        self.maxiter = maxiter
        self.terminal_matrix = terminal_weight * np.array(config.TERMINAL_MATRIX)
        self.feedback = RobustController()
        self.solver_log: list[tuple[int, int]] | None = None

    def predict(self, x: FloatArray, inputs: FloatArray) -> FloatArray:
        """Return the current state followed by the predicted trajectory."""

        states = np.empty((len(inputs) + 1, 2))
        states[0] = x
        for k, u in enumerate(inputs):
            states[k + 1] = system_step(states[k], u, self.prediction_mass)
        return states

    def initial_guess(self, x: FloatArray) -> FloatArray:
        """Roll out the default PD law to start each solve from a feasible plan."""

        inputs = np.empty(self.horizon)
        for k in range(self.horizon):
            inputs[k] = self.feedback(x)
            x = system_step(x, inputs[k], self.prediction_mass)
        return inputs

    def objective(self, inputs: FloatArray, x: FloatArray) -> float:
        """Evaluate a candidate plan in physical torque units."""

        states = self.predict(x, inputs)
        return self._cost(scaled_state(states), inputs)

    def _cost(self, y: FloatArray, inputs: FloatArray) -> float:
        """Price pre-transition states and add the terminal cost once."""

        effort = config.TORQUE_WEIGHT * (inputs @ inputs)
        stage = config.DT * (np.sum(y[:-1]**2) + effort)
        terminal = y[-1] @ self.terminal_matrix @ y[-1]
        return float(stage + terminal)

    def cost_and_gradient(
        self, inputs: FloatArray, x: FloatArray
    ) -> tuple[float, FloatArray]:
        """Use one forward prediction and one backward pass for SLSQP."""

        states = self.predict(x, inputs)
        y = scaled_state(states)
        cost = self._cost(y, inputs)

        h = config.DT
        inertia = self.prediction_mass * config.LENGTH**2
        gravity = config.GRAVITY / config.LENGTH
        decay = 1 - h * config.DAMPING / inertia
        gradient = np.empty_like(inputs, dtype=float)

        # Carry derivatives with respect to the physical angle and rate.
        p, q = 2 * (self.terminal_matrix @ y[-1]) / config.STATE_SCALE
        stage_gradient = 2 * h * y[:-1] / config.STATE_SCALE
        for k in reversed(range(len(inputs))):
            # The new velocity also contributes to the new angle.
            velocity_weight = q + h * p
            gradient[k] = h * (2 * config.TORQUE_WEIGHT * inputs[k] + velocity_weight / inertia)
            p += stage_gradient[k, 0] + h * gravity * cos(states[k, 0]) * velocity_weight
            q = stage_gradient[k, 1] + decay * velocity_weight

        return cost, gradient

    def solve(self, x: FloatArray) -> OptimizeResult:
        """Return the planned torques, objective value and SLSQP diagnostics."""

        result = minimize(
            self.cost_and_gradient,
            self.initial_guess(x),
            args=(x,),
            jac=True,
            method="SLSQP",
            bounds=[(config.U_MIN, config.U_MAX)] * self.horizon,
            options={"ftol": self.ftol, "maxiter": self.maxiter},
        )

        if self.solver_log is not None:
            self.solver_log.append((result.status, result.nit))

        if not result.success:
            raise RuntimeError(
                f"NMPC failed at x={x} after {result.nit} iterations "
                f"(status {result.status}): {result.message}"
            )

        # Reject invalid plans before using them for control or training.
        if not np.isfinite(result.fun) or not np.all(
            (config.U_MIN <= result.x) & (result.x <= config.U_MAX)
        ):
            raise RuntimeError(f"Invalid NMPC solution at x={x}: {result.x}")

        return result

    def __call__(self, x: FloatArray) -> float:
        """Apply the first input and replan at the next measured state."""

        result = self.solve(x)
        return float(result.x[0])
