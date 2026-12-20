"""Learn a bounded state-feedback law from offline NMPC labels."""

from typing import Literal

import numpy as np
from scipy.optimize import least_squares

from src.config import FEATURE_SCALE, REGULARIZATION, TERMINAL_MATRIX, U_MAX, U_MIN
from src.controllers.robust import RobustController
from src.core import Controller, FloatArray
from src.core.system import scaled_state


class LearningController(Controller):
    """Approximate the first NMPC input by odd cubic regression.

    Parameters
    ----------
    regularization : float, optional
        Ridge penalty on the squared norm of the weights. The fitting loss
        uses the sum of squared errors over all training samples.

    Notes
    -----
    Fit the weights once before simulation. Online control uses only the
    measured state and the fitted weights. The feature map preserves zero
    input at the origin, but imitation alone does not guarantee stability.
    """

    def __init__(self, regularization: float = REGULARIZATION) -> None:
        self.regularization = regularization
        self.weights: FloatArray | None = None

    @staticmethod
    def features(x: FloatArray) -> FloatArray:
        """Use only odd degrees to preserve the pendulum's reflection symmetry."""

        # Reflecting both state components reverses the required torque.
        a, b = scaled_state(x) / FEATURE_SCALE
        return np.array([a, b, a**3, a**2 * b, a * b**2, b**3])

    def fit(
        self, states: FloatArray, labels: FloatArray, *,
        method: Literal["cubic", "linear", "linear_filter", "filter", "censored"] = "cubic",
    ) -> None:
        """Fit the feedback weights by ridge regression.

        Parameters
        ----------
        states : ndarray of shape (n_samples, 2)
            Training states, one per row.
        labels : ndarray of shape (n_samples, 1) or (n_samples,)
            First NMPC input computed at each training state.
        method : str
            Fit a cubic or linear model with all or only unsaturated labels.
            The censored cubic treats saturation as a one-sided observation.
        """

        # Each row of the design matrix contains one state's features.
        phi = np.array([self.features(x) for x in states])
        targets = labels.ravel()
        saturated = np.abs(targets) >= U_MAX - 1e-8
        if method in ("linear", "linear_filter"):
            phi = phi[:, :2]
        if method in ("filter", "linear_filter"):
            phi, targets = phi[~saturated], targets[~saturated]

        penalty = self.regularization * np.eye(phi.shape[1])
        weights = np.linalg.solve(phi.T @ phi + penalty, phi.T @ targets)
        if method == "censored":

            def residual(w: FloatArray) -> FloatArray:
                # A prediction beyond the matching torque limit incurs no error.
                error = phi @ w - targets
                error[saturated & (targets * error > 0)] = 0.0
                return np.r_[error, np.sqrt(self.regularization) * w]

            result = least_squares(residual, weights, ftol=1e-13, xtol=1e-13, gtol=1e-13)
            if not result.success:
                raise RuntimeError(result.message)
            weights = result.x
        self.weights = np.pad(weights, (0, 4)) if weights.size == 2 else weights

    def __call__(self, x: FloatArray) -> float:
        """Evaluate the fitted polynomial and enforce the input bounds."""

        if self.weights is None:
            raise RuntimeError("Call fit() before using the learning controller")

        u = self.features(x) @ self.weights
        return float(np.clip(u, U_MIN, U_MAX))


class SwitchedController(Controller):
    """Use the trained polynomial in the inner ellipse and PD elsewhere."""

    def __init__(self, model: LearningController) -> None:
        self.model = model
        self.pd = RobustController()
        self.matrix = np.array(TERMINAL_MATRIX)

    def __call__(self, x: FloatArray) -> float:
        y = scaled_state(x)
        return self.model(x) if y @ self.matrix @ y <= 0.10 else self.pd(x)
