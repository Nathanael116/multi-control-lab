"""Learn a bounded state-feedback law from offline NMPC labels."""

import numpy as np

from src.config import FEATURE_SCALE, REGULARIZATION, U_MAX, U_MIN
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

    def fit(self, states: FloatArray, labels: FloatArray) -> None:
        """Fit the feedback weights by ridge regression.

        Parameters
        ----------
        states : ndarray of shape (n_samples, 2)
            Training states, one per row.
        labels : ndarray of shape (n_samples, 1) or (n_samples,)
            First NMPC input computed at each training state.
        """

        # Each row of the design matrix contains one state's features.
        phi = np.array([self.features(x) for x in states])
        penalty = self.regularization * np.eye(phi.shape[1])

        # Solve the ridge normal equations directly for six scalar weights.
        self.weights = np.linalg.solve(
            phi.T @ phi + penalty,
            phi.T @ labels.ravel(),
        )

    def __call__(self, x: FloatArray) -> float:
        """Evaluate the fitted polynomial and enforce the input bounds."""

        if self.weights is None:
            raise RuntimeError("Call fit() before using the learning controller")

        u = self.features(x) @ self.weights
        return float(np.clip(u, U_MIN, U_MAX))
