"""Check the polynomial feedback law independently of the NMPC optimizer."""

import numpy as np
import pytest

from src.controllers import LearningController


def test_feature_map():
    """Check the scale and order of the six odd monomials."""

    phi = LearningController.features(np.array([0.45, -2.7]))
    np.testing.assert_allclose(phi, [1, -2, 1, -2, 4, -8])


@pytest.mark.parametrize("column", [True, False])
def test_ridge_fit(column):
    """Compare with an independent augmented least-squares formulation."""

    rng = np.random.default_rng(52)
    states = rng.uniform(-0.2, 0.2, (25, 2))
    labels = rng.uniform(-1, 1, 25)
    model = LearningController()
    model.fit(states, labels[:, None] if column else labels)

    phi = np.array([model.features(x) for x in states])
    design = np.vstack((phi, 0.01 * np.eye(6)))
    target = np.concatenate((labels, np.zeros(6)))
    expected = np.linalg.lstsq(design, target, rcond=None)[0]

    np.testing.assert_allclose(model.weights, expected, atol=1e-10) # type: ignore
    assert model(np.zeros(2)) == 0.0
    assert model(-states[0]) == pytest.approx(-model(states[0]))


def test_saturation():
    """The learned polynomial can leave the allowed range outside the disk."""

    model = LearningController()
    model.fit(np.array([[0.3, 0.0], [-0.3, 0.0]]), np.array([6.0, -6.0]))
    assert model(np.array([0.6, 0.0])) == 8.0
    assert model(np.array([-0.6, 0.0])) == -8.0
