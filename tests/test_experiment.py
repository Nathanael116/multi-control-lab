"""Check the CLI, paired cases and saved data with small experiments."""

import csv
import json
import sys

import numpy as np

from main import main, parse_args
from src.controllers import NMPCController, RobustController
from src.experiment import Settings, cases, run_study, train_models
from src.results import StudyResults


def test_legacy_option(monkeypatch):
    """Keep the original long controller name and allow custom plant settings."""

    monkeypatch.setattr(sys, "argv", [
        "main.py", "-i", "robust_controller", "--x0", "0", "0.5", "--mu", "0.8",
        "--gain", "2", "--kd", "2", "--steps", "1",
    ])
    settings, save = parse_args()
    result = run_study(settings).runs[0]
    assert not save
    assert result.mass == 0.8
    np.testing.assert_array_equal(result.inputs, [[-1.0]])
    np.testing.assert_allclose(result.states[1], [0.03625, 0.3625])


def test_all_controllers(tmp_path, monkeypatch):
    """Use the CLI to write a short comparison outside the project results."""

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "main.py", "-i", "all", "--steps", "2", "--samples", "12",
        "--horizon", "3", "--terminal-weight", "10", "--seed", "18", "--save",
    ])
    main()

    folder, = (tmp_path / "results").iterdir()
    settings = json.loads((folder / "config.json").read_text())["settings"]
    assert settings["horizon"] == 3 and settings["terminal_weight"] == 10
    assert settings["seed"] == 18

    with (folder / "summary.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert [r["model"] for r in rows] == ["robust", "nmpc", "learning_18_12_0.45"]
    assert all(r["status"] == "unsettled" for r in rows)
    with np.load(folder / "trajectories.npz") as trajectories:
        assert trajectories["states"].shape == (3, 3, 2)
        assert trajectories["inputs"].shape == (3, 2, 1)
        np.testing.assert_allclose(trajectories["states"][:, 0], [[0.2, 0.3]] * 3)
    with (folder / "solver.csv").open() as file:
        assert [r["step"] for r in csv.DictReader(file)] == ["0", "1"]


def test_batch_grids():
    """Group cases by their generating radius, including the boundary."""

    assert len(cases(Settings(info="check"))) == 9
    grid = cases(Settings(info="full"))
    assert len(grid) == 240
    for x, mass, radius in grid:
        np.testing.assert_allclose(np.hypot(x[0], x[1] / 3), radius)
        assert 0.8 <= mass <= 1.2
    assert sum(r <= 0.25 for _, _, r in grid) == 180
    assert len({(tuple(x), mass) for x, mass, r in grid}) == 240


def test_shared_labels(monkeypatch):
    """Check sample reuse without running the full set of optimizations."""

    monkeypatch.setattr(NMPCController, "__call__", lambda self, x: -x[0])
    data = StudyResults()
    models = train_models(NMPCController(), Settings(info="full"), data)
    assert len(models) == 20
    assert len(data.training) == 5 * (400 + 25)
    points = np.array([[r["theta_rad"], r["omega_rad_s"]] for r in data.training])
    np.testing.assert_allclose(points[400:425], points[:25] / 3)
    np.testing.assert_allclose([r["label"] for r in data.training], -points[:, 0])


def test_failure_keeps_valid_prefix(monkeypatch):
    """A failed run retains the last valid state and does not stop the batch."""

    class FailingPD(RobustController):
        def __call__(self, x):
            if x[1] < 0:
                raise RuntimeError("Test failure")
            return super().__call__(x)

    # Replace only the controller being evaluated. NMPC keeps its own PD guess.
    monkeypatch.setattr("src.experiment.RobustController", FailingPD)
    data = run_study(Settings(info="all", steps=2, samples=5))
    assert [row["status"] for row in data.summary] == ["failed", "unsettled", "unsettled"]
    assert data.summary[0]["failed_step"] == 1
    assert "Test failure" in data.summary[0]["error"]
    np.testing.assert_allclose(data.runs[0].states[1], [0.19088946135099552, -0.0911053864900449])


def test_missing_training_label(monkeypatch):
    """A failed teacher solve cannot become an input to ridge regression."""

    def fail(self, x):
        raise RuntimeError("Label failed")

    monkeypatch.setattr(NMPCController, "__call__", fail)
    data = run_study(Settings(info="learning", samples=2))
    assert data.training[0]["error"] == "Label failed"
    assert data.summary[0]["status"] == "failed"
    assert data.runs[0].metrics is None
    assert "failed_step" not in data.summary[0]



def test_mass_override_and_saturation(monkeypatch):
    """Track loss of balance separately from numerical failure."""

    monkeypatch.setattr(sys, "argv", [
        "main.py", "-i", "robust", "--mass", "1.2", "--x0", "0.8", "0.3",
        "--kp", "20", "--kd", "6",
    ])
    settings, _ = parse_args()
    study = run_study(settings)
    row = study.summary[0]
    assert row["mass"] == 1.2
    assert row["saturated_steps"] > 0 and row["crossed_horizontal"]
    assert row["status"] == "unsettled"
    assert row["completed_steps"] == 50
