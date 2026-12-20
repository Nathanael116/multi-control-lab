"""Check paired statistics, timing units and the saved-results plotting command."""

import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from PIL import Image

import main
from src.experiment import Settings, run_study
from src.plotter.control import contraction_bound, default_certificate, response
from src.plotter.data import (
    Study, latest_reproduction, learning_scores, online_times, paired_cost, peak_ratios, read_study, stress_counts,
)


@pytest.fixture
def small_study() -> Study:
    """Shuffle cases and model order so row-wise subtraction would give wrong results."""

    runs = pd.DataFrame([
        ("nmpc", 2, 0.25, 20, "settled"), ("policy", 1, 0.1, 9, "settled"),
        ("policy", 2, 0.25, 24, "settled"), ("nmpc", 1, 0.1, 10, "settled"),
        ("robust", 1, 0.1, 10, "settled"), ("robust", 2, 0.25, 20, "settled"),
        ("policy", 3, 0.6, 80, "unsettled"), ("policy", 4, 0.6, 7, "settled"),
        ("robust", 3, 0.6, 8, "settled"), ("nmpc", 3, 0.6, 8, "settled"),
    ], columns=["model", "case_id", "radius", "cumulative_cost", "status"])
    runs["mass"] = 1.0
    models = pd.DataFrame([dict(model="policy", samples=25, radius=0.45,
                                seed=11, label_ns=50000, fit_ns=1200)])
    test = pd.DataFrame(dict(region=["core", "core", "outer"], nmpc=[1, 1, 2],
                             policy=[4, 5, 0], policy_ns=[1000, 4000, 6000]))
    config = dict(grid_radii=[0.1, 0.25, 0.6], test_regions=[["core", 0, 0.25]])
    return Study(Path("."), config, runs, np.empty(0), np.empty(0), models, test)


def test_gap_uses_matched_cases_and_absolute_tail(small_study):
    gaps = paired_cost(small_study.core)
    np.testing.assert_allclose(gaps.policy, [-10, 20])
    scores = learning_scores(small_study).iloc[0]
    assert scores.gap_p95_pct == pytest.approx(19.5)
    assert scores.core_rmse == pytest.approx(np.sqrt(12.5))
    assert scores.outer_rmse == 2


def test_missing_pair_is_not_dropped(small_study):
    with pytest.raises(ValueError, match="complete cases"):
        paired_cost(small_study.core.iloc[1:])


def test_unsettled_runs_stay_in_the_denominator(small_study):
    hits, total = stress_counts(small_study)
    assert hits.iloc[-1, 0] == 1
    assert total.iloc[-1, 0] == 2
    assert learning_scores(small_study).stress_settled_pct.iloc[0] == 50


def test_latency_quantiles_are_in_microseconds(small_study):
    times = online_times(small_study)
    np.testing.assert_allclose(times.loc["policy"], [4, 5.8])


@pytest.fixture
def saved_case(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = Settings(info="all", steps=3, samples=10, horizon=2)
    return run_study(settings).save(asdict(settings))


def test_latest_complete_pair_and_explicit_override(saved_case):
    root = Path("results")
    for stamp in ("01", "02", "03"):
        batch = root / f"reproduce_{stamp}"
        case = shutil.copytree(saved_case, batch / "all_saved")
        full = shutil.copytree(saved_case, batch / "full_saved")
        if stamp != "03":
            (full / "test.csv").touch()
        paths = dict(all=case.as_posix(), full=full.as_posix())
        (batch / "manifest.json").write_text(json.dumps(paths), encoding="utf-8")

    expected = root / "reproduce_02"
    assert latest_reproduction() == dict(all=expected / "all_saved", full=expected / "full_saved")
    assert read_study("all").folder == expected / "all_saved"
    assert read_study("all", saved_case).folder == saved_case


def test_unfinished_reproduction_falls_back_to_standalone(saved_case):
    batch = Path("results/reproduce_01")
    batch.mkdir()
    assert read_study("all").folder == saved_case
    (batch / "manifest.json").write_text("{", encoding="utf-8")
    assert read_study("all").folder == saved_case


def test_response_samples_and_hold(saved_case):
    case = read_study("all", saved_case)
    fig = Figure()
    response(case, fig)
    angle, velocity, torque = fig.axes
    np.testing.assert_allclose(angle.lines[0].get_xdata(), [0, 0.1, 0.2, 0.3]) # type: ignore
    np.testing.assert_allclose(velocity.lines[1].get_ydata(), case.states[1, :, 1]) # type: ignore
    stairs = torque.patches[2].get_data() # type: ignore
    np.testing.assert_allclose(stairs.values, case.inputs[2, :, 0])
    np.testing.assert_allclose(stairs.edges, angle.lines[0].get_xdata()) # type: ignore


def test_certificate_depends_on_the_saved_design(saved_case):
    case = read_study("all", saved_case)
    assert default_certificate(case)
    case.config["settings"]["kp"] = 18
    assert not default_certificate(case)


def test_response_export_only_reads_saved_case(saved_case, monkeypatch):
    def unexpected_run(*args):
        pytest.fail("Plotting must not launch a simulation")

    monkeypatch.setattr(main, "run_study", unexpected_run)
    monkeypatch.setattr(sys, "argv", ["main.py", "plot", "--only", "response"])
    original_font = mpl.rcParams["font.family"]
    main.main()
    folder, = Path("figures").iterdir()
    assert mpl.rcParams["font.family"] == original_font
    image, = folder.iterdir()
    assert image.name == "01_response.png"
    with Image.open(image) as png:
        assert png.info["Source"] == saved_case.name
        assert png.info["dpi"][0] == pytest.approx(600, abs=0.01)


def test_peak_ratios_group_by_mass_and_ignore_zero_denominators():
    """The maximum can occur after the first step or in a different initial case."""

    paths = np.zeros((3, 3, 2))
    paths[:, :, 0] = [[1, 0.4, 0.32], [1, 0.5, 0.0], [1, 0.0, 0.0]]
    masses, peak = peak_ratios(paths, np.array([1.2, 0.8, 1.2]), np.eye(2))
    np.testing.assert_allclose(masses, [0.8, 1.2])
    np.testing.assert_allclose(peak, [0.25, 0.64])


def test_mass_dependent_bound_at_the_two_extremes():
    """The worst slope differs at the two ends of the mass interval."""

    P = np.array([[2, 1], [1, 2]])
    assert contraction_bound(0.8, P) == pytest.approx(0.7267243141)
    assert contraction_bound(1.2, P) == pytest.approx(0.7554774673)
