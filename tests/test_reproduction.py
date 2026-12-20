"""Exercise the report calculations without executing a full batch."""

import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import main
from src import config, experiment
from src.controllers import LearningController, NMPCController, RobustController
from src.controllers.adaptive import IdentifyingNMPC, estimate_mass
from src.controllers.learning import SwitchedController
from src.core.system import system_step
from src.reproduction.ablation import fit_policy, summarize, variants
from src.reproduction.prediction import noise_scan
from src.reproduction.checks import check_vertex, recovery
from src.reproduction.tables import check_study


def test_reproduce_dispatch(monkeypatch, tmp_path):
    def capture(output, case, full):
        assert (output, case, full) == (tmp_path, Path("one"), Path("many"))
        return output

    monkeypatch.setattr(experiment, "reproduce_report", capture)
    monkeypatch.setattr(sys, "argv", ["main.py", "reproduce", "--output", str(tmp_path),
                                     "--case-dir", "one", "--full-dir", "many"])
    main.main()


def test_filter_and_one_sided_saturation():
    # The fitted unsaturated pairs already imply torques beyond both limits.
    x = np.array([[.1, 0], [-.1, 0], [.2, 0], [-.2, 0], [.6, 0], [-.6, 0]])
    labels = np.array([-2., 2., -4., 4., -8., 8.])[:, None]
    filtered, censored, linear = (LearningController() for _ in range(3))
    filtered.fit(x, labels, method="filter")
    censored.fit(x, labels, method="censored")
    linear.fit(x, labels, method="linear")
    assert filtered(x[-1]) == 8 and filtered(x[-2]) == -8
    np.testing.assert_allclose(filtered.weights, censored.weights, atol=1e-6) # type: ignore
    np.testing.assert_array_equal(linear.weights[2:], np.zeros(4)) # type: ignore


def test_linear_filter_removes_both_saturation_signs():
    rows = pd.DataFrame(dict(theta_rad=[.1, -.1, .0, .0, .6, -.6],
                             omega_rad_s=[0., 0., .2, -.2, 0., 0.],
                             label=[-2., 2., -1.2, 1.2, -8., 8.]))
    model, kept = fit_policy(rows, "linear_filter")
    ref, _ = fit_policy(rows.iloc[:4], "linear")
    assert kept == 4 and ("linear_filter", 100) in list(variants())
    np.testing.assert_allclose(model.weights, ref.weights) # type: ignore
    np.testing.assert_array_equal(model.weights[2:], np.zeros(4)) # type: ignore


def test_first_transition_noise_and_projection():
    from types import SimpleNamespace

    x = np.array([.2, .3])
    u = -5.8
    for m, bound in [(.7, config.MASS_MIN), (1.3, config.MASS_MAX)]:
        assert estimate_mass(x, u, system_step(x, u, m)) == pytest.approx(bound)
    states = np.array([[x, system_step(x, u, m)] for m in (.8, 1.2)])
    cases = pd.DataFrame(dict(model="nmpc", case_id=[0, 1], run_id=[0, 1], mass=[.8, 1.2]))
    study = SimpleNamespace(core=cases, states=states, inputs=np.full((2, 1, 1), u))
    scan = noise_scan(study, repeats=50) # type: ignore
    pd.testing.assert_frame_equal(scan, noise_scan(study, repeats=50)) # type: ignore
    assert scan.estimates.tolist() == [100, 100, 100]
    assert scan.projected_p95_pct[0] < 1e-10
    assert 0 < scan.projected_p95_pct[2] < scan.raw_p95_pct[2]


def test_switch_and_estimator_use_only_observed_states():
    learned = LearningController()
    learned.weights = np.zeros(6)
    control = SwitchedController(learned)
    assert control(np.array([.1, 0])) == 0.
    assert control(np.array([.25, 0])) == RobustController()(np.array([.25, 0]))
    x = np.array([.2, .3])
    assert estimate_mass(x, .2*x[1], system_step(x, .2*x[1], 1.2)) is None
    for m in config.GRID_MASSES:
        nxt = system_step(x, -5.8, m)
        assert estimate_mass(x, -5.8, nxt) == pytest.approx(m)


def test_identification_is_local_to_one_trajectory():
    x = np.array([.2, .3])
    a = IdentifyingNMPC()
    u = a(x)
    assert u == pytest.approx(NMPCController()(x))
    a(system_step(x, u, 1.2))
    assert a.identified_at == 1 and a.prediction_mass == pytest.approx(1.2)
    assert IdentifyingNMPC().prediction_mass == config.MASS_NOMINAL == 1.0
    # Forward rollout, PD initialization and adjoint all need the new mass.
    plan = a.initial_guess(x)
    np.testing.assert_allclose(a.predict(x, plan)[1], system_step(x, plan[0], 1.2))
    assert plan[1] == pytest.approx(RobustController()(a.predict(x, plan)[1]))
    _, grad = a.cost_and_gradient(plan, x)
    eps = 1e-6
    finite = [(a.objective(plan + dv, x) - a.objective(plan - dv, x)) / (2*eps)
              for dv in eps*np.eye(len(plan))]
    np.testing.assert_allclose(grad, finite, atol=1e-8)


def test_worst_seed_and_settling_requirement():
    base = dict(method="cubic", samples=75, kept=75, core_hits=180, stress_hits=46,
                crossings=14, terminal_gap_p95_pct=4., raw_outer_rmse=4.,
                outer_rmse=.3, core_rmse=.1, saturation_margin=np.nan)
    scores = pd.DataFrame([dict(base, seed=11, gap_p95_pct=2.),
                           dict(base, seed=12, gap_p95_pct=6.)])
    assert not summarize(scores).passes_5pct.item()
    scores.loc[1, "gap_p95_pct"] = 5.
    assert summarize(scores).passes_5pct.item()
    scores.loc[1, "core_hits"] = 179
    assert not summarize(scores).passes_5pct.item()


def test_certificate_and_recovery_boundaries():
    gains = (F(20), F(18))
    torque, b11, det = check_vertex(gains, F("1.2"), F(1), F(".25"), F(".76"))
    assert torque < 64 and b11 > 0 and det > 0
    with pytest.raises(ValueError, match="Failed vertex"):
        check_vertex(gains, F("1.2"), F(1), F(".25"), F(".75"))
    data = recovery()
    brake = data[data["mode"] == "brake"]
    assert brake.first_horizontal_step.tolist() == [14, 14, 20, 20]
    assert (brake.min_outward_speed > 0).all()
    returned = data[data["mode"] == "return"]
    assert (returned.peak_angle > np.pi/2).all()
    assert (returned.final_error < config.TOLERANCE).all()


def test_reject_nondefault_archive(tmp_path):
    """A short custom experiment must not be presented as the report's baseline."""

    from dataclasses import asdict
    from src.plotter.data import read_study

    settings = experiment.Settings(info="all", steps=1, samples=3)
    folder = experiment.run_study(settings).save(asdict(settings), root=tmp_path)
    with pytest.raises(ValueError, match="default all"):
        check_study(read_study("all", folder), "all")
