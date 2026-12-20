"""Summarize the original runs using the same pairings as the plotted data."""

from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.controllers.learning import LearningController
from src.core.system import scaled_state
from src.plotter.control import contraction_bound, default_certificate
from src.plotter.data import (
    Study, learning_scores, online_times, paired_cost, peak_ratios, stress_counts,
)


def check_study(study: Study, mode: str) -> None:
    """Only apply the report's numerical certificates to its original design."""

    cfg = study.config
    settings = cfg["settings"]
    fixed = dict(steps=50, tolerance=.02, horizon=8, terminal_weight=1., regularization=1e-4)
    if mode == "all":
        fixed.update(mass=1., x0=[.2, .3], radius=.45, samples=100, seed=11)
    if not default_certificate(study) or any(settings[k] != v for k, v in fixed.items()):
        raise ValueError(f"Use the default {mode} study for the report")
    params = dict(feature_scale=.45, torque_weight=.005, ftol=1e-10, maxiter=100,
                  mass_nominal_kg=1., initial_guess_pd=[20., 6.])
    if mode == "full":
        params.update(runs=5280, seeds=list(range(11, 16)), grid_masses_kg=list(config.GRID_MASSES),
                      grid_radii=list(config.GRID_RADII), test_seed=config.TEST_SEED)
        paired_cost(study.runs)
    if any(cfg[k] != v for k, v in params.items()):
        raise ValueError(f"Unexpected {mode} configuration in {study.folder}")


def original_tables(case: Study, study: Study, output: Path) -> None:
    """Export Tables 5.1–5.3 and 5.5 plus the mass and contraction summaries."""

    case.runs.to_csv(output / "nominal.csv", index=False)
    scores = learning_scores(study)
    # The coefficient ratio alone does not measure the online torque error.
    w = study.models.set_index("model").loc[scores.model, [f"w{i}" for i in range(6)]].to_numpy()
    scores["cubic_ratio"] = np.linalg.norm(w[:, 2:], axis=1) / np.linalg.norm(w[:, :2], axis=1)
    scores[["gain_theta", "gain_rate_scaled"]] = -w[:, :2] / config.FEATURE_SCALE
    train = pd.read_csv(study.folder / "training.csv")
    saturated = train[train.label.abs() >= config.U_MAX - 1e-8]
    scores["saturated_labels"] = [
        ((saturated.seed == row.seed) & (saturated.radius == row.radius)
         & (saturated["sample"] < row.samples)).sum()
        for row in scores.itertuples()
    ]
    scores.to_csv(output / "original_seeds.csv", index=False)
    groups = scores.groupby(["radius", "samples"], sort=False)
    budgets = groups.agg(
        core_rmse=("core_rmse", "median"), outer_rmse=("outer_rmse", "median"),
        d_median_pct=("gap_p95_pct", "median"), d_max_pct=("gap_p95_pct", "max"),
        label_ms=("label_ns", "median"), fit_ms=("fit_ns", "median"),
    )
    budgets[["label_ms", "fit_ms"]] /= 1e6
    budgets.to_csv(output / "budgets.csv")
    hits, totals = stress_counts(study)
    hits["hits"] = hits.sum(axis=1)
    hits["cases"] = totals.sum(axis=1)
    stress = study.stress
    names = {"robust": "Robust PD", "nmpc": "NMPC"}
    for row in study.models.itertuples():
        names[row.model] = f"{row.samples} labels, r = {row.radius:.2f}"
    hits["crossed_pct"] = 100 * stress.crossed_horizontal.groupby(stress.model.map(names)).mean()
    hits.to_csv(output / "stress.csv")
    online_times(study).to_csv(output / "online.csv")

    core = study.core
    masses = core[core.model == "nmpc"].set_index("case_id").mass
    times = core.groupby(["mass", "model"]).settling_time.mean().unstack()
    gaps = paired_cost(core).groupby(masses).mean()
    result = pd.DataFrame(index=times.index)
    for data, label in [(times, "time_s"), (gaps, "delta_pct")]:
        result[f"pd_{label}"] = data.robust
        result[f"nmpc_{label}"] = data.nmpc
        result[f"learned_{label}"] = data[study.policies(100, .45)].median(axis=1)

    runs = core[core.model == "robust"]
    P = np.array(config.TERMINAL_MATRIX)
    grid, peaks = peak_ratios(scaled_state(study.states[runs.run_id]), runs.mass.to_numpy(), P)
    result["observed_ratio"] = pd.Series(peaks, index=grid)
    result["ratio_bound"] = [contraction_bound(m, P) for m in result.index]
    result.to_csv(output / "mass.csv")

    # Reconstruct the cancellation between the linear and cubic terms in Figure 5.4.
    rows = []
    for radius in (.15, .45):
        name = study.policies(25, radius)[0]
        match = stress[(stress.model == name) & (stress.mass == 1.0)
                       & np.isclose(stress.theta0_rad, .6*np.cos(np.pi/6))
                       & np.isclose(stress.omega0_rad_s, .9)]
        run = match.run_id.item()
        columns = [f"w{i}" for i in range(6)]
        weights = study.models.set_index("model").loc[name, columns].to_numpy(dtype=float)
        for k, x in enumerate(study.states[run, :-1]):
            phi = LearningController.features(x)
            rows.append(dict(model=name, step=k, theta=x[0], omega=x[1],
                             linear=phi[:2] @ weights[:2], cubic=phi[2:] @ weights[2:],
                             torque=study.inputs[run, k, 0]))
    pd.DataFrame(rows).to_csv(output / "coverage.csv", index=False)
