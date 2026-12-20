"""Paired label-budget and saturation experiments using the full study's labels."""

from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.controllers.learning import LearningController, SwitchedController
from src.core import FloatArray
from src.core.metrics import evaluate
from src.core.simulation import simulate
from src.core.system import scaled_state
from src.plotter.data import Study

EXTRA_SIZES = (50, 75, 150, 200)
P = np.array(config.TERMINAL_MATRIX)


def value(x: FloatArray) -> FloatArray | np.float64:
    """Evaluate the common quadratic form on one state or a batch of states."""

    y = scaled_state(x)
    return np.sum((y @ P) * y, axis=-1)


def variants():
    """Each training size is a prefix of the same 400 samples for that seed."""

    for n in sorted((25, 100, 400, *EXTRA_SIZES)):
        yield "cubic", n
    for n in (25, 100, 400):
        for method in ("linear", "filter", "censored"):
            yield method, n
    yield "linear_filter", 100
    yield "switch", 100
    yield "regularized", 400


def fit_policy(rows: pd.DataFrame, method: str) -> tuple[LearningController, int]:
    """Use the original feature scale and change just the specified fitting rule."""

    states = rows[["theta_rad", "omega_rad_s"]].to_numpy()
    labels = rows.label.to_numpy()[:, None]
    penalty = config.REGULARIZATION
    if method == "regularized":
        penalty *= len(rows) / 25
    model = LearningController(penalty)
    rule = "cubic" if method in ("switch", "regularized") else method
    model.fit(states, labels, method=rule)
    kept = len(rows)
    if method in ("filter", "linear_filter"):
        kept = int(np.count_nonzero(np.abs(labels) < config.U_MAX - 1e-8))
    return model, kept


def summarize(scores: pd.DataFrame) -> pd.DataFrame:
    """Take the worst per-seed percentile, not a percentile of pooled cases."""

    result = scores.groupby(["method", "samples"], sort=False).agg(
        seeds=("seed", "size"), min_kept=("kept", "min"), max_kept=("kept", "max"),
        core_hits=("core_hits", "sum"), stress_hits=("stress_hits", "sum"),
        crossings=("crossings", "sum"), d_max_pct=("gap_p95_pct", "max"),
        terminal_d_max_pct=("terminal_gap_p95_pct", "max"),
        raw_outer_rmse=("raw_outer_rmse", "median"), outer_rmse=("outer_rmse", "median"),
        core_rmse=("core_rmse", "median"), saturation_margin=("saturation_margin", "min"),
    ).reset_index()
    result["passes_5pct"] = (result.d_max_pct <= 5) & (result.core_hits == result.seeds * 180)
    return result


def run_ablations(study: Study, output: Path) -> pd.DataFrame:
    """Refit each prefix and replay the exact initial conditions used by NMPC."""

    train = pd.read_csv(study.folder / "training.csv")
    ref = study.runs[study.runs.model == "nmpc"].sort_values("case_id")
    core = ref.radius.to_numpy() <= 0.25
    initial = study.states[ref.run_id, 0]
    reference = ref.cumulative_cost.to_numpy()
    terminal = reference + value(study.states[ref.run_id, -1])
    test = study.test
    query = test[["theta_rad", "omega_rad_s"]].to_numpy()
    outer = test.region.to_numpy() == "outer"
    expert = test.nmpc.to_numpy()
    scores, runs = [], []
    radius = np.linspace(0, 1, 501)
    ray = radius[:, None] * np.array([np.cos(np.pi/6), np.sin(np.pi/6)]) * config.STATE_SCALE
    torques = {"radius": radius}

    for seed in study.config["seeds"]:
        pool = train[(train.seed == seed) & (train.radius == config.TRAIN_RADIUS)]
        pool = pool.sort_values("sample")
        if not np.array_equal(pool["sample"], np.arange(400)) or pool.label.isna().any():
            raise ValueError(f"Incomplete 400-label prefix for seed {seed}")
        for method, n in variants():
            rows = pool.iloc[:n]
            model, kept = fit_policy(rows, method)
            key = dict(seed=seed, method=method, samples=n)

            control = SwitchedController(model) if method == "switch" else model
            if seed == 11 and n == 100 and method in ("cubic", "filter", "censored", "linear_filter"):
                torques[method] = [control(x) for x in ray]
            predicted = np.array([control(x) for x in query])
            errors = (predicted - expert)**2
            raw = np.array([model.features(x) @ model.weights for x in query])
            if method == "switch":
                outside = value(query) > 0.10
                raw[outside] = -query[outside] @ [config.KP, config.KD]
            margin = np.nan
            if method == "filter":
                sat = rows[rows.label.abs() >= config.U_MAX - 1e-8]
                raw_train = np.array([model.features(x) @ model.weights
                                      for x in sat[["theta_rad", "omega_rad_s"]].to_numpy()])
                if len(sat):
                    margin = np.min(raw_train * np.sign(sat.label.to_numpy()) - config.U_MAX)

            costs, endpoints, hits = [], [], []
            crossings = 0
            for x, case in zip(initial, ref.itertuples()):
                states, inputs = simulate(control, x, case.mass)
                metrics = evaluate(states, inputs)
                crossed = bool(np.max(np.abs(states[:, 0])) >= np.pi / 2)
                crossings += crossed
                costs.append(metrics.cumulative_cost)
                endpoints.append(value(states[-1]))
                hits.append(metrics.success)
                runs.append(dict(**key, case_id=case.case_id, cost=costs[-1],
                                 terminal=endpoints[-1], settled=hits[-1], crossed=crossed))

            # Only the three original cubic sizes have archived closed-loop scores.
            if method == "cubic" and n not in EXTRA_SIZES:
                name = f"learning_{seed}_{n}_{config.TRAIN_RADIUS}"
                baseline = study.runs[study.runs.model == name].sort_values("case_id")
                if not np.allclose(costs, baseline.cumulative_cost, rtol=1e-8, atol=1e-11):
                    raise ValueError(f"Could not reproduce saved costs for {name}")
            cost = np.array(costs)
            gap = 100 * np.abs(cost[core] / reference[core] - 1)
            alt = 100 * np.abs((cost + endpoints)[core] / terminal[core] - 1)
            scores.append(dict(
                **key, kept=kept, crossings=crossings, saturation_margin=margin,
                core_hits=np.sum(np.array(hits)[core]), stress_hits=np.sum(np.array(hits)[~core]),
                gap_p95_pct=np.quantile(gap, .95), terminal_gap_p95_pct=np.quantile(alt, .95),
                core_rmse=np.sqrt(errors[~outer].mean()), outer_rmse=np.sqrt(errors[outer].mean()),
                raw_outer_rmse=np.sqrt(np.mean((raw[outer] - expert[outer])**2)),
                **{f"w{i}": v for i, v in enumerate(model.weights)},
            ))

    per_seed = pd.DataFrame(scores)
    per_seed["gain_theta"] = -per_seed.w0 / config.FEATURE_SCALE
    per_seed["gain_scaled_rate"] = -per_seed.w1 / config.FEATURE_SCALE
    pd.DataFrame(torques).to_csv(output / "torque_ray.csv", index=False)
    pd.DataFrame(runs).to_csv(output / "ablation_cases.csv", index=False)
    per_seed.to_csv(output / "ablation_seeds.csv", index=False)
    summarize(per_seed).to_csv(output / "ablations.csv", index=False)
    return per_seed
