"""Mass identification and solver sensitivity on the shared test grid."""

from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd

from src import config
from src.controllers import NMPCController
from src.controllers.adaptive import IdentifyingNMPC, inverse_mass, projected_mass
from src.core.metrics import evaluate
from src.core.simulation import simulate
from src.plotter.data import Study
from .ablation import value


def noise_scan(study: Study, repeats: int = 1000) -> pd.DataFrame:
    """Perturb only the two velocity readings in the first identification step."""

    core = study.core
    cases = core[core.model == "nmpc"].sort_values("case_id")
    first = study.states[cases.run_id, :2]
    torque = study.inputs[cases.run_id, 0, 0]
    mass = cases.mass.to_numpy()
    # Reuse the same independent standard-normal draws at each noise level.
    e0, e1 = np.random.default_rng(2028).standard_normal((2, repeats, len(cases)))
    rows = []
    for sigma in (0., .001, .01):
        omega = first[:, 0, 1] + sigma * e0
        net = torque - config.DAMPING * omega
        valid = np.abs(net) > 1e-10
        rho = inverse_mass(first[:, 0, 0], omega, torque, first[:, 1, 1] + sigma * e1)[valid]
        actual = np.broadcast_to(mass, valid.shape)[valid]
        error = 100 * np.abs(projected_mass(rho) / actual - 1)
        raw = 100 * np.abs(1 / (rho * actual) - 1)
        rows.append(dict(sigma=sigma, seed=2028, repeats=repeats, estimates=len(rho),
                         min_net=np.abs(net[valid]).min(), raw_p95_pct=np.quantile(raw, .95),
                         projected_p95_pct=np.quantile(error, .95),
                         projected_median_pct=np.median(error)))
    return pd.DataFrame(rows)


def identification(study: Study, output: Path) -> None:
    """Use state history for prediction. True mass enters only simulation and scoring."""

    cases = study.runs[study.runs.model == "nmpc"].sort_values("case_id")
    rows = []
    for case in cases.itertuples():
        controller = IdentifyingNMPC()
        states, inputs = simulate(controller, study.states[case.run_id, 0], case.mass)
        metrics = evaluate(states, inputs)
        rows.append(dict(
            case_id=case.case_id, mass=case.mass, radius=case.radius,
            first_step=controller.identified_at, prediction_mass=controller.prediction_mass,
            mass_error=abs(controller.prediction_mass-case.mass), first_value=value(states[1]),
            settled=metrics.success, time_s=metrics.settling_time, nominal_time_s=case.settling_time,
            cost=metrics.cumulative_cost, nominal_cost=case.cumulative_cost,
            delta_pct=100 * (metrics.cumulative_cost / case.cumulative_cost - 1),
        ))
    data = pd.DataFrame(rows)
    data.to_csv(output / "identification_cases.csv", index=False)
    core = data[data.radius <= 0.25]
    means = core.groupby("mass")[["time_s", "nominal_time_s", "delta_pct"]].mean()
    means.loc["all"] = core[means.columns].mean()
    means.to_csv(output / "identification.csv")
    noise_scan(study).to_csv(output / "identification_noise.csv", index=False)

    # Deterministic controllers have one percentile each, with no seed aggregation.
    pd_cases = study.runs[study.runs.model == "robust"].set_index("case_id").loc[data.case_id]
    base = data.radius.to_numpy() <= .25
    baselines = []
    for name, costs, hits in [
        ("PD", pd_cases.cumulative_cost.to_numpy(), pd_cases.success.to_numpy()),
        ("ID", data.cost.to_numpy(), data.settled.to_numpy()),
    ]:
        gap = 100 * np.abs(costs / data.nominal_cost.to_numpy() - 1)
        baselines.append(dict(method=name, gap_p95_pct=np.quantile(gap[base], .95),
                              core_hits=hits[base].sum(), stress_hits=hits[~base].sum()))
    pd.DataFrame(baselines).to_csv(output / "baselines.csv", index=False)


def solver_scan(study: Study, output: Path) -> None:
    """Time 200 shared queries, then score only the 36 nominal core cases."""

    core = study.core
    cases = core[(core.model == "nmpc") & (core.mass == 1.0)]
    test = study.test[["theta_rad", "omega_rad_s"]].to_numpy()
    rows, timings = [], []
    for horizon, tol in [(8, 1e-4), (8, 1e-6), (8, 1e-8), (8, 1e-10),
                         (4, 1e-10), (12, 1e-10), (16, 1e-10)]:
        controller = NMPCController(horizon=horizon, ftol=tol)
        controller(np.array([0.2, 0.3]))
        for i, state in enumerate(test):
            start = perf_counter_ns()
            controller(state)
            elapsed = perf_counter_ns() - start
            timings.append(dict(horizon=horizon, ftol=tol, query=i, elapsed_ns=elapsed))
        for case in cases.itertuples():
            metrics = evaluate(*simulate(controller, study.states[case.run_id, 0], case.mass))
            rows.append(dict(horizon=horizon, ftol=tol, case_id=case.case_id,
                             cost=metrics.cumulative_cost, time_s=metrics.settling_time,
                             settled=metrics.success))
    runs, times = pd.DataFrame(rows), pd.DataFrame(timings)
    runs.to_csv(output / "scan_cases.csv", index=False)
    times.to_csv(output / "scan_timings.csv", index=False)
    keys = ["horizon", "ftol"]
    table = runs.groupby(keys, sort=False).agg(
        mean_cost=("cost", "mean"), mean_time_s=("time_s", "mean"), hits=("settled", "sum"),
    )
    table["median_ms"] = times.groupby(keys).elapsed_ns.median() / 1e6
    table.to_csv(output / "solver_scan.csv")
