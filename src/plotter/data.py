"""Read saved experiments and calculate the statistics used in each panel."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Study:
    """Keep the metadata and arrays from a single saved invocation together."""

    folder: Path
    config: dict
    runs: pd.DataFrame
    states: np.ndarray
    inputs: np.ndarray
    models: pd.DataFrame
    test: pd.DataFrame

    @property
    def core(self) -> pd.DataFrame:
        return self.runs[self.runs.radius <= self.config["test_regions"][0][2]]

    @property
    def stress(self) -> pd.DataFrame:
        return self.runs[self.runs.radius == max(self.config["grid_radii"])]

    def policies(self, samples: int, radius: float) -> list[str]:
        """Select policies by their saved training settings, ordered by seed."""

        rows = self.models
        group = rows[(rows.samples == samples) & np.isclose(rows.radius, radius)]
        return group.sort_values("seed").model.tolist()


def latest_reproduction() -> dict[str, Path]:
    """Use a completed run only when both source studies are available."""

    for file in sorted(Path("results").glob("reproduce_*/manifest.json"), reverse=True):
        try:
            manifest = json.loads(file.read_text(encoding="utf-8"))
            folders = {mode: Path(manifest[mode].replace("\\", "/")) for mode in ("all", "full")}
        except (OSError, ValueError, KeyError, AttributeError, TypeError):
            continue

        common = ("config.json", "summary.csv", "models.csv", "trajectories.npz")
        if (all((folder / name).is_file() for folder in folders.values() for name in common)
                and (folders["full"] / "test.csv").is_file()):
            return folders
    return {}


def read_study(mode: str, folder: Path | None = None) -> Study:
    """Load a saved comparison without importing the simulation or controllers."""

    if folder is None:
        folder = latest_reproduction().get(mode)
    if folder is None:
        folder = max(Path("results").glob(f"{mode}_*"), default=None)
    if folder is None or not (folder / "config.json").is_file():
        raise ValueError(f"Missing {mode} results. Run python main.py -i {mode} --save")

    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if config["settings"]["info"] != mode or "state_scale" not in config:
        raise ValueError(f"Expected a pendulum {mode} study in {folder}")

    if not config["settings"]["steps"]:
        raise ValueError("Time histories require a saved study with at least one control step")

    runs = pd.read_csv(folder / "summary.csv").sort_values("run_id")
    models = pd.read_csv(folder / "models.csv")
    test = pd.read_csv(folder / "test.csv") if mode == "full" else pd.DataFrame()
    with np.load(folder / "trajectories.npz") as trajectories:
        states, inputs = trajectories["states"], trajectories["inputs"]

    # Dropping a failed case would change the denominators in paired comparisons.
    if (not np.array_equal(runs.run_id, np.arange(config["runs"]))
            or len(states) != len(runs) or len(inputs) != len(runs)):
        raise ValueError(f"Summary and trajectory IDs disagree in {folder}")
    if (runs.status == "failed").any() or models.error.notna().any():
        raise ValueError(f"Resolve failed runs before plotting paired results from {folder}")
    if mode == "full":
        columns = ["robust", "nmpc", *models.model]
        if len(test) != 200 or test[columns].isna().any().any():
            raise ValueError(f"Incomplete independent predictions in {folder}")

    return Study(folder, config, runs, states, inputs, models, test)


def paired_cost(core: pd.DataFrame) -> pd.DataFrame:
    """Return signed percentage deviations from NMPC for identical initial cases."""

    costs = core.pivot(index="case_id", columns="model", values="cumulative_cost")
    if costs.isna().any().any() or (costs.nmpc <= 0).any():
        raise ValueError("Paired comparisons require complete cases and positive NMPC costs")
    return 100 * (costs.div(costs.nmpc, axis=0) - 1)


def learning_scores(study: Study) -> pd.DataFrame:
    """Compute each seed's statistics before aggregating across seeds."""

    gaps = paired_cost(study.core)
    scores = study.models[["model", "seed", "samples", "radius", "label_ns", "fit_ns"]].copy()
    scores["gap_p95_pct"] = gaps[scores.model].abs().quantile(0.95).to_numpy()
    for region, points in study.test.groupby("region"):
        errors = points[scores.model].sub(points.nmpc, axis=0)
        scores[f"{region}_rmse"] = np.sqrt((errors**2).mean()).to_numpy() #type: ignore
    for group, runs in [("core", study.core), ("stress", study.stress)]:
        rates = runs.status.eq("settled").groupby(runs.model).mean()
        scores[f"{group}_settled_pct"] = 100 * scores.model.map(rates)
    return scores.sort_values(["radius", "samples", "seed"], ascending=[False, True, True])


def stress_counts(study: Study) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Count all tested directions and all seeds for each training setting."""

    runs = study.stress
    names = {"robust": "Robust PD", "nmpc": "NMPC"}
    for row in study.models.sort_values(["radius", "samples"], ascending=[False, True]).itertuples():
        names[row.model] = f"{row.samples} labels, r = {row.radius:.2f}" #type: ignore
    grouped = runs.status.eq("settled").groupby([runs.model.map(names), runs.mass])
    order = list(dict.fromkeys(names.values()))
    return grouped.sum().unstack().loc[order], grouped.size().unstack().loc[order]


def online_times(study: Study) -> pd.DataFrame:
    """Summarize every policy on the same independent states, in microseconds."""

    samples = study.test.filter(regex="_ns$").rename(columns=lambda key: key[:-3]) / 1e3
    times = samples.quantile([0.5, 0.95]).T
    times.columns = ["median_us", "p95_us"]
    return times.rename_axis("model")


def peak_ratios(
    paths: np.ndarray, masses: np.ndarray, P: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the largest one-step Lyapunov ratio over all starts and steps per mass."""

    v = np.sum((paths @ P) * paths, axis=2)
    # Once a trajectory reaches the origin, V(next)/V(current) is undefined.
    ratios = np.divide(v[:, 1:], v[:, :-1], out=np.full_like(v[:, 1:], np.nan),
                       where=v[:, :-1] > 0)
    tested = np.unique(masses)
    return tested, np.array([np.nanmax(ratios[masses == m]) for m in tested])
