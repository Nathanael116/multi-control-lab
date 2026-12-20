"""Organize individual runs and paired closed-loop experiments."""

import json
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from src import config
from src.controllers import LearningController, NMPCController, RobustController
from src.core import Controller, FloatArray
from src.core.metrics import evaluate
from src.core.simulation import SimulationError, simulate
from src.core.system import scaled_state
from src.results import ExperimentResult, StudyResults


@dataclass(frozen=True)
class Settings:
    """Collect the options for one invocation of main.py."""

    info: str = "robust"
    x0: tuple[float, float] = config.INITIAL_STATE
    mass: float = config.MASS_NOMINAL
    steps: int = config.SIM_STEPS
    tolerance: float = config.TOLERANCE
    kp: float = config.KP
    kd: float = config.KD
    horizon: int = config.HORIZON
    terminal_weight: float = config.TERMINAL_WEIGHT
    regularization: float = config.REGULARIZATION
    seed: int = config.TRAIN_SEED
    samples: int = config.TRAIN_SAMPLES
    radius: float = config.TRAIN_RADIUS


def run_experiment(
    controller: Controller,
    x0: FloatArray,
    mass: float,
    steps: int = config.SIM_STEPS,
    tolerance: float = config.TOLERANCE,
) -> ExperimentResult:
    """Score a completed trajectory or keep the valid prefix of a failed run."""

    name = type(controller).__name__
    try:
        states, inputs = simulate(controller, x0, mass, steps)
    except SimulationError as error:
        return ExperimentResult(
            name, mass, error.states, error.inputs, None, str(error), error.step
        )

    return ExperimentResult(name, mass, states, inputs, evaluate(states, inputs, tolerance))


def cases(settings: Settings) -> list[tuple[FloatArray, float, float]]:
    """Return (initial state, mass, scaled radius) for each case."""

    if settings.info == "full":
        # Keep the generating radius so roundoff cannot split the boundary group.
        return [
            (r * np.array([np.cos(angle), np.sin(angle)]) * config.STATE_SCALE, mass, r)
            for r in config.GRID_RADII
            for angle in np.arange(12) * np.pi / 6
            for mass in config.GRID_MASSES
        ]

    if settings.info == "check":
        return [
            (x, mass, float(np.linalg.norm(scaled_state(x))))
            for x in np.array([config.INITIAL_STATE, (-0.20, -0.30), (0.30, -0.60)])
            for mass in (config.MASS_MIN, config.MASS_NOMINAL, config.MASS_MAX)
        ]

    x0 = np.array(settings.x0, dtype=float)
    return [(x0, settings.mass, float(np.linalg.norm(scaled_state(x0))))]


def sample_states(
    rng: np.random.Generator, count: int, radius: float, inner: float = 0.0
) -> FloatArray:
    """Sample a disk or annulus in scaled coordinates, then return physical states."""

    angles = rng.uniform(0, 2 * np.pi, count)
    radii = np.sqrt(rng.uniform(inner**2, radius**2, count))
    points = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
    return points * config.STATE_SCALE


def generate_labels(
    teacher: NMPCController, points: FloatArray, seed: int, radius: float,
    data: StudyResults,
) -> tuple[FloatArray, list[int]]:
    """Keep one offline timing and one label per sampled state."""

    labels = np.empty((len(points), 1))
    times = []
    for i, x in enumerate(points):
        u, elapsed, error = timed_input(teacher, x)
        labels[i, 0] = u
        times.append(elapsed)
        data.training.append(dict(
            seed=seed, radius=radius, sample=i, theta_rad=x[0], omega_rad_s=x[1],
            label=u, label_ns=elapsed, error=error,
        ))
    return labels, times


def train_models(
    teacher: NMPCController, settings: Settings, data: StudyResults
) -> dict[str, LearningController | None]:
    """Share NMPC labels across nested training sets and refit for each size."""

    full = settings.info == "full"
    seeds = range(11, 16) if full else [settings.seed]
    sizes = (25, 100, 400) if full else (settings.samples,)
    models = {}

    for seed in seeds:
        rng = np.random.default_rng(seed)
        # Reuse the same prefix as the full experiment, even in a single run.
        pool = sample_states(rng, max(400, max(sizes)), settings.radius)
        states = pool[:max(sizes)]
        datasets = [(states, settings.radius, sizes)]
        if full:
            # Preserve directions and relative radii, then recompute the labels.
            datasets.append((states[:25] / 3, settings.radius / 3, (25,)))

        for points, radius, counts in datasets:
            labels, times = generate_labels(teacher, points, seed, radius, data)
            for count in counts:
                name = f"learning_{seed}_{count}_{radius}"
                # A failed label affects only models that use this prefix.
                row = dict(model=name, seed=seed, radius=radius, samples=count)
                if np.isnan(labels[:count]).any():
                    models[name] = None
                    data.models.append(dict(row, error="Missing NMPC label"))
                    continue

                model = LearningController(settings.regularization)
                t0 = perf_counter_ns()
                model.fit(points[:count], labels[:count])
                fit_ns = perf_counter_ns() - t0
                weights = {f"w{i}": w for i, w in enumerate(model.weights)} #type: ignore
                data.models.append(dict(
                    row, fit_ns=fit_ns, label_ns=sum(times[:count]), **weights, error="",
                ))
                models[name] = model

    return models


def timed_input(controller: Controller, x: FloatArray) -> tuple[float, int, str]:
    """Measure one control call without including data storage or file I/O."""

    start = perf_counter_ns()
    try:
        u = controller(x)
        return u, perf_counter_ns() - start, ""
    except RuntimeError as error:
        return np.nan, perf_counter_ns() - start, str(error)


def benchmark_policies(controllers: dict[str, Controller | None], data: StudyResults) -> None:
    """Time the controllers on shared independent states and compare with NMPC."""

    rng = np.random.default_rng(config.TEST_SEED)
    for controller in controllers.values():
        if controller is not None:
            timed_input(controller, np.array(config.INITIAL_STATE))

    for region, inner, outer in config.TEST_REGIONS:
        states = sample_states(rng, 100, outer, inner)
        for i, x in enumerate(states):
            row = dict(region=region, sample=i, theta_rad=x[0], omega_rad_s=x[1])
            for name, controller in controllers.items():
                if controller is None:
                    continue
                u, elapsed, error = timed_input(controller, x)
                row[name] = u #type: ignore
                row[f"{name}_ns"] = elapsed
                if error:
                    row[f"{name}_error"] = error
            data.test.append(row)


def run_study(settings: Settings) -> StudyResults:
    """Build each controller once and replay the same cases for all of them."""

    data = StudyResults()
    controllers: dict[str, Controller | None] = {}
    compare = settings.info in ("all", "check", "full")

    if compare or settings.info == "robust":
        controllers["robust"] = RobustController(settings.kp, settings.kd)
    if compare or settings.info in ("nmpc", "learning"):
        teacher = NMPCController(settings.horizon, settings.terminal_weight)
        if compare or settings.info == "nmpc":
            controllers["nmpc"] = teacher
        if compare or settings.info == "learning":
            controllers.update(train_models(teacher, settings, data))

    grid = cases(settings)
    for name, controller in controllers.items():
        for case_id, (x0, mass, radius) in enumerate(grid):
            log: list[tuple[int, int]] = []
            if isinstance(controller, NMPCController):
                controller.solver_log = log

            if controller is None:
                result = ExperimentResult(
                    "LearningController", mass, x0[None, :], np.empty((0, 1)),
                    None, "Training failed. See training.csv for the missing label.",
                )
            else:
                result = run_experiment(
                    controller, x0, mass, settings.steps, settings.tolerance
                )
            data.add_run(name, case_id, radius, result, log)
        if isinstance(controller, NMPCController):
            controller.solver_log = None

    if settings.info == "full":
        benchmark_policies(controllers, data)

    return data


def nominal_experiment(controller: str = "robust") -> ExperimentResult:
    """Run one controller at the reference state and nominal mass."""

    return run_study(Settings(info=controller)).runs[0]


def reproduce_report(
    output: Path = Path("."), case_dir: Path | None = None, full_dir: Path | None = None,
) -> Path:
    """Run the report end to end, optionally reusing explicitly chosen batches."""

    import pandas as pd
    import scipy

    from src.plotter import export_figures
    from src.plotter.data import Study, read_study
    from src.plotter.supplement import export_supplement
    from src.reproduction.ablation import run_ablations
    from src.reproduction.checks import certificates, recovery
    from src.reproduction.prediction import identification, solver_scan
    from src.reproduction.tables import check_study, original_tables

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = output / "results" / f"reproduce_{stamp}"
    tables = folder / "tables"
    figures = output / "figures" / f"pendulum_{stamp}"
    tables.mkdir(parents=True)

    def prepare(mode: str, saved: Path | None) -> Study:
        if saved is None:
            print(f"Generating {mode} study...", flush=True)
            settings = Settings(info=mode)
            saved = run_study(settings).save(asdict(settings), root=folder)
        study = read_study(mode, saved)
        check_study(study, mode)
        return study

    print(f"Report results: {folder}", flush=True)
    case = prepare("all", case_dir)
    full = prepare("full", full_dir)
    original_tables(case, full, tables)
    print("Refitting policies and checking the two appendices...", flush=True)
    scores = run_ablations(full, tables)
    certificates(full.folder, scores).to_csv(tables / "certificates.csv", index=False)
    recovery().to_csv(tables / "recovery.csv", index=False)
    print("Running the identification and solver comparisons...", flush=True)
    identification(full, tables)
    solver_scan(full, tables)
    export_figures(case.folder, full.folder, output=figures)
    export_supplement(tables, figures)

    # Only completed reproductions have a manifest. Source batches remain untouched.
    manifest = dict(
        command=" ".join(["python main.py", *sys.argv[1:]]),
        python=platform.python_version(), platform=platform.platform(), numpy=np.__version__,
        scipy=scipy.__version__, pandas=pd.__version__,
        all=str(case.folder), full=str(full.folder), figures=str(figures),
        reused_all=case_dir is not None, reused_full=full_dir is not None,
        files=sorted(p.name for p in tables.glob("*.csv")),
    )
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Figures: {figures}")
    return folder
