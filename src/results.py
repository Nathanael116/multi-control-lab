"""Store paired experiment results and write reproducible data files."""

import csv
import json
import platform
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy

from src import config
from src.core import FloatArray
from src.core.metrics import PerformanceMetrics


@dataclass(frozen=True)
class ExperimentResult:
    """Store one trajectory. Only completed runs receive scores."""

    controller_name: str
    mass: float
    states: FloatArray
    inputs: FloatArray
    metrics: PerformanceMetrics | None
    error: str = ""
    failed_step: int | None = None


@dataclass
class StudyResults:
    """Keep the summary rows in the same order as the trajectories."""

    runs: list[ExperimentResult] = field(default_factory=list)
    summary: list[dict] = field(default_factory=list)
    solver: list[dict] = field(default_factory=list)
    training: list[dict] = field(default_factory=list)
    models: list[dict] = field(default_factory=list)
    test: list[dict] = field(default_factory=list)

    def add_run(
        self, model: str, case_id: int, radius: float, result: ExperimentResult,
        log: list[tuple[int, int]],
    ) -> None:
        """Use case_id for paired comparisons and run_id for trajectory lookup."""

        row = dict(
            run_id=len(self.runs), model=model, case_id=case_id, mass=result.mass,
            theta0_rad=result.states[0, 0], omega0_rad_s=result.states[0, 1], radius=radius,
            peak_angle_rad=float(np.max(np.abs(result.states[:, 0]))),
            crossed_horizontal=bool(np.any(np.abs(result.states[:, 0]) >= np.pi / 2)),
            saturated_steps=int(np.sum(np.abs(result.inputs) >= config.U_MAX - 1e-8)),
            completed_steps=len(result.inputs), error=result.error,
        )
        if result.metrics is None:
            row["status"] = "failed"
            if result.failed_step is not None:
                row["failed_step"] = result.failed_step
        else:
            row["status"] = "settled" if result.metrics.success else "unsettled"
            row.update(asdict(result.metrics))
        for step, (status, iterations) in enumerate(log):
            self.solver.append(dict(
                run_id=row["run_id"], step=step, status=status, iterations=iterations,
            ))
        self.runs.append(result)
        self.summary.append(row)

    def save(self, settings: dict, root: Path = Path("results")) -> Path:
        """Save each invocation separately, including the final sampled states."""

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder = root / f"{settings['info']}_{stamp}"
        folder.mkdir(parents=True)

        for name in ("summary", "solver", "training", "models", "test"):
            rows = getattr(self, name)
            if rows:
                # Failure details and metrics can appear in different rows.
                columns = dict.fromkeys(key for row in rows for key in row)
                with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(columns))
                    writer.writeheader()
                    writer.writerows(rows)

        # Failed runs keep their valid samples. Missing entries remain NaN.
        steps = settings["steps"]
        states = np.full((len(self.runs), steps + 1, 2), np.nan)
        inputs = np.full((len(self.runs), steps, 1), np.nan)
        for i, result in enumerate(self.runs):
            states[i, :len(result.states)] = result.states
            inputs[i, :len(result.inputs)] = result.inputs
        np.savez_compressed(folder / "trajectories.npz", states=states, inputs=inputs)

        # Single-case defaults do not describe a grid or a multi-seed study.
        settings = settings.copy()
        if settings["info"] in ("check", "full"):
            settings.pop("mass")
            settings.pop("x0")
        if settings["info"] == "full":
            for key in ("seed", "samples", "radius"):
                settings.pop(key)

        metadata = dict(
            command=" ".join(["pdm run python main.py", *sys.argv[1:]]),
            settings=settings, runs=len(self.runs), dt=config.DT,
            plant="fixed-pivot inverted pendulum", integrator="semi-implicit Euler",
            gravity_m_s2=config.GRAVITY, length_m=config.LENGTH, damping=config.DAMPING,
            mass_nominal_kg=config.MASS_NOMINAL, mass_bounds_kg=[config.MASS_MIN, config.MASS_MAX],
            torque_bounds_Nm=[config.U_MIN, config.U_MAX], state_scale=config.STATE_SCALE,
            torque_weight=config.TORQUE_WEIGHT, terminal_matrix=config.TERMINAL_MATRIX,
            initial_guess_pd=[config.KP, config.KD],
            optimizer="SLSQP", ftol=config.FTOL, maxiter=config.MAXITER,
            feature_scale=config.FEATURE_SCALE, sampling="uniform by area in scaled coordinates",
            python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        )
        if settings["info"] == "full":
            metadata.update(
                test_seed=config.TEST_SEED, test_regions=config.TEST_REGIONS, #type: ignore
                grid_radii=config.GRID_RADII, grid_masses_kg=config.GRID_MASSES, #type: ignore
                seeds=sorted({row["seed"] for row in self.models}),
                sizes=sorted({row["samples"] for row in self.models}),
                training_radii=sorted({row["radius"] for row in self.models}),
            )
        (folder / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return folder
