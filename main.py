"""Compare controllers on a torque-driven inverted pendulum with uncertain mass."""

import argparse
import sys
from collections import Counter
from dataclasses import asdict
from math import isfinite
from pathlib import Path

from src import config
from src.experiment import Settings, run_study
from src.results import ExperimentResult


def parse_args() -> tuple[Settings, bool]:
    """Read command-line overrides and keep the course defaults elsewhere."""

    parser = argparse.ArgumentParser(
        description=__doc__, argument_default=argparse.SUPPRESS,
        epilog="See 'main.py plot --help' for figures or 'main.py reproduce --help' for the report.",
    )
    parser.add_argument(
        "-i", "--info", "--controller", type=lambda s: s.removesuffix("_controller"),
        choices=["robust", "nmpc", "learning", "all", "check", "full"],
        help="Run one controller (default robust), all three, 27 checks or 5280 runs.",
    )
    parser.add_argument("--x0", type=float, nargs=2, metavar=("THETA_RAD", "OMEGA_RAD_S"))
    parser.add_argument("--mass", "--mu", type=float, help="True mass in kg, from 0.8 to 1.2.")
    parser.add_argument("--steps", type=int, help="Number of control updates (default 50).")
    parser.add_argument("--tolerance", type=float, help="Scaled target radius (default 0.02).")
    parser.add_argument("--kp", "--gain", type=float, help="PD angle gain (default 20).")
    parser.add_argument("--kd", type=float, help="PD angular velocity gain (default 6).")
    parser.add_argument("--horizon", type=int, help="Prediction steps (default 8).")
    parser.add_argument("--terminal-weight", type=float, help="Terminal matrix multiplier (default 1).")
    parser.add_argument("--regularization", type=float, help="Ridge penalty (default 1e-4).")
    parser.add_argument("--seed", type=int, help="Training seed (default 11).")
    parser.add_argument("--samples", type=int, help="Training labels (default 100).")
    parser.add_argument("--radius", type=float, help="Scaled training radius (default 0.45).")
    parser.add_argument("--save", action="store_true", help="Save single runs under results/.")
    args = vars(parser.parse_args())
    save = args.pop("save", False)
    if "x0" in args:
        args["x0"] = tuple(args["x0"])
    settings = Settings(**args)

    # Batch comparisons use fixed grids, so never silently discard a custom case.
    batch = settings.info in ("check", "full")
    if batch and {"x0", "mass"} & args.keys():
        parser.error("check and full use fixed initial states and masses")
    if settings.info == "full" and {"seed", "samples", "radius"} & args.keys():
        parser.error("full uses the predefined training seeds, sizes and radii")
    if not config.MASS_MIN <= settings.mass <= config.MASS_MAX:
        parser.error("--mass must be between 0.8 and 1.2 kg")
    if not all(isfinite(v) for v in (*settings.x0, settings.kp, settings.kd)):
        parser.error("the initial state and gains must be finite")
    if settings.steps < 0 or settings.seed < 0 or settings.horizon < 1 or settings.samples < 1:
        parser.error("steps and seed must be nonnegative, horizon and samples positive")
    if not all(isfinite(v) and v >= 0 for v in (settings.tolerance, settings.terminal_weight)):
        parser.error("tolerance and terminal weight must be finite and nonnegative")
    if not all(isfinite(v) and v > 0 for v in (settings.regularization, settings.radius)):
        parser.error("regularization and training radius must be finite and positive")

    return settings, save or batch


def print_summary(result: ExperimentResult) -> None:
    """Print the settings and performance metrics for one experiment."""
    metrics = result.metrics
    if metrics is None:
        print(f"{result.controller_name} failed: {result.error}")
        return

    # A settling time of zero is valid. Only None means the target was missed.
    settling_time = (
        "N/A" if metrics.settling_time is None else f"{metrics.settling_time:.2f} s"
    )

    settings = {
        "Controller": result.controller_name,
        "Mass (kg)": f"{result.mass:.4f}",
        "Simulation steps": len(result.inputs),
        "Angle (rad)": result.states[0, 0],
        "Angular rate (rad/s)": result.states[0, 1],
    }
    scores = {
        "Final scaled error": f"{metrics.final_error:.8f}",
        "Peak torque (N m)": f"{metrics.peak_input:.8f}",
        "Squared torque integral": f"{metrics.control_energy:.8f}",
        "Cumulative cost": f"{metrics.cumulative_cost:.8f}",
        "Settling time": settling_time,
        "Success": metrics.success,
    }

    sections = (("Experiment Settings", settings), ("Performance Metrics", scores))

    # Align both sections using the longest label plus a two-space gap.
    label_width = max(len(label) for _, rows in sections for label in rows) + 2
    width = 50
    print("=" * width)
    print("Closed-Loop Experiment".center(width))
    print("=" * width)

    for title, rows in sections:
        print()
        print(title)
        print("-" * width)
        for label, value in rows.items():
            print(f"{label:<{label_width}}{value}")

    print("=" * width)


def plot_results() -> None:
    """Draw saved comparisons without rerunning the experiment."""

    from src.plotter import export_figures

    parser = argparse.ArgumentParser(prog="main.py plot", description=plot_results.__doc__)
    parser.add_argument("--case-dir", type=Path, help="Saved all_* directory (default latest).")
    parser.add_argument("--full-dir", type=Path, help="Saved full_* directory (default latest).")
    parser.add_argument("--only", choices=[
        "response", "certificate", "mass", "data", "coverage", "runtime",
    ], help="Export just one 600 dpi PNG.")
    args = parser.parse_args(sys.argv[2:])
    try:
        folder = export_figures(args.case_dir, args.full_dir, args.only)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    print(f"Figures saved to {folder}")


def reproduce() -> None:
    """Recreate the course report's numerical results and six figures."""

    from src.experiment import reproduce_report

    parser = argparse.ArgumentParser(prog="main.py reproduce", description=reproduce.__doc__)
    parser.add_argument("--output", type=Path, default=Path("."),
                        help="Parent directory for results/ and figures/ (default current directory).")
    parser.add_argument("--case-dir", type=Path, help="Reuse a saved default all_* study.")
    parser.add_argument("--full-dir", type=Path, help="Reuse a saved default full_* study.")
    args = parser.parse_args(sys.argv[2:])
    try:
        folder = reproduce_report(args.output, args.case_dir, args.full_dir)
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Report complete. See {folder / 'manifest.json'}")


def main() -> None:
    """Run the requested study and report completed and failed runs separately."""

    if sys.argv[1:2] == ["reproduce"]:
        reproduce()
        return
    if sys.argv[1:2] == ["plot"]:
        plot_results()
        return

    settings, save = parse_args()
    if settings.info == "full":
        print("Running 5280 closed-loop experiments and 200 independent tests...", flush=True)
    data = run_study(settings)
    if settings.info in ("check", "full"):
        counts = Counter(row["status"] for row in data.summary)
        print(f"Runs: {len(data.runs)}   Settled: {counts['settled']}   "
              f"Unsettled: {counts['unsettled']}   Failed: {counts['failed']}")
    else:
        for result in data.runs:
            print_summary(result)

    if save:
        folder = data.save(asdict(settings))
        print(f"Results saved to {folder}")


if __name__ == "__main__":
    main()
