"""Render the selected manuscript figures from saved experiments."""

from datetime import datetime
from functools import partial
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure

from . import control, learning
from .data import latest_reproduction, learning_scores, read_study
from .style import STYLE


def export_figures(
    case_dir: Path | None = None, full_dir: Path | None = None,
    only: str | None = None, output: Path | None = None,
) -> Path:
    """Save one 600 dpi PNG per figure with the source run in its metadata."""

    # Resolve both sources before rendering, even if another run finishes meanwhile.
    if case_dir is None and full_dir is None:
        pair = latest_reproduction()
        case_dir, full_dir = pair.get("all"), pair.get("full")

    panels = {}
    if only in (None, "response"):
        case = read_study("all", case_dir)
        panels["01_response"] = (3.5, 3.10), partial(control.response, case), case.folder

    if only != "response":
        full = read_study("full", full_dir)
        if control.default_certificate(full):
            panels["02_certificate"] = (7, 2.68), partial(control.certificate, full), full.folder
        panels["03_mass"] = (7, 2.60), partial(control.mass_sensitivity, full), full.folder
        if only in (None, "data"):
            scores = learning_scores(full)
            panels["04_data"] = (7, 2.65), partial(learning.data_demand, scores), full.folder
        panels["05_coverage"] = (7, 2.98), partial(learning.coverage, full), full.folder
        panels["06_runtime"] = (3.5, 2.10), partial(learning.runtime, full), full.folder

    if only:
        panels = {k: v for k, v in panels.items() if k.endswith("_" + only)}
        if not panels:
            raise ValueError("Figure unavailable. Check the name and certified PD settings")

    if output is None:
        output = Path("figures") / datetime.now().strftime("pendulum_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        for name, (size, draw, source) in panels.items():
            fig = Figure(figsize=size)
            draw(fig)
            fig.savefig(output / f"{name}.png", dpi=600, metadata={"Source": source.name})

    return output
