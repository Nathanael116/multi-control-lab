"""Plot the paired comparisons from the saved report tables."""

from pathlib import Path

import matplotlib as mpl
import pandas as pd
from matplotlib.figure import Figure

from .style import BLUE, GRAY, INK, RED, STYLE


def export_supplement(tables: Path, output: Path) -> None:
    """Show the saturated control law on one ray and the mass-dependent settling time."""

    source = {"Source": tables.parent.name}
    with mpl.rc_context(STYLE):
        data = pd.read_csv(tables / "torque_ray.csv")
        fig = Figure(figsize=(3.5, 2.0))
        ax = fig.subplots()
        fig.subplots_adjust(left=.15, right=.96, bottom=.21, top=.94)
        ax.axhline(0, color=GRAY, lw=.5)
        ax.axvline(.45, ls=":", color=GRAY, lw=.8)
        ax.plot(data.radius, data.cubic, color=RED, label="Cubic, all labels")
        # Both fits coincide here. Display one as sparse open markers.
        ax.plot(data.radius, data["filter"], color=BLUE, label="Cubic, filtered")
        ax.plot(data.radius, data.censored, color=INK, ls="none", marker="o",
                mfc="none", ms=3.5, mew=.65, markevery=35, label="One-sided loss")
        ax.set(xlabel=r"Radius $R$", ylabel=r"Torque $u$ (N m)", xlim=(0, 1),
               ylim=(-9.3, 9.3), yticks=[-8, -4, 0, 4, 8])
        ax.legend(loc="upper left", handlelength=1.6, fontsize=7.5)
        fig.savefig(output / "07_torque.png", dpi=600, metadata=source)

        data = pd.read_csv(tables / "identification.csv")
        data = data[data.mass != "all"]
        mass = data.mass.astype(float)
        fig = Figure(figsize=(3.5, 2.0))
        ax = fig.subplots()
        fig.subplots_adjust(left=.16, right=.96, bottom=.21, top=.94)
        ax.plot(mass, data.nominal_time_s, color=BLUE, marker="o", ms=3.5,
                label="Nominal NMPC")
        ax.plot(mass, data.time_s, color=RED, ls="--", marker="s", mfc="white",
                ms=3.5, label="Identified mass")
        ax.set(xlabel=r"Mass $m$ (kg)", ylabel=r"Mean settling time $t_{\rm s}$ (s)",
               xticks=mass, xlim=(.77, 1.23), ylim=(.72, 1.07))
        ax.legend(loc="upper left")
        fig.savefig(output / "08_identification.png", dpi=600, metadata=source)
