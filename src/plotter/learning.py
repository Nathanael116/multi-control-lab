"""Learning curves, torque predictions and held-out evaluation times."""

import numpy as np
import pandas as pd
from matplotlib.figure import FigureBase

from .data import Study
from .style import BLUE, COLORS, GRAY, INK, LINES, NAMES, RED, line_key, panel, time_axis


def data_demand(scores: pd.DataFrame, fig: FigureBase) -> None:
    """Keep all seeds visible and separate the coverage control from the size sweep."""

    error, gap = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.96, bottom=0.25, wspace=0.29)
    labels = []
    for i, ((n, r), group) in enumerate(scores.groupby(["samples", "radius"], sort=False)):
        labels.append(f"{n}\n{r:.2f}")
        # The horizontal offset identifies the same seed in both panels.
        x = i + np.linspace(-0.22, 0.22, len(group))
        error.plot(x, group.core_rmse, "o", ms=3.6, mew=0.75, mfc="none",
                   color=BLUE, label="Core" if i == 0 else None)
        error.plot(x, group.outer_rmse, "x", ms=3.9, mew=0.85,
                   color=RED, label="Outer" if i == 0 else None)
        gap.plot(x, group.gap_p95_pct, "o", ms=3.6, mew=0.75, mfc="none", color=INK)

    for ax, letter in zip([error, gap], "ab"):
        ax.set(yscale="log", xlim=(-0.5, len(labels) - 0.5))
        ax.set_xticks(range(len(labels)), labels)
        ax.text(-0.025, -0.033, "$N$\n$r$", ha="right", va="top", transform=ax.transAxes)
        ax.axvline(len(labels) - 1.5, ls=":", color=GRAY, lw=0.7)
        ax.margins(y=0.15)
        panel(ax, letter, -0.245)

    error.set_ylabel(r"Torque RMSE (N m)")
    error.legend(loc="lower left", ncols=2, handlelength=1, columnspacing=0.7)
    gap.set_ylabel(r"95th percentile of $|\Delta J|$ (%)")
    gap.axhline(5.0, color=RED, ls="--", lw=0.85)
    gap.text(0.955, 5.6, "5%", transform=gap.get_yaxis_transform(), ha="right", color=RED)


def coverage(study: Study, fig: FigureBase) -> None:
    """Compare two policies trained on matched directions at two different scales."""

    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.18], left=0.083, right=0.98,
                            bottom=0.22, top=0.90, wspace=0.20, hspace=0.13)
    parity = fig.add_subplot(grid[:, 0])
    angle = fig.add_subplot(grid[0, 1])
    torque = fig.add_subplot(grid[1, 1], sharex=angle)
    models = [study.policies(25, 0.15)[0], "nmpc", study.policies(25, 0.45)[0]]
    labels = [r"$r=0.15$", "NMPC", r"$r=0.45$"]
    fig.legend(handles=line_key(labels), loc="upper center", ncols=3,
               bbox_to_anchor=(0.77, 0.998), columnspacing=0.9, handlelength=2.0)

    test = study.test
    ticks = [-8, -4, 0, 4, 8]
    parity.set(aspect="equal", xlim=(-8.6, 8.6), ylim=(-8.6, 8.6),
               xticks=ticks, yticks=ticks, xlabel=r"$u_{\mathrm{NMPC}}$ (N m)",
               ylabel=r"$\hat{u}$ (N m)")
    parity.plot([-8, 8], [-8, 8], ":", color=BLUE, lw=0.85)
    for i, mark in [(0, "o"), (2, "x")]:
        parity.plot(test.nmpc, test[models[i]], mark, ms=3.3, mew=0.55,
                    color=COLORS[i], mfc="none", label=labels[i])
    parity.legend(loc="upper left", handlelength=1.2)

    # Select the illustrative trajectory by physical state, independent of row order.
    stress = study.stress
    initial = 0.6 * np.array([np.cos(np.pi / 6), np.sin(np.pi / 6)]) * study.config["state_scale"]
    rows = stress[np.isclose(stress.mass, 1.0)
                  & np.isclose(stress.theta0_rad, initial[0])
                  & np.isclose(stress.omega0_rad_s, initial[1])].set_index("model")
    t = np.arange(study.states.shape[1]) * study.config["dt"]
    end = min(t[-1], 0.8)
    for i in (1, 0, 2):
        run = rows.loc[models[i], "run_id"]
        style = dict(color=COLORS[i], ls=LINES[i])
        angle.plot(t[t <= end], study.states[run, t <= end, 0], **style)
        torque.stairs(study.inputs[run, :, 0], t, baseline=None, **style)
    angle.axhline(np.pi / 2, ls=":", color=GRAY, lw=0.75)
    angle.annotate(r"$\pi/2$", (0.04, np.pi / 2), xycoords=angle.get_yaxis_transform(),
                   xytext=(0, 3), textcoords="offset points", va="bottom")
    angle.margins(y=0.15)
    angle.set_ylabel(r"$\theta$ (rad)")
    angle.tick_params(labelbottom=False)
    torque.set(xlabel=r"$t$ (s)", ylabel=r"$u$ (N m)", yticks=[-8, 0, 8], ylim=(-10, 10))
    time_axis(torque, end)
    fig.align_ylabels([angle, torque])
    panel(parity, "a", -0.21)
    panel(torque, "b", -0.447)


def runtime(study: Study, fig: FigureBase) -> None:
    """Use a step at each observation with no interpolation in log time."""

    ax = fig.subplots()
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.22, top=0.95)
    representative = study.policies(100, 0.45)[0]
    us = study.test[["robust_ns", "nmpc_ns", f"{representative}_ns"]].to_numpy() / 1e3
    lower, upper = 0.8 * us.min(), 1.25 * us.max()
    fraction = np.r_[np.arange(len(us) + 1) / len(us), 1]
    for i, values in enumerate(us.T):
        x = np.r_[lower, np.sort(values), upper]
        ax.step(x, fraction, where="post", color=COLORS[i], ls=LINES[i], label=NAMES[i])
    ax.set_xlim(lower, upper)
    ax.set(xscale="log", ylim=(-0.03, 1.03), xlabel=r"Time per call ($\mu$s)",
           ylabel="Empirical CDF")
    ax.legend(loc="center", bbox_to_anchor=(0.55, 0.50))
