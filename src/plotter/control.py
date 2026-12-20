"""Closed-loop comparisons in physical time, state space and mass."""

import numpy as np
from matplotlib.figure import FigureBase
from matplotlib.ticker import MultipleLocator
from scipy.linalg import eigvalsh

from .data import Study, paired_cost, peak_ratios
from .style import BLUE, COLORS, GRAY, INK, LINES, MARKS, NAMES, RED, line_key, panel, time_axis


def response(study: Study, fig: FigureBase) -> None:
    """Stack the state and held input on a shared time axis."""

    axes = fig.subplots(3, 1, sharex=True)
    fig.subplots_adjust(left=0.165, right=0.97, bottom=0.15, top=0.90, hspace=0.11)
    fig.legend(handles=line_key(NAMES), loc="upper center", ncols=3,
               bbox_to_anchor=(0.54, 0.998), columnspacing=1.2)

    t = np.arange(study.states.shape[1]) * study.config["dt"]
    rows = study.runs.set_index("model")
    for i, model in enumerate(["robust", "nmpc", study.models.model.iloc[0]]):
        run = rows.loc[model, "run_id"]
        style = dict(color=COLORS[i], linestyle=LINES[i])
        for j in range(2):
            axes[j].plot(t, study.states[run, :, j], **style)
        axes[2].stairs(study.inputs[run, :, 0], t, baseline=None, **style)

    for ax, label in zip(axes, [r"$\theta$ (rad)", r"$\omega$ (rad/s)", r"$u$ (N m)"]):
        ax.set_ylabel(label)
        ax.locator_params(axis="y", nbins=4)
        ax.margins(y=0.12)
    time_axis(axes[-1], min(2.0, t[-1]))
    axes[-1].set_xlabel(r"$t$ (s)")
    fig.align_ylabels(axes)


def default_certificate(study: Study) -> bool:
    """Only draw the proved bound for the design used to establish it."""

    cfg = study.config
    physical = {
        "dt": 0.1, "gravity_m_s2": 9.81, "length_m": 1.0, "damping": 0.2,
        "state_scale": [1.0, 3.0], "torque_bounds_Nm": [-8.0, 8.0],
        "terminal_matrix": [[2.0, 1.0], [1.0, 2.0]],
        "integrator": "semi-implicit Euler",
    }
    return (all(cfg[k] == value for k, value in physical.items())
            and cfg["settings"]["kp"] == 20 and cfg["settings"]["kd"] == 6
            and study.runs.mass.between(0.8, 1.2).all())


def contraction_bound(mass: float, P: np.ndarray) -> float:
    """Bound V(next) / V(current) for the certified discrete PD design."""

    # Inside the ellipse sin(theta)/theta lies in [0.95, 1]. For each state,
    # the quadratic form is convex in this slope, so the endpoints suffice.
    b = 1 - 0.1 * (6 + 0.2) / mass
    bounds = []
    for slope in (0.95, 1.0):
        a = 0.1 * (9.81 * slope - 20 / mass) / 3
        A = np.array([[1 + 0.3 * a, 0.3 * b], [a, b]])
        bounds.append(eigvalsh(A.T @ P @ A, P)[-1])
    return max(bounds)


def certificate(study: Study, fig: FigureBase) -> None:
    """Compare the local PD proof with observed contraction at each tested mass."""

    left, right = fig.subplots(1, 2, width_ratios=[1, 1.36])
    fig.subplots_adjust(left=0.077, right=0.982, bottom=0.234, top=0.966, wspace=0.265)
    core = study.core
    runs = core[core.model == "robust"]
    P = np.array(study.config["terminal_matrix"])
    paths = study.states[runs.run_id] / study.config["state_scale"]
    blue = "#174e82"

    # The same initial states are reused across masses. Show each only once.
    starts = np.unique(paths[:, 0], axis=0)
    phi = np.linspace(0, 2 * np.pi, 721)
    circle = np.stack((np.cos(phi), np.sin(phi)))
    boundary = np.linalg.solve(np.linalg.cholesky(P).T, 0.5 * circle)
    left.set(aspect="equal", xlim=(-0.47, 0.47), ylim=(-0.47, 0.47),
             xlabel=r"$y_1=\theta$", ylabel=r"$y_2=\omega/3$")
    left.xaxis.set_major_locator(MultipleLocator(0.2))
    left.yaxis.set_major_locator(MultipleLocator(0.2))
    left.plot(*boundary, color=INK, lw=0.9)
    left.plot(*starts.T, "o", ms=2.5, color=blue, mew=0)
    left.text(-0.213, 0.334, r"$V\leq 0.25$", ha="center", va="center")

    # Torque before clipping is -20*y1 - 18*y2 in scaled coordinates.
    theta = np.array([-0.5, 0.5])
    for torque in (-8, 8):
        left.plot(theta, (-torque - 20 * theta) / 18, ls=(0, (5, 3)), color=GRAY, lw=0.7)
    left.text(-0.43, -0.4, r"$u=+8$", ha="left", va="center")
    left.text(0.43, 0.4, r"$u=-8$", ha="right", va="center")

    # Use a dense grid only for the analytical curve. Dots are saved runs.
    masses = np.linspace(0.8, 1.2, 401)
    upper = [contraction_bound(m, P) for m in masses]
    tested, observed = peak_ratios(paths, runs.mass.to_numpy(), P)
    right.set(xlim=(0.782, 1.218), xticks=tested, xlabel=r"$m$ (kg)",
              ylabel=r"$V(y_{k+1})/V(y_k)$")
    right.axhline(0.76, color=GRAY, ls=(0, (5, 3)), lw=0.8)
    right.text(0.8, 0.7582, "Uniform bound", va="top", color=GRAY)
    right.plot(masses, upper, color=INK, lw=1, label="Mass-dependent bound")
    right.plot(tested, observed, "o", color=blue, ms=4.6, mew=0.55, mec="white",
               label="Largest observed ratio")
    right.set_ylim(min(0.714, observed.min() - 0.003), max(0.764, observed.max() + 0.003))
    right.legend(loc="center left", bbox_to_anchor=(0.006, 0.63), handlelength=2.1)
    for ax, letter in zip((left, right), "ab"):
        ax.tick_params(top=False, right=False, labelsize=8.5)
        panel(ax, letter, -0.217)


def mass_sensitivity(study: Study, fig: FigureBase) -> None:
    """Use matched comparisons before averaging across initial states."""

    settle, cost = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.081, right=0.98, top=0.96, bottom=0.245, wspace=0.255)
    core = study.core
    mass = core[core.model == "nmpc"].set_index("case_id").mass
    times = core.groupby(["mass", "model"]).settling_time.mean().unstack()
    gaps = paired_cost(core).groupby(mass).mean()
    learned = study.policies(100, 0.45)

    for ax, table in [(settle, times), (cost, gaps)]:
        seeds = table[learned]
        for i, values in enumerate([table.robust, table.nmpc, seeds.median(axis=1)]):
            if ax is cost and i == 1:
                ax.axhline(0, color=BLUE, lw=0.85)
                continue
            ax.plot(table.index, values, ls=LINES[i], color=COLORS[i], marker=MARKS[i],
                    ms=4, mec=COLORS[i], mfc="white", mew=0.8, label=NAMES[i])
        # End caps are the extreme seed means, not a confidence interval.
        ax.vlines(table.index, seeds.min(axis=1), seeds.max(axis=1), color=RED, lw=0.65)
        for endpoints in (seeds.min(axis=1), seeds.max(axis=1)):
            ax.plot(table.index, endpoints, "_", color=RED, ms=4.5, mew=0.65)
        ax.set(xticks=table.index, xlabel=r"$m$ (kg)")
        ax.margins(x=0.07, y=0.12)
    settle.set_ylabel(r"Mean $t_{\mathrm{s}}$ (s)")
    settle.legend(loc="upper left")
    cost.set_ylabel(r"Mean $\Delta J$ (%)")
    panel(settle, "a", -0.23)
    panel(cost, "b", -0.23)
