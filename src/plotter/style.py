"""Matplotlib settings at the final one- and two-column print widths."""

from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

INK = "#161616"
BLUE = "#005caa"
RED = "#b33221"
GRAY = "#626262"
COLORS = [INK, BLUE, RED]
NAMES = ["PD", "NMPC", "Learned"]
LINES = ["-.", "-", "--"]
MARKS = ["s", "o", "^"]

STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "text.color": INK,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.55,
    "axes.labelpad": 2.0,
    "axes.axisbelow": True,
    "axes.unicode_minus": True,
    "xtick.top": True,
    "ytick.right": True,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "legend.fontsize": 8,
    "legend.handlelength": 2.6,
    "legend.handletextpad": 0.55,
    "legend.borderaxespad": 0.45,
    "legend.labelspacing": 0.25,
    "legend.frameon": False,
    "lines.linewidth": 1.05,
    "savefig.facecolor": "white",
}


def panel(ax: Axes, letter: str, offset: float = -0.32) -> None:
    """Keep the panel label outside the data rectangle."""

    ax.text(0.5, offset, f"({letter})", ha="center", va="top",
            transform=ax.transAxes, size=8.5)


def time_axis(ax: Axes, end: float) -> None:
    ax.set_xlim(0, end)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))


def line_key(labels: list[str]) -> list[Line2D]:
    return [
        Line2D([], [], ls=style, color=color, label=label)
        for label, style, color in zip(labels, LINES, COLORS)
    ]
