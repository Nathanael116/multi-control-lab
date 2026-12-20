"""Verify the two appendices using decimal weights and the shared plant model."""

from fractions import Fraction as F
from itertools import product
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.core.system import system_step
from .ablation import EXTRA_SIZES

MASS = (F("0.8"), F("1.2"))
SLOPE = (F("0.95"), F(1))


def bilinear(x, y, u, v):
    """Return [x, y] P [u, v]^T."""
    return x * (2 * u + v) + y * (u + 2 * v)


def check_vertex(gain, mass, slope, level, rate):
    """Check positive definiteness and the squared torque bound."""
    k1, k2 = gain
    alpha = (F("9.81") * slope - k1 / mass) / 30
    beta = 1 - (k2 + F("0.6")) / (30 * mass)
    x, u = 1 + F("0.3") * alpha, F("0.3") * beta
    b11 = 2 * rate - bilinear(x, alpha, x, alpha)
    b22 = 2 * rate - bilinear(u, beta, u, beta)
    b12 = rate - bilinear(x, alpha, u, beta)
    det = b11 * b22 - b12**2
    torque_sq = level * 2 * (k1**2 - k1 * k2 + k2**2) / 3
    if b11 <= 0 or det <= 0 or torque_sq >= 64:
        raise ValueError(f"Failed vertex: {gain}, m={mass}, s={slope}")
    return torque_sq, b11, det


def learned_gains(level: F, models: pd.DataFrame):
    """Bound the two squared features by a triangle for each fitted policy."""

    scale = F(str(config.FEATURE_SCALE))
    t = level / scale**2
    for row in models.itertuples():
        w = [F(str(getattr(row, f"w{i}"))) for i in range(6)]
        for p, q in [(0, 0), (t, 0), (0, t)]:
            yield (-(w[0] + p*w[2] + q*w[4]) / scale,
                   -(w[1] + p*w[3] + q*w[5]) / scale)


def certificate(name, gains, level, rate, slopes=SLOPE):
    """Check all corner inequalities exactly, then round only for display."""

    values = [check_vertex(k, m, s, level, rate)
              for k, m, s in product(gains, MASS, slopes)]
    torque_sq, b11, det = zip(*values)
    return dict(group=name, c=float(level), gamma=float(rate), vertices=len(values),
                max_torque=sqrt(max(torque_sq)), min_b11=float(min(b11)), min_det=float(min(det)))


def certificates(folder: Path, scores: pd.DataFrame) -> pd.DataFrame:
    """Use freshly fitted weights for all supplementary rows in Table A.1."""

    original = pd.read_csv(folder / "models.csv", dtype=str)
    extra = scores[(scores.method == "cubic") & scores.samples.isin(EXTRA_SIZES)]
    revised = scores[scores.method.isin(["filter", "censored"])]
    linear = scores[scores.method == "linear_filter"]
    if (len(original), len(extra), len(revised), len(linear)) != (20, 20, 30, 5):
        raise ValueError("Incomplete policy groups for the vertex checks")
    results = [certificate("PD", [(F(20), F(18))], F("0.25"), F("0.76"))]
    for name, models, level, rate in [
        ("original", original, F("0.10"), F("0.92")),
        ("original", original, F("0.12"), F("0.94")),
        ("extra", extra, F("0.12"), F("0.94")),
        ("revised", revised, F("0.24"), F("0.77")),
    ]:
        results.append(certificate(name, learned_gains(level, models), level, rate,
                                   (1 - level/9, F(1))))
    # Each linear fit has one constant gain, so only mass and slope vary.
    level = F("0.245")
    scale = F(str(config.FEATURE_SCALE))
    gains = [(-F(str(row.w0))/scale, -F(str(row.w1))/scale) for row in linear.itertuples()]
    results.append(certificate("linear_filter", gains, level, F("0.76"), (1 - level/9, F(1))))
    return pd.DataFrame(results)


def recovery() -> pd.DataFrame:
    """Replay Table B.1's feasible torque sequences and maximum braking."""

    rows = []
    for j, torques in [(1, [-5.217, 3.591, -4.858, 4.570]),
                       (2, [-4.081, 2.472, -5.236, 4.937])]:
        for direction in (j, j+6):
            sign = 1 if direction == j else -1
            psi = np.pi * direction / 6
            x0 = 0.6 * np.array([np.cos(psi), np.sin(psi)]) * config.STATE_SCALE
            for mode, commands in [("brake", [-8.0]*4), ("return", torques)]:
                x = x0
                path = [x]
                for u in np.repeat(commands, [20, 14, 10, 6]):
                    x = system_step(x, sign * u, 1.2)
                    path.append(x)
                states = np.array(path)
                peak = np.max(np.abs(states[:, 0]))
                first = np.flatnonzero(np.abs(states[:, 0]) >= np.pi/2)[0]
                rows.append(dict(
                    mode=mode, direction=direction, first_horizontal_step=first,
                    min_outward_speed=np.min(sign * states[:first+1, 1]),
                    peak_angle=peak, final_error=np.linalg.norm(x / config.STATE_SCALE),
                    **{f"torque_{i+1}": sign*u for i, u in enumerate(commands)},
                ))
    return pd.DataFrame(rows)
