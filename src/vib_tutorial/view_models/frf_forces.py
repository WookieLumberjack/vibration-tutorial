"""The FRF matrix page's Forces tab (#478): which force made a measured response, H turned round.

The selected cell picks both ends: the force acts on its column's mass (the first, if several forces are ticked),
the sensor sits on its row's mass. The force (an impact, two, or a smooth random burst) drives the chain; the
sensor's samples, with noise, are y = G f, G the chain's sampled impulse response from the force to the sensor
(`core/force_id.markov`, its Markov parameters); and the force is worked back by the plain inverse, truncated SVD
or Tikhonov's α (`core/force_id`'s λ; λ is an eigenvalue on this page).

- `identify(state, system)` does the work once: the true force, G's SVD, the noisy measurement, the L-curve and
  the identified force (`Identified`).
- `force_view` is the force against the true one, with what solved it and how far off it is; `lcurve_view` the
  L-curve, its corner and the solution now; `picard_view` G's singular values and the data's coefficient on each.

Working on it: Qt-free (the package's docstring); `tests/test_frf_view.py` checks the panels against
`core/force_id`, and `tests/test_readiness.py` that they're plain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core import ChainSystem
from ..core import force_id as fid
from .plot import Curve
from .text import number as sig

FLOOR = 1e-300  # what a log axis draws a zero as
BLOWN_UP = 3.0  # an estimate past this many times the true force's peak is clipped on the plot


@dataclass(frozen=True)
class Identified:
    """The measurement and what it gives back: everything the tab's panels draw from."""

    force: int  # the mass the force is on
    sensor: int  # and the sensor
    h: float  # s, the sampling step
    truth: np.ndarray
    problem: fid.Problem
    curve: fid.LCurve
    lam: float | None  # Tikhonov's α, or the last singular value truncated SVD keeps; None for the plain inverse
    estimate: np.ndarray

    @property
    def error(self) -> float:
        return fid.error(self.estimate, self.truth)

    @property
    def decades(self) -> float:
        """How far G's singular values spread, the plain inverse's (those zero to round-off left out: under NumPy's
        `matrix_rank` tolerance, s₀ max(G's shape) ε; a displacement at the force's own mass gives one)."""
        s = self.problem.s
        kept = s[s > s[0] * max(self.problem.G.shape) * np.finfo(float).eps]
        return math.log10(float(kept[0] / kept[-1]))


def identify(state, system: ChainSystem) -> Identified:
    """The page's force measured at its sensor and identified as `state` (an `FrfTrial`) says."""
    force, sensor = min(state.inputs), state.output
    h = fid.step_for(system)
    truth = fid.force_history(state.shape, fid.SAMPLES, h, state.width)
    G = fid.markov(system, force, (sensor,), state.measure, h, fid.SAMPLES)
    p = fid.set_up(G, truth, state.noise / 100)
    curve = fid.l_curve(p)
    if state.method is fid.Method.INVERSE:
        lam, estimate = None, fid.inverse(p)
    elif state.method is fid.Method.TSVD:
        keep = max(1, min(int(state.keep), p.s.size))
        lam, estimate = float(p.s[keep - 1]), fid.tsvd(p, keep)
    else:
        lam = 10.0**state.log_lam
        estimate = fid.tikhonov(p, lam)
    return Identified(force, sensor, h, truth, p, curve, lam, estimate)


def how(state, found: Identified) -> str:
    """What solved it, in words."""
    if state.method is fid.Method.INVERSE:
        return "the plain inverse"
    if state.method is fid.Method.TSVD:
        return f"truncated SVD, q = {int(state.keep)}"
    assert found.lam is not None, "Tikhonov's α is set"
    return f"Tikhonov, α = {sig(found.lam)}"


@dataclass(frozen=True)
class ForceView:
    title: str
    truth: Curve
    estimate: Curve
    y_range: tuple[float, float] | None  # clipped, when the estimate is blown up; else None (fitted)
    smooth: bool  # drawn antialiased: off when blown up (its zigzag took Qt 70 ms to stroke)
    note: str


def force_view(state, found: Identified) -> ForceView:
    t = np.arange(fid.SAMPLES) * found.h
    top = float(np.abs(found.truth).max())
    big = float(np.abs(found.estimate).max())
    blown = big > BLOWN_UP * top
    measured = state.measure.value.lower()
    title = (
        f"The force on m{found.force + 1}, from m{found.sensor + 1}'s {measured} with {sig(state.noise, 3)} % "
        "noise: the true one and the one worked back"
    )
    note = (
        f"Identified by {how(state, found)}: off by <b>{sig(100 * found.error)} %</b> (the error's norm against "
        f"the force's). G's singular values span {sig(found.decades)} decades."
    )
    if blown:
        note += f" Its largest is {sig(big / top)} times the true force's (clipped here)."
    return ForceView(
        title,
        Curve(t, found.truth),
        Curve(t, found.estimate),
        (-1.5 * top, 1.5 * top) if blown else None,
        not blown,
        note,
    )


@dataclass(frozen=True)
class LCurveView:
    curve: Curve  # the residual ‖Gf − y‖ against the force's size ‖f‖, a point an α
    corner: Curve
    now: Curve  # the solution shown, if it is on the plot
    note: str


def lcurve_view(found: Identified) -> LCurveView:
    c, p = found.curve, found.problem
    k = int(np.argmin(np.abs(np.log(c.lams) - math.log(c.corner))))
    residual = float(np.linalg.norm(p.G @ found.estimate - p.y))
    size = float(np.linalg.norm(found.estimate))
    now = Curve.point(residual, size) if residual > 0 and size > 0 else Curve.empty()
    note = (
        f"Each point an α: the residual ‖Gf − y‖ against the force's size ‖f‖. The diamond is the corner, α = "
        f"{sig(c.corner)}; the dot is the solution now. Left of the corner, a smaller α buys almost no residual "
        f"and a much larger force (noise); below it, a larger α smooths the force away. The noise's own norm is "
        f"{sig(p.noise)}."
    )
    return LCurveView(Curve(c.residual, c.size), Curve.point(c.residual[k], c.size[k]), now, note)


@dataclass(frozen=True)
class PicardView:
    singular: Curve  # s_i against i
    data: Curve  # |u_iᵀy| against i
    lam: float | None  # the dashed line, where the method draws one
    y_range: tuple[float, float]  # log₁₀
    note: str


def picard_view(state, found: Identified) -> PicardView:
    p = found.problem
    i = np.arange(1, p.s.size + 1, dtype=float)
    low = max(float(p.s[-1]), float(p.s[0]) * 1e-22)
    note = (
        "G's singular values (line) and the data's coefficient on each direction (dots), |u<sub>i</sub>ᵀy|. Where "
        "the dots stop falling with the line, they're noise: dividing them by s<sub>i</sub> is what blows the plain "
        "inverse up."
    )
    if state.method is fid.Method.TIKHONOV:
        note += " The dashed line is α: Tikhonov keeps the directions above it."
    elif state.method is fid.Method.TSVD:
        note += " The dashed line is the last s<sub>i</sub> truncated SVD keeps."
    return PicardView(
        Curve(i, np.maximum(p.s, FLOOR)),
        Curve(i, np.maximum(np.abs(p.coefficients()), FLOOR)),
        found.lam,
        (math.log10(low), math.log10(float(p.s[0])) + 1),
        note,
    )
