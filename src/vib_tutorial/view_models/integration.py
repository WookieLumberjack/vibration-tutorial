"""The Numerical integration page's view model (#478 Phase 4): its state, and what each panel shows of the live run.

The page runs the oscillator's true motion and two schemes stepping it (`live_integration.LiveIntegration`): the
reader drags Δt and changes m, k and c as it runs. Each panel is one pure function of the state and the run:

- `IntegrationTrial` is the page's state (its trials, problems and Defaults): the oscillator, the step as steps a
  period of the first mode (Δt = T₁/n), the start, the force, the two schemes, HHT-α's α, the tab and whether the
  tabs' theory curves show.
- `body_view`: each scheme's masses where its last step left them, against the true motion (the ghost), or blown up.
- `time_view`: the true motion's trace, each run's steps as dots on it (the strobe), the changes marked;
  `error_view` each run's error at its steps.
- `step_text`, `info`, `scheme_rows`: Δt and ωΔt mode by mode; each scheme's ρ, period error and numerical damping
  at this step, read from its amplification matrix (`core/integration.py`'s `spectral`), and whether it has blown
  up.
- **The spectral plots built by hand** (#478 item 3): `measure` reads a run's own steps, fitting
  x<sub>n+1</sub> = p x<sub>n</sub> + q x<sub>n−1</sub> (the free motion of a one-step map has two roots that
  matter, λ² − pλ − q = 0), so ρ = |λ| and the period error ω<sub>d</sub>Δt/θ − 1 come from what the scheme did,
  not from its formula. `SpectralRecorder.take(live)` lands a point for each run once it has `MIN_STEPS` steps
  since its last change (or has blown up after `FEWEST`), at its Δt/T; each point keeps the model it was measured
  on, and a later model's draws the earlier faded. `spectral_view` draws them, with the theory's curves over them
  once asked for (`theory`), the step marked for each mode. Only a free run of one mass is measured: a force or the
  stiff mode puts a second motion in x₁ that the two-root fit can't separate (`measurable` says why not).

Working on it: Qt-free (the package's docstring); `tests/test_integration_view.py` checks the panels against the
core, a measurement against `spectral`, and the recorder landing and fading points.
"""

from __future__ import annotations

import math
from collections.abc import Hashable
from dataclasses import dataclass

import numpy as np

from ..core.integration import STABLE_LIMIT, TWO_PI, Model, Scheme, spectral, spectral_curves
from ..core.practice import Prediction
from .live_integration import COL, Drive, LiveIntegration, period
from .record import SampleBuffer
from .text import fmt, number

TAB_RADIUS, TAB_PERIOD, TAB_DAMPING = range(3)
TABS = ("Spectral radius", "Period error", "Numerical damping")
ROLES = ("mode.0", "mode.1")  # each slot's color
RATIOS = np.logspace(-2, 1, 241)  # Δt/T for the theory's curves
SPANS = ((0.0, 2.0), (-50.0, 100.0), (-10.0, 20.0))  # each tab's y range (ρ; %; %)
MIN_STEPS = 10  # a run's steps since its last change before its point lands ...
FEWEST = 4  # ... or, blown up, this many
SKIP = 2  # the first steps after a change, left out of the fit (a three-root scheme's third root dies away)
WINDOW = 4.0  # periods of the first mode the time plot shows


@dataclass(frozen=True)
class IntegrationTrial:
    """The page's state (see the module)."""

    name: str
    note: str
    per_period: float = 10.0  # Δt = T₁ / this
    mass: float = 1.0
    stiffness: float = 400.0
    damping: float = 0.0
    stiff_hz: float = 0.0
    x0: float = 0.01
    force: float = 0.0
    freq_hz: float = 2.0
    scheme_a: Scheme = Scheme.CENTRAL
    scheme_b: Scheme = Scheme.AVERAGE
    alpha: float = -0.1
    tab: int = TAB_RADIUS
    theory: bool = False  # the tabs' theory curves shown over the measured points
    predict: Prediction | None = None  # asked after play (Things to try)

    def model(self) -> Model:
        return Model(self.mass, self.stiffness, self.damping, self.stiff_hz)

    def drive(self) -> Drive:
        return Drive(self.force, self.freq_hz)

    def step(self) -> float:
        """Δt (s)."""
        return period(self.model()) / self.per_period

    @property
    def schemes(self) -> tuple[Scheme, Scheme]:
        return (self.scheme_a, self.scheme_b)


def live(t: IntegrationTrial) -> LiveIntegration:
    """A run set up as the state says, at t = 0."""
    return LiveIntegration(t.model(), t.step(), t.schemes, t.alpha, t.drive(), t.x0)


def zeta(model: Model) -> float:
    """The first mass's damping ratio on its own spring, c/2√(km)."""
    return model.damping / (2 * math.sqrt(model.stiffness * model.mass))


def info(model: Model) -> str:
    f = model.frequencies_hz()
    return (
        "Modes: " + ", ".join(f"{number(v, 4)} Hz" for v in f) + f"; T₁ = {fmt(period(model), 's')}, ζ = "
        f"{number(zeta(model))}."
    )


def step_text(model: Model, h: float) -> str:
    f = model.frequencies_hz()
    return (
        f"Δt = {fmt(h, 's')}, {number(period(model) / h, 3)} steps a period: ωΔt = "
        + ", ".join(number(TWO_PI * v * h) for v in f)
        + (" (mode by mode)." if f.size > 1 else ".")
    )


# ------------------------------------------------------------------ the body and the trace


@dataclass(frozen=True)
class Body:
    name: str
    role: str
    x: np.ndarray | None  # the masses where the last step left them; None: blown up
    blew_at: float | None


@dataclass(frozen=True)
class BodyView:
    true: np.ndarray  # the true motion's masses now (the ghost)
    bodies: tuple[Body, Body]
    held: bool


def body_view(run: LiveIntegration) -> BodyView:
    true = run.true_state(run.t)[0, : run.model.n]
    bodies = tuple(Body(s.value, ROLES[i], run.run_x(i), run.blew_at[i]) for i, s in enumerate(run.schemes))
    return BodyView(true, bodies, run.held is not None)  # type: ignore[arg-type]  # two slots


@dataclass(frozen=True)
class Dots:
    name: str
    role: str
    t: np.ndarray
    y: np.ndarray
    blew_at: float | None


@dataclass(frozen=True)
class TimeView:
    t: np.ndarray  # the true motion
    x: np.ndarray
    dots: tuple[Dots, ...]
    edits: tuple[float, ...]
    span: tuple[float, float]  # the time shown
    y_range: tuple[float, float]


def _window(run: LiveIntegration) -> tuple[float, float]:
    width = WINDOW * period(run.model)
    return max(0.0, run.t - width), max(run.t, width)


def _since(buffer: SampleBuffer, lo: float) -> tuple[np.ndarray, np.ndarray]:
    """A record's samples from `lo` on."""
    t = buffer.t[: buffer.size]
    i0 = int(np.searchsorted(t, lo))
    return t[i0:], buffer.y[i0 : buffer.size]


def time_view(run: LiveIntegration) -> TimeView:
    """The last `WINDOW` periods: the true motion, each run's steps as dots (see the module)."""
    lo, hi = _window(run)
    t, y = _since(run.record, lo)
    dots = []
    for i, s in enumerate(run.schemes):
        st, sy = _since(run.steps[i], lo)
        dots.append(Dots(s.value, ROLES[i], st, sy[:, COL["x"]], run.blew_at[i]))
    swing = float(np.max(np.abs(y[:, 0]))) if t.size else 0.0
    swing = max(swing, abs(run.x0), abs(run.x), 1e-9)
    edits = tuple(e for e in run.edits if e >= lo)
    return TimeView(t, y[:, 0], tuple(dots), edits, (lo, hi), (-1.4 * swing, 1.4 * swing))


@dataclass(frozen=True)
class ErrorView:
    curves: tuple[Dots, ...]  # |error| at each step (m)
    span: tuple[float, float]


def error_view(run: LiveIntegration) -> ErrorView:
    lo, hi = _window(run)
    curves = []
    for i, s in enumerate(run.schemes):
        st, sy = _since(run.steps[i], lo)
        e = np.abs(sy[:, COL["error"]])
        keep = e > 0
        curves.append(Dots(s.value, ROLES[i], st[keep], e[keep], run.blew_at[i]))
    return ErrorView(tuple(curves), (lo, hi))


@dataclass(frozen=True)
class SchemeRow:
    name: str
    role: str
    text: str


def scheme_rows(run: LiveIntegration) -> tuple[SchemeRow, SchemeRow]:
    """Each scheme at this step, from its amplification matrix: what it does to the first mode, ρ at the others,
    whether it's stable mode by mode, and when it blew up."""
    f = run.model.frequencies_hz()
    z = zeta(run.model)
    rows = []
    for i, s in enumerate(run.schemes):
        first = spectral(s, TWO_PI * f[0] * run.h, z, run.alpha)
        unstable = [k for k, v in enumerate(f) if spectral(s, TWO_PI * v * run.h, z, run.alpha).radius > 1 + 1e-9]
        parts = [f"ρ = {number(first.radius, 5)}"]
        if math.isfinite(first.period_error):
            parts.append(f"period {_signed(first.period_error)}")
            added = first.damping - z
            parts.append(f"numerical damping {number(100 * added if abs(added) > 1e-9 else 0.0, 2)} %")
        else:
            parts.append("no longer swings")
        for k, v in enumerate(f[1:], start=2):
            parts.append(f"ρ = {number(spectral(s, TWO_PI * v * run.h, z, run.alpha).radius, 3)} at mode {k}")
        if unstable:
            which = " and ".join(f"mode {k + 1}" for k in unstable)
            parts.append(f"<b>unstable</b> at {which}")
        blew = run.blew_at[i]
        if blew is not None:
            parts.append(f"<b>blew up</b> at t = {fmt(blew, 's')}")
        rows.append(SchemeRow(s.value, ROLES[i], f"{s.value}: " + ", ".join(parts) + "."))
    return rows[0], rows[1]


def _signed(error: float) -> str:
    """A period error as the row gives it: round-off (the exact update's) is "exact"."""
    if abs(error) <= 1e-9:
        return "exact"
    word = "long" if error > 0 else "short"
    return f"{number(abs(100 * error), 2)} % {word}"


def limit_text(schemes: tuple[Scheme, ...]) -> str:
    """Each explicit scheme's limit (the implicit ones have none)."""
    parts = [
        f"{s.value} ωΔt ≤ {number(STABLE_LIMIT[s])}" for s in dict.fromkeys(schemes) if 0 < STABLE_LIMIT[s] < math.inf
    ]
    euler = [s.value for s in dict.fromkeys(schemes) if STABLE_LIMIT[s] == 0]
    text = "Stable while " + ", ".join(parts) + "." if parts else ""
    if euler:
        text += (" " if text else "") + f"{euler[0]} is unstable at every Δt."
    return text


# ------------------------------------------------------------------ the spectral plots, built by hand


@dataclass(frozen=True)
class Measured:
    radius: float  # ρ, a step
    period_error: float  # (T̄ − T_d)/T_d; NaN if it no longer swings
    damping: float  # ζ̄ of the motion it computed; NaN if it no longer swings


def measure(x: np.ndarray, omega_h: float, z: float = 0.0, blown: bool = False) -> Measured | None:
    """What a run did a step, from its first mass's steps since its last change (see the module): ωΔt and the
    damping ratio ζ are the oscillator's, for the period error against its damped period. None with too few steps."""
    x = np.asarray(x, dtype=float)
    if x.size >= MIN_STEPS:
        x = x[SKIP:]
    elif not (blown and x.size >= FEWEST):
        return None
    A = np.column_stack([x[1:-1], x[:-2]])
    if not np.isfinite(A).all() or np.linalg.matrix_rank(A) < 2:
        return None
    (p, q), *_ = np.linalg.lstsq(A, x[2:], rcond=None)
    lam = np.roots([1.0, -p, -q])
    radius = float(np.max(np.abs(lam)))
    if abs(lam[0].imag) < 1e-12:
        return Measured(radius, math.nan, math.nan)
    log = np.log(lam[0])
    theta = abs(float(log.imag))
    damped = omega_h * math.sqrt(max(1 - z * z, 1e-300))
    return Measured(radius, damped / theta - 1, float(-log.real / abs(log)))


def measurable(run: LiveIntegration) -> str:
    """Why the runs can't be measured now, or "" if they can (see the module)."""
    if run.model.n > 1:
        return "With the stiff mode, x₁ moves in two modes at once: the points need one mass."
    if run.drive.force:
        return "With the force on, the runs follow the force: the points need a free run."
    return ""


def key(model: Model, scheme: Scheme, alpha: float) -> Hashable:
    """What a point was measured on: it's plotted against Δt/T alone, so the model's ζ (and HHT-α's α) set it."""
    return (round(zeta(model), 9), alpha if scheme is Scheme.HHT else None)


@dataclass(frozen=True)
class Point:
    scheme: Scheme
    ratio: float  # Δt/T₁
    measured: Measured
    key: Hashable


class SpectralRecorder:
    """The points the reader's runs land on the spectral plots (see the module)."""

    def __init__(self) -> None:
        self.points: list[Point] = []
        self._landed: set[tuple[int, float]] = set()  # (slot, change) already measured

    def clear(self) -> None:
        self.points = []
        self._landed = set()

    def take(self, run: LiveIntegration) -> int:
        """Land a point for each run that has run long enough since its last change: how many landed."""
        if measurable(run):
            return 0
        landed = 0
        T = period(run.model)
        z = zeta(run.model)
        for i, s in enumerate(run.schemes):
            k = key(run.model, s, run.alpha)
            mark = (i, run.changed_at[i])
            if mark in self._landed:
                continue
            _, y = run.since_change(i)
            m = measure(y[:, COL["x"]], TWO_PI / T * run.h, z, run.blew_at[i] is not None)
            if m is None:
                continue
            self._landed.add(mark)
            ratio = run.h / T
            self.points = [p for p in self.points if not (p.scheme is s and p.key == k and _same(p.ratio, ratio))]
            self.points.append(Point(s, ratio, m, k))
            landed += 1
        return landed


def _same(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-6 * max(a, b)


@dataclass(frozen=True)
class Curve:
    name: str
    role: str
    x: np.ndarray  # Δt/T
    y: np.ndarray


@dataclass(frozen=True)
class Marks:
    name: str
    role: str
    x: np.ndarray
    y: np.ndarray
    faded: bool  # measured on an earlier model


@dataclass(frozen=True)
class SpectralView:
    title: str
    left: str
    units: str | None
    curves: tuple[Curve, ...]  # the theory's (empty until asked for)
    points: tuple[Marks, ...]
    steps: tuple[float, ...]  # this Δt/T, mode by mode
    y_range: tuple[float, float]
    unit_line: float | None  # ρ = 1
    note: str


def _value(m: Measured, tab: int) -> float:
    return (m.radius, 100 * m.period_error, 100 * m.damping)[tab]


def spectral_view(tab: int, run: LiveIntegration, recorder: SpectralRecorder, theory: bool) -> SpectralView:
    """One spectral tab: the points measured, faded if from an earlier model, the theory's curves for the two
    schemes at the model's damping if `theory`, and the step marked mode by mode."""
    z = zeta(run.model)
    roles: dict[Scheme, str] = {}
    for i, s in enumerate(run.schemes):
        roles.setdefault(s, ROLES[i])
    curves = []
    if theory:
        for s, role in roles.items():
            y = spectral_curves(s, TWO_PI * RATIOS, z, run.alpha)[tab]
            y = y if tab == TAB_RADIUS else 100 * y
            ok = np.isfinite(y)
            curves.append(Curve(s.value, role, RATIOS[ok], y[ok]))
    marks = []
    for s, role in roles.items():
        for faded in (True, False):
            k = key(run.model, s, run.alpha)
            mine = [p for p in recorder.points if p.scheme is s and (p.key != k) == faded]
            values = [(p.ratio, _value(p.measured, tab)) for p in mine]
            values = [v for v in values if math.isfinite(v[1])]
            if values:
                x, y = np.array(values).T
                marks.append(Marks(s.value, "grey" if faded else role, x, y, faded))
    f = run.model.frequencies_hz()
    title, left, units = (
        ("ρ, a step: past 1 it grows", "Spectral radius ρ", None),
        ("The period it computes, against the true one", "Period error", "%"),
        ("The damping it adds to an undamped swing", "Numerical damping ζ̄", "%"),
    )[tab]
    why = measurable(run)
    if why:
        note = why
    elif not recorder.points:
        note = "Drag Δt and let each run go a few steps: each lands a point here, measured from its steps."
    else:
        note = "Each point is measured from a run's own steps. " + limit_text(run.schemes)
    return SpectralView(
        title,
        left,
        units,
        tuple(curves),
        tuple(marks),
        tuple(float(v * run.h) for v in f),
        SPANS[tab],
        1.0 if tab == TAB_RADIUS else None,
        note,
    )
