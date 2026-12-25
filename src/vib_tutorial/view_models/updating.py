"""Model updating's view model (#478 Phase 5): its state, and what each panel shows, without Qt.

The page's state is an `UpdatingState` (its trials, `practice_state()` and `load_setup` all use one): the
structure (empty, the chain the page follows), the test (its source, the masses with a sensor), the model's errors
(a factor on each mass, spring and damper; a trial may give them as `changes` and scales, which `resolve` turns
into the factors), the test mode both chains are driven at, what an *Update* press fits (the kinds of parameter,
shapes and damping, the regularization λ), the run's speed and the tab. The page runs it live
(`live_updating.LiveUpdating`), the test measured by `measure` (a hammer test takes the page's worker), and each
panel has a function here:

- `info(live)`: what the test found, at how many sensors, and the drive.
- `chain_views(live, element)`: the structure and the model now, drawn to one scale, the drive on m1; the
  sensors on the structure.
- `free_body(live, element, scale)`: the forces on the model's picked mass now: its springs', its dampers' and, on
  m1, the drive's.
- `trace(live, element)`: the picked mass's displacement in the structure and in the model, the last `TRACE_S` s.
- `readout(live)`: the drive against each chain's response: the structure on its resonance, the model ahead or
  behind.
- `correlation_view(live)`: the MAC of each test shape with each model shape, the pairs, their frequency errors.
- `sensors_view(live)`: the test's auto-MAC and the COMAC at each sensor.
- `updating_view(live)`: each updated parameter's factor step by step, the residual, the singular values, and the
  frequencies' sensitivities to the parameters.

Working on it: Qt-free (the package's docstring); `tests/test_updating_view.py` checks the panels and the trials'
claims on the live run, `tests/test_readiness.py` that they're plain data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ..core.model import ChainSystem
from ..core.model_updating import (
    MIN_MAC,
    Errors,
    Kind,
    Residuals,
    Source,
    Test,
    frequency_sensitivity,
    measure,
    parameters,
)
from ..core.practice import Prediction
from .chain_state import ChainFields
from .free_body import ArrowScale, FreeBody, arrow
from .live_updating import Drive, LiveUpdating, Updating
from .modal_test import FORCE_FLOOR
from .plot import Curve
from .text import fixed, fmt
from .text import number as sig

TAB_CORRELATION, TAB_SENSORS, TAB_UPDATING, TAB_THEORY = range(4)
SOURCES = tuple(Source)
KINDS = (Kind.SPRING, Kind.MASS, Kind.DAMPER)
SPEEDS = (0.3, 1.0, 3.0, 10.0, 30.0)
TRACE_S = 20.0  # s of the run the trace shows
MODE_COLORS = 8  # the themes' mode colors
FORCE = 1.0  # N, the drive's amplitude
SEED = 1  # the test's first measurement: the one the notes quote
GOOD_F, FAIR_F = 0.01, 0.03  # a pair's frequency error: green within 1 %, amber 3 %
GOOD_MAC, FAIR_MAC = 0.98, 0.9
HEADERS = ("Test", "f test", "ζ test", "Model", "f model", "ζ model", "Δf", "MAC")
SHAPE_WEIGHT = 0.1  # a shape residual against a relative frequency one: the frequencies lead
IN_STEP = 10.0  # degrees: a model's lag this close to the structure's is in step
SAME_SIZE = 1.15  # an amplitude ratio within this (or its inverse): the same size
LOOK_ALIKE = 0.5  # an off-diagonal auto-MAC above this: two modes the sensors can't tell apart
TIE = 1e-12  # auto-MAC terms this close are a tie (round-off): the note names the first pair of them


@dataclass(frozen=True)
class UpdatingState(ChainFields):
    name: str
    note: str
    source: Source = Source.EXACT
    sensors: tuple[int, ...] = ()  # 0-based, −1 the last; (): every mass
    mass_factors: tuple[float, ...] = ()  # the model's over the structure's; (): all 1
    spring_factors: tuple[float, ...] = ()
    damper_factors: tuple[float, ...] = ()
    changes: tuple[tuple[str, int, float], ...] = ()  # a trial's: (m, k or c, element, factor), over the factors
    scale_springs: float = 1.0  # a trial's: every spring's factor times this
    scale_dampers: float = 1.0
    mode: int = 1  # the test mode both chains are driven at (1-based)
    kinds: tuple[Kind, ...] = (Kind.SPRING,)  # what an Update press fits
    shapes: bool = True  # the shapes at the sensors as well as the frequencies
    damping: bool = False  # the damping ratios too
    regularization: float = 0.0  # λ
    speed: float = 3.0
    tab: int = TAB_CORRELATION
    predict: Prediction | None = None  # asked once the reader has played (Things to try)

    def errors(self, n: int) -> Errors:
        """The model's errors on a chain of n: the factors, then the changes and the scales."""

        def factors(given: tuple[float, ...]) -> np.ndarray:
            a = np.ones(n)
            a[: min(n, len(given))] = given[:n]
            return a

        e = Errors(factors(self.mass_factors), factors(self.spring_factors), factors(self.damper_factors))
        for kind, i, f in self.changes:
            {"m": e.mass, "k": e.stiffness, "c": e.damping}[kind][min(i % n, n - 1)] = f
        e.stiffness[:] *= self.scale_springs
        e.damping[:] *= self.scale_dampers
        return e


def _factors(a: np.ndarray) -> tuple[float, ...]:
    return () if np.all(a == 1.0) else tuple(float(v) for v in a)


def resolve(s: UpdatingState, system: ChainSystem) -> UpdatingState:
    """The state with the chain and everything a trial left to it worked out: the errors as factors, the sensors
    0-based on this chain."""
    n = system.n
    e = s.errors(n)
    sensors = tuple(sorted({i % n for i in s.sensors})) if s.sensors else ()
    return replace(
        s.with_system(system),
        sensors=() if len(sensors) == n else sensors,
        mass_factors=_factors(e.mass),
        spring_factors=_factors(e.stiffness),
        damper_factors=_factors(e.damping),
        changes=(),
        scale_springs=1.0,
        scale_dampers=1.0,
        mode=max(1, s.mode),
        kinds=tuple(k for k in KINDS if k in s.kinds),
    )


def mask(s: UpdatingState, n: int) -> np.ndarray:
    """The masses with a sensor."""
    m = np.zeros(n, dtype=bool)
    m[list(s.sensors) if s.sensors else slice(None)] = True
    return m


def measured(s: UpdatingState, seed: int = SEED) -> Test:
    """The structure measured as the state says (a hammer test takes ~0.5 s: the page's worker runs it)."""
    system = s.system()
    return measure(system, s.source, mask(s, system.n), seed)


def updating(s: UpdatingState) -> Updating:
    return Updating(s.kinds, Residuals(s.shapes, s.damping, SHAPE_WEIGHT), s.regularization)


def drive(s: UpdatingState) -> Drive:
    return Drive(s.mode - 1, FORCE)


def live(s: UpdatingState, test: Test | None = None) -> LiveUpdating:
    """A run of a resolved state, from rest (`test`: one measured already, else measured here)."""
    system = s.system()
    return LiveUpdating(system, s.errors(system.n), test or measured(s), drive(s), updating(s))


def configure(run: LiveUpdating, s: UpdatingState) -> None:
    """The run changed to a resolved state as it runs (`LiveUpdating`'s rules): the test stays the page's."""
    run.set_errors(s.errors(run.n))
    run.set_drive(drive(s))
    run.set_updating(updating(s))


def errors_fields(e: Errors) -> dict[str, tuple[float, ...]]:
    """The model's errors as a state's factors."""
    return dict(mass_factors=_factors(e.mass), spring_factors=_factors(e.stiffness), damper_factors=_factors(e.damping))


# ------------------------------------------------------------- the center
def info(live: LiveUpdating) -> str:
    t = live.test
    found, n = len(t.modes), live.n
    sensors = int(t.sensors.sum())
    what = "the virtual modal test (a hammer on m1)" if t.source is Source.HAMMER else "the exact modes with noise"
    drive = (
        f" Both chains driven on m1 at test mode {live.drive.mode + 1}'s {fmt(live.freq, 'Hz')}."
        if t.modes
        else " The test found no mode: driven at the structure's lowest."
    )
    return f"Measured by {what}: {found} of {n} modes, at {sensors} sensor{'s' if sensors != 1 else ''}.{drive}"


@dataclass(frozen=True)
class ChainPicture:
    """A chain drawn now: each mass's displacement (m), the drive on m1 (N) and its scale."""

    x: np.ndarray
    force: float
    force_scale: float


@dataclass(frozen=True)
class ChainViews:
    structure: ChainPicture
    model: ChainPicture
    peak: float  # m: the largest recent displacement in either: both drawn to one scale
    sensors: tuple[int, ...]  # 0-based, on the structure


def chain_views(live: LiveUpdating, at: float | None = None) -> ChainViews:
    """The two chains now (or as the record has them at `at`, scrubbed back), to one scale."""
    n = live.n
    _, recent = live.record.window(2.0)
    peak = float(np.max(np.abs(recent[:, : 2 * n]))) if recent.size else 0.0
    scale = 1.2 * live.drive.force
    sensors = tuple(int(i) for i in np.flatnonzero(live.test.sensors))
    if at is not None and live.record.size:
        times = live.record.t[: live.record.size]
        row = live.record.y[min(int(np.searchsorted(times, at)), live.record.size - 1)]
        f = float(row[2 * n])
        return ChainViews(
            ChainPicture(row[:n].copy(), f, scale), ChainPicture(row[n : 2 * n].copy(), f, scale), peak, sensors
        )
    f = live.force
    return ChainViews(
        ChainPicture(live.x_structure.copy(), f, scale), ChainPicture(live.x_model.copy(), f, scale), peak, sensors
    )


def _arrow(name: str, symbol: str, value: float, role: str, short: str | None = None):
    return arrow(name, symbol, 0.0 if abs(value) < FORCE_FLOOR else float(value), role, short)


def free_body(live: LiveUpdating, element: int, scale: ArrowScale | None = None) -> FreeBody:
    """The forces on the model's picked mass now: the spring and damper on each side and, on m1, the drive; their
    net is m a."""
    s, n = live.model, live.n
    i = min(max(element, 0), n - 1)
    z = live.z[2 * n :]
    x, v = z[:n], z[n:]
    below_x = x[i - 1] if i > 0 else 0.0
    below_v = v[i - 1] if i > 0 else 0.0
    arrows = [
        _arrow("spring", "k(x − x₋)", -s.stiffness[i] * (x[i] - below_x), "energy.potential", "k"),
        _arrow("damper", "c(ẋ − ẋ₋)", -s.damping[i] * (v[i] - below_v), "energy.dissipated", "c"),
    ]
    if i + 1 < n:
        arrows += [
            _arrow("spring above", "k(x₊ − x)", s.stiffness[i + 1] * (x[i + 1] - x[i]), "energy.potential", "k₊"),
            _arrow("damper above", "c(ẋ₊ − ẋ)", s.damping[i + 1] * (v[i + 1] - v[i]), "energy.dissipated", "c₊"),
        ]
    if i == 0:
        arrows.append(_arrow("drive", "F sin Ωt", live.force, "force", "F"))
    net = _arrow("net", "mẍ", math.fsum(a.value for a in arrows), "strong")
    largest = max(abs(a.value) for a in (*arrows, net))
    k = scale.update(live.t, largest) if scale is not None else (1.0 / largest if largest > 0 else 0.0)
    return FreeBody(tuple(arrows), net, k)


@dataclass(frozen=True)
class TraceView:
    structure: Curve  # the picked mass's displacement in the structure (m)
    model: Curve  # and in the model
    span: tuple[float, float]
    marks: tuple[float, ...]
    top: float  # m: the largest shown


def trace(live: LiveUpdating, element: int) -> TraceView:
    n = live.n
    i = min(max(element, 0), n - 1)
    t, y = live.record.window(TRACE_S)
    end = max(live.t, TRACE_S)
    if not t.size:
        return TraceView(Curve.empty(), Curve.empty(), (end - TRACE_S, end), (), 0.0)
    return TraceView(
        Curve(t, y[:, i]),
        Curve(t, y[:, n + i]),
        (end - TRACE_S, end),
        tuple(e for e in live.edits if e >= end - TRACE_S),
        float(np.max(np.abs(y[:, [i, n + i]]))),
    )


def _behind(X: complex) -> float:
    """How far a response lags the force F sin Ωt (degrees, 0 … 360): its phasor is −iF."""
    return float(-np.degrees(np.angle(X / -1j))) % 360.0


def readout(live: LiveUpdating) -> str:
    """The drive against each chain's response, at the mass the test mode moves most."""
    p = live.phasors()
    if p is None:
        return "Waiting for a whole period of the drive since the last change."
    top = int(np.argmax(np.abs(p.structure)))
    s, m = p.structure[top], p.model[top]
    lag_s, lag_m = _behind(s), _behind(m)
    ratio = abs(m) / abs(s) if abs(s) > 0 else math.nan
    if abs(lag_m - lag_s) < IN_STEP:
        if ratio < 1 / SAME_SIZE:
            verdict = "in step with the structure but smaller: the model's mode is on the frequency, more damped"
        elif ratio > SAME_SIZE:
            verdict = "in step with the structure but larger: the model's mode is on the frequency, less damped"
        else:
            verdict = "in step with the structure: the model's mode is on the test's frequency"
    elif lag_m < lag_s:
        verdict = "less behind than the structure: its mode is above the drive, the model too stiff or too light there"
    else:
        verdict = "further behind than the structure: its mode is below the drive, too soft or too heavy there"
    settling = " (still settling)" if p.periods < 4 or live.t - live.changed_at < 30.0 else ""
    return (
        f"At m{top + 1}: the structure swings {fmt(abs(s), 'm')}, {sig(lag_s, 3)}° behind the force; the model "
        f"{fmt(abs(m), 'm')} ({fixed(ratio, 2)} of it), {sig(lag_m, 3)}° behind, {verdict}{settling}."
    )


# ------------------------------------------------------------- the tabs
Cell = tuple[str, str | None, str]  # text, color role (None: plain), tooltip


def _graded(value: float, good: float, fair: float) -> str:
    v = abs(value)
    return "good" if v <= good else "fair" if v <= fair else "poor"


@dataclass(frozen=True)
class MacMatrix:
    values: np.ndarray  # (rows, columns), 0 … 1
    rows: tuple[str, ...]
    columns: tuple[str, ...]
    boxes: tuple[tuple[int, int], ...] = ()  # (row, column) outlined: the pairs


@dataclass(frozen=True)
class CorrelationView:
    mac: MacMatrix
    rows: tuple[tuple[Cell, ...], ...]  # the table: a test mode a row
    errors: Curve  # each pair's frequency error (%), at its test mode's number
    roles: tuple[str, ...]  # each error bar's color: its model mode's
    note: str


def correlation_view(live: LiveUpdating) -> CorrelationView:
    c = live.correlation()
    test = c.test
    found, modes = len(test.modes), len(c.result.modes)
    boxes = tuple((p.test, p.model) for p in c.pairs)
    mac = MacMatrix(c.macs, tuple(f"T{i + 1}" for i in range(found)), tuple(f"M{j + 1}" for j in range(modes)), boxes)
    by_test = {p.test: p for p in c.pairs}
    rows = []
    for i, m in enumerate(test.modes):
        cells: list[Cell] = [
            (f"T{i + 1}", None, ""),
            (sig(m.fn_hz, 4), None, "Hz"),
            (fixed(100 * m.zeta, 2) + " %", None, ""),
        ]
        p = by_test.get(i)
        if p is None:
            cells += [("unpaired", "poor", f"MAC under {sig(MIN_MAC)} with every model mode")] + [("", None, "")] * 4
        else:
            mode = c.result.modes[p.model]
            zeta = mode.damped.zeta if mode.damped is not None else math.nan
            cells += [
                (f"M{p.model + 1}", f"mode.{p.model % MODE_COLORS}", ""),
                (sig(p.f_model, 4), None, "Hz"),
                (fixed(100 * zeta, 2) + " %", None, ""),
                (
                    f"{sig(100 * p.error, 3, plus=True)} %",
                    _graded(p.error, GOOD_F, FAIR_F),
                    "(f model − f test)/f test",
                ),
                (fixed(p.mac, 3), _graded(1 - p.mac, 1 - GOOD_MAC, 1 - FAIR_MAC), ""),
            ]
        rows.append(tuple(cells))
    x = np.array([p.test + 1 for p in c.pairs], dtype=float)
    y = np.array([100 * p.error for p in c.pairs])
    roles = tuple(f"mode.{p.model % MODE_COLORS}" for p in c.pairs)
    if c.pairs:
        worst = max(c.pairs, key=lambda p: abs(p.error))
        low = min(c.pairs, key=lambda p: p.mac)
        unpaired = found - len(c.pairs)
        note = (
            f"{len(c.pairs)} pairs. Largest frequency error {sig(100 * worst.error, 3, plus=True)} % (test mode "
            f"{worst.test + 1}); lowest MAC {fixed(low.mac, 3)} (test mode {low.test + 1})."
            + (f" {unpaired} test mode{'s' if unpaired > 1 else ''} unpaired." if unpaired else "")
        )
    else:
        note = f"No pairs: no test shape matches a model shape with a MAC of {sig(MIN_MAC)} or more."
    return CorrelationView(mac, tuple(rows), Curve(x, y), roles, note)


@dataclass(frozen=True)
class SensorsView:
    auto: MacMatrix  # the test's shapes against each other
    comac: Curve  # at each sensor's mass (1-based)
    roles: tuple[str, ...]  # each bar's color: its mass's
    auto_note: str
    comac_note: str


def sensors_view(live: LiveUpdating) -> SensorsView:
    c = live.correlation()
    k = len(c.test.modes)
    names = tuple(f"T{i + 1}" for i in range(k))
    auto = MacMatrix(c.auto_mac, names, names)
    sensors = np.flatnonzero(c.test.sensors)
    values = np.nan_to_num(c.comac, nan=0.0)
    auto_note = ""
    if k >= 2:
        # The upper triangle (the matrix is symmetric), the first pair of a tie: which of a few zeros is largest is
        # each machine's round-off.
        pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
        best = max(float(c.auto_mac[p]) for p in pairs)
        i, j = next(p for p in pairs if c.auto_mac[p] >= best - TIE)
        auto_note = f"Largest off-diagonal term {fixed(best, 2)}, test modes {i + 1} and {j + 1}."
        if best > LOOK_ALIKE:
            auto_note += f" At {sensors.size} sensors these two look alike: add a sensor or move one."
    comac_note = ""
    if c.pairs and sensors.size:
        low = int(np.argmin(values))
        comac_note = (
            f"Lowest at m{sensors[low] + 1}: {fixed(float(values[low]), 3)}, over {len(c.pairs)} pairs. A weak locator: "
            "a stiffness error changes every shape a little."
        )
    return SensorsView(
        auto,
        Curve(sensors + 1.0, values),
        tuple(f"mass.{i % MODE_COLORS}" for i in sensors),
        auto_note,
        comac_note,
    )


@dataclass(frozen=True)
class FactorLine:
    name: str  # "k3"
    curve: Curve  # its factor (model over structure) at each step
    role: str  # its mass's color
    kind: str  # "k", "m" or "c": drawn solid, dashed, dotted


@dataclass(frozen=True)
class UpdatingView:
    factors: tuple[FactorLine, ...]
    cost: Curve  # ‖residual‖ at each step
    singular: Curve  # the last step's Jacobian's singular values, largest first
    sensitivity: MacMatrix  # |∂ln f/∂ln p| scaled to the largest, modes by parameters
    sensitivity_text: np.ndarray  # the signed values
    note: str


def updating_view(live: LiveUpdating) -> UpdatingView:
    u = live.updating
    c = live.correlation()
    params = live.params or parameters(live.n, list(u.kinds))
    sens = frequency_sensitivity(c.model, c.result, params) if params else np.zeros((len(c.result.modes), 0))
    top = float(np.max(np.abs(sens))) if sens.size else 1.0
    sensitivity = MacMatrix(
        np.abs(sens) / (top or 1.0), tuple(f"M{r + 1}" for r in range(sens.shape[0])), tuple(p.name for p in params)
    )
    history = live.history
    steps = np.arange(len(history), dtype=float)
    arrays = {Kind.MASS: "mass", Kind.SPRING: "stiffness", Kind.DAMPER: "damping"}
    lines = tuple(
        FactorLine(
            p.name,
            Curve(steps, np.array([getattr(it.errors, arrays[p.kind])[p.element] for it in history])),
            f"mass.{p.element % MODE_COLORS}",
            p.kind.value,
        )
        for p in (live.params if history else ())
    )
    cost = Curve(steps, np.array([it.cost for it in history]))
    last = history[-1].singular if len(history) > 1 else np.zeros(0)
    singular = Curve(np.arange(1.0, last.size + 1), last)
    if not params:
        note = "Nothing to update: tick a kind of parameter."
    elif not c.pairs:
        note = "Nothing to fit: no test mode pairs with a model mode."
    elif not history:
        note = (
            f"Press <i>Update</i> for a Gauss–Newton step on {len(params)} parameters, against {len(c.pairs)} pairs' "
            "frequencies"
            + (", shapes" if u.residuals.shapes else "")
            + (" and damping" if u.residuals.damping else "")
            + "."
        )
    else:
        first, now = history[0], history[-1]
        f0 = np.array([line.curve.y[0] for line in lines])
        f1 = np.array([line.curve.y[-1] for line in lines])
        moved = int(np.argmax(np.abs(np.log(f1 / f0))))
        worst = int(np.argmax(np.abs(np.log(f1))))
        note = (
            f"{len(history) - 1} step{'s' if len(history) > 2 else ''}: ‖residual‖ {sig(first.cost, 3)} → "
            f"{sig(now.cost, 3)}. Moved most: {lines[moved].name}, {fixed(f0[moved], 3)} → {fixed(f1[moved], 3)} of the "
            f"structure's. Furthest from the truth now: {lines[worst].name} at {fixed(f1[worst], 3)}."
        )
        unseen = int(np.sum(last < 1e-3 * last[0])) if last.size else 0
        if unseen:
            note += (
                f" {unseen} direction{'s' if unseen > 1 else ''} in the parameters change{'s' if unseen == 1 else ''} "
                "nothing the test measures (a singular value of 0): the data can't settle "
                f"{'it' if unseen == 1 else 'them'}."
            )
    return UpdatingView(lines, cost, singular, sensitivity, sens, note)
