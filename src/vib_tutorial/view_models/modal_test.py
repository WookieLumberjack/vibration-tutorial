"""The Virtual modal test's view model (#478 Phase 5): its state, and what each panel shows, without Qt.

The page's state is a `ModalTestState` (its trials, `practice_state()` and `load_setup` all use one): the chain (its
masses, springs and dampers, and friction on every mass; empty, the one the page follows), the test (the exciter,
the mass it acts on, the accelerometers, the hammer's tip and blow), the analyzer (the block, the averages, the
window, the estimator, the noise on each channel), the extraction (its method, LSCF's order, whether the
exponential window's damping is taken off, complex or real modes, the mode whose shape is drawn), the response shown, the run's speed and the tab. A trial leaves to the
chain what it doesn't set (`at` and `shown` count from the end when negative; `window` None is the exciter's usual
one); `resolve` works them out. The page runs it live (`live_modal_test.LiveModalTest`), and each panel has a
function here:

- `info(live)`: the modes, the sample rate and the lines across each mode's half-power width (C-15: four or more).
- `chain_view(live)`: the drawn chain now: each mass's place, the force on the struck mass, the sensors.
- `free_body(live, scale)`: the forces on the struck mass now: its springs', its dampers', the hammer's or the
  shaker's, and friction's.
- `strip(live, s)`: the force and the response shown over the last `STRIP_S` s, the changes marked.
- `block_view(live, s)`: the block being filled (or the last one, once done), force and response, and the window.
- `frf_view(live, s)`: the estimated FRF of the response shown against the exact one, its phase, and the coherence.
- `modes_view(live, s)`: the modes extracted from the estimate once the averages are in, against the exact ones
  (each one's MPC), how far the fit misses, and LSCF's stabilization diagram. With `real`, each mode's constants
  are fitted real (`identification.real_mode_lsfd`) on the same poles: proportional damping's model.
- `shape_view(view, index)`: an identified mode's shape in the complex plane over the exact one's, its best-fit
  line, MPC and MPD.
- `readout(live)`: what the test is doing: the blocks in, the one filling, a rejected blow.

Working on it: Qt-free (the package's docstring); `tests/test_modal_test_view.py` checks the panels on the live run,
`tests/test_readiness.py` that they're plain data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from ..core.identification import (
    Identification,
    Method,
    ModeMatch,
    Stability,
    Stabilization,
    auto_select,
    band_mask,
    circle_fit,
    complexity,
    lscf,
    lsfd,
    mac_matrix,
    match_modes,
    mode_indicator,
    peak_picking,
    real_mode_lsfd,
)
from ..core.measurement import Estimator, Processing, Response, Window, to_receptance
from ..core.model import ChainSystem
from ..core.practice import Prediction
from ..core.signals import FILTER_RATIO
from .chain_state import ChainFields
from .free_body import ArrowScale, FreeBody, arrow
from .live_modal_test import BLOCKS, Exciter, LiveModalTest, Measurement
from .plot import Curve
from .text import fixed, fmt
from .text import number as sig

TAB_MEASUREMENT, TAB_MODES, TAB_STABILIZATION, TAB_THEORY = range(4)
EXCITERS = tuple(Exciter)
WINDOWS = (Window.RECTANGULAR, Window.HANN, Window.FORCE_EXPONENTIAL)
ESTIMATORS = tuple(Estimator)
METHODS = tuple(Method)
SPEEDS = (1.0, 3.0, 10.0, 30.0, 100.0)
USUAL_WINDOW = {
    Exciter.HAMMER: Window.FORCE_EXPONENTIAL,
    Exciter.RANDOM: Window.HANN,
    Exciter.BURST: Window.RECTANGULAR,
}
LINES = 4  # C-15: lines across a mode's half-power width, at least
STRIP_S = 10.0  # s of the run the strip shows
TOP_S = 600.0  # s: the strip's scale fits the largest value over this long since the last change
TRUTH_POINTS = 1200  # the exact FRF's points across the band
ORDER = 30  # LSCF's highest order, by default
MODE_COLORS = 8  # the themes' mode colors


@dataclass(frozen=True)
class ModalTestState(ChainFields):
    name: str
    note: str
    exciter: Exciter = Exciter.HAMMER
    at: int = -1  # the mass struck or shaken (from the end when negative)
    sensors: tuple[int, ...] = ()  # the masses with an accelerometer; (): every mass
    tip: float = 50.0  # ms: the hammer's blow
    blow: float = 100.0  # N: its peak
    block: int = 4096
    averages: int = 5
    window: Window | None = None  # None: the exciter's usual one
    exp_end: float = 100.0  # %: the exponential window's value at the block's end (100: the force window alone)
    estimator: Estimator = Estimator.H1
    force_noise: float = 0.0  # % of the channel's peak
    response_noise: float = 0.0
    shown: int = -1  # the response shown (a sensor's mass; from the end when negative)
    method: Method = Method.LSCF
    order: int = ORDER
    correct: bool = True  # the exponential window's damping taken off the poles
    real: bool = False  # the modes fitted as real ones (each mode's constants real), not complex
    shape: int = 1  # the identified mode whose shape is drawn, counted up from the lowest
    friction: float = 0.0  # N on every mass
    speed: float = 30.0
    tab: int = TAB_MEASUREMENT
    predict: Prediction | None = None  # asked once the reader has played (Things to try)

    def chain(self) -> ChainSystem | None:
        system = super().chain()
        if system is None:
            return None
        return ChainSystem(system.masses, system.stiffness, system.damping, np.full(system.n, self.friction))


def resolve(s: ModalTestState, system: ChainSystem) -> ModalTestState:
    """The state with the chain and everything a trial left to it worked out (see the module)."""
    n = system.n
    if s.friction > 0 and not np.any(system.friction > 0):
        system = ChainSystem(system.masses, system.stiffness, system.damping, np.full(n, s.friction))
    sensors = tuple(sorted({i % n for i in s.sensors})) if s.sensors else ()
    every = sensors or tuple(range(n))
    shown = s.shown % n
    if shown not in every:
        shown = every[-1]
    return replace(
        s.with_system(system),
        friction=float(system.friction.max()) if n else 0.0,
        at=s.at % n,
        sensors=sensors,
        shown=shown,
        window=USUAL_WINDOW[s.exciter] if s.window is None else s.window,
        block=min(BLOCKS, key=lambda b: abs(b - s.block)),
    )


def measurement(s: ModalTestState) -> Measurement:
    return Measurement(
        exciter=s.exciter,
        at=max(s.at, 0),
        sensors=s.sensors,
        tip=s.tip / 1000.0,
        blow=s.blow,
        block=s.block,
        averages=s.averages,
    )


def processing(s: ModalTestState) -> Processing:
    assert s.window is not None, "a resolved state"
    return Processing(
        window=s.window,
        exp_end=s.exp_end / 100.0,
        estimator=s.estimator,
        force_noise=s.force_noise / 100.0,
        response_noise=s.response_noise / 100.0,
    )


def live(s: ModalTestState, seed: int = 1) -> LiveModalTest:
    """A run of a resolved state, from rest."""
    return LiveModalTest(s.system(), measurement(s), processing(s), seed)


def configure(run: LiveModalTest, s: ModalTestState) -> None:
    """The run changed to a resolved state as it runs (`LiveModalTest`'s rules)."""
    run.set_system(s.system())
    run.set_measurement(measurement(s))
    run.set_processing(processing(s))


# ------------------------------------------------------------- the panels
def lines_text(live: LiveModalTest) -> str:
    """The lines across each mode's half-power width, the ones under `LINES` marked."""
    parts = []
    for k in live.lines_across():
        text = f"{sig(k, 2)}"
        parts.append(f"<b>{text}</b>" if k < LINES else text)
    return ", ".join(parts)


def info(live: LiveModalTest) -> str:
    modes = ", ".join(sig(m.fn_hz, 3) for m in live.result.modes) + " Hz"
    fs, block = live.fs, live.test.block
    short = [i + 1 for i, k in enumerate(live.lines_across()) if k < LINES]
    warn = (
        f" Under {LINES} on mode{'s' if len(short) > 1 else ''} {', '.join(map(str, short))}: its peak reads low "
        "and wide (a longer block, or a lighter-damped peak needs more)."
        if short
        else ""
    )
    return (
        f"Modes at {modes}. Sampled at f<sub>s</sub> = {fmt(fs, 'Hz')} (the filters' band {fmt(fs / FILTER_RATIO, 'Hz')}), "
        f"lines Δf = {fmt(fs / block, 'Hz')} apart, a block {fmt(block / fs, 's')}: {lines_text(live)} lines "
        f"across each mode's half-power width.{warn}"
    )


@dataclass(frozen=True)
class ChainDrawing:
    """The drawn chain now: each mass's displacement (m), the largest recent one (for the scale), the force (N) on
    the mass it acts on and the scale it's drawn to, and the masses with an accelerometer."""

    x: np.ndarray
    peak: float
    force: float
    target: int
    force_scale: float
    sensors: tuple[int, ...]


def chain_view(live: LiveModalTest, at: float | None = None, hold: float = 0.0) -> ChainDrawing:
    """The chain now, or as the record has it at time `at` (scrubbed back). `hold` (s): the force drawn is the
    largest of the last `hold` s, so a blow shorter than a frame still shows."""
    n = live.n
    _, recent = live.record.window(2.0)
    peak = float(np.max(np.abs(recent[:, 2 : 2 + n]))) if recent.size else 0.0
    t = live.test
    scale = t.blow if t.exciter is Exciter.HAMMER else 3.0 * t.shaker
    if at is not None and live.record.size:
        times = live.record.t[: live.record.size]
        row = live.record.y[min(int(np.searchsorted(times, at)), live.record.size - 1)]
        return ChainDrawing(row[2 : 2 + n].copy(), peak, float(row[0]), t.at, scale, live.sensors)
    force = live.force
    if hold > 0 and live.record.size:
        _, held = live.record.window(hold)
        k = int(np.argmax(np.abs(held[:, 0])))
        if abs(held[k, 0]) > abs(force):
            force = float(held[k, 0])
    return ChainDrawing(live.z[:n].copy(), peak, force, t.at, scale, live.sensors)


FORCE_FLOOR = 1e-9  # N: a force under this, a ring long died away, reads 0 (not 7×10⁻⁴⁴ nN)


def _arrow(name: str, symbol: str, value: float, role: str, short: str | None = None):
    return arrow(name, symbol, 0.0 if abs(value) < FORCE_FLOOR else float(value), role, short)


def free_body(live: LiveModalTest, scale: ArrowScale | None = None) -> FreeBody:
    """The forces on the struck mass now: the spring and damper on each side, the hammer's or shaker's force and
    friction's (what's left of m a); their net is m a."""
    s, i, n = live.system, live.test.at, live.n
    x, v = live.z[:n], live.z[n:]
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
    drive = "hammer" if live.test.exciter is Exciter.HAMMER else "shaker"
    arrows.append(_arrow(drive, "f", live.force, "force"))
    ma = float(s.masses[i] * live.accel[i])
    if live.nonlinear:
        arrows.append(_arrow("friction", "friction", ma - math.fsum(a.value for a in arrows), "energy.friction"))
    net = _arrow("net", "mẍ", ma if live.nonlinear else math.fsum(a.value for a in arrows), "strong")
    largest = max(abs(a.value) for a in (*arrows, net))
    k = scale.update(live.t, largest) if scale is not None else (1.0 / largest if largest > 0 else 0.0)
    return FreeBody(tuple(arrows), net, k)


@dataclass(frozen=True)
class StripView:
    force: Curve
    response: Curve  # the response shown, m/s²
    span: tuple[float, float]
    marks: tuple[float, ...]
    label: str
    force_top: float  # N: the largest force since the last change (the blow, at least)
    response_top: float  # m/s²: the largest response since the last change, over the last `TOP_S` s


def _column(live: LiveModalTest, shown: int) -> int:
    """The response shown's column among the sensors."""
    sensors = live.sensors
    return sensors.index(shown) if shown in sensors else len(sensors) - 1


def strip(live: LiveModalTest, s: ModalTestState) -> StripView:
    n = live.n
    t, y = live.record.window(STRIP_S)
    end = max(live.t, STRIP_S)
    shown = live.sensors[_column(live, s.shown)]
    since = max(live.edits[-1] if live.edits else 0.0, live.t - TOP_S)
    tl, yl = live.record.window(live.t - since)
    test = live.test
    floor = test.blow if test.exciter is Exciter.HAMMER else 3.0 * test.shaker
    return StripView(
        Curve(t, y[:, 0]) if t.size else Curve.empty(),
        Curve(t, y[:, 2 + n + shown]) if t.size else Curve.empty(),
        (end - STRIP_S, end),
        tuple(e for e in live.edits if e >= end - STRIP_S),
        f"m{shown + 1}'s acceleration",
        max(floor, float(np.max(np.abs(yl[:, 0]))) if tl.size else 0.0),
        float(np.max(np.abs(yl[:, 2 + n + shown]))) if tl.size else 0.0,
    )


@dataclass(frozen=True)
class BlockView:
    force: Curve
    response: Curve
    window: Curve  # the response's window, scaled to the response's peak
    span: tuple[float, float]  # the block's length (s)
    filled: float  # 0 … 1
    note: str


def block_view(live: LiveModalTest, s: ModalTestState) -> BlockView:
    """The block being filled; once the averages are in, the last one, as analyzed (its noise and window)."""
    j = _column(live, s.shown)
    T = live.test.block / live.fs
    t_all = np.arange(live.test.block) / live.fs
    e = live.estimate() if live.done else None
    if e is not None:
        f, x = e.f, e.x[:, j]
        note = f"The last of the {e.count} blocks, as analyzed: noise added, the window drawn dashed."
        w = e.response_window if e.response_window is not None else np.ones_like(t_all)
    else:
        rows = live.filling()
        f, x = rows[:, 0], rows[:, 1 + j]
        w = np.ones_like(t_all)
        if live.test.exciter is Exciter.HAMMER and not rows.size:
            note = "Waiting for a blow: a block starts just before it." if not live.test.auto else "The next blow…"
        elif live.test.exciter is Exciter.RANDOM and not rows.size:
            note = "Waiting for the chain to settle before the first block."
        else:
            note = f"Block {len(live.blocks) + 1} of {live.test.averages}, {round(100 * live.filled())} % filled."
    t = t_all[: f.size]
    top = float(np.max(np.abs(x))) if x.size else 0.0
    return BlockView(
        Curve(t, f) if t.size else Curve.empty(),
        Curve(t, x) if t.size else Curve.empty(),
        Curve(t_all, top * w) if top > 0 and e is not None else Curve.empty(),
        (0.0, T),
        live.filled(),
        note,
    )


@dataclass(frozen=True)
class FrfView:
    estimate: Curve  # |H|, m/s² per N
    exact: Curve
    phase: Curve  # degrees
    exact_phase: Curve
    coherence: Curve
    fit: Curve  # the extracted modes' FRF, |H|
    band: tuple[float, float]  # Hz
    modes: tuple[float, ...]  # the exact natural frequencies (Hz)
    label: str
    note: str


def _band(live: LiveModalTest) -> tuple[float, float]:
    return (0.0, live.fs / FILTER_RATIO)


def frf_view(live: LiveModalTest, s: ModalTestState, modes: ModesView | None = None) -> FrfView:
    j = _column(live, s.shown)
    lo, hi = _band(live)
    f = np.linspace(hi / TRUTH_POINTS, hi, TRUTH_POINTS)
    truth = live.truth(f)[:, j]
    shown = live.sensors[j]
    label = f"A{shown + 1},{live.test.at + 1}: m{shown + 1}'s acceleration per newton at m{live.test.at + 1}"
    natural = tuple(m.fn_hz for m in live.result.modes)
    exact = Curve(f, np.abs(truth))
    exact_phase = Curve(f, np.degrees(np.angle(truth)))
    e = live.estimate()
    if e is None:
        return FrfView(
            Curve.empty(),
            exact,
            Curve.empty(),
            exact_phase,
            Curve.empty(),
            Curve.empty(),
            (lo, hi),
            natural,
            label,
            "The estimate shows once the first block is in; the exact FRF is drawn dashed.",
        )
    keep = (e.freqs > 0) & (e.freqs <= hi)
    h = e.H[keep, j]
    coherence = e.coherence[keep, j] if e.coherence is not None else np.ones(h.size)
    fitted = Curve.empty()
    if modes is not None and modes.fit_freqs.size:
        fitted = Curve(modes.fit_freqs, modes.fit[:, j])
    estimator = "H1" if s.estimator is Estimator.H1 else "H2"
    note = (
        f"{estimator} from {e.count} block{'s' if e.count != 1 else ''}"
        + (f" of {live.test.averages}" if not live.done else "")
        + f"; lines {fmt(live.fs / live.test.block, 'Hz')} apart."
    )
    return FrfView(
        Curve(e.freqs[keep], np.abs(h)),
        exact,
        Curve(e.freqs[keep], np.degrees(np.angle(h))),
        exact_phase,
        Curve(e.freqs[keep], np.nan_to_num(coherence)),
        fitted,
        (lo, hi),
        natural,
        label,
        note,
    )


HEADERS = ("Mode", "fₙ exact", "fₙ found", "error", "ζ exact", "ζ found", "error", "MAC", "MPC")


def _graded(value: float, good: float, fair: float, text: str) -> tuple[str, str]:
    """(text, role) by |value| against two thresholds."""
    v = abs(value)
    return text, "good" if v <= good else "fair" if v <= fair else "poor"


def _percent(value: float, decimals: int) -> str:
    """A signed error in percent: "+0.12 %", "−3.4 %"."""
    text = fixed(abs(value), decimals)
    return f"{'' if text == '0' else '+' if value > 0 else '−'}{text} %"


def _cells(m: ModeMatch) -> tuple[tuple[str, str | None], ...]:
    """A table row: each cell's text and its color's role (None: the text's own)."""
    cells: list[tuple[str, str | None]] = [
        (str(m.mode) if m.mode else "extra", f"mode.{(m.mode - 1) % MODE_COLORS}" if m.mode else "muted")
    ]
    fe = ze = None
    if m.exact is not None:
        fe, ze = abs(m.exact) / (2 * math.pi), -m.exact.real / abs(m.exact)
        cells.append((sig(fe, 4), None))
    else:
        cells.append(("—", None))
    found = m.identified
    if found is None:
        return (
            *cells,
            ("missed", "poor"),
            ("", None),
            (fixed(ze, 4) if ze is not None else "—", None),
            ("", None),
            ("", None),
            ("", None),
        )
    cells.append((sig(found.fn_hz, 4), None))
    df = 100 * (found.fn_hz / fe - 1) if fe else None
    cells.append(_graded(df, 0.5, 2.0, _percent(df, 2)) if df is not None else ("", None))
    cells.append((fixed(ze, 4) if ze is not None else "—", None))
    cells.append((fixed(found.zeta, 4), None))
    dz = 100 * (found.zeta / ze - 1) if ze else None
    cells.append(_graded(dz, 5.0, 20.0, _percent(dz, 1)) if dz is not None else ("", None))
    cells.append(_graded(1 - m.mac, 0.01, 0.1, fixed(m.mac, 3)) if m.mode else ("", None))
    return tuple(cells)


def _row(m: ModeMatch) -> tuple[tuple[str, str | None], ...]:
    """A table row: `_cells` and the identified shape's MPC (1: a real mode)."""
    mpc = fixed(complexity(m.identified.shape).mpc, 2) if m.identified is not None else ""
    return (*_cells(m), (mpc, None))


@dataclass(frozen=True)
class StabilizationView:
    """LSCF's poles at every order: (frequency, order) points by their stability, each point's (order, index),
    the ones used, the mode indicator scaled to the orders, the band and the top order."""

    points: tuple[tuple[Stability, Curve, tuple[tuple[int, int], ...]], ...]
    used: Curve
    indicator: Curve
    band: tuple[float, float]
    top: int


@dataclass(frozen=True)
class ModesView:
    rows: tuple[tuple[tuple[str, str | None], ...], ...]  # `HEADERS`' cells: text and color role
    macs: np.ndarray  # identified (rows) against exact (columns), at the sensors
    found: tuple[str, ...]  # the identified modes' labels (Hz)
    exact: tuple[str, ...]  # the exact modes' numbers
    stabilization: StabilizationView | None
    fit: np.ndarray  # the fitted accelerance's magnitude at each sensor, (len(fit_freqs), sensors)
    fit_freqs: np.ndarray
    exact_hz: tuple[float, ...]
    count: int  # modes identified
    note: str
    shapes: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), complex))  # identified, at the sensors
    exact_shapes: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), complex))  # each one's match (nan: none)


def _exact_hz(live: LiveModalTest) -> tuple[float, ...]:
    return tuple(m.damped.fn_hz for m in live.result.modes if m.damped is not None)


def _empty_modes(live: LiveModalTest, note: str) -> ModesView:
    return ModesView((), np.zeros((0, 0)), (), (), None, np.zeros((0, 0)), np.zeros(0), _exact_hz(live), 0, note)


def stabilization_view(
    stab: Stabilization, used: list[tuple[int, int]], freqs: np.ndarray, indicator: np.ndarray
) -> StabilizationView:
    """A stabilization diagram as plain data: the poles by their stability, the ones used, the indicator scaled to
    the orders (shared with OMA's SSI, `view_models/oma.py`)."""
    points = []
    for status in Stability:
        xs, ys, ids = [], [], []
        for order, poles, statuses in zip(stab.orders, stab.poles, stab.status, strict=True):
            for i, (pole, st) in enumerate(zip(poles, statuses, strict=True)):
                if st is status:
                    xs.append(abs(pole) / (2 * math.pi))
                    ys.append(float(order))
                    ids.append((order, i))
        points.append((status, Curve(np.array(xs), np.array(ys)), tuple(ids)))
    top = max(stab.orders)
    ux = np.array([abs(stab.pole(o, i)) / (2 * math.pi) for o, i in used])
    uy = np.array([float(o) for o, _ in used])
    y = np.log10(np.maximum(indicator, 1e-300)) if indicator.size else indicator
    if y.size:
        span = float(y.max() - y.min())
        y = (y - y.min()) / (span if span > 0 else 1.0) * top
    return StabilizationView(tuple(points), Curve(ux, uy), Curve(freqs, y), stab.band, top)


def modes_view(
    live: LiveModalTest, s: ModalTestState, picked: tuple[tuple[int, float], ...] | None = None
) -> ModesView:
    """The modes extracted once the averages are in (`picked`: LSCF's poles picked by hand, (order, Hz); None:
    picked automatically)."""
    e = live.estimate()
    if e is None or not live.done:
        return _empty_modes(live, "The modes are extracted once the averages are in.")
    band = _band(live)
    H = to_receptance(e.freqs, e.H, Response.ACCELERATION)  # the methods fit receptance
    mask = band_mask(e.freqs, band)
    if not np.isfinite(H[mask]).all():
        return _empty_modes(live, "No FRF to fit: the force measured nothing at some lines in the band.")
    n_modes = len(live.result.modes)
    stab: Stabilization | None = None
    poles: list[tuple[int, int]] = []
    if s.method is Method.PEAK:
        ident = peak_picking(e.freqs, H, band, n_modes)
    elif s.method is Method.CIRCLE:
        ident = circle_fit(e.freqs, H, band, n_modes)
    else:
        stab = lscf(e.freqs, H, band, s.order)
        poles = pick_poles(stab, picked)
        ident = lsfd(e.freqs, H, band, [stab.pole(o, i) for o, i in poles])
    f_band, h_band = e.freqs[mask], H[mask]
    if s.real and ident.modes:  # the same poles, each mode's constants held real: proportional damping's model
        real_modes, fitted_band = real_mode_lsfd(f_band, h_band, [m.pole for m in ident.modes])
        zero = np.zeros(H.shape[1])
        ident = Identification(ident.method, real_modes, zero, zero, list(ident.notes))
    else:
        fitted_band = ident.synthesize(f_band) if ident.modes else np.zeros_like(h_band)
    miss = float(np.linalg.norm(fitted_band - h_band) / np.linalg.norm(h_band)) if ident.modes else math.nan
    notes = list(ident.notes)
    notes.append("Fitted to the receptance: the measured accelerance divided by −ω².")
    if ident.modes:
        kind = "real modes (each one's constants real)" if s.real else "complex modes"
        notes.append(f"With {kind}, the fit misses the measured FRF by {sig(100 * miss, 2)} % across the band.")
    reported = ident
    if s.window is Window.FORCE_EXPONENTIAL and s.exp_end < 100.0:
        sigma = 1.0 / processing(s).exp_tau(live.settings())
        if s.correct:
            reported = ident.shifted(sigma)
            notes.append(f"Poles moved {sig(sigma)} 1/s to the right to take the exponential window's damping off.")
        else:
            notes.append("<b>Not corrected</b> for the exponential window: every ζ includes its extra damping.")
    modes = sorted(reported.modes, key=lambda m: m.fn_hz)
    sensors = live.sensors
    rows = match_modes(modes, live.result, band[1], sensors)
    found = sum(1 for r in rows if r.mode and r.identified)
    head = f"<b>{s.method.value}</b>: {len(modes)} mode{'s' if len(modes) != 1 else ''} identified, {found} matched."
    if s.real:  # no residual terms beyond the band's lines to draw it between: on the lines
        g = f_band
        fit_h = fitted_band
    else:
        g = np.linspace(band[1] / TRUTH_POINTS, band[1], TRUTH_POINTS)
        fit_h = ident.synthesize(g) if ident.modes else np.zeros((g.size, len(sensors)), complex)
    w = 2 * math.pi * g
    fit = np.abs(-(w * w)[:, None] * fit_h) if ident.modes else np.zeros((0, len(sensors)))
    shapes, exact = _shapes(modes, rows, live, sensors)
    return ModesView(
        tuple(_row(r) for r in rows),
        mac_matrix(modes, live.result, sensors),
        tuple(f"{sig(m.fn_hz)} Hz" for m in modes),
        tuple(str(m.index) for m in live.result.modes if m.damped is not None),
        stabilization_view(stab, poles, e.freqs[mask], mode_indicator(H[mask])) if stab is not None else None,
        fit,
        g if ident.modes else np.zeros(0),
        _exact_hz(live),
        len(modes),
        head + "<br>" + "<br>".join(notes),
        shapes,
        exact,
    )


def _shapes(modes, rows, live: LiveModalTest, sensors) -> tuple[np.ndarray, np.ndarray]:
    """Each identified shape (its largest entry 1), and its matched exact shape at the sensors turned to it by the
    complex factor that brings it closest (a row of nan: no match)."""
    exact_of = {id(r.identified): r.mode for r in rows if r.identified is not None and r.mode}
    damped = {m.index: m.damped.shape for m in live.result.modes if m.damped is not None}
    found = np.array([m.shape for m in modes], dtype=complex).reshape(len(modes), len(sensors))
    for r in range(len(modes)):
        top = found[r, np.argmax(np.abs(found[r]))] if found.shape[1] else 0
        if top != 0:
            found[r] /= top
    matched = np.full(found.shape, np.nan, dtype=complex)
    for r, m in enumerate(modes):
        index = exact_of.get(id(m))
        if index is not None:
            e = np.asarray(damped[index], dtype=complex)[list(sensors)]
            scale = np.vdot(e, found[r]) / np.vdot(e, e) if np.vdot(e, e) != 0 else 0.0
            matched[r] = scale * e
    return found, matched


@dataclass(frozen=True)
class ShapeView:
    """A mode's shape in the complex plane: each sensor's entry, the matched exact entries, the best-fit line
    through the origin, and the title with its MPC and MPD."""

    found: Curve
    exact: Curve
    line: Curve
    title: str


def shape_view(view: ModesView, index: int) -> ShapeView:
    """Identified mode `index`'s shape (1 the lowest; clipped to those found)."""
    if not view.count:
        return ShapeView(Curve.empty(), Curve.empty(), Curve.empty(), "No modes yet")
    r = min(max(index, 1), view.count) - 1
    psi = view.shapes[r]
    c = complexity(psi)
    ends = 1.1 * np.array([-1.0, 1.0])
    exact = view.exact_shapes[r]
    ok = np.isfinite(exact.real)
    return ShapeView(
        Curve(psi.real, psi.imag),
        Curve(exact.real[ok], exact.imag[ok]),
        Curve(ends * math.cos(c.angle), ends * math.sin(c.angle)),
        f"{view.found[r]}: MPC {fixed(c.mpc, 2)}, MPD {fixed(c.mpd, 1)}°",
    )


def pick_poles(stab: Stabilization, picked: tuple[tuple[int, float], ...] | None) -> list[tuple[int, int]]:
    """The poles to use: automatic, or the ones picked by hand found again in a new diagram."""
    if picked is None:
        return auto_select(stab)
    out = []
    for order, f in picked:
        for o in sorted(stab.orders, key=lambda o: abs(o - order)):
            fs = np.abs(stab.poles[stab.orders.index(o)]) / (2 * math.pi)
            if fs.size and abs(fs - f).min() <= 0.02 * f:
                out.append((o, int(np.argmin(abs(fs - f)))))
                break
    return out


def readout(live: LiveModalTest) -> str:
    t = live.test
    if live.done:
        text = f"All {t.averages} blocks in: the estimate is done. Measure again, or change the test."
    else:
        text = f"{len(live.blocks)} of {t.averages} blocks in"
        if live.filled() > 0:
            text += f", the next {round(100 * live.filled())} % filled"
        text += "."
    if live.rejected:
        text += f" {live.rejected} block{'s' if live.rejected > 1 else ''} rejected: a second blow inside it."
    return text
