"""The Quarter-car page's view model (#478 Phase 5): its state, and what each panel shows, without Qt.

The page's state is a `CarState` (its trials, `practice_state()` and `load_setup` all use one): the road (its ISO
class and the car's speed), the car (body, wheel, spring, damper, tire), whether it's the half car (and its
dynamic index and rear spring), the PSD tab's output and whether its theory is drawn, the tab, the run's speed, a
trial's bump. `car(s)` and `half(s)` are the cars it makes; `live(s)` the run (`live_car.LiveCar`), and
`configure(run, s)` changes it as it drives, by the run's rules. Each panel has a function here:

- `car_picture(run, gain, at)`: the car on the road, drawn: the road behind and ahead, the tires, the wheels,
  the suspension and the body (pitching, on the half car), the grips' places and what they say.
- `free_body(run, scale)`: the forces on the body (the suspension's spring and damper; the half car's at each
  axle, drawn on the body cut free), and the net, the body's mass times its acceleration.
- `trace(run)`: the road under the front wheel, the wheel and the body, each the displacement of the thing drawn.
- `readout(run)`: what's been counted since the last change.
- `psd_view(run, channel, theory)`: the **PSDs** tab, one output's PSD built by driving, the exact one on request.
- `trade_view(s, run)`: the **Trade-off** tab: comfort against grip over dampers, a curve per spring (worked
  out), this car on its curve, and where the drive has got to.
- `half_view(s, run)`: the **Half car** tab: the wheelbase's filter on bounce and pitch, and the body's modes.

Working on it: keep it free of Qt (see the package's docstring). `tests/test_quarter_car_view.py` checks the
panels, and every trial's note against the live run.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np

from ..core.practice import Prediction
from ..core.quarter_car import DS, Car, HalfCar, Output, Road, response, tradeoff
from .free_body import Arrow, ArrowScale, FreeBody, Outline, arrow, force
from .live_car import CHANNELS, COLUMNS, UNITS, LiveCar
from .plot import Curve
from .text import fmt
from .text import number as sig

TAB_PSD, TAB_TRADE, TAB_HALF, TAB_THEORY = range(4)
SPEEDS = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0)  # the run's, × real time
BODY, TRAVEL, TYRE = range(3)  # the channels (`live_car.CHANNELS`)
DAMPERS = np.geomspace(150.0, 10e3, 48)  # N·s/m, the Trade-off's
SPRING_FACTORS = (0.5, 1.0, 2.0, 4.0)  # its springs, × the car's
PSD_BAND = (0.3, 60.0)  # Hz: the theory's grid
TRACE_SPAN = 5.0  # s of trace
COUNTED = 10.0  # s counted before the Trade-off draws the drive's point
SWING = 0.3  # the largest height drawn, in the drawing's units
BEHIND = 2.0  # m of road drawn behind the rearmost wheel

# the drawing's heights at rest (its units) and half widths (m along the road)
TYRE_H, WHEEL_H, SUSP_H, BODY_H = 0.45, 0.3, 0.7, 0.45
WHEEL_HALF, OVERHANG = 0.3, 0.6
LEG = 0.15  # the suspension's spring and damper either side of the wheel's middle


@dataclass(frozen=True)
class CarState:
    name: str
    note: str
    grade: str = "C"
    kmh: float = 72.0
    sprung: float = 300.0  # kg: a quarter of the body (half of the half car's)
    unsprung: float = 40.0  # kg
    spring: float = 20.0  # kN/m (the half car's front)
    damper: float = 1500.0  # N·s/m (each of the half car's)
    tyre: float = 200.0  # kN/m
    half: bool = False
    index: float = 1.0  # the half car's dynamic index r²/ab
    rear: float = 1.2  # the half car's rear spring over its front
    channel: int = BODY  # the PSD tab's output
    theory: bool = False  # the exact PSD drawn over the drive's
    tab: int = TAB_PSD
    speed: float = 1.0  # the run's, × real time
    bump: float = 0.0  # m: a trial's bump, laid once it starts (0: none)
    predict: Prediction | None = None  # asked once the reader has played (Things to try)


def car(s: CarState) -> Car:
    return Car(s.sprung, s.unsprung, 1e3 * s.spring, s.damper, 1e3 * s.tyre)


def half(s: CarState) -> HalfCar | None:
    """The half car, if it's on."""
    return half_car(s) if s.half else None


def half_car(s: CarState) -> HalfCar:
    """The half car the state makes: its body twice the quarter's, its front corner the quarter car's."""
    return HalfCar(
        mass=2.0 * s.sprung,
        index=s.index,
        spring_f=1e3 * s.spring,
        spring_r=1e3 * s.spring * s.rear,
        damper_f=s.damper,
        damper_r=s.damper,
        wheel=s.unsprung,
        tyre=1e3 * s.tyre,
    )


def road(s: CarState) -> Road:
    return Road(s.grade, s.kmh / 3.6)


def live(s: CarState) -> LiveCar:
    return LiveCar(car(s), s.kmh / 3.6, s.grade, half(s))


def configure(run: LiveCar, s: CarState) -> None:
    """The run changed to `s` as it drives, by its rules (`LiveCar`'s): what differs, and only that."""
    run.set_speed(s.kmh / 3.6)
    run.set_grade(s.grade)
    h = half(s)
    if (h is None) != (run.half is None):
        run.car = car(s)
        run.set_body(h)
    elif h is None:
        run.set_car(car(s))
    else:
        run.set_half(h)


def modes(run: LiveCar) -> tuple[float, ...]:
    """The car's undamped frequencies (Hz)."""
    if run.half is not None:
        return tuple(float(f) for f in run.half.modes())
    return run.car.modes()


# ------------------------------------------------------------------ the car drawn


@dataclass(frozen=True)
class CarPicture:
    road: Curve  # the road's profile, x along it (m, the body's middle at 0), heights drawn
    tyres: Curve  # each tire's spring, NaN between
    springs: Curve
    dampers: Curve
    wheels: tuple[tuple[float, float, float, float], ...]  # (x0, y0, x1, y1)
    body: Curve  # its outline, closed (a parallelogram once it pitches)
    rest: Curve  # the body's rest level, dashed
    spots: tuple[tuple[str, float, float], ...]  # the grips: (name, x, y)
    values: tuple[tuple[str, str], ...]  # what each grip's label says
    x_range: tuple[float, float]


def _zigzag(x: float, y0: float, y1: float, coils: int, amp: float) -> tuple[list[float], list[float]]:
    """A spring stood on end at x, from y0 up to y1, with straight leads."""
    lead = 0.12 * (y1 - y0)
    ys = [y0, y0 + lead, *np.linspace(y0 + lead, y1 - lead, 2 * coils + 1)[1:-1], y1 - lead, y1]
    xs = [x, x, *(x + (amp if j % 2 == 0 else -amp) for j in range(2 * coils - 1)), x, x]
    return xs, [float(y) for y in ys]


def _dashpot(x: float, y0: float, y1: float, rest: float, w: float = 0.07) -> tuple[list[float], list[float]]:
    """A dashpot stood on end at x: its cylinder on y0, its rod down from y1, NaN between the pieces."""
    c0, c1 = y0 + 0.15 * rest, y0 + 0.7 * rest
    piston = min(max(y1 - 0.5 * rest, c0 + 0.05 * rest), c1 - 0.02 * rest)
    n = math.nan
    xs = [x, x, n, x - w, x - w, x + w, x + w, n, x - 0.8 * w, x + 0.8 * w, n, x, x]
    ys = [y0, c0, n, c1, c0, c0, c1, n, piston, piston, n, piston, y1]
    return xs, ys


def wheel_places(run: LiveCar) -> tuple[float, ...]:
    """Where each wheel is along the road (m), the body's middle at 0: the quarter car's under it, the half car's
    front a ahead of G, its rear b behind."""
    if run.half is None:
        return (0.0,)
    return (run.half.front, -run.half.rear)


def _at(run: LiveCar, at: float | None) -> int:
    """The record's sample at `at` (None: the last)."""
    r = run.record
    if at is None or r.size == 0:
        return r.size - 1
    return min(max(int(np.searchsorted(r.t[: r.size], at)), 0), r.size - 1)


def _road_now(run: LiveCar, i: int) -> tuple[np.ndarray, np.ndarray]:
    """The road around the car at sample i: (x along it from the front wheel, height), a knot every `DS`."""
    r = run.record
    places = wheel_places(run)
    behind = round((places[0] - min(places) + BEHIND) / DS)
    past = r.y[max(0, i - behind) : i + 1, COLUMNS.index("z_f")] if r.size else np.zeros(1)
    later = r.y[i + 1 : r.size, COLUMNS.index("z_f")] if r.size else np.zeros(0)
    ahead = np.concatenate([later, run.ahead()])
    z = np.concatenate([past, ahead])
    x = DS * (np.arange(z.size) - (past.size - 1))
    return x, z


def peak(run: LiveCar, at: float | None = None) -> float:
    """The largest height to draw now (m): the road in view, the wheels and the body."""
    i = _at(run, at)
    _, z = _road_now(run, i)
    largest = float(np.max(np.abs(z))) if z.size else 0.0
    if run.record.size:
        y = run.record.y[i]
        q = y[COLUMNS.index("x_G") :]
        largest = max(largest, float(np.max(np.abs(q[[0, 2, 3]]))))
    return largest


def car_picture(run: LiveCar, gain: float, at: float | None = None) -> CarPicture:
    """The car on its road at `at` (None: now), heights `gain` drawing units a meter (see the module)."""
    i = _at(run, at)
    places = wheel_places(run)
    x, z = _road_now(run, i)
    road_curve = Curve(x + places[0], gain * z)
    if run.record.size:
        y = run.record.y[i]
        xg, theta, xf, xr = y[COLUMNS.index("x_G") :]
        under = (float(y[COLUMNS.index("z_f")]), float(y[COLUMNS.index("z_r")]))
    else:
        xg = theta = xf = xr = 0.0
        under = run.under()
    wheels_x = (xf, xr) if run.half is not None else (xf,)
    rest = TYRE_H + WHEEL_H + SUSP_H
    tx: list[float] = []
    ty: list[float] = []
    sx: list[float] = []
    sy: list[float] = []
    dx: list[float] = []
    dy: list[float] = []
    wheels = []
    tops = []
    for j, place in enumerate(places):
        ground = gain * under[j]
        bottom = TYRE_H + gain * wheels_x[j]
        top = rest + gain * (xg + theta * place)
        a, b = _zigzag(place, ground, bottom, 4, 0.1)
        tx += [*a, math.nan]
        ty += [*b, math.nan]
        a, b = _zigzag(place - LEG, bottom + WHEEL_H, top, 5, 0.08)
        sx += [*a, math.nan]
        sy += [*b, math.nan]
        a, b = _dashpot(place + LEG, bottom + WHEEL_H, top, SUSP_H)
        dx += [*a, math.nan]
        dy += [*b, math.nan]
        wheels.append((place - WHEEL_HALF, bottom, place + WHEEL_HALF, bottom + WHEEL_H))
        tops.append(top)
    front, back = max(places) + OVERHANG, min(places) - OVERHANG

    def underside(px: float) -> float:
        return rest + gain * (xg + theta * px)

    body = Curve(
        np.array([back, front, front, back, back]),
        np.array(
            [underside(back), underside(front), underside(front) + BODY_H, underside(back) + BODY_H, underside(back)]
        ),
    )
    spots = (
        ("sprung", front, underside(front) + BODY_H),
        ("spring", places[0] - LEG, 0.5 * (wheels[0][3] + tops[0])),
        ("damper", places[0] + LEG, 0.5 * (wheels[0][3] + tops[0])),
        ("unsprung", places[0] + WHEEL_HALF, wheels[0][1]),
    )
    mass = run.half.mass if run.half is not None else run.car.sprung
    k = run.half.spring_f if run.half is not None else run.car.spring
    c = run.half.damper_f if run.half is not None else run.car.damper
    wheel = run.half.wheel if run.half is not None else run.car.unsprung
    values = (
        ("sprung", f"m = {sig(mass)} kg"),
        ("spring", f"k = {fmt(k, 'N/m')}"),
        ("damper", f"c = {fmt(c, 'N·s/m')}"),
        ("unsprung", f"mᵤ = {sig(wheel)} kg"),
    )
    span = (back - 1.0, front + 1.0)
    keep = (road_curve.x >= span[0]) & (road_curve.x <= span[1])
    return CarPicture(
        Curve(road_curve.x[keep], road_curve.y[keep]),
        Curve(np.array(tx), np.array(ty)),
        Curve(np.array(sx), np.array(sy)),
        Curve(np.array(dx), np.array(dy)),
        tuple(wheels),
        body,
        Curve(np.array([front + 0.1, front + 0.9]), np.array([rest, rest])),
        spots,
        values,
        span,
    )


# ------------------------------------------------------------------ the body's free body


def free_body(run: LiveCar, scale: ArrowScale | None = None) -> FreeBody:
    """The forces on the body now, from rest (gravity and the springs' static share cancel): the suspension's
    spring −k s and damper −c ṡ, s its stretch; the half car's at each axle, on the body drawn cut free."""
    n = run.n
    q, v = run.z[:n], run.z[n:]
    if run.half is None:
        c = run.car
        s, ds = float(q[0] - q[1]), float(v[0] - v[1])
        arrows = (
            arrow("spring", "kₛs", -c.spring * s, "energy.potential"),
            arrow("damper", "cₛṡ", -c.damper * ds, "energy.dissipated"),
        )
        total = math.fsum(a.value for a in arrows)
        net = arrow("net", "mₛẍ", total, "strong")
        largest = max(abs(a.value) for a in (*arrows, net))
        sc = scale.update(run.t, largest) if scale is not None else (1.0 / largest if largest > 0 else 0.0)
        return FreeBody(arrows, net, sc)
    h = run.half
    E = h.pieces()
    stretch, rate = E @ q, E @ v
    L = h.wheelbase
    g_at = -0.6 + 1.2 * h.rear / L  # G on the body as drawn, rear axle at −0.6, front at +0.6
    forces = (
        ("front spring", "kₛs front", float(-h.spring_f * stretch[0]), 0.55, "energy.potential"),
        ("front damper", "cₛṡ front", float(-h.damper_f * rate[0]), 0.65, "energy.dissipated"),
        ("rear spring", "kₛs rear", float(-h.spring_r * stretch[1]), -0.65, "energy.potential"),
        ("rear damper", "cₛṡ rear", float(-h.damper_r * rate[1]), -0.55, "energy.dissipated"),
    )
    arrows_list: list[Arrow] = [force(name, sym, (0.0, value), (x, 0.0), role) for name, sym, value, x, role in forces]
    values = [f[2] for f in forces]
    total = math.fsum(values)
    net = force("net", "mẍ", (0.0, total), (g_at, 0.0), "strong")
    largest = max([abs(v_) for v_ in values] + [abs(total)])
    sc = scale.update(run.t, largest) if scale is not None else (1.0 / largest if largest > 0 else 0.0)
    outline = Outline(boxes=((-0.75, -0.12, 0.75, 0.12),), pins=((g_at, 0.0),), role="mass.0")
    return FreeBody(tuple(arrows_list), net, sc, outline=outline)


# ------------------------------------------------------------------ the trace


@dataclass(frozen=True)
class TraceView:
    road: Curve  # mm, the road under the front wheel
    wheel: Curve  # mm, the front wheel
    body: Curve  # mm, the body (at G)
    rear: Curve  # mm, the rear wheel (the half car's; else empty)
    span: tuple[float, float]  # s
    top: float  # mm, the largest
    marks: tuple[float, ...]  # the changes in the span (s)


def trace(run: LiveCar) -> TraceView:
    t, y = run.record.window(TRACE_SPAN)
    end = run.t
    span = (max(0.0, end - TRACE_SPAN), max(end, TRACE_SPAN))
    if t.size == 0:
        e = Curve.empty()
        return TraceView(e, e, e, e, span, 0.0, ())
    mm = 1e3
    road = Curve(t, mm * y[:, COLUMNS.index("z_f")])
    wheel = Curve(t, mm * y[:, COLUMNS.index("x_f")])
    body = Curve(t, mm * y[:, COLUMNS.index("x_G")])
    rear = Curve(t, mm * y[:, COLUMNS.index("x_r")]) if run.half is not None else Curve.empty()
    top = max(float(np.max(np.abs(c.y))) if c.y.size else 0.0 for c in (road, wheel, body, rear))
    marks = tuple(e for e in run.edits if span[0] <= e <= span[1])
    return TraceView(road, wheel, body, rear, span, top, marks)


def readout(run: LiveCar) -> str:
    """What's been counted since the last change."""
    seconds = run.counted()
    if seconds < 1.0:
        return "Counting from the last change: the RMS values come in as it drives."
    rms = run.rms()
    weight = run.weights()[0]
    lift = run.lift()
    off = f" The tire would leave the road {sig(100 * lift, 2)} % of the time." if lift > 0 else ""
    return (
        f"Over the last {sig(seconds)} s: the body {fmt(rms[BODY], 'm/s²')} RMS, the suspension "
        f"{fmt(rms[TRAVEL], 'm')} of travel RMS, the tire's load ±{sig(100 * rms[TYRE] / weight)} % of its static "
        f"{fmt(weight, 'N')}.{off}"
    )


# ------------------------------------------------------------------ the PSDs tab


@dataclass(frozen=True)
class PsdView:
    built: Curve  # the drive's estimate
    theory: Curve  # the exact PSD (empty unless asked for)
    modes: tuple[float, ...]  # Hz
    title: str
    unit: str  # its PSD's
    note: str


def psd_view(run: LiveCar, channel: int, theory: bool) -> PsdView:
    """One output's PSD built by driving (Welch, since the last change) and, asked for, the exact one."""
    unit = f"({UNITS[channel]})²/Hz"
    spectra = run.spectra()
    exact = Curve.empty()
    if theory:
        f = np.geomspace(*PSD_BAND, 600)
        exact = Curve(f, run.prediction(f)[channel])
    if spectra is None:
        block = run.block_seconds()
        note = (
            f"Building: the first estimate lands after {sig(block, 2)} s of driving since the last change, "
            "then each half block averages in."
        )
        return PsdView(Curve.empty(), exact, modes(run), CHANNELS[channel], unit, note)
    keep = (spectra.f >= PSD_BAND[0]) & (spectra.f <= PSD_BAND[1])
    built = Curve(spectra.f[keep], spectra.psd[keep, channel])
    rms = run.rms()[channel]
    note = (
        f"{spectra.blocks} blocks averaged, {sig(run.counted())} s of driving: RMS {fmt(rms, UNITS[channel])}, the "
        "square root of the area under it."
    )
    if theory:
        f = exact.x
        area = math.sqrt(float(np.trapezoid(exact.y, f)))
        note += f" The exact PSD's area: {fmt(area, UNITS[channel])}."
        if channel == TYRE and run.half is None:
            exact_lift = response(run.car, Road(run.grade, run.speed)).lift_probability
            note += f" Gaussian, the tire would leave the road {sig(100 * exact_lift, 3)} % of the time."
    return PsdView(built, exact, modes(run), CHANNELS[channel], unit, note)


# ------------------------------------------------------------------ the Trade-off tab


@dataclass(frozen=True)
class TradeView:
    curves: tuple[Curve, ...]  # a curve a spring: the body's RMS acceleration (m/s²) against the tire's load (%)
    labels: tuple[str, ...]
    now: Curve  # this car (worked out)
    drive: Curve  # where the drive's RMS values have got to (empty until `COUNTED` s)
    note: str


@functools.lru_cache(maxsize=16)
def _sweep(c: Car, r: Road) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    springs = np.array([f * c.spring for f in SPRING_FACTORS])
    t = tradeoff(c, r, springs, DAMPERS)
    return t.body, 100.0 * t.tyre, t.travel


def trade_view(s: CarState, run: LiveCar) -> TradeView:
    """The Trade-off tab (see the module): the quarter car's (the half car's front corner's)."""
    c, r = car(s), road(s)
    body, tyre, _ = _sweep(c, r)
    curves = tuple(Curve(tyre[i], body[i]) for i in range(len(SPRING_FACTORS)))
    labels = tuple(f"{sig(f * s.spring)} kN/m" for f in SPRING_FACTORS)
    i = SPRING_FACTORS.index(1.0)
    comfort = float(DAMPERS[int(np.argmin(body[i]))])
    grip = float(DAMPERS[int(np.argmin(tyre[i]))])
    now = response(c, r)
    drive = Curve.empty()
    if run.counted() >= COUNTED and run.half is None:
        rms = run.rms()
        drive = Curve.point(100.0 * rms[TYRE] / run.weights()[0], rms[BODY])
    note = (
        f"On this spring, comfort is best at {sig(comfort)} N·s/m and grip at {sig(grip)}: no damper is best for "
        f"both. This car: {fmt(now.rms[Output.BODY], 'm/s²')} and ±{sig(100 * now.load_ratio)} %."
    )
    if run.half is not None:
        note += " (The quarter car's: the half car's front corner.)"
    elif drive.x.size:
        note += " The ring is the drive's so far."
    return TradeView(curves, labels, Curve.point(100.0 * now.load_ratio, now.rms[Output.BODY]), drive, note)


# ------------------------------------------------------------------ the Half car tab


@dataclass(frozen=True)
class HalfView:
    bounce: Curve  # the share of the road reaching the body's bounce, |cos(π f L/v)|, against f (Hz)
    pitch: Curve  # and its pitch, |sin(π f L/v)|
    modes: tuple[float, ...]  # Hz, the body's two
    ends: tuple[float, ...]  # Hz, each end on its own spring
    note: str


def half_view(s: CarState, run: LiveCar) -> HalfView:
    """The Half car tab (see the module)."""
    h = half_car(s)
    v = s.kmh / 3.6
    L = h.wheelbase
    f = np.linspace(0.05, 10.0, 800)
    bounce = Curve(f, np.abs(np.cos(math.pi * f * L / v)))
    pitch = Curve(f, np.abs(np.sin(math.pi * f * L / v)))
    body = tuple(float(x) for x in h.modes()[:2])
    ends = h.ends()
    note = (
        f"The rear wheel meets the road {sig(L / v, 2)} s after the front ({sig(L)} m at {sig(s.kmh)} km/h): at "
        f"{sig(v / (2 * L), 3)} Hz the two are opposite and the body only pitches; at {sig(v / L, 3)} Hz they're "
        f"together and it only bounces. The body's modes: {sig(body[0])} and {sig(body[1])} Hz; each end on its own "
        f"spring, {sig(ends[0])} Hz front and {sig(ends[1])} Hz rear."
    )
    if abs(s.index - 1.0) < 1e-9:
        note += " At a dynamic index of 1 those are the same: each end bounces on its own."
    if run.half is not None and run.counted() >= 1.0:
        _, y = run.since_change()
        pitch_rms = float(np.sqrt(np.mean(y[:, COLUMNS.index("pitch")] ** 2)))
        note += f" Driving: the body pitches {fmt(math.degrees(pitch_rms), '°/s²')} RMS."
    elif run.half is None:
        note += " Switch on Half car to drive it."
    return HalfView(bounce, pitch, body, ends, note)
