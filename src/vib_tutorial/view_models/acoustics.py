"""The Vibro-acoustics page's view model (#478 Phase 5): its state, and what each panel shows, without Qt.

The page's state is an `AcousticsState` (its trials, `practice_state()` and `load_setup` all use one): the drive
(a shaker or sound, its frequency, the shaker's point, the sound's angle, a stepped sweep), the panel (its
thickness, material and loss factor; 600 × 400 mm), the tab and the run's speed. `panel(s)` and `drive(s)` are what
it makes, `live(s)` the run (`live_acoustics.LiveAcoustics`), and `configure(run, s)` changes it as it runs, by the
run's rules. Each panel has a function here:

- `panel_drawing(run)`: the panel from the room, its deflection in color, the shaker where it pushes.
- `slice_drawing(run, field, field_hz)`: a slice across its middle, out into the room: the panel's section moving, and the sound
  field that landed with the last point, Re(p e^{iθ}) at the drive's phase θ now.
- `free_body(run, scale, clock)`: the forces on the whole panel, along its normal: the drive (the modes' share of
  it), the edges' hold, the damping, and the net, the panel's mass times its mean acceleration.
- `Envelope` and `trace(run, envelope)`: the velocity it's measured by (at the shaker, or the panel's mean) as an
  amplitude a drive period, settling after each change, marked.
- `readout(run)`: what's being measured, and what landed.
- `radiation_view(run)`: the **Radiation** tab: the landed σ against Maidanik's band average and the infinite
  plate's, and the wavenumbers that cross at f_c.
- `transmission_view(run)`: the **Transmission** tab: the landed TL against the mass law, the infinite panel at
  the sound's angle and field incidence.
- `sea_view(run)`: the **SEA** tab: the radiation's loss factor landed against ρcσ/ωm″ and η, and the shaker's
  power in and the sound out against SEA's band averages.

Working on it: keep it free of Qt (see the package's docstring). `tests/test_acoustics_view.py` checks the panels,
and every trial's note against the model's steady response.
"""

from __future__ import annotations

import functools
import math
from collections import deque
from dataclasses import dataclass
from typing import cast

import numpy as np

from ..core import radiation as rad
from ..core.practice import Prediction
from ..core.radiation import AIR
from .free_body import ArrowScale, FreeBody, arrow
from .live_acoustics import MATERIALS, PERIODS, Drive, Kind, LiveAcoustics, Panel, Point
from .plot import Curve as Line
from .text import fmt
from .text import number as sig

TAB_RADIATION, TAB_TRANSMISSION, TAB_SEA, TAB_THEORY = range(4)
SPEEDS = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0)  # × two drive periods a second
SWEEP = tuple(float(f) for f in rad.third_octaves(100.0, 8000.0))  # a sweep's frequencies (Hz)
F_LOW, F_TOP = 50.0, 10_000.0  # Hz: the tabs' axes
CURVE_POINTS = 160
ENVELOPE_SAMPLES = 16  # a drive period's, for its amplitude
ENVELOPE_KEPT = 4000
TRACE_SETTLES = 1.4  # the trace's span, in settling times
SHAKER_FORCE = 1.0  # N
SOUND_PRESSURE = 1.0  # Pa: the incident wave's amplitude
MATERIAL_NAMES = tuple(MATERIALS)


@dataclass(frozen=True)
class AcousticsState:
    name: str
    note: str
    kind: Kind = Kind.SHAKER
    freq: float = 500.0  # Hz
    at_x: float = 0.35  # the shaker's point, as fractions of a and b
    at_y: float = 0.33
    angle: float = 0.0  # degrees from the normal: the sound's
    sweep: bool = False  # stepping through `SWEEP`, a point at each
    thickness: float = 3.0  # mm
    material: str = "Steel"
    loss: float = 0.01  # η
    tab: int = TAB_RADIATION
    speed: float = 100.0  # × two drive periods a second
    predict: Prediction | None = None  # asked once the reader has played (Things to try)


def panel(s: AcousticsState) -> Panel:
    return Panel(thickness=s.thickness / 1000.0, material=s.material, loss=s.loss)


def drive(s: AcousticsState) -> Drive:
    return Drive(s.kind, s.freq, SHAKER_FORCE, (s.at_x, s.at_y), SOUND_PRESSURE, s.angle)


def live(s: AcousticsState) -> LiveAcoustics:
    return LiveAcoustics(panel(s), drive(s))


def configure(run: LiveAcoustics, s: AcousticsState) -> None:
    """The run changed to `s` as it runs, by its rules (`LiveAcoustics`'s): what differs, and only that."""
    run.set_panel(panel(s))
    run.set_drive(drive(s))


def critical(run: LiveAcoustics) -> float:
    return rad.critical_frequency(run.plate)


def landed_now(run: LiveAcoustics) -> Point | None:
    """The point landed under what's set now, at the drive's frequency (None until it lands)."""
    if not run.landed:
        return None
    here = [p for p in run.recorder.current(run.key) if math.isclose(p.freq_hz, run.drive.freq_hz, rel_tol=1e-6)]
    return here[-1] if here else None


def _hz(f: float) -> str:
    return fmt(f, "Hz", 3, largest="k", smallest="")


# ------------------------------------------------------------------ the panel drawn


@dataclass(frozen=True)
class PanelDrawing:
    x: np.ndarray  # m, along a
    y: np.ndarray  # m, along b
    u: np.ndarray  # the deflection (m), rows along y
    peak: float
    a: float
    b: float
    shaker: tuple[float, float] | None  # where it pushes (m); None under sound
    kind: Kind


def panel_drawing(run: LiveAcoustics) -> PanelDrawing:
    u = run.shape()
    shaker = run.drive_point() if run.drive.kind is Kind.SHAKER else None
    return PanelDrawing(
        run.grid.x, run.grid.y, u, float(np.max(np.abs(u))), run.plate.a, run.plate.b, shaker, run.drive.kind
    )


@dataclass(frozen=True)
class SliceDrawing:
    x: np.ndarray  # m, along a (beyond each edge: the wall)
    z: np.ndarray  # m, out into the room
    p: np.ndarray | None  # Pa, rows along z: the last field that landed, at the drive's phase now (None till one has)
    peak: float  # the field's largest |p|
    section: Line  # the panel's middle line (x, its deflection (m))
    section_peak: float
    a: float
    incoming: float | None  # the sound's angle (rad) from behind, under sound
    caption: str  # which point's sound it is


def slice_drawing(run: LiveAcoustics, field: np.ndarray | None = None, field_hz: float = 0.0) -> SliceDrawing:
    """The slice, with `field` (the last landed point's, `run.slice_job()`'s result, at `field_hz`) if it's in."""
    xs, zs = run.slice_axes(field_hz or None)
    u = run.shape()
    row = u[int(np.argmin(np.abs(run.grid.y - 0.5 * run.plate.b)))]
    p = None if field is None else np.real(field * np.exp(1j * run.theta()))
    peak = 0.0 if field is None else float(np.max(np.abs(field)))
    incoming = math.radians(run.drive.angle) if run.drive.kind is Kind.SOUND else None
    if field is None:
        caption = "The sound lands with the first point."
    elif run.landed and math.isclose(field_hz, run.drive.freq_hz):
        caption = f"The sound at {_hz(field_hz)}"
    else:
        caption = f"The sound at {_hz(field_hz)}, the last point's"
    return SliceDrawing(
        xs, zs, p, peak, Line(run.grid.x, row), float(np.max(np.abs(u))), run.plate.a, incoming, caption
    )


# ------------------------------------------------------------------ the forces on the panel


def free_body(run: LiveAcoustics, scale: ArrowScale | None = None, clock: float | None = None) -> FreeBody:
    """The forces on the whole panel along its normal (+ toward the room), each the modes' sum of its share,
    g_n = ∫ρhφ_n dA times each mode's force: the drive's, the edges' (the bending's −ω_n²q_n: what the
    supports hold), the damping's (−2ζω_n q̇_n); their sum is M times the mean acceleration."""
    body = run.body
    q, qd = body.coords(run.t)
    g = run.mean_shapes() * run.plate.surface_mass * run.plate.a * run.plate.b  # ∫ρhφ_n dA
    f = body.forcing
    drive_n = np.imag(f.p * f.amplitude * np.exp(1j * run.theta())) if f.on and f.p is not None else np.zeros_like(q)
    edges_n = -(body.omega**2) * q
    damping_n = -2.0 * body.zeta * body.omega * qd
    sound = run.drive.kind is Kind.SOUND
    arrows = (
        arrow("sound" if sound else "shaker", "F", float(drive_n @ g), "force"),
        arrow("edges", "R", float(edges_n @ g), "energy.potential"),
        arrow("damping", "C", float(damping_n @ g), "energy.dissipated"),
    )
    total = math.fsum(a.value for a in arrows)
    net = arrow("net", "Mẅ", total, "strong")
    largest = max(abs(a.value) for a in (*arrows, net))
    t = run.t if clock is None else clock
    sc = scale.update(t, largest) if scale is not None else (1.0 / largest if largest > 0 else 0.0)
    return FreeBody(arrows, net, sc)


# ------------------------------------------------------------------ the trace and the readout


class Envelope:
    """The probe's velocity amplitude a drive period, sampled as the run goes (the trace's)."""

    def __init__(self) -> None:
        self.t: deque[float] = deque(maxlen=ENVELOPE_KEPT)
        self.v: deque[float] = deque(maxlen=ENVELOPE_KEPT)

    def sample(self, run: LiveAcoustics) -> None:
        """The largest |v| over the last drive period, now (nothing while the drive's off, or at t = 0)."""
        if not run.drive.on or run.t <= 0 or (self.t and run.t <= self.t[-1]):
            return
        period = 1.0 / run.drive.freq_hz
        times = run.t - period * np.arange(ENVELOPE_SAMPLES) / ENVELOPE_SAMPLES
        times = times[times >= 0]
        _, qd = run.body.coords_many(times)
        self.t.append(run.t)
        self.v.append(float(np.max(np.abs(qd @ run.probe_weights()))))

    def clear(self) -> None:
        self.t.clear()
        self.v.clear()


@dataclass(frozen=True)
class TraceView:
    amplitude: Line  # mm/s against the run's (simulated) seconds
    span: tuple[float, float]
    marks: tuple[float, ...]
    settled_at: float | None  # where the latest change may land a point


def trace(run: LiveAcoustics, envelope: Envelope) -> TraceView:
    settle = run.settle_time()
    shown = TRACE_SETTLES * settle if math.isfinite(settle) else 1.0
    end = max(run.t, shown)
    span = (end - shown, end)
    t = np.fromiter(envelope.t, float)
    v = 1e3 * np.fromiter(envelope.v, float)
    keep = t >= span[0]
    marks = tuple(e for e in run.edits if span[0] <= e <= span[1])
    settled = run.changed_at + settle if math.isfinite(settle) else None
    return TraceView(Line(t[keep], v[keep]) if keep.any() else Line.empty(), span, marks, settled)


def readout(run: LiveAcoustics) -> str:
    """What's being measured, and what landed."""
    d = run.drive
    f = _hz(d.freq_hz)
    p = landed_now(run)
    if p is None:
        settle = run.settle_time()
        share = min(1.0, (run.t - run.changed_at) / settle) if run.t > 0 else 0.0
        periods = settle * d.freq_hz
        return (
            f"Settling at {f}: a point lands once the start-up has died away and two windows of "
            f"{PERIODS} periods agree (at least {sig(periods)} periods, {sig(100 * share, 2)} % there)."
        )
    rms = math.sqrt(p.v2)
    text = (
        f"Landed at {f}: the panel's RMS velocity {fmt(rms, 'm/s', smallest='µ')}, its sound power "
        f"{sig(p.level)} dB re 1 pW, σ = {sig(p.sigma)}, η<sub>rad</sub> = {sig(p.eta_rad)} (η = {sig(run.panel.loss)})."
    )
    if d.kind is Kind.SOUND:
        mass = float(rad.mass_law(run.plate, d.freq_hz))
        text += f" TL = {sig(p.tl)} dB; the mass law's (normal incidence) {sig(mass)} dB."
    return text


# ------------------------------------------------------------------ the curves (a panel's, kept)

_F = np.geomspace(F_LOW, F_TOP, CURVE_POINTS)


@functools.lru_cache(maxsize=16)
def _radiation_curves(p: Panel) -> tuple[np.ndarray, np.ndarray]:
    plate = p.plate
    maid = rad.maidanik(plate, _F)
    fc = rad.critical_frequency(plate)
    wave = np.where(_F > fc, rad.wave_efficiency(_F, fc), np.nan)
    return maid, wave


@functools.lru_cache(maxsize=16)
def _transmission_curves(p: Panel, angle: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    plate = p.plate
    mass = rad.mass_law(plate, _F)
    tau = np.array([rad.oblique_transmission(plate, p.loss, f, np.array([math.radians(angle)]))[0] for f in _F])
    field = rad.transmission_loss(plate, p.loss, _F)
    return mass, -10.0 * np.log10(tau), field


@functools.lru_cache(maxsize=16)
def _sea_curves(p: Panel) -> tuple[np.ndarray, float, np.ndarray]:
    plate = p.plate
    eta_rad = np.array([rad.radiation_loss_factor(plate, f) for f in _F])
    p_inf = SHAKER_FORCE**2 / (16.0 * math.sqrt(plate.rigidity * plate.surface_mass))
    return eta_rad, p_inf, p_inf * eta_rad / (p.loss + eta_rad)


def _kind(p: Point) -> Kind:
    """What drove a point: its key is (the panel, (the drive's kind, its point or angle))."""
    _, drive_key = cast(tuple, p.key)
    return cast(Kind, drive_key[0])


def _points(points: list[Point], value) -> Line:
    if not points:
        return Line.empty()
    return Line(np.array([p.freq_hz for p in points]), np.array([value(p) for p in points]))


# ------------------------------------------------------------------ the Radiation tab


@dataclass(frozen=True)
class RadiationView:
    current: Line  # σ landed under what's set now
    earlier: Line  # under anything else
    maidanik: Line
    infinite: Line  # the infinite plate's free wave, above f_c
    fc: float
    drive: float  # Hz
    k_bending: Line  # rad/m against Hz
    k_sound: Line
    note: str


def radiation_view(run: LiveAcoustics) -> RadiationView:
    maid, wave = _radiation_curves(run.panel)
    fc = critical(run)
    now = run.recorder.current(run.key)
    p = landed_now(run)
    f = run.drive.freq_hz
    if p is not None:
        told = f"At {_hz(f)} σ = {sig(p.sigma)}, Maidanik's band average {sig(float(rad.maidanik(run.plate, f)))}: " + (
            "below f<sub>c</sub> only the panel's edges and corners radiate, and a single frequency's σ "
            "scatters about the average."
            if f < fc
            else "above f<sub>c</sub> the bending waves outrun sound and the whole panel radiates."
        )
    else:
        told = "Each frequency's σ lands as its point does."
    note = f"f<sub>c</sub> = {_hz(fc)}, where the bending waves travel at the speed of sound. {told}"
    return RadiationView(
        _points(now, lambda q: q.sigma),
        _points(run.recorder.earlier(run.key), lambda q: q.sigma),
        Line(_F, maid),
        Line(_F, wave),
        fc,
        f,
        Line(_F, rad.bending_wavenumber(run.plate, _F)),
        Line(_F, 2 * math.pi * _F / AIR.c),
        note,
    )


# ------------------------------------------------------------------ the Transmission tab


@dataclass(frozen=True)
class TransmissionView:
    current: Line  # TL landed under sound at this angle, on this panel
    earlier: Line  # under sound at other angles or on other panels
    mass_law: Line  # normal incidence
    infinite: Line  # the infinite panel at this angle
    field: Line  # field incidence, to 78°
    coincidence: float | None  # Hz: f_c/sin²θ, the angle's, when on the axis
    drive: float
    note: str


def transmission_view(run: LiveAcoustics) -> TransmissionView:
    s = run.drive
    mass, oblique, field = _transmission_curves(run.panel, s.angle)
    sound = [p for p in run.recorder.points if _kind(p) is Kind.SOUND]
    now = [p for p in sound if p.key == run.key] if s.kind is Kind.SOUND else []
    earlier = [p for p in sound if p not in now]
    fc = critical(run)
    hit = fc / math.sin(math.radians(s.angle)) ** 2 if s.angle > 0 else None
    p = landed_now(run)
    if s.kind is not Kind.SOUND:
        note = "Drive the panel with sound for its transmission loss: the shaker's points aren't on this tab."
    elif p is not None:
        m = float(rad.mass_law(run.plate, s.freq_hz))
        inf = float(np.interp(math.log(s.freq_hz), np.log(_F), oblique))
        note = (
            f"At {_hz(s.freq_hz)} and {sig(s.angle)}° the panel lets through 1 part in {sig(10 ** (p.tl / 10))}: "
            f"TL = {sig(p.tl)} dB, against the mass law's {sig(m)} dB and the infinite panel's {sig(inf)} dB at "
            "this angle."
        )
    else:
        note = "Each frequency's transmission loss lands as its point does."
    if hit is not None and hit < F_TOP:
        note += f" At {sig(s.angle)}° the sound's trace matches the bending wave at f<sub>c</sub>/sin²θ = {_hz(hit)}."
    return TransmissionView(
        _points(now, lambda q: q.tl),
        _points(earlier, lambda q: q.tl),
        Line(_F, mass),
        Line(_F, oblique),
        Line(_F, field),
        hit if hit is not None and hit < F_TOP else None,
        s.freq_hz,
        note,
    )


# ------------------------------------------------------------------ the SEA tab


@dataclass(frozen=True)
class SeaView:
    eta_current: Line  # η_rad landed under what's set now
    eta_earlier: Line
    eta_rad: Line  # ρcσ/ωm″, Maidanik's σ
    eta: float  # the panel's own loss factor
    power_in: Line  # the shaker's, landed (W), what's set now
    radiated: Line  # the sound out (W), the same points
    p_infinite: float  # the infinite plate's input power, the band average
    radiated_sea: Line  # SEA's: P∞ η_rad/(η + η_rad)
    note: str


def sea_view(run: LiveAcoustics) -> SeaView:
    eta_rad, p_inf, w_sea = _sea_curves(run.panel)
    now = run.recorder.current(run.key)
    shaker = [p for p in now if _kind(p) is Kind.SHAKER]
    p = landed_now(run)
    if p is not None:
        f = p.freq_hz
        note = (
            f"At {_hz(f)} the panel loses {sig(p.eta_rad)} of its energy a radian to sound, a "
            f"{sig(run.panel.loss / p.eta_rad)}th of what its damping takes (η = {sig(run.panel.loss)}): "
            f"the sound is a small leak."
        )
        if p.power_in > 0:
            note += (
                f" The shaker puts in {fmt(p.power_in, 'W', smallest='n')}, the infinite plate's "
                f"{fmt(p_inf, 'W', smallest='n')} on average over a band; {sig(100 * p.radiated / p.power_in, 2)} % "
                "of it comes out as sound."
            )
    else:
        note = "Each frequency's loss factors and powers land as its point does."
    return SeaView(
        _points(now, lambda q: q.eta_rad),
        _points(run.recorder.earlier(run.key), lambda q: q.eta_rad),
        Line(_F, eta_rad),
        run.panel.loss,
        _points(shaker, lambda q: q.power_in),
        _points(shaker, lambda q: q.radiated),
        p_inf,
        Line(_F, w_sea),
        note,
    )
