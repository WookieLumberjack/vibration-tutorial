"""What the Machinery diagnostics page shows (#478 Phase 5), worked out from the live machine with no Qt: one
function per panel. The page runs `live_machine.LiveMachine`: the shaft on its bearings, the gearbox it drives, an
accelerometer on the casing and two probes at the disk.

- `body`: the machine as it is now, or at a scrubbed time: the pinion's and the wheel's angles (their teeth
  meshing), the bearing's cage and balls, where its defect is and how lately a ball struck it (it flashes), the
  accelerometer's reading, a knock's ring, and the shaft's whirl at the disk (magnified), a crack's opening, a
  rub's ring and a hot journal's bow.
- `strip`: the accelerometer's record over the last `STRIP_S`, the thing it's the acceleration of drawn on the
  body.
- `run_up`: the Run-up tab: the run-up's frequency and order maps (dB below their peak, on a grid of speeds),
  and its 1X and 2X tracked against their steady curves.
- `gear_bearing`: the Gear & bearing tab: the casing's spectrum (the whole of it, with the envelope's band and the
  mesh's harmonics; round the mesh, with its sidebands; or the cepstrum), the envelope's spectrum with the
  defect's lines and sidebands, and the kurtosis, of the whole record and of the band.
- `shaft`: the Shaft tab: the probes' orbit, the 1X vector a revolution a point (its polar trend), and the 1X, 2X
  and 3X against the speed.
- `readout`: what the run is doing, in words.

Working on it: Qt-free (the package's docstring); `tests/test_diagnostics_view.py` checks the panels on the live
machine.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core import diagnostics as dg
from ..core.diagnostics import FS, BearingFault, GearFault
from ..core.rotor_simulator import RPM
from .live_machine import DISK, LiveMachine, ShaftFault
from .live_rotor import COL
from .text import fixed, fmt, number

STRIP_S = 0.2  # s of the accelerometer's record the strip shows
FLASH_S = 0.005  # s a strike's flash takes to fade (strikes come every 6 to 10 ms at 1797 rpm: slowed, it flashes)
KNOCK_S = 0.15  # s a knock's ring is drawn for
WHIRL = 100e-6  # m: the disk's whirl drawn a whole unit (the drawing's magnification)
WHEEL_RATIO = 1.5  # the wheel's teeth to the pinion's
TOP_HZ = 5000.0  # the whole spectrum's reach
SIDEBANDS = 6  # each side of the mesh
ENVELOPE_TOP_HZ = 500.0
CEPSTRUM_TOP_S = 0.1
MAP_DB = 50.0  # the maps' color range below their peak
MAP_TOP_HZ = 300.0
MAP_TOP_ORDER = 6.0
MAP_SPEEDS = 160  # the maps' grid of speeds
ORBIT_S = 0.2  # s of the probes' record the orbit shows, at least (`orbit_seconds`)
ORBIT_REVS = 2.0  # the turns the orbit holds at least (at 60 rpm a fixed 0.2 s showed a fifth of one)
ORBIT_MAX_S = 4.0  # s of the record the orbit shows at most (stopped, or turning very slowly)
MIN_REVS = 16  # revolutions of a run-up before its maps are drawn


# ----------------------------------------------------------------- the body
@dataclass(frozen=True)
class BodyView:
    pinion: float  # rad: the pinion's angle (the shaft's), counterclockwise
    wheel: float  # rad: the wheel's, turning the other way, slower by the teeth's ratio
    teeth: int
    wheel_teeth: int
    gear: GearFault
    cage: float  # rad: the bearing's cage, and its balls on it
    balls: int
    defect: float | None  # rad: where the bearing's defect is, from the bottom (the load zone); None without one
    bearing: BearingFault
    flash: float  # 1 as a ball strikes it, fading to 0 over FLASH_S
    knock: float  # 1 as the casing is knocked, fading over KNOCK_S
    acceleration: float  # m/s²: the accelerometer, now
    whirl: tuple[float, float]  # the disk's x, y about where it hangs, in WHIRL
    shaft: ShaftFault
    crack_open: float  # 0 to 1: a crack's opening (its mouth at the bottom, the shaft's weight opening it)
    hot: float  # 0 to 1: a hot journal's bow, against WHIRL


def _last_before(t: np.ndarray, at: float) -> int:
    return max(int(np.searchsorted(t, at, side="right")) - 1, 0)


def body(live: LiveMachine, at: float | None = None) -> BodyView:
    """The machine now, or as recorded at time `at` (a scrub's)."""
    now = live.t if at is None else at
    sig = live.signal
    theta, accel = live.sim.phase, 0.0
    if sig.size:
        i = sig.size - 1 if at is None else _last_before(sig.t[: sig.size], at)
        accel = float(sig.y[i, 0])
        if at is not None:
            theta = float(sig.y[i, 1])
    r = live.record
    row = live.last() if at is None or not r.size else r.y[_last_before(r.t[: r.size], at)]
    teeth = live.casing.teeth
    wheel_teeth = round(WHEEL_RATIO * teeth)
    defect = live.defect_angle(theta)
    struck = [s for s in live.impacts if s <= now]
    since = now - struck[-1] if struck else math.inf
    knocked = [k for k in live.knocks if k <= now]
    knock = max(0.0, 1.0 - (now - knocked[-1]) / KNOCK_S) if knocked else 0.0
    crack = 0.0
    if live.fault is ShaftFault.CRACK:
        crack = 0.5 * (1.0 - math.cos(theta))  # its mouth at the bottom at θ = π, as the shaft's sag opens it
    hot = min(abs(live.sim.film_bow) / WHIRL, 1.0) if live.fault is ShaftFault.MORTON else 0.0
    return BodyView(
        pinion=theta,
        wheel=-theta * teeth / wheel_teeth + math.pi / wheel_teeth,
        teeth=teeth,
        wheel_teeth=wheel_teeth,
        gear=live.casing.gear,
        cage=live.cage_angle(theta),
        balls=live.casing.bearing.balls,
        defect=defect,
        bearing=live.casing.bearing_fault,
        flash=max(0.0, 1.0 - since / FLASH_S),
        knock=knock,
        acceleration=accel,
        whirl=(float(row[COL["xD"]] / WHIRL), float(row[COL["yD"]] / WHIRL)),
        shaft=live.fault,
        crack_open=crack,
        hot=hot,
    )


@dataclass(frozen=True)
class StripView:
    t: np.ndarray
    x: np.ndarray  # m/s²: the accelerometer


def strip(live: LiveMachine, seconds: float = STRIP_S) -> StripView:
    t, y = live.signal.window(seconds)
    return StripView(t, y[:, 0])


# ----------------------------------------------------------------- the Run-up tab
@dataclass(frozen=True)
class MapImage:
    rpm: tuple[float, float]  # the image's speed range (its columns, MAP_SPEEDS of them)
    axis: tuple[float, float]  # its rows' range: Hz, or orders
    db: np.ndarray  # (rows, columns): dB below the map's peak, clipped at -MAP_DB


@dataclass(frozen=True)
class RunUpView:
    frequency: MapImage | None  # None until the run-up has MIN_REVS
    order: MapImage | None
    rpm: np.ndarray  # the tracked orders' speeds
    one: np.ndarray  # m/s²: the 1X and 2X tracked
    two: np.ndarray
    steady_rpm: np.ndarray
    steady_one: np.ndarray  # and their steady curves
    steady_two: np.ndarray
    mode_hz: float  # the casing's low mode
    note: str


def _gridded(speed: np.ndarray, axis: np.ndarray, amp: np.ndarray, top: float) -> MapImage:
    """The blocks' spectra on a grid of MAP_SPEEDS speeds (rpm), each the block nearest it in speed, up to `top`."""
    rpm = speed * 60.0
    lo, hi = float(rpm.min()), float(rpm.max())
    if hi - lo < 1.0:
        hi = lo + 1.0
    grid = np.linspace(lo, hi, MAP_SPEEDS)
    order = np.argsort(rpm, kind="stable")
    k = np.clip(np.searchsorted(rpm[order], grid), 0, rpm.size - 1)
    rows = axis <= top
    a = amp[order[k]][:, rows].T  # (axis, speeds)
    peak = float(a.max()) if a.size else 0.0
    db = 20.0 * np.log10(np.maximum(a, 1e-12) / peak) if peak > 0 else np.full(a.shape, -MAP_DB)
    return MapImage((lo, hi), (float(axis[rows][0]), float(axis[rows][-1])), np.maximum(db, -MAP_DB))


def run_up(live: LiveMachine) -> RunUpView:
    rec = live.run_record()
    c = live.casing
    revs = (rec.theta[-1] - rec.theta[0]) / (2 * math.pi) if rec.t.size > 1 else 0.0
    empty = np.zeros(0)
    if revs < MIN_REVS or rec.speed.max() <= 0:
        note = (
            "Press Run up: the maps build as the shaft runs up."
            if live.run_from == 0.0
            else "Running up: the maps start once the shaft has turned a few times."
        )
        return RunUpView(None, None, empty, empty, empty, empty, empty, empty, c.mode, note)
    fm = dg.frequency_map(rec)
    om = dg.order_map(rec)
    one, two = dg.order_track(om, 1), dg.order_track(om, 2)
    lo, hi = float(rec.speed.min()), float(rec.speed.max())
    fine = np.linspace(lo, max(hi, lo + 1e-3), 400)
    s1, s2 = c.steady(1, fine), c.steady(2, fine)
    i = int(np.argmax(one))
    note = (
        f"From {number(round(lo * 60), 4)} to {number(hi * 60, 4)} rpm. Tracked, the 1X peaks at {number(one[i], 3)} m/s² "
        f"at {number(om.speed[i] * 60, 4)} rpm, crossing the casing's {number(c.mode, 3)} Hz mode; its steady curve "
        f"peaks at {number(float(s1.max()), 3)} at {number(float(fine[np.argmax(s1)]) * 60, 4)} rpm."
    )
    return RunUpView(
        _gridded(fm.speed, fm.axis, fm.amplitude, MAP_TOP_HZ),
        _gridded(om.speed, om.axis, om.amplitude, MAP_TOP_ORDER),
        om.speed * 60.0,
        one,
        two,
        fine * 60.0,
        s1,
        s2,
        c.mode,
        note,
    )


# ----------------------------------------------------------------- the Gear & bearing tab
@dataclass(frozen=True)
class GearView:
    ready: bool  # a block's worth of record since the last change
    freqs: np.ndarray  # the spectrum (whole, or round the mesh), m/s²
    amplitude: np.ndarray
    mesh: tuple[float, ...]  # Hz: the mesh's harmonics
    side_f: np.ndarray  # round the mesh: its sidebands' frequencies and amplitudes
    side_a: np.ndarray
    quefrency: np.ndarray  # the cepstrum (s), empty unless asked
    cepstrum: np.ndarray
    rahmonics: tuple[float, ...]  # s: 1/the shaft's speed and its multiples
    mesh_period: float  # s: 1/the mesh
    env_f: np.ndarray  # the envelope's spectrum, m/s²
    env_a: np.ndarray
    defect_lines: tuple[float, ...]  # Hz: the defect's frequency and its harmonics (none without one)
    env_side_f: np.ndarray  # and its sidebands
    env_side_a: np.ndarray
    kurtosis: float
    note: str


def gear_bearing(live: LiveMachine, band: tuple[float, float], view: int) -> GearView:
    """The tab's panels from the record since the last change: `view` 0 the whole spectrum, 1 round the mesh, 2
    the cepstrum (`diagnostics_trials.VIEWS`)."""
    speed = live.rpm / 60.0
    c = live.casing
    mesh = tuple(h * c.teeth * speed for h in (1, 2, 3))
    empty = np.zeros(0)
    _t, x = live.recent()
    if x.size < dg.BLOCK or speed <= 0:
        need = dg.BLOCK / FS
        have = x.size / FS
        note = (
            "Start it: the spectra build from the accelerometer's record."
            if speed <= 0
            else f"Filling: {fixed(have, 2)} of {fixed(need, 2)} s since the last change."
        )
        return GearView(
            False,
            empty,
            empty,
            mesh,
            empty,
            empty,
            empty,
            empty,
            (),
            0.0,
            empty,
            empty,
            (),
            empty,
            empty,
            math.nan,
            note,
        )
    sp = dg.amplitude_spectrum(x, FS)
    keep = sp.freqs <= TOP_HZ
    freqs, amp = sp.freqs[keep], sp.amplitude[keep]
    side_f, side_a = empty, empty
    if view == 1:
        k, a = dg.sidebands(sp.freqs, sp.amplitude, mesh[0], speed, SIDEBANDS)
        side_f, side_a = mesh[0] + k * speed, a
        near = np.abs(freqs - mesh[0]) <= (SIDEBANDS + 1.5) * speed
        freqs, amp = freqs[near], amp[near]
    q = cep = empty
    rahmonics: tuple[float, ...] = ()
    if view == 2:
        q, cep = dg.cepstrum(x, FS)
        keep = (q > 1e-3) & (q <= CEPSTRUM_TOP_S)
        q, cep = q[keep], cep[keep]
        rahmonics = tuple(k / speed for k in range(1, 4) if k / speed <= CEPSTRUM_TOP_S)
    env = dg.envelope_spectrum(x, FS, band)
    keep = (env.freqs > 0) & (env.freqs <= ENVELOPE_TOP_HZ)
    env_f, env_a = env.freqs[keep], env.amplitude[keep]
    defect = c.defect_ratio() * speed
    lines = tuple(h * defect for h in range(1, 5) if h * defect <= ENVELOPE_TOP_HZ) if defect else ()
    es_f, es_a = empty, empty
    fm = c.modulation_ratio() * speed
    if defect and fm:
        k, a = dg.sidebands(env.freqs, env.amplitude, defect, fm, 1)
        es_f, es_a = defect + k * fm, a
    kurt, band_kurt = live.kurtosis(), live.kurtosis(band)
    seconds = x.size / FS
    note = (
        f"From the last {fixed(seconds, 1)} s. Kurtosis {fixed(kurt, 1)} over the whole record and {fixed(band_kurt, 1)} "
        f"in the band (3 for noise). The mesh at {number(mesh[0], 5)} Hz."
    )
    if defect:
        name = {BearingFault.OUTER: "BPFO", BearingFault.INNER: "BPFI", BearingFault.BALL: "2 × BSF"}[c.bearing_fault]
        found = dg.line_amplitude(env.freqs, env.amplitude, defect)
        note += f" {name} = {number(defect, 4)} Hz: the envelope reads {number(found, 2)} m/s² there."
    return GearView(
        True,
        freqs,
        amp,
        mesh,
        side_f,
        side_a,
        q,
        cep,
        rahmonics,
        1.0 / mesh[0],
        env_f,
        env_a,
        lines,
        es_f,
        es_a,
        kurt,
        note,
    )


# ----------------------------------------------------------------- the Shaft tab
@dataclass(frozen=True)
class ShaftView:
    orbit_x: np.ndarray  # µm: the probes at the disk over the last `orbit_seconds`, about where it hangs
    orbit_y: np.ndarray
    # the 1X vector (µm, its x probe's: amplitude and phase lag), a revolution a point
    trend_re: np.ndarray
    trend_im: np.ndarray
    rpm: np.ndarray  # the 1X, 2X and 3X (µm, the y probe's) against the speed, since the shaft last changed
    orders: tuple[np.ndarray, np.ndarray, np.ndarray]
    note: str


def orbit_seconds(rpm: float) -> float:
    """s of the probes' record the orbit shows at `rpm`: `ORBIT_REVS` turns, between `ORBIT_S` and `ORBIT_MAX_S`."""
    if rpm <= 0.0:
        return ORBIT_MAX_S
    return min(max(ORBIT_REVS * 60.0 / rpm, ORBIT_S), ORBIT_MAX_S)


def shaft(live: LiveMachine) -> ShaftView:
    _t, x, y = live.orbit(orbit_seconds(live.rpm))
    _, _, v = live.trend("x")
    sweep = live.sweeps[-1].sweep
    w = np.array(sweep.speed) * RPM
    orders = tuple(np.abs(sweep.trace(DISK, "y", order)[1]) * 1e6 if len(sweep) else np.zeros(0) for order in (1, 2, 3))
    note = "Start it: the probes read the shaft as it turns."
    if v.size:
        lag = -math.degrees(float(np.angle(v[-1])))
        note = (
            f"1X at the disk {number(abs(v[-1]) * 1e6, 3)} µm, lagging the mark by {fixed(lag % 360.0, 0)}°, "
            f"over {len(v)} revolutions since the shaft last changed."
        )
    return ShaftView(x * 1e6, y * 1e6, v.real * 1e6, v.imag * 1e6, w, (orders[0], orders[1], orders[2]), note)


def readout(live: LiveMachine) -> str:
    """The speed, a run-up under way, and a trip."""
    if live.tripped:
        return (
            f"Tripped at {number(live.rpm, 4)} rpm: the disk's whirl grew past {fmt(live.trip or 0.0, 'm')}, and "
            "the protection stopped the run. Start runs it again from rest."
        )
    speed = f"{number(live.rpm, 4)} rpm ({number(live.rpm / 60.0, 4)} Hz)"
    if abs(live.set_rpm - live.rpm) > 0.5:
        verb = "running up" if live.run_from > 0 and live.t > live.run_from else "heading"
        speed += f", {verb} to {number(live.set_rpm, 4)}"
    return speed + "."


__all__ = [
    "BodyView",
    "GearView",
    "MapImage",
    "RunUpView",
    "ShaftView",
    "StripView",
    "body",
    "gear_bearing",
    "readout",
    "run_up",
    "shaft",
    "strip",
]
