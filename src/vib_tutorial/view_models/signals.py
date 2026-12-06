"""Signals & spectra's view model (#478 Phase 4): its state, and what each panel shows, without Qt.

The page's state is a `SignalsState` (its trials, `practice_state()` and `load_setup` all use one): the body (m, k,
c), the accelerometer on it (its mass, resonance and damping), the force (the shaker's two tones, chirp or random
force; the hammer's force and tip, and whether it strikes as each block starts), the acquisition (the rate, the
anti-alias filter, the measurement noise, the block, its window, the overlap, the averages, the channel), how the
spectrum is scaled, the close-up, the tab, and how a trial sets it going (`start`). The page runs it live
(`live_signals.LiveSignals`), and each panel has a function here:

- `info(state)`: the body's f<sub>n</sub> and ζ, the accelerometer's mass on it, under its boxes.
- `acquisition_note(state)`: the block's length, the lines' spacing, Nyquist, the good band and the record.
- `time_view(live, state)`: the block filling now: the analog signal the sampler sees, the samples falling on it,
  the window drawn over the block, the hammer's blows (or the last 64 samples close up).
- `spectrum_view(live, state)`: the analyzer's average against the truth: each tone's true amplitude where it
  should show (folded if it's above Nyquist), the random force's or a blow's true spectrum through the body, the
  measurement noise's expected level, the band past f<sub>s</sub>/2.56 the filter cuts.
- `readout(live, state)`: what acts on the body now, and how far the average has come.
- `windows_view(state)`, `spectrogram_view(live, state)`, `sensor_view(state)`: the tabs.

Working on it: Qt-free (the package's docstring); `tests/test_view_models.py` checks the panels,
`tests/test_readiness.py` that they're plain data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from ..core.practice import Prediction
from ..core.signals import (
    FILTER_RATIO,
    WINDOWS,
    Window,
    apparent,
    base_excited,
    kernel,
    mass_loaded,
    nearest_line_reading,
    usable_band,
    window,
    window_props,
)
from .free_body import ArrowScale, FreeBody, arrow
from .live_signals import (
    Acquisition,
    Body,
    Channel,
    Drive,
    Excitation,
    LiveSignals,
    Sensor,
    accelerances,
    blow_spectrum,
    random_psd,
)
from .plot import Curve
from .text import fixed, fmt
from .text import number as sig

TWO_PI = 2.0 * math.pi
BLOCKS = tuple(2**k for k in range(6, 15))  # 64 … 16384 samples
DRIVES = tuple(Drive)
CHANNELS = tuple(Channel)
TAB_WINDOWS, TAB_SPECTROGRAM, TAB_SENSORS = range(3)
CLOSE_UP = 64  # samples the close-up shows
WINDOW_POINTS = 512  # most points the window's outline is drawn with
SYMBOLS_UP_TO = 2048  # samples in a block drawn as dots (more: a line)
SPAN = 12.0  # lines either side drawn on the Windows tab
SENSOR_RATIOS = np.geomspace(0.01, 100.0, 1200)
TRUTH_POINTS = 1500  # a true spectrum's points up to Nyquist
SPECTROGRAM_DB = 60.0  # the color spans this far below the strongest


class Scale(Enum):
    AMPLITUDE = "Peak amplitude"
    PSD = "PSD"


class Start(Enum):
    """How a trial sets it going: the tones as they'd be after running for ever, or from rest."""

    SETTLED = "settled"
    RUN = "run"


SCALES = tuple(Scale)


@dataclass(frozen=True)
class SignalsState:
    name: str
    note: str
    mass: float = 1.0
    stiffness: float = 35_530.6  # 30 Hz with 1 kg
    damping: float = 7.54  # ζ = 2 %
    sensor_mass: float = 0.01  # kg: the accelerometer, its case and mounting
    sensor_hz: float = 30_000.0
    sensor_zeta: float = 0.01
    drive: Drive = Drive.TONES
    f1: float = 50.0
    force1: float = 1.0
    f2: float = 120.0
    force2: float = 0.1
    sweep: float = 4.0
    random: float = 1.0
    hammer: float = 100.0
    tip: float = 0.001
    auto_hit: bool = False
    fs: float = 1024.0
    filtered: bool = True
    noise: float = 0.0
    block: int = 1024
    window: Window = Window.HANN
    overlap: float = 50.0  # %
    averages: int = 1
    channel: Channel = Channel.ACCELERATION
    scale: Scale = Scale.AMPLITUDE
    zoom: bool = False
    tab: int = TAB_WINDOWS
    start: Start | None = None  # how a trial sets it going; None: at rest, waiting for Start
    predict: Prediction | None = None  # asked once the reader has played (Things to try)


def body(s: SignalsState) -> Body:
    return Body(s.mass, s.stiffness, s.damping)


def sensor(s: SignalsState) -> Sensor:
    return Sensor(s.sensor_mass, s.sensor_hz, s.sensor_zeta)


def excitation(s: SignalsState) -> Excitation:
    return Excitation(s.drive, s.f1, s.force1, s.f2, s.force2, s.sweep, s.random, s.hammer, s.tip, s.auto_hit)


def acquisition(s: SignalsState) -> Acquisition:
    return Acquisition(s.fs, s.filtered, s.noise, s.block, s.window, s.overlap / 100.0, s.averages, s.channel)


def live(s: SignalsState) -> LiveSignals:
    """A run of the state from rest (settled, if it says so)."""
    run = LiveSignals(body(s), sensor(s), excitation(s), acquisition(s))
    if s.start is Start.SETTLED:
        run.settle()
    return run


def configure(run: LiveSignals, s: SignalsState) -> None:
    """The run changed to the state as it runs (`LiveSignals`' rules)."""
    run.set_body(body(s))
    run.set_sensor(sensor(s))
    run.set_excitation(excitation(s))
    run.set_acquisition(acquisition(s))


def natural_hz(s: SignalsState, loaded: bool = True) -> float:
    """The body's natural frequency, with the accelerometer's mass on it (`loaded`) or without."""
    bare = math.sqrt(s.stiffness / s.mass) / TWO_PI
    return mass_loaded(bare, s.mass, s.sensor_mass) if loaded else bare


def zeta(s: SignalsState) -> float:
    return s.damping / (2.0 * math.sqrt(s.stiffness * (s.mass + s.sensor_mass)))


def info(s: SignalsState) -> str:
    bare, on = natural_hz(s, False), natural_hz(s)
    return (
        f"f<sub>n</sub> = {sig(on, 4)} Hz with the accelerometer's {_grams(s.sensor_mass)} on it ({sig(bare, 4)} Hz "
        f"without), ζ = {sig(zeta(s))}."
    )


def _minus(text: str) -> str:
    """A printed number's sign as a minus, not a hyphen."""
    return text.replace("-", "−")


def _db(level: float) -> str:
    """A level in dB to two places, signed (0.00 when it rounds to it)."""
    return "0.00" if abs(level) < 0.005 else _minus(f"{'+' if level > 0 else ''}{fixed(level, 2)}")


def _grams(kg: float) -> str:
    return f"{sig(1000 * kg)} g" if kg < 1 else f"{sig(kg)} kg"


def acquisition_note(s: SignalsState) -> str:
    step = max(1, round(s.block * (1 - s.overlap / 100)))
    record = s.block + (s.averages - 1) * step
    good = f"; good to f<sub>s</sub>/2.56 = {fmt(s.fs / FILTER_RATIO, 'Hz')}" if s.filtered else ""
    return (
        f"Block T = {fmt(s.block / s.fs, 's')}, lines Δf = {fmt(s.fs / s.block, 'Hz')} apart up to Nyquist, "
        f"{fmt(s.fs / 2, 'Hz')}{good}. {s.averages} average{'s' if s.averages > 1 else ''}: a record of "
        f"{fmt(record / s.fs, 's')}."
    )


# ------------------------------------------------------------------ the block filling


@dataclass(frozen=True)
class TimeView:
    analog: Curve  # what the sampler sees, between the samples
    samples: Curve
    dots: bool  # the samples drawn as dots (not too many of them)
    upper: Curve  # the window over the block, scaled to its largest sample so far
    lower: Curve
    blows: Curve  # the hammer's blows within the span, at 0
    span: tuple[float, float]  # the time axis
    peak: float  # the largest |value| shown (the y axis fits it)
    label: str  # the y axis
    units: str


def _analog_column(s: SignalsState) -> int:
    acc = s.channel is Channel.ACCELERATION
    return (4 if acc else 5) if s.filtered else (2 if acc else 3)


def time_view(run: LiveSignals, s: SignalsState) -> TimeView:
    ft, fx = run.filling()
    n, fs = s.block, s.fs
    t0 = float(ft[0]) if ft.size else run.next_sample()
    if s.zoom:
        hi = max(run.t, t0 + (CLOSE_UP - 1) / fs)
        lo = hi - (CLOSE_UP - 1) / fs
    else:
        lo, hi = t0, t0 + (n - 1) / fs
    tt, ty = run.trace.window(max(run.t - lo, 0.0) + 1e-9)
    keep = tt >= lo - 1e-12
    analog = Curve(tt[keep], ty[keep, _analog_column(s)])
    shown = (ft >= lo - 1e-12) & (ft <= hi + 1e-12)
    samples = Curve(ft[shown], fx[shown])
    top = float(np.max(np.abs(fx))) if fx.size else 0.0
    peak = max(top, float(np.max(np.abs(analog.y))) if analog.y.size else 0.0)
    every = max(1, n // WINDOW_POINTS)
    k = np.arange(0, n, every)
    w = window(s.window, n)[k] * (top or peak or 1.0)
    wt = t0 + k / fs
    if s.zoom:  # a few samples close up: the block's window would be a flat line across them
        w, wt = np.empty(0), np.empty(0)
    blows = np.array([b for b in run.blows if lo <= b <= hi])
    acc = s.channel is Channel.ACCELERATION
    return TimeView(
        analog,
        samples,
        s.zoom or n <= SYMBOLS_UP_TO,
        Curve(wt, w),
        Curve(wt, -w),
        Curve(blows, np.zeros(blows.size)),
        (lo, hi),
        peak,
        "Acceleration" if acc else "Force",
        "m/s²" if acc else "N",
    )


# ------------------------------------------------------------------ the spectrum


@dataclass(frozen=True)
class SpectrumView:
    spectrum: Curve  # the analyzer's average (empty before its first block)
    tones: Curve  # each tone's true value where it should show
    truth: Curve  # the random force's or a blow's true spectrum through the body
    noise: Curve  # the measurement noise's expected level
    band: tuple[float, float] | None  # past f_s/2.56: what the filter cuts (None: no filter)
    nyquist: float
    y_range: tuple[float, float]  # log10
    label: str
    units: str
    note: str


def _psd(s: SignalsState) -> bool:
    return s.scale is Scale.PSD


def _as_amplitude(psd: np.ndarray, s: SignalsState) -> np.ndarray:
    """The peak amplitude a line reads of a density `psd` (its expected level): √(2 G B), B the window's noise
    bandwidth, ENBW Δf."""
    enbw = window_props(s.window, s.block).enbw
    return np.sqrt(2.0 * psd * enbw * s.fs / s.block)


def _truth(run: LiveSignals, s: SignalsState) -> Curve:
    """The random force's (or a triggered blow's) true spectrum, through the body for the acceleration."""
    nyquist = s.fs / 2
    fn, width = natural_hz(s), 2 * zeta(s) * natural_hz(s)  # dense across the mode's peak, however narrow
    near = np.linspace(fn - 20 * width, fn + 20 * width, 401)
    hz = np.union1d(np.linspace(0.0, nyquist, TRUTH_POINTS), near[(near > 0) & (near < nyquist)])
    acc = s.channel is Channel.ACCELERATION
    through = np.abs(accelerances(run.body, run.sensor, hz)) if acc else np.ones(hz.size)
    if s.drive is Drive.NOISE and s.random > 0:
        psd = through**2 * random_psd(s.random, hz)
        return Curve(hz, psd if _psd(s) else _as_amplitude(psd, s))
    if s.auto_hit and s.overlap == 0 and not _psd(s):
        # a blow at each block's start, the motion dying away inside it: a line reads 2 f_s |X(f)| / N
        amp = 2.0 * s.fs * through * np.abs(blow_spectrum(s.hammer, s.tip, hz)) / s.block
        return Curve(hz, amp)
    return Curve.empty()


def spectrum_view(run: LiveSignals, s: SignalsState) -> SpectrumView:
    psd = _psd(s)
    acc = s.channel is Channel.ACCELERATION
    unit = "m/s²" if acc else "N"
    nyquist = s.fs / 2
    spec = run.spectrum()
    props = window_props(s.window, s.block)
    df = s.fs / s.block
    values = (spec.psd if psd else spec.amplitude) if spec is not None else np.empty(0)
    curve = Curve(spec.freqs, np.maximum(values, 1e-300)) if spec is not None else Curve.empty()

    texts = []
    tx, ty = [], []
    for tone in run.tone_truth():
        a = tone.acceleration if acc else tone.force
        shown = apparent(tone.hz, s.fs)
        tx.append(shown)
        ty.append(a * a / 2 / (props.enbw * df) if psd else a)
        where = fmt(tone.hz, "Hz") + (f", shown at {fmt(shown, 'Hz')}" if abs(shown - tone.hz) > 1e-9 else "")
        if spec is None:
            texts.append(f"{where}: truly {sig(a, 4)} {unit}")
        elif psd:
            texts.append(f"{where}: its power {sig(a * a / 2)} ({unit})² spread over {sig(props.enbw)} lines")
        else:
            at, reads = nearest_line_reading(spec, shown)
            off = 20 * math.log10(reads / a) if a > 0 and reads > 0 else 0.0
            texts.append(f"{where}: truly {sig(a, 4)}, reads {sig(reads, 4)} at {fmt(at, 'Hz')} ({_db(off)} dB)")
    noise = Curve.empty()
    if acc and s.noise > 0:
        level = s.noise**2 / nyquist if psd else 2 * s.noise * math.sqrt(props.enbw / s.block)
        noise = Curve(np.array([0.0, nyquist]), np.array([level, level]))
    truth = _truth(run, s)
    if spec is not None:
        area = float(np.sum(spec.psd) * spec.df)
        texts.append(f"the PSD's area, the mean square, {sig(area, 4)} ({unit})²")
    note = "; ".join(texts)
    note = (note[0].upper() + note[1:] + ".") if note else "No tones: the spectrum's truth is drawn dashed."
    if spec is None:
        note = "Start it: the spectrum shows once the first block is full. " + note

    tops = [float(np.max(values))] if values.size else []
    tops += [max(ty)] if ty else []
    tops += [float(np.max(truth.y))] if truth.y.size else []
    tops += [float(noise.y[0])] if noise.y.size else []
    top = max(tops) if tops and max(tops) > 0 else 1.0
    positive = values[values > 0]
    low = float(np.min(positive)) if positive.size else top * 1e-4
    bottom = max(low, top * 1e-7)
    return SpectrumView(
        curve,
        Curve(np.array(tx), np.array(ty)),
        truth,
        noise,
        (s.fs / FILTER_RATIO, nyquist) if s.filtered else None,
        nyquist,
        (math.log10(bottom) - 0.3, math.log10(top) + 0.5),
        "PSD" if psd else "Amplitude",
        f"({unit})²/Hz" if psd else unit,
        note,
    )


def free_body(run: LiveSignals, scale: ArrowScale | None = None) -> FreeBody:
    """The forces on the body now: its spring's, its damper's, the force on it (the shaker's and the hammer's)
    and the accelerometer's, which pushes back as it's carried along (m<sub>s</sub> times its acceleration)."""
    y, v, w, u = (float(q) for q in run.x[:4])
    b, sn = run.body, run.sensor
    drive = float(run.trace.y[run.trace.size - 1, 3]) if run.trace.size else 0.0
    arrows = [
        arrow("spring", "kx", -b.stiffness * y, "energy.potential"),
        arrow("damper", "cẋ", -b.damping * v, "energy.dissipated"),
        arrow("drive", "f", drive, "force"),
        arrow("sensor", "sensor", sn.stiffness * (w - y) + sn.damping * (u - v), "muted"),
    ]
    total = math.fsum(a.value for a in arrows)
    net = arrow("net", "mẍ", total, "strong")
    largest = max(abs(a.value) for a in (*arrows, net))
    k = scale.update(run.t, largest) if scale is not None else (1.0 / largest if largest > 0 else 0.0)
    return FreeBody(tuple(arrows), net, k)


def readout(run: LiveSignals, s: SignalsState) -> str:
    """What acts on the body, and how far the average has come."""
    e = run.excitation
    if e.drive is Drive.TONES:
        tones = [f"{fmt(f, 'N')} at {fmt(hz, 'Hz')}" for hz, f in ((e.f1, e.force1), (e.f2, e.force2)) if f > 0]
        acting = "two tones, " + " and ".join(tones) if len(tones) == 2 else ("a tone, " + tones[0] if tones else "")
    elif e.drive is Drive.CHIRP:
        acting = f"a chirp of {fmt(e.force1, 'N')}, {fmt(e.f1, 'Hz')} to {fmt(e.f2, 'Hz')} every {fmt(e.sweep, 's')}"
    elif e.drive is Drive.NOISE:
        acting = f"a random force of RMS {fmt(e.random, 'N')}"
    else:
        acting = ""
    hammer = f"the hammer ({fmt(e.hammer, 'N')} over {fmt(e.tip, 's')})"
    if e.auto_hit:
        acting = (acting + "; " if acting else "") + hammer + " at each block's start"
    parts = [f"Acting: {acting}." if acting else f"Nothing acting: tap the mass, or Hit, for {hammer}."]
    have = run.averaged
    ft, _ = run.filling()
    left = (s.block - ft.size) / s.fs
    if have == 0:
        parts.append(f"The first block is {sig(100 * ft.size / s.block, 2)} % full ({fmt(left, 's')} to go).")
    else:
        if s.averages == 1:
            done = "Each block shown as it fills, not averaged"
        elif have < s.averages:
            done = f"{have} blocks averaged of {s.averages}" if have > 1 else f"1 block averaged of {s.averages}"
        else:
            done = f"The last {s.averages} blocks averaged"
        parts.append(f"{done}; the next in {fmt(left, 's')}.")
    return " ".join(parts)


# ------------------------------------------------------------------ the tabs


@dataclass(frozen=True)
class WindowsView:
    kernels: tuple[Curve, ...]  # each window's spectrum about a line, dB against the offset in lines
    shapes: tuple[Curve, ...]  # each window across the block
    current: int  # the one in use
    note: str


def windows_view(s: SignalsState) -> WindowsView:
    kernels, shapes = [], []
    u = np.linspace(0.0, 1.0, 257)
    for w in WINDOWS:
        bins, level = kernel(w, SPAN)
        kernels.append(Curve(bins, np.maximum(level, -140.0)))
        shapes.append(Curve(u, window(w, 257) if w is not Window.RECTANGULAR else np.ones(257)))
    p = window_props(s.window, s.block)
    note = (
        f"{s.window.value}: main lobe {fixed(p.main_lobe, 0)} lines each side, highest sidelobe "
        f"{_minus(fixed(p.sidelobe_db, 0))} dB, scalloping loss {_minus(fixed(p.scalloping_db, 2))} dB, noise bandwidth "
        f"{fixed(p.enbw, 2)} lines ({fmt(p.enbw * s.fs / s.block, 'Hz')} here)."
    )
    return WindowsView(tuple(kernels), tuple(shapes), WINDOWS.index(s.window), note)


@dataclass(frozen=True)
class SpectrogramView:
    image: np.ndarray  # rows: lines (frequency), columns: blocks (time), 0 … 1 over SPECTROGRAM_DB
    rect: tuple[float, float, float, float]  # x, y, width, height in s and Hz (empty: width 0)
    nyquist: float
    note: str


def spectrogram_view(run: LiveSignals, s: SignalsState) -> SpectrogramView:
    times, freqs, amp = run.spectrogram()
    nyquist = s.fs / 2
    if times.size < 2:
        return SpectrogramView(
            np.zeros((0, 0)), (0.0, 0.0, 0.0, 0.0), nyquist, "Each block lands here as it fills: run it a while."
        )
    with np.errstate(divide="ignore"):
        level = 20 * np.log10(np.maximum(amp, 1e-12))
    top = float(np.max(level))
    image = np.clip((level.T - (top - SPECTROGRAM_DB)) / SPECTROGRAM_DB, 0.0, 1.0)
    dt = float(times[1] - times[0])
    df = s.fs / s.block
    note = (
        f"{times.size} blocks of {fmt(s.block / s.fs, 's')}, {fmt(dt, 's')} apart, lines {fmt(df, 'Hz')} apart; "
        f"the color spans {sig(SPECTROGRAM_DB)} dB below the strongest. Δf Δt = {sig(df * s.block / s.fs)}."
    )
    return SpectrogramView(
        image, (float(times[0]) - dt / 2, 0.0, dt * times.size, float(freqs[-1]) + df), nyquist, note
    )


@dataclass(frozen=True)
class SensorView:
    accelerometer: Curve  # reading over truth against f/f_n (the sensor's)
    seismometer: Curve
    lag: Curve  # the accelerometer's lag, degrees
    tones: Curve  # where the tones sit on the accelerometer's curve
    note: str


def sensor_view(s: SignalsState) -> SensorView:
    acc, seis, lag = base_excited(SENSOR_RATIOS, s.sensor_zeta)
    rs = np.array([f / s.sensor_hz for f, a in ((s.f1, s.force1), (s.f2, s.force2)) if a > 0])
    on_tones = base_excited(rs, s.sensor_zeta)[0] if s.drive is Drive.TONES and rs.size else np.empty(0)
    up, down = usable_band(s.sensor_zeta), usable_band(s.sensor_zeta, accelerometer=False)
    bare, on = natural_hz(s, False), natural_hz(s)
    note = (
        f"Within ±5 %: as an accelerometer up to r = {sig(up)} ({fmt(up * s.sensor_hz, 'Hz')}); as a seismometer "
        f"from r = {sig(down)} ({fmt(down * s.sensor_hz, 'Hz')}) up. Its {_grams(s.sensor_mass)} on the "
        f"{_grams(s.mass)} body moves its mode from {sig(bare, 4)} Hz to {sig(on, 4)} Hz "
        f"({_minus(sig(100 * (on / bare - 1), 2, plus=True))} %)."
    )
    return SensorView(
        Curve(SENSOR_RATIOS, acc),
        Curve(SENSOR_RATIOS, seis),
        Curve(SENSOR_RATIOS, lag),
        Curve(rs if on_tones.size else np.empty(0), on_tones),
        note,
    )
