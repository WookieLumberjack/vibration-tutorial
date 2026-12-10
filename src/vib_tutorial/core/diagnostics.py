"""Machinery diagnostics: order tracking under a run-up, gear-mesh sidebands, bearing defects by envelope
analysis, and the cepstrum.

The *Machinery diagnostics* page's casing: an accelerometer on a gearbox's casing, its signal synthesized as
the live machine's shaft turns (`view_models/live_machine.py` runs it).

- The casing (`Casing`, `CasingStepper`): the pinion's mesh (`teeth` × the shaft's speed, three harmonics),
  modulated by a gear fault (`GearFault`: an eccentric pinion modulates it once a turn, a cracked tooth gives a
  short kick once a turn); a rolling bearing's defect (`BearingFault`), an impact each time a ball meets it, at
  the `Bearing`'s defect frequencies, each ringing the casing's resonance (impulse invariance: a sample-aligned
  impulse through the two-pole filter is the resonance's exact response), the spacing jittered by the balls'
  slip, the impacts' size modulated by the load zone for an inner-race or ball defect; the shaft's 1X and 2X on
  the casing's low mode (the exact FOH update, `foh_discretize`, as a transfer function through `lfilter`, its
  state carried from feed to feed); then white noise. It is sampled from the shaft's own angle and speed
  (`hermite_angle`, exact while the speed ramps linearly); a hammer's `knock` rings both modes. `Decimator`
  low-passes the record and keeps it at RUN_FS for the run-up's maps.
- `order_map` resamples a run-up's record at equal angles (computed order tracking: a cubic spline of the record
  at the angles' times) and takes each block's spectrum, so an order stays on one line (`PER_REV` samples a
  turn, past the mesh at order 27, so it never aliases into the orders); `frequency_map` is the plain
  short-time spectrum against the speed, where it fans out.
- `envelope_spectrum`: band-pass round the resonance, the Hilbert envelope, its spectrum: the impacts' rate shows
  up there though it is buried in the plain spectrum. `cepstrum`: the inverse transform of the log power
  spectrum, where a family of lines spaced Δf becomes one peak at quefrency 1/Δf.

Working on it
-------------
A synthesized gearbox: a sample-aligned impulse through `ring_filter` is the resonance's exact response; the
casing's low mode is the FOH update as a transfer function through `lfilter` (`mode_filter`); `order_map` resamples by a
cubic spline at equal angles, its blocks equal in angle, so the page shows the block nearest each of equally
spaced speeds.
`CasingStepper.feed` keeps every filter's state and the impacts' count between feeds, so a record is one run
whatever the chunks; `tests/test_live_machine.py` checks it, the lines against `Casing.steady` and the mesh's
sizes, and a run-up's tracked orders; `tests/test_diagnostics.py` the filters, the spectra and the order map.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass

import numpy as np
import scipy.interpolate
import scipy.signal
import scipy.stats

from .foh import foh_discretize
from .signals import Window, spectrum

TWO_PI = 2.0 * math.pi
FS = 20480.0  # Hz, the accelerometer's sample rate
BLOCK = 8192  # the spectra's block (2.5 Hz lines at FS)
MESH_HARMONICS = (1.0, 0.4, 0.15)  # m/s², the mesh's harmonics
RUN_FS = 2048.0  # Hz, the run-up's sample rate
PER_REV = 64  # samples per revolution after resampling (orders up to 32, past the mesh at 27)
REVS = 8  # revolutions per order block (1/8-order lines)


class GearFault(enum.Enum):
    NONE = "None"
    ECCENTRIC = "Eccentric pinion"
    CRACK = "Cracked tooth"


class BearingFault(enum.Enum):
    NONE = "None"
    OUTER = "Outer race"
    INNER = "Inner race"
    BALL = "Ball"


@dataclass(frozen=True)
class Bearing:
    """A ball bearing's geometry (the defaults: a 6205, 9 balls)."""

    balls: int = 9
    ball: float = 7.94e-3  # m, the balls' diameter
    pitch: float = 39.04e-3  # m, the pitch circle's
    contact_deg: float = 0.0

    def frequencies(self, shaft_hz: float) -> dict[str, float]:
        """The defect frequencies with the inner race turning at `shaft_hz` and the outer one still: FTF (the
        cage), BPFO and BPFI (a ball over a point on the outer or inner race), BSF (a ball's spin: a point on it
        meets a race once a spin)."""
        r = self.ball / self.pitch * math.cos(math.radians(self.contact_deg))
        return {
            "FTF": shaft_hz / 2 * (1 - r),
            "BPFO": self.balls * shaft_hz / 2 * (1 - r),
            "BPFI": self.balls * shaft_hz / 2 * (1 + r),
            "BSF": self.pitch / (2 * self.ball) * shaft_hz * (1 - r * r),
        }


def gear_modulation(machine: Casing, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(amplitude factor, phase) of the mesh at the shaft's angles: once a turn for an eccentric pinion, a pulse
    a tooth wide for a cracked tooth (at θ = 0)."""
    s = machine.gear_severity
    if machine.gear is GearFault.ECCENTRIC:
        return 1 + s * np.cos(theta), 0.5 * s * np.sin(theta)
    if machine.gear is GearFault.CRACK:
        width = 0.5 * TWO_PI / machine.teeth
        wrapped = (theta + math.pi) % TWO_PI - math.pi
        pulse = np.exp(-0.5 * (wrapped / width) ** 2)
        return 1 + 3 * s * pulse, s * pulse
    return np.ones_like(theta), np.zeros_like(theta)


def ring_filter(resonance: float, zeta: float, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """(b, a) of the resonance's impulse response e^{−ζωt} sin(ω_d t) sampled (impulse invariance), scaled so
    its largest sample is about 1."""
    wn = TWO_PI * resonance
    wd = wn * math.sqrt(1 - zeta * zeta)
    r = math.exp(-zeta * wn / fs)
    t_peak = math.atan(math.sqrt(1 - zeta * zeta) / zeta) / wd
    peak = math.exp(-zeta * wn * t_peak) * math.sin(wd * t_peak)
    return np.array([0.0, r * math.sin(wd / fs)]) / peak, np.array([1.0, -2 * r * math.cos(wd / fs), r * r])


def amplitude_spectrum(x: np.ndarray, fs: float, block: int = BLOCK):
    """Flat-top windowed, averaged with half overlap: a tone reads its amplitude wherever it falls between
    lines."""
    return spectrum(x, fs, block, Window.FLAT_TOP, 0.5)


def envelope(x: np.ndarray, fs: float, band: tuple[float, float]) -> np.ndarray:
    """The Hilbert envelope of x band-passed to `band` (Hz), its mean removed."""
    e = np.abs(scipy.signal.hilbert(band_pass(x, fs, band)))
    return e - e.mean()


def envelope_spectrum(x: np.ndarray, fs: float, band: tuple[float, float], block: int = BLOCK):
    return amplitude_spectrum(envelope(x, fs, band), fs, block)


def cepstrum(x: np.ndarray, fs: float, block: int = BLOCK) -> tuple[np.ndarray, np.ndarray]:
    """(quefrency in s, the real power cepstrum): the inverse FFT of the log of the averaged power spectrum."""
    psd = spectrum(x, fs, block, Window.HANN, 0.5).psd
    c = np.fft.irfft(np.log(np.maximum(psd, 1e-30)), block)
    half = block // 2
    return np.arange(half) / fs, c[:half]


def kurtosis(x: np.ndarray) -> float:
    """3 for Gaussian noise, 1.5 for a sine; impacts raise it."""
    return float(scipy.stats.kurtosis(x, fisher=False))


def band_pass(x: np.ndarray, fs: float, band: tuple[float, float]) -> np.ndarray:
    sos = scipy.signal.butter(4, band, "bandpass", fs=fs, output="sos")
    return scipy.signal.sosfiltfilt(sos, x)


def line_amplitude(freqs: np.ndarray, amplitude: np.ndarray, f: float) -> float:
    """The largest reading on the lines within one line of f (a tone between lines splits over two)."""
    df = freqs[1] - freqs[0]
    i = round(f / df)
    return float(amplitude[max(i - 1, 0) : i + 2].max())


def sidebands(
    freqs: np.ndarray, amplitude: np.ndarray, centre: float, spacing: float, count: int
) -> tuple[np.ndarray, np.ndarray]:
    """(the orders −count … count, each line's amplitude at center + k spacing)."""
    k = np.arange(-count, count + 1)
    return k, np.array([line_amplitude(freqs, amplitude, centre + j * spacing) for j in k])


# ------------------------------------------------------------- the run-up
def mode_filter(mode: float, zeta: float, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """(b, a): the casing's acceleration per unit force/mass, the exact FOH update (the force linear between
    samples) as a transfer function. With s' = A s + B u, y = C s + u, and v = s − Γ1 u:
    v_{k+1} = Φ v_k + (ΦΓ1 + Γ0) u_k, y_k = C v_k + (CΓ1 + 1) u_k."""
    wn = TWO_PI * mode
    A = np.array([[0.0, 1.0], [-wn * wn, -2 * zeta * wn]])
    B = np.array([[0.0], [1.0]])
    C = A[1:2]
    Phi, G0, G1 = foh_discretize(A, B, 1.0 / fs)
    b, a = scipy.signal.ss2tf(Phi, Phi @ G1 + G0, C, C @ G1 + 1.0)
    return b[0], a


@dataclass(frozen=True)
class RunRecord:
    t: np.ndarray
    x: np.ndarray
    theta: np.ndarray
    speed: np.ndarray
    fs: float


@dataclass(frozen=True)
class OrderMap:
    speed: np.ndarray  # Hz, each block's mean
    axis: np.ndarray  # orders (or Hz)
    amplitude: np.ndarray  # (blocks, lines), peak amplitude


def resample_by_angle(rec: RunRecord, per_rev: int = PER_REV) -> tuple[np.ndarray, np.ndarray]:
    """(angles, the record at them): equal steps of 2π/per_rev, the record's cubic spline at each angle's time
    (the angle is monotonic, so its time comes by interpolation)."""
    angles = np.arange(rec.theta[0], rec.theta[-1], TWO_PI / per_rev)
    times = np.interp(angles, rec.theta, rec.t)
    return angles, scipy.interpolate.CubicSpline(rec.t, rec.x)(times)


def order_map(rec: RunRecord, per_rev: int = PER_REV, revs: int = REVS) -> OrderMap:
    angles, y = resample_by_angle(rec, per_rev)
    block = per_rev * revs
    w = np.hanning(block)
    starts = np.arange(0, y.size - block + 1, block // 2)
    frames = np.stack([w * y[s : s + block] for s in starts])
    amp = 2 * np.abs(np.fft.rfft(frames, axis=1)) / w.sum()
    mid = np.interp(angles[starts + block // 2], rec.theta, rec.t)
    return OrderMap(np.interp(mid, rec.t, rec.speed), np.fft.rfftfreq(block, 1.0 / per_rev), amp)


def frequency_map(rec: RunRecord, block: int = 512) -> OrderMap:
    """The plain short-time spectrum (Hann, blocks of `block` samples, half overlap) against the speed."""
    w = np.hanning(block)
    starts = np.arange(0, rec.x.size - block + 1, block // 2)
    frames = np.stack([w * rec.x[s : s + block] for s in starts])
    amp = 2 * np.abs(np.fft.rfft(frames, axis=1)) / w.sum()
    return OrderMap(rec.speed[starts + block // 2], np.fft.rfftfreq(block, 1.0 / rec.fs), amp)


def order_track(m: OrderMap, order: float) -> np.ndarray:
    """Each block's amplitude of an order (on its line: a whole number of revolutions per block)."""
    j = round(order / (m.axis[1] - m.axis[0]))
    return m.amplitude[:, j]


# ------------------------------------------------------------- the live machine's casing
RATED = 29.95  # Hz: the speed the mesh's harmonics and the misalignment's 2X have their stated sizes at
KNOCK = 20.0  # m/s²: a hammer's knock on the casing, the resonance's peak response
KNOCK_MODE = 0.5  # and its push on the casing's low mode (per unit mass, over one sample)
RUN_CUTOFF = 400.0  # Hz: the run-up record's low-pass, before it's kept at RUN_FS
RUN_POLES = 8


@dataclass(frozen=True)
class Casing:
    """The live machine's gearbox casing, an accelerometer on it, and what shakes it as the shaft turns.

    The pinion's mesh (`teeth` a turn, three harmonics, their sizes at RATED, growing as the speed squared),
    modulated by a gear fault; a rolling bearing's defect, its impacts ringing the casing's resonance; the
    shaft's unbalance (∝ Ω²) and misalignment (2X, ∝ Ω²) on the casing's low mode; then noise."""

    teeth: int = 27
    gear: GearFault = GearFault.NONE
    gear_severity: float = 0.3
    bearing_fault: BearingFault = BearingFault.NONE
    impact: float = 3.0  # m/s², each impact's peak response
    bearing: Bearing = Bearing()
    resonance: float = 3000.0  # Hz, the casing's mode the impacts ring
    zeta: float = 0.05
    slip: float = 0.01  # the impacts' spacing scatters by this share
    noise: float = 0.2  # m/s² RMS
    mode: float = 40.0  # Hz, the casing's low mode, which the shaft's 1X and 2X drive
    mode_zeta: float = 0.03
    unbalance: float = 1e-5  # m: the 1X force per unit mass is this × Ω²
    misalignment: float = 0.1  # m/s²: the 2X force per unit mass at RATED

    def defect_ratio(self) -> float:
        """The impacts a turn of the shaft: BPFO, BPFI or twice BSF over the shaft's speed (0: no defect)."""
        f = self.bearing.frequencies(1.0)
        return {BearingFault.OUTER: f["BPFO"], BearingFault.INNER: f["BPFI"], BearingFault.BALL: 2 * f["BSF"]}.get(
            self.bearing_fault, 0.0
        )

    def modulation_ratio(self) -> float:
        """What swells and fades the impacts, a turn of the shaft: 1 for an inner race, FTF/1X for a ball."""
        return {BearingFault.INNER: 1.0, BearingFault.BALL: self.bearing.frequencies(1.0)["FTF"]}.get(
            self.bearing_fault, 0.0
        )

    def steady(self, order: int, speed: np.ndarray | float) -> np.ndarray:
        """The shaft's 1X or 2X acceleration amplitude on the casing, steady at each speed (Hz)."""
        f = np.asarray(speed, dtype=float)
        w, wn = TWO_PI * order * f, TWO_PI * self.mode
        force = self.unbalance * (TWO_PI * f) ** 2 if order == 1 else self.misalignment * (f / RATED) ** 2
        return force * w * w / np.abs(wn * wn - w * w + 2j * self.mode_zeta * wn * w)

    def mesh(self, speed: float) -> tuple[float, ...]:
        """The mesh's harmonics' sizes (m/s²) at `speed` (Hz)."""
        return tuple(a * (speed / RATED) ** 2 for a in MESH_HARMONICS)


@dataclass(frozen=True)
class CasingSamples:
    t: np.ndarray  # s
    x: np.ndarray  # m/s², the accelerometer
    theta: np.ndarray  # rad, the shaft's angle (unwrapped, from the keyphasor mark)
    speed: np.ndarray  # Hz
    impacts: np.ndarray  # s, the bearing defect's impacts in these samples


def hermite_angle(
    t: np.ndarray, phase: np.ndarray, omega: np.ndarray, at: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(θ, Ω, Ω') at the times `at`, from samples of the shaft's angle and speed (t, φ, Ω): the cubic Hermite
    curve through each interval's ends, exact while Ω is linear over it (the angle then quadratic)."""
    i = np.clip(np.searchsorted(t, at), 1, t.size - 1)
    t0, t1 = t[i - 1], t[i]
    h = t1 - t0
    u = (at - t0) / h
    w0, w1 = omega[i - 1], omega[i]
    h00, h10, h01, h11 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, -2 * u**3 + 3 * u**2, u**3 - u**2
    theta = h00 * phase[i - 1] + h10 * h * w0 + h01 * phase[i] + h11 * h * w1
    return theta, w0 + u * (w1 - w0), (w1 - w0) / h


class CasingStepper:
    """The casing's accelerometer, sampled at `fs` as the shaft turns (fed the shaft's angle and speed).

    Its low mode is the exact FOH update (`mode_filter`) and the resonance's ring the impulse-invariant one
    (`ring_filter`, exact for impulses): each a recursive filter whose state carries over from feed to feed,
    so the record is one continuous run whatever the chunks. An impact comes each time the defect's count, the
    defect ratio × the turns, passes the next (spaced by 1 ± the slip), aligned to the nearest sample."""

    def __init__(self, casing: Casing, fs: float = FS, seed: int = 1) -> None:
        self.fs = fs
        self.rng = np.random.default_rng(seed)
        self.casing = casing
        self._j = 1  # the next sample's index (sample 0 is the start, at rest)
        self._last = (0.0, 0.0, 0.0)  # the last shaft sample fed: t, φ, Ω
        self._mode = mode_filter(casing.mode, casing.mode_zeta, fs)
        self._ring = ring_filter(casing.resonance, casing.zeta, fs)
        self._mode_z = np.zeros(2)
        self._ring_z = np.zeros(2)
        self._knock = 0.0
        self._next = self.rng.uniform(0.0, 1.0)  # the defect's count at the next impact

    def set_casing(self, casing: Casing, theta: float) -> None:
        """A live change: the filters keep their state (a new resonance rings on from it); a new defect starts
        its impacts afresh from the shaft's angle `theta` now."""
        old, self.casing = self.casing, casing
        if (casing.mode, casing.mode_zeta) != (old.mode, old.mode_zeta):
            self._mode = mode_filter(casing.mode, casing.mode_zeta, self.fs)
        if (casing.resonance, casing.zeta) != (old.resonance, old.zeta):
            self._ring = ring_filter(casing.resonance, casing.zeta, self.fs)
        if casing.defect_ratio() != old.defect_ratio():
            self._next = casing.defect_ratio() * theta / TWO_PI + self.rng.uniform(0.0, 1.0)

    def knock(self, size: float = KNOCK) -> None:
        """A hammer's knock on the casing at the next sample: it rings the resonance and the low mode."""
        self._knock += size

    def feed(self, t: np.ndarray, phase: np.ndarray, omega: np.ndarray) -> CasingSamples:
        """The samples up to the last shaft sample's time, from the shaft's angle and speed (rad/s) at the times
        t; the first feed starts from rest at t = 0."""
        t0, p0, w0 = self._last
        ts, ps, ws = np.r_[t0, t], np.r_[p0, phase], np.r_[w0, omega]
        self._last = (float(t[-1]), float(phase[-1]), float(omega[-1])) if t.size else self._last
        n = math.floor(ts[-1] * self.fs + 1e-9) - self._j + 1
        if n <= 0 or ts.size < 2:
            return CasingSamples(*(np.empty(0) for _ in range(5)))
        at = (self._j + np.arange(n)) / self.fs
        self._j += n
        theta, w, alpha = hermite_angle(ts, ps, ws, at)
        c = self.casing
        speed = w / TWO_PI
        u = c.unbalance * (w * w * np.cos(theta) + alpha * np.sin(theta))
        u += c.misalignment * (speed / RATED) ** 2 * np.cos(2 * theta + 0.8)
        pulses = np.zeros(n)
        if self._knock:
            pulses[0] += self._knock
            u[0] += KNOCK_MODE * self._knock
            self._knock = 0.0
        x, self._mode_z = scipy.signal.lfilter(*self._mode, u, zi=self._mode_z)
        amp, phase_mod = gear_modulation(c, theta)
        for h, a in enumerate(c.mesh(1.0), start=1):
            x += a * speed**2 * amp * np.cos(h * (c.teeth * theta + phase_mod) + 0.7 * h)
        hits = self._impacts(theta)
        if hits.size:
            size = np.ones(hits.size)
            fm = c.modulation_ratio()
            if fm > 0:  # the defect passes through the load zone once a turn (of the shaft, or of the cage)
                size = 0.2 + 0.8 * 0.5 * (1 + np.cos(fm * theta[hits]))
            np.add.at(pulses, hits, c.impact * size)
        ring, self._ring_z = scipy.signal.lfilter(*self._ring, pulses, zi=self._ring_z)
        x = x + ring + c.noise * self.rng.standard_normal(n)
        return CasingSamples(at, x, theta, speed, at[hits])

    def _impacts(self, theta: np.ndarray) -> np.ndarray:
        """The samples the impacts fall on: each where the defect's count passes the next, nearest sample."""
        ratio = self.casing.defect_ratio()
        if ratio <= 0.0:
            return np.empty(0, dtype=int)
        count = ratio * theta / TWO_PI
        hits = []
        while count[-1] >= self._next:
            j = int(np.searchsorted(count, self._next))
            if j > 0 and self._next - count[j - 1] < count[j] - self._next:
                j -= 1
            hits.append(j)
            self._next += max(1.0 + self.casing.slip * self.rng.standard_normal(), 0.5)
        return np.array(hits, dtype=int)


class Decimator:
    """A record low-passed (RUN_POLES poles at `cutoff`) and kept every `factor`th sample, its state carried on
    from feed to feed: the run-up's record, at fs/factor."""

    def __init__(self, fs: float = FS, factor: int = round(FS / RUN_FS), cutoff: float = RUN_CUTOFF) -> None:
        self.factor = factor
        self._sos = scipy.signal.butter(RUN_POLES, cutoff, fs=fs, output="sos")
        self._z = np.zeros((self._sos.shape[0], 2))
        self._skip = 0  # samples to skip before the next kept one

    def feed(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The indices into x of the samples kept, and their filtered values: (index, value)."""
        y, self._z = scipy.signal.sosfilt(self._sos, x, zi=self._z)
        keep = np.arange(self._skip, x.size, self.factor)
        self._skip = (self._skip - x.size) % self.factor
        return keep, y[keep]
