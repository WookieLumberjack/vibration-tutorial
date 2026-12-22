"""Measuring a running rotor: the *Rotor measurements* page's model (#478 Phase 6).

The rotor is the Rotor builder's (`core/rotor_builder.py`), run up through its criticals and coasted down
(`view_models/live_measurement.py` runs it). What's measured is what a machine's instruments give, never the force:

- **Sensors** (`Sensor`): at each bearing a pair of shaft-relative proximity probes, each reading the shaft's
  displacement toward it less the bearing housing's (its pedestal's; the ground's if it has none), at an angle the
  reader sets, a distance from the bearing the reader sets too (`PROBE_INBOARD` inboard at first: a probe sits beside
  its bearing, not in it, and what it reads changes along the shaft: a bow is 0 at the bearings); and on each
  pedestal a velocity transducer sideways (H) and one up (V), reading its absolute velocity. A probe at angle α
  (degrees from top dead center, + to the right, seen from the end at the largest z, the shaft turning
  counterclockwise from x toward y) points along n = (sin α, cos α): 0 is vertical, 90 horizontal, -45 45°L, 45
  45°R. Each sensor is one row over q (a probe's) or q' (a velocity's): `rows`. The probe's axial position is
  between nodes, read through the element's Hermite cubics, as `rotor_builder.deflection` draws it.
- **What drives it** (`forcing`): the disks' unbalance, U Ω² turning with the shaft, and a **bow** (`Bow`): the
  shaft bent, unloaded, into a circular arc between its outermost bearings (to first order in its sag, a parabola),
  its sag at midspan s, turning with the shaft at an angle to the first unbalanced disk's heavy spot; beyond the
  bearings the shaft runs straight on. A bowed shaft is pushed by its own stiffness toward the bow: F = K_s b, K_s
  the shaft's (`bow_load`), the same at every speed. At rest it lies in the bow exactly (the bearings sit at its
  ends, where it's 0), so a probe sees the bow at slow roll; through a critical its load drives the mode as an
  unbalance does, but it doesn't grow with Ω².
- **A single mode** (`one_mode`): the fundamentals before a real rotor's tangle of modes. A short, stiff, hollow
  shaft with one thin disk at midspan on two identical isotropic spring bearings: its unbalance at the middle drives
  only the bounce mode, the disk whirling forward on the bearings' springs, one mode of the f_n and ζ asked for
  (the bearings tuned until the model's own mode has them: the shaft's flexibility and mass count). A thin disk
  (I_p = 2 I_d) has no forward conical critical, and the shaft bends far above any speed it's run to. Instead of
  the unbalance a **constant force** can drive it (`push_load`): the same size at every speed, turning with the
  shaft, as a bow's load does on a flexible shaft. Each is sized for a `ONE_MODE_PEAK` steady peak.
- **What's wrong with the readings** (`Runout`, noise): a probe reads the surface's distance, and a surface out of
  round, or a spot of other material (electrical runout), reads as motion: a pattern on the shaft that each probe
  sees from its own angle, the same at every speed, so slow-roll compensation (subtracting the slow-roll 1X vector)
  takes it out. White noise is added to every raw sample (the page sets its level).
- **Tracking** (`Revolutions`, `BandFilter`): the 1X vector V (a probe reads Re(V e^{iφ}), φ the shaft's angle
  from the keyphasor) is taken two ways. `Revolutions`, a one-revolution DFT, integrates s e^{-iφ} over each
  revolution between keyphasor marks: it settles in one revolution, a long time at slow roll. `BandFilter`, a
  constant-bandwidth tracking filter: s e^{-iφ} through two equal first-order lags, τ each, read at every
  keyphasor mark; its settling time (the step to 98 %: 5.83τ, `SETTLE_TAUS`) is the reader's. A narrow filter
  (long settling) under a fast ramp lags the peak and clips it.
- The page shows the lag, -arg V, the field's convention (`view_models.rotor_measurements.lag`). `compensate`
  takes the slow-roll vector off; `integrate` turns a velocity's 1X vector into a displacement's, V/(iΩ), exact
  for a synchronous component.
- `steady_vectors`: each sensor's steady 1X vector at each speed (`rotor_builder_sweep.steady_response`), the curve
  a slow enough run follows, before runout and noise.
- `compatibility`: whether a rotor can be measured here (bearings to put probes at, a critical in the run's range
  that the unbalance drives, stable throughout), and `slow_roll_rpm`.

Working on it
-------------
Qt-free. `tests/test_rotor_measurements.py` checks the rows (a probe at a node reads the node, a pedestal's motion
taken off), the bow at rest (q = b exactly on two bearings), the steady vectors against `steady_response`, the
runout's 1X against its pattern's, the two trackers on a steady sine (both give V) and the band filter's settling
time on a step, and the compatibility of the Rotor builder's opening rotor and of rotors that aren't.
"""

from __future__ import annotations

import dataclasses
import enum
import math
from dataclasses import dataclass

import numpy as np
import scipy.signal

from .frame import STEEL
from .rotor_builder import RPM, TWO_PI, Assembly, Bearing, Rotor, RotorError, Section, assemble, solid_disc
from .rotor_builder_sweep import Critical, steady_response, sweep, unbalance_load

PROBE_INBOARD = 0.04  # m: a probe's distance inboard of its bearing, at first
XY = (0.0, 90.0)  # a probe pair vertical and horizontal
DIAGONAL = (-45.0, 45.0)  # 45°L and 45°R
VELOCITY_ANGLES = (90.0, 0.0)  # a pedestal's transducers: sideways (H), up (V)
SETTLE_TAUS = 5.8335  # two equal lags' step reaches 98 % after this many τ: 1 - (1 + x)e^{-x} = 0.98
SCRATCH_WIDTH = 0.08  # rad: an electrical runout spot's width on the surface (its standard deviation)
SLOW_ROLL_MAX = 300.0  # rpm
SLOW_ROLL_SHARE = 0.2  # of the first critical, at most
BACKWARD = -0.5  # a critical whose whirl ratio is below this is a backward mode an unbalance hardly drives
ONE_MODE_PEAK = 50e-6  # m: a single mode's steady peak, its unbalance or its constant force sized for it
ONE_MODE_SHAFT = Section(0.4, 0.12, 0.10, STEEL, 4)  # stiff and light: its bending far above the bounce mode


class Kind(enum.Enum):
    PROBE = "probe"  # shaft relative displacement, m
    VELOCITY = "velocity"  # pedestal absolute velocity, m/s


@dataclass(frozen=True)
class Sensor:
    kind: Kind
    bearing: int
    angle: float  # degrees from top dead center, + to the right
    z: float  # m along the shaft

    @property
    def direction(self) -> tuple[float, float]:
        a = math.radians(self.angle)
        return math.sin(a), math.cos(a)

    @property
    def label(self) -> str:
        if self.kind is Kind.VELOCITY:
            return f"Pedestal {self.bearing + 1} {'V' if abs(self.angle) < 45 else 'H'}"
        return f"Bearing {self.bearing + 1} {angle_label(self.angle)}"


def angle_label(angle: float) -> str:
    """0 → "0°", 45 → "45°R", -45 → "45°L", 90 → "90°R"."""
    a = (angle + 180.0) % 360.0 - 180.0
    if abs(a) < 1e-9:
        return "0°"
    return f"{abs(a):g}°{'R' if a > 0 else 'L'}"


@dataclass(frozen=True)
class Bow:
    """A shaft bent into an arc between its outermost bearings: its sag at midspan, at an angle (rad) to the first
    unbalanced disk's heavy spot (to the keyphasor mark if no disk is unbalanced)."""

    size: float = 0.0  # m
    angle: float = 0.0  # rad


@dataclass(frozen=True)
class Runout:
    """The surface the probes read, out of round once a turn (`size`, at `angle` from the keyphasor mark), with a
    spot of other material there (`scratch`, read as the surface that far nearer the probe), the same at every
    bearing."""

    size: float = 0.0  # m
    angle: float = 0.0  # rad
    scratch: float = 0.0  # m

    def reading(self, beta: np.ndarray) -> np.ndarray:
        """What a probe reads off the surface at body angle β (rad, from the mark)."""
        d = (beta - self.angle + math.pi) % TWO_PI - math.pi
        return self.size * np.cos(d) + self.scratch * np.exp(-0.5 * (d / SCRATCH_WIDTH) ** 2)

    def at(self, sensor: Sensor, phi: np.ndarray) -> np.ndarray:
        """A probe's runout at shaft angle φ: it sees the surface at body angle (its own polar angle) - φ."""
        if sensor.kind is not Kind.PROBE:
            return np.zeros(np.shape(phi))
        return self.reading(math.radians(90.0 - sensor.angle) - phi)

    def vector(self, sensor: Sensor) -> complex:
        """Its 1X vector at a probe: (1/π)∫ r e^{-iφ} dφ over a turn."""
        if sensor.kind is not Kind.PROBE:
            return 0j
        phi = np.linspace(0.0, TWO_PI, 2048, endpoint=False)
        return complex(2.0 * np.mean(self.at(sensor, phi) * np.exp(-1j * phi)))


# ------------------------------------------------------------------ the sensors
def probe_z(rotor: Rotor, bearing: int, distance: float = PROBE_INBOARD) -> float:
    """Where bearing `bearing`'s probes read the shaft: `distance` from it (m) toward the middle of the bearings'
    span (of the shaft's, with one bearing), or away from it if negative (outboard), never past that middle nor off
    the shaft."""
    zs = [b.z for b in rotor.bearings]
    middle = 0.5 * (min(zs) + max(zs)) if len(zs) > 1 else 0.5 * rotor.length
    z = zs[bearing]
    inward = 1.0 if middle >= z else -1.0  # a bearing at the middle: inboard is toward larger z
    step = inward * (min(distance, abs(middle - z)) if middle != z and distance > 0 else distance)
    return min(max(z + step, 0.0), rotor.length)


def sensors(
    rotor: Rotor, angles: tuple[tuple[float, float], ...] = (), distance: float = PROBE_INBOARD
) -> tuple[Sensor, ...]:
    """Every bearing's two probes (`angles[i]`, DIAGONAL where none is given), `distance` inboard of it (`probe_z`),
    then every pedestal's H and V."""
    out = []
    for i in range(len(rotor.bearings)):
        pair = angles[i] if i < len(angles) else DIAGONAL
        z = probe_z(rotor, i, distance)
        out += [Sensor(Kind.PROBE, i, a, z) for a in pair]
    for i in rotor.pedestals:
        out += [Sensor(Kind.VELOCITY, i, a, rotor.bearings[i].z) for a in VELOCITY_ANGLES]
    return tuple(out)


def _hermite(rotor: Rotor, z: float, plane: int) -> np.ndarray:
    """The row over q reading the shaft's displacement at z in one plane (0: x, 2: y), by the element's cubics."""
    nodes = rotor.nodes
    row = np.zeros(rotor.n_dof)
    e = int(np.clip(np.searchsorted(nodes, z) - 1, 0, max(nodes.size - 2, 0)))
    if nodes.size < 2:
        row[plane] = 1.0
        return row
    L = float(nodes[e + 1] - nodes[e])
    s = min(max((z - nodes[e]) / L, 0.0), 1.0)
    a, b = 4 * e + plane, 4 * e + 4 + plane
    row[a], row[a + 1] = 1 - 3 * s**2 + 2 * s**3, (s - 2 * s**2 + s**3) * L
    row[b], row[b + 1] = 3 * s**2 - 2 * s**3, (-(s**2) + s**3) * L
    return row


def rows(rotor: Rotor, chosen: tuple[Sensor, ...]) -> np.ndarray:
    """C (len(chosen), n_dof): a probe's row reads q, a velocity transducer's q'."""
    C = np.zeros((len(chosen), rotor.n_dof))
    for k, s in enumerate(chosen):
        nx, ny = s.direction
        p = rotor.pedestal_dof(s.bearing)
        if s.kind is Kind.PROBE:
            C[k] = nx * _hermite(rotor, s.z, 0) + ny * _hermite(rotor, s.z, 2)
            if p is not None:
                C[k, p] -= nx
                C[k, p + 1] -= ny
        else:
            assert p is not None, "a velocity transducer sits on a pedestal"
            C[k, p], C[k, p + 1] = nx, ny
    return C


# ------------------------------------------------------------------ what drives it
def heavy_spot(rotor: Rotor) -> float:
    """The first unbalanced disk's heavy spot (rad from the mark; 0 if none is)."""
    return next((d.unbalance_angle for d in rotor.discs if d.unbalance), 0.0)


def bow_shape(rotor: Rotor, bow: Bow) -> np.ndarray:
    """b (n_dof, complex): the bow at every node, x = Re(b e^{iφ}) (its displacement and slope in x, y = -i x), 0
    on the pedestals."""
    b = np.zeros(rotor.n_dof, dtype=complex)
    if not bow.size:
        return b
    zs = sorted(x.z for x in rotor.bearings)
    lo, hi = (zs[0], zs[-1]) if len(zs) > 1 else (0.0, rotor.length)
    c, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    z = rotor.nodes
    u = np.clip(z, lo, hi)
    w = bow.size * (1 - ((u - c) / half) ** 2) + np.where(z > hi, -2 * bow.size / half * (z - hi), 0.0)
    w += np.where(z < lo, 2 * bow.size / half * (z - lo), 0.0)
    slope = -2 * bow.size * (u - c) / half**2
    turn = np.exp(1j * (heavy_spot(rotor) + bow.angle))
    i = 4 * np.arange(z.size)
    b[i], b[i + 1] = w * turn, slope * turn
    b[i + 2], b[i + 3] = -1j * w * turn, -1j * slope * turn
    return b


def shaft_stiffness(assembly: Assembly) -> np.ndarray:
    """K_s: the shaft's own stiffness, its elements' alone."""
    K = np.zeros((assembly.n, assembly.n))
    for p in assembly.parts:
        if p.owner[0] == "section":
            K[np.ix_(p.dofs, p.dofs)] += p.K
    return K


def bow_load(assembly: Assembly, bow: Bow) -> np.ndarray:
    """B = K_s b (n_dof, complex): the bowed shaft's push toward its bow, f = Re(B e^{iφ})."""
    return shaft_stiffness(assembly) @ bow_shape(assembly.rotor, bow)


def push_load(rotor: Rotor, size: float) -> np.ndarray:
    """A constant force (N) turning with the shaft at the first disk, at its heavy spot's angle (n_dof, complex),
    f = Re(B e^{iφ}): the same at every speed, as a bow's load."""
    B = np.zeros(rotor.n_dof, dtype=complex)
    if not size or not rotor.discs:
        return B
    j = 4 * rotor.node_at(rotor.discs[0].z)
    u = size * np.exp(1j * heavy_spot(rotor))
    B[j] += u
    B[j + 2] += -1j * u
    return B


def forcing(assembly: Assembly, bow: Bow, push: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(P, B): the loads turning with the shaft, F = Ω² P + B (B the bow's and a constant force's)."""
    return unbalance_load(assembly.rotor), bow_load(assembly, bow) + push_load(assembly.rotor, push)


def steady_vectors(
    assembly: Assembly, chosen: tuple[Sensor, ...], rpm: np.ndarray, bow: Bow, push: float = 0.0
) -> np.ndarray:
    """(len(rpm), len(chosen)) complex: each sensor's steady 1X vector, a velocity's iΩ times its displacement's."""
    P, B = forcing(assembly, bow, push)
    Q = steady_response(assembly, rpm, P, B)
    C = rows(assembly.rotor, chosen)
    V = Q @ C.T
    velocity = np.array([s.kind is Kind.VELOCITY for s in chosen])
    w = np.asarray(rpm, dtype=float) * RPM
    V[:, velocity] *= 1j * w[:, None]
    return V


# ------------------------------------------------------------------ the vectors
def compensate(vectors: np.ndarray, slow_roll: np.ndarray) -> np.ndarray:
    """Slow-roll compensation: each 1X vector less the one measured at slow roll."""
    return vectors - slow_roll


def integrate(vectors: np.ndarray, rpm: np.ndarray) -> np.ndarray:
    """A velocity's 1X vectors as a displacement's: V/(iΩ) (rows: the speeds)."""
    w = np.asarray(rpm, dtype=float) * RPM
    w = np.where(w > 0, w, np.nan)
    return vectors / (1j * w.reshape(-1, *([1] * (np.ndim(vectors) - 1))))


# ------------------------------------------------------------------ tracking
class Revolutions:
    """The 1X vector of every channel over each whole revolution, keyphasor mark to mark (φ = 2πk), fed in order:
    V = (1/π)∫ s e^{-iφ} dφ by the trapezoids between samples, a sample interval that crosses a mark split there
    (the signal interpolated). The revolution under way when it starts is skipped. Each revolution's speed is its
    mean over the angle. A step never spans a whole revolution (the run takes dozens a turn)."""

    def __init__(self, channels: int) -> None:
        self.channels = channels
        self._last: tuple[float, float, np.ndarray] | None = None  # (φ, Ω, s) of the last sample
        self._turn = 0  # the revolution under way
        self._whole = False  # whether it started at its mark
        self._sum = np.zeros(channels, dtype=complex)
        self._speed = 0.0

    def feed(self, phase: np.ndarray, omega: np.ndarray, s: np.ndarray) -> list[tuple[float, np.ndarray]]:
        """Samples (φ (k,), Ω (k,), s (k, channels)); the revolutions finished: (mean Ω rad/s, V (channels,))."""
        if not phase.size:
            return []
        if self._last is None:
            self._last = (float(phase[0]), float(omega[0]), s[0].copy())
            self._turn = math.floor(phase[0] / TWO_PI)
            self._whole = phase[0] == TWO_PI * self._turn
            phase, omega, s = phase[1:], omega[1:], s[1:]
            if not phase.size:
                return []
        ph = np.concatenate([[self._last[0]], phase])
        om = np.concatenate([[self._last[1]], omega])
        ss = np.concatenate([self._last[2][None, :], s])
        self._last = (float(ph[-1]), float(om[-1]), ss[-1].copy())
        turns = np.floor(ph / TWO_PI)
        turns[0] = self._turn
        cross = np.flatnonzero(turns[1:] > turns[:-1])
        if cross.size:  # each mark crossed, a sample put in at it
            marks = TWO_PI * turns[cross + 1]
            f = (marks - ph[cross]) / (ph[cross + 1] - ph[cross])
            sb = ss[cross] + f[:, None] * (ss[cross + 1] - ss[cross])
            wb = om[cross] + f * (om[cross + 1] - om[cross])
            ph, om, ss = np.insert(ph, cross + 1, marks), np.insert(om, cross + 1, wb), np.insert(ss, cross + 1, sb, 0)
        g = ss * np.exp(-1j * ph)[:, None]
        d = np.diff(ph)
        part = 0.5 * d[:, None] * (g[1:] + g[:-1])
        speed = 0.5 * d * (om[1:] + om[:-1])
        starts = np.concatenate([[0], cross + 1 + np.arange(cross.size)])  # each revolution's first interval
        sums = np.add.reduceat(part, starts, axis=0) if part.shape[0] else np.zeros((1, self.channels), complex)
        speeds = np.add.reduceat(speed, starts) if speed.size else np.zeros(1)
        done: list[tuple[float, np.ndarray]] = []
        for k in range(cross.size + 1):
            self._sum += sums[k]
            self._speed += float(speeds[k])
            if k == cross.size:
                break
            if self._whole:
                done.append((self._speed / TWO_PI, self._sum / math.pi))
            self._turn += 1
            self._whole = True
            self._sum = np.zeros(self.channels, dtype=complex)
            self._speed = 0.0
        return done


def band_width(settling: float) -> float:
    """The band filter's half-power bandwidth either side of 1X (Hz), for a settling time (s): two equal lags of
    τ = settling / SETTLE_TAUS pass half the power at √(√2 − 1)/(2πτ)."""
    return math.sqrt(math.sqrt(2.0) - 1.0) / (2.0 * math.pi * max(settling, 1e-6) / SETTLE_TAUS)


class BandFilter:
    """A constant-bandwidth tracking filter on every channel: d = s e^{-iφ} through two equal first-order lags (τ
    = settling / SETTLE_TAUS), each stepped exactly for d linear between samples; V = 2y, read at each keyphasor
    mark (y interpolated there). `start` is where it has settled: the 1X vectors it's been reading, steadily at
    speed Ω and now at angle φ. A real reading Re(V e^{iφ}) gives d = V/2 + V* e^{-2iφ}/2, so each lag has settled to
    V/2 and the image through it, V* e^{-2iφ}/2 over (1 - 2iΩτ) once, then twice."""

    def __init__(self, settling: float, start: np.ndarray, omega: float = 0.0, phase: float = 0.0) -> None:
        self.tau = max(settling, 1e-6) / SETTLE_TAUS
        V = start.astype(complex)
        image = 0.5 * np.conj(V) * np.exp(-2j * phase)
        lag = 1.0 / (1.0 - 2j * omega * self.tau)
        self._y = [0.5 * V + image * lag, 0.5 * V + image * lag**2]  # each lag's output
        self._last: tuple[float, float, float, np.ndarray] | None = None  # (t, φ, Ω, d)

    @property
    def bandwidth(self) -> float:
        """The -3 dB bandwidth (Hz): two lags' √(√2 - 1)/(2πτ)."""
        return math.sqrt(math.sqrt(2.0) - 1.0) / (TWO_PI * self.tau)

    def feed(
        self, t: np.ndarray, phase: np.ndarray, omega: np.ndarray, s: np.ndarray
    ) -> list[tuple[float, np.ndarray]]:
        """Samples (t, φ, Ω (k,), s (k, channels)); the readings at the marks passed: (Ω rad/s, V (channels,))."""
        done: list[tuple[float, np.ndarray]] = []
        if not t.size:
            return done
        d = s * np.exp(-1j * phase)[:, None]
        if self._last is None:
            self._last = (float(t[0]), float(phase[0]), float(omega[0]), d[0].copy())
            t, phase, omega, d = t[1:], phase[1:], omega[1:], d[1:]
            if not t.size:
                return done
        tt = np.concatenate([[self._last[0]], t])
        pp = np.concatenate([[self._last[1]], phase])
        ww = np.concatenate([[self._last[2]], omega])
        dd = np.concatenate([self._last[3][None, :], d])
        y = self._run(tt, dd)  # (k + 1, channels): the second lag's output at every sample, the last one's first
        turns = np.floor(pp / TWO_PI)
        for j in np.flatnonzero(turns[1:] > turns[:-1]):
            mark = TWO_PI * turns[j + 1]
            f = (mark - pp[j]) / (pp[j + 1] - pp[j])
            done.append((float(ww[j] + f * (ww[j + 1] - ww[j])), 2.0 * (y[j] + f * (y[j + 1] - y[j]))))
        self._last = (float(tt[-1]), float(pp[-1]), float(ww[-1]), dd[-1].copy())
        return done

    def _run(self, t: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Both lags over the samples, by runs of equal steps (lfilter on each); the outputs at every sample."""
        h = np.diff(t)
        out = np.empty_like(d)
        out[0] = self._y[1]
        start = 0
        while start < h.size:
            stop = start + 1
            while stop < h.size and abs(h[stop] - h[start]) <= 1e-9 * h[start]:
                stop += 1
            u = d[start : stop + 1]
            for k in range(2):
                u = self._lag(k, float(h[start]), u)
            out[start + 1 : stop + 1] = u[1:]
            start = stop
        return out

    def _lag(self, k: int, h: float, u: np.ndarray) -> np.ndarray:
        """Lag k over u (u[0] the input at its last output, then the new inputs), exact for u linear between them:
        y₁ = a y₀ + (τ(1 - a)/h - a) u₀ + (1 - τ(1 - a)/h) u₁. Returns [y₀, y₁, ...]."""
        a = math.exp(-h / self.tau)
        g = self.tau * (1 - a) / h
        b = [1 - g, g - a]
        y0 = self._y[k]
        zi = (b[1] * u[0] + a * y0)[None, :]  # lfilter's state before u[1]: b₀ u₀ + a y₀
        y, _ = scipy.signal.lfilter(b, [1.0, -a], u[1:], axis=0, zi=zi)
        self._y[k] = y[-1]
        return np.concatenate([y0[None, :], y])


# ------------------------------------------------------------------ can it be measured here?
@dataclass(frozen=True)
class Compatibility:
    """Whether a rotor can be run up to `top` rpm and measured here: what stands in the way (the page words it),
    the criticals the run passes through that an unbalance drives, and the slow-roll speed."""

    top: float  # rpm
    error: str | None = None  # the rotor can't be worked out (RotorError's words)
    bearings: bool = True  # it has a bearing for the probes
    criticals: tuple[Critical, ...] = ()
    onset: float | None = None  # rpm where it turns unstable, below `top`
    slow_roll: float = SLOW_ROLL_MAX  # rpm

    @property
    def ok(self) -> bool:
        return self.error is None and self.bearings and bool(self.criticals) and self.onset is None


def slow_roll_rpm(criticals: tuple[Critical, ...]) -> float:
    """The slow-roll speed: SLOW_ROLL_MAX, or SLOW_ROLL_SHARE of the first critical if that's slower."""
    first = min((c.rpm for c in criticals), default=math.inf)
    return min(SLOW_ROLL_MAX, SLOW_ROLL_SHARE * first)


def compatibility(rotor: Rotor, top_rpm: float) -> Compatibility:
    """Whether the rotor can be run up to `top_rpm` and measured: a bearing for the probes, a critical below the top
    speed that an unbalance drives (not a backward mode, not critically damped), stable all the way."""
    if not rotor.bearings:
        return Compatibility(top_rpm, bearings=False)
    try:
        assembly = assemble(rotor)
    except RotorError as e:
        return Compatibility(top_rpm, error=str(e))
    sw = sweep(assembly, top_rpm)
    driven = tuple(c for c in sw.criticals if c.whirl > BACKWARD and not c.damped and 0 < c.rpm < top_rpm)
    onset = sw.onset if sw.onset is not None and sw.onset < top_rpm else None
    return Compatibility(top_rpm, None, True, driven, onset, slow_roll_rpm(sw.criticals))


# ------------------------------------------------------------------ a single mode
def _bounce(assembly: Assembly) -> tuple[float, float]:
    """The lowest mode at rest: its natural frequency (rad/s) and ζ."""
    M, K, C = assembly.M, assembly.stiffness(0.0), assembly.damping(0.0)
    n = M.shape[0]
    Minv = np.linalg.inv(M)
    A = np.block([[np.zeros((n, n)), np.eye(n)], [-Minv @ K, -Minv @ C]])
    lam = np.linalg.eigvals(A)
    lam = lam[lam.imag > 1e-6]
    low = lam[np.argmin(np.abs(lam))]
    return float(abs(low)), float(-low.real / abs(low))


def one_mode(rpm: float, zeta: float, unbalance: bool = True) -> Rotor:
    """A rotor with one mode an unbalance drives, its undamped natural frequency `rpm` and its damping `zeta` (see
    the module's docstring); its unbalance sized for a `ONE_MODE_PEAK` steady peak, or none (`push_size`'s force
    drives it)."""
    disc = solid_disc(ONE_MODE_SHAFT.length / 2, STEEL, 0.3, 0.04, name="Steel disk Ø300 × 40 mm")
    sec = ONE_MODE_SHAFT
    mass = disc.mass + sec.material.rho * sec.area * sec.length
    me = ONE_MODE_PEAK * 2 * zeta * mass if unbalance else 0.0  # |X| at resonance ≈ m e / (2ζ M)
    disc = dataclasses.replace(disc, unbalance=me)  # (a library disk comes with an unbalance of its own)
    w = rpm * RPM
    k, c = 0.5 * mass * w * w, zeta * mass * w  # each bearing's, a rigid shaft's first guess

    def build(k: float, c: float) -> Rotor:
        bearings = tuple(Bearing(z, kxx=k, kyy=k, cxx=c, cyy=c) for z in (0.0, sec.length))
        return Rotor((sec,), discs=(disc,), bearings=bearings, gravity=0.0)

    for _ in range(4):  # the shaft's own flexibility and mass: tune the bearings until the mode is as asked
        wn, z = _bounce(assemble(build(k, c)))
        k *= (w / wn) ** 2
        c *= (zeta / z) * (w / wn) if z > 0 else 1.0
    return build(k, c)


def push_size(rotor: Rotor, zeta: float) -> float:
    """The constant force (N) that gives a single mode (`one_mode`) a `ONE_MODE_PEAK` steady peak: F/(2ζ k)."""
    k = sum(b.kxx for b in rotor.bearings)
    return ONE_MODE_PEAK * 2 * zeta * k
