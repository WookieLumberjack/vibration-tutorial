"""The Vibro-acoustics page's live run (#478 Phase 5): a panel in a wall, driven by a shaker or by sound, moving by
its modes, and what it sends into the room built up as it runs.

**The panel** is Continuous systems' simply supported rectangle (`core/continuum_bodies.plate_body`: every mode
below `F_MODES`, at most `MAX_MODES`), set in a rigid baffle: a wall between two rooms. Each mode is an oscillator
with damping ratio η/2 (the panel's loss factor η, as a hysteretic one gives at the mode's own resonance), stepped
in closed form, exact at any instant (`ModalBody`). The air's reaction on the panel is left out: in air it is far
below a metal or glass panel's own loss (the radiation's loss factor is the page's to measure, `Point.eta_rad`).

**The drive** (`Drive`) runs at f, its phase carried on through any change so the motion never jumps:

- a *shaker*: a force F sin θ at a point (fractions of a and b; moved as it runs);
- *sound*: a plane wave of amplitude p₀ from the room behind, arriving at an angle from the normal in the plane
  along a: the panel held still would feel the blocked pressure 2p₀ e^{i(θ − κx)}, κ = k sin(angle)
  (`radiation.plane_wave_forces`).

**What the reader does**, and what each does to the run (the interaction logic, here rather than in Qt handlers):

- `set_panel(panel)`: its thickness, material, size or loss factor changed as it runs. The panel carries on from
  the shape it had (a bigger one stretched to fit, `plate_resample`); a heavier one keeps its momentum (its
  velocity times ρh_old/ρh_new), and the shape and velocity are projected onto the new modes (`plate_coords`).
  A new loss factor only changes the modes' damping. The measurement restarts.
- `set_drive(drive)`: a new frequency, level, point, angle or kind of drive, or off; the measurement restarts.
- `advance(duration)`: run on. It's a `stepping.Stepper`; `reset()` is back to t = 0 at rest.

**What's measured, by dwelling** (#478 item 3: the first radiation efficiency and transmission loss the reader
sees are ones they built). While driven, the modes' velocities are sampled `SAMPLES_A_PERIOD` times a drive
period (into `record`, its last column the drive's phase; only the last 2·`PERIODS` periods of a long frame, all
the fit needs). Each frame the modes' velocity phasors are fitted (`LiveRun.at_drive`'s least squares) over the
last `PERIODS` periods and the `PERIODS` before; once the run has settled (at least `SETTLE` decay times
1/ζΩ since the last change) and the two agree (the mean-square velocity within `STEADY`, the panel's velocity
where it's driven or its spatial mean in phase within `STEADY` rad), a `Point` lands in `recorder`:

- ⟨v²⟩, the panel's mean-square velocity (over its area and in time), from the modes' phasors;
- W, the sound power into the room, from the panel's whole velocity (`radiation.radiated_power`: the modes'
  cross terms counted, which a sum of each mode's σ leaves out, and which carry a forced wave's sound);
- σ = W/ρcS⟨v²⟩, the radiation efficiency; η_rad = W/ωE (E = M⟨v²⟩, the panel's energy), the radiation's own
  loss factor; the power put in (the shaker's, ½ Re F*v at its point) and the power the damping takes,
  Σ ζω_n|q̇_n|² over the modes (equal to the input once steady; ωηE where one resonance dominates);
- for sound, τ = W/W_inc (W_inc = p₀²S cos θ/2ρc, `radiation.incident_power`) and the transmission loss
  10 log 1/τ.

With it the modes' phasors are kept (`landed_phasors`, at `landed_hz`) until the next point lands (or a reset), for
the pressure field in a slice across the panel's middle on the room's side: `slice_job()` is that work, 0.05 to
0.5 s, as a pure function of plain values for the page to run off its thread (complex, rows out from the panel,
drawn as Re(p e^{iθ}) with the run's phase).

Working on it: Qt-free (the package's docstring); `tests/test_live_acoustics.py` checks the landed numbers against
the modes' exact steady response, the radiated power and the slice against Wallace's single-mode efficiency and
Rayleigh's far field, the shaker's power against what η takes, the transmission loss against the mass law, and the
live changes' rules.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import math
from collections.abc import Callable, Hashable
from dataclasses import dataclass

import numpy as np

from ..core import continuum_bodies as cb
from ..core import radiation
from ..core.beams_plates import Material, Plate, rect_modes
from ..core.radiation import AIR
from ..core.signals import phasors_on
from .live_run import LiveRun
from .record import SampleBuffer

F_MODES = 12_000.0  # Hz: the panel's modes up to here (1.5 × the drive's top)
MAX_MODES = 900
SAMPLES_A_PERIOD = 16
PERIODS = 4  # a window's whole periods
STEADY = 0.004  # the two windows' relative difference in ⟨v²⟩, and in phase (rad), that counts as steady
SETTLE = 7.0  # decay times 1/ζΩ after a change before a point may land: the start-up e⁻⁷ of its size
TWO_PI = 2.0 * math.pi
SLICE_X = 48  # the field's slice: at least this many points along a, ...
SLICE_Z = 24  # ... and out into the room;
SLICE_WAVE = 6  # at least this many a wavelength of sound, ...
SLICE_MOST = 100  # ... to this many each way
P_REF = radiation.P_REF
W_REF = 1e-12  # W, for sound power levels

MATERIALS: dict[str, Material] = {
    "Steel": Material(210e9, 0.3, 7850.0),
    "Aluminum": Material(70e9, 0.33, 2700.0),
    "Glass": Material(70e9, 0.22, 2500.0),
}


@dataclass(frozen=True)
class Panel:
    """The panel: a × b (m), thickness (m), its material (a `MATERIALS` key) and loss factor η."""

    a: float = 0.6
    b: float = 0.4
    thickness: float = 0.003
    material: str = "Steel"
    loss: float = 0.01

    @property
    def plate(self) -> Plate:
        return Plate(self.a, self.b, self.thickness, MATERIALS[self.material])

    @property
    def zeta(self) -> float:
        return 0.5 * self.loss

    def with_(self, **changes) -> Panel:
        return dataclasses.replace(self, **changes)


class Kind(enum.Enum):
    SHAKER = "A shaker"
    SOUND = "Sound"


@dataclass(frozen=True)
class Drive:
    """The drive: its kind, frequency (Hz; 0 is off), the shaker's force amplitude (N) and point (fractions of a
    and b), the sound's amplitude (Pa) and angle from the normal (degrees)."""

    kind: Kind = Kind.SHAKER
    freq_hz: float = 0.0
    force: float = 1.0
    at: tuple[float, float] = (0.35, 0.33)
    pressure: float = 1.0
    angle: float = 0.0

    @property
    def on(self) -> bool:
        return self.freq_hz > 0.0

    @property
    def omega(self) -> float:
        return TWO_PI * self.freq_hz

    @property
    def key(self) -> Hashable:
        """What a landed point is measured under, besides the panel and the frequency."""
        return (self.kind, self.at) if self.kind is Kind.SHAKER else (self.kind, self.angle)

    def with_(self, **changes) -> Drive:
        return dataclasses.replace(self, **changes)


@dataclass(frozen=True)
class Point:
    """A landed measurement at one frequency (see the module)."""

    freq_hz: float
    key: Hashable  # the panel and the drive's kind and point or angle
    v2: float  # (m/s)²
    radiated: float  # W
    sigma: float
    eta_rad: float
    power_in: float  # W: the shaker's (0 for sound)
    dissipated: float  # W: what the loss factor takes
    tl: float  # dB: for sound (NaN for a shaker)

    @property
    def level(self) -> float:
        """The sound power level, dB re 1 pW."""
        return 10.0 * math.log10(max(self.radiated, 1e-30) / W_REF)


class Recorder:
    """The landed points, each with the key of what it was measured on; one a frequency for each key (a new one at
    the same frequency takes its place)."""

    def __init__(self) -> None:
        self.points: list[Point] = []

    def land(self, point: Point) -> None:
        self.points = [
            p for p in self.points if not (p.key == point.key and math.isclose(p.freq_hz, point.freq_hz, rel_tol=1e-6))
        ]
        self.points.append(point)
        self.points.sort(key=lambda p: p.freq_hz)

    def current(self, key: Hashable) -> list[Point]:
        return [p for p in self.points if p.key == key]

    def earlier(self, key: Hashable) -> list[Point]:
        return [p for p in self.points if p.key != key]

    def clear(self) -> None:
        self.points.clear()


def mode_count(plate: Plate) -> int:
    """The panel's modes below `F_MODES`, at most `MAX_MODES`."""
    s = plate.scale
    m_top = int(plate.a / math.pi * math.sqrt(TWO_PI * F_MODES / s)) + 1
    n_top = int(plate.b / math.pi * math.sqrt(TWO_PI * F_MODES / s)) + 1
    M, N = np.meshgrid(np.arange(1, m_top + 1), np.arange(1, n_top + 1))
    f = math.pi**2 * ((M / plate.a) ** 2 + (N / plate.b) ** 2) * s / TWO_PI
    return min(MAX_MODES, max(1, int(np.count_nonzero(f < F_MODES))))


def pace(panel: Panel, drive: Drive) -> float:
    """Simulated seconds a second of the page's run at 1×: two of the drive's periods (or of the first mode's)."""
    f = drive.freq_hz if drive.on else first_mode(panel)
    return 2.0 / f


def first_mode(panel: Panel) -> float:
    """The panel's first mode (Hz)."""
    p = panel.plate
    return math.pi**2 * (1 / p.a**2 + 1 / p.b**2) * p.scale / TWO_PI


class LiveAcoustics(LiveRun):
    """The panel, live (see the module)."""

    def __init__(self, panel: Panel | None = None, drive: Drive | None = None) -> None:
        self.panel = panel or Panel()
        self.drive = drive or Drive()
        self.recorder = Recorder()
        self.edits: list[float] = []
        self.reset()

    # ------------------------------------------------------------- building
    def reset(self) -> None:
        """Back to t = 0 at rest, the drive's phase 0; the landed points kept."""
        self.t = 0.0
        self._build()
        self.body.t0, self.body.theta0 = 0.0, 0.0
        self._apply_drive()
        self.clear_run()
        self.landed = False
        self.landed_phasors: np.ndarray | None = None  # the last point's modes' phasors ...
        self.landed_hz = 0.0  # ... and its frequency

    def _build(self) -> None:
        plate = self.panel.plate
        count = mode_count(plate)
        self.plate = plate
        self.grid = cb.plate_grid(plate)
        self.body = cb.plate_body(plate, self.panel.zeta, count=count)
        modes = rect_modes(plate, count)
        self.m = np.array([md.m for md in modes])
        self.n = np.array([md.n for md in modes])
        self.norm = math.sqrt(
            plate.surface_mass * plate.a * plate.b / 4.0
        )  # a mass-normalized shape's sin sin over this
        self.record = SampleBuffer(count + 1, capacity=4 * 2 * PERIODS * SAMPLES_A_PERIOD)

    def _forcing(self) -> cb.Forcing:
        d = self.drive
        if not d.on:
            return cb.Forcing()
        if d.kind is Kind.SHAKER:
            fx, fy = d.at
            x0, y0 = fx * self.plate.a, fy * self.plate.b
            p = np.sin(self.m * math.pi * x0 / self.plate.a) * np.sin(self.n * math.pi * y0 / self.plate.b)
            p = p / self.norm
            return cb.Forcing(d.force, d.omega, p.astype(complex))
        f = radiation.plane_wave_forces(self.plate, self.m, self.n, math.radians(d.angle), d.freq_hz)
        # the body's force is Im(p A e^{iθ}); the blocked pressure is Re(2p₀ X Y e^{iθ}) = Im(i 2p₀ X Y e^{iθ})
        return cb.Forcing(d.pressure, d.omega, 1j * f / self.norm)

    def _apply_drive(self) -> None:
        self.body.set_drive(self.t, self._forcing(), float(self.body.theta(self.t)))

    def theta(self, t: float | None = None) -> float:
        """The drive's phase at t (now)."""
        return float(self.body.theta(self.t if t is None else t))

    # ------------------------------------------------------------- live changes
    def set_drive(self, drive: Drive) -> None:
        if drive == self.drive:
            return
        self.drive = drive
        self._apply_drive()
        self._restart()

    def set_panel(self, panel: Panel) -> None:
        old = self.panel
        if panel == old:
            return
        theta = self.theta()
        same_modes = dataclasses.replace(panel, loss=old.loss) == old
        if same_modes:
            q, v = self.body.coords(self.t)
            self.panel = panel
            forcing = self.body.forcing
            self.body = cb.plate_body(self.plate, panel.zeta, count=self.m.size)
            self.body.set_drive(self.t, forcing, theta)
            self.body.start(self.t, q, v)
        else:
            u, v = self.body.outputs(self.t)
            old_grid, old_plate = self.grid, self.plate
            self.panel = panel
            self._build()
            u, v = (cb.plate_resample(f, old_grid, old_plate, self.grid, self.plate) for f in (u, v))
            v = v * old_plate.surface_mass / self.plate.surface_mass  # momentum kept
            self.body.set_drive(self.t, self._forcing(), theta)
            self.body.start(self.t, *cb.plate_coords(self.body, self.plate, self.grid, u, v))
        self._restart()

    def _restart(self) -> None:
        """A change: the measurement starts again (the landed points stay)."""
        self.mark_change()
        self.landed = False

    # ------------------------------------------------------------- the panel now
    def shape(self) -> np.ndarray:
        """The panel's displacement over its grid (rows along b) now."""
        u, _ = self.body.outputs(self.t)
        return u.reshape(self.grid.shape)

    def drive_point(self) -> tuple[float, float]:
        """The shaker's point (m)."""
        fx, fy = self.drive.at
        return fx * self.plate.a, fy * self.plate.b

    @property
    def key(self) -> Hashable:
        return (self.panel, self.drive.key)

    # ------------------------------------------------------------- running
    def advance(self, duration: float) -> int:
        """Run on by `duration` (see the module): the samples taken for the measurement."""
        if duration <= 0:
            return 0
        t1 = self.t + duration
        taken = 0
        if self.drive.on and not self.landed:
            dt = 1.0 / (self.drive.freq_hz * SAMPLES_A_PERIOD)
            start = max(self.t, t1 - 2 * PERIODS / self.drive.freq_hz - dt)
            k0 = math.floor(start / dt) + 1
            k1 = math.floor(t1 / dt + 1e-9)
            times = np.arange(k0, k1 + 1) * dt
            if times.size:
                _, qd = self.body.coords_many(times)
                self.record.extend(times, np.column_stack([qd, self.body.theta(times)]))
                taken = int(times.size)
        self.t = t1
        if taken:
            self._measure()
        return taken

    def _fit(self, newest: int) -> np.ndarray | None:
        """The modes' velocity phasors (mass-normalized coordinates) over the `newest`-th window back (0 the
        last): `PERIODS` whole periods, or None if the run since the last change doesn't reach back so far."""
        t, y = self.since_change()
        if t.size < 4:
            return None
        phase = y[:, -1]
        end = phase[-1] - newest * PERIODS * TWO_PI
        start = end - PERIODS * TWO_PI
        if phase[0] > start + TWO_PI / SAMPLES_A_PERIOD:
            return None
        keep = (phase > start) & (phase <= end + 1e-12)
        X, _ = phasors_on(phase[keep], y[keep][:, :-1])
        return X

    def _measure(self) -> None:
        if self.t - self.changed_at < self.settle_time():
            return
        new, old = self._fit(0), self._fit(1)
        if new is None or old is None:
            return
        probe_new, probe_old = self._probe(new), self._probe(old)
        e_new, e_old = float(np.sum(np.abs(new) ** 2)), float(np.sum(np.abs(old) ** 2))
        if e_new <= 0 or abs(e_new - e_old) > STEADY * e_new:
            return
        if abs(probe_new) == 0 or abs(np.angle(probe_new / probe_old)) > STEADY:
            return
        self.recorder.land(self.measured(new))
        self.landed_phasors, self.landed_hz = new, self.drive.freq_hz
        self.landed = True

    def probe_weights(self) -> np.ndarray:
        """What the phase check (and the page's trace) follows, as weights on the modes' coordinates: the velocity
        at the shaker's point, or the panel's mean velocity."""
        if self.drive.kind is Kind.SHAKER:
            return self._shapes_at(*self.drive_point())
        return self.mean_shapes()

    def mean_shapes(self) -> np.ndarray:
        """Each mass-normalized mode's mean over the panel (odd m and n only)."""
        return (1 - (-1.0) ** self.m) * (1 - (-1.0) ** self.n) / (self.m * self.n * math.pi**2) / self.norm

    def _probe(self, X: np.ndarray) -> complex:
        return complex(np.sum(X * self.probe_weights()))

    def settle_time(self) -> float:
        """Simulated seconds after a change before a point may land (`SETTLE` decay times), inf when off."""
        return SETTLE / (self.panel.zeta * self.drive.omega) if self.drive.on else math.inf

    def _shapes_at(self, x: float, y: float) -> np.ndarray:
        p = self.plate
        return np.sin(self.m * math.pi * x / p.a) * np.sin(self.n * math.pi * y / p.b) / self.norm

    def measured(self, X: np.ndarray) -> Point:
        """What a point says, from the modes' velocity phasors X (mass-normalized coordinates; see the module)."""
        p, d = self.plate, self.drive
        S, M = p.a * p.b, p.surface_mass * p.a * p.b
        U = X / self.norm  # the velocity's sin sin amplitudes
        v2 = float(np.sum(np.abs(X) ** 2)) / (2.0 * M)  # ∫ρhφ²dA = 1: ½Σ|X|² is the kinetic energy's mean × 2/M
        w = radiation.radiated_power(p, self.m, self.n, U, d.freq_hz)
        energy = M * v2
        sigma = w / (AIR.impedance * S * v2) if v2 > 0 else 0.0
        eta_rad = w / (d.omega * energy) if energy > 0 else 0.0
        dissipated = float(np.sum(self.body.zeta * self.body.omega * np.abs(X) ** 2))
        if d.kind is Kind.SHAKER:
            # the force is Im(F e^{iθ}) = Re(−iF e^{iθ}); the point's velocity Re(V e^{iθ})
            v_point = complex(np.sum(X * self._shapes_at(*self.drive_point())))
            power_in = 0.5 * float(np.real(np.conj(-1j * d.force) * v_point))
            tl = math.nan
        else:
            power_in = 0.0
            incident = d.pressure**2 * radiation.incident_power(p, math.radians(d.angle))
            tl = 10.0 * math.log10(incident / w) if w > 0 else math.inf
        return Point(d.freq_hz, self.key, v2, w, sigma, eta_rad, power_in, dissipated, tl)

    def slice(self, X: np.ndarray) -> np.ndarray:
        """The pressure across the panel's middle on the room's side (rows out from the panel, `slice_axes`)."""
        return self.slice_job(X)()

    def slice_job(self, X: np.ndarray | None = None) -> Callable[[], np.ndarray]:
        """`slice(X)` (the last point's phasors if no X), as a pure function of what's set now: for a worker."""
        X = self.landed_phasors if X is None else X
        assert X is not None, "a point has landed"
        f = self.drive.freq_hz if X is not self.landed_phasors else self.landed_hz
        xs, zs = self.slice_axes(f)
        return functools.partial(
            radiation.pressure_slice, self.plate, self.m, self.n, X / self.norm, f, xs, zs, 0.5 * self.plate.b
        )

    def slice_axes(self, f: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The slice's x (along a, a fifth of a beyond each edge) and z (out to the panel's length) (m): at least
        `SLICE_WAVE` points to sound's wavelength (at most `SLICE_MOST`)."""
        a = self.plate.a
        per = SLICE_WAVE * (self.drive.freq_hz if f is None else f) / AIR.c  # points a meter
        nx = int(min(SLICE_MOST, max(SLICE_X, math.ceil(1.4 * a * per))))
        nz = int(min(SLICE_MOST, max(SLICE_Z, math.ceil(a * per))))
        return np.linspace(-0.2 * a, 1.2 * a, nx), np.linspace(a / nz, a, nz)

    def steady_phasors(self) -> np.ndarray:
        """The modes' exact steady velocity phasors under the drive now (the theory a landed point is checked
        against), as Re(V e^{iθ})."""
        return self.drive.omega * self.body.steady  # q = Im(g e^{iθ}), so q̇ = Re(Ω g e^{iθ})
