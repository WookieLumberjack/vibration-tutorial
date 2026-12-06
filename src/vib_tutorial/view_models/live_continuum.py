"""The Continuous systems page's live run (#478 Phase 4): the continuum and the mesh of masses that copies it,
plucked, tapped and shaken alike, changed as they run, and the dispersion plot they build.

Two bodies move side by side (`core/continuum_bodies.py`, each exact at any instant):

- **The continuum**: the string, bar or beam by its modes, or a string or bar with a matched end or a joint by
  d'Alembert's two waves; or a plate by its modes (no mesh then).
- **The mesh**: N elements and a way of sharing out the mass, or two masses a cell; by its own modes, or its
  state's with a dashpot.

What the reader does, and what each does to them (the interaction logic, here rather than in Qt handlers):

- `hold(at, value)` then `let_go()`: a hand pulls a point to `value` (the clock stops) and lets go. Both bodies
  take the continuum's held shape (the mesh its nodes' values and slopes) and start from it at rest: a pluck.
  `at` is s = x/L along a string, bar or beam, (x, y) in meters on a plate.
- `tap(at, speed)`: a tap gives a narrow stretch (`TAP_WIDTH` of the length, a raised cosine) a speed, as a
  hammer does: on a string or bar two fronts run out from it at c, leaving it lifted between them.
- `set_drive(drive)`: the left end shaken (a free one pushed; the plate pushed at a point) at f; its phase runs
  on, so a new frequency joins on with no jump, and the medium's velocity carries on.
- `set_setup(setup)`: the medium, its ends, the mesh or the damping changed as it runs. Each body carries on
  from the shape it had, along s (a longer string keeps its shape, stretched): a heavier medium keeps its
  momentum (its velocity times μ_old/μ_new), a stiffer one its shape; new ends or a new mesh take the shape as
  far as they can (a newly held end pins it). A change of kind (string, bar, beam, plate) starts at rest. Only
  the bodies the change touches are rebuilt: a new mesh leaves the continuum's motion alone.
- `advance(duration)`: run on (nothing while held). It's a `stepping.Stepper`.

**The dispersion plot, built by driving** (#478 item 3). While the drive runs, each 1D body's displacement is
sampled `SAMPLES_A_PERIOD` times a period at points along its uniform stretch (the near side of a joint; a
two-mass mesh's cells). Over the last `PERIODS` periods, and the `PERIODS` before, the complex
amplitude at each point is worked out (a single-bin Fourier coefficient, as `recorder`'s, under a Hann window,
which lets less of the free modes' start-up through), and the wavenumber read off them
(`continuum_bodies.wavenumber`, points about 0.6/κ apart). When the two windows agree, the swing within `STEADY`
and the wavenumber within `KAPPA_TOLERANCE`, the point lands (`DispersionRecorder`): the frequency, the wavenumber, and whether the wave travels; a consistent beam mesh's
past its first branch is placed on the second (at 2π/h − κ). A body that has landed waits for the next change. How long the
start-up takes to die is the damping's business: at 3 % a point lands in a few seconds of the page's run, at 1 %
a minute (the page opens on 3 %), within a few tenths of a percent of the dispersion curve; a matched end, which
takes the start-up away in one crossing, lands sooner.

`pace(setup)` is how much simulated time a second of the page's run is at 1×: half the fundamental's period, so a
pulse crosses a string in a second.

Working on it: Qt-free (the package's docstring); `tests/test_live_continuum.py` checks a pluck and a tap match
the bodies run on their own, the live changes' rules, and that driving lands the points on the dispersion curves.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Hashable
from dataclasses import dataclass, field

import numpy as np

from ..core import continuum_bodies as cb
from ..core.beams_plates import Plate, Theory
from ..core.continuum import Continuum, End, Kind, Scheme, dispersion
from ..core.continuum_bodies import MeshSpec

SAMPLES_A_PERIOD = 32
PERIODS = 3  # a window's whole periods
KAPPA_TOLERANCE = 0.002  # two windows' wavenumbers within this, relatively ...
STEADY = 0.05  # ... and their amplitudes within this (the swing steady): the point lands
TAP_WIDTH = 0.06  # of the length (of a plate's longer side)
POINT_SPACING = 0.6  # the fit's points about this over κ apart


@dataclass(frozen=True)
class Setup:
    """What the page runs: the medium (a `Continuum`, or a `Plate`), a thick beam's theory, the mesh, and each
    mode's damping ratio (ignored where a matched end or a joint makes the continuum a waveguide: the end is
    the loss there, and the mesh has only its dashpot)."""

    medium: Continuum | Plate
    mesh: MeshSpec = field(default_factory=lambda: MeshSpec(20))
    theory: Theory = Theory.EULER
    damping: float = 0.01
    poisson: float = cb.POISSON

    def __post_init__(self) -> None:
        if not 0 <= self.damping < 1:
            raise ValueError("the damping ratio is between 0 and 1")
        if isinstance(self.medium, Plate):
            return
        c, spec = self.medium, self.mesh
        string_like = c.kind is not Kind.BEAM
        if (spec.matched or spec.joint_at is not None) and not string_like:
            raise ValueError("only a string or a bar has a matched end or a joint here")
        if spec.cell_ratio != 1.0 and not (string_like and spec.scheme is Scheme.LUMPED):
            raise ValueError("two masses a cell are a lumped string's or bar's")
        if spec.cell_ratio != 1.0 and (spec.matched or spec.joint_at is not None):
            raise ValueError("two masses a cell, or a matched end or a joint: one at a time")

    @property
    def plate(self) -> bool:
        return isinstance(self.medium, Plate)

    @property
    def waveguide(self) -> bool:
        """Whether the continuum is d'Alembert's waves (a matched end or a joint)."""
        return not self.plate and (self.mesh.matched or self.mesh.joint_at is not None)

    @property
    def zeta(self) -> float:
        return 0.0 if self.waveguide else self.damping

    def key(self) -> Hashable:
        """What a dispersion point was measured on: everything but the damping."""
        return dataclasses.replace(self, damping=0.0)

    def with_(self, **changes) -> Setup:
        return dataclasses.replace(self, **changes)


@dataclass(frozen=True)
class Drive:
    """The drive: amplitude (m; 0 off) and frequency (Hz); on a plate, where it pushes (fractions of a and b,
    or of the radius from the center)."""

    amplitude: float = 0.0
    freq_hz: float = 100.0
    at: tuple[float, float] = (0.37, 0.29)

    @property
    def on(self) -> bool:
        return self.amplitude != 0.0 and self.freq_hz > 0.0

    @property
    def omega(self) -> float:
        return cb.TWO_PI * self.freq_hz


@dataclass(frozen=True)
class DispersionPoint:
    freq_hz: float
    kappa: float  # rad/m, where the plot places it
    body: str  # "continuum" or "mesh"
    travels: bool
    key: Hashable


class DispersionRecorder:
    """The points landed so far: one per body and frequency on a setup (a new one in its place)."""

    def __init__(self) -> None:
        self.points: list[DispersionPoint] = []

    def land(self, point: DispersionPoint) -> None:
        same = 1e-6 * point.freq_hz
        self.points = [
            p
            for p in self.points
            if not (p.key == point.key and p.body == point.body and abs(p.freq_hz - point.freq_hz) <= same)
        ]
        self.points.append(point)

    def current(self, key: Hashable, body: str | None = None) -> list[DispersionPoint]:
        return sorted((p for p in self.points if p.key == key and body in (None, p.body)), key=lambda p: p.freq_hz)

    def earlier(self, key: Hashable) -> list[DispersionPoint]:
        return sorted((p for p in self.points if p.key != key), key=lambda p: p.freq_hz)

    def clear(self) -> None:
        self.points = []


def first_omega(setup: Setup) -> float:
    """The lowest flexible mode's ω (rad/s)."""
    if isinstance(setup.medium, Plate):
        omega = cb.plate_body(setup.medium, 0.0).omega
    else:
        omega = cb.continuum_omega(setup.medium, setup.theory, setup.poisson)
    return float(omega[omega > 0][0])


def pace(setup: Setup) -> float:
    """Simulated seconds a second of the page's run at 1× (see the module)."""
    return math.pi / first_omega(setup)


def expected_kappa(c: Continuum, omega: float) -> float:
    """The continuum's wavenumber at ω (Euler–Bernoulli's for a beam): where the fit's points are spaced."""
    return omega / c.speed if c.kind is not Kind.BEAM else math.sqrt(omega / c.speed)


@dataclass
class _Window:
    """A body's samples since the last change, at its measurement points."""

    t: list[float] = field(default_factory=list)
    rows: list[np.ndarray] = field(default_factory=list)
    landed: bool = False
    checked: int = 0  # the windows looked at


class LiveContinuum:
    """The continuum and its mesh, live (see the module)."""

    def __init__(self, setup: Setup, drive: Drive | None = None) -> None:
        self.setup = setup
        self.drive = drive or Drive()
        self.recorder = DispersionRecorder()
        self.reset()

    # ------------------------------------------------------------- building
    def reset(self) -> None:
        """Back to t = 0 at rest, the drive's phase 0; the landed points kept."""
        self.t = 0.0
        self.theta0, self.theta_t = 0.0, 0.0
        self.held: tuple | None = None
        self.edits: list[float] = []
        self._build(self.setup)
        self._apply_drive()
        self._restart_windows()

    def _build(self, setup: Setup, keep_continuum: bool = False) -> None:
        if not keep_continuum:
            self.grid = None
            self.guide = None
            self.continuum: cb.ModalBody | None = None
            if isinstance(setup.medium, Plate):
                self.grid = cb.plate_grid(setup.medium)
                self.continuum = cb.plate_body(setup.medium, setup.damping)
            elif setup.waveguide:
                self.guide = cb.Waveguide(setup.medium, setup.mesh)
                self.guide.t = self.t
            else:
                self.continuum = cb.continuum_body(setup.medium, setup.zeta, setup.theory, setup.poisson)
            if self.continuum is not None:
                self.continuum.t0 = self.t
        self.mesh = None if isinstance(setup.medium, Plate) else cb.Mesh(setup.medium, setup.mesh)
        self.mesh_body = None if self.mesh is None else cb.mesh_body(self.mesh, setup.zeta)
        if self.mesh_body is not None:
            self.mesh_body.t0 = self.t

    # ------------------------------------------------------------- the drive
    def theta(self, t: float) -> float:
        return self.theta0 + self.drive.omega * (t - self.theta_t)

    def _forcings(self) -> tuple:
        d, s = self.drive, self.setup
        amp = d.amplitude if d.on else 0.0
        if isinstance(s.medium, Plate):
            assert self.continuum is not None and self.grid is not None, "a plate is built with its grid"
            return cb.plate_forcing(self.continuum, self.grid, self.drive_point(), amp, d.omega), None
        cont = None
        if self.continuum is not None:
            cont = cb.continuum_forcing(self.continuum, s.medium, amp, d.omega, s.theory)
        elif amp:
            cont = cb.Forcing(amp, d.omega, np.zeros(1, dtype=complex), support=s.medium.left is not End.FREE)
        else:
            cont = cb.Forcing()
        assert self.mesh is not None and self.mesh_body is not None, "a 1D medium has its mesh"
        mesh = cb.mesh_forcing(self.mesh_body, self.mesh, amp, d.omega, s.theory)
        return cont, mesh

    def _apply_drive(self) -> None:
        cont, mesh = self._forcings()
        theta = self.theta(self.t)
        for body, forcing in ((self.continuum, cont), (self.guide, cont), (self.mesh_body, mesh)):
            if body is not None and forcing is not None:
                body.set_drive(self.t, forcing, theta)

    def drive_point(self) -> tuple[float, float]:
        """Where a plate is pushed, in meters (a circular plate's from its center)."""
        p = self.setup.medium
        assert isinstance(p, Plate), "only a plate is pushed at a point"
        fx, fy = self.drive.at
        return (fx * p.a, fy * p.a) if p.circular else (fx * p.a, fy * p.b)

    def set_drive(self, drive: Drive) -> None:
        if drive == self.drive:
            return
        self.theta0, self.theta_t = self.theta(self.t), self.t
        self.drive = drive
        self._apply_drive()
        self._restart_windows()

    # ------------------------------------------------------------- the shapes now
    def continuum_fields(self) -> tuple[np.ndarray, np.ndarray]:
        """The continuum's displacement and velocity now: along `s_grid` (1D), or over the plate's grid
        (flattened, 0 off it)."""
        if self.guide is not None:
            u, v = self.guide.fields()
            s = cb.s_grid()
            x = self.guide.x / self.guide.continuum.length
            return np.interp(s, x, u), np.interp(s, x, v)
        assert self.continuum is not None, "a modal continuum unless it's a waveguide"
        return self.continuum.outputs(self.t)

    def mesh_fields(self) -> tuple[np.ndarray, np.ndarray]:
        """The mesh's every DOF's displacement and velocity now."""
        assert self.mesh_body is not None, "a 1D medium has its mesh"
        return self.mesh_body.outputs(self.t)

    def continuum_shape(self) -> tuple[np.ndarray, np.ndarray]:
        """The 1D continuum now: x (m) and its displacement."""
        c = self.setup.medium
        assert isinstance(c, Continuum), "a string, bar or beam"
        if self.guide is not None:
            return self.guide.x, self.guide.displacement()
        return cb.s_grid() * c.length, self.continuum_fields()[0]

    def plate_shape(self) -> np.ndarray:
        """The plate's displacement over its grid (rows along y), NaN off a circular plate."""
        assert self.grid is not None, "a plate"
        u = self.continuum_fields()[0].reshape(self.grid.shape)
        return np.where(self.grid.inside, u, np.nan)

    def mesh_shape(self) -> tuple[np.ndarray, np.ndarray]:
        """The mesh's nodes (m) and their deflections now."""
        assert self.mesh is not None, "a 1D medium has its mesh"
        return self.mesh.nodes, self.mesh.deflections(self.mesh_fields()[0])

    def mesh_curve(self, s: np.ndarray) -> np.ndarray:
        """The mesh's shape between its nodes along s, as its elements interpolate it."""
        assert self.mesh is not None, "a 1D medium has its mesh"
        return cb.dof_curve(self.mesh, self.mesh_fields()[0], s)

    # ------------------------------------------------------------- starting from shapes
    def _start_continuum(self, u: np.ndarray, v: np.ndarray) -> None:
        s = self.setup
        if self.guide is not None:
            x = self.guide.x / self.guide.continuum.length
            self.guide.start(self.t, np.interp(x, cb.s_grid(), u), np.interp(x, cb.s_grid(), v))
        elif isinstance(s.medium, Plate):
            assert self.continuum is not None and self.grid is not None, "a plate is built with its grid"
            self.continuum.start(self.t, *cb.plate_coords(self.continuum, s.medium, self.grid, u, v))
        else:
            assert self.continuum is not None, "a modal continuum unless it's a waveguide"
            self.continuum.start(self.t, *cb.continuum_coords(self.continuum, s.medium, u, v, self.t))

    def _start_mesh_from(self, u: np.ndarray, v: np.ndarray) -> None:
        """The mesh from the continuum's shape along s (its nodes' values, a beam's slopes)."""
        if self.mesh is None or self.mesh_body is None:
            return
        c, s = self.setup.medium, cb.s_grid()
        assert isinstance(c, Continuum), "a 1D medium"
        x = cb.mesh_field_from(c, self.mesh, s, u)
        w = cb.mesh_field_from(c, self.mesh, s, v)
        self.mesh_body.start(self.t, *cb.mesh_coords(self.mesh_body, self.mesh, x, w))

    def _support_shape(self) -> np.ndarray:
        """The shaken support's static part now along s (0 where it isn't shaken)."""
        body = self.continuum if self.continuum is not None else self.guide
        s = self.setup
        if body is None or isinstance(s.medium, Plate):
            return np.zeros(cb.S_POINTS)
        y, _ = body.support(self.t)
        shape = cb.support_shape(s.medium)
        return np.zeros(cb.S_POINTS) if shape is None or not y else y * shape

    def held_shape(self, at, value: float) -> np.ndarray:
        """The continuum's shape with a hand holding `at` at `value` (see the module)."""
        s = self.setup
        if isinstance(s.medium, Plate):
            assert self.continuum is not None and self.grid is not None, "a plate is built with its grid"
            return value * cb.plate_static(self.continuum, self.grid, *at)
        c = s.medium
        if self.setup.waveguide:  # a joint's far side: its own compliance and mass
            sg = cb.s_grid()
            far = cb.far_side(c, s.mesh.joint_ratio)
            joint = cb.joint_node(s.mesh)
            past = sg * s.mesh.elements > joint if joint is not None else np.zeros(sg.size, dtype=bool)
            compliance = np.where(past, c.rigidity / far.rigidity, 1.0)
            mass = np.where(past, far.mass_per_length / c.mass_per_length, 1.0)
            right = End.FREE if s.mesh.matched else c.right
            return value * cb.string_static(sg, float(at), c.left, right, compliance, mass)
        return value * cb.static_shape(c, float(at), s.theory)

    def hold(self, at, value: float) -> bool:
        """A hand holds `at` at `value` (see the module): False where that point can't move."""
        shape = self.held_shape(at, 1.0)
        if not np.any(shape):
            return False
        self.held = (at, value)
        u = value * shape
        if not self.setup.plate:
            u = u + self._support_shape()
        zero = np.zeros_like(u)
        self._start_continuum(u, zero)
        self._start_mesh_from(u, zero)
        self._restart_windows()
        return True

    def let_go(self) -> None:
        if self.held is None:
            return
        self.held = None
        self.edits.append(self.t)
        self._restart_windows()

    def tap(self, at, speed: float) -> None:
        """A tap at `at` gives a narrow stretch a speed (see the module)."""
        if self.held is not None:
            return
        s = self.setup
        u, v = self.continuum_fields()
        if isinstance(s.medium, Plate):
            assert self.grid is not None, "a plate is built with its grid"
            X, Y = np.meshgrid(self.grid.x, self.grid.y)
            radius = 0.5 * TAP_WIDTH * max(s.medium.a, s.medium.b)
            r = np.hypot(X - at[0], Y - at[1]) / radius
            bump = np.where(r < 1, 0.5 * (1 + np.cos(math.pi * np.minimum(r, 1))), 0.0).ravel()
            self._start_continuum(u, v + speed * bump)
        else:
            sg = cb.s_grid()
            r = (sg - float(at)) / (0.5 * TAP_WIDTH)
            bump = np.where(np.abs(r) < 1, 0.5 * (1 + np.cos(math.pi * np.clip(r, -1, 1))), 0.0)
            self._start_continuum(u, v + speed * bump)
            x, w = self.mesh_fields()
            assert self.mesh is not None, "a 1D medium has its mesh"
            self._start_mesh_body(x, w + cb.mesh_field_from(s.medium, self.mesh, sg, speed * bump))
        self.edits.append(self.t)
        self._restart_windows()

    def _start_mesh_body(self, x: np.ndarray, v: np.ndarray) -> None:
        assert self.mesh is not None and self.mesh_body is not None, "a 1D medium has its mesh"
        self.mesh_body.start(self.t, *cb.mesh_coords(self.mesh_body, self.mesh, x, v))

    # ------------------------------------------------------------- live changes
    def set_setup(self, setup: Setup) -> None:
        """A live change (see the module)."""
        old = self.setup
        if setup == old:
            return
        same_kind = (
            isinstance(old.medium, Plate)
            and isinstance(setup.medium, Plate)
            and old.medium.circular == setup.medium.circular
        ) or (
            isinstance(old.medium, Continuum)
            and isinstance(setup.medium, Continuum)
            and old.medium.kind is setup.medium.kind
        )
        continuum_same = (
            old.medium == setup.medium
            and old.theory == setup.theory
            and old.poisson == setup.poisson
            and old.waveguide == setup.waveguide
            and old.zeta == setup.zeta
            and (
                not setup.waveguide
                or (old.mesh.matched, old.mesh.joint_at, old.mesh.joint_ratio)
                == (setup.mesh.matched, setup.mesh.joint_at, setup.mesh.joint_ratio)
            )
        )
        if not same_kind:
            self.setup = setup
            self._build(setup)
            self._apply_drive()
            self.edits.append(self.t)
            self._restart_windows()
            return
        u, v = self.continuum_fields()
        if isinstance(old.medium, Plate) and isinstance(setup.medium, Plate) and self.grid is not None:
            new_grid = cb.plate_grid(setup.medium)
            u, v = (cb.plate_resample(f, self.grid, old.medium, new_grid, setup.medium) for f in (u, v))
        mesh_curve = mesh_speed = None
        if self.mesh is not None and self.mesh_body is not None:
            x, w = self.mesh_fields()
            sg = cb.s_grid()
            mesh_curve, mesh_speed = cb.dof_curve(self.mesh, x, sg), cb.dof_curve(self.mesh, w, sg)
        ratio = _mass_ratio(old.medium, setup.medium)
        v = v * ratio
        if mesh_speed is not None:
            mesh_speed = mesh_speed * ratio
        self.setup = setup
        self._build(setup, keep_continuum=continuum_same and ratio == 1.0)
        self._apply_drive()
        if not (continuum_same and ratio == 1.0):
            self._start_continuum(u, v)
        if mesh_curve is not None and mesh_speed is not None and self.mesh is not None:
            c, sg = setup.medium, cb.s_grid()
            assert isinstance(c, Continuum), "a 1D medium"
            self._start_mesh_body(
                cb.mesh_field_from(c, self.mesh, sg, mesh_curve), cb.mesh_field_from(c, self.mesh, sg, mesh_speed)
            )
        self.edits.append(self.t)
        self._restart_windows()

    # ------------------------------------------------------------- running
    def advance(self, duration: float) -> int:
        """Run on by `duration` (see the module): the samples taken for the dispersion plot."""
        if self.held is not None or duration <= 0:
            return 0
        t1 = self.t + duration
        taken = 0
        if self.drive.on and not self.setup.plate and not self._all_landed():
            dt = 1.0 / (self.drive.freq_hz * SAMPLES_A_PERIOD)
            k0 = math.floor(self.t / dt) + 1
            k1 = math.floor(t1 / dt + 1e-9)
            times = np.arange(k0, k1 + 1) * dt
            if times.size:
                self._sample(times)
                taken = int(times.size)
        if self.guide is not None:
            self.guide.steps(t1)
        self.t = t1
        if taken:
            self._measure()
        return taken

    # ------------------------------------------------------------- the dispersion plot
    def _restart_windows(self) -> None:
        self.windows = {"continuum": _Window(), "mesh": _Window()}

    def _all_landed(self) -> bool:
        return all(w.landed for w in self.windows.values())

    def measuring_points(self) -> dict[str, tuple[np.ndarray, float, int]]:
        """Each 1D body's measurement points (their output indices), spacing (m) and the fit's stride."""
        s = self.setup
        c = s.medium
        if not isinstance(c, Continuum) or self.mesh is None:
            return {}
        kappa = expected_kappa(c, self.drive.omega)
        out = {}
        sg = cb.s_grid()
        joint_node = cb.joint_node(s.mesh)
        joint = None if joint_node is None else joint_node / s.mesh.elements
        if self.guide is not None:
            x = self.guide.x / c.length
            idx = np.flatnonzero(x <= (joint if joint is not None else 1.0) + 1e-12)
            spacing = float(np.mean(np.diff(self.guide.x[idx]))) if idx.size > 1 else c.length
        else:
            idx = np.arange(sg.size)
            spacing = c.length / (sg.size - 1)
        terms = 5 if c.kind is Kind.BEAM else 3
        out["continuum"] = (idx, spacing, self._stride(kappa, spacing, idx.size, terms))
        d = self.mesh.d
        nodes = np.arange(s.mesh.elements + 1)
        if joint_node is not None:
            nodes = nodes[nodes <= joint_node]
        step = 2 if s.mesh.cell_ratio != 1.0 else 1
        nodes = nodes[::step]
        spacing = self.mesh.h * step
        out["mesh"] = (nodes * d, spacing, self._stride(kappa, spacing, nodes.size, terms))
        return out

    @staticmethod
    def _stride(kappa: float, spacing: float, count: int, terms: int) -> int:
        """Points about `POINT_SPACING`/κ apart, enough of them left for the recurrence."""
        want = max(1, round(POINT_SPACING / max(kappa * spacing, 1e-12)))
        most = max(1, (count - 1) // (terms + 3))
        return int(min(want, most))

    def _sample(self, times: np.ndarray) -> None:
        points = self.measuring_points()
        if not points:
            return
        cont_idx = points["continuum"][0]
        if self.guide is not None:
            rows = []
            for t in times:
                self.guide.steps(t)
                rows.append(self.guide.displacement()[cont_idx])
            cont = np.array(rows)
        else:
            assert self.continuum is not None, "a modal continuum unless it's a waveguide"
            cont = self.continuum.outputs_many(times, cont_idx)
        assert self.mesh_body is not None, "a 1D medium has its mesh"
        mesh = self.mesh_body.outputs_many(times, points["mesh"][0])
        for name, values in (("continuum", cont), ("mesh", mesh)):
            w = self.windows[name]
            if w.landed:
                continue
            w.t.extend(times.tolist())
            w.rows.extend(list(values))
            span = 2 * PERIODS / self.drive.freq_hz * 1.05
            while w.t and w.t[-1] - w.t[0] > span:
                w.t.pop(0)
                w.rows.pop(0)

    def _measure(self) -> None:
        points = self.measuring_points()
        f = self.drive.freq_hz
        window = PERIODS / f
        for name, w in self.windows.items():
            if w.landed or len(w.t) < 2 * PERIODS * SAMPLES_A_PERIOD:
                continue
            t, rows = np.array(w.t), np.array(w.rows)
            if t[-1] - t[0] < 2 * window * (1 - 1e-9):
                continue
            _, spacing, stride = points[name]
            medium = self.setup.medium
            terms = 5 if isinstance(medium, Continuum) and medium.kind is Kind.BEAM else 3
            found, amps = [], []
            for start in (t[-1] - window, t[-1] - 2 * window):
                i0, i1 = np.searchsorted(t, [start - 1e-12 * window, start + window + 1e-12 * window])
                ts, ys = t[i0:i1], rows[i0:i1]
                taper = np.sin(math.pi * (ts - ts[0]) / (ts[-1] - ts[0])) ** 2  # Hann: less of the free modes
                e = (taper * np.exp(-1j * self.drive.omega * ts))[:, None]
                amplitudes = np.trapezoid(ys * e, ts, axis=0)
                amps.append(amplitudes)
                found.append(cb.wavenumber(amplitudes, spacing, terms, stride))
            if np.linalg.norm(amps[0] - amps[1]) > STEADY * np.linalg.norm(amps[0]):
                continue
            now, before = found
            if now is None or before is None or now.travels != before.travels:
                continue
            if now.travels and abs(now.kappa - before.kappa) > KAPPA_TOLERANCE * now.kappa:
                continue
            self.recorder.land(DispersionPoint(f, self._placed(name, now), name, now.travels, self.setup.key()))
            w.landed = True

    def _placed(self, name: str, found: cb.Wavenumber) -> float:
        """Where the plot places a wavenumber: a consistent or mixed beam mesh's past its first branch's top on
        the second, at 2π/h − κ."""
        s = self.setup
        c = s.medium
        if name != "mesh" or not isinstance(c, Continuum) or c.kind is not Kind.BEAM or s.mesh.scheme is Scheme.LUMPED:
            return found.kappa
        assert self.mesh is not None, "a 1D medium has its mesh"
        h = self.mesh.h
        top = float(dispersion(c, h, s.mesh.scheme, np.array([math.pi / h]))[0, 0])
        return 2 * math.pi / h - found.kappa if found.travels and self.drive.omega > top else found.kappa


def _mass_ratio(old: Continuum | Plate, new: Continuum | Plate) -> float:
    """μ_old/μ_new (a plate's ρh): what a heavier medium's velocity is scaled by to keep its momentum."""

    def mass(m: Continuum | Plate) -> float:
        return m.surface_mass if isinstance(m, Plate) else m.mass_per_length

    return mass(old) / mass(new)
