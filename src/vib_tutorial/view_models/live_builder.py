"""The Rotor builder's live run (#478 Phase 5): the rotor the reader built, spun up through its criticals, pushed and
tapped, changed as it runs.

The rotor is `core/rotor_builder.py`'s: M q'' + (C(Ω) + Ω G) q' + K(Ω) q = f, with the magnets' controllers' states
after q and q' (`Assembly.state_matrix`). It's stepped exactly, by the FOH update, in the Ritz basis the sweeps use
(`Assembly.basis`, q = T p: the lowest `REDUCED` undamped modes; the whole model when it has fewer DOFs), so a step
costs the same whatever the mesh. The speed's terms (G, the seals' swirl, the films' coefficients, the internal
damping's skew) are held over chunks in which the speed moves by at most `SPEED_STEP` of itself; the forces are
taken at every step's end, so the unbalance turns with the shaft exactly as it ramps. The motion is about where
gravity holds the rotor (its static sag left out: the films are linearized about it). A rotor with oil films takes
a new basis once the speed has moved past `BASIS_SPAN` of the one it was made at. Whenever the basis changes (that,
or a live edit) the motion's q and q' join the new one (`Assembly.basis`'s `keep`), so they carry over exactly.

The step is `STEPS_A_TURN` to a revolution, or `STEPS_A_MODE` to the first mode's period if that's shorter, and at
most `MAX_STEP`: the unbalance's turning and the lower whirls resolved, what the 3D view and the Bode points read.
At a steady speed it's whole steps of that size, the part of a step left over carried to the next `advance` (as
`stepping.StepClock` does): fitted to each frame's length instead, every frame's step was new and its maps (a
matrix exponential) made again, 4 ms a frame on a stubby shaft stepped at 40 us. A ramp's chunks are fitted to the
ramp: its speed, and so its maps, change chunk by chunk anyway.

What the reader does, and what each does to the run (the interaction logic, here rather than in Qt handlers):

- `start(rotor, rpm)`: from rest, heading for `rpm` at the ramp rate (`set_ramp`). The clock starts again; so do
  the Bode points.
- `set_speed(rpm)`: head for a new speed at the ramp rate.
- `push(node, force)`: the reader's hand on a node (N, f_x + i f_y), held until `push(node, 0)`: let go, it rings.
  `tap(node, impulse)`: a hammer's blow (N·s, J_x + i J_y): the momentum taken at once.
- `swing(mode, size)`: the run started from a whirl mode at the speed now (the old page's "swing mode n"), its
  largest translation `size`, moving: it whirls on in that mode, decaying or growing as its ζ says.
- `set_rotor(rotor)`: the rotor edited as it runs. If its mesh is the same (the nodes, the controllers' states) the
  motion carries on, by `Simulator.set_system`'s rules: every DOF keeps its displacement, the masses their
  momentum (the new velocities from the momentum the old M gave them). The energy that changes with it is booked
  (`jumps`). Otherwise (a section split or deleted, a part added, removed or moved, the element count, a magnet's
  controller changed) the run stops there, at rest (`set_rotor` returns False; the page pauses it).
- `advance(duration)`: run on. Once a node whirls past `TRIP` the run trips (`tripped`), as a machine's
  protection would.

What's drawn from it: `q` and `qdot` (every DOF now), `acceleration()`, `moments()` (each shaft element's bending
moment at its two ends), `bearing_forces()` (each bearing's push on the shaft), `part_forces(selection)` (the
forces on a disk or a bearing, cut free: the free-body diagram's). The record (`record`): the speed, the mark's
angle and every node's x and y, a sample a step. `sweeps`: the run's 1X vectors at every node, a revolution a point
(`core/rotor_sweep.RevolutionTracker`), one `Sweep` for each rotor the run has had: the Response tab's Bode built
by hand, over `unbalance_response`'s steady curve.

Working on it: Qt-free (the package's docstring); `tests/test_live_builder.py` checks the run against the steady
unbalance response and the whirl modes, the energy kept while undamped, the live changes' rules, a mesh change's
stop, the forces adding up to m a, the hand, the tap and the trip.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..core import foh
from ..core.rotor_builder import RPM, TWO_PI, Assembly, Basis, Rotor, Selection, assemble, modes
from ..core.rotor_builder_sweep import unbalance_load
from ..core.rotor_sweep import RevolutionTracker, TrackedSweep
from .live_run import LiveRun
from .record import SampleBuffer

STEPS_A_TURN = 48  # steps a revolution
STEPS_A_MODE = 32  # steps a period of the first mode
MAX_STEP = 2e-3  # s
SPEED_STEP = 0.01  # the share of itself the speed moves by in one chunk of held matrices
SPEED_FLOOR = 2.0  # rad/s: the least change a chunk is held over (slow, SPEED_STEP of the speed is tiny)
BASIS_SPAN = 0.25  # an oil-filmed rotor's basis is made again once the speed moves past this share of its own
MAX_STEPS = 40_000  # in one `advance`
RAMP = 500.0  # rpm/s, the default ramp rate
TRIP = 10e-3  # m: a node's whirl past which the run trips
CAPACITY = 60_000  # samples the record keeps


@dataclass
class Sweep:
    """The Bode points taken on one rotor: `tracked`, a revolution a row at every node; stale once it's changed."""

    tracked: TrackedSweep
    stale: bool = False


@dataclass(frozen=True)
class Jump:
    """A live change's energy (J): the stored energy after it less before (a softer shaft gives some back)."""

    t: float
    energy: float


@dataclass
class _Model:
    """The rotor's matrices, reduced: q = T p (T None: the whole model)."""

    assembly: Assembly
    basis: Basis | None
    omega: float  # rad/s: the speed the basis was made at
    M: np.ndarray  # reduced mass
    Minv: np.ndarray
    first: float  # rad/s: the first undamped mode at the basis's speed (0: none)
    load: np.ndarray  # the disks' unbalance per Ω², reduced: Tᴴ P (complex)
    maps: foh.MapCache = field(default_factory=lambda: foh.MapCache(24))

    @property
    def T(self) -> np.ndarray:
        return self.basis.T if self.basis is not None else np.eye(self.assembly.n)

    @property
    def r(self) -> int:
        return self.M.shape[0]


def _model(assembly: Assembly, omega: float, keep: tuple[np.ndarray, ...] = ()) -> _Model:
    """The model in its basis at speed Ω, the vectors `keep` (a motion carried over: its q, its q') added to it, so
    they're held exactly, not as near as the new modes come."""
    basis = assembly.basis(omega, keep=keep)
    T = basis.T if basis is not None else np.eye(assembly.n)
    M = T.T @ assembly.M @ T
    first = assembly.lowest_frequency(omega, basis)
    return _Model(assembly, basis, omega, M, np.linalg.inv(M), first, T.T @ unbalance_load(assembly.rotor))


def _layout(rotor: Rotor) -> tuple:
    """Where the parts are and what kinds: a change to it is a mesh change."""
    return (
        tuple(d.z for d in rotor.discs),
        tuple((b.z, b.kind, b.pedestal is not None) for b in rotor.bearings),
        tuple(s.z for s in rotor.seals),
    )


def _same_mesh(a: Rotor, b: Rotor, na: Assembly, nb: Assembly) -> bool:
    return (
        a.nodes.shape == b.nodes.shape
        and np.allclose(a.nodes, b.nodes)
        and _layout(a) == _layout(b)
        and na.n_control == nb.n_control
    )


class LiveBuilder(LiveRun):
    def __init__(self, rotor: Rotor | None = None, rpm: float = 0.0, at_speed: bool = False) -> None:
        self.ramp = RAMP * RPM  # rad/s²
        self.edits: list[float] = []
        self.jumps: list[Jump] = []
        self.sweeps: list[Sweep] = []
        self.start(rotor if rotor is not None else Rotor(), rpm, at_speed)

    # ------------------------------------------------------------- what the reader does
    def start(self, rotor: Rotor, rpm: float = 0.0, at_speed: bool = False) -> None:
        """From rest, heading for `rpm` (or already turning at it, still): the clock, the record and the Bode
        points start again."""
        self.rotor = rotor
        self.assembly = assemble(rotor)
        self.target = max(rpm, 0.0) * RPM
        self.omega = self.target if at_speed else 0.0
        self.phase = 0.0
        self._t = 0.0
        self.owed = 0.0  # s asked for and not yet stepped, under a step (at a steady speed)
        self._swing: tuple[tuple[int, float, float], float] | None = None  # `largest_swing`'s, for its key
        self.model = _model(self.assembly, self._basis_speed(self.target))
        self.z = np.zeros(2 * self.model.r + self.assembly.n_control)
        self.hand = np.zeros(self.assembly.n)
        self.tripped = False
        self.record = SampleBuffer(2 + 2 * rotor.points, CAPACITY)  # the speed, the mark, every point's x, its y
        self.changed_at = 0.0
        self.edits.clear()
        self.jumps.clear()
        self.sweeps = []
        self._new_sweep()

    def set_speed(self, rpm: float) -> None:
        self.target = max(rpm, 0.0) * RPM

    def set_ramp(self, rpm_per_s: float) -> None:
        self.ramp = max(rpm_per_s, 1e-6) * RPM

    def push(self, node: int, force: complex) -> None:
        """The hand on `node` (N, f_x + i f_y); 0 lets go."""
        self.hand = np.zeros(self.assembly.n)
        if force:
            self.hand[4 * node] = force.real
            self.hand[4 * node + 2] = force.imag
        self.mark_change()

    @property
    def held(self) -> bool:
        return bool(np.any(self.hand))

    def tap(self, node: int, impulse: complex) -> None:
        """A blow on `node` (N·s, J_x + i J_y): each mass takes its share of the momentum at once."""
        J = np.zeros(self.assembly.n)
        J[4 * node], J[4 * node + 2] = impulse.real, impulse.imag
        r = self.model.r
        self.z[r : 2 * r] += self.model.Minv @ (self.model.T.T @ J)
        self.mark_change()

    def swing(self, mode: int, size: float) -> bool:
        """Start the run from whirl mode `mode` at the speed now, its largest translation `size` (m), moving as it
        moves (False: there's no such mode)."""
        m = modes(self.assembly, self.omega, self.model.basis)
        if mode >= m.hz.size:
            return False
        shape = m.shapes[:, mode] * size
        lam = TWO_PI * m.hz[mode] * (-m.zeta[mode] / math.sqrt(max(1.0 - m.zeta[mode] ** 2, 1e-12)) + 1j)
        self._set_motion(shape.real, (lam * shape).real)
        self.z[2 * self.model.r :] = 0.0
        self.mark_change()
        return True

    def set_rotor(self, rotor: Rotor) -> bool:
        """The rotor edited as it runs: True if the motion carried on, False if its mesh changed and it stopped."""
        assembly = assemble(rotor)
        if not _same_mesh(self.rotor, rotor, self.assembly, assembly):
            self.start(rotor, self.target / RPM)
            return False
        before = self.energy()
        q, momentum = self.q, self.assembly.M @ self.qdot
        control = self.z[2 * self.model.r :].copy()
        self.rotor, self.assembly = rotor, assembly
        self.model = _model(assembly, self._basis_speed(self.omega), (q, np.linalg.solve(assembly.M, momentum)))
        self.z = np.zeros(2 * self.model.r + assembly.n_control)
        T, M = self.model.T, self.model.M
        r = self.model.r
        self.z[:r] = np.linalg.solve(M, T.T @ (assembly.M @ q))  # the mass-weighted fit of q
        self.z[r : 2 * r] = self.model.Minv @ (T.T @ momentum)  # the momentum kept
        self.z[2 * r :] = control
        self.jumps.append(Jump(self.t, self.energy() - before))
        for s in self.sweeps:
            s.stale = True
        self._new_sweep()
        self.mark_change()
        return True

    def clear_sweeps(self) -> None:
        self.sweeps = []
        self._new_sweep()

    # ------------------------------------------------------------- the state
    @property
    def t(self) -> float:
        return self._t

    @property
    def rpm(self) -> float:
        return self.omega / RPM

    @property
    def q(self) -> np.ndarray:
        return self.model.T @ self.z[: self.model.r]

    @property
    def qdot(self) -> np.ndarray:
        r = self.model.r
        return self.model.T @ self.z[r : 2 * r]

    def _set_motion(self, q: np.ndarray, qdot: np.ndarray) -> None:
        T, M, r = self.model.T, self.model.M, self.model.r
        self.z[:r] = np.linalg.solve(M, T.T @ (self.assembly.M @ q))
        self.z[r : 2 * r] = np.linalg.solve(M, T.T @ (self.assembly.M @ qdot))

    def _basis_speed(self, omega: float) -> float:
        return omega if self.assembly.films else 0.0

    def energy(self) -> float:
        """Kinetic plus strain (J): ½q'ᵀMq' + ½qᵀK_s q, K_s the stiffness's symmetric part at the speed now."""
        q, v = self.q, self.qdot
        K = self.assembly.stiffness(self.omega)
        return 0.5 * float(v @ self.assembly.M @ v) + 0.25 * float(q @ (K + K.T) @ q)

    def forcing(self, t: np.ndarray, omega: np.ndarray, phase: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """The loads on every DOF (len(t), n): the unbalance, U Ω² turning with the shaft (and U Ω̇ behind it as
        it speeds up: the shaft drags the heavy spot round), and the hand."""
        P = unbalance_load(self.rotor)
        turn = np.exp(1j * phase)[:, None]
        f = (((omega**2)[:, None] - 1j * alpha[:, None]) * P[None, :] * turn).real
        return f + self.hand[None, :]

    def acceleration(self) -> np.ndarray:
        """q'' now (n): from the state's derivative, the loads included."""
        r = self.model.r
        A = self.assembly.state_matrix(self.omega, self.model.basis)
        alpha = self._alpha(self.omega)
        f = self.forcing(np.array([self.t]), np.array([self.omega]), np.array([self.phase]), np.array([alpha]))[0]
        zdot = A @ self.z
        zdot[r : 2 * r] += self.model.Minv @ (self.model.T.T @ f)
        return self.model.T @ zdot[r : 2 * r]

    def _alpha(self, omega: float) -> float:
        gap = self.target - omega
        return 0.0 if abs(gap) < 1e-12 else math.copysign(self.ramp, gap)

    # ------------------------------------------------------------- stepping
    def _step(self, omega: float) -> float:
        h = MAX_STEP
        if omega > 0:
            h = min(h, TWO_PI / omega / STEPS_A_TURN)
        if self.model.first > 0:
            h = min(h, TWO_PI / self.model.first / STEPS_A_MODE)
        return h

    def _maps(self, omega: float, h: float):
        key = (round(omega, 6), round(h, 12))

        def make():
            r = self.model.r
            A = self.assembly.state_matrix(omega, self.model.basis)
            B = np.zeros((A.shape[0], r))
            B[r : 2 * r] = self.model.Minv
            return foh.foh_discretize(A, B, h)

        return self.model.maps.get(key, make)

    def advance(self, duration: float) -> int:
        """Run on `duration` s; the steps taken (0 once tripped)."""
        if self.tripped or duration <= 0:
            return 0
        end = self.t + self.owed + duration
        steps = 0
        while self.t < end - 1e-12 and steps < MAX_STEPS and not self.tripped:
            k = self._chunk(end, MAX_STEPS - steps)
            if k == 0:  # under a step left: owed to the next advance
                break
            steps += k
        self.owed = max(0.0, end - self.t) if steps < MAX_STEPS else 0.0  # past MAX_STEPS the rest is dropped
        return steps

    def _chunk(self, end: float, most: int) -> int:
        w0, target = self.omega, self.target
        if self.assembly.films and abs(w0 - self.model.omega) > BASIS_SPAN * max(self.model.omega, 50.0):
            q, v = self.q, self.qdot
            control = self.z[2 * self.model.r :].copy()
            self.model = _model(self.assembly, w0, (q, v))
            self.z = np.zeros(2 * self.model.r + self.assembly.n_control)
            self._set_motion(q, v)
            self.z[2 * self.model.r :] = control
        # the chunk: up to `end`, or until the speed has moved SPEED_STEP of itself
        alpha = self._alpha(w0)
        span = end - self.t
        if alpha:
            reach = abs(target - w0) / self.ramp
            span = min(span, reach, max(SPEED_STEP * w0, SPEED_FLOOR) / self.ramp)
        w_mid = w0 + alpha * span / 2
        h = self._step(max(w_mid, w0 + alpha * span))
        if alpha:  # a ramp's chunk, fitted to it
            k = max(1, min(most, math.ceil(span / h - 1e-9)))
            h = span / k if span / k <= h * (1 + 1e-9) else h
        else:  # steady: whole steps of h, the rest owed (the module's docstring)
            k = min(most, int(span / h + 1e-9))
            if k == 0:
                return 0
        Phi, G0, G1 = self._maps(w_mid, h)
        t = self.t + h * np.arange(k + 1)
        tau = t - self.t
        omega = w0 + alpha * tau
        if alpha:
            omega = np.clip(omega, min(w0, target), max(w0, target))
        phase = self.phase + w0 * tau + 0.5 * alpha * tau**2
        f = self.forcing(t, omega, phase, np.full(k + 1, alpha))
        u = f @ self.model.T  # the generalized forces, Tᵀ f
        z = foh.run(Phi, G0, G1, u, self.z)
        self.z = z[-1].copy()
        self._t = float(t[-1])
        self.omega = float(omega[-1]) if abs(target - omega[-1]) > 1e-9 else target
        self.phase = float(phase[-1])
        self._take(t[1:], omega[1:], phase[1:], z[1:])
        return k

    def _take(self, t: np.ndarray, omega: np.ndarray, phase: np.ndarray, z: np.ndarray) -> None:
        q = z[:, : self.model.r] @ self.model.T.T
        xs, ys = self.rotor.translations()
        x, y = q[:, xs], q[:, ys]  # every point's translations: each node's, then each pedestal's
        self.record.extend(t, np.column_stack([omega / RPM, phase, x, y]))
        self._tracker.feed(phase, omega, np.stack([x, y], axis=2))
        if np.hypot(x, y).max() > TRIP:
            self.tripped = True

    def _new_sweep(self) -> None:
        tracked = TrackedSweep(self.ramp / RPM, True)
        self.sweeps.append(Sweep(tracked))
        self._tracker = RevolutionTracker(tracked)

    # ------------------------------------------------------------- what's drawn
    def largest_swing(self, seconds: float) -> float:
        """The largest node translation over the record's last `seconds` (m): worked out once a frame, however
        many panels ask (the side view, the 3D view, the hand's reach), as squares and one root (np.hypot over a
        stubby shaft's 25,000 samples a second, three times a frame, was 8 ms)."""
        key = (self.record.size, self._t, seconds)
        if self._swing is None or self._swing[0] != key:
            _, y = self.record.window(seconds)
            n = self.rotor.points
            x, v = y[:, 2 : 2 + n], y[:, 2 + n : 2 + 2 * n]
            self._swing = (key, math.sqrt(float((x * x + v * v).max())) if y.size else 0.0)
        return self._swing[1]

    def moments(self) -> np.ndarray:
        """Each shaft element's bending moment at its two ends (n_elements, 2), N·m: the two planes' together."""
        q = self.q
        out = []
        for p in self.assembly.parts:
            if p.owner[0] != "section":
                continue
            fe = p.K @ q[list(p.dofs)]  # [x1, θx1, y1, θy1, x2, θx2, y2, θy2]'s end loads
            out.append((math.hypot(fe[1], fe[3]), math.hypot(fe[5], fe[7])))
        return np.array(out).reshape(-1, 2)

    def bearing_forces(self) -> np.ndarray:
        """Each bearing's push on the shaft now, f_x + i f_y (N): its springs, dampers, film or magnet."""
        return np.array([self.part_forces(("bearing", i))["net"] for i in range(len(self.rotor.bearings))])

    def part_forces(self, selection: Selection) -> dict[str, complex]:
        """The forces on a disk, or on the shaft at a bearing or a seal, cut free (N, f_x + i f_y), and their sum.

        A bearing or a seal: its `spring` (with a magnet's pull, k_m x, an oil film's or a seal's cross-coupled
        terms), its `damper` (and a magnet's controller's current, -k_i c x_c, as `control`); `net`, their sum, is
        its push on the shaft. A disk: its `unbalance`, the `shaft`'s push (what the rest of the rotor puts on
        its node: m a less the others), and `net` = m a. The disk's gyroscopic moment is `gyroscopic` (N·m, M_x +
        i M_y), apart: a moment, not a force. A pedestal (bearing i's): its `bearing`'s push, its support's
        `spring` and `damper`, and `net` = m a (`_pedestal_forces`)."""
        kind, i = selection
        q, v = self.q, self.qdot
        a = self.assembly
        if kind == "pedestal":
            return self._pedestal_forces(i)
        if kind in ("bearing", "seal"):
            part = next(p for p in a.parts if p.owner == selection)
            d = list(part.dofs)
            fs = -part.stiffness(self.omega) @ q[d]
            fd = -part.damping(self.omega) @ v[d]
            out = {"spring": complex(fs[0], fs[1]), "damper": complex(fd[0], fd[1])}
            control = 0j
            k = 2 * self.model.r
            for dof, _, m in a.axes:
                _, _, c = m.state_space()
                xc = self.z[k : k + c.size]
                if dof in d:
                    f = -m.current_gain * float(c @ xc)
                    control += f if dof == d[0] else 1j * f
                k += c.size
            out["control"] = control
            out["net"] = out["spring"] + out["damper"] + control
            return out
        disc = self.rotor.discs[i]
        node = self.rotor.node_at(disc.z)
        acc = self.acceleration()
        ma = disc.mass * complex(acc[4 * node], acc[4 * node + 2])
        u = disc.unbalance * np.exp(1j * (self.phase + disc.unbalance_angle))
        unbalance = u * (self.omega**2 - 1j * self._alpha(self.omega))
        hand = complex(self.hand[4 * node], self.hand[4 * node + 2])
        part = next(p for p in a.parts if p.owner == selection)
        d = list(part.dofs)
        moment = -self.omega * (part.G @ v[d])
        return {
            "unbalance": unbalance,
            "hand": hand,
            "shaft": ma - unbalance - hand,
            "net": ma,
            "gyroscopic": complex(moment[1], moment[3]),
        }

    def _pedestal_forces(self, i: int) -> dict[str, complex]:
        """Bearing i's pedestal cut free: the `bearing`'s push (the shaft's on it, back across the gap), its
        support's `spring` and `damper` from the ground, and `net` = m a, each way's mass its own."""
        p = self.rotor.pedestal_dof(i)
        assert p is not None, "a pedestal is picked only under a bearing on one"
        q, v, acc = self.q, self.qdot, self.acceleration()
        ped = self.rotor.bearings[i].pedestal
        assert ped is not None
        spring = -complex(ped.kx * q[p], ped.ky * q[p + 1])
        damper = -complex(ped.cx * v[p], ped.cy * v[p + 1])
        return {
            "bearing": -self.part_forces(("bearing", i))["net"],
            "spring": spring,
            "damper": damper,
            "net": complex(ped.mx * acc[p], ped.my * acc[p + 1]),
        }
