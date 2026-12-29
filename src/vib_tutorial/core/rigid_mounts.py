"""A rigid body on resilient mounts: its six coupled modes, the elastic center, and decoupling.

The *Rigid body on mounts* page. A `Body` is a uniform box of mass m whose center of mass is the origin, its edges
along x (length), y (width) and z (height), so its principal moments are I_xx = m(w² + h²)/12 and so on. It
moves as a rigid body: three translations u and three small rotations θ (roll about x, pitch about y, yaw about
z), q = (u, θ). A `Mount` at r (from the center of mass) is a spring with stiffness k_a along its own axis a and
k_s across it, K_m = k_s I + (k_a − k_s) a aᵀ. Its end moves u + θ × r = T q, T = [I, −[r]×], so

    K = Σ Tᵀ K_m T,   M = diag(m, m, m, I_xx, I_yy, I_zz),

and the modes come from K φ = ω² M φ (`modes`). Each mode's kinetic energy splits among the six coordinates,
M_ii φ_i² over the sum (`Modes.energy`): 100 % in one is a decoupled mode, the measure mount makers quote.

K's off-diagonal block K_tr = −Σ K_m [r]× couples translation to rotation. Taken about another point c, the
mounts sit at r − c and the block changes linearly with c; the point that makes it vanish, where a force
pushes the body straight and a moment only turns it, is the **elastic center** (`elastic_centre`: in general
no point quite does, so the least-squares one, with what's left; `plane_centres` gives each plane's). If it is the center of mass, and the box's
principal axes are the mounts' too, M and K are both block-diagonal and every mode is a pure translation or a
pure rotation.

`Layout` is the page's four mounts: at (±span − offset, ±track, −drop) from the center of mass, each leaning
`tilt` toward the middle in the y–z plane (a V, "focalized"), with k_a and k_s = `shear_ratio` k_a. Below the
center of mass (drop > 0) the mounts' shear couples sideways motion to roll and fore-and-aft to pitch; off
center (offset ≠ 0), bounce couples to pitch. Tilting the mounts raises the roll plane's elastic center to

    z_e = t(k_a − k_s) sin β cos β / (k_a sin²β + k_s cos²β)

above them (s_y the track, β the tilt; `roll_centre`), so at the tilt `focus_tilt` it reaches the center of mass
and lateral and roll decouple again: with u = tan β, h u² − t(1 − ρ)u + hρ = 0 (ρ = k_s/k_a, h the drop).

Working on it
-------------
`core/rigid_mounts.py` (the *Rigid body on mounts* page, `native/app/src/mounts_page.rs`, in Modes after
Complex modes; its own model, not the chain): a uniform box (`Body`, principal axes along x, y, z) on `Mount`s,
each K_m = k_s I + (k_a − k_s) a aᵀ at r from the center of mass, its end moving T q = u + θ × r: K = Σ Tᵀ K_m
T, M = diag(m, m, m, I), `modes` by `eigh`, each mode's kinetic energy split among the six coordinates
(`Modes.energy`, the decoupling figure). K's coupling block is linear in the reference point, so
`elastic_centre` is a least-squares solve (with what coupling is left) and `plane_centres` each plane's;
`Layout` is the page's four mounts (span, track, drop, offset, a tilt toward the middle in y–z), with the roll
plane's center and the focal tilt in closed form (`roll_centre`, `focus_tilt`; tests check both against K).
Driven (`Drive`: an unbalance turning round the crank axis, or a torque about it at an order of the speed; the
crank in the x–z plane), the mounts are hysteretic, K(1 + iη) (`dynamic_stiffness`, `response`), each mount's
force on the floor K_m(1 + iη) T q (`mount_forces`), and a force's size is its peak over a cycle (`amplitude`:
the larger principal value of [Re f, Im f], so a turning force reads its steady size, not √2 times it).
`spectrum` sweeps the speed, `participation` gives the modal forces, `torque_roll_axis` I⁻¹n.

Live (`view_models/live_mounts.py` steps it): each mount also has a damper along with its spring, C_m = βK_m
(`Layout.zeta`, `beta`: a pure bounce has the damping ratio ζ, a mode at ω has ζω/ω_b), and the crank is a disc of
polar inertia J_p (`Drive.spin_inertia`) whose spin h = J_pΩn, carried round as the body turns, adds a gyroscopic
G(Ω) = −[h]× to the rotations' equations (`Drive.gyroscopic`): M q'' + (C + G)q' + Kq = Q. `live_system` is that as
a state space with the mounts' forces on the floor, `loads_in_time` the load at each instant (with the motor's
reaction −J_pΩ'n while the speed changes), `spinning_modes` the undamped modes with the spin (complex where G
couples them; modes sharing a frequency turned back to the still ones), `carry` a live change's state (place,
momentum and angular momentum kept) and `corner_motion` how far the box's farthest corner moves. Both default to
zero, which leaves the hysteretic model above as it was; `spectrum` takes both. The page
animates the mode picked, or the forced response (the Show combo's last item, `FORCED`), at its own pace
(`SHOW_HZ`) on its own frame loop. `tests/test_rigid_mounts.py` checks K, the closed forms, Newton's balance
on the mounts' forces, the modal sum, and the trials' numbers.
"""

from __future__ import annotations

import dataclasses
import enum
import math
from dataclasses import dataclass

import numpy as np

from .modal import normal_modes
from .model import change_masses, second_order

DOF = ("x", "y", "z", "roll", "pitch", "yaw")
TWO_PI = 2.0 * math.pi


def cross_matrix(r) -> np.ndarray:
    """[r]×: [r]× v = r × v."""
    x, y, z = r
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


@dataclass(frozen=True)
class Body:
    """A uniform box, its center of mass at the origin."""

    mass: float = 20.0  # kg
    length: float = 0.6  # m, along x
    width: float = 0.5  # m, along y
    height: float = 0.6  # m, along z

    @property
    def inertia(self) -> tuple[float, float, float]:
        """(I_xx, I_yy, I_zz) about the center of mass (kg·m²)."""
        m, a, b, c = self.mass, self.length, self.width, self.height
        return m * (b * b + c * c) / 12.0, m * (a * a + c * c) / 12.0, m * (a * a + b * b) / 12.0

    def mass_matrix(self) -> np.ndarray:
        return np.diag([self.mass] * 3 + list(self.inertia))


@dataclass(frozen=True)
class Mount:
    """A spring at `position` (m, from the center of mass): `axial` along its unit `axis`, `shear` across it."""

    position: tuple[float, float, float]
    axial: float  # N/m
    shear: float  # N/m
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def stiffness(self) -> np.ndarray:
        """K_m = k_s I + (k_a − k_s) a aᵀ (3 × 3)."""
        a = np.array(self.axis)
        return self.shear * np.eye(3) + (self.axial - self.shear) * np.outer(a, a)

    def transform(self, about=(0.0, 0.0, 0.0)) -> np.ndarray:
        """T (3 × 6): the mount's end moves T q, q = (u, θ) about the point `about`."""
        return np.hstack([np.eye(3), -cross_matrix(np.array(self.position) - np.array(about))])


def stiffness_matrix(mounts, about=(0.0, 0.0, 0.0)) -> np.ndarray:
    """K = Σ Tᵀ K_m T (6 × 6), its coordinates about the point `about`."""
    K = np.zeros((6, 6))
    for mount in mounts:
        T = mount.transform(about)
        K += T.T @ mount.stiffness() @ T
    return K


@dataclass(frozen=True)
class Modes:
    """The six modes: frequencies (Hz, ascending), shapes (6 × 6, columns, mass-normalized) and the kinetic
    energy's split among x, y, z, roll, pitch, yaw (6 × 6: rows the coordinates, columns the modes)."""

    frequencies: np.ndarray
    shapes: np.ndarray
    energy: np.ndarray

    def dominant(self, mode: int) -> int:
        """The coordinate with most of a mode's kinetic energy."""
        return int(np.argmax(self.energy[:, mode]))

    def name(self, mode: int) -> str:
        """'roll 97 %, y 3 %': the coordinates with at least 1 % of a mode's kinetic energy, most first."""
        share = self.energy[:, mode]
        order = [i for i in np.argsort(share)[::-1] if share[i] >= 0.01]
        return ", ".join(f"{DOF[i]} {100 * share[i]:.0f} %" for i in order)


def modes(body: Body, mounts) -> Modes:
    """The rigid body's six modes on its mounts."""
    M = body.mass_matrix()
    lam, phi = normal_modes(stiffness_matrix(mounts), M)
    lam = np.maximum(lam, 0.0)
    kinetic = np.diag(M)[:, None] * phi * phi
    return Modes(np.sqrt(lam) / TWO_PI, phi, kinetic / kinetic.sum(axis=0))


def coupling(mounts, about=(0.0, 0.0, 0.0)) -> np.ndarray:
    """K's translation–rotation block (3 × 3) about the point `about`."""
    return stiffness_matrix(mounts, about)[:3, 3:]


def elastic_centre(mounts) -> tuple[np.ndarray, float]:
    """The point about which the coupling block vanishes (least squares, as it is linear in the point), and the
    coupling left there over the coupling about the origin (0 where there is a true elastic center)."""
    base = coupling(mounts)
    columns = [(coupling(mounts, e) - base).ravel() for e in np.eye(3)]
    A = np.stack(columns, axis=1)
    point = np.linalg.lstsq(A, -base.ravel(), rcond=None)[0]
    left = float(np.linalg.norm(coupling(mounts, point)))
    whole = float(np.linalg.norm(base))
    return point, left / whole if whole > 0 else 0.0


def plane_centres(mounts) -> tuple[float, tuple[float, float]]:
    """Each plane's elastic center, where a force in the plane neither turns nor is turned by the body: the roll
    plane's height z (K's y–roll entry vanishes about it) and the pitch plane's (x, z) (its x–pitch and z–pitch
    entries vanish). Each entry is linear in the point, so each is a small linear solve. NaN where a plane has
    none (no stiffness to couple)."""

    def entry(point, i, j):
        return stiffness_matrix(mounts, point)[i, j]

    origin = np.zeros(3)
    ez, ex = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    a0 = entry(origin, 1, 3)
    slope = entry(ez, 1, 3) - a0
    roll = -a0 / slope if slope else math.nan
    rows = []
    for i in (0, 2):
        b0 = entry(origin, i, 4)
        rows.append((entry(ex, i, 4) - b0, entry(ez, i, 4) - b0, -b0))
    A = np.array([r[:2] for r in rows])
    b = np.array([r[2] for r in rows])
    if abs(np.linalg.det(A)) < 1e-12 * max(np.abs(A).max(), 1e-300) ** 2:
        return roll, (math.nan, math.nan)
    x, z = np.linalg.solve(A, b)
    return roll, (float(x), float(z))


class Sweep(enum.Enum):
    DROP = "Mounts' drop below the center of mass"
    TILT = "Mounts' tilt"
    OFFSET = "Center of mass's offset"
    SHEAR = "Shear over axial stiffness"


SWEEPS = tuple(Sweep)


@dataclass(frozen=True)
class Layout:
    """Four mounts under a box: at (±span − offset, ±track, −drop), each tilted toward the middle in y–z."""

    body: Body = Body()
    span: float = 0.25  # m, half the mounts' spacing along x
    track: float = 0.12  # m, half the spacing along y
    drop: float = 0.0  # m, how far below the center of mass they sit
    offset: float = 0.0  # m, how far the center of mass sits ahead (+x) of the mounts' middle
    tilt: float = 0.0  # rad, each mount's axis leaning toward the middle (a V seen from the front)
    stiffness: float = 50e3  # N/m, each mount's along its axis
    shear_ratio: float = 0.25  # k_s/k_a
    zeta: float = 0.0  # each mount's damper, C_m = βK_m, set so a pure bounce has this damping ratio

    def mounts(self) -> tuple[Mount, ...]:
        s, c = math.sin(self.tilt), math.cos(self.tilt)
        out = []
        for sx in (1.0, -1.0):
            for sy in (1.0, -1.0):
                out.append(
                    Mount(
                        (sx * self.span - self.offset, sy * self.track, -self.drop),
                        self.stiffness,
                        self.shear_ratio * self.stiffness,
                        (0.0, -sy * s, c),  # up and in: the pair's axes meet above the middle
                    )
                )
        return tuple(out)

    def modes(self) -> Modes:
        return modes(self.body, self.mounts())

    def beta(self) -> float:
        """β (s), each mount's damper over its spring, C_m = βK_m: 2ζ/ω_b, ω_b = √(4k_a/m) the bounce of the
        box on level mounts, so a pure bounce has the damping ratio ζ (each mount's axial c = ζ√(k_a m), the
        Single oscillator's 2ζ√(km) with a quarter of the mass on each). A mode at ω has ζω/ω_b."""
        return 2.0 * self.zeta / math.sqrt(4.0 * self.stiffness / self.body.mass)

    def damping(self) -> np.ndarray:
        """C = Σ Tᵀ C_m T = βK (6 × 6): the mounts' dampers, each along with its spring."""
        return self.beta() * stiffness_matrix(self.mounts())

    def roll_centre(self) -> float:
        """The roll plane's elastic center's height (m) above the mounts: t(k_a − k_s) sin β cos β /
        (k_a sin²β + k_s cos²β), where a sideways force through it doesn't roll the body."""
        s, c = math.sin(self.tilt), math.cos(self.tilt)
        ka, ks = self.stiffness, self.shear_ratio * self.stiffness
        return self.track * (ka - ks) * s * c / (ka * s * s + ks * c * c)

    def focus_tilt(self) -> float:
        """The tilt (rad) that puts the roll plane's elastic center at the center of mass, decoupling lateral
        from roll: the smaller root of h u² − t(1 − ρ)u + hρ = 0, u = tan β. NaN if there is none (the mounts too
        far below, or too stiff in shear); 0 if they are level with the center of mass already."""
        h, t, rho = self.drop, self.track, self.shear_ratio
        if h <= 0:
            return 0.0
        disc = (t * (1 - rho)) ** 2 - 4 * h * h * rho
        if disc < 0:
            return math.nan
        return math.atan((t * (1 - rho) - math.sqrt(disc)) / (2 * h))

    def with_(self, sweep: Sweep, value: float) -> Layout:
        """The layout with one quantity swept (lengths in m, the tilt in rad)."""
        field = {Sweep.DROP: "drop", Sweep.TILT: "tilt", Sweep.OFFSET: "offset", Sweep.SHEAR: "shear_ratio"}[sweep]
        return Layout(**{**self.__dict__, field: value})


def sweep(layout: Layout, which: Sweep, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The six frequencies (Hz, len(values) × 6, ascending) and each mode's dominant coordinate as one quantity
    changes."""
    freqs = np.empty((len(values), 6))
    dominant = np.empty((len(values), 6), dtype=int)
    for i, v in enumerate(values):
        m = layout.with_(which, float(v)).modes()
        freqs[i] = m.frequencies
        dominant[i] = [m.dominant(j) for j in range(6)]
    return freqs, dominant


# ------------------------------------------------------------------ the forced response
class Excitation(enum.Enum):
    UNBALANCE = "A rotating unbalance"
    TORQUE = "A torque about the crank"


EXCITATIONS = tuple(Excitation)


@dataclass(frozen=True)
class Drive:
    """What the machine does to itself at `rpm`: an unbalance m_e e turning about the crank axis through `at`,
    or a torque T cos(n Ω t) about the crank axis (n the `order`: a four-stroke four-cylinder's firing is the
    2nd). The crank axis lies in the x–z plane, `crank` (rad) up from x."""

    kind: Excitation = Excitation.UNBALANCE
    rpm: float = 1500.0
    unbalance: float = 0.002  # kg·m, m_e e
    at: tuple[float, float, float] = (0.1, 0.0, 0.1)  # m, where the unbalance turns, from the center of mass
    torque: float = 10.0  # N·m
    order: int = 2
    crank: float = 0.0  # rad
    spin_inertia: float = 0.0  # kg·m², J_p: the disc's (the crank's) about its axis, spinning at the speed

    def axis(self) -> np.ndarray:
        """n, the crank axis."""
        return np.array([math.cos(self.crank), 0.0, math.sin(self.crank)])

    def frequency(self, rpm: float | None = None) -> float:
        """ω (rad/s) the load turns at: Ω for the unbalance, nΩ for the torque."""
        speed = (self.rpm if rpm is None else rpm) * TWO_PI / 60.0
        return speed if self.kind is Excitation.UNBALANCE else self.order * speed

    def load(self, rpm: float | None = None) -> np.ndarray:
        """The generalized force Q (6, complex; the load is Re(Q e^{iωt})) about the center of mass: the
        unbalance's m_e eΩ²(u − i v), u and v across the crank axis, with its moment r × F; or the torque T n."""
        n = self.axis()
        if self.kind is Excitation.TORQUE:
            return np.concatenate([np.zeros(3), self.torque * n]).astype(complex)
        speed = (self.rpm if rpm is None else rpm) * TWO_PI / 60.0
        u = np.array([0.0, 1.0, 0.0])
        v = np.cross(n, u)
        F = self.unbalance * speed * speed * (u - 1j * v)
        return np.concatenate([F, np.cross(np.array(self.at), F)])

    def gyroscopic(self, rpm: float | None = None) -> np.ndarray:
        """G (6 × 6, skew): the disc's spin h = J_pΩn, carried round as the body turns, puts θ' × h = −[h]×θ' in
        the body's equations, M q'' + (C + G)q' + Kq = Q (a turn about an axis across n tips h, which takes a
        moment about the third axis: pitch and yaw couple for a crank along x)."""
        speed = (self.rpm if rpm is None else rpm) * TWO_PI / 60.0
        G = np.zeros((6, 6))
        G[3:, 3:] = -cross_matrix(self.spin_inertia * speed * self.axis())
        return G

    def loads(self, rpm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`load` and `frequency` at every speed in `rpm` at once: Q (len(rpm), 6) and ω (len(rpm))."""
        rpm = np.asarray(rpm, dtype=float)
        speed = rpm * TWO_PI / 60.0
        if self.kind is Excitation.TORQUE:
            return np.tile(self.load(), (rpm.size, 1)), self.order * speed
        unit = self.load(60.0 / TWO_PI)  # the load at Ω = 1 rad/s: it scales with Ω²
        return (speed * speed)[:, None] * unit[None], speed


def dynamic_stiffness(body: Body, mounts, loss: float, omega: float) -> np.ndarray:
    """Z(ω) = K(1 + iη) − ω²M: each mount's rubber with a loss factor η (hysteretic damping, as the Damping
    models page's: the same loss per cycle at every frequency)."""
    return stiffness_matrix(mounts) * (1 + 1j * loss) - omega * omega * body.mass_matrix()


def response(body: Body, mounts, loss: float, omega: float, load: np.ndarray) -> np.ndarray:
    """q (6, complex): the steady motion Re(q e^{iωt}) under the load, Z(ω) q = Q."""
    return np.linalg.solve(dynamic_stiffness(body, mounts, loss, omega), load)


def mount_forces(mounts, loss: float, q: np.ndarray) -> np.ndarray:
    """Each mount's force on the floor (n, 3, complex): K_m(1 + iη) T q."""
    return np.array([(1 + 1j * loss) * (m.stiffness() @ (m.transform() @ q)) for m in mounts])


def amplitude(vectors: np.ndarray) -> np.ndarray:
    """The largest |Re(f e^{iωt})| over a cycle of complex vectors f = a + ib (..., 3): the larger principal value
    of [a b], √((|a|² + |b|² + √((|a|² − |b|²)² + 4(a·b)²))/2). |a| for a force along one line (b ∥ a); for one
    turning round at a steady size (|a| = |b|, a ⟂ b), that size."""
    a, b = np.real(vectors), np.imag(vectors)
    aa, bb, ab = np.sum(a * a, axis=-1), np.sum(b * b, axis=-1), np.sum(a * b, axis=-1)
    return np.sqrt(0.5 * (aa + bb + np.sqrt((aa - bb) ** 2 + 4 * ab * ab)))


@dataclass(frozen=True)
class Spectrum:
    """The forced response over a range of speeds: each mount's force and the floor's total (N, amplitudes),
    and the load's own force (the floor's if the machine were bolted down)."""

    rpm: np.ndarray
    mounts: np.ndarray  # (len(rpm), 4)
    total: np.ndarray
    applied: np.ndarray


def spectrum(layout: Layout, loss: float, drive: Drive, rpm: np.ndarray) -> Spectrum:
    """The forced response at every speed in `rpm` at once: Z(ω) q = Q solved for all of them in one batch, K, M
    and each mount's K_m T_m built once (a Python loop rebuilt them per speed, ~80 ms a redraw; #409 P-9). The
    mounts' rubber has the loss factor η (`loss`), their dampers βK (`Layout.zeta`), and the disc's spin adds its
    gyroscopic G(Ω): Z = K(1 + iη + iωβ) + iωG(Ω) − ω²M, each mount's force on the floor K_m(1 + iη + iωβ)T q."""
    rpm = np.asarray(rpm, dtype=float)
    mounts = layout.mounts()
    K, M = stiffness_matrix(mounts), layout.body.mass_matrix()
    Q, omega = drive.loads(rpm)
    rubber = 1 + 1j * loss + 1j * omega * layout.beta()  # (speeds,)
    G1 = drive.gyroscopic(60.0 / TWO_PI)  # at Ω = 1 rad/s: it scales with Ω
    spin = rpm * TWO_PI / 60.0
    Z = rubber[:, None, None] * K[None] + (1j * omega * spin)[:, None, None] * G1[None]
    Z = Z - (omega * omega)[:, None, None] * M[None]
    q = np.linalg.solve(Z, Q[..., None])[..., 0]
    KT = np.array([m.stiffness() @ m.transform() for m in mounts]).reshape(len(mounts), 3, 6)
    f = rubber[:, None, None] * np.einsum("mij,nj->nmi", KT, q)  # (speeds, mounts, 3)
    return Spectrum(rpm, amplitude(f), amplitude(f.sum(axis=1)), amplitude(Q[:, :3]))


def participation(modes: Modes, load: np.ndarray) -> np.ndarray:
    """How hard the load drives each mode: |φ_jᵀ Q| over the largest (each mode's modal force)."""
    drive = np.abs(modes.shapes.T @ load)
    return drive / drive.max() if drive.max() > 0 else drive


def torque_roll_axis(body: Body, axis: np.ndarray) -> np.ndarray:
    """The torque roll axis: a free body under a torque about n turns about I⁻¹n (unit vector), not n, unless n
    is a principal axis. Engine mounts are aimed at it."""
    a = np.asarray(axis) / np.array(body.inertia)
    return a / np.linalg.norm(a)


# ------------------------------------------------------------------ live: stepped in time


@dataclass(frozen=True)
class LiveSystem:
    """z' = A z + B Q, z = (q, q'), driven by the generalized force Q (6: the force on the center of mass and the
    moment about it); the mounts' forces on the floor are D z (12: mount i's is rows 3i to 3i + 2)."""

    A: np.ndarray
    B: np.ndarray
    D: np.ndarray


def live_system(layout: Layout, drive: Drive, rpm: float) -> LiveSystem:
    """The box on its mounts as a state space, the disc spinning at `rpm`: M q'' + (C + G(Ω))q' + Kq = Q."""
    mounts = layout.mounts()
    K, M, C = stiffness_matrix(mounts), layout.body.mass_matrix(), layout.damping()
    G = drive.gyroscopic(rpm)
    A, B = second_order(M, C, K, G)
    KT = np.vstack([m.stiffness() @ m.transform() for m in mounts])  # (12, 6)
    return LiveSystem(A, B, np.hstack([KT, layout.beta() * KT]))


def loads_in_time(drive: Drive, speed: np.ndarray, phase: np.ndarray, accel: np.ndarray) -> np.ndarray:
    """Q (len(speed), 6) at each instant, the shaft at `speed` (rad/s), turned through `phase` (rad) and speeding up
    at `accel` (rad/s²): the unbalance m_e e(Ω² r̂ + Ω' t̂), r̂ = u cos φ + v sin φ round the crank axis (at a
    steady speed Re(`Drive.load` e^{iφ})), with its moment about the center of mass; or the torque T cos(nφ) about
    the crank. Either way the disc's motor, speeding it up, turns the body back by −J_pΩ'n."""
    n = drive.axis()
    u = np.array([0.0, 1.0, 0.0])
    v = np.cross(n, u)
    Q = np.zeros((speed.size, 6))
    if drive.kind is Excitation.TORQUE:
        Q[:, 3:] = (drive.torque * np.cos(drive.order * phase))[:, None] * n[None]
    else:
        c, s = np.cos(phase), np.sin(phase)
        radial = c[:, None] * u[None] + s[:, None] * v[None]
        along = -s[:, None] * u[None] + c[:, None] * v[None]
        F = drive.unbalance * ((speed * speed)[:, None] * radial + accel[:, None] * along)
        Q[:, :3] = F
        Q[:, 3:] = np.cross(np.array(drive.at)[None], F)
    Q[:, 3:] -= (drive.spin_inertia * accel)[:, None] * n[None]
    return Q


@dataclass(frozen=True)
class SpinningModes:
    """The undamped modes with the disc spinning: frequencies (Hz, ascending), each one's state (12 × 6, complex:
    z = Re(ψ e^{iωt}) swings in that mode alone, its largest displacement real) and its kinetic energy's split among
    the six coordinates (as `Modes.energy`, from |φ|²)."""

    frequencies: np.ndarray
    states: np.ndarray
    energy: np.ndarray

    def name(self, mode: int) -> str:
        """'roll 97 %, y 3 %', as `Modes.name`."""
        share = self.energy[:, mode]
        order = [i for i in np.argsort(share)[::-1] if share[i] >= 0.01]
        return ", ".join(f"{DOF[i]} {100 * share[i]:.0f} %" for i in order)


SAME_FREQUENCY = 1e-6  # relative: modes this close share a frequency, and are told apart by the still ones


def spinning_modes(layout: Layout, drive: Drive, rpm: float) -> SpinningModes:
    """The six modes of M q'' + G(Ω)q' + Kq = 0 (no damping). Worked in the still modes' coordinates η (q = Φη):
    η'' + gη' + Λη = 0, g = ΦᵀGΦ skew, whose state matrix has eigenvalues ±iω. With no spin they are `modes`'
    own, (φ, iωφ); spinning, G turns the shapes it couples complex, a whirl, and pushes their frequencies apart.
    Modes that share a frequency (the level box's x and y) are any mix of each other to an eigensolver, so each
    such group is turned back to the still modes nearest it."""
    still = modes(layout.body, layout.mounts())
    Phi = still.shapes
    w = TWO_PI * still.frequencies
    g = Phi.T @ drive.gyroscopic(rpm) @ Phi
    if not np.any(g):
        psi = np.vstack([np.eye(6), 1j * np.diag(w)]).astype(complex)
        lam = 1j * w
    else:
        S = np.block([[np.zeros((6, 6)), np.eye(6)], [-np.diag(w * w), -g]])
        lam, vecs = np.linalg.eig(S)
        keep = np.argsort(lam.imag)[6:]  # the six with ω > 0, slowest first
        lam, psi = lam[keep], vecs[:, keep]
        psi = _aligned(lam.imag, psi, w)
    # Each mode's largest displacement real and positive, its displacement part at most 1.
    for r in range(6):
        i = int(np.argmax(np.abs(psi[:6, r])))
        psi[:, r] *= np.exp(-1j * np.angle(psi[i, r])) / np.abs(psi[i, r])
    states = np.vstack([Phi @ psi[:6], Phi @ psi[6:]])
    M = np.diag(layout.body.mass_matrix())
    kinetic = M[:, None] * np.abs(states[:6]) ** 2
    return SpinningModes(np.abs(lam.imag) / TWO_PI, states, kinetic / kinetic.sum(axis=0))


def _aligned(omega: np.ndarray, psi: np.ndarray, still: np.ndarray) -> np.ndarray:
    """psi with each group of modes at one frequency turned to the still modes (unit η, at the nearest frequencies)
    it spans: a least-squares fit of those modes' states within the group's."""
    psi = psi.copy()
    used: set[int] = set()
    r = 0
    while r < len(omega):
        group = [r]
        while group[-1] + 1 < len(omega) and abs(omega[group[-1] + 1] - omega[r]) <= SAME_FREQUENCY * omega[r]:
            group.append(group[-1] + 1)
        if len(group) > 1:
            near = [int(i) for i in np.argsort(np.abs(still - omega[r])) if int(i) not in used][: len(group)]
            used.update(near)
            ref = np.zeros((psi.shape[0], len(group)), dtype=complex)
            for j, i in enumerate(near):
                ref[i, j] = 1.0
                ref[6 + i, j] = 1j * still[i]
            V = psi[:, group]
            psi[:, group] = V @ np.linalg.lstsq(V, ref, rcond=None)[0]
        r = group[-1] + 1
    return psi


def corner_motion(body: Body, q: np.ndarray) -> float:
    """The largest distance a corner of the box moves (m) under the small displacement q: |u + θ × r| at most."""
    half = np.array([body.length, body.width, body.height]) / 2.0
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
    q = np.asarray(q)
    moved = q[None, :3] + np.cross(q[None, 3:], corners)
    return float(np.max(np.linalg.norm(moved, axis=1)))


def carry(old: Layout, new: Layout, z: np.ndarray) -> np.ndarray:
    """The state after a change from `old` to `new` while it runs (#478 item 4, as `Simulator.set_system`): the box
    keeps its place. A change of its mass adds or takes material evenly, at its size: a heavier box captures its
    extra at rest, keeping its momentum and its angular momentum about its center of mass, and a lighter one drops a
    piece at its speed and spin (`change_masses`; I goes as m). A change of its size, at its mass, only spreads the
    material differently, so nothing arrives or leaves: its angular momentum I ω is kept (a box made longer turns
    slower about its long-ways axes, as a skater with arms out). Both at once: the mass first, then the size. The
    mounts moved, stiffened or tilted carry on from where the box is."""
    q = np.asarray(z[:6], dtype=float)
    massed = dataclasses.replace(old.body, mass=new.body.mass)  # the new mass at the old size
    v = change_masses(np.diag(old.body.mass_matrix()), np.diag(massed.mass_matrix()), z[6:]).rates
    v[3:] *= np.array(massed.inertia) / np.array(new.body.inertia)  # the new size: L = I ω kept
    return np.concatenate([q, v])
