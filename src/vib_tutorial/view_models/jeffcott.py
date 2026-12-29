"""What the Jeffcott rotor page shows (#478 Phase 5), worked out from the live rotor with no Qt: one function per
panel.

- `body`: what the 3D view draws (`native/app/src/rotor_drawn.rs`' `RotorView`, which magnifies the whirl itself): the
  displacements, the mark's angle, the orbits of the last revolutions at each station (bearing A, the disk,
  midspan, bearing B); now, or as recorded when scrubbing back. `hand_force`: a drag on the disk as a push.
- `free_body`: the disk cut free, seen end on (#478 item 2): the unbalance's pull at the heavy spot's angle, the
  shaft's spring, the damping, gravity and the hand's push (and, on Rotor stability's rotors, the cross-coupled
  push and a ring's), each where it acts, and their sum m a; the bearings'
  axis marked where it is from the disk's center, so the shaft's spring is seen pulling the disk back toward it
  and, through a critical, swinging round from behind the heavy spot to opposite it.
- `response`: the Bode plot built from the run (#478 item 3): the 1X amplitude and phase at the picked station
  and probe, a revolution a point, the current rotor's and the changed ones' apart, and, asked for, the steady
  response and the critical speeds; the polar plot from the same points.
- `campbell`: the Campbell diagram built by hand: each ring's peaks at the speed it rang at, forward and backward,
  and the 1X line; asked for, the whirl modes' branches and the critical speeds.
- `balancing`: the balancing log (`BalanceLog`): each run's weights and reading, the influence coefficients once
  the runs tell the planes apart, and the correction they call for.
- `strip`, `readout`: the disk's whirl and the speed against time; what the run is doing, in words.
- `element_names`, `element_boxes`, `edited`: the picked part's boxes (the disk, the shaft, a bearing), as
  Torsional's.

Working on it: Qt-free (the package's docstring); `tests/test_live_rotor.py` checks the panels with the live
model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from ..core.rotor import XD, PlaneWeight, RotorSystem
from ..core.rotor_balance import corrections
from ..core.rotor_modes import campbell as whirl_branches
from ..core.rotor_modes import whirl_modes
from ..core.rotor_simulator import RPM
from ..core.rotor_sweep import STATIONS, phase_degrees, probe, sag_at, steady_vectors
from .free_body import Arrow, ArrowScale, FreeBody, Outline, force
from .live_rotor import COL, STATION_NAMES, LiveRotor
from .text import fmt, number

SWING = 0.5  # the 3D view's units: the largest whirl is magnified to this (`vib_models::jeffcott::SWING`, which `rotor_drawn.rs` uses)
DISK_R = 0.5  # the free-body diagram's disk's radius
AXIS_ROOM = 0.35  # the free-body diagram's units: the largest whirl puts the bearings' axis this far off
ORBIT_REVS = 3  # revolutions of orbit drawn
MEASURE_REVS = 10  # revolutions a balancing run's reading is the mean of
STEADY = 0.005  # a reading's speed must hold within this share
DIRECTIONS = ("x", "y")  # the probes: horizontal and vertical
ELEMENTS = ("Disk", "Shaft", "Bearing A", "Bearing B")


# ----------------------------------------------------------------- the picked part's boxes
@dataclass(frozen=True)
class Box:
    """One of the picked part's boxes: its label, unit, value as shown, the field's scale (SI = shown × scale),
    range, decimals and tooltip."""

    label: str
    unit: str
    value: float
    scale: float
    low: float
    high: float
    decimals: int
    tip: str


TIPS = {
    "mass": "<p>The disk's mass m. Changed as it runs, its momentum is kept: heavier, its whirl slows at once.</p>",
    "position": "<p>Where the disk sits, as a share of the span a/L: 0.5 is midspan, where it whirls without "
    "tilting; off center it tilts as it whirls, and the spin's gyroscopic moment shows; past 1 it overhangs "
    "bearing B.</p>",
    "unbalance": "<p>The disk's mass unbalance U = m e: its mass times how far its center of mass sits off the "
    "shaft's axis (g·mm). It pulls the disk round with the shaft, a force UΩ² turning with it.</p>",
    "diameter": "<p>The shaft's diameter d. Its bending stiffness goes as d⁴: twice as thick is sixteen times as "
    "stiff.</p>",
    "length": "<p>The span L between the bearings. The shaft's stiffness at midspan goes as 1/L³.</p>",
    "kx": "<p>The support's stiffness sideways (x). Unequal to its stiffness up and down, the critical speed "
    "splits in two.</p>",
    "ky": "<p>The support's stiffness up and down (y).</p>",
    "c": "<p>The support's damping, both ways: it damps the journal, and through the shaft the disk.</p>",
}


def element_names(system: RotorSystem) -> list[str]:
    return list(ELEMENTS)


def rest_hz(system: RotorSystem, count: int = 3) -> list[float]:
    """What the rotor rings at, at rest (Hz): its first `count` lightly damped natural frequencies, the
    forward and backward whirls' one."""
    m = whirl_modes(system, 0.0)
    out: list[float] = []
    for f, z in zip(m.freq_hz, m.zeta):
        if z < CRITICAL_ZETA and all(abs(f - g) > 1e-3 * f for g in out):
            out.append(float(f))
    return out[:count]


def element_boxes(system: RotorSystem, element: int, hidden: bool = False) -> tuple[Box, ...]:
    """The picked part's boxes: the disk's m, a/L and U (not when `hidden`: balancing blind); the shaft's d and L;
    a bearing's k_x, k_y and c."""
    if element == 0:
        disk = (
            Box("Mass m:", " kg", system.disc_mass, 1.0, 0.05, 100.0, 2, TIPS["mass"]),
            Box("Position a/L:", "", system.position, 1.0, -0.6, 1.6, 2, TIPS["position"]),
            Box("Unbalance U:", " g·mm", system.unbalance * 1e6, 1e-6, 0.0, 1e4, 1, TIPS["unbalance"]),
        )
        return disk[:2] if hidden else disk
    if element == 1:
        return (
            Box("Diameter d:", " mm", system.diameter * 1e3, 1e-3, 2.0, 200.0, 1, TIPS["diameter"]),
            Box("Span L:", " m", system.length, 1.0, 0.1, 5.0, 2, TIPS["length"]),
        )
    b = system.bearing_a if element == 2 else system.bearing_b
    return (
        Box("Stiffness kₓ:", " kN/m", b.kx / 1e3, 1e3, 0.1, 1e6, 1, TIPS["kx"]),
        Box("Stiffness k_y:", " kN/m", b.ky / 1e3, 1e3, 0.1, 1e6, 1, TIPS["ky"]),
        Box("Damping c:", " N·s/m", b.cx, 1.0, 0.0, 1e5, 1, TIPS["c"]),
    )


def edited(system: RotorSystem, element: int, which: int, shown: float) -> RotorSystem:
    """`system` with the picked part's box `which` set to `shown` (in the box's units)."""
    value = shown * element_boxes(system, element)[which].scale
    if element == 0:
        return system.with_(**{("disc_mass", "position", "unbalance")[which]: value})
    if element == 1:
        return system.with_(**{("diameter", "length")[which]: value})
    name = "bearing_a" if element == 2 else "bearing_b"
    b = getattr(system, name)
    b = (replace(b, kx=value), replace(b, ky=value), replace(b, cx=value, cy=value))[which]
    return system.with_(**{name: b})


# ----------------------------------------------------------------- the body
@dataclass(frozen=True)
class Body:
    """What the 3D view draws (`rotor_drawn.rs`' `RotorView`): the displacements q, the mark's angle, each
    station's orbit over the last revolutions (m, (k, 2) each) and the largest whirl in them (m)."""

    q: np.ndarray
    phase: float
    trails: tuple[np.ndarray, ...]
    peak: float
    rpm: float


def body(live: LiveRotor, at: float | None = None) -> Body:
    """The rotor as it is now, or as recorded at time `at` (scrubbing back), about where gravity holds it
    (`sag_at`): scrubbed, q is the stations' whirl and the disk's slopes, which are the whole of a massless shaft's
    (a shaft with its own mass is drawn without its modes)."""
    s = live.system
    r = live.record
    t_all, y_all = r.t[: r.size], r.y[: r.size]
    if at is None:
        row = live.last()
        # about where gravity holds it, as the record's orbits and peak are: its sag, which may be thousands of
        # times its whirl, can't be drawn at the whirl's scale (#910)
        sim = live.sim
        q = np.array(sim.state[: s.n_dof], dtype=float) - sag_at(s, sim.omega, sim.omega == sim.target)
        end = t_all.size
    else:
        end = min(int(np.searchsorted(t_all, at, side="right")), t_all.size)
        row = y_all[max(end - 1, 0)]
        q = np.zeros(s.n_dof)
        q[:8] = [row[COL[c]] for c in ("xA", "xD", "tx", "xB", "yA", "yD", "ty", "yB")]
    w = abs(row[COL["rpm"]]) / RPM
    span = min(2.0, ORBIT_REVS * 2 * math.pi / w) if w > 0 else 2.0
    begin = int(np.searchsorted(t_all, (t_all[end - 1] if end else 0.0) - span)) if end else 0
    y = y_all[begin:end]
    trails = tuple(np.column_stack([y[:, COL[f"x{n}"]], y[:, COL[f"y{n}"]]]) for n in STATION_NAMES)
    peak = max((float(np.hypot(tr[:, 0], tr[:, 1]).max()) for tr in trails if tr.size), default=0.0)
    return Body(q, float(row[COL["phase"]]), trails, peak, float(row[COL["rpm"]]))


def in_plane(drag: tuple[float, float], ex: tuple[float, float], ey: tuple[float, float]) -> complex:
    """A drag on the screen as a displacement in the disk's plane (x + iy): `ex` and `ey` are where the view
    draws the plane's x and y axes (screen units each); seen edge on, no push."""
    A = np.array([[ex[0], ey[0]], [ex[1], ey[1]]])
    if abs(np.linalg.det(A)) < 1e-6:
        return 0j
    x, y = np.linalg.solve(A, drag)
    return complex(x, y)


HAND_REACH = 0.5e-3  # m: a drag of SWING display units pushes as hard as holds the disk this far off


def hand_force(system: RotorSystem, drag: complex) -> complex:
    """The push (N, x + iy) of a drag on the disk (display units, x + iy in its plane): the force that would hold
    it HAND_REACH off for each SWING of drag, against the shaft and bearings' stiffness at the disk."""
    K = system.stiffness(0.0)
    compliance = float(np.linalg.inv(K)[XD, XD]) if np.linalg.det(K) else 0.0
    k = 1.0 / compliance if compliance > 0 else 0.0
    return k * HAND_REACH * drag / SWING


SYMBOLS = {
    "unbalance": ("UΩ²", "force"),
    "shaft": ("shaft", "structure"),
    "cross": ("cross", "energy.added"),  # cross-coupled: at right angles to the whirl, feeding it
    "damping": ("damping", "energy.dissipated"),
    "rub": ("ring", "energy.friction"),
    "gravity": ("mg", "energy.potential"),
    "hand": ("hand", "muted"),
}


def cross_coupled(system: RotorSystem) -> bool:
    """True if anything pushes the disk at right angles to its whirl: internal damping or a seal's cross-coupling."""
    seal = system.seal
    return bool(system.internal_damping) or (seal is not None and bool(seal.kxy or seal.swirl * seal.c))


def _row(live: LiveRotor, at: float | None) -> np.ndarray:
    """The record's latest row, or the one at time `at`."""
    if at is None:
        return live.last()
    r = live.record
    i = min(int(np.searchsorted(r.t[: r.size], at, side="right")), r.size) - 1
    return r.y[max(i, 0)]


def free_body(
    live: LiveRotor, scale: ArrowScale | None = None, at: float | None = None, hidden: bool = False
) -> FreeBody:
    """The disk cut free, seen end on along the spin axis (x right, y up, turning counterclockwise): its forces at
    its center, a dot at the heavy spot (unless `hidden`, for balancing blind), its mark turning, and the bearings'
    axis where it is from the disk's center (the whirl magnified so the largest of the last second is `AXIS_ROOM`
    off): see the module. Now, or as recorded at time `at`."""
    s = live.system
    row = _row(live, at)
    vec = {f: (float(row[COL[f"{f}_x"]]), float(row[COL[f"{f}_y"]])) for f in (*SYMBOLS, "net")}
    arrows: list[Arrow] = []
    for name, (symbol, role) in SYMBOLS.items():
        if name == "damping" and not s.damping(0.0)[1].any() and not s.internal_damping:
            continue  # nothing damps the disk itself: no row for it
        if name == "cross" and not cross_coupled(s):
            continue
        if name == "rub" and s.stator is None:
            continue
        if name == "gravity" and not s.gravity:
            continue
        if name == "hand" and not live.held and vec["hand"] == (0.0, 0.0):
            continue
        arrows.append(force(name, symbol, vec[name], (0.0, 0.0), role))
    net = force("net", "ma", vec["net"], (0.0, 0.0), "strong")
    largest = max((a.value for a in arrows), default=0.0)
    k = scale.update(live.t, largest) if scale is not None else (0.8 / largest if largest > 0 else 0.0)
    mark = float(row[COL["phase"]])
    u = s.mass_unbalance
    heavy = mark + math.atan2(u.imag, u.real)
    d = np.array([row[COL["xD"]], row[COL["yD"]]])
    _, y = live.record.window(1.0)
    whirl = float(np.hypot(y[:, COL["xD"]], y[:, COL["yD"]]).max()) if y.size else 0.0
    off = -d * (AXIS_ROOM / whirl) if whirl > 0 else np.zeros(2)  # the axis, seen from the disk's center
    circles = [(0.0, 0.0, DISK_R)]
    if u and not hidden:  # the heavy spot
        circles.append((0.8 * DISK_R * math.cos(heavy), 0.8 * DISK_R * math.sin(heavy), 0.05))
    outline = Outline(
        lines=((0.0, 0.0, DISK_R * math.cos(mark), DISK_R * math.sin(mark)),),
        circles=tuple(circles),
        pins=((float(off[0]), float(off[1])),),
    )
    return FreeBody(tuple(arrows), net, k, outline=outline)


# ----------------------------------------------------------------- the Bode and polar plots, built by hand
@dataclass(frozen=True)
class Trace:
    rpm: np.ndarray
    vector: np.ndarray  # complex, m: the probe reads Re(V e^{iφ})
    stale: bool  # measured on a rotor since changed


@dataclass(frozen=True)
class ResponseView:
    traces: tuple[Trace, ...]
    theory_rpm: np.ndarray  # empty unless asked for
    theory: np.ndarray  # complex, the steady 1X at each
    criticals: tuple[float, ...]  # rpm, forward whirl's (asked for)
    station: str
    direction: str

    def amplitude(self, v: np.ndarray) -> np.ndarray:
        """µm."""
        return np.abs(v) * 1e6

    def phase(self, v: np.ndarray) -> np.ndarray:
        """Degrees, a lead (the solvers' convention: a lag is negative)."""
        return phase_degrees(v) if v.size else v.real


def response(live: LiveRotor, station: int, direction: str, top_rpm: float, show_theory: bool) -> ResponseView:
    """The 1X at `station` (0..3: A, the disk, midspan, B) read by the probe in `direction` (see the module)."""
    traces = []
    for s in live.sweeps:
        if len(s.sweep):
            w, v, _ = s.sweep.trace(station, direction)
            traces.append(Trace(w * RPM, v, s.stale))
    rpm, theory, crit = np.empty(0), np.empty(0, dtype=complex), tuple[float, ...]()
    if show_theory:
        rpm = np.linspace(top_rpm / 200, top_rpm, 200)
        theory = probe(steady_vectors(live.system, rpm / RPM)[:, station], direction)
        crit = criticals(live.system, top_rpm)
    return ResponseView(tuple(traces), rpm, theory, crit, STATIONS[station], direction)


BRANCHES = 10  # the whirl modes the Campbell diagram follows: an off-center disk's tilting pair is its 7th and 8th
CRITICAL_ZETA = 0.25  # a crossing more damped than this isn't a critical: the unbalance raises no peak there


def criticals(system: RotorSystem, top_rpm: float) -> tuple[float, ...]:
    """The critical speeds (rpm) where the unbalance, turning forward, drives a lightly damped mode: a forward
    whirl or a straight-line one, never a backward one."""
    found = whirl_branches(system, top_rpm / RPM, 81, BRANCHES).criticals
    return tuple(w * RPM for w, whirl, zeta in found if whirl > -0.5 and zeta < CRITICAL_ZETA)


# ----------------------------------------------------------------- the Campbell diagram, built by hand
@dataclass(frozen=True)
class CampbellView:
    rpm: np.ndarray  # the ring points'
    hz: np.ndarray  # their frequency (Hz, ≥ 0)
    forward: np.ndarray  # bool
    size: np.ndarray  # their share of their ring's largest (0..1]
    top_rpm: float
    branches_rpm: np.ndarray  # asked for: (n,), and each branch's frequency (n, modes), NaN where none
    branches_hz: np.ndarray  # NaN where a mode is damped past CRITICAL_ZETA: a tap rings it at nothing
    branches_forward: np.ndarray  # (n, modes) bool
    criticals: tuple[float, ...]


def campbell(live: LiveRotor, top_rpm: float, show_theory: bool) -> CampbellView:
    """The rings' points and the 1X line; asked for, the branches and the criticals (see the module)."""
    pts = live.rings
    rpm = np.array([p.rpm for p in pts])
    hz = np.array([abs(p.hz) for p in pts])
    size = np.array([p.size for p in pts])
    forward = np.array([p.hz > 0 for p in pts], dtype=bool)
    if not show_theory:
        empty = np.empty((0, 0))
        return CampbellView(rpm, hz, forward, size, top_rpm, np.empty(0), empty, empty.astype(bool), ())
    c = whirl_branches(live.system, top_rpm / RPM, 81, BRANCHES)
    crit = tuple(w * RPM for w, whirl, zeta in c.criticals if whirl > -0.5 and zeta < CRITICAL_ZETA)
    branches = np.where(c.zeta < CRITICAL_ZETA, c.freq_hz, np.nan)  # a mode damped past it rings at nothing
    return CampbellView(rpm, hz, forward, size, top_rpm, c.omega * RPM, branches, c.whirl >= 0, crit)


# ----------------------------------------------------------------- balancing by hand
@dataclass(frozen=True)
class BalanceRun:
    """A reading: the weights in each plane then (kg·m from the mark), the speed, and the 1X at each probe."""

    weights: tuple[complex, ...]
    rpm: float
    readings: tuple[complex, ...]


@dataclass
class BalanceLog:
    """The balancing runs on one rotor: `planes` (the disk's own, or planes along the shaft at z, m) and the probes
    read (station, direction). Each `measure` reads the probes as the mean of the last MEASURE_REVS revolutions,
    the weights as they are then."""

    planes: tuple[float | None, ...] = (None,)  # None: on the disk
    probes: tuple[tuple[int, str], ...] = ((1, "x"),)
    runs: list[BalanceRun] = field(default_factory=list)

    def weights(self, system: RotorSystem) -> tuple[complex, ...]:
        """What's in each plane now: on the disk, its weights; elsewhere, the plane weights at that z."""
        out = []
        for z in self.planes:
            if z is None:
                out.append(complex(sum(system.weights)))
            else:
                out.append(complex(sum(p.weight for p in system.plane_weights if abs(p.z - z) < 1e-9)))
        return tuple(out)

    def measure(self, live: LiveRotor) -> BalanceRun | None:
        """A reading now, if the last MEASURE_REVS revolutions held the speed (None if not)."""
        sweep = live.sweeps[-1].sweep
        if len(sweep) < MEASURE_REVS:
            return None
        w = np.array(sweep.speed[-MEASURE_REVS:])
        if np.ptp(w) > STEADY * w.mean() or w.mean() <= 0:
            return None
        v = np.array(sweep.vectors[-MEASURE_REVS:])  # (revs, 4, 2)
        readings = tuple(complex(probe(v[:, st], d).mean()) for st, d in self.probes)
        run = BalanceRun(self.weights(live.system), float(w.mean() * RPM), readings)
        self.runs.append(run)
        return run

    def influence(self) -> np.ndarray | None:
        """α (probes × planes), by least squares from every run's change in reading against its change in weight
        from the first; None until the runs tell the planes apart."""
        if len(self.runs) < len(self.planes) + 1:
            return None
        first = self.runs[0]
        dw = np.array([np.subtract(r.weights, first.weights) for r in self.runs[1:]])
        dv = np.array([np.subtract(r.readings, first.readings) for r in self.runs[1:]])
        if np.linalg.matrix_rank(dw) < len(self.planes):
            return None
        alpha_t, *_ = np.linalg.lstsq(dw, dv, rcond=None)  # dv = dw αᵀ
        return alpha_t.T

    def correction(self) -> tuple[complex, ...] | None:
        """The weights (kg·m) each plane needs beyond what it had as found to cancel the as-found readings: the
        trial weights come off, these go on."""
        alpha = self.influence()
        if alpha is None:
            return None
        return tuple(complex(c) for c in corrections(np.array(self.runs[0].readings), alpha))


@dataclass(frozen=True)
class BalanceRow:
    label: str
    weights: str
    rpm: str
    readings: str


@dataclass(frozen=True)
class BalancingView:
    rows: tuple[BalanceRow, ...]
    influence: str
    correction: str
    add: tuple[complex, ...] | None  # the correction's weights, to stick on


def _weight_text(w: complex) -> str:
    if not w:
        return "none"
    return f"{number(abs(w) * 1e6)} g·mm at {number(math.degrees(math.atan2(w.imag, w.real)) % 360)}°"


def _reading_text(v: complex) -> str:
    return f"{number(abs(v) * 1e6)} µm at {number(math.degrees(math.atan2(v.imag, v.real)))}°"


def balancing(log: BalanceLog) -> BalancingView:
    rows = tuple(
        BalanceRow(
            "As found" if i == 0 else f"Run {i + 1}",
            "; ".join(_weight_text(w) for w in r.weights),
            f"{number(r.rpm)} rpm",
            "; ".join(_reading_text(v) for v in r.readings),
        )
        for i, r in enumerate(log.runs)
    )
    alpha = log.influence()
    add = log.correction()
    if alpha is None:
        need = len(log.planes) + 1 - len(log.runs)
        hint = (
            "Read it as found, at a steady speed."
            if not log.runs
            else f"Stick on a trial weight and read it again ({need} more run{'s' if need > 1 else ''})."
        )
        return BalancingView(rows, hint, "", None)
    infl = "; ".join(
        f"{number(abs(a))} µm per g·mm at {number(math.degrees(math.atan2(a.imag, a.real)))}°" for a in alpha.ravel()
    )
    assert add is not None, "an influence gives a correction"
    corr = "Take the trial weights off and put on " + "; ".join(_weight_text(w) for w in add) + "."
    return BalancingView(rows, f"Influence: {infl}.", corr, add)


def corrected(system: RotorSystem, log: BalanceLog, add: tuple[complex, ...]) -> RotorSystem:
    """`system` balanced: each of the log's planes with what it had as found and the correction `add`, the trial
    weights taken off."""
    found = log.runs[0].weights
    weights = [] if None in log.planes else list(system.weights)
    planes = [p for p in system.plane_weights if all(z is None or abs(p.z - z) > 1e-9 for z in log.planes)]
    for z, w0, w in zip(log.planes, found, add):
        if z is None:
            weights.append(w0 + w)
        else:
            planes.append(PlaneWeight(z, w0 + w))
    return system.with_(weights=tuple(x for x in weights if x), plane_weights=tuple(planes))


# ----------------------------------------------------------------- the strip and the words
@dataclass(frozen=True)
class StripView:
    t: np.ndarray
    x: np.ndarray  # µm, the disk's
    y: np.ndarray
    rpm: np.ndarray
    edits: tuple[float, ...]


def strip(live: LiveRotor, seconds: float = 5.0) -> StripView:
    t, y = live.record.window(seconds)
    return StripView(t, y[:, COL["xD"]] * 1e6, y[:, COL["yD"]] * 1e6, y[:, COL["rpm"]], tuple(live.edits))


def readout(live: LiveRotor, hidden: bool = False) -> str:
    """The speed (and where it's heading), and the disk's whirl: its size and how far the high spot lags the
    heavy spot (not when the heavy spot is `hidden`, balancing blind)."""
    parts = [f"The rotor turns at {number(live.rpm, 4)} rpm"]
    if abs(live.set_rpm - live.rpm) > 0.5:
        parts[0] += f", heading for {number(live.set_rpm, 4)}"
    parts[0] += "."
    sweep = live.sweeps[-1].sweep
    u = live.system.mass_unbalance
    if len(sweep) and live.rpm > 0:
        v = np.asarray(sweep.vectors[-1])[1]  # the disk's (x, y)
        forward = 0.5 * (v[0] + 1j * v[1])
        size = fmt(float(np.abs(probe(v, "orbit"))), "m")
        text = f"The disk whirls {size}"
        if u and forward and not hidden:
            lag = math.degrees(math.atan2(u.imag, u.real) - math.atan2(forward.imag, forward.real)) % 360
            text += f", its high spot {number(lag, 3)}° behind the heavy spot"
        parts.append(text + ".")
    return " ".join(parts)
