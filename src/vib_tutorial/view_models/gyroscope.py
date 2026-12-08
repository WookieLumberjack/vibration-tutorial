"""What the Gyroscope page shows (#478 Phase 5), worked out from the live top (`live_top.LiveTop`) with no Qt: one
pure function a panel.

- `path_view`: the axis's tip seen from above since the last change (in the cup), or the tip's track on the table.
- `potential_view`: the effective potential the tilt moves in, from what the top has *now* (its spin momentum
  p_ψ = L·e₃, its momentum about the vertical p_φ = L·ẑ, its energy), so a push or a spin-up moves the curve and
  the turning points as it runs; on a table, `table_potential_view`, the least energy Jellett's λ allows, E_λ(θ).
- `measured_precession` and `PrecessionLog`: the Precession tab built by hand (#478 item 3). Each stretch of
  running since a change, once it has run `DWELL` s, lands as a point (the spin, the mean precession rate
  measured from the axis's turning), one point a stretch, moved as it runs on; `precession_view` puts them
  beside the steady rates' curves at the tilt now, which the page shows on request.
- `free_body`: the top cut free, seen side on in the vertical plane through its axis: its weight at G and the
  cup's push at the tip (or the table's N and friction at the contact), which add to m·a_G; under them, out of
  that plane, gravity's moment about the tip (what turns L: the precession), the hand's, and the forces' parts
  across the plane.

Working on it: Qt-free (the package's docstring); `tests/test_live_top.py` checks the panels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..core.gyroscope import (
    RPM,
    Launch,
    Motion,
    Top,
    effective_potential,
    least_spin,
    steady_precession,
    turning_points,
)
from ..core.sliding_top import RoundTop, SlidingSimulator
from .free_body import ArrowScale, FreeBody, Outline, arrow, force
from .live_run import after
from .live_top import AXIS, CENTRE, COL, CONTACT, MOMENTUM, LiveTop
from .text import fmt
from .text import number as sig

DWELL = 3.0  # s a stretch runs before its precession lands as a point
PUSH_GAIN = 1.0  # a push's force over mg, for a drag the length of the drawn axis
SPIN_RATE = 500.0  # rpm a second the hand on the rim spins it up or down
G_HAND = 9.81  # m/s²: the push's scale (its weight on Earth, whatever g is set to)
PATH_SECONDS = 20.0  # s of the path from above, at most
BODY = 1.2  # the top's length in the free-body diagram (its units)


# ----------------------------------------------------------------- the hand
def push_torque(
    mass: float, reach: float, at: np.ndarray, drag: np.ndarray, about: np.ndarray | None = None
) -> np.ndarray:
    """A drag from the axis's end as the hand's push (N·m, in space, held `live_top.PUSH_TIME`): a force
    PUSH_GAIN × mg × drag/reach at `at`, its moment about the tip (or about G, `about`, on a table)."""
    arm = np.asarray(at, dtype=float) - (np.zeros(3) if about is None else np.asarray(about, dtype=float))
    return PUSH_GAIN * mass * G_HAND * np.cross(arm, np.asarray(drag, dtype=float)) / reach


def rim_torque(polar: float, spin: float, way: int) -> float:
    """The hand on the rim (N·m about the axis): SPIN_RATE's worth, +1 `way` with the spin (up), −1 against it."""
    return way * (1.0 if spin >= 0 else -1.0) * polar * SPIN_RATE * RPM


# ----------------------------------------------------------------- the texts
def info(top: Top) -> str:
    """The top's moments and gravity's moment, and the spin it sleeps above."""
    moments = f"I₁ = {sig(top.transverse * 1e4, 4)} kg·cm², I₃ = {sig(top.polar * 1e4, 4)} kg·cm²"
    text = (
        f"{moments}, mgl = {fmt(top.weight_moment, 'N·m')}. It sleeps above {sig(top.sleeping_spin / RPM, 4)} rpm."
        if top.weight_moment > 0
        else f"{moments}; no gravity: a free top."
    )
    if top.shape.name == "SQUARE":
        text += f" A disk of radius s/√3 = {sig(top.radius * 1000 / math.sqrt(3), 4)} mm would move the same."
    return text


def table_info(table: RoundTop) -> str:
    where = (
        f"{sig(table.offset * 1000)} mm above the round tip's center."
        if table.offset >= 0
        else f"{sig(-table.offset * 1000)} mm below the ball's center: α = {sig(table.alpha)}."
    )
    return (
        f"I₁ = {sig(table.central * 1e4, 4)} kg·cm² (about G), I₃ = {sig(table.polar * 1e4, 4)} kg·cm²; its center "
        f"of mass {where}"
    )


def launch_info(motion: Motion, launch: Launch) -> str:
    """The precession it's let go with, and the steady rates at its tilt."""
    top = motion.top
    slow, fast = steady_precession(top, motion.spin, motion.tilt)
    if launch in (Launch.SLOW, Launch.FAST) and not math.isfinite(slow if launch is Launch.SLOW else fast):
        least = least_spin(top, motion.tilt) / RPM
        return f"No such steady precession at this tilt under {sig(least, 4)} rpm: let go at rest instead."
    rates = ", ".join(f"{sig(r, 4)}" for r in (slow, fast) if math.isfinite(r))
    return f"φ̇₀ = {sig(motion.precession, 4)} rad/s. Steady rates at this tilt: " + (
        f"{rates} rad/s." if rates else "none."
    )


def readout(live: LiveTop) -> str:
    """What it's doing now: in the cup the turning points it has now and its precession since the last change; on
    a table Jellett's λ and where it takes the top; then the energy's books."""
    row = live.last()
    e3, L = row[AXIS], row[MOMENTUM]
    parts = []
    if live.on_table:
        table = live.table
        assert table is not None, "on a table"
        J = float(row[COL["jellett"]])
        least = math.degrees(table.least_tilt(J))
        parts.append(
            f"Jellett's λ = {sig(J * 1e6)} kg·cm³/s stays put while friction takes energy out, so it heads for "
            f"E<sub>λ</sub>'s least, at {sig(least)}°."
        )
        if live.stopped:
            parts.append(f"<b>Stopped at {sig(live.t)} s: {live.stopped}.</b>")
    else:
        top = live.motion.top
        hi, lo = potential_view(top, np.asarray(L), np.asarray(e3), float(row[COL["energy"]])).turns
        if math.isfinite(hi) and math.isfinite(lo):
            parts.append(
                f"It holds at {sig(hi, 4)}°." if lo - hi < 0.01 else f"It nods between {sig(hi, 4)}° and {sig(lo, 4)}°."
            )
        t, y = live.since_change()
        rate = measured_precession(t, y[:, AXIS]) if t.size and t[-1] - t[0] >= 1.0 else math.nan
        if math.isfinite(rate):
            parts.append(f"Since the last change it has precessed at {sig(rate, 3)} rad/s on average.")
    books = live.energy_view()
    if books is not None and live.t > 0:
        parts.append(books.text)
    return " ".join(parts)


# ----------------------------------------------------------------- the path from above
@dataclass(frozen=True)
class PathView:
    x: np.ndarray  # the axis's tip from above (e₃'s x and y), or the contact's track (m)
    y: np.ndarray
    now: tuple[float, float]
    track: bool  # on a table: the contact's track, not the axis


def path_view(top: LiveTop) -> PathView:
    """The path since the last change (the last PATH_SECONDS of it)."""
    t, y = after(top.record, max(top.changed_at, top.t - PATH_SECONDS) - 1e-12)
    cols = CONTACT if top.on_table else slice(AXIS.start, AXIS.start + 2)
    pts = y[:, cols] if t.size else top.last()[None, cols]
    return PathView(pts[:, 0].copy(), pts[:, 1].copy(), (float(pts[-1, 0]), float(pts[-1, 1])), top.on_table)


# ----------------------------------------------------------------- the effective potential
@dataclass(frozen=True)
class PotentialView:
    theta: np.ndarray  # degrees
    U: np.ndarray  # J: the effective potential (cup), or E_λ (table)
    level: float  # J: the energy it has for the tilt (E′ in the cup, E on the table)
    now: float  # degrees: the tilt now
    turns: tuple[float, float]  # degrees: where U meets the level either side of now (the nod's ends); NaN: none


def _momenta(L: np.ndarray, e3: np.ndarray) -> tuple[float, float]:
    """(p_ψ, p_φ) = (L·e₃, L·ẑ)."""
    return float(L @ e3), float(L[2])


def potential_view(top: Top, L: np.ndarray, e3: np.ndarray, energy: float) -> PotentialView:
    """The cup's effective potential with the momenta the top has now, and the energy E′ = E − p_ψ²/2I₃ it moves
    in (the spin's own energy left out, as it stays)."""
    p_psi, p_phi = _momenta(np.asarray(L), np.asarray(e3))
    theta = np.radians(np.linspace(0.5, 179.5, 359))
    U = effective_potential(top, p_psi, p_phi, theta)
    level = energy - p_psi * p_psi / (2 * top.polar)
    now = math.acos(max(-1.0, min(1.0, float(e3[2]))))
    lo, hi = (math.degrees(th) for th in turning_points(top, p_psi, p_phi, level))
    return PotentialView(np.degrees(theta), U, level, math.degrees(now), (lo, hi))


def table_potential_view(table: RoundTop, jellett: float, e3: np.ndarray, energy: float) -> PotentialView:
    """On a table: E_λ(θ), the least energy Jellett's λ allows at each tilt, and the energy now, which friction
    lowers onto it."""
    hi = table.rim_tilt()
    theta = np.linspace(0.0, hi, 361)
    U = np.asarray(table.least_energy(jellett, theta), dtype=float)
    now = math.acos(max(-1.0, min(1.0, float(e3[2]))))
    return PotentialView(np.degrees(theta), U, energy, math.degrees(now), (math.nan, math.nan))


# ----------------------------------------------------------------- the precession, built by hand
def measured_precession(t: np.ndarray, e3: np.ndarray) -> float:
    """The mean precession rate (rad/s) over the stretch: the slope of the axis's azimuth, unwrapped (NaN if the
    axis stands too near upright to have one)."""
    if t.size < 2 or np.min(np.hypot(e3[:, 0], e3[:, 1])) < 1e-3:
        return math.nan
    phi = np.unwrap(np.arctan2(e3[:, 1], e3[:, 0]))
    return float(np.polyfit(t - t[0], phi, 1)[0])


@dataclass(frozen=True)
class PrecessionPoint:
    since: float  # s: the stretch's start (its change's time): one point a stretch
    spin: float  # rpm: ω₃
    rate: float  # rad/s: the mean precession measured
    tilt: float  # degrees: the mean tilt


@dataclass
class PrecessionLog:
    """The points the reader has made: each stretch that has run DWELL s, its latest measure."""

    points: list[PrecessionPoint] = field(default_factory=list)

    def clear(self) -> None:
        self.points.clear()

    def offer(self, top: LiveTop, polar: float) -> PrecessionPoint | None:
        """The stretch now as a point, once it has run DWELL s (it replaces the stretch's last measure)."""
        if top.on_table or top.held or top.t - top.changed_at < DWELL:
            return None
        t, y = top.since_change()
        if t.size < 2:
            return None
        e3 = y[:, AXIS]
        rate = measured_precession(t, e3)
        if not math.isfinite(rate):
            return None
        spin = float(np.mean(np.einsum("ij,ij->i", y[:, MOMENTUM], e3))) / polar / RPM
        tilt = float(np.degrees(np.mean(np.arccos(np.clip(e3[:, 2], -1.0, 1.0)))))
        point = PrecessionPoint(top.changed_at, spin, rate, tilt)
        if self.points and self.points[-1].since == point.since:
            self.points[-1] = point
        else:
            self.points.append(point)
        return point


@dataclass(frozen=True)
class PrecessionView:
    spin: np.ndarray  # rpm: the curves' axis
    slow: np.ndarray  # rad/s: the slow steady rate at the tilt now (NaN where there is none)
    fast: np.ndarray  # rad/s: the fast one
    points: tuple[PrecessionPoint, ...]
    tilt: float  # degrees: the curves'


def precession_view(top: Top, tilt_deg: float, points: list[PrecessionPoint], most_rpm: float) -> PrecessionView:
    """The steady rates against the spin at tilt `tilt_deg`, from the least spin that allows them up to
    `most_rpm`, beside the reader's points."""
    spin = np.geomspace(max(most_rpm, 10.0) / 100.0, max(most_rpm, 10.0), 200)
    rates = np.array([steady_precession(top, s * RPM, math.radians(tilt_deg)) for s in spin])
    return PrecessionView(spin, np.abs(rates[:, 0]), np.abs(rates[:, 1]), tuple(points), tilt_deg)


# ----------------------------------------------------------------- the free-body diagram
def _plane(e3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The vertical plane through the axis: its horizontal unit h (the way the axis leans) and n = ẑ × h."""
    h = np.array([e3[0], e3[1], 0.0])
    size = float(np.hypot(e3[0], e3[1]))
    h = h / size if size > 1e-9 else np.array([1.0, 0.0, 0.0])
    return h, np.array([-h[1], h[0], 0.0])


def _omega(top: Top, L: np.ndarray, e3: np.ndarray) -> np.ndarray:
    return L / top.transverse + (1 / top.polar - 1 / top.transverse) * float(L @ e3) * e3


def cup_reaction(top: Top, L: np.ndarray, e3: np.ndarray, hand: np.ndarray) -> np.ndarray:
    """The cup's push on the tip (N, in space): R = m a_G + mg ẑ, a_G = l(ω' × e₃ + ω × (ω × e₃)), with ω' from
    L' = τ (gravity's moment, mgl e₃ × (−ẑ), and the hand's couple `hand`)."""
    m, l, g = top.mass, top.height, top.gravity
    tau = m * g * l * np.array([-e3[1], e3[0], 0.0]) + hand
    w = _omega(top, L, e3)
    de3 = np.cross(w, e3)
    c = 1 / top.polar - 1 / top.transverse
    dw = tau / top.transverse + c * ((float(tau @ e3) + float(L @ de3)) * e3 + float(L @ e3) * de3)
    a_g = l * (np.cross(dw, e3) + np.cross(w, de3))
    return m * a_g + m * g * np.array([0.0, 0.0, 1.0])


def _in_plane(v: np.ndarray, h: np.ndarray) -> tuple[float, float]:
    return float(v @ h), float(v[2])


def free_body(live: LiveTop, scale: ArrowScale | None = None, turn: ArrowScale | None = None) -> FreeBody:
    """The top cut free, seen side on (see the module): in the cup its weight and the cup's push R at the tip; on a
    table its weight, the normal force N and friction F at the contact. Under them, out of the plane: gravity's
    moment about the tip (cup), the hand's couple, and each force's part across the plane."""
    row = live.last()
    e3, L = row[AXIS].astype(float), row[MOMENTUM].astype(float)
    h, n = _plane(e3)
    t = live.t
    top = live.motion.top
    sim = live.sim
    pushing = sim.hand[0:3] if isinstance(sim, SlidingSimulator) else sim.torque
    hand = (np.asarray(pushing, dtype=float) if sim.push_left > 0 else np.zeros(3)) + sim.axial * e3
    weight = np.array([0.0, 0.0, -live_mass(live) * live_gravity(live)])

    if live.on_table:
        table = live.table
        assert table is not None, "on a table"
        G = row[CENTRE].astype(float)
        P = np.array([row[CONTACT][0], row[CONTACT][1], 0.0])
        C = G - table.offset * e3  # the round tip's (or ball's) center
        N, F = float(row[COL["normal"]]), np.array([row[COL["fx"]], row[COL["fy"]], 0.0])
        k = BODY / max(2 * table.radius + abs(table.offset) + table.rim, 1e-9)

        def place(p: np.ndarray) -> tuple[float, float]:
            d = p - G
            return float(d @ h * k), float(d[2] * k)

        g0 = place(G)
        bars: tuple[tuple[float, float, float, float], ...] = ()
        lines: tuple[tuple[float, float, float, float], ...] = ()
        if table.rim:  # a disk on a stem with a round tip: the disk across the axis at G, the stem down to the tip
            r = table.rim * k
            ex, ez = float(e3 @ h), float(e3[2])
            bars = ((g0[0] - r * ez, g0[1] + r * ex, g0[0] + r * ez, g0[1] - r * ex),)
            lines = ((*place(C), *g0),)
        outline = Outline(lines=lines, bars=bars, circles=((*place(C), table.radius * k),), role="mass.0")
        forces = [
            force("weight", "mg", _in_plane(weight, h), place(G), "energy.potential"),
            force("normal", "N", (0.0, N), place(P), "structure"),
            force("friction", "F", _in_plane(F, h), place(P), "energy.dissipated"),
        ]
        net_v = weight + np.array([0.0, 0.0, N]) + F
        aside = [arrow("friction across", "F across", float(F @ n), "energy.dissipated")]
    else:
        R = cup_reaction(top, L, e3, hand)
        span = top.height + top.corner
        k = BODY / span
        tip = np.zeros(3)
        G = top.height * e3

        def place(p: np.ndarray) -> tuple[float, float]:
            d = p - 0.5 * G
            return float(d @ h * k), float(d[2] * k)

        g0 = place(G)
        r = top.corner * k
        ex, ez = float(e3 @ h), float(e3[2])
        outline = Outline(
            lines=((*place(tip), *g0),),
            bars=((g0[0] - r * ez, g0[1] + r * ex, g0[0] + r * ez, g0[1] - r * ex),),
            pins=(place(tip),),
            role="mass.0",
        )
        forces = [
            force("weight", "mg", _in_plane(weight, h), g0, "energy.potential"),
            force("pivot", "R", _in_plane(R, h), place(tip), "structure"),
        ]
        net_v = weight + R
        gravity_moment = float(np.cross(G, weight) @ n)
        aside = [
            arrow("gravity's moment", "mgl sin θ", gravity_moment, "energy.potential", "τ", unit="N·m"),
            arrow("pivot across", "R across", float(R @ n), "structure"),
        ]
    aside.append(arrow("hand", "hand", float(np.linalg.norm(hand)), "muted", unit="N·m"))
    net = force("net", "ma", _in_plane(net_v, h), forces[0].at or (0.0, 0.0), "strong")
    largest = max(a.value for a in (*forces, net))
    s = scale.update(t, largest) if scale is not None else (1.0 / largest if largest > 0 else 0.0)
    aside_largest = max(abs(a.value) for a in aside)
    a_s = turn.update(t, aside_largest) if turn is not None else (1.0 / aside_largest if aside_largest > 0 else 0.0)
    return FreeBody(tuple(forces), net, s, tuple(aside), a_s, outline=outline)


def live_mass(live: LiveTop) -> float:
    return live.table.mass if live.on_table and live.table is not None else live.motion.top.mass


def live_gravity(live: LiveTop) -> float:
    return live.table.gravity if live.on_table and live.table is not None else live.motion.top.gravity
