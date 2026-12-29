"""What the Bearings page shows (#478 Phase 5), worked out from the live rotor with no Qt: one function per panel.
The page runs the Jeffcott rotor in its bearings (`live_bearing.LiveBearing`) and watches journal A.

- `body`: the journal in its bearing, magnified: its clearance (an oil film's) or its gap (a magnet's), where its
  center is and its recent path; the film's pressure round it at the bearing's middle, as it is now (the short
  bearing's parabola along the bearing, cavitated where it would pull), or the four magnets' coil currents, the
  bias and the control current added to one of each pair and taken from the other.
- `fluid_film`: the Fluid film tab: the journal's place, a point per held speed (the locus built by hand), against
  the short bearing's locus asked for; the film's eight coefficients where the journal is now, its eccentricity,
  attitude angle and Sommerfeld number.
- `magnetic`: the Magnetic tab: the bearing's dynamic stiffness, a point per shaking frequency, a spring and a
  damper, against `MagneticBearing.equivalent` asked for, and the band where it damps.
- `readout`: what the run is doing, in words.
- `element_names`, `element_boxes`, `edited`: the picked part's boxes: the rotor (its mass, which is the bearings'
  load, and its unbalance) and the bearings (an oil film's length, diameter, clearance and viscosity; a magnet's
  gains, bias and amplifier), both bearings alike.

Working on it: Qt-free (the package's docstring); `tests/test_live_bearing.py` checks the panels with the live
model and the trials' numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..core.fluid_bearing import JournalBearing, attitude
from ..core.magnetic_bearing import MagneticBearing
from ..core.rotor import Bearing, RotorSystem
from ..core.rotor_simulator import RPM
from .free_body import ArrowScale, FreeBody, Outline, force
from .jeffcott import Box
from .live_bearing import COL, LiveBearing, journal_size
from .live_rotor import COL as ROTOR_COL
from .live_rotor import RECORD_DT
from .text import fixed, fmt, number

ELEMENTS = ("Rotor", "Bearings")
TRAIL = 0.1  # s of the journal's path drawn behind it
PRESSURE_POINTS = 72  # angles round the bearing the pressure is drawn at
LOCUS_POINTS = 60  # points along the theory's locus
SHAKE_HZ = (1.0, 2000.0)  # the Magnetic tab's frequencies
THEORY_POINTS = 200

TIPS = {
    "mass": "<p>The disk's mass m. The bearings carry the rotor's weight, so a heavier disk loads them more. "
    "Changed as it runs, its momentum is kept.</p>",
    "unbalance": "<p>The disk's mass unbalance U = m e (g·mm): it whirls the journals at 1X.</p>",
    "length": "<p>The bearing's length L along the shaft. A short bearing's film carries load as L³.</p>",
    "diameter": "<p>The journal's diameter D.</p>",
    "clearance": "<p>The radial clearance c: the gap between journal and bearing with the journal centered. The "
    "film's stiffness goes as 1/c³ for the same place in it.</p>",
    "viscosity": "<p>The oil's viscosity μ<sub>oil</sub>. Hotter oil is thinner: the journal sinks lower.</p>",
    "kp": "<p>The controller's proportional gain k<sub>p</sub>: the current per meter the journal is off center. It "
    "must beat the magnets' pull, k<sub>i</sub>k<sub>p</sub> &gt; k<sub>m</sub>.</p>",
    "ki": "<p>The integral gain k<sub>I</sub>: it pulls the journal back to the center under a steady load. 0 leaves "
    "it off center.</p>",
    "kd": "<p>The derivative gain k<sub>d</sub>: the damping.</p>",
    "bias": "<p>The bias current i<sub>0</sub> in every coil. More bias, more current gain and more negative "
    "stiffness.</p>",
    "amplifier": "<p>The amplifier's bandwidth. Its lag eats the damping at high frequencies: past where it turns "
    "negative, a mode there is driven.</p>",
}


def element_names(system: RotorSystem) -> list[str]:
    """The parts that can be picked: the rotor and the bearings, whichever kind."""
    return list(ELEMENTS)


def element_boxes(system: RotorSystem, element: int) -> tuple[Box, ...]:
    """The picked part's boxes: the rotor's m and U; an oil film's L, D, c and μ_oil, or a magnet's k_p, k_I, k_d,
    i_0 and bandwidth (none for plain supports, Rotor stability's)."""
    if element == 0:
        return (
            Box("Mass m:", " kg", system.disc_mass, 1.0, 0.05, 100.0, 2, TIPS["mass"]),
            Box("Unbalance U:", " g·mm", system.unbalance * 1e6, 1e-6, 0.0, 1e4, 1, TIPS["unbalance"]),
        )
    b = system.bearing_a
    if b.film is not None:
        f = b.film
        return (
            Box("Length L:", " mm", f.length * 1e3, 1e-3, 1.0, 100.0, 1, TIPS["length"]),
            Box("Diameter D:", " mm", f.diameter * 1e3, 1e-3, 2.0, 200.0, 1, TIPS["diameter"]),
            Box("Clearance c:", " µm", f.clearance * 1e6, 1e-6, 2.0, 500.0, 1, TIPS["clearance"]),
            Box("Viscosity:", " mPa·s", f.viscosity * 1e3, 1e-3, 1.0, 500.0, 1, TIPS["viscosity"]),
        )
    if b.magnet is not None:
        m = b.magnet
        return (
            Box("Gain kₚ:", " A/mm", m.kp / 1e3, 1e3, 0.0, 100.0, 2, TIPS["kp"]),
            Box("Integral gain:", " A/(mm·s)", m.ki / 1e3, 1e3, 0.0, 1000.0, 1, TIPS["ki"]),
            Box("Derivative gain:", " A·s/m", m.kd, 1.0, 0.0, 100.0, 2, TIPS["kd"]),
            Box("Bias i₀:", " A", m.bias, 1.0, 0.05, 10.0, 2, TIPS["bias"]),
            Box("Amplifier:", " Hz", m.amplifier_hz, 1.0, 10.0, 1e4, 0, TIPS["amplifier"]),
        )
    return ()


FILM_FIELDS = ("length", "diameter", "clearance", "viscosity")
MAGNET_FIELDS = ("kp", "ki", "kd", "bias", "amplifier_hz")


def edited(system: RotorSystem, element: int, which: int, shown: float) -> RotorSystem:
    """`system` with the picked part's box `which` set to `shown` (in the box's units), both bearings alike."""
    value = shown * element_boxes(system, element)[which].scale
    if element == 0:
        return system.with_(**{("disc_mass", "unbalance")[which]: value})

    def change(b: Bearing) -> Bearing:
        if b.film is not None:
            return replace(b, film=replace(b.film, **{FILM_FIELDS[which]: value}))
        assert b.magnet is not None, "a plain support has no boxes here"
        changes: dict[str, Any] = {MAGNET_FIELDS[which]: value}  # every one a float
        return replace(b, magnet=replace(b.magnet, **changes))

    return system.with_(bearing_a=change(system.bearing_a), bearing_b=change(system.bearing_b))


def film_at(system: RotorSystem) -> JournalBearing | None:
    """Journal A's film, carrying its share of the rotor's weight (None if it isn't an oil film)."""
    f = system.bearing_a.film
    return None if f is None else f.with_load(abs(system.bearing_loads[0]))


# ----------------------------------------------------------------- the body
@dataclass(frozen=True)
class BodyView:
    size: float  # m: the clearance (a film's) or half the gap (a magnet's), the drawing's unit
    x: float  # the journal's center, as fractions of `size`
    y: float
    trail_x: np.ndarray  # its path over the last TRAIL s, the same
    trail_y: np.ndarray
    film: bool
    theta: np.ndarray  # a film's: the angles round the bearing (rad, from +x toward +y) and the pressure there
    pressure: np.ndarray  # (Pa) at the bearing's middle, 0 where the oil cavitates
    peak: float  # the largest pressure (Pa)
    currents: tuple[float, float, float, float]  # a magnet's coils (A): +x, -x, +y, -y


def pressure(
    film: JournalBearing, x: float, y: float, vx: float, vy: float, omega: float, n: int = PRESSURE_POINTS
) -> tuple[np.ndarray, np.ndarray]:
    """(θ, p): the short bearing's pressure at its middle (Pa) round the journal at (x, y) moving at (vx, vy),
    turning at Ω: p = -(3 μ L² / 4)(Ω ∂h/∂θ + 2 ∂h/∂t) / h³, cavitated (0) where that is negative."""
    theta = np.arange(n) * (2.0 * math.pi / n)
    cos, sin = np.cos(theta), np.sin(theta)
    h = np.maximum(film.clearance - x * cos - y * sin, 1e-3 * film.clearance)
    g = omega * (x * sin - y * cos) - 2.0 * (vx * cos + vy * sin)
    return theta, np.maximum(-0.75 * film.viscosity * film.length**2 * g / h**3, 0.0)


def _rows(live: LiveBearing, seconds: float, at: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Journal A's record over the `seconds` up to now, or up to time `at` (a scrub's)."""
    j = live.journal
    end = j.size if at is None else int(np.searchsorted(j.t[: j.size], at, side="right"))
    if end == 0:
        return np.zeros(0), np.zeros((0, len(COL)))
    t = j.t[:end]
    i0 = int(np.searchsorted(t, t[-1] - seconds))
    return t[i0:], j.y[i0:end]


def body(live: LiveBearing, at: float | None = None) -> BodyView:
    """Journal A now, or as recorded at time `at`."""
    s = live.system
    size = journal_size(s)
    _, rows = _rows(live, TRAIL, at)
    last = rows[-1] if rows.size else np.zeros(len(COL))
    x, y = last[COL["x"]], last[COL["y"]]
    film = film_at(s)
    theta, p = np.zeros(0), np.zeros(0)
    currents = (0.0, 0.0, 0.0, 0.0)
    if film is not None:
        w = max(abs(live.sim.omega if at is None else _rotor_row(live, at)[ROTOR_COL["rpm"]] / RPM), film.slowest())
        theta, p = pressure(film, x, y, last[COL["vx"]], last[COL["vy"]], w)
    magnet = s.bearing_a.magnet
    if magnet is not None:
        ix, iy, i0 = last[COL["ix"]], last[COL["iy"]], magnet.bias
        currents = (i0 + ix, i0 - ix, i0 + iy, i0 - iy)
    return BodyView(
        size,
        float(x / size),
        float(y / size),
        rows[:, COL["x"]] / size if rows.size else np.zeros(0),
        rows[:, COL["y"]] / size if rows.size else np.zeros(0),
        film is not None,
        theta,
        p,
        float(p.max()) if p.size else 0.0,
        currents,
    )


HAND = 3.0  # a drag of a whole clearance pushes with this many times the journal's load


def hand_force(system: RotorSystem, drag: complex) -> complex:
    """The push (N, x + iy) of a drag on the journal (`drag` in clearances): HAND times the load it carries for
    a whole clearance's drag, so a small drag nudges it and a large one throws it across its bearing."""
    return HAND * max(abs(system.bearing_loads[0]), 1.0) * drag


def _rotor_row(live: LiveBearing, at: float | None) -> np.ndarray:
    """The rotor's record's latest row, or the one at time `at`."""
    if at is None:
        return live.last()
    r = live.record
    i = min(int(np.searchsorted(r.t[: r.size], at, side="right")), r.size) - 1
    return r.y[max(i, 0)]


def phase(live: LiveBearing, at: float | None = None) -> float:
    """The shaft's angle (rad), now or at time `at`: the journal's tick."""
    return float(_rotor_row(live, at)[ROTOR_COL["phase"]])


@dataclass(frozen=True)
class StripView:
    t: np.ndarray
    x: np.ndarray  # µm: journal A's place in its bearing
    y: np.ndarray


def strip(live: LiveBearing, seconds: float) -> StripView:
    t, rows = live.journal.window(seconds)
    return StripView(t, rows[:, COL["x"]] * 1e6, rows[:, COL["y"]] * 1e6)


# ----------------------------------------------------------------- the journal cut free
JOURNAL_R = 0.5  # the journal's radius in the diagram's units
FORCES = {  # name: (symbol, role)
    "bearing": ("bearing", "structure"),
    "shaft": ("shaft", "mass.0"),
    "gravity": ("journal weight", "energy.potential"),
    "shaker": ("shaker", "force"),
    "hand": ("hand", "energy.added"),
}


def free_body(live: LiveBearing, scale: ArrowScale | None = None, at: float | None = None) -> FreeBody:
    """Journal A cut free, seen end on (x right, y up, the shaft turning counterclockwise): the bearing's push (the
    film's pressure, or the magnets' pull), the shaft's (what holds the rest of the rotor to it), its weight, the
    shaker's and your own, adding up to its mass times its acceleration. The shaft's is what's left of m a; the
    acceleration is the recorded velocity's slope over the last few samples."""
    s = live.system
    t, rows = _rows(live, 4 * RECORD_DT, at)
    m = s.bearing_a.mass
    if rows.shape[0] >= 2:
        last = rows[-1]
        a = (rows[-1, [COL["vx"], COL["vy"]]] - rows[0, [COL["vx"], COL["vy"]]]) / max(float(t[-1] - t[0]), 1e-12)
    else:
        last, a = np.zeros(len(COL)), np.zeros(2)
    sim = live.sim
    now = live.t if at is None else (float(t[-1]) if t.size else 0.0)
    shake = sim.shake * math.cos(2.0 * math.pi * sim.shake_hz * now) if sim.shake else 0j
    vec = {
        "bearing": (float(last[COL["fx"]]), float(last[COL["fy"]])),
        "gravity": (0.0, -m * s.gravity),
        "shaker": (shake.real, shake.imag),
        "hand": (sim.hand.real, sim.hand.imag),
    }
    net = (m * float(a[0]), m * float(a[1]))
    vec["shaft"] = (net[0] - sum(v[0] for v in vec.values()), net[1] - sum(v[1] for v in vec.values()))
    arrows = []
    for name, (symbol, role) in FORCES.items():
        if name == "gravity" and not s.gravity:
            continue
        if name == "shaker" and not sim.shake:
            continue
        if name == "hand" and not live.held:
            continue
        arrows.append(force(name, symbol, vec[name], (0.0, 0.0), role))
    largest = max((a.value for a in arrows), default=0.0)
    k = scale.update(live.t, largest) if scale is not None else (0.8 / largest if largest > 0 else 0.0)
    mark = phase(live, at)
    outline = Outline(
        lines=((0.0, 0.0, JOURNAL_R * math.cos(mark), JOURNAL_R * math.sin(mark)),), circles=((0.0, 0.0, JOURNAL_R),)
    )
    return FreeBody(tuple(arrows), force("net", "ma", net, (0.0, 0.0), "strong"), k, outline=outline)


# ----------------------------------------------------------------- the Fluid film tab, built by hand
@dataclass(frozen=True)
class FilmView:
    rpm: np.ndarray  # the locus's points: the speed each was held at
    x: np.ndarray  # the journal's mean place there, as fractions of the clearance
    y: np.ndarray
    stale: np.ndarray  # bool: taken on a rotor since changed
    now: tuple[float, float]  # where the journal is now, the same
    theory_x: np.ndarray  # asked for: the short bearing's locus, ε from 0 to 1 (empty if not asked)
    theory_y: np.ndarray
    k: np.ndarray  # (2, 2) N/m: the film's stiffness at the speed now (zeros without a film)
    c: np.ndarray  # (2, 2) N·s/m: and its damping
    eccentricity: float  # ε, χ (rad), S at the speed now (NaN without a film or at rest)
    attitude: float
    sommerfeld: float
    note: str


def theory_locus(points: int = LOCUS_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """The short bearing's locus (x, y as fractions of the clearance): ε from 0 to 1, at χ(ε) from the load line,
    turned with the spin. The same for every short bearing: the speed and the load only move the journal along it."""
    eps = np.linspace(0.0, 0.999, points)
    chi = np.array([attitude(e) if e > 0 else math.pi / 2 for e in eps])
    return eps * np.sin(chi), -eps * np.cos(chi)


def fluid_film(live: LiveBearing, show_theory: bool) -> FilmView:
    s = live.system
    pts = live.loci
    film = film_at(s)
    size = journal_size(s)
    now = (live.journal_value("x") / size, live.journal_value("y") / size)
    k = c = np.zeros((2, 2))
    eps = chi = som = math.nan
    note = "Plain journal bearings only: pick the journal-bearing rotor." if film is None else ""
    if film is not None and live.sim.omega > 0:
        st = film.on_rotor(live.sim.omega)
        k, c = st.k, st.c
        eps, chi, som = st.eccentricity, st.attitude, float(film.sommerfeld(abs(live.sim.omega)))
        note = (
            f"At {number(live.rpm, 4)} rpm the film holds the journal at ε = {number(eps, 3)}, "
            f"{fixed(math.degrees(chi), 0)}° from the load line (S = {number(som, 3)})."
        )
        if abs(live.sim.omega) < film.slowest():
            note += " Slower than this the film is taken as it is at ε = 0.9: nearly on its bottom."
    tx, ty = theory_locus() if show_theory and film is not None else (np.zeros(0), np.zeros(0))
    return FilmView(
        np.array([p.rpm for p in pts]),
        np.array([p.x for p in pts]),
        np.array([p.y for p in pts]),
        np.array([p.stale for p in pts], dtype=bool),
        now,
        tx,
        ty,
        k,
        c,
        eps,
        chi,
        som,
        note,
    )


def coefficients(v: FilmView) -> str:
    """The film's eight coefficients where the journal is now, as a small table (rich text); empty without them."""
    if not v.k.any():
        return ""
    cell = "<td align='right'>&nbsp;{}&nbsp;</td>"
    rows = []
    for name, m, unit, scale in (("k", v.k, "kN/m", 1e-3), ("c", v.c, "N·s/m", 1.0)):
        for i, a in enumerate("xy"):
            values = "".join(cell.format(number(scale * m[i, j], 3)) for j in range(2))
            label = f"{name}<sub>{a}x</sub>, {name}<sub>{a}y</sub>"
            rows.append(f"<tr><td>{label}</td>{values}<td>&nbsp;{unit}</td></tr>")
    return "<table cellspacing='0'>" + "".join(rows) + "</table>"


# ----------------------------------------------------------------- the Magnetic tab, built by hand
@dataclass(frozen=True)
class MagnetView:
    hz: np.ndarray  # the shaker's frequencies, a point each
    k: np.ndarray  # the bearing's equivalent spring there (N/m)
    c: np.ndarray  # and damper (N·s/m)
    stale: np.ndarray
    theory_hz: np.ndarray  # asked for: the dynamic stiffness's spring and damper (empty if not asked)
    theory_k: np.ndarray
    theory_c: np.ndarray
    band: tuple[float, float]  # Hz: where it damps (NaN without a magnet)
    note: str


def magnetic(live: LiveBearing, show_theory: bool) -> MagnetView:
    m: MagneticBearing | None = live.system.bearing_a.magnet
    pts = live.stiffness
    th = tk = tc = np.zeros(0)
    band = (math.nan, math.nan)
    note = "Magnetic bearings only: pick the magnetic-bearing rotor."
    if m is not None:
        band = m.damped_band()
        lo, hi = band
        kp_min = m.negative_stiffness / m.current_gain
        note = (
            f"The magnets pull with k<sub>m</sub> = {number(m.negative_stiffness / 1e3, 3)} kN/m; "
            f"k<sub>p</sub> must beat {number(kp_min / 1e3, 3)} A/mm. "
        )
        if math.isnan(lo):
            note += "It damps nowhere."
        else:
            note += (
                f"It damps from {number(lo, 3)} to {number(hi, 4)} Hz." if math.isfinite(hi) else "It damps throughout."
            )
        if show_theory:
            th = np.geomspace(*SHAKE_HZ, THEORY_POINTS)
            tk, tc = m.equivalent(th)
    return MagnetView(
        np.array([p.hz for p in pts]),
        np.array([p.k for p in pts]),
        np.array([p.c for p in pts]),
        np.array([p.stale for p in pts], dtype=bool),
        th,
        tk,
        tc,
        band,
        note,
    )


def readout(live: LiveBearing) -> str:
    """The speed, the journal's place in its bearing, and a trip."""
    if live.landed:
        return (
            f"Landed at {number(live.rpm, 4)} rpm: journal A reached its backup bearing, and the run stopped. Start "
            "runs it again from rest."
        )
    if live.tripped:
        return (
            f"Tripped at {number(live.rpm, 4)} rpm: the whirl grew past {fmt(live.trip or 0.0, "m")}. Start runs "
            "it again from rest."
        )
    s = live.system
    size = journal_size(s)
    e = math.hypot(live.journal_value("x"), live.journal_value("y")) / size
    where = "its clearance" if s.bearing_a.film is not None else "its gap to the backup bearing"
    speed = f"{number(live.rpm, 4)} rpm"
    if abs(live.set_rpm - live.rpm) > 0.5:
        speed += f", heading for {number(live.set_rpm, 4)}"
    return f"{speed}; journal A is {fixed(100 * e, 0)}% of {where} off center."


__all__ = [
    "ELEMENTS",
    "BodyView",
    "FilmView",
    "MagnetView",
    "StripView",
    "body",
    "coefficients",
    "edited",
    "element_boxes",
    "element_names",
    "fluid_film",
    "free_body",
    "hand_force",
    "magnetic",
    "phase",
    "readout",
    "strip",
    "theory_locus",
]
