"""Coordinates & bases' view model (#478 Phase 4): its state, and what each panel shows, without Qt.

The page's state is a `BasesTrial` (its trials, `practice_state()` and `load_setup` all use one): the two masses
(`system`), the basis's two arrows v₁, v₂ (`basis`: x = Vq), whether the masses run on a rail along v₁ (the
code's word: the page calls it *one arrow*, a reduced basis), and what's shown. The page runs a
`live_bases.LiveBases` built from it, and each panel has a function here:

- `plane_view(V, rail, modes, shown)`: the (x₁, x₂) plane's still parts (the arrows, the grid of the coordinates
  they make, the mode lines, the rail), and `projection(V, x)` the point's parallelogram, x = q₁v₁ + q₂v₂, as it
  moves. All in mm.
- `matrices_view(system, V, rail)`: the steps, M, K and C, then V and Vᵀ, then VᵀMV, VᵀKV and VᵀCV
  with their off-diagonal coupling marked, each arrow's frequency kept alone (Rayleigh's quotient of it),
  and what they say: coupled statically, dynamically, both, or not at all (the modes), and the frequencies, the
  same in every basis.
- `coordinates(V, rail, x)`: the coordinates q against time, and `shares(...)`: the energy of the motion along
  each arrow and the cross term, the **Coupling** tab, with `energy_sum(shares)` its bars adding them up now:
  the energy of a sum of two motions is each one's plus a cross term, as |a + b|² = |a|² + |b|² + 2a·b; and
  `energy_triangles(...)`, that identity drawn, the pieces scaled by √M and √K, right-angled along the modes.
- The **Rail** tab is built by hand: each rail the reader tries lands its measured frequency at its angle
  (`RailRecorder`), with Rayleigh's quotient over them on request (`rail_view`).
- The **Energy** tab is `live_bases.energy_view`'s.
- `arrow_dragged(tip, targets)`: an arrow's drag, snapping onto a mode or an axis within `SNAP`°; `GRIPS`: how the
  drawn chain's grips set m and k.

Working on it: Qt-free (the package's docstring). `tests/test_live_bases.py` checks the views.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np

from ..core.bases import TwoMass, angle, direction, frequencies, rayleigh_hz, transformed
from ..core.practice import Placement, Prediction
from .grips import Grip
from .text import fmt
from .text import number as sig

TAB_MATRICES, TAB_COUPLING, TAB_RAIL, TAB_ENERGY = range(4)
MM = 1e3  # the plane is drawn in mm
ARROW = 0.04  # m: an arrow of length 1 is drawn this long
LENGTHS = (0.25, 2.0)  # an arrow's shortest and longest, dragged
SNAP = 3.0  # ° from a mode or an axis, an arrow dragged snaps onto it
REACH = 0.06  # m: the plane's half-width
PLUCK = 0.05  # m: the farthest a pluck pulls either mass
GRID = 0.02  # m: the coordinates' grid lines are this far apart in q
COUPLED = 1e-3  # an off-diagonal under this of its diagonal's geometric mean is zero


@dataclass(frozen=True)
class BasesTrial:
    name: str
    note: str
    m1: float = 1.0
    m2: float = 1.0
    k1: float = 400.0
    k2: float = 100.0
    k3: float = 400.0
    c: float = 0.0
    v1: tuple[float, float] = (1.0, 0.0)  # the basis's arrows, dimensionless: x = q₁v₁ + q₂v₂
    v2: tuple[float, float] = (0.0, 1.0)
    rail: bool = False  # on a rail along v₁ (v₂ taken away)
    modes: bool = False  # the mode lines drawn on the plane
    weighted: bool = False  # the plane drawn mass-weighted, in √(m/m̄)·x (`weights`)
    theory: bool = False  # Rayleigh's quotient drawn on the One arrow tab
    pluck: tuple[float, float] = (0.0, 0.0)  # m: plucked from here and let go ((0, 0): at rest, as it opens)
    tab: int = TAB_MATRICES
    predict: Prediction | Placement | None = None  # asked once the reader has played (Things to try)


def system(t: BasesTrial) -> TwoMass:
    return TwoMass(t.m1, t.m2, t.k1, t.k2, t.k3, t.c)


def basis(t: BasesTrial) -> np.ndarray:
    """V, the arrows as its columns."""
    return np.column_stack([np.array(t.v1, dtype=float), np.array(t.v2, dtype=float)])


def key(s: TwoMass) -> Hashable:
    """What a rail's measured frequency belongs to: the masses and springs (the damping hardly moves it)."""
    return (s.m1, s.m2, s.k1, s.k2, s.k3)


def singular(V: np.ndarray) -> bool:
    """The two arrows (nearly) along one line: no basis."""
    a, b = V[:, 0], V[:, 1]
    return abs(float(np.linalg.det(V))) < 1e-3 * float(np.hypot(*a) * np.hypot(*b))


def readout(
    x: np.ndarray, V: np.ndarray, *, held: bool, plucked: bool, rail: np.ndarray | None, hz: float | None
) -> str:
    """The sentence under the plane: x (m) held, waiting for a pluck, one arrow's frequency (`rail` the arrow, `hz`
    measured or None while it times the swing), or x in the arrows' coordinates, q = V⁻¹x (in mm)."""
    xm = x * MM
    at = f"({sig(xm[0], 3)}, {sig(xm[1], 3)}) mm"
    if held:
        return f"Held at x = {at}: let go to pluck them."
    if not plucked:
        return "Pluck them: drag the point on the plane, or a mass, and let go."
    if rail is not None:
        where = f"One arrow at {sig(angle(rail), 3)}°"
        return f"{where}: {sig(hz, 4)} Hz, measured." if hz else f"{where}: timing its swing…"
    if singular(V):
        return f"x = {at}: the arrows make no basis."
    q = np.linalg.solve(V, x) * MM
    return f"x = {at} = {sig(q[0], 3)} v₁ + {sig(q[1], 3)} v₂ (q in mm)."


# ------------------------------------------------------------------ the grips and arrows

GRIPS = {
    "m1": Grip("m1", 0.05, 100.0, per=0.4),
    "m2": Grip("m2", 0.05, 100.0, per=0.4),
    "k1": Grip("k1", 1.0, 1e5, per=0.3),
    "k2": Grip("k2", 1.0, 1e5, per=0.3),
    "k3": Grip("k3", 1.0, 1e5, per=0.3),
    "c": Grip("c", 0.2, 100.0, per=0.2, zero_below=0.3),  # the three dampers' one c; zero below 0.3 N·s/m
}


def snap_targets(s: TwoMass) -> tuple[np.ndarray, ...]:
    """The directions a dragged arrow snaps onto: the modes, then the axes."""
    _, shapes = s.modes()
    return shapes[:, 0], shapes[:, 1], np.array([1.0, 0.0]), np.array([0.0, 1.0])


def arrow_dragged(tip: Sequence[float], targets: Sequence[np.ndarray] = ()) -> tuple[tuple[float, float], int | None]:
    """The arrow a drag to `tip` (m, in the plane) makes, its length within `LENGTHS`, and onto which of `targets`
    (directions) it snapped, within `SNAP`° (keeping the side the hand is on), or None."""
    v = np.asarray(tip, dtype=float) / ARROW
    n = float(np.hypot(*v))
    if n < 1e-9:
        v, n = np.array([1.0, 0.0]), 1.0
    length = min(max(n, LENGTHS[0]), LENGTHS[1])
    u = v / n
    snapped = None
    for i, d in enumerate(targets):
        off = abs((angle(u) - angle(d) + 90.0) % 180.0 - 90.0)
        if off < SNAP:
            d = np.asarray(d, dtype=float) / float(np.hypot(*d))
            u = d if float(d @ u) >= 0 else -d
            snapped = i
            break
    w = u * length
    return (float(w[0]), float(w[1])), snapped


# ------------------------------------------------------------------ the plane


def weights(s: TwoMass, weighted: bool) -> np.ndarray:
    """What the plane multiplies x₁ and x₂ by: 1 and 1, or mass-weighted, √(mᵢ/m̄) with m̄ = √(m₁m₂), so that the
    plane keeps its size (the two scales' product is 1) while the kinetic energy is ½m̄ times the point's speed
    squared, and the modes, orthogonal through M, are at right angles."""
    if not weighted:
        return np.ones(2)
    m = np.array([s.m1, s.m2])
    return np.sqrt(m / math.sqrt(s.m1 * s.m2))


def axis_labels(weighted: bool) -> tuple[str, str]:
    return ("√(m₁/m̄) x₁", "√(m₂/m̄) x₂") if weighted else ("x₁", "x₂")


def unweighted(w: np.ndarray, at: Sequence[float]) -> tuple[float, float]:
    """A place on the plane (m, as drawn) back in x (m): where a drag on a weighted plane puts the masses or an
    arrow's tip."""
    return float(at[0] / w[0]), float(at[1] / w[1])


def mode_angle(s: TwoMass, weighted: bool) -> float:
    """The angle between the two modes as drawn (°, 0–90): 90 on the weighted plane, whatever the masses."""
    _, shapes = s.modes()
    w = weights(s, weighted)
    a, b = w * shapes[:, 0], w * shapes[:, 1]
    c = abs(float(a @ b)) / float(np.hypot(*a) * np.hypot(*b))
    return math.degrees(math.acos(min(c, 1.0)))


@dataclass(frozen=True)
class PlaneView:
    arrows: tuple[tuple[float, float], ...]  # the arrows' tips (mm), one on a rail
    labels: tuple[str, ...]
    grid: tuple[np.ndarray, np.ndarray]  # the coordinates' lines (mm, NaN-broken)
    modes: tuple[tuple[np.ndarray, np.ndarray], ...]  # each mode's line through the origin (mm), if shown
    mode_tips: tuple[
        tuple[float, float], ...
    ]  # where each mode's label goes (mm): its line's far end, from the arrows'

    rail: tuple[np.ndarray, np.ndarray]  # the rail (mm), or empty
    span: float  # the plane's half-width (mm)
    note: str
    axes: tuple[str, str] = ("x₁", "x₂")  # the plane's axes (`axis_labels`)


def _line(d: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
    u = d / float(np.hypot(*d))
    return np.array([-u[0], u[0]]) * reach * MM, np.array([-u[1], u[1]]) * reach * MM


GRID_LINES = 150  # the most lines each side of zero in a family: a nearly flat basis would need thousands


def _grid(V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lines of constant q₁ and q₂, GRID apart, across the plane: every line that comes within `far` of the
    origin (at most GRID_LINES each side), each drawn `far` either way of its nearest point to it. A family's
    lines are GRID |a| sin θ apart across, θ the angle between the arrows: skewed, they crowd together and
    more of them fill the plane (#910)."""
    xs: list[float] = []
    ys: list[float] = []
    far = 4 * REACH
    for i in range(2):
        a, b = V[:, i], V[:, 1 - i]
        bn = b / float(np.hypot(*b))
        across = abs(float(a[0] * bn[1] - a[1] * bn[0]))  # the lines' spacing across, per unit of q
        span = min(math.floor(far / (GRID * max(across, 1e-9)) + 1e-9), GRID_LINES)
        for k in range(-span, span + 1):
            if k == 0:
                continue
            p = k * GRID * a
            p = p - float(p @ bn) * bn  # the line's nearest point to the origin
            for end in (p - far * bn, p + far * bn):
                xs.append(float(end[0]) * MM)
                ys.append(float(end[1]) * MM)
            xs.append(math.nan)
            ys.append(math.nan)
    return np.array(xs), np.array(ys)


def plane_view(s: TwoMass, V: np.ndarray, rail: bool, show_modes: bool, weighted: bool = False) -> PlaneView:
    """The plane's still parts (see the module): redrawn when the arrows, the system or what's shown change. Weighted,
    every part is drawn in √(m/m̄)·x (`weights`); the arrows are the same arrows, drawn there."""
    w = weights(s, weighted)
    flat = rail or singular(V)
    V = w[:, None] * V
    tips = tuple((float(V[0, i] * ARROW * MM), float(V[1, i] * ARROW * MM)) for i in range(1 if rail else 2))
    labels = ("v₁",) if rail else ("v₁", "v₂")
    grid = (np.empty(0), np.empty(0)) if flat else _grid(V)
    _, shapes = s.modes()
    shapes = w[:, None] * shapes
    shapes = shapes / np.hypot(shapes[0], shapes[1])
    modes = tuple(_line(shapes[:, i], REACH * 1.2) for i in range(2)) if show_modes else ()
    mode_tips = (
        tuple((float(-shapes[0, i] * 0.85 * REACH * MM), float(-shapes[1, i] * 0.85 * REACH * MM)) for i in range(2))
        if show_modes
        else ()
    )
    rail_line = _line(V[:, 0], REACH * 1.2) if rail else (np.empty(0), np.empty(0))
    if rail:
        note = "One arrow, v₁ alone: the masses move along its line. Drag it to turn it as it runs."
    elif singular(V):
        note = "The arrows lie along one line: they don't make a basis, and most motions can't be written in them."
    else:
        note = "Drag the arrows' tips to change the basis as it runs; drag anywhere else to pluck the masses."
    if weighted:
        note += (
            f" Mass-weighted: each axis scaled by √(m/m̄), m̄ = √(m₁m₂), so the modes are at "
            f"{sig(mode_angle(s, True), 3)}° (in x, {sig(mode_angle(s, False), 3)}°)."
        )
    return PlaneView(tips, labels, grid, modes, mode_tips, rail_line, REACH * MM, note, axis_labels(weighted))


def projection(V: np.ndarray, rail: bool, x: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The point's parallelogram in the plane (mm, NaN-broken): from x along v₂ to q₁v₁ and along v₁ to q₂v₂, drawn
    scaled by `w` (`weights`); on a rail, nothing (the point is on it)."""
    if rail or singular(V):
        return np.empty(0), np.empty(0)
    q = np.linalg.solve(V, x)
    if w is not None:
        V, x = w[:, None] * V, w * x
    a, b = q[0] * V[:, 0], q[1] * V[:, 1]
    xs = np.array([a[0], x[0], b[0], math.nan, 0.0, a[0], math.nan, 0.0, b[0]]) * MM
    ys = np.array([a[1], x[1], b[1], math.nan, 0.0, a[1], math.nan, 0.0, b[1]]) * MM
    return xs, ys


# ------------------------------------------------------------------ the matrices


@dataclass(frozen=True)
class Matrix:
    symbol: str  # "VᵀMV"
    unit: str
    entries: tuple[tuple[str, ...], ...]
    coupled: bool  # its off-diagonal isn't zero
    rows: tuple[str, ...] = ()  # what each row and column is (a coordinate's or an arrow's name)
    cols: tuple[str, ...] = ()
    row_groups: tuple[str, ...] = ()  # the block each row and column is in, for its tint (`matrix_table`'s groups)
    col_groups: tuple[str, ...] = ()

    @property
    def marked(self) -> tuple[tuple[bool, ...], ...]:
        """The coupling terms: off the diagonal, not zero, in a matrix that couples."""
        return tuple(
            tuple(self.coupled and i != j and e != "0" for j, e in enumerate(row)) for i, row in enumerate(self.entries)
        )


@dataclass(frozen=True)
class MatricesView:
    given: tuple[Matrix, ...]  # M and K in the masses' own displacements, the steps' start
    basis: tuple[Matrix, ...]  # V (the arrows as its columns) and Vᵀ; one column on one arrow
    matrices: tuple[Matrix, ...]  # VᵀMV, VᵀKV (and VᵀCV with dampers): the products
    hz: tuple[float, ...]  # the frequencies the matrices give (Hz): one on one arrow
    alone: tuple[float, ...]  # each arrow kept alone, √(k̃ᵢᵢ/m̃ᵢᵢ)/2π (Hz): Rayleigh's quotient of its arrow
    sums: tuple[str, ...]  # the last step, the frequencies worked out from the products, a line each
    note: str


def _coupled(A: np.ndarray) -> bool:
    if A.shape[0] < 2:
        return False
    scale = math.sqrt(abs(float(A[0, 0] * A[1, 1]))) or 1.0
    return abs(float(A[0, 1])) > COUPLED * scale


X_NAMES = ("x₁", "x₂")
BY_ONE = ("i", "b")  # a block a mass, a coordinate: the off-diagonal tinted apart
PLAIN = ("q", "q")  # V and Vᵀ: one tint, they're arrows, not a coupling


def _matrix(
    symbol: str,
    unit: str,
    A: np.ndarray,
    rows: tuple[str, ...],
    cols: tuple[str, ...],
    coupling: bool = True,
) -> Matrix:
    """`coupling`: its off-diagonal terms are a coupling (VᵀMV's), not just numbers (V's), and it's tinted so."""
    scale = float(np.abs(A).max()) or 1.0
    entries = tuple(tuple("0" if abs(float(a)) < COUPLED * scale else sig(float(a), 3) for a in row) for row in A)
    groups = BY_ONE if coupling else PLAIN
    return Matrix(symbol, unit, entries, coupling and _coupled(A), rows, cols, groups[: len(rows)], groups[: len(cols)])


def matrices_view(s: TwoMass, V: np.ndarray, rail: bool) -> MatricesView:
    """The matrices in the basis (see the module), and what they say."""
    M, C, K = s.matrices()
    B = V[:, :1] if rail else V
    X = X_NAMES
    given = (_matrix("M", "kg", M, X, X), _matrix("K", "N/m", K, X, X), _matrix("C", "N·s/m", C, X, X))
    names_v = ("v₁", "v₁ᵀ") if rail else ("V", "Vᵀ")
    arrows = ("v₁",) if rail else ("v₁", "v₂")
    q = ("q₁",) if rail else ("q₁", "q₂")
    basis = (
        _matrix(names_v[0], "", B, X, arrows, coupling=False),
        _matrix(names_v[1], "", B.T, arrows, X, coupling=False),
    )
    if not rail and singular(V):
        return MatricesView(given, basis, (), (), (), (), "The arrows lie along one line: they don't make a basis.")
    Mt, Ct, Kt = (transformed(B, A) for A in (M, C, K))
    names = ("v₁ᵀMv₁", "v₁ᵀKv₁", "v₁ᵀCv₁") if rail else ("VᵀMV", "VᵀKV", "VᵀCV")
    shown = [
        _matrix(names[0], "kg", Mt, q, q),
        _matrix(names[1], "N/m", Kt, q, q),
        _matrix(names[2], "N·s/m", Ct, q, q),
    ]
    alone = tuple(float(np.sqrt(Kt[i, i] / Mt[i, i]) / (2 * np.pi)) for i in range(B.shape[1]))
    if rail:
        f = alone[0]
        low = float(s.modes()[0][0])
        m, k = float(Mt[0, 0]), float(Kt[0, 0])
        sums: tuple[str, ...] = (
            f"ω² = v₁ᵀKv₁ / v₁ᵀMv₁ = {sig(k, 4)} / {sig(m, 4)} = {sig(k / m, 4)} (rad/s)²",
            f"f = √{sig(k / m, 4)} / 2π = {sig(f, 4)} Hz",
        )
        note = (
            f"One coordinate, one oscillator, one sine{' dying away' if s.c > 0 else ''}: {_above(f, low)} the "
            "system's lowest, "
            f"{sig(low, 4)} Hz. One arrow never comes in below it."
        )
        return MatricesView(given, basis, tuple(shown), (f,), alone, sums, note)
    hz = frequencies(Mt, Kt)
    both = " and ".join(f"{sig(float(f), 4)}" for f in hz)
    sums = (
        f"Both arrows: det(VᵀKV − ω²VᵀMV) = 0 gives {both} Hz",
        *(
            f"v{'₁₂'[i]} kept alone: {sig(float(Kt[i, i]), 4)} / {sig(float(Mt[i, i]), 4)} → {sig(alone[i], 4)} Hz"
            for i in range(2)
        ),
    )
    m_c, k_c = _coupled(Mt), _coupled(Kt)
    if not (m_c or k_c):
        what = "VᵀMV and VᵀKV diagonal: these arrows lie along the modes."
    elif k_c and not m_c:
        what = "Only VᵀKV couples: through the springs (static coupling)."
    elif m_c and not k_c:
        what = "Only VᵀMV couples: through the masses (dynamic coupling)."
    else:
        what = "Both couple: through the springs and the masses."
    kept = (
        "Each arrow alone gives the same: nothing is left out."
        if not (m_c or k_c)
        else "An arrow alone leaves the coupling out, and misses."
    )
    note = f"{what} {kept} {_damping_note(s.c, m_c or k_c, _coupled(Ct))}"
    return MatricesView(given, basis, tuple(shown), tuple(float(f) for f in hz), alone, sums, note)


def _damping_note(c: float, mk_coupled: bool, c_coupled: bool) -> str:
    """What C adds to the note: a hint while there's none; whether the arrows uncouple it too."""
    if c == 0:
        return "No dampers yet, so C is zero: add some (Each damper c) and see whether VᵀCV uncouples too."
    if not c_coupled:
        return "VᵀCV is diagonal too." if not mk_coupled else "VᵀCV happens to be diagonal."
    if not mk_coupled:
        return (
            "But VᵀCV isn't diagonal: the dampers still couple the coordinates. The damping isn't proportional "
            "(the dampers' forces in one mode push on the other), and no choice of arrows uncouples all three."
        )
    return "VᵀCV couples too."


def _above(f: float, low: float) -> str:
    """How far a one-arrow frequency is above the system's lowest, in words."""
    gap = f / low - 1.0
    return "exactly" if gap < 5e-5 else f"{sig(100 * gap, 2)} % above"


# ------------------------------------------------------------------ the coordinates and their energies


def coordinates(V: np.ndarray, rail: bool, x: np.ndarray) -> np.ndarray:
    """q (a row a sample) for the displacements `x` (a row a sample): x = Vq; on a rail, q₁ along v₁ alone."""
    if rail:
        v = V[:, 0]
        return (x @ v / float(v @ v))[:, None]
    if singular(V):
        return np.full((x.shape[0], 2), np.nan)
    return np.linalg.solve(V, x.T).T


@dataclass(frozen=True)
class Shares:
    own: tuple[np.ndarray, ...]  # J: the motion along each arrow's, ½m̃ᵢᵢq̇ᵢ² + ½k̃ᵢᵢqᵢ²
    coupling: np.ndarray  # J: the cross term m̃₁₂q̇₁q̇₂ + k̃₁₂q₁q₂, the rest of the stored energy
    note: str


def shares(s: TwoMass, V: np.ndarray, rail: bool, x: np.ndarray, v: np.ndarray) -> Shares:
    """The energy of the motion along each arrow and the cross term (see the module), for the samples' x and v."""
    M, C, K = s.matrices()
    B = V[:, :1] if rail else V
    q, qd = coordinates(V, rail, x), coordinates(V, rail, v)
    Mt, Kt = transformed(B, M), transformed(B, K)
    own = tuple(0.5 * Mt[i, i] * qd[:, i] ** 2 + 0.5 * Kt[i, i] * q[:, i] ** 2 for i in range(B.shape[1]))
    if B.shape[1] == 1:
        return Shares(
            own,
            np.zeros(x.shape[0]),
            "With one arrow the masses move along one line, and all the energy is in that motion.",
        )
    coupling = Mt[0, 1] * qd[:, 0] * qd[:, 1] + Kt[0, 1] * q[:, 0] * q[:, 1]
    if not (_coupled(Mt) or _coupled(Kt)) and s.c > 0 and _coupled(transformed(B, C)):
        note = (
            "No cross term in the stored energy, but VᵀCV couples: the dampers' forces still pass energy between "
            "the motion along v₁ and along v₂ as it dies away."
        )
    elif not (_coupled(Mt) or _coupled(Kt)):
        note = "Uncoupled: the energy in the motion along each arrow stays there, and none passes across."
    else:
        note = (
            "Coupled: the cross term swings above and below zero, and with it energy passes back and forth "
            "between the motion along v₁ and along v₂."
        )
    return Shares(own, coupling, note)


@dataclass(frozen=True)
class Bar:
    name: str
    bottom: float  # J
    top: float  # J: below `bottom` for a negative cross term
    role: str  # its color, as a theme role's name


@dataclass(frozen=True)
class EnergySum:
    bars: tuple[Bar, ...]  # along v₁, along v₂, the cross term, stacked on each other; then the stored energy
    y_top: float  # J: the axis's top, the window's largest sum (so it stays put frame to frame)


def energy_sum(sh: Shares) -> EnergySum:
    """The Coupling tab's bars, now (the window's last sample): each piece stacked on the last, so the cross term
    plainly adds or takes away, and the stored energy beside them, the same height (see the module)."""
    if not sh.own or sh.own[0].size == 0:
        return EnergySum((), 1e-3)
    own = [float(e[-1]) for e in sh.own]
    bars, level = [], 0.0
    for i, e in enumerate(own):
        bars.append(Bar(f"along v{'₁₂'[i]}", level, level + e, f"mass.{i}"))
        level += e
    if len(own) > 1:
        cross = float(sh.coupling[-1])
        bars.append(Bar("cross term", level, level + cross, "grey"))
        level += cross
    bars.append(Bar("stored", 0.0, level, "strong"))
    pieces = sum(sh.own)
    peak = max(float(np.max(pieces)), float(np.max(pieces + sh.coupling)))
    return EnergySum(tuple(bars), 1.08 * max(peak, 1e-6))


@dataclass(frozen=True)
class Triangle:
    """One of the Coupling tab's energy triangles (`energy_triangles`): the two pieces of the motion as vectors
    scaled so that a vector's length squared is twice its energy, the first from the origin, the second from its
    tip; their sum closes the triangle."""

    title: str  # "Kinetic, through M"
    a: tuple[float, float]  # the piece along v₁ (√J: ½|a|² is its energy)
    b: tuple[float, float]  # along v₂, drawn from a's tip; (0, 0) with one arrow
    apart: float | None  # the angle between the two scaled arrows (°), set by the arrows alone; None with one
    cross: float  # J: a·b, this energy's cross term now
    span: float  # √J: the furthest the triangle reaches in the window, max |a| and |a + b| (steady frame to frame)
    lines: tuple[tuple[float, float], ...]  # the scaled arrows' directions (unit): a moves along the first, b along
    # the second, at the angle `apart` whatever the motion


def _sqrtm(A: np.ndarray) -> np.ndarray:
    """A symmetric positive matrix's square root (M's, K's): the one whose square is A."""
    w, U = np.linalg.eigh(A)
    return (U * np.sqrt(np.maximum(w, 0.0))) @ U.T


def energy_triangles(s: TwoMass, V: np.ndarray, rail: bool, x: np.ndarray, v: np.ndarray) -> tuple[Triangle, Triangle]:
    """The kinetic and the potential energy's triangles for the samples' x and v (a row a sample), now being the
    last: each piece q̇ᵢvᵢ scaled by √M, each qᵢvᵢ by √K, so ½|a|² is a piece's energy, a·b the cross term and
    ½|a + b|² the whole. The angle between the scaled arrows doesn't move as it runs; along the modes it is 90°
    in both: orthogonal through M and K, drawn."""
    M, _, K = s.matrices()
    B = V[:, :1] if rail else V
    q, qd = coordinates(V, rail, x), coordinates(V, rail, v)
    out = []
    for title, root, c in (("Kinetic, through M", _sqrtm(M), qd), ("Potential, through K", _sqrtm(K), q)):
        arrows = root @ B  # the scaled arrows, as columns
        pa = c[:, :1] * arrows[:, 0]  # each sample's first piece (a row)
        pb = c[:, 1:2] * arrows[:, 1] if B.shape[1] > 1 else np.zeros_like(pa)
        reach = float(max(np.max(np.hypot(*pa.T)), np.max(np.hypot(*(pa + pb).T)))) if c.size else 0.0
        lines = tuple((float(u[0] / np.hypot(*u)), float(u[1] / np.hypot(*u))) for u in arrows.T if np.hypot(*u) > 0)
        apart = None
        if B.shape[1] > 1:
            u, w = arrows[:, 0], arrows[:, 1]
            cos = float(u @ w / (np.linalg.norm(u) * np.linalg.norm(w)))
            apart = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
        a = (float(pa[-1, 0]), float(pa[-1, 1])) if c.size else (0.0, 0.0)
        b = (float(pb[-1, 0]), float(pb[-1, 1])) if c.size else (0.0, 0.0)
        out.append(Triangle(title, a, b, apart, a[0] * b[0] + a[1] * b[1], max(reach, 1e-6), lines))
    return out[0], out[1]


# ------------------------------------------------------------------ the rail, built by hand


@dataclass(frozen=True)
class RailPoint:
    angle: float  # ° of the rail
    hz: float  # its frequency, measured
    key: Hashable
    t: float


class RailRecorder:
    """Each rail tried, its measured frequency at its angle: the One arrow tab's points (see the module). A rail within
    half a degree of one already landed replaces it."""

    def __init__(self) -> None:
        self.points: list[RailPoint] = []

    def clear(self) -> None:
        self.points = []

    def update(self, rail_angle: float, hz: float, k: Hashable, t: float) -> bool:
        """Land `hz` at `rail_angle`; True if the points changed."""
        for i, p in enumerate(self.points):
            if p.key == k and abs((p.angle - rail_angle + 90.0) % 180.0 - 90.0) < 0.5:
                if abs(p.hz - hz) <= 1e-6 * hz:
                    return False
                self.points[i] = RailPoint(rail_angle, hz, k, t)
                return True
        self.points.append(RailPoint(rail_angle, hz, k, t))
        return True

    def current(self, k: Hashable) -> list[RailPoint]:
        return [p for p in self.points if p.key == k]

    def earlier(self, k: Hashable) -> list[RailPoint]:
        return [p for p in self.points if p.key != k]


@dataclass(frozen=True)
class RailView:
    points: tuple[np.ndarray, np.ndarray]  # (°, Hz)
    earlier: tuple[np.ndarray, np.ndarray]
    quotient: tuple[np.ndarray, np.ndarray]  # Rayleigh's, if shown
    levels: tuple[float, ...]  # f₁ and f₂ (Hz), if shown
    mode_angles: tuple[float, ...]  # the modes' (°), if shown
    now: float | None  # the rail's angle now (°), or None off a rail
    x_span: tuple[float, float]
    y_span: tuple[float, float]
    note: str


def rail_view(
    s: TwoMass, current: Sequence[RailPoint], earlier: Sequence[RailPoint], theory: bool, now: float | None
) -> RailView:
    """The One arrow tab (see the module): its axes the same with the theory shown or not."""
    M, _, K = s.matrices()
    hz, shapes = s.modes()
    pts = (np.array([p.angle for p in current]), np.array([p.hz for p in current]))
    old = (np.array([p.angle for p in earlier]), np.array([p.hz for p in earlier]))
    y_top = 1.15 * max(float(hz[1]), max((p.hz for p in earlier), default=0.0))
    levels: tuple[float, ...] = ()
    modes: tuple[float, ...] = ()
    quotient: tuple[np.ndarray, np.ndarray] = (np.empty(0), np.empty(0))
    if theory:
        a = np.linspace(0.0, 180.0, 361)
        f = np.array([rayleigh_hz(direction(d), M, K) for d in a])
        quotient = (a, f)
        levels = (float(hz[0]), float(hz[1]))
        modes = (angle(shapes[:, 0]), angle(shapes[:, 1]))
    if not current:
        note = (
            "Keep one arrow (One arrow, under Basis), pluck the masses along it and turn it: each angle lands "
            "its frequency here."
        )
    else:
        low = min(current, key=lambda p: p.hz)
        high = max(current, key=lambda p: p.hz)
        note = (
            f"{len(current)} angle{'s' if len(current) > 1 else ''} so far: the slowest at {sig(low.angle, 3)}°, "
            f"{fmt(low.hz, 'Hz', 4)}; the fastest at {sig(high.angle, 3)}°, {fmt(high.hz, 'Hz', 4)}."
        )
        f1 = float(hz[0])
        if len(current) >= 3 and s.c == 0:
            gap = low.hz / f1 - 1.0
            where = "right on it" if gap < 1e-3 else f"{sig(100 * gap, 2)} % above it"
            note += (
                f" The system's lowest frequency is {sig(f1, 4)} Hz: no angle comes in below it, and the slowest is "
                f"{where}."
            )
        if theory:
            note += (
                f" Rayleigh's quotient is never below f₁ = {sig(float(hz[0]), 4)} Hz nor above f₂ = "
                f"{sig(float(hz[1]), 4)} Hz, and touches each along its mode."
            )
    return RailView(pts, old, quotient, levels, modes, now, (-4.0, 184.0), (0.0, y_top), note)
