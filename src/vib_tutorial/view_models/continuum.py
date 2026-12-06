"""The Continuous systems page's view model (#478 Phase 4): its state, and what each panel shows of the live run.

The page runs a continuum and the mesh of masses that copies it (`live_continuum.LiveContinuum`): a string, a bar,
a beam (Euler–Bernoulli's, or Timoshenko's when thick), or a plate (no mesh then). Each panel is one pure function of
the state and the run:

- `ContinuumState` is the page's state (its trials, problems and Defaults): the medium, its size, material and
  ends, the mesh (elements, how the mass is shared out, two masses a cell, a joint to a heavier stretch), the
  damping, the drive, the mode the Mesh error tab looks at, the tab and whether the theory's curves show.
  `setup(state)`, `drive(state)` and `live(state)` turn it into the run's; a state the run can't take (a matched
  end on a beam) is made one it can (`coerced`), which the page shows.
- `body_view`: the continuum and the mesh now, side by side along the length (a bar's sections slide along it);
  `plate_view`: the plate's deflection over its grid.
- `dispersion_view` (#478 item 3): the points the drive landed, the frequency to drag, and the theory's curves once
  asked for: the continuum's, and the mesh's branches (a consistent beam mesh's second, a two-mass chain's two).
- `error_view`: each mass scheme's frequency errors mode by mode, and the chosen mode's against the number of
  elements (`core/continuum.py`'s `errors`, `convergence`).
- `density_view`: how many modes lie below f, the continuum's and the mesh's, and the modal density's
  asymptote.
- `info`, `mesh_text`: the medium's wave speed and fundamental; the mesh's element and cut-off.

Working on it: Qt-free (the package's docstring); `tests/test_continuum_view.py` checks the panels against the
core.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from ..core import continuum_bodies as cb
from ..core.beams_plates import Material, Plate, Theory
from ..core.continuum import (
    CONVERGENCE_COUNTS,
    ENDS,
    SCHEMES,
    TWO_PI,
    Continuum,
    End,
    FEModel,
    Kind,
    Scheme,
    convergence,
    dispersion,
    errors,
    order,
    string_dispersion,
)
from ..core.continuum_bodies import MeshSpec
from ..core.practice import Prediction
from .live_continuum import TAP_WIDTH, DispersionPoint, Drive, LiveContinuum, Setup
from .text import fmt, number

TAB_DISPERSION, TAB_ERRORS, TAB_DENSITY = range(3)
TABS = ("Dispersion", "Mesh error", "Modes per hertz")
KAPPA_POINTS = 241
PAST_CUTOFF = 1.25  # the dispersion plot runs this far past the mesh's cut-off, π/h
SECTIONS = 41  # a bar's sections drawn
SCHEME_ROLES = {Scheme.LUMPED: "mode.0", Scheme.CONSISTENT: "mode.1", Scheme.MIXED: "mode.3"}
CONTINUUM_ROLE = "strong"
MESH_ROLE = "mode.0"
DENSITY_MODES = 400  # a plate's modes counted


class Medium(Enum):
    STRING = "String"
    BAR = "Bar"
    BEAM = "Beam"
    RECT = "Rectangular plate"
    CIRCLE = "Circular plate"


MEDIA = tuple(Medium)
KINDS = {Medium.STRING: Kind.STRING, Medium.BAR: Kind.BAR, Medium.BEAM: Kind.BEAM}


class Masses(Enum):
    LUMPED = "Lumped"
    CONSISTENT = "Consistent"
    MIXED = "Mixed"
    TWO = "Two a cell"


MASSES = tuple(Masses)


class Start(Enum):
    """How a setup sets off: at rest (for the drive, or the hand), plucked or tapped at `start_at`."""

    REST = "At rest"
    PLUCK = "Plucked"
    TAP = "Tapped"


SCHEME_OF = {Masses.LUMPED: Scheme.LUMPED, Masses.CONSISTENT: Scheme.CONSISTENT, Masses.MIXED: Scheme.MIXED}
LEFT_ENDS = (End.FIXED, End.CLAMPED, End.PINNED, End.FREE)  # the boxes' items, a kind's own shown
RIGHT_ENDS = LEFT_ENDS


@dataclass(frozen=True)
class ContinuumState:
    """The page's state (see the module). Lengths in m, the material in SI; `length` is a plate's side a, or a
    circular plate's radius."""

    name: str
    note: str
    medium: Medium = Medium.STRING
    length: float = 0.648
    left: End = End.FIXED
    right: End = End.FIXED
    matched: bool = False  # the right end a matched dashpot (a string or bar, its end free)
    tension: float = 73.0
    line_density: float = 6.4e-3
    modulus: float = 210e9
    density: float = 7850.0
    width: float = 0.02
    depth: float = 0.01
    side: float = 0.4  # a rectangular plate's side b
    thickness: float = 0.003  # a plate's
    thick: bool = False  # a beam by Timoshenko's theory
    elements: int = 12
    masses: Masses = Masses.LUMPED
    cell_ratio: float = 3.0  # two masses a cell: the heavier over the lighter
    joint: bool = False  # a joint to a stretch `joint_ratio` times the impedance, at `joint_at` of the length
    joint_at: float = 0.5
    joint_ratio: float = 2.0
    damping: float = 0.03
    start: Start = Start.REST
    start_at: float = 0.3  # where it's plucked or tapped (s; a plate at the drive's point)
    shake: bool = False  # the drive on
    amplitude: float = 1e-3  # m
    freq_hz: float = 200.0
    drive_x: float = 0.37  # where a plate is pushed (fractions of a and b; of the radius)
    drive_y: float = 0.29
    mode: int = 1  # the Mesh error tab's mode
    tab: int = TAB_DISPERSION
    theory: bool = False  # the theory's curves shown over the measured points
    predict: Prediction | None = None  # asked after play (Things to try)

    def with_(self, **changes) -> ContinuumState:
        return dataclasses.replace(self, **changes)

    @property
    def plate(self) -> bool:
        return self.medium in (Medium.RECT, Medium.CIRCLE)

    @property
    def kind(self) -> Kind | None:
        return KINDS.get(self.medium)


def end_for(kind: Kind, end: End) -> End:
    """`end` as `kind` has it: a string's or bar's fixed end a beam's clamped one, and back."""
    if end in ENDS[kind]:
        return end
    return End.CLAMPED if kind is Kind.BEAM else End.FIXED


def coerced(state: ContinuumState) -> ContinuumState:
    """The state as the run can take it: the ends the kind has; a matched end or a joint on a string or bar only,
    its right end free when matched; two masses a cell on a lumped string or bar, with no joint or matched end."""
    kind = state.kind
    if kind is None:
        return state
    s = state.with_(left=end_for(kind, state.left), right=end_for(kind, state.right))
    string_like = kind is not Kind.BEAM
    if not string_like:
        s = s.with_(matched=False, joint=False, thick=s.thick)
        if s.masses is Masses.TWO:
            s = s.with_(masses=Masses.LUMPED)
    else:
        s = s.with_(thick=False)
    if s.masses is Masses.TWO:
        s = s.with_(matched=False, joint=False)
    if s.matched:
        s = s.with_(right=End.FREE)
    return s


def medium(state: ContinuumState) -> Continuum | Plate:
    if state.plate:
        return Plate(
            state.length,
            state.side,
            state.thickness,
            Material(state.modulus, cb.POISSON, state.density),
            circular=state.medium is Medium.CIRCLE,
        )
    s = coerced(state)
    kind = s.kind
    assert kind is not None, "a string, bar or beam"
    return Continuum(
        kind,
        s.length,
        s.left,
        s.right,
        tension=s.tension,
        line_density=s.line_density,
        modulus=s.modulus,
        density=s.density,
        width=s.width,
        depth=s.depth,
    )


def theory(state: ContinuumState) -> Theory:
    return Theory.TIMOSHENKO if state.thick and state.medium is Medium.BEAM else Theory.EULER


def mesh_spec(state: ContinuumState) -> MeshSpec:
    s = coerced(state)
    two = s.masses is Masses.TWO
    return MeshSpec(
        s.elements,
        SCHEME_OF.get(s.masses, Scheme.LUMPED),
        cell_ratio=s.cell_ratio if two else 1.0,
        joint_at=s.joint_at if s.joint else None,
        joint_ratio=s.joint_ratio,
        matched=s.matched,
    )


def setup(state: ContinuumState) -> Setup:
    return Setup(medium(state), mesh_spec(state), theory(state), state.damping)


def drive(state: ContinuumState) -> Drive:
    return Drive(state.amplitude if state.shake else 0.0, state.freq_hz, (state.drive_x, state.drive_y))


def live(state: ContinuumState) -> LiveContinuum:
    """A run set up as the state says, at t = 0: at rest, or plucked or tapped (`start`)."""
    run = LiveContinuum(setup(state), drive(state))
    if state.start is Start.REST:
        return run
    at = run.drive_point() if state.plate else state.start_at
    if state.start is Start.PLUCK:
        run.hold(at, start_size(state))
        run.let_go()
    else:
        run.tap(at, tap_speed(state))
    return run


def start_size(state: ContinuumState) -> float:
    """How far a pluck pulls (m): a fiftieth of a string's or beam's length, a five-hundredth of a bar's (along
    it), a hundredth of a plate's side."""
    if state.plate:
        return 0.01 * state.length
    return (0.002 if state.medium is Medium.BAR else 0.02) * state.length


def tap_speed(state: ContinuumState) -> float:
    """A tap's speed (m/s): on a string or bar, what leaves it lifted by `start_size` between the fronts (the
    stretch's speed times its width over 2c, its momentum shared between two fronts); on a beam or plate, the
    pluck's size times a few times the first mode's ω."""
    m = medium(state)
    h = start_size(state)
    if isinstance(m, Continuum) and m.kind is not Kind.BEAM:
        return 4 * m.speed * h / (TAP_WIDTH * m.length)
    return 10 * h * TWO_PI * first_hz(state)


# ------------------------------------------------------------------ texts


def first_hz(state: ContinuumState) -> float:
    s = setup(state)
    if isinstance(s.medium, Plate):
        omega = cb.plate_body(s.medium, 0.0).omega
    else:
        omega = cb.continuum_omega(s.medium, s.theory, s.poisson)
    return float(omega[omega > 0][0]) / TWO_PI


def info(state: ContinuumState) -> str:
    """The medium's wave speed (a plate's and a beam's √(D/ρh) or a), its fundamental and its mass."""
    m = medium(state)
    f1 = fmt(first_hz(state), "Hz", 4)
    if isinstance(m, Plate):
        mass = m.surface_mass * m.area
        return f"√(D/ρh) = {number(m.scale, 4)} m²/s; the first mode at {f1}; mass {fmt(mass, 'kg', 3)}."
    if m.kind is Kind.BEAM:
        speed = f"√(EI/ρA) = {number(m.speed, 4)} m²/s (ω = κ²√(EI/ρA))"
        if state.thick:
            speed += f"; L/h = {number(m.length / m.depth, 3)}"
    else:
        speed = f"c = {number(m.speed, 4)} m/s, Z = {number(m.mass_per_length * m.speed, 3)} N·s/m"
    if state.matched:
        return f"{speed}; the matched end takes every wave away, so it has no modes."
    rigid = {0: "", 1: "; one rigid-body mode", 2: "; two rigid-body modes"}[m.rigid_modes]
    return f"{speed}; the first mode at {f1}{rigid}."


def mesh_top_hz(state: ContinuumState) -> float:
    """The highest frequency a wave on the mesh can have (its top branch's top, past which nothing travels)."""
    m = medium(state)
    assert isinstance(m, Continuum), "a 1D medium"
    spec = mesh_spec(state)
    h = m.length / spec.elements
    if spec.cell_ratio != 1.0:
        top = cb.diatomic_dispersion(m, h, spec.cell_ratio, np.array([0.0]))[0, 1]
        return float(top) / TWO_PI
    if m.kind is Kind.BEAM:
        kappa = np.linspace(0.0, math.pi / h, KAPPA_POINTS)
        return float(np.max(dispersion(m, h, spec.scheme, kappa))) / TWO_PI
    return float(string_dispersion(m, h, spec.scheme, math.pi / h)) / TWO_PI


def mesh_text(state: ContinuumState) -> str:
    """The element's length, the mesh's cut-off and its two-mass gap."""
    m = medium(state)
    if isinstance(m, Plate):
        return "A plate has no mesh here: its modes are its own."
    spec = mesh_spec(state)
    h = m.length / spec.elements
    text = f"Δx = {fmt(h, 'm', 3)}; waves stop at κ = π/Δx = {number(math.pi / h, 3)} rad/m"
    if spec.cell_ratio != 1.0:
        lo, hi = gap_hz(m, h, spec.cell_ratio)
        return f"{text}. The two masses leave a gap from {fmt(lo, 'Hz', 4)} to {fmt(hi, 'Hz', 4)}."
    return f"{text}, {fmt(mesh_top_hz(state), 'Hz', 4)} on the mesh."


def gap_hz(c: Continuum, h: float, ratio: float) -> tuple[float, float]:
    """A two-mass chain's stop band: its lower branch's top and its upper's bottom (Hz)."""
    top = cb.diatomic_dispersion(c, h, ratio, np.array([math.pi / (2 * h)]))[0]
    return float(top[0]) / TWO_PI, float(top[1]) / TWO_PI


# ------------------------------------------------------------------ the bodies


@dataclass(frozen=True)
class BodyView:
    """The 1D continuum and its mesh now (m): the continuum along x, the mesh's nodes and the curve its elements
    make between them, a two-mass mesh's heavier nodes; a bar's motion is along it (`axial`)."""

    axial: bool
    length: float
    x: np.ndarray
    u: np.ndarray
    nodes: np.ndarray
    w: np.ndarray
    curve_x: np.ndarray
    curve: np.ndarray
    heavy: np.ndarray  # the mesh's heavier nodes (bool per node)
    joint: float | None  # where a joint is (m)
    matched: bool
    left: End
    right: End
    peak: float  # the largest displacement now, the continuum's or the mesh's
    held: float | None  # where the hand holds (m)


def body_view(run: LiveContinuum) -> BodyView:
    c = run.setup.medium
    assert isinstance(c, Continuum), "a 1D medium"
    x, u = run.continuum_shape()
    nodes, w = run.mesh_shape()
    s = cb.s_grid()
    curve = run.mesh_curve(s)
    spec = run.setup.mesh
    masses = cb.node_masses(spec)
    heavy = masses > 1.0 + 1e-9 if spec.cell_ratio != 1.0 else np.zeros(nodes.size, dtype=bool)
    joint = None
    if spec.joint_at is not None:
        node = cb.joint_node(spec)
        assert node is not None, "a joint has its node"
        joint = node * c.length / spec.elements
    peak = float(max(np.max(np.abs(u)) if u.size else 0.0, np.max(np.abs(w)) if w.size else 0.0))
    held = None if run.held is None else float(run.held[0]) * c.length
    return BodyView(
        c.kind is Kind.BAR,
        c.length,
        x,
        u,
        nodes,
        w,
        s * c.length,
        curve,
        heavy,
        joint,
        spec.matched,
        c.left,
        c.right,
        peak,
        held,
    )


def sections(view: BodyView, gain: float) -> tuple[np.ndarray, np.ndarray]:
    """A bar's sections: where each rests and where it is now, its displacement times `gain`."""
    rest = np.linspace(0.0, view.length, SECTIONS)
    return rest, rest + gain * np.interp(rest, view.x, view.u)


@dataclass(frozen=True)
class PlateView:
    x: np.ndarray
    y: np.ndarray
    u: np.ndarray  # rows along y; NaN off a circular plate
    peak: float
    circular: bool
    a: float
    b: float
    drive: tuple[float, float] | None  # where it's pushed (m), when shaken
    held: tuple[float, float] | None


def plate_view(run: LiveContinuum) -> PlateView:
    p = run.setup.medium
    assert isinstance(p, Plate) and run.grid is not None, "a plate"
    u = run.plate_shape()
    peak = float(np.nanmax(np.abs(u))) if np.any(np.isfinite(u)) else 0.0
    held = None if run.held is None else (float(run.held[0][0]), float(run.held[0][1]))
    return PlateView(
        run.grid.x,
        run.grid.y,
        u,
        peak,
        p.circular,
        p.a,
        p.b,
        run.drive_point() if run.drive.on else None,
        held,
    )


# ------------------------------------------------------------------ the dispersion plot


@dataclass(frozen=True)
class Curve:
    x: np.ndarray
    y: np.ndarray
    role: str
    name: str
    dashed: bool = False


@dataclass(frozen=True)
class Marks:
    x: np.ndarray
    y: np.ndarray
    role: str
    hollow: bool  # a wave that doesn't travel
    faded: bool  # measured on an earlier setup


@dataclass(frozen=True)
class DispersionView:
    curves: tuple[Curve, ...]
    points: tuple[Marks, ...]
    freq_hz: float
    shaking: bool
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    cut_off: float | None  # κ = π/h (or π/2h for two masses a cell)
    note: str


def _continuum_curve(m: Continuum, th: Theory, kappa: np.ndarray) -> np.ndarray:
    """The continuum's ω(κ) (rad/s): Timoshenko's lower branch for a thick beam."""
    if m.kind is Kind.BEAM and th is not Theory.EULER:
        from ..core.beams_plates import Beam, beam_omega

        return beam_omega(Beam(m.length, m.depth, m.width, Material(m.modulus, cb.POISSON, m.density)), kappa, th)
    return m.omega(kappa)


def _marks(points: list[DispersionPoint], faded: bool) -> list[Marks]:
    out = []
    for body, role in (("continuum", CONTINUUM_ROLE), ("mesh", MESH_ROLE)):
        for travels in (True, False):
            chosen = [p for p in points if p.body == body and p.travels == travels]
            if chosen:
                out.append(
                    Marks(
                        np.array([p.kappa for p in chosen]),
                        np.array([p.freq_hz for p in chosen]),
                        "faint" if faded else role,
                        not travels,
                        faded,
                    )
                )
    return out


def dispersion_view(state: ContinuumState, run: LiveContinuum, theory_on: bool) -> DispersionView:
    """The landed points, the drive's frequency, and (asked for) the theory's curves (see the module)."""
    s = run.setup
    m = s.medium
    key = s.key()
    points = [*_marks(run.recorder.earlier(key), True), *_marks(run.recorder.current(key), False)]
    if isinstance(m, Plate):
        top = max(4.0 * first_hz(state), 1.2 * state.freq_hz)
        kappa_top = math.sqrt(TWO_PI * top / m.scale)
        kappa = np.linspace(0.0, kappa_top, KAPPA_POINTS)
        plate = (Curve(kappa, m.scale * kappa**2 / TWO_PI, CONTINUUM_ROLE, "Plate"),) if theory_on else ()
        return DispersionView(
            plate,
            tuple(points),
            state.freq_hz,
            state.shake,
            (0.0, kappa_top),
            (0.0, top),
            None,
            "A plate's waves run every way at once, so the page measures no wavenumber on it: ω = √(D/ρh) κ², a "
            "beam's law, shown with the theory.",
        )
    spec = s.mesh
    h = m.length / spec.elements
    two = spec.cell_ratio != 1.0
    cut = math.pi / (2 * h) if two else math.pi / h
    beam_second = m.kind is Kind.BEAM and spec.scheme is not Scheme.LUMPED
    right = (2 * math.pi / h) if beam_second else PAST_CUTOFF * math.pi / h
    top_hz = mesh_top_hz(state)
    far = np.linspace(0.0, right, KAPPA_POINTS)
    cont = _continuum_curve(m, s.theory, far) / TWO_PI
    y_top = 1.15 * max(top_hz, float(np.interp(math.pi / h, far, cont)), state.freq_hz)
    curves: list[Curve] = []
    if theory_on:
        name = "Continuum" if s.theory is Theory.EULER else "Continuum (Timoshenko)"
        curves.append(Curve(far, cont, CONTINUUM_ROLE, name))
        near = np.linspace(0.0, cut, KAPPA_POINTS)
        if two:
            branches = cb.diatomic_dispersion(m, h, spec.cell_ratio, near) / TWO_PI
            curves.append(Curve(near, branches[:, 0], MESH_ROLE, "Mesh"))
            curves.append(Curve(near, branches[:, 1], MESH_ROLE, "Mesh, upper branch", dashed=True))
        elif m.kind is Kind.BEAM:
            branches = dispersion(m, h, spec.scheme, near) / TWO_PI
            curves.append(Curve(near, branches[:, 0], MESH_ROLE, "Mesh"))
            if branches.shape[1] > 1:
                # the second branch drawn on from π/h to 2π/h, where the plot places its points
                curves.append(Curve(2 * math.pi / h - near, branches[:, 1], MESH_ROLE, "Mesh, second branch", True))
        else:
            curves.append(Curve(near, string_dispersion(m, h, spec.scheme, near) / TWO_PI, MESH_ROLE, "Mesh"))
    note = _dispersion_note(state, run)
    return DispersionView(
        tuple(curves),
        tuple(points),
        state.freq_hz,
        state.shake,
        (0.0, right),
        (0.0, y_top),
        cut,
        note,
    )


def _dispersion_note(state: ContinuumState, run: LiveContinuum) -> str:
    if not state.shake:
        return "Shake the left end (Drive) and a point lands for each body once its swing has settled."
    waiting = [name for name, w in run.windows.items() if not w.landed]
    if not waiting:
        return "Both landed: drag the frequency line to another, or change the medium or the mesh."
    names = " and ".join("the continuum" if n == "continuum" else "the mesh" for n in waiting)
    return f"Shaking at {fmt(state.freq_hz, 'Hz', 4)}: waiting for {names} to settle."


# ------------------------------------------------------------------ the mesh's error


@dataclass(frozen=True)
class ErrorView:
    curves: tuple[Curve, ...]  # each scheme's error (%) against the mode number
    chosen: int  # the mode chosen
    modes: int  # how many the plot spans
    convergence: tuple[Curve, ...]  # the chosen mode's |error| against N, each scheme's
    elements: int
    note: str


def error_view(state: ContinuumState) -> ErrorView:
    m = medium(state)
    if isinstance(m, Plate):
        return ErrorView((), 1, 1, (), 1, "A plate has no mesh here: pick a string, a bar or a beam.")
    s = coerced(state)
    if s.masses is Masses.TWO:
        return ErrorView(
            (),
            1,
            1,
            (),
            s.elements,
            "Two masses a cell aren't a model of this string, so they have no error to measure: they're another "
            "medium, with a gap in its frequencies (the Dispersion tab).",
        )
    curves, conv = [], []
    count = 0
    for scheme in SCHEMES:
        _, err = errors(FEModel(m, s.elements, scheme))
        count = max(count, err.size)
        n = np.arange(1, err.size + 1)
        curves.append(Curve(n.astype(float), 100 * err, SCHEME_ROLES[scheme], scheme.value))
    chosen = int(min(max(s.mode, 1), max(count, 1)))
    notes = []
    for scheme in SCHEMES:
        counts, errs = convergence(m, scheme, chosen)
        if counts.size:
            conv.append(Curve(counts.astype(float), np.abs(errs), SCHEME_ROLES[scheme], scheme.value))
            p = order(counts, errs)
            if p is not None:
                notes.append(f"{scheme.value.lower()} N<sup>−{number(p, 2)}</sup>")
    note = f"Mode {chosen}'s error falls as " + ", ".join(notes) + "." if notes else ""
    return ErrorView(tuple(curves), chosen, max(count, 1), tuple(conv), s.elements, note)


# ------------------------------------------------------------------ modes per hertz


@dataclass(frozen=True)
class DensityView:
    continuum: Curve  # N(f), a step at each mode
    mesh: Curve | None
    asymptote: Curve
    top: float  # Hz the plot spans
    note: str


def _staircase(freqs: np.ndarray, top: float) -> tuple[np.ndarray, np.ndarray]:
    f = np.sort(freqs[(freqs > 0) & (freqs <= top)])
    x = np.concatenate([[0.0], np.repeat(f, 2), [top]])
    y = np.concatenate([[0.0, 0.0], np.repeat(np.arange(1, f.size + 1), 2)]).astype(float)
    return x, y[: x.size]


def density_view(state: ContinuumState) -> DensityView:
    """The modes below f (see the module), the continuum's and the mesh's, against the asymptote."""
    s = setup(state)
    m = s.medium
    if isinstance(m, Plate):
        omega = cb._plate_shapes(m, cb.PLATE_POINTS, cb.PLATE_MODES)[0]
        freqs = omega / TWO_PI
        top = float(np.sort(freqs)[min(40, freqs.size - 1)])
        f = np.linspace(0.0, top, 101)
        slope = m.area / 2 / m.scale  # modes per Hz
        x, y = _staircase(freqs, top)
        return DensityView(
            Curve(x, y, CONTINUUM_ROLE, "Plate"),
            None,
            Curve(f, slope * f, "muted", "(S/2)√(ρh/D) f", dashed=True),
            top,
            f"(S/2)√(ρh/D) = {number(slope, 3)} modes per hertz, one every {fmt(1 / slope, 'Hz', 3)}, whatever "
            "the frequency.",
        )
    mesh = cb.Mesh(m, s.mesh)
    mesh_f = np.zeros(0)
    if not s.mesh.matched:  # a matched end leaves the mesh no modes; else they're real
        body = cb.mesh_body(mesh, 0.0)
        assert isinstance(body, cb.ModalBody), "undamped, no dashpot"
        mesh_f = body.omega / TWO_PI
    cont_f = cb.continuum_omega(m, s.theory, s.poisson) / TWO_PI
    top = 1.3 * float(np.max(mesh_f)) if mesh_f.size else float(np.sort(cont_f)[min(30, cont_f.size - 1)])
    f = np.linspace(0.0, top, 201)
    L = m.length
    if m.kind is Kind.BEAM:
        asym = (L / math.pi) * np.sqrt(TWO_PI * f / m.speed)
        label = "(L/π)√(ω/a)"
        note = "A beam's modes spread apart, ever fewer to each hertz: N grows as √f."
    else:
        asym = 2 * L * f / m.speed
        label = "2Lf/c"
        note = f"A string's or bar's modes are evenly spaced, 2L/c = {number(2 * L / m.speed, 3)} to each hertz."
    if mesh_f.size:
        note += f" The mesh has only {mesh_f[mesh_f > 0].size} flexible modes, and none above its cut-off."
    cx, cy = _staircase(cont_f, top)
    mesh_curve = None
    if mesh_f.size:
        mx, my = _staircase(mesh_f, top)
        mesh_curve = Curve(mx, my, MESH_ROLE, "Mesh")
    return DensityView(
        Curve(cx, cy, CONTINUUM_ROLE, "Continuum"), mesh_curve, Curve(f, asym, "muted", label, True), top, note
    )


__all__ = [
    "CONVERGENCE_COUNTS",
    "LEFT_ENDS",
    "MASSES",
    "MEDIA",
    "RIGHT_ENDS",
    "TABS",
    "BodyView",
    "ContinuumState",
    "DensityView",
    "DispersionView",
    "ErrorView",
    "Masses",
    "Medium",
    "PlateView",
    "Start",
]
