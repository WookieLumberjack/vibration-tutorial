"""The Simulation & modal analysis page's view model (#478 items 7 and 9): its state, and what each panel shows.

The page's state is `SimTrial`: the chain element by element (or a preset's), the force or ground motion, and how the
page shows it (the strip chart's coordinates, the energy by type or by mode, the speed, the window, the method, the
release's size, the tab). Its trials, its practice problems' setups and Defaults are all `SimTrial`s, and the page's
one `apply_trial` sets any of them up.

One pure function per panel, each plain data (colors as theme roles' names, `style.role`):

- `mode_entries`: the modes by the method picked, as rows the table, the shapes, the phasors, the release and the
  tune and fit combos share;
- `table_view`: the modal table's headers, tips and cells; `modal_note`, the note under it;
- `frf_view`: the Frequency response tab's curves (a force's receptance or the ground's transmissibility, the
  chain without its absorber dashed, the modes' lines), and `friction_view` its describing-function curves;
- `plot_curves` and `plot_rows`: the strip chart's curves in the coordinates picked, and its rows from the record;
- `energy_state`: the energy bars;
- `store_stride`, `release_state`, `clock_text`: what the frame loop keeps, a release's start, the run's clock.

`setup(t)` (`chain(t)` or its `preset(t)`, and `force_settings(t, n)`) and `state_of(...)` turn a state into the chain and force and back, so the page's
`practice_state` round-trips through its `load_setup` (Defaults).

Working on it: Qt-free (the package's docstring); `tests/test_readiness.py` checks these return plain data on the
page's opening state and every trial, `tests/test_simulation_view.py` what they show.
"""

from __future__ import annotations

import enum
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from ..core import ChainSystem, ForceKind, ForceSettings, ModalResult, modal_analysis
from ..core.describing import friction_frf, friction_transmissibility
from ..core.modal import frf, transmissibility
from ..core.practice import Prediction
from ..core.presets import Preset, presets
from .text import number as sig

TWO_PI = 2.0 * math.pi


# ------------------------------------------------------------------ the state


@dataclass(frozen=True)
class SimTrial:
    name: str
    note: str
    preset: str = ""  # a preset's name (or the start of it); else the uniform 4-mass chain, changed by:
    n: int = 4
    damping: tuple[tuple[int, float], ...] = ()  # (element index, c) pairs
    friction: float = 0.0  # N on every mass
    state_space: bool = False
    coords: str = "Physical"  # the Plot coordinates entry it starts with (COORDS)
    by_mode: bool = False  # the energy panel by mode
    speed: float = 1.0
    window: float = 10.0  # s of plot
    release: int | None = None  # the modal table's row to release
    amplitude: float = 20.0  # mm, the release's initial displacement
    animate: bool = False
    tune: int = 0  # mode to tune the harmonic force to (1-based), 0 to leave it
    kind: ForceKind | None = None
    sweep: tuple[float, float, float] | None = None  # chirp start, end (Hz) and time (s)
    base: tuple[float, float] | None = None  # ground motion: amplitude (mm) and frequency (Hz)
    apply: bool = False  # switch the force on
    frf_tab: bool = False  # show the Frequency response tab
    damping_tab: bool = False  # show the Damping tab
    swept: int = 0  # the Damping tab's damper (0-based)
    curves: bool = False  # the Damping tab's curves shown over its points
    masses: tuple[float, ...] = ()  # each element's value, in place of the uniform chain's (n of them)
    springs: tuple[float, ...] = ()
    dampers: tuple[float, ...] = ()
    target: int | None = None  # the mass the force is on (0-based), else the last
    freq_hz: float | None = None  # the harmonic force's frequency
    force: float | None = None  # its amplitude, N
    predict: Prediction | None = None  # asked before it runs (Things to try)


COORDS = ("Physical", "Modal", "Energy", "Element forces")  # the strip chart's coordinates, as SimTrial.coords
SPEEDS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)  # the run's speeds, as SimTrial.speed


def chain(t: SimTrial) -> ChainSystem:
    """The chain a trial (not a preset) sets up: the uniform one of `n` masses, or its own elements, then its
    dampers changed and its friction."""
    n = len(t.masses) if t.masses else t.n
    system = ChainSystem.uniform(n)
    for values, given in ((system.masses, t.masses), (system.stiffness, t.springs), (system.damping, t.dampers)):
        if given:
            values[:] = np.asarray(given, dtype=float)
    for i, c in t.damping:
        system.damping[i] = c
    system.friction[:] = t.friction
    return system


def force_settings(t: SimTrial, n: int) -> ForceSettings:
    """The force (or ground motion) a trial sets up on a chain of `n` masses."""
    settings = ForceSettings(target=n - 1 if t.target is None else t.target)
    if t.freq_hz is not None:
        settings = replace(settings, freq_hz=t.freq_hz)
    if t.force is not None:
        settings = replace(settings, amplitude=t.force)
    if t.kind is not None:
        settings = replace(settings, kind=t.kind)
    if t.sweep is not None:
        settings = replace(settings, sweep_start_hz=t.sweep[0], sweep_end_hz=t.sweep[1], sweep_time=t.sweep[2])
    if t.base is not None:
        settings = replace(settings, base=True, base_amplitude=t.base[0] * 1e-3, freq_hz=t.base[1])
    return settings


def preset(t: SimTrial) -> Preset | None:
    """The preset a trial loads (by its name or the start of it), or None."""
    return next(p for p in presets() if p.name.startswith(t.preset)) if t.preset else None


def setup(t: SimTrial) -> tuple[ChainSystem, ForceSettings]:
    """The chain and the force a trial sets up: its preset's, or its own."""
    p = preset(t)
    if p is not None:
        return p.system, p.force
    system = chain(t)
    return system, force_settings(t, system.n)


def state_of(system: ChainSystem, s: ForceSettings, shown: SimTrial) -> SimTrial:
    """The page's state: its chain and force, on `shown` (how the page shows it: its bound controls' fields)."""
    return replace(
        shown,
        name="",
        note="",
        n=system.n,
        friction=float(system.friction.max()),
        masses=tuple(float(v) for v in system.masses),
        springs=tuple(float(v) for v in system.stiffness),
        dampers=tuple(float(v) for v in system.damping),
        kind=s.kind,
        sweep=(s.sweep_start_hz, s.sweep_end_hz, s.sweep_time) if s.kind is ForceKind.CHIRP else None,
        base=(1e3 * s.base_amplitude, s.freq_hz) if s.base else None,
        target=s.target,
        freq_hz=s.freq_hz,
        force=s.amplitude,
    )


# ------------------------------------------------------------------ the modes


class Method(enum.Enum):
    CLASSICAL = "Classical: N real modes (undamped Kφ = ω²Mφ)"
    STATE_SPACE = "State-space: 2N complex modes (damped ż = Az)"


MODE_COLORS = 8  # every theme's mode colors (`tests/test_simulation_view.py` checks)


def mode_role(r: int) -> str:
    """Mode r's color (0-based), a theme role's name: the theme's mode colors in turn."""
    return f"mode.{r % MODE_COLORS}"


@dataclass(frozen=True)
class ModeEntry:
    key: str  # row label, e.g. "Mode 2" or "λ3"; also identifies it for the fit combo
    shape: np.ndarray  # complex displacement shape, largest |entry| = 1 (real for classical)
    spin: int  # +1 / -1: the shape rotates as e^{+iωt} / e^{-iωt}; 0 if non-oscillatory
    freq_hz: float  # frequency to tune / fit to; 0 if none (rigid or non-oscillatory)
    color: str  # a theme role's name ("mode.0")
    legend: str | None  # mode-shape legend text; None hides it (the conjugate of a pair)
    state0: np.ndarray  # real [x, v] released by "Release selected mode", largest |x| = 1

    @property
    def listed(self) -> bool:
        """Offered in the tune / fit combos (skips rigid modes and conjugate duplicates)."""
        return self.freq_hz > 0 and self.legend is not None


def mode_entries(result: ModalResult, method: Method) -> list[ModeEntry]:
    """The modes by `method`, reduced to the same rows so the table, the shapes, the phasors, the release and the
    tune and fit combos treat them alike."""
    if method is Method.CLASSICAL:
        return [
            ModeEntry(
                key=f"Mode {m.index}",
                shape=m.shape.astype(complex),
                spin=1,
                freq_hz=m.fn_hz,
                color=mode_role(r),
                legend=f"Mode {m.index}: {sig(m.fn_hz)} Hz",
                state0=np.concatenate([m.shape, np.zeros_like(m.shape)]),
            )
            for r, m in enumerate(result.modes)
        ]

    entries = []
    group = -1  # one color per conjugate pair or real root
    for m in result.complex_modes:
        first = m.conjugate is None or m.conjugate > m.index
        if first:
            group += 1
        if m.is_oscillatory:
            legend = f"λ{m.index},{m.conjugate}: {sig(m.fd_hz)} Hz" if first else None
        else:
            legend = f"λ{m.index}: {time_constant_text(m.eigenvalue.real)}"
        entries.append(
            ModeEntry(
                key=f"λ{m.index}",
                shape=m.shape,
                spin=int(np.sign(m.eigenvalue.imag)) if m.is_oscillatory else 0,
                freq_hz=m.fd_hz if m.is_oscillatory else 0.0,
                color=mode_role(group),
                legend=legend,
                # x(t) = Re(psi e^{lambda t}) needs x0 = Re(psi) and v0 = Re(lambda psi).
                # Re is the same for psi and its conjugate, so both release the same motion.
                state0=m.state_vector.real.copy(),
            )
        )
    return entries


def time_constant_text(root: float) -> str:
    """Describe a real eigenvalue by its decay time constant tau = -1/lambda."""
    return "rigid (τ = ∞)" if abs(root) < 1e-9 else f"τ = {sig(-1.0 / root)} s"


def rotate(entry: ModeEntry, theta: float) -> np.ndarray:
    """ψ e^{±iθ}: a mode's complex amplitudes at phase theta (static if non-oscillatory)."""
    return entry.shape * complex(math.cos(theta), entry.spin * math.sin(theta))


def release_state(entry: ModeEntry, amplitude_mm: float) -> np.ndarray:
    """The state [x, v] (m, m/s) a mode's release starts from: its shape, the mass moving most at `amplitude_mm`."""
    return entry.state0 * amplitude_mm * 1e-3


# ------------------------------------------------------------------ the modal table and its note

CLASSICAL_HEADERS = ("Mode", "fₙ [Hz]", "ζ modal", "ζ exact", "f damped", "ζ friction")
CLASSICAL_TIPS = (
    "Mode number (ordered by undamped natural frequency)",
    "Undamped natural frequency: Kφ = ω²Mφ",
    "Modal damping ratio φᵀCφ / (2ωₙ) using the undamped (mass-normalized) mode shape. "
    "Exact only for proportional damping.",
    "Exact damping ratio from the complex eigenvalue λ of the state matrix: -Re(λ)/|λ|",
    "Damped natural frequency Im(λ)/2π, in Hz",
    "<p>Equivalent viscous damping ratio of the Coulomb friction, for the mode vibrating with "
    "the <i>Initial displacement</i> below at the mass that moves most.</p>"
    "<p>Friction takes a fixed amplitude ΔA per cycle out of the mode (4F<sub>f</sub>/k for a "
    "single mass), whatever its size; a damper with ratio ζ takes about 2πζA. Matching the "
    "two gives ζ = ΔA / 2πA, the energy-equivalent damper c<sub>eq</sub> = 4F<sub>f</sub>/πωX. "
    "It falls as the amplitude grows: friction damps small motions most.</p>"
    "<p>Add it to ζ exact for the total. It assumes the motion stays in the mode shape, which "
    "friction, being nonlinear, only roughly allows.</p>",
)
FRICTION_COLUMN = 5
STATE_SPACE_HEADERS = ("λ #", "λ [1/s]", "|λ|/2π [Hz]", "ζ", "f damped")
STATE_SPACE_TIPS = (
    "Eigenvalue number: all 2N eigenvalues of the state matrix A, ordered by |λ|. "
    "λ* marks the complex conjugate of another row.",
    "<p>Eigenvalue of A. Re(λ) = σ is the decay rate, Im(λ) = ±ω<sub>d</sub> the oscillation frequency. "
    "Oscillatory eigenvalues come in conjugate pairs; real ones are non-oscillatory.</p>",
    "Natural frequency ωₙ = |λ| (for a real eigenvalue this is only a decay rate)",
    "Damping ratio -Re(λ)/|λ|, exact for any damping",
    "Damped frequency |Im(λ)|/2π, in Hz. For a real eigenvalue: its decay time constant τ = -1/λ",
)


@dataclass(frozen=True)
class TableView:
    headers: tuple[str, ...]
    tips: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]  # each row's cells
    colors: tuple[str, ...]  # each row's first cell's color, a theme role
    hidden: tuple[int, ...]  # the columns not shown (the friction column without friction)


def _ratio(z: float) -> str:
    return f"{z:.4f}"


def table_view(result: ModalResult, method: Method, friction_zeta: np.ndarray | None = None) -> TableView:
    """The modal table: `friction_zeta` (one per mode, or None) fills the classical table's friction column."""
    entries = mode_entries(result, method)
    colors = tuple(e.color for e in entries)
    rows: list[tuple[str, ...]] = []
    if method is Method.CLASSICAL:
        for r, mode in enumerate(result.modes):
            d = mode.damped
            rows.append(
                (
                    str(mode.index),
                    sig(mode.fn_hz, 4),
                    "rigid" if math.isnan(mode.zeta_modal) else _ratio(mode.zeta_modal),
                    _ratio(d.zeta) if d else "overdamped",
                    sig(d.fd_hz, 4) if d else "—",
                    "—" if friction_zeta is None or math.isnan(friction_zeta[r]) else _ratio(friction_zeta[r]),
                )
            )
        hidden = (FRICTION_COLUMN,) if friction_zeta is None else ()
        return TableView(CLASSICAL_HEADERS, CLASSICAL_TIPS, tuple(rows), colors, hidden)
    for m in result.complex_modes:
        lam = m.eigenvalue
        if m.is_oscillatory:
            conj = m.conjugate is not None and m.conjugate < m.index
            rows.append(
                (
                    f"{m.index} = λ{m.conjugate}*" if conj else str(m.index),
                    f"{sig(lam.real, 4)} {'−' if lam.imag < 0 else '+'} {sig(abs(lam.imag), 4)}i",
                    sig(m.fn_hz, 4),
                    _ratio(m.zeta),
                    sig(m.fd_hz, 4),
                )
            )
        else:
            rows.append((str(m.index), sig(lam.real, 4), "—", "real", time_constant_text(lam.real)))
    return TableView(STATE_SPACE_HEADERS, STATE_SPACE_TIPS, tuple(rows), colors, ())


def modal_note(system: ChainSystem, result: ModalResult, method: Method) -> str:
    """The note under the modal table: proportional or not, what the method gives, friction left out."""
    notes = []
    n = system.n
    if method is Method.STATE_SPACE:
        notes.append(
            f"State-space form: N = {n} second-order equations → 2N = {2 * n} first-order "
            "ones, so 2N eigenvalues. Oscillatory ones come in conjugate pairs λ, λ* that "
            "together make one real motion x(t) = 2 Re(ψ e<sup>λt</sup>)."
        )
        if result.is_proportional:
            notes.append("Damping is <b>proportional</b>, so every ψ is real (phases 0° or 180°).")
        else:
            notes.append(
                "Damping is <b>non-proportional</b>, so the ψ are complex: the masses peak "
                "at different times (select a row to see the phases)."
            )
    elif result.is_proportional:
        notes.append(
            "Damping is <b>proportional</b>: it does not couple the undamped modes, so the "
            "modes are real and ζ modal = ζ exact."
        )
    else:
        notes.append(
            "Damping is <b>non-proportional</b>: it couples the undamped modes "
            f"(coupling index {result.coupling:.2f}; 0 = none, 1 = strong). The exact damped "
            "modes are complex (masses peak at different times) and ζ modal is an approximation."
        )
    if method is Method.CLASSICAL and system.friction.any():
        notes.append(
            "Friction is nonlinear, so the modes leave it out; <i>ζ friction</i> is its "
            "equivalent damping at the initial displacement below, larger for smaller motions."
        )
    notes.append("<a href='#background'>Why?</a>")
    if method is Method.CLASSICAL and result.overdamped_roots:
        roots = ", ".join(f"{sig(r)}" for r in result.overdamped_roots)
        notes.append(f"Non-oscillatory (overdamped) roots λ = {roots} 1/s.")
    return " ".join(notes)


# ------------------------------------------------------------------ the frequency response

UNDAMPED = 1e-9  # a mode's ζ at most this is undamped: its fₙ is left off the FRF grid
FRF_POINTS = 1500
FRICTION_POINTS = 600  # describing-function curves: friction rounds the peaks, so fewer points do


def frequency_grid(result: ModalResult, points: int) -> np.ndarray:
    """Log-spaced FRF frequencies [Hz] spanning the modes, plus every peak."""
    freqs_n = np.array([m.fn_hz for m in result.modes])
    # A rigid-body mode's frequency is 0 up to rounding; H is singular there.
    freqs_n = freqs_n[freqs_n > 1e-6 * max(freqs_n.max(), 1e-300)]
    lo = 0.2 * freqs_n.min() if freqs_n.size else 0.1
    hi = 2.5 * freqs_n.max() if freqs_n.size else 10.0
    f = np.geomspace(lo, hi, points)
    # Include the damped peaks so lightly damped resonances are not clipped. An undamped mode's peak is
    # infinite and H singular on it, so it gets two points either side instead (a single undamped mass's
    # k − ω²m is exactly 0 there). Undamped up to rounding too: a damper at a mode's node leaves it a ζ of 1e-32.
    peaks = [
        m.damped.fd_hz
        for m in result.modes
        if m.damped is not None and m.damped.zeta > UNDAMPED and lo < m.damped.fd_hz < hi
    ]
    on = [m.fn_hz for m in result.modes if m.fn_hz in freqs_n and m.zeta_modal > UNDAMPED]
    near = [
        m.fn_hz * (1 + s)
        for m in result.modes
        if m.fn_hz in freqs_n and not m.zeta_modal > UNDAMPED
        for s in (-1e-6, 1e-6)
    ]
    return np.unique(np.concatenate([f, peaks, on, near]))


@dataclass(frozen=True)
class FrfCurve:
    magnitude: np.ndarray
    phase: np.ndarray | None  # degrees, unwrapped; None: magnitude only (the reference)
    color: str  # a theme role
    style: str  # "solid", "dash" (the chain without its absorber) or "dashdot" (friction)
    name: str | None  # its legend, or None


@dataclass(frozen=True)
class FrictionArgs:
    """What the describing-function curves need: worked out only when the plot shows (`friction_view`)."""

    system: ChainSystem
    freqs: np.ndarray
    input_dof: int
    base: bool
    amplitude: float  # N, or m of ground motion


@dataclass(frozen=True)
class FrfView:
    freqs: np.ndarray  # Hz
    curves: tuple[FrfCurve, ...]
    mode_lines: tuple[tuple[float, str], ...]  # each mode's fₙ and color
    label: str  # the magnitude axis's
    title: str
    span: tuple[float, float]  # Hz
    friction: FrictionArgs | None


def frf_view(
    system: ChainSystem,
    result: ModalResult,
    input_dof: int,
    base: bool = False,
    reference: ChainSystem | None = None,
    friction_amplitude: float | None = None,
) -> FrfView:
    """Receptance for a force at `input_dof`, or with `base` the transmissibility from the ground.

    A `reference` system (fewer masses: the chain without its absorber) is drawn thin and dashed, unless the force
    is on a mass it lacks. With `friction_amplitude` (the force in N, or the ground motion in m) and friction on the
    chain, the describing-function response at that amplitude is to be drawn dash-dot (`friction_view`).
    """
    f = frequency_grid(result, FRF_POINTS)
    lo, hi = f[0], f[-1]
    if reference is not None and not base and input_dof >= reference.n:
        reference = None
    if reference is not None:
        # Its resonant peaks, so a lightly damped one is not clipped (its undamped fₙ is
        # left out: an undamped absorber tuned to it would put an exact zero there).
        peaks = [m.damped.fd_hz for m in modal_analysis(reference).modes if m.damped is not None]
        f = np.union1d(f, [p for p in peaks if lo < p < hi])
    H = transmissibility(system, f) if base else frf(system, f, input_dof)
    curves = [
        FrfCurve(np.abs(H[:, i]), np.degrees(np.unwrap(np.angle(H[:, i]))), f"mass.{i}", "solid", f"x{i + 1}")
        for i in range(system.n)
    ]
    if reference is not None:
        H0 = transmissibility(reference, f) if base else frf(reference, f, input_dof)
        curves += [FrfCurve(np.abs(H0[:, i]), None, f"mass.{i}", "dash", None) for i in range(reference.n)]
    lines = tuple((float(m.fn_hz), mode_role(r)) for r, m in enumerate(m for m in result.modes if lo < m.fn_hz))
    source = "Ground motion" if base else f"Force at m{input_dof + 1}"
    without = f" · thin dashed: without m{system.n}" if reference is not None else ""
    with_friction = ""
    friction = None
    if friction_amplitude and system.friction.any():
        amount = f"{sig(1e3 * friction_amplitude)} mm" if base else f"{sig(friction_amplitude)} N"
        with_friction = f" · dash-dot: friction at {amount}"
        friction = FrictionArgs(system, frequency_grid(result, FRICTION_POINTS), input_dof, base, friction_amplitude)
    return FrfView(
        f,
        tuple(curves),
        lines,
        "|X / X<sub>g</sub>|" if base else "|X / F|  [m/N]",
        f"{source} · dotted: fₙ · dashed: drive{without}{with_friction}",
        (float(lo), float(hi)),
        friction,
    )


def friction_view(args: FrictionArgs) -> tuple[np.ndarray, tuple[FrfCurve, ...]]:
    """The describing-function curves (frequencies, one curve per mass): NaN where friction holds a mass still."""
    f = args.freqs
    response = (
        friction_transmissibility(args.system, f, args.amplitude)
        if args.base
        else friction_frf(args.system, f, args.input_dof, args.amplitude)
    )
    H = response.X / args.amplitude
    H[response.stuck] = np.nan  # a mass held by friction: no point on log axes
    curves = []
    for i in range(args.system.n):
        ph = np.degrees(np.angle(H[:, i]))
        ok = np.isfinite(ph)
        ph[ok] = np.degrees(np.unwrap(np.radians(ph[ok])))
        curves.append(FrfCurve(np.abs(H[:, i]), ph, f"mass.{i}", "dashdot", None))
    return f, tuple(curves)


def drive_hz(s: ForceSettings, on: bool, frequency: float | None) -> float | None:
    """Where the FRF marks the drive: the harmonic's frequency, or where a running chirp has swept to."""
    chirping = s.kind is ForceKind.CHIRP and on
    return frequency if s.kind is ForceKind.HARMONIC or chirping else None


# ------------------------------------------------------------------ the strip chart

# Energy curves: (legend, energy role), in the order of energy_curves().
ENERGY_CURVES = (
    ("T", "energy_colors.kinetic"),
    ("V", "energy_colors.potential"),
    ("T + V", "energy_colors.stored"),
    ("E₀", "energy_colors.added"),
    ("W", "energy_colors.work"),
    ("D", "energy_colors.dissipated"),
    ("D<sub>f</sub>", "energy_colors.friction"),
)
MIN_ENERGY_SPAN = 1e-9  # J; smaller energies are the float noise of decayed motion
# Which element forces to plot: (combo text, key, legend format).
ELEMENT_FORCES = (
    ("Springs", "spring", "k{}"),
    ("Dampers", "damper", "c{}"),
    ("Spring + damper", "total", "k{0} + c{0}"),
)
MIN_FORCE_SPAN = 1e-4  # N


@dataclass(frozen=True)
class Curves:
    """The strip chart's upper plot: its title, a (legend, color role) per curve, its units and least span. With
    no curves, it's the masses' displacements (`TimeHistoryPlot.set_dof`)."""

    title: str
    curves: tuple[tuple[str, str], ...]
    units: str | None = None
    min_span: float = 0.0


def plot_curves(coords: str, element: int, n: int, entries: list[ModeEntry]) -> Curves:
    """The strip chart's curves in the coordinates picked (COORDS), `element` the element forces' pick."""
    if coords == "Element forces":
        label, _, form = ELEMENT_FORCES[element]
        curves = tuple((form.format(i + 1), f"mass.{i}") for i in range(n))
        return Curves(f"Tension: {label.lower()}", curves, "N", MIN_FORCE_SPAN)
    if coords == "Energy":
        return Curves("Energy", ENERGY_CURVES, "J", MIN_ENERGY_SPAN)
    if coords == "Modal":
        # One coordinate per classical mode, conjugate pair or real root: the entries with a legend, in the column
        # order of modal_coordinate_map. Legend text is e.g. "Mode 2: 3.1 Hz" or "λ3,4: 3.0 Hz"; keep the name.
        return Curves("Modal coordinate", tuple((e.legend.split(":")[0], e.color) for e in entries if e.legend))
    return Curves("Displacement", ())


def energy_curves(e: np.ndarray) -> np.ndarray:
    """History energy columns (T, V, E0, W, D, D_f) -> the ENERGY_CURVES (T, V, T + V, E0, W, D, D_f)."""
    return np.column_stack([e[:, :2], e[:, 0] + e[:, 1], e[:, 2:]])


def element_curves(s_el: np.ndarray, element: int) -> np.ndarray:
    """History element forces (n springs, n dampers) -> the element forces picked."""
    n = s_el.shape[1] // 2
    key = ELEMENT_FORCES[element][1]
    if key == "spring":
        return s_el[:, :n]
    if key == "damper":
        return s_el[:, n:]
    return s_el[:, :n] + s_el[:, n:]


def plot_rows(
    coords: str,
    element: int,
    modal_map: np.ndarray,
    x: np.ndarray,
    v: np.ndarray,
    f: np.ndarray,
    e: np.ndarray,
    s_el: np.ndarray,
    g: np.ndarray,
) -> Callable[[slice | np.ndarray], np.ndarray]:
    """The strip chart's rows at an index into the record's window: the curves picked, then the force.

    The plot derives only the rows it needs (new samples and the decimated ones), so a long window isn't projected
    onto the modes, or summed, every frame.
    """
    n = x.shape[1]

    def rows(i: slice | np.ndarray) -> np.ndarray:
        if coords == "Element forces":
            y = element_curves(s_el[i], element)
        elif coords == "Energy":
            y = energy_curves(e[i])
        elif coords == "Modal":
            y = (x[i] - g[i, :1]) @ modal_map[:n] + (v[i] - g[i, 1:]) @ modal_map[n:]
        else:
            y = x[i]
        return np.column_stack([y, f[i]])

    return rows


# ------------------------------------------------------------------ the energy bars


@dataclass
class EnergyState:
    kinetic: float = 0.0
    potential: float = 0.0
    modal: np.ndarray = field(default_factory=lambda: np.zeros(0))
    added: float = 0.0
    work: float = 0.0
    dissipated: float = 0.0
    friction: float = 0.0
    relative: bool = False  # modal holds the energy of the motion relative to a moving ground

    @property
    def stored(self) -> float:
        return self.kinetic + self.potential


def energy_state(
    system: ChainSystem,
    result: ModalResult,
    x: np.ndarray,
    v: np.ndarray,
    ground: float,
    ground_velocity: float,
    ledger: tuple[float, float, float, float],
) -> EnergyState:
    """The energy now: stored (kinetic of the motion, potential of the stretch relative to the ground), each mode's
    share, and the ledger since the reset (`ledger`: added by releases and edits, the work in, the dampers' and
    friction's losses)."""
    from ..core import kinetic_energy, modal_energies, potential_energy

    xr, vr = x - ground, v - ground_velocity
    added, work, dissipated, friction = ledger
    return EnergyState(
        kinetic=float(kinetic_energy(system, v).sum()),
        potential=float(potential_energy(system, xr).sum()),
        modal=modal_energies(system, result, xr, vr),
        added=added,
        work=work,
        dissipated=dissipated,
        friction=friction,
        relative=bool(ground or ground_velocity),
    )


# ------------------------------------------------------------------ the run

# The history keeps samples at least STORE_DT apart, or STORE_PER_PERIOD to the fastest mode's or the forcing's
# period (the steps take 40-80) where that's shorter, or a tenth of a pulse: a fast step (a stiff chain) then
# doesn't fill it in a few seconds, or cost the recording of every step.
STORE_DT = 1e-3  # s
STORE_PER_PERIOD = 16


def store_stride(step: float, fastest_hz: float, s: ForceSettings) -> int:
    """Steps between the samples the history keeps (STORE_DT, STORE_PER_PERIOD)."""
    spacing = STORE_DT
    if fastest_hz > 0:
        spacing = min(spacing, 1.0 / (STORE_PER_PERIOD * fastest_hz))
    if s.kind is ForceKind.PULSE:
        spacing = min(spacing, s.pulse_duration / 10.0)
    return max(1, int(spacing / step))


def clock_text(t: float, step: float, looking_back: float | None = None) -> str:
    """The run's clock: the time and step, or the instant scrubbed back to."""
    if looking_back is not None:
        return f"{looking_back:8.3f} s   (looking back; paused at {t:.3f} s)"
    return f"{t:8.3f} s   (step {sig(step * 1e3)} ms)"
