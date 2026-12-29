"""Fluid–structure's view model (#478): what the page draws and prints, from its state and its live run
(`native/app/src/fluid_page.rs` binds it; the run is `live_fluid.LiveFluid`).

The page's state is a `FluidTrial` (its trials, its problems' setups and Defaults share it): the body (a cylinder on a
spring, a tank held still, or a tank on a structure), the cylinder's density, spring, damper, fluid and pipe, the
tank's length, depth and screens, the structure's mass and frequency, whether the structure is driven and at what
frequency, the theory shown or not, and the tab. Each panel has a function from it and the points the run has landed:

- `added_view`: the **Added mass** tab: each pluck's C<sub>a</sub> against R/R<sub>o</sub>, and its frequency over the
  dry one against ρ<sub>s</sub>/ρ<sub>f</sub>; behind *Show the theory* Fritz's curve and 1/√(1 + C<sub>a</sub>ρ<sub>f</sub>/ρ<sub>s</sub>).
- `slosh_view`: the **Sloshing** tab: each tap's slosh frequency against the depth; behind *Show the theory*
  ω² = gκ tanh κd and its shallow and deep limits.
- `damper_view`: the **Damper** tab: the structure's swing over F/k<sub>s</sub>, a point each time a held frequency
  settles; behind *Show the theory* the response with the tank and without its water, and Den Hartog's peak.
- `info`, `readout`, `strip_label`: the texts.

What the run lands is kept by `Landed`, a list a tab, each point with what it was measured on.

Working on it: keep it free of Qt (see the package's docstring); `tests/test_fluid_view.py` checks the panels against
runs of the live model, and every trial's numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.added_mass import AIR, WATER
from ..core.practice import Placement, Prediction
from ..core.sloshing import G, damper_response, den_hartog, loaded_frequency, mass_ratio
from . import live_fluid as lf
from .live_fluid import CYLINDER, DRIVE, FREE, TANK_HELD, TANK_ON, AddedPoint, DwellPoint, SloshPoint
from .plot import Curve
from .text import fmt
from .text import number as sig

TAB_ADDED, TAB_SLOSH, TAB_DAMPER = range(3)
BODIES = lf.BODIES
BODY_NAMES = ("A cylinder on a spring", "A tank, held still", "A tank on a structure")
BODY_TABS = {CYLINDER: TAB_ADDED, TANK_HELD: TAB_SLOSH, TANK_ON: TAB_DAMPER}
FLUIDS = lf.FLUIDS
FLUID_NAMES = ("Water", "Air")
MODES = (FREE, DRIVE)
MODE_NAMES = ("Free: pluck it", "Drive the structure")
RADIUS = 0.05  # m: the cylinder's
BREADTH = 2.0  # m: the tank's, across the motion
STRUCTURE_ZETA = 0.01
FORCE = 2000.0  # N: the drive on the structure
GAPS = np.linspace(0.0, 0.97, 200)  # R/R_o across the Added mass tab
DENSITY_RATIOS = np.geomspace(0.1, 1e4, 200)  # ρ_s/ρ_f
CA_SPAN = (0.5, 100.0)
RATIO_SPAN = (0.0, 1.05)
DEPTHS = np.geomspace(0.01, 3.0, 200)  # m, the Sloshing tab's
DAMPER_SPAN = (0.6, 1.4)  # × the structure's frequency
DAMPER_Y = (0.3, 100.0)
GRIPS = lf.GRIPS
TONNE = 1000.0

# The Damper plot's legend entries, by key: the page maps each to its item.
LEGEND = {
    "points": "Landed by dwelling",
    "earlier": "Before a change",
    "with": "With the tank sloshing",
    "bare": "Without its water",
    "hartog": "Den Hartog's best peak",
}


@dataclass(frozen=True)
class FluidTrial:
    """The page's settings, as a trial sets them (see the module); a trial also starts the run its way: the body
    (the cylinder or the structure) let go from `pluck_mm`, the surface at the far wall from `tap_mm`, or the drive
    from rest."""

    name: str
    note: str
    body: str = CYLINDER
    density: float = 7850.0  # kg/m³: the cylinder's
    stiffness: float = 1e4  # N/m a meter
    damping: float = 5.0  # N·s/m a meter
    fluid: float = WATER
    walled: bool = False  # in a pipe
    ratio: float = 1.2  # the pipe's radius over the cylinder's
    length: float = 2.0  # m: the tank
    depth: float = 0.4
    screens: float = 13.0  # %: the sloshing's damping
    structure_mass: float = 20.0  # t
    structure_hz: float = 0.5
    mode: str = FREE  # the structure's
    freq_hz: float = 0.5
    pluck_mm: float = 0.0
    tap_mm: float = 0.0
    theory: bool = False
    tab: int = TAB_ADDED
    predict: Prediction | Placement | None = None

    def params(self) -> lf.Params:
        return lf.Params(
            self.body,
            RADIUS,
            self.density,
            self.stiffness,
            self.damping,
            self.fluid,
            self.ratio if self.walled else math.inf,
            self.length,
            self.depth,
            BREADTH,
            self.screens / 100,
            self.structure_mass * TONNE,
            self.structure_hz,
            STRUCTURE_ZETA,
        )

    def excitation(self) -> lf.Excitation:
        """Driven only when the structure is."""
        return lf.Excitation(self.mode if self.body == TANK_ON else FREE, FORCE, self.freq_hz)


class Landed:
    """The points the run has landed, a list a tab (see the module)."""

    def __init__(self) -> None:
        self._last: AddedPoint | SloshPoint | DwellPoint | None = None
        self.added: list[AddedPoint] = []
        self.slosh: list[SloshPoint] = []
        self.dwell: list[DwellPoint] = []

    def clear(self) -> None:
        self.added, self.slosh, self.dwell = [], [], []
        self._last = None

    def last(self) -> AddedPoint | SloshPoint | DwellPoint | None:
        """The latest landed point of any kind."""
        return self._last

    def land(self, point: AddedPoint | SloshPoint | DwellPoint) -> None:
        if isinstance(point, AddedPoint):
            self.added.append(point)
        elif isinstance(point, SloshPoint):
            self.slosh.append(point)
        else:
            self.dwell = [d for d in self.dwell if not (d.key == point.key and d.freq_hz == point.freq_hz)]
            self.dwell.append(point)
        self._last = point


def hz(f: float) -> str:
    """A frequency in Hz, never mHz."""
    return fmt(f, "Hz", smallest="")


def mass(kg: float) -> str:
    """A mass in kg, or g under 1 kg (never "mkg")."""
    return fmt(1000 * kg, "g")


def fluid_name(fluid: float) -> str:
    return "air" if fluid == AIR else "water" if fluid == WATER else f"a fluid of {sig(fluid)} kg/m³"


def info(state: FluidTrial) -> str:
    """The line under the body's boxes: what it is, without what it will do."""
    p = state.params()
    if state.body == CYLINDER:
        where = (
            f"in a pipe {sig(state.ratio)} times its radius" if state.walled else "in open " + fluid_name(state.fluid)
        )
        if state.walled:
            where += f", full of {fluid_name(state.fluid)}"
        return (
            f"A cylinder {sig(1000 * RADIUS)} mm in radius, {sig(p.mass)} kg a meter, {where}. In vacuum its "
            f"spring would ring it at {hz(p.dry_hz)}."
        )
    tank = p.tank()
    water = (
        f"{sig(tank.liquid_mass)} kg of water, {sig(state.length)} m long and {sig(BREADTH)} m across, "
        f"{sig(state.depth)} m deep"
        if state.depth > 0
        else "an empty tank"
    )
    if state.body == TANK_HELD:
        return f"The tank holds {water}."
    return (
        f"The structure, {sig(state.structure_mass)} t at {hz(state.structure_hz)} (ζ = "
        f"{sig(100 * STRUCTURE_ZETA)} %), carries {water}."
    )


def strip_label(state: FluidTrial) -> str:
    """What the strip plots: the body's displacement, or the surface at the far wall."""
    if state.body == TANK_HELD:
        return "Surface at the far wall η"
    return "Displacement x" if state.body == CYLINDER else "Structure's displacement x"


# ------------------------------------------------------------------ the Added mass tab


def _gap(ratio: float) -> float:
    """R/R_o: 0 in open fluid."""
    return 0.0 if math.isinf(ratio) else 1.0 / ratio


def fritz(gap: np.ndarray) -> np.ndarray:
    """C<sub>a</sub> against R/R<sub>o</sub>: (R<sub>o</sub>² + R²)/(R<sub>o</sub>² − R²)."""
    return (1 + gap**2) / (1 - gap**2)


@dataclass(frozen=True)
class AddedView:
    coefficient: Curve  # each pluck's C_a against R/R_o
    ratio: Curve  # its frequency over the dry one against ρ_s/ρ_f, at the gap now
    ratio_other: Curve  # at other gaps
    fritz: Curve | None  # the theory: C_a against R/R_o
    open_line: Curve | None  # C_a = 1
    ratio_curve: Curve | None  # 1/√(1 + C_a ρ_f/ρ_s) at the gap now
    gap_now: float  # R/R_o now, and ρ_s/ρ_f now: where the reader is
    density_now: float
    note: str


def added_view(state: FluidTrial, points: list[AddedPoint]) -> AddedView:
    p = state.params()
    gap = _gap(p.gap_ratio)
    same = [q for q in points if q.gap_ratio == p.gap_ratio]
    other = [q for q in points if q.gap_ratio != p.gap_ratio]
    theory = state.theory
    if not points:
        note = "Pluck the cylinder: drag it sideways and let go. Once it has rung four times its point lands."
    else:
        q = points[-1]
        where = "open " + fluid_name(q.fluid) if math.isinf(q.gap_ratio) else f"R<sub>o</sub>/R = {sig(q.gap_ratio)}"
        note = (
            f"Last: in {where}, it rang at {hz(q.natural_hz)}, {sig(q.frequency_ratio, 4)} of its "
            f"{hz(q.dry_hz)} in vacuum: m<sub>a</sub> = k/ω² − m = {mass(q.added)} a meter, "
            f"C<sub>a</sub> = {sig(q.coefficient, 4)}."
        )
    return AddedView(
        Curve(np.array([_gap(q.gap_ratio) for q in points]), np.array([q.coefficient for q in points])),
        Curve(np.array([q.density_ratio for q in same]), np.array([q.frequency_ratio for q in same])),
        Curve(np.array([q.density_ratio for q in other]), np.array([q.frequency_ratio for q in other])),
        Curve(GAPS, fritz(GAPS)) if theory else None,
        Curve(np.array([0.0, 1.0]), np.array([1.0, 1.0])) if theory else None,
        Curve(DENSITY_RATIOS, 1 / np.sqrt(1 + p.coefficient / DENSITY_RATIOS)) if theory else None,
        gap,
        state.density / state.fluid,
        note,
    )


# ------------------------------------------------------------------ the Sloshing tab


def slosh_hz(length: float, depth: np.ndarray) -> np.ndarray:
    """The first mode's frequency: ω² = gκ tanh κd, κ = π/L."""
    k = math.pi / length
    return np.sqrt(G * k * np.tanh(k * depth)) / (2 * math.pi)


@dataclass(frozen=True)
class SloshView:
    points: Curve  # each tap's slosh frequency against the depth, at the length now
    other: Curve  # at other lengths
    exact: Curve | None  # the theory
    shallow: Curve | None  # √(gd)/2L
    deep: Curve | None  # √(gπ/L)/2π
    depth_now: float
    note: str


def slosh_view(state: FluidTrial, points: list[SloshPoint]) -> SloshView:
    L = state.length
    same = [q for q in points if q.length == L]
    other = [q for q in points if q.length != L]
    theory = state.theory
    if not points:
        note = (
            "Tap the surface: drag the water at the far wall up or down and let go. After four swings, its point lands."
        )
    else:
        q = points[-1]
        note = (
            f"Last: {sig(q.depth)} m deep in the {sig(q.length)} m tank (d/L = {sig(q.ratio)}), it sloshed at "
            f"{hz(q.natural_hz)}."
        )
    deep = math.sqrt(G * math.pi / L) / (2 * math.pi)
    return SloshView(
        Curve(np.array([q.depth for q in same]), np.array([q.natural_hz for q in same])),
        Curve(np.array([q.depth for q in other]), np.array([q.natural_hz for q in other])),
        Curve(DEPTHS, slosh_hz(L, DEPTHS)) if theory else None,
        Curve(DEPTHS, np.sqrt(G * DEPTHS) / (2 * L)) if theory else None,
        Curve(DEPTHS[[0, -1]], np.array([deep, deep])) if theory else None,
        state.depth,
        note,
    )


# ------------------------------------------------------------------ the Damper tab


def damper_span(state: FluidTrial, points: list[DwellPoint]) -> tuple[float, float]:
    """The frequencies shown: about the structure's, widened to take in the drive and the points."""
    lo, hi = (r * state.structure_hz for r in DAMPER_SPAN)
    fs = [state.freq_hz, *(q.freq_hz for q in points)]
    return min(lo, 0.95 * min(fs)), max(hi, 1.05 * max(fs))


@dataclass(frozen=True)
class DamperView:
    points: Curve  # the swings landed on this structure and tank, over F/k_s
    earlier: Curve  # before a change
    with_tank: Curve | None  # the theory
    bare: Curve | None
    hartog: Curve | None  # Den Hartog's peak √(1 + 2/μ), across
    freq_now: float
    x_span: tuple[float, float]
    legend: tuple[str, ...]
    note: str


def damper_view(state: FluidTrial, points: list[DwellPoint], key: tuple) -> DamperView:
    p = state.params()
    current = [q for q in points if q.key == key]
    earlier = [q for q in points if q.key != key]
    span = damper_span(state, points)
    f = np.linspace(*span, 600)
    theory = state.theory
    structure, damper = p.structure(), p.damper()
    with_tank = Curve(f, np.abs(damper_response(structure, damper, f))) if theory else None
    bare = Curve(f, np.abs(damper_response(structure, None, f))) if theory else None
    hartog = None
    if theory and damper is not None:
        top = den_hartog(mass_ratio(structure, damper))[2]
        hartog = Curve(np.array(span), np.array([top, top]))
    legend = tuple(
        name
        for name, shown in (
            ("points", bool(current)),
            ("earlier", bool(earlier)),
            ("with", with_tank is not None and damper is not None),
            ("bare", bare is not None),
            ("hartog", hartog is not None),
        )
        if shown
    )
    if state.mode != DRIVE:
        note = "Drive the structure, and hold a frequency until the swing settles: its point lands."
    elif not current:
        note = "Hold the frequency until the swing settles (speed the run up): its point lands."
    else:
        q = current[-1]
        note = f"Last: steady at {hz(q.freq_hz)}, the structure swings {sig(q.ratio, 3)} times F/k<sub>s</sub>."
    if theory and damper is not None:
        mu = mass_ratio(structure, damper)
        tune, _, _ = den_hartog(mu)
        note += (
            f" Its first sloshing mass is μ = {sig(mu, 3)} of the rest; Den Hartog would tune it to "
            f"{hz(tune * loaded_frequency(structure, damper))}."
        )
    return DamperView(
        Curve(np.array([q.freq_hz for q in current]), np.array([q.ratio for q in current])),
        Curve(np.array([q.freq_hz for q in earlier]), np.array([q.ratio for q in earlier])),
        with_tank if damper is not None else None,
        bare,
        hartog,
        state.freq_hz,
        span,
        legend,
        note,
    )


# ------------------------------------------------------------------ the readout


def readout(
    state: FluidTrial, t: float, held: bool, moving: bool, last: AddedPoint | SloshPoint | DwellPoint | None
) -> str:
    """The line under the strip: the time, and what the last landed point says, or what to do next."""
    head = f"t = {sig(t, 4)} s. "
    if held:
        return head + "Held: let go to set it ringing."
    if state.body == CYLINDER:
        if isinstance(last, AddedPoint):
            return head + (
                f"It rang at {hz(last.natural_hz)}: m + m<sub>a</sub> = k/ω² = "
                f"{mass(last.added + state.density * math.pi * RADIUS**2)} a meter, so m<sub>a</sub> = "
                f"{mass(last.added)}, C<sub>a</sub> = {sig(last.coefficient, 4)}."
            )
        return head + ("Ringing: its point lands after four swings." if moving else "At rest: pluck it.")
    if state.body == TANK_HELD:
        if state.depth <= 0:
            return head + "The tank is empty."
        if isinstance(last, SloshPoint):
            return head + f"It sloshed at {hz(last.natural_hz)}."
        return head + ("Sloshing: its point lands after four swings." if moving else "At rest: tap the surface.")
    if state.mode == DRIVE:
        if isinstance(last, DwellPoint) and last.freq_hz == state.freq_hz:
            return (
                head + f"Steady at {hz(last.freq_hz)}: the structure swings {sig(last.ratio, 3)} times F/k<sub>s</sub>."
            )
        return head + f"Driven at {hz(state.freq_hz)}: settling."
    return head + ("Swinging." if moving else "At rest: pluck the structure, or tap the water.")
