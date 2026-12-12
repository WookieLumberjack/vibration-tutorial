"""Test planning's view model (#478 Phase 5): its state, and what each panel shows, without Qt.

The page's state is a `PlanningState` (its trials, `practice_state()` and `load_setup` all use one): the chain
(empty, the one the page follows), the sensors (how many target modes, how many sensors, how they're placed; by
hand, the masses), the operating point (the mass the force is on, its frequency, the reference sensor), the run's
speed and the tab. `resolve` turns its relative settings (the last mass, mode 1's frequency) into the chain's.

Where the sensors go is worked out, not run (`plan`: `core/test_planning`'s placement and its quality); the chain
runs live under the operating force (`live_planning.LivePlanning`), its ODS built from the response as it runs. Each
panel has a function here:

- `chain_picture(live, at)`: the chain now (or scrubbed back), the force on its mass, the sensors and the reference.
- `free_body(live, element, scale)`: the forces on the picked mass now: its springs', its dampers', the drive's.
- `trace(live, element)`: the picked mass's and the reference's displacements, the last `TRACE_S` s.
- `ods_view(live, plan)`: the ODS built so far, a quarter cycle on, the mode most like it, the measured points at
  the sensors; `readout(live, plan)` says how far it has settled and what it is like.
- `placement_view(s, plan)`: the target modes with the sensors on them, EfI's eliminations step by step, the
  placement against the methods' (information, noise, the worst auto-MAC) and its auto-MAC.
- `spectrum_curves(live, plan)`, `spectrum_dots(live)`, `parts_view(live)`: every mass's steady response over
  frequency, the live ODS's amplitudes at the drive on it, and each mode's share of the ODS.

Working on it: Qt-free (the package's docstring); `tests/test_planning_view.py` checks the panels and the trials'
claims, `tests/test_readiness.py` that they're plain data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ..core.modal import mac
from ..core.model import ChainSystem
from ..core.practice import Prediction
from ..core.test_planning import (
    Method,
    Placement,
    Quality,
    at_phase,
    ods,
    ods_parts,
    ods_spectrum,
    place,
    quality,
    spectrum_grid,
    undamped_modes,
)
from .chain_state import ChainFields
from .free_body import ArrowScale, FreeBody, arrow
from .live_planning import Drive, LivePlanning
from .modal_test import FORCE_FLOOR
from .plot import Curve
from .table import Cell
from .text import fixed
from .text import number as sig

TAB_PLACEMENT, TAB_ODS, TAB_THEORY = range(3)
METHODS = tuple(Method)
SPEEDS = (0.3, 1.0, 3.0, 10.0, 30.0)
TRACE_S = 10.0  # s of the run the trace shows
COLORS = 8  # the themes' mode and mass colors
FORCE = 1.0  # N, the operating force's amplitude
SETTLED = 0.01  # the live ODS within this (relative) of the steady one: settled
QUIET_REFERENCE = 0.2  # a reference moving under this share of the most: its ratios magnify its noise


@dataclass(frozen=True)
class PlanningState(ChainFields):
    name: str
    note: str
    targets: int = 3
    sensors: int = 3
    method: Method = Method.EFI
    hand: tuple[int, ...] = ()  # masses with a sensor, from 0, for Method.HAND
    force: int = -1  # the mass the operating force is on, from 0 (negative: from the last)
    hz: float | None = None  # the operating frequency; None: mode 1's
    reference: int = -1  # the reference sensor's mass, from 0 (negative: from the last)
    speed: float = 3.0
    tab: int = TAB_PLACEMENT
    predict: Prediction | None = None  # asked before it runs, once the reader has played (Things to try)


def resolve(s: PlanningState, system: ChainSystem) -> PlanningState:
    """The state on `system`: its counts within the chain, the masses counted from 0, the frequency in Hz."""
    n = system.n
    hz = s.hz if s.hz is not None else round(float(undamped_modes(system)[0][0]), 3)
    return replace(
        s,
        targets=min(max(int(s.targets), 1), n),
        sensors=min(max(int(s.sensors), 1), n),
        hand=tuple(sorted({int(i) for i in s.hand if 0 <= i < n})),
        force=int(s.force) % n if s.force < 0 else min(int(s.force), n - 1),
        reference=int(s.reference) % n if s.reference < 0 else min(int(s.reference), n - 1),
        hz=float(hz),
    )


# ------------------------------------------------------------- the sensors
@dataclass(frozen=True)
class Plan:
    """Where the sensors go, and what they're worth: every undamped mode (Hz, mass-normalized shapes), the targets,
    the placement and its quality; `raised`: EfI was asked for fewer sensors than targets, and given one a target."""

    hz: np.ndarray
    phi: np.ndarray
    targets: int
    method: Method
    placement: Placement
    quality: Quality
    raised: bool
    keep: int  # the sensors the methods compare with

    @property
    def sensors(self) -> tuple[int, ...]:
        return tuple(int(i) for i in self.placement.sensors)

    def mask(self) -> np.ndarray:
        m = np.zeros(self.phi.shape[0], dtype=bool)
        m[list(self.sensors)] = True
        return m


def plan(s: PlanningState, system: ChainSystem) -> Plan:
    """The sensors placed as `s` (resolved) says, on `system`."""
    n = system.n
    hz, phi = undamped_modes(system)
    m = min(s.targets, n)
    efi = s.method in (Method.EFI, Method.EFI_DPR)
    keep = max(min(s.sensors, n), m)
    T = phi[:, :m]
    placed = place(T, hz[:m], s.method, keep if efi else min(s.sensors, n), s.hand)
    return Plan(hz, phi, m, s.method, placed, quality(T, placed.sensors), efi and keep > s.sensors, keep)


def toggled(s: PlanningState, p: Plan, i: int) -> PlanningState:
    """A sensor put on mass i, or taken off it, by hand: the placement as it was, by hand, with that change."""
    on = set(p.sensors)
    on.symmetric_difference_update({i})
    return replace(s, method=Method.HAND, hand=tuple(sorted(on)), sensors=max(len(on), 1))


# ------------------------------------------------------------- the run
def drive(s: PlanningState) -> Drive:
    assert s.hz is not None, "resolved"
    return Drive(mass=s.force, freq=s.hz, force=FORCE)


def live(s: PlanningState, system: ChainSystem, p: Plan | None = None) -> LivePlanning:
    """The run for a resolved state, at rest."""
    p = p or plan(s, system)
    return LivePlanning(system, drive(s), p.mask(), s.reference)


def configure(run: LivePlanning, s: PlanningState, p: Plan) -> None:
    """The run set as `s` (resolved) and its plan say, as it runs: the drive changed (marked) only if it differs."""
    run.set_drive(drive(s))
    run.set_sensors(p.mask())
    run.set_reference(s.reference)


def info(p: Plan) -> str:
    """The targets, by frequency."""
    return f"Targets: the lowest {p.targets} modes, " + ", ".join(f"{sig(f, 4)}" for f in p.hz[: p.targets]) + " Hz."


@dataclass(frozen=True)
class ChainPicture:
    """The chain drawn now: each mass's displacement (m), the force (N) on mass `driven`, its scale, the peak, the
    sensors and the reference (0-based)."""

    x: np.ndarray
    force: float
    force_scale: float
    peak: float
    driven: int
    sensors: tuple[int, ...]
    reference: int


def chain_picture(live: LivePlanning, at: float | None = None) -> ChainPicture:
    """The chain now, or as the record has it at `at` (scrubbed back)."""
    n = live.n
    _, recent = live.record.window(2.0)
    peak = float(np.max(np.abs(recent[:, :n]))) if recent.size else 0.0
    sensors = tuple(int(i) for i in np.flatnonzero(live.sensors))
    scale = 1.2 * live.drive.force
    x, f = live.x.copy(), live.force
    if at is not None and live.record.size:
        times = live.record.t[: live.record.size]
        row = live.record.y[min(int(np.searchsorted(times, at)), live.record.size - 1)]
        x, f = row[:n].copy(), float(row[n])
    return ChainPicture(x, f, scale, peak, live.drive.mass, sensors, live.reference)


def _arrow(name: str, symbol: str, value: float, role: str, short: str | None = None):
    return arrow(name, symbol, 0.0 if abs(value) < FORCE_FLOOR else float(value), role, short)


def free_body(live: LivePlanning, element: int, scale: ArrowScale | None = None) -> FreeBody:
    """The forces on the picked mass now: the spring and damper on each side and, on the driven mass, the force;
    their net is m a."""
    s, n = live.system, live.n
    i = min(max(element, 0), n - 1)
    x, v = live.z[:n], live.z[n:]
    below_x = x[i - 1] if i > 0 else 0.0
    below_v = v[i - 1] if i > 0 else 0.0
    arrows = [
        _arrow("spring", "k(x − x₋)", -s.stiffness[i] * (x[i] - below_x), "energy.potential", "k"),
        _arrow("damper", "c(ẋ − ẋ₋)", -s.damping[i] * (v[i] - below_v), "energy.dissipated", "c"),
    ]
    if i + 1 < n:
        arrows += [
            _arrow("spring above", "k(x₊ − x)", s.stiffness[i + 1] * (x[i + 1] - x[i]), "energy.potential", "k₊"),
            _arrow("damper above", "c(ẋ₊ − ẋ)", s.damping[i + 1] * (v[i + 1] - v[i]), "energy.dissipated", "c₊"),
        ]
    if i == live.drive.mass:
        arrows.append(_arrow("drive", "F sin Ωt", live.force, "force", "F"))
    net = _arrow("net", "mẍ", math.fsum(a.value for a in arrows), "strong")
    largest = max(abs(a.value) for a in (*arrows, net))
    k = scale.update(live.t, largest) if scale is not None else (1.0 / largest if largest > 0 else 0.0)
    return FreeBody(tuple(arrows), net, k)


@dataclass(frozen=True)
class TraceView:
    picked: Curve  # the picked mass's displacement (m)
    reference: Curve  # the reference sensor's
    span: tuple[float, float]
    marks: tuple[float, ...]
    top: float  # m: the largest shown


def trace(live: LivePlanning, element: int) -> TraceView:
    n = live.n
    i = min(max(element, 0), n - 1)
    t, y = live.record.window(TRACE_S)
    end = max(live.t, TRACE_S)
    if not t.size:
        return TraceView(Curve.empty(), Curve.empty(), (end - TRACE_S, end), (), 0.0)
    r = live.reference
    return TraceView(
        Curve(t, y[:, i]),
        Curve(t, y[:, r]),
        (end - TRACE_S, end),
        tuple(e for e in live.edits if e >= end - TRACE_S),
        float(np.max(np.abs(y[:, [i, r]]))),
    )


# ------------------------------------------------------------- the ODS
@dataclass(frozen=True)
class OdsView:
    """The ODS built so far, along the chain (the ground at 0): at the instant it's largest (scaled to 1), a quarter
    cycle on, the mode most like it (`mode`, 0-based, its MAC `macs[mode]`), the measured points at the sensors (the
    ratios to the reference, on the same scale), the force's and the reference's masses; `error`: how far from the
    steady ODS, relatively; `periods` it's built over. Empty before a whole period since the last change."""

    ods: Curve
    quarter: Curve
    mode_shape: Curve
    measured: Curve
    mode: int
    macs: np.ndarray
    driven: int
    reference: int
    error: float
    periods: int

    @property
    def empty(self) -> bool:
        return self.ods.x.size == 0


def _turned(x: np.ndarray) -> tuple[np.ndarray, float]:
    """The complex shape turned to the instant it's largest, its largest entry positive: (shape, its scale)."""
    shape = at_phase(x)
    sign = 1.0 if shape[np.argmax(np.abs(shape))] >= 0 else -1.0
    turned = x * np.exp(-0.5j * np.angle(np.sum(x * x))) * sign
    return turned, float(np.max(np.abs(turned.real))) or float(np.max(np.abs(x)))


def ods_view(live: LivePlanning, p: Plan) -> OdsView:
    n = live.n
    X = live.ods()
    periods = min(live.periods(), 4)
    blank = Curve.empty()
    if X is None or not np.any(X):
        return OdsView(blank, blank, blank, blank, 0, np.zeros(n), live.drive.mass, live.reference, math.inf, 0)
    idx = np.arange(n + 1, dtype=float)
    turned, scale = _turned(X)
    real, quad = turned.real / scale, turned.imag / scale
    macs = np.array([mac(X, p.phi[:, r]) for r in range(n)])
    best = int(np.argmax(macs))
    phi = p.phi[:, best] * (1.0 if p.phi[:, best] @ real >= 0 else -1.0)
    exact = -1j * live.drive.force * ods(live.system, live.drive.mass, live.drive.freq)
    error = float(np.linalg.norm(X - exact) / np.linalg.norm(exact))
    # a test's points: each sensor's ratio to the reference, back on the ODS's scale through the reference's own
    on = np.flatnonzero(live.sensors)
    T = live.measured()
    if T is not None and on.size:
        points = (T[on] * turned[live.reference]).real / scale
        measured = Curve(on + 1.0, points)
    else:
        measured = blank
    return OdsView(
        Curve(idx, np.concatenate([[0.0], real])),
        Curve(idx, np.concatenate([[0.0], quad])),
        Curve(idx, np.concatenate([[0.0], phi / np.max(np.abs(phi))])),
        measured,
        best,
        macs,
        live.drive.mass,
        live.reference,
        error,
        periods,
    )


def readout(live: LivePlanning, view: OdsView) -> str:
    """How far the ODS has settled, what it's like, and what the reference does to the ratios."""
    if view.empty:
        return "Waiting for a whole period of the force since the last change."
    f, n = live.drive.freq, live.n
    if view.error > SETTLED:
        state = f"Building: {view.periods} period{'s' if view.periods != 1 else ''} in, {sig(100 * view.error, 2)} % from steady"
    else:
        state = "Settled"
    others = sorted(range(n), key=lambda r: -view.macs[r])[:2]
    X = live.ods()
    assert X is not None, "the view isn't empty"
    ratio = abs(X[live.reference]) / float(np.max(np.abs(X)))
    text = (
        f"{state}. At {sig(f, 4)} Hz, a force on mass {live.drive.mass + 1}: MAC "
        + " and ".join(f"{fixed(view.macs[r], 3)} with mode {r + 1}" for r in others)
        + f". The reference, mass {live.reference + 1}, moves {sig(100 * ratio)} % as much as the most"
    )
    if ratio < QUIET_REFERENCE:
        text += f": every ratio X<sub>j</sub>/X<sub>ref</sub> is up to {sig(1 / ratio)} times its sensor's motion, its noise with it."
    else:
        text += "."
    return text


# ------------------------------------------------------------- the tabs
def _share(information: float) -> str:
    """A Fisher information share in %, a tiny one as a power of ten."""
    pct = 100 * information
    if pct >= 0.01 or pct == 0:
        return f"{sig(pct)} %"
    exponent = math.floor(math.log10(pct))
    return f"{sig(pct / 10**exponent, 2)} × 10<sup>{exponent}</sup> %"


def _times(x: float) -> str:
    return "∞" if not np.isfinite(x) else f"×{sig(x)}"


@dataclass(frozen=True)
class ModeLine:
    name: str
    curve: Curve
    role: str
    sensors: Curve  # its value at each sensor


@dataclass(frozen=True)
class Table:
    head: tuple[str, ...]
    rows: tuple[tuple[Cell, ...], ...]


@dataclass(frozen=True)
class PlacementView:
    modes: tuple[ModeLine, ...]
    sensors: tuple[int, ...]  # masses, from 0
    n: int
    summary: str
    steps: Table
    steps_note: str
    compare: Table
    compare_note: str
    auto_mac: Table


def _summary(p: Plan) -> str:
    q, sensors, m = p.quality, p.sensors, p.targets
    if not sensors:
        return "No sensors: click a mass's sensor spot to put one there."
    where = ", ".join(str(s + 1) for s in sensors)
    text = f"Sensors on mass{'es' if len(sensors) > 1 else ''} {where}. "
    if p.raised:
        text += f"(EfI needs a sensor per target: {len(sensors)}.) "
    if q.singular:
        return text + (
            f"<b>Too few, or in the wrong places, for {m} target{'s' if m > 1 else ''}</b>: Φ<sub>s</sub>ᵀΦ<sub>s</sub> "
            "is singular, and the modes can't be told apart."
        )
    return text + (
        f"Fisher information {_share(q.information)} of every mass's; the modes' noise "
        + ", ".join(_times(x) for x in q.noise)
        + f"; auto-MAC's largest off-diagonal {fixed(q.worst, 3)}."
    )


def placement_view(p: Plan) -> PlacementView:
    n, m = p.phi.shape[0], p.targets
    idx = np.arange(n + 1, dtype=float)
    on = np.array(p.sensors, dtype=int)
    modes = []
    for r in range(m):
        shape = p.phi[:, r] / np.max(np.abs(p.phi[:, r]))
        modes.append(
            ModeLine(
                f"mode {r + 1}, {sig(p.hz[r], 4)} Hz",
                Curve(idx, np.concatenate([[0.0], shape])),
                f"mode.{r % COLORS}",
                Curve(on + 1.0, shape[on]),
            )
        )
    # EfI's steps
    weighted = p.method is Method.EFI_DPR
    head = ("Step", *(f"m{i + 1}" for i in range(n)), "drops")
    if p.placement.steps:
        rows = []
        for k, step in enumerate(p.placement.steps):
            cells = [Cell("")] * n
            for c, v in zip(step.candidates, step.score, strict=True):
                cells[c] = Cell(sig(v), "force", True) if c == step.dropped else Cell(sig(v))
            rows.append((Cell(str(k + 1)), *cells, Cell(f"m{step.dropped + 1}")))
        kept = [Cell("")] * n
        for c, v in zip(p.placement.sensors, p.placement.final, strict=True):
            kept[c] = Cell(sig(v), None, True)
        rows.append((Cell("kept"), *kept, Cell("")))
        steps = Table(head, tuple(rows))
        steps_note = (
            f"Each row: every candidate's E<sub>j</sub>{' × DPR<sub>j</sub>' if weighted else ''} (its share of the "
            "Fisher information), and the one dropped, in red. The shares are worked out again after each drop: "
            "losing one candidate raises the others'."
            + (" (The DPR weights are in s/kg: compare along a row.)" if weighted else "")
        )
    else:
        steps = Table(head, ())
        why = {
            Method.EVEN: "Evenly spaced sensors have no steps.",
            Method.HAND: "Sensors placed by hand have no steps.",
        }.get(p.method, "Every mass has a sensor: nothing to drop.")
        steps_note = why + " Pick effective independence to see it drop candidates one by one."
    # this placement against the methods'
    T, hz = p.phi[:, :m], p.hz[:m]
    options: list[tuple[str, Placement]] = [("Here", p.placement)]
    for name, method in (("EfI", Method.EFI), ("EfI × DPR", Method.EFI_DPR), ("Evenly", Method.EVEN)):
        options.append((name, place(T, hz, method, p.keep)))
    scored = [(placed, quality(T, placed.sensors)) for _, placed in options]
    rows2: list[tuple[Cell, ...]] = [
        (Cell("Sensors"), *(Cell(", ".join(f"m{s + 1}" for s in placed.sensors) or "none") for placed, _ in scored)),
        (Cell("Fisher information"), *(Cell(_share(q.information)) for _, q in scored)),
    ]
    for r in range(m):
        rows2.append((Cell(f"Mode {r + 1}'s noise"), *(Cell(_times(q.noise[r])) for _, q in scored)))
    rows2.append((Cell("Worst auto-MAC"), *(Cell(fixed(q.worst, 3)) for _, q in scored)))
    compare = Table(("", *(name for name, _ in options)), tuple(rows2))
    compare_note = (
        f"This placement (Here) beside effective independence, EfI weighted by the driving-point residue, and "
        f"evenly spaced sensors, each with {p.keep} sensors for {m} target{'s' if m > 1 else ''}. Noise: each mode's "
        "against what a sensor on every mass would give (∞: the modes can't be told apart). Worst auto-MAC: the "
        "largest off-diagonal; near 1 is spatial aliasing."
    )
    am = p.quality.auto_mac
    auto = Table(
        ("", *(f"mode {s + 1}" for s in range(m))),
        tuple(
            (
                Cell(f"mode {r + 1}"),
                *(Cell(fixed(am[r, s], 3), "poor" if r != s and am[r, s] > 0.5 else None) for s in range(m)),
            )
            for r in range(m)
        )
        if m > 1
        else (),
    )
    return PlacementView(tuple(modes), p.sensors, n, _summary(p), steps, steps_note, compare, compare_note, auto)


@dataclass(frozen=True)
class PartsView:
    parts: Curve  # each mode's share of the ODS, against the ODS's largest (x: mode, from 1)
    note: str


def spectrum_curves(live: LivePlanning, p: Plan) -> tuple[tuple[Curve, str], ...]:
    """Every mass's steady response to a unit force on the driven mass, over the modes' band, its role (the heavy
    part: the page draws it again only when the chain or the driven mass changes)."""
    freqs = spectrum_grid(p.hz)
    X = np.abs(ods_spectrum(live.system, live.drive.mass, freqs))
    return tuple((Curve(freqs, np.maximum(X[:, i], 1e-300)), f"mass.{i % COLORS}") for i in range(live.n))


def spectrum_dots(live: LivePlanning) -> Curve:
    """The ODS built so far, per N, at the drive's frequency: a dot each mass, on its curve once it has settled."""
    X = live.ods()
    if X is None:
        return Curve.empty()
    return Curve(np.full(live.n, live.drive.freq), np.maximum(np.abs(X) / live.drive.force, 1e-300))


def parts_view(live: LivePlanning) -> PartsView:
    """Each mode's share of the steady ODS at the drive, and the tab's note."""
    n, f, force = live.n, live.drive.freq, live.drive.mass
    parts = ods_parts(live.system, force, f)
    top = float(np.max(np.abs(ods(live.system, force, f))))
    size = np.max(np.abs(parts), axis=0) / top if top > 0 else np.zeros(n)
    lead = int(np.argmax(size))
    note = (
        f"Above: every mass's steady response to a unit force on mass {force + 1} (a color per mass), the operating "
        f"frequency dashed, and the ODS built so far on it (the dots, which climb onto the curves as it settles). "
        f"Below: each mode's share of the ODS at {sig(f, 4)} Hz, φ<sub>r</sub>η<sub>r</sub>'s largest against the "
        f"ODS's: mode {lead + 1} leads with {sig(float(size[lead]))}. They add up (with their phases) to the ODS "
        "exactly."
    )
    return PartsView(Curve(np.arange(1, n + 1, dtype=float), size), note)
