"""The Substructuring page's state and panels (#478 items 7 and 9): the chain cut at interface masses into
substructures A, B, C, ..., each reduced to its boundary DOFs and a few of its own modes (Craig–Bampton, Rubin or
MacNeal), and the reduced model set beside the chain.

The page follows the Simulation page's chain. Its state, `CmsTrial`, is that chain (its masses, springs and dampers:
a trial sets them, through the Simulation page), where it's cut, the modes each substructure keeps, the method, the
tab showing, and what a trial does there (a force on the Time response or Back expansion tab, a row of the table).

- `reduce(state, full)` works out what every panel draws from (`Cms`): the cuts and modes kept fitted to the chain,
  the reduced model, its modes paired with the chain's and each substructure's own modes, or why there's none.
- `method_text`, `kept_rows`, `summary`, `comparison_rows`, `component_rows` and `component_note` are the left
  column's buttons, boxes, tables and texts (`COMPARISON_HEADERS`, `COMPONENT_HEADERS` their headers and tips);
  `schematic_view` its drawing of the substructures.
- `shape_view` and `frf_view` are the Modes & FRF tab (one mode, true and reduced, and a substructure's own mode
  over it; the tip and interface receptances), `basis_view` the Basis tab (every column of T), and `methods` with
  `methods_rows`, `methods_header` and `convergence_view` the Compare methods tab (the same cut reduced all three
  ways, and each mode's error as more modes are kept).

Colors are theme roles' names (`course/style.py`'s `role`); a text's colored words are `text.tint`ed, which the page
paints (`style.paint`). The step-by-step matrices are `course/cms_matrices.py`'s (theme-colored HTML); the Time
response and Back expansion tabs are live runs of their own (`gui/cms_time.py`, `gui/cms_recovery.py`).

Working on it: Qt-free (the package's docstring); `tests/test_cms_view.py` checks the panels against the core, and
`tests/test_readiness.py` that they're plain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core import (
    METHOD_NAMES,
    METHODS,
    ChainSystem,
    CMSModel,
    ComponentMode,
    ForceKind,
    ModalResult,
    ModeComparison,
    compare_modes,
    component_mode_synthesis,
    component_modes,
    frf,
    kept_ranges,
    reduced_frf,
)
from ..core.practice import Prediction
from ..core.substructure import METHOD_SHORT, SUBSTRUCTURE_NAMES, Substructure
from .simulation import mode_role
from .table import Cell, Row, error_role, zeta_text
from .text import number as sig
from .text import tint

__all__ = ["METHODS", "SUB_NAMES", "Cell", "CmsTrial", "Row", "chain", "error_role", "zeta_text"]

TAB_MODES, TAB_TIME, TAB_RECOVERY, TAB_COMPARE, TAB_BASIS, TAB_MATRICES = range(6)
CB = "craig-bampton"
SUB_NAMES = SUBSTRUCTURE_NAMES
SUB_COLORS = 4  # every theme's substructure colors
FRF_FREQS = 2000
ERROR_FLOOR = 1e-9  # relative; smaller errors (exact models) are drawn at this level on the log plot


def sub_role(s: int | str) -> str:
    """Substructure s's color (an index or its letter), a theme role's name; the colors repeat, never next door."""
    if isinstance(s, str):
        s = SUB_NAMES.index(s)
    return f"sub.{s % SUB_COLORS}"


def chain(n: int = 8, floating: bool = False) -> dict:
    """The course's uniform chain of `n` masses as a state's elements; `floating`: its first two springs gone, so
    B (cut at m3 or beyond) floats."""
    system = ChainSystem.uniform(n)
    if floating:
        system.stiffness[:2] = 0.0
    return elements(system)


def elements(system: ChainSystem) -> dict:
    """A chain as a state's masses, springs and dampers."""
    return dict(
        masses=tuple(float(v) for v in system.masses),
        springs=tuple(float(v) for v in system.stiffness),
        dampers=tuple(float(v) for v in system.damping),
    )


@dataclass(frozen=True)
class CmsTrial:
    """The page's state: a chain (for the Simulation page) and how this page cuts and reduces it. A trial is one;
    `practice_state` reads one back."""

    name: str
    note: str
    masses: tuple[float, ...] = (1.0,) * 8
    springs: tuple[float, ...] = (400.0,) * 8
    dampers: tuple[float, ...] = (2.0,) * 8
    interfaces: tuple[int, ...] = ()  # 0-based interface masses
    kept: tuple[int, ...] = (1,)  # modes kept per substructure, the last repeated
    method: str = CB  # one of METHODS
    tab: int = TAB_MODES  # Modes & FRF, Time response, Back expansion, Compare methods, Basis, Matrices, Theory
    force: ForceKind | None = None  # a trial's force on its tab's tip (Time response or Back expansion)
    tune: int = 0  # a trial's harmonic force at this mode (1-based) of the full chain
    mode: int = 0  # the comparison table's row a trial selects (1-based), 0 to leave it
    predict: Prediction | None = None  # asked before it runs (Things to try)

    def system(self) -> ChainSystem:
        return ChainSystem(np.array(self.masses), np.array(self.springs), np.array(self.dampers))

    def kept_in(self, count: int) -> list[int]:
        """The modes kept in each of `count` substructures (the last repeated)."""
        if not self.kept:
            return [0] * count
        return [self.kept[min(s, len(self.kept) - 1)] for s in range(count)]


# ------------------------------------------------------------------ the numbers


@dataclass(frozen=True)
class Cms:
    """What every panel draws from: the chain cut and reduced, or why there's no model."""

    system: ChainSystem
    full: ModalResult
    method: str
    interfaces: tuple[int, ...]  # those that fit the chain
    ranges: tuple[tuple[int, int], ...]  # the fewest and most modes each substructure can keep
    kept: tuple[int, ...]  # the state's, fitted to them
    model: CMSModel | None
    comparisons: tuple[ModeComparison, ...]
    components: tuple[ComponentMode, ...]
    reason: str  # why there's no model, or ""


def fit(state: CmsTrial, system: ChainSystem) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...], tuple[int, ...]]:
    """The state's cuts that fit the chain, the fewest and most modes each substructure can keep with its method,
    and its modes kept fitted to them."""
    n = system.n
    interfaces = tuple(sorted({int(i) for i in state.interfaces if 0 <= i < n - 1}))
    ranges = tuple(kept_ranges(system, list(interfaces), state.method))
    kept = tuple(int(np.clip(k, lo, hi)) for k, (lo, hi) in zip(state.kept_in(len(ranges)), ranges))
    return interfaces, ranges, kept


def reduce(state: CmsTrial, full: ModalResult, system: ChainSystem | None = None) -> Cms:
    """The state's chain (or `system`, the one the page follows) cut and reduced, its cuts and modes kept fitted to
    what the chain has."""
    system = state.system() if system is None else system
    interfaces, ranges, kept = fit(state, system)
    try:
        model = component_mode_synthesis(system, list(interfaces), list(kept), state.method)
    except ValueError as exc:
        return Cms(system, full, state.method, interfaces, ranges, kept, None, (), (), str(exc))
    comparisons = tuple(compare_modes(model, full))
    components = tuple(component_modes(model, full))
    return Cms(system, full, state.method, interfaces, ranges, kept, model, comparisons, components, "")


# ------------------------------------------------------------------ the left column


@dataclass(frozen=True)
class MethodText:
    """What changes with the method: the two preset buttons, and the components' table's title."""

    fewest: str
    fewest_tip: str
    most: str
    most_tip: str
    components_title: str


def method_text(method: str) -> MethodText:
    free = method != CB
    if free:
        fewest = (
            "Fewest modes",
            "Keep only the rigid-body modes (none in A): the residual flexibility stands in for every other mode.",
        )
    else:
        fewest = (
            "Guyan (0 modes)",
            "Keep no fixed-interface modes: only the boundary DOFs remain (static condensation).",
        )
    if method == "macneal":
        most = (
            "All modes",
            "Keep as many free-interface modes as there are interior DOFs. "
            "MacNeal is still not exact: the discarded modes' mass is dropped.",
        )
    else:
        most = ("All modes (exact)", "Keep every mode there is room for: no reduction, so the result must be exact.")
    title = (
        f"<b>Substructures on their own</b> (boundary masses {'free' if free else 'held fixed'}), "
        "and the coupled mode each one becomes"
    )
    return MethodText(*fewest, *most, title)


@dataclass(frozen=True)
class KeptRow:
    """One "Modes kept in X" box: its label, its range and value, its tooltip, and what it keeps."""

    label: str  # tinted
    lo: int
    hi: int
    value: int
    tip: str
    info: str  # the kept modes' frequencies, and the next


def kept_rows(c: Cms) -> tuple[KeptRow, ...]:
    free = c.method != CB
    subs = c.model.substructures if c.model is not None else [None] * len(c.ranges)
    rows = []
    for s, ((lo, hi), value, sub) in enumerate(zip(c.ranges, c.kept, subs)):
        name = SUB_NAMES[s]
        tip = (
            f"Number of free-interface modes of {name} kept in the reduced model (lowest first). "
            "Rigid-body modes are always kept, so a floating substructure keeps at least one."
            if free
            else f"Number of fixed-interface normal modes of {name} kept in the reduced model "
            "(lowest first). 0 = Guyan (static) condensation of that substructure."
        )
        info = kept_text(sub) if sub is not None else ""
        rows.append(KeptRow(tint(sub_role(s), f"Modes kept in {name}:", bold=True), lo, hi, value, tip, info))
    return tuple(rows)


def kept_text(sub: Substructure) -> str:
    """A substructure's kept modes' frequencies, its rigid ones, and the next it could keep."""
    if not sub.ni:
        return "no interior DOFs"
    freqs = [f"{sig(f)}" if f > 1e-9 else "0" for f in sub.omegas / (2 * math.pi)]
    kept = ", ".join(freqs[: sub.n_kept]) or "none"
    rigid = f", {sub.n_rigid} rigid" if sub.n_rigid else ""
    nxt = f"  (next: {freqs[sub.n_kept]} Hz)" if sub.n_kept < sub.omegas.size else ""
    return f"kept: {kept}{' Hz' if sub.n_kept else ''}{rigid}{nxt}"


def summary(c: Cms) -> str:
    """The reduced model's size and coordinates, what kind of reduction it is, and its largest errors."""
    model = c.model
    if model is None:
        return tint("poor", c.reason, bold=True)
    n = model.system.n
    coords = ", ".join(f"q<sub>{label[2:]}</sub>" if label.startswith("q_") else label for label in model.labels)
    fewest = model.n_modal == sum(s.n_rigid for s in model.substructures)
    if not model.free:
        kind = (
            "Guyan (static) condensation: no fixed-interface modes kept."
            if fewest
            else "All fixed-interface modes kept: no reduction, so the result is exact."
            if model.n_red == n
            else ""
        )
    elif model.method == "rubin":
        kind = (
            ("Fewest modes: only rigid-body modes kept" if model.n_modal else "No modes kept")
            + "; the residual flexibility stands in for the rest."
            if fewest
            else "All the modes there is room for: no reduction, so the result is exact."
            if model.n_red == n
            else ""
        )
    else:
        kind = (
            f"The boundary DOFs have no mass and are condensed out, so the model has <b>{model.omegas.size} modes</b>. "
        )
        if model.n_red == n:
            kind += "Not exact even now: the mass of the discarded modes is dropped."
    if len(model.substructures) == 1:
        kind = (
            "No cut: the whole chain is one substructure, and the tip is its only boundary DOF. "
            + (
                "Its modes with the tip held, plus the static shape of a tip displacement. "
                if not model.free
                else "Its free-interface modes are the chain's own modes, so the kept ones are exact, "
                "and the residual flexibility adds the static response of the rest. "
            )
            + kind
        )
    worst = max((k.error for k in c.comparisons if k.error is not None), key=abs, default=0.0)
    worst_zeta = max((k.zeta_error for k in c.comparisons if k.zeta_error is not None), key=abs, default=0.0)
    return (
        f"{model.name} reduced model: <b>{model.n_red} DOF{'s' if model.n_red != 1 else ''}</b> instead of {n} "
        f"({model.n_modal} modal + {model.boundary.size} boundary): [{coords}]. {kind} "
        f"Largest frequency error: {tint(error_role(worst), f'{sig(100 * worst, plus=True)}%', bold=True)}; "
        f"damping ratio: {tint(error_role(worst_zeta), f'{sig(100 * worst_zeta, plus=True)}%', bold=True)}."
    )


_COMPARISON_BOUNDS = {
    "craig-bampton": "Never negative: Craig–Bampton is a Rayleigh–Ritz method, so it can only over-estimate stiffness.",
    "rubin": "Never negative: Rubin's method is a Rayleigh–Ritz method, so it can only over-estimate stiffness.",
    "macneal": "Either sign in principle: MacNeal drops the residual mass, so it is not a "
    "Rayleigh–Ritz method and gives no bound.",
}


def comparison_headers(method: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The comparison table's headers and their tooltips, for the method."""
    m, name = METHOD_SHORT[method], METHOD_NAMES[method]
    headers = ("Mode", "fₙ true\n[Hz]", f"fₙ {m}\n[Hz]", "Error", "ζ true", f"ζ {m}", "MAC")
    tips = (
        "Mode number, ordered by frequency",
        "Natural frequency of the full N-DOF model (Kφ = ω²Mφ)",
        f"Natural frequency of the {name} reduced model (K̂η = ω²M̂η). "
        "Blank when the reduced model has fewer modes than this mode number.",
        f"<p>(f<sub>{m}</sub> − f<sub>true</sub>) / f<sub>true</sub>. {_COMPARISON_BOUNDS[method]}</p>",
        "Exact damping ratio of the full model (from its damped eigenvalue λ: −Re λ / |λ|)",
        "Exact damping ratio of the reduced model M̂η̈ + Ĉη̇ + K̂η = 0. "
        "Colored by its error relative to ζ true, which can have either sign. With stiffness-"
        "proportional damping it tracks the frequency error; with non-proportional damping it "
        "can be much worse.",
        f"Modal assurance criterion between the true shape φ and the recovered {m} shape Tη: "
        "(φᵀx)² / (φᵀφ · xᵀx). 1 = identical shape, 0 = unrelated.",
    )
    return headers, tips


def comparison_rows(c: Cms) -> tuple[Row, ...]:
    """The reduced model's modes against the chain's: frequency, damping ratio, their errors, and the MAC."""
    rows = []
    for r, k in enumerate(c.comparisons):
        missing = k.fn_red is None
        grey = "grey" if missing else None
        err = k.error
        if missing:
            error = Cell("not in model", grey)
        elif err is None:
            error = Cell("—")
        else:
            error = Cell(f"{sig(100 * err, plus=True)}%", error_role(err))
        if missing:
            zeta = Cell("—", grey)
        elif k.zeta_error is not None:
            zeta = Cell(
                zeta_text(k.zeta_red), error_role(k.zeta_error), tip=f"{sig(100 * k.zeta_error, plus=True)}% vs ζ true"
            )
        else:
            zeta = Cell(zeta_text(k.zeta_red))
        cells = (
            Cell(str(k.index), mode_role(r)),
            Cell(sig(k.fn_true, 4), grey),
            Cell("—" if missing else sig(k.fn_red, 4), grey),
            error,
            Cell(zeta_text(k.zeta_true), grey),
            zeta,
            Cell("—" if k.mac is None else f"{k.mac:.3f}", grey),
        )
        rows.append(Row(cells, mode=r))
    return tuple(rows)


COMPONENT_HEADERS = ("Mode", "fₙ alone [Hz]", "ζ alone", "Kept", "Becomes", "fₙ [Hz]", "Share")
_COMPONENT_TIPS = {
    False: (
        "Fixed-interface mode r of substructure A, B, ...",
        "<p>Natural frequency of the substructure on its own, with its boundary masses held fixed: "
        "K<sub>ii</sub> φ = ω² M<sub>ii</sub> φ</p>",
        "<p>Exact damping ratio of the substructure on its own (boundary held), from the damped "
        "eigenvalues of M<sub>ii</sub>, C<sub>ii</sub>, K<sub>ii</sub></p>",
        "Whether this mode is one of the fixed-interface modes kept in the reduced model",
        "The mode of the full, coupled chain that this component mode contributes most to",
        "Natural frequency of that coupled mode: compare with fₙ alone to see how coupling "
        "through the interface shifts it",
        "Fraction of the coupled mode's strain energy carried by this component mode. Each coupled "
        "mode is written in Craig–Bampton coordinates (fixed-interface amplitudes q plus boundary "
        "motion); component mode r holds ω_r² q_r² of its energy ω². Well below 100% means the "
        "coupled mode mixes several component modes and boundary motion.",
    ),
    True: (
        "Free-interface mode r of substructure A, B, ...",
        "Natural frequency of the substructure on its own, with its boundary masses free: "
        "Kφ = ω²Mφ over all its DOFs (the interface mass split half and half). 0 = rigid body.",
        "Exact damping ratio of the substructure on its own (boundary free), from the damped "
        "eigenvalues of its M, C, K",
        "Whether this mode is one of the free-interface modes kept in the reduced model. "
        "Rigid-body modes are always kept.",
        "The mode of the full, coupled chain that this component mode contributes most to",
        "Natural frequency of that coupled mode: compare with fₙ alone to see how coupling "
        "through the interface shifts it",
        "Fraction of the coupled mode's kinetic energy carried by this component mode. The free "
        "modes of a substructure describe any motion of it, so each coupled mode's motion there "
        "is a sum of free modes with amplitudes q; mode r holds q_r² of its kinetic energy "
        "(rigid-body modes included). Summed over all substructures the shares make 100%.",
    ),
}


def component_tips(method: str) -> tuple[str, ...]:
    """The components' table's header tooltips: its modes are free or held at the boundary."""
    return _COMPONENT_TIPS[method != CB]


def component_rows(c: Cms) -> tuple[Row, ...]:
    """Each substructure's own modes, whether kept, and the coupled mode each one becomes."""
    rows = []
    for k in c.components:
        rigid = k.fn_hz < 1e-9
        cells = (
            Cell(f"{k.substructure}{k.index}", sub_role(k.substructure)),
            Cell("0 (rigid)" if rigid else sig(k.fn_hz, 4)),
            Cell("—" if rigid else zeta_text(k.zeta)),
            Cell("yes", None) if k.kept else Cell("no", "grey"),
            Cell(f"mode {k.closest}", mode_role(k.closest - 1)),
            Cell(sig(k.closest_fn_hz, 4)),
            Cell(f"{100 * k.share:.0f}%"),
        )
        rows.append(Row(cells, k.substructure, k.index - 1))
    return tuple(rows)


def component_note(c: Cms) -> str:
    """What the components' table shows, for the method, and a substructure with no interior."""
    model = c.model
    if model is None:
        return ""
    empty = [s.name for s in model.substructures if not s.ni]
    note = ""
    if empty:
        note = (
            f"{' and '.join(empty)} has no interior masses, so it is kept as its physical "
            "boundary DOFs, with no modes of its own. "
        )
    if not c.components:
        return note
    if model.free:
        return note + (
            "Each substructure's free modes include its interface masses, so the interface moves "
            "in every one of them. A floating substructure (B) has a rigid-body mode at 0 Hz: it "
            "carries B's share of every low coupled mode, and is always kept. The "
            f"{model.name} model keeps the <i>kept</i> rows as its modal coordinates q, and the "
            "residual flexibility of the others ties them to the boundary DOFs."
        )
    return note + (
        "Coupling through the interface shifts each substructure's modes and mixes them: a "
        "share well below 100% means the coupled mode is built from several component modes "
        "plus boundary motion. The Craig–Bampton model keeps the <i>kept</i> rows as its "
        "modal coordinates q and lets the boundary DOFs do the coupling."
    )


@dataclass(frozen=True)
class Band:
    """A substructure's band on the schematic, around its elements, and its label."""

    x0: float
    x1: float
    y0: float
    y1: float
    role: str
    label: str
    above: bool  # the label above its left edge, else below its right


@dataclass(frozen=True)
class SchematicView:
    """The chain with its substructures banded and its boundary masses outlined."""

    n: int
    bands: tuple[Band, ...]
    springs: tuple[str, ...]  # each spring's color, its substructure's
    boundary: tuple[int, ...]  # 0-based boundary masses
    marks: tuple[str, ...]  # each mass's mark, boundary or interior, as HTML (none without a model)


WORDS_UP_TO = 5  # masses whose marks are spelled out


def schematic_view(c: Cms) -> SchematicView:
    n = c.system.n
    model = c.model
    if model is None:
        return SchematicView(n, (), ("structure",) * n, (), ())
    owner = np.zeros(n, dtype=int)
    bands = []
    many = len(model.substructures) > 2
    for s, sub in enumerate(model.substructures):
        owner[sub.elements] = s
        left = 0.0 if s == 0 else sub.boundary[0] + 1.0
        right = sub.boundary[-1] + 1.0
        y0, y1 = (-0.62, 0.45) if s % 2 == 0 else (-0.55, 0.52)  # overlap at the interface
        kind = "free" if sub.free else "clamped"
        if many:  # short, so neighbors on the same side don't collide
            text = f"{sub.name}: keep {sub.n_kept} of {sub.ni}"
        else:
            text = f"{sub.name}: {sub.ni} interior, keep {sub.n_kept} {kind} mode{'s' if sub.n_kept != 1 else ''}"
        # A's label above its left edge, B's below its right edge, so a narrow band's label runs across the other
        # band instead of off the view.
        bands.append(Band(left - 0.3, right + 0.3, y0, y1, sub_role(s), text, s % 2 == 0))
    springs = tuple(sub_role(int(s)) for s in owner)
    boundary = tuple(int(b) for b in model.boundary)
    words = n <= WORDS_UP_TO  # past it, the words run into each other at 1280 px: x_i and x_b, as the notes write
    marks = tuple(
        ("boundary" if words else "x<sub>b</sub>") if i in boundary else ("interior" if words else "x<sub>i</sub>")
        for i in range(n)
    )
    return SchematicView(n, tuple(bands), springs, boundary, marks)


# ------------------------------------------------------------------ the tabs


@dataclass(frozen=True)
class Curve:
    x: np.ndarray
    y: np.ndarray
    role: str
    width: float = 2.0
    style: str = "solid"  # "solid", "dash" or "dot"
    name: str = ""  # its legend entry, if any
    symbol: str = ""  # its markers' shape ("o", "s", "t"), if any
    filled: bool = True  # its markers filled in its color, else outlined


@dataclass(frozen=True)
class ShapeView:
    """One mode of the chain, true and reduced, and a substructure's own mode over it."""

    n: int
    interfaces: tuple[float, ...]  # where the interface lines go (mass numbers)
    curves: tuple[Curve, ...]  # true, then reduced and the component's where there are
    title: str


def shape_view(c: Cms, r: int, component: int | None = None) -> ShapeView | None:
    """Mode r (0-based) of the chain beside the reduced model's, and component mode `component` (an index into
    `c.components`) over it if it becomes this mode; None with no such mode."""
    if not 0 <= r < len(c.comparisons):
        return None
    k = c.comparisons[r]
    model = c.model
    n = k.shape_true.size
    xs = np.arange(n + 1.0)
    interfaces = tuple(float(b + 1) for b in model.boundary[:-1]) if model is not None else ()
    curves = [
        Curve(
            xs,
            np.concatenate([[0.0], k.shape_true]),
            mode_role(r),
            3.0,
            name=f"Mode {k.index} true: {sig(k.fn_true, 4)} Hz",
            symbol="s",
        )
    ]
    if k.shape_red is None:
        title = f"Mode {k.index} is not in the reduced model"
    else:
        short = model.short_name if model is not None else "reduced"
        curves.append(
            Curve(
                xs,
                np.concatenate([[0.0], k.shape_red]),
                "strong",
                2.0,
                "dash",
                f"Mode {k.index} {short}: {sig(k.fn_red, 4)} Hz",
                "o",
                False,
            )
        )
        err = "—" if k.error is None else f"{sig(100 * k.error, plus=True)}%"  # none for a rigid-body mode
        title = f"Mode {k.index}: error {err}, MAC {k.mac:.3f}"
    comp = c.components[component] if component is not None and 0 <= component < len(c.components) else None
    if comp is not None and comp.closest == k.index:
        x, y = comp.dofs + 1.0, comp.shape
        if comp.substructure == SUB_NAMES[0]:  # A starts at the ground
            x, y = np.concatenate([[0.0], x]), np.concatenate([[0.0], y])
        free = model is not None and model.free
        curves.append(
            Curve(
                x,
                y,
                sub_role(comp.substructure),
                3.0,
                "dot",
                f"{comp.substructure}{comp.index} alone, boundary {'free' if free else 'held'}: "
                f"{sig(comp.fn_hz, 4)} Hz ({100 * comp.share:.0f}% of mode {comp.closest})",
                "t",
            )
        )
    return ShapeView(n, interfaces, tuple(curves), title)


@dataclass(frozen=True)
class FrfView:
    """The receptances at the tip and each interface for a force at the tip: the chain's and the reduced model's."""

    freqs: np.ndarray  # Hz
    curves: tuple[Curve, ...]  # |X/F|, m/N
    lines: tuple[float, ...]  # the reduced model's frequencies, Hz
    span: tuple[float, float]  # Hz
    title: str


def frf_view(c: Cms) -> FrfView:
    system, full, model = c.system, c.full, c.model
    tip = system.n - 1
    fn = np.array([m.fn_hz for m in full.modes if m.fn_hz > 0])
    lo = 0.2 * fn.min() if fn.size else 0.1
    hi = 1.5 * fn.max() if fn.size else 10.0
    peaks = [m.damped.fd_hz for m in full.modes if m.damped is not None]
    if model is not None:
        peaks += list(model.fn_hz[model.fn_hz > 0])
    f = np.unique(np.concatenate([np.geomspace(lo, hi, FRF_FREQS), fn, [p for p in peaks if lo < p < hi]]))
    H = frf(system, f, tip)
    Hr = reduced_frf(model, f, tip) if model is not None else None
    dofs = [tip] if model is None else [tip] + [int(b) for b in model.boundary[:-1]]
    curves = []
    for d in dofs:
        where = "tip" if d == tip else "interface"
        curves.append(Curve(f, np.abs(H[:, d]), f"mass.{d}", name=f"x{d + 1} ({where}) true"))
        if model is not None and Hr is not None:
            role = "strong" if d == tip else f"mass.{d}"
            curves.append(Curve(f, np.abs(Hr[:, d]), role, style="dash", name=f"x{d + 1} {model.short_name}"))
    lines = tuple(float(fr) for fr in model.fn_hz if lo < fr < hi) if model is not None else ()
    short = "reduced" if model is None else model.short_name
    title = f"Force at m{tip + 1} (tip) · solid: full model · dashed: {short} · dotted: {short} fₙ"
    return FrfView(f, tuple(curves), lines, (float(lo), float(hi)), title)


@dataclass(frozen=True)
class BasisColumn:
    """One column of T drawn along the chain."""

    title: str
    role: str
    y: np.ndarray  # from the ground (0) to the tip
    y_range: tuple[float, float]


@dataclass(frozen=True)
class BasisView:
    header: str  # tinted
    n: int
    boundary: tuple[float, ...]  # where the boundary lines go (mass numbers)
    columns: tuple[BasisColumn, ...]


def basis_view(c: Cms) -> BasisView | None:
    """Every column of the reduced model's T as a shape along the chain; None with no model."""
    model = c.model
    if model is None:
        return None
    n = model.system.n
    if model.free:
        detail = (
            "Modal columns q start from the substructures' own <i>free</i> modes, with the part "
            "that the boundary columns already describe taken out, so they are zero at every "
            "boundary mass (and outside their substructure). Boundary columns x<sub>b</sub> are "
            "residual attachment modes: the static deflection under a force at that boundary "
            "mass, using only the flexibility of the discarded modes, scaled to 1 there and 0 at "
            "the other boundary masses. That is why x<sub>b</sub> stays a physical displacement. "
            "Compare them with Craig–Bampton's straight-line constraint modes."
        )
    else:
        detail = (
            "Modal columns q are the substructures' own clamped modes (zero outside their "
            "substructure and at every boundary mass). Boundary columns x<sub>b</sub> are "
            "constraint modes: 1 at that boundary mass, 0 at the others, and the static shape "
            "in between. That is why x<sub>b</sub> stays a physical displacement."
        )
    header = (
        f"<b>The reduced model's basis ({model.name}):</b> x = T [q; x<sub>b</sub>]. Each of the "
        f"{model.n_red} columns of T is one shape over the whole chain, and every motion the reduced "
        f"model can make is a combination of these {model.n_red} shapes (the full model has {n}). "
        + tint("muted", detail)
    )
    freqs = {
        f"q_{sub.name}{k + 1}": sub.omegas[k] / (2 * math.pi) for sub in model.substructures for k in range(sub.n_kept)
    }
    columns = []
    for col, label in enumerate(model.labels):
        t = model.T[:, col]
        if label.startswith("q_"):
            name = label[2]
            f = freqs[label]
            if not model.free:
                what = f"clamped mode {label[3:]} ({sig(f)} Hz)"
            elif f < 1e-9:
                what = f"free mode {label[3:]}, rigid body, minus its boundary part"
            else:
                what = f"free mode {label[3:]} ({sig(f)} Hz) minus its boundary part"
            ys = t / np.abs(t).max()
            columns.append(BasisColumn(f"q<sub>{label[2:]}</sub>: {name}'s {what}", sub_role(name), ys, (-1.15, 1.15)))
        else:
            kind = "residual attachment" if model.free else "constraint"
            span = (float(min(-0.1, 1.1 * t.min())), float(max(1.15, 1.1 * t.max())))
            columns.append(BasisColumn(f"{label}: {kind} mode ({label} = 1, others held)", "strong", t, span))
    ys = tuple(BasisColumn(k.title, k.role, np.concatenate([[0.0], k.y]), k.y_range) for k in columns)
    return BasisView(header, n, tuple(float(b + 1) for b in model.boundary), ys)


@dataclass(frozen=True)
class Methods:
    """The same cut reduced by all three methods: each model now (or why there's none) and each mode's error as
    more modes are kept."""

    full: ModalResult
    current: tuple[CMSModel | None, ...]  # one a method, in METHODS' order
    errors: tuple[np.ndarray, ...]  # each one's relative frequency error of each true mode (NaN: not in it)
    reasons: tuple[str, ...]  # why a method has no model, or ""
    sweeps: tuple[tuple[tuple[int, np.ndarray], ...], ...]  # each method's (coordinates, errors) as it keeps more


def _errors(model: CMSModel, full: ModalResult) -> np.ndarray:
    """Relative frequency error of each true mode; NaN where the model has no such mode."""
    return np.array([np.nan if k.error is None else k.error for k in compare_modes(model, full)])


def _sweep(ranges: list[tuple[int, int]]) -> list[list[int]]:
    """From the fewest modes to all of them, one more at a time, taking turns between substructures."""
    kept = [lo for lo, _ in ranges]
    configs = [list(kept)]
    while any(k < hi for k, (_, hi) in zip(kept, ranges)):
        for s, (_, hi) in enumerate(ranges):
            if kept[s] < hi:
                kept[s] += 1
                configs.append(list(kept))
    return configs


def methods(c: Cms) -> Methods:
    """Each method with this cut and as many modes kept in each substructure as the page keeps (a method that can't
    keep so few says why), and its sweep."""
    system, full, interfaces = c.system, c.full, list(c.interfaces)
    current, errors, reasons, sweeps = [], [], [], []
    for method in METHODS:
        ranges = kept_ranges(system, interfaces, method)
        try:
            model: CMSModel | None = component_mode_synthesis(system, interfaces, list(c.kept), method)
            reason = ""
        except ValueError as exc:
            model, reason = None, str(exc)
        current.append(model)
        errors.append(_errors(model, full) if model is not None else np.full(len(full.modes), np.nan))
        reasons.append(reason)
        points = []
        for config in _sweep(ranges):
            try:
                swept = component_mode_synthesis(system, interfaces, config, method)
            except ValueError:
                continue
            points.append((swept.n_red, _errors(swept, full)))
        sweeps.append(tuple(points))
    return Methods(full, tuple(current), tuple(errors), tuple(reasons), tuple(sweeps))


METHODS_HEADERS = ("Mode", "fₙ true [Hz]", *(f"{METHOD_SHORT[m]} error" for m in METHODS))
METHODS_TIPS = tuple(
    f"<p>(f − f<sub>true</sub>) / f<sub>true</sub> for the {METHOD_NAMES[m]} model with the same interfaces and the "
    "same number of modes kept in each substructure as on the left</p>"
    for m in METHODS
)


def methods_rows(m: Methods) -> tuple[Row, ...]:
    rows = []
    for r, mode in enumerate(m.full.modes):
        cells = [Cell(str(r + 1), mode_role(r)), Cell(sig(mode.fn_hz, 4))]
        for model, err in zip(m.current, m.errors):
            if model is None:
                cells.append(Cell("—", "grey"))
            elif r >= model.omegas.size:
                cells.append(Cell("not in model", "grey"))
            elif np.isnan(err[r]):
                cells.append(Cell("—"))
            else:
                cells.append(Cell(f"{sig(100 * err[r], plus=True)}%", error_role(err[r])))
        rows.append(Row(tuple(cells), mode=r))
    return tuple(rows)


def methods_header(m: Methods) -> str:
    sizes = [model.n_red for model in m.current if model is not None]
    macneal = m.current[METHODS.index("macneal")]
    return (
        "<b>Three methods, same cut, same modes kept</b> (as set on the left). "
        + (f"Each reduced model has {sizes[0]} coordinates. " if sizes else "")
        + (
            f"MacNeal's boundary coordinates have no mass, so it has only {macneal.omegas.size} modes. "
            if macneal is not None
            else ""
        )
        + "".join(
            "<br>" + tint("poor", f"{METHOD_NAMES[method]}: {reason}")
            for method, reason in zip(METHODS, m.reasons)
            if reason
        )
    )


@dataclass(frozen=True)
class ConvergenceView:
    curves: tuple[Curve, ...]  # each method's |error| in %, by the reduced model's size
    now: tuple[Curve, ...]  # each method's settings now: one point, a large open circle
    ticks: tuple[int, ...]  # the sizes swept
    title: str


CONVERGENCE_NOTE = (
    "Each curve starts from the fewest modes (none for Craig–Bampton; B's rigid-body mode for "
    "the free-interface methods) and adds one mode at a time, taking turns between the substructures. "
    "Large open circles: the settings on the left. Errors below 10⁻⁷% (exact models) are "
    "drawn at 10⁻⁷%. Select a mode in the table on the left to plot it."
)


def convergence_view(m: Methods, r: int) -> ConvergenceView | None:
    """How true mode r's (0-based) error converges as each method keeps more modes; None with no such mode."""
    if not 0 <= r < len(m.full.modes):
        return None
    curves, now = [], []
    for method, points, model, err in zip(METHODS, m.sweeps, m.current, m.errors):
        role = f"method.{method}"
        pts = [(n, e[r]) for n, e in points if not np.isnan(e[r])]
        if pts:
            xs, ys = np.array(pts).T
            ys = 100 * np.maximum(np.abs(ys), ERROR_FLOOR)
            curves.append(Curve(xs, ys, role, name=METHOD_NAMES[method], symbol="o"))
        if model is not None and r < model.omegas.size and not np.isnan(err[r]):
            y = 100 * max(abs(float(err[r])), ERROR_FLOOR)
            now.append(Curve(np.array([float(model.n_red)]), np.array([y]), role, symbol="o", filled=False))
    sizes = [n for points in m.sweeps for n, _ in points]
    ticks = tuple(range(min(sizes), max(sizes) + 1)) if sizes else ()
    title = f"Mode {r + 1} ({sig(m.full.modes[r].fn_hz, 4)} Hz): error as more modes are kept"
    return ConvergenceView(tuple(curves), tuple(now), ticks, title)
