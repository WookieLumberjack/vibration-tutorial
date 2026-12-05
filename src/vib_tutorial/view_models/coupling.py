"""The Modal coupling page's state and panels (#478 items 7 and 9): a chain split into two subsystems, one mode of
each made an oscillator, and the two oscillators joined, B's on A's, as a 2-DOF model of the chain.

The page follows the Simulation page's chain. Its state, `CouplingTrial`, is that chain (its masses, springs and
dampers: a trial sets them, through the Simulation page), where it's split, the mode of each side coupled, the mass
A's oscillator takes and whether B's residual mass rides on it, what the Veering tab sweeps, where the drive-point
FRF is taken, and the tab showing.

- `couple(state, full)` works out what every panel draws from (`Coupling`): the two subsystems, the split and modes
  clipped to the chain, the 2-DOF model and its modes paired with the chain's, or why there's none.
- `mode_choices`, `subsystem_rows`, `oscillator_rows`, `result_rows`, `summary` and `result_note` are the left
  column's combo boxes, tables and texts; `schematic_view` its drawing of A, B and the 2-DOF model.
- `veering_view` is the Veering tab (the chain's and the model's frequencies as B's frequency or mass is swept),
  `shapes_view` the Mode shapes tab (each 2-DOF mode on the chain over the chain's own), `frf_view` the drive-point
  FRF (the chain, the model, and A and B alone).

Colors are theme roles' names (`gui/style.py`'s `role`); a text's colored words are `text.tint`ed, which the page
paints (`style.paint`). The step-by-step matrices are `gui/coupling_matrices.py`'s (theme-colored HTML).

Working on it: Qt-free (the package's docstring); `tests/test_coupling_view.py` checks the panels against the core,
and `tests/test_readiness.py` that they're plain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core import ChainSystem, ModalResult, frf
from ..core.modal_coupling import (
    A_MASSES,
    FRF_POINTS,
    SWEEPS,
    CoupledComparison,
    CoupledModel,
    Subsystem,
    alone_frf,
    chain_dof,
    compare_coupled,
    coupled_frf,
    coupled_model,
    subsystems,
    sweep,
)
from ..core.practice import Prediction
from ..core.presets import presets
from .simulation import mode_role
from .text import number as sig
from .text import tint

__all__ = ["A_MASSES", "FRF_POINTS", "SWEEPS", "CouplingTrial", "chain"]

TAB_VEERING, TAB_SHAPES, TAB_FRF, TAB_MATRICES = range(4)
SUB_ROLES = {"A": "sub.0", "B": "sub.1"}
FRF_FREQS = 2000


def chain(kind: str) -> dict:
    """A named chain as a state's elements: "uniform" (the Simulation page's 4 masses), "light" (its m3 and m4 a
    tenth, tuned to the rest), "eight" (8 uniform masses) or "absorber" (the Vibration absorber preset)."""
    if kind == "absorber":
        system = next(p.system for p in presets() if p.name.startswith("Vibration absorber")).copy()
    elif kind == "eight":
        system = ChainSystem.uniform(8)
    else:
        system = ChainSystem.uniform(4)
        if kind == "light":  # B a tenth of A, tuned to it, still C = K/200
            system.masses[2:] = 0.1
            system.stiffness[2:] = 40.0
            system.damping[2:] = 0.2
    return elements(system)


def elements(system: ChainSystem) -> dict:
    """A chain as a state's masses, springs and dampers."""
    return dict(
        masses=tuple(float(v) for v in system.masses),
        springs=tuple(float(v) for v in system.stiffness),
        dampers=tuple(float(v) for v in system.damping),
    )


@dataclass(frozen=True)
class CouplingTrial:
    """The page's state: a chain (for the Simulation page) and how this page splits and couples it. A trial is one;
    `practice_state` reads one back."""

    name: str
    note: str
    masses: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0)
    springs: tuple[float, ...] = (400.0, 400.0, 400.0, 400.0)
    dampers: tuple[float, ...] = (2.0, 2.0, 2.0, 2.0)
    split: int = 2  # A is masses 1..split
    mode_a: int = 0  # 0-based
    mode_b: int = 0
    a_mass: str = "tip"  # one of A_MASSES
    residual: bool = True  # B's residual mass added to A's oscillator
    sweep: str = "frequency"  # what the Veering tab sweeps, one of SWEEPS
    frf_point: str = "interface"  # where the drive-point FRF is taken, one of FRF_POINTS
    tab: int = TAB_VEERING  # the right-hand tab: Veering, Mode shapes, Drive-point FRF, Matrices, Theory
    predict: Prediction | None = None  # asked before it runs (Things to try)

    def system(self) -> ChainSystem:
        return ChainSystem(np.array(self.masses), np.array(self.springs), np.array(self.dampers))


# ------------------------------------------------------------------ the numbers


@dataclass(frozen=True)
class Coupling:
    """What every panel draws from: the chain's two sides and the 2-DOF model of them, or why there's none."""

    system: ChainSystem
    full: ModalResult
    split: int  # A is masses 1..split; 0 if the chain can't be split
    A: Subsystem | None
    B: Subsystem | None
    mode_a: int
    mode_b: int
    a_mass: str
    model: CoupledModel | None
    comparisons: tuple[CoupledComparison, ...]
    reason: str  # why there's no model, or ""


def couple(state: CouplingTrial, full: ModalResult, system: ChainSystem | None = None) -> Coupling:
    """The state's chain (or `system`, the one the page follows) split and coupled, its split and modes clipped to
    what the chain has."""
    system = state.system() if system is None else system
    n = system.n
    if n < 2:
        reason = "Modal coupling needs two subsystems: use at least 2 masses."
        return Coupling(system, full, 0, None, None, 0, 0, state.a_mass, None, (), reason)
    split = int(np.clip(state.split, 1, n - 1))
    A, B = subsystems(system, split)
    mode_a = int(np.clip(state.mode_a, 0, A.omegas.size - 1))
    mode_b = int(np.clip(state.mode_b, 0, B.omegas.size - 1))
    try:
        model = coupled_model(system, split, mode_a, mode_b, state.a_mass, state.residual)
    except ValueError as exc:
        return Coupling(system, full, split, A, B, mode_a, mode_b, state.a_mass, None, (), str(exc))
    comparisons = tuple(compare_coupled(model, full))
    return Coupling(system, full, split, A, B, mode_a, mode_b, state.a_mass, model, comparisons, "")


# ------------------------------------------------------------------ the left column


def zeta_text(zeta: float | None) -> str:
    return "overdamped" if zeta is None else f"{zeta:.4f}"


def error_role(err: float) -> str:
    """A frequency error's color: good under 0.1 %, fair under 5 %, poor beyond."""
    if abs(err) < 1e-3:
        return "good"
    return "fair" if abs(err) < 0.05 else "poor"


@dataclass(frozen=True)
class Cell:
    text: str
    role: str | None = None  # its color, else the table's
    bold: bool = False


@dataclass(frozen=True)
class Row:
    cells: tuple[Cell, ...]
    sub: str = ""  # a subsystem's row: "A" or "B"
    mode: int = 0  # its mode, 0-based


def mode_choices(c: Coupling) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The two mode combo boxes' items: each side's modes and their frequencies."""
    if c.A is None or c.B is None:
        return (), ()

    def items(sub: Subsystem) -> tuple[str, ...]:
        return tuple(f"{sub.name}{k + 1}: {sig(f, 4)} Hz" for k, f in enumerate(sub.fn_hz))

    return items(c.A), items(c.B)


def subsystem_rows(c: Coupling) -> tuple[Row, ...]:
    """A's and B's modes on their own, with the masses a joint would feel; the mass each oscillator takes in bold."""
    if c.A is None or c.B is None:
        return ()
    rows = []
    for sub, used_mode in ((c.A, c.mode_a), (c.B, c.mode_b)):
        a = sub.name == "A"
        used_col = (5 if c.a_mass == "tip" else 3) if a else 3
        tips = sub.tip_masses()
        for r in range(sub.omegas.size):
            used = r == used_mode
            meff = sub.effective_masses[r]
            rigid = sub.omegas[r] < 1e-9
            tip = "—" if not a else ("∞" if not np.isfinite(tips[r]) else sig(tips[r], 3))
            texts = (
                f"{sub.name}{r + 1}" + ("  ◀" if used else ""),
                "0 (rigid)" if rigid else sig(sub.fn_hz[r], 4),
                "—" if rigid else f"{sub.zetas[r]:.4f}",
                sig(meff, 3),
                f"{100 * meff / sub.total_mass:.1f}%",
                tip,
            )
            cells = tuple(
                Cell(text, SUB_ROLES[sub.name] if col == 0 else None, used and col in (0, used_col))
                for col, text in enumerate(texts)
            )
            rows.append(Row(cells, sub.name, r))
    return tuple(rows)


def oscillator_rows(model: CoupledModel) -> tuple[Row, ...]:
    """The two equivalent oscillators: the mode each stands for, its m, k, c, frequency and damping ratio."""
    res = f" + {sig(model.m_residual)}" if model.residual and model.m_residual > 1e-9 else ""
    rows = []
    for name, mode, osc, m_text in (
        ("A", model.mode_a, model.osc_a, sig(model.osc_a.m, 3) + res),
        ("B", model.mode_b, model.osc_b, sig(model.osc_b.m, 3)),
    ):
        texts = (
            m_text,
            sig(osc.k, 4),
            sig(osc.c, 3),
            sig(osc.fn_hz, 4),
            zeta_text(osc.zeta) if osc.k > 0 else "—",
        )
        rows.append(Row((Cell(f"{name}{mode + 1}", SUB_ROLES[name]), *(Cell(t) for t in texts)), name, mode))
    return tuple(rows)


def result_rows(comparisons: tuple[CoupledComparison, ...]) -> tuple[Row, ...]:
    """The 2-DOF model's modes against the chain's they stand for."""
    rows = []
    for c in comparisons:
        rows.append(
            Row(
                (
                    Cell(str(c.index)),
                    Cell(sig(c.fn, 4)),
                    Cell(zeta_text(c.zeta)),
                    Cell(f"mode {c.full_index}", mode_role(c.full_index - 1)),
                    Cell(sig(c.fn_full, 4)),
                    Cell(zeta_text(c.zeta_full)),
                    Cell("—", None)
                    if c.error is None
                    else Cell(f"{sig(100 * c.error, plus=True)}%", error_role(c.error)),
                    Cell(f"{c.mac:.3f}", "poor" if c.mac < 0.8 else None),
                )
            )
        )
    return tuple(rows)


def summary(c: Coupling) -> str:
    """The two modes coupled, their frequency and mass ratios, what they become, and how strongly they couple."""
    model = c.model
    if model is None:
        return tint("poor", c.reason, bold=True)
    mu, ratio = model.mass_ratio, model.freq_ratio
    f1, f2 = model.fn_hz
    fa, fb = model.osc_a.fn_hz, model.osc_b.fn_hz
    tuned = ""
    if np.isfinite(ratio) and ratio > 0:
        if abs(math.log(ratio)) < math.sqrt(mu):
            tuned = (
                "f<sub>B</sub>/f<sub>A</sub> is within about √μ of 1, so the modes are "
                "<b>strongly coupled</b>: each coupled mode is a mix of A's and B's, and they split "
                "apart either side."
            )
        else:
            tuned = (
                "The two modes are far apart compared with √μ, so they are <b>weakly coupled</b>: "
                "each coupled mode is mostly A's or B's, shifted a little."
            )
    return (
        f"A (m1–m{model.split}) mode {model.mode_a + 1} at {sig(fa, 4)} Hz and B "
        f"(m{model.split + 1}–m{model.system.n}) mode {model.mode_b + 1} at {sig(fb, 4)} Hz, "
        f"f<sub>B</sub>/f<sub>A</sub> = <b>{sig(ratio)}</b>, mass ratio "
        f"μ = m<sub>b</sub>/m<sub>a</sub> = <b>{sig(mu)}</b>. Joined, they become <b>{sig(f1, 4)}</b> and "
        f"<b>{sig(f2, 4)} Hz</b>. {tuned}"
    )


def result_note(c: Coupling) -> str:
    """Whether the model bounds the chain's frequencies (Rayleigh–Ritz), and what a low MAC means."""
    model, full, comparisons = c.model, c.full, c.comparisons
    if model is None:
        return ""
    if model.rayleigh_ritz:
        note = (
            "With the modal mass at the interface and B's residual mass, the 2-DOF model is a "
            "Rayleigh–Ritz model of the chain (A's mode shape, and B's on a fixed base), so its "
            "frequencies are upper bounds of the chain's lowest two"
        )
        if model.a_mass == "effective":
            note += " (A is one mass, so its effective mass and its modal mass at the interface are the same)"
        if [k.full_index for k in comparisons] == [1, 2]:
            note += ". "
        else:
            note += (
                f" ({sig(model.fn_hz[0], 4)} ≥ {sig(full.modes[0].fn_hz, 4)} Hz and {sig(model.fn_hz[1], 4)} ≥ "
                f"{sig(full.modes[1].fn_hz, 4)} Hz), not of the modes they are paired with here. "
            )
    else:
        note = (
            "Without "
            + ("B's residual mass" if not model.residual else "A's modal mass at the interface")
            + " the 2-DOF model is no longer a Rayleigh–Ritz model, so its errors can have either sign. "
        )
    if min(k.mac for k in comparisons) < 0.8:
        note += (
            "A MAC well below 1: the other modes of A or B, which the 2-DOF model leaves out, "
            "take part in that chain mode. "
        )
    return note + "The chain's other modes come from the modes of A and B that are not coupled here."


@dataclass(frozen=True)
class SchematicView:
    """A and B on their own (top) and the 2-DOF model they become (bottom)."""

    n: int
    split: int  # where the top row is cut (n: not cut)
    model: bool  # the bottom row drawn
    label_a: str = ""  # the mode each oscillator stands for, "A1"
    label_b: str = ""
    mass_a: str = ""  # "m<sub>a</sub> = … kg"
    mass_b: str = ""


def schematic_view(c: Coupling) -> SchematicView:
    n = c.system.n
    model = c.model
    if model is None:
        return SchematicView(n, c.split or n, False)
    res = f" + {sig(model.m_residual)}" if model.residual and model.m_residual > 1e-9 else ""
    return SchematicView(
        n,
        c.split,
        True,
        f"A{model.mode_a + 1}",
        f"B{model.mode_b + 1}",
        f"m<sub>a</sub> = {sig(model.osc_a.m)}{res} kg",
        f"m<sub>b</sub> = {sig(model.osc_b.m)} kg",
    )


# ------------------------------------------------------------------ the tabs


@dataclass(frozen=True)
class Curve:
    x: np.ndarray
    y: np.ndarray
    role: str
    width: float = 2.0
    style: str = "solid"  # "solid", "dash" or "dot"
    name: str = ""  # its legend entry, if any


@dataclass(frozen=True)
class VeeringView:
    """The chain's frequencies and the 2-DOF model's as B's frequency or its mass is swept."""

    kind: str  # one of SWEEPS
    curves: tuple[Curve, ...]
    x_now: float
    now: tuple[float, ...]  # the model's two frequencies at x_now, circled
    x_range: tuple[float, float]
    y_range: tuple[float, float]  # Hz, positive
    bottom: str  # the x axis's label
    title: str
    note: str


SWEEP_NOTES = {
    "frequency": (
        "Solid: the chain's natural frequencies (thick: the two the 2-DOF modes stand for). "
        "Dashed: the 2-DOF model. Dotted: A's and B's modes on their own. Far from f<sub>B</sub> = "
        "f<sub>A</sub> each coupled mode follows one of them. Near it the two modes <i>veer</i> "
        "apart instead of crossing, and trade shapes: the mode splitting of a vibration absorber. "
    ),
    "mass": (
        "Solid: the chain's natural frequencies (thick: the two the 2-DOF modes stand for). "
        "Dashed: the 2-DOF model. Dotted: A's and B's modes on their own, which do not change. "
        "A light B barely moves A's mode; the heavier B, the more the two modes are pushed apart. "
        "The closer f<sub>B</sub>/f<sub>A</sub> is to 1, the smaller the mass ratio it takes. "
    ),
}


def veering_view(c: Coupling, kind: str) -> VeeringView | str:
    """The Veering tab's curves, or why there are none (the text to show)."""
    model = c.model
    if model is None:
        return c.reason
    try:
        s = sweep(model, kind)
    except ValueError as exc:
        return str(exc)
    paired = {k.full_index - 1 for k in c.comparisons}
    curves = [
        Curve(s.x, s.full[:, r], mode_role(r), 3.0 if r in paired else 1.5, name="chain (every mode)" if r == 0 else "")
        for r in range(s.full.shape[1])
    ]
    curves += [Curve(s.x, s.two_dof[:, r], "strong", 2.0, "dash", "2-DOF model" if r == 0 else "") for r in range(2)]
    curves += [
        Curve(s.x, s.f_a, SUB_ROLES["A"], 2.0, "dot", f"A{model.mode_a + 1} alone"),
        Curve(s.x, s.f_b, SUB_ROLES["B"], 2.0, "dot", f"B{model.mode_b + 1} alone"),
    ]
    top = 1.4 * max(float(s.two_dof.max()), 1e-9)
    bottom = max(min(float(s.two_dof.min()), float(s.f_a.min())), 1e-9) / 1.4
    if kind == "frequency":
        gap = gap_at_tuning(s.x, s.two_dof, float(s.f_a[0]))
        note = SWEEP_NOTES[kind] + (
            f"At f<sub>B</sub> = f<sub>A</sub> the 2-DOF modes are {sig(100 * gap)}% of f<sub>A</sub> "
            f"apart; two oscillators tuned exactly are √μ = {sig(100 * math.sqrt(model.mass_ratio))}% "
            "apart, whatever μ. "
            if gap is not None
            else ""
        )
        bottom_label = "f<sub>B</sub> / f<sub>A</sub> (B's springs scaled)"
        title = f"μ = {sig(model.mass_ratio)} fixed"
    else:
        note = SWEEP_NOTES[kind]
        bottom_label = "μ = m<sub>b</sub> / m<sub>a</sub> (all of B scaled)"
        title = f"f<sub>B</sub> / f<sub>A</sub> = {sig(model.freq_ratio)} fixed"
    return VeeringView(
        kind,
        tuple(curves),
        float(s.x_now),
        tuple(float(f) for f in model.fn_hz),
        (float(s.x[0]), float(s.x[-1])),
        (bottom, top),
        bottom_label,
        title,
        note + "Circles: the current parameters.",
    )


def gap_at_tuning(x: np.ndarray, two_dof: np.ndarray, f_a: float) -> float | None:
    """(f₂ − f₁)/f_A where f_B = f_A, if the sweep reaches it."""
    if not (x[0] <= 1.0 <= x[-1]):
        return None
    f1 = np.interp(0.0, np.log(x), two_dof[:, 0])
    f2 = np.interp(0.0, np.log(x), two_dof[:, 1])
    return float((f2 - f1) / f_a)


@dataclass(frozen=True)
class ShapePanel:
    """One 2-DOF mode drawn on the chain, over the chain's mode it stands for."""

    x: np.ndarray  # 0 (the ground), 1 … n
    chain: np.ndarray  # the chain's mode, its largest entry ±1
    model: np.ndarray  # the 2-DOF mode on the chain, signed to match
    role: str  # the chain mode's color
    chain_name: str
    model_name: str
    title: str
    split_at: float  # where the split line is drawn


def shapes_view(c: Coupling) -> tuple[ShapePanel, ...]:
    """The Mode shapes tab's two panels."""
    model = c.model
    if model is None:
        return ()
    n = model.system.n
    x = np.arange(n + 1, dtype=float)
    panels = []
    for r, k in enumerate(c.comparisons):
        true = c.full.modes[k.full_index - 1].shape
        red = model.shapes[:, r]
        if red @ true < 0:
            red = -red
        ua, ub = model.eta[:, r] / np.abs(model.eta[:, r]).max()
        err = "—" if k.error is None else f"{sig(100 * k.error, plus=True)}%"
        if abs(ua) > 1e-12:
            phase = "in phase" if ua * ub > 0 else "in opposite phase"
            title = (
                f"2-DOF mode {r + 1}: m<sub>a</sub> and m<sub>b</sub> {phase} (u<sub>b</sub>/u<sub>a</sub> = "
                f"{sig(ub / ua)}) · error {err}, MAC {k.mac:.3f}"
            )
        else:
            title = f"2-DOF mode {r + 1}: m<sub>a</sub> still · error {err}, MAC {k.mac:.3f}"
        panels.append(
            ShapePanel(
                x,
                np.concatenate([[0.0], true / np.abs(true).max()]),
                np.concatenate([[0.0], red]),
                mode_role(k.full_index - 1),
                f"chain mode {k.full_index}: {sig(k.fn_full, 4)} Hz",
                f"2-DOF mode {r + 1}: {sig(k.fn, 4)} Hz",
                title,
                model.split + 0.5,
            )
        )
    return tuple(panels)


@dataclass(frozen=True)
class FrfView:
    """The drive-point receptance at A's tip or B's: the chain, the 2-DOF model, and A and B alone."""

    freqs: np.ndarray  # Hz
    curves: tuple[Curve, ...]  # |X/F|, m/N
    lines: tuple[float, ...]  # the 2-DOF model's frequencies, Hz
    title: str


def frf_view(c: Coupling, point: str) -> FrfView | None:
    """The Drive-point FRF tab, or None with no model."""
    model = c.model
    if model is None:
        return None
    system, full = c.system, c.full
    dof = chain_dof(model, point)
    fn = np.array([m.fn_hz for m in full.modes if m.fn_hz > 0])
    ref = np.concatenate([fn, model.fn_hz[model.fn_hz > 0]])
    lo = 0.2 * ref.min() if ref.size else 0.1
    hi = 1.5 * ref.max() if ref.size else 10.0
    f = np.unique(np.concatenate([np.geomspace(lo, hi, FRF_FREQS), ref[(ref > lo) & (ref < hi)]]))
    x = f"x{dof + 1} / F{dof + 1}"
    n = system.n
    curves = (
        Curve(f, np.abs(frf(system, f, dof)[:, dof]), "strong", 2.0, name=f"chain: {x}"),
        Curve(
            f,
            np.abs(coupled_frf(model, f, point)),
            "force",
            2.0,
            "dash",
            f"2-DOF: {x}" if point == "free" else "2-DOF: u<sub>a</sub> / F",
        ),
        Curve(
            f, np.abs(alone_frf(model, f, "A")), SUB_ROLES["A"], 1.5, "dot", f"A alone at m{model.split} (B removed)"
        ),
        Curve(
            f,
            np.abs(alone_frf(model, f, "B")),
            SUB_ROLES["B"],
            1.5,
            "dot",
            f"B alone at m{n} (A removed, base on ground)",
        ),
    )
    where = "A's tip (the interface)" if point == "interface" else "B's tip (the free end)"
    lines = tuple(float(fr) for fr in model.fn_hz if lo < fr < hi)
    return FrfView(f, curves, lines, f"Force at m{dof + 1}, {where} · dotted lines: 2-DOF fₙ")
