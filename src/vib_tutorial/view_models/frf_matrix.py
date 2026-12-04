"""The FRF matrix page's state and panels (#478 items 7 and 9): every receptance H_jk of the chain, and the modal
terms that add up to it.

The page follows the Simulation page's chain. Its state, `FrfTrial`, is the cell shown (a response and the forces),
what is plotted (`Quantity`), which expansion splits H into modes (`Expansion`), the modes left out of the sum, and
the chain's dampers (its trials set them, through the Simulation page).

- `frf_data(system, result, expansion)` works out what every panel draws from: H over the frequency grid, the
  modal terms and their H, the static compliance K⁻¹ and each term's share of it. The classical expansion stands in
  where the exact one has none (a free chain's repeated root), with a note saying so.
- `grid_view` is the N × N grid: the full solution and the ticked terms' sum in every cell, and each term too if
  asked; `detail_view` the selected cell (or the row's sum for several forces) large, as two panels (magnitude
  and phase, or real and imaginary part), with the header that weighs the sum against the full solution.
- `mode_items` are the mode check boxes' labels and colors.

Colors are theme roles' names (`gui/style.py`'s `role`); a header's colored words are `text.tint`ed, which the page
paints (`style.paint`).

Working on it: Qt-free (the package's docstring); `tests/test_frf_view.py` checks the panels against H, and
`tests/test_readiness.py` that they're plain.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass

import numpy as np

from ..core import ChainSystem, ModalResult, ModalTerm, frf_matrix, modal_frf_terms
from ..core.practice import Prediction
from .simulation import frequency_grid, mode_role
from .text import number as sig
from .text import tint

FREQ_POINTS = 600  # per curve; the grid draws up to N² (2 + modes) curves
WORST_FRACTION = 0.5  # the shaded band is where the difference is at least this share of its largest
ROOT_COLORS = 3  # every theme's colors for non-oscillatory roots


class Quantity(enum.Enum):
    MAGNITUDE = "Magnitude |H|"
    PHASE = "Phase ∠H"
    REAL = "Real part Re H"
    IMAG = "Imaginary part Im H"

    @property
    def partner(self) -> Quantity:
        """The quantity drawn with this one in the large plot."""
        return {
            Quantity.MAGNITUDE: Quantity.PHASE,
            Quantity.PHASE: Quantity.MAGNITUDE,
            Quantity.REAL: Quantity.IMAG,
            Quantity.IMAG: Quantity.REAL,
        }[self]

    @property
    def axis_label(self) -> str:
        return {
            Quantity.MAGNITUDE: "|H|  [m/N]",
            Quantity.PHASE: "∠H  [deg]",
            Quantity.REAL: "Re H  [m/N]",
            Quantity.IMAG: "Im H  [m/N]",
        }[self]


class Expansion(enum.Enum):
    EXACT = "Exact (complex modes)"
    CLASSICAL = "Classical (real modes, ζ modal)"


@dataclass(frozen=True)
class FrfTrial:
    """The page's state: a chain (the uniform 4-mass one, its dampers changed by `damping`) and what to show of
    its H. A trial is one; `practice_state` reads one back."""

    name: str
    note: str
    output: int = 3  # mass index of the response
    inputs: tuple[int, ...] = (3,)  # mass indices of the forces
    quantity: Quantity = Quantity.MAGNITUDE
    unticked: tuple[int, ...] = ()  # modes (1-based) left out of the sum
    damping: tuple[float, ...] = ()  # c_i, else the default 2 N·s/m each
    expansion: Expansion = Expansion.EXACT
    show_terms: bool = False  # each mode's term drawn in the grid too
    predict: Prediction | None = None  # asked before it runs (Things to try)

    def system(self) -> ChainSystem:
        system = ChainSystem.uniform(4)
        if self.damping:
            system.damping[:] = self.damping
        return system


# ------------------------------------------------------------------ the numbers


@dataclass(frozen=True)
class FrfData:
    """H and its modal terms over the frequency grid: what every panel draws from."""

    freqs: np.ndarray  # (F,) Hz
    H: np.ndarray  # (F, n, n) the full solution
    terms: tuple[ModalTerm, ...]
    term_h: np.ndarray  # (R, F, n, n)
    roles: tuple[str, ...]  # each term's color
    static: np.ndarray | None  # K⁻¹; None if the chain can move as a rigid body
    term_static: np.ndarray  # (R, n, n) each term at Ω = 0
    note: str  # why the exact expansion isn't shown, or ""

    @property
    def n(self) -> int:
        return int(self.H.shape[1])


def term_role(term: ModalTerm, roots_seen: int) -> str:
    """A mode's term takes its mode's color; a non-oscillatory root one of the roots' grays in turn."""
    if term.mode is not None:
        return mode_role(term.mode - 1)
    return f"roots.{roots_seen % ROOT_COLORS}"


def frf_data(system: ChainSystem, result: ModalResult, expansion: Expansion) -> FrfData:
    """H, its terms by `expansion` and the static compliance (see the module)."""
    freqs = frequency_grid(result, FREQ_POINTS)
    H = frf_matrix(system, freqs)
    K = system.matrices()[2]
    static = np.linalg.inv(K) if np.linalg.cond(K) < 1e12 else None
    exact = expansion is Expansion.EXACT
    note = ""
    try:
        terms = modal_frf_terms(system, result, exact)
    except ValueError:
        terms = modal_frf_terms(system, result, exact=False)
        note = (
            "<b>The exact expansion is not available:</b> the chain has a repeated eigenvalue "
            "(a free, unsprung chain moves as a rigid body), which has no pole-residue form. "
            "Showing the classical expansion instead."
        )
    term_h = np.stack([t.evaluate(freqs) for t in terms])
    with np.errstate(divide="ignore", invalid="ignore"):
        # Imaginary parts cancel at Ω = 0 (a pair's two terms are conjugates).
        term_static = np.stack([t.evaluate(np.zeros(1))[0].real for t in terms])
    roles, roots = [], 0
    for t in terms:
        roles.append(term_role(t, roots))
        roots += t.mode is None
    return FrfData(freqs, H, tuple(terms), term_h, tuple(roles), static, term_static, note)


def mode_items(data: FrfData) -> tuple[tuple[str, str], ...]:
    """Each term's check box: its text and color."""
    items = []
    for t, r in zip(data.terms, data.roles):
        detail = f"{sig(t.fn_hz)} Hz" if t.fn_hz > 0 else "non-oscillatory"
        if math.isfinite(t.zeta):
            detail += f", ζ {sig(t.zeta)}"
        items.append((f"{t.label}   ({detail})", r))
    return tuple(items)


def part(h: np.ndarray, q: Quantity) -> np.ndarray:
    """The plotted real quantity of complex FRF values (along axis 0)."""
    if q is Quantity.MAGNITUDE:
        m = np.abs(h)
        return np.where(m > 0, m, np.nan)  # log axis
    if q is Quantity.PHASE:
        # Unwrapped, so a phase lag that builds up over several resonances stays visible.
        return np.degrees(np.unwrap(np.angle(h), axis=0))
    return h.real.copy() if q is Quantity.REAL else h.imag.copy()


def y_range(q: Quantity, values: list[np.ndarray]) -> tuple[float, float]:
    """Shared y range (log10 units for magnitude) covering `values`."""
    finite = np.concatenate([v[np.isfinite(v)].ravel() for v in values])
    if q is Quantity.PHASE:
        if not finite.size:
            return -195.0, 195.0
        return 90.0 * math.floor(finite.min() / 90.0) - 15.0, 90.0 * math.ceil(finite.max() / 90.0) + 15.0
    if q is Quantity.MAGNITUDE:
        finite = finite[finite > 0]
        if not finite.size:
            return -6.0, 0.0
        return math.log10(finite.min()) - 0.3, math.log10(finite.max()) + 0.3
    m = float(np.abs(finite).max()) if finite.size else 1.0
    return -1.1 * m, 1.1 * m


def worst_band(f: np.ndarray, full: np.ndarray, partial: np.ndarray) -> tuple[float, float, float] | None:
    """(low, high, peak) frequencies of the band around the largest |partial − full|.

    The band extends from the peak for as long as the difference stays above WORST_FRACTION of its largest value.
    None if the two agree to rounding.
    """
    d = np.abs(partial - full)
    i = int(np.argmax(d))
    if d[i] <= 1e-9 * max(np.abs(full).max(), 1e-300):
        return None
    above = d >= WORST_FRACTION * d[i]
    lo = i
    while lo > 0 and above[lo - 1]:
        lo -= 1
    hi = i
    while hi < d.size - 1 and above[hi + 1]:
        hi += 1
    return float(f[max(lo - 1, 0)]), float(f[min(hi + 1, d.size - 1)]), float(f[i])


def log_ticks(lo: float, hi: float, mantissas: tuple[int, ...]) -> list[list[tuple[float, str]]]:
    """Labeled ticks at mantissa × 10^e and unlabeled minor ticks, in log10 view units."""
    major: list[tuple[float, str]] = []
    minor: list[tuple[float, str]] = []
    for e in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1):
        for m in range(1, 10):
            v = m * 10.0**e
            if lo <= v <= hi:
                (major if m in mantissas else minor).append((math.log10(v), f"{sig(v, 6)}" if m in mantissas else ""))
    return [major, minor]


def selected(data: FrfData, unticked: tuple[int, ...]) -> np.ndarray:
    """Which terms are summed: all but the modes `unticked` (1-based; a non-oscillatory root is always summed
    here, the page's check boxes can leave one out)."""
    return np.array([t.mode not in unticked for t in data.terms], dtype=bool)


def _total(data: FrfData, sel: np.ndarray) -> np.ndarray:
    return data.term_h[sel].sum(axis=0) if sel.any() else np.zeros_like(data.H)


# ------------------------------------------------------------------ the grid


@dataclass(frozen=True)
class GridView:
    freqs: np.ndarray  # (F,) Hz
    quantity: Quantity
    full: np.ndarray  # (F, n, n) the plotted quantity of the full solution
    total: np.ndarray  # (F, n, n) of the ticked terms' sum
    terms: tuple[tuple[str, np.ndarray] | None, ...]  # (role, (F, n, n)) per term, or None where not drawn
    y_range: tuple[float, float]  # log10 units for a magnitude
    title: str


def grid_view(data: FrfData, q: Quantity, sel: np.ndarray, show_terms: bool) -> GridView:
    """Every cell: the full solution, the ticked terms' sum, and each ticked term if `show_terms`."""
    total = _total(data, sel)
    full_q, total_q = part(data.H, q), part(total, q)
    terms = tuple((r, part(h, q)) if (on and show_terms) else None for h, r, on in zip(data.term_h, data.roles, sel))
    n, used = data.n, int(sel.sum())
    title = (
        f"<b>All {n}×{n} = {n * n} receptances H<sub>jk</sub> = x<sub>j</sub>/F<sub>k</sub></b> "
        f"(row: response, column: force). {tint('strong', 'Solid: full solution')}; "
        f"{tint('force', f'dashed red: sum of the {used} of {len(sel)} modal terms ticked')}. Shaded: driving "
        "point (j = k). The matrix is symmetric, H<sub>jk</sub> = H<sub>kj</sub>."
    )
    return GridView(data.freqs, q, full_q, total_q, terms, y_range(q, [full_q, total_q]), title)


# ------------------------------------------------------------------ the selected cell


@dataclass(frozen=True)
class Curve:
    name: str
    role: str
    values: np.ndarray  # (F,) the panel's quantity


@dataclass(frozen=True)
class Panel:
    quantity: Quantity
    terms: tuple[Curve, ...]  # each ticked term (one force) or each force's (several)
    full: np.ndarray
    total: np.ndarray
    y_range: tuple[float, float]


@dataclass(frozen=True)
class DetailView:
    freqs: np.ndarray
    panels: tuple[Panel, Panel]  # top (magnitude or real part), bottom (its partner)
    lines: tuple[tuple[float, str], ...]  # (frequency, role): each term's natural frequency
    worst: tuple[float, float, float] | None  # (low, high, peak) Hz of the band to shade
    header: str


def detail_view(data: FrfData, q: Quantity, output: int, inputs: tuple[int, ...], sel: np.ndarray) -> DetailView:
    """The selected cell large (or the row's sum for several forces): its terms, their sum and the full solution."""
    j, inputs = output, tuple(sorted(inputs))
    total = _total(data, sel)
    full = data.H[:, j, inputs].sum(axis=1)
    partial = total[:, j, inputs].sum(axis=1)
    if len(inputs) == 1:
        k = inputs[0]
        parts = [(t.label, r, h[:, j, k]) for t, h, r, on in zip(data.terms, data.term_h, data.roles, sel) if on]
    else:
        parts = [(f"H{j + 1}{k + 1}: force at m{k + 1}", f"mass.{k}", total[:, j, k]) for k in inputs]
    first = q if q in (Quantity.MAGNITUDE, Quantity.REAL) else q.partner
    panels = []
    for pq in (first, first.partner):
        full_q, total_q = part(full, pq), part(partial, pq)
        curves = tuple(Curve(name, r, part(h, pq)) for name, r, h in parts)
        panels.append(Panel(pq, curves, full_q, total_q, y_range(pq, [full_q, total_q])))
    lines = tuple((t.fn_hz, r) for t, r in zip(data.terms, data.roles) if t.fn_hz >= data.freqs[0])
    worst = worst_band(data.freqs, full, partial) if sel.any() else None
    header = detail_header(data, j, inputs, sel, full, partial, worst)
    return DetailView(data.freqs, (panels[0], panels[1]), lines, worst, header)


def antiresonance_count(n: int, j: int, k: int) -> int:
    """How many antiresonances the undamped chain's H_jk has: one per mass outside the stretch from m_j to m_k."""
    return min(j, k) + (n - 1 - max(j, k))


def _verdict_role(err: float) -> str:
    return "good" if err < 1e-6 else "fair" if err < 0.05 else "poor"


def detail_header(
    data: FrfData,
    j: int,
    inputs: tuple[int, ...],
    sel: np.ndarray,
    full: np.ndarray,
    partial: np.ndarray,
    worst: tuple[float, float, float] | None,
) -> str:
    """What the large plot shows, how far the sum is from the full solution, and the static compliance."""
    if len(inputs) == 1:
        k = inputs[0]
        kind = "driving point" if j == k else "transfer"
        title = (
            f"<b>H<sub>{j + 1}{k + 1}</sub> = x<sub>{j + 1}</sub> / F<sub>{k + 1}</sub></b> "
            f"({kind}): response of m{j + 1} to a force at m{k + 1}."
        )
        parts = (
            f"Colored: each ticked mode's term. {tint('force', 'Dashed red')} = Σ over the ticked modes r of mode "
            f"r's ({j + 1},{k + 1}) entry only; the other cells are responses to other forces."
        )
        zeros = antiresonance_count(data.n, j, k)
        parts += (
            " Undamped, it has no antiresonances (see Theory)."
            if zeros == 0
            else f" Undamped, it has {zeros} antiresonance{'s' if zeros > 1 else ''}"
            f"{', counting any that coincide' if zeros > 1 else ''} (see Theory)."
        )
    else:
        names = ", ".join(f"m{k + 1}" for k in inputs)
        terms = " + ".join(f"H<sub>{j + 1}{k + 1}</sub>" for k in inputs)
        title = f"<b>x<sub>{j + 1}</sub> for unit in-phase forces at {names}</b> = {terms}."
        cols = ", ".join(f"({j + 1},{k + 1})" for k in inputs)
        parts = (
            f"Colored: each force's term (from the ticked modes). {tint('force', 'Dashed red')} = Σ over these "
            f"forces and the ticked modes r of mode r's entries {cols}: the sum along row {j + 1}."
        )
    err = float(np.abs(partial - full).max() / max(np.abs(full).max(), 1e-300))
    amount = "none (equal to rounding error)" if err < 1e-9 else f"{sig(100 * err)}%"
    verdict = f"Largest difference from the full solution: {tint(_verdict_role(err), amount, bold=True)} of the peak"
    if worst is not None:
        shaded = f"Shaded: {sig(worst[0])}–{sig(worst[1])} Hz"
        verdict += (
            f", at <b>{sig(worst[2])} Hz</b> (dashed red line). {tint('force', shaded)}, where the difference is "
            f"at least {sig(100 * WORST_FRACTION)}% of that."
        )
    else:
        verdict += "."
    if int(sel.sum()) == 0:
        verdict = "No modes ticked: the sum is zero."
    note = f"<br>{tint('muted', data.note)}" if data.note else ""
    return f"{title} {parts}<br>{verdict}<br>{static_text(data, j, inputs, sel)}{note}"


def static_text(data: FrfData, j: int, inputs: tuple[int, ...], sel: np.ndarray) -> str:
    """Static compliance (Ω = 0): the ticked modes' sum against K⁻¹, and each mode's share."""
    if data.static is None:
        return (
            "<b>Static compliance</b> (Ω = 0): none. K is singular, so the chain can move "
            "as a rigid body and a steady force has no static deflection."
        )
    cols = list(inputs)
    full = float(data.static[j, cols].sum())
    each = data.term_static[:, j, cols].sum(axis=1)
    partial = float(each[sel].sum())
    err = (partial - full) / full if full else 0.0
    amount = "0% (exact)" if abs(err) < 1e-9 else f"{sig(100 * err, plus=True)}%"
    shares = []
    for t, r, value, on in zip(data.terms, data.roles, each, sel):
        if not (full and np.isfinite(value)):
            share = "—"
        elif abs(value / full) < 1e-9:
            share = "0%"  # a node's share is round-off
        else:
            share = f"{sig(100 * value / full)}%"
        label = f"{t.label} {share}"
        shares.append(tint(r, "■") + (label if on else tint("grey", label)))
    return (
        f"<b>Static compliance</b> (Ω = 0): K<sup>−1</sup> gives {sig(full, 4)} m/N; the ticked "
        f"modes give {sig(partial, 4)} m/N, error {tint(_verdict_role(abs(err)), amount, bold=True)}. "
        f"{tint('muted', "Each mode's share (gray: not ticked):")} {', '.join(shares)}."
    )
