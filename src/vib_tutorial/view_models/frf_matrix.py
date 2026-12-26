"""The FRF matrix page's state and panels (#478 items 7 and 9): every receptance H_jk of the chain, and the modal
terms that add up to it.

The page follows the Simulation page's chain. Its state, `FrfTrial`, is the cell shown (a response and the forces),
what is plotted (`Quantity`), which expansion splits H into modes (`Expansion`), the modes left out of the sum, the
chain's dampers (its trials set them, through the Simulation page), and the Forces tab's measurement and how it is
solved (`view_models/frf_forces.py`).

- `frf_data(system, result, expansion)` works out what every panel draws from: H over the frequency grid, the
  modal terms and their H, the static compliance K⁻¹ and each term's share of it. The classical expansion stands in
  where the exact one has none (a free chain's repeated root), with a note saying so.
- `grid_view` is the N × N grid: the full solution and the ticked terms' sum in every cell, and each term too if
  asked; `detail_view` the selected cell (or the row's sum for several forces) large, as two panels (magnitude
  and phase, or real and imaginary part), with the header that weighs the sum against the full solution.
- `mode_items` are the mode check boxes' labels and colors.
- `antiresonance_view` is the Antiresonances tab: the selected cell with no damping, each mode's term and their sum,
  where they cancel and why (the signs of neighboring modes' constants, and the chain held at the force and the
  response), then the damped cell with those frequencies marked (see `antiresonances`).

Colors are theme roles' names (`course/style.py`'s `role`); a header's colored words are `text.tint`ed, which the page
paints (`style.paint`).

Working on it: Qt-free (the package's docstring); `tests/test_frf_view.py` checks the panels against H, and
`tests/test_readiness.py` that they're plain.
"""

from __future__ import annotations

import enum
import itertools
import math
from dataclasses import dataclass

import numpy as np

from ..core import ChainSystem, ModalResult, ModalTerm, frf_matrix, modal_frf_terms
from ..core import force_id as fid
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
    output: int = 0  # mass index of the response
    inputs: tuple[int, ...] = (0,)  # mass indices of the forces
    quantity: Quantity = Quantity.MAGNITUDE
    unticked: tuple[int, ...] = ()  # modes (1-based) left out of the sum
    damping: tuple[float, ...] = ()  # c_i, else the default 2 N·s/m each
    expansion: Expansion = Expansion.EXACT
    show_terms: bool = False  # each mode's term drawn in the grid too
    stiffness: tuple[float, ...] = ()  # k_i, else the default 400 N/m each
    shape: fid.Shape = fid.Shape.IMPACT  # the Forces tab's: the force to identify (on the selected column's mass)
    width: float = 0.1  # s, each impact's length (a burst's smoothing)
    measure: fid.Output = fid.Output.DISPLACEMENT  # what the sensor (on the selected row's mass) reads
    noise: float = 2.0  # %, of the sensor's RMS
    method: fid.Method = fid.Method.TIKHONOV
    log_lam: float = -4.0  # Tikhonov's log₁₀ λ
    keep: int = 40  # truncated SVD's k
    tab: int = 0  # the right-hand tab: Selected, Antiresonances, Forces, Theory
    predict: Prediction | None = None  # asked before it runs (Things to try)

    def system(self) -> ChainSystem:
        system = ChainSystem.uniform(len(self.damping) or len(self.stiffness) or 4)
        if self.damping:
            system.damping[:] = self.damping
        if self.stiffness:
            system.stiffness[:] = self.stiffness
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
            " Undamped, it has no antiresonances (see the notes)."
            if zeros == 0
            else f" Undamped, it has {zeros} antiresonance{'s' if zeros > 1 else ''}"
            f"{', counting any that coincide' if zeros > 1 else ''} (see the notes)."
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


# ------------------------------------------------------------------ the Antiresonances tab

NODE = 1e-8  # a modal constant below this share of the largest: the mode has a node at m_j or m_k
SAME_HZ = 1e-6  # relative: a held piece's frequency on a hidden mode's own


def _undamped(system: ChainSystem, result: ModalResult) -> tuple[np.ndarray, np.ndarray]:
    """The undamped modes: ω_r (rad/s) and the mass-normalized shapes as columns."""
    w = np.array([m.omega_n for m in result.modes])
    phi = np.column_stack([m.shape_mass_normalized for m in result.modes])
    return w, phi


def _held_hz(system: ChainSystem, dofs: slice) -> list[float]:
    """The natural frequencies (Hz) of the masses `dofs`, the masses either side held still."""
    M, _, K = system.matrices()
    k, m = K[dofs, dofs], np.diag(M)[dofs]
    if not m.size:
        return []
    scaled = k / np.sqrt(np.outer(m, m))
    return [math.sqrt(max(float(v), 0.0)) / (2 * math.pi) for v in np.linalg.eigvalsh(scaled)]


@dataclass(frozen=True)
class Antiresonances:
    """Where the undamped H_jk is zero, and why."""

    constants: np.ndarray  # φ_jr φ_kr, each mode's
    hidden: tuple[int, ...]  # 0-based modes with a node at m_j or m_k: their term is missing
    held: tuple[float, ...]  # Hz: the chain outside m_j … m_k, both held (the cofactor's zeros)
    zeros: tuple[float, ...]  # Hz: the antiresonances, less any on a hidden mode's own frequency


def antiresonances(system: ChainSystem, result: ModalResult, j: int, k: int) -> Antiresonances:
    """H_jk's antiresonances, undamped. The chain is tridiagonal, so H_jk is (the springs between m_j and m_k)
    times the determinants of the pieces outside them, each held at its end, over the whole chain's: it is zero at
    those pieces' natural frequencies. A mode with a node at m_j or m_k is missing from H_jk, and one of the
    pieces' frequencies falls on its own, where the two cancel."""
    lo, hi = min(j, k), max(j, k)
    w, phi = _undamped(system, result)
    constants = phi[j] * phi[k]
    largest = float(np.abs(constants).max()) if constants.size else 0.0
    hidden = tuple(r for r, a in enumerate(constants) if abs(a) <= NODE * largest)
    held = sorted(_held_hz(system, slice(0, lo)) + _held_hz(system, slice(hi + 1, system.n)))
    zeros = [f for f in held if f > 0]
    for r in hidden:
        fn = w[r] / (2 * math.pi)
        near = [f for f in zeros if abs(f - fn) <= SAME_HZ * fn]
        if near:
            zeros.remove(near[0])
    return Antiresonances(constants, hidden, tuple(held), tuple(zeros))


@dataclass(frozen=True)
class Pair:
    """Two neighboring peaks of H_jk (a hidden mode skipped) and the antiresonances between them."""

    lower: int  # 0-based modes
    upper: int
    same: bool  # their modal constants have the same sign
    zeros: tuple[float, ...]  # Hz


def pairs(system: ChainSystem, result: ModalResult, found: Antiresonances) -> tuple[Pair, ...]:
    """Each two neighboring peaks: same signs give an odd number of antiresonances between them (most often one),
    opposite signs an even number (most often none)."""
    w, _ = _undamped(system, result)
    shown = [r for r in range(len(w)) if r not in found.hidden]
    out = []
    for a, b in itertools.pairwise(shown):
        fa, fb = w[a] / (2 * math.pi), w[b] / (2 * math.pi)
        between = tuple(f for f in found.zeros if fa < f < fb)
        out.append(Pair(a, b, bool(found.constants[a] * found.constants[b] > 0), between))
    return tuple(out)


@dataclass(frozen=True)
class AntiresonanceView:
    freqs: np.ndarray  # (F,) Hz
    terms: tuple[Curve, ...]  # each mode's undamped term φ_jr φ_kr/(ω_r² − Ω²), m/N (a hidden mode's left out)
    total: np.ndarray  # their sum: H_jk with no damping
    y_range: tuple[float, float]  # the terms' plot, symmetric about 0
    peaks: tuple[tuple[float, str], ...]  # (Hz, role) each shown mode's natural frequency
    zeros: tuple[float, ...]  # Hz, the antiresonances
    damped: np.ndarray  # |H_jk| with the chain's damping
    damped_range: tuple[float, float]  # log10 m/N
    header: str
    note: str  # the pairs, and the held chain
    single: bool  # one cell picked (several forces: no antiresonances to show)


CLIP = 50.0  # a term's value past this many times the plot's height is left out: the line breaks at its peak


def _term_scale(f: np.ndarray, terms: list[np.ndarray], total: np.ndarray, peaks: list[float]) -> float:
    """The terms' plot's half-height: twice the largest term where the sum comes nearest zero between two peaks
    (at an antiresonance, where the terms cancel), so the cancelling terms show; else the sum's typical size."""
    sizes = []
    for lo, hi in itertools.pairwise(peaks):
        inside = np.flatnonzero((f > lo * 1.02) & (f < hi / 1.02))
        if inside.size:
            i = inside[int(np.argmin(np.abs(total[inside])))]
            sizes.append(max(abs(float(t[i])) for t in terms))
    if sizes:
        return 2.0 * max(sizes)
    return 3.0 * float(np.median(np.abs(total))) or 1.0


def antiresonance_view(
    system: ChainSystem, result: ModalResult, data: FrfData, output: int, inputs: tuple[int, ...]
) -> AntiresonanceView:
    """The Antiresonances tab for the selected cell (see the module)."""
    f = data.freqs
    empty = np.full(f.size, np.nan)
    if len(inputs) != 1:
        text = (
            "Antiresonances belong to one FRF, H<sub>jk</sub>: click a single cell of the grid (several forces "
            "at once sum a row, whose dips move with the forces' sizes)."
        )
        return AntiresonanceView(f, (), empty, (-1.0, 1.0), (), (), empty, (-6.0, 0.0), text, "", False)
    j, k = output, inputs[0]
    found = antiresonances(system, result, j, k)
    w, _ = _undamped(system, result)
    W = 2 * math.pi * f
    roles = [mode_role(r) for r in range(len(w))]
    with np.errstate(divide="ignore"):
        raw = [found.constants[r] / (w[r] ** 2 - W**2) for r in range(len(w))]
    shown = [r for r in range(len(w)) if r not in found.hidden]
    total = np.sum([raw[r] for r in shown], axis=0) if shown else np.zeros(f.size)
    scale = _term_scale(f, [raw[r] for r in shown], total, [w[r] / (2 * math.pi) for r in shown])
    y_range = (-scale, scale)

    def clipped(values: np.ndarray) -> np.ndarray:
        return np.where(np.abs(values) <= CLIP * scale, values, np.nan)

    terms = tuple(Curve(f"Mode {r + 1}", roles[r], clipped(raw[r])) for r in shown)
    peaks = tuple((w[r] / (2 * math.pi), roles[r]) for r in shown)
    damped = np.abs(data.H[:, j, k])
    finite = damped[damped > 0]
    damped_range = (math.log10(finite.min()) - 0.3, math.log10(finite.max()) + 0.3) if finite.size else (-6.0, 0.0)
    return AntiresonanceView(
        f,
        terms,
        clipped(total),
        y_range,
        peaks,
        found.zeros,
        damped,
        damped_range,
        antiresonance_header(j, k, found),
        antiresonance_note(system, result, j, k, found),
        True,
    )


def hz_list(values) -> str:
    """1.42, 3.97 and 5.74 Hz."""
    texts = [sig(v, 3, zeros=True) for v in values]
    head = ", ".join(texts[:-1])
    return f"{head} and {texts[-1]} Hz" if head else f"{texts[0]} Hz"


def antiresonance_header(j: int, k: int, found: Antiresonances) -> str:
    """What the upper plot shows, and each mode's constant with its sign."""
    constants = []
    for r, a in enumerate(found.constants):
        value = "0 (a node)" if r in found.hidden else sig(a, 3, plus=True)
        constants.append(tint(mode_role(r), f"mode {r + 1} {value}"))
    return (
        f"<b>H<sub>{j + 1}{k + 1}</sub> with no damping</b>: each mode's term "
        f"φ<sub>{j + 1}r</sub>φ<sub>{k + 1}r</sub>/(ω<sub>r</sub>² − Ω²), and their sum (thick). Below its peak "
        "a term has its constant's sign (it acts as a spring), above it the opposite sign (as a mass). Between two "
        "peaks, two modes whose constants share a sign pull opposite ways and cancel somewhere: an antiresonance "
        "(dot). The constants: " + ", ".join(constants) + "."
    )


def antiresonance_note(system: ChainSystem, result: ModalResult, j: int, k: int, found: Antiresonances) -> str:
    """Each pair of neighboring peaks, then the held chain whose frequencies the antiresonances are."""
    lines = []
    _, phi = _undamped(system, result)
    for r in found.hidden:
        node = j if abs(phi[j, r]) <= abs(phi[k, r]) else k
        lines.append(f"Mode {r + 1} has a node at m{node + 1}: its term is missing, and its peak with it.")
    for p in pairs(system, result, found):
        modes = f"Modes {p.lower + 1} and {p.upper + 1}"
        count = len(p.zeros)
        if p.same:
            where = (
                f"an antiresonance at {hz_list(p.zeros)}" if count == 1 else f"{count} of them, at {hz_list(p.zeros)}"
            )
            lines.append(f"{modes}: the same sign, so they cancel between their peaks: {where}.")
        elif count == 0:
            lines.append(f"{modes}: opposite signs, so they add: no antiresonance, only a minimum between them.")
        else:
            lines.append(
                f"{modes}: opposite signs, yet {count} antiresonances, at {hz_list(p.zeros)}: the other modes pull "
                "the sum through zero and back. (Opposite signs give none or two; the same sign one or three.)"
            )
    lo, hi = min(j, k), max(j, k)
    held = [f for f in found.held if f > 0]
    cancelled = list(held)
    for z in found.zeros:
        cancelled.remove(z)
    if not held:
        if system.n > 1:
            lines.append(f"No chain lies outside m{lo + 1} to m{hi + 1}, so there are no antiresonances.")
        return "".join(f"<p>{line}</p>" for line in lines)
    who = (
        f"With m{j + 1} held still, the rest of the chain"
        if j == k
        else (f"With m{lo + 1} and m{hi + 1} both held still, the chain outside them")
    )
    absorbs = f"where the outer chain takes the force, as a vibration absorber does, and m{j + 1} stands still"
    text = f"{who} vibrates at {hz_list(held)}"
    if not cancelled:
        text += f": the antiresonances, {absorbs}."
    else:
        modes = " and ".join(f"mode {r + 1}" for r in found.hidden)
        if found.zeros:
            text += (
                f". The one at {hz_list(cancelled)}, {modes}'s own frequency, cancels its peak; the rest are the "
                f"antiresonances, {absorbs}."
            )
        else:
            text += f": {modes}'s own frequency, where the two cancel, so no antiresonance is left."
    lines.append(text)
    return "".join(f"<p>{line}</p>" for line in lines)
