"""Operational modal analysis's view model (#478 Phase 5): its state, and what each panel shows, without Qt.

The page's state is an `OmaState` (its trials, `practice_state()` and `load_setup` all use one): the chain (empty,
the one the page follows), the ambient forces (every mass or one, white or low-passed at a corner, a machine's
sine on m1), the accelerometers, the record's length, Welch's block, the sensors' noise, the mode whose EFDD is
drawn, the run's speed and the tab. A trial on the default chain sets it (its claims name its modes); a trial's
`machine` ("between" modes 1 and 2, "near": 2 % above mode 2) is worked out from the chain by `resolve`. The
sample rate, the MAC threshold and SSI's rows and order are the chain's, not the reader's. The page runs it live
(`live_oma.LiveOma`), and each panel has a function here:

- `info(live)`: the modes, the sample rate, the lines and the lines across each mode's half-power width.
- `chain_view(live, element)`: the drawn chain now: each mass's place, the ambient force on the picked mass, the
  sensors.
- `free_body(live, element, scale)`: the forces on the picked mass now: its springs', its dampers', the ambient
  force (drawn, never measured) and the machine's.
- `strip(live)`: each accelerometer's signal over the last `STRIP_S` s, the changes marked.
- `analyze(live, peaks)`: FDD and EFDD on the blocks in so far (`Analysis`): s₁'s peaks (or the ones picked by
  hand), each one's bell, damping and kurtosis, the harmonics crossed out. `ssi_fit(live, picked)`: SSI-cov on
  the record so far (`SsiFit`), run when the record is in, or on *Fit now*.
- `spectrum_view(live, analysis)`: the singular values as they build, the bells, the peaks and the harmonics.
- `modes_view(live, analysis, ssi)`: each exact mode against EFDD's and SSI's, side by side.
- `efdd_view(analysis, mode)`: one mode's bell and its autocorrelation, with the decay fitted.
- `ssi_view(analysis, ssi)`: SSI's stabilization diagram over s₁.
- `readout(live)`: what the record is doing: settling, the blocks in, done.

Working on it: Qt-free (the package's docstring); `tests/test_oma_view.py` checks the panels and the trials'
claims on the live run, `tests/test_readiness.py` that they're plain data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ..core.identification import IdentifiedMode, ModeMatch, auto_select, match_modes
from ..core.model import ChainSystem
from ..core.oma import (
    MAC_MIN,
    Colour,
    Fdd,
    FddMode,
    SsiStabilization,
    fdd,
    harmonic_flags,
    harmonics,
    identify,
    kurtosis,
    pick_peaks,
    ssi_cov,
    ssi_modes,
)
from ..core.practice import Prediction
from ..core.signals import FILTER_RATIO
from .chain_state import ChainFields
from .free_body import ArrowScale, FreeBody, arrow
from .live_oma import BLOCKS, Ambient, LiveOma, OmaProcessing
from .modal_test import FORCE_FLOOR, LINES, ChainDrawing, StabilizationView, pick_poles, stabilization_view
from .plot import Curve
from .text import fixed, fmt
from .text import number as sig

TAB_SPECTRUM, TAB_MODES, TAB_STABILIZATION, TAB_THEORY = range(4)
COLOURS = tuple(Colour)
SPEEDS = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
STRIP_S = 20.0  # s of the run the strip shows
TOP_S = 600.0  # s: the strip's scale fits the largest value over this long since the last change
MODE_COLORS = 8  # the themes' mode colors
LEVEL = 1.0  # N RMS: each random force's
SEED = 3  # the page's first record: one whose modes show what the notes say (mode 4 lost by EFDD's bell, not SSI)
HEADERS = ("Mode", "fₙ exact", "ζ exact", "EFDD fₙ", "EFDD ζ", "SSI fₙ", "SSI ζ")


@dataclass(frozen=True)
class OmaState(ChainFields):
    name: str
    note: str
    forces: int = 0  # where the random forces act: 0 every mass, i mass i (1-based)
    colour: Colour = Colour.WHITE
    corner: float = 1.6  # Hz, a low-pass's corner
    machine_hz: float = 0.0  # a machine's sine on m1 (0: none)
    machine_force: float = 1.0  # N, its amplitude
    sensors: tuple[int, ...] = ()  # the masses with an accelerometer; (): every mass
    duration: float = 3600.0  # s, the record's length
    block: int = 4096  # samples, Welch's
    noise: float = 2.0  # % of each channel's RMS
    mode: int = 1  # the found mode whose EFDD is drawn, counted up from the lowest
    speed: float = 100.0
    tab: int = TAB_SPECTRUM
    machine: str = ""  # a trial's machine: "between" modes 1 and 2, or "near" (2 % above mode 2); worked out
    predict: Prediction | None = None  # asked once the reader has played (Things to try)


def resolve(s: OmaState, system: ChainSystem) -> OmaState:
    """The state with the chain and everything a trial left to it worked out (see the module)."""
    n = system.n
    machine_hz = s.machine_hz
    if s.machine:
        from ..core.modal import modal_analysis

        f = [m.fn_hz for m in modal_analysis(system).modes] or [1.0]
        second = f[1] if len(f) > 1 else 2.0 * f[0]
        machine_hz = round((f[0] + second) / 2 if s.machine == "between" else 1.02 * second, 3)
    return replace(
        s.with_system(system),
        forces=min(max(s.forces, 0), n),
        sensors=tuple(sorted({i % n for i in s.sensors})) if s.sensors else (),
        block=min(BLOCKS, key=lambda b: abs(b - s.block)),
        machine_hz=machine_hz,
        machine="",
    )


def ambient(s: OmaState) -> Ambient:
    return Ambient(
        at=None if s.forces == 0 else s.forces - 1,
        colour=s.colour,
        corner_hz=s.corner,
        level=LEVEL,
        machine_hz=s.machine_hz,
        machine_force=s.machine_force,
        sensors=s.sensors,
        duration=s.duration,
    )


def processing(s: OmaState) -> OmaProcessing:
    return OmaProcessing(block=s.block, noise=s.noise / 100.0)


def live(s: OmaState, seed: int = SEED) -> LiveOma:
    """A run of a resolved state, from rest."""
    return LiveOma(s.system(), ambient(s), processing(s), seed)


def configure(run: LiveOma, s: OmaState) -> None:
    """The run changed to a resolved state as it runs (`LiveOma`'s rules)."""
    run.set_system(s.system())
    run.set_ambient(ambient(s))
    run.set_processing(processing(s))


def band(live: LiveOma) -> tuple[float, float]:
    """The band the filters pass, where the modes are looked for."""
    return (0.0, live.fs / FILTER_RATIO)


# ------------------------------------------------------------- the panels
def lines_text(live: LiveOma) -> str:
    """The lines across each mode's half-power width, the ones under `LINES` marked."""
    parts = []
    for k in live.lines_across():
        text = sig(k, 2)
        parts.append(f"<b>{text}</b>" if k < LINES else text)
    return ", ".join(parts)


def info(live: LiveOma) -> str:
    modes = ", ".join(sig(m.fn_hz, 3) for m in live.result.modes) + " Hz"
    fs, block = live.fs, live.processing.block
    short = [i + 1 for i, k in enumerate(live.lines_across()) if k < LINES]
    warn = (
        f" Under {LINES} on mode{'s' if len(short) > 1 else ''} {', '.join(map(str, short))}: its bell is too few "
        "lines to fit a decay (a longer block)."
        if short
        else ""
    )
    return (
        f"Modes at {modes}. Sampled at f<sub>s</sub> = {fmt(fs, 'Hz')}, lines Δf = {fmt(fs / block, 'Hz')} apart: "
        f"{lines_text(live)} lines across each mode's half-power width.{warn} The record holds "
        f"{live.blocks_wanted()} half-overlapping blocks."
    )


def _machine(live: LiveOma) -> float:
    """The machine's force on m1 now (N)."""
    a = live.ambient
    return a.machine_force * math.sin(2 * math.pi * a.machine_hz * live.t) if a.machine_hz > 0 else 0.0


def chain_view(live: LiveOma, element: int, at: float | None = None) -> ChainDrawing:
    """The drawn chain now, or as the record has it at time `at` (scrubbed back): the force drawn is the one on
    the picked mass (`element`), random and machine together."""
    n = live.n
    i = min(max(element, 0), n - 1)
    _, recent = live.record.window(2.0)
    peak = float(np.max(np.abs(recent[:, n : 2 * n]))) if recent.size else 0.0
    scale = 3.0 * live.ambient.level + (live.ambient.machine_force if live.ambient.machine_hz > 0 else 0.0)
    if at is not None and live.record.size:
        times = live.record.t[: live.record.size]
        row = live.record.y[min(int(np.searchsorted(times, at)), live.record.size - 1)]
        return ChainDrawing(row[n : 2 * n].copy(), peak, float(row[i]), i, scale, live.sensors)
    return ChainDrawing(live.z[:n].copy(), peak, float(live.forces[i]), i, scale, live.sensors)


def _arrow(name: str, symbol: str, value: float, role: str, short: str | None = None):
    return arrow(name, symbol, 0.0 if abs(value) < FORCE_FLOOR else float(value), role, short)


def free_body(live: LiveOma, element: int, scale: ArrowScale | None = None) -> FreeBody:
    """The forces on the picked mass now: the spring and damper on each side, the ambient force (nobody measures
    it) and, on m1, the machine's; their net is m a."""
    s, n = live.system, live.n
    i = min(max(element, 0), n - 1)
    x, v = live.z[:n], live.z[n : 2 * n]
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
    machine = _machine(live) if i == 0 else 0.0
    arrows.append(_arrow("ambient", "f, not measured", float(live.forces[i]) - machine, "force", "f"))
    if i == 0 and live.ambient.machine_hz > 0:
        arrows.append(_arrow("machine", "F sin Ωt", machine, "energy.added", "F"))
    net = _arrow("net", "mẍ", math.fsum(a.value for a in arrows), "strong")
    largest = max(abs(a.value) for a in (*arrows, net))
    k = scale.update(live.t, largest) if scale is not None else (1.0 / largest if largest > 0 else 0.0)
    return FreeBody(tuple(arrows), net, k)


@dataclass(frozen=True)
class StripView:
    signals: tuple[tuple[Curve, str], ...]  # each accelerometer's (m/s²) and its color's role
    span: tuple[float, float]
    marks: tuple[float, ...]
    top: float  # m/s²: the largest since the last change, over the last `TOP_S` s
    record_from: float | None  # s: where the record starts, if it shows


def strip(live: LiveOma) -> StripView:
    n = live.n
    t, y = live.record.window(STRIP_S)
    end = max(live.t, STRIP_S)
    since = max(live.edits[-1] if live.edits else 0.0, live.t - TOP_S)
    tl, yl = live.record.window(live.t - since)
    cols = [2 * n + i for i in live.sensors]
    signals = tuple(
        (Curve(t, y[:, c]) if t.size else Curve.empty(), f"mass.{i % MODE_COLORS}")
        for c, i in zip(cols, live.sensors, strict=True)
    )
    start = live.t + live.settling if live.settling > 0 else None
    return StripView(
        signals,
        (end - STRIP_S, end),
        tuple(e for e in live.edits if e >= end - STRIP_S),
        float(np.max(np.abs(yl[:, cols]))) if tl.size else 0.0,
        start if start is not None and start <= end else None,
    )


# ------------------------------------------------------------- the analysis
@dataclass(frozen=True)
class Analysis:
    """FDD and EFDD on the blocks in: s₁'s peaks, each one's bell and fit, its kurtosis and whether it's a
    harmonic (a machine's sine)."""

    blocks: int
    fdd: Fdd | None
    modes: tuple[FddMode, ...]
    kurt: tuple[float, ...]
    harmonic: tuple[bool, ...]

    def found(self) -> list[IdentifiedMode]:
        """The peaks that are modes (the harmonics left out), as identified modes."""
        return [m.identified for m, h in zip(self.modes, self.harmonic, strict=True) if not h]


def analyze(live: LiveOma, peaks: tuple[float, ...] | None = None) -> Analysis:
    """FDD and EFDD on the blocks in so far: s₁'s most prominent peaks (one a mass, and one for a machine), or
    the ones picked by hand (`peaks`, Hz)."""
    spectra = live.spectra()
    if spectra is None:
        return Analysis(0, None, (), (), ())
    f = fdd(spectra)
    if peaks is None:
        lines = pick_peaks(f, band(live), live.n + (live.ambient.machine_hz > 0))
    else:
        lines = sorted({int(np.argmin(np.abs(f.freqs - p))) for p in peaks})
    modes = identify(f, lines, MAC_MIN)
    kurt = harmonic_flags(live.measured(), live.fs, f, modes) if modes else []
    return Analysis(spectra.blocks, f, tuple(modes), tuple(kurt), tuple(harmonics([m.zeta for m in modes], kurt)))


@dataclass(frozen=True)
class SsiFit:
    """SSI-cov on the record's first `samples`: its stabilization diagram, the poles used, their modes, each one's
    kurtosis and whether it's a harmonic."""

    samples: int
    stab: SsiStabilization
    poles: tuple[tuple[int, int], ...]
    modes: tuple[IdentifiedMode, ...]
    kurt: tuple[float, ...]
    harmonic: tuple[bool, ...]

    def found(self) -> list[IdentifiedMode]:
        return [m for m, h in zip(self.modes, self.harmonic, strict=True) if not h]


def ssi_settings(live: LiveOma) -> tuple[int, int]:
    """SSI's block rows (two periods of the slowest mode) and highest order (15 a mass, at most 120)."""
    slow = min((m.fn_hz for m in live.result.modes), default=1.0)
    return max(4, min(100, round(2.0 * live.fs / slow))), min(15 * live.n, 120)


def ssi_fit(live: LiveOma, picked: tuple[tuple[int, float], ...] | None = None) -> SsiFit | None:
    """SSI-cov on the record so far (`picked`: poles picked by hand, (order, Hz); None: automatically); None while
    the record is too short to fit."""
    y = live.measured()
    rows, order = ssi_settings(live)
    if y.shape[0] < 20 * rows:
        return None
    stab = ssi_cov(y, live.fs, rows, order, band(live))
    poles = pick_poles(stab, picked) if picked is not None else auto_select(stab)
    modes = ssi_modes(stab, poles)
    kurt = [kurtosis(y, live.fs, m.shape, m.fn_hz, 2.0 * m.zeta * m.fn_hz) for m in modes]
    return SsiFit(
        y.shape[0], stab, tuple(poles), tuple(modes), tuple(kurt), tuple(harmonics([m.zeta for m in modes], kurt))
    )


# ------------------------------------------------------------- the tabs
@dataclass(frozen=True)
class SpectrumView:
    first: Curve  # s₁
    rest: tuple[Curve, ...]  # s₂, s₃, …
    bells: tuple[tuple[Curve, str], ...]  # each mode's bell (s₁ over its lines) and its color's role
    peaks: tuple[tuple[float, float, str], ...]  # each mode's peak (Hz, s₁) and role
    harmonics: tuple[tuple[float, float, str], ...]  # each harmonic's peak (Hz, s₁) and its label
    exact: tuple[float, ...]  # Hz
    band: tuple[float, float]
    floor: float  # the plot's bottom (the bells are filled down to it)
    top: float
    note: str


def spectrum_view(live: LiveOma, a: Analysis) -> SpectrumView:
    lo, hi = band(live)
    exact = tuple(m.fn_hz for m in live.result.modes if m.fn_hz <= hi)
    if a.fdd is None:
        wait = (
            f"The chain is settling from rest: the record starts in {sig(live.settling, 2)} s."
            if live.settling > 0
            else f"The first block is {round(100 * min(live.y.shape[0] / live.processing.block, 1))} % filled."
        )
        return SpectrumView(Curve.empty(), (), (), (), (), exact, (lo, hi), 1e-12, 1.0, wait)
    d = a.fdd
    keep = (d.freqs > 0) & (d.freqs <= hi)
    s = d.s[keep]
    floor = max(float(s[:, 0].max()) * 1e-8, 1e-300)
    f = d.freqs[keep]
    first = Curve(f, np.maximum(s[:, 0], floor))
    rest = tuple(Curve(f, np.maximum(s[:, i], floor)) for i in range(1, s.shape[1]))
    bells, peaks, marks = [], [], []
    k = 0
    for m, h, kurt in zip(a.modes, a.harmonic, a.kurt, strict=True):
        at = (float(d.freqs[m.line]), float(d.s[m.line, 0]))
        if h:
            marks.append((*at, f"harmonic (kurtosis {sig(kurt, 2)})"))
            continue
        bell = m.bell & keep
        role = f"mode.{k % MODE_COLORS}"
        bells.append((Curve(d.freqs[bell], np.maximum(d.s[bell, 0], floor)), role))
        peaks.append((*at, role))
        k += 1
    blocks = live.blocks_wanted()
    note = (
        f"{a.blocks} of {blocks} blocks averaged"
        + ("" if a.blocks < blocks else ": the record is in")
        + f"; lines {fmt(live.fs / live.processing.block, 'Hz')} apart. Click near a peak to add or drop it."
    )
    return SpectrumView(
        first, rest, tuple(bells), tuple(peaks), tuple(marks), exact, (lo, hi), floor, float(s[:, 0].max()) * 3, note
    )


Cell = tuple[str, str | None, str]  # text, its color's role (None: the text's), its tip


def _graded(value: float, good: float, fair: float) -> str:
    v = abs(value)
    return "good" if v <= good else "fair" if v <= fair else "poor"


# a mode's found cells before any block is averaged: not fitted yet, not missed (#950 A11)
_PENDING: tuple[Cell, Cell] = (
    ("–", None, "Not fitted yet: the modes are found once blocks are averaged"),
    ("", None, ""),
)


def _found_cells(r: ModeMatch | None, fe: float, ze: float) -> tuple[Cell, Cell]:
    if r is None or r.identified is None:
        return ("missed", "poor", "No peak or pole matched this mode"), ("", None, "")
    m = r.identified
    df, dz = 100 * (m.fn_hz / fe - 1), 100 * (m.zeta / ze - 1) if ze else math.nan
    tip = f"fₙ {sig(df, 2)} %, ζ {sig(dz, 2)} %, MAC {fixed(r.mac, 3)}"
    if not math.isfinite(m.zeta):
        return (sig(m.fn_hz, 4), _graded(df, 0.5, 2.0), tip), ("no fit", "poor", "The bell too narrow to fit a decay")
    return (sig(m.fn_hz, 4), _graded(df, 0.5, 2.0), tip), (fixed(100 * m.zeta, 2) + " %", _graded(dz, 10, 30), tip)


def _aside(method: str, label: str, role: str, tip: str, f: str, zeta: str) -> tuple[Cell, ...]:
    """A row for a peak or pole that isn't a mode (a harmonic, an extra), in its method's columns."""
    blank: Cell = ("", None, "")
    found: list[Cell] = [(f, role, tip), (zeta, role, tip)]
    return (
        (label, role, tip),
        blank,
        blank,
        *(found if method == "EFDD" else [blank, blank]),
        *(found if method == "SSI" else [blank, blank]),
    )


@dataclass(frozen=True)
class ModesView:
    rows: tuple[tuple[Cell, ...], ...]  # `HEADERS`' cells
    note: str
    count: int  # EFDD's modes, for the mode box


def modes_view(live: LiveOma, a: Analysis, ssi: SsiFit | None) -> ModesView:
    """Each exact mode in the band against EFDD's and SSI's (the harmonics left out, and listed after)."""
    hi = band(live)[1]
    sensors = live.sensors
    efdd_rows = match_modes(a.found(), live.result, hi, sensors)
    ssi_rows = match_modes(ssi.found(), live.result, hi, sensors) if ssi else []
    efdd = {r.mode: r for r in efdd_rows if r.mode}
    by_ssi = {r.mode: r for r in ssi_rows if r.mode}
    rows: list[tuple[Cell, ...]] = []
    for m in live.result.modes:
        if m.fn_hz > hi:
            continue
        fe, ze = m.fn_hz, m.zeta_modal
        cells: list[Cell] = [
            (str(m.index), f"mode.{(m.index - 1) % MODE_COLORS}", ""),
            (sig(fe, 4), None, "The exact natural frequency (Hz)"),
            (fixed(100 * ze, 2) + " %", None, "The exact damping ratio"),
            *(_found_cells(efdd.get(m.index), fe, ze) if a.blocks else _PENDING),
        ]
        cells += _found_cells(by_ssi.get(m.index), fe, ze) if ssi else [("", None, ""), ("", None, "")]
        rows.append(tuple(cells))
    for name, modes, flags, kurt in (
        ("EFDD", [p.identified for p in a.modes], a.harmonic, a.kurt),
        ("SSI", list(ssi.modes) if ssi else [], ssi.harmonic if ssi else (), ssi.kurt if ssi else ()),
    ):
        for p, h, k in zip(modes, flags, kurt, strict=True):
            if h:
                tip = f"{name}'s peak at {sig(p.fn_hz, 4)} Hz: kurtosis {sig(k, 2)} (a sine's 1.5, a mode's 3)"
                rows.append(_aside(name, "harmonic", "force", tip, sig(p.fn_hz, 4), f"K = {sig(k, 2)}"))
    for name, matched in (("EFDD", efdd_rows), ("SSI", ssi_rows)):
        for r in matched:
            if not r.mode and r.identified is not None:
                p = r.identified
                tip = f"{name}'s {sig(p.fn_hz, 4)} Hz matches no mode: a bump of noise taken for one"
                rows.append(_aside(name, "extra", "muted", tip, sig(p.fn_hz, 4), fixed(100 * p.zeta, 2) + " %"))
    notes = [
        f"EFDD on the {a.blocks} block{'s' if a.blocks != 1 else ''} in so far"
        if a.blocks
        else "EFDD once the first block is in"
    ]
    if ssi is None:
        notes.append("SSI fits once the record is in, or on <i>Fit now</i>")
    else:
        notes.append(f"SSI on {sig(ssi.samples / live.fs, 3)} s of record")
    failed = sum(1 for m in a.modes if not math.isfinite(m.zeta))
    if failed:
        notes.append(f"{failed} bell{'s' if failed > 1 else ''} too narrow to fit a decay")
    return ModesView(tuple(rows), "; ".join(notes) + ".", len(a.modes))


@dataclass(frozen=True)
class EfddView:
    near: Curve  # s₁ round the bell
    bell: Curve  # s₁ over the bell's lines
    role: str
    correlation: Curve  # the bell's autocorrelation against lag (s)
    extremes: Curve
    envelope: Curve  # the decay fitted, + (the − one is its mirror)
    span: float  # s, the lag drawn
    note: str


def efdd_view(a: Analysis, mode: int) -> EfddView:
    """Found mode `mode`'s (1 the lowest; clipped to those found) bell and autocorrelation."""
    if not a.modes or a.fdd is None:
        empty = Curve.empty()
        return EfddView(empty, empty, "strong", empty, empty, empty, 1.0, "No peak found yet.")
    k = min(max(mode, 1), len(a.modes)) - 1
    m, d = a.modes[k], a.fdd
    role = "force" if a.harmonic[k] else f"mode.{sum(1 for h in a.harmonic[:k] if not h) % MODE_COLORS}"
    span = np.flatnonzero(m.bell)
    lo, hi = max(1, span[0] - span.size), min(d.freqs.size - 1, span[-1] + span.size)
    floor = max(float(d.s[lo : hi + 1, 0].max()) * 1e-6, 1e-300)
    near = Curve(d.freqs[lo : hi + 1], np.maximum(d.s[lo : hi + 1, 0], floor))
    bell = Curve(d.freqs[m.bell], np.maximum(d.s[m.bell, 0], floor))
    show = m.lag <= (m.lag[m.extremes[-1]] * 1.3 if m.extremes.size else m.lag[-1] * 0.1)
    t = m.lag[show]
    extremes = Curve(m.lag[m.extremes], m.correlation[m.extremes]) if m.extremes.size else Curve.empty()
    head = f"Peak {k + 1} of {len(a.modes)}, at {sig(m.peak_hz, 4)} Hz: a bell of {int(m.bell.sum())} lines"
    if math.isfinite(m.zeta) and m.extremes.size:
        sigma = m.zeta * 2 * math.pi * m.fn_hz
        # through the extremes' fitted line, not from 1: the bell's edges shift it a little
        amp = float(np.exp(np.mean(np.log(np.abs(m.correlation[m.extremes])) + sigma * m.lag[m.extremes])))
        envelope = Curve(t, amp * np.exp(-sigma * t))
        note = (
            f"{head}; {m.extremes.size} extremes and {m.crossings.size} zero crossings fitted: f<sub>n</sub> = "
            f"{sig(m.fn_hz, 4)} Hz, ζ = {fixed(100 * m.zeta, 2)} %."
        )
    else:
        envelope = Curve.empty()
        note = f"{head}: too few extremes to fit a decay. A longer block makes the bell wider in lines."
    if a.harmonic[k]:
        note += f" Its kurtosis is {sig(a.kurt[k], 2)}, a sine's (1.5), not a mode's (3): a harmonic."
    return EfddView(
        near, bell, role, Curve(t, m.correlation[show]), extremes, envelope, float(t[-1]) if t.size else 1.0, note
    )


@dataclass(frozen=True)
class SsiView:
    diagram: StabilizationView | None
    exact: tuple[float, ...]
    note: str


def ssi_view(live: LiveOma, a: Analysis, ssi: SsiFit | None) -> SsiView:
    exact = tuple(m.fn_hz for m in live.result.modes)
    if ssi is None:
        return SsiView(None, exact, "SSI fits once the record is in, or on <i>Fit now</i>.")
    lo, hi = ssi.stab.band
    if a.fdd is not None:
        keep = (a.fdd.freqs >= lo) & (a.fdd.freqs <= hi)
        freqs, indicator = a.fdd.freqs[keep], a.fdd.s[keep, 0]
    else:
        freqs, indicator = np.zeros(0), np.zeros(0)
    rows, order = ssi_settings(live)
    harmonic = sum(ssi.harmonic)
    note = (
        f"SSI-cov on {sig(ssi.samples / live.fs, 3)} s of record, {rows} block rows, orders 2 to {order}: "
        f"{len(ssi.poles)} poles used"
        + (f", {harmonic} of them a harmonic" if harmonic else "")
        + ". Click a pole to use it or drop it; s₁ is drawn gray behind."
    )
    return SsiView(stabilization_view(ssi.stab, list(ssi.poles), freqs, indicator), exact, note)


def readout(live: LiveOma) -> str:
    if live.settling > 0:
        return f"The chain is settling from rest: the record starts in {sig(live.settling, 2)} s."
    held, want = live.y.shape[0] / live.fs, live.ambient.duration
    blocks = live.spectra()
    count = blocks.blocks if blocks is not None else 0
    if live.done:
        return f"The record is in: {sig(want, 4)} s, {count} blocks. Record again, or change the test."
    return f"Recording: {sig(held, 3)} of {sig(want, 4)} s, {count} of {live.blocks_wanted()} blocks in."
