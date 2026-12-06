"""Random vibration's view model (#478 Phase 4): its state, and what each panel shows, without Qt.

The page's state is a `RandomState` (its trials, `practice_state()` and `load_setup` all use one): the chain (its
masses, springs and dampers; empty, the one the page follows), the input (a force on one mass, a force on every
mass, or the base's acceleration; its level and band), the response watched (a mass's displacement or
acceleration, or a spring's force), Welch's block, the largest peak's stretch, the run's speed, the tab, and
how a trial sets it going. A trial leaves to the chain what it doesn't set (None): the level, the band (up to
1.5 × the top mode, from half mode 1 for a base: a base needs a band above 0 Hz; or `band` × mode 2) and the
block (four lines across the narrowest peak, times `block_scale`); `resolve` works them out. The page runs it live
(`live_random.LiveRandom`), and each panel has a function here:

- `info(live)`: the modes in the band, the input's RMS, the analyzer's lines and blocks.
- `chain_view(live)`: what the drawn chain shows now: each mass's and the base's place, the force acting.
- `time_view(live)`: the response over the last stretch of the run, with ±σ and ±3σ of the exact RMS, and where
  the chain was changed.
- `rms_view(live)`: the RMS so far, settling toward the exact one within its expected scatter, 1/(2√(BT)).
- `psd_view(live)`: Welch's estimate so far against H G Hᴴ, the modes marked, and the cumulative RMS of both
  beside Miles' estimate; `input_view(live)`, the input's PSD and its band.
- `statistics_view(live)`: the histogram of the response against the Gaussian, its peaks' against Rice's, and
  its rates, moments and largest peaks against Rice, Davenport and Vanmarcke.
- `miles_view(live)`: Miles' equation mode by mode.
- `readout(live)`: the RMS so far against the exact one.

Working on it: Qt-free (the package's docstring); `tests/test_view_models.py` checks the panels,
`tests/test_readiness.py` that they're plain data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ..core.modal import ModalResult, modal_analysis
from ..core.model import ChainSystem
from ..core.practice import Prediction
from ..core.random_vibration import (
    BLOCKS,
    LEVELS,
    Input,
    Output,
    Quantity,
    RandomInput,
    cumulative_rms,
    gaussian_exceedance,
    linear,
    peak_pdf,
    rms_scatter,
)
from .live_random import LiveRandom, sample_rate, suggested_block
from .plot import Curve
from .text import fixed, fmt
from .text import number as sig

TWO_PI = 2.0 * math.pi
TAB_PSD, TAB_STATISTICS, TAB_MILES = range(3)
INPUTS = tuple(Input)
QUANTITIES = tuple(Quantity)
SPEEDS = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)
STRETCHES = (10.0, 60.0, 600.0)  # s: the largest peak's stretch, on offer
SHOWN_PERIODS = 30  # of mode 1, on the time plot
BAND_ROOM = 1.5  # the PSD plots run on past the band's top, by this factor
PSD_UNITS = {Input.BASE: "g²/Hz", Input.FORCE_ONE: "N²/Hz", Input.FORCE_ALL: "N²/Hz"}
DEFAULT_LEVEL = {Input.BASE: 0.01, Input.FORCE_ONE: 1.0, Input.FORCE_ALL: 1.0}
GAUSSIAN_POINTS = 241
SCATTER_SHOWN = 0.5  # the RMS's expected scatter drawn up to ±50 % (the first seconds' is far wider)
EULER = 0.5772156649015329


@dataclass(frozen=True)
class RandomState:
    name: str
    note: str
    masses: tuple[float, ...] = ()  # the chain; empty: the one the page follows
    springs: tuple[float, ...] = ()
    dampers: tuple[float, ...] = ()
    kind: Input = Input.BASE
    level: float | None = None  # g²/Hz for the base, N²/Hz for a force
    f_lo: float | None = None
    f_hi: float | None = None
    mass: int = -1  # the force's (counting from the end when negative)
    quantity: Quantity = Quantity.ACCELERATION
    index: int = -1  # the mass or spring watched (from the end when negative)
    block: int | None = None
    stretch: float = 60.0
    speed: float = 1.0
    tab: int = TAB_PSD
    band: tuple[float, float] | None = None  # a trial's band, × mode 2's frequency
    block_scale: float = 1.0
    settled: bool = True  # a trial starts it as a long-shaken chain would be, and sets it going
    predict: Prediction | None = None  # asked once the reader has played (Things to try)

    def system(self) -> ChainSystem | None:
        if not self.masses:
            return None
        return ChainSystem(np.array(self.masses), np.array(self.springs), np.array(self.dampers))


def _nice(x: float) -> float:
    """x rounded up to 1, 2 or 5 times a power of ten."""
    p = 10.0 ** math.floor(math.log10(x))
    return next(m * p for m in (1.0, 2.0, 5.0, 10.0) if m * p >= x * (1 - 1e-9))


def _nice_down(x: float) -> float:
    """x rounded down to 1, 2 or 5 times a power of ten."""
    p = 10.0 ** math.floor(math.log10(x))
    return next(m * p for m in (5.0, 2.0, 1.0) if m * p <= x * (1 + 1e-9))


def chain_of(system: ChainSystem) -> dict:
    """A chain as a state's fields."""
    return dict(
        masses=tuple(float(v) for v in system.masses),
        springs=tuple(float(v) for v in system.stiffness),
        dampers=tuple(float(v) for v in system.damping),
    )


def resolve(s: RandomState, system: ChainSystem, result: ModalResult | None = None) -> RandomState:
    """The state with the chain and everything a trial left to it worked out (see the module)."""
    system = linear(system)
    result = result or modal_analysis(system)
    n = system.n
    freqs = sorted(m.fn_hz for m in result.modes if m.fn_hz > 0) or [1.0]
    lo = (_nice_down(0.5 * freqs[0]) if s.kind is Input.BASE else 0.0) if s.f_lo is None else s.f_lo
    hi = _nice(1.5 * freqs[-1]) if s.f_hi is None else s.f_hi
    if s.band is not None:
        f2 = freqs[1] if len(freqs) > 1 else freqs[0]
        lo = round(s.band[0] * f2, 2) if s.f_lo is None else lo  # as the boxes show it
        hi = round(s.band[1] * f2, 2) if s.f_hi is None else hi
    level = DEFAULT_LEVEL[s.kind] if s.level is None else s.level
    resolved = replace(
        s,
        **chain_of(system),
        level=level,
        f_lo=lo,
        f_hi=hi,
        mass=s.mass % n,
        index=s.index % n,
        band=None,
        block_scale=1.0,
    )
    if s.block is None:
        block = suggested_block(random_input(resolved), result)
        scaled = max(BLOCKS[0], int(block * s.block_scale))
        resolved = replace(resolved, block=min(BLOCKS, key=lambda b: abs(b - scaled)))
    return resolved


def random_input(s: RandomState) -> RandomInput:
    assert s.level is not None and s.f_lo is not None and s.f_hi is not None, "a resolved state"
    return RandomInput(s.kind, s.level, s.f_lo, s.f_hi, max(s.mass, 0))


def output(s: RandomState) -> Output:
    return Output(s.quantity, max(s.index, 0))


def live(s: RandomState, seed: int = 1) -> LiveRandom:
    """A run of a resolved state from rest (settled, if it says so)."""
    system = s.system()
    assert system is not None and s.block is not None, "a resolved state"
    run = LiveRandom(system, random_input(s), output(s), s.block, s.stretch, seed)
    if s.settled:
        run.settle()
    return run


def configure(run: LiveRandom, s: RandomState) -> None:
    """The run changed to a resolved state as it runs (`LiveRandom`'s rules)."""
    system = s.system()
    assert system is not None and s.block is not None, "a resolved state"
    run.set_system(system)
    run.set_input(random_input(s))
    run.set_output(output(s))
    run.set_block(s.block)
    run.set_stretch(s.stretch)


# ------------------------------------------------------------- the panels
def _unit(out: Output) -> str:
    return out.unit()


def _modes_in(live: LiveRandom) -> list[float]:
    lo, hi = live.input.f_lo, live.input.f_hi
    return [m.fn_hz for m in live.result.modes if lo <= m.fn_hz <= hi]


def info(live: LiveRandom) -> str:
    inp = live.input
    modes = ", ".join(sig(f, 3) for f in sorted(m.fn_hz for m in live.result.modes)) + " Hz"
    unit = "g" if inp.kind is Input.BASE else "N"
    return f"Modes at {modes}. The input: {sig(inp.rms, 3)} {unit} RMS across its band."


def analyzer_note(live: LiveRandom) -> str:
    fs, block = live.fs, live.block
    width = min(
        (
            2.0 * m.zeta_modal * m.fn_hz
            for m in live.result.modes
            if live.input.f_lo <= m.fn_hz <= live.input.f_hi and m.zeta_modal > 0
        ),
        default=math.nan,
    )
    across = f", {sig(width * block / fs, 2)} across the narrowest peak" if math.isfinite(width) else ""
    return (
        f"Lines Δf = {fmt(fs / block, 'Hz')} apart{across}. A block is {fmt(block / fs, 's')} of the run, and one "
        f"is added every {fmt(block / fs / 2, 's')} (half overlapping)."
    )


@dataclass(frozen=True)
class ChainDrawing:
    """The drawn chain now: each mass's displacement and the base's (m), the largest recent one (for the scale),
    and the input's force (N) on the mass it acts on (-1: none drawn)."""

    x: np.ndarray
    ground: float
    peak: float
    force: float
    target: int
    force_scale: float


def chain_view(live: LiveRandom) -> ChainDrawing:
    n = live.n
    _, recent = live.trace.window(2.0)
    peak = float(np.max(np.abs(recent[:, 1:]))) if recent.size else 0.0
    forces, _ = live.acting()
    target = live.input.mass if live.input.kind is Input.FORCE_ONE else -1
    scale = 3.0 * math.sqrt(live.input.level * (live.input.f_hi - live.input.f_lo))
    return ChainDrawing(
        live.x[:n].copy(),
        float(live.x[2 * n]),
        peak,
        float(forces[target]) if target >= 0 else 0.0,
        target,
        scale,
    )


@dataclass(frozen=True)
class TimeView:
    response: Curve
    sigma: float  # the exact RMS: ±1σ and ±3σ are drawn
    span: tuple[float, float]
    marks: tuple[float, ...]  # where the chain was changed
    label: str
    units: str | None


def _label(out: Output) -> tuple[str, str | None]:
    if out.quantity is Quantity.ACCELERATION:
        return f"m{out.index + 1}'s acceleration", "g"
    if out.quantity is Quantity.DISPLACEMENT:
        return f"m{out.index + 1}'s displacement", "m"
    return f"Spring {out.index + 1}'s force", "N"


def time_view(live: LiveRandom) -> TimeView:
    f1 = min((m.fn_hz for m in live.result.modes if m.fn_hz > 0), default=1.0)
    shown = SHOWN_PERIODS / f1
    t, y = live.trace.window(shown)
    label, units = _label(live.output)
    end = max(live.t, shown)
    return TimeView(
        Curve(t, y[:, 0]) if t.size else Curve.empty(),
        live.prediction.rms,
        (end - shown, end),
        tuple(j.t for j in live.jumps if j.t >= end - shown),
        label,
        units,
    )


@dataclass(frozen=True)
class RmsView:
    run: Curve  # the RMS so far against the time counted
    exact: float
    upper: Curve  # the exact RMS ± its expected scatter, 1/(2√(BT))
    lower: Curve
    span: tuple[float, float]


def rms_view(live: LiveRandom) -> RmsView:
    if not live.rms_history:
        return RmsView(Curve.empty(), live.prediction.rms, Curve.empty(), Curve.empty(), (0.0, 1.0))
    t = np.array([p[0] for p in live.rms_history]) - live.started
    rms = np.array([p[1] for p in live.rms_history])
    exact = live.prediction.rms
    keep = t > 0
    scatter = np.minimum([rms_scatter(live.prediction, float(d)) for d in t[keep]], SCATTER_SHOWN)
    return RmsView(
        Curve(t, rms),
        exact,
        Curve(t[keep], exact * (1 + scatter)),
        Curve(t[keep], exact * (1 - scatter)),
        (0.0, float(max(t[-1], 1.0))),
    )


@dataclass(frozen=True)
class PsdView:
    estimate: Curve
    exact: Curve
    modes: tuple[float, ...]
    cumulative_exact: Curve
    cumulative_estimate: Curve
    miles: float
    run: float  # the RMS so far
    x_range: tuple[float, float]
    units: str
    note: str


def psd_view(live: LiveRandom) -> PsdView:
    p = live.prediction
    top = BAND_ROOM * live.input.f_hi
    keep = p.f <= top
    unit = _unit(live.output)
    spectrum = live.spectrum()
    if spectrum is not None:
        f, g = spectrum.freqs[1:], spectrum.psd[1:]
        on = f <= top
        estimate = Curve(f[on], g[on])
        cum = cumulative_rms(spectrum.freqs, spectrum.psd)[1:]
        cumulative = Curve(f[on], cum[on])
        scatter = 1.0 / math.sqrt(spectrum.blocks)
        note = (
            f"{spectrum.blocks} block{'s' if spectrum.blocks > 1 else ''} averaged: each line scatters by about "
            f"{sig(100 * scatter, 2)} % (1/√n<sub>d</sub>). {analyzer_note(live)}"
        )
    else:
        estimate = cumulative = Curve.empty()
        note = f"The first block is {sig(100 * live.filled(), 2)} % full. {analyzer_note(live)}"
    return PsdView(
        estimate,
        Curve(p.f[keep], p.psd[keep]),
        tuple(m.fn_hz for m in live.result.modes if 0 < m.fn_hz <= top),
        Curve(p.f[keep], p.cumulative[keep]),
        cumulative,
        p.miles_rms,
        live.rms(),
        (0.0, top),
        f"{unit}²/Hz",
        note,
    )


@dataclass(frozen=True)
class InputView:
    psd: Curve
    band: tuple[float, float]
    units: str


def input_view(live: LiveRandom) -> InputView:
    inp = live.input
    top = BAND_ROOM * inp.f_hi
    f = np.linspace(top / 2000, top, 1000)
    scale = 1.0 / (9.80665**2) if inp.kind is Input.BASE else 1.0  # back to g²/Hz for a base
    return InputView(Curve(f, inp.psd(f) * scale), (inp.f_lo, inp.f_hi), PSD_UNITS[inp.kind])


@dataclass(frozen=True)
class StatisticsView:
    histogram: Curve  # the bins' edges and densities (a step curve)
    gaussian: Curve
    peaks: Curve
    rice: Curve
    alpha: float
    rows: tuple[tuple[str, str, str], ...]  # (what, the run's, the theory's)
    largest: str


def statistics_view(live: LiveRandom) -> StatisticsView:
    st, r = live.statistics(), live.rice
    eta = np.linspace(-4.5, 4.5, GAUSSIAN_POINTS)
    rows: list[tuple[str, str, str]] = []
    counted = st.steps > 0
    for k, frac in zip(LEVELS, st.exceedance, strict=True):
        rows.append(
            (
                f"Time beyond ±{sig(k)}σ",
                f"{fixed(100 * frac, 2)} %" if counted else "–",
                f"{fixed(100 * gaussian_exceedance(k), 2)} %",
            )
        )
    rows += [
        ("Skewness", fixed(st.skewness, 2) if counted else "–", "0"),
        ("Kurtosis", fixed(st.kurtosis, 2) if counted else "–", "3"),
        ("Upward zero crossings ν₀", f"{sig(st.nu0, 3)} /s" if counted else "–", f"{sig(r.nu0, 3)} /s"),
        ("Peaks ν<sub>p</sub>", f"{sig(st.nu_peak, 3)} /s" if counted else "–", f"{sig(r.nu_peak, 3)} /s"),
        ("Irregularity α = ν₀/ν<sub>p</sub>", fixed(st.nu0 / st.nu_peak, 2) if st.nu_peak else "–", fixed(r.alpha, 2)),
    ]
    stretch = live.stretch
    if st.maxima.size:
        largest = (
            f"Largest value in each {fmt(stretch, 's')}: {sig(float(np.mean(st.maxima)), 3)}σ on average over "
            f"{st.maxima.size}; Davenport expects {sig(r.peak_factor(stretch), 3)}σ, Vanmarcke "
            f"{sig(r.clumped_peak_factor(stretch), 3)}σ (ν₀T = {sig(r.nu0 * stretch, 3)})."
        )
    else:
        largest = (
            f"The first {fmt(stretch, 's')} stretch is still running: Davenport expects its largest value at "
            f"{sig(r.peak_factor(stretch), 3)}σ, Vanmarcke at {sig(r.clumped_peak_factor(stretch), 3)}σ."
        )
    return StatisticsView(
        Curve(st.bins, np.append(st.density, 0.0)),
        Curve(eta, np.exp(-0.5 * eta * eta) / math.sqrt(TWO_PI)),
        Curve(st.peak_bins, np.append(st.peak_density, 0.0)),
        Curve(eta, peak_pdf(eta, r.alpha)),
        r.alpha,
        tuple(rows),
        largest,
    )


@dataclass(frozen=True)
class MilesView:
    rows: tuple[tuple[str, ...], ...]
    note: str


def miles_view(live: LiveRandom) -> MilesView:
    p = live.prediction
    unit = _unit(live.output)
    level_unit = PSD_UNITS[live.input.kind]
    scale = 1.0 / (9.80665**2) if live.input.kind is Input.BASE else 1.0
    rows = tuple(
        (
            str(mode),
            f"{sig(fn, 4)} Hz",
            fixed(zeta, 4),
            sig(1 / (2 * zeta), 3),
            f"{sig(float(live.input.psd(fn)) * scale, 3)} {level_unit}",
            f"{sig(rms, 3)} {unit}",
        )
        for mode, fn, zeta, rms in p.miles
    )
    off = 100 * (p.miles_rms / p.rms - 1) if p.rms > 0 else 0.0
    note = (
        f"Miles' equation, the modes by SRSS: {sig(p.miles_rms, 3)} {unit}, against the exact {sig(p.rms, 3)} {unit} "
        f"from H G Hᴴ ({sig(off, 2, plus=True)} %)."
    )
    return MilesView(rows, note)


def readout(live: LiveRandom) -> str:
    p = live.prediction
    unit = _unit(live.output)
    counted = live.t - live.started
    if counted <= 0:
        return f"The exact RMS is {sig(p.rms, 3)} {unit}. Start it and watch the run's RMS settle toward it."
    scatter = rms_scatter(p, counted)
    return (
        f"RMS over {sig(counted, 3)} s: {sig(live.rms(), 3)} {unit}; exact {sig(p.rms, 3)} {unit}, which a run this "
        f"long matches to about ±{sig(100 * scatter, 2)} % (1/(2√(BT)))."
    )


def sample_rate_of(s: RandomState) -> float:
    """The analyzer's samples a second for a resolved state."""
    return sample_rate(random_input(s))
