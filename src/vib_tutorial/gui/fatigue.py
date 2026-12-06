"""Fatigue page: a random stress counted by rainflow, against the narrow-band and Dirlik estimates.

Left: the stress PSD (one or two resonant peaks), the S–N curve and the record. Center: the PSD and a stretch of
the record with the reversals rainflow counts. Right: the count a step at a time over the record's first
`RF_SHOW` reversals (`core.fatigue.rainflow_steps`; Step, Back, and Start on the run bar while the tab shows, on a
timer that stops when the page hides),
the range distributions (the record's rainflow histogram,
Rayleigh's and Dirlik's), where the damage comes from, the S–N curve, and the Theory. The page has its own model
(core/fatigue.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.fatigue import (
    Curve,
    RainflowStep,
    Record,
    Stress,
    dirlik_damage,
    dirlik_range_pdf,
    life_text,
    narrow_band_damage,
    rainflow,
    rainflow_steps,
    rates,
    rayleigh_range_pdf,
    record,
    reversals,
)
from ..core.practice import Prediction, Problem, Question, Requirement, at_least, at_most, kept, number, pick, rounded
from ..course import fatigue_figures
from ..course.links import load_notes, page_link
from ..course.style import colors
from ..course.trials_text import trials_html
from ..view_models.text import number as sig
from . import coalesce, settle_plots
from .layouts import FlowLayout
from .lesson import (
    Form,
    RunButton,
    TrialBox,
    column,
    connect_all,
    note_label,
    plot,
    readout_label,
    set_quietly,
    stack,
    theory,
    three_panes,
)
from .theming import add_legend
from .transport import Transport

TAB_RAINFLOW, TAB_RANGES, TAB_DAMAGE, TAB_SN = range(4)
RF_SHOW = 20  # the record's first reversals, counted a step at a time
RF_MS = 700  # a step while it plays
SHOWN = 4.0  # periods of the slower peak drawn of the record
BINS = 40


@dataclass(frozen=True)
class FatigueTrial:
    name: str
    note: str
    stress: Stress = Stress()  # noqa: RUF009 (frozen, so sharing one is safe)
    b: float = 3.0
    duration: float = 600.0
    seed: int = 1
    tab: int = TAB_RANGES
    s_ref: float = 80.0
    n_ref: float = 2e6
    predict: Prediction | None = None  # asked before it runs (Things to try)


TRIALS = (
    FatigueTrial(
        "One mode: a narrow band",
        "A 2 Hz mode with <m>ζ</m> = 2 %, 20 MPa RMS, on a welded detail (S–N slope 3, 80 MPa range at two million "
        "cycles). The band is narrow (<m>α<sub>i</sub></m> = 0.95): nearly every up-crossing is one cycle, with Rayleigh-distributed "
        "amplitudes. The narrow-band formula, Dirlik's and Miner's sum over the record's rainflow cycles agree "
        "within 1.5 %: a life of 25 days.",
    ),
    FatigueTrial(
        "Two modes",
        "Add a 15 Hz mode with 10 MPa RMS. The record now has small fast cycles riding on the slow ones, <m>α<sub>i</sub></m> = "
        "0.46. The narrow-band formula counts every up-crossing (6.9 a second) as a cycle of the whole σ's "
        "Rayleigh, and overestimates the damage 1.6 times; Dirlik, fitted to rainflow counts, is 8 % under the "
        "record's.",
        stress=Stress(sigma2=10.0),
        predict=Prediction(
            "A 15 Hz mode with 10 MPa RMS added to the 2 Hz one. Against the record's rainflow count, the narrow-band"
            " formula's damage comes out…",
            (
                "Too low",
                "About right",
                "Too high",
            ),
            2,
            ordered=True,
            why=(
                'It errs the other way: counting every fast crossing as a large cycle overcounts the damage.',
                "The narrow-band formula counts every up-crossing as a cycle of the whole σ, but the fast mode's crossings are mostly small ripples on the slow swing: it counts too much.",
                '',
            ),
        ),
    ),
    FatigueTrial(
        "Rainflow pairs the ripples",
        "The same record, zoomed in. Rainflow treats the stress as rain running down a pagoda roof: each small "
        "ripple closes a small cycle, and the slow swing underneath is still counted at its full range. The "
        "Ranges tab shows the two families, many small ranges and the large ones, which Rayleigh's single hump "
        "can't describe. The Rainflow tab counts the record's first reversals a step at a time.",
        stress=Stress(sigma2=10.0),
        duration=60.0,
        tab=TAB_RANGES,
    ),
    FatigueTrial(
        "A steeper S–N curve",
        "The two modes, on an S–N slope of 5 (closer to a machined part). Damage goes as <m>S<sup>5</sup></m>, so the few largest "
        "ranges do nearly all of it (the Damage tab), and the estimates part further: the narrow-band formula is "
        "1.6 times the record's, Dirlik 18 % under (15 % under the average of twenty such records).",
        stress=Stress(sigma2=10.0),
        b=5.0,
        tab=TAB_DAMAGE,
        predict=Prediction(
            "The two modes on an S–N slope of 5. Which of the stress's cycles do most of the damage?",
            (
                "The ones near the RMS, evenly",
                "The many small ones",
                "The few largest",
            ),
            2,
            why=(
                "The damage per cycle grows as S<sup>5</sup>, so it's weighted hard toward the largest, rarest ranges, far above the RMS.",
                'Small cycles are many, but each does damage as S<sup>5</sup>: half the range does 1/32 of the damage.',
                '',
            ),
        ),
    ),
    FatigueTrial(
        "Double the stress",
        "One mode at 40 MPa RMS instead of 20. With slope 3 the damage rate goes up <m>2<sup>3</sup></m> = 8 times: the life "
        "falls from 25 days to 3.1. A load that is 10 % high raises the damage by a third (<m>1.1<sup>3</sup></m> = 1.33) and so costs a "
        "quarter of the life (1/1.33 = 0.75); the RMS "
        "has to be right before anything else is.",
        stress=Stress(sigma1=40.0),
        tab=TAB_SN,
        predict=Prediction(
            'One mode at 40 MPa RMS instead of 20, on a slope of 3. How much faster does it build damage?',
            (
                "Twice",
                "Four times",
                "Eight times",
                "Sixteen times",
            ),
            2,
            ordered=True,
            why=(
                'Damage goes as S<sup>m</sup>, not S: on a slope of 3, 2³ = 8 times.',
                "That's a slope of 2. On a slope of 3, doubling the stress multiplies the damage by 2³ = 8.",
                '',
                "That's a slope of 4. On a slope of 3, doubling the stress multiplies the damage by 2³ = 8.",
            ),
        ),
    ),
    FatigueTrial(
        "A broad peak",
        "One mode but heavily damped, <m>ζ</m> = 30 %: a broad band, <m>α<sub>i</sub></m> = 0.64. The record's cycles are irregular, "
        "with peaks below zero and troughs above it, and the narrow-band formula is 15 % high, Dirlik within "
        "2 %.",
        stress=Stress(zeta1=0.3),
    ),
    FatigueTrial(
        "A 20 s record",
        "Two modes on slope 5, but only 20 s of record. Rainflow's damage depends on which seed made the record: "
        "over seeds 1 to 10 it runs from 0.67 to 1.53 times the 600 s record's, because a few large cycles do "
        "most of the damage and a short record may or may not catch them. The spectral methods give one number "
        "from the PSD: a long record, or an average over many, is what they stand for.",
        stress=Stress(sigma2=10.0),
        b=5.0,
        duration=20.0,
        seed=1,
        predict=Prediction(
            "Only 20 s of the two-mode stress, on a slope of 5. What does the rainflow damage do as the record's seed"
            " changes?",
            (
                "It's always high",
                "It's always low",
                "It stays within a few percent",
                "It scatters widely",
            ),
            3,
            why=(
                "A short record isn't biased either way: whether it catches the few large cycles that do most of the damage is chance. Over ten seeds, 0.67 to 1.53 times the long record's.",
                "A short record misses the largest cycles only sometimes: over ten seeds it ran from 0.67 to 1.53 times the long record's.",
                'On a slope of 5 the few largest cycles do most of the damage, and 20 s may or may not catch them: 0.67 to 1.53 times over ten seeds.',
                '',
            ),
        ),
    ),
)

# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.
DAY = 86400.0


def _basquin(rng: np.random.Generator) -> Question:
    s_ref, b = pick(rng, (50, 80, 100, 125)), pick(rng, (3, 4, 5))
    S = pick(rng, (0.5, 0.8, 1.5, 2)) * s_ref
    N = float(Curve(b, s_ref).cycles(S)) / 1e6
    return Question(
        f"A detail survives two million cycles of a {sig(s_ref, 6)} MPa range, on an S–N slope of {sig(b, 6)}. How many million "
        f"cycles of a {sig(S, 6)} MPa range does it survive?",
        N,
        f"N = N<sub>ref</sub>(S/S<sub>ref</sub>)<sup>−b</sup> = 2 million × ({sig(S, 6)}/{sig(s_ref, 6)})<sup>−{sig(b, 6)}</sup> = "
        f"{number(N)} million cycles.",
        unit="million cycles",
        setup=dict(b=b, s_ref=s_ref, tab=TAB_SN),
    )


def _miner(rng: np.random.Generator) -> Question:
    curve = Curve()
    ranges = (pick(rng, (40, 60)), pick(rng, (80, 100)), pick(rng, (120, 160)))
    counts = (pick(rng, (1, 2, 5)) * 1e6, pick(rng, (1, 2, 5)) * 1e5, pick(rng, (1, 2, 5)) * 1e4)
    lives = [float(curve.cycles(S)) for S in ranges]
    D = sum(n / N for n, N in zip(counts, lives))
    blocks = ", ".join(f"{sig(n / 1e6, 6)} million cycles of {sig(S, 6)} MPa" for S, n in zip(ranges, counts))
    terms = " + ".join(f"{sig(n / 1e6, 6)}/{number(N / 1e6)}" for n, N in zip(counts, lives))
    return Question(
        f"A welded detail (slope 3, 80 MPa range at two million cycles) takes {blocks}. What is its Miner's sum?",
        D,
        f"Each range's life is N = 2 million × (80/S)³; D = Σ n/N, in millions of cycles: {terms} = {number(D)}"
        + (": past 1, it has failed." if D > 1 else "."),
    )


def _narrow_life(rng: np.random.Generator) -> Question:
    nu0, sigma = pick(rng, (1, 2, 5, 10)), pick(rng, (10, 15, 20, 30))
    curve = Curve()
    rate = nu0 * (2 * math.sqrt(2) * sigma) ** 3 * math.gamma(2.5) / curve.K
    return Question(
        f"A narrow-band stress at {sig(nu0, 6)} Hz, {sig(sigma, 6)} MPa RMS, on a welded detail (slope 3, 80 MPa range at two "
        "million cycles). By the narrow-band formula, how many days does it last?",
        1 / rate / DAY,
        f"Each up-crossing is a cycle, its amplitude Rayleigh: the damage a second is ν₀(2√2σ)<sup>b</sup>Γ(1 + b/2)/K "
        f"= {sig(nu0, 6)} × {number((2 * math.sqrt(2) * sigma) ** 3)} × {number(math.gamma(2.5))}/{number(curve.K)} = "
        f"{number(rate)}, so the life is {number(1 / rate)} s, {number(1 / rate / DAY)} days.",
        unit="days",
        setup=dict(stress=Stress(f1=nu0, sigma1=sigma), tab=TAB_SN),
    )


def _rainflow(rng: np.random.Generator) -> Question:
    top = pick(rng, (80, 100, 120))
    low, high = pick(rng, (20, 30, 40)), pick(rng, (60, 70))
    bottom = pick(rng, (-40, -20, 0))
    x = np.array([0.0, top, low, high, bottom])
    fall = f"{sig(bottom, 6)}".replace("-", "−")
    ranges, counts = rainflow(x)
    full = float(ranges[counts == 1.0][0])
    halves = sorted(float(r) for r in ranges[counts == 0.5])
    return Question(
        f"Rainflow-count the stress history 0, {sig(top, 6)}, {sig(low, 6)}, {sig(high, 6)}, {fall} MPa. What range has the one "
        "full cycle it finds?",
        full,
        f"The ripple {sig(low, 6)} → {sig(high, 6)} is no larger than the swing before it, and the fall to {fall} goes past "
        f"it: it closes a full cycle of {number(full)} MPa and is taken out. What's left, 0, {sig(top, 6)}, {fall}, is "
        f"two half cycles, {' and '.join(number(h) for h in halves)} MPa: the big swing still counted whole.",
        unit="MPa",
    )


def _overload(rng: np.random.Generator) -> Question:
    high, b = pick(rng, (5, 10, 15, 20)), pick(rng, (3, 4, 5))
    share = 100 / (1 + high / 100) ** b
    return Question(
        f"The stress on a part turns out {sig(high, 6)} % higher than designed for, its S–N slope {sig(b, 6)}. What percentage "
        "of the life it was designed for does it have?",
        share,
        f"The damage goes as S<sup>b</sup>, so the life as S<sup>−b</sup>: 1/{number(1 + high / 100)}"
        f"<sup>{sig(b, 6)}</sup> = {number(share)} %.",
        unit="%",
        tolerance=0.01,
    )


def _second_mode(rng: np.random.Generator) -> Question:
    return Question(
        "A narrow-band stress gains a second, faster mode with half its RMS. Against the record's rainflow count, "
        "the narrow-band formula's damage comes out…",
        0,
        "…too high (1.6 times here): it counts every up-crossing as a cycle of the whole σ's Rayleigh, but the fast "
        "mode's crossings are mostly small ripples on the slow swing.",
        choices=("Too high", "About right", "Too low"),
        why=(
            "",
            "The narrow-band formula counts every up-crossing as a cycle of the whole σ, but the fast mode's "
            "crossings are mostly small ripples on the slow swing: it counts too much.",
            "It errs the other way: counting every fast crossing as a large cycle overcounts the damage.",
        ),
        setup=dict(stress=Stress(sigma2=10.0), tab=TAB_DAMAGE),
        predict=True,
    )


def _steep_slope(rng: np.random.Generator) -> Question:
    return Question(
        "On a steep S–N curve (slope 5 or more), which of a random stress's cycles do most of the damage?",
        0,
        "The few largest: each cycle's damage goes as S⁵, so a range twice as large does 32 times the damage (the "
        "Damage by range tab).",
        choices=(
            "The few largest",
            "The many small ones",
            "The ones near the RMS, evenly",
        ),
        why=(
            "",
            "Small cycles are many, but each does damage as S<sup>5</sup>: half the range does 1/32 of the damage.",
            "The damage per cycle grows as S<sup>5</sup>, so it's weighted hard toward the largest, rarest ranges, "
            "far above the RMS.",
        ),
        setup=dict(stress=Stress(sigma2=10.0), b=5.0, tab=TAB_DAMAGE),
        predict=True,
    )


def _short_record(rng: np.random.Generator) -> Question:
    return Question(
        "Only 20 s of the stress is recorded, on a slope of 5. What does the rainflow damage do as the record's seed "
        "changes?",
        0,
        "It scatters widely (0.67 to 1.53 times the long record's over ten seeds): a few large cycles do most of the "
        "damage, and a short record may or may not catch them. The spectral methods give one number.",
        choices=("It scatters widely", "It stays within a few percent", "It's always low", "It's always high"),
        why=(
            "",
            "A few large cycles do most of the damage, and 20 s may or may not catch them: the scatter is wide.",
            "It's low when the record misses the large cycles and high when it catches one: it scatters both ways.",
            "It's low when the record misses the large cycles and high when it catches one: it scatters both ways.",
        ),
        setup=dict(stress=Stress(sigma2=10.0), b=5.0, duration=20.0, seed=2),
        predict=True,
    )


def _damping_spec(rng: np.random.Generator) -> Question:
    base = Stress(sigma2=10.0)  # mode 1 at 20 MPa with ζ = 2 %; mode 2 at 15 Hz, 10 MPa
    zd = pick(rng, (0.04, 0.05, 0.06, 0.08))
    curve = Curve()

    def miles(zeta: float) -> float:
        return base.sigma1 * math.sqrt(base.zeta1 / zeta)

    def life(zeta: float, sigma: float) -> float:
        return 1 / dirlik_damage(Stress(base.f1, zeta, sigma, base.f2, base.zeta2, base.sigma2), curve) / DAY

    sd = round(miles(zd), 1)
    target = rounded(life(zd, sd) / 1.1, 2)
    most = rounded(1.25 * zd, 2)
    lo, hi = base.zeta1, zd
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if life(mid, miles(mid)) < target else (lo, mid)

    def goal(t: FatigueTrial):
        s = t.stress
        follows = abs(s.sigma1 / miles(s.zeta1) - 1) <= 0.015
        return (
            kept("Mode 1's frequency", s.f1, base.f1, "Hz"),
            kept("Mode 2's frequency", s.f2, base.f2, "Hz"),
            kept("Mode 2's ζ", s.zeta2, base.zeta2),
            kept("Mode 2's RMS", s.sigma2, base.sigma2, "MPa"),
            kept("The slope", t.b, curve.b),
            kept("S<sub>ref</sub>", t.s_ref, curve.s_ref, "MPa"),
            kept("N_ref", t.n_ref, curve.n_ref, "cycles"),
            Requirement(
                f"Mode 1's RMS follows its damping: 20 √(0.02/ζ₁) = {number(miles(s.zeta1))} MPa",
                f"{number(s.sigma1)} MPa",
                follows,
            ),
            at_most("Mode 1's ζ", s.zeta1, most),
            at_least("Dirlik's life", life(s.zeta1, s.sigma1), target, "days"),
        )

    return Question(
        f"A welded detail (slope 3, 80 MPa at two million cycles) sees a 2 Hz mode at 20 MPa RMS with ζ = 0.02 and a "
        f"15 Hz mode at 10 MPa. Damping added to the 2 Hz mode lowers its RMS as 1/√ζ (Miles), its peak's "
        f"area the same over a wider band. Choose its ζ, no more than {number(most)}, and set its RMS to match, so "
        f"that Dirlik's life is {number(target, 2)} days or more.",
        0,
        f"σ₁ = 20 √(0.02/ζ₁). The damage would fall as ζ<sup>−1.5</sup> for mode 1 alone, but the 15 Hz mode's "
        f"cycles don't change, so the returns diminish: ζ₁ from about {number(hi)} meets it (ζ₁ = {sig(zd, 6)} gives "
        f"σ₁ = {sig(sd, 6)} MPa and {number(life(zd, sd))} days).",
        setup=dict(stress=base, tab=TAB_DAMAGE),
        goal=goal,
        design=dict(stress=Stress(base.f1, zd, sd, base.f2, base.zeta2, base.sigma2), tab=TAB_DAMAGE),
    )


PROBLEMS = tuple(
    Problem(key, title, "fatigue_page", f"See {page_link('fatigue_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("basquin", "Cycles to failure", "sn", "The S–N curve", _basquin),
        ("miner", "Miner's sum", "miner", "Miner's rule", _miner),
        ("narrow-life", "A narrow band's life", "spectral", "Damage from the PSD", _narrow_life),
        ("rainflow", "Rainflow by hand", "rainflow", "Rainflow counting", _rainflow),
        ("overload", "A higher stress", "sn", "The S–N curve", _overload),
        ("second-mode", "Predict: a second mode", "spectral", "Damage from the PSD", _second_mode),
        ("steep-slope", "Predict: a steep curve", "sn", "The S–N curve", _steep_slope),
        ("short-record", "Predict: a short record", "record", "The record", _short_record),
        ("damping-spec", "Spec: damping for a life", "spectral", "Damage from the PSD", _damping_spec),
    )
)

TIPS = {
    "f": "<p>A resonance in the stress response: its frequency.</p>",
    "zeta": "<p>Its damping ratio: the band's width.</p>",
    "sigma": "<p>Its RMS stress (0: leave this peak out).</p>",
    "b": "<p>The S–N curve's slope: N ∝ S<sup>−b</sup>. About 3 for welded joints, 5 to 10 for smooth machined "
    "parts.</p>",
    "s_ref": "<p>The stress range the detail survives for N<sub>ref</sub> cycles (a weld detail's category).</p>",
    "n_ref": "<p>The cycles that go with S<sub>ref</sub>.</p>",
    "duration": "<p>How long a record to synthesize and count.</p>",
    "seed": "<p>The random phases' seed.</p>",
}
PSD_TIP = "<p>The stress PSD (one-sided, MPa²/Hz).</p>"
RF_TIP = (
    "<p>The three-point (ASTM) rainflow count of the record's first reversals, a step at a time: each reversal "
    "is read onto a stack; when the last range X is at least the one before it, Y, the stress has gone over Y "
    "and back, and Y is counted (a full cycle, or half when it holds the record's start). What's left at the end "
    "counts as half cycles. Red lines join a full cycle's two reversals, dashed ones a half's.</p>"
)
RECORD_TIP = "<p>The start of the synthesized record, with the reversals rainflow counts.</p>"
RANGES_TIP = (
    "<p>The record's rainflow ranges as a density (bars), Rayleigh's (narrow-band) and Dirlik's "
    "range distributions.</p>"
)
DAMAGE_TIP = "<p>Where the damage comes from: each distribution times S<sup>b</sup>, normalized, against the range.</p>"
SN_TIP = "<p>The S–N curve (log–log) and the record's largest rainflow ranges against the cycles they took.</p>"

NOTES_HTML = load_notes("fatigue", figures=fatigue_figures.FIGURES, trials=trials_html(TRIALS))


class FatiguePage(QtWidgets.QWidget):
    """Controls on the left, the PSD and the record in the center, the distributions on the right."""

    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.stress = Stress()
        self.curve = Curve()
        self.rec: Record | None = None

        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Each sets up the stress, the S–N curve and the record to show one idea from the Theory tab.</p>",
            predictions=[t.predict for t in TRIALS],
        )
        self.trials.picked.connect(self.load_trial)

        st = Form("Stress PSD")
        self.f1 = st.number("Peak 1 at:", 0.1, 1000.0, 2.0, 2, " Hz", TIPS["f"])
        self.zeta1 = st.number("its ζ:", 0.001, 0.9, 0.02, 3, "", TIPS["zeta"])
        self.sigma1 = st.number("its RMS:", 0.0, 1000.0, 20.0, 1, " MPa", TIPS["sigma"])
        self.f2 = st.number("Peak 2 at:", 0.1, 1000.0, 15.0, 2, " Hz", TIPS["f"])
        self.zeta2 = st.number("its ζ:", 0.001, 0.9, 0.02, 3, "", TIPS["zeta"])
        self.sigma2 = st.number("its RMS:", 0.0, 1000.0, 0.0, 1, " MPa", TIPS["sigma"])
        self.stress_info = note_label()
        st.row(self.stress_info)

        sn = Form("S–N curve")
        self.b = sn.number("Slope b:", 1.0, 20.0, 3.0, 1, "", TIPS["b"])
        self.s_ref = sn.number("Range S<sub>ref</sub>:", 1.0, 2000.0, 80.0, 1, " MPa", TIPS["s_ref"])
        self.n_ref = sn.number("at N<sub>ref</sub>:", 1e3, 1e9, 2e6, 0, " cycles", TIPS["n_ref"])

        rec = Form("Record")
        self.duration = rec.number("Length:", 5.0, 3600.0, 600.0, 0, " s", TIPS["duration"])
        self.seed = rec.number("Seed:", 1, 9999, 1, 0, "", TIPS["seed"])

        connect_all(
            (self.f1, self.zeta1, self.sigma1, self.f2, self.zeta2, self.sigma2, self.duration, self.seed),
            self._on_stress,
        )
        connect_all((self.b, self.s_ref, self.n_ref), self._on_curve)

        # --- center
        self.psd_plot = plot("Stress PSD", "MPa²/Hz", "Frequency", "Hz", log_y=True, height=130)
        self.psd_plot.setToolTip(PSD_TIP)
        self.psd_item = pg.PlotDataItem()
        self.psd_plot.addItem(self.psd_item)
        self.rec_plot = plot("Stress", "MPa", "Time", "s", height=150)
        self.rec_plot.setToolTip(RECORD_TIP)
        self.rec_item = pg.PlotDataItem()
        self.rev_item = pg.PlotDataItem(pen=None, symbol="o", symbolSize=5)
        for item in (self.rec_item, self.rev_item):
            self.rec_plot.addItem(item)
        self.readout = readout_label()

        # --- right
        self.ranges_plot = plot("Density (1/MPa)", None, "Stress range S", "MPa", height=200)
        self.ranges_plot.setToolTip(RANGES_TIP)
        add_legend(self.ranges_plot.getPlotItem(), offset=(-10, 10))
        self.hist_item = pg.PlotDataItem(name="record (rainflow)", stepMode="center", fillLevel=0)
        self.ray_item = pg.PlotDataItem(name="Rayleigh (narrow band)")
        self.dirlik_item = pg.PlotDataItem(name="Dirlik")
        for item in (self.hist_item, self.ray_item, self.dirlik_item):
            self.ranges_plot.addItem(item)
        self.dmg_plot = plot("Share of the damage (1/MPa)", None, "Stress range S", "MPa", height=200)
        self.dmg_plot.setToolTip(DAMAGE_TIP)
        add_legend(self.dmg_plot.getPlotItem(), offset=(-10, 10))
        self.dhist_item = pg.PlotDataItem(name="record (rainflow)", stepMode="center", fillLevel=0)
        self.dray_item = pg.PlotDataItem(name="Rayleigh (narrow band)")
        self.ddirlik_item = pg.PlotDataItem(name="Dirlik")
        for item in (self.dhist_item, self.dray_item, self.ddirlik_item):
            self.dmg_plot.addItem(item)
        self.sn_plot = plot("Stress range S", "MPa", "Cycles to failure N", None, log_x=True, log_y=True, height=200)
        self.sn_plot.setToolTip(SN_TIP)
        add_legend(self.sn_plot.getPlotItem(), offset=(-10, 10))
        self.sn_item = pg.PlotDataItem(name="S–N curve")
        self.cycles_item = pg.PlotDataItem(name="the record's cycles (count above S)")
        for item in (self.sn_item, self.cycles_item):
            self.sn_plot.addItem(item)
        self.tab_note = note_label()

        # --- right: rainflow a step at a time
        self.rf_plot = plot("Stress", "MPa", "Reversal", None, height=220)
        self.rf_plot.setToolTip(RF_TIP)
        add_legend(self.rf_plot.getPlotItem(), offset=(-10, 10))
        self.rf_path = pg.PlotDataItem()
        self.rf_full = pg.PlotDataItem(connect="finite", name="full cycles (1)")
        self.rf_half = pg.PlotDataItem(connect="finite", name="half cycles (½)")
        self.rf_last = pg.PlotDataItem()
        self.rf_points = pg.PlotDataItem(pen=None, symbol="o", symbolSize=6)
        self.rf_stack = pg.PlotDataItem(pen=None, symbol="o", symbolSize=13, name="on the stack")
        for item in (self.rf_path, self.rf_full, self.rf_half, self.rf_last, self.rf_points, self.rf_stack):
            self.rf_plot.addItem(item)
        self.rf_back = QtWidgets.QPushButton("◀ Back")
        self.rf_step = QtWidgets.QPushButton("Step ▶")
        self.rf_play = RunButton()  # the run bar's Start while the tab shows (#409 U-16)
        self.rf_play.toggled.connect(self._rf_run)
        self.rf_reset = QtWidgets.QPushButton("Start over")
        for button, slot in (
            (self.rf_back, self._rf_back),
            (self.rf_step, self._rf_forward),
            (self.rf_reset, self._rf_start_over),
        ):
            button.setToolTip(RF_TIP)
            button.clicked.connect(slot)
        self.rf_play.setToolTip(RF_TIP)
        rf_bar = QtWidgets.QWidget()
        bar = FlowLayout(rf_bar)
        bar.setContentsMargins(0, 0, 0, 0)
        for button in (self.rf_back, self.rf_step, self.rf_play, self.rf_reset):
            bar.addWidget(button)
        self.rf_note = note_label()
        self.rf_tally = readout_label()
        self.rf_timer = QtCore.QTimer(self)
        self.rf_timer.setInterval(RF_MS)
        self.rf_timer.timeout.connect(self._rf_tick)
        self.rf_p = np.zeros(0)  # the reversals counted
        self.rf_steps: list[RainflowStep] = []
        self.rf_k = 0  # steps taken

        self.notes = theory(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(column(rf_bar, self.rf_plot, self.rf_note, self.rf_tally, stretch=False), "Rainflow")
        self.tabs.addTab(column(self.ranges_plot, stretch=False), "Ranges")
        self.tabs.addTab(column(self.dmg_plot, stretch=False), "Damage by range")
        self.tabs.addTab(column(self.sn_plot, stretch=False), "S–N curve")
        self.tabs.addTab(self.notes, "Theory")
        self.tabs.currentChanged.connect(self._draw_tab)
        right = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(self.tabs, 1)
        rv.addWidget(self.tab_note)

        three_panes(
            self,
            column(self.trials, st, sn, rec),
            stack((self.psd_plot, 2), (self.rec_plot, 3), (self.readout, 0)),
            right,
        )
        self.apply_theme()
        self._on_stress()

    # ------------------------------------------------------------- inputs
    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(FatigueTrial("", "", **setup))

    def practice_state(self) -> FatigueTrial:
        """The page's settings, as a trial: what a practice spec checks."""
        return FatigueTrial(
            "",
            "",
            Stress(
                self.f1.value(),
                self.zeta1.value(),
                self.sigma1.value(),
                self.f2.value(),
                self.zeta2.value(),
                self.sigma2.value(),
            ),
            self.b.value(),
            self.duration.value(),
            int(self.seed.value()),
            self.tabs.currentIndex(),
            self.s_ref.value(),
            self.n_ref.value(),
        )

    def apply_trial(self, t: FatigueTrial) -> None:
        s = t.stress
        for box, value in (
            (self.f1, s.f1),
            (self.zeta1, s.zeta1),
            (self.sigma1, s.sigma1),
            (self.f2, s.f2),
            (self.zeta2, s.zeta2),
            (self.sigma2, s.sigma2),
            (self.b, t.b),
            (self.s_ref, t.s_ref),
            (self.n_ref, t.n_ref),
            (self.duration, t.duration),
            (self.seed, t.seed),
        ):
            set_quietly(box, value)
        if t.note:
            self.trials.show_note(t.note)
        self.tabs.setCurrentIndex(t.tab)
        self._on_stress()

    def _on_stress(self) -> None:
        self.stress = Stress(
            self.f1.value(),
            self.zeta1.value(),
            self.sigma1.value(),
            self.f2.value(),
            self.zeta2.value(),
            self.sigma2.value(),
        )
        if not self.stress.peaks():
            self.rec = None
        else:
            self.rec = record(self.stress, self.duration.value(), int(self.seed.value()))
        self._rf_load()
        self._on_curve()

    def _on_curve(self) -> None:
        self.curve = Curve(self.b.value(), self.s_ref.value(), self.n_ref.value())
        self.redraw()

    # ------------------------------------------------------------- rainflow, a step at a time
    def _rf_load(self) -> None:
        """The record's first reversals, counted from the start."""
        self._rf_stop(rest=True)
        self.rf_p = reversals(self.rec.x)[:RF_SHOW] if self.rec is not None else np.zeros(0)
        self.rf_steps = rainflow_steps(self.rf_p)
        self.rf_k = 0

    def _rf_go(self, k: int) -> None:
        self.rf_k = min(max(k, 0), len(self.rf_steps))
        self._draw_rainflow()

    def _rf_forward(self) -> None:
        self._rf_go(self.rf_k + 1)

    def _rf_back(self) -> None:
        self._rf_stop()
        self._rf_go(self.rf_k - 1)

    def _rf_start_over(self) -> None:
        self._rf_stop(rest=True)
        self._rf_go(0)

    def _rf_run(self, on: bool) -> None:
        """Start (from the first step, if it had counted them all), Pause or Resume the count."""
        if not on:
            self.rf_timer.stop()
            return
        if self.rf_k >= len(self.rf_steps):
            self.rf_k = 0
        self.rf_timer.start()
        self._rf_tick()

    def _rf_tick(self) -> None:
        self._rf_forward()
        if self.rf_k >= len(self.rf_steps):
            self._rf_stop(rest=True)  # counted to the end: Start counts again

    def _rf_stop(self, rest: bool = False) -> None:
        """The count held where it is (Resume carries on), or back at Start (`rest`)."""
        self.rf_timer.stop()
        if rest:
            self.rf_play.rest()
        else:
            self.rf_play.set_running(False)

    def transport(self) -> Transport | None:
        """The run bar plays the rainflow count while its tab shows; nothing else on the page moves."""
        if self.tabs.currentIndex() != 0:
            return None
        return Transport(self.rf_play, self.rf_reset, label="Rainflow")

    def hideEvent(self, event) -> None:
        self._rf_stop()
        super().hideEvent(event)

    def _draw_rainflow(self) -> None:
        p, steps, k = self.rf_p, self.rf_steps, self.rf_k
        idx = np.arange(1, p.size + 1)  # reversals numbered from 1
        self.rf_path.setData(idx, p)
        self.rf_points.setData(idx, p)
        done = steps[:k]
        lines: dict[float, tuple[list[float], list[float]]] = {1.0: ([], []), 0.5: ([], [])}
        for st in done:
            if st.count:
                xs, ys = lines[st.count]
                xs += [st.pair[0] + 1, st.pair[1] + 1, np.nan]
                ys += [p[st.pair[0]], p[st.pair[1]], np.nan]
        self.rf_full.setData(*lines[1.0])
        self.rf_half.setData(*lines[0.5])
        now = done[-1] if done else None
        stack = list(now.stack) if now else []
        self.rf_stack.setData(np.array(stack, dtype=float) + 1, p[stack])
        if now and now.count:
            self.rf_last.setData([now.pair[0] + 1, now.pair[1] + 1], [p[now.pair[0]], p[now.pair[1]]])
        else:
            self.rf_last.setData([], [])
        self.rf_plot.setXRange(0.5, max(p.size, 2) + 0.5, padding=0)
        self.rf_back.setEnabled(k > 0)
        self.rf_step.setEnabled(k < len(steps))
        self.rf_note.setText(self._rf_text(now, k == len(steps)))
        full = sum(1 for st in done if st.count == 1.0)
        half = sum(1 for st in done if st.count == 0.5)
        counted = sorted((st.range for st in done if st.count), reverse=True)
        shown = ", ".join(f"{sig(r)}" for r in counted[:8]) + (" …" if len(counted) > 8 else "")
        self.rf_tally.setText(
            f"Step {k} of {len(steps)}. Counted: {full} full and {half} half cycles"
            + (f": ranges {shown} MPa." if counted else ".")
        )

    def _rf_text(self, st: RainflowStep | None, end: bool) -> str:
        p = self.rf_p
        if st is None:
            return (
                f"The record's first {p.size} reversals (its peaks and valleys). Step through the three-point count: "
                "each reversal goes on a stack, and the last three on it are compared."
            )
        stack = ", ".join(str(i + 1) for i in st.stack)
        if st.read >= 0:
            text = f"Read reversal {st.read + 1} ({sig(p[st.read])} MPa). Stack: {stack}."
            if math.isfinite(st.X):
                text += (
                    f" X = {sig(st.X)} (the last two) is less than Y = {sig(st.Y)} (the two before): nothing closes yet."
                    if st.X < st.Y
                    else f" X = {sig(st.X)} ≥ Y = {sig(st.Y)}: the range Y has been passed, so it closes."
                )
            return text
        a, b = st.pair[0] + 1, st.pair[1] + 1
        if math.isnan(st.X):
            return (
                f"The end of the record: what's left on the stack counts as half cycles, one between each pair. "
                f"Reversals {a} to {b}: {sig(st.range)} MPa, ½." + (" Done." if end else "")
            )
        if st.count == 0.5:
            return (
                f"Y ({sig(st.range)} MPa, reversals {a} to {b}) starts at the first reversal: half a cycle, ½, and the "
                f"first one leaves the stack. Stack: {stack}."
            )
        return (
            f"Y ({sig(st.range)} MPa, reversals {a} to {b}) is a full cycle, counted 1: the stress went from {a} to "
            f"{b} and back past it. Both leave the stack. Stack: {stack}."
        )

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.psd_item.setPen(pg.mkPen(c.mass[0], width=2))
        self.rec_item.setPen(pg.mkPen(c.mass[0], width=1.2))
        self.rev_item.setSymbolBrush(pg.mkBrush(c.force))
        self.rev_item.setSymbolPen(None)
        for hist in (self.hist_item, self.dhist_item):
            hist.setPen(pg.mkPen(c.grey, width=1))
            hist.setBrush(pg.mkBrush(c.band_shade))
        for item, color in (
            (self.ray_item, c.mass[1]),
            (self.dray_item, c.mass[1]),
            (self.dirlik_item, c.mass[2]),
            (self.ddirlik_item, c.mass[2]),
        ):
            item.setPen(pg.mkPen(color, width=2))
        self.sn_item.setPen(pg.mkPen(c.strong, width=2))
        self.cycles_item.setPen(pg.mkPen(c.force, width=2))
        self.rf_path.setPen(pg.mkPen(c.faint, width=1.5))
        self.rf_full.setPen(pg.mkPen(c.force, width=3))
        self.rf_half.setPen(pg.mkPen(c.mass[1], width=3, style=QtCore.Qt.PenStyle.DashLine))
        self.rf_last.setPen(pg.mkPen(c.strong, width=5))
        self.rf_points.setSymbolBrush(pg.mkBrush(c.mass[0]))
        self.rf_points.setSymbolPen(None)
        self.rf_stack.setSymbolBrush(None)
        self.rf_stack.setSymbolPen(pg.mkPen(c.strong, width=2))
        if hasattr(self, "notes"):
            self.redraw()

    def redraw(self) -> None:
        self._draw_main()
        self._draw_tab()
        settle_plots(self)

    def _draw_main(self) -> None:
        s, rec = self.stress, self.rec
        if rec is None:
            for item in (self.psd_item, self.rec_item, self.rev_item):
                item.setData([], [])
            self.readout.setText("Give a peak an RMS stress.")
            self.stress_info.setText("")
            return
        f = s.grid()
        G = s.psd(f)
        keep = G > G.max() * 1e-8
        self.psd_item.setData(f[keep], G[keep])
        r = rates(s)
        self.stress_info.setText(
            f"σ = {sig(r.sigma)} MPa; {sig(r.nu0)} up-crossings and {sig(r.nup)} peaks a second; α<sub>i</sub> = {r.alpha2:.2f}."
        )
        span = min(SHOWN / min(p[0] for p in s.peaks()), rec.duration)
        n = int(np.searchsorted(rec.t, span))
        t, x = rec.t[:n], rec.x[:n]
        self.rec_item.setData(t, x)
        d = np.diff(x)
        idx = np.nonzero(d[:-1] * d[1:] < 0)[0] + 1
        self.rev_item.setData(t[idx], x[idx])
        self.rec_plot.setXRange(0.0, span, padding=0)

        c = self.curve
        nb, dk, rf = narrow_band_damage(s, c), dirlik_damage(s, c), rec.damage_rate(c)
        cycles = float(np.sum(rec.counts))
        self.readout.setText(
            f"Record: {sig(rec.duration, 4)} s, {len(reversals(rec.x))} reversals, {sig(cycles, 4)} rainflow cycles. "
            f"Damage a second, and the life: rainflow {sig(rf)} ({life_text(rf)}); narrow band {sig(nb)} "
            f"({life_text(nb)}, {nb / rf:.2f} × rainflow); Dirlik {sig(dk)} ({life_text(dk)}, {dk / rf:.2f} × "
            "rainflow)."
        )

    @coalesce.coalesced
    def _draw_tab(self) -> None:
        rec, s, c = self.rec, self.stress, self.curve
        i = self.tabs.currentIndex()
        if rec is None or i > TAB_SN:
            return
        if i == TAB_RAINFLOW:
            self._draw_rainflow()
            self.tab_note.setText("")
            return
        sigma = rates(s).sigma
        top = max(float(rec.ranges.max()), 6 * sigma)
        S = np.linspace(0.0, top, 600)
        edges = np.linspace(0.0, top, BINS + 1)
        counts, _ = np.histogram(rec.ranges, edges, weights=rec.counts)
        width = edges[1] - edges[0]
        total = float(np.sum(rec.counts))
        if i == TAB_RANGES:
            self.hist_item.setData(edges, counts / (total * width))
            self.ray_item.setData(S, rayleigh_range_pdf(s, S))
            self.dirlik_item.setData(S, dirlik_range_pdf(s, S))
            self.ranges_plot.setXRange(0.0, top, padding=0)
            self.tab_note.setText(
                "Rayleigh's ranges are one hump at 2σ√2 (the narrow-band assumption); the "
                "record's and Dirlik's have small ranges too, from the ripples."
            )
        elif i == TAB_DAMAGE:
            b = c.b
            mids = 0.5 * (edges[1:] + edges[:-1])
            share = counts * mids**b
            self.dhist_item.setData(edges, share / (np.sum(share) * width) if share.sum() else share)
            for item, pdf in ((self.dray_item, rayleigh_range_pdf(s, S)), (self.ddirlik_item, dirlik_range_pdf(s, S))):
                w = pdf * S**b
                item.setData(S, w / np.trapezoid(w, S))
            self.dmg_plot.setXRange(0.0, top, padding=0)
            biggest = np.sort(rec.ranges[rec.ranges > 0] ** b * rec.counts[rec.ranges > 0])[::-1]
            tenth = max(1, round(0.1 * len(biggest)))
            self.tab_note.setText(
                f"With b = {sig(b)}, the largest tenth of the record's cycles do "
                f"{100 * biggest[:tenth].sum() / biggest.sum():.0f} % of its damage."
            )
        else:
            N = np.logspace(3, 10, 50)
            self.sn_item.setData(N, c.s_ref * (N / c.n_ref) ** (-1 / c.b))
            order = np.argsort(rec.ranges)[::-1]
            above = np.cumsum(rec.counts[order])
            keep = rec.ranges[order] > 0
            # cycles at or above each range, scaled to the life
            life = 1.0 / rec.damage_rate(c) if rec.damage_rate(c) > 0 else rec.duration
            self.cycles_item.setData(above[keep] * life / rec.duration, rec.ranges[order][keep])
            high = float(np.log10(rec.ranges.max()))
            self.sn_plot.setXRange(3, 10, padding=0)
            self.sn_plot.setYRange(
                high - 1.5, max(high, float(np.log10(c.s_ref * (1e3 / c.n_ref) ** (-1 / c.b)))) + 0.1, padding=0
            )
            self.tab_note.setText(
                "Red: how many cycles at or above each range the record would put in over its "
                "whole life (its spectrum of ranges). Where it crosses the S–N curve tells which "
                "ranges matter."
            )
