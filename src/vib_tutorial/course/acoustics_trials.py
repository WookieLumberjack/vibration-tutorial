"""The Vibro-acoustics page's Things to try, practice problems, tips and notes (no Qt).

Its trials and problems share the page's state, `view_models/acoustics.AcousticsState`: a trial sets the drive and
the panel and starts the run; a problem's setup does the same at rest. The numbers each trial's note quotes are
the panel's steady response (what its point lands on, within the dwell's 0.4 %) and the core's formulas;
`tests/test_acoustics_view.py` checks them.

Working on it: `tests/test_practice.py` checks every problem over 50 seeds; `tests/numbers/test_numbers_vibroacoustics.py`
the notes' numbers.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.beams_plates import TWO_PI, Material, Plate
from ..core.practice import Prediction, Problem, Question, Requirement, at_least, kept, number, pick, rounded
from ..core.radiation import AIR, critical_frequency, low_frequency_efficiency, mass_law, transmission_loss
from ..core.sea import group_speed
from ..view_models.acoustics import TAB_SEA, TAB_TRANSMISSION, AcousticsState, panel
from ..view_models.live_acoustics import MATERIALS, Kind
from ..view_models.text import number as sig
from . import acoustics_figures
from .links import load_notes, page_link
from .trials_text import trials_html

OPENING = AcousticsState("", "")
SOUND = Kind.SOUND

TRIALS = (
    AcousticsState(
        "A shaker on a steel panel",
        "A steel panel 600 × 400 mm, 3 mm thick, set in a wall, shaken by 1 N at a point and stepped through the "
        "third octaves from 100 Hz to 8 kHz, a point landing at each once the start-up has died away. <then>Its bending "
        "waves are slower than sound below the critical frequency, <m>f<sub>c</sub></m> = 3.99 kHz: their sound "
        "cancels over the panel and only its edges and corners radiate, so <m>σ</m> stays far below 1, scattered "
        "about Maidanik's band average. Above <m>f<sub>c</sub></m> the whole panel radiates, <m>σ</m> on the "
        "infinite plate's <m>1/√(1 − f<sub>c</sub>/f)</m>.",
        sweep=True,
        speed=200.0,
    ),
    AcousticsState(
        "A corner mode",
        "At 66.6 Hz, the panel's first mode, (1, 1): <then>sound's wavelength, 5.2 m, dwarfs the panel, which pumps the "
        "air in phase like a small piston. Most of what it pushes out sloshes round its edges into the wall's other "
        "side and back: <m>σ</m> = 0.0369, as Wallace's integral gives for the mode alone. In the slice the "
        "pressure is largest at the panel and falls off within a panel's length.",
        freq=66.6,
        at_x=0.5,
        at_y=0.5,
    ),
    AcousticsState(
        "Above coincidence",
        "At 6.3 kHz, above <m>f<sub>c</sub></m>: the bending wave now outruns sound, and its trace along the "
        "panel sends sound off at <m>sin θ = k/k<sub>b</sub> = √(f<sub>c</sub>/f)</m>, 52.7° from the normal: "
        "two beams in the slice, one for each way the panel's standing waves run. <m>σ</m> = 1.66, the infinite plate's 1.65: from here on, nothing cancels.",
        freq=6300.0,
        predict=Prediction(
            "Above the critical frequency, which way does the sound leave the panel?",
            ("Straight out, along the normal", "At an angle from the normal", "Along the wall"),
            1,
            why=(
                "Straight out is a piston's, a panel far smaller than the wavelength. Here the bending wave's "
                "trace along the panel sets the angle: sin θ = k/k<sub>b</sub>.",
                "",
                "Along the wall would take k = k<sub>b</sub>, just at f<sub>c</sub>; above it k/k<sub>b</sub> < 1 "
                "and the beam leans out from the wall.",
            ),
        ),
    ),
    AcousticsState(
        "The radiated share, band by band",
        "The SEA tab, the shaker stepped through the bands. What the panel radiates takes a share of its energy "
        "each cycle, the radiation's own loss factor <m>η<sub>rad</sub> = W/ωE</m>: at 1 kHz Maidanik's average "
        "gives <m>ρcσ/ωm″</m> = 0.000152, a 66th of the steel's <m>η</m> = 0.01. So of the power the shaker puts "
        "in only <m>η<sub>rad</sub>/(η + η<sub>rad</sub>)</m> comes out as sound (2.1 % at 1 kHz). A single "
        "frequency's input scatters about the infinite plate's <m>F<sup>2</sup>/16√(Dρh)</m> = 565 µW, high at a "
        "resonance and low between: SEA's band averages.",
        sweep=True,
        tab=TAB_SEA,
        speed=200.0,
        predict=Prediction(
            "Below the critical frequency, how much of the power the shaker puts in comes out as sound?",
            ("Most of it", "About half", "A few percent or less"),
            2,
            ordered=True,
            why=(
                "Sound takes only η<sub>rad</sub>/(η + η<sub>rad</sub>) of it, and η<sub>rad</sub> is far below "
                "the steel's own η below f<sub>c</sub>.",
                "That would take η<sub>rad</sub> = η. Below f<sub>c</sub> it's tens of times smaller: the damping "
                "takes almost all of it.",
                "",
            ),
        ),
    ),
    AcousticsState(
        "The mass law",
        "Sound from the next room, straight on, the panel stepped through the bands (Transmission tab). Below "
        "<m>f<sub>c</sub></m> its mass holds the sound back: <m>TL = 10 log[1 + (ωm″/2ρc)<sup>2</sup>]</m>, "
        "45.0 dB at 1 kHz for 23.6 kg/m² and 51.0 dB at 2 kHz, the panel's 45.9 and 51.3 dB. At the lowest "
        "frequencies the small panel's stiffness holds it above the law, and near and above "
        "<m>f<sub>c</sub></m> its resonances let more through.",
        kind=SOUND,
        sweep=True,
        tab=TAB_TRANSMISSION,
        speed=200.0,
        predict=Prediction(
            "Below coincidence, how much does each doubling of the frequency add to the transmission loss?",
            ("Nothing: the panel's stiffness sets it", "3 dB", "6 dB", "12 dB"),
            2,
            why=(
                "Below coincidence (and above its first modes) a panel's inertia holds the sound back: TL ≈ "
                "20 log(ωm″/2ρc).",
                "That's 10 log 2, as for a power. TL goes as (ωm″/2ρc)², 20 log f: 6 dB.",
                "",
                "That would take four times the frequency: 20 log 2 = 6 dB for twice.",
            ),
        ),
    ),
    AcousticsState(
        "Coincidence at an angle",
        "Sound at 60° from the normal, at <m>f<sub>c</sub>/sin<sup>2</sup>θ</m> = 5.32 kHz: its trace along "
        "the panel moves at <m>c/sin θ</m>, just the speed of the panel's free bending wave there. The wave "
        "the sound forces is one the panel would carry anyway, and it passes the sound on: TL = 20.5 dB, "
        "against the mass law's 59.5 dB.",
        kind=SOUND,
        angle=60.0,
        freq=5317.0,
        tab=TAB_TRANSMISSION,
        predict=Prediction(
            "Sound at 60° and 5.32 kHz, where its trace matches the panel's bending wave. Against the mass law, "
            "its transmission loss is…",
            ("Much lower", "About the same", "Higher"),
            0,
            ordered=True,
            why=(
                "",
                "The mass law is the panel's inertia alone. At coincidence its stiffness cancels its inertia for "
                "this wave, and only the damping is left to hold the sound back.",
                "Coincidence lets the sound through: the forced wave is one the panel carries freely.",
            ),
        ),
    ),
    AcousticsState(
        "A glass pane",
        "The panel in glass, 10 mm thick, shaken and stepped through the bands. <then>Its bending waves catch sound up at "
        "1.20 kHz, against the 3 mm steel's 3.99 kHz: thicker, it's stiffer for its mass. <m>σ</m> reaches 1 from "
        "there, in the middle of speech, where the steel's is still well below 1, and a window's insulation dips "
        "there too.",
        thickness=10.0,
        material="Glass",
        sweep=True,
        speed=200.0,
    ),
    AcousticsState(
        "Damping at coincidence",
        "The steel's loss factor raised tenfold, to 0.1 (a damping layer), the sound at 60° and 5.32 kHz again: "
        "only the damping held the sound back there, and the TL rises from 20.5 to 36.8 dB. At 2 kHz, below "
        "coincidence, it hardly moves (43.0 to 43.3 dB): the mass holds the sound back there.",
        kind=SOUND,
        angle=60.0,
        freq=5317.0,
        loss=0.1,
        tab=TAB_TRANSMISSION,
        predict=Prediction(
            "Ten times the damping, the sound at coincidence. The transmission loss…",
            ("Hardly changes", "Rises a few dB", "Rises by well over 10 dB"),
            2,
            ordered=True,
            why=(
                "Below coincidence it hardly changes; at coincidence the damping is all that holds the sound back.",
                "At coincidence τ goes as 1/η², about 20 dB for ten times the damping: the panel's is 16 dB.",
                "",
            ),
        ),
    ),
)

# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.
CHOICES = (
    ("steel", "Steel", "E = 210 GPa, ν = 0.3, ρ = 7850 kg/m³"),
    ("aluminum", "Aluminum", "E = 70 GPa, ν = 0.33, ρ = 2700 kg/m³"),
    ("glass", "Glass", "E = 70 GPa, ν = 0.22, ρ = 2500 kg/m³"),
)
STEEL = MATERIALS["Steel"]
GLASS: Material = MATERIALS["Glass"]


def _critical(rng: np.random.Generator) -> Question:
    name, key, text = CHOICES[int(rng.integers(len(CHOICES)))]
    h = pick(rng, (1, 2, 3, 4, 6, 8, 10))
    plate = Plate(0.6, 0.4, h / 1000, MATERIALS[key])
    fc = critical_frequency(plate)
    return Question(
        f"A {name} panel ({text}) {sig(h, 6)} mm thick, in air (c = 343 m/s). At what frequency do its bending waves "
        "travel at the speed of sound?",
        fc,
        f"D = Eh³/12(1 − ν²) = {number(plate.rigidity)} N·m and ρh = {number(plate.surface_mass)} kg/m², so "
        f"f<sub>c</sub> = (c²/2π)√(ρh/D) = (343²/2π) × {number(1 / plate.scale)} = {number(fc)} Hz.",
        unit="Hz",
        setup=dict(thickness=float(h), material=key),
    )


def _mass_law(rng: np.random.Generator) -> Question:
    h = pick(rng, (1, 2, 3, 5))
    f = pick(rng, (125, 250, 500, 1000))
    plate = Plate(0.6, 0.4, h / 1000, STEEL)
    tl = float(mass_law(plate, f))
    x = TWO_PI * f * plate.surface_mass / (2 * AIR.impedance)
    return Question(
        f"A steel sheet {sig(h, 6)} mm thick (ρ = 7850 kg/m³) between two rooms of air (ρc = {number(AIR.impedance)} "
        f"rayl). By the mass law, what is its transmission loss at normal incidence at {sig(f, 6)} Hz?",
        tl,
        f"m″ = ρh = {number(plate.surface_mass)} kg/m², ωm″/2ρc = {number(x)}, and TL = 10 log(1 + {number(x)}²) "
        f"= {number(tl)} dB.",
        unit="dB",
        tolerance=0.01,
        setup=dict(thickness=float(h), kind=SOUND, freq=float(f), tab=TAB_TRANSMISSION),
    )


def _radiated(rng: np.random.Generator) -> Question:
    a, b = pick(rng, (0.5, 0.6, 1)), pick(rng, (0.4, 0.5))
    v = pick(rng, (0.5, 1, 2, 5))  # mm/s rms
    sigma = pick(rng, (0.01, 0.05, 0.2, 1))
    w = AIR.impedance * a * b * sigma * (v / 1000) ** 2
    return Question(
        f"A panel {sig(a, 6)} × {sig(b, 6)} m vibrates at {sig(v, 6)} mm/s rms, averaged over it, with a radiation "
        f"efficiency of {sig(sigma, 6)}. What sound power does it radiate into air (ρc = {number(AIR.impedance)} "
        "rayl)?",
        w * 1e6,
        f"W = ρc S σ ⟨v²⟩ = {number(AIR.impedance)} × {number(a * b)} × {sig(sigma, 6)} × ({sig(v, 6)} × 10⁻³)² = "
        f"{number(w)} W, {number(w * 1e6)} µW.",
        unit="µW",
    )


def _corner(rng: np.random.Generator) -> Question:
    a, b = pick(rng, (0.5, 0.6, 1)), pick(rng, (0.4, 0.5))
    m, n = ((1, 1), (1, 3), (3, 1))[int(rng.integers(3))]
    f = pick(rng, (20, 30, 40))
    plate = Plate(a, b, 0.010, STEEL)
    sigma = float(low_frequency_efficiency(plate, m, n, f))
    k = TWO_PI * f / AIR.c
    return Question(
        f"A baffled steel panel {sig(a, 6)} × {sig(b, 6)} m, 10 mm thick, vibrates in its mode ({m}, {n}) at "
        f"{sig(f, 6)} Hz, well below the mode's own resonance. From the low-frequency limit for odd m and n, what "
        "is its radiation efficiency, in thousandths (σ × 1000)?",
        1000 * sigma,
        f"k = ω/c = 2π × {sig(f, 6)}/343 = {number(k)} rad/m, and σ<sub>mn</sub> ≈ 32k²ab/π⁵m²n² = 32 × "
        f"{number(k * k)} × {number(a * b)}/(π⁵ × {m * m * n * n}) = {number(sigma)}, {number(1000 * sigma)} "
        "thousandths: the panel pumps air like a small piston, and most of it sloshes round its edge.",
        unit="× 10⁻³",
    )


def _thicker(rng: np.random.Generator) -> Question:
    return Question(
        "A panel is made twice as thick, the same material. What happens to its critical frequency?",
        1,
        "It halves: f<sub>c</sub> = (c²/2π)√(ρh/D), and √(ρh/D) ∝ √(h/h³) = 1/h. A thicker panel's bending waves "
        "travel faster, so they catch up with sound at a lower frequency.",
        choices=("It doubles", "It halves", "It stays the same", "It falls by √8"),
        why=(
            "f<sub>c</sub> goes as √(ρh/D) ∝ 1/h: a thicker panel's bending waves are faster, and catch sound up at "
            "a lower frequency.",
            "",
            "The bending stiffness D grows as h³ against the mass ρh's h, so f<sub>c</sub> ∝ √(ρh/D) ∝ 1/h moves.",
            "D grows 8 times, but the mass per area doubles too: √(ρh/D) falls by √(8/2) = 2.",
        ),
        setup=dict(thickness=6.0, sweep=True),
        predict=True,
    )


def _double_mass(rng: np.random.Generator) -> Question:
    return Question(
        "Below coincidence, how much does doubling a panel's mass per area add to its transmission loss?",
        0,
        "6 dB: the mass law's TL ≈ 20 log(ωm″/2ρc), and 20 log 2 = 6.0 dB. (Doubling the thickness doubles the "
        "mass but also halves f<sub>c</sub>, bringing the dip down.)",
        choices=("6 dB", "3 dB", "12 dB", "Nothing: it's set by stiffness"),
        why=(
            "",
            "3 dB is twice the power; the mass law's TL goes as 20 log m″, and 20 log 2 = 6 dB.",
            "12 dB is four times the mass: the mass law gives 20 log 2 = 6 dB for twice.",
            "Below coincidence a panel is mass-controlled: its stiffness matters near f<sub>c</sub> and its first "
            "modes, not here.",
        ),
        setup=dict(thickness=6.0, kind=SOUND, freq=1000.0, tab=TAB_TRANSMISSION),
        predict=True,
    )


def _even_mode(rng: np.random.Generator) -> Question:
    return Question(
        "At a low frequency, which of a baffled panel's modes radiates best: (1, 1), (2, 1) or (2, 2)?",
        0,
        "(1, 1): the whole panel moves in phase, a piston. In (2, 1) the halves push and pull, and their sound "
        "cancels to a dipole's; in (2, 2), to a quadrupole's. Each even index costs two more powers of k.",
        choices=("(1, 1)", "(2, 1)", "(2, 2)", "All the same"),
        why=(
            "",
            "In (2, 1) the halves push and pull, and at a low frequency their sound cancels to a dipole's.",
            "In (2, 2) the four quarters cancel to a quadrupole's, the weakest of the three at a low frequency.",
            "At a low frequency the panel is small against the wavelength, and parts moving in antiphase cancel: "
            "the in-phase (1, 1) radiates best.",
        ),
        setup=dict(freq=66.6, at_x=0.5, at_y=0.5),
        predict=True,
    )


def _window_spec(rng: np.random.Generator) -> Question:
    f = pick(rng, (250, 500))
    h = pick(rng, (5, 6, 8))  # mm: the design
    plate = Plate(1.2, 1.0, h / 1000, GLASS)
    tl = float(transmission_loss(plate, 0.01, f)[0])
    fc = critical_frequency(plate)
    need_tl = rounded(tl - 1.5, 2)
    need_fc = rounded(fc / 1.25, 2)

    def goal(s: AcousticsState) -> tuple[Requirement, ...]:
        p = panel(s).plate
        return (
            Requirement("Glass", s.material, s.material == "Glass"),
            kept("Loss factor η", s.loss, 0.01),
            at_least(f"TL at {sig(f, 6)} Hz", float(transmission_loss(p, s.loss, f)[0]), need_tl, "dB"),
            at_least("Critical frequency", critical_frequency(p), need_fc, "Hz"),
        )

    return Question(
        f"A window of single glass (η = 0.01) must give at least {number(need_tl, 2)} dB at {sig(f, 6)} Hz "
        f"(field incidence, sound from every angle), and keep its coincidence dip above {number(need_fc, 2)} Hz. "
        "Choose the thickness.",
        0,
        f"The TL below coincidence grows 6 dB per doubling of the thickness (the mass law), while f<sub>c</sub> "
        f"falls in proportion to 1/h: a window between the two. {sig(h, 6)} mm gives {number(tl)} dB and "
        f"f<sub>c</sub> = {number(fc)} Hz.",
        setup=dict(thickness=3.0, material="Glass", kind=SOUND, freq=float(f), tab=TAB_TRANSMISSION),
        goal=goal,
        design=dict(thickness=float(h), material="Glass", kind=SOUND, freq=float(f), tab=TAB_TRANSMISSION),
    )


def _clf(rng: np.random.Generator) -> Question:
    h = pick(rng, (2, 3, 4))
    f = pick(rng, (250, 500, 1000, 2000))
    length = pick(rng, (0.4, 0.5, 1))
    a, b = pick(rng, (0.6, 1, 1.5)), pick(rng, (0.4, 0.5, 1))
    tau = pick(rng, (0.1, 0.2, 0.3))
    cg = rounded(float(group_speed(Plate(a, b, h / 1000, STEEL), f)), 3)
    eta = cg * length * tau / (math.pi * TWO_PI * f * a * b)
    return Question(
        f"Bending waves on a steel plate {sig(a, 6)} × {sig(b, 6)} m carry energy at c<sub>g</sub> = {number(cg, 3)} "
        f"m/s at {sig(f, 6)} Hz. A corner {sig(length, 6)} m long lets τ̄ = {sig(tau, 6)} of the diffuse field's "
        "energy arriving at it through. What is the coupling loss factor across it, in thousandths?",
        1000 * eta,
        f"η₁₂ = c<sub>g</sub>Lτ̄/πωS = {number(cg, 3)} × {sig(length, 6)} × {sig(tau, 6)} / (π × 2π × {sig(f, 6)} × "
        f"{number(a * b)}) = {number(eta)}, {number(1000 * eta)} thousandths.",
        unit="× 10⁻³",
        setup=dict(tab=TAB_SEA),
    )


def _reciprocity(rng: np.random.Generator) -> Question:
    n1 = pick(rng, (0.025, 0.05, 0.1))
    n2 = pick(rng, (0.02, 0.04, 0.08, 0.2))
    eta12 = pick(rng, (2, 5, 8)) / 1000
    eta21 = n1 * eta12 / n2
    return Question(
        f"Subsystem 1 has {sig(n1, 6)} modes per hertz, subsystem 2 {sig(n2, 6)}, and the coupling loss factor from 1 "
        f"to 2 is η₁₂ = {number(eta12)}. What is η₂₁, in thousandths?",
        1000 * eta21,
        f"Reciprocity, n₁η₁₂ = n₂η₂₁: η₂₁ = {sig(n1, 6)} × {number(eta12)}/{sig(n2, 6)} = {number(eta21)}, "
        f"{number(1000 * eta21)} thousandths. The subsystem with fewer modes hands each of its energy on faster.",
        unit="× 10⁻³",
    )


def _two_plates(rng: np.random.Generator) -> Question:
    eta12 = pick(rng, (2, 4, 8)) / 1000
    eta21 = pick(rng, (3, 6, 10)) / 1000
    eta2 = pick(rng, (1, 5, 10, 50)) / 1000
    ratio = eta12 / (eta2 + eta21)
    return Question(
        f"Plate 1 is driven; plate 2 is coupled only to it, with η₁₂ = {number(eta12)}, η₂₁ = {number(eta21)}, and "
        f"its own loss factor η₂ = {number(eta2)}. What is the ratio of their energies, E₂/E₁?",
        ratio,
        f"Plate 2's balance: what it gets, ωη₁₂E₁, it loses or sends back, ω(η₂ + η₂₁)E₂. So E₂/E₁ = "
        f"η₁₂/(η₂ + η₂₁) = {number(eta12)}/{number(eta2 + eta21)} = {number(ratio)}.",
        setup=dict(tab=TAB_SEA),
    )


def _leak(rng: np.random.Generator) -> Question:
    eta = pick(rng, (0.005, 0.01, 0.02, 0.05))
    eta_rad = pick(rng, (1, 2, 5)) / 10_000
    share = eta_rad / (eta + eta_rad)
    return Question(
        f"A panel's own loss factor is {sig(eta, 6)}, and its radiation's loss factor {number(eta_rad)}. What "
        "share of the power a shaker puts in comes out as sound, in percent?",
        100 * share,
        f"Steady, the power in leaves by the damping, ωηE, and as sound, ωη<sub>rad</sub>E: the sound's share is "
        f"η<sub>rad</sub>/(η + η<sub>rad</sub>) = {number(eta_rad)}/{number(eta + eta_rad)} = {number(share)}, "
        f"{number(100 * share)} %.",
        unit="%",
        setup=dict(loss=float(eta), tab=TAB_SEA),
    )


PROBLEMS = tuple(
    Problem(key, title, "acoustics_page", f"See {page_link('acoustics_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("critical", "The critical frequency", "coincidence", "Coincidence", _critical),
        ("mass-law", "The mass law", "transmission", "Between two rooms", _mass_law),
        ("radiated", "Radiated power", "efficiency", "Radiation efficiency", _radiated),
        ("corner", "A mode far below resonance", "modes", "A mode's radiation", _corner),
        ("leak", "Sound's share of the power", "driven", "A point-driven panel", _leak),
        ("thicker-fc", "Predict: a thicker panel", "coincidence", "Coincidence", _thicker),
        ("double-mass", "Predict: twice the mass", "transmission", "Between two rooms", _double_mass),
        ("even-mode", "Predict: which mode radiates", "modes", "A mode's radiation", _even_mode),
        ("window-spec", "Spec: a window's glass", "transmission", "Between two rooms", _window_spec),
        ("clf", "A coupling loss factor", "junction", "Plates at a corner", _clf),
        ("reciprocity", "Reciprocity", "sea", "Statistical energy analysis", _reciprocity),
        ("two-plates", "Two plates' energies", "sea", "Statistical energy analysis", _two_plates),
    )
)

TIPS = {
    "kind": "<p>What drives the panel: a shaker pushing at a point (1 N), or sound from the room behind (a plane "
    "wave of 1 Pa) at an angle.</p>",
    "freq": "<p>The drive's frequency. Each change starts a new measurement; a point lands once the start-up has "
    "died away.</p>",
    "angle": "<p>The sound's angle from the panel's normal, in the plane along its long side.</p>",
    "at": "<p>Where the shaker pushes, as a fraction of each side (drag the + on the panel).</p>",
    "sweep": "<p>Step the drive through the third octaves from 100 Hz to 8 kHz, dwelling at each until its point "
    "lands.</p>",
    "thickness": "<p>The panel's thickness h: its mass ρh and its bending stiffness D ∝ h³.</p>",
    "material": "<p>Steel, aluminum or glass: each with its E, ν and ρ.</p>",
    "loss": "<p>The panel's loss factor η (each mode's damping ratio η/2): 0.001 to 0.01 for bare metal or "
    "glass, 0.1 or more with a damping layer.</p>",
}
PANEL_TIP = (
    "<p>The panel from the room, its deflection in color, live; the + is the shaker (drag it). Displacements are "
    "scaled to fit.</p>"
)
SLICE_TIP = (
    "<p>A slice across the panel's middle, out into the room: the panel's section moving (exaggerated), and the "
    "sound pressure that landed with the last point, at the drive's phase now (red pushing, blue pulling). Under "
    "sound, the arrow is the incoming wave's way, from the room behind.</p>"
)
FORCES_TIP = (
    "<p>The forces on the whole panel along its normal: the drive (the shaker's push, or the sound's), what the "
    "edges hold it with, and the damping's. Their sum is the panel's mass times its mean acceleration.</p>"
)
TRACE_TIP = (
    "<p>The velocity a point is measured by (at the shaker, or the panel's mean under sound), its amplitude each "
    "drive period, settling after each change (ticks). The dashed line is when a point may land.</p>"
)
SIGMA_TIP = (
    "<p>The radiation efficiency σ = W/ρcS⟨v²⟩ the points landed (filled: what's set now), against Maidanik's band "
    "average and the infinite plate's 1/√(1 − f<sub>c</sub>/f) above f<sub>c</sub>.</p>"
)
WAVES_TIP = (
    "<p>Wavenumbers against frequency: the panel's bending wave k<sub>b</sub> ∝ √f and sound's k = ω/c ∝ f, "
    "crossing at the critical frequency. The line is the drive's frequency.</p>"
)
TL_TIP = (
    "<p>The transmission loss 10 log(W<sub>in</sub>/W) the points landed under sound (filled: this angle), against "
    "the mass law at normal incidence, the infinite panel at this angle, and field incidence (every angle to "
    "78°). The faint line is this angle's coincidence, f<sub>c</sub>/sin²θ.</p>"
)
ETA_TIP = (
    "<p>The radiation's loss factor η<sub>rad</sub> = W/ωE the points landed, against ρcσ/ωm″ with Maidanik's σ, "
    "and the panel's own η: what each takes of its energy a radian.</p>"
)
POWER_TIP = (
    "<p>The shaker's power in and the sound power out at each point, against SEA's band averages: the infinite "
    "plate's input F²/16√(Dρh), and the share η<sub>rad</sub>/(η + η<sub>rad</sub>) of it radiated.</p>"
)

NOTES_HTML = load_notes("vibroacoustics", figures=acoustics_figures.FIGURES, trials=trials_html(TRIALS))
