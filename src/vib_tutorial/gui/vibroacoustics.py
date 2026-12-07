"""Vibro-acoustics & SEA page: how a vibrating panel makes sound, and how much of it gets through.

Left: the panel (a simply supported rectangle in a baffle, from Continuous systems), its material and loss factor, the
mode to look at and where a point force drives it. Center: the mode's shape with the drive point, and the
wavenumbers: the bending wave's k_b against sound's k = ω/c, crossing at the critical frequency, with the mode's own
k_x and k_y. Right: the radiation efficiency (the mode's against frequency; every mode's at its resonance with
their band average and Maidanik's), the point-driven panel (its input and radiated power, ⟨v²⟩ against the
infinite plate's), the transmission loss between two rooms (the mass law and the coincidence dip), two coupled
oscillators' power flow (SEA's basis, with its own controls), SEA's network of the panel, a second plate at a
corner and a room (with its own controls), and the Theory. The page has its own model (core/radiation.py,
core/sea.py).

Working on it
-------------
Each tab is worked out only while it shows (`LazyTabs`). The Radiation, Driven panel and SEA tabs' work takes
0.15–0.3 s (every mode's σ at its resonance, `radiation._sigma_block` caching σ_mn(f), which depends only on the
panel's size; the driven panel's modal sum; SEA's network solved three times, both plates radiating, then each
alone): it's `view_models/vibroacoustics.py`'s, run on each tab's `Recompute` worker after a control's change
(`_deferring`) and now for a trial, Defaults or a tab picked. The modes are kept for the panel they were worked out
for (`_keep_modes`): Radiation and Driven panel both use them. Trials' numbers are in
`tests/numbers/test_numbers_vibroacoustics.py`, the core's in `tests/test_radiation.py` and `tests/test_sea.py`;
`tests/smoke/test_smoke_environments.py`'s `test_vibroacoustics_slow_tabs_work_on_their_workers` the workers.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.beams_plates import TWO_PI, Material, Plate, PlateMode, rect_shape
from ..core.practice import Prediction, Problem, Question, Requirement, at_least, kept, number, pick, rounded
from ..core.radiation import (
    AIR,
    P_REF,
    ModeSet,
    band_edges,
    bending_wavenumber,
    classify,
    coincidence_dip,
    critical_frequency,
    low_frequency_efficiency,
    maidanik,
    mass_law,
    modal_efficiency,
    radiation_loss_factor,
    resonant_average,
    third_octaves,
    transmission_loss,
    wave_efficiency,
)
from ..core.sea import (
    Network,
    NetworkResponse,
    Oscillators,
    coupling_beta,
    group_speed,
    junction_transmission,
    oscillator_pair,
)
from ..course import acoustics_figures
from ..course.links import load_notes, page_link
from ..course.style import colors
from ..course.trials_text import trials_html
from ..view_models import vibroacoustics as view
from ..view_models.text import number as sig
from ..view_models.vibroacoustics import F_LOW, MAX_MODES
from . import settle_plots
from .layouts import ColumnScroll
from .lesson import (
    TAB_ROOM,
    Form,
    TrialBox,
    column,
    connect_all,
    fmt,
    mark,
    marker,
    note_label,
    plot,
    readout_label,
    set_quietly,
    stack,
    theory,
    three_panes,
)
from .recompute import Recompute
from .tab_groups import LazyTabs
from .theming import add_legend

TAB_RADIATION, TAB_DRIVEN, TAB_TRANSMISSION, TAB_OSCILLATORS, TAB_SEA = range(5)
F_TOP = 20e3  # Hz, the plots' highest frequency (their lowest is the view model's F_LOW)
GRID = 121  # image points across the panel
F1 = 100.0  # Hz, oscillator 1's blocked frequency (both 1 kg)
DRIVE_RATIOS = np.linspace(0.0, 4.0, 17)  # P₂/P₁ for the flow's dots
RATIO_DOTS = np.linspace(0.5, 2.0, 16)  # f₂/f₁ for β's exact dots
SEA_AT = 1000.0  # the band its note quotes


@dataclass(frozen=True)
class AcousticsTrial:
    name: str
    note: str
    a: float = 0.6  # m
    b: float = 0.4  # m
    thickness: float = 3.0  # mm
    E: float = 210.0  # GPa
    rho: float = 7850.0  # kg/m³
    nu: float = 0.3
    loss: float = 0.01  # η
    m: int = 1
    n: int = 1
    drive_x: float = 0.35  # the drive point, as fractions of a and b
    drive_y: float = 0.33
    tab: int = TAB_RADIATION
    # two oscillators (oscillator 1: 1 kg at 100 Hz, blocked)
    f_ratio: float = 1.1  # f₂/f₁
    coupling: float = 0.05  # k_c/k₁
    zeta1: float = 0.02
    zeta2: float = 0.01
    drive_ratio: float = 0.5  # P₂/P₁
    # SEA: plate 2 (the panel's material, meeting it along side b) and the room
    h2: float = 2.0  # mm
    a2: float = 0.5  # m, plate 2's width away from the corner
    loss2: float = 0.01
    volume: float = 50.0  # m³
    t60: float = 0.5  # s
    predict: Prediction | None = None  # asked before it runs (Things to try)


GLASS: dict[str, float] = dict(E=70.0, rho=2500.0, nu=0.22)  # a practice setup's material

TRIALS = (
    AcousticsTrial(
        "Coincidence",
        "A steel panel 600 × 400 mm, 3 mm thick. Its bending waves travel at <m>√ω (D/ρh)<sup>1/4</sup></m>, slower at low "
        "frequency than sound's 343 m/s and faster at high: the two meet at the critical frequency "
        "<m>f<sub>c</sub> = (c<sup>2</sup>/2π)√(ρh/D)</m> = 3.99 kHz (center, bottom: <m>k<sub>b</sub></m> crosses <m>k</m>). Above it, a bending "
        "wave sends sound off at the angle where its trace matches, <m>sin θ = k/k<sub>b</sub></m>; below it, its sound "
        "cancels, all but at the edges and corners.",
    ),
    AcousticsTrial(
        "A corner mode",
        "Mode (1, 1) at 66.6 Hz. Sound's wavelength there, 5.2 m, dwarfs the panel: the whole panel pumps in "
        "phase, like a small piston, and <m>σ<sub>11</sub></m> = 0.037. Far below its resonance it follows "
        "<m>32k<sup>2</sup>ab/π<sup>5</sup></m> (dashed), so 20 dB less for each tenfold drop in frequency. Above, it passes 1 at 450 Hz, where sound's "
        "wavelength (0.76 m) is about the panel's diagonal, peaks at 1.28 near 720 Hz and settles to 1.",
    ),
    AcousticsTrial(
        "Mode (2, 2)",
        "Mode (2, 2), 266 Hz: four cells, each pushing the air its neighbors pull. At 100 Hz <m>σ<sub>22</sub></m> is "
        "1.4 × 10<sup>−5</sup>, against (1, 1)'s 0.082 at the same frequency: an even index cancels to two more "
        "powers of k, and here both are even. The modes' dots (right, bottom) fall in three bands: odd–odd "
        "highest, even–even lowest.",
        m=2,
        n=2,
        predict=Prediction(
            "At 100 Hz, far below their resonances, which of the panel's modes radiates best: (1, 1), (2, 1) or (2, "
            "2)?",
            (
                "All the same",
                "(2, 2)",
                "(2, 1)",
                "(1, 1)",
            ),
            3,
            why=(
                'At a low frequency the panel is small against the wavelength, and parts moving in antiphase cancel: the in-phase (1, 1) radiates best.',
                "In (2, 2) the four quarters cancel to a quadrupole's, the weakest of the three at a low frequency.",
                "In (2, 1) the halves push and pull, and at a low frequency their sound cancels to a dipole's.",
                '',
            ),
        ),
    ),
    AcousticsTrial(
        "An edge mode",
        "Mode (1, 3), 435 Hz: its half waves across b (<m>k<sub>y</sub> = 3π/b</m> = 23.6 rad/m) are shorter than "
        "sound's (<m>k</m> = 7.98 rad/m), its one across <m>a</m> (<m>k<sub>x</sub></m> = 5.2) longer. Along <m>a</m> nothing cancels, so the "
        "two edges along <m>a</m> radiate: <m>σ<sub>13</sub></m> = 0.059, the most of the first ten modes. The averages "
        "(right, bottom) are mostly edge modes from a few hundred hertz to <m>f<sub>c</sub></m>, which is why "
        "Maidanik's formula grows with the perimeter.",
        m=1,
        n=3,
    ),
    AcousticsTrial(
        "A point-driven panel",
        "A 1 N force at (0.21 m, 0.13 m), <m>η</m> = 0.01 (Driven panel tab). At each resonance the input power peaks; "
        "averaged over a band it settles to the infinite plate's <m>F<sup>2</sup>/16√(Dρh)</m>, here 565 µW, from a few hundred "
        "hertz up, and <m>⟨v<sup>2</sup>⟩</m> to the energy that input sustains, <m>P/ωηM</m>. The radiated power stays far below: 18 dB "
        "in the 1 kHz band, where <m>σ</m> ≈ 0.054 makes the radiation's own loss factor <m>ρcσ/ωm″</m> = 1.5 × 10<sup>−4</sup>, "
        "a 66th of <m>η</m>; 11 dB at 6.3 kHz, above <m>f<sub>c</sub></m>, where <m>σ</m> ≈ 1.7. Sound is a small leak from a panel's "
        "energy.",
        tab=TAB_DRIVEN,
    ),
    AcousticsTrial(
        "The mass law",
        "Between two rooms (Transmission loss tab), the panel's mass holds the sound back: at normal incidence "
        "TL = 10 log[1 + <m>(ωm″/2ρc)<sup>2</sup></m>], 39.0 dB at 500 Hz for 23.6 kg/m². Sound from every direction (field "
        "incidence, to 78°) gets through more easily: 33.8 dB. Double the mass or the frequency and the TL rises "
        "6 dB, until the coincidence dip at <m>f<sub>c</sub></m>.",
        tab=TAB_TRANSMISSION,
        predict=Prediction(
            "Below coincidence, how much does doubling the panel's mass per area add to its transmission loss?",
            (
                "Nothing: its stiffness sets it",
                "12 dB",
                "3 dB",
                "6 dB",
            ),
            3,
            why=(
                "Below coincidence (and above the panel's first resonance) its inertia holds the sound back: TL ≈ 20 log(ωm″/2ρc).",
                'TL goes as 20 log m″: doubling adds 20 log 2 = 6 dB. 12 dB would take four times the mass.',
                "That's 10 log 2, as for a power. TL goes as (ωm″/2ρc)², 20 log m″: 6 dB.",
                '',
            ),
        ),
    ),
    AcousticsTrial(
        "Thicker glass, a dip in the speech band",
        "A window of 10 mm glass, 1.2 × 1 m: <m>f<sub>c</sub></m> = 1.20 kHz, in the middle of speech, and its TL "
        "dips to 19.2 dB at 1.28 kHz, against 39.5 dB on the mass law at 500 Hz. Thinner glass puts the dip "
        "higher (4 mm: <m>f<sub>c</sub></m> = 2.99 kHz) but has less mass. <m>f<sub>c</sub>m″</m> is the material's own "
        "constant, so the dip is 19.2 dB deep at any thickness of glass with <m>η</m> = 0.01: laminated glass, with a "
        "damping layer, fills it in.",
        a=1.2,
        b=1.0,
        thickness=10.0,
        tab=TAB_TRANSMISSION,
        E=70.0,
        rho=2500.0,
        nu=0.22,
    ),
    AcousticsTrial(
        "Damping at coincidence",
        "The steel panel with <m>η</m> = 0.1 instead of 0.01. Below <m>f<sub>c</sub></m> the TL hardly changes (mass-controlled); "
        "at and above it, only damping holds the sound back: the dip's bottom rises from 26.1 to 37.5 dB, and at "
        "<m>2f<sub>c</sub></m> the TL is 51.0 dB against 41.3 dB, 10 log 10 = 10 dB more. On the Driven panel tab, "
        "damping lowers <m>⟨v<sup>2</sup>⟩</m>'s resonant peaks by 20 dB but its band average only by 10 dB, and leaves the band's "
        "input power as it was.",
        loss=0.1,
        tab=TAB_TRANSMISSION,
    ),
    AcousticsTrial(
        "Two oscillators share power",
        "Oscillator 1 at 100 Hz, oscillator 2 at 110 Hz, coupled by a spring 5 % of <m>k<sub>1</sub></m>, each driven by its own "
        "white noise, <m>P<sub>2</sub> = ½P<sub>1</sub></m> (Two oscillators tab). Their energies <m>m⟨v<sup>2</sup>⟩</m> are 39.6 and 36.6 mJ, and 5.93 mW "
        "flows from 1 to 2. Drive them in any ratio (dots: <m>P<sub>2</sub>/P<sub>1</sub></m> from 0 to 4) and the flow lies on one line through "
        "the origin, <m>P<sub>12</sub> = β(E<sub>1</sub> − E<sub>2</sub>)</m>, <m>β</m> = 2.01/s, exactly: power flows from the oscillator with more energy to the "
        "one with less, as heat flows from hot to cold. This is what statistical energy analysis is built on.",
        tab=TAB_OSCILLATORS,
    ),
    AcousticsTrial(
        "Tuned oscillators couple best",
        "Tune oscillator 2 to 100 Hz: <m>β</m> = 26.2/s, 13 times what it was at 110 Hz, and at 150 Hz it is only "
        "0.070/s. The peak is as wide as the damping rates <m>Δ = 2ζω</m> (25.1/s and 12.6/s): two subsystems exchange "
        "energy through the pairs of modes whose resonances overlap, which is why SEA counts the modes in a band.",
        f_ratio=1.0,
        tab=TAB_OSCILLATORS,
    ),
    AcousticsTrial(
        "Strong coupling, equal energies",
        "Only oscillator 1 driven, both tuned to 100 Hz with <m>ζ</m> = 0.002. Now <m>β</m> = 196/s, far above the damping "
        "rates (2.51/s): oscillator 2 holds 0.987 of oscillator 1's energy, and half the 1 W put in crosses to it "
        "(497 mW). When coupling beats damping the energies even out, whoever is driven: equipartition.",
        f_ratio=1.0,
        zeta1=0.002,
        zeta2=0.002,
        drive_ratio=0.0,
        tab=TAB_OSCILLATORS,
    ),
    AcousticsTrial(
        "Plates at a corner",
        "The panel meets a 2 mm steel plate at a right angle along its 0.4 m side, and both radiate into a 50 m³ "
        "room (SEA tab). A diffuse bending field gets across the corner with <m>τ̄<sub>12</sub></m> = 0.279, so "
        "<m>η<sub>12</sub></m> = 0.00809 at 1 kHz, and back with <m>η<sub>21</sub></m> = 0.00647: "
        "<m>n<sub>1</sub>η<sub>12</sub> = n<sub>2</sub>η<sub>21</sub></m>. Plate 2 isn't driven, yet its <m>⟨v<sup>2</sup>⟩</m> is only 0.57 dB "
        "below plate 1's (its energy per mode 0.39 of plate 1's); the room hears 63.1 dB, 28.1 % of it from "
        "plate 2.",
        tab=TAB_SEA,
    ),
    AcousticsTrial(
        "An undamped second plate",
        "Plate 2's own loss factor down to 0.0001, far below what it hands back across the corner "
        "(<m>η<sub>21</sub></m> = 0.00647): it can only lose its energy by returning it, and its energy per mode comes to 0.967 of "
        "plate 1's. Its <m>⟨v<sup>2</sup>⟩</m> is now 3.4 dB above the driven plate's (it is lighter), and the room 66.2 dB. With "
        "<m>η<sub>2</sub></m> = 0.1 instead the share falls to 0.061: a damped receiver drains the energy it is sent.",
        loss2=0.0001,
        tab=TAB_SEA,
        predict=Prediction(
            "Plate 2's own loss factor cut to 0.0001, far below what it hands back across the corner. What does its "
            "energy per mode tend to?",
            (
                "Zero",
                "Growing without limit",
                "Plate 1's energy, not per mode",
                "Plate 1's energy per mode",
            ),
            3,
            why=(
                'Plate 2 is still fed from plate 1. With nothing of its own to lose it fills up until it hands back as much as it gets.',
                "It can still lose energy back across the corner: it fills until it returns what it gets, at plate 1's energy per mode.",
                "SEA shares energy per mode: with no loss of its own, plate 2 settles where its modal energy matches plate 1's, however many modes it has.",
                '',
            ),
        ),
    ),
    AcousticsTrial(
        "A heavy wall",
        "Plate 2 10 mm thick. The corner's mismatch reflects most of the bending waves (<m>τ̄<sub>12</sub></m> = 0.037) and plate 2 "
        "moves 16.2 dB less than plate 1 at 1 kHz, yet it puts 45.8 % of the room's sound in, and the room is "
        "louder (65.7 dB): its critical frequency is 1.20 kHz, so at 1 kHz it radiates far better than the 3 mm "
        "panel. A quiet structure isn't the same thing as a quiet surface.",
        h2=10.0,
        tab=TAB_SEA,
    ),
)

# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.
STEEL = Material()
GLASS_MATERIAL = Material(70e9, 0.22, 2500.0)
ALUMINIUM = Material(70e9, 0.33, 2700.0)
MATERIALS = (
    ("steel", STEEL, "E = 210 GPa, ν = 0.3, ρ = 7850 kg/m³"),
    ("aluminium", ALUMINIUM, "E = 70 GPa, ν = 0.33, ρ = 2700 kg/m³"),
    ("glass", GLASS_MATERIAL, "E = 70 GPa, ν = 0.22, ρ = 2500 kg/m³"),
)


def _material_setup(mat: Material) -> dict:
    return dict(E=mat.E / 1e9, rho=mat.rho, nu=mat.nu)


def _critical(rng: np.random.Generator) -> Question:
    name, mat, text = MATERIALS[int(rng.integers(len(MATERIALS)))]
    h = pick(rng, (1, 2, 3, 4, 6, 8, 10))
    plate = Plate(0.6, 0.4, h / 1000, mat)
    fc = critical_frequency(plate)
    return Question(
        f"A {name} panel ({text}) {sig(h, 6)} mm thick, in air (c = 343 m/s). At what frequency do its bending waves "
        "travel at the speed of sound?",
        fc,
        f"D = Eh³/12(1 − ν²) = {number(plate.rigidity)} N·m and ρh = {number(plate.surface_mass)} kg/m², so "
        f"f<sub>c</sub> = (c²/2π)√(ρh/D) = (343²/2π) × {number(1 / plate.scale)} = {number(fc)} Hz.",
        unit="Hz",
        setup=dict(thickness=float(h), **_material_setup(mat)),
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
        setup=dict(thickness=float(h), tab=TAB_TRANSMISSION),
    )


def _radiated(rng: np.random.Generator) -> Question:
    a, b = pick(rng, (0.5, 0.6, 1)), pick(rng, (0.4, 0.5))
    v = pick(rng, (0.5, 1, 2, 5))  # mm/s rms
    sigma = pick(rng, (0.01, 0.05, 0.2, 1))
    w = AIR.impedance * a * b * sigma * (v / 1000) ** 2
    return Question(
        f"A panel {sig(a, 6)} × {sig(b, 6)} m vibrates at {sig(v, 6)} mm/s rms, averaged over it, with a radiation efficiency of "
        f"{sig(sigma, 6)}. What sound power does it radiate into air (ρc = {number(AIR.impedance)} rayl)?",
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
        f"A baffled steel panel {sig(a, 6)} × {sig(b, 6)} m, 10 mm thick, vibrates in its mode ({m}, {n}) at {sig(f, 6)} Hz, well "
        "below the mode's own resonance. From the low-frequency limit for odd m and n, what is its radiation "
        "efficiency, in thousandths (σ × 1000)?",
        1000 * sigma,
        f"k = ω/c = 2π × {sig(f, 6)}/343 = {number(k)} rad/m, and σ<sub>mn</sub> ≈ 32k²ab/π⁵m²n² = 32 × {number(k * k)} × "
        f"{number(a * b)}/(π⁵ × {m * m * n * n}) = {number(sigma)}, {number(1000 * sigma)} thousandths: the panel "
        "pumps air like a small piston, and most of it sloshes round its edge.",
        unit="× 10⁻³",
        setup=dict(a=a, b=b, thickness=10.0, m=m, n=n),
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
        setup=dict(thickness=6.0),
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
        setup=dict(thickness=6.0, tab=TAB_TRANSMISSION),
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
        setup=dict(m=2, n=2),
        predict=True,
    )


def _window_spec(rng: np.random.Generator) -> Question:
    f = pick(rng, (250, 500))
    h = pick(rng, (5, 6, 8))  # mm: the design
    plate = Plate(1.2, 1.0, h / 1000, GLASS_MATERIAL)
    tl = float(transmission_loss(plate, 0.01, f)[0])
    fc = critical_frequency(plate)
    need_tl = rounded(tl - 1.5, 2)
    need_fc = rounded(fc / 1.25, 2)

    def goal(t: AcousticsTrial):
        p = Plate(t.a, t.b, t.thickness / 1000, Material(t.E * 1e9, t.nu, t.rho))
        glass = abs(t.E - 70) <= 1 and abs(t.rho - 2500) <= 10 and abs(t.nu - 0.22) <= 0.005
        return (
            Requirement("Glass", f"{number(t.E)} GPa, {number(t.rho, 4)} kg/m³", glass),
            kept("Width a", t.a, 1.2, "m"),
            kept("Height b", t.b, 1.0, "m"),
            kept("Loss factor η", t.loss, 0.01),
            at_least(f"TL at {sig(f, 6)} Hz", float(transmission_loss(p, t.loss, f)[0]), need_tl, "dB"),
            at_least("Critical frequency", critical_frequency(p), need_fc, "Hz"),
        )

    return Question(
        f"A window 1.2 × 1 m of single glass (η = 0.01) must give at least {number(need_tl, 2)} dB at {sig(f, 6)} Hz "
        f"(field incidence), and keep its coincidence dip above {number(need_fc, 2)} Hz. Choose the thickness.",
        0,
        f"The TL below coincidence grows 6 dB per doubling of the thickness (the mass law), while f<sub>c</sub> "
        f"falls in proportion to 1/h: a window between the two. {sig(h, 6)} mm gives {number(tl)} dB and "
        f"f<sub>c</sub> = {number(fc)} Hz.",
        setup=dict(a=1.2, b=1.0, thickness=3.0, tab=TAB_TRANSMISSION, **GLASS),
        goal=goal,
        design=dict(a=1.2, b=1.0, thickness=float(h), tab=TAB_TRANSMISSION, **GLASS),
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
        f"Bending waves on a steel plate {sig(a, 6)} × {sig(b, 6)} m carry energy at c<sub>g</sub> = {number(cg, 3)} m/s at "
        f"{sig(f, 6)} Hz. A corner {sig(length, 6)} m long lets τ̄ = {sig(tau, 6)} of the diffuse field's energy arriving at it "
        "through. What is the coupling loss factor across it, in thousandths?",
        1000 * eta,
        f"η₁₂ = c<sub>g</sub>Lτ̄/πωS = {number(cg, 3)} × {sig(length, 6)} × {sig(tau, 6)} / (π × 2π × {sig(f, 6)} × {number(a * b)}) "
        f"= {number(eta)}, {number(1000 * eta)} thousandths.",
        unit="× 10⁻³",
        setup=dict(thickness=float(h), tab=TAB_SEA),
    )


def _reciprocity(rng: np.random.Generator) -> Question:
    n1 = pick(rng, (0.025, 0.05, 0.1))
    n2 = pick(rng, (0.02, 0.04, 0.08, 0.2))
    eta12 = pick(rng, (2, 5, 8)) / 1000
    eta21 = n1 * eta12 / n2
    return Question(
        f"Subsystem 1 has {sig(n1, 6)} modes per hertz, subsystem 2 {sig(n2, 6)}, and the coupling loss factor from 1 to 2 is "
        f"η₁₂ = {number(eta12)}. What is η₂₁, in thousandths?",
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


def _flow_direction(rng: np.random.Generator) -> Question:
    return Question(
        "Two coupled oscillators are each driven by independent noise. Oscillator 2 is driven harder, but "
        "oscillator 1, less damped, holds more energy. Which way does power flow through the coupling on average?",
        0,
        "From 1 to 2: P₁₂ = β(E₁ − E₂), whatever drives them. Power flows from the oscillator with more energy to "
        "the one with less, as heat flows from hot to cold.",
        choices=("From 1 to 2", "From 2 to 1", "Neither", "It depends on the forces' phases"),
        why=(
            "",
            "The power flows by energy, not by drive: P₁₂ = β(E₁ − E₂), and oscillator 1 holds more.",
            "Unequal energies drive a net flow, P₁₂ = β(E₁ − E₂), from the more energetic to the less.",
            "With independent noise the phases average out: the mean flow is β(E₁ − E₂), set by the energies alone.",
        ),
        setup=dict(zeta1=0.002, zeta2=0.05, drive_ratio=2.0, tab=TAB_OSCILLATORS),
        predict=True,
    )


def _equipartition(rng: np.random.Generator) -> Question:
    return Question(
        "Plate 1 is driven, and plate 2 is coupled to it. Make plate 2's own damping much smaller than its "
        "coupling loss factor back to plate 1. What does plate 2's energy per mode tend to?",
        0,
        "Plate 1's: E₂/n₂ → E₁/n₁. With nothing else to lose it by, plate 2 returns what it gets, ωη₂₁E₂ = "
        "ωη₁₂E₁, and reciprocity (n₁η₁₂ = n₂η₂₁) makes that equal modal energies: equipartition.",
        choices=("Plate 1's", "Zero", "Without limit", "Plate 1's energy, not per mode"),
        why=(
            "",
            "With almost no damping of its own, plate 2 loses energy only back to plate 1, so it fills until it "
            "returns what it gets.",
            "What it returns to plate 1, ωη₂₁E₂, grows with E₂: it levels off at plate 1's energy per mode.",
            "Reciprocity, n₁η₁₂ = n₂η₂₁, makes the balance one of energy per mode: E₂/n₂ → E₁/n₁, not E₂ → E₁.",
        ),
        setup=dict(loss2=0.0001, tab=TAB_SEA),
        predict=True,
    )


PROBLEMS = tuple(
    Problem(key, title, "acoustics_page", f"See {page_link('acoustics_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("critical", "The critical frequency", "coincidence", "Coincidence", _critical),
        ("mass-law", "The mass law", "transmission", "Between two rooms", _mass_law),
        ("radiated", "Radiated power", "efficiency", "Radiation efficiency", _radiated),
        ("corner", "A mode far below resonance", "modes", "A mode's radiation", _corner),
        ("thicker-fc", "Predict: a thicker panel", "coincidence", "Coincidence", _thicker),
        ("double-mass", "Predict: twice the mass", "transmission", "Between two rooms", _double_mass),
        ("even-mode", "Predict: which mode radiates", "modes", "A mode's radiation", _even_mode),
        ("window-spec", "Spec: a window's glass", "transmission", "Between two rooms", _window_spec),
        ("clf", "A coupling loss factor", "junction", "Plates at a corner", _clf),
        ("reciprocity", "Reciprocity", "sea", "Statistical energy analysis", _reciprocity),
        ("two-plates", "Two plates' energies", "sea", "Statistical energy analysis", _two_plates),
        ("flow-direction", "Predict: which way power flows", "oscillators", "Two oscillators", _flow_direction),
        ("equipartition", "Predict: an undamped receiver", "equipartition", "Equipartition", _equipartition),
    )
)

TIPS = {
    "a": "<p>The panel's side a (along x).</p>",
    "b": "<p>The panel's side b (along y).</p>",
    "thickness": "<p>The panel's thickness h.</p>",
    "E": "<p>Young's modulus.</p>",
    "rho": "<p>Density.</p>",
    "nu": "<p>Poisson's ratio.</p>",
    "loss": "<p>The panel's loss factor η (its stiffness is D(1 + iη)): 0.001 to 0.01 for bare metal or glass, "
    "0.1 or more with a damping layer.</p>",
    "m": "<p>The mode's half waves along a.</p>",
    "n": "<p>The mode's half waves along b.</p>",
    "drive": "<p>Where the point force (1 N) drives the panel, as a fraction of each side.</p>",
}
WAVE_TIP = (
    "<p>Wavenumbers against frequency: the panel's free bending wave k<sub>b</sub> ∝ √f, sound's k = ω/c ∝ f, "
    "crossing at the critical frequency. Dotted: the mode's k<sub>x</sub> = mπ/a and k<sub>y</sub> = nπ/b. "
    "Where k is below both the mode is a corner mode, between them an edge mode.</p>"
)
SHAPE_TIP = "<p>The mode's shape (color: up and down) and the drive point (Driven panel tab).</p>"
ONE_TIP = (
    "<p>The mode's radiation efficiency σ<sub>mn</sub> = W/ρcS⟨v²⟩ against frequency, by Wallace's integral, "
    "with its low-frequency limit (odd m and n). The dot is at the mode's own resonance.</p>"
)
ALL_TIP = (
    "<p>Every mode's σ at its own resonance (dots, by the parity of m and n), their average in each third "
    "octave, Maidanik's formula for that average, and the infinite plate's 1/√(1 − f<sub>c</sub>/f).</p>"
)
POWER_TIP = (
    "<p>The power a 1 N point force puts in, and the sound power the panel radiates, against the infinite "
    "plate's input power F²/16√(Dρh) (dashed). Steps: third-octave averages.</p>"
)
VELOCITY_TIP = (
    "<p>The panel's mean-square velocity, space and time averaged, against the energy the infinite plate's "
    "input power sustains: P/ωηM (dashed).</p>"
)
TL_TIP = (
    "<p>The transmission loss of the panel (as an infinite plate) between two diffuse fields, sound arriving "
    "from every angle up to 78°, against the mass law at normal incidence.</p>"
)

OSC_TIPS = {
    "ratio": "<p>Oscillator 2's blocked frequency (oscillator 1 held still) over oscillator 1's, 100 Hz.</p>",
    "coupling": "<p>The coupling spring k<sub>c</sub> over oscillator 1's blocked stiffness m₁ω₁².</p>",
    "zeta": "<p>The oscillator's damping ratio.</p>",
    "drive": "<p>The power oscillator 2's white-noise force puts in, over oscillator 1's (1 W).</p>",
}
SEA_TIPS = {
    "h2": "<p>Plate 2's thickness (the panel's material). It meets the panel at a right angle along side b.</p>",
    "a2": "<p>Plate 2's width, away from the corner.</p>",
    "loss2": "<p>Plate 2's own loss factor.</p>",
    "volume": "<p>The room both plates radiate into (one side each).</p>",
    "t60": "<p>The room's reverberation time: its loss factor is 2.2/f T<sub>60</sub>.</p>",
}
FLOW_TIP = (
    "<p>The power through the coupling spring against the difference of the oscillators' energies m⟨v²⟩, for "
    "oscillator 2's drive from 0 to 4 times oscillator 1's (dots: exact, from the response's covariance; ring: "
    "the drive set). The line is β(E₁ − E₂).</p>"
)
BETA_TIP = (
    "<p>The coupling coefficient β = P₁₂/(E₁ − E₂) as oscillator 2 is tuned: dots exact, the line Lyon's "
    "formula. It peaks where the two are tuned, over a width set by their damping.</p>"
)
ETA_TIP = (
    "<p>The coupling loss factors in each third octave: η₁₂ and η₂₁ plate to plate across the corner, "
    "η₁,room and η₂,room each plate to the room (its radiation loss factor ρcσ/ωm″, dashed), and plate 2's own "
    "damping η₂ (dotted).</p>"
)
SEA_V_TIP = (
    "<p>Each plate's mean-square velocity in each third octave, a 1 N force on the panel (plate 1), against "
    "the panel on its own (dashed: P/ωηM).</p>"
)
ROOM_TIP = (
    "<p>The room's sound pressure level in each third octave (re 20 µPa), and what it would be with only one "
    "plate radiating.</p>"
)

NOTES_HTML = load_notes("vibroacoustics", figures=acoustics_figures.FIGURES, trials=trials_html(TRIALS))


class VibroAcousticsPage(QtWidgets.QWidget):
    """Controls on the left, the mode and the wavenumbers in the center, the radiation, the driven panel and the
    transmission loss on the right."""

    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Each sets up the panel to show one idea from the Theory tab.</p>",
            predictions=[t.predict for t in TRIALS],
        )
        self.trials.picked.connect(self.load_trial)

        panel = Form("Panel (simply supported, baffled)")
        self.side_a = panel.number("Side a:", 0.05, 10.0, 0.6, 3, " m", TIPS["a"])
        self.side_b = panel.number("Side b:", 0.05, 10.0, 0.4, 3, " m", TIPS["b"])
        self.thickness = panel.number("Thickness h:", 0.1, 100.0, 3.0, 2, " mm", TIPS["thickness"])
        self.loss = panel.number("Loss factor η:", 0.0001, 0.5, 0.01, 4, "", TIPS["loss"])
        self.info = note_label()
        panel.row(self.info)

        material = Form("Material")
        self.E = material.number("Young's modulus E:", 0.01, 2000.0, 210.0, 2, " GPa", TIPS["E"])
        self.rho = material.number("Density ρ:", 1.0, 30000.0, 7850.0, 0, " kg/m³", TIPS["rho"])
        self.nu = material.number("Poisson's ratio ν:", 0.0, 0.49, 0.3, 2, "", TIPS["nu"])

        mode = Form("Mode and drive")
        self.mode_m = mode.number("Half waves m:", 1, 40, 1, 0, "", TIPS["m"])
        self.mode_n = mode.number("Half waves n:", 1, 40, 1, 0, "", TIPS["n"])
        self.drive_x = mode.number("Drive at x/a:", 0.01, 0.99, 0.35, 2, "", TIPS["drive"])
        self.drive_y = mode.number("Drive at y/b:", 0.01, 0.99, 0.33, 2, "", TIPS["drive"])

        connect_all(
            (self.side_a, self.side_b, self.thickness, self.loss, self.E, self.rho, self.nu),
            self._panel_changed,
        )
        connect_all((self.mode_m, self.mode_n), self._mode_changed)
        connect_all((self.drive_x, self.drive_y), self._drive_changed)

        # --- center
        self.shape_plot = plot("y", "m", "x", "m", height=180)
        self.shape_plot.setToolTip(SHAPE_TIP)
        self.shape_plot.setAspectLocked(True)
        self.shape_plot.setMouseEnabled(x=False, y=False)
        self.shape_image = pg.ImageItem(axisOrder="row-major")
        self.nodal = pg.IsocurveItem(level=0.0, axisOrder="row-major")  # as the image
        self.nodal.setParentItem(self.shape_image)
        self.outline = pg.PlotDataItem()
        self.drive_dot = marker(12, "x")
        for item in (self.shape_image, self.outline, self.drive_dot):
            self.shape_plot.addItem(item)

        self.wave_plot = plot("Wavenumber", "rad/m", "Frequency", "Hz", log_x=True, log_y=True, height=180)
        self.wave_plot.setToolTip(WAVE_TIP)
        add_legend(self.wave_plot.getPlotItem(), offset=(10, 10))
        self.kb_item = pg.PlotDataItem(name="bending wave k<sub>b</sub>")
        self.k_item = pg.PlotDataItem(name="sound k = ω/c")
        self.kx_line = pg.InfiniteLine(angle=0, label="mπ/a", labelOpts={"position": 0.97})
        self.ky_line = pg.InfiniteLine(angle=0, label="nπ/b", labelOpts={"position": 0.88})
        self.fc_line = pg.InfiniteLine(angle=90, label="coincidence", labelOpts={"position": 0.08})
        self.mode_dot = marker(10)
        for item in (self.kx_line, self.ky_line, self.fc_line, self.kb_item, self.k_item, self.mode_dot):
            self.wave_plot.addItem(item)
        self.readout = readout_label()
        centre = stack((self.shape_plot, 1), (self.wave_plot, 1), (self.readout, 0))

        # --- right: radiation efficiency
        self.one_plot = plot("σ<sub>mn</sub>", None, "Frequency", "Hz", log_x=True, log_y=True, height=150)
        self.one_plot.setToolTip(ONE_TIP)
        add_legend(self.one_plot.getPlotItem(), offset=(-10, -10))
        self.one_item = pg.PlotDataItem(name="Wallace's integral")
        self.one_low = pg.PlotDataItem(name="32k²ab/π⁵m²n²")
        self.one_dot = marker(10)
        self.one_fc = pg.InfiniteLine(angle=90)
        for item in (self.one_fc, self.one_low, self.one_item, self.one_dot):
            self.one_plot.addItem(item)
        self.all_plot = plot("σ", None, "Frequency", "Hz", log_x=True, log_y=True, height=150)
        self.all_plot.setToolTip(ALL_TIP)
        add_legend(self.all_plot.getPlotItem(), offset=(10, 10))
        self.parity_items = [marker(5, name=label) for label in ("odd–odd", "odd–even", "even–even")]
        self.band_item = pg.PlotDataItem(name="third-octave average", connect="pairs")
        self.maidanik_item = pg.PlotDataItem(name="Maidanik")
        self.wave_item = pg.PlotDataItem(name="infinite plate")
        self.all_fc = pg.InfiniteLine(angle=90)
        for item in (self.all_fc, *self.parity_items, self.wave_item, self.maidanik_item, self.band_item):
            self.all_plot.addItem(item)
        self.radiation_note = note_label()
        self.radiation_tab = column(self.one_plot, self.all_plot, self.radiation_note, stretch=False)

        # --- right: the driven panel
        self.power_plot = plot("Power", "W", "Frequency", "Hz", log_x=True, log_y=True, height=150)
        self.power_plot.setToolTip(POWER_TIP)
        add_legend(self.power_plot.getPlotItem(), offset=(-10, -10))
        self.input_item = pg.PlotDataItem(name="input")
        self.radiated_item = pg.PlotDataItem(name="radiated")
        self.input_band = pg.PlotDataItem(connect="pairs")
        self.radiated_band = pg.PlotDataItem(connect="pairs")
        self.input_inf = pg.PlotDataItem(name="infinite plate's input")
        self.power_fc = pg.InfiniteLine(angle=90)
        for item in (
            self.power_fc,
            self.input_item,
            self.radiated_item,
            self.input_band,
            self.radiated_band,
            self.input_inf,
        ):
            self.power_plot.addItem(item)
        self.velocity_plot = plot("⟨v²⟩", "m²/s²", "Frequency", "Hz", log_x=True, log_y=True, height=150)
        self.velocity_plot.setToolTip(VELOCITY_TIP)
        add_legend(self.velocity_plot.getPlotItem(), offset=(-10, -10))
        self.v2_item = pg.PlotDataItem(name="panel")
        self.v2_band = pg.PlotDataItem(connect="pairs")
        self.v2_inf = pg.PlotDataItem(name="P∞/ωηM")
        for item in (self.v2_item, self.v2_band, self.v2_inf):
            self.velocity_plot.addItem(item)
        self.driven_note = note_label()
        self.driven_tab = column(self.power_plot, self.velocity_plot, self.driven_note, stretch=False)

        # --- right: transmission loss
        self.tl_plot = plot("Transmission loss", "dB", "Frequency", "Hz", log_x=True, height=220)
        self.tl_plot.setToolTip(TL_TIP)
        add_legend(self.tl_plot.getPlotItem(), offset=(10, 10))
        self.tl_item = pg.PlotDataItem(name="field incidence (to 78°)")
        self.mass_item = pg.PlotDataItem(name="mass law, normal incidence")
        self.tl_fc = pg.InfiniteLine(angle=90, label="coincidence", labelOpts={"position": 0.04})
        for item in (self.tl_fc, self.mass_item, self.tl_item):
            self.tl_plot.addItem(item)
        self.tl_note = note_label()
        self.transmission_tab = column(self.tl_plot, self.tl_note, stretch=False)

        # --- right: two oscillators
        osc = Form("Two oscillators (1 kg each, f₁ = 100 Hz)")
        self.f_ratio = osc.number("Tuning f₂/f₁:", 0.3, 3.0, 1.1, 3, "", OSC_TIPS["ratio"])
        self.coupling = osc.number("Coupling k<sub>c</sub>/k₁:", 0.001, 0.5, 0.05, 3, "", OSC_TIPS["coupling"])
        self.zeta1 = osc.number("Damping ζ₁:", 0.0005, 0.3, 0.02, 4, "", OSC_TIPS["zeta"])
        self.zeta2 = osc.number("Damping ζ₂:", 0.0005, 0.3, 0.01, 4, "", OSC_TIPS["zeta"])
        self.drive_ratio = osc.number("Drive P₂/P₁:", 0.0, 4.0, 0.5, 2, "", OSC_TIPS["drive"])
        connect_all((self.f_ratio, self.coupling, self.zeta1, self.zeta2, self.drive_ratio), self._on_oscillators)
        self.flow_plot = plot("P₁₂", "W", "E₁ − E₂", "J", height=150)
        self.flow_plot.setToolTip(FLOW_TIP)
        add_legend(self.flow_plot.getPlotItem(), offset=(10, 10))
        self.flow_line = pg.PlotDataItem(name="β(E₁ − E₂)")
        self.flow_dots = marker(7, name="exact")
        self.flow_now = marker(14)
        self.flow_zero = pg.InfiniteLine(angle=0)
        self.flow_zero_v = pg.InfiniteLine(angle=90)
        for item in (self.flow_zero, self.flow_zero_v, self.flow_line, self.flow_dots, self.flow_now):
            self.flow_plot.addItem(item)
        self.beta_plot = plot("β", "1/s", "Tuning f₂/f₁", None, log_y=True, height=150)
        self.beta_plot.setToolTip(BETA_TIP)
        add_legend(self.beta_plot.getPlotItem(), offset=(-10, 10))
        self.beta_line = pg.PlotDataItem(name="Lyon's formula")
        self.beta_dots = marker(7, name="exact")
        self.beta_now = marker(14)
        for item in (self.beta_line, self.beta_dots, self.beta_now):
            self.beta_plot.addItem(item)
        self.osc_note = note_label()
        self.oscillators_tab = column(osc, self.flow_plot, self.beta_plot, self.osc_note, stretch=False)

        # --- right: SEA
        sea = Form("Plate 2 (at a right angle, along b) and the room")
        self.h2 = sea.number("Plate 2 thickness:", 0.1, 100.0, 2.0, 2, " mm", SEA_TIPS["h2"])
        self.a2 = sea.number("Plate 2 width:", 0.05, 10.0, 0.5, 3, " m", SEA_TIPS["a2"])
        self.loss2 = sea.number("Plate 2 loss η₂:", 0.0001, 0.5, 0.01, 4, "", SEA_TIPS["loss2"])
        self.volume = sea.number("Room volume:", 1.0, 10000.0, 50.0, 1, " m³", SEA_TIPS["volume"])
        self.t60 = sea.number("Reverberation T₆₀:", 0.05, 20.0, 0.5, 2, " s", SEA_TIPS["t60"])
        connect_all((self.h2, self.a2, self.loss2, self.volume, self.t60), self._sea_changed)
        self.eta_plot = plot("Loss factor", None, "Frequency", "Hz", log_x=True, log_y=True, height=170)
        self.eta_plot.setToolTip(ETA_TIP)
        add_legend(self.eta_plot.getPlotItem(), offset=(-10, 5), colCount=5)
        self.eta_items = [pg.PlotDataItem(name=name) for name in ("η₁₂", "η₂₁", "η₁,room", "η₂,room", "η₂")]
        for item in self.eta_items:
            self.eta_plot.addItem(item)
        self.sea_v_plot = plot("⟨v²⟩", "m²/s²", "Frequency", "Hz", log_x=True, log_y=True, height=170)
        self.sea_v_plot.setToolTip(SEA_V_TIP)
        add_legend(self.sea_v_plot.getPlotItem(), offset=(10, -10))
        self.sea_v1 = pg.PlotDataItem(name="plate 1 (driven)", connect="pairs")
        self.sea_v2 = pg.PlotDataItem(name="plate 2", connect="pairs")
        self.sea_alone = pg.PlotDataItem(name="plate 1 alone")
        for item in (self.sea_alone, self.sea_v1, self.sea_v2):
            self.sea_v_plot.addItem(item)
        self.room_plot = plot("Room SPL", "dB", "Frequency", "Hz", log_x=True, height=170)
        self.room_plot.setToolTip(ROOM_TIP)
        add_legend(self.room_plot.getPlotItem(), offset=(-10, -10), colCount=3)
        self.room_item = pg.PlotDataItem(name="both plates", connect="pairs")
        self.room_from = [pg.PlotDataItem(name=f"plate {i}'s only", connect="pairs") for i in (1, 2)]
        for item in (*self.room_from, self.room_item):
            self.room_plot.addItem(item)
        self.sea_note = note_label()
        self.sea_tab = column(sea, self.eta_plot, self.sea_v_plot, self.room_plot, self.sea_note, stretch=False)

        self.notes = theory(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self.radiation_tab, "Radiation")
        self.tabs.addTab(self.driven_tab, "Driven panel")
        self.tabs.addTab(self.transmission_tab, "Transmission loss")
        self.tabs.addTab(ColumnScroll(self.oscillators_tab), "Two oscillators")
        self.tabs.addTab(ColumnScroll(self.sea_tab), "SEA")
        self.tabs.addTab(self.notes, "Theory")
        self.lazy = LazyTabs(
            self.tabs,
            {
                self.radiation_tab: self._draw_radiation,
                self.driven_tab: self._draw_driven,
                self.transmission_tab: self._draw_transmission,
                self.oscillators_tab: self._draw_oscillators,
                self.sea_tab: self._draw_sea,
            },
        )

        three_panes(self, column(self.trials, panel, material, mode), centre, self.tabs, sizes=TAB_ROOM)
        self.modes: ModeSet | None = None  # the panel's, once a tab has worked them out
        # The slow tabs' work, each on its own worker: a control's change there (`_deferred`), now otherwise
        self._deferred = False
        self.workers = {
            self.radiation_tab: Recompute(self._show_radiation, self),
            self.driven_tab: Recompute(self._show_driven, self),
            self.sea_tab: Recompute(self._show_sea, self),
        }
        self._on_panel()
        self.apply_theme()

    # ------------------------------------------------------------- inputs
    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(AcousticsTrial("", "", **setup))

    def practice_state(self) -> AcousticsTrial:
        """The page's settings, as a trial: what a practice spec checks."""
        return AcousticsTrial(
            "",
            "",
            a=self.side_a.value(),
            b=self.side_b.value(),
            thickness=self.thickness.value(),
            E=self.E.value(),
            rho=self.rho.value(),
            nu=self.nu.value(),
            loss=self.loss.value(),
            m=int(self.mode_m.value()),
            n=int(self.mode_n.value()),
            drive_x=self.drive_x.value(),
            drive_y=self.drive_y.value(),
            tab=self.tabs.currentIndex(),
            f_ratio=self.f_ratio.value(),
            coupling=self.coupling.value(),
            zeta1=self.zeta1.value(),
            zeta2=self.zeta2.value(),
            drive_ratio=self.drive_ratio.value(),
            h2=self.h2.value(),
            a2=self.a2.value(),
            loss2=self.loss2.value(),
            volume=self.volume.value(),
            t60=self.t60.value(),
        )

    def apply_trial(self, t: AcousticsTrial) -> None:
        for box, value in (
            (self.side_a, t.a),
            (self.side_b, t.b),
            (self.thickness, t.thickness),
            (self.E, t.E),
            (self.rho, t.rho),
            (self.nu, t.nu),
            (self.loss, t.loss),
            (self.mode_m, t.m),
            (self.mode_n, t.n),
            (self.drive_x, t.drive_x),
            (self.drive_y, t.drive_y),
            (self.f_ratio, t.f_ratio),
            (self.coupling, t.coupling),
            (self.zeta1, t.zeta1),
            (self.zeta2, t.zeta2),
            (self.drive_ratio, t.drive_ratio),
            (self.h2, t.h2),
            (self.a2, t.a2),
            (self.loss2, t.loss2),
            (self.volume, t.volume),
            (self.t60, t.t60),
        ):
            set_quietly(box, value)
        self.trials.show_note(t.note)
        self.tabs.setCurrentIndex(t.tab)
        self._on_panel()

    @property
    def plate(self) -> Plate:
        return Plate(
            self.side_a.value(),
            self.side_b.value(),
            self.thickness.value() / 1000,
            Material(self.E.value() * 1e9, self.nu.value(), self.rho.value()),
        )

    def _on_panel(self) -> None:
        p = self.plate
        self.fc = critical_frequency(p)
        self.info.setText(
            f"D = {sig(p.rigidity, 4)} N·m, m″ = ρh = {sig(p.surface_mass, 4)} kg/m²; f<sub>c</sub> = {fmt(self.fc, 'Hz')}."
        )
        self.modes = None  # worked out when a tab wants them
        self.lazy.stale()
        self._draw_centre()

    def _on_mode(self) -> None:
        self._draw_centre()
        self.lazy.stale(self.radiation_tab)

    def _on_drive(self) -> None:
        self._draw_shape()
        self.lazy.stale(self.driven_tab)
        settle_plots(self)

    def _on_oscillators(self) -> None:
        self.lazy.stale(self.oscillators_tab)

    def _on_sea(self) -> None:
        self.lazy.stale(self.sea_tab)

    # A control turned: as above, the slow tabs' work on their workers (a trial's, Defaults' or a tab shown: now)
    def _panel_changed(self) -> None:
        self._deferring(self._on_panel)

    def _mode_changed(self) -> None:
        self._deferring(self._on_mode)

    def _drive_changed(self) -> None:
        self._deferring(self._on_drive)

    def _sea_changed(self) -> None:
        self._deferring(self._on_sea)

    def _deferring(self, handler: Callable[[], None]) -> None:
        self._deferred = True
        try:
            handler()
        finally:
            self._deferred = False

    def _work(self, tab: QtWidgets.QWidget, job: Callable[[], object]) -> None:
        """`tab`'s slow part: on its worker after a control's change, else now (the reader waits for a trial)."""
        if self._deferred:
            self.workers[tab].request(job)
        else:
            self.workers[tab].now(job)

    def _keep_modes(self, plate: Plate, modes: ModeSet) -> None:
        if plate == self.plate:  # not a panel since changed
            self.modes = modes

    @property
    def oscillators(self) -> Oscillators:
        return Oscillators(F1, F1 * self.f_ratio.value(), self.zeta1.value(), self.zeta2.value(), self.coupling.value())

    @property
    def network(self) -> Network:
        p = self.plate
        plate2 = Plate(self.a2.value(), p.b, self.h2.value() / 1000, p.material)
        return Network(p, plate2, self.loss.value(), self.loss2.value(), p.b, self.volume.value(), self.t60.value())

    @property
    def f_top(self) -> float:
        """The plots' top frequency: 2.5 f_c, at most 20 kHz."""
        return min(F_TOP, max(2.5 * self.fc, 400.0))

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.shape_image.setLookupTable(
            pg.ColorMap(
                [0.0, 0.5, 1.0], [pg.mkColor(c.mass[0]), pg.mkColor(c.background), pg.mkColor(c.force)]
            ).getLookupTable(nPts=256)
        )
        self.nodal.setPen(pg.mkPen(c.strong, width=2))
        self.outline.setPen(pg.mkPen(c.structure, width=2))
        mark(self.drive_dot, c.strong, width=3)
        dotted = pg.mkPen(c.grey, width=1, style=QtCore.Qt.PenStyle.DotLine)
        dashed = QtCore.Qt.PenStyle.DashLine
        self.kb_item.setPen(pg.mkPen(c.mass[0], width=2))
        self.k_item.setPen(pg.mkPen(c.force, width=2))
        for line in (self.kx_line, self.ky_line):
            line.setPen(dotted)
            line.label.setColor(c.muted)
        for line in (self.fc_line, self.one_fc, self.all_fc, self.power_fc, self.tl_fc):
            line.setPen(pg.mkPen(c.faint, width=1, style=dashed))
        self.fc_line.label.setColor(c.muted)
        self.tl_fc.label.setColor(c.muted)
        mark(self.mode_dot, c.strong, filled=True)
        self.one_item.setPen(pg.mkPen(c.mass[0], width=2))
        self.one_low.setPen(pg.mkPen(c.grey, width=2, style=dashed))
        mark(self.one_dot, c.strong, filled=True)
        for item, color in zip(self.parity_items, (c.mass[0], c.mass[1], c.mass[3])):
            mark(item, color, filled=True)
        self.band_item.setPen(pg.mkPen(c.strong, width=2))
        self.maidanik_item.setPen(pg.mkPen(c.force, width=2, style=dashed))
        self.wave_item.setPen(pg.mkPen(c.grey, width=1, style=dashed))
        self.input_item.setPen(pg.mkPen(c.mass[0], width=1))
        self.radiated_item.setPen(pg.mkPen(c.mass[1], width=1))
        self.input_band.setPen(pg.mkPen(c.mass[0], width=3))
        self.radiated_band.setPen(pg.mkPen(c.mass[1], width=3))
        self.input_inf.setPen(pg.mkPen(c.strong, width=2, style=dashed))
        self.v2_item.setPen(pg.mkPen(c.mass[0], width=1))
        self.v2_band.setPen(pg.mkPen(c.mass[0], width=3))
        self.v2_inf.setPen(pg.mkPen(c.strong, width=2, style=dashed))
        self.tl_item.setPen(pg.mkPen(c.mass[0], width=2))
        self.mass_item.setPen(pg.mkPen(c.grey, width=2, style=dashed))
        self.flow_line.setPen(pg.mkPen(c.strong, width=2))
        mark(self.flow_dots, c.mass[0], filled=True)
        mark(self.flow_now, c.force, width=3)
        for line in (self.flow_zero, self.flow_zero_v):
            line.setPen(pg.mkPen(c.faint, width=1))
        self.beta_line.setPen(pg.mkPen(c.strong, width=2))
        mark(self.beta_dots, c.mass[0], filled=True)
        mark(self.beta_now, c.force, width=3)
        for item, color, style in zip(
            self.eta_items,
            (c.mass[0], c.mass[1], c.mass[0], c.mass[1], c.grey),
            (None, None, dashed, dashed, QtCore.Qt.PenStyle.DotLine),
        ):
            item.setPen(pg.mkPen(color, width=2) if style is None else pg.mkPen(color, width=2, style=style))
        self.sea_v1.setPen(pg.mkPen(c.mass[0], width=3))
        self.sea_v2.setPen(pg.mkPen(c.mass[1], width=3))
        self.sea_alone.setPen(pg.mkPen(c.mass[0], width=1, style=dashed))
        self.room_item.setPen(pg.mkPen(c.force, width=3))
        for item, color in zip(self.room_from, (c.mass[0], c.mass[1])):
            item.setPen(pg.mkPen(color, width=1, style=dashed))
        self._draw_centre()
        self.lazy.stale()

    def _draw_centre(self) -> None:
        self._draw_shape()
        self._draw_waves()
        settle_plots(self)

    def _draw_shape(self) -> None:
        p = self.plate
        m, n = int(self.mode_m.value()), int(self.mode_n.value())
        x = np.linspace(0, p.a, GRID)
        y = np.linspace(0, p.b, max(3, int(GRID * p.b / p.a)))
        w = rect_shape(PlateMode(m, n, 0.0), p, x, y)
        self.shape_image.setImage(w, levels=(-1, 1), autoLevels=False)
        rect = QtCore.QRectF(0, 0, p.a, p.b)
        self.shape_image.setRect(rect)
        self.nodal.setData(w)
        self.outline.setData([0, p.a, p.a, 0, 0], [0, 0, p.b, p.b, 0])
        self.drive_dot.setData([self.drive_x.value() * p.a], [self.drive_y.value() * p.b])
        self.shape_plot.setXRange(0, p.a, padding=0.04)
        self.shape_plot.setYRange(0, p.b, padding=0.04)

    def _mode_freq(self, m: int, n: int) -> float:
        p = self.plate
        return math.pi**2 * ((m / p.a) ** 2 + (n / p.b) ** 2) * p.scale / TWO_PI

    def _draw_waves(self) -> None:
        p = self.plate
        m, n = int(self.mode_m.value()), int(self.mode_n.value())
        f = np.geomspace(F_LOW, self.f_top, 200)
        self.kb_item.setData(f, bending_wavenumber(p, f))
        self.k_item.setData(f, TWO_PI * f / AIR.c)
        kx, ky = m * math.pi / p.a, n * math.pi / p.b
        self.kx_line.setPos(math.log10(kx))
        self.ky_line.setPos(math.log10(ky))
        self.fc_line.setPos(math.log10(self.fc))
        fmn = self._mode_freq(m, n)
        self.mode_dot.setData([fmn], [math.hypot(kx, ky)])
        self.wave_plot.setXRange(math.log10(F_LOW), math.log10(self.f_top), padding=0)
        k_lo = min(TWO_PI * F_LOW / AIR.c, float(bending_wavenumber(p, F_LOW)))
        k_hi = max(TWO_PI * self.f_top / AIR.c, float(bending_wavenumber(p, self.f_top)), kx, ky)
        self.wave_plot.setYRange(math.log10(k_lo), math.log10(k_hi), padding=0.05)
        sigma = float(modal_efficiency(p, np.array([m]), np.array([n]), fmn)[0, 0])
        self.readout.setText(
            f"Mode ({m}, {n}) at {fmt(fmn, 'Hz')}: k<sub>x</sub> = {sig(kx)}, k<sub>y</sub> = {sig(ky)} rad/m against "
            f"sound's k = {sig(TWO_PI * fmn / AIR.c)}; {classify(p, m, n, fmn)}, σ = {sig(sigma)}. "
            f"Critical frequency f<sub>c</sub> = {fmt(self.fc, 'Hz')}."
        )

    def _draw_radiation(self) -> None:
        m, n = int(self.mode_m.value()), int(self.mode_n.value())
        self._work(self.radiation_tab, functools.partial(view.radiation, self.plate, m, n, self.f_top, self.modes))

    def _show_radiation(self, r: view.Radiation) -> None:
        self._keep_modes(r.plate, r.modes)
        p = r.plate
        m, n = int(self.mode_m.value()), int(self.mode_n.value())
        top = self.f_top
        f, one = r.one
        self.one_item.setData(f, one)
        if m % 2 and n % 2:
            low = low_frequency_efficiency(p, m, n, f)
            keep = low < 3.0
            self.one_low.setData(f[keep], low[keep])
        else:
            self.one_low.setData([], [])
        fmn = self._mode_freq(m, n)
        if F_LOW <= fmn <= top:
            self.one_dot.setData([fmn], [float(modal_efficiency(p, np.array([m]), np.array([n]), fmn)[0, 0])])
        else:
            self.one_dot.setData([], [])
        for line in (self.one_fc, self.all_fc):
            line.setPos(math.log10(self.fc))
        lo = max(float(one.min()), 1e-9)
        self.one_plot.setXRange(math.log10(F_LOW), math.log10(top), padding=0)
        self.one_plot.setYRange(math.log10(lo), math.log10(max(3.0, float(one.max()))), padding=0.05)

        modes = r.modes
        parity = (modes.m % 2) + (modes.n % 2)  # 2 odd–odd, 1 mixed, 0 even–even
        for item, which in zip(self.parity_items, (2, 1, 0)):
            sel = parity == which
            item.setData(modes.freq[sel], modes.sigma[sel])
        centres = third_octaves(max(F_LOW, 25.0), top)
        avg = resonant_average(modes, centres)
        lo_e, hi_e = band_edges(centres)
        xs, ys = _steps(lo_e, hi_e, avg)
        self.band_item.setData(xs, ys)
        fm = np.geomspace(F_LOW, top, 300)
        self.maidanik_item.setData(fm, maidanik(p, fm))
        above = fm[fm > self.fc * 1.02]
        self.wave_item.setData(above, wave_efficiency(above, self.fc))
        self.all_plot.setXRange(math.log10(F_LOW), math.log10(top), padding=0)
        floor = max(float(np.min(modes.sigma)) if modes.sigma.size else 1e-6, 1e-7)
        self.all_plot.setYRange(math.log10(floor), math.log10(5.0), padding=0.05)
        mid = (modes.freq > 0.25 * self.fc) & (modes.freq < 0.5 * self.fc)
        between = (
            f"From f<sub>c</sub>/4 to f<sub>c</sub>/2 the {int(mid.sum())} modes' mean σ is "
            f"{sig(float(modes.sigma[mid].mean()))}, Maidanik's {sig(float(maidanik(p, 0.5**1.5 * self.fc)))} at "
            "the middle. "
            if mid.any()
            else ""
        )
        self.radiation_note.setText(
            f"{modes.freq.size} modes below {fmt(top, 'Hz')}, {int((modes.freq < self.fc).sum())} of them below "
            f"f<sub>c</sub>. {between}Above f<sub>c</sub> every mode radiates fully: σ → 1."
        )
        settle_plots(self)

    def _draw_driven(self) -> None:
        p = self.plate
        at = (self.drive_x.value() * p.a, self.drive_y.value() * p.b)
        self._work(self.driven_tab, functools.partial(view.driven, p, self.loss.value(), at, self.f_top, self.modes))

    def _show_driven(self, r: view.Driven) -> None:
        self._keep_modes(r.plate, r.modes)
        d = r.drive
        f = d.freq
        self.input_item.setData(f, np.maximum(d.input_power, 1e-30))
        self.radiated_item.setData(f, np.maximum(d.radiated_power, 1e-30))
        self.input_inf.setData([f[0], f[-1]], [d.infinite_input, d.infinite_input])
        self.v2_item.setData(f, d.mean_square_velocity)
        self.v2_inf.setData(f, d.infinite_velocity)
        centres = third_octaves(max(F_LOW * 1.12, 25.0), f[-1] / 1.12)
        lo, hi = band_edges(centres)
        means = [_band_means(f, values, lo, hi) for values in (d.input_power, d.radiated_power, d.mean_square_velocity)]
        for item, values in zip((self.input_band, self.radiated_band, self.v2_band), means):
            xs, ys = _steps(lo, hi, values)
            item.setData(xs, ys)
        self.power_fc.setPos(math.log10(self.fc))
        top = math.log10(f[-1])
        self.power_plot.setXRange(math.log10(F_LOW), top, padding=0)
        self.velocity_plot.setXRange(math.log10(F_LOW), top, padding=0)
        hi_p = float(np.max(d.input_power))
        self.power_plot.setYRange(math.log10(hi_p) - 8, math.log10(hi_p) + 0.3, padding=0)
        v2 = d.mean_square_velocity
        self.velocity_plot.setYRange(math.log10(float(v2.min())), math.log10(float(v2.max())), padding=0.05)
        p, eta = r.plate, self.loss.value()
        parts = []
        for at in (0.25 * self.fc, 1.5 * self.fc):
            if at <= f[-1]:
                rad = radiation_loss_factor(p, at)
                parts.append(
                    f"{sig(rad, 2)} at {fmt(at, 'Hz')}, the sound {sig(10 * math.log10(1 + eta / rad))} dB below the input"
                )
        cut = f" (to {fmt(f[-1], 'Hz')}: {MAX_MODES} modes)" if r.top < self.f_top else ""
        self.driven_note.setText(
            f"The infinite plate takes F²/16√(Dρh) = {fmt(d.infinite_input, 'W')} from 1 N. The radiation's own loss "
            f"factor ρcσ/ωm″ (Maidanik's σ) against η = {sig(eta)}: "
            + "; ".join(parts)
            + f". The modes' mutual radiation is left out{cut}."
        )
        settle_plots(self)

    def _draw_transmission(self) -> None:
        p, eta = self.plate, self.loss.value()
        f_dip = coincidence_dip(p, eta)[0]
        f = np.sort(np.append(np.geomspace(F_LOW * 2.5, F_TOP, 260), f_dip))  # the dip's bottom, too
        tl = transmission_loss(p, eta, f)
        self.tl_item.setData(f, tl)
        self.mass_item.setData(f, mass_law(p, f))
        self.tl_fc.setPos(math.log10(self.fc))
        self.tl_plot.setXRange(math.log10(f[0]), math.log10(f[-1]), padding=0)
        self.tl_plot.setYRange(max(0.0, float(tl.min()) - 5), float(mass_law(p, f[-1])) + 5, padding=0)
        f_dip, tl_dip = coincidence_dip(p, eta)
        at500 = float(transmission_loss(p, eta, 500.0)[0])
        self.tl_note.setText(
            f"m″ = {sig(p.surface_mass)} kg/m². At 500 Hz: {sig(at500)} dB from every angle, "
            f"{sig(float(mass_law(p, 500.0)))} dB at normal incidence. f<sub>c</sub> = {fmt(self.fc, 'Hz')}, and the "
            f"coincidence dip's bottom {sig(tl_dip)} dB at {fmt(f_dip, 'Hz')}; above it the TL rises about 9 dB an "
            "octave, more with more damping."
        )
        settle_plots(self)

    def _draw_oscillators(self) -> None:
        osc = self.oscillators
        beta = coupling_beta(osc)
        pairs = [oscillator_pair(osc, 1.0, float(r)) for r in DRIVE_RATIOS]
        diff = np.array([r.E1 - r.E2 for r in pairs])
        self.flow_dots.setData(diff, [r.flow for r in pairs])
        span = np.array([min(0.0, float(diff.min())), max(0.0, float(diff.max()))])
        self.flow_line.setData(span, beta * span)
        ratio = self.drive_ratio.value()
        now = oscillator_pair(osc, 1.0, ratio)
        self.flow_now.setData([now.E1 - now.E2], [now.flow])

        tune = self.f_ratio.value()
        lo, hi = min(0.5, tune / 1.1), max(2.0, tune * 1.1)
        curve = np.linspace(lo, hi, 400)
        self.beta_line.setData(curve, [coupling_beta(_retuned(osc, r)) for r in curve])
        dots = RATIO_DOTS[(RATIO_DOTS >= lo) & (RATIO_DOTS <= hi)]
        exact = []
        for r in dots:
            one = oscillator_pair(_retuned(osc, float(r)), 1.0, 0.0)
            exact.append(one.flow / (one.E1 - one.E2))
        self.beta_dots.setData(dots, exact)
        self.beta_now.setData([tune], [beta])
        self.beta_plot.setXRange(lo, hi, padding=0.02)

        d1, d2 = osc.deltas
        measured = now.flow / (now.E1 - now.E2) if now.E1 != now.E2 else beta
        self.osc_note.setText(
            f"f₂ = {fmt(osc.f2, 'Hz')}. With P₂/P₁ = {sig(ratio)}: E₁ = {fmt(now.E1, 'J')}, E₂ = {fmt(now.E2, 'J')}, "
            f"and {fmt(abs(now.flow), 'W')} flows from oscillator {1 if now.flow >= 0 else 2} to "
            f"{2 if now.flow >= 0 else 1}: P₁₂/(E₁ − E₂) = {sig(measured, 5)}/s, Lyon's β = {sig(beta, 5)}/s, the same for "
            f"every drive. Against the damping rates Δ₁ = {sig(d1)}/s and Δ₂ = {sig(d2)}/s, β is "
            f"{sig(100 * beta / min(d1, d2))} % of the smaller."
        )
        settle_plots(self)

    def _draw_sea(self) -> None:
        self._work(self.sea_tab, functools.partial(view.sea, self.network))

    def _show_sea(self, s: view.Sea) -> None:
        net = self.network
        r = s.response
        f = r.centres
        for item, (i, j) in zip(self.eta_items, ((0, 1), (1, 0), (0, 2), (1, 2), (1, 1))):
            item.setData(f, r.eta[:, i, j])
        shown = r.eta[:, [0, 1, 0, 1, 1], [1, 0, 2, 2, 1]]
        self.eta_plot.setYRange(
            math.log10(float(shown.min()) / 2), math.log10(float(shown.max()) * 20), padding=0
        )  # room above for the legend
        lo, hi = band_edges(f)
        for item, values in ((self.sea_v1, r.velocity[:, 0]), (self.sea_v2, r.velocity[:, 1])):
            item.setData(*_steps(lo, hi, values))
        self.sea_alone.setData(f, r.input_power / (TWO_PI * f * net.loss1 * r.masses[0]))
        spl = _spl(r.pressure)
        self.room_item.setData(*_steps(lo, hi, spl))
        for item, alone in zip(self.room_from, s.alone):
            item.setData(*_steps(lo, hi, _spl(alone.pressure)))
        for p_ in (self.eta_plot, self.sea_v_plot, self.room_plot):
            p_.setXRange(math.log10(lo[0]), math.log10(hi[-1]), padding=0)
        top = float(max(spl.max(), 0.0))
        self.room_plot.setYRange(top - 40, top + 5, padding=0)
        self.sea_note.setText(_sea_note(net, r))
        settle_plots(self)


def _above(level: float) -> str:
    return f"{sig(abs(level), 2)} dB {'above' if level >= 0 else 'below'}"


def _retuned(osc: Oscillators, ratio: float) -> Oscillators:
    return Oscillators(osc.f1, osc.f1 * ratio, osc.zeta1, osc.zeta2, osc.coupling, osc.m1, osc.m2)


def _spl(pressure: np.ndarray) -> np.ndarray:
    """10 log ⟨p²⟩/p_ref², p_ref = 20 µPa."""
    return 10.0 * np.log10(np.maximum(pressure, 1e-30) / P_REF**2)


def _first_band(centres: np.ndarray, modes: np.ndarray, at_least: float = 3.0) -> str:
    """The lowest band holding `at_least` modes (the count grows with frequency)."""
    ok = np.flatnonzero(modes >= at_least)
    return fmt(float(centres[ok[0]]), "Hz") if ok.size else "nowhere below 10 kHz"


def _sea_note(net: Network, r: NetworkResponse) -> str:
    i = int(np.argmin(np.abs(r.centres - SEA_AT)))
    f = float(r.centres[i])
    eta, n, E = r.eta[i], r.density[i], r.energy[i]
    tau = junction_transmission(net.plate1, net.plate2, f)
    v2 = r.velocity[i]
    share = (E[1] / n[1]) / (E[0] / n[0])
    flow = r.flow[i]
    into_room = flow[0, 2] + flow[1, 2]
    width = band_edges(r.centres)[1] - band_edges(r.centres)[0]
    counts = r.density * width[:, None]
    return (
        f"At {fmt(f, 'Hz')}: τ̄₁₂ = {sig(tau)} across the corner, so η₁₂ = {sig(eta[0, 1])} and η₂₁ = {sig(eta[1, 0])}, "
        f"with n₁η₁₂ = n₂η₂₁ = {sig(n[0] * eta[0, 1])} s (reciprocity). Plate 2's ⟨v²⟩ is "
        f"{_above(10 * math.log10(v2[1] / v2[0]))} plate 1's, its energy per mode {sig(share)} of plate 1's. "
        f"The room: {sig(_spl(r.pressure)[i])} dB, {sig(100 * flow[1, 2] / into_room)} % of its sound by plate 2. "
        f"Plate 1's 1 N puts in {fmt(r.input_power[i], 'W')}. SEA wants several modes in each band: three or more "
        f"from {_first_band(r.centres, counts[:, 0])} on plate 1, {_first_band(r.centres, counts[:, 1])} on plate 2."
    )


def _steps(lo: np.ndarray, hi: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A level line across each band (draw with connect="pairs"); bands without a value are left out."""
    ok = np.isfinite(values)
    xs = np.column_stack((lo[ok], hi[ok])).ravel()
    return xs, np.repeat(values[ok], 2)


def _band_means(f: np.ndarray, values: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Each band's mean over the frequencies in it (NaN for a band with none)."""
    out = np.full(lo.size, np.nan)
    for i, (a, b) in enumerate(zip(lo, hi)):
        sel = (f >= a) & (f < b)
        if sel.any():
            out[i] = float(values[sel].mean())
    return out
