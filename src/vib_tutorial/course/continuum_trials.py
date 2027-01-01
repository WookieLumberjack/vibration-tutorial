"""Continuous systems' Things to try, practice problems, tips and notes (#478 item 7).

Its state is `view_models/continuum.py`'s `ContinuumState`; the app's page (`native/app/src/continuum_page.rs`) binds
its controls to the Rust mirror of it and runs it live. A trial is a setup to go back to: the medium and its mesh,
plucked, tapped or shaken from t = 0, and what to look for. Its prediction is asked only once the reader has handled the
run (the app's `TrialBox`, `native/app/src/trials.rs`), about a case they haven't tried.

Working on it: `tests/numbers/test_numbers_continuum.py` checks the trials' numbers, `tests/test_practice.py` the problems.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..core.beams_plates import Beam, Material, Plate, Theory, beam_frequencies, rect_modes
from ..core.continuum import Continuum, End, FEModel, Kind, Scheme, errors, flexible_hz
from ..core.practice import (
    Prediction,
    Problem,
    Question,
    Requirement,
    at_least,
    at_most,
    kept,
    number,
    pick,
    rounded,
)
from ..view_models.continuum import (
    TAB_DENSITY,
    TAB_ERRORS,
    ContinuumState,
    Masses,
    Medium,
    Start,
)
from ..view_models.text import number as sig
from . import continuum_figures
from .links import load_notes, page_link
from .trials_text import trials_html

TWO_PI = 2 * math.pi
STEEL = Material()
RULER: dict[str, Any] = dict(
    medium=Medium.BEAM,
    length=0.3,
    left=End.CLAMPED,
    right=End.FREE,
    modulus=210e9,
    density=7850.0,
    width=0.025,
    depth=0.001,
    elements=8,
)
DEEP_BEAM: dict[str, Any] = dict(
    medium=Medium.BEAM, length=1.0, left=End.PINNED, right=End.PINNED, width=0.05, depth=0.1, elements=20
)
PLATE: dict[str, Any] = dict(medium=Medium.RECT, length=0.6, side=0.4, thickness=0.003)

TRIALS = (
    ContinuumState(
        "A string in beads",
        "A guitar's low E string, 648 mm at 73 N, plucked near one end, beside the same string as 12 beads (lumped "
        "masses). Both start from the same shape, <then>but the beads' harmonics are flat, more the higher they go (the "
        "6th 10.0 % low), so their kink falls behind the string's and smears. Drag the string to pluck it again, "
        "or add elements.",
        start=Start.PLUCK,
        start_at=0.2,
    ),
    ContinuumState(
        "Building the dispersion curve",
        "Shake the left end at 200 Hz and wait: once each body's swing settles, its wavenumber lands on the plot, "
        "the string's at <m>κ = ω/c</m> = 11.8 rad/m and the beads' a little further on. Drag the frequency line "
        "up the plot and each new frequency lands a pair; the beads' bend away from the string's line.",
        shake=True,
        freq_hz=200.0,
        predict=Prediction(
            "Shaken at 200 Hz, well below the beads' cut-off at 629.5 Hz. Against the string's wave, the beads' is…",
            ("longer", "the same", "a little shorter"),
            2,
            ordered=True,
            why=(
                "The beads are the string's mass lumped: well below the cut-off they carry nearly the string's wave, "
                "and a little shorter, not longer.",
                "Nearly, but the lumping slows the wave a little: the beads' wavenumber lands a little beyond the "
                "string's.",
                "",
            ),
        ),
    ),
    ContinuumState(
        "Past the cut-off",
        "Shaken at 700 Hz, above the beads' cut-off at 629.5 Hz: <then>the string carries the wave, but on the beads "
        "the shaking dies within a few beads, each swinging against its neighbors. Its point lands hollow, at "
        "<m>κ = π/Δx</m>: a wave that doesn't travel.",
        shake=True,
        freq_hz=700.0,
        theory=True,
        predict=Prediction(
            "The string and its 12 beads shaken at 700 Hz, above the beads' cut-off of 629.5 Hz. What do the beads do?",
            (
                "They carry the wave as the string does",
                "The shaking dies within a few beads",
                "They resonate, and the swing grows",
            ),
            1,
            why=(
                "Above the cut-off a chain of beads carries no wave: each bead swings against its neighbors, and "
                "the shaking dies within a few beads.",
                "",
                "No mode lies up there to resonate: the beads' highest frequency is the cut-off, and above it the "
                "shaking dies along the chain.",
            ),
        ),
    ),
    ContinuumState(
        "A ruler's overtones",
        "300 mm of a 1 mm steel ruler over a desk's edge, flicked at its tip: <then>9.28 Hz, then 58.2 and 163 Hz, "
        "not whole multiples. A beam's waves are dispersive, <m>ω = κ<sup>2</sup>√(EI/ρA)</m>, so the short ones run "
        "ahead and the flick's shape doesn't come back.",
        start=Start.PLUCK,
        start_at=1.0,
        **RULER,
    ),
    ContinuumState(
        "A thick beam",
        "A steel beam 100 mm deep on a 1 m span, by Timoshenko's theory (shear and the sections' turning), "
        "shaken at 5 kHz. <then>Its wave is 17.0 rad/m, shorter than the mesh's 14.5 (its elements are "
        "Euler–Bernoulli's): it travels slower. Clear <i>Thick</i> and the beam's point joins the mesh's on "
        "Euler–Bernoulli's parabola.",
        shake=True,
        freq_hz=5000.0,
        thick=True,
        theory=True,
        **DEEP_BEAM,
    ),
    ContinuumState(
        "A joint and a matched end",
        "A string joined halfway to a heavier one (twice the impedance), ending on a dashpot matched to it. A tap "
        "sends a front each way; at the joint a third comes back upside down (<m>R</m> = −1/3) and two thirds go "
        "on, and the dashpot takes what reaches it without an echo. Drag the joint along, or take the mesh down to 20 "
        "elements: the tap is then narrower than a few beads, and the mesh sheds its short waves behind each front.",
        start=Start.TAP,
        start_at=0.2,
        right=End.FREE,
        matched=True,
        joint=True,
        elements=120,
        predict=Prediction(
            "Joined halfway to a string twice the impedance (heavier), what comes back from the joint?",
            ("A third of it, upright", "A third of it, upside down", "Nothing"),
            1,
            why=(
                "Upright is into something lighter. Into a heavier string R = (Z₁ − Z₂)/(Z₁ + Z₂) = (1 − 2)/(1 + 2) "
                "is negative.",
                "",
                "Only matched impedances pass a wave whole. Here R = (1 − 2)/(1 + 2) = −1/3.",
            ),
        ),
    ),
    ContinuumState(
        "Two masses a cell",
        "The beads alternating light and heavy (3 to 1): a chain with two masses a cell. <then>Its waves come in two "
        "branches with a gap between, 363.5 to 629.5 Hz here. Shaken at 500 Hz, in the gap, no wave travels: "
        "the shaking dies along the chain. Drag the frequency below or above the gap.",
        masses=Masses.TWO,
        cell_ratio=3.0,
        shake=True,
        freq_hz=500.0,
        theory=True,
    ),
    ContinuumState(
        "A plate's nodal lines",
        "A steel plate 600 × 400 mm, 3 mm thick, simply supported, pushed at a point at 266 Hz, near its mode "
        "(2, 2) at 266.3 Hz: <then>the steady pattern is that mode's, still along the two nodal lines that cross it. "
        "Drag the frequency to 368.8 Hz, mode (3, 2), and see the lines move. The Modes per hertz tab counts "
        "its modes.",
        shake=True,
        freq_hz=266.0,
        tab=TAB_DENSITY,
        **PLATE,
    ),
)


# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.


def _string(length: float = 1.0, tension: float = 100.0, line_density: float = 0.01) -> Continuum:
    return Continuum(Kind.STRING, length, End.FIXED, End.FIXED, tension=tension, line_density=line_density)


def _of(c: Continuum, elements: int = 12, **more) -> dict:
    """A 1D medium's state's fields (a problem's setup)."""
    medium = {Kind.STRING: Medium.STRING, Kind.BAR: Medium.BAR, Kind.BEAM: Medium.BEAM}[c.kind]
    return dict(
        medium=medium,
        length=c.length,
        left=c.left,
        right=c.right,
        tension=c.tension,
        line_density=c.line_density,
        modulus=c.modulus,
        density=c.density,
        width=c.width,
        depth=c.depth,
        elements=elements,
        **more,
    )


def _string_fundamental(rng: np.random.Generator) -> Question:
    length = pick(rng, (0.33, 0.5, 0.65, 1))
    tension = pick(rng, (50, 70, 100, 150))
    mu = pick(rng, (1, 2, 5, 10))  # g/m
    c = _string(length, tension, mu / 1e3)
    f = float(c.exact_hz(1)[0])
    return Question(
        f"A string {sig(length, 6)} m long, fixed at both ends, under {sig(tension, 6)} N, weighing {sig(mu, 6)} "
        "g/m. What is its fundamental frequency?",
        f,
        f"c = √(T/μ) = √({sig(tension, 6)}/{number(mu / 1e3)}) = {number(c.speed)} m/s, and half a wavelength "
        f"fits: f<sub>1</sub> = c/2L = {number(f)} Hz, the overtones whole multiples.",
        unit="Hz",
        setup=_of(c),
    )


def _bar_fundamental(rng: np.random.Generator) -> Question:
    length = pick(rng, (0.5, 1, 2, 3))
    c = Continuum(Kind.BAR, length, End.FIXED, End.FREE, modulus=210e9, density=7850.0, width=0.02, depth=0.02)
    f = float(c.exact_hz(1)[0])
    return Question(
        f"A steel bar (E = 210 GPa, ρ = 7850 kg/m³) {sig(length, 6)} m long is fixed at one end and free at the "
        "other. What is its first axial natural frequency?",
        f,
        f"c = √(E/ρ) = {number(c.speed)} m/s; fixed–free, a quarter wavelength fits: f<sub>1</sub> = c/4L = "
        f"{number(f)} Hz (then 3, 5, 7 times it).",
        unit="Hz",
        setup=_of(c, 10),
    )


def _cantilever_second(rng: np.random.Generator) -> Question:
    f1 = pick(rng, (5, 10, 12, 20, 50))
    beam = Continuum(Kind.BEAM, 1.0, End.CLAMPED, End.FREE)
    ratio = float(beam.exact_hz(2)[1] / beam.exact_hz(1)[0])
    return Question(
        f"A cantilever's first bending mode is at {sig(f1, 6)} Hz. Where is its second?",
        f1 * ratio,
        f"cos βL cosh βL = −1 gives β<sub>1</sub>L = 1.875 and β<sub>2</sub>L = 4.694, and ω ∝ β²: "
        f"f<sub>2</sub> = (4.694/1.875)² f<sub>1</sub> = {number(ratio)} × {sig(f1, 6)} = {number(f1 * ratio)} Hz. "
        "A beam's overtones are no multiples.",
        unit="Hz",
        setup=_of(beam, 8, mode=2, tab=TAB_ERRORS),
    )


def _lumped_mode(rng: np.random.Generator) -> Question:
    n_el = int(pick(rng, (4, 6, 8, 12)))
    n = int(pick(rng, (1, 2, 3)))
    c = _string()
    f = float(flexible_hz(FEModel(c, n_el, Scheme.LUMPED))[n - 1])
    exact = float(c.exact_hz(n)[-1])
    return Question(
        f"A string fixed at both ends (c = 100 m/s, 1 m long) is modeled as {n_el} lumped elements (beads on "
        f"springs). Where does the model put mode {n}?",
        f,
        f"The mesh's modes sit on its dispersion curve at the exact κ<sub>n</sub> = nπ/L: ω = (2c/Δx) sin(κΔx/2) "
        f"with Δx = {number(1 / n_el)} m, so f = (c/πΔx) sin(nπ/2N) = {number(f)} Hz, below the exact "
        f"{number(exact)} Hz by {number(100 * (1 - f / exact))} %.",
        unit="Hz",
        tolerance=0.005,
        setup=_of(c, n_el, mode=n, tab=TAB_ERRORS),
    )


def _cut_off(rng: np.random.Generator) -> Question:
    n_el = int(pick(rng, (5, 10, 20, 50)))
    speed = pick(rng, (100, 200, 343))
    h = 1.0 / n_el
    f = speed / (math.pi * h)
    return Question(
        f"A 1 m string with a wave speed of {sig(speed, 6)} m/s is cut into {n_el} lumped elements. What is the "
        "highest frequency a wave on the endless chain of such elements can have (its cut-off)?",
        f,
        f"ω = (2c/Δx) sin(κΔx/2) tops out at κΔx = π: ω = 2c/Δx, f = c/πΔx = {sig(speed, 6)}/(π × {number(h)}) = "
        f"{number(f)} Hz. Nothing faster travels on the mesh.",
        unit="Hz",
        setup=_of(_string(), n_el, theory=True),
    )


def _matched_dashpot(rng: np.random.Generator) -> Question:
    tension = pick(rng, (50, 100, 200))
    mu = pick(rng, (1, 5, 10))
    z = math.sqrt(tension * mu / 1e3)
    return Question(
        f"A string under {sig(tension, 6)} N weighing {sig(mu, 6)} g/m ends on a dashpot. What dashpot "
        "coefficient lets a wave arrive without reflecting at all?",
        z,
        f"An end reflects (Z − c<sub>d</sub>)/(Z + c<sub>d</sub>) of a wave, so none when c<sub>d</sub> = Z, the "
        f"string's impedance √(Tμ) = √({sig(tension, 6)} × {number(mu / 1e3)}) = {number(z)} N·s/m: it takes the "
        "wave as an endless string would.",
        unit="N·s/m",
    )


def _consistent_side(rng: np.random.Generator) -> Question:
    bar = Continuum(Kind.BAR, 1.0, End.FIXED, End.FREE, modulus=210e9, density=7850.0, width=0.02, depth=0.02)
    return Question(
        "A bar is meshed with consistent masses (the finite element method's). Where do its frequencies lie?",
        0,
        "Above the exact ones, every one: the consistent mesh is a Rayleigh–Ritz model, and Rayleigh–Ritz "
        "frequencies are upper bounds. (Lumped masses come out below.)",
        choices=("Above the exact ones", "Below the exact ones", "Some above, some below"),
        why=(
            "",
            "That's the lumped mesh. Consistent masses make the mesh a Rayleigh–Ritz model, whose frequencies are "
            "upper bounds.",
            "A Rayleigh–Ritz model's frequencies are each above the exact one they stand for, every one.",
        ),
        setup=_of(bar, 10, masses=Masses.CONSISTENT, tab=TAB_ERRORS),
        predict=True,
    )


def _halved_elements(rng: np.random.Generator) -> Question:
    return Question(
        "A string's lumped mesh is refined to elements half as long. What happens to its low modes' frequency errors?",
        0,
        "They fall to a quarter: the lumped error is −(κΔx)²/24 for long waves, second order in Δx. (The mixed "
        "mass's falls 16 times.)",
        choices=("They fall to a quarter", "They halve", "They fall 16 times"),
        why=(
            "",
            "The lumped mesh's error is second order in the element's length, (κΔx)²/24: half the length, a "
            "quarter of the error.",
            "That's the mixed mass, whose error is fourth order. The lumped mesh's is second order: a quarter.",
        ),
        setup=_of(_string(), 24, tab=TAB_ERRORS),
        predict=True,
    )


def _beam_overtones(rng: np.random.Generator) -> Question:
    return Question(
        "A guitar string's overtones are whole multiples of its fundamental. Are a cantilever beam's?",
        0,
        "No: 1 : 6.27 : 17.5. Bending waves are dispersive, ω = κ²√(EI/ρA), and the clamped and free ends give a "
        "transcendental equation for κ, not a whole number of half wavelengths.",
        choices=("No: 1 : 6.27 : 17.5", "Yes: 1 : 2 : 3", "Yes, the odd ones: 1 : 3 : 5"),
        why=(
            "",
            "That's a string's: its waves travel at one speed whatever their length. Bending waves are "
            "dispersive, ω = κ²√(EI/ρA), so a beam's overtones spread far wider and aren't whole multiples.",
            "Odd multiples are a string or bar fixed at one end and free at the other. Bending waves are "
            "dispersive, ω = κ²√(EI/ρA), and a beam's overtones spread far wider.",
        ),
        setup=_of(Continuum(Kind.BEAM, 1.0, End.CLAMPED, End.FREE), 8, start=Start.PLUCK, start_at=1.0),
        predict=True,
    )


def _mesh_spec(rng: np.random.Generator) -> Question:
    n = int(pick(rng, (2, 3, 5)))
    most = pick(rng, (0.5, 1, 2))
    c = _string()
    fewest = next(N for N in range(n + 1, 201) if abs(errors(FEModel(c, N, Scheme.LUMPED))[1][n - 1]) * 100 <= most)

    def goal(t: ContinuumState):
        string = t.medium is Medium.STRING and t.left is End.FIXED and t.right is End.FIXED and not t.matched
        m = Continuum(Kind.STRING, t.length, End.FIXED, End.FIXED, tension=t.tension, line_density=t.line_density)
        found = errors(FEModel(m, t.elements, Scheme.LUMPED))[1]
        err = abs(found[n - 1]) * 100 if found.size >= n else 100.0
        return (
            Requirement("A string fixed at both ends", f"{t.medium.value}, {t.left.value}–{t.right.value}", string),
            at_most(f"The lumped mesh's error in mode {n}", err, most, "%"),
            at_most("Elements", t.elements, fewest),
        )

    return Question(
        f"Mesh a string fixed at both ends with lumped masses: the fewest elements that get mode {n} within "
        f"{sig(most, 6)} %.",
        0,
        f"The lumped error is about −(κΔx)²/24 with κ = nπ/L and Δx = L/N: (nπ/N)²/24 ≤ {sig(most / 100, 6)} needs "
        f"N ≥ nπ/√(24 × {sig(most / 100, 6)}) ≈ {number(n * math.pi / math.sqrt(24 * most / 100))}, so {fewest} "
        "elements (the Mesh error tab plots the errors).",
        setup=_of(c, n + 1, mode=n, tab=TAB_ERRORS),
        goal=goal,
        design=_of(c, fewest, mode=n, tab=TAB_ERRORS),
    )


def _rect_plate(rng: np.random.Generator) -> tuple[float, float, float]:
    return pick(rng, (0.4, 0.5, 0.6, 1)), pick(rng, (0.3, 0.4, 0.5)), pick(rng, (1, 2, 3, 5))


def _plate(a: float, b: float, h_mm: float, **more) -> dict:
    return dict(medium=Medium.RECT, length=a, side=b, thickness=h_mm / 1000, **more)


def _plate_mode(rng: np.random.Generator) -> Question:
    a, b, h = _rect_plate(rng)
    m, n = int(pick(rng, (1, 2, 3))), int(pick(rng, (1, 2)))
    plate = Plate(a, b, h / 1000, STEEL)
    f = math.pi**2 * (m * m / a**2 + n * n / b**2) * plate.scale / TWO_PI
    return Question(
        f"A steel plate (E = 210 GPa, ν = 0.3, ρ = 7850 kg/m³) {sig(a, 6)} × {sig(b, 6)} m, {sig(h, 6)} mm thick, "
        f"simply supported. At what frequency is its mode ({m}, {n}), {m} half waves along a and {n} along b?",
        f,
        f"D = Eh³/12(1 − ν²) = {number(plate.rigidity)} N·m and ρh = {number(plate.surface_mass)} kg/m², so "
        f"√(D/ρh) = {number(plate.scale)} m²/s; ω = π²({m}²/{sig(a, 6)}² + {n}²/{sig(b, 6)}²) √(D/ρh) = "
        f"{number(TWO_PI * f)} rad/s, f = {number(f)} Hz.",
        unit="Hz",
        setup=_plate(a, b, h, shake=True, freq_hz=rounded(f, 3)),
    )


def _modal_density(rng: np.random.Generator) -> Question:
    a, b, h = _rect_plate(rng)
    plate = Plate(a, b, h / 1000, STEEL)
    density = a * b / 2 / plate.scale
    return Question(
        f"A steel plate {sig(a, 6)} × {sig(b, 6)} m, {sig(h, 6)} mm thick. How many modes does it have per hertz, "
        "high up?",
        density,
        f"N ≈ (S/4π) ω √(ρh/D), so dN/df = (S/2) √(ρh/D) = ({number(a * b)}/2)/{number(plate.scale)} = "
        f"{number(density)} per Hz, whatever the frequency and the shape.",
        unit="per Hz",
        setup=_plate(a, b, h, tab=TAB_DENSITY),
    )


def _euler_beam(rng: np.random.Generator) -> Question:
    length = pick(rng, (1, 2, 3, 5))
    depth = pick(rng, (0.02, 0.05, 0.1))
    n = int(pick(rng, (1, 2, 3)))
    beam = Beam(length, depth, 0.05, STEEL)
    f = float(beam_frequencies(beam, n, Theory.EULER)[-1])
    a = math.sqrt(beam.material.E * beam.inertia / (beam.material.rho * beam.area))
    return Question(
        f"A steel beam {sig(length, 6)} m long and {sig(1000 * depth, 6)} mm deep, simply supported. By "
        f"Euler–Bernoulli, where is its mode {n}?",
        f,
        f"ω = (nπ/L)² √(EI/ρA), and I/A = h²/12 for a rectangle: √(EI/ρA) = h √(E/12ρ) = {number(a)} m²/s, so "
        f"f = ({n}π/{sig(length, 6)})² × that /2π = {number(f)} Hz.",
        unit="Hz",
        setup={**DEEP_BEAM, "length": length, "depth": depth},
    )


def _timoshenko_drop(rng: np.random.Generator) -> Question:
    slender = pick(rng, (5, 10, 20))
    n = int(pick(rng, (1, 3, 5)))
    beam = Beam(1.0, 1.0 / slender, 0.05, STEEL)
    euler = float(beam_frequencies(beam, n, Theory.EULER)[-1])
    tim = float(beam_frequencies(beam, n, Theory.TIMOSHENKO)[-1])
    drop = 100 * (1 - tim / euler)
    return Question(
        f"A steel beam with L/h = {sig(slender, 6)}, simply supported. By how many percent does Timoshenko's "
        f"theory put mode {n} below Euler–Bernoulli's?",
        drop,
        f"The wavelength 2L/{n} against the depth sets it: rotary inertia and, more, shear deflection both lower "
        f"the frequency. Timoshenko's 2 × 2 determinant's lower root gives {number(tim)} Hz against Euler's "
        f"{number(euler)} Hz: {number(drop)} % lower.",
        unit="%",
        tolerance=0.03,
        setup={**DEEP_BEAM, "depth": rounded(1.0 / slender), "thick": True, "tab": TAB_DENSITY},
    )


def _nodal_lines(rng: np.random.Generator) -> Question:
    m, n = int(pick(rng, (1, 2, 3, 4))), int(pick(rng, (2, 3)))
    return Question(
        f"A simply supported rectangular plate vibrates in its mode ({m}, {n}). How many nodal lines cross it?",
        (m - 1) + (n - 1),
        f"sin(mπx/a) sin(nπy/b) is zero on m − 1 lines across a and n − 1 across b, the edges aside: {m - 1} + "
        f"{n - 1} = {(m - 1) + (n - 1)}.",
        tolerance=0.01,
    )


def _thicker_plate(rng: np.random.Generator) -> Question:
    return Question(
        "A plate is made twice as thick, the same material and size. What happens to its natural frequencies?",
        0,
        "They double: D ∝ h³ while ρh ∝ h, so √(D/ρh) ∝ h. (Its modal density halves.)",
        choices=("They double", "They grow √8 times", "They grow 8 times", "They stay the same"),
        why=(
            "",
            "The stiffness D grows as h³, but the mass per area ρh grows too, as h: √(D/ρh) grows as h.",
            "D grows 8 times, but the mass per area doubles too, and the frequency goes as the square root of "
            "their ratio: √(8/2) = 2.",
            "Stiffness grows faster than mass with thickness: D ∝ h³ against ρh ∝ h.",
        ),
        setup=_plate(0.6, 0.4, 6.0, tab=TAB_DENSITY),
        predict=True,
    )


def _euler_side(rng: np.random.Generator) -> Question:
    return Question(
        "For a deep beam, which theory gives the higher bending frequencies, Euler–Bernoulli or Timoshenko?",
        0,
        "Euler–Bernoulli's, always: it leaves out rotary inertia (more mass) and shear deflection (more "
        "flexibility), and both lower a frequency.",
        choices=("Euler–Bernoulli", "Timoshenko", "Either, depending on the mode"),
        why=(
            "",
            "Timoshenko's beam adds rotary inertia and shear flexibility to Euler–Bernoulli's, and both lower the "
            "frequencies.",
            "Both of Timoshenko's additions, rotary inertia and shear, lower every mode's frequency; the gap only "
            "grows with the mode.",
        ),
        setup={**DEEP_BEAM, "depth": 0.2, "thick": True, "theory": True, "shake": True, "freq_hz": 3000.0},
        predict=True,
    )


def _density_trend(rng: np.random.Generator) -> Question:
    return Question(
        "Counting a plate's modes in each 100 Hz band, high and higher up. How does the count per band change?",
        0,
        "It stays about the same: a plate's modal density, (S/2)√(ρh/D), doesn't depend on frequency. (A beam's "
        "falls as 1/√f; a room's grows as f².)",
        choices=("It stays about the same", "It grows", "It falls"),
        why=(
            "",
            "That's a room's (∝ f²). A plate's modal density, (S/2)√(ρh/D), has no f in it.",
            "That's a beam's (∝ 1/√f). A plate's, (S/2)√(ρh/D), doesn't depend on frequency.",
        ),
        setup=_plate(0.6, 0.4, 3.0, tab=TAB_DENSITY),
        predict=True,
    )


def _plate_spec(rng: np.random.Generator) -> Question:
    a, b = pick(rng, (0.5, 0.6, 1)), pick(rng, (0.4, 0.5))
    h = pick(rng, (2, 3, 4, 5))  # mm, the design
    plate = Plate(a, b, h / 1000, STEEL)
    f11 = rect_modes(plate, 1)[0].freq_hz
    lowest = rounded(f11 / 1.2, 2)
    heaviest = rounded(1.2 * plate.surface_mass * a * b, 2)

    def goal(t: ContinuumState):
        p = Plate(t.length, t.side, t.thickness, Material(t.modulus, 0.3, t.density))
        f = rect_modes(p, 1)[0].freq_hz
        steel = abs(t.modulus - 210e9) <= 1e9 and abs(t.density - 7850) <= 10
        return (
            Requirement("A rectangular plate, simply supported", t.medium.value, t.medium is Medium.RECT),
            kept("Side a", t.length, a, "m"),
            kept("Side b", t.side, b, "m"),
            Requirement("Steel", f"{number(t.modulus / 1e9)} GPa, {number(t.density, 4)} kg/m³", steel),
            at_least("Its first mode", f, lowest, "Hz"),
            at_most("Its mass", p.surface_mass * a * b, heaviest, "kg"),
        )

    return Question(
        f"A steel panel {sig(a, 6)} × {sig(b, 6)} m, simply supported, must have its first mode at "
        f"{number(lowest, 2)} Hz or above and weigh no more than {number(heaviest, 2)} kg. Choose its thickness.",
        0,
        f"f<sub>11</sub> = π²(1/a² + 1/b²)√(D/ρh) grows in proportion to h (D ∝ h³, ρh ∝ h), and so does the "
        f"mass: a window. {sig(h, 6)} mm gives {number(f11)} Hz and {number(plate.surface_mass * a * b)} kg; "
        f"anything from about {number(h / 1.2)} to {number(1.2 * h)} mm does.",
        setup=_plate(a, b, 1.0),
        goal=goal,
        design=_plate(a, b, float(h)),
    )


def _diatomic_gap(rng: np.random.Generator) -> Question:
    ratio = pick(rng, (2, 3, 4))
    n_el = int(pick(rng, (10, 20)))
    c = _string()
    h = 1.0 / n_el
    k, m = c.tension / h, c.line_density * h
    m1, m2 = 2 * m / (1 + ratio), 2 * m * ratio / (1 + ratio)
    lo = math.sqrt(2 * k / m2) / TWO_PI
    return Question(
        f"A string (c = 100 m/s, 1 m, 10 g/m) is modeled as {n_el} beads that alternate light and heavy, the heavy "
        f"{sig(ratio, 6)} times the light, the pairs keeping the string's mass. Where does its stop band start "
        "(the lower branch's top)?",
        lo,
        f"At the band's edge, κ·2Δx = π, the light beads stand still and the heavy ones swing on their two springs: "
        f"ω² = 2k<sub>e</sub>/m<sub>2</sub>, k<sub>e</sub> = T/Δx = {number(k)} N/m and m<sub>2</sub> = 2μΔx·{sig(ratio, 6)}/"
        f"(1 + {sig(ratio, 6)}) = {number(m2 * 1e3)} g, so f = {number(lo)} Hz. (The upper branch starts at "
        f"√(2k<sub>e</sub>/m<sub>1</sub>)/2π = {number(math.sqrt(2 * k / m1) / TWO_PI)} Hz.)",
        unit="Hz",
        setup=_of(c, n_el, masses=Masses.TWO, cell_ratio=float(ratio), theory=True, shake=True, freq_hz=rounded(lo, 2)),
    )


PROBLEMS = tuple(
    Problem(key, title, "continuum_page", f"See {page_link('continuum_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        (
            "string-fundamental",
            "A string's fundamental",
            "continuum-waves",
            "The continuum's waves",
            _string_fundamental,
        ),
        ("bar-fundamental", "A bar's fundamental", "continuum-waves", "The continuum's waves", _bar_fundamental),
        (
            "cantilever-second",
            "A cantilever's second mode",
            "continuum-waves",
            "The continuum's waves",
            _cantilever_second,
        ),
        ("lumped-mode", "A lumped mesh's mode", "dispersion", "The chain's waves", _lumped_mode),
        ("cut-off", "The mesh's cut-off", "dispersion", "The chain's waves", _cut_off),
        ("diatomic-gap", "Two masses a cell", "two-masses", "Two masses a cell", _diatomic_gap),
        ("matched-dashpot", "A matched end", "reflections", "Waves and reflections", _matched_dashpot),
        (
            "consistent-side",
            "Predict: consistent masses",
            "mass-schemes",
            "Lumped and consistent masses",
            _consistent_side,
        ),
        (
            "halved-elements",
            "Predict: half the element length",
            "mass-schemes",
            "Lumped and consistent masses",
            _halved_elements,
        ),
        ("beam-overtones", "Predict: a beam's overtones", "continuum-waves", "The continuum's waves", _beam_overtones),
        ("mesh-spec", "Spec: just enough elements", "dispersion", "The chain's waves", _mesh_spec),
        ("euler-beam", "A beam's mode", "thick-beams", "When a beam is thick", _euler_beam),
        ("timoshenko-drop", "Timoshenko's correction", "thick-beams", "When a beam is thick", _timoshenko_drop),
        ("euler-side", "Predict: which theory is higher", "thick-beams", "When a beam is thick", _euler_side),
        ("plate-mode", "A plate's mode", "plates", "Plates", _plate_mode),
        ("nodal-lines", "Nodal lines", "plates", "Plates", _nodal_lines),
        ("thicker-plate", "Predict: a thicker plate", "plates", "Plates", _thicker_plate),
        ("modal-density", "A plate's modal density", "modal-density", "Modal density", _modal_density),
        ("density-trend", "Predict: modes per band", "modal-density", "Modal density", _density_trend),
        ("plate-spec", "Spec: a panel's thickness", "plates", "Plates", _plate_spec),
    )
)

TIPS = {
    "medium": "<p><b>String</b>: transverse waves under tension, c = √(T/μ). <b>Bar</b>: axial (lengthwise) "
    "waves, c = √(E/ρ). Both obey the wave equation, so every wave travels at c. <b>Beam</b>: bending, "
    "ω = √(EI/ρA) κ²: short waves travel faster than long ones. <b>Plates</b>: bending in two directions, "
    "simply supported (a rectangle) or clamped (a circle); a plate has no mesh here.</p>",
    "length": "<p>The length between the ends; a rectangular plate's side a, a circular plate's radius.</p>",
    "side": "<p>The plate's other side b.</p>",
    "tension": "<p>The string's tension T.</p>",
    "line_density": "<p>The string's mass per unit length μ.</p>",
    "modulus": "<p>Young's modulus E: steel 210 GPa, aluminum 69, wood about 10 along the grain.</p>",
    "density": "<p>The material's density ρ: steel 7850 kg/m³, aluminum 2700.</p>",
    "depth": "<p>The section's depth h, across which a beam bends (I = b h³/12): a beam's frequencies go as "
    "it, a bar's don't depend on it. A plate's thickness.</p>",
    "ends": "<p>How each end is held. String and bar: <b>fixed</b> (held still) or <b>free</b> (a string's end "
    "on a ring that slides on a rod); the right end may be a <b>matched</b> dashpot, which takes every wave "
    "away. Beam: <b>clamped</b> (no deflection, no slope), <b>pinned</b> (no deflection, free to turn) or "
    "<b>free</b>.</p>",
    "thick": "<p>Timoshenko's beam: the sections' turning (rotary inertia) and their sliding on each other "
    "(shear) lower its frequencies once a wavelength nears the depth. Exact pinned at both ends; on other ends the "
    "page takes Euler–Bernoulli's shapes at Timoshenko's frequencies, an approximation.</p>",
    "elements": "<p>The number of equal elements the length is cut into. Lumped, a string is then beads on a "
    "massless string, and a bar the chain of the Simulation page.</p>",
    "masses": "<p>How each element's mass is shared out. <b>Lumped</b>: half to each end node (a beam's slopes "
    "get none). <b>Consistent</b>: from the same shape functions as the stiffness: an upper bound on every "
    "frequency. <b>Mixed</b>: their average. <b>Two a cell</b>: lumped beads alternating light and heavy "
    "(a string or bar), a medium with a gap in its frequencies.</p>",
    "cell_ratio": "<p>The heavy beads over the light ones; each pair keeps the medium's mass.</p>",
    "joint": "<p>A joint to a stretch with more impedance (a heavier string, a wider bar): drag it along the "
    "body. Waves reflect from it.</p>",
    "joint_ratio": "<p>The far stretch's impedance over the near one's: a string's √(Tμ), so its mass per length "
    "goes as the square; a bar's ρcA, its width.</p>",
    "damping": "<p>Each mode's damping ratio ζ (the continuum's and the mesh's): the more, the sooner a start-up "
    "dies and a driven swing settles. A matched end or a joint takes the place of damping: waves leave.</p>",
    "shake": "<p>Shake the left end (push it, when free; push a plate at the marked point) at f. Once a body's "
    "swing settles, its wavenumber lands on the Dispersion plot.</p>",
    "freq": "<p>The drive's frequency: type it, or drag the line on the Dispersion plot.</p>",
    "theory": "<p>The theory's curves: the continuum's (black) and the mesh's (dashed past its first branch).</p>",
    "clear": "<p>Clear the measured points.</p>",
}
BODY_TIP = (
    "<p>The continuum (above) and its mesh (below), plucked, tapped and shaken alike. Drag either to pull it and "
    "let go; click to tap it, as a hammer does. Drag the ring at the right end to change the length, the joint "
    "along it. A bar's sections slide along it, magnified.</p>"
)
PLATE_TIP = (
    "<p>The plate seen from above, its deflection in color and its nodal lines, where it doesn't move. Drag up or "
    "down to push a point and let go; click to tap it. The cross is where the drive pushes.</p>"
)
DISPERSION_TIP = (
    "<p>Frequency against wavenumber κ = 2π/λ, built by driving: each body's point lands once its swing has "
    "settled, hollow where the wave doesn't travel. Drag the frequency line to try another. Earlier setups' "
    "points are gray.</p>"
)
FREQ_TIP = "<p>The drive's frequency: drag it.</p>"
ERROR_TIP = (
    "<p>Above: each mode's frequency on the mesh against the exact one, (f<sub>mesh</sub> − f)/f, for each way of "
    "sharing out the mass. Click a mode to choose it. Below: the chosen mode's error against the number of "
    "elements, both logarithmic: a line of slope −p is an error falling as N<sup>−p</sup>.</p>"
)
DENSITY_TIP = (
    "<p>How many modes lie below f: the continuum's (black) and the mesh's, which run out at its cut-off, "
    "against the asymptote. The slope is the modal density, modes per hertz.</p>"
)

NOTES_HTML = load_notes("continuum", figures=continuum_figures.FIGURES, trials=trials_html(TRIALS))
