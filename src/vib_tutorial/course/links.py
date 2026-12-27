"""Links in the Theory notes, within a page and between pages.

A note links to another page's Theory with `page:<attribute>#<anchor>`, the attribute as in
`main_window.PAGE_GROUPS` (`page:frf_page#three-forms`); `#anchor` alone stays on its own page,
and http(s) links open in the browser. `before(...)` writes a page's "Before this page" line.
The main window calls `notes_view.wire` on every Theory browser and handles the `page:` links. This module has
no Qt (`tests/test_view_models.py` checks), so the course's order, paths, keys and notes load headless.

A page's notes live in `theory/<name>.html` (`load_notes`), Qt's rich text but for the tags the
loader writes out: `<before>`, the page: links to read first; `<goals page="…">`, what the page sets out
to teach, an `<li trial="n" problem="key">` each, whose links set up its Thing to try number n and ask its
practice problem `key` (`trial:` and `practice:` links, `notes_view.ACTIONS`); `<recap problems="key …">`, a
part's closing points (an `<li>` each) and links to its problems (`load_notes(..., problems=PROBLEMS)`); `<takeaways>`,
one `<li>` each; `<derivation summary="…">`, a derivation a reader may skip (the summary plain text), which the
app shows in full under its summary in bold and the exported notes fold away (`derivation`); `<eq>` (a
display equation in LaTeX) and `<m>` (inline math), see `maths`; `<notation>`, the page's table of
symbols, see `notation`; `<cite>` and `<reading>`, its Further reading, see `references`. Figures are
`<img src="fig:…">`, see `figures`. Show the notes in a `notes_view.NotesBrowser`, which draws them.
"""

from __future__ import annotations

import importlib
import re
import sys
from collections.abc import Callable, Sequence
from importlib import resources
from typing import Any


def page_link(page: str, anchor: str, text: str) -> str:
    return f'<a href="page:{page}#{anchor}">{text}</a>'


def before(*refs: tuple[str, str, str]) -> str:
    """The "Before this page" line: (page attribute, anchor, section title) for each section to read first."""
    items = [page_link(page, anchor, title) + f" ({PAGE_TITLES[page]})" for page, anchor, title in refs]
    text = items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
    return f"<p><i>Before this page: {text}.</i></p>"


def goals(page: str, *items: tuple[str, str, str]) -> str:
    """A page's opening "On this page you'll" list: (trial number, problem key, text) each, with its links."""
    lines = "".join(
        f'<li>{text.strip()} <a href="trial:{page}#{trial}">Try it</a> · '
        f'<a href="practice:{page}#{problem}">Practice it</a></li>'
        for trial, problem, text in items
    )
    return f'<h3><a name="goals"></a>On this page you\'ll</h3><ul>{lines}</ul>'


def derivation(summary: str, body: str) -> str:
    """A derivation (`<derivation summary="…">`): its summary in bold over it, in a `derivation` div, which the
    exported notes fold into a `<details>` (`notes_export`)."""
    return f'<div class="derivation"><p><b>{summary}</b></p>{body.strip()}</div>'


def takeaways(*points: str) -> str:
    """A page's closing list of what to remember."""
    return (
        "<h3><a name=\"takeaways\"></a>What to take away</h3><ul>" + "".join(f"<li>{p}</li>" for p in points) + "</ul>"
    )


def recap(points: list[str], problems: list[tuple[str, str, str]]) -> str:
    """A part's closing points and its problems (page, key, title): "From this part", with a link to each."""
    html = "<p><b>From this part</b></p><ul>" + "".join(f"<li>{p}</li>" for p in points) + "</ul>"
    if problems:
        links = " · ".join(f'<a href="practice:{page}#{key}">{title}</a>' for page, key, title in problems)
        html += f"<p><i>Practice it:</i> {links}</p>"
    return html


THEORY = resources.files("vib_tutorial") / "theory"
BEFORE = re.compile(r"<before>(.*?)</before>", re.S)
TAKEAWAYS = re.compile(r"<takeaways>(.*?)</takeaways>", re.S)
RECAP = re.compile(r'<recap problems="([a-z0-9 -]*)">(.*?)</recap>', re.S)
GOALS = re.compile(r'<goals page="([a-z_]+)">(.*?)</goals>', re.S)
GOAL = re.compile(r'<li trial="(\d+)" problem="([a-z0-9-]+)">(.*?)</li>', re.S)
LINK = re.compile(r'<a href="page:([a-z_]+)#([^"]+)">(.*?)</a>', re.S)
ITEM = re.compile(r"<li>(.*?)</li>", re.S)
PART = re.compile(r"<!--([A-Z_]+)-->")
EQ = re.compile(r"<eq>(.*?)</eq>", re.S)  # a display equation, in LaTeX (`maths`)
DERIVATION = re.compile(r'<derivation summary="([^"<>]+)">(.*?)</derivation>', re.S)

# The keys, as the first page's notes and the About box list them (macOS shows ⌘ for Ctrl: `keys_html`); a key
# only one app has says which (`PYTHON_ONLY`), and the egui app's list leaves the Python app's out (`native_data.keys`).
KEYS = (
    ("Space", "start, pause or resume the page's motion (on the Simulation page, its force)"),
    ("F1", "the page's notes"),
    ("Ctrl+R", "the page's controls back as it opened (Defaults)"),
    ("P", "hold to pull the page's body out and hold it there, let go to pluck it (the egui app)"),
    ("H / Shift+H", "hold the curves on the plots showing, in gray, to compare a change against / clear them"),
    (
        "F5",
        "Present: the controls folded away, then the right-hand tabs too (the plots the whole width), then back;"
        " Show panes brings them all back",
    ),
    (
        "F6 / F7",
        "a pointer that follows the mouse / ink: drag to draw on the page (F7 again to use the page) (the Python app)",
    ),
    ("Esc", "the ink cleared, the pointer and ink off, and a Thing to try's large note hidden (the Python app)"),
    ("Ctrl+F1", "the Theory window: any page's notes beside the page, the search and the glossary (the Python app)"),
    ("Ctrl+F2", "the Practice window: problems with new numbers each time"),
    (
        "Ctrl+1 … Ctrl+9",
        "a group of pages (the first nine: the next group's keys, below, reach the last two), at the page it last showed",
    ),
    ("Ctrl+PgDown / Ctrl+PgUp", "the next or the previous page in the course"),
    ("Ctrl+Shift+PgDown / Ctrl+Shift+PgUp", "the next or the previous group of pages, at the page it last showed"),
    (
        "Alt+PgDown / Alt+PgUp",
        "the page's next or previous Thing to try (◂ ▸ beside them)",
    ),
    (
        "Ctrl+F",
        "search every page's notes, in the Theory window (from a page, it opens the window there) (the Python app)",
    ),
    ("Alt+← / Alt+→", "back and forward in the Theory window (the Python app)"),
    (
        "Ctrl+= or Ctrl++ / Ctrl+- / Ctrl+0 / Ctrl+wheel",
        "larger, smaller or the usual text in the notes (the Python app)",
    ),
    (
        "Ctrl+= / Ctrl+- / Ctrl+0",
        "the whole app larger, smaller or at its usual size (Size) (the egui app)",
    ),
    ("Ctrl+Z / Ctrl+Shift+Z", "undo and redo, in the Frame and Rotor builders"),
)
PYTHON_ONLY = " (the Python app)"
MAC_KEYS = (("Alt+", "⌥"), ("Ctrl+", "⌘"), ("Alt+← / Alt+→", "⌘[ / ⌘]"))  # applied last to first: Alt is ⌥ there


def key_text(keys: str, mac: bool | None = None) -> str:
    """`keys` (as `KEYS` writes them) as this platform writes them: ⌘ for Ctrl and ⌥ for Alt on macOS (`mac`
    None: on this platform)."""
    if mac is None:
        mac = sys.platform == "darwin"
    if mac:
        for pc, apple in reversed(MAC_KEYS):  # the whole Alt pair first: its ⌘ is no Ctrl+
            keys = keys.replace(pc, apple)
    return keys


def keys_html(mac: bool | None = None, *, python: bool = False) -> str:
    """`KEYS` as a table, as this platform writes them (`key_text`): the Python app's own keys only with `python`
    (its About box), not in the notes, which the egui app opens (#950 A10, N-5)."""
    rows = [
        f"<tr><td><b>{key_text(keys, mac)}</b></td><td>{what}</td></tr>"
        for keys, what in KEYS
        if python or not what.endswith(PYTHON_ONLY)
    ]
    return '<table cellspacing="0" cellpadding="3">' + "".join(rows) + "</table>"


def load_notes(
    name: str, figures: dict[str, Callable[[], str]] | None = None, problems: Sequence[Any] = (), **parts: str
) -> str:
    """The notes in `theory/<name>.html`, its tags written out (see the module's docstring) and each
    `<!--PART-->` filled by the keyword `part` (what the code works out: the trials, the course map). `figures`
    is the figure module's FIGURES the notes show (`figures.register`); `problems` the page's practice problems,
    which a `<recap problems="key …">` links by their titles."""
    from . import figures as figure_registry
    from . import maths, notation, references

    if figures:
        figure_registry.register(figures)  # the figures these notes show

    html = (THEORY / f"{name}.html").read_text(encoding="utf-8")
    html = EQ.sub(lambda m: maths.display(m.group(1)), html)  # first: its LaTeX is raw, & and < as they are
    html = BEFORE.sub(lambda m: before(*LINK.findall(m.group(1))), html)
    html = TAKEAWAYS.sub(lambda m: takeaways(*ITEM.findall(m.group(1))), html)
    html = GOALS.sub(lambda m: goals(m.group(1), *GOAL.findall(m.group(2))), html)
    by_key = {p.key: p for p in problems}

    def _recap(m: re.Match[str]) -> str:
        keys = m.group(1).split()
        if missing := [k for k in keys if k not in by_key]:
            raise ValueError(f"{name}.html's recap names problems it wasn't given: {missing}")
        return recap(ITEM.findall(m.group(2)), [(by_key[k].page, k, by_key[k].title) for k in keys])

    html = RECAP.sub(_recap, html)
    html = DERIVATION.sub(lambda m: derivation(m.group(1), m.group(2)), html)
    if "<derivation" in html:
        raise ValueError(f"{name}.html has a <derivation> without a summary=\"…\" (or one inside another)")
    html = notation.NOTATION.sub(lambda m: notation.notation_html(m.group(1).split()), html)
    reading = list(dict.fromkeys(references.CITE.findall(html)))
    for found in references.READING.findall(html):
        reading += [key for key in found.split() if key not in reading]
    html = references.CITE.sub(lambda m: references.cite(m.group(1)), references.READING.sub("", html))
    if reading:
        html = html.rstrip() + "\n" + references.reading_html(reading) + "\n"
    html = maths.markup(html)
    wanted = set(PART.findall(html))
    given = {key.upper() for key in parts}
    if wanted != given:
        raise ValueError(f"{name}.html wants {sorted(wanted)}, given {sorted(given)}")
    return PART.sub(lambda m: parts[m.group(1).lower()], html)


# The pages in the order they're meant to be read, in groups: (group, ((attribute, tab title, what it's
# about), ...)). Each page uses only ideas from the pages before it. The main window's tabs and the
# Single oscillator page's course map are both made from this.
COURSE = (
    (
        "One oscillator",
        (
            (
                "sdof_page",
                "Single oscillator",
                "one mass on a spring and a damper: free decay, resonance, half-power, beats, poles, and the "
                "damper's law: viscous, hysteretic, friction, viscoelastic",
            ),
            (
                "pendulum_page",
                "Pendulums",
                "gravity as the spring, large swings that soften, and the rotational form of every one-mass formula",
            ),
            (
                "isolation_page",
                "Vibration isolation",
                "a machine on mounts: transmissibility, static deflection, damping, two stages, start-up",
            ),
            (
                "forcing_page",
                "Forcing an oscillator",
                "hits, pushes, pulses and periodic forces on the live mass: the impulse response, convolution, the "
                "Laplace transform, pulse spectra, Fourier series and resonance through a harmonic",
            ),
        ),
    ),
    (
        "Equations",
        (
            (
                "deriving_page",
                "Deriving the equations",
                "free-body diagrams against Lagrange's equations: a disc rolling on a sliding block, and a double pendulum",
            ),
            (
                "bases_page",
                "Coordinates && bases",
                "two masses whose motion is a point in a plane: any basis, the coupling it brings, the modes that "
                "remove it, and Rayleigh's quotient from one arrow",
            ),
            (
                "state_page",
                "State-space modes",
                "the same two masses in x and ẋ together: a basis of the state that uncouples any dampers, its modes' "
                "spirals and complex shapes",
            ),
            (
                "rigid_body_page",
                "3D rigid body",
                "a body tumbling in space: its inertia tensor, principal axes, Euler's equations and the intermediate-axis flip",
            ),
        ),
    ),
    (
        "Modes",
        (
            (
                "sim_page",
                "Simulation && modal analysis",
                "one mass, then a chain of them: modes, damping, energy, forcing, absorbers, friction",
            ),
            (
                "frf_page",
                "FRF matrix",
                "every receptance H<sub>jk</sub>, how the modes add up to it, and a force worked back from its response",
            ),
            (
                "mounts_page",
                "Rigid body on mounts",
                "a machine on four mounts in 3D: six coupled modes, the elastic center, and decoupling by tilting them",
            ),
        ),
    ),
    (
        "Building models",
        (
            ("coupling_page", "Modal coupling", "two parts joined, one mode each: when their modes split"),
            ("cms_page", "Substructuring (CMS)", "a chain reduced to a few modes per part, and back"),
            (
                "integration_page",
                "Numerical integration",
                "central difference, Newmark, HHT-α and Runge–Kutta against the exact update: stability, period error, numerical damping",
            ),
        ),
    ),
    (
        "Continuous systems",
        (
            (
                "continuum_page",
                "Continuous systems",
                "a string, a bar, a beam or a plate live beside the chain that copies it: dispersion, cut-off, "
                "thick beams and modal density",
            ),
            (
                "frame_page",
                "Frame builder",
                "build a frame or truss from beams, bars and springs: assembly, supports, modes",
            ),
        ),
    ),
    (
        "Signals and random",
        (
            (
                "signals_page",
                "Signals && spectra",
                "sampling, aliasing, leakage, windows and averaging, and the transducers that make the signals",
            ),
            ("random_page", "Random vibration", "a random force or base: the response's spectrum, RMS and peaks"),
        ),
    ),
    (
        "Rotating machines",
        (
            (
                "gyroscope_page",
                "Gyroscope",
                "a spinning top, pushed and spun as it runs: steady precession, nutation and the sleeping top",
            ),
            ("torsional_page", "Torsional vibration", "a drive train run up and twisted: its criticals, built by hand"),
            (
                "rotor_page",
                "Jeffcott rotor",
                "a disk on a spinning shaft: its critical speeds, run up through and balanced",
            ),
            (
                "stability_page",
                "Rotor stability",
                "a rotor whose whirl grows by itself: internal damping, seals, oil whip, a two-pole shaft and rub",
            ),
            (
                "bearings_page",
                "Bearings",
                "a journal in its oil film or between its magnets: its locus, oil whip and a magnetic bearing's control",
            ),
            (
                "rotor_builder_page",
                "Rotor builder",
                "build a rotor from shafts, disks, bearings and seals and run it up live: its whirl modes, criticals and stability",
            ),
            (
                "diagnostics_page",
                "Machinery diagnostics",
                "one machine run live, its faults read from its signals: a run-up's orders, gear-mesh sidebands, bearing defects by the envelope, and a cracked, rubbing or hot shaft",
            ),
        ),
    ),
    (
        "Testing",
        (
            ("test_page", "Virtual modal test", "measuring the FRF from force and response signals, and fitting modes"),
            ("oma_page", "Operational modal analysis", "the modes from the responses alone, the forces unknown"),
            (
                "rotor_measurements_page",
                "Rotor measurements",
                "a rotor run up and coasted down, measured by probes at its bearings: its criticals and damping fitted",
            ),
            ("updating_page", "Model updating", "comparing a model with a test, and correcting it"),
            ("planning_page", "Test planning", "where to put the sensors, and what the structure does as it runs"),
            (
                "variability_page",
                "Variability && localization",
                "scatter in the chain's properties by Monte Carlo, and modes localized in a mistuned ring of blades",
            ),
        ),
    ),
    (
        "Environments",
        (
            (
                "shock_page",
                "Shock and earthquakes",
                "a pulse or an earthquake fired on a shaking table under a row of oscillators and a building",
            ),
            (
                "quarter_car_page",
                "Quarter-car",
                "a car driven live over an ISO 8608 road: comfort, grip and travel, the PSDs built by driving, and half a car",
            ),
            (
                "fatigue_page",
                "Fatigue",
                "a bracket shaken at random, its stress counted by rainflow as it runs: S–N curves, Miner's rule, narrow-band and Dirlik estimates",
            ),
            (
                "acoustics_page",
                "Vibro-acoustics && SEA",
                "a panel's sound, built live by dwelling: radiation efficiency, coincidence, the mass law and SEA's loss factors",
            ),
        ),
    ),
    (
        "Nonlinear and flow",
        (
            ("duffing_page", "Duffing && Mathieu", "a nonlinear spring: jumps, chaos, and parametric resonance"),
            (
                "fluid_page",
                "Fluid–structure",
                "a cylinder ringing in water, open or in a pipe, and a tank's sloshing, held or damping a structure, live",
            ),
            (
                "self_excited_page",
                "Self-excited vibration",
                "negative damping and limit cycles, live: stick-slip on a belt, galloping, vortex-induced vibration and flutter",
            ),
        ),
    ),
    (
        "Control",
        (
            (
                "active_control_page",
                "Active control",
                "the chain live with a feedback loop on it: velocity or position, collocation, spillover, lag and the actuator's limit, against a tuned mass damper and a skyhook",
            ),
        ),
    ),
)


def course_map(
    progress: dict[str, tuple[int, int]] | None = None, tried: dict[str, tuple[int, int]] | None = None
) -> str:
    """The pages in order, as linked lists by group; with `progress` (practice.progress(): solved, of how many,
    for each page with one solved), how far each page's problems are done, and with `tried` (the same for its
    Things to try: `gui/progress.py`), how many of its trials have been tried."""
    html, start = [], 1
    first = COURSE[0][1][0][0]  # the page the map is on: its link goes past the map, to its first section
    progress, tried = progress or {}, tried or {}

    def done(name: str) -> str:
        parts = []
        if name in progress:
            solved, total = progress[name]
            parts.append(f"✓ all {total} problems solved" if solved == total else f"{solved} of {total} solved")
        if name in tried:
            n, total = tried[name]
            parts.append(f"✓ all {total} tried" if n == total else f"{n} of {total} tried")
        return f" <i>({' · '.join(parts)})</i>" if parts else ""

    for group, pages in COURSE:
        items = "".join(
            f'<li><a href="page:{name}{"#equation" if name == first else ""}">{title.replace("&&", "&amp;")}</a>: '
            f"{about}{done(name)}</li>"
            for name, title, about in pages
        )
        html.append(f'<p><b>{group}</b></p><ol start="{start}">{items}</ol>')
        start += len(pages)
    return "".join(html)


# Shorter ways through the course: (name, who it's for, its pages). Each page in a path has every page it builds
# on (its "Before this page", and theirs) in the path too, so a path reads front to back like the course
# (tests/test_links.py checks it).


def trials_of(attr: str) -> tuple:
    """Page `attr`'s Things to try (its module imported, the page not built)."""
    return getattr(page_module(attr), "TRIALS", ())


def order() -> tuple[str, ...]:
    """Every page's attribute, in the course's order."""
    return tuple(attr for _, pages in COURSE for attr, _, _ in pages)


def title(attr: str) -> str:
    return next(name for _, pages in COURSE for a, name, _ in pages if a == attr)


def next_html(attr: str) -> str:
    """The line closing a page's notes: a link on to the next page in the course (none after the last)."""
    pages = order()
    if attr not in pages or attr == pages[-1]:
        return ""
    after = pages[pages.index(attr) + 1]
    shown = title(after).replace("&&", "&amp;")  # a title's && is Qt's mnemonic escape for one &
    return f'<p align="right"><a href="page:{after}"><b>Next: {shown} →</b></a></p>'


# What each group of `COURSE` built, in a few lines: the egui app shows it once every page in the group is done,
# with a round of the group's problems mixed together (`native_data.course`).
GROUP_RECAPS = {
    "One oscillator": "One mass on a spring and a damper carries most of what follows: its natural frequency and "
    "damping ratio, resonance and its half-power width, isolation once the drive is well above resonance, and any "
    "force's response as a convolution with the impulse response. The systems after it are many of these, coupled.",
    "Equations": "The equations come from free-body diagrams or Lagrange's, and the coordinates are a choice: the "
    "modes are the basis that uncouples the masses and springs, the state-space modes the one that uncouples any "
    "dampers too, and a rigid body's principal axes do the same for its inertia.",
    "Modes": "A chain's response is a sum of its modes, each a single oscillator: the FRF matrix is that sum, its "
    "antiresonances where the modes cancel, and a force can be worked back from the response it makes. A machine on "
    "mounts has six such modes, coupled until the mounts are placed and tilted to part them.",
    "Building models": "Large models are built from parts: two parts' modes split where they're joined, a chain cut "
    "into substructures keeps a few modes of each, and a stepped simulation trades accuracy against stability "
    "through its scheme and its step.",
    "Continuous systems": "A string, a bar, a beam or a plate is the chain in the limit of many small masses: waves "
    "that disperse, modes set by the boundaries, and a frame assembled from beam elements as the chain is from "
    "springs.",
    "Signals and random": "A measured signal is sampled, windowed and averaged before its spectrum means anything, and "
    "a random force is described by its PSD: the response's PSD is the FRF's magnitude squared times it, and its "
    "mean square the area under that.",
    "Rotating machines": "Spin adds gyroscopic coupling, splitting each whirl mode into forward and backward; "
    "unbalance drives the forward whirl once per revolution, worst at the criticals; and forces that cross-couple, "
    "from damping in the shaft, seals and oil films, can make the whirl grow by itself. A machine's faults show in "
    "its orders and sidebands.",
    "Testing": "A test measures the FRF from force and response, or the modes from the responses alone, and fits "
    "modes to it; the model is then compared with the test and corrected, the sensors placed where they see each "
    "mode, and the scatter between nominally identical parts allowed for.",
    "Environments": "Real loads are pulses, earthquakes, roads and random shaking: the shock response spectrum for a "
    "pulse, the road's PSD through the car's FRF, fatigue counted from the stress's cycles, and a panel's sound from "
    "its vibration.",
    "Nonlinear and flow": "Once the spring or the force depends on the motion, superposition fails: a stiffening "
    "spring jumps between branches, a parametric drive pumps energy in, a fluid adds mass and damping, and a flow can "
    "feed energy in until a limit cycle holds it.",
    "Control": "Feedback changes the damping and stiffness the chain shows: velocity feedback adds damping, a "
    "collocated sensor and actuator keep the loop stable, and the loop's lag and the actuator's limit set how far "
    "it can go.",
}


PATHS = (
    (
        "Essentials",
        "one mass, isolation, a chain's modes and frequency responses, random vibration, and measuring an FRF",
        (
            "sdof_page",
            "pendulum_page",
            "isolation_page",
            "forcing_page",
            "deriving_page",
            "sim_page",
            "frf_page",
            "signals_page",
            "random_page",
            "test_page",
        ),
    ),
    (
        "Testing",
        "measuring a structure's modes, with and without the force, and correcting a model with them",
        (
            "sdof_page",
            "pendulum_page",
            "forcing_page",
            "deriving_page",
            "sim_page",
            "frf_page",
            "signals_page",
            "random_page",
            "test_page",
            "oma_page",
            "updating_page",
            "planning_page",
            "variability_page",
        ),
    ),
    (
        "Rotating machinery",
        "drive trains, rotors on their bearings, building and measuring a rotor, and diagnosing a running machine",
        (
            "sdof_page",
            "pendulum_page",
            "forcing_page",
            "deriving_page",
            "bases_page",
            "state_page",
            "rigid_body_page",
            "sim_page",
            "frf_page",
            "integration_page",
            "continuum_page",
            "frame_page",
            "signals_page",
            "random_page",
            "gyroscope_page",
            "torsional_page",
            "rotor_page",
            "stability_page",
            "bearings_page",
            "rotor_builder_page",
            "diagnostics_page",
            "test_page",
            "oma_page",
            "rotor_measurements_page",
        ),
    ),
    (
        "Vibration environments",
        "random vibration, fatigue, shock and earthquakes, a car on a road, a machine on its mounts and a panel's sound",
        (
            "sdof_page",
            "pendulum_page",
            "isolation_page",
            "forcing_page",
            "deriving_page",
            "rigid_body_page",
            "sim_page",
            "frf_page",
            "mounts_page",
            "continuum_page",
            "signals_page",
            "random_page",
            "shock_page",
            "quarter_car_page",
            "fatigue_page",
            "acoustics_page",
        ),
    ),
    (
        "Structural models",
        "a machine on its mounts, substructures coupled and reduced, continuous bodies and frames",
        (
            "sdof_page",
            "pendulum_page",
            "isolation_page",
            "deriving_page",
            "bases_page",
            "state_page",
            "rigid_body_page",
            "sim_page",
            "mounts_page",
            "coupling_page",
            "cms_page",
            "continuum_page",
            "frame_page",
        ),
    ),
    (
        "Nonlinear, flow and control",
        "a nonlinear spring, a body in a fluid, vibration that feeds itself, and feedback control",
        (
            "sdof_page",
            "pendulum_page",
            "isolation_page",
            "forcing_page",
            "deriving_page",
            "bases_page",
            "state_page",
            "rigid_body_page",
            "sim_page",
            "frf_page",
            "integration_page",
            "continuum_page",
            "signals_page",
            "random_page",
            "gyroscope_page",
            "rotor_page",
            "stability_page",
            "acoustics_page",
            "duffing_page",
            "fluid_page",
            "self_excited_page",
            "active_control_page",
        ),
    ),
)


def paths_html() -> str:
    """The paths, each with its pages linked and numbered by their place in the whole course."""
    number = {name: i for i, name in enumerate((n for _, pages in COURSE for n, _, _ in pages), 1)}
    title = {name: t.replace("&&", "&amp;") for _, pages in COURSE for name, t, _ in pages}
    first = COURSE[0][1][0][0]
    html = []
    for name, about, pages in PATHS:
        items = " · ".join(
            f'{number[p]}&nbsp;<a href="page:{p}{"#equation" if p == first else ""}">{title[p]}</a>' for p in pages
        )
        html.append(f"<p><b>{name}</b> ({len(pages)} pages): {about}.<br>{items}</p>")
    return "".join(html)


# Titles as the links name them (the tab titles without Qt's && escape).
PAGE_TITLES = {
    "sdof_page": "Single oscillator page",
    "pendulum_page": "Pendulums page",
    "isolation_page": "Vibration isolation page",
    "forcing_page": "Forcing an oscillator page",
    "deriving_page": "Deriving the equations page",
    "bases_page": "Coordinates & bases page",
    "state_page": "State-space modes page",
    "rigid_body_page": "3D rigid body page",
    "sim_page": "Simulation page",
    "frf_page": "FRF matrix page",
    "mounts_page": "Rigid body on mounts page",
    "continuum_page": "Continuous systems page",
    "coupling_page": "Modal coupling page",
    "cms_page": "Substructuring page",
    "integration_page": "Numerical integration page",
    "frame_page": "Frame builder page",
    "signals_page": "Signals & spectra page",
    "random_page": "Random vibration page",
    "test_page": "Virtual modal test page",
    "oma_page": "Operational modal analysis page",
    "rotor_measurements_page": "Rotor measurements page",
    "updating_page": "Model updating page",
    "shock_page": "Shock and earthquakes page",
    "quarter_car_page": "Quarter-car page",
    "fatigue_page": "Fatigue page",
    "acoustics_page": "Vibro-acoustics & SEA page",
    "duffing_page": "Duffing & Mathieu page",
    "fluid_page": "Fluid–structure page",
    "self_excited_page": "Self-excited vibration page",
    "gyroscope_page": "Gyroscope page",
    "torsional_page": "Torsional vibration page",
    "rotor_page": "Jeffcott rotor page",
    "stability_page": "Rotor stability page",
    "bearings_page": "Bearings page",
    "rotor_builder_page": "Rotor builder page",
    "diagnostics_page": "Machinery diagnostics page",
    "active_control_page": "Active control page",
    "planning_page": "Test planning page",
    "variability_page": "Variability & localization page",
}


# Where each page's class lives: its module in gui/ and the class, by the page's attribute in COURSE (the
# Simulation page is built with the main window). A page's module is imported when the page is first built, or when
# its notes or problems are wanted without building it.
PAGE_CLASSES = {
    "sdof_page": "sdof.SdofPage",
    "pendulum_page": "pendulum.PendulumPage",
    "isolation_page": "isolation.IsolationPage",
    "forcing_page": "forcing.ForcingPage",
    "deriving_page": "deriving.DerivingPage",
    "bases_page": "bases.BasesPage",
    "state_page": "state_space.StateSpacePage",
    "rigid_body_page": "rigid_body.RigidBodyPage",
    "frf_page": "frf_matrix.FrfMatrixPage",
    "mounts_page": "rigid_mounts.MountsPage",
    "coupling_page": "modal_coupling.ModalCouplingPage",
    "cms_page": "substructuring.SubstructuringPage",
    "integration_page": "integration.IntegrationPage",
    "continuum_page": "continuum.ContinuumPage",
    "frame_page": "frame_builder.FramePage",
    "signals_page": "signals.SignalsPage",
    "random_page": "random_vibration.RandomVibrationPage",
    "gyroscope_page": "gyroscope.GyroscopePage",
    "torsional_page": "torsional.TorsionalPage",
    "rotor_page": "jeffcott.JeffcottPage",
    "stability_page": "stability.StabilityPage",
    "bearings_page": "bearings.BearingsPage",
    "rotor_builder_page": "rotor_builder.RotorBuilderPage",
    "diagnostics_page": "diagnostics.DiagnosticsPage",
    "test_page": "modal_test.ModalTestPage",
    "oma_page": "oma.OmaPage",
    "rotor_measurements_page": "rotor_measurements.RotorMeasurementsPage",
    "updating_page": "model_updating.ModelUpdatingPage",
    "planning_page": "test_planning.TestPlanningPage",
    "variability_page": "variability.VariabilityPage",
    "shock_page": "shock.ShockPage",
    "quarter_car_page": "quarter_car.QuarterCarPage",
    "fatigue_page": "fatigue.FatiguePage",
    "acoustics_page": "vibroacoustics.VibroAcousticsPage",
    "duffing_page": "duffing.DuffingPage",
    "fluid_page": "fluid_structure.FluidStructurePage",
    "self_excited_page": "self_excited.SelfExcitedPage",
    "active_control_page": "active_control.ActiveControlPage",
}


# A page keeps its notes (`NOTES_HTML`) in a Qt-free module, named here, so they gather
# and export without Qt (`notes_pages.page_html`; `tests/test_readiness.py`).
NOTES_MODULES = {
    "sdof_page": "sdof_trials",
    "isolation_page": "isolation_trials",
    "forcing_page": "forcing_trials",
    "pendulum_page": "pendulum_trials",
    "deriving_page": "deriving_trials",
    "rigid_body_page": "rigid_body_trials",
    "bases_page": "bases_trials",
    "state_page": "state_space_trials",
    "sim_page": "sim_trials",
    "frf_page": "frf_trials",
    "coupling_page": "coupling_trials",
    "cms_page": "cms_trials",
    "mounts_page": "mounts_trials",
    "integration_page": "integration_trials",
    "continuum_page": "continuum_trials",
    "frame_page": "frame_builder_trials",
    "signals_page": "signals_trials",
    "random_page": "random_trials",
    "gyroscope_page": "gyroscope_trials",
    "torsional_page": "torsional_trials",
    "rotor_page": "jeffcott_trials",
    "stability_page": "stability_trials",
    "bearings_page": "bearings_trials",
    "rotor_builder_page": "rotor_builder_trials",
    "diagnostics_page": "diagnostics_trials",
    "test_page": "modal_test_trials",
    "oma_page": "oma_trials",
    "rotor_measurements_page": "rotor_measurements_trials",
    "updating_page": "updating_trials",
    "planning_page": "planning_trials",
    "variability_page": "variability_trials",
    "shock_page": "shock_trials",
    "quarter_car_page": "quarter_car_trials",
    "fatigue_page": "fatigue_trials",
    "acoustics_page": "acoustics_trials",
    "duffing_page": "duffing_trials",
    "fluid_page": "fluid_trials",
    "self_excited_page": "self_excited_trials",
    "active_control_page": "active_control_trials",
}


def notes_source(attr: str) -> str:
    """Page `attr`'s notes as written, before `load_notes` fills them in: the `theory/` file its notes module
    loads."""
    module = (resources.files("vib_tutorial.course") / f"{NOTES_MODULES[attr]}.py").read_text(encoding="utf-8")
    name = re.search(r'load_notes\(\s*"(\w+)"', module)
    assert name, f"{attr}: no load_notes in {NOTES_MODULES[attr]}"
    return (THEORY / f"{name.group(1)}.html").read_text(encoding="utf-8")


def goals_of(attr: str) -> tuple[tuple[int, str, str], ...]:
    """Page `attr`'s goals (*On this page you'll*): each its trial's number (from 1), its problem's key, its text."""
    found = GOALS.search(notes_source(attr))
    return (
        tuple((int(n), key, " ".join(text.split())) for n, key, text in GOAL.findall(found.group(2))) if found else ()
    )


def builds_on(attr: str) -> tuple[str, ...]:
    """The earlier pages page `attr` says it builds on (the page standard's item 5): those its notes' opening
    paragraph, after its Before links and goals, links or names, in the course's order."""
    import html as entities

    pages = order()
    earlier = pages[: pages.index(attr)]
    text = notes_source(attr).split("</before>", 1)[-1]
    text = re.sub(r"<goals.*?</goals>|<!--.*?-->|<h\d.*?</h\d>", "", text, flags=re.S)
    paragraphs = [p for p in re.findall(r"<p[^>]*>(.*?)</p>", text, re.S) if "Symbols are defined" not in p]
    first = paragraphs[0] if paragraphs else ""
    linked = set(re.findall(r"page:(\w+)", first))
    plain = entities.unescape(re.sub(r"<[^>]+>", "", first))

    def named(page: str) -> bool:
        return title(page).replace("&&", "&").split(" (")[0].split(" &")[0] in plain

    return tuple(page for page in earlier if page in linked or named(page))


def page_module(attr: str):
    """The module of page `attr` (imported now if it isn't yet: it imports Qt); the Simulation page's too, which the
    main window builds itself."""
    module = "simulation_page" if attr == "sim_page" else PAGE_CLASSES[attr].split(".")[0]
    return importlib.import_module(f"vib_tutorial.gui.{module}")


def page_class(attr: str) -> type:
    """The class of page `attr`, its module imported."""
    return getattr(page_module(attr), PAGE_CLASSES[attr].split(".")[1])
