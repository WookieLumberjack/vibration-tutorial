"""The egui port against the Python app (#689 item 14): each ported page put in the same states in both, side by side.

    uv run python scripts/parity.py [page ...] [--out parity] [--quick]

For each ported page (`STATES`; all of them if none is named) and each state (as it opens, and a few of its Things to
try run on by the same simulated time, then paused), on every tab, in Light (and Dark for the opening and the first
trial): the Python page's window and the egui page's (`native/app/examples/parity.rs`, which needs a display:
`xvfb-run` gives it one where it's installed) at 1280×800, put side by side, Python on the left; and the texts each shows,
compared: every label, button, box, readout, tab, plot axis and series name, and the body's and free-body diagram's
labels, those only one side shows listed. `<out>/<page>/report.html` shows them all; the summary prints.

The texts are the check's automatic half: a unit, a label or a readout's wording that differs shows there. The
pictures are for an eye: layout, plots and colors, which no text compares. A page PR of the port runs this, and its
description says what the pairs and the texts showed.

`--quick`: the opening and the first trial, on the first tab, in Light only.

Working on it: the Python's texts come from the page's widgets (`python_texts`); the egui's are what a screen reader
reads there plus the painted ones (`vib_app::shown`), less the shell's own (the texts of a page not ported). A page
joins by its entry in `STATES` and the port's `Page::load_trial`, `set_tab`, `trial_names` and `tab_names`.
"""

from __future__ import annotations

import argparse
import difflib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from vib_tutorial import ONE_THREAD

os.environ.update({name: os.environ.get(name, "1") for name in ONE_THREAD})
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp(prefix="vib-parity-")  # before Qt reads settings
os.environ["VIB_SETTINGS"] = str(Path(os.environ["XDG_CONFIG_HOME"]) / "settings.ini")

import pyqtgraph as pg
from PIL import Image
from PySide6 import QtWidgets
from PySide6.QtTest import QTest

from vib_tutorial import gui
from vib_tutorial.course import links
from vib_tutorial.gui.free_body_view import FreeBodyView
from vib_tutorial.gui.live_label import LiveLabel
from vib_tutorial.gui.main_window import MainWindow

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / "native"
EXAMPLE = NATIVE / "target" / "release" / "examples" / "parity"
SIZE = (1280, 800)
# Each ported page: its Things to try to compare (by the start of their names), each run on by `seconds`.
STATES: dict[str, list[tuple[str, float]]] = {
    "sdof_page": [
        ("Ringing down", 2.0),
        ("A rotating unbalance", 6.0),
        ("Building the frequency", 60.0),
        ("Four loops", 3.0),
    ],
    "pendulum_page": [
        ("A quarter of the string", 4.0),
        ("Nearly over the top", 6.0),
        ("A rod: where to pivot it", 3.0),
        ("A disk on a wire", 2.0),
        ("Inverted, on a weaker spring", 4.0),
    ],
    "isolation_page": [
        ("Soft mounts", 6.0),
        ("Running up through resonance", 4.0),
        ("Two stages", 6.0),
        ("The floor shakes instead", 6.0),
    ],
    "forcing_page": [
        ("A step", 2.0),
        ("Watch the convolution build", 1.0),
        ("A pulse half a period long", 3.0),
        ("A square wave at a third", 10.0),
        ("Hammer blows", 8.0),
    ],
    "deriving_page": [
        ("Pull the block and let go", 3.0),
        ("No friction", 2.0),
        ("The disc breaks it loose", 2.0),
        ("A double pendulum in its slower mode", 3.0),
        ("Let go from 120° and 150°", 4.0),
    ],
    "bases_page": [
        ("Pluck one mass", 3.0),
        ("The arrows along the modes", 2.0),
        ("One arrow along x₁", 4.0),
        ("Unequal masses, mass-weighted", 2.0),
        ("Coupled through the masses", 2.0),
    ],
    "state_page": [
        ("Each mass's own coordinates", 2.0),
        ("The dampers couple the modes of M and K", 3.0),
        ("One state-space mode alone", 2.0),
        ("Heavier dampers: complex shapes", 2.0),
        ("Find A's modes by hand", 1.0),
        ("Mode 2 overdamped", 2.0),
    ],
    "rigid_body_page": [
        ("Spun about the middle axis", 4.0),
        ("Spun about the greatest axis", 3.0),
        ("An off-center mass tilts", 2.0),
        ("Pull the point mass in", 2.0),
        ("A kick from rest", 3.0),
        ("Euler's rates blow up", 1.0),
        ("Step it three ways", 1.0),
    ],
    "sim_page": [
        ("Resonance building up", 6.0),
        ("Non-proportional damping", 3.0),
        ("A complex mode, released", 2.0),
        ("One damper, from nothing", 1.0),
        ("Friction: a straight-line decay", 3.0),
        ("Vibration absorber", 6.0),
    ],
    "frf_page": [
        ("A driving point (H22)", 0.0),
        ("A force at a node", 0.0),
        ("Truncate the high modes", 0.0),
        ("Two forces at once", 0.0),
        ("Opposite signs, two antiresonances anyway", 0.0),
        ("Measure where the force is", 0.0),
    ],
    "mounts_page": [
        ("Level with the center of mass: six pure modes", 2.0),
        ("Tilted to the focus: decoupled again", 2.0),
        ("Run up through the modes", 6.0),
        ("A tilted crank: the torque roll axis", 2.0),
        ("The disc's spin: pitch and yaw split", 2.0),
    ],
    "coupling_page": [
        ("An absorber is already a 2-DOF model", 0.0),
        ("Two equal halves", 0.0),
        ("A light half, tuned", 0.0),
        ("The wrong mass for A", 0.0),
        ("A mode left out (8 masses)", 0.0),
    ],
    "cms_page": [
        ("One substructure: Guyan", 0.0),
        ("Cut at m4, one mode each", 0.0),
        ("Cut at m4, two modes each", 0.0),
        ("Free interface: Rubin", 0.0),
        ("Three methods compared", 0.0),
    ],
    "integration_page": [
        ("Ten steps a period", 3.0),
        ("Central difference's limit", 3.0),
        ("RK4's numerical damping", 3.0),
        ("A stiff mode beside the slow one", 0.5),
        ("The exact update and a sine force", 3.0),
    ],
    "continuum_page": [
        ("A string in beads", 1.0),
        ("Building the dispersion curve", 4.0),
        ("A ruler's overtones", 1.0),
        ("Two masses a cell", 4.0),
        ("A plate's nodal lines", 1.0),
    ],
    "frame_page": [
        ("A cantilever in four beams", 1.0),
        ("A portal frame: sway", 2.0),
        ("A Warren truss: bars only", 1.0),
        ("A damper in the first story", 2.0),
        ("Resonance from rest", 3.0),
    ],
    "signals_page": [
        ("A tone between lines", 2.0),
        ("Windows", 2.0),
        ("Aliasing", 2.0),
        ("A struck mode", 3.0),
        ("A chirp's spectrogram", 4.0),
    ],
    "random_page": [
        ("Base shake", 60.0),
        ("Force on the last mass", 60.0),
        ("Coarse lines", 120.0),
        ("Narrow band on mode 2", 60.0),
        ("The largest peak", 60.0),
    ],
    "gyroscope_page": [
        ("Let go at rest", 4.0),
        ("Steady precession", 4.0),
        ("Nearly upright at 400 rpm", 3.0),
        ("On a slippery table", 3.0),
        ("A tippe top spun fast", 2.0),
    ],
    "torsional_page": [
        ("Twist it by hand", 1.0),
        ("Run up through a critical", 6.0),
        ("Direct on line", 3.0),
        ("The gears' own mode", 2.0),
        ("A synchronous start", 3.0),
    ],
    "rotor_page": [
        ("Through the critical", 8.0),
        ("Tap it at speed", 3.0),
        ("Supports stiffer one way", 8.0),
        ("Balance it by hand", 4.0),
    ],
    "stability_page": [
        ("Internal damping", 4.0),
        ("A shaft stiffer one way", 5.0),
        ("Oil whirl", 6.0),
        ("Full rub", 3.0),
    ],
    "bearings_page": [
        ("Off center, sideways", 4.0),
        ("Push it, past the onset", 6.0),
        ("Held in the middle", 4.0),
        ("A slow amplifier", 2.0),
    ],
    "rotor_builder_page": [
        ("A disk off center", 1.0),
        ("An overhung fan run up", 8.0),
        ("A stepped compressor rotor", 2.0),
        ("A seal's swirl", 2.0),
    ],
    "diagnostics_page": [
        ("Outer race defect", 3.0),
        ("A cracked tooth", 2.5),
        ("A run-up through a resonance", 6.0),
        ("A cracked shaft run up", 6.0),
    ],
    "test_page": [
        ("A force at a node", 900.0),
        ("Force noise: H1 against H2", 1500.0),
        ("A short block", 400.0),
        ("Burst random needs no window", 900.0),
        ("One damper at the base: complex modes", 1300.0),
    ],
    "oma_page": [
        ("A short record", 700.0),
        ("Forces at m3 only", 3700.0),
        ("Colored forces", 3700.0),
        ("Noisy sensors", 3700.0),
        ("A machine running", 3700.0),
    ],
    "rotor_measurements_page": [
        ("One mode, run up quickly", 8.0),
        ("One mode, a constant force", 37.0),
        ("A fast run-up", 7.0),
        ("A narrow tracking filter", 9.0),
        ("Vertical and horizontal probes", 38.0),
    ],
    "updating_page": [
        ("One mass 20 % too heavy", 30.0),
        ("Two sensors", 20.0),
        ("Dampers twice too strong", 30.0),
        ("Update: find the stiff spring", 30.0),
        ("Update: regularized", 30.0),
    ],
    "planning_page": [
        ("Three sensors by effective independence", 20.0),
        ("Sensors bunched at the ground", 20.0),
        ("An ODS at mode 2's frequency", 40.0),
        ("Between two modes: a mix", 40.0),
        ("A reference that hardly moves", 40.0),
    ],
    "variability_page": [
        ("5 % scatter in the springs", 20.0),
        ("Damping scatter only", 20.0),
        ("A tuned bladed disk", 30.0),
        ("Mistune one blade", 30.0),
        ("Strong coupling, 1 % mistuning", 30.0),
        ("Forced response: one blade takes more", 30.0),
    ],
    "shock_page": [
        ("Half-sine", 1.5),
        ("Terminal-peak sawtooth", 1.5),
        ("A component on the last mass", 3.0),
        ("Modes combined", 3.0),
        ("Soft soil", 10.0),
        ("Base isolation", 10.0),
    ],
    "quarter_car_page": [
        ("A car on an average road", 12.0),
        ("A softer damper", 12.0),
        ("A softer spring", 12.0),
        ("A bump", 3.0),
        ("Half a car", 6.0),
    ],
    "fatigue_page": [
        ("A bracket on a shaken base", 12.0),
        ("Rainflow, a cycle at a time", 0.5),
        ("The ranges", 30.0),
        ("A steeper S–N curve", 30.0),
    ],
    "acoustics_page": [
        ("A shaker on a steel panel", 480.0),
        ("A corner mode", 160.0),
        ("The mass law", 480.0),
        ("Coincidence at an angle", 160.0),
    ],
    "duffing_page": [
        ("Hardening spring: up, then down", 60.0),
        ("Two stable states", 20.0),
        ("Pluck it: the backbone", 6.0),
        ("Pump a linear spring", 30.0),
    ],
    "fluid_page": [
        ("A cylinder in water", 4.0),
        ("Close the gap", 4.0),
        ("Sloshing in a tank", 12.0),
        ("A tuned liquid damper", 240.0),
    ],
    "self_excited_page": [
        ("Negative damping on a belt", 8.0),
        ("Stick-slip", 20.0),
        ("Lock-in", 40.0),
        ("A wing speeding up", 6.0),
    ],
    "active_control_page": [
        ("Velocity feedback at the tip", 6.0),
        ("Position instead", 6.0),
        ("Sensor and actuator apart", 6.0),
        ("Active against a tuned mass damper", 120.0),
        ("Skyhook on a shaking floor", 20.0),
    ],
}
UNPORTED = "placeholder"  # the egui example's page not ported (every page is): the shell's own texts


def clean(text: str) -> str:
    """Rich text as plain, one space between words."""
    text = re.sub(r"<br\s*/?>|</p>|</li>", " ", text)
    text = html.unescape(re.sub(r"<[^>]+>", "", text)).replace("\u00a0", " ").replace("\u2060", "")
    return " ".join(text.split())


def python_texts(*roots: QtWidgets.QWidget) -> set[str]:
    """What the Python page shows as text (`roots`: the page, and the window's run bar, where the egui's is the
    page's): its widgets', its plots' axes and series, and the body's labels."""
    found: list[str] = []
    for w in (child for root in roots for child in root.findChildren(QtWidgets.QWidget)):
        if not w.isVisible():
            continue
        found.append(w.accessibleName())  # what a screen reader reads, as AccessKit's labels on the egui side
        if isinstance(w, (QtWidgets.QLabel, LiveLabel)):
            found += re.split(r"</t[dh]>|</tr>", w.text())  # a table's cells, as the egui lays them out
        elif isinstance(w, QtWidgets.QAbstractButton) and w.text() not in ("◂", "▸"):  # those read by their names
            found.append(w.text().replace("&&", "\0").replace("&", "").replace("\0", "&"))
        elif isinstance(w, QtWidgets.QComboBox):
            found.append(w.currentText())
        elif isinstance(w, QtWidgets.QAbstractSpinBox):
            found.append(w.text())
        elif isinstance(w, QtWidgets.QGroupBox):
            found.append(w.title())
        elif isinstance(w, QtWidgets.QTabBar):
            found += [w.tabText(i).replace("&&", "&") for i in range(w.count())]
        if isinstance(w, pg.PlotWidget):
            found.append(w.accessibleName())
            item = w.getPlotItem()
            for side in ("left", "bottom", "right", "top"):
                axis = item.getAxis(side)
                if axis.isVisible() and axis.label.isVisible() and axis.labelText:
                    found.append("axis: " + clean(axis.labelString()))
            if item.legend is not None and item.legend.isVisible():  # a series' name shows only in a legend
                found += ["series: " + label.text for _, label in item.legend.items if label.isVisible()]
            if isinstance(w, FreeBodyView):
                found += [f"label: {s.toPlainText()} {z.toPlainText()}" for s, z in zip(w.symbols, w.sizes)]
            else:
                found += [
                    "label: " + t.toPlainText()
                    for t in item.items
                    if isinstance(t, pg.TextItem) and t.isVisible() and t.toPlainText()
                ]
    texts = {c for c in (clean(t) for t in found) if c}
    return {t for t in texts if f"series: {t}" not in texts}  # a legend's entry is its series too, as on the egui side


def chrome(text: str, attr: str) -> bool:
    """A text of the egui shell's that names the page (n / N, its group and title) or isn't shown (a panel's
    resize handle), which a page not ported doesn't share."""
    for group, members in links.COURSE:
        for name, title, _ in members:
            if name == attr and text == clean(f"{group}: {title.replace('&&', '&')}"):
                return True
    themes = {t["name"] for t in json.loads((NATIVE / "data" / "themes.json").read_text(encoding="utf-8"))["themes"]}
    return bool(re.fullmatch(r"\d+ / \d+", text)) or text == "Resize panel" or text in themes


def egui_run(page: str, trial: int, seconds: float, tab: int, theme: str, png: Path) -> set[str]:
    """The egui page in the state: its screenshot written to `png`, and its texts."""
    with tempfile.TemporaryDirectory() as scratch:
        ppm, texts = Path(scratch) / "shot.ppm", Path(scratch) / "texts.json"
        command = [str(EXAMPLE), page, str(trial), str(seconds), str(tab), theme, str(ppm), str(texts)]
        if shutil.which("xvfb-run"):  # a screen of its own, the window's size, untouched by a desktop's scaling
            command = ["xvfb-run", "-a", "-s", f"-screen 0 {SIZE[0]}x{SIZE[1]}x24", *command]
        subprocess.run(command, check=True, timeout=600, capture_output=True)
        Image.open(ppm).save(png)
        return {c for c in (clean(t) for t in json.loads(texts.read_text(encoding="utf-8"))) if c}


def compared(python: set[str], egui: set[str]) -> dict[str, list]:
    """The texts only one side shows; those near one on the other side (the same text worded or numbered
    differently) paired, with the words that differ."""
    py, eg = sorted(python - egui), sorted(egui - python)
    pairs = []
    for p in list(py):
        best = max(eg, key=lambda e: difflib.SequenceMatcher(None, p, e).ratio(), default=None)
        if best is not None and difflib.SequenceMatcher(None, p, best).ratio() >= 0.75:
            a, b = p.split(), best.split()
            words = difflib.SequenceMatcher(None, a, b)
            diff = [
                (" ".join(a[i1:i2]), " ".join(b[j1:j2])) for op, i1, i2, j1, j2 in words.get_opcodes() if op != "equal"
            ]
            pairs.append({"python": p, "egui": best, "differ": diff})
            py.remove(p)
            eg.remove(best)
    return {"python_only": py, "egui_only": eg, "near": pairs}


def side_by_side(left: Path, right: Path, out: Path) -> None:
    a, b = Image.open(left).convert("RGB"), Image.open(right).convert("RGB")
    pair = Image.new("RGB", (a.width + b.width + 12, max(a.height, b.height)), "white")
    pair.paste(a, (0, 0))
    pair.paste(b, (a.width + 12, 0))
    pair.save(out)


def sim_step(page, trial: int, seconds: float) -> None:
    """Simulation & modal analysis's trial `trial` run on by `seconds` of simulated time, then paused and drawn."""
    from vib_tutorial.course.sim_trials import TRIALS

    page.apply_trial(TRIALS[trial])
    end = page.sim.t + seconds
    while page.sim.t < end - 1e-9:
        page._sim_target = min(end, page.sim.t + 0.05)
        page._start()
        page._collect()
    page.controls.run.setChecked(False)
    page._tick()


def run_page(attr: str, out: Path, quick: bool) -> list[dict]:
    """Every state of page `attr`, both sides: what the report lists."""
    out.mkdir(parents=True, exist_ok=True)
    names = [t.name for t in links.page_module(attr).TRIALS]  # in the order the port's are exported
    wanted = [(-1, "as it opens", 0.0)] + [
        (next(i for i, n in enumerate(names) if n.startswith(start)), start, seconds) for start, seconds in STATES[attr]
    ]
    if quick:
        wanted = wanted[:2]
    shell = egui_run(UNPORTED, -1, 0.0, 0, "Light", out / "unported.png")
    rows = []
    for n, (trial, name, seconds) in enumerate(wanted):
        themes = ["Light"] if quick or n > 1 else ["Light", "Dark"]
        for theme in themes:
            window = MainWindow()
            window.sim_page.loop.enabled = False
            window.set_theme(theme)
            window.resize(*SIZE)
            window.show()
            QTest.qWait(200)
            page = getattr(window, attr)
            window.pages.setCurrentWidget(page)
            if hasattr(page, "loop"):
                page.loop.enabled = False
            if trial >= 0 and attr == "sim_page":  # not a LivePage: its trial, stepped, then paused
                sim_step(page, trial, seconds)
            elif trial >= 0 and not hasattr(page, "step"):  # nothing runs (FRF matrix): its trial alone
                page.load_trial(trial)
            elif trial >= 0:
                page.load_trial(trial)
                page.step(seconds)
                page._run(False)
            tabs = page.tabs.count()
            for tab in range(1 if quick else tabs):
                if theme == "Dark" and tab > 0:
                    break
                page.tabs.setCurrentIndex(tab)
                QTest.qWait(250)
                stem = f"{n}-{theme}-tab{tab}"
                window.grab().save(str(out / f"{stem}-python.png"))
                python = python_texts(page, window.run_bar) - shell  # the run bars' shared buttons (Reset)
                shown = egui_run(attr, trial, seconds, tab, theme, out / f"{stem}-egui.png") - shell
                # a legend's entry is its series too
                egui = {t for t in shown if not chrome(t, attr) and f"series: {t}" not in shown}
                side_by_side(out / f"{stem}-python.png", out / f"{stem}-egui.png", out / f"{stem}.png")
                rows.append(
                    {
                        "state": name if trial < 0 else f"{names[trial]} ({seconds:g} s)",
                        "theme": theme,
                        "tab": page.tabs.tabText(tab).replace("&&", "&"),
                        "image": f"{stem}.png",
                        **compared(python, egui),
                    }
                )
                r = rows[-1]
                print(
                    f"  {r['state']}, {theme}, {r['tab']}: {len(r['near'])} differing, "
                    f"{len(r['python_only'])} Python only, {len(r['egui_only'])} egui only"
                )
            window.close()
            gui.close_graphics(window)
    return rows


def report(attr: str, rows: list[dict], out: Path) -> None:
    def items(texts: list[str]) -> str:
        return "".join(f"<li>{html.escape(t)}</li>" for t in texts) or "<li><i>none</i></li>"

    def near(pairs: list[dict]) -> str:
        if not pairs:
            return ""
        rows = "".join(
            "<tr><td>"
            + html.escape(p["python"])
            + "</td><td>"
            + html.escape(p["egui"])
            + "</td><td>"
            + "; ".join(f"<b>{html.escape(a) or '∅'}</b> → <b>{html.escape(b) or '∅'}</b>" for a, b in p["differ"])
            + "</td></tr>"
            for p in pairs
        )
        return f"<h3>Near the same, differing</h3><table><tr><th>Python</th><th>egui</th><th>What differs</th></tr>{rows}</table>"

    parts = [
        f"<h1>Parity: {attr}</h1><p>Python on the left, egui on the right; the texts only one side shows below each "
        "pair.</p>"
    ]
    for r in rows:
        parts.append(
            f"<h2>{html.escape(r['state'])}: {html.escape(r['tab'])}, {r['theme']}</h2>"
            f'<img src="{r["image"]}" style="width:100%">'
            f"<table><tr><th>Only the Python shows</th><th>Only the egui shows</th></tr>"
            f"<tr><td valign=top><ul>{items(r['python_only'])}</ul></td>"
            f"<td valign=top><ul>{items(r['egui_only'])}</ul></td></tr></table>" + near(r["near"])
        )
    (out / "report.html").write_text(
        "<!DOCTYPE html><meta charset=utf-8><title>Parity: " + attr + "</title>"
        "<style>body{font-family:sans-serif;margin:1em} td{width:50%} li{font-size:13px}</style>" + "".join(parts),
        encoding="utf-8",
    )
    (out / "texts.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pages", nargs="*", help="ported pages' attributes (all of them if none)")
    parser.add_argument("--out", type=Path, default=ROOT / "parity", help="where the pairs and reports go")
    parser.add_argument("--quick", action="store_true", help="the opening and the first trial, first tab, Light")
    args = parser.parse_args(argv)
    if not os.environ.get("DISPLAY") and not shutil.which("xvfb-run"):
        sys.exit("The egui side needs a display: run under a desktop, or install xvfb-run.")
    subprocess.run(["cargo", "build", "--release", "-p", "vib-app", "--example", "parity"], cwd=NATIVE, check=True)
    gui.make_app("Light")
    for attr in args.pages or list(STATES):
        print(attr)
        rows = run_page(attr, args.out / attr, args.quick)
        report(attr, rows, args.out / attr)
        differ = sum(bool(r["python_only"] or r["egui_only"] or r["near"]) for r in rows)
        print(f"{attr}: {len(rows)} views, {differ} with texts that differ: {args.out / attr / 'report.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
