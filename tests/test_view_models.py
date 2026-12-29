"""The view models (src/vib_tutorial/view_models/): what each page prints, as printed; and that nothing needs Qt.

None of these tests builds a QApplication: a view model is plain functions from a page's settings to what it
shows, so its readouts are checked here against the numbers its notes and trials quote.
"""

import math
import re

import numpy as np
import pytest
from notes_quoting import quoted

import vib_tutorial.view_models as view_models
from vib_tutorial.core.isolation import Isolator, Mount, deflection_for
from vib_tutorial.course.isolation_trials import TRIALS
from vib_tutorial.view_models import isolation as view
from vib_tutorial.view_models.isolation import IsolationTrial, isolator
from vib_tutorial.view_models.live_isolation import FLOOR, MACHINE, by_speed
from vib_tutorial.view_models.recorder import Point


def test_nothing_needs_qt():
    """The Python is content and reference, with no Qt (#950 A12): Qt isn't installed, so a test that imports a module
    and looks for PySide6 in sys.modules can't fail. What can: a module that imports it (which would fail only where
    it runs), or a dependency that brings it back."""
    import ast
    from pathlib import Path

    qt = ("PySide6", "shiboken6", "pyqtgraph", "PyQt5", "PyQt6")
    root = Path(view_models.__file__).parents[1]
    importing = []
    for path in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            importing += [f"{path.relative_to(root)}: {n}" for n in names if n.split(".")[0] in qt]
    assert importing == []
    repo = root.parents[1]
    for name in ("pyproject.toml", "uv.lock"):
        text = (repo / name).read_text(encoding="utf-8").lower()
        assert not [q for q in qt if f'"{q.lower()}' in text], f"{name} names a Qt package"


def test_view_models_leave_the_numerics_to_core():
    """No view model imports SciPy (#574 item 4): an exponential, a filter, a fit or an interpolation is core's, so a
    view model stays what a page shows, worked out from core's results."""
    from pathlib import Path

    for path in Path(view_models.__file__).parent.glob("*.py"):
        code = re.sub(r"#.*", "", path.read_text(encoding="utf-8"))
        assert not re.search(r"^\s*(import scipy|from scipy)", code, re.M), path.name


# ------------------------------------------------------------------ Vibration isolation


def defaults() -> Isolator:
    return isolator(IsolationTrial("", ""))


def at_speed(t: IsolationTrial, shaking: int = MACHINE) -> str:
    """The readout once the trial's speed has landed its T (the theory's: a dwell lands it to 0.05 %)."""
    iso = isolator(t)
    return view.steady_note(iso, iso.at_speed()[2], shaking)


def test_isolation_readouts_print_the_worked_example():
    """The page's readouts on its defaults show the worked example's figures, as the notes round them."""
    iso = defaults()
    info = view.mount_info(iso)
    assert f"c = {quoted('isolation', '442.9')} N·s/m" in info
    assert f"f<sub>n</sub> = {quoted('isolation', '7.048')} Hz" in info
    note = at_speed(IsolationTrial("", ""))
    assert f"{quoted('isolation', '22.6')} N reaches the floor" in note
    assert f"T = {quoted('isolation', '0.0916')}" in note
    assert f"isolation {quoted('isolation', '90.8 %'):g} % (-{quoted('isolation', '20.8')} dB)" in note
    assert "pulls with 247 N" in note and "±109 µm" in note  # the trial's figures (246.7 N in the example)
    assert view.chart(iso).note.startswith("This machine: 1500 rpm on 5 mm mounts, isolating 90.8 %")


def test_isolation_trials_readouts_say_what_their_notes_do():
    """Each trial's note, against the page's readout once the trial's speed has landed its T."""
    notes = {t.name: at_speed(t, t.shaking) for t in TRIALS}
    infos = {t.name: view.mount_info(isolator(t)) for t in TRIALS}
    assert "isolation 90.8 %" in notes["Soft mounts"]  # "91 % isolation"
    assert "f<sub>n</sub> = 28.78 Hz" in infos["Stiff mounts"]  # 28.8 Hz
    assert "amplified 3.86 times" in notes["Stiff mounts"]  # 3.9 times
    assert "T = 0.2," in notes["Soft mounts, more damping"]  # 20 %
    assert "T = 0.0701" in notes["An elastically supported damper"]  # 7.0 %
    assert "T = 0.038," in notes["Two stages"]  # 3.8 %
    assert "±27.1 µm" in notes["An inertia block"]  # ±27 µm instead of ±109 µm
    assert "the machine ±9.16 µm: T = 0.0916" in notes["The floor shakes instead"]
    run = next(t for t in TRIALS if t.name == "Running up through resonance")
    assert "f<sub>n</sub> = 7.048 Hz (423 rpm)" in view.mount_info(isolator(run))  # 420 rpm


def test_isolation_amplifying_mounts_say_so_everywhere():
    """Below √2 f_n the readouts say "amplified", never a negative isolation."""
    stiff = IsolationTrial("", "", deflection_mm=0.3)
    for text in (at_speed(stiff), view.chart(isolator(stiff)).note):
        assert "amplified 3.86 times" in text and not re.search(r"-[\d.]+ %", text)
    assert "isolating" not in view.chart(isolator(stiff)).note


def test_isolation_transmissibility_is_built_from_the_points_and_the_theory_on_request():
    state = IsolationTrial("", "")
    iso = isolator(state)
    fn = iso.natural_hz
    k = view.key(state)
    points = [
        Point(25.0, complex(0.09, 0.01), (k, MACHINE)),
        Point(10.0, complex(0.9, 0.1), (k, MACHINE)),
        Point(25.0, complex(0.0916, 0.0), (k, FLOOR)),
        Point(25.0, complex(0.2, 0.0), (view.key(IsolationTrial("", "", zeta=0.3)), MACHINE)),  # before a change
    ]
    v = view.t_view(state, points, False)
    assert list(v.machine.x) == pytest.approx([10.0 / fn, 25.0 / fn]) and v.machine.y[1] == pytest.approx(
        abs(0.09 + 0.01j)
    )
    assert list(v.floor.x) == pytest.approx([25.0 / fn]) and v.earlier.x.size == 1
    assert v.isolator.x.size == 0 and v.family == ()  # no theory until asked for
    assert "fall on one curve" in v.note and v.speed == pytest.approx(25.0 / fn)
    shown = view.t_view(state, points, True)
    assert len(shown.family) == len(view.FAMILY) and all(c.x is view.RATIOS for c in shown.family)
    for c in shown.family:  # every plain mount passes T = 1 at √2 f_n, whatever its damping
        assert np.interp(math.sqrt(2), c.x, c.y) == pytest.approx(1.0, abs=2e-3)
    peaks = [np.nanmax(c.y) for c in shown.family]  # the resonant peak falls as the damping rises
    assert peaks[0] > 100 and peaks == sorted(peaks, reverse=True)
    assert np.interp(25.0 / fn, *shown.isolator) == pytest.approx(iso.at_speed()[2], rel=1e-3)
    assert "Run the machine" in view.t_view(state, [], False).note
    # (a key that only differs in speed or unbalance is the same mounts)
    assert view.key(IsolationTrial("", "", rpm=900.0, unbalance=0.02)) == k
    bare = view.t_view(IsolationTrial("", "", zeta=0.0), [], True)
    assert np.isfinite(bare.isolator.y).all()  # the resonance is left out


def test_isolation_floor_force_tab():
    state = IsolationTrial("", "")
    iso = isolator(state)
    rpm, peaks = np.array([300.0, 423.0, 600.0]), np.array([10.0, 111.0, 40.0])
    v = view.force_view(state, rpm, peaks, True)
    assert "111 N at 423 rpm" in v.note and v.title == "Force on the floor" and v.unit == "N"
    assert np.allclose(v.rigid.y, iso.force_at(v.rigid.x / 60))
    assert np.allclose(v.theory.y, iso.transmissibility(v.rigid.x / 60) * v.rigid.y)
    assert v.rpm_range[1] >= 1.25 * iso.rpm
    floor = view.force_view(IsolationTrial("", "", shaking=FLOOR), np.empty(0), np.empty(0), False)
    assert floor.title == "Machine's motion" and floor.theory.x.size == 0 and "Run the machine up" in floor.note
    # each whole turn's peak: a steady sine's peak at its speed
    t = np.linspace(0.0, 1.0, 10001)
    phase = 2 * np.pi * 10 * t
    r, pk = by_speed(t, np.full(t.size, 10.0), phase, 3.0 * np.cos(phase))
    assert r == pytest.approx(600.0) and pk == pytest.approx(3.0, rel=1e-4) and r.size == 9


def test_isolation_design_note():
    iso = defaults()
    assert "a sag of 4.37 mm or more" in view.design_note(iso, 0.9)
    assert 1e3 * deflection_for(iso.speed_hz, 0.9) == pytest.approx(4.37, abs=0.005)
    assert view.design_note(iso, 1.0) == ""  # no mount isolates everything


def test_isolation_chart():
    iso = isolator(IsolationTrial("", "", mount=Mount.TWO_STAGE))
    v = view.chart(iso)
    assert len(v.levels) == len(view.CHART_LEVELS)
    # more isolation needs more sag, at every speed; and less at a higher speed
    sags = np.array([c.y for c in v.levels])
    assert (np.diff(sags, axis=0) > 0).all() and (np.diff(sags, axis=1) < 0).all()
    assert (float(v.now.x[0]), float(v.now.y[0])) == pytest.approx((1500.0, 5.0))


# ------------------------------------------------------------------ Forcing an oscillator


def test_forcing_info_and_the_step_worked_example():
    """The readouts on the defaults, as the notes' worked example rounds them, and the convolution 0.3 s after a
    1 N push, from the run's own record (752 µm)."""
    from vib_tutorial.core.sdof import Oscillator
    from vib_tutorial.core.transient import Pulse, PulseKind
    from vib_tutorial.view_models import forcing as fv
    from vib_tutorial.view_models import live_forcing as lf

    osc = fv.oscillator(fv.ForcingTrial("", ""))
    assert osc == Oscillator()
    text = fv.info(osc)
    assert f"f<sub>n</sub> = {quoted('forcing', '3.18')} Hz" in text
    assert f"T<sub>n</sub> = {quoted('forcing', '0.314')} s" in text
    assert f"ω<sub>d</sub> = {quoted('forcing', '19.97')} rad/s" in text
    live = lf.LiveForcing(osc)
    live.apply(Pulse(PulseKind.STEP, 1.0))
    for _ in range(30):
        live.advance(1 / 60)
    v = fv.conv_view(lf.convolution(live, 0.3), osc)
    micro = f"{1000 * quoted('forcing', '0.752'):g} µm"
    assert f"At {quoted('forcing', '0.3')} s after" in v.note and v.note.count(micro) == 2  # the area and the run
    assert "Apply a force" in fv.conv_view(None, osc).note
    assert fv.drive_note(live).startswith("Acting: a push of 1 N (held")


def test_forcing_harmonics_the_square_wave_worked_example():
    """The Harmonics tab's note on the page's square wave, once steady (its lines the series', to 0.05 %)."""
    import numpy as np

    from vib_tutorial.core.periodic import response_coefficients
    from vib_tutorial.view_models import forcing as fv
    from vib_tutorial.view_models.live_forcing import Harmonics

    state = fv.ForcingTrial("", "")
    osc, wave = fv.oscillator(state), fv.forcing(state)
    X = response_coefficients(osc, wave, 5)
    v = fv.harmonics_view(Harmonics(1.0, wave.coefficients(5), X, True), osc, wave, 5, True)
    shares = [quoted("forcing", "80.6 %"), quoted("forcing", "19.1 %"), quoted("forcing", "0.3 %")]
    assert v.note == f"The swing's power by harmonic: 3rd {shares[0]:g} %, 1st {shares[1]:g} %, 5th {shares[2]:g} %."
    assert np.allclose(v.response_series.y, np.abs(X)) and v.receptance.x.size == 400
    waiting = fv.harmonics_view(Harmonics(1.0, wave.coefficients(5), X, False), osc, wave, 5, False)
    assert waiting.response.x.size == 0 and "Waiting" in waiting.note and waiting.receptance.x.size == 0


def test_forcing_pulse_spectrum_built_by_hand():
    import numpy as np

    from vib_tutorial.core.transient import PulseKind, peak_ratio
    from vib_tutorial.view_models import forcing as fv
    from vib_tutorial.view_models.live_forcing import PulsePeak

    points = [PulsePeak(PulseKind.RECTANGLE, 0.5, 1.85, 0.05), PulsePeak(PulseKind.HALF_SINE, 0.8, 1.65, 0.05)]
    v = fv.pulse_view(points, 0.05, False)
    assert v.theory == {} and list(v.points["RECTANGLE"].y) == [1.85] and v.points["RAMP"].x.size == 0
    assert "2 pulses" in v.note and "half-sine pulse 0.8 periods long peaked at 1.65" in v.note
    shown = fv.pulse_view(points, 0.05, True)
    assert np.allclose(shown.theory["RAMP"].y, peak_ratio(0.05, PulseKind.RAMP, fv.RATIOS))
    assert fv.pulse_view(points, 0.2, False).points["RECTANGLE"].x.size == 0  # another damping's points aside
    assert fv.wave_hz(fv.ForcingTrial("", "", tune=3)) == pytest.approx(1.0610, abs=1e-4)


# Where a g or e format code is right: SVG and LaTeX numbers, CSV and the frame log, Qt's scale factor, the
# formatter itself (#409 U-17).
G_FORMAT_KEPT = (
    "figures.py",
    "plot_export.py",
    "frame_stats.py",
    "display_size.py",
    "text.py",
    "maths.py",
    "notes_render.py",
    "font_metrics.py",
)
G_FORMAT = re.compile(r"\{[^{}]*:[#+,]?\.?\d*[ge]\}|:\.\{\w+\}[ge]\}")


def test_no_page_prints_with_a_g_or_e_format_code():
    """Every number the pages show goes through `text.number` (`sig`, `fmt`, …), which never prints e-notation:
    a `{x:.3g}` gives 1.23e+04 or 4.62e-07 once x is large or small enough (#409 U-17). A `float(f"{x:.3g}")`
    rounds rather than prints, and stays."""
    from pathlib import Path

    root = Path(view_models.__file__).parent.parent
    found = []
    for path in sorted(p for d in ("course", "view_models") for p in (root / d).glob("*.py")):
        if path.name in G_FORMAT_KEPT or path.name.endswith("_figures.py"):
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if G_FORMAT.search(line) and 'float(f"' not in line:
                found.append(f"{path.name}:{n}: {line.strip()}")
    assert not found, "\n".join(found)


def test_numbers_print_one_way():
    """`view_models/text.py` (#316 D8): figures with trailing zeros dropped unless asked, no −0, SI prefixes in
    a range, and the pages' own formatters are calls to it."""
    from vib_tutorial.view_models.duffing import fmt_length, sig3
    from vib_tutorial.view_models.text import entry, fixed, fmt, number, plain
    from vib_tutorial.view_models.torsional import fmt_torque

    assert number(2.5) == "2.5" and number(2.5, zeros=True) == "2.50" and number(-1e-9, 2) == "-1×10⁻⁹"
    assert number(-0.0001, 1) == "-0.0001" and number(float("inf")) == "∞" and number(float("nan")) == "–"
    assert sig3(24.0) == "24.0" and sig3(8.8) == "8.80" and sig3(112.4) == "112"
    assert fmt(0.0251, "m") == "25.1 mm" and fmt(0.0, "m") == "0 m" and fmt(9.996e-4, "m") == "1 mm"
    assert fmt(1.234e7, "N/m", largest="G", smallest="µ") == "12.3 MN/m" and fmt(1.234e7, "N/m") == "12,300 kN/m"
    assert fmt(1e-10, "m") == "0.1 nm"  # past the smallest prefix: kept at it
    assert fmt_length(0.024) == "24.0 mm" and fmt_length(2.0) == "2.00 m" and fmt_length(2500.0) == "2.50 km"
    assert fmt_torque(1500.0) == "1.5 kN·m" and fmt_torque(12.0) == "12 N·m"
    # no e-notation (#409 U-17): separators from 10,000, a power of ten only past 10⁹ or below 10⁻⁵
    assert number(7363, 4) == "7363" and number(56_820, 4) == "56,820" and number(1.0343e5, 5) == "103,430"
    assert number(4.62e-7) == "4.62×10⁻⁷" and number(1.2e12) == "1.2×10¹²" and number(2.5e-5) == "0.000025"
    assert (
        entry(3e-12, scale=100.0) == "0"
        and entry(1.25e8) == "125,000,000"
        and entry(1.25e10) == "1.25×10¹⁰"
        and entry(-0.5) == "-0.5"
    )
    assert (
        plain(0.6612, "g", 4) == "0.6612 g"
        and fixed(-0.04, 1) == "0"
        and fixed(2.0, 1) == "2"
        and fixed(2.25, 2) == "2.25"
    )


def test_record_buffers_keep_the_latest():
    """`view_models/record.py` (#409 S-9): full, a buffer drops its oldest half and keeps the newest; the chain's
    `History` numbers every sample it ever stored (`offset`), dropped ones too."""
    from vib_tutorial.view_models.record import ENERGY_COLUMNS, History, SampleBuffer

    b = SampleBuffer(2, capacity=10)
    for start in range(0, 16, 4):
        t = np.arange(start, start + 4, dtype=float)
        b.extend(t, np.column_stack([t, -t]))
    t, y = b.window(100.0)
    assert t[-1] == 15.0 and list(y[-1]) == [15.0, -15.0] and b.size <= 10 and np.all(np.diff(t) == 1.0)
    assert list(b.window(2.0)[0]) == [13.0, 14.0, 15.0]
    h = History(1, capacity=8)
    for start in range(0, 20, 5):
        t = np.arange(start, start + 5, dtype=float)
        z = np.zeros((5, 1))
        h.extend(t, z, z, t, np.zeros((5, len(ENERGY_COLUMNS))), np.zeros((5, 2)))
    assert h.t[h.size - 1] == 19.0 and h.offset + h.size == 20, "every sample numbered"
    h.reset(2)
    assert h.size == 0 and h.offset == 20 and h.x.shape[1] == 2


def test_history_offset_numbers_samples():
    import numpy as np

    from vib_tutorial.view_models.record import ENERGY_COLUMNS, History

    h = History(1, capacity=100)
    count = 0

    def extend(k):
        nonlocal count
        ts = np.arange(count, count + k, dtype=float)  # t is the sample's number
        e = np.zeros((k, len(ENERGY_COLUMNS)))
        h.extend(ts, np.zeros((k, 1)), np.zeros((k, 1)), np.zeros(k), e, np.zeros((k, 2)))
        count += k
        assert h.t[0] == h.offset and h.offset + h.size == count

    for k in (30, 40, 50, 7, 250, 60):  # compactions, and a batch larger than the buffer
        extend(k)
    h.reset(1)
    assert h.offset == count  # numbering continues after a reset
    extend(10)
