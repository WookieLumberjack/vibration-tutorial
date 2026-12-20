"""The spike pages' sessions (#689 item 10): scripted runs of the Single oscillator's and Rotor stability's sessions
with no Qt, as another front end would drive them; and a fresh interpreter's check that a whole session never loads
Qt. The pages' own tests (`test_sdof_page.py`, `test_stability_page.py`) check the widgets drive them so."""

from __future__ import annotations

import dataclasses
import subprocess
import sys

import pytest
from helpers import advance_for  # noqa: F401  (the helpers module sets the tests' environment)

from vib_tutorial.course import stability_trials as st
from vib_tutorial.course.sdof_trials import TRIALS as SDOF_TRIALS
from vib_tutorial.view_models import sdof as sdof_view
from vib_tutorial.view_models import stability as view
from vib_tutorial.view_models.sdof import SdofTrial
from vib_tutorial.view_models.sdof_session import MEASURE_EVERY, SdofSession
from vib_tutorial.view_models.stability_session import NO_BOXES, StabilitySession, boxes_note

FRAME = 1 / 60


def _run(session, seconds: float) -> None:
    for _ in range(round(seconds / FRAME)):
        session.advance(FRAME)


def test_an_sdof_session_plucks_changes_and_scrubs():
    s = SdofSession()
    ringing = next(t for t in SDOF_TRIALS if t.name.startswith("Ringing down"))
    assert s.setup(ringing) and s.live.x == pytest.approx(1e-3 * ringing.x0_mm) and s.handled_at is None
    _run(s, 1.0)
    assert abs(s.live.x) < 1e-3 * ringing.x0_mm and s.ghost.t == pytest.approx(s.live.t)
    s.handled()
    first = s.handled_at
    s.push(dataclasses.replace(ringing, stiffness=800.0))  # a live change: the run carries on, marked
    s.handled()
    assert s.handled_at == first and s.live.params.stiffness == 800.0 and s.live.edits
    x = s.grab()
    s.pull(x + 0.005)
    assert s.held and s.live.x == pytest.approx(x + 0.005)
    s.let_go()
    _run(s, 0.5)
    view = s.scrub(0.5, ghosted=False)
    assert view.ghost is None and view.swing >= abs(view.x) and "paused at" in view.clock
    s.reset()
    assert s.live.t == 0 and s.live.x == 0


def test_an_sdof_sessions_sweep_lands_a_point_at_each_frequency_then_ends():
    state = SdofTrial("", "", drive=True, sweep=True, sweep_points=3)
    s = SdofSession()
    assert s.setup(state)
    first = s.start_sweep(state)
    assert first is not None and s.measure(sdof_view.key(state)) is None, "nothing's steady at the start"
    landed, ended = [], False
    for _ in range(4000):
        s.advance(FRAME)
        m = s.measure(sdof_view.key(state))
        if m is None:
            continue
        landed.append(s.live.drive.freq_hz)
        if m.ended:
            ended = True
            break
        assert m.next_hz is not None  # the page sets the drive there
        s.push(dataclasses.replace(state, freq_hz=m.next_hz))
    assert ended and s.sweep is None and len(s.recorder.points) == 3 == len(set(landed))
    assert MEASURE_EVERY > 0


def test_a_stability_session_keeps_its_rules():
    asym = next(t for t in st.TRIALS if t.name == "A shaft stiffer one way")
    s = StabilitySession()
    shown = s.load(asym)
    assert shown.target_rpm == asym.running_rpm() and s.live.t == 0 and s.handled_at is None
    s.advance(1e-9)  # under half a step: the whole-step rule takes one step
    assert s.live.t == pytest.approx(s.live.sim.step_size())
    _run(s, 1.0)
    s.tap()
    _run(s, 1.0)
    assert s.handled_at is not None
    while not s.live.tripped and s.live.t < 120.0:  # held between the axes' criticals, it grows until it trips
        s.advance(0.5)
    assert s.live.tripped
    t, decays = s.live.t, len(s.live.decays)
    s.advance(0.5)
    assert s.live.t == t, "a tripped run takes no steps"
    assert s.resume(s.state(shown)) and s.live.t == 0 and len(s.live.decays) == decays, "the points kept"
    box = view.element_boxes(s.system, 0)[0]  # the first part's first box
    before, edits = s.system, len(s.live.edits)
    assert not s.edit(0, 0, box.value), "the same value: no change"
    assert s.edit(0, 0, min(box.high, 1.1 * box.value)) and s.system != before, "a live change"
    assert s.live.system == s.system and len(s.live.edits) > edits
    kept = dataclasses.replace(s.loaded, tab=st.TAB_WATERFALL, log=False)
    fresh = s.preset(dataclasses.replace(kept, preset=st.PRESETS[0]))
    assert fresh.preset == st.PRESETS[0] and fresh.tab == st.TAB_WATERFALL and not fresh.log
    assert boxes_note([]) == NO_BOXES and boxes_note([object()]) == ""
    assert "rpm" in s.context("Classic") and "paused at" in s.clock(0.0)


def test_a_whole_session_runs_without_qt():
    """The readiness check for a session (#689 item 10): each page's scripted session in a fresh interpreter, which
    never loads Qt."""
    code = (
        "import sys, dataclasses\n"
        "from vib_tutorial.view_models.sdof_session import SdofSession\n"
        "from vib_tutorial.view_models.stability_session import StabilitySession\n"
        "from vib_tutorial.course.sdof_trials import TRIALS\n"
        "s = SdofSession(); s.setup(TRIALS[0])\n"
        "for _ in range(60): s.advance(1 / 60)\n"
        "s.scrub(0.5, True)\n"
        "r = StabilitySession(); r.tap()\n"
        "for _ in range(60): r.advance(1 / 60)\n"
        "assert not [m for m in sys.modules if m.startswith(('PySide6', 'pyqtgraph', 'shiboken'))], 'Qt loaded'\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
