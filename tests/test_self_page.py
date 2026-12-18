"""Self-excited vibration, rebuilt live (#478): the block on its belt, the square in wind, the cylinder in a current
and the wing run as they're tapped; a tap lands its ζ, a steady swing its amplitude; the grips and the boxes
change each as it runs (the momentum kept), the forces are drawn beside it, and predictions come after play."""

from __future__ import annotations

import os

import pytest
from test_sdof_page import drag

from vib_tutorial.course.self_excited_trials import TRIALS
from vib_tutorial.view_models import self_excited as view
from vib_tutorial.view_models.live_self import BELT, GALLOP, VIV, WING

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("self_excited_page")
    p = w.self_excited_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    p.body.grab()  # laid out: its grips have their places on screen
    return p


def trial(name: str) -> int:
    return next(i for i, t in enumerate(TRIALS) if t.name.startswith(name))


def points(item) -> int:
    x, _ = item.getData()
    return 0 if x is None else len(x)


def test_it_opens_at_rest_with_things_to_try_after_its_boxes(page):
    assert not page.running and page.live.t == 0 and page.live.v == 0
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == [
        "What runs",
        "Its source, mass, spring and damper",
        "The belt's friction",
        "The section",
        "The cylinder",
        "The wing",
        "Things to try",
    ]
    tabs = [page.tabs.tabText(i) for i in range(page.tabs.count())]
    assert tabs == ["Onset", "Amplitude", "Phase plane", "Theory"]
    assert page.belt_box.isVisible() and not page.section_box.isVisible() and page.forces_across.isVisible()
    page.body_box.setCurrentIndex(view.BODIES.index(GALLOP))  # the switch: the square in wind, its own numbers
    assert page.live.params.body == GALLOP and page.section_box.isVisible() and not page.belt_box.isVisible()
    assert page.speed_box.value() == 6.0 and page.mass.value() == 5.0 and page.forces_up.isVisible()
    assert page.own_box.label(page.speed_box).text() == "Wind U:" and page.mass.suffix() == " kg/m"
    page.body_box.setCurrentIndex(view.BODIES.index(VIV))
    assert page.tabs.currentIndex() == view.TAB_AMPLITUDE and page.cylinder_box.isVisible()
    page.body_box.setCurrentIndex(view.BODIES.index(WING))
    assert page.wing_box.isVisible() and page.live.params.pitch_hz == pytest.approx(6.0, abs=0.001)


def test_a_tap_lands_its_onset_and_the_swing_its_amplitude(page, app):
    body = page.body
    at = body.press_point("body")
    drag(body, at, at + type(at)(0.2, 0.0), app)  # the block pulled a little and let go: a tap
    assert page.running and page.live.held is None and page.live.tapped_from > 0
    assert page.live.tapped_from < 0.05 * page.live.params.scale
    page.step(3.0)
    (onset,) = page.landed.onsets
    assert onset.zeta[0] == pytest.approx(-0.087, abs=0.001)
    assert points(page.zeta_points) == 1 and points(page.freq_points) == 1
    assert "ζ = -0.087" in page.readout.text() or "ζ = −0.087" in page.readout.text()
    page.step(4.0)
    (swing,) = page.landed.amplitudes
    assert 1000 * swing.amplitude == pytest.approx(7.47, abs=0.01)
    page.tabs.setCurrentIndex(view.TAB_AMPLITUDE)
    assert points(page.amp_points) == 1 and "7.47 mm" in page.amplitude_note.text()


def test_a_trial_runs_its_body_and_the_theory_shows_on_request(page):
    page.load_trial(trial("Galloping's hysteresis"))
    assert page.running and page.live.params.body == GALLOP and page.tabs.currentIndex() == view.TAB_AMPLITUDE
    page.speed.setCurrentIndex(page.speed.count() - 1)
    page.step(160.0)
    assert page.landed.amplitudes[-1].amplitude / 0.1 == pytest.approx(0.50, abs=0.005)
    assert not page.stable_items[0].isVisible()
    page.theory.setChecked(True)
    assert page.stable_items[0].isVisible() and page.unstable_items[0].isVisible() and page.onset_line.isVisible()
    page.speed_box.setValue(7.5)  # the wind raised as it swings: a change, marked
    assert page.live.edits and page.live.params.speed == 7.5
    page.step(120.0)
    assert page.landed.amplitudes[-1].amplitude / 0.1 == pytest.approx(1.64, abs=0.005)
    assert points(page.amp_points) == 2  # the same section: both its swings on this plot


def test_the_grips_change_it_as_it_runs(page, app):
    page.load_trial(trial("Negative damping on a belt"))
    page.step(0.5)
    body, t = page.body, page.live.t
    for name, box, move in (
        ("stiffness", page.stiffness, (0.0, 0.3)),
        ("damping", page.damping, (0.0, 0.3)),
        ("mass", page.mass, (0.2, 0.1)),
        ("speed", page.speed_box, (0.2, 0.0)),
    ):
        before = box.value()
        at = body.press_point(name)
        drag(body, at, at + type(at)(*move), app)
        distance = move[0] + move[1] if name == "mass" else move[0] if name == "speed" else move[1]
        assert box.value() == pytest.approx(view.GRIPS[name].dragged(before, distance), rel=0.05), name
    p = page.live.params
    assert (p.mass, p.stiffness, p.damping, p.speed) == (
        page.mass.value(),
        page.stiffness.value(),
        page.damping.value(),
        page.speed_box.value(),
    )
    assert page.live.t == t and page.running and page.live.edits[-1] == t  # each a change, marked


@pytest.mark.parametrize(
    ("name", "names"),
    [
        ("Negative damping on a belt", ["spring", "damper", "friction"]),
        ("Galloping's onset", ["spring", "damper", "wind"]),
        ("Lock-in", ["spring", "damper", "fluid", "wake"]),
        ("A wing speeding up", ["spring", "damper", "lift"]),
    ],
)
def test_the_forces_beside_it_add_up(page, name, names):
    page.load_trial(trial(name))
    page.step(1.0)
    forces = page.forces_across if page.live.params.body == BELT else page.forces_up
    assert forces.isVisible()
    shown = forces._body
    assert [a.name for a in shown.arrows] == names
    assert shown.net.value == pytest.approx(sum(a.value for a in shown.arrows))


def test_the_phase_plane_shows_the_belts_speed_and_the_cycles_books(page):
    page.load_trial(trial("Stick-slip"))
    assert page.tabs.currentIndex() == view.TAB_PHASE
    page.step(4.0)
    assert points(page.path_item) > 100 and page.belt_item.isVisible()
    assert "the belt fed it" in page.phase_note.text()


def test_the_cylinder_trails_its_wake_and_scrubbing_draws_it_then(page):
    page.load_trial(trial("Lock-in"))
    assert page.running  # no tap: its wake sets it going
    page.step(5.0)
    x, _ = page.body.wake.getData()
    assert x is not None and len(x) > 20
    page.run_button.click()  # paused: the scrub
    assert page.scrub.shown
    page._on_scrubbed(2.0)
    assert "paused at" in page.clock.text()


def test_predictions_come_after_play(page):
    box = page.trials
    asked = trial("Galloping's hysteresis")
    box.combo.pick(TRIALS[asked].name)  # before any play: it runs at once
    assert box.asking is None and page.running
    page.load_trial(trial("Negative damping on a belt"))
    page.damping.setValue(0.6)  # the reader handles it ...
    page.step(page.PLAYED_AFTER + 0.1)  # ... and watches
    assert box.played
    unasked = trial("Mass balance")
    box.combo.pick(TRIALS[unasked].name)
    assert box.asking == unasked and box.ask.isVisible()
    box._on_skip()
    assert box.asking is None
