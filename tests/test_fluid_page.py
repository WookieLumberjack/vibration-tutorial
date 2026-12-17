"""Fluid–structure, rebuilt live (#478): the cylinder rings in water as it's plucked and lands its added mass, the
tank's water sloshes when tapped and lands its frequency, the structure under its tank lands its swing by dwelling;
the grips and the boxes change each as it runs (the momentum kept), the forces are drawn beside it, and predictions
come after play."""

from __future__ import annotations

import os

import pytest
from test_sdof_page import drag

from vib_tutorial.course.fluid_trials import TRIALS
from vib_tutorial.view_models import fluid as view
from vib_tutorial.view_models.live_fluid import CYLINDER, DRIVE, TANK_HELD, TANK_ON

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("fluid_page")
    p = w.fluid_page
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
    assert not page.running and page.live.t == 0 and page.live.x == 0
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["What runs", "The cylinder", "The tank", "The structure", "Things to try"]
    assert [page.tabs.tabText(i) for i in range(page.tabs.count())] == ["Added mass", "Sloshing", "Damper", "Theory"]
    assert page.cylinder_box.isVisible() and not page.tank_box.isVisible() and not page.ratio.isEnabled()
    page.body_box.setCurrentIndex(view.BODIES.index(TANK_ON))  # the switch: the tank on its structure
    assert page.live.params.body == TANK_ON and page.tabs.currentIndex() == view.TAB_DAMPER
    assert page.tank_box.isVisible() and page.structure_box.isVisible() and not page.cylinder_box.isVisible()
    assert not page.freq.isEnabled()  # free: no drive frequency
    page.mode.setCurrentIndex(view.MODES.index(DRIVE))
    assert page.freq.isEnabled() and page.live.excitation.mode == DRIVE


def test_a_pluck_lands_its_added_mass(page, app):
    body = page.body
    at = body.press_point("body")
    drag(body, at, at + type(at)(0.2, 0.0), app)  # the cylinder pulled out and let go
    assert page.running and page.live.held is None and page.live.x > 0.001
    assert page.live.books["released"] > 0  # the hand's work, booked
    page.step(4.0)
    (point,) = page.landed.added
    assert point.coefficient == pytest.approx(1.0, abs=1e-4)
    assert points(page.ca_points) == 1 and points(page.ratio_points) == 1
    assert "C<sub>a</sub> = 1" in page.readout.text()
    page.walled.setChecked(True)  # into a pipe as it rings: a fresh ring lands the pipe's
    page.step(5.0)
    assert len(page.landed.added) == 2 and page.landed.added[1].coefficient == pytest.approx(
        (1.2**2 + 1) / (1.2**2 - 1), rel=1e-4
    )
    assert points(page.ratio_other) == 1  # the open water's point: another gap's now


def test_closing_the_gap_keeps_the_momentum(page):
    page.load_trial(trial("A cylinder in water"))
    page.step(0.3)
    m_before = page.live.system.M[0, 0]
    v = page.live.v
    page.walled.setChecked(True)
    page.ratio.setValue(1.05)  # the water it carries grows 20-fold
    m_after = page.live.system.M[0, 0]
    assert m_after > m_before
    assert page.live.v == pytest.approx(v * m_before / m_after)  # two captures: (m + m_a)v kept through both
    assert page.live.books["capture_loss"] > 0


def test_a_tap_lands_its_slosh(page):
    page.load_trial(trial("Sloshing"))
    assert page.running and page.tabs.currentIndex() == view.TAB_SLOSH and page.live.params.body == TANK_HELD
    page.step(12.0)
    (point,) = page.landed.slosh
    assert point.natural_hz == pytest.approx(0.466, abs=0.0005)
    assert points(page.slosh_points) == 1
    page.water_depth.setValue(2.0)  # filled as it sloshes: the surface's shape kept
    assert page.live.wall != 0 and page.live.books["refill"] != 0
    page.step(10.0)
    assert len(page.landed.slosh) == 2 and page.landed.slosh[1].natural_hz == pytest.approx(0.624, abs=0.0005)


def test_the_surface_and_the_structure_take_a_hand(page, app):
    page.body_box.setCurrentIndex(view.BODIES.index(TANK_HELD))
    body = page.body
    at = body.press_point("surface")
    drag(body, at, at + type(at)(0.0, 0.1), app)
    assert page.running and page.live.wall > 0
    page.body_box.setCurrentIndex(view.BODIES.index(TANK_ON))
    at = body.press_point("body")
    drag(body, at, at + type(at)(0.2, 0.0), app)
    assert page.running and page.live.x > 0


def test_a_held_frequency_lands_the_structures_swing(page):
    page.load_trial(trial("A tuned liquid damper"))
    assert page.running and page.tabs.currentIndex() == view.TAB_DAMPER
    page.speed.setCurrentIndex(page.speed.count() - 1)
    page.step(60.0)
    (point,) = page.landed.dwell
    assert point.ratio == pytest.approx(4.88, abs=0.01) and points(page.dwell_points) == 1
    assert "Steady at 0.5 Hz" in page.readout.text()
    page.theory.setChecked(True)
    assert page.with_item.isVisible() and page.hartog_item.isVisible()
    page.water_depth.setValue(0.25)  # mistuned mid-run: the point lands as before a change
    assert points(page.dwell_earlier) == 1


def test_the_grips_change_it_as_it_runs(page, app):
    page.load_trial(trial("A cylinder in water"))
    page.step(0.5)
    body, t = page.body, page.live.t
    for name, box in (("density", page.density), ("stiffness", page.stiffness)):
        before = box.value()
        at = body.press_point(name)
        drag(body, at, at + type(at)(0.0, 0.3), app)
        assert box.value() == pytest.approx(view.GRIPS[name].dragged(before, 0.3), rel=0.05), name
    assert page.live.params.density == page.density.value() and page.live.t == t and page.running
    page.body_box.setCurrentIndex(view.BODIES.index(TANK_ON))
    before = page.structure_mass.value()
    at = body.press_point("structure_mass")
    drag(body, at, at + type(at)(0.3, 0.0), app)
    assert page.structure_mass.value() == pytest.approx(
        view.GRIPS["structure_mass"].dragged(1000 * before, 0.3) / 1000, rel=0.05
    )


@pytest.mark.parametrize("name", ["A cylinder in water", "Sloshing", "A tuned liquid damper"])
def test_the_forces_beside_it_add_up(page, name):
    page.load_trial(trial(name))
    page.step(3.0)
    body = page.forces._body
    expected = {
        CYLINDER: ["spring", "damper", "fluid", "drive"],
        TANK_HELD: ["water", "hold"],
        TANK_ON: ["spring", "damper", "water", "drive"],
    }[page.live.params.body]
    assert [a.name for a in body.arrows] == expected
    assert body.net.value == pytest.approx(sum(a.value for a in body.arrows))


def test_scrubbing_draws_it_then(page):
    page.load_trial(trial("Sloshing"))
    page.step(3.0)
    page.run_button.click()  # paused: the scrub
    assert page.scrub.shown
    page._on_scrubbed(1.0)
    assert "paused at" in page.clock.text()


def test_predictions_come_after_play(page):
    box = page.trials
    asked = trial("Close the gap")
    box.combo.pick(TRIALS[asked].name)  # before any play: it runs at once
    assert box.asking is None and page.running
    page.load_trial(trial("A cylinder in water"))
    page.damping.setValue(6.0)  # the reader handles it ...
    page.step(page.PLAYED_AFTER + 0.1)  # ... and watches
    assert box.played
    unasked = trial("Mistuned")
    box.combo.pick(TRIALS[unasked].name)
    assert box.asking == unasked and box.ask.isVisible()
    box._on_skip()
    assert box.asking is None
