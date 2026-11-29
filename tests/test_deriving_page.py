"""Deriving the equations (#478 Phase 4), live: the disc rolling on the sliding block and the double pendulum. A
pluck by hand, the grips changing the system as it runs, each free-body diagram adding up to the mass times the
acceleration, the force of constraint taken from the run, the floor sticking, the system switched, predictions
after play, and Defaults putting it back."""

from __future__ import annotations

import dataclasses
import math
import os

import numpy as np
import pytest
from test_sdof_page import drag

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore  # noqa: E402

from vib_tutorial.core.disc_block import DiscBlock, accelerations  # noqa: E402
from vib_tutorial.core.double_pendulum import DoublePendulum  # noqa: E402
from vib_tutorial.core.double_pendulum import accelerations as swing  # noqa: E402
from vib_tutorial.gui import deriving  # noqa: E402
from vib_tutorial.view_models import deriving as view  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("deriving_page")
    p = w.deriving_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    p.disc_view.grab()  # laid out: the bodies and their grips have their places on screen
    return p


def trial(name: str) -> int:
    return next(i for i, t in enumerate(deriving.TRIALS) if t.name.startswith(name))


def test_it_opens_at_rest_on_the_disc_with_things_to_try_after_the_controls(page):
    assert not page.running and page.live.t == 0 and page.is_disc
    left = page.trials.parentWidget()
    boxes = [w.title() for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert boxes == ["System", "The disc and the block", "The double pendulum", "Things to try"]
    assert not page.pendulum_box.isVisibleTo(left) and page.disc_box.isVisibleTo(left)
    assert [page.tabs.tabText(i) for i in range(page.tabs.count())] == ["Equations", "Two ways", "Energy", "Theory"]
    assert page.practice_state() == view.DerivingTrial("", "")
    assert 5 <= len(deriving.TRIALS) <= 8
    assert "1.52 and 2.53 Hz" in page.disc_info.text()


def test_the_block_plucked_by_hand_runs_and_the_floor_holds_it(page, app):
    body = page.disc_view
    at = body.press_point("block-body")
    drag(body, at, at + QtCore.QPointF(0.03, 0.0), app)  # 30 mm along, let go
    assert page.running and page.disc_live.held is None
    y = page.disc_live.record
    page.step(6.0)
    assert page.disc_live.stuck  # the floor's friction has stopped the block
    assert y.size > 0 and "holds the block" in page.readout.text()


@pytest.mark.parametrize("name", ["block", "disc", "radius", "k1", "c1", "k2", "c2"])
def test_each_grip_changes_the_system_as_it_runs(page, app, name):
    page.load_trial(trial("No friction"))
    page.step(0.3)
    box = page.boxes[name]
    before = box.value()
    at = page.disc_view.press_point(name)
    if name == "radius":
        to = at + QtCore.QPointF(0.03, 0.02)
    else:
        to = at + QtCore.QPointF(0.0, 0.03)
    drag(page.disc_view, at, to, app)
    assert box.value() > before, name
    assert page.disc_live.system == view.disc_block(page.practice_state()) and page.disc_live.edits


def _along_x(a) -> float:
    """A force drawn in the plane, + to the right."""
    return a.value * a.direction[0]


def _vector(a) -> np.ndarray:
    return a.value * np.array(a.direction)


def test_the_disc_on_the_blocks_diagrams_add_up(page):
    """Each body drawn as it is, the block a block and the disc a disc, each force from where it acts."""
    page.load_trial(trial("Pull the block"))
    page.step(0.7)
    live = page.disc_live
    p: DiscBlock = live.system
    block, disc = (
        view.block_body(p, live.z, live.floor_force, live.stuck),
        view.disc_body(p, live.z, live.floor_force, live.stuck),
    )
    assert block.outline is not None and block.outline.boxes and disc.outline is not None and disc.outline.circles
    x_ddot, s_ddot = accelerations(p, live.z, live.floor_force, live.stuck)
    x_ddot = 0.0 if live.stuck else x_ddot
    assert math.fsum(_along_x(a) for a in block.arrows) == pytest.approx(_along_x(block.net), abs=1e-9)
    assert _along_x(block.net) == pytest.approx(p.block * x_ddot, abs=1e-9)
    assert math.fsum(_along_x(a) for a in disc.arrows) == pytest.approx(p.disc * (x_ddot + s_ddot), abs=1e-9)
    on_disc = next(a for a in disc.arrows if a.name == "contact")
    on_block = next(a for a in block.arrows if a.name == "contact")
    assert _along_x(on_block) == -_along_x(on_disc)  # equal and opposite
    assert on_disc.at == (0.0, -view.DISC_R), "at the disc's foot"
    assert on_block.at[1] == 0.5 * view.BLOCK_H, "along the block's top"
    spin = disc.aside[0]
    assert spin.unit == "N·m" and spin.value == pytest.approx(-p.inertia * s_ddot / p.radius)  # Jθ̈, + ccw
    page._run(False)
    page.forces[0]._write_sizes()
    assert all(z for _, z in page.forces[0].rows())


def test_a_held_body_shows_its_rounding_as_zero(page):
    """Held, the hand balances the block to within rounding: its m₁ẍ prints 0, not a power of ten over the
    next row (the reader's report)."""
    page.load_trial(trial("Pull the block"))
    page._on_grabbed("block")
    page._on_pulled(0.08, 0.008)
    page.step(0.1)
    page.forces[0]._write_sizes()
    rows = dict(page.forces[0].rows())
    assert rows["hand"] != "0 N" and rows["m₁ẍ"] == "0 N", rows


def test_the_contact_force_is_taken_from_the_run(page):
    page.load_trial(trial("Pull the block"))
    assert page.tabs.currentIndex() == view.TAB_TWO_WAYS
    page.step(1.0)
    x, y = page.constraint_items[0].getData()
    assert x is not None and x.size > 10 and np.max(np.abs(y)) > 0.5
    assert "or the disc slips" in page.constraint_note.text()
    page.shape.setCurrentIndex(view.SHAPES.index(view.Shape.SLIDER))
    page.step(0.5)
    assert page.disc_live.contact() == 0.0  # a block that doesn't turn needs no grip


def test_the_bobs_diagrams_add_up_and_the_rods_pull(page):
    """Each bob cut free at its rods: its weight down, each rod's pull along it, and its mass times its
    acceleration, each in its own direction."""
    page.load_trial(trial("Let go from 120"))
    page.step(0.6)
    pl = page.pendulum_live
    q: DoublePendulum = pl.pendulum
    one, two = view.bob_bodies(q, pl.z)
    th1, th2, w1, w2 = (float(v) for v in pl.z)
    a1, a2 = swing(q, th1, th2, w1, w2)
    acc1 = q.upper_length * (
        a1 * np.array([math.cos(th1), math.sin(th1)]) + w1**2 * np.array([-math.sin(th1), math.cos(th1)])
    )
    acc2 = acc1 + q.lower_length * (
        a2 * np.array([math.cos(th2), math.sin(th2)]) + w2**2 * np.array([-math.sin(th2), math.cos(th2)])
    )
    for body, mass, acc in ((one, q.upper, acc1), (two, q.lower, acc2)):
        assert np.allclose(_vector(body.net), mass * acc, atol=1e-9)
        assert np.allclose(sum(_vector(a) for a in body.arrows), _vector(body.net), atol=1e-9)
        assert body.arrows[0].direction == (0.0, -1.0), "the weight, straight down"
    rod2_on_1 = next(a for a in one.arrows if a.name == "rod 2")
    rod2_on_2 = next(a for a in two.arrows if a.name == "rod 2")
    assert np.allclose(_vector(rod2_on_1), -_vector(rod2_on_2)), "rod 2 pulls both bobs, equal and opposite"
    u1 = np.array([-math.sin(th1), math.cos(th1)])
    assert abs(float(_vector(next(a for a in one.arrows if a.name == "rod 1")) @ np.array([u1[1], -u1[0]]))) < 1e-9, (
        "along rod 1"
    )
    hanging = view.bob_forces(q, np.zeros(4))
    assert (hanging.pull1, hanging.pull2) == pytest.approx(((q.upper + q.lower) * q.gravity, q.lower * q.gravity))
    page.tabs.setCurrentIndex(view.TAB_TWO_WAYS)
    x, _ = page.constraint_items[1].getData()
    assert x is not None and x.size > 10


def test_the_pendulum_plucked_by_hand_and_its_grips(page, app):
    page.system.setCurrentIndex(deriving.PENDULUM)
    assert not page.is_disc and page.pendulum_live.t == 0
    body = page.pendulum_view
    at = body.press_point("lower-bob")
    drag(body, at, at + QtCore.QPointF(0.3, 0.2), app)
    assert page.running and page.pendulum_live.z[1] > 0.3
    page.step(0.5)
    for name in ("upper", "lower_length"):
        box = page.boxes[name]
        before = box.value()
        at = body.press_point(name)
        to = at + (QtCore.QPointF(0.0, 0.2) if name == "upper" else QtCore.QPointF(0.0, -0.15))
        drag(body, at, to, app)
        assert box.value() != before, name
    assert page.pendulum_live.pendulum == view.double_pendulum(page.practice_state())


def test_a_small_release_keeps_with_its_ghost_and_chaos_parts_from_its_twin(page):
    page.load_trial(trial("A double pendulum in its slower mode"))
    page.step(3.0)
    assert page.pendulum_live.apart() < 1e-5
    page.load_trial(trial("Let go from 120"))
    page.step(10.0)
    assert page.pendulum_live.apart() > 0.1 and "The twin" in page.readout.text()


def test_the_equations_follow_the_controls_and_the_coordinates(page):
    assert "3.5 ω⁴ − 1200 ω² + 80,000 = 0" in page.equations.toPlainText()
    page.coordinates.setCurrentIndex(1)
    text = page.equations.toPlainText()
    assert "K couple" in text or "Both M and K couple" in text
    page.system.setCurrentIndex(deriving.PENDULUM)
    assert "11.49 and 66.99" in page.equations.toPlainText()


def test_predictions_come_after_play(page):
    box = page.trials
    page.load_trial(trial("Pull the block"))
    page.friction.setValue(0.05)  # the reader handles it ...
    page.step(deriving.PLAYED_AFTER + 0.1)  # ... and watches
    assert box.played
    asked = trial("A ring")
    box.combo.pick(deriving.TRIALS[asked].name)
    assert box.asking == asked and box.ask.isVisible()
    box._on_skip()
    assert box.asking is None and page.running


def test_a_problems_setup_and_defaults(page, main_window):
    page.load_setup(dict(system=deriving.PENDULUM, pull1=10.0, pull2=14.1))
    assert page.running and not page.is_disc
    main_window.restore_defaults()
    state = page.practice_state()
    assert dataclasses.replace(state, tab=0) == view.DerivingTrial("", "")
    assert page.is_disc and page.live.t == 0
