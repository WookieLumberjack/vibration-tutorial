"""Rigid body on mounts (#478 Phase 4), live: the box opens at rest on its mounts, a row of the table lets it go in
that mode, a pull plucks it, the grips and the boxes change it as it runs (a point landing for each change), a run
up builds the floor force, the disc's spin splits pitch and yaw, and predictions come after play."""

from __future__ import annotations

import os

import numpy as np
import pytest
from test_sdof_page import drag

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore  # noqa: E402

from vib_tutorial.course import mounts_trials  # noqa: E402
from vib_tutorial.gui import rigid_mounts  # noqa: E402
from vib_tutorial.view_models import mounts as view  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("mounts_page")
    p = w.mounts_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    p.view.grab()  # laid out: the box and its grips have their places on screen
    return p


def trial(name: str) -> int:
    return next(i for i, t in enumerate(mounts_trials.TRIALS) if t.name.startswith(name))


def test_it_opens_at_rest_on_its_system_with_things_to_try_after_the_controls(page):
    assert not page.running and page.live.t == 0 and not page.live.q.any() and page.live.rpm == 0
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["Box", "Mounts", "Disc", "Things to try"]
    tabs = [page.tabs.tabText(i) for i in range(page.tabs.count())]
    assert tabs == ["Frequencies", "Elastic center", "Floor force", "Theory"]
    assert page.practice_state() == view.MountsTrial("", "")
    assert 5 <= len(mounts_trials.TRIALS) <= 8
    assert page.torque.isHidden() and not page.unbalance.isHidden()  # the unbalance's box, not the torque's
    assert len(page.points) == 1  # the system as it opens, landed


def test_a_row_lets_the_box_go_in_that_mode_alone(page):
    page._on_row(4)  # the bounce, level mounts: pure z
    assert page.running
    page.step(0.3)
    q = np.abs(page.live.q)
    assert q[2] > 1e-4 and np.delete(q, 2).max() < 1e-6 * q[2]
    assert page.magnification > 1  # drawn larger than it moves


def test_a_pull_plucks_it_and_it_rings(page, app):
    at = page.view.press_point("box")
    drag(page.view, at, at + QtCore.QPointF(0.05, 0.0), app)
    assert page.running and not page.live.held and np.abs(page.live.q[:3]).max() > 0
    page.step(0.5)
    assert np.abs(page.dof_items[1].getData()[1]).max() > 0 or np.abs(page.dof_items[0].getData()[1]).max() > 0


def test_the_grips_change_the_box_and_its_mounts_as_it_runs(page, app):
    page.load_trial(trial("Level with"))
    page.step(0.2)
    for name, box, delta, grows in (
        ("mount", page.drop, QtCore.QPointF(0.0, -0.05), True),  # pulled down: the mounts deeper
        ("com", page.offset, QtCore.QPointF(0.05, 0.0), True),
        ("mass", page.mass, QtCore.QPointF(0.0, 0.05), True),
        ("axis", page.crank, QtCore.QPointF(0.0, 0.05), True),
    ):
        before = box.value()
        at = page.view.press_point(name)
        drag(page.view, at, at + delta, app)
        assert (box.value() > before) is grows, name
    disc = page.disc
    at = page.view.press_point("disc")
    drag(page.view, at, at + QtCore.QPointF(0.0, 0.05), app)
    assert page.disc[1] > disc[1]  # the disc higher
    s = page.practice_state()
    assert page.live.layout == view.layout(s) and page.running and page.live.edits
    assert len(page.points) > 4  # a point for each change of the depth plotted against, at least


def test_a_change_mid_run_lands_a_point_and_carries_on(page):
    page.load_trial(trial("Level with"))
    page.step(0.5)
    landed = len(page.points)
    page.drop.setValue(60.0)
    assert page.running and page.live.edits and len(page.points) == landed + 1
    assert page.points[-1].x == pytest.approx(60.0)
    page.step(0.5)
    assert np.abs(page.live.q).max() > 0


def test_a_run_up_builds_the_floor_force_by_speed(page):
    page.load_trial(trial("Run up"))
    assert page.tabs.currentIndex() == view.TAB_FORCE and page.live.ramping and page.run_up.isChecked()
    page.step(1.0)
    assert page.clock.text().endswith("rpm ▲")
    page.step(7.6)
    rpm, total = page.total_item.getData()
    total = 10**total  # drawn on a log axis: its data are the logs
    assert rpm[-1] == pytest.approx(3000.0, rel=0.01) and not page.live.ramping and not page.run_up.isChecked()
    assert 100 < total.max() < 201  # run through in 8 s: lower than the steady 201 N
    assert total[-1] == pytest.approx(23.3, rel=0.15)  # isolated: as the steady theory says
    page.run_down.click()
    page.step(1.0)
    assert page.live.ramping and page.clock.text().endswith("rpm ▼")
    page.run_down.click()  # pressed again: it holds the speed it's reached
    assert not page.live.ramping and 0 < page.live.rpm < 3000


def test_the_spinning_disc_splits_pitch_and_yaw(page):
    page.load_trial(trial("The disc's spin"))
    assert page.live.rpm == pytest.approx(3000.0) and page.tabs.currentIndex() == view.TAB_FREQUENCIES
    page.step(0.5)
    q = page.live.q
    assert abs(q[4]) > 0 and abs(q[5]) > 1e-3 * abs(q[4])  # let go in pitch, it whirls into yaw
    assert "whirl" in page.modes_note.text()


def test_a_torque_shows_its_box(page):
    page.load_trial(trial("A firing torque"))
    assert not page.torque.isHidden() and page.unbalance.isHidden() and page.running
    page.step(0.5)
    assert np.abs(page.live.q[3]).max() > 0  # it rolls


def test_predictions_come_after_play(page):
    box = page.trials
    page.load_trial(trial("Level with"))
    page.drop.setValue(20.0)  # the reader handles it ...
    page.step(rigid_mounts.PLAYED_AFTER + 0.1)  # ... and watches
    assert box.played
    asked = trial("Mounts below")
    box.combo.pick(mounts_trials.TRIALS[asked].name)
    assert box.asking == asked and box.ask.isVisible()
    box._on_skip()
    assert box.asking is None and page.running


def test_scrubbed_back_the_box_is_drawn_where_it_was(page):
    page.load_trial(trial("Level with"))
    page.step(1.0)
    page._run(False)
    page._on_scrubbed(0.4)
    r = page.live.record
    i = int(np.searchsorted(r.t[: r.size], 0.4))
    assert page.view.q[2] == pytest.approx(r.y[i, 2], rel=0.05, abs=1e-7)
    assert "paused at" in page.clock.text()


def test_reset_and_defaults(page, main_window):
    page.load_trial(trial("A firing torque"))
    page.step(0.5)
    page.reset()
    assert page.live.t == 0 and not page.running and page.live.rpm == 0
    main_window.restore_defaults()
    state = page.practice_state()  # Defaults leave the tab showing
    assert state == view.MountsTrial("", "", tab=state.tab) and page.unbalance.isVisible()
