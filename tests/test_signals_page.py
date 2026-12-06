"""Signals & spectra (#478 Phase 4), live: a body shaken or struck, an accelerometer on it, sampled and analyzed as
it runs. It opens at rest; a trial starts it; each block joins the average as it fills; a click on the mass strikes
it; the grips and the boxes change it as it runs; the filter keeps an alias out; predictions come after play; and
Defaults puts it back."""

from __future__ import annotations

import dataclasses
import os

import numpy as np
import pytest
from test_sdof_page import drag

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore, QtGui  # noqa: E402

from vib_tutorial.core.signals import nearest_line_reading  # noqa: E402
from vib_tutorial.gui import signals  # noqa: E402
from vib_tutorial.view_models import signals as view  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("signals_page")
    p = w.signals_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    p.body.grab()  # laid out: the mass and its grips have their places on screen
    return p


def trial(name: str) -> int:
    return next(i for i, t in enumerate(signals.TRIALS) if t.name.startswith(name))


def points(item) -> int:
    x = item.getData()[0]
    return 0 if x is None else len(x)


def test_it_opens_at_rest_on_its_system_with_things_to_try_after_the_controls(page):
    assert not page.running and page.live.t == 0 and not page.live.x[:4].any()  # (the tones' phases aside)
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["The body", "The force", "The analyzer", "Things to try"]
    tabs = [page.tabs.tabText(i) for i in range(page.tabs.count())]
    assert tabs == ["Windows", "Spectrogram", "Transducers", "Theory"]
    assert page.practice_state() == view.SignalsState("", "")
    assert points(page.spec_item) == 0  # no block yet


def test_blocks_join_the_average_as_they_fill(page):
    page.load_trial(trial("Noise, averaged"))
    assert page.running
    page.step(0.2)
    assert page.live.blocks == 0 and points(page.spec_item) == 0
    assert 0 < points(page.samples_item) < 256  # the block filling, its samples so far
    page.step(0.1)
    assert page.live.averaged == 1 and points(page.spec_item) == 129
    page.step(5.0)
    assert page.live.averaged == 41 and "41 blocks averaged of 64" in page.readout.text()  # 5.3 s, 128 apart


def test_a_tone_between_lines_reads_its_scalloping(page):
    page.load_trial(trial("A tone between lines"))
    page.step(1.01)
    spec = page.live.spectrum()
    assert spec is not None
    truth = page.live.tone_truth()[0].acceleration
    assert nearest_line_reading(spec, 50.5)[1] / truth == pytest.approx(0.64, abs=0.005)
    assert "−3.9" in page.spec_note.text()


def test_the_filter_keeps_the_alias_out(page):
    page.load_trial(trial("Aliasing"))
    page.step(1.01)
    spec = page.live.spectrum()
    assert spec is not None and nearest_line_reading(spec, 124.0)[1] == pytest.approx(0.99, abs=0.005)
    assert page.tone_items.getData()[0][0] == 124.0  # the true tone drawn where it shows
    page.filtered.setChecked(True)  # as it runs: the analyzer starts again
    assert page.live.blocks == 0
    page.step(1.01)
    spec = page.live.spectrum()
    assert spec is not None and nearest_line_reading(spec, 124.0)[1] == pytest.approx(0.0015, abs=5e-5)


def test_a_click_on_the_mass_strikes_it(page, app):
    page.load_trial(trial("A struck mode"))
    page.auto_hit.setChecked(False)
    page.reset()
    assert not page.running and not page.live.blows
    at = page.body.body_point()
    drag(page.body, at, at, app, steps=1)
    assert page.running and len(page.live.blows) == 1
    page.step(0.05)
    assert abs(page.live.x[0]) > 0


def test_the_grips_change_m_k_and_c_as_it_runs(page, app):
    page.load_trial(trial("A struck mode"))
    page.step(0.2)
    body = page.body
    for name, box in (("mass", page.mass), ("stiffness", page.stiffness), ("damping", page.damping)):
        before = box.value()
        at = body.press_point(name)
        drag(body, at, at + QtCore.QPointF(0.0, 0.2), app)
        assert box.value() != before, name
    s = page.practice_state()
    assert page.live.body == view.body(s) and page.running and page.live.jumps


def test_a_heavier_accelerometer_moves_the_peak(page):
    page.load_trial(trial("A heavy accelerometer"))
    page.step(4.1)
    spec = page.live.spectrum()
    assert spec is not None
    assert spec.freqs[np.argmax(spec.amplitude)] == pytest.approx(44.72, abs=0.13)
    page.sensor_mass.setValue(0.01)  # dragged back as it runs
    assert page.live.sensor.mass == 0.01 and "49.75 Hz" in page.info.text()


def test_the_spectrogram_fills_as_blocks_land(page):
    page.load_trial(trial("A chirp's spectrogram"))
    page.step(2.0)
    assert page.sgram_image.image is not None and page.sgram_image.image.shape[1] == page.live.blocks


def test_predictions_come_after_play(page):
    box = page.trials
    page.load_trial(trial("Windows"))
    page.averages.setValue(4)  # the reader handles it ...
    page.step(signals.PLAYED_AFTER + 0.1)  # ... and watches
    assert box.played
    asked = trial("Aliasing")
    box.combo.pick(signals.TRIALS[asked].name)
    assert box.asking == asked and box.ask.isVisible()
    box._on_skip()
    assert box.asking is None and page.running


def test_reset_and_defaults(page, main_window):
    page.load_trial(trial("Noise, averaged"))
    page.step(1.0)
    page.reset()
    assert page.live.t == 0 and not page.running and page.live.blocks == 0
    main_window.restore_defaults()
    assert dataclasses.replace(page.practice_state(), tab=0) == view.SignalsState("", "")


def test_keys_dont_reach_a_hidden_page(page):
    """The Hit button has no shortcut of its own: Space is the run's (`panels.space_bar`)."""
    assert page.hit_button.shortcut() == QtGui.QKeySequence()
