"""Model updating (#478 Phase 5), live: the tested chain and its model driven at a measured mode's frequency, side by
side. It opens at rest on the Simulation page's chain, the model's k3 30 % too stiff; a trial sets it going; the
model's handles and boxes change it as it runs (this page's model only), the structure never; Update takes one
Gauss–Newton step a press, live; the sensors re-read the test, the source and Measure again measure it on the
worker; predictions come after play; and Defaults puts it back."""

from __future__ import annotations

import os

import numpy as np
import pytest
from test_sdof_page import drag

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore  # noqa: E402

from vib_tutorial.core.model_updating import Kind, Source  # noqa: E402
from vib_tutorial.course.maths import markup  # noqa: E402
from vib_tutorial.gui import model_updating as page_module  # noqa: E402
from vib_tutorial.view_models import updating as view  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("updating_page")
    p = w.updating_page
    p.loop.enabled = False
    for _ in range(3):
        app.processEvents()
    p.model_view.grab()  # laid out: the chain and its handles have their places on screen
    return p


def trial(name: str) -> int:
    return next(i for i, t in enumerate(page_module.TRIALS) if t.name.startswith(name))


def test_it_opens_at_rest_with_the_model_stiff_and_things_to_try_after_the_controls(page, main_window):
    assert not page.running and page.live.t == 0 and not page.live.z.any()
    assert page.live.structure.same_as(main_window.sim_page.sim.system)
    assert page.live.errors.stiffness.tolist() == [1.0, 1.0, 1.3, 1.0] and "k3 × 1.3" in page.factors.text()
    left = page.trials.parentWidget()
    boxes = [w for w in left.findChildren(QtWidgets.QGroupBox) if w.parentWidget() is left]
    assert [b.title() for b in boxes] == ["The test", "The model", "The updating", "Things to try"]
    tabs = [page.tabs.tabText(i) for i in range(page.tabs.count())]
    assert tabs == ["Correlation", "Sensors", "Updating", "Theory"]
    s = page.practice_state()
    assert (s.source, s.sensors, s.kinds, s.mode, s.spring_factors) == (
        Source.EXACT,
        (),
        (Kind.SPRING,),
        1,
        (1.0, 1.0, 1.3, 1.0),
    )
    assert page.table.rowCount() == 4 and "+6.54 %" in page.corr_note.text()
    assert "F" in [symbol for symbol, _ in page.free_body.rows()]  # the drive, on m1


def test_the_model_settles_ahead_of_the_structure_and_update_brings_it_into_step(page):
    page._run(True)
    page.step(100.0)
    assert "less behind than the structure" in page.readout.text()
    page.tabs.setCurrentIndex(view.TAB_UPDATING)
    for _ in range(3):
        page.update_step()
        page.step(1.0)
    assert len(page.live.history) == 4 and len(page.factor_items) == 4 and "3 steps" in page.update_note.text()
    assert page.live.errors.stiffness[2] == pytest.approx(1.0, abs=0.03)
    page.element.setCurrentIndex(2)
    assert page.element_k.value() == pytest.approx(page.live.model.stiffness[2], abs=0.05)  # to the box's decimal
    page.step(150.0)
    assert "in step with the structure" in page.readout.text()


def test_the_handles_change_the_model_as_it_runs_and_never_the_structure(page, app):
    page._run(True)
    page.step(20.0)
    view_ = page.model_view
    structure = page.live.structure
    for name, box in (("mass", page.element_m), ("stiffness", page.element_k), ("damping", page.element_c)):
        page.step(1.0)
        before = box.value()
        edits = len(page.live.edits)
        at = view_.spot(name, 1)
        drag(view_, at, at + QtCore.QPointF(0.0, 0.15), app)
        assert page.element.currentIndex() == 1 and box.value() > before, name
        assert len(page.live.edits) > edits and page.live.t > 0
    m = page.live.model
    assert m.masses[1] == page.element_m.value() and m.stiffness[1] == page.element_k.value()
    assert page.live.structure is structure and page.live.errors.mass[1] > 1.0
    sim = page.window().sim_page.sim.system  # the structure is the Simulation page's, untouched
    assert sim.masses[1] == 1.0 and sim.stiffness[1] == 400.0


def test_sensors_reread_and_a_hammer_test_is_measured_on_the_worker(page):
    test = page.live.test
    page.sensor_boxes[1].setChecked(False)
    assert page.live.test is not test and page.live.test.modes is test.modes and page.live.test.sensors.sum() == 3
    page.tabs.setCurrentIndex(view.TAB_SENSORS)
    assert page.comac_bars is not None and "3 sensors" in page.info.text()
    page.source.setCurrentIndex(view.SOURCES.index(Source.HAMMER))
    assert page.live.test.source is Source.EXACT  # measuring meanwhile
    page.worker.wait()
    assert page.live.test.source is Source.HAMMER and len(page.live.test.modes) == 3
    measured = page.live.test
    page.measure_again()
    page.worker.wait()
    assert page.seed == 2 and page.live.test is not measured


def test_update_settings_and_the_mode_driven(page):
    page.kind_boxes[Kind.MASS].setChecked(True)
    assert page.live.updating.kinds == (Kind.SPRING, Kind.MASS)
    page.regularization.setValue(1.0)
    page.fit_damping.setChecked(True)
    assert page.live.updating.regularization == 1.0 and page.live.updating.residuals.damping
    for box in page.kind_boxes.values():
        box.setChecked(False)
    assert not page.update_button.isEnabled()
    f = page.live.freq
    page.mode.setValue(3)
    assert page.live.drive.mode == 2 and page.live.freq > f and "test mode 3" in page.info.text()


def test_every_trial_sets_it_going_and_predictions_come_after_play(page):
    box = page.trials
    for i, t in enumerate(page_module.TRIALS):
        if t.predict is None:
            page.load_trial(i)
            assert page.running and page.tabs.currentIndex() == t.tab and page.trials.note.text() == markup(t.note), (
                t.name
            )
    page.load_trial(trial("No error"))
    page.element_m.setValue(1.5)  # the reader handles it ...
    page.step(page.PLAYED_AFTER + 1.0)  # ... and watches
    assert box.played
    asked = trial("Two sensors")
    box.combo.pick(page_module.TRIALS[asked].name)
    assert box.asking == asked and box.ask.isVisible()
    box._on_skip()
    assert box.asking is None and page.running and page.live.test.sensors.tolist() == [True, False, False, True]


def test_reset_and_defaults(page, main_window):
    page.load_trial(trial("Update: masses"))
    page.step(5.0)
    page.update_step()
    page.reset()
    assert page.live.t == 0 and not page.running and not page.live.z.any()
    main_window.restore_defaults()
    s = page.practice_state()
    assert s.kinds == (Kind.SPRING,) and s.spring_factors == (1.0, 1.0, 1.3, 1.0) and s.mass_factors == ()
    assert page.trials.combo.chosen() is None and page.live.history == []


def test_a_new_chain_from_the_simulation_page_sets_it_up_again(page, main_window):
    main_window.sim_page.params.dof.setValue(3)
    assert page.live.n == 3 and len(page.sensor_boxes) == 3 and page.element.count() == 3 and not page.running
    assert page.live.errors.stiffness.tolist() == [1.0, 1.0, 1.3]
    main_window.sim_page.params.dof.setValue(4)
    assert page.live.n == 4 and np.all(page.live.test.sensors)
