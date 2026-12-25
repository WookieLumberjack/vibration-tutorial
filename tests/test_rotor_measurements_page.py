"""Rotor measurements (#478 Phase 6): the Rotor builder's rotor run up and coasted down live, measured by probes and
pedestal transducers, its criticals fitted; the rotor handed over by the main window, a trial's sent back, and an
incompatible rotor refused with a way out."""

from __future__ import annotations

import dataclasses
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from vib_tutorial.core import rotor_fits as rf  # noqa: E402
from vib_tutorial.core import rotor_swept_fit as sf  # noqa: E402
from vib_tutorial.course import rotor_measurements_trials as course  # noqa: E402
from vib_tutorial.course.rotor_builder_trials import OPENING, OPENING_ROTOR  # noqa: E402
from vib_tutorial.gui.rotor_measurements import POLE_FIXED  # noqa: E402
from vib_tutorial.view_models import rotor_measurements as view  # noqa: E402
from vib_tutorial.view_models.live_measurement import Stage  # noqa: E402
from vib_tutorial.view_models.rotor_measurements import TAB_BODE, TAB_FIT, TAB_MAC, Layout, System  # noqa: E402


@pytest.fixture
def page(main_window, app):
    w = main_window
    w.resize(1280, 800)
    w.show_page("rotor_measurements_page")
    p = w.rotor_measurements_page
    for _ in range(3):
        app.processEvents()
    return p


def trial(name: str) -> int:
    return [t.name for t in course.TRIALS].index(name)


def on_rotor(page):
    """The page on the Rotor builder's rotor (it opens on a single mode)."""
    page.system.setCurrentIndex(list(System).index(System.ROTOR))
    return page


def shown_boxes(page) -> list[str]:
    left = page.trials.parentWidget()
    return [b.title() for b in left.findChildren(QtWidgets.QGroupBox) if b.parentWidget() is left and not b.isHidden()]


def shown_tabs(page) -> list[str]:
    return [page.tabs.tabText(i) for i in range(page.tabs.count()) if page.tabs.isTabVisible(i)]


def run_through(page) -> None:
    for _ in range(200):
        if page.live.finished:
            break
        page.step(2.0)


def test_it_opens_at_slow_roll_on_a_single_mode_with_things_to_try_last(page):
    assert not page.running and page.live.t == 0 and page.run_button.text() == "Start"
    assert page.live.stage is Stage.SLOW_ROLL
    assert page.system.currentText() == "Single mode" and page.live.top == pytest.approx(2 * page.fn.value())
    assert len(page.live.rotor.discs) == 1 and [s.angle for s in page.live.sensors[:2]] == [0.0, 90.0]
    assert shown_boxes(page) == ["System", "Measurement", "Things to try"]  # no bow or runout on a single mode
    assert shown_tabs(page) == ["Bode && polar", "Fit", "Theory"]  # and one mode: no MAC
    assert page.layout_box.isHidden() and page.distance.isHidden() and page.integrate.isHidden()
    assert not page.fn.isHidden()
    assert page.trials.after_play
    assert page.load_button.isHidden() and "critical speed at" in page.rotor_note.text()
    rows = [label.text for _, label in page.end.legend.items]
    assert rows == ["Keyphasor notch", "Heavy spot", "High spot (1X)"]  # no bow to key


def test_the_rotor_is_the_builders_with_its_probes_shaft_and_mac(page):
    on_rotor(page)
    assert (page.rotor, page.top) == (OPENING.rotor, OPENING.top_rpm) and page.live.rotor == OPENING.rotor
    assert shown_boxes(page) == ["System", "Measurement", "The shaft", "Things to try"]
    assert shown_tabs(page) == ["Bode && polar", "Fit", "MAC", "Theory"]
    assert page.fn.isHidden() and not page.layout_box.isHidden() and not page.integrate.isHidden()
    assert "critical speeds" in page.rotor_note.text()


def test_a_single_modes_settings_start_its_run_again(page):
    page.zeta.setValue(5.0)
    page.drive.setCurrentIndex(1)  # a constant force
    assert page.live.t == 0 and page.live.setup.push > 0 and not page.live.rotor.discs[0].unbalance
    page.fn.setValue(2000.0)
    assert page.live.top == pytest.approx(4000.0) and "Up to 4000 rpm" in page.rotor_note.text()


def test_a_trial_runs_its_rotor_and_sends_it_to_the_builder(page, main_window):
    page.load_trial(trial("A fast run-up"))
    assert page.running and page.top == course.SPLIT_TOP
    assert "rotor_builder_page" not in main_window._built  # kept for it, not built for it
    assert main_window._builder_rotor() == (OPENING_ROTOR, course.SPLIT_TOP)
    builder = main_window.rotor_builder_page  # built now: it takes the trial's rotor
    assert builder.practice_state().rotor == OPENING_ROTOR
    assert builder.practice_state().top_rpm == course.SPLIT_TOP
    run_through(page)
    assert page.live.finished and not page.running and page.run_button.text() == "Start"
    for tab in (TAB_BODE, TAB_FIT, TAB_MAC):
        page.tabs.setCurrentIndex(tab)
    assert page.table.rowCount() >= 3
    assert page.table.item(page.table.rowCount() - 1, 1).text() == "Exact"
    assert page.mac_table.rowCount() >= 1


def test_the_builders_rotor_follows_and_an_incompatible_one_is_refused(page, main_window, app):
    builder = main_window._page("rotor_builder_page")
    bare = dataclasses.replace(OPENING_ROTOR, bearings=())
    builder.apply_trial(builder.practice_state().with_(rotor=bare))
    main_window.show_page("rotor_builder_page")
    main_window.show_page("rotor_measurements_page")
    app.processEvents()
    assert page.rotor == bare and page.live is not None  # a single mode doesn't measure the builder's rotor
    on_rotor(page)
    assert page.live is None
    assert not page.run_button.isEnabled() and not page.load_button.isHidden()
    assert "can't be measured here" in page.rotor_note.text()
    page.step(1.0)  # nothing runs, nothing raises
    page.load_button.click()
    assert page.live is not None and page.run_button.isEnabled() and page.load_button.isHidden()
    assert builder.practice_state().rotor == OPENING_ROTOR


def test_a_measuring_setting_starts_the_run_again_held_and_a_view_setting_doesnt(page):
    page.load_trial(trial("A narrow tracking filter"))
    page.step(3.0)
    assert page.live.t > 2.9
    before = page.live
    page.tracking.setCurrentIndex(0)  # how it's looked at: the run carries on
    assert page.live is before and page.live.t > 2.9
    page.noise.setValue(1.0)  # how it's measured: the run starts again, held
    assert page.live is not before and page.live.t == 0 and not page.running
    assert page.live.setup.probe_noise == pytest.approx(1e-6)


def test_custom_probe_angles_for_the_shown_bearing(page):
    on_rotor(page)
    page.layout_box.setCurrentIndex(2)
    assert not page.angle_boxes[0].isHidden()
    page.angle_boxes[0].setValue(10.0)
    assert page.live.setup.angles[0] == (10.0, 45.0)
    assert page.practice_state().angles[0] == (10.0, 45.0)
    page.sensor_boxes[2].setChecked(True)  # a probe at bearing 2: the bearing drawn, its angles shown
    assert page.live.sensors[2].bearing == 1
    assert page.angle_boxes[0].value() == -45.0


def test_the_sensor_boxes_name_the_probes_as_they_are_laid_out(page):
    def names():
        return [box.accessibleName() for box in page.sensor_boxes]

    assert names() == ["Bearing 1 0°", "Bearing 1 90°R", "Bearing 2 0°", "Bearing 2 90°R"]  # a single mode's
    on_rotor(page)
    assert names()[:2] == ["Bearing 1 45°L", "Bearing 1 45°R"]
    page.layout_box.setCurrentIndex(1)  # vertical and horizontal
    assert names()[:2] == ["Bearing 1 0°", "Bearing 1 90°R"]
    assert names() == [s.label for s in page.live.sensors]
    page.layout_box.setCurrentIndex(2)  # custom
    page.angle_boxes[0].setValue(10.0)
    assert names()[0] == "Bearing 1 10°R"


def test_the_bands_top_at_0_reads_auto(page):
    page.band_hi.setValue(0.0)
    assert page.band_hi.text() == "Auto"


def test_a_pole_picked_on_the_stabilization_diagram_is_used(page, app):
    page.load_trial(trial("A fast run-up"))  # a twentieth of the slow run's steps (#689 item 20)
    page.speed.setCurrentIndex(page.speed.count() - 1)
    run_through(page)
    page.method.setCurrentIndex([m.value for m in rf.Method].index(rf.Method.LSCF.value))
    page.tabs.setCurrentIndex(TAB_FIT)
    app.processEvents()
    points = page.stab_points.points()
    assert len(points) > 0
    page._on_pole(page.stab_points, [points[0]])
    picked = tuple(points[0].data()[:3])  # (leg, order, index)
    assert page._picks == [picked] and picked[0] == "Run-up"
    page._on_pole(page.stab_points, [page.stab_points.points()[0]])
    assert page._picks == []


def test_defaults_round_trip(page):
    state = page.practice_state()
    page.load_setup(
        {f.name: getattr(state, f.name) for f in dataclasses.fields(state) if f.name not in ("name", "note")}
    )
    assert page.practice_state() == state


def test_the_swept_fit_runs_off_the_gui_thread_with_its_forcing(page, app):
    """The swept fit (a second or so) is the worker's: the table fills when it's done; the forcing shows only for it."""
    page.load_trial(trial("A fast run-up"))
    page.speed.setCurrentIndex(page.speed.count() - 1)
    run_through(page)
    page.tabs.setCurrentIndex(TAB_FIT)
    assert not page.forcing_group.isVisible()
    page.method.setCurrentIndex([m.value for m in rf.Method].index(rf.Method.SWEPT.value))
    assert page.forcing_group.isVisible()
    page.fitter.wait()
    app.processEvents()
    legs = [page.table.item(r, 1).text() for r in range(page.table.rowCount())]
    assert legs == sorted(legs, key=["Run-up", "Coast-down", "Both legs", "Exact"].index)  # each mode found, a row
    assert {"Run-up", "Coast-down", "Both legs", "Exact"} == set(legs)
    assert "misses the vectors" in page.fit_note.text()
    page.forcing.setCurrentIndex(1)  # a bow: fitted again
    page.fitter.wait()
    app.processEvents()
    assert page.practice_state().forcing is sf.Forcing.BOW and page.table.rowCount() >= 4


def test_the_top_speed_starts_at_the_builders_and_is_the_readers(page, main_window, app):
    on_rotor(page)
    assert page.top_box.value() == OPENING.top_rpm and "12,000 rpm" in page.top_box.toolTip()
    page.top_box.setValue(4000.0)
    assert page.live.top == 4000.0 and page.live.t == 0 and not page.running
    assert page.practice_state().top_rpm == 4000.0
    assert main_window._page("rotor_builder_page").practice_state().top_rpm == OPENING.top_rpm  # left as it was
    page.system.setCurrentIndex(list(System).index(System.SINGLE))
    assert page.top_box.isHidden()  # a single mode runs to twice its critical
    page.load_trial(trial("A slow run"))
    assert page.top_box.value() == course.SPLIT_TOP


def test_defaults_puts_the_top_speed_back(page, main_window):
    on_rotor(page)
    page.top_box.setValue(5000.0)
    main_window.restore_defaults()
    assert page.top_box.value() == OPENING.top_rpm and page.system.currentText() == "Single mode"


def test_the_band_is_dragged_on_the_fit_plot_and_the_boxes_follow(page, app):
    page.load_trial(trial("A fast run-up"))  # a twentieth of the slow run's steps (#689 item 20)
    page.speed.setCurrentIndex(page.speed.count() - 1)
    run_through(page)
    page.tabs.setCurrentIndex(TAB_FIT)
    app.processEvents()
    assert page.band_region.getRegion() == pytest.approx(course.SWEPT)  # the boxes' band, shaded
    x0, x1 = page.fit_plot.getViewBox().viewRange()[0]
    assert x0 < 100 and x1 > 0.95 * page.live.top  # the whole run, to drag the band over
    page.band_region.setRegion((2602.0, 3247.0))  # as a drag ends
    page.band_region.sigRegionChangeFinished.emit(page.band_region)
    app.processEvents()
    assert (page.band_lo.value(), page.band_hi.value()) == (2600.0, 3250.0)  # rounded to 10 rpm
    assert page.practice_state().band_lo == 2600.0
    page.band_hi.setValue(3100.0)  # and a box moves the band
    app.processEvents()
    assert page.band_region.getRegion()[1] == pytest.approx(3100.0)


def test_the_sensor_pane_above_the_tabs_drives_every_tab(page, app):
    on_rotor(page)
    assert not page.sensor_pane.isHidden() and page.sensor_pane.parentWidget() is page.tabs.parentWidget()
    labels = [box.text() for box in page.sensor_boxes]
    assert labels == ["45°L", "45°R", "45°L", "45°R", "H", "V", "H", "V"]  # under each bearing's or pedestal's name
    assert [box.isChecked() for box in page.sensor_boxes[:2]] == [True, True]
    page.sensor_boxes[3].setChecked(True)  # bearing 2's 45°R
    assert page.practice_state().checked == (0, 1, 3) and page.practice_state().sensor == 3
    assert page.end._title == "Bearing 2, seen from the far end"  # the bearing last checked
    page.tabs.setCurrentIndex(TAB_BODE)
    app.processEvents()
    assert len(page.bode_items) == 3  # three sensors, their steady curves (nothing measured yet)
    for box in page.sensor_boxes:  # unchecking all keeps the last
        box.setChecked(False)
    assert page.practice_state().checked == (3,) and page.sensor_boxes[3].isChecked()


def test_a_probe_clicked_on_the_end_view_is_checked(page, app):
    on_rotor(page)
    page.sensor_boxes[0].setChecked(False)
    assert page.practice_state().checked == (1,)
    page._on_probe_clicked(0)  # bearing 2? no: the bearing drawn is bearing 1's, its first probe
    assert page.practice_state().checked == (0, 1) and page.practice_state().sensor == 0


def test_a_kept_fit_stays_through_a_new_run_until_cleared(page, app):
    page.load_trial(trial("A fast run-up"))
    page.speed.setCurrentIndex(page.speed.count() - 1)
    run_through(page)
    page.tabs.setCurrentIndex(TAB_FIT)
    app.processEvents()
    live = page.table.rowCount()
    page.keep_button.click()
    assert len(page.kept) == 1 and page.table.rowCount() == live + len(page.kept[0].rows)
    kept = page.table.item(0, 0)  # at the top (#705 note 8)
    assert kept.text() == "Kept 1" and "2000 rpm/s" in kept.toolTip()
    page.accel.setValue(200.0)  # a new run: the kept fit stays
    run_through(page)
    app.processEvents()
    assert len(page.kept) == 1 and page.table.item(0, 0).text() == "Kept 1"
    page.clear_kept.click()
    assert page.kept == [] and not page.clear_kept.isEnabled()


def test_a_kept_mac_stays_per_probe_layout_until_cleared(page, app):
    page.load_trial(trial("A fast run-up"))
    page.speed.setCurrentIndex(page.speed.count() - 1)
    run_through(page)
    page.tabs.setCurrentIndex(TAB_MAC)
    app.processEvents()
    live = len(page._mac_shown.curves)
    page.keep_mac_button.click()
    page.layout_box.setCurrentIndex([x.value for x in Layout].index(Layout.XY.value))  # a new run, other probes
    run_through(page)
    page.tabs.setCurrentIndex(TAB_MAC)
    app.processEvents()
    page.keep_mac_button.click()
    assert list(page.kept_mac) == ["45°L and 45°R", "Vertical and horizontal"]
    drawn = [i for i in page.mac_items if i.isVisible()]
    assert len(drawn) >= live + sum(len(k.curves) for k in page.kept_mac.values())
    page.clear_mac.click()
    assert page.kept_mac == {} and not page.clear_mac.isEnabled()


def test_lscf_lists_every_mode_used_and_clear_picks_gives_the_choice_back(page, app):
    """#705 note 5: every mode LSCF used is a row, the leg's reading first with its column; a pick replaces the
    fit's choice on its leg, and *Clear picks* gives it back."""
    page.load_trial(trial("A fast run-up"))
    page.speed.setCurrentIndex(page.speed.count() - 1)
    run_through(page)
    page.tabs.setCurrentIndex(TAB_FIT)
    page.method.setCurrentIndex([m.value for m in rf.Method].index(rf.Method.LSCF.value))
    app.processEvents()
    fv = page._fit_shown
    assert fv is not None and fv.rows[0].orders >= 5 and "orders" in page.table.item(0, 6).text()
    assert "stable in frequency and damping" in page.stab_key.text() and "1 %" in page.stab_key.text()
    assert not page.clear_picks.isEnabled()
    pole = next(p for p in fv.stabilization if not p.used)
    page._picks.append(pole.key)  # as a click on it does
    page._fit = None
    page._draw_tab()
    app.processEvents()
    assert page.clear_picks.isEnabled()
    picked = [p for p in page._fit_shown.stabilization if p.used and p.leg == pole.leg]
    assert [p.key for p in picked] == [pole.key]  # the pick replaced the choice on its leg
    page.clear_picks.click()
    app.processEvents()
    assert page._picks == [] and not page.clear_picks.isEnabled()
    assert [p.key for p in page._fit_shown.stabilization if p.used] == [p.key for p in fv.stabilization if p.used]


def test_the_pole_table_picks_a_column_or_one_pole_of_it(page, app):
    """#705 note 9: each column of poles a row, each order a cell; the row's speed picks its middle pole, an
    order's cell that pole, again drops it."""
    page.load_trial(trial("A fast run-up"))
    page.speed.setCurrentIndex(page.speed.count() - 1)
    run_through(page)
    page.tabs.setCurrentIndex(TAB_FIT)
    page.method.setCurrentIndex([m.value for m in rf.Method].index(rf.Method.LSCF.value))
    app.processEvents()
    fv = page._fit_shown
    assert fv is not None and fv.pole_table and page.pole_table.rowCount() == len(fv.pole_table)
    assert all(c.orders >= view.POLE_ROW_ORDERS for c in fv.pole_table)
    # A column the fit didn't use, where there is one (macOS's rounding has it use them all; picking one still
    # makes it the only one used), with a pole beside its middle one to pick alone below.
    columns = [(r, c) for r, c in enumerate(fv.pole_table) if len(c.cells) > 1]
    r, col = min(columns, key=lambda rc: rc[1].used)
    page.pole_table.cellClicked.emit(r, 1)  # its speed: the column, by its middle pole
    app.processEvents()
    assert page._picks == [(col.leg, *col.middle)]
    used = [(p.order, p.index) for p in page._fit_shown.stabilization if p.used and p.leg == col.leg]
    assert used == [col.middle]
    order, index, _ = next(x for x in col.cells if (x[0], x[1]) != col.middle)
    r = next(k for k, c in enumerate(page._fit_shown.pole_table) if c.cells == col.cells)
    page.pole_table.cellClicked.emit(r, POLE_FIXED + order - 1)  # one pole of it, by its order
    app.processEvents()
    assert page._picks == [(col.leg, *col.middle), (col.leg, order, index)]
    page.pole_table.cellClicked.emit(r, POLE_FIXED + order - 1)  # again: dropped
    app.processEvents()
    assert page._picks == [(col.leg, *col.middle)]


def test_the_swept_fit_says_what_its_doing_and_draws_its_model_as_it_goes(page, app):
    """#705 note 7: where it starts, each fit of the legs, the misfit falling with the model drawn, in words under the
    plot; the running curves gone when the fit is in."""
    page.load_trial(trial("A fast run-up"))
    page.speed.setCurrentIndex(page.speed.count() - 1)
    run_through(page)
    page.tabs.setCurrentIndex(TAB_FIT)
    steps: list = []
    page.fitter._reported.connect(lambda payload: steps.append(payload[1]))
    notes: list[str] = []
    page.fit_note.setText("")
    page.method.setCurrentIndex([m.value for m in rf.Method].index(rf.Method.SWEPT.value))
    bar: list[str] = []
    rows: set[str] = set()
    while page.fitter.busy:
        app.processEvents()
        rows |= {label.text for _, label in page.fit_plot.getPlotItem().legend.items}
        if page.fit_note.text() and (not notes or notes[-1] != page.fit_note.text()):
            notes.append(page.fit_note.text())
            bar.append(page.updating_text())
    app.processEvents()
    assert isinstance(steps[0], view.SweptStart) and steps[0].source == "lscf"
    kinds = [s.kind for s in steps[1:]]
    assert "legs" in kinds and "misfit" in kinds
    texts = [view.step_text(s) for s in steps]
    assert texts[0].startswith("Starting from LSCF's modes:") and all(texts)
    assert any(t.startswith("Modeling the run-up and the coast-down together") for t in texts)
    assert any("Misfit" in t for t in texts)
    assert any(n.startswith(("Starting", "Modeling", "Adjusting", "Trying", "Added", "Not added")) for n in notes)
    assert "Modeled so far" in rows  # the legend names the running model
    assert any(bar) and all(b == n for b, n in zip(bar, notes, strict=True) if b)  # the run bar says it too
    assert page.step_items and all(  # the running model drawn, then cleared
        item.getData()[0] is None or len(item.getData()[0]) == 0 for item in page.step_items
    )
    assert "misses the vectors" in page.fit_note.text()  # the result's own note, once in


def test_the_fit_tab_shows_the_plot_its_method_reads(page):
    run_through(page)
    page.tabs.setCurrentIndex(TAB_FIT)
    shown = {}
    for m in (rf.Method.HALF_POWER, rf.Method.PHASE_SLOPE, rf.Method.CIRCLE, rf.Method.LSCF):
        page.method.setCurrentIndex([x.value for x in rf.Method].index(m.value))
        shown[m] = (
            page.slope_plot.isVisible(),
            page.circle_plot.isVisible(),
            any(i.isVisible() for i in page.fit_marks),
        )
    assert shown[rf.Method.HALF_POWER] == (False, False, True)  # its marks on the amplitude
    assert shown[rf.Method.PHASE_SLOPE] == (True, False, False)
    assert shown[rf.Method.CIRCLE] == (False, True, False)
    assert shown[rf.Method.LSCF] == (False, False, False)


def test_the_settling_time_and_its_band_sit_by_the_tracker_with_the_band_filter(page):
    """#705 note 4: the band filter's settling time beside the Tracker, labeled with its bandwidth, only for it."""
    page.tracking.setCurrentIndex([m.value for m in view.Tracking].index(view.Tracking.DFT.value))
    assert not page.settling_group.isVisibleTo(page)
    page.tracking.setCurrentIndex([m.value for m in view.Tracking].index(view.Tracking.BAND.value))
    assert page.settling_group.isVisibleTo(page) and page.band_label.text() == "±36 rpm"
    page.settling.setValue(3.0)
    assert page.band_label.text() == "±12 rpm"  # three times longer, a third as wide


def test_the_mac_legend_keeps_its_modes_with_the_coast_down_alone_and_shows_the_automac(page):
    """#705 note 13's bug: with Coast-down alone, only dashed curves, the legend lost its modes."""
    run_through(page)
    page.tabs.setCurrentIndex(TAB_MAC)
    page.legs.setCurrentIndex([m.value for m in view.Legs].index(view.Legs.DOWN.value))
    rows = [label.text for _, label in page.mac_plot.getPlotItem().legend.items]
    assert any(r.startswith("Mode 1") for r in rows) and any(r.startswith("Mode 2") for r in rows)
    assert page.auto_table.isVisibleTo(page) and page.auto_table.rowCount() == page.auto_table.columnCount() - 1


def test_the_rotor_builder_link_and_keeping_a_fit_says_so_on_top(page):
    """#705 notes 1 and 8: a link to the Rotor builder with a rotor; a kept fit's rows at the table's top, and a
    word that it was kept."""
    asked: list[bool] = []
    page.builder_requested.connect(lambda: asked.append(True))
    page.system.setCurrentIndex([m.value for m in System].index(System.ROTOR.value))
    assert page.builder_link.isVisibleTo(page)
    page.builder_link.linkActivated.emit("#builder")
    assert asked == [True]
    page.load_trial(trial("A fast run-up"))
    page.speed.setCurrentIndex(page.speed.count() - 1)
    run_through(page)
    page.tabs.setCurrentIndex(TAB_FIT)
    page.method.setCurrentIndex([m.value for m in rf.Method].index(rf.Method.HALF_POWER.value))
    page.keep_button.click()
    assert page.fit_note.text().startswith("Kept as") and page.table.item(0, 0).text() == page.kept[0].label
    page.system.setCurrentIndex([m.value for m in System].index(System.SINGLE.value))
    assert not page.builder_link.isVisibleTo(page)
