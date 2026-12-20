"""Headless smoke tests (#574 N3: `test_gui_smoke.py` split by course group): the plots and frames: decimation, axes, legends, the grid, number formats, frame timing."""

import math
import os
import re
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


def test_decimation_keeps_extremes():
    import numpy as np

    from vib_tutorial.gui.plots import decimation_index

    t = np.linspace(0, 10, 50_000)
    y = np.column_stack([np.sin(40 * t), np.cos(7 * t), np.where(np.abs(t - 5) < 0.01, 1.0, 0.0)])
    picks = decimation_index(y, 3000)
    for c, idx in enumerate(picks):
        assert idx.size <= 3000
        assert y[idx, c].max() == y[:, c].max() and y[idx, c].min() == y[:, c].min()


def test_decimation_keeps_each_curves_own_extremes_per_bucket():
    """A fast sine beside a slow one: every bucket's min and max of each curve are among its own points."""
    import numpy as np

    from vib_tutorial.gui.plots import decimation_index

    t = np.linspace(0, 10, 100_000)
    y = np.column_stack([np.sin(2 * np.pi * 12 * t), np.sin(2 * np.pi * 0.5 * t)])
    picks = decimation_index(y, 1500)  # ~750 buckets of 133 samples, ~1.6 per cycle of the fast one
    b = math.ceil(1.2 * math.ceil(2 * len(t) / 1500))
    for c, idx in enumerate(picks):
        bucket = idx // b
        for j in range(len(t) // b):
            mine = y[idx[bucket == j], c]
            whole = y[j * b : (j + 1) * b, c]
            assert mine.max() == whole.max() and mine.min() == whole.min()


def test_decimator_cache_matches_a_fresh_pass():
    import numpy as np

    from vib_tutorial.gui.plots import Decimator

    rng = np.random.default_rng(0)
    y = rng.standard_normal((200_000, 3)).cumsum(axis=0)
    cached = Decimator(3000)
    start, end = 0, 2000
    for _ in range(200):  # a window that grows, scrolls, and changes length
        end = min(end + int(rng.integers(0, 3000)), len(y))
        start = max(start, end - int(rng.integers(20_000, 60_000)))
        w = y[start:end]
        picks = cached.index(start, len(w), w.__getitem__, 3)
        if len(w) > 3000:
            fresh = Decimator(3000)  # same buckets, nothing cached
            fresh.bucket, fresh.picks = cached.bucket, np.empty((0, 6), dtype=np.intp)
            for a, b in zip(picks, fresh.index(start, len(w), w.__getitem__, 3), strict=True):
                np.testing.assert_array_equal(a, b)
        for c, idx in enumerate(picks):
            assert (
                idx[0] == 0 and idx[-1] == len(w) - 1 and (len(w) <= 3000 or idx.size <= 3000 + 6)
            )  # the edges add a few
            assert w[idx, c].max() == w[:, c].max() and w[idx, c].min() == w[:, c].min()


def test_decimator_picks_are_sorted_and_unique():
    """Each curve's picks come out in order, each once, also where a bucket's min and max are one sample
    (a flat curve, a step), as `update_data`'s row lookup needs."""
    import numpy as np

    from vib_tutorial.gui.plots import Decimator

    rng = np.random.default_rng(3)
    n = 120_000
    y = np.column_stack([np.zeros(n), np.repeat(rng.standard_normal(n // 4000), 4000), rng.standard_normal(n).cumsum()])
    d = Decimator(2000)
    for start, k in ((0, 50_000), (1234, 70_000), (5000, 100_000), (4999, 115_000)):
        w = y[start : start + k]
        for c, idx in enumerate(d.index(start, k, w.__getitem__, 3)):
            np.testing.assert_array_equal(idx, np.unique(idx))
            assert idx[0] == 0 and idx[-1] == k - 1
            assert w[idx, c].max() == w[:, c].max() and w[idx, c].min() == w[:, c].min()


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


def test_log_axis_labels(app):
    import math

    from vib_tutorial.gui.axes import LogAxis, log_label

    assert [log_label(v) for v in (1e-5, 3e-5, 1e-4, 0.05, 1.0, 20.0, 1000.0, 1e4, 2e6)] == [
        "10⁻⁵",
        "3·10⁻⁵",
        "0.0001",
        "0.05",
        "1",
        "20",
        "1000",
        "10⁴",
        "2·10⁶",
    ]
    values = [math.log10(m * 0.1) for m in range(1, 10)] + [0.0]
    for orientation in ("left", "bottom"):
        axis = LogAxis(orientation)
        axis.setLogMode(True)
        assert not axis.autoSIPrefix
        labelled = {}
        for px in (2000.0, 250.0, 20.0):  # pixels per decade: room for all, for 1-2-5, for the decades only
            axis._px_per_decade = px
            labelled[px] = [s for s in axis.logTickStrings(values, 1.0, None) if s]
        assert labelled[2000.0] == ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1"]
        assert labelled[250.0] == ["0.1", "0.2", "0.5", "1"]
        assert labelled[20.0] == ["0.1", "1"]
    # The minor level does not repeat the decades of a major level.
    axis = LogAxis("left")
    axis.setLogMode(True)
    levels = axis.logTickValues(-2.2, 0.3, 300, [(1.0, [-2.0, -1.0, 0.0])])
    minor = next(v for s, v in levels if s is None)
    assert not {round(v, 9) for v in minor} & {-2.0, -1.0, 0.0}


def test_every_legend_has_the_theme_background(app, main_window):
    # restyle() only reaches the legends that exist when the theme is applied; one made later
    # (a page built on first use, a rebuilt plot) must get its background when it's created.
    import pyqtgraph as pg

    w = main_window
    dof = w.sim_page.params.dof.value()
    for i in range(w.pages.count()):
        w.pages.setCurrentIndex(i)
        app.processEvents()
    w.sim_page.params.dof.setValue(6)  # rebuilds the plots that have one panel per mass
    app.processEvents()
    legends = [
        item
        for view in w.findChildren(pg.GraphicsView)
        for item in view.scene().items()
        if isinstance(item, pg.LegendItem)
    ]
    assert len(legends) > 10
    bare = [legend for legend in legends if legend.opts["brush"].style() == QtCore.Qt.BrushStyle.NoBrush]
    assert not bare
    w.sim_page.params.dof.setValue(dof)


def test_frame_stats_summarize_the_frames():
    from vib_tutorial.gui.frame_stats import FrameStats

    stats = FrameStats()
    for i in range(11):  # every 20 ms, 4 ms of computing; the 5th starts 40 ms late
        start = 0.02 * i + (0.04 if i >= 5 else 0.0)
        stats.record("Page", start, 0.004, sim_t=0.01 * i, target=0.016)
        stats.paint(0.001)
        stats.paint(0.002)  # every repaint until the next frame counts
    s = stats.summary()
    assert s["frames"] == 10  # the last frame's paint is still to come
    assert s["work_med"] == pytest.approx(4.0) and s["paint_med"] == pytest.approx(3.0)
    assert s["late"] == pytest.approx(1 / 9)  # 60 ms > 1.5 x 16 ms; the first has no interval
    assert s["fps"] == pytest.approx(9 / 0.22)
    assert s["sim_speed"] == pytest.approx(0.09 / 0.22)
    stats.record("Page", 10.0, 0.004, None, 0.016)  # after a pause: no interval
    assert np.isnan(stats.frames["Page"][-1].interval)
    assert np.isnan(s["step_med"])  # a page that doesn't split its frames (the parts: #689 item 3)


def test_a_live_pages_frame_is_split_into_step_measure_and_draw(main_window, monkeypatch, tmp_path):
    """A live page's frame reports how long it stepped, measured and drew (`frame_stats.part`), to the log and
    the summary: what a Rust port would speed up, and what it wouldn't (#689 item 3)."""
    import csv

    from vib_tutorial.gui import frame_stats

    log = tmp_path / "frames.csv"
    stats = frame_stats.FrameStats(str(log))
    monkeypatch.setattr(frame_stats, "STATS", stats)
    page = main_window.sdof_page
    main_window.pages.setCurrentWidget(page)
    page.load_trial(0)  # starts it
    for _ in range(4):
        with frame_stats.frame("Single oscillator"):
            page._frame(0.016)
    s = stats.summary()
    assert all(s[f"{name}_med"] > 0 for name in frame_stats.PARTS)
    assert sum(s[f"{name}_med"] for name in frame_stats.PARTS) <= s["work_med"] * 1.5  # parts of the work
    stats.close()
    frames = [r for r in csv.DictReader(log.open(encoding="utf-8")) if r["kind"] == "frame"]
    assert len(frames) == 4 and all(float(r["step_ms"]) > 0 and r["draw_ms"] for r in frames)


def test_frame_stats_overlay_is_off_unless_asked_for(app, monkeypatch, tmp_path):
    import csv

    from vib_tutorial.gui import frame_stats
    from vib_tutorial.gui.main_window import MainWindow

    monkeypatch.delenv(frame_stats.ENV, raising=False)
    w = MainWindow()
    assert w.frame_overlay is None and frame_stats.STATS is None
    w.sim_page.loop.enabled = False  # or its frames would count with the next window's
    w.close()

    log = tmp_path / "frames.csv"
    monkeypatch.setenv(frame_stats.ENV, str(log))
    w = MainWindow()
    try:
        w.sim_page.loop.enabled = False  # the test runs the frames
        w.show()
        for _ in range(6):
            time.sleep(0.02)  # a frame's worth of time, so there's something new to draw
            w.sim_page.loop._frame()
            for _ in range(2):  # the repaint the frame asked for (posted while the first pass runs)
                app.processEvents()
        w.frame_overlay.refresh()
        text = w.frame_overlay.text()
        assert text.startswith("Simulation") and "fps" in text and "sim speed" in text
        rows = list(csv.DictReader(log.open(encoding="utf-8")))
        frames = [r for r in rows if r["kind"] == "frame"]
        assert len(frames) >= 4
        assert all(float(r["paint_ms"]) > 0 for r in frames[1:])  # each frame's repaint was timed
        view = next(r for r in rows if r["kind"] == "view")
        assert view["detail"].startswith("Modes > Simulation & modal analysis > Modal analysis | ")

        # What the user does is logged between the frames, with what the control is called.
        from PySide6.QtTest import QTest

        box = next(b for b in w.sim_page.params.rows[0] if isinstance(b, QtWidgets.QAbstractSpinBox))
        box.setFocus()
        QTest.keyClick(box, QtCore.Qt.Key.Key_Up)
        rotor = next(i for i in range(w.pages.count()) if w.pages.tabText(i) == "Bearings")
        bar = w.pages.groups.tabBar()  # its group, then the page in the group's row
        group = next(i for i in range(bar.count()) if bar.tabText(i) == w.pages.group_title(rotor))
        QTest.mouseClick(bar, QtCore.Qt.MouseButton.LeftButton, pos=bar.tabRect(group).center())
        for _ in range(3):
            app.processEvents()
        row = w.pages.groups.currentWidget()
        bar = row.tabBar()
        tab = next(i for i in range(bar.count()) if bar.tabText(i) == "Bearings")
        QTest.mouseClick(bar, QtCore.Qt.MouseButton.LeftButton, pos=bar.tabRect(tab).center())
        for _ in range(3):
            app.processEvents()
        page = w.pages.currentWidget()
        QTest.mouseClick(page.show_theory, QtCore.Qt.MouseButton.LeftButton, pos=QtCore.QPoint(8, 8))
        app.processEvents()
        w.frame_overlay.refresh()
        rows = list(csv.DictReader(log.open(encoding="utf-8")))
        inputs = [r["detail"] for r in rows if r["kind"] == "input"]
        assert inputs[0].startswith("1 m [kg]: ") and inputs[1:] == [
            "tab: Rotating machines",
            "tab: Bearings",
            "Draw what the theory predicts beside you: on",
        ]
        views = [r for r in rows if r["kind"] == "view"]  # a frame can land after the last view on a slow box
        assert views[-1]["detail"].startswith("Rotating machines > Bearings > ")
        # Scrolling a panel isn't an input.
        bars = w.findChildren(QtWidgets.QScrollBar)
        assert bars and all(w.frame_overlay.inputs._control(b) is None for b in bars)
    finally:
        frame_stats.uninstall()
        w.close()


def test_frame_timers_keep_the_frame_rate(app, monkeypatch):
    """The pages' loops (`FrameLoop`) start their next frame FRAME_MS after the last one began: a
    frame's computing comes out of the wait, not on top of it (16 ms + its work held the rotor at 47 fps)."""

    from vib_tutorial.gui import frame_loop
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    w.pages.setCurrentWidget(w.cms_page)
    w.cms_page.tabs.setCurrentWidget(w.cms_page.time)
    app.processEvents()
    frame_ms = frame_loop.FRAME_MS
    for p in (w.cms_page.time, w.duffing_page):
        w.pages.setCurrentWidget(w.cms_page if p is w.cms_page.time else p)
        app.processEvents()
        if p is not w.cms_page.time:
            p.run_button.click()  # it waits at rest for Start
        work = "_frame" if p is w.duffing_page else "step"  # a LivePage's frame runs `_frame`, not `step`
        monkeypatch.setattr(p, work, lambda *_, **__: time.sleep(0.008))
        p.loop._frame()
        assert p.loop.timer.isActive()
        assert p.loop.timer.remainingTime() <= frame_ms - 7
    w.close()


def test_grid_is_opaque_and_under_the_data(app):
    """A grid's translucent lines cost ~35 ms a frame on a plot that rescales; gui.plot_patches draws them
    opaque in the color they'd have had over the background, and behind the ViewBox."""
    import pyqtgraph as pg

    from vib_tutorial import gui
    from vib_tutorial.course.style import colors
    from vib_tutorial.gui import plot_patches

    gui.make_app("Light")
    w = pg.PlotWidget()
    w.resize(400, 300)
    w.plot([0, 1, 2], [0, 1, 0])
    w.showGrid(x=True, y=True, alpha=0.15)
    w.show()
    app.processEvents()
    axis = w.getAxis("left")
    assert axis.zValue() == plot_patches.GRID_Z < w.getViewBox().zValue()
    from PySide6 import QtGui

    _, ticks, _ = axis.generateDrawSpecs(QtGui.QPainter())
    assert ticks and all(pen.color().alpha() == 255 for pen, _, _ in ticks)
    assert {pen.color().name() for pen, _, _ in ticks} != {colors.foreground}  # blended toward the background
    w.showGrid(x=False, y=False)
    assert axis.zValue() == plot_patches.AXIS_Z
    w.close()


def test_the_shared_label_cell_and_plot_helpers(app):
    """`layouts.wrapped` (a plain text keeps its line breaks), `lesson.cell` and `lesson.plot(height=None)`, which
    the pages built by hand (#409 S-10)."""
    from PySide6 import QtCore

    from vib_tutorial.gui.layouts import wrapped
    from vib_tutorial.gui.lesson import cell, plot

    plain, muted = wrapped("one\ntwo"), wrapped("<b>bold</b>", muted=True)
    assert plain.wordWrap() and plain.textFormat() == QtCore.Qt.TextFormat.AutoText and muted.wordWrap()
    item = cell("12.5", "#ff0000")
    assert item.textAlignment() & QtCore.Qt.AlignmentFlag.AlignRight and item.foreground().color().name() == "#ff0000"
    assert (
        plot("y", None, "x", None, height=None).minimumHeight()
        < plot("y", None, "x", None, height=90).minimumHeight() + 1
    )


def test_spin_boxes_show_numbers_as_the_pages_print_them(app):
    """`panels.spin`'s boxes (every page's) drop trailing zeros and separate thousands, and read what's typed,
    separators and all (#409 U-17: 1.0000 kg beside 2 kg)."""
    from PySide6 import QtGui

    from vib_tutorial.gui.panels import spin

    mass, spring = spin(0.0, 10.0, 1.0, 4, " kg"), spin(0.0, 1e7, 12_500.0, 2, " N/m")
    assert mass.text() == "1 kg" and spring.text() == "12,500 N/m"
    mass.setValue(0.25)
    mass.stepBy(1)
    assert mass.text() == "0.26 kg"
    acceptable, invalid = QtGui.QValidator.State.Acceptable, QtGui.QValidator.State.Invalid
    assert spring.validate("20,000 N/m", 3)[0] == acceptable and mass.validate("abc", 1)[0] == invalid
    spring.lineEdit().setText("20,000.5 N/m")
    spring.interpretText()
    assert spring.value() == 20_000.5 and spring.text() == "20,000.5 N/m"


def test_no_page_shows_e_notation(main_window):
    """No text on any page's any tab, as it opens, prints a number as 1.23e+04 or 4.62e-07: labels, buttons,
    tables, notes, and the plots' titles, axes and text (#409 U-17; `text.number`, and
    `test_no_page_prints_with_a_g_or_e_format_code` for the texts a trial or a control brings)."""

    import pyqtgraph as pg
    from PySide6 import QtWidgets

    from vib_tutorial.gui import recompute
    from vib_tutorial.gui.live_label import LiveLabel
    from vib_tutorial.gui.main_window import PAGE_GROUPS

    e_notation = re.compile(r"(?<![\w.])\d+(?:\.\d+)?[eE][+-]\d+")
    tag = re.compile(r"<[^>]+>")
    w = main_window
    w.resize(1280, 800)
    found: set[tuple[str, str, str]] = set()

    def texts(page):
        for label in page.findChildren(QtWidgets.QLabel):
            yield tag.sub(" ", label.text())
        for label in page.findChildren(LiveLabel):
            yield tag.sub(" ", label.text())
        for button in page.findChildren(QtWidgets.QAbstractButton):
            yield button.text()
        for table in page.findChildren(QtWidgets.QTableWidget):
            for r in range(table.rowCount()):
                for c in range(table.columnCount()):
                    if (item := table.item(r, c)) is not None:
                        yield item.text()
        for browser in page.findChildren(QtWidgets.QTextBrowser):
            yield browser.toPlainText()
        for view in page.findChildren(pg.GraphicsView):
            for item in view.scene().items() if view.scene() is not None else ():
                if isinstance(item, pg.TextItem):
                    yield item.toPlainText()
                elif isinstance(item, pg.LabelItem):
                    yield tag.sub(" ", item.text)
                elif isinstance(item, pg.AxisItem):
                    yield tag.sub(" ", item.labelString())

    def check(name: str, tab: str) -> None:
        for job in list(recompute._ALL):
            job.wait()
        QtWidgets.QApplication.processEvents()
        for text in texts(w.pages.currentWidget()):
            for match in e_notation.finditer(text):
                found.add((name, tab, text[max(0, match.start() - 30) : match.end() + 10]))

    for _, pages in PAGE_GROUPS:
        for name, _ in pages:
            w.show_page(name)
            QtWidgets.QApplication.processEvents()
            check(name, "")
            for tabs in w.pages.currentWidget().findChildren(QtWidgets.QTabWidget):
                for i in range(tabs.count()):
                    if tabs.isVisible():
                        tabs.setCurrentIndex(i)
                        check(name, tabs.tabText(i))
    assert not found, "\n".join(f"{n} / {t}: …{s}…" for n, t, s in sorted(found))


def test_no_legend_hides_data(main_window):
    """At 1280×800, on every page's every tab, no legend covers more than a sliver of its plot's data
    (`legend_place.SLIVER` cells of 4 px): each moves to its plot's clearest spot, or above it (#316 B16)."""
    import pyqtgraph as pg
    from PySide6 import QtWidgets

    from vib_tutorial.gui import legend_place
    from vib_tutorial.gui.main_window import PAGE_GROUPS

    w = main_window
    w.resize(1280, 800)
    over, checked = [], 0

    def check(name: str, tab: str) -> None:
        nonlocal checked
        page = w.pages.currentWidget()
        for view in page.findChildren(pg.GraphicsView):
            if not view.isVisible():
                continue
            for item in view.scene().items():
                placer = item.findChild(legend_place.Placer) if isinstance(item, pg.LegendItem) else None
                if placer is None or not item.isVisible():
                    continue
                placer.place()
                covered, filled = placer.covered()
                checked += filled > 0
                if covered > legend_place.SLIVER:
                    over.append((name, tab, covered))

    for _, pages in PAGE_GROUPS:
        for name, _ in pages:
            w.show_page(name)
            QtWidgets.QApplication.processEvents()
            page = w.pages.currentWidget()
            check(name, "")
            for tabs in page.findChildren(QtWidgets.QTabWidget):
                for i in range(tabs.count()):
                    if tabs.isVisible():
                        tabs.setCurrentIndex(i)
                        QtWidgets.QApplication.processEvents()
                        check(name, tabs.tabText(i))
    assert checked > 50 and not over


def test_a_mode_swinging_on_its_own_runs_at_30_frames_a_second(main_window, app):
    """A mode swing (a cycle a second or two) frames every SWING_MS, not FRAME_MS: Coupling's
    swing (the mounts' box, the Frame builder and the Rotor builder are live now, at FRAME_MS) (#409
    P-18)."""
    from vib_tutorial.gui.frame_loop import FRAME_MS, SWING_MS

    w = main_window
    assert w.coupling_page.findChild(type(w.coupling_page.shapes.swing_loop)).loop.frame_ms == SWING_MS
    assert w.mounts_page.loop.frame_ms == FRAME_MS and w.rotor_builder_page.loop.frame_ms == FRAME_MS
    assert w.frame_page.loop.frame_ms == FRAME_MS
