"""Headless smoke tests (#574 N3: `test_gui_smoke.py` split by course group): the window and what spans its pages: building pages, the Theory and its window, themes, startup, trials and the run's controls."""

import math
import os
import re
import sys
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from helpers import pick_trial  # noqa: E402
from PySide6 import QtCore  # noqa: E402

from vib_tutorial.core import ForceKind  # noqa: E402
from vib_tutorial.course import maths  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


def test_window_interactions(app):
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.sim_page.force_panel.button.click()  # harmonic force on
    assert w.sim_page.force.on
    w.sim_page._sim_target = 1.0
    w.sim_page._tick()
    assert w.sim_page.sim.t > 0.1 and w.sim_page.history.size > 0  # one frame advances at most ~0.3 s

    # Live parameter edit keeps running and updates the modal table.
    w.sim_page.params.rows[0][2].setValue(800.0)
    assert w.sim_page.sim.system.stiffness[0] == 800.0
    assert w.sim_page.table.item(0, 1).text() != ""

    # Fit the plot window to N cycles of mode 2; changing N re-fits.
    w.sim_page.controls.fit_window.activated.emit(2)
    assert w.sim_page.controls.time_window.value() == pytest.approx(10 / w.sim_page.modal.modes[1].fn_hz, abs=0.005)
    assert w.sim_page.controls.fit_window.currentIndex() == 0
    w.sim_page.controls.cycles.setValue(4)
    assert w.sim_page.controls.time_window.value() == pytest.approx(4 / w.sim_page.modal.modes[1].fn_hz, abs=0.005)

    # Non-proportional damping: note explains coupling; its link opens the Background tab.
    w.sim_page.params.rows[0][3].setValue(15.0)
    assert "non-proportional" in w.sim_page.modal_note.text()
    w.sim_page.modal_note.linkActivated.emit("#background")
    assert w.sim_page.tabs.currentWidget() is w.sim_page.theory

    # Change number of masses.
    w.sim_page.params.dof.setValue(6)
    assert w.sim_page.sim.system.n == 6 and w.sim_page.table.rowCount() == 6
    w.sim_page._tick()

    # Pulse and mode release.
    w.sim_page.force_panel.kind.setCurrentIndex(list(ForceKind).index(ForceKind.PULSE))
    w.sim_page.force_panel.button.click()
    assert w.sim_page.force.active
    w.sim_page.table.selectRow(2)
    w.sim_page._release_mode()
    assert abs(w.sim_page.sim.displacement).max() == pytest.approx(0.02)
    # Releasing a mode fits the plot window to it (auto-scale on by default)...
    assert w.sim_page.controls.time_window.value() == pytest.approx(4 / w.sim_page.modal.modes[2].fn_hz, abs=0.005)
    # ...but not when auto-scale is off.
    w.sim_page.controls.auto_scale.setChecked(False)
    w.sim_page.table.selectRow(5)
    w.sim_page._release_mode()
    assert w.sim_page.controls.time_window.value() == pytest.approx(4 / w.sim_page.modal.modes[2].fn_hz, abs=0.005)
    w.close()


def test_secondary_pages_build_when_opened(app):
    from vib_tutorial.course.links import COURSE
    from vib_tutorial.gui.main_window import LAZY_PAGES, MainWindow
    from vib_tutorial.gui.modal_test import ModalTestPage

    w = MainWindow()
    assert list(w._built) == ["sim_page"]  # startup builds only the Simulation page
    titles = [w.pages.tabText(i) for i in range(w.pages.count())]
    w.sim_page.params.dof.setValue(5)  # a page built later gets the current system

    testing = [group for group, _ in COURSE].index("Testing")
    w.pages.groups.setCurrentIndex(testing)  # as a click on the group's tab does: its first page shows
    page = w.pages.currentWidget()
    assert isinstance(page, ModalTestPage) and page is w.test_page
    assert list(w._built) == ["sim_page", "test_page"]
    assert w.pages.group_title(w.pages.currentIndex()) == "Testing"
    assert page.system.n == 5
    assert [w.pages.tabText(i) for i in range(w.pages.count())] == titles

    assert w.pages.currentWidget() is page and w.pages.count() == 1 + len(LAZY_PAGES)
    page.edit_parameters.emit()
    assert w.pages.currentWidget() is w.sim_page
    w.close()


def test_hidden_pages_take_a_new_chain_and_a_new_theme(app, main_window):
    """A page that follows the chain, given a new one while hidden, puts off working it out until it shows; a theme
    change meanwhile mustn't redraw it from the old chain's results (it threw on Complex modes, Random vibration,
    OMA, the Virtual modal test and Model updating)."""
    w = main_window
    for i in range(w.pages.count()):  # build every page
        w.pages.setCurrentIndex(i)
        app.processEvents()
    w.pages.setCurrentWidget(w.sim_page)
    dof = w.sim_page.params.dof.value()
    for n in (dof + 2, max(2, dof - 1)):
        w.sim_page.params.dof.setValue(n)
        app.processEvents()
        w.set_theme("Dark")
        w.set_theme("Light")
    for page in (w.complex_page, w.random_page, w.oma_page, w.test_page, w.updating_page):
        w.pages.setCurrentWidget(page)  # each catches up when it shows
        app.processEvents()
    w.sim_page.params.dof.setValue(dof)


def test_every_page_builds_in_its_tab_with_its_notes(app, main_window):
    """Reading a page's attribute builds it in its own tab; the Theory window shows the same notes as its tab."""
    from PySide6 import QtGui

    from vib_tutorial.course.notes_pages import page_html
    from vib_tutorial.gui.main_window import LAZY_PAGES

    w = main_window
    for name, _ in LAZY_PAGES:  # reading one builds it, without switching to it
        assert w.pages.indexOf(getattr(w, name)) >= 0
    # The Theory window reads each page's notes from its module: the same as its Theory tab shows.
    for name in ["sim_page", *(name for name, _ in LAZY_PAGES)]:
        page = getattr(w, name)
        shown = w.sim_page.theory if name == "sim_page" else getattr(page, "notes", None) or page.theory
        doc = QtGui.QTextDocument()
        doc.setHtml(page_html(name))
        assert doc.toPlainText() == shown.toPlainText(), name


def test_theory_button_f1_and_links_between_pages(app):
    from PySide6 import QtGui

    from vib_tutorial.course import links
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    browser = w.show_theory()
    # the window opens on the Simulation page, which follows the One oscillator pages
    assert browser.isVisibleTo(w) and "Before this page" in browser.toHtml()
    shortcuts = {s.key().toString(): s for s in w.findChildren(QtGui.QShortcut)}
    w.pages.setCurrentWidget(w.frf_page)
    shortcuts["F1"].activated.emit()
    assert w.frf_page.tabs.currentWidget() is w.frf_page.theory
    w.go_to("coupling_page", "effective-mass")  # as a page: link does
    assert w.pages.currentWidget() is w.coupling_page
    assert w.coupling_page.tabs.currentWidget() is w.coupling_page.theory
    shortcuts["Ctrl+9"].activated.emit()
    assert w.pages.group_title(w.pages.currentIndex()) == links.COURSE[8][0]
    w.close()


def test_app_opens_on_the_course_s_first_page(app):
    from vib_tutorial.course import links
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.open_first_page()
    assert w.page_name(w.pages.currentWidget()) == links.COURSE[0][1][0][0] == "sdof_page"
    browser = w.show_theory()
    assert "The pages, in order" in browser.toPlainText()  # the course map heads the first page's notes
    assert 'href="page:sdof_page#course-map"' in w.sim_page.theory.toHtml()  # the Simulation page links to it
    # The map's own page links past the map, to its first section (a link to itself went nowhere).
    assert 'href="page:sdof_page#equation"' in links.course_map()
    # Each group opens on its first page, Foundations too (the window was built showing the Simulation page).
    for g, (_, pages) in enumerate(links.COURSE):
        w.pages.groups.setCurrentIndex(g)
        assert w.page_name(w.pages.currentWidget()) == pages[0][0]


def test_app_reopens_on_the_page_last_shown(app):
    """The page showing is kept in the settings, and a new window opens on it; on none (the first run) or on a
    page since renamed, on the course's first page."""
    from vib_tutorial.gui import theming
    from vib_tutorial.gui.main_window import LAST_PAGE, MainWindow

    w = MainWindow()
    w.show_page("fatigue_page")
    assert theming.settings().value(LAST_PAGE) == "fatigue_page"
    again = MainWindow()
    again.open_start_page()
    assert again.page_name(again.pages.currentWidget()) == "fatigue_page"
    # The other groups still open on their first page.
    again.pages.groups.setCurrentIndex(1)
    assert again.page_name(again.pages.currentWidget()) == "deriving_page"
    fresh = []  # freed after the test, with the others (free_windows)
    for stored in (None, "no_such_page"):
        if stored is None:
            theming.settings().remove(LAST_PAGE)
        else:
            theming.settings().setValue(LAST_PAGE, stored)
        fresh.append(MainWindow())
        fresh[-1].open_start_page()
        assert fresh[-1].page_name(fresh[-1].pages.currentWidget()) == "sdof_page"


def test_theory_window_searches_the_notes_and_has_a_glossary(app):
    """The Theory window's search lists the sections that have a word or a symbol, across every page and the
    glossary; a hit opens its section with the match selected. The glossary heads the contents."""
    from vib_tutorial.gui import theory_window as tw
    from vib_tutorial.gui.theory_window import TheoryWindow

    t = TheoryWindow(lambda name: None)
    t.show()
    assert t.tree.topLevelItem(0).text(0) == tw.GLOSSARY_TITLE
    t._on_item(t.tree.topLevelItem(0))
    assert t.page == tw.GLOSSARY and "Damping ratio" not in t.windowTitle()
    assert "damping ratio" in t.browser.toPlainText() and not t.open_button.isEnabled()

    t.search_box.setText("Rayleigh's quotient")
    assert t.left.currentWidget() is t.hits and t.hits.count() >= 3
    pages = [t.hits.item(i).data(tw.PAGE_ROLE)[0] for i in range(t.hits.count())]
    assert "bases_page" in pages and tw.GLOSSARY in pages
    hit = next(t.hits.item(i) for i in range(t.hits.count()) if t.hits.item(i).data(tw.PAGE_ROLE)[0] == "bases_page")
    t._on_hit(hit)
    app.processEvents()
    assert t.page == hit.data(tw.PAGE_ROLE)[0] and t.open_button.isEnabled()
    assert t.browser.textCursor().selectedText().lower() == "rayleigh's quotient"
    assert [h.page for h in tw.search("ωn")][:2] == [tw.GLOSSARY, "sdof_page"]  # ω<sub>n</sub> is one word
    t.search_box.setText("zzqqx")
    assert t.hits.count() == 1 and not t.hits.item(0).data(tw.PAGE_ROLE)
    t.search_box.clear()
    assert t.left.currentWidget() is t.tree
    t.close()


def test_the_window_is_titled_after_its_page(main_window):
    """The main window's title names the page showing, then the app (#409 U-8)."""
    w = main_window
    assert w.windowTitle() == "Simulation — Vibration Tutorial"
    w.show_page("duffing_page")
    assert w.windowTitle() == "Duffing & Mathieu — Vibration Tutorial"


def test_find_readies_the_theory_windows_search_from_either_window(main_window):
    """Find (⌘F on macOS, Ctrl+F elsewhere) on a page opens the Theory window with its search box focused and its
    text selected, so typing replaces it; in the Theory window, from its notes, the same. The box names the key
    as the platform writes it."""
    from PySide6.QtTest import QTest

    from vib_tutorial.course import links

    w = main_window
    w.show_page("sdof_page")
    w.activateWindow()
    QtWidgets.QApplication.processEvents()
    QTest.keyClick(w, QtCore.Qt.Key.Key_F, QtCore.Qt.KeyboardModifier.ControlModifier)  # ⌘F on macOS
    t = w.theory_window
    assert t is not None and t.isVisible() and t.page == "sdof_page"
    assert t.focusWidget() is t.search_box
    t.search_box.setText("damping")
    t.browser.setFocus()
    QtWidgets.QApplication.processEvents()
    QTest.keyClick(t.browser, QtCore.Qt.Key.Key_F, QtCore.Qt.KeyboardModifier.ControlModifier)
    assert t.focusWidget() is t.search_box and t.search_box.selectedText() == "damping"
    assert links.key_text("Ctrl+F") in t.search_box.placeholderText()
    assert links.key_text("Ctrl+F", mac=True) == "⌘F" and links.key_text("Alt+PgUp", mac=True) == "⌥PgUp"
    t.close()


def test_a_pages_first_show_opens_its_theory(app):
    """Once `run` turns it on, a page's first show (ever) opens its Theory tab at the top: on the first page, Start
    here, the course map, how a page works and the keys. Later shows keep the tab the reader left, as does a page a
    goal's trial or a practice setup brings up; a bare window (tests, screenshots) never switches. The notes and the
    About box list the keys, every main-window shortcut among them, ⌘ on macOS."""
    from PySide6 import QtGui

    from vib_tutorial.course import links
    from vib_tutorial.gui import theming
    from vib_tutorial.gui.main_window import ABOUT_HTML, INTRODUCED, MainWindow

    theming.settings().remove(INTRODUCED)
    w = MainWindow()
    w.open_first_page()
    w.show()

    def tab() -> str:
        page = w.pages.currentWidget()
        theory = next(t for t in page.findChildren(QtWidgets.QTabWidget) if t.tabText(t.count() - 1) == "Theory")
        return theory.tabText(theory.currentIndex())

    def leave_theory() -> None:
        page = w.pages.currentWidget()
        next(
            t for t in page.findChildren(QtWidgets.QTabWidget) if t.tabText(t.count() - 1) == "Theory"
        ).setCurrentIndex(0)

    assert tab() != "Theory"  # a bare window leaves the plots showing
    w.introduce_pages()
    assert tab() == "Theory"
    text = w.show_theory().toPlainText()
    assert "Start here" in text and "How a page works" in text
    leave_theory()
    w.show_page("forcing_page")
    assert tab() == "Theory"  # its first show
    leave_theory()
    w.show_page("sdof_page")
    assert tab() != "Theory"  # seen: the tab the reader left
    w.show_page("forcing_page")
    assert tab() != "Theory"
    w.act("trial", "pendulum_page", "1")  # a goal's trial shows its page set up, not its notes
    assert tab() != "Theory"
    w.show_page("sdof_page")
    w.show_page("pendulum_page")
    assert tab() != "Theory"  # and that was its first show
    assert set(str(theming.settings().value(INTRODUCED)).split(",")) == {"sdof_page", "forcing_page", "pendulum_page"}
    practice = "⌘F2" if sys.platform == "darwin" else "Ctrl+F2"  # the keys as this platform writes them
    assert practice in text and practice in ABOUT_HTML.format(version="", keys=links.keys_html())
    listed = " ".join(keys for keys, _ in links.KEYS)
    shortcuts = {s.key().toString() for s in w.findChildren(QtGui.QShortcut) if s.parent() is w}
    assert shortcuts and all(key in listed for key in shortcuts - {f"Ctrl+{i}" for i in range(2, 9)}), shortcuts
    mac = links.keys_html(mac=True)
    assert "⌘F2" in mac and "⌘[ / ⌘]" in mac and "Ctrl" not in mac and "Alt" not in mac


def test_theory_window(app):
    from PySide6 import QtGui
    from PySide6.QtTest import QTest

    from vib_tutorial.course import links
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    shortcuts = {s.key().toString(): s for s in w.findChildren(QtGui.QShortcut)}
    shortcuts["Ctrl+F1"].activated.emit()
    t = w.theory_window
    assert t.isVisible() and t.page == "sim_page"  # opens at the page showing
    assert list(w._built) == ["sim_page"]  # without building any page
    pages = [
        t.tree.topLevelItem(g).child(i)
        for g in range(t.tree.topLevelItemCount())
        for i in range(t.tree.topLevelItem(g).childCount())
    ]
    assert [p.data(0, QtCore.Qt.ItemDataRole.UserRole)[0] for p in pages] == [
        name for _, group in links.COURSE for name, _, _ in group
    ]
    assert [t.tree.topLevelItem(g).text(0) for g in range(t.tree.topLevelItemCount())] == [
        "Glossary of symbols",
        *(group for group, _ in links.COURSE),
    ]

    # A page's sections, from its headings (`anchored` gives any without an anchor one: test_links checks it).
    cms = next(p for p in pages if p.data(0, QtCore.Qt.ItemDataRole.UserRole)[0] == "cms_page")
    cms.setExpanded(True)
    assert cms.childCount() > 5
    assert all(cms.child(i).data(0, QtCore.Qt.ItemDataRole.UserRole)[1] for i in range(cms.childCount()))
    t.tree.itemClicked.emit(cms.child(2), 0)
    assert t.page == "cms_page" and w.pages.currentWidget() is w.sim_page and list(w._built) == ["sim_page"]

    # A link to another page stays in the window; Back and Forward return to each place.
    t.browser.anchorClicked.emit(QtCore.QUrl("page:frf_page#three-forms"))
    assert t.page == "frf_page" and list(w._built) == ["sim_page"]
    t.back()
    assert t.page == "cms_page" and t.forward_button.isEnabled()
    t.forward()
    assert t.page == "frf_page" and not t.forward_button.isEnabled()

    # Off, it stays put as the main window changes page; on, it follows; Open shows its page.
    w.pages.setCurrentWidget(w.shock_page)
    assert t.page == "frf_page"
    t.follow.setChecked(True)
    w.pages.setCurrentWidget(w.oma_page)
    assert t.page == "oma_page"
    t.show_page("duffing_page")
    t.open_button.click()
    assert w.pages.currentWidget() is w.duffing_page
    t.follow.setChecked(False)

    w.set_theme("Dark")
    assert t.page == "duffing_page" and "Duffing" in t.browser.toPlainText()
    w.set_theme("Light")
    QTest.qWait(50)  # let the pages built here draw what they queued before teardown clears their plots
    w.close()
    assert not t.isVisible()  # it closes with the main window


def test_one_click_trials_set_up_their_pages(app):
    from PySide6.QtTest import QTest

    from vib_tutorial.course import coupling_trials, frf_trials, maths
    from vib_tutorial.course.cms_trials import TRIALS as CMS_TRIALS
    from vib_tutorial.course.sim_trials import TRIALS as SIM_TRIALS
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    for i, trial in enumerate(SIM_TRIALS):
        w.sim_page.trials.combo.setCurrentIndex(i + 1)
        if trial.predict is not None:  # asked first: answered, it runs
            w.sim_page.trials.answer(trial.predict.answer)
        assert w.sim_page.trials.note.text() == maths.markup(trial.note)
        if not trial.preset:
            assert w.sim_page.params.system().n == trial.n

    p = w.frf_page
    w.pages.setCurrentWidget(p)
    QTest.qWait(50)
    for i, trial in enumerate(frf_trials.TRIALS):
        p.trials.combo.setCurrentIndex(i + 1)
        if trial.predict is not None:  # asked first: answered, it runs
            p.trials.answer(trial.predict.answer)
        assert (p.output, p.inputs) == (trial.output, set(trial.inputs))
        assert [c.isChecked() for c in p.mode_checks] == [r + 1 not in trial.unticked for r in range(4)]
        assert np.allclose(w.sim_page.params.system().damping, trial.system().damping)

    p = w.coupling_page
    w.pages.setCurrentWidget(p)
    for trial in coupling_trials.TRIALS:
        pick_trial(p, trial.name)
        assert p.split == trial.split and p.a_mass.currentData() == trial.a_mass and p.system.n == trial.system().n

    p = w.cms_page
    w.pages.setCurrentWidget(p)
    for trial in CMS_TRIALS:
        pick_trial(p, trial.name)
        assert p.interfaces == list(trial.interfaces) and p.method.currentData() == trial.method
        assert p.tabs.currentIndex() == trial.tab
    p.time.reset()
    p.recovery.reset()

    p = w.test_page
    w.pages.setCurrentWidget(p)
    p.speed.setCurrentIndex(0)  # Instant
    pick_trial(p, p.trials.combo.names[0])  # a force at the node of mode 2
    for _ in range(400):
        if not p.running:
            break
        QTest.qWait(25)
    assert p.test_setup.input.currentIndex() == 2 and p.ident is not None and len(p.ident.modes) == 3
    w.close()


def test_make_app_themes(app):
    import pyqtgraph as pg

    from vib_tutorial.course.style import colors
    from vib_tutorial.gui import make_app, theming

    try:
        assert make_app("Light") is app
        assert app.palette().window().color().lightness() > 200
        assert pg.getConfigOption("background") == "#ffffff" and colors.name == "Light"
        make_app("Dark")
        assert app.palette().window().color().lightness() < 60
        assert pg.getConfigOption("background") == colors.background == "#1c1e21"
        # The offscreen platform reports no desktop scheme, so System means Light.
        make_app("System")
        assert colors.name == "Light" and theming.current_name() == "System"
    finally:
        theming.apply("Light")


def test_switch_themes_live(app, monkeypatch):
    import numpy as np
    import pyqtgraph as pg

    from vib_tutorial.course.style import THEMES, colors
    from vib_tutorial.gui import display_size, theming
    from vib_tutorial.gui.main_window import MainWindow

    monkeypatch.setattr(display_size, "projector_offer", lambda window, theme: None)  # its dialog, modal
    w = MainWindow()
    w.show()
    w.sim_page.force_panel.button.click()
    w.sim_page._sim_target = 0.5
    w.sim_page._tick()
    try:
        for name in THEMES:
            w.theme_combo.textActivated.emit(name)
            assert theming.saved_name() == name and colors.name == name
            # Plots, the animation and the curves pick up the theme.
            assert w.sim_page.chain.backgroundBrush().color().name() == colors.background
            assert w.sim_page.time_plot.x_plot.getAxis("left").pen().color().name() == colors.foreground
            assert w.sim_page.time_plot.x_curves[0].opts["pen"].color().name() == colors.mass[0]
            assert w.sim_page.chain._rects[0].brush().color().name() == colors.mass[0]
            assert w.sim_page.table.item(0, 0).foreground().color().name() == colors.mode[0]
            assert w.sim_page.energy.bars.grab().toImage().pixelColor(2, 2).name() == colors.background
            # Every page redraws in it when shown.
            for page in (w.frf_page, w.cms_page, w.coupling_page, w.test_page):
                w.pages.setCurrentWidget(page)
                app.processEvents()
            assert w.frf_page.grid.full[0][0].opts["pen"].color().name() == colors.strong
            assert w.cms_page.plots.frf.getAxis("bottom").textPen().color().name() == colors.foreground
            assert all(
                s.plot.getAxis("left").pen().color().name() == colors.foreground for s in w.cms_page.basis._slots
            )
            assert w.coupling_page.veering.plot.getAxis("left").pen().color().name() == colors.foreground
            while not w.test_page.acq.done:
                w.test_page._measure_some()
            assert (
                w.test_page.frf_view.measured[0].opts["pen"].color().name() == colors.mass[w.sim_page.sim.system.n - 1]
            )
            w.pages.setCurrentWidget(w.sim_page)
            w.sim_page._tick()
            assert np.isfinite(w.sim_page.sim.displacement).all()
            for view in w.findChildren(pg.GraphicsView):
                assert view.backgroundBrush().color().name() == colors.background
    finally:
        w.set_theme("Light")
        w.close()


def test_startup_skips_scipy_signal():
    """scipy.signal (and the scipy.stats it pulls in) costs ~0.9 s; only the modal test needs it. scipy.optimize
    ~90 ms, for one brentq on the first page (#409 P-16): the window and the course's first page load neither."""
    import subprocess
    import sys

    code = (
        "import sys; import vib_tutorial.gui.main_window; import vib_tutorial.gui.sdof; "
        "print([m for m in ('scipy.signal', 'scipy.stats', 'scipy.optimize') if m in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_record_startup(app, tmp_path):
    """The release builds' smoke test records the time to the first painted window."""
    import json

    from vib_tutorial.gui import record_startup
    from vib_tutorial.gui.main_window import MainWindow

    path = tmp_path / "startup.json"
    w = MainWindow()
    record_startup(w, str(path), launched_at=time.time() - 1.0)
    w.show()
    for _ in range(50):
        app.processEvents()
        if path.exists():
            break
        time.sleep(0.01)
    t = json.loads(path.read_text())
    assert 0 < t["window"] <= t["python"] and t["launch"] >= 1.0


@pytest.mark.parametrize(
    "name",
    [
        "sdof_page",
        "forcing_page",
        "isolation_page",
        "deriving_page",
        "rigid_body_page",
        "integration_page",
        "continuum_page",
        "fatigue_page",
        "pendulum_page",
        "bases_page",
        "state_page",
        "self_excited_page",
        "active_control_page",
        "gyroscope_page",
        "seismic_page",
        "acoustics_page",
        "fluid_page",
        "quarter_car_page",
        "mounts_page",
        "frame_page",
        "rotor_builder_page",
        "planning_page",
        "nonlinear_page",
        "variability_page",
        "diagnostics_page",
        "signals_page",
        "random_page",
    ],
)
def test_lesson_pages_trials_and_tabs(app, main_window, name):
    """Every one-click trial of the lesson pages loads, and every tab draws, in either theme."""
    w = main_window
    page = getattr(w, name)
    w.pages.setCurrentWidget(page)
    module = sys.modules[type(page).__module__]
    for i in range(len(module.TRIALS)):
        page.load_trial(i)
        app.processEvents()
        assert page.trials.note.text() == maths.markup(module.TRIALS[i].note)
    for i in range(page.tabs.count()):
        page.tabs.setCurrentIndex(i)
        app.processEvents()
    w.set_theme("Dark")
    app.processEvents()
    w.set_theme("Light")


def test_trial_combo_keeps_its_pick_and_picks_it_again(app):
    from vib_tutorial.gui.lesson import TrialCombo

    combo = TrialCombo(["First", "Second"])
    picked = []
    combo.picked.connect(picked.append)
    assert [combo.itemText(i) for i in range(combo.count())] == ["Pick one…", "1. First", "2. Second"]
    combo.setCurrentIndex(2)  # from code: no `activated` follows
    app.processEvents()
    assert picked == [1] and combo.currentIndex() == 2
    combo.activated.emit(2)  # the reader picks the shown one again
    assert picked == [1, 1]
    combo.setCurrentIndex(1)  # the reader picks another: a change, then its `activated`, in one call
    combo.activated.emit(1)
    assert picked == [1, 1, 0]


def test_run_button_reads_start_pause_resume(app):
    from PySide6 import QtGui

    from vib_tutorial.gui.lesson import RunButton

    b = RunButton()
    seen = []
    b.toggled.connect(seen.append)
    assert b.text() == "Start" and not b.running and not b.started
    b.click()
    assert b.text() == "Pause" and b.running and seen == [True]
    b.click()
    assert b.text() == "Resume" and not b.running and b.started and seen == [True, False]
    b.set_running(True)  # from code: no signal
    assert b.text() == "Pause" and seen == [True, False]
    b.rest()
    assert b.text() == "Start" and not b.started and seen == [True, False]
    assert [q.key().toString() for q in b.findChildren(QtGui.QShortcut)] == ["Space"]


def test_responses_wait_for_start_and_trials_start_them(app):
    """A page that simulates a response opens at rest, waiting for Start; a mode shape moves on its own; a trial
    starts the motion."""
    from vib_tutorial.gui import frame_builder
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    for page, button in (
        (w.duffing_page, "run_button"),
        (w.rotor_page, "run_button"),
        (w.gyroscope_page, "pause_button"),
        (w.torsional_page, "pause_button"),
    ):
        w.pages.setCurrentWidget(page)
        app.processEvents()
        assert not page.running and not page.loop.timer.isActive(), page
        assert getattr(page, button).text() == "Start", page
    p = w.continuum_page
    w.pages.setCurrentWidget(p)
    app.processEvents()
    assert not p.running and p.run_button.text() == "Start" and p.live.t == 0.0  # live: at rest until plucked

    p = w.gyroscope_page
    w.pages.setCurrentWidget(p)
    p.load_trial(0)
    assert p.running and p.loop.timer.isActive() and p.pause_button.text() == "Pause"
    p.reset()
    assert not p.running and p.sim.t == 0.0 and p.pause_button.text() == "Start"

    p = w.deriving_page
    w.pages.setCurrentWidget(p)
    app.processEvents()
    assert not p.running and p.run_button.text() == "Start" and p.live.t == 0.0  # live: at rest until plucked
    p.load_trial(0)
    assert p.running and p.loop.timer.isActive()

    p = w.mounts_page
    w.pages.setCurrentWidget(p)
    app.processEvents()
    assert not p.running and p.run_button.text() == "Start" and p.live.t == 0.0  # live: at rest until set going
    assert np.allclose(p.live.q, 0.0)
    p.load_trial(0)
    assert p.running and p.loop.timer.isActive()

    p = w.frame_page
    w.pages.setCurrentWidget(p)
    app.processEvents()
    assert not p.running and p.run_button.text() == "Start" and p.live.t == 0.0  # live: at rest until plucked
    p.load_trial(next(i for i, t in enumerate(frame_builder.TRIALS) if t.shake))
    assert p.running and p.loop.timer.isActive()
    w.close()


def test_space_switches_the_force_on(app):
    # The force button relabels itself, and setText resets a button's own shortcut: Space did nothing.
    from PySide6 import QtCore
    from PySide6.QtTest import QTest

    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    QTest.qWaitForWindowExposed(w)
    w.activateWindow()
    app.processEvents()
    assert not w.sim_page.force_panel.force.on
    QTest.keyClick(w, QtCore.Qt.Key.Key_Space)
    assert w.sim_page.force_panel.force.on
    w.close()


def test_notes_text_size_is_one_for_all_and_remembered(app):
    """Ctrl+= / - / 0 and Ctrl with the wheel size every notes view's text, equations and figures together."""
    from PySide6 import QtCore, QtGui
    from PySide6.QtTest import QTest

    from vib_tutorial.gui import notes_view, theming
    from vib_tutorial.gui.main_window import MainWindow
    from vib_tutorial.gui.notes_view import NotesBrowser

    w = MainWindow()
    w.show_page("sdof_page")
    w.show()
    tab = w.show_theory()
    t = w.open_theory_window()
    assert isinstance(tab, NotesBrowser)
    browsers = (tab, t.browser)
    usual = [b.text_px() for b in browsers]
    eq = next(k for k in re.findall(r'src="(eq:[^"]+)"', tab._html))
    Image = QtGui.QTextDocument.ResourceType.ImageResource

    def drawn(b: NotesBrowser, key: str) -> float:
        return b.loadResource(Image, QtCore.QUrl(key)).deviceIndependentSize().width()

    eq_usual, fig_usual = drawn(tab, eq), drawn(tab, "fig:oscillator")
    shortcuts = {s.key().toString(): s for s in w.findChildren(QtGui.QShortcut) if s.parent() is w}
    try:
        shortcuts["Ctrl+="].activated.emit()
        assert notes_view.zoom() == 1.1 and float(theming.settings().value(notes_view.ZOOM_SETTING)) == 1.1
        assert all(b.text_px() > px for b, px in zip(browsers, usual, strict=True)), "every view, both windows"
        assert drawn(tab, eq) > eq_usual and drawn(tab, "fig:oscillator") == pytest.approx(1.1 * fig_usual, rel=0.01)
        assert 'width="418"' in tab.toHtml(), "the notes' set figure widths too (380 px)"
        assert NotesBrowser("<p>new</p>").text_px() == tab.text_px(), "a view built later takes the size"
        QTest.keyClick(tab, QtCore.Qt.Key.Key_Minus, QtCore.Qt.KeyboardModifier.ControlModifier)
        assert notes_view.zoom() == 1.0 and tab.text_px() == usual[0]
        QTest.keyClick(
            tab,
            QtCore.Qt.Key.Key_Plus,
            QtCore.Qt.KeyboardModifier.ShiftModifier | QtCore.Qt.KeyboardModifier.ControlModifier,
        )
        assert notes_view.zoom() == 1.1, "Ctrl++ as typed, with Shift"
        notch = QtGui.QWheelEvent(
            QtCore.QPointF(5, 5),
            QtCore.QPointF(5, 5),
            QtCore.QPoint(),
            QtCore.QPoint(0, 60),
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.KeyboardModifier.ControlModifier,
            QtCore.Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        tab.wheelEvent(notch)
        assert notes_view.zoom() == 1.1, "half a notch: not yet"
        tab.wheelEvent(notch)
        assert notes_view.zoom() == 1.25
        notes_view.step_zoom(100)
        assert notes_view.zoom() == notes_view.ZOOMS[-1]
        shortcuts["Ctrl+0"].activated.emit()
        assert notes_view.zoom() == 1.0 and [b.text_px() for b in browsers] == usual
    finally:
        notes_view.set_zoom(1.0)


def test_pages_waiting_for_start_say_so_on_their_empty_plots(main_window):
    """Before Start, Duffing's strip chart and phase plane span what the run will need (not pyqtgraph's 0 to 1) and,
    like Gyroscope's tilt plot, say that Start runs it; the word goes once it runs (#409 U-22)."""
    from PySide6 import QtWidgets

    w = main_window
    w.resize(1280, 800)
    w.show_page("duffing_page")
    page = w.duffing_page
    QtWidgets.QApplication.processEvents()
    assert not page.running and all(h.isVisible() for h in page.start_hints)
    (x0, x1), (y0, y1) = page.strip.getPlotItem().vb.viewRange()
    reach = page._y_top / 1.15  # the response curve's peak
    assert (x0, x1) == pytest.approx((0.0, 20.0)) and y1 == pytest.approx(-y0) and y1 > reach
    (p0, p1), (v0, v1) = page.phase.getPlotItem().vb.viewRange()
    assert p0 < -reach < reach < p1 and v0 < -2 * math.pi * page.sim.drive.freq_hz * reach < v1
    page.run_button.click()
    page._tick(0.05)
    assert not any(h.isVisible() for h in page.start_hints)
    page.reset()
    assert all(h.isVisible() for h in page.start_hints)

    w.show_page("gyroscope_page")
    gyro = w.gyroscope_page
    QtWidgets.QApplication.processEvents()
    assert not gyro.running and gyro.start_hint.isVisible()
    gyro.pause_button.click()
    gyro._tick(0.05)
    assert not gyro.start_hint.isVisible()


def test_things_to_try_step_in_order(main_window):
    """◂ ▸ beside a page's Things to try, and Alt+PgUp / Alt+PgDown on the page showing, walk its trials in the
    notes' order: ▸ from the prompt is the first, and they stop at the ends."""
    from vib_tutorial.gui.lesson import TrialCombo, TrialSteps

    w = main_window
    for page in (w.sim_page, w.random_page):  # a combo of its own, and the Simulation page's
        w.pages.setCurrentWidget(page)
        combo = page.findChild(TrialCombo)
        steps = page.findChild(TrialSteps)
        assert steps is not None and steps.combo is combo and combo.chosen() is None
        assert steps.on.isEnabled() and not steps.back.isEnabled()
        w.previous_trial()  # nothing before the prompt
        assert combo.chosen() is None
        steps.on.click()
        assert combo.chosen() == 0 and not steps.back.isEnabled()
        w.next_trial()
        assert combo.chosen() == 1 and steps.back.isEnabled()
        for _ in range(len(combo.names) + 2):
            w.next_trial()
        assert combo.chosen() == len(combo.names) - 1 and not steps.on.isEnabled()  # stops at the last
        steps.back.click()
        assert combo.chosen() == len(combo.names) - 2
