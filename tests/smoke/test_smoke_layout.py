"""Headless smoke tests (#574 N3: `test_gui_smoke.py` split by course group): the layout: every page and its Theory fitting a 1280 px window, fonts, forms, flow layouts and tables."""

import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore  # noqa: E402


@pytest.fixture(autouse=True)
def _free_windows(app, free_windows):
    """Each test's windows torn down and freed after it (conftest's `free_windows`)."""


def test_window_fits_a_1280_px_screen(app, request):
    """No page holds the window wider than 1280 px or taller than 720, even with its widest controls showing."""
    from vib_tutorial.gui.main_window import MainWindow
    from vib_tutorial.view_models.simulation import Method

    request.addfinalizer(lambda font=app.font(): app.setFont(font))  # noqa: B008 (the font now, kept)
    _windows_font(app)
    w = MainWindow()
    for i in range(w.pages.count()):
        w.pages.setCurrentIndex(i)  # builds each page
    w.sim_page.method_combo.setCurrentIndex(
        list(Method).index(Method.STATE_SPACE)
    )  # the complex plane beside the shapes
    p = w.rotor_old_page
    p.loop.timer.stop()
    p.balancing.mode.setCurrentIndex(2)  # two planes on the shaft: two probes, five steps
    p.orbits.set_midspan_shown(True)  # four orbits
    app.processEvents()
    size = w.minimumSizeHint()
    assert size.width() <= 1280 and size.height() <= 720, (
        f"{size.width()} × {size.height()}\n"
        + _widest(w.pages, size.width() // 3)
        + "\n"
        + _tallest(w)
        + "\n"
        + _font_report(app)
    )
    names = [p.tabs.tabText(i) for i in range(p.tabs.count())]
    bar = p.tabs.tabBar()
    assert sum(bar.tabSizeHint(i).width() for i in range(bar.count())) < p.tabs.minimumSizeHint().width(), names
    w.close()


def test_every_theory_tab_fits_a_1280_px_window(app):
    """Every page's notes, shown in its Theory tab with the window 1280×800, need no sideways scroll: their
    figures and equations fit the narrowest tab (it differs by page, ~400 px), and where a wider font (macOS's,
    Ubuntu's) makes a table a few pixels wider, `lesson.TabRoom` gives the pane them."""
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.sim_page.loop.enabled = False
    w.resize(1280, 800)
    w.show()
    wide = []
    for i in range(w.pages.count()):
        w.pages.setCurrentIndex(i)  # builds each page
        browser = w.show_theory()
        assert browser is not None, w.pages.tabText(i)
        bar = browser.horizontalScrollBar()
        for _ in range(10):  # the notes lay out, then `lesson.TabRoom` widens the pane if they need it
            app.processEvents()
            if bar.maximum() == 0:
                break
        if bar.maximum() > 0:
            wide.append(f"{w.pages.tabText(i)}: {bar.maximum()} px too wide for its {browser.viewport().width()} px")
    w.close()
    assert not wide, "\n".join(wide)


def test_deriving_derivations_fit_a_1280_px_window(main_window, app):
    """The Equations and Two ways tabs' matrices sit two to a line: three side by side overflowed the tab at
    1280 px, and before that wrapped their numbers ("12 / 00" for 1200)."""
    from PySide6 import QtGui

    from vib_tutorial.gui import deriving

    def wrapped_cells(doc: QtGui.QTextDocument) -> list[str]:
        """The text of every table cell laid out on more than one line."""
        out = []
        for frame in doc.rootFrame().childFrames():
            stack = [frame]
            while stack:
                f = stack.pop()
                stack.extend(f.childFrames())
                if not isinstance(f, QtGui.QTextTable):
                    continue
                for r in range(f.rows()):
                    for c in range(f.columns()):
                        cell = f.cellAt(r, c)
                        block = cell.firstCursorPosition().block()
                        while block.isValid() and block.position() <= cell.lastCursorPosition().position():
                            if block.text().strip() and block.layout().lineCount() > 1:
                                out.append(block.text())
                            block = block.next()
        return out

    w = main_window
    w.resize(1280, 800)
    p = w.deriving_page
    w.pages.setCurrentWidget(p)
    bad = []
    for system in (deriving.DISC, deriving.PENDULUM):
        p.system.setCurrentIndex(system)
        for browser in (p.equations, p.two_ways):
            p.tabs.setCurrentWidget(browser)
            for _ in range(3):
                app.processEvents()
            where = f"{p.system.currentText()}, {p.tabs.tabText(p.tabs.currentIndex())}"
            if browser.horizontalScrollBar().maximum() > 0:
                bad.append(f"{where}: too wide")
            bad += [f"{where}: {text!r} wraps" for text in wrapped_cells(browser.document())]
    assert not bad, bad


def _windows_font(app) -> None:
    """Measure in Segoe UI 9 pt, as on a Windows desktop, where the offscreen platform has no fonts.

    It finds none on Windows and draws boxes ~1.8x as wide as the text, so every row of
    controls would measure far wider than the app's on screen. Qt keeps 96 logical dpi
    under Windows' display scaling (the scale goes in the pixel ratio), so 1280 here is
    1280 logical pixels there: a 1920 px screen at 150%.
    """
    from PySide6 import QtGui

    if QtGui.QFontInfo(app.font()).family() or sys.platform != "win32":
        return
    QtGui.QFontDatabase.addApplicationFont(
        os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "segoeui.ttf")
    )
    app.setFont(QtGui.QFont("Segoe UI", 9))


def _tallest(w) -> str:
    """The window's height, part by part, and the tallest pages' panes: what holds it taller than 720."""
    from PySide6 import QtWidgets

    from vib_tutorial.gui import present

    lines = [f"pages {w.pages.minimumSizeHint().height()}, run bar {w.run_bar.minimumSizeHint().height()}"]
    pages = sorted((w.pages.widget(i) for i in range(w.pages.count())), key=lambda p: -p.minimumSizeHint().height())
    for page in pages[:5]:
        panes = present.splitter(page)
        heights = (
            [panes.widget(i).minimumSizeHint().height() for i in range(panes.count())]  # type: ignore[union-attr]
            if isinstance(panes, QtWidgets.QSplitter)
            else []
        )
        lines.append(f"{type(page).__name__}: {page.minimumSizeHint().height()} (panes {heights})")
    return "\n".join(lines)


def _font_report(app) -> str:
    from PySide6 import QtGui

    font = app.font()
    screen = app.primaryScreen()
    sample = QtGui.QFontMetrics(font).horizontalAdvance("Number of masses:")
    return (
        f"font {font.family()!r} {font.pointSizeF()} pt / {font.pixelSize()} px, resolved "
        f"{QtGui.QFontInfo(font).family()!r}; screen dpi {screen.logicalDotsPerInch()} "
        f"(physical {screen.physicalDotsPerInch()}), ratio {screen.devicePixelRatio()}; "
        f"'Number of masses:' {sample} px; platform {app.platformName()}, style {app.style().name()}"
    )


def _least_width(widget) -> int:
    return max(widget.minimumSizeHint().width(), widget.minimumWidth())


def _widest(widget, floor: int, depth: int = 0) -> str:
    """What holds `widget` wide: each child at least `floor` px wide at its least, down the tree."""
    lines = []
    for child in widget.findChildren(QtWidgets.QWidget, options=QtCore.Qt.FindChildOption.FindDirectChildrenOnly):
        least = _least_width(child)
        if least >= floor and not child.isWindow():
            text = getattr(child, "text", None)
            label = f" {text()[:30]!r}" if callable(text) and isinstance(text(), str) else ""
            lines.append(f"{'  ' * depth}{type(child).__name__}{label}: {least} (hint {child.sizeHint().width()})")
            if depth < 12:
                lines.append(_widest(child, floor, depth + 1))
    return "\n".join(line for line in lines if line)


def test_flow_layout_wraps_when_narrow(app):
    from vib_tutorial.gui.layouts import FlowLayout, group

    holder = QtWidgets.QWidget()
    row = FlowLayout(holder)
    row.add(*(QtWidgets.QPushButton(f"Button number {i}") for i in range(3)), group("Label:", QtWidgets.QSpinBox()))
    items = [row.itemAt(i) for i in range(row.count())]
    widths = [i.sizeHint().width() for i in items]
    line = max(i.sizeHint().height() for i in items)
    assert row.minimumSize().width() == max(i.minimumSize().width() for i in items) < sum(widths)
    assert row.heightForWidth(row.sizeHint().width()) == line  # room for all: one line
    assert row.heightForWidth(max(widths)) > 3 * line  # room for one: one each
    holder.resize(max(widths), row.heightForWidth(max(widths)))
    row.setGeometry(holder.rect())
    assert all(i.geometry().right() <= holder.width() for i in items)
    assert len({i.geometry().y() for i in items}) == 4


def test_every_form_lets_its_fields_grow(app, main_window):
    # macOS keeps a form's fields at their size hint, and a combo that elides its items hints at a letter or two.
    from PySide6 import QtWidgets

    w = main_window
    for i in range(w.pages.count()):
        w.pages.setCurrentIndex(i)
        app.processEvents()
    forms = w.findChildren(QtWidgets.QFormLayout)
    assert forms
    grow = QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
    assert [
        f.parentWidget().objectName() or type(f.parentWidget()).__name__ for f in forms if f.fieldGrowthPolicy() != grow
    ] == []


def test_the_frame_builders_canvas_keeps_the_room_at_1280_px(main_window):
    """The Assembly tab's K matrix (~770 px wide) scrolls in its pane rather than widen it: `TabRoom` widens a pane
    for its notes only, and widening it for K left the canvas ~210 px wide (#409 U-11). Its modes table shows all
    its columns' names too (U-12)."""
    from PySide6 import QtWidgets

    w = main_window
    w.resize(1280, 800)
    w.show_page("frame_page")
    for _ in range(5):
        QtWidgets.QApplication.processEvents()
    page = w.frame_page
    assert page.tabs.currentIndex() == 0 and page.assembly_view.isVisible()
    assert page.canvas.width() >= 450 and page.canvas.height() >= 350
    assert page.assembly_view.horizontalScrollBar().maximum() > 0  # K scrolls instead
    header = page.table.horizontalHeader()
    names = [page.table.horizontalHeaderItem(c).text() for c in range(page.table.columnCount())]
    for c, text in enumerate(names):
        assert header.sectionSize(c) >= header.fontMetrics().horizontalAdvance(text) + 8, text


def test_the_theory_tabs_room_goes_back_when_it_hides(main_window):
    """`TabRoom` widens a page's right pane for its notes while they show, and gives the room back to the panes it
    came from when they hide: one visit to Signals' Theory took 120 px from its plots for good (#409 U-13). Once
    the reader has moved the splitter, it leaves their sizes alone."""
    from PySide6 import QtWidgets

    def settle():
        for _ in range(10):
            QtWidgets.QApplication.processEvents()

    w = main_window
    w.resize(1280, 800)
    w.show_page("frf_page")  # Signals', the page #409 U-13 met it on, has the room since U-17's narrower boxes
    page = w.frf_page
    splitter = page.findChild(QtWidgets.QSplitter)
    settle()
    before = splitter.sizes()
    w.show_theory()
    settle()
    assert splitter.sizes()[2] > before[2]  # the notes' figures need more than the pane had
    page.tabs.setCurrentIndex(0)
    settle()
    assert splitter.sizes() == before
    w.show_theory()
    settle()
    widened = splitter.sizes()
    splitter.splitterMoved.emit(widened[0] + widened[1], 2)  # as the reader's drag does
    page.tabs.setCurrentIndex(0)
    settle()
    assert splitter.sizes() == widened


def _columns_cut_short(table) -> list[str]:
    """The shown columns of `table` narrower than their widest cell or header (Qt cuts them short with …)."""
    header = table.horizontalHeader()
    return [
        table.horizontalHeaderItem(c).text()
        for c in range(header.count())
        if not header.isSectionHidden(c)
        and header.sectionSize(c) + 1 < max(table.sizeHintForColumn(c), header.sectionSizeHint(c))
    ]


def test_fit_columns_gives_each_its_contents_and_shares_the_rest(app):
    """`layouts.FitColumns`: Qt's `Stretch` split the width evenly, cutting the wide cells short (#409 U-12)."""
    from PySide6 import QtWidgets

    from vib_tutorial.gui.layouts import FitColumns

    table = QtWidgets.QTableWidget(2, 4)
    table.setHorizontalHeaderLabels(["Mode", "error", "not shown", "MAC"])
    for r in range(2):
        for c, text in enumerate(("1", "not in model", "x", "0.991")):
            table.setItem(r, c, QtWidgets.QTableWidgetItem(text))
    table.setColumnHidden(2, True)
    FitColumns(table)
    table.resize(400, 150)
    table.show()
    for _ in range(3):
        QtWidgets.QApplication.processEvents()
    header = table.horizontalHeader()
    shown = [header.sectionSize(c) for c in (0, 1, 3)]
    assert not _columns_cut_short(table)
    assert abs(sum(shown) - table.viewport().width()) <= 1  # the rest shared out: no gap at the right
    assert shown[1] > shown[0]  # "not in model" got its room
    table.resize(150, 150)  # too narrow for them all: they keep their contents' widths and the table scrolls
    for _ in range(3):
        QtWidgets.QApplication.processEvents()
    assert not _columns_cut_short(table) and table.horizontalScrollBar().maximum() > 0
    table.setItem(0, 0, QtWidgets.QTableWidgetItem("a much longer cell"))  # new cells: fitted again
    for _ in range(3):
        QtWidgets.QApplication.processEvents()
    assert not _columns_cut_short(table)
    table.close()


def test_no_table_splits_its_width_evenly():
    """Every table's columns are a `FitColumns`, not Qt's `Stretch` (#409 U-12)."""
    import pathlib

    gui = pathlib.Path(__file__).parents[2] / "src" / "vib_tutorial" / "gui"
    assert [p.name for p in sorted(gui.glob("*.py")) if "ResizeMode.Stretch" in p.read_text(encoding="utf-8")] == []


def test_the_oma_and_cms_tables_show_their_cells_whole_at_1280_px(main_window):
    """OMA's results (shared with the modal test and model updating) cut "+0.06%" to "+0.0…", and CMS's comparison
    cut "not in model" (#409 U-12)."""
    from PySide6 import QtWidgets

    w = main_window
    w.resize(1280, 800)
    for name, table in (("oma_page", lambda p: p.results.table), ("cms_page", lambda p: p.table)):
        w.show_page(name)
        for _ in range(5):
            QtWidgets.QApplication.processEvents()
        shown = table(getattr(w, name))
        assert shown.isVisible() and shown.rowCount() > 0, name
        assert not _columns_cut_short(shown), name


def test_every_pages_tabs_fit_a_1280_px_window_without_scroll_arrows(main_window):
    """At 1280×800 each page's tab bars show every tab's name: a page whose tabs need it gives its right pane
    `lesson.TAB_ROOM`, and `lesson.TabRoom` widens it further where the font is wider (macOS's, Ubuntu's). And no
    column of controls is narrower than its controls (a splitter that kept a stale minimum clipped them)."""
    from PySide6 import QtWidgets

    from vib_tutorial.gui.layouts import ColumnScroll
    from vib_tutorial.gui.main_window import PAGE_GROUPS

    w = main_window
    w.resize(1280, 800)
    over, clipped = [], []
    for _, pages in PAGE_GROUPS:
        for name, _ in pages:
            w.show_page(name)
            QtWidgets.QApplication.processEvents()
            page = w.pages.currentWidget()
            for tabs in page.findChildren(QtWidgets.QTabWidget):
                if tabs.isVisible():
                    bar = tabs.tabBar()
                    need = sum(bar.tabSizeHint(i).width() for i in range(bar.count()) if bar.isTabVisible(i))
                    if need > tabs.width() + 1:
                        over.append((name, need, tabs.width()))
            QtWidgets.QApplication.processEvents()  # a column's new minimum reaches its splitter a pass later
            for column in page.findChildren(ColumnScroll):
                if column.isVisible() and column.width() < column.minimumSizeHint().width():
                    clipped.append((name, column.width(), column.minimumSizeHint().width()))
    assert not over
    assert not clipped
