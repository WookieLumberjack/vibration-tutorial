"""Test-wide setup, run before any test module imports NumPy."""

import atexit
import gc
import os
import re
import shutil
import sys
import tempfile
import traceback
import weakref

import pytest

from vib_tutorial import ONE_THREAD

# BLAS on one thread, as the app runs it (vib_tutorial.main): the matrices are small, and
# OpenBLAS's pool makes their solves several times slower (worst on Windows CI).
for name in ONE_THREAD:
    os.environ.setdefault(name, "1")


def _temporary(prefix: str) -> str:
    """A new temporary directory, removed when the process exits (left behind, each run's ~11 MB of typeset
    equations piled up until they filled a tmpfs /tmp)."""
    path = tempfile.mkdtemp(prefix=prefix)
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


# The app's settings (theme, playback speed, solved problems) in a directory of this process's own, not the user's:
# set in every process that imports this, so each xdist worker has its own (on Windows the app's native store is
# the registry, which all the workers shared, and QSettings.setPath doesn't reach it).
os.environ["VIB_SETTINGS"] = _temporary("vib-settings-")
os.environ["VIB_CACHE"] = _temporary("vib-cache-")  # typeset equations (maths.cache_dir), not the user's

# Frame loops start held still (`gui/frame_loop.py`): a test that wants a page's frames turns its loop on.
os.environ["VIB_FRAME_LOOPS"] = "0"

WARN_SHARE = 0.8  # warn when a worker's peak address space passes this share of `ulimit -v`


@pytest.fixture(scope="session")
def app():
    """The QApplication, offscreen (one for the whole run; a GUI module's tests ask for it by name)."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def main_window(request):
    """A main window, shown, its frame loops held still (as every loop is under the tests), for the tests that only build, read or set up pages: each
    page is built as the test asks for it. Freed after the test, as every GUI test's windows are (`free_windows`)."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from vib_tutorial.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    yield w
    w.close()
    del w
    request.node.funcargs.pop("main_window", None)  # pytest keeps it there until after `free_windows` checks


@pytest.fixture(autouse=True)
def _forget_progress():
    """After every test, forget the trials tried, predictions answered and problems solved it recorded, once Qt's
    progress module is loaded (`free_windows` does it for the GUI tests; this catches the others that record
    them). Kept, a later test in the worker read them: the Single oscillator's notes, built with Qt loaded, show
    the course map's progress (`test_links`' forward links found "2 of 8 tried", #574 N3)."""
    yield
    progress = sys.modules.get("vib_tutorial.gui.progress")
    if progress is not None:
        progress.reset()


@pytest.fixture(autouse=True)
def _free_gui_windows(request):
    """`free_windows` for every test with a QApplication (one that uses `app` or `main_window`, itself or through a
    module's page fixture), set up first so it checks last: each GUI module once had its own autouse copy."""
    if {"app", "main_window"} & set(request.fixturenames):
        request.getfixturevalue("free_windows")


@pytest.fixture
def free_windows(request):
    """Tear down the windows a test built and check they're freed: `_free_gui_windows` uses it for every GUI test.

    `close_graphics` clears their plots and blocks their signals, and once the test has dropped them `gc` frees
    them (their pages' own cycles need it). One still alive after that is held by something that lives on: a
    lambda or closure over `self` connected to a signal of the window's own (`gui/weak.py`). Not checked after
    a failed test, whose traceback still holds its window: that window's C++ side is deleted here instead. Left
    to `gc`, it was freed whenever a later test's allocations ran a collection, in the middle of that test, and
    `QApplication::notify` segfaulted in its destructor (#574 N3: a failed keyboard test, then a crash in
    `test_trial_redraws`, every run once the test files were split; #409 S-14's crash, likely the same).

    It fails a test that leaves a mouse button pressed (a synthetic press with no release), too: Qt keeps the
    button down for every later test in the worker, and `transport`'s focus watch then took a Tab to a check box
    for a click (#574 N3: `test_drag`'s canvas test, then `test_transport`'s keyboard test, in one worker).

    It fails a test in which a slot raised, too: Qt only prints the exception, and `sys.last_exc` keeps it,
    with the frames that hold the window.

    And it forgets what the test tried, answered and solved (`progress.reset`): the course map counts them, so
    a later test in the worker would read another's progress in the first page's notes."""
    from PySide6 import QtCore, QtGui, QtWidgets

    from vib_tutorial.gui import progress

    _forget_exception()
    before = set(QtWidgets.QApplication.topLevelWidgets())
    yield
    progress.reset()
    raised = _forget_exception()  # as text: the exception itself holds the frames, and so the window
    refs = _close_new(before)
    del before
    gc.collect()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    gc.collect()
    report = getattr(request.node, "rep_call", None)
    passed = report is not None and report.passed
    if not passed:  # its traceback holds its windows, so `gc` would free them later, mid-test (see the docstring)
        _delete_now([ref() for _, ref in refs])
    held = QtGui.QGuiApplication.mouseButtons()
    if held != QtCore.Qt.MouseButton.NoButton:
        _release(held)  # for the tests after this one
    if passed:
        assert raised is None, f"a slot raised during the test:\n{raised}"
        alive = [name for name, ref in refs if ref() is not None]
        assert not alive, f"windows still alive after the test: {alive} (see gui/weak.py)"
        assert held == QtCore.Qt.MouseButton.NoButton, f"a mouse button pressed and never released: {held}"


def _release(held) -> None:
    """Release the mouse buttons a test left pressed, over a window of its own."""
    from PySide6 import QtCore, QtTest, QtWidgets

    w = QtWidgets.QWidget()
    w.show()
    for button in (
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.MouseButton.RightButton,
        QtCore.Qt.MouseButton.MiddleButton,
    ):
        if held & button:
            QtTest.QTest.mouseRelease(w, button)
    w.close()
    _delete_now([w])


def _delete_now(windows: list) -> None:
    """Delete still-alive windows' C++ objects now, while the app is between tests."""
    from PySide6 import QtCore
    from shiboken6 import isValid

    for w in windows:
        if w is not None and isValid(w):
            w.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def _forget_exception() -> str | None:
    """Clear the exception a slot last raised (Qt prints it, and Python keeps it); its traceback, if one did."""
    exc = getattr(sys, "last_exc", None)
    text = "".join(traceback.format_exception(exc)) if exc is not None else None
    for name in ("last_exc", "last_type", "last_value", "last_traceback"):
        if hasattr(sys, name):
            delattr(sys, name)
    return text


def _close_new(before) -> list[tuple[str, weakref.ref]]:
    """`close_graphics` on each top-level widget not in `before`; weak references to the app's own (not
    pyqtgraph's menus, or a test's plain widgets). A function of its own, so no local holds one on."""
    from PySide6 import QtWidgets
    from shiboken6 import isValid

    from vib_tutorial.gui import close_graphics

    refs = []
    for w in QtWidgets.QApplication.topLevelWidgets():
        if w not in before and isValid(w):
            close_graphics(w)
            if type(w).__module__.startswith("vib_tutorial."):
                refs.append((type(w).__name__, weakref.ref(w)))
    return refs


# ------------------------------------------------------------------ core and GUI tests
# A test that builds a QApplication is marked `gui`, by the fixtures that make one or by hand, so that
# `-m "not gui"` is a quick loop (the math, the notes, the trials' numbers) and `-m gui` the rest.
GUI_FIXTURES = {"app", "main_window", "free_windows"}
_RAN_GUI = False  # once a GUI test has run in this process, its QApplication stays


def pytest_collection_modifyitems(items):
    for item in items:
        if GUI_FIXTURES & set(getattr(item, "fixturenames", ())):
            item.add_marker(pytest.mark.gui)


def pytest_runtest_setup(item):
    global _RAN_GUI
    _RAN_GUI = _RAN_GUI or item.get_closest_marker("gui") is not None


def pytest_runtest_teardown(item):
    """Fail a test not marked `gui` that built a QApplication: `-m "not gui"` would run it."""
    if _RAN_GUI or "PySide6.QtCore" not in sys.modules:
        return
    from PySide6 import QtCore

    if QtCore.QCoreApplication.instance() is not None:
        pytest.fail(f"{item.nodeid} built a QApplication: mark it `gui` or use a GUI fixture", pytrace=False)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    report = yield
    setattr(item, f"rep_{report.when}", report)  # for free_windows: was the test itself passed?
    return report


# ------------------------------------------------------------------ the margin
# Each worker's peak address space, in the run's summary: a worker that reaches `ulimit -v` fails with a
# MemoryError or a segfault rather than a message, and windows that stop being freed would add up. Beside it,
# the peak resident memory (VmHWM): the address space counts what glibc's per-thread arenas and Qt reserve
# without touching, so it runs well ahead of the memory a worker really holds (#689 item 4).


def _peak_mb(field: str = "VmPeak") -> float | None:
    """This process's peak address space (VmPeak) or resident memory (VmHWM), MB; None where there's no /proc."""
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            found = re.search(rf"{field}:\s+(\d+) kB", f.read())
    except OSError:
        return None
    return int(found.group(1)) / 1024 if found else None


def _limit_mb() -> float | None:
    """`ulimit -v` in MB, or None (unlimited, or Windows: no `resource` module)."""
    try:
        import resource
    except ImportError:
        return None
    soft = resource.getrlimit(resource.RLIMIT_AS)[0]
    return None if soft == resource.RLIM_INFINITY else soft / 2**20


_PEAKS: dict[str, float] = {}
_RESIDENT: dict[str, float] = {}


def pytest_sessionfinish(session):
    output = getattr(session.config, "workeroutput", None)
    if output is not None:  # a worker: its peak goes back to the controller
        output["peak_mb"] = _peak_mb()
        output["resident_mb"] = _peak_mb("VmHWM")


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    output = getattr(node, "workeroutput", {})
    if peak := output.get("peak_mb"):
        _PEAKS[node.gateway.id] = peak
    if resident := output.get("resident_mb"):
        _RESIDENT[node.gateway.id] = resident


def pytest_terminal_summary(terminalreporter, config):
    if hasattr(config, "workerinput"):
        return
    peaks, resident = dict(_PEAKS), dict(_RESIDENT)
    if not peaks and (own := _peak_mb()):  # no workers: this process ran them all
        peaks["main"] = own
        resident["main"] = _peak_mb("VmHWM") or 0.0
    if not peaks:
        return
    limit = _limit_mb()
    text = ", ".join(
        f"{name} {mb / 1024:.1f} GB" + (f" ({resident[name] / 1024:.1f} resident)" if resident.get(name) else "")
        for name, mb in sorted(peaks.items())
    )
    terminalreporter.write_sep("-", "peak address space (and resident memory) per worker")
    terminalreporter.write_line(text + (f" (ulimit -v {limit / 1024:.1f} GB)" if limit else ""))
    if limit:
        for name, mb in sorted(peaks.items()):
            if mb > WARN_SHARE * limit:
                terminalreporter.write_line(
                    f"WARNING: {name} reached {100 * mb / limit:.0f} % of ulimit -v: are the GUI tests' windows "
                    "still freed? (see CLAUDE.md)",
                    yellow=True,
                    bold=True,
                )
