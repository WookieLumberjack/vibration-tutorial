"""Work too slow for a control's change, done off the GUI thread: debounced, and only the latest result drawn.

A page whose control change works out something slow (a stepped sine by harmonic balance, a long record) holds
the window still while it does: the spin box doesn't step, the window doesn't repaint. A `Recompute` instead
runs it on a worker thread:

- `request(job)` waits `delay_ms` for the reader to stop turning the box (each new request restarts the wait),
  then runs `job()` on the worker. `job` is built on the GUI thread from the controls' values and the page's
  plain data (a frozen `ChainSystem`, arrays it no longer changes), and touches no widget: it's a pure function,
  the same work a view model does.
- When it's done, `done(result)` runs on the GUI thread, unless a newer request came in meanwhile: then that
  one runs, and the stale result is dropped (latest wins), so a page never draws an answer to old settings.
- `now(job)` runs it at once, on the GUI thread, and drops anything pending: for a trial, Defaults or a new
  chain, where the reader asked for a whole new setup and waits for it (and tests read the page right after).
- `wait()` processes events until nothing is pending (tests).

An exception in `job` is raised again in `done`'s place on the GUI thread, where the tests see it.

A job that runs long checks `core.worker.check()` at each step: a newer request, `now`, or `stop_all` (the app
quitting) asks the running job to stop, and it stops at its next check rather than running on. Python waits for
the worker at exit, so a job that can't stop would hold the app open (#705, note 12). Given `progress`, a job's
`core.worker.report(event)` calls reach it on the GUI thread, the running job's only (#705, note 7).

Busy a while (`BUSY_MS`: from the request, through the debounce and the job), it's `updating`, and the run bar says
"Updating…" while the page showing has one so (`updating_under`): the page shows its last result meanwhile, for up
to a second (#409 U-24).

Working on it: the page keeps the drawing; a `Recompute` only moves a pure function off the thread. The job
holds the GIL while it runs Python, so the window stays responsive but not idle: keep jobs to a second or so.
`tests/test_recompute.py` checks the debounce, latest-wins and the exception; the Nonlinearity page's sweep is
the first user (#316 D2). Use one for a control's work over ~100 ms, not a page's own QTimer, which only
debounces and still holds the window while the work runs (#409 P-14: Shock and Model updating moved off theirs).
Users: Nonlinearity's sweeps, Random vibration, OMA, Vibro-acoustics' slice of sound, Variability,
the Rotor builder's sweeps, Fluid–structure's plate, Model updating.
"""

from __future__ import annotations

import threading
import time
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from PySide6 import QtCore, QtWidgets
from shiboken6 import isValid

from ..core import worker

_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recompute")
BUSY_MS = 150  # busy this long, the run bar says it's updating
_ALL: weakref.WeakSet[Recompute] = weakref.WeakSet()  # every one made, for `updating_under`


class _Stale:
    """A job stopped before it finished: nothing to deliver."""


class _Failed:
    def __init__(self, error: BaseException) -> None:
        self.error = error


class Recompute(QtCore.QObject):
    _finished = QtCore.Signal(object)  # (generation, result), from the worker: queued to the GUI thread
    _reported = QtCore.Signal(object)  # (generation, event), from the worker: what the job reports as it goes

    def __init__(
        self,
        done: Callable[[Any], None],
        parent: QtCore.QObject,
        delay_ms: int = 80,
        progress: Callable[[Any], None] | None = None,
    ) -> None:
        super().__init__(parent)
        # Not held strongly: `done` is the page's method, and the page owns this object.
        self._done = weakref.WeakMethod(done) if hasattr(done, "__self__") else (lambda: done)
        self._progress = (
            None if progress is None else weakref.WeakMethod(progress) if hasattr(progress, "__self__") else (
                lambda: progress)
        )  # fmt: skip
        self._reported.connect(self._on_reported)
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(delay_ms)
        self._timer.timeout.connect(self._start)
        self._finished.connect(self._on_finished)
        self._job: Callable[[], Any] | None = None
        self._generation = 0
        self._running = False
        self._since: float | None = None  # when it last became busy (monotonic s)
        self._stop: threading.Event | None = None  # the running job's: set, it stops at its next check
        _ALL.add(self)

    def request(self, job: Callable[[], Any]) -> None:
        if not self.busy:
            self._since = time.monotonic()
        self._job = job
        self._generation += 1
        self.stop()  # the running job is stale: stop it, and the new one starts sooner
        self._timer.start()

    def now(self, job: Callable[[], Any]) -> None:
        self._timer.stop()
        self._job = None
        self._generation += 1  # whatever is running is stale now
        self.stop()
        if not self._running:
            self._since = None
        self._deliver(job())

    @property
    def busy(self) -> bool:
        return self._running or self._job is not None

    @property
    def updating(self) -> bool:
        """Busy for `BUSY_MS` or more: the page has shown its last result that long."""
        return self.busy and self._since is not None and time.monotonic() - self._since >= BUSY_MS / 1000

    def wait(self, timeout: float = 30.0) -> None:
        end = time.monotonic() + timeout
        while self.busy and time.monotonic() < end:
            QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 20)
            time.sleep(0.002)
        if self.busy:
            raise TimeoutError("a Recompute job didn't finish")

    def stop(self) -> None:
        """Ask the running job, if any, to stop at its next `worker.check()`."""
        if self._stop is not None:
            self._stop.set()

    def _start(self) -> None:
        if self._running or self._job is None:
            return  # the job in hand starts when the running one finishes
        job, self._job = self._job, None
        self._running = True
        self._stop = threading.Event()
        _POOL.submit(self._run, job, self._generation, self._stop)

    def _run(self, job: Callable[[], Any], generation: int, stop: threading.Event) -> None:
        def sink(event: Any) -> None:
            try:
                self._reported.emit((generation, event))
            except RuntimeError:  # the page went while the job ran
                pass

        try:
            with worker.watching(stop), worker.reporting(sink):
                result: Any = job()
        except worker.StoppedError:
            result = _Stale()
        except BaseException as error:  # handed to the GUI thread to raise there
            result = _Failed(error)
        try:
            self._finished.emit((generation, result))
        except RuntimeError:  # the page went while the job ran
            pass

    def _on_finished(self, payload: tuple[int, Any]) -> None:
        self._running = False
        if self._job is None:
            self._since = None
        generation, result = payload
        if generation == self._generation and self._job is None and not isinstance(result, _Stale):
            self._deliver(result)
        elif self._job is not None and not self._timer.isActive():
            self._start()  # a newer request waited for this one

    def _on_reported(self, payload: tuple[int, Any]) -> None:
        generation, event = payload
        if generation != self._generation or self._progress is None:
            return  # a stale job's
        if (progress := self._progress()) is not None:
            progress(event)

    def _deliver(self, result: Any) -> None:
        if isinstance(result, _Failed):
            raise result.error
        if (done := self._done()) is not None:
            done(result)


def stop_all() -> None:
    """Ask every running job to stop (the app quitting: Python waits for the worker at exit)."""
    for r in list(_ALL):
        if isValid(r):
            r.stop()


def updating_under(widget: QtCore.QObject) -> bool:
    """Whether a `Recompute` of `widget`'s (its child, at any depth) is `updating`."""
    for r in list(_ALL):
        if isValid(r) and r.updating:  # a page's freed in a test before Python lets go of it
            parent = r.parent()
            while parent is not None:
                if parent is widget:
                    return True
                parent = parent.parent()
    return False
