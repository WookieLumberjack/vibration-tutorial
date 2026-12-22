"""Long work on a worker thread: stopped from outside, and reporting how it's going.

A fit that takes seconds or minutes (the swept fit over a wide band) runs on `gui.recompute`'s worker. Asked
for something newer, or the app quitting, it should stop at its next step rather than run on: Python waits for
the worker at exit, so a job that can't stop holds the app open (#705's walkthrough, note 12). And the reader
waiting on it should see what it's doing, not "Updating…" (note 7).

- `watching(event)`: the work run inside it may be stopped by setting `event` (a `threading.Event`). The worker
  wraps each job in one; the event belongs to that job.
- `check()`: raises `StoppedError` if the work running on this thread has been asked to stop; does nothing
  otherwise (outside any `watching`, as on the GUI thread or in a test, it never stops). Call it at each step of a
  long loop: often enough to stop within a fraction of a second, not so often it shows in a profile.
- `reporting(sink)`: the work run inside it hands what it's doing to `sink` (a callable), through `report`.
- `report(event)`: passes `event` (plain data the work defines) to the sink of the work on this thread; nothing
  outside any `reporting`. The worker's sink sends it to the GUI thread, where the page words and draws it.

Working on it: Qt-free (a `core` module), so the course's work can stop and report without knowing who runs it.
`tests/test_recompute.py` checks a job stops when a newer one comes or `stop_all` is called, and that its reports
arrive on the GUI thread.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

_local = threading.local()


class StoppedError(Exception):
    """The work was asked to stop before it finished."""


@contextmanager
def watching(event: threading.Event) -> Iterator[None]:
    previous = getattr(_local, "event", None)
    _local.event = event
    try:
        yield
    finally:
        _local.event = previous


def check() -> None:
    event = getattr(_local, "event", None)
    if event is not None and event.is_set():
        raise StoppedError


@contextmanager
def reporting(sink: Callable[[Any], None]) -> Iterator[None]:
    previous = getattr(_local, "sink", None)
    _local.sink = sink
    try:
        yield
    finally:
        _local.sink = previous


def report(event: Any) -> None:
    sink = getattr(_local, "sink", None)
    if sink is not None:
        sink(event)
