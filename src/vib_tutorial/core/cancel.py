"""Stopping long work from outside: a job running on a worker thread checks whether it's been asked to stop.

A fit that takes seconds or minutes (the swept fit over a wide band) runs on `gui.recompute`'s worker. Asked
for something newer, or the app quitting, it should stop at its next step rather than run on: Python waits for
the worker at exit, so a job that can't stop holds the app open (#705's walkthrough, note 12).

- `watching(event)`: the work run inside it may be stopped by setting `event` (a `threading.Event`). The worker
  wraps each job in one; the event belongs to that job.
- `check()`: raises `StoppedError` if the work running on this thread has been asked to stop; does nothing otherwise
  (outside any `watching`, as on the GUI thread or in a test, it never stops). Call it at each step of a long
  loop: often enough to stop within a fraction of a second, not so often it shows in a profile.

Working on it: Qt-free (a `core` module), so the course's work can check it without knowing who runs it.
`tests/test_recompute.py` checks a job stops when a newer one comes or `stop_all` is called.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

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
