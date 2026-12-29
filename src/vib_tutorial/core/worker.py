"""Long work reporting how it's going: what the swept fit is doing, step by step (#705 note 7).

- `reporting(sink)`: the work run inside it hands what it's doing to `sink` (a callable), through `report`.
- `report(event)`: passes `event` (plain data the work defines) to the sink of the work on this thread; nothing
  outside any `reporting`.

The Python app ran the fit on a worker it could stop (`watching` and `check`, retired with it, #950 D4); the app
runs its own fit on `jobs::Worker`. The golden fixtures (`tests/golden.py`) record the fit's steps through
`reporting`, and the swept fit's tests (`tests/test_rotor_swept_fit.py`) read them.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

_local = threading.local()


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
