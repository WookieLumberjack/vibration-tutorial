"""A page's readiness entry (#478 item 9): what `tests/test_readiness.py` checks it with. Each ready page gives
one, `ready()` in `tests/readiness/<page>.py`."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Ready:
    page: str  # its attribute in links.COURSE
    state: Callable[[], Any]  # the page's opening state (as its Defaults puts it back)
    from_setup: Callable[[dict], Any]  # a problem's setup as the state it sets up (the page's load_setup's)
    views: Callable[[Any], Iterable[Any]]  # each panel's view of a state
    trials: Callable[[], tuple] = tuple  # its Things to try, as states
    problems: Callable[[], tuple] = tuple
    qt_free_notes: bool = False
