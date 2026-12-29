"""#478's readiness checks (page standard item 9): what a page rebuilt to the standard must keep to, so a front end
other than Qt (a Rust UI, WebAssembly) could take it over. A page joins with a module in `tests/readiness/`
(`<page>.py`, its `ready()` returning its `Ready` entry, `tests/ready.py`), gathered here in the course's order.

- **Its state, trials and problems are plain data:** its state type (its trial dataclass) survives a JSON round
  trip (`core/plain.py`), as do its trials and each practice problem's question over a few seeds, with its
  `setup` and `design` as the state they set up (the page's own `load_setup`'s). A problem's `make` and a spec's
  `goal` are code, found again by the problem's key.
- **Its view model returns plain data:** each panel's function, on the page's opening state and each trial,
  returns only numbers, strings, numeric arrays and dataclasses of them (`plain.impure`): no Qt, no pyqtgraph,
  colors as theme roles' names.
- **Its notes need no Qt**: `notes_pages.page_html` gathers them in a fresh interpreter without loading Qt (so they
  live in a Qt-free module, not the page's widget's), every ready page's and the glossary's. The static export
  itself is `native/notes`' (its own tests).
"""

from __future__ import annotations

import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ready import Ready

from vib_tutorial.core.plain import from_plain, impure, to_plain
from vib_tutorial.core.practice import Question
from vib_tutorial.course import links

SEEDS = range(5)


def _gathered() -> dict[str, Ready]:
    """Each `tests/readiness/` module's entry, by page, in the course's order."""
    entries = []
    for path in sorted((Path(__file__).parent / "readiness").glob("*.py")):
        spec = importlib.util.spec_from_file_location(f"readiness_{path.stem}", path)
        assert spec is not None and spec.loader is not None, path
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        entries.append(module.ready())
    order = links.order()
    return {r.page: r for r in sorted(entries, key=lambda r: order.index(r.page))}


READY = _gathered()


def _through_json(obj: Any) -> Any:
    return from_plain(type(obj), json.loads(json.dumps(to_plain(obj))))


def _states(ready: Ready) -> list:
    return [ready.state(), *ready.trials()]


@pytest.mark.parametrize("page", READY)
def test_a_ready_pages_state_and_trials_survive_json(page):
    for state in _states(READY[page]):
        assert _through_json(state) == state, getattr(state, "name", state)


@pytest.mark.parametrize("page", READY)
def test_a_ready_pages_problems_survive_json(page):
    ready = READY[page]
    problems = ready.problems()
    assert problems, f"{page} has no practice problems to check"
    for problem in problems:
        for seed in SEEDS:
            q = problem.make(np.random.default_rng(seed))
            data = replace(q, goal=None, setup=None, design=None)  # the goal is code; the setups are states
            assert from_plain(Question, json.loads(json.dumps(to_plain(data)))) == data, problem.key
            for setup in (q.setup, q.design):
                if setup is not None:
                    state = ready.from_setup(setup)
                    assert _through_json(state) == state, problem.key


@pytest.mark.parametrize(  # a state a test, so the workers share a page's (a run each on some: #689 item 20)
    ("page", "k"), [(page, k) for page in READY for k in range(len(_states(READY[page])))]
)
def test_a_ready_pages_view_model_returns_plain_data(page, k):
    ready = READY[page]
    state = _states(ready)[k]
    for view in ready.views(state):
        assert impure(view) == [], (page, getattr(state, "name", ""), type(view).__name__)
