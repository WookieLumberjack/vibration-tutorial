"""The spike pages' golden fixtures (#689 item 8; `tests/golden.py` says what each holds and how it's compared):
the Python still works out what `tests/golden/*.json` keeps, which the Rust port checks itself against.

`VIB_WRITE_GOLDEN=1` writes them again instead (after a change that moves the numbers on purpose).
"""

from __future__ import annotations

import json
import os
import sys

import pytest
from golden import (
    FIXTURES,
    FLOORS,
    GOLDEN,
    LINUX_ONLY,
    LOOSE,
    RTOL,
    compare,
    machine,
    rust_owned,
    trial_notes,
    without_trial_notes,
)


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_the_python_still_matches_its_golden_fixture(name):
    if name in LINUX_ONLY and not sys.platform.startswith("linux") and os.environ.get("VIB_WRITE_GOLDEN") != "1":
        pytest.skip(f"compared on Linux only: {LINUX_ONLY[name]}")
    path = GOLDEN / f"{name}.json"
    if path.exists() and rust_owned(json.loads(path.read_text(encoding="utf-8"))):
        pytest.skip("blessed by the Rust: its model moved on purpose, and the Rust owns the fixture")
    built = without_trial_notes(json.loads(json.dumps(FIXTURES[name](), allow_nan=False)), trial_notes())
    if os.environ.get("VIB_WRITE_GOLDEN") == "1":
        GOLDEN.mkdir(exist_ok=True)
        written = {"written": machine(), **built} if isinstance(built, dict) else built
        path.write_text(json.dumps(written, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    kept = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(kept, dict):
        kept.pop("written", None)
    differences = compare(built, kept, floors=FLOORS.get(name), rtol=LOOSE.get(name, RTOL))
    assert not differences, "\n".join(differences[:20])


def test_a_fixture_says_who_wrote_it_and_a_blessed_one_is_the_rusts():
    m = machine()
    assert m["by"] == "python" and m["os"] in ("linux", "macos", "windows") and m["arch"]
    assert rust_owned({"written": {"by": "rust"}, "cases": {}})
    assert not rust_owned({"written": m}) and not rust_owned({"cases": {}}) and not rust_owned([1])


def test_a_fixture_leaves_the_trials_notes_out():
    notes = trial_notes()
    assert len(notes) > 300, "every page's trials"
    note = next(iter(notes))
    data = {"state": {"name": "A trial", "note": note}, "views": [{"note": "a view's own note"}]}
    assert without_trial_notes(data, notes) == {"state": {"name": "A trial"}, "views": [{"note": "a view's own note"}]}


def test_compare_holds_to_the_tolerances():
    assert compare([1.0, 2.0], [1.0, 2.0 + 1e-7]) == []
    assert compare([1.0, 2.0], [1.0, 2.1]) != []
    assert compare(["nan", 1.0], ["nan", 1.0]) == [] and compare(["inf"], ["-inf"]) != []
    assert compare({"a": "text"}, {"a": "text!"}) != [] and compare({"a": 1}, {"b": 1}) != []
    modes = {
        "freq_hz": [1.0, 1.0, 2.0],
        "whirl": [1, -1, 1],
        "shapes": {"re": [[1, 0], [0, 1], [1, 1]], "im": [[0, 0]] * 3},
    }
    turned = {**modes, "shapes": {"re": [[0, 1], [1, 0], [-1, -1]], "im": [[0, 0]] * 3}}  # the pair's basis turned
    assert compare(turned, modes) == []  # a simple mode's sign is free, a repeated pair's basis too
    bent = {**modes, "shapes": {"re": [[1, 0], [0, 1], [1, 0]], "im": [[0, 0]] * 3}}
    assert compare(bent, modes) != []
    # A field's floor (FLOORS) lets its round-off through, under its own key only.
    noisy = {"mean": [4e-15], "other": [4e-15]}
    assert compare(noisy, {"mean": [0.0], "other": [4e-15]}, floors={"mean": 1e-9}) == []
    assert compare(noisy, {"mean": [4e-15], "other": [0.0]}, floors={"mean": 1e-9}) != []
    assert compare({"rows": [["x", 3e-12]]}, {"rows": [["x", 0.0]]}, floors={"rows": 1e-9}) == []  # nested rows
    assert compare({"rows": [["x", 3e-12]]}, {"rows": [["x", 0.0]]}) != []


def test_the_floors_and_linux_only_name_fixtures():
    assert set(FLOORS) <= set(FIXTURES) and set(LINUX_ONLY) <= set(FIXTURES) and set(LOOSE) <= set(FIXTURES)
    assert compare([1.0, 2.0 + 1e-5], [1.0, 2.0], rtol=1e-4) == [] and compare([1.0, 2.0 + 1e-5], [1.0, 2.0]) != []
