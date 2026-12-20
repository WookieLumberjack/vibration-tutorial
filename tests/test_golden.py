"""The spike pages' golden fixtures (#689 item 8; `tests/golden.py` says what each holds and how it's compared):
the Python still works out what `tests/golden/*.json` keeps, which the Rust port checks itself against.

`VIB_WRITE_GOLDEN=1` writes them again instead (after a change that moves the numbers on purpose).
"""

from __future__ import annotations

import json
import os

import pytest
from golden import FIXTURES, GOLDEN, compare


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_the_python_still_matches_its_golden_fixture(name):
    built = FIXTURES[name]()
    path = GOLDEN / f"{name}.json"
    if os.environ.get("VIB_WRITE_GOLDEN") == "1":
        GOLDEN.mkdir(exist_ok=True)
        path.write_text(json.dumps(built, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    kept = json.loads(path.read_text(encoding="utf-8"))
    differences = compare(json.loads(json.dumps(built, allow_nan=False)), kept)
    assert not differences, "\n".join(differences[:20])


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
