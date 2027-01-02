"""The guard on the numbers quoted in the tutorial text (Theory tabs, Things to try).

The numbers themselves are checked in `tests/numbers/test_numbers_<notes>.py`, a module per notes file (#574 N3):
each test there recomputes what a page tells the student they will see, so a change to a default, a preset or a
solver cannot silently make the text wrong. If one fails, fix the text (or the change), and quote the new value.

A test ties a figure to the notes that quote it with `quoted("<notes file>", "1.7 %")` (`notes_quoting.py`), which
fails unless the notes (`theory/<notes file>.html`, outside its `<eq>`s) show that number, and gives its value
(1.7) to check against what the code works out. Any test module may call it: a page's figures that its own tests
already work out are tied there. `test_every_quoted_number_is_checked` reads every module's `quoted` calls and fails
on a decimal or a percentage in the notes that none ties. So an edited figure (Pendulums' 1.8 %, #220) or a new one
needs a test. A number nothing can work out (a typical range, a rule of thumb, a code's requirement) is tied in
`tests/numbers/test_numbers_given.py`, with what it is. There is no list of exceptions: the last one emptied in
#689 item 19.
"""

import ast
import json
import os
from pathlib import Path

from notes_quoting import RUST_NUMBERS, THEORY, notes_numbers, rust_numbers, rust_ties


def tied_numbers() -> dict[str, set[str]]:
    """The numbers each notes file has tied by a `quoted(...)` call in any test module (its literal arguments)."""
    tied: dict[str, set[str]] = {}
    for path in sorted(Path(__file__).parent.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "quoted":
                args = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                where = f"{path.relative_to(Path(__file__).parent)}, line {node.lineno}"
                assert len(args) == 2 == len(node.args), f"{where}: quoted takes two string literals"
                tied.setdefault(args[0], set()).add(args[1])
    for notes, number, _ in rust_ties():  # the Rust tests' (#1073 RST-2)
        tied.setdefault(notes, set()).add(number)
    return tied


def unchecked_numbers() -> dict[str, list[str]]:
    """Each notes file's numbers no `quoted` call ties, smallest first."""
    tied = tied_numbers()
    out = {}
    for path in sorted(THEORY.glob("*.html")):
        left = notes_numbers(path.stem) - tied.get(path.stem, set())
        if left:
            out[path.stem] = sorted(left, key=lambda n: (float(n.removesuffix(" %")), n))
    return out


def test_every_quoted_number_is_checked():
    tied = tied_numbers()
    for notes, nums in tied.items():
        missing = nums - notes_numbers(notes)
        assert not missing, f"{notes}.html doesn't quote {sorted(missing)}"
    untied = unchecked_numbers()
    assert not untied, f"numbers in the notes no test checks: tie each with quoted(...): {untied}"


def test_the_rust_tests_have_the_numbers_the_notes_show():
    """`vib-models`' `helpers::quoted` reads the numbers from `notes_numbers.json`, written here from the notes (one
    reading of the HTML, #1073 RST-2): it must be current. `VIB_WRITE_GOLDEN=1` rewrites it."""
    want = rust_numbers()
    assert want, "a Rust test quotes the notes (isolation_views' worked example, at least)"
    for notes, number, where in rust_ties():
        assert number in notes_numbers(notes), f"{where}: {notes}.html doesn't quote {number}"
    text = json.dumps(want, indent=1, ensure_ascii=False) + "\n"
    if os.environ.get("VIB_WRITE_GOLDEN") == "1":
        RUST_NUMBERS.write_text(text, encoding="utf-8")
    found = RUST_NUMBERS.read_text(encoding="utf-8") if RUST_NUMBERS.exists() else ""
    assert found == text, "notes_numbers.json is stale: VIB_WRITE_GOLDEN=1 uv run pytest tests/test_tutorial_numbers.py"
