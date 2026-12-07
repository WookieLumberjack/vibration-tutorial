"""The guard on the numbers quoted in the tutorial text (Theory tabs, Things to try).

The numbers themselves are checked in `tests/numbers/test_numbers_<notes>.py`, a module per notes file (#574 N3):
each test there recomputes what a page tells the student they will see, so a change to a default, a preset or a
solver cannot silently make the text wrong. If one fails, fix the text (or the change), and quote the new value.

A test ties a figure to the notes that quote it with `quoted("<notes file>", "1.7 %")` (`notes_quoting.py`), which
fails unless the notes (`theory/<notes file>.html`, outside its `<eq>`s) show that number, and gives its value
(1.7) to check against what the code works out. Any test module may call it: a page's figures that its own tests
already work out are tied there. `test_every_quoted_number_is_checked` reads every module's `quoted` calls and fails
on a decimal or a percentage in the notes that none ties and `notes_unchecked_numbers.txt` doesn't list: the
numbers written before the guard, to tie as their pages are next touched (delete a line's number when it's
tied). So an edited figure (Pendulums' 1.8 %, #220) or a new one needs a test. Run this file as a script to
rewrite the list, only for a number that has nothing to check (a section number, a value taken as given).
"""

import ast
import sys
from pathlib import Path

from notes_quoting import THEORY, notes_numbers

UNCHECKED = Path(__file__).with_name("notes_unchecked_numbers.txt")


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


def listing(unchecked: dict[str, list[str]]) -> str:
    head = "# The notes' numbers no test ties yet (see tests/test_tutorial_numbers.py's docstring).\n"
    return head + "".join(f"{notes}: {' | '.join(nums)}\n" for notes, nums in unchecked.items())


def test_every_quoted_number_is_checked():
    listed = {}
    for line in UNCHECKED.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            notes, _, nums = line.partition(": ")
            listed[notes] = nums.split(" | ")
    tied = tied_numbers()
    for notes, nums in tied.items():
        missing = nums - notes_numbers(notes)
        assert not missing, f"{notes}.html doesn't quote {sorted(missing)}"
    now = unchecked_numbers()
    new = {n: sorted(set(v) - set(listed.get(n, []))) for n, v in now.items()}
    new = {n: v for n, v in new.items() if v}
    assert not new, f"numbers in the notes no test checks: tie each with quoted(...): {new}"
    stale = {n: sorted(set(v) - set(now.get(n, []))) for n, v in listed.items()}
    stale = {n: v for n, v in stale.items() if v}
    assert not stale, f"tied or gone: take them off {UNCHECKED.name}: {stale}"


if __name__ == "__main__":
    UNCHECKED.write_text(listing(unchecked_numbers()), encoding="utf-8")
    print(f"wrote {UNCHECKED}", file=sys.stderr)
