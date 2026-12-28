"""Compare two exports of the notes, file by file: the Python's (`export_notes.py`) and the Rust's (`cargo run -p
vib-notes`), while both exist (#950 B2). Prints each file that differs and its first difference; exits 1 if any.

    uv run python scripts/compare_notes.py <python-out> <rust-out> [--no-quiz]

`--no-quiz` sets each page's Check yourself aside, in its pages and the search index: the Rust asks the Rust's
problems, whose numbers are its own.
"""

from __future__ import annotations

import difflib
import json
import re
import sys
from pathlib import Path

QUIZ = re.compile(r'<h2 id="check-yourself">.*?(?=<h2 id=)', re.S)
QUIZ_TOC = '<li><a href="#check-yourself">Check yourself</a></li>'


def _without_quiz(name: str, text: str) -> str:
    if name == "search-index.js":
        rows = json.loads(text.removeprefix("window.NOTES_SEARCH = ").removesuffix(";\n"))
        for row in rows:
            row[2] = [s for s in row[2] if s[0] != "check-yourself"]
        return json.dumps(rows, ensure_ascii=False)
    return QUIZ.sub("", text).replace(QUIZ_TOC, "")


def main(argv: list[str]) -> int:
    quiz = "--no-quiz" not in argv
    a, b = (Path(p) for p in argv if not p.startswith("--"))
    names = sorted(p.name for p in a.iterdir() if p.is_file())
    different = 0
    for name in names:
        x, y = (a / name).read_text(encoding="utf-8"), (b / name).read_text(encoding="utf-8")
        if not quiz:
            x, y = _without_quiz(name, x), _without_quiz(name, y)
        if x == y:
            continue
        different += 1
        xs, ys = re.split(r"(?<=>)", x), re.split(r"(?<=>)", y)
        diff = list(difflib.unified_diff(xs, ys, lineterm="", n=1))[2:12]
        print(f"--- {name}\n" + "\n".join(d[:300] for d in diff))
    print(f"{different} of {len(names)} files differ")
    return 1 if different else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
