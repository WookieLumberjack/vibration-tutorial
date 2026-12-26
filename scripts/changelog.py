"""Fold the changelog fragments into CHANGELOG.md's *Unreleased* (`changelog.d/README.md` says how they're written).

    uv run python scripts/changelog.py [--check]

Each `changelog.d/*.md` but the README is one bullet. They go under *Unreleased* (made if it isn't there) above
the lines already in it, newest at the top as the file reads, ordered by when each fragment was first added in
git (a file git doesn't know yet counts as newest), and the fragments are deleted. `--check` checks them and
changes nothing; it exits 1 and says why if one isn't a single bullet.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRAGMENTS = ROOT / "changelog.d"
CHANGELOG = ROOT / "CHANGELOG.md"
HEADING = "## Unreleased"


def fragments() -> list[Path]:
    return sorted(p for p in FRAGMENTS.glob("*.md") if p.name != "README.md")


def problem(path: Path) -> str | None:
    """Why `path` isn't one bullet, or None."""
    lines = path.read_text(encoding="utf-8").rstrip("\n").split("\n")
    if not lines[0].startswith("- "):
        return f"{path.name}: a fragment is one bullet, starting '- '"
    if any(line.startswith("- ") or not line.startswith("  ") for line in lines[1:]):
        return f"{path.name}: one bullet only, its later lines indented two spaces"
    return None


def added_at(path: Path) -> int:
    """When `path` was first added in git (seconds), or a time after every commit if it hasn't been."""
    out = subprocess.run(
        ["git", "log", "--diff-filter=A", "--format=%ct", "--", str(path.relative_to(ROOT))],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.split()
    return int(out[-1]) if out else sys.maxsize


def fold(text: str, lines: list[str]) -> str:
    """`text` (CHANGELOG.md) with `lines` (newest first) at the top of *Unreleased*, made if missing."""
    block = "".join(line if line.endswith("\n") else line + "\n" for line in lines)
    if HEADING + "\n" not in text:
        first = text.index("\n## ")
        return f"{text[: first + 1]}{HEADING}\n\n{block}\n{text[first + 1 :]}"
    at = text.index(HEADING + "\n") + len(HEADING) + 1
    rest = text[at:].lstrip("\n")
    return f"{text[:at]}\n{block}{rest if rest.startswith('- ') else chr(10) + rest}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="check the fragments, change nothing")
    args = parser.parse_args(argv)
    found = fragments()
    problems = [p for path in found if (p := problem(path))]
    if problems:
        print("\n".join(problems))
        return 1
    if args.check:
        print(f"{len(found)} fragment(s), each one bullet")
        return 0
    newest_first = sorted(found, key=lambda p: (added_at(p), p.name), reverse=True)
    lines = [p.read_text(encoding="utf-8").rstrip("\n") for p in newest_first]
    if lines:
        CHANGELOG.write_text(fold(CHANGELOG.read_text(encoding="utf-8"), lines), encoding="utf-8")
        for path in found:
            path.unlink()
    print(f"{len(lines)} fragment(s) folded into {CHANGELOG.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
