"""Fold the changelog fragments into CHANGELOG.md's *Unreleased* (`changelog.d/README.md` says how they're written).

    uv run python scripts/changelog.py [--check] [--into VERSION --date YYYY-MM-DD]

Each `changelog.d/*.md` but the README is one bullet. They go under *Unreleased* (made if it isn't there) above
the lines already in it, newest at the top as the file reads, ordered by when each fragment was first added in
git (a file git doesn't know yet counts as newest), and the fragments are deleted. `--check` checks them and
changes nothing; it exits 1 and says why if one isn't a single bullet.

`--into VERSION` folds them instead into that version's section, already written but not yet tagged (the version
bumped before the last pull requests merged, #1073 TST4): above its bullets, below its summary, and it redates the
section to `--date`, the day it's tagged. A tag's release notes are its section (`scripts/release_notes.py`), so
they then list everything the build holds.
"""

from __future__ import annotations

import argparse
import re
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


def fold_into(text: str, version: str, lines: list[str], date: str) -> str:
    """`text` (CHANGELOG.md) with `lines` (newest first) at the top of `version`'s bullets, below its summary, and
    its heading redated to `date`."""
    found = re.search(rf"^## {re.escape(version)} \(\d{{4}}-\d{{2}}-\d{{2}}\)\n", text, re.M)
    if not found:
        raise ValueError(f"no section for {version}")
    block = "".join(line if line.endswith("\n") else line + "\n" for line in lines)
    end = text.find("\n## ", found.end())
    section = text[found.end() : len(text) if end < 0 else end + 1]
    bullets = re.search(r"^- ", section, re.M)
    at = found.end() + (bullets.start() if bullets else len(section.rstrip("\n")) + 1)
    gap = "" if bullets else "\n"
    return f"{text[: found.start()]}## {version} ({date})\n{text[found.end() : at]}{gap}{block}{text[at:]}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="check the fragments, change nothing")
    parser.add_argument("--into", metavar="VERSION", help="fold into this untagged version's section instead")
    parser.add_argument("--date", help="with --into: the section's new date, the tag's day (YYYY-MM-DD)")
    args = parser.parse_args(argv)
    if bool(args.into) != bool(args.date) or (args.date and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", args.date)):
        parser.error("--into and --date go together, the date as YYYY-MM-DD")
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
        text = CHANGELOG.read_text(encoding="utf-8")
        text = fold_into(text, args.into, lines, args.date) if args.into else fold(text, lines)
        CHANGELOG.write_text(text, encoding="utf-8")
        for path in found:
            path.unlink()
    print(f"{len(lines)} fragment(s) folded into {CHANGELOG.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
