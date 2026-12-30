"""Write a release's notes: `.github/release-notes.md` with its `{changes}` filled from CHANGELOG.md (#950 R3-7).

    uv run python scripts/release_notes.py v0.6.0 notes.md

The template holds what every release says (the downloads, how to run each, the disclaimer); `{changes}` becomes
the version's section of CHANGELOG.md, its heading and lines as written there. `release.yml` runs it when a tag is
pushed, so a tag whose version CHANGELOG.md has no section for (the fragments not folded, or *Unreleased* not
renamed) fails before anything is published.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / ".github" / "release-notes.md"
CHANGELOG = ROOT / "CHANGELOG.md"
SLOT = "{changes}"


def section(changelog: str, version: str) -> str:
    """CHANGELOG.md's section for `version` ("0.6.0"), from its heading to the next; ValueError if it has none."""
    found = re.search(rf"^## {re.escape(version)} \(.*?(?=^## |\Z)", changelog, re.M | re.S)
    if not found:
        raise ValueError(f"CHANGELOG.md has no section for {version}: fold the fragments and rename Unreleased")
    return found.group(0).strip()


def notes(template: str, changelog: str, tag: str) -> str:
    """The release notes for `tag` ("v0.6.0"): the template with its slot filled."""
    if template.count(SLOT) != 1:
        raise ValueError(f"the template must hold {SLOT} exactly once")
    return template.replace(SLOT, section(changelog, tag.removeprefix("v")))


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    tag, out = argv
    try:
        text = notes(TEMPLATE.read_text(encoding="utf-8"), CHANGELOG.read_text(encoding="utf-8"), tag)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    Path(out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
