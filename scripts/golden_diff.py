"""What changed in the golden fixtures since a commit (`HEAD` by default), value by value: the review of a bless
(#950 B4: `VIB_BLESS=1 cargo test -p vib-models <page>`) or of a `VIB_WRITE_GOLDEN=1` rewrite. The fixtures are
one-line JSON that git shows as binary (`.gitattributes`), so this walks each changed one and prints the paths whose
values differ, old and new, and where a number moved, by how much of the array's largest.

    uv run python scripts/golden_diff.py [<commit>] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def differences(old, new, path: str = "") -> list[str]:
    """Each place `new` differs from `old`, as a line."""
    if isinstance(old, dict) and isinstance(new, dict):
        out = [f"{path}/{k}: added" for k in new.keys() - old.keys()]
        out += [f"{path}/{k}: removed" for k in old.keys() - new.keys()]
        for k in old.keys() & new.keys():
            out += differences(old[k], new[k], f"{path}/{k}")
        return out
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return [f"{path}: length {len(old)} → {len(new)}"]
        numbers = [abs(x) for x in old if isinstance(x, (int, float)) and not isinstance(x, bool)]
        scale = max(numbers, default=0.0) or 1.0
        out = []
        for i, (a, b) in enumerate(zip(old, new, strict=True)):
            if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
                if a != b:
                    out.append(f"{path}/{i}: {a} → {b} ({abs(b - a) / scale:.1e} of the largest)")
            else:
                out += differences(a, b, f"{path}/{i}")
        return out
    return [] if old == new else [f"{path}: {json.dumps(old)[:80]} → {json.dumps(new)[:80]}"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("commit", nargs="?", default="HEAD")
    parser.add_argument("--limit", type=int, default=40, help="lines shown a fixture")
    args = parser.parse_args()
    changed = subprocess.run(
        ["git", "diff", "--name-only", args.commit, "--", "tests/golden"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    for name in changed:
        shown = subprocess.run(["git", "show", f"{args.commit}:{name}"], cwd=ROOT, capture_output=True, text=True)
        old = json.loads(shown.stdout) if shown.returncode == 0 else {}
        path = ROOT / name
        new = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        lines = differences(old, new)
        print(f"{name}: {len(lines)} changed")
        for line in lines[: args.limit]:
            print(f"  {line}")
        if len(lines) > args.limit:
            print(f"  … and {len(lines) - args.limit} more")


if __name__ == "__main__":
    main()
