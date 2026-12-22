"""Write what the egui port's shell reads from the Python course (#689 item 14): `course/native_data.py` says what.

    uv run python scripts/export_native_data.py [OUT]

Writes course.json, themes.json and keys.json into OUT (`native/data/` by default). Rerun it after changing the
course's pages, a theme or the keys: `tests/test_native_data.py` fails until the files match.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vib_tutorial.course import native_data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, nargs="?", default=native_data.FOLDER, help="the folder to write to")
    args = parser.parse_args(argv)
    for path in native_data.write(args.out):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
