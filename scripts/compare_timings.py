"""The Python and egui apps' frame timings back to back on this machine's display, and one side-by-side report
(#689 item 14: the comparison before the egui app's first release).

    uv run python scripts/compare_timings.py                   # every scenario, both apps (~25 minutes at 8 s)
    uv run python scripts/compare_timings.py --seconds 4 rotor # the scenarios whose label has "rotor"
    uv run python scripts/compare_timings.py --python-app "dist/Vibration Tutorial.app/Contents/MacOS/vib-tutorial"
    uv run python scripts/compare_timings.py --report-only     # the side-by-side again, from the reports in --out

It runs `mac_timings.py` (the Python app, into <out>/python) and then `egui_timings.py` (the egui app, built for
release unless `--egui-app` names a build, into <out>/egui) with the same scenarios' words, seconds, window size
and theme, each its own process, one after the other, so they never share the display. Each writes its own
report and frame log, as it does alone. <out>/report.md puts the two reports' lines side by side by scenario label
(the egui scenarios carry `mac_timings.py`'s labels): frames per second, the work and paint per frame (median /
95th percentile, ms), late frames and the simulation's speed against what was asked. A scenario only the Python
times shows "—" on the egui side. The egui app's start-up is timed too, cold then warm, and the packaged Python
app's with `--python-app`.

The two apps' work and paint aren't the same measure: the Python's paint is Qt's repaint (raster, on the CPU),
the egui app's its tessellation and OpenGL calls, its GPU time in neither. The frame rate, the late frames and the
simulation's speed are alike in both. Leave the windows alone while they run.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
COLUMNS = ("fps", "Work", "Paint", "Late", "Sim speed")


def parse_table(report: str) -> dict[str, dict[str, str]]:
    """A timings report's first table (`mac_timings.py`'s or `egui_timings.py`'s), its rows by scenario label,
    each row's cells by its column's name."""
    rows: dict[str, dict[str, str]] = {}
    header: list[str] | None = None
    for line in report.splitlines():
        if not line.startswith("|"):
            if header is not None and rows:
                break  # the first table's end
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            header = cells
        elif set(line) <= set("|- "):
            continue  # the rule under the header
        else:
            rows[cells[0]] = dict(zip(header, cells, strict=False))
    return rows


def side_by_side(python: dict[str, dict[str, str]], egui: dict[str, dict[str, str]]) -> list[str]:
    """A line per scenario, the Python's order: each column's Python value, then the egui app's."""
    names = [f"{c} ({app})" for c in COLUMNS for app in ("Python", "egui")]
    lines = ["| Scenario | " + " | ".join(names) + " |", "| --- |" + " --- |" * len(names)]
    labels = list(python) + [label for label in egui if label not in python]
    for label in labels:
        cells = []
        for c in COLUMNS:
            for side in (python, egui):
                row = side.get(label)
                cells.append(row.get(c, "") if row is not None else "—")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def section(report: str, heading: str) -> list[str]:
    """A report's section under `heading` (its lines up to the next heading), or nothing."""
    lines = report.splitlines()
    if heading not in lines:
        return []
    start = lines.index(heading) + 1
    rest = lines[start:]
    end = next((i for i, line in enumerate(rest) if line.startswith("#")), len(rest))
    return [line for line in rest[:end] if line.strip()]


def run(only: list[str], args: argparse.Namespace, out: Path) -> None:
    """Both apps through the scenarios, one after the other."""
    common = ["--seconds", f"{args.seconds:g}", "--size", args.size, "--theme", args.theme]
    python = [sys.executable, str(SCRIPTS / "mac_timings.py"), "--out", str(out / "python"), *common]
    if args.python_app:
        python += ["--app", args.python_app]
    subprocess.run(python + only, check=True)
    egui = [sys.executable, str(SCRIPTS / "egui_timings.py"), "--out", str(out / "egui"), "--startup", *common]
    if args.egui_app:
        egui += ["--app", args.egui_app]
    subprocess.run(egui + only, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("only", nargs="*", help="run only the scenarios whose label has one of these (any case)")
    parser.add_argument("--seconds", type=float, default=8.0, help="s of frames counted per scenario")
    parser.add_argument("--out", default="timings-compare", help="folder for both apps' reports and the comparison")
    parser.add_argument("--theme", default="Light")
    parser.add_argument("--size", default="1440x900", help="both windows' size in logical pixels")
    parser.add_argument("--egui-app", help="the egui app's executable, built already (default: build it)")
    parser.add_argument("--python-app", help="a packaged Python app's executable: time its start-up too")
    parser.add_argument("--report-only", action="store_true", help="compare the reports already in --out")
    args = parser.parse_args()

    out = Path(args.out)
    if not args.report_only:
        run(args.only, args, out)
    python = (out / "python" / "report.md").read_text(encoding="utf-8")
    egui = (out / "egui" / "report.md").read_text(encoding="utf-8")
    lines = [
        "## Frame timings, the Python and egui apps side by side",
        "",
        "Python: " + (python.splitlines()[2] if len(python.splitlines()) > 2 else ""),
        "",
        "egui: " + (egui.splitlines()[2] if len(egui.splitlines()) > 2 else ""),
        "",
        "Work and paint: median / 95th percentile per frame (ms); late: frames over 25 ms after the last. The paint"
        " isn't the same measure in both (Qt's raster repaint; egui's tessellation and OpenGL calls); the frame"
        " rate, late frames and sim speed are. Each app's own report, with its step and draw split, is beside this"
        " one.",
        "",
        *side_by_side(parse_table(python), parse_table(egui)),
    ]
    for name, report in (("egui", egui), ("Python", python)):
        heading = "### Start-up" if name == "egui" else "### Packaged start-up"
        rows = section(report, heading)
        if rows:
            lines += ["", f"### {name} start-up", "", *rows]
    text = "\n".join(lines) + "\n"
    (out / "report.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"Written to {out / 'report.md'}; each app's own report is in {out / 'python'} and {out / 'egui'}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
