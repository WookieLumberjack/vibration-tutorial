"""Frame timings of the egui app on this machine's own display, scenario by scenario: `mac_timings.py`'s report
for the port (#689 item 14).

    uv run python scripts/egui_timings.py                    # every scenario
    uv run python scripts/egui_timings.py --seconds 4 rotor  # just the scenarios whose label has "rotor"
    uv run python scripts/egui_timings.py --app native/target/release/vib-tutorial-egui  # a build already made
    uv run python scripts/egui_timings.py --startup          # its start-up too, cold then warm

It builds the app (`cargo build --release -p vib-app` in `native/`, unless `--app` names one), and runs it with
`--timings`: the app opens its window on the real display, runs each scenario in
`scripts/egui_timing_scenarios.json` (a page, its Thing to try and tab, its speed), and logs every frame to
<out>/frames.csv (`native/app/src/timing.rs` says what it records). Each scenario gets a second to settle (the
first gets three, as its window is the app's start too), then `--seconds` of frames are counted, marked in the
log as `mac_timings.py` marks them. <out>/report.md has a line
per scenario, in `mac_timings.py`'s columns: frames per second, the work and paint per frame (median and 95th
percentile), the work split into stepping the model and drawing the page, how many frames were late, and how
fast the simulation ran against what was asked.

A scenario's label is `mac_timings.py`'s for the same run, so the two reports line up row by row. The egui app's
paint is what eframe reports of a frame's CPU time less the app's own update: egui's tessellation and the OpenGL
calls; the GPU's own time and the wait on the display aren't in it (they show in the frame rate).

With `--startup`, the app's start-up is timed too, cold then warm (`--startup <file>`: to its first painted frame,
since the process began and since the launch), as `mac_timings.py --app` times the packaged Python app's.
`scripts/compare_timings.py` runs this and `mac_timings.py` back to back and puts their reports side by side.

Leave the window alone while it runs: a click or a key changes the run. To share a run, paste <out>/report.md
into the issue as it is.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / "native"
SCENARIOS = Path(__file__).resolve().parent / "egui_timing_scenarios.json"
BINARY = NATIVE / "target" / "release" / ("vib-tutorial-egui.exe" if sys.platform == "win32" else "vib-tutorial-egui")

sys.path.insert(0, str(Path(__file__).parent))  # mac_timings and frame_report, beside this script
mac_timings = importlib.import_module("mac_timings")
frame_report = importlib.import_module("frame_report")


def scenarios(only: list[str]) -> list[dict]:
    """The scenarios whose label has one of `only` (any case), or every one."""
    every = json.loads(SCENARIOS.read_text(encoding="utf-8"))
    return [s for s in every if not only or any(o.lower() in s["label"].lower() for o in only)]


def build() -> Path:
    """The app built for release (as it ships), and its path."""
    subprocess.run(["cargo", "build", "--release", "-p", "vib-app"], cwd=NATIVE, check=True)
    return BINARY


def run(app: Path, picked: list[dict], out: Path, seconds: float, size: str, theme: str) -> Path:
    """The app run through `picked`, its frame log written to <out>/frames.csv (returned)."""
    out.mkdir(parents=True, exist_ok=True)
    listed = out / "egui_scenarios.json"
    listed.write_text(json.dumps(picked, ensure_ascii=False, indent=1), encoding="utf-8")
    frames = out / "frames.csv"
    command = [str(app), "--timings", str(listed), "--frames", str(frames), "--seconds", f"{seconds:g}"]
    command += ["--size", size, "--theme", theme]
    timeout = 60 + len(picked) * (seconds + mac_timings.SETTLE_S + 5)  # the pages' first builds take a moment
    subprocess.run(command, check=True, timeout=timeout)
    return frames


def cut(rows: list[dict[str, str]]) -> tuple[dict[str, list[dict[str, str]]], list[str], list[str]]:
    """A frame log cut by its scenarios' marks: each scenario's counted frames, by label; the app's notes on its
    window; and the scenarios that failed to set up."""
    frames: dict[str, list[dict[str, str]]] = {}
    infos: list[str] = []
    failed: list[str] = []
    current: str | None = None
    for r in rows:
        if r["kind"] == "input" and r["detail"].startswith(mac_timings.MARK):
            what, _, label = r["detail"][len(mac_timings.MARK) :].partition(" ")
            current = label if what == "start" else None
        elif r["kind"] == "info":
            (failed if r["detail"].startswith("failed ") else infos).append(r["detail"])
        elif r["kind"] == "frame" and current is not None:
            frames.setdefault(current, []).append(r)
    return frames, infos, failed


def asked(frames: list[dict[str, str]]) -> float:
    """The speed a scenario's page was asked for (× real time), or NaN for a page without a clock."""
    speeds = [float(f["speed"]) for f in frames if f.get("speed")]
    return speeds[-1] if speeds else float("nan")


def table(picked: list[dict], frames: dict[str, list[dict[str, str]]]) -> list[str]:
    """A line per scenario, in `mac_timings.py`'s columns."""
    lines = [
        "| Scenario | fps | Work | Step | Draw | Paint | Late | Sim speed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in picked:
        got = frames.get(s["label"], [])
        lines.append(f"| {s['label']} " + mac_timings.summarize(got, asked(got)))
    return lines


def startup(app: Path, out: Path) -> list[str]:
    """The app's start-up, cold then warm: to its first painted frame, since the launch and since the process
    began."""
    rows = ["| Run | To first window (s) | Since the process began (s) |", "| --- | --- | --- |"]
    for run in ("cold", "warm"):
        path = out / f"startup-{run}.json"
        path.unlink(missing_ok=True)
        env = dict(os.environ, VIB_TUTORIAL_LAUNCHED_AT=f"{time.time():.3f}")
        subprocess.run([str(app), "--startup", str(path)], env=env, timeout=120, check=False)
        if not path.exists():
            rows.append(f"| {run} | (no window painted) | |")
            continue
        t = json.loads(path.read_text(encoding="utf-8"))
        rows.append(f"| {run} | {t.get('launch', float('nan')):.2f} | {t['window']:.2f} |")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("only", nargs="*", help="run only the scenarios whose label has one of these (any case)")
    parser.add_argument("--seconds", type=float, default=8.0, help="s of frames counted per scenario")
    parser.add_argument("--out", default="timings-egui", help="folder for frames.csv and report.md")
    parser.add_argument("--theme", default="Light")
    parser.add_argument("--size", default="1440x900", help="the window's size in logical pixels")
    parser.add_argument("--app", help="the app's executable, built already (default: build it for release)")
    parser.add_argument("--startup", action="store_true", help="time the app's start-up too, cold then warm")
    args = parser.parse_args()

    picked = scenarios(args.only)
    if not picked:
        print("No scenario's label has any of", args.only)
        return 1
    app = Path(args.app) if args.app else build()
    out = Path(args.out)
    csv_path = run(app, picked, out, args.seconds, args.size, args.theme)
    frames, infos, failed = cut(frame_report.read(str(csv_path)))
    window = infos[0] if infos else "window not reported"
    lines = [
        "## Frame timings, the egui app",
        "",
        f"{platform.platform()}, {platform.machine()}; {window}; git {mac_timings._git_head()}",
        "",
        "Work and paint: median / 95th percentile per frame (ms); late: frames over 25 ms after the last. Step and"
        " draw split the work: stepping the model, and drawing the page (its views and the shapes egui lays out);"
        " paint: egui's tessellation and the OpenGL calls.",
        "",
        *table(picked, frames),
    ]
    if failed:
        lines += ["", "Failed to set up (the rest of its scenario ran as far as it got):", ""]
        lines += [f"- {f.removeprefix('failed ')}" for f in failed]
    if args.startup:
        lines += ["", "### Start-up", "", *startup(app, out)]
    report = "\n".join(lines) + "\n"
    (out / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Written to {out / 'report.md'}; the frames are in {csv_path}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
