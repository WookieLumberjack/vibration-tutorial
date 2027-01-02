"""Frame timings of the egui app on this machine's own display, scenario by scenario (#689 item 14).

    uv run python scripts/egui_timings.py                    # every scenario
    uv run python scripts/egui_timings.py --seconds 4 rotor  # just the scenarios whose label has "rotor"
    uv run python scripts/egui_timings.py --app native/target/release/vib-tutorial-egui  # a build already made
    uv run python scripts/egui_timings.py --startup          # its start-up too, cold then warm

It builds the app (`cargo build --release -p vib-app` in `native/`, unless `--app` names one), and runs it with
`--timings`: the app opens its window on the real display, runs each scenario in
`scripts/egui_timing_scenarios.json` (a page, its Thing to try and tab, its speed), and logs every frame to
<out>/frames.csv (`native/app/src/timing.rs` says what it records). Each scenario gets a second to settle (the
first gets three, as its window is the app's start too), then `--seconds` of frames are counted, marked in the
log by `frame_report.MARK`'s rows. <out>/report.md has a line
per scenario (`frame_report.summarize`): frames per second, the work and paint per frame (median and 95th
percentile), the work split into stepping the model and drawing the page, how many frames were late, and how
fast the simulation ran against what was asked; a last line gives the app's peak resident memory over the whole
run.

A scenario's label is the one the Python app's timings gave the same run, so old reports line up. The egui app's
paint is what eframe reports of a frame's CPU time less the app's own update: egui's tessellation and the wgpu
calls; the GPU's own time and the wait on the display aren't in it. They're in the Rest column, each frame's interval
less its work and paint, with the wait for the 60 fps cap (#950 P3-2: a software renderer's present is there).

With `--startup`, the app's start-up is timed too, cold then warm (`--startup <file>`: to its first painted frame,
since the process began and since the launch).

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
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / "native"
SCENARIOS = Path(__file__).resolve().parent / "egui_timing_scenarios.json"
BINARY = NATIVE / "target" / "release" / ("vib-tutorial-egui.exe" if sys.platform == "win32" else "vib-tutorial-egui")

sys.path.insert(0, str(Path(__file__).parent))  # frame_report, beside this script
frame_report = importlib.import_module("frame_report")


def scenarios(only: list[str]) -> list[dict]:
    """The scenarios whose label has one of `only` (any case), or every one."""
    every = json.loads(SCENARIOS.read_text(encoding="utf-8"))
    return [s for s in every if not only or any(o.lower() in s["label"].lower() for o in only)]


def build() -> Path:
    """The app built for release (as it ships), and its path."""
    subprocess.run(["cargo", "build", "--release", "-p", "vib-app"], cwd=NATIVE, check=True)
    return BINARY


def _runs_its_own(proc: subprocess.Popen) -> bool:
    """Whether `proc` has exec'd its program (Linux): its command line is the one it was started with (a string
    command, run by a shell, counts from the start)."""
    if not isinstance(proc.args, (list, tuple)):
        return True
    try:
        argv = Path(f"/proc/{proc.pid}/cmdline").read_bytes().split(b"\0")[:-1]
    except OSError:
        return False
    return argv == [os.fsencode(a) for a in proc.args]


def peak_mb(proc: subprocess.Popen) -> float | None:
    """The finished process's peak resident memory (MB), waiting for it (#950 B6): its own, not its children's or
    this script's. On Linux, its VmHWM read as it runs (Linux carries the parent's high-water mark through fork and
    exec into `ru_maxrss`; VmHWM is the new program's own, and only rises); on macOS, `os.wait4` on its pid; on
    Windows, its handle's peak working set. None where none works.

    On Linux a reading counts only once the child runs its own program (`/proc/<pid>/cmdline` is its argv): just
    after the fork, before the exec, its status is its parent's memory, the pytest worker's high-water mark, and
    the max kept it (#1073 TST2: the once-in-25-nights misread, both readings the worker's to the byte)."""
    status = Path(f"/proc/{proc.pid}/status")
    if sys.platform.startswith("linux") and status.exists():
        peak = 0.0
        while proc.poll() is None:
            if not _runs_its_own(proc):
                time.sleep(0.01)
                continue
            try:
                for line in status.read_text().splitlines():
                    if line.startswith("VmHWM:"):
                        peak = max(peak, int(line.split()[1]) * 1024 / 1e6)
            except (OSError, ValueError):
                pass
            time.sleep(0.2)
        return peak or None
    if hasattr(os, "wait4"):
        _, status, usage = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(status)
        per = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes on macOS, KiB on Linux
        return usage.ru_maxrss * per / 1e6
    proc.wait()
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        c = Counters()
        c.cb = ctypes.sizeof(c)
        handle = wintypes.HANDLE(int(proc._handle))  # type: ignore[attr-defined]
        if ctypes.WinDLL("psapi").GetProcessMemoryInfo(handle, ctypes.byref(c), c.cb):
            return c.PeakWorkingSetSize / 1e6
    return None


def run(app: Path, picked: list[dict], out: Path, seconds: float, size: str, theme: str) -> tuple[Path, float | None]:
    """The app run through `picked`, its frame log written to <out>/frames.csv (returned, with its peak memory)."""
    out.mkdir(parents=True, exist_ok=True)
    listed = out / "egui_scenarios.json"
    listed.write_text(json.dumps(picked, ensure_ascii=False, indent=1), encoding="utf-8")
    frames = out / "frames.csv"
    command = [str(app), "--timings", str(listed), "--frames", str(frames), "--seconds", f"{seconds:g}"]
    command += ["--size", size, "--theme", theme]
    timeout = 60 + len(picked) * (seconds + frame_report.SETTLE_S + 5)  # the pages' first builds take a moment
    proc = subprocess.Popen(command)
    timer = threading.Timer(timeout, proc.kill)
    timer.start()
    try:
        peak = peak_mb(proc)
    finally:
        timer.cancel()
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, command)
    return frames, peak


def cut(rows: list[dict[str, str]]) -> tuple[dict[str, list[dict[str, str]]], list[str], list[str]]:
    """A frame log cut by its scenarios' marks: each scenario's counted frames, by label; the app's notes on its
    window; and the scenarios that failed to set up."""
    frames: dict[str, list[dict[str, str]]] = {}
    infos: list[str] = []
    failed: list[str] = []
    current: str | None = None
    for r in rows:
        if r["kind"] == "input" and r["detail"].startswith(frame_report.MARK):
            what, _, label = r["detail"][len(frame_report.MARK) :].partition(" ")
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
    """A line per scenario, in `frame_report.summarize`'s columns."""
    lines = [
        "| Scenario | fps | Work | Step | Draw | Paint | Rest | Late | Sim speed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in picked:
        got = frames.get(s["label"], [])
        lines.append(f"| {s['label']} " + frame_report.summarize(got, asked(got)))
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
    csv_path, peak = run(app, picked, out, args.seconds, args.size, args.theme)
    frames, infos, failed = cut(frame_report.read(str(csv_path)))
    window = infos[0] if infos else "window not reported"
    lines = [
        "## Frame timings, the egui app",
        "",
        f"{platform.platform()}, {platform.machine()}; {window}; git {frame_report.git_head()}",
        "",
        "Work and paint: median / 95th percentile per frame (ms); late: frames over 25 ms after the last. Step and"
        " draw split the work: stepping the model, and drawing the page (its views and the shapes egui lays out);"
        " paint: egui's tessellation and the wgpu calls; rest: the frame's interval less its work and paint, the"
        " present (the CPU's, under a software renderer) and any wait for the 60 fps cap or the display.",
        "",
        *table(picked, frames),
        "",
        f"Peak memory: {peak:.0f} MB resident, over the whole run." if peak else "Peak memory: not measured here.",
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
