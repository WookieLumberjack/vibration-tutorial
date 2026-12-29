"""Summarize a frame log (VIB_FRAME_STATS=frames.csv) by what was on screen.

    uv run python scripts/frame_report.py frames.csv [--min-frames 20]

The log is cut wherever the view changed (page, sub-tab, preset, window size)
or the user did something, and each stretch gets a line: its frames per second
and the median and 95th percentile of the computing (work) and drawing (paint)
per frame. Stretches with fewer than --min-frames frames are folded into the
next, their inputs still listed. Then a line per view, all its stretches
together, slowest paint first. A log from before the views and inputs were
logged is cut by page only.
"""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
from dataclasses import dataclass, field

import numpy as np

# A timed run's report (`egui_timings.py`), once `mac_timings.py`'s for the Python app (#950 A12): the app marks each
# scenario's start and end in its frame log with input rows that start with MARK (`native/app/src/timing.rs`), and
# lets each settle SETTLE_S before its frames count.
MARK = "mac_timings: "
SETTLE_S = 1.0


def _med_p95(frames: list[dict[str, str]], column: str) -> str:
    """`median / 95th percentile` of a column over the frames that have it ("" if none: not a live page)."""
    values = np.array([float(f[column]) for f in frames if f.get(column)])
    return f"{np.median(values):.1f} / {np.percentile(values, 95):.1f}" if values.size else ""


def _rest(frames: list[dict[str, str]]) -> str:
    """`median / 95th percentile` of each frame's rest, its interval less its work and its paint (#950 P3-2): the
    present (the swap: on the CPU under a software renderer, so the fps fell with no column showing why) and any wait
    for the frame cap or the display. A row's paint is the frame before's (eframe reports it a frame late), which a
    stretch's median evens out."""
    rest = [
        float(f["interval_ms"]) - float(f["work_ms"]) - float(f["paint_ms"])
        for f in frames
        if f.get("interval_ms") and f.get("work_ms") and f.get("paint_ms")
    ]
    values = np.maximum(np.array(rest), 0.0)
    return f"{np.median(values):.1f} / {np.percentile(values, 95):.1f}" if values.size else ""


def summarize(frames: list[dict[str, str]], asked: float) -> str:
    if len(frames) < 2:
        return f"| {len(frames)} frames | | | | | | | | |"
    iv = np.array([float(f["interval_ms"]) for f in frames])
    iv = iv[np.isfinite(iv)]
    work = np.array([float(f["work_ms"]) for f in frames])
    paint = np.array([float(f["paint_ms"]) for f in frames])
    fps = 1000.0 / iv.mean() if iv.size else float("nan")
    late = float(np.mean(iv > 25.0)) if iv.size else 0.0
    sims = [(float(f["wall_s"]), float(f["sim_t"])) for f in frames if f["sim_t"]]
    # A run that ends inside the window (a run-up through to its coast-down) stops its clock: its speed is up to
    # the frame its clock last moved, not the frozen frames after, which would read as a slow page (#922).
    end = len(sims) - 1
    while end > 0 and sims[end][1] == sims[end - 1][1]:
        end -= 1
    speed = ""
    if end > 0 and sims[end][0] > sims[0][0]:
        ran = (sims[end][1] - sims[0][1]) / (sims[end][0] - sims[0][0])
        speed = f"{ran:.2f}× of {asked:g}×" if math.isfinite(asked) else f"{ran:.3g}×"
        if end < len(sims) - 1:
            speed += f", ended at {sims[end][0] - sims[0][0]:.1f} s"
    return (
        f"| {fps:.1f} | {np.median(work):.1f} / {np.percentile(work, 95):.1f} "
        f"| {_med_p95(frames, 'step_ms')} | {_med_p95(frames, 'draw_ms')} "
        f"| {np.median(paint):.1f} / {np.percentile(paint, 95):.1f} | {_rest(frames)} | {late:.0%} | {speed} |"
    )


def git_head() -> str:
    """The checkout's short commit, for the report's heading ("?" outside git)."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "?"


LATE = 25.0  # ms between frames that counts as late (1.5 refreshes at 60 Hz)


@dataclass
class Stretch:
    start: float
    view: str
    inputs: list[str] = field(default_factory=list)
    frames: list[dict[str, str]] = field(default_factory=list)


def read(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if "kind" not in r:  # the first format: frames only, the page as the view
            r["kind"], r["detail"] = "frame", ""
    return rows


def stretches(rows: list[dict[str, str]], min_frames: int) -> list[Stretch]:
    out: list[Stretch] = []
    view = ""
    current: Stretch | None = None
    for r in rows:
        kind, t = r["kind"], float(r["wall_s"])
        if kind == "frame" and not view and (current is None or current.view != r["page"]):
            current = Stretch(t, r["page"])  # an old log: a new stretch per page
            out.append(current)
        if kind == "view":
            view = r["detail"]
        if kind in ("view", "input") or current is None:
            if current is not None and len(current.frames) < min_frames and out:
                current.view = view or current.view  # too short to tell: fold it into this one
                if kind == "input":
                    current.inputs.append(f"{t:7.1f}s  {r['detail']}")
                continue
            current = Stretch(t, view or r["page"])
            out.append(current)
            if kind == "input":
                current.inputs.append(f"{t:7.1f}s  {r['detail']}")
            continue
        if kind == "frame":
            current.frames.append(r)
    return [s for s in out if s.frames or s.inputs]


def split(frames: list[dict[str, str]]) -> str:
    """A live page's work split (step, measure, draw: median/95th percentile), or "" for a page that doesn't."""
    out = []
    for name in ("step", "measure", "draw"):
        spent = np.array([float(f[f"{name}_ms"]) for f in frames if f.get(f"{name}_ms")])
        if spent.size:
            out.append(f"{name} {np.median(spent):4.1f}/{np.percentile(spent, 95):4.1f}")
    return "  (" + ", ".join(out) + ")" if out else ""


def stats(frames: list[dict[str, str]]) -> str:
    if len(frames) < 2:
        return f"{len(frames):6d} frames"
    iv = np.array([float(f["interval_ms"]) for f in frames])
    iv = iv[np.isfinite(iv)]
    work = np.array([float(f["work_ms"]) for f in frames])
    paint = np.array([float(f["paint_ms"]) for f in frames])
    fps = 1000.0 / iv.mean() if iv.size else float("nan")
    late = float(np.mean(iv > LATE)) if iv.size else 0.0
    return (
        f"{len(frames):6d} frames {fps:5.1f} fps  work {np.median(work):5.1f}/{np.percentile(work, 95):5.1f}"
        f"{split(frames)}  paint {np.median(paint):5.1f}/{np.percentile(paint, 95):5.1f} ms  late {late:4.0%}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("log")
    parser.add_argument("--min-frames", type=int, default=20)
    args = parser.parse_args()
    rows = read(args.log)
    parts = stretches(rows, args.min_frames)
    print("Stretches (work and paint: median/95th percentile per frame)")
    for s in parts:
        print(f"{s.start:7.1f}s  {stats(s.frames)}  {s.view}")
        for line in s.inputs:
            print(f"           ↳ {line}")
    print("\nBy view, slowest paint first")
    views: dict[str, list[dict[str, str]]] = {}
    for s in parts:
        views.setdefault(s.view, []).extend(s.frames)
    ranked = sorted(
        (v for v in views.items() if len(v[1]) >= 2), key=lambda v: -np.median([float(f["paint_ms"]) for f in v[1]])
    )
    for view, frames in ranked:
        print(f"  {stats(frames)}  {view}")


if __name__ == "__main__":
    main()
