"""scripts/egui_timings.py, the egui app's frame timings: each scenario labeled once, and the app's frame log
(`native/app/src/timing.rs`, whose own test checks what it writes) cut by its marks and summarized in
`frame_report.summarize`'s columns, and the run's peak memory its own. No window: the app's side runs on a real
display."""

from __future__ import annotations

import importlib
import subprocess
import sys
import warnings
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
egui_timings = importlib.import_module("egui_timings")
frame_report = importlib.import_module("frame_report")


def test_each_scenario_is_labeled_once():
    labels = [s["label"] for s in egui_timings.scenarios([])]
    assert len(labels) == len(set(labels)), "each label once"


def test_only_picks_by_label():
    picked = egui_timings.scenarios(["RUB"])
    assert [s["label"] for s in picked] == ["Rotor stability: partial rub", "Rotor stability: full rub"]


LOG = """wall_s,kind,page,interval_ms,work_ms,paint_ms,sim_t,speed,step_ms,measure_ms,draw_ms,detail
0.010000,info,,,,,,,,,,"window 1440×900; monitor 2560×1600 @2x; theme Light"
0.020000,frame,stability_page,,3.000,,0.000000,1,1.000,0.500,1.200,
0.030000,input,,,,,,,,,,"mac_timings: start Rotor stability: partial rub"
0.046000,frame,stability_page,16.000,3.000,2.000,0.016000,1,1.000,0.500,1.200,
0.062000,frame,stability_page,16.000,5.000,4.000,0.032000,1,2.000,1.000,1.600,
0.078000,frame,stability_page,16.000,3.000,2.000,0.040000,1,1.000,0.500,1.200,
0.090000,input,,,,,,,,,,"mac_timings: end Rotor stability: partial rub"
0.100000,info,,,,,,,,,,"failed Rotor stability: full rub: no trial \'Full rub\'"
0.110000,frame,stability_page,16.000,3.000,2.000,0.050000,1,1.000,0.500,1.200,
"""


def test_the_log_is_cut_by_its_marks_and_summarized(tmp_path):
    path = tmp_path / "frames.csv"
    path.write_text(LOG, encoding="utf-8")
    frames, infos, failed = egui_timings.cut(frame_report.read(str(path)))
    assert list(frames) == ["Rotor stability: partial rub"]
    assert len(frames["Rotor stability: partial rub"]) == 3  # only the counted ones
    assert infos == ["window 1440×900; monitor 2560×1600 @2x; theme Light"]
    assert failed == ["failed Rotor stability: full rub: no trial 'Full rub'"]
    rows = egui_timings.table(egui_timings.scenarios(["rub"]), frames)
    assert rows[2] == (
        "| Rotor stability: partial rub | 62.5 | 3.0 / 4.8 | 1.0 / 1.9 | 1.2 / 1.6 | 2.0 / 3.8 | 11.0 / 11.0 | 0% | 0.75× of 1× |"
    )
    assert rows[3].startswith("| Rotor stability: full rub | 0 frames")


def test_a_run_that_ends_in_the_window_is_timed_until_its_clock_stops():
    def frame(wall, sim):
        return {"wall_s": f"{wall}", "interval_ms": "10", "work_ms": "1", "paint_ms": "1", "sim_t": f"{sim}"}

    running = [frame(0.01 * i, 0.01 * i) for i in range(11)]  # 1× for 0.1 s
    stopped = [frame(0.1 + 0.01 * i, 0.1) for i in range(1, 11)]  # then the run ends: the clock holds
    row = frame_report.summarize(running + stopped, 1.0)
    assert row.endswith("| 1.00× of 1×, ended at 0.1 s |"), row
    assert frame_report.summarize(running, 1.0).endswith("| 1.00× of 1× |")


def test_peak_memory_is_the_apps_own():
    # a child that holds 60 MB reads at least that, and this process's own (larger, with pytest) isn't it. Once in
    # about 25 nightlies Linux read about the pytest worker's size instead (T3-1, cause not found, not reproduced in
    # 150 tries): a reading out of range is measured again, and warned of with what /proc showed, so a real fault
    # (both readings wrong) still fails and a stray one leaves its evidence without failing the night
    first = _child_peak()
    if first[0] is not None and 60 <= first[0] < 400:
        return
    warnings.warn(f"peak memory misread once (T3-1): {first}, this process {_memory('self')}", stacklevel=1)
    second = _child_peak()
    assert second[0] is not None and 60 <= second[0] < 400, (first, second, _memory("self"))


def _child_peak() -> tuple[float | None, str]:
    """A child holding 60 MB for a second: its peak as `peak_mb` reads it, and what /proc said just after the exec.
    The base interpreter, not the venv's: on Windows that's a launcher that runs the real one as its child."""
    proc = subprocess.Popen(
        [
            getattr(sys, "_base_executable", sys.executable),
            "-c",
            "import time; x = bytearray(60_000_000); x[::4096] = b'1' * len(x[::4096]); time.sleep(1)",
        ]
    )
    seen = _memory(proc.pid)  # just after the exec: what /proc says of the child, against this process
    peak = egui_timings.peak_mb(proc)
    assert proc.returncode == 0
    return peak, seen


def _memory(pid: int | str) -> str:
    """A process's VmHWM and VmRSS as /proc gives them (Linux; "" elsewhere), for a failure's message."""
    try:
        lines = Path(f"/proc/{pid}/status").read_text().splitlines()
    except OSError:
        return ""
    return " ".join(line.split(":")[0] + "=" + line.split()[1] for line in lines if line.startswith(("VmHWM", "VmRSS")))
