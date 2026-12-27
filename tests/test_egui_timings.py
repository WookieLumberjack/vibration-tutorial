"""scripts/egui_timings.py, the egui app's frame timings: each scenario is labeled as `mac_timings.py` labels the
same run, so the two reports line up, and the app's frame log (`native/app/src/timing.rs`, whose own test checks
what it writes) is cut by its marks and summarized in `mac_timings.py`'s columns. No Qt, and no window: the app's
side runs on a real display."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
egui_timings = importlib.import_module("egui_timings")
frame_report = importlib.import_module("frame_report")


def _mac_labels() -> set[str]:
    """`mac_timings.SCENARIOS`' labels (the module builds no Qt until its main runs)."""
    return {s.label for s in egui_timings.mac_timings.SCENARIOS}


def test_every_scenario_is_a_mac_timings_scenario():
    labels = [s["label"] for s in egui_timings.scenarios([])]
    assert len(labels) == len(set(labels)), "each label once"
    missing = set(labels) - _mac_labels()
    assert not missing, f"not mac_timings.py's labels (the reports wouldn't line up): {sorted(missing)}"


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
        "| Rotor stability: partial rub | 62.5 | 3.0 / 4.8 | 1.0 / 1.9 | 1.2 / 1.6 | 2.0 / 3.8 | 0% | 0.75× of 1× |"
    )
    assert rows[3].startswith("| Rotor stability: full rub | 0 frames")


def test_a_run_that_ends_in_the_window_is_timed_until_its_clock_stops():
    def frame(wall, sim):
        return {"wall_s": f"{wall}", "interval_ms": "10", "work_ms": "1", "paint_ms": "1", "sim_t": f"{sim}"}

    running = [frame(0.01 * i, 0.01 * i) for i in range(11)]  # 1× for 0.1 s
    stopped = [frame(0.1 + 0.01 * i, 0.1) for i in range(1, 11)]  # then the run ends: the clock holds
    row = egui_timings.mac_timings.summarize(running + stopped, 1.0)
    assert row.endswith("| 1.00× of 1×, ended at 0.1 s |"), row
    assert egui_timings.mac_timings.summarize(running, 1.0).endswith("| 1.00× of 1× |")


compare_timings = importlib.import_module("compare_timings")

PYTHON_REPORT = """## Frame timings

Linux, x86_64, Python 3.12; screen 1600×1000 @1x

| Scenario | What it measures | fps | Work | Step | Draw | Paint | Late | Sim speed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Rotor stability: partial rub | the rub | 59.4 | 5.7 / 8.1 | 2.0 / 3.0 | 1.0 / 2.0 | 3.6 / 5.6 | 0% | 1.00× of 1× |
| Substructuring: a step at the tip | both chains | 58.0 | 6.0 / 7.0 | | | 4.0 / 5.0 | 1% | 0.01× |

### Packaged start-up

| Run | To first window (s) | Since Python start (s) | MainWindow built (s) |
| --- | --- | --- | --- |
| cold | 4.10 | 3.90 | 2.50 |
"""

EGUI_REPORT = """## Frame timings, the egui app

Linux, x86_64; window 1440×900

| Scenario | fps | Work | Step | Draw | Paint | Late | Sim speed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Rotor stability: partial rub | 60.0 | 1.6 / 2.0 | 0.9 / 1.2 | 0.6 / 0.7 | 1.5 / 1.8 | 0% | 1.00× of 1× |

### Start-up

| Run | To first window (s) | Since the process began (s) |
| --- | --- | --- |
| cold | 0.30 | 0.25 |
"""


def test_the_reports_are_put_side_by_side_by_label():
    python = compare_timings.parse_table(PYTHON_REPORT)
    egui = compare_timings.parse_table(EGUI_REPORT)
    assert list(python) == ["Rotor stability: partial rub", "Substructuring: a step at the tip"]
    assert python["Rotor stability: partial rub"]["Paint"] == "3.6 / 5.6"
    rows = compare_timings.side_by_side(python, egui)
    assert rows[2] == (
        "| Rotor stability: partial rub | 59.4 | 60.0 | 5.7 / 8.1 | 1.6 / 2.0 | 3.6 / 5.6 | 1.5 / 1.8 | 0% | 0% "
        "| 1.00× of 1× | 1.00× of 1× |"
    )
    assert rows[3] == (
        "| Substructuring: a step at the tip | 58.0 | — | 6.0 / 7.0 | — | 4.0 / 5.0 | — | 1% | — | 0.01× | — |"
    )


def test_the_start_up_sections_are_found():
    assert compare_timings.section(EGUI_REPORT, "### Start-up")[-1] == "| cold | 0.30 | 0.25 |"
    assert compare_timings.section(PYTHON_REPORT, "### Packaged start-up")[-1] == "| cold | 4.10 | 3.90 | 2.50 |"
    assert compare_timings.section(EGUI_REPORT, "### Packaged start-up") == []
