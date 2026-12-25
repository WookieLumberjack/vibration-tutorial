"""scripts/egui_timings.py, the egui app's frame timings: each scenario is labeled as `mac_timings.py` labels the
same run, so the two reports line up, and the app's frame log (`native/app/src/timing.rs`, whose own test checks
what it writes) is cut by its marks and summarized in `mac_timings.py`'s columns. No Qt, and no window: the app's
side runs on a real display."""

from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
egui_timings = importlib.import_module("egui_timings")
frame_report = importlib.import_module("frame_report")


def _mac_labels() -> set[str]:
    """`mac_timings.SCENARIOS`' labels, from its source (each a literal, or an f-string over the laws)."""
    labels = set()
    for node in ast.walk(ast.parse((SCRIPTS / "mac_timings.py").read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "Scenario" and node.args:
            first = node.args[0]
            if isinstance(first, ast.Constant):
                labels.add(first.value)
    return labels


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
