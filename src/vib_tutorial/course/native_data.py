"""What the egui port's shell reads from the Python course (#689 item 14), written as JSON into `native/data/`.

The Python app stays the reference while the port catches up, so the shell takes what both must agree on from here
rather than a copy kept by hand:

- `course.json`: the groups and their pages in the course's order (`links.COURSE`): each page's attribute, its
  tab title, what it's about, the earlier pages it builds on (`links.builds_on`) and its goals (`links.goals_of`:
  each a trial's number from 1, a problem's key and the goal's text), which the first-visit strip shows; and each
  group's recap (`links.GROUP_RECAPS`), shown once the group is done; and the shorter paths through it
  (`links.PATHS`: each a name, what it covers and its pages in the course's order).
- `themes.json`: every theme (`style.THEMES`), each field as `style.Theme` holds it: a color `#rrggbb`, a palette a
  list, `energy` a mapping, `block_tints` keyed `"b|i"`, and `null` where the Light theme keeps the platform's own
  widget colors; and `method`, the roles the theme works out for the methods of component mode synthesis
  (`Theme.method`). A view model names a color by its role (`style.role`: "force", "mass.0", "energy.kinetic"), and
  the port looks it up the same way.
- `notes.json` and `figures/`: what the Rust exporter of the notes (`native/notes`) takes from the Python
  (`notes`): each page's notes file and the parts its module fills in, the symbols and references; and every
  figure, frozen as the exported notes show it, its colors the theme's CSS variables (`figures`).
- `keys.json`: the app's keys (`links.KEYS`) and how macOS writes them (`links.MAC_KEYS`).
- `<page>.json`, a page the port runs (`PORTED`): its Things to try (each trial's state as `core/plain.py` writes
  it, its prediction's choices in the order they show, `Prediction.shown_order`, or `placement` marking a `Placement`), its controls' tips, and its practice problems' keys, titles, hints and
  figures (the port makes their questions itself). The texts
  stay rich text (`<m>`, `<sub>`, …), which the port lays out itself.

`scripts/export_native_data.py` writes them; `tests/test_native_data.py` fails while the files in the repo differ
from what this makes, so a change to the course, a theme or the keys reaches the port in the same PR.

Working on it: keep it Qt-free (it's a `course` module) and the JSON stable (sorted where Python's order means
nothing), so a regenerated file differs only where the data did.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import re
from pathlib import Path
from typing import Any

from ..core.practice import Prediction
from . import links, style

FOLDER = Path(__file__).resolve().parents[3] / "native" / "data"  # in a checkout of the repo


def course() -> dict[str, Any]:
    return {
        "about": "The course's pages in order, in groups (links.COURSE). Written by scripts/export_native_data.py.",
        "groups": [
            {"name": group, "recap": links.GROUP_RECAPS[group], "pages": [_page(a, t, about) for a, t, about in pages]}
            for group, pages in links.COURSE
        ],
        "paths": [{"name": name, "about": about, "pages": list(pages)} for name, about, pages in links.PATHS],
    }


def _page(attr: str, title: str, about: str) -> dict[str, Any]:
    return {
        "attr": attr,
        "title": title,
        "about": about,
        "builds_on": list(links.builds_on(attr)),
        "goals": [{"trial": n, "problem": key, "text": text} for n, key, text in links.goals_of(attr)],
    }


def _plain(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {("|".join(k) if isinstance(k, tuple) else k): _plain(v) for k, v in value.items()}
    return value


def theme(t: style.Theme) -> dict[str, Any]:
    fields = {f.name: _plain(getattr(t, f.name)) for f in dataclasses.fields(t)}
    return fields | {"method": t.method}  # a role a view model names that the theme works out


def themes() -> dict[str, Any]:
    return {
        "about": "Every theme's fields (style.THEMES); null keeps the platform's widget colors. Written by "
        "scripts/export_native_data.py.",
        "themes": [theme(t) for t in style.THEMES.values()],
    }


def keys() -> dict[str, Any]:
    return {
        "about": "The app's keys (links.KEYS, but the Python app's own), and macOS's spelling, applied last to first (links.MAC_KEYS). Written "
        "by scripts/export_native_data.py.",
        "keys": [{"keys": k, "what": what} for k, what in links.KEYS if not what.endswith(links.PYTHON_ONLY)],
        "mac": [{"pc": pc, "mac": mac} for pc, mac in links.MAC_KEYS],
    }


def _trial(trial: Any) -> dict[str, Any]:
    from ..core.plain import to_plain

    out = to_plain(trial)
    if isinstance(trial.predict, Prediction):
        out["predict"]["order"] = list(trial.predict.shown_order())
    elif trial.predict is not None:  # a Placement: answered by a line on a plot
        out["predict"]["placement"] = True
    return out


def _problem(problem) -> dict[str, str]:
    """A practice problem's names, for the port's Practice window: its questions the port makes itself
    (`native/models`' `<page>_problems`, checked against the Python's in `tests/golden/<page>_problems.json`)."""
    return {"key": problem.key, "title": problem.title, "hint": problem.hint, "figure": problem.figure}


def sdof_page() -> dict[str, Any]:
    from . import sdof_trials

    return {
        "about": "The Single oscillator's Things to try, tips and practice problems' names (course/sdof_trials.py), for the port. Written by "
        "scripts/export_native_data.py.",
        "trials": [_trial(t) for t in sdof_trials.TRIALS],
        "tips": sdof_trials.TIPS,
        "problems": [_problem(p) for p in sdof_trials.PROBLEMS],
    }


def stability_page() -> dict[str, Any]:
    from . import stability_trials

    return {
        "about": "Rotor stability's Things to try and practice problems' names (course/stability_trials.py), for the "
        "port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in stability_trials.TRIALS],
        "problems": [_problem(p) for p in stability_trials.PROBLEMS],
    }


def rotor_page() -> dict[str, Any]:
    from . import jeffcott_trials as jt

    return {
        "about": "The Jeffcott rotor's Things to try, tips and practice problems' names (course/jeffcott_trials.py), "
        "for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in jt.TRIALS],
        "tips": jt.TIPS
        | {
            "trials": jt.TRIALS_TIP,
            "reset": jt.RESET_TIP,
            "bode_plot": jt.BODE_TIP,
            "polar_plot": jt.POLAR_TIP,
            "campbell_plot": jt.CAMPBELL_TIP,
            "strip_plot": jt.STRIP_TIP,
            "forces": jt.FORCES_TIP,
        },
        "stations": list(jt.STATION_NAMES),
        "probes": list(jt.PROBE_NAMES),
        "planes": list(jt.PLANE_NAMES),
        "problems": [_problem(p) for p in jt.PROBLEMS],
    }


def bearings_page() -> dict[str, Any]:
    from . import bearings_trials as bt

    return {
        "about": "Bearings' Things to try, tips and practice problems' names (course/bearings_trials.py), for the "
        "port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in bt.TRIALS],
        "tips": bt.TIPS
        | {
            "trials": bt.TRIALS_TIP,
            "reset": bt.RESET_TIP,
            "locus_plot": bt.LOCUS_TIP,
            "stiffness_plot": bt.STIFFNESS_TIP,
            "strip_plot": bt.STRIP_TIP,
            "forces": bt.FORCES_TIP,
        },
        "problems": [_problem(p) for p in bt.PROBLEMS],
    }


def rotor_builder_page() -> dict[str, Any]:
    from . import rotor_builder_trials as rt

    return {
        "about": "Rotor builder's Things to try, tips, tools' hints and practice problems' names "
        "(course/rotor_builder_trials.py), for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in rt.TRIALS],
        "opening": _trial(rt.OPENING),
        "tips": rt.TIPS
        | {
            "trials": rt.TRIALS_TIP,
            "reset": rt.RESET_TIP,
            "table": rt.TABLE_TIP,
            "assembly": rt.ASSEMBLY_TIP,
            "forces": rt.FORCES_TIP,
            "canvas": rt.CANVAS_TIP,
            "whirl": rt.WHIRL_TIP,
        },
        "tools": rt.TOOL_HINTS,
        "problems": [_problem(p) for p in rt.PROBLEMS],
    }


def pendulum_page() -> dict[str, Any]:
    from . import pendulum_trials

    return {
        "about": "Pendulums' Things to try, tips and practice problems' names (course/pendulum_trials.py), for the "
        "port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in pendulum_trials.TRIALS],
        "tips": pendulum_trials.TIPS,
        "problems": [_problem(p) for p in pendulum_trials.PROBLEMS],
    }


def isolation_page() -> dict[str, Any]:
    from . import isolation_trials

    return {
        "about": "Vibration isolation's Things to try, tips and practice problems' names (course/isolation_trials.py), "
        "for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in isolation_trials.TRIALS],
        "tips": isolation_trials.TIPS,
        "problems": [_problem(p) for p in isolation_trials.PROBLEMS],
    }


def forcing_page() -> dict[str, Any]:
    from . import forcing_trials

    return {
        "about": "Forcing an oscillator's Things to try, tips and practice problems' names (course/forcing_trials.py), "
        "for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in forcing_trials.TRIALS],
        "tips": forcing_trials.TIPS
        | {
            "x_plot": forcing_trials.X_TIP,
            "f_plot": forcing_trials.F_TIP,
            "conv": forcing_trials.CONV_TIP,
            "pulse": forcing_trials.PULSE_TIP,
            "harm": forcing_trials.HARM_TIP,
        },
        "problems": [_problem(p) for p in forcing_trials.PROBLEMS],
    }


def deriving_page() -> dict[str, Any]:
    from . import deriving_trials

    return {
        "about": "Deriving the equations' Things to try, tips and practice problems' names "
        "(course/deriving_trials.py), for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in deriving_trials.TRIALS],
        "tips": deriving_trials.TIPS,
        "problems": [_problem(p) for p in deriving_trials.PROBLEMS],
    }


def bases_page() -> dict[str, Any]:
    from . import bases_trials

    return {
        "about": "Coordinates & bases' Things to try, tips and practice problems' names (course/bases_trials.py), "
        "for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in bases_trials.TRIALS],
        "tips": bases_trials.TIPS,
        "problems": [_problem(p) for p in bases_trials.PROBLEMS],
    }


def state_page() -> dict[str, Any]:
    from . import state_space_trials

    return {
        "about": "State-space modes' Things to try, tips and practice problems' names (course/state_space_trials.py), "
        "for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in state_space_trials.TRIALS],
        "tips": state_space_trials.TIPS,
        "problems": [_problem(p) for p in state_space_trials.PROBLEMS],
    }


def rigid_body_page() -> dict[str, Any]:
    from . import rigid_body_trials

    return {
        "about": "3D rigid body's Things to try, tips and practice problems' names (course/rigid_body_trials.py), "
        "for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in rigid_body_trials.TRIALS],
        "tips": rigid_body_trials.TIPS,
        "problems": [_problem(p) for p in rigid_body_trials.PROBLEMS],
    }


def sim_page() -> dict[str, Any]:
    from . import sim_trials

    return {
        "about": "Simulation & modal analysis's Things to try, tips and practice problems' names "
        "(course/sim_trials.py), for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in sim_trials.TRIALS],
        "tips": sim_trials.TIPS,
        "problems": [_problem(p) for p in sim_trials.PROBLEMS],
    }


def frf_page() -> dict[str, Any]:
    from . import frf_trials

    return {
        "about": "FRF matrix's Things to try, tips and practice problems' names (course/frf_trials.py), for the port. "
        "Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in frf_trials.TRIALS],
        "tips": frf_trials.TIPS,
        "problems": [_problem(p) for p in frf_trials.PROBLEMS],
    }


def mounts_page() -> dict[str, Any]:
    from . import mounts_trials

    return {
        "about": "Rigid body on mounts' Things to try, tips and practice problems' names (course/mounts_trials.py), "
        "for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in mounts_trials.TRIALS],
        "tips": mounts_trials.TIPS
        | {
            "view": mounts_trials.VIEW_TIP,
            "table": mounts_trials.TABLE_TIP,
            "strip": mounts_trials.STRIP_TIP,
            "forces": mounts_trials.FORCES_TIP,
            "frequencies": mounts_trials.FREQUENCIES_TIP,
            "force_plot": mounts_trials.FORCE_TIP,
            "centre": mounts_trials.CENTRE_TIP,
        },
        "problems": [_problem(p) for p in mounts_trials.PROBLEMS],
    }


def coupling_page() -> dict[str, Any]:
    from . import coupling_trials

    return {
        "about": "Modal coupling's Things to try, tips, tables' headers and practice problems' names "
        "(course/coupling_trials.py), for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in coupling_trials.TRIALS],
        "tips": coupling_trials.TIPS,
        "headers": coupling_trials.HEADERS,
        "header_tips": coupling_trials.HEADER_TIPS,
        "sweeps": coupling_trials.SWEEP_NAMES,
        "points": coupling_trials.FRF_POINT_NAMES,
        "problems": [_problem(p) for p in coupling_trials.PROBLEMS],
    }


def cms_page() -> dict[str, Any]:
    from . import cms_trials

    return {
        "about": "Substructuring's Things to try, tips, method names and practice problems' names "
        "(course/cms_trials.py), for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in cms_trials.TRIALS],
        "tips": cms_trials.TIPS,
        "methods": list(cms_trials.METHOD_ITEMS),
        "problems": [_problem(p) for p in cms_trials.PROBLEMS],
    }


def integration_page() -> dict[str, Any]:
    from . import integration_trials as it

    return {
        "about": "Numerical integration's Things to try, tips and practice problems' names "
        "(course/integration_trials.py), for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in it.TRIALS],
        "tips": it.TIPS
        | {
            "body": it.BODY_TIP,
            "time": it.TIME_TIP,
            "error": it.ERROR_TIP,
            "spectral": it.SPECTRAL_TIP,
            "step": it.STEP_TIP,
        },
        "problems": [_problem(p) for p in it.PROBLEMS],
    }


def continuum_page() -> dict[str, Any]:
    from . import continuum_trials as ct

    return {
        "about": "Continuous systems' Things to try, tips and practice problems' names "
        "(course/continuum_trials.py), for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in ct.TRIALS],
        "tips": ct.TIPS
        | {
            "body": ct.BODY_TIP,
            "plate": ct.PLATE_TIP,
            "dispersion": ct.DISPERSION_TIP,
            "freq_line": ct.FREQ_TIP,
            "errors": ct.ERROR_TIP,
            "modes": ct.DENSITY_TIP,
        },
        "problems": [_problem(p) for p in ct.PROBLEMS],
    }


def frame_page() -> dict[str, Any]:
    from . import frame_builder_trials as ft

    return {
        "about": "Frame builder's Things to try, tips, tools' hints and practice problems' names "
        "(course/frame_builder_trials.py), for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in ft.TRIALS],
        "tips": ft.TIPS
        | {"canvas": ft.CANVAS_TIP, "table": ft.TABLE_TIP, "forms": ft.FORMS_TIP, "assembly": ft.ASSEMBLY_TIP},
        "tools": ft.TOOL_HINTS,
        "problems": [_problem(p) for p in ft.PROBLEMS],
    }


def signals_page() -> dict[str, Any]:
    from . import signals_trials as st

    return {
        "about": "Signals & spectra's Things to try, tips and practice problems' names "
        "(course/signals_trials.py), for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in st.TRIALS],
        "tips": st.TIPS
        | {
            "body": st.BODY_TIP,
            "time": st.TIME_TIP,
            "spectrum": st.SPECTRUM_TIP,
            "windows": st.WINDOWS_TIP,
            "spectrogram": st.SPECTROGRAM_TIP,
            "sensors": st.SENSOR_TIP,
        },
        "problems": [_problem(p) for p in st.PROBLEMS],
    }


def random_page() -> dict[str, Any]:
    from . import random_trials as rt

    return {
        "about": "Random vibration's Things to try, tips and practice problems' names (course/random_trials.py), "
        "for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in rt.TRIALS],
        "tips": rt.TIPS
        | {
            "chain": rt.CHAIN_TIP,
            "time": rt.TIME_TIP,
            "rms": rt.RMS_TIP,
            "input": rt.INPUT_TIP,
            "psd": rt.PSD_TIP,
            "cumulative": rt.CUMULATIVE_TIP,
            "amplitude": rt.AMPLITUDE_TIP,
            "peaks": rt.PEAKS_TIP,
            "band_edge": rt.BAND_TIP,
            "miles": rt.MILES_TIP,
        },
        "problems": [_problem(p) for p in rt.PROBLEMS],
    }


def gyroscope_page() -> dict[str, Any]:
    from . import gyroscope_trials as gt

    return {
        "about": "The Gyroscope's Things to try, tips and practice problems' names (course/gyroscope_trials.py), for "
        "the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in gt.TRIALS],
        "tips": gt.TIPS
        | {
            "tilt_plot": gt.TILT_TIP,
            "table_tilt_plot": gt.TABLE_TILT_TIP,
            "potential_plot": gt.POTENTIAL_TIP,
            "energy_plot": gt.ENERGY_TIP,
            "precession_plot": gt.PRECESSION_TIP,
            "path_plot": gt.PATH_TIP,
            "track_plot": gt.TRACK_TIP,
            "forces": gt.FORCES_TIP,
            "view": gt.VIEW_TIP,
        },
        "problems": [_problem(p) for p in gt.PROBLEMS],
    }


def torsional_page() -> dict[str, Any]:
    from ..view_models import torsional as tv
    from . import torsional_trials as tt

    return {
        "about": "Torsional vibration's Things to try, tips and practice problems' names (course/torsional_trials.py; "
        "the boxes' tips view_models/torsional.py's), for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in tt.TRIALS],
        "tips": tt.TIPS
        | tv.TIPS
        | {
            "interference_plot": tt.INTERFERENCE_TIP,
            "response_plot": tt.RESPONSE_TIP,
            "strip_plot": tt.STRIP_TIP,
            "shapes_plot": tt.SHAPES_TIP,
            "holzer": tt.HOLZER_TIP,
            "forces": tt.FORCES_TIP,
        },
        "problems": [_problem(p) for p in tt.PROBLEMS],
    }


def diagnostics_page() -> dict[str, Any]:
    from . import diagnostics_trials as dt

    return {
        "about": "Machinery diagnostics' Things to try, tips and practice problems' names (course/diagnostics_trials.py), "
        "for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in dt.TRIALS],
        "tips": dt.TIPS
        | {
            "trials": dt.TRIALS_TIP,
            "reset": dt.RESET_TIP,
            "body": dt.BODY_TIP,
            "strip_plot": dt.STRIP_TIP,
            "map_plot": dt.MAP_TIP,
            "orders_plot": dt.ORDERS_TIP,
            "spectrum_plot": dt.SPECTRUM_TIP,
            "cepstrum_plot": dt.CEPSTRUM_TIP,
            "envelope_plot": dt.ENVELOPE_TIP,
            "orbit_plot": dt.ORBIT_TIP,
            "trend_plot": dt.TREND_TIP,
            "bode_plot": dt.BODE_TIP,
        },
        "problems": [_problem(p) for p in dt.PROBLEMS],
    }


def test_page() -> dict[str, Any]:
    from . import modal_test_trials as mt

    return {
        "about": "The Virtual modal test's Things to try, tips and practice problems' names "
        "(course/modal_test_trials.py), for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in mt.TRIALS],
        "tips": mt.TIPS
        | {f"method_{m.name.lower()}": tip for m, tip in mt.METHOD_TIPS.items()}
        | {
            "chain": mt.CHAIN_TIP,
            "shape_plot": mt.SHAPE_TIP,
            "strip_plot": mt.STRIP_TIP,
            "block_plot": mt.BLOCK_TIP,
            "frf_plot": mt.FRF_TIP,
        },
        "problems": [_problem(p) for p in mt.PROBLEMS],
    }


def oma_page() -> dict[str, Any]:
    from . import oma_trials as ot

    return {
        "about": "Operational modal analysis's Things to try, tips and practice problems' names "
        "(course/oma_trials.py), for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in ot.TRIALS],
        "tips": ot.TIPS
        | {
            "chain": ot.CHAIN_TIP,
            "forces_plot": ot.FORCES_TIP,
            "strip_plot": ot.STRIP_TIP,
            "spectrum_plot": ot.SV_TIP,
            "modes_table": ot.MODES_TIP,
            "efdd_plot": ot.EFDD_TIP,
            "stabilization_plot": ot.STAB_TIP,
        },
        "problems": [_problem(p) for p in ot.PROBLEMS],
    }


def updating_page() -> dict[str, Any]:
    from . import updating_trials as ut

    return {
        "about": "Model updating's Things to try, tips and practice problems' names (course/updating_trials.py), "
        "for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in ut.TRIALS],
        "tips": ut.TIPS
        | {
            "chains": ut.CHAINS_TIP,
            "forces_plot": ut.FORCES_TIP,
            "trace_plot": ut.TRACE_TIP,
            "mac_plot": ut.MAC_TIP,
            "pairs_table": ut.PAIRS_TIP,
            "error_plot": ut.ERROR_TIP,
            "auto_plot": ut.AUTO_TIP,
            "comac_plot": ut.COMAC_TIP,
            "factor_plot": ut.FACTOR_TIP,
            "cost_plot": ut.COST_TIP,
            "sensitivity_plot": ut.SENSITIVITY_TIP,
            "speed": ut.SPEED_TIP,
            "reset": ut.RESET_TIP,
        },
        "problems": [_problem(p) for p in ut.PROBLEMS],
    }


def planning_page() -> dict[str, Any]:
    from . import planning_trials as pt

    return {
        "about": "Test planning's Things to try, tips and practice problems' names (course/planning_trials.py), "
        "for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in pt.TRIALS],
        "tips": pt.TIPS
        | {
            "chain": pt.CHAIN_TIP,
            "forces_plot": pt.FORCES_TIP,
            "trace_plot": pt.TRACE_TIP,
            "shapes_plot": pt.SHAPES_TIP,
            "ods_plot": pt.ODS_TIP,
            "spectrum_plot": pt.SPECTRUM_TIP,
            "parts_plot": pt.PARTS_TIP,
            "steps_table": pt.STEPS_TIP,
            "compare_table": pt.COMPARE_TIP,
            "auto_table": pt.AUTO_TIP,
            "reset": pt.RESET_TIP,
        },
        "problems": [_problem(p) for p in pt.PROBLEMS],
    }


def variability_page() -> dict[str, Any]:
    from . import variability_trials as vt

    return {
        "about": "Variability's Things to try, tips and practice problems' names (course/variability_trials.py), "
        "for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in vt.TRIALS],
        "tips": vt.TIPS
        | {
            "ring": vt.RING_TIP,
            "forces_plot": vt.FORCES_TIP,
            "trace_plot": vt.TRACE_TIP,
            "blades_plot": vt.BLADES_TIP,
            "frf_plot": vt.FRF_TIP,
            "hist_plot": vt.HIST_TIP,
            "modes_plot": vt.MODES_TIP,
            "forced_plot": vt.FORCED_TIP,
            "reset": vt.RESET_TIP,
        },
        "problems": [_problem(p) for p in vt.PROBLEMS],
    }


def shock_page() -> dict[str, Any]:
    from . import shock_trials as st

    return {
        "about": "Shock and earthquakes' Things to try, tips and practice problems' names (course/shock_trials.py), "
        "for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in st.TRIALS],
        "tips": st.TIPS
        | {
            "table": st.TABLE_TIP,
            "forces_plot": st.FORCES_TIP,
            "trace_plot": st.TRACE_TIP,
            "dots_plot": st.DOTS_TIP,
            "spectrum_plot": st.SPECTRUM_TIP,
            "building_plot": st.BUILDING_TIP,
            "design_plot": st.DESIGN_TIP,
        },
        "problems": [_problem(p) for p in st.PROBLEMS],
    }


def quarter_car_page() -> dict[str, Any]:
    from . import quarter_car_trials as qt

    return {
        "about": "The Quarter-car's Things to try, tips and practice problems' names (course/quarter_car_trials.py), "
        "for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in qt.TRIALS],
        "tips": qt.TIPS
        | {
            "car": qt.CAR_TIP,
            "forces_plot": qt.FORCES_TIP,
            "trace_plot": qt.TRACE_TIP,
            "psd_plot": qt.PSD_TIP,
            "trade_plot": qt.TRADE_TIP,
            "half_plot": qt.HALF_TIP,
        },
        "problems": [_problem(p) for p in qt.PROBLEMS],
    }


def acoustics_page() -> dict[str, Any]:
    from . import acoustics_trials as at

    return {
        "about": "Vibro-acoustics' Things to try, tips and practice problems' names (course/acoustics_trials.py), for "
        "the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in at.TRIALS],
        "tips": at.TIPS
        | {
            "panel": at.PANEL_TIP,
            "slice": at.SLICE_TIP,
            "forces_plot": at.FORCES_TIP,
            "trace_plot": at.TRACE_TIP,
            "sigma_plot": at.SIGMA_TIP,
            "waves_plot": at.WAVES_TIP,
            "tl_plot": at.TL_TIP,
            "eta_plot": at.ETA_TIP,
            "power_plot": at.POWER_TIP,
        },
        "problems": [_problem(p) for p in at.PROBLEMS],
    }


def fatigue_page() -> dict[str, Any]:
    from . import fatigue_trials as ft

    return {
        "about": "Fatigue's Things to try, tips and practice problems' names (course/fatigue_trials.py), for the port. "
        "Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in ft.TRIALS],
        "tips": ft.TIPS
        | {
            "chain": ft.CHAIN_TIP,
            "forces_plot": ft.FORCES_TIP,
            "trace_plot": ft.TRACE_TIP,
            "rainflow_plot": ft.RAINFLOW_TIP,
            "ranges_plot": ft.RANGES_TIP,
            "sn_plot": ft.SN_TIP,
            "damage_plot": ft.DAMAGE_TIP,
        },
        "problems": [_problem(p) for p in ft.PROBLEMS],
    }


def duffing_page() -> dict[str, Any]:
    from . import duffing_trials as dt

    return {
        "about": "Duffing & Mathieu's Things to try, tips and practice problems' names (course/duffing_trials.py), for "
        "the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in dt.TRIALS],
        "tips": dt.TIPS
        | {
            "strip_plot": dt.STRIP_TIP,
            "forces_plot": dt.FORCES_TIP,
            "response_plot": dt.RESPONSE_TIP,
            "phase_plot": dt.PHASE_TIP,
            "chart_plot": dt.CHART_TIP,
        },
        "problems": [_problem(p) for p in dt.PROBLEMS],
    }


def fluid_page() -> dict[str, Any]:
    from . import fluid_trials as ft

    return {
        "about": "Fluid–structure's Things to try, tips and practice problems' names (course/fluid_trials.py), for "
        "the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in ft.TRIALS],
        "tips": ft.TIPS
        | {
            "strip_plot": ft.STRIP_TIP,
            "forces_plot": ft.FORCES_TIP,
            "added_plot": ft.ADDED_TIP,
            "ratio_plot": ft.RATIO_TIP,
            "slosh_plot": ft.SLOSH_TIP,
            "damper_plot": ft.DAMPER_TIP,
        },
        "problems": [_problem(p) for p in ft.PROBLEMS],
    }


def self_excited_page() -> dict[str, Any]:
    from . import self_excited_trials as st

    return {
        "about": "Self-excited vibration's Things to try, tips and practice problems' names "
        "(course/self_excited_trials.py), for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in st.TRIALS],
        "tips": st.TIPS
        | {
            "strip_plot": st.STRIP_TIP,
            "forces_plot": st.FORCES_TIP,
            "zeta_plot": st.ZETA_TIP,
            "freq_plot": st.FREQ_TIP,
            "amplitude_plot": st.AMPLITUDE_TIP,
            "ratio_plot": st.RATIO_TIP,
            "phase_plot": st.PHASE_TIP,
        },
        "problems": [_problem(p) for p in st.PROBLEMS],
    }


def active_control_page() -> dict[str, Any]:
    from . import active_control_trials as at

    return {
        "about": "Active control's Things to try, tips and practice problems' names (course/active_control_trials.py), "
        "for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in at.TRIALS],
        "tips": at.TIPS
        | {
            "chain": at.CHAIN_TIP,
            "forces_plot": at.FORCES_TIP,
            "trace_plot": at.TRACE_TIP,
            "damping_plot": at.DAMPING_TIP,
            "locus_plot": at.LOCUS_TIP,
            "response_plot": at.RESPONSE_TIP,
        },
        "problems": [_problem(p) for p in at.PROBLEMS],
    }


def rotor_measurements_page() -> dict[str, Any]:
    from . import rotor_measurements_trials as rt

    return {
        "about": "Rotor measurements' Things to try, tips and practice problems' names "
        "(course/rotor_measurements_trials.py), for the port. Written by scripts/export_native_data.py.",
        "trials": [_trial(t) for t in rt.TRIALS],
        "tips": rt.TIPS
        | {
            "builder_link": rt.BUILDER_LINK,
            "trials": rt.TRIALS_TIP,
            "load": rt.LOAD_TIP,
            "reset": rt.RESET_TIP,
            "keep": rt.KEEP_TIP,
            "clear_kept": rt.CLEAR_KEPT_TIP,
            "clear_picks": rt.CLEAR_PICKS_TIP,
            "keep_mac": rt.KEEP_MAC_TIP,
            "clear_mac": rt.CLEAR_MAC_TIP,
            "bode_plot": rt.BODE_TIP,
            "polar_plot": rt.POLAR_TIP,
            "slope_plot": rt.SLOPE_TIP,
            "circle_plot": rt.CIRCLE_TIP,
            "fit_plot": rt.FIT_TIP,
            "stabilization_plot": rt.STAB_TIP,
            "pole_table": rt.POLE_TIP,
            "mac_plot": rt.MAC_TIP,
            "auto_table": rt.AUTO_TIP,
            "waves_plot": rt.WAVE_TIP,
            "end_view": rt.END_TIP,
        },
        "problems": [_problem(p) for p in rt.PROBLEMS],
    }


PORTED = {
    "sdof_page.json": sdof_page,
    "rotor_page.json": rotor_page,
    "stability_page.json": stability_page,
    "bearings_page.json": bearings_page,
    "rotor_builder_page.json": rotor_builder_page,
    "pendulum_page.json": pendulum_page,
    "isolation_page.json": isolation_page,
    "forcing_page.json": forcing_page,
    "deriving_page.json": deriving_page,
    "bases_page.json": bases_page,
    "state_page.json": state_page,
    "rigid_body_page.json": rigid_body_page,
    "sim_page.json": sim_page,
    "frf_page.json": frf_page,
    "mounts_page.json": mounts_page,
    "coupling_page.json": coupling_page,
    "cms_page.json": cms_page,
    "integration_page.json": integration_page,
    "continuum_page.json": continuum_page,
    "frame_page.json": frame_page,
    "signals_page.json": signals_page,
    "random_page.json": random_page,
    "gyroscope_page.json": gyroscope_page,
    "torsional_page.json": torsional_page,
    "diagnostics_page.json": diagnostics_page,
    "test_page.json": test_page,
    "oma_page.json": oma_page,
    "rotor_measurements_page.json": rotor_measurements_page,
    "updating_page.json": updating_page,
    "planning_page.json": planning_page,
    "variability_page.json": variability_page,
    "shock_page.json": shock_page,
    "quarter_car_page.json": quarter_car_page,
    "fatigue_page.json": fatigue_page,
    "acoustics_page.json": acoustics_page,
    "duffing_page.json": duffing_page,
    "fluid_page.json": fluid_page,
    "self_excited_page.json": self_excited_page,
    "active_control_page.json": active_control_page,
}  # the pages the port runs, by file


NOTES_PARTS = ("trials", "presets")  # the part a page's notes list its Things to try in, which the Rust writes
# Parts the Rust writes itself: the keys, from `keys.json`, as the platform it runs on writes them (⌘ on a Mac).
RUST_PARTS = ("keys",)


def notes() -> dict[str, Any]:
    """What the Rust exporter of the notes (`native/notes`) takes from the Python: every page's notes file and the
    parts its module fills in that the Rust doesn't make itself (the course map, the keys, a table worked out), the
    glossary's, the symbols and the references. The trials' part it writes from `<page>.json`'s trials."""
    from . import abbreviations, references
    from .notation import SYMBOLS, glossary_html
    from .trials_text import trials_html

    pages: dict[str, Any] = {}
    for attr in links.order():
        module = links.page_module(attr)
        name = re.search(r'load_notes\(\s*"(\w+)"', inspect.getsource(module))
        assert name, f"{attr}: no load_notes in {module.__name__}"
        parts = links.LOADED[name.group(1)]
        listed = trials_html(getattr(module, "TRIALS", ()))
        trials = [k for k in NOTES_PARTS if parts.get(k) == listed]
        pages[attr] = {
            "file": name.group(1),
            "trials": trials[0] if trials else None,
            "parts": {k: v for k, v in sorted(parts.items()) if k not in trials and k not in RUST_PARTS},
        }
    pages["glossary"] = {
        "file": "glossary",
        "trials": None,
        "parts": {"abbreviations": abbreviations.abbreviations_html(), "glossary": glossary_html()},
    }
    return {
        "about": "The notes' files and the parts their modules fill in, the symbols and the references, for the Rust "
        "exporter (native/notes). Written by scripts/export_native_data.py.",
        "pages": pages,
        "page_titles": links.PAGE_TITLES,
        "symbols": [dataclasses.asdict(s) for s in SYMBOLS],
        "references": [dataclasses.asdict(r) for r in references.REFERENCES],
    }


def figures() -> dict[str, str]:
    """Every figure the notes show, by its name, as the exported notes show it (`figures.exported`): frozen here
    for the Rust exporter, until each figure is drawn in Rust (#950 B2)."""
    from . import figures as registry

    for attr in links.order():
        links.page_module(attr)  # registers its notes' figures
    names = sorted(key.removeprefix("fig:") for key in registry.FIGURES)
    return {name: registry.exported(name) for name in names}


def texts() -> dict[str, str]:
    """Each file's name and its text: JSON, and the figures' SVG."""
    made = {"course.json": course(), "themes.json": themes(), "keys.json": keys()}
    made.update({name: make() for name, make in PORTED.items()})
    made["notes.json"] = notes()
    out = {name: json.dumps(data, indent=2, ensure_ascii=False) + "\n" for name, data in made.items()}
    out.update({f"figures/{name}.svg": svg + "\n" for name, svg in figures().items()})
    return out


def write(folder: Path = FOLDER) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, text in texts().items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written
