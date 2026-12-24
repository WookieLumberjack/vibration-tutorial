"""Shock and earthquakes' view model (`view_models/shock.py`): the state resolved, the panels, and every number the
trials' notes quote, from the live run."""

from __future__ import annotations

import numpy as np
import pytest

from vib_tutorial.core.model import ChainSystem
from vib_tutorial.core.random_vibration import G
from vib_tutorial.core.seismic import GROUNDS, Design, Rule, design_sa
from vib_tutorial.course.shock_trials import FIVE_C, FIVE_K, FIVE_M, TRIALS
from vib_tutorial.view_models import shock as v

CHAIN = ChainSystem.uniform(4)


def run(state: v.ShockState, until: float):
    s = v.resolve(state, CHAIN)
    live = v.live(s, CHAIN)
    v.fire(live, s)
    while live.t < until:
        live.advance(1.0)
    return s, live


def by_name(name: str) -> v.ShockState:
    return next(t for t in TRIALS if t.name == name)


def test_the_state_resolves_from_the_building():
    s = v.resolve(v.ShockState("", ""), CHAIN)
    assert s.duration == 100.0  # 0.6 of mode 4's period, rounded
    assert v.resolve(v.ShockState("", "", mount=9, picked=-3), CHAIN).mount == 4
    assert v.building(v.ShockState("", "", bearings=True), CHAIN).n == 5
    assert v.nice(0.137) == 0.1 and v.nice(0.0031) == 0.002


def test_the_panels_before_and_after_a_shot():
    s = v.resolve(v.ShockState("", ""), CHAIN)
    live = v.live(s, CHAIN)
    assert v.spectrum_view(live) is None and v.building_view(live, Rule.SRSS) is None
    assert v.readout(live, 0).startswith("Waiting") and v.trace(live, 0).picked.x.size == 0
    picture = v.table_picture(live, 3)
    assert picture.reeds.x.size == 3 * 12 and len(picture.spots) == 4 + 12
    _, live = run(s, 1.0)
    fb = v.free_body(live, 4)
    assert fb.net.value == pytest.approx(live.accelerations()[4])  # 1 kg: the net is the acceleration
    d = v.dots(live, 4)
    assert d.reached.x.size == 12 and len(d.modes) == 4
    tr = v.trace(live, 4)
    assert tr.end == pytest.approx(0.1) and tr.top >= 10.0
    scrubbed = v.table_picture(live, 4, at=0.05)
    assert scrubbed.tips.x.size == 12
    on_floor = v.table_picture(v.live(v.resolve(v.ShockState("", "", mount=2), CHAIN), CHAIN), 0)
    assert on_floor.shelf.x.size == 2 and on_floor.reeds.y[0] == pytest.approx(2.0)


def test_the_spectrum_tab_is_what_the_dots_land_on():
    _, live = run(v.ShockState("", ""), 1.0)
    sv = v.spectrum_view(live)
    assert sv is not None and sv.peak == pytest.approx(10.0, rel=1e-3)
    dense = np.interp(np.log(live.freqs), np.log(sv.maximax.x), sv.maximax.y)
    assert live.peaks.maximax / G == pytest.approx(dense, rel=0.02)


def test_the_design_tab():
    s = v.ShockState("", "", quake=True, masses=FIVE_M, springs=FIVE_K, dampers=FIVE_C)
    dv = v.design_view(s, CHAIN)
    d = Design(0.3, GROUNDS[2], 0.05)
    assert dv.target.y == pytest.approx(design_sa(d, dv.target.x) / G)
    assert dv.modes.x[0] == pytest.approx(0.987, abs=0.001) and dv.shear == pytest.approx(229.7e3, rel=1e-3)


def test_the_pulse_trials_notes():
    """Half-sine, the sawtooth, light damping, the component on the last mass, and the modes combined."""
    _, live = run(by_name("Half-sine"), 30.0)
    top = live.peaks.maximax / G
    f = live.freqs
    assert top[-1] == pytest.approx(10.1, abs=0.05) and top.max() == pytest.approx(16.5, abs=0.05)
    assert f[np.argmax(top)] == pytest.approx(8.1, abs=0.05) and top[0] == pytest.approx(3.69, abs=0.005)
    assert live.peaks.residual[0] > live.peaks.primary[0]
    assert abs(live.rec.velocity_change) == pytest.approx(6.24, abs=0.005)
    note = by_name("Half-sine").note
    assert all(x in note for x in ("10.1 g", "16.5 g at 8.1 Hz", "1.65 ×", "6.24 m/s", "3.69 g at 1 Hz"))

    _, live = run(by_name("Terminal-peak sawtooth"), 30.0)
    top = live.peaks.maximax / 98.0665
    assert top.max() == pytest.approx(1.14, abs=0.005) and top[7] == pytest.approx(1.03, abs=0.005)
    assert live.freqs[4] == pytest.approx(5.34, abs=0.01) and live.freqs[7] == pytest.approx(18.74, abs=0.01)

    _, live = run(by_name("Light damping, Q = 50"), 30.0)
    assert (live.peaks.maximax / 98.0665).max() == pytest.approx(1.74, abs=0.005)

    t = by_name("A component on the last mass")
    _, live = run(t, 40.0)
    top = live.peaks.maximax / G
    assert top[0] == pytest.approx(22.3, abs=0.05) and top[-1] == pytest.approx(9.1, abs=0.05)
    assert CHAIN.modes()[0] == pytest.approx([1.11, 3.18, 4.88, 5.98], abs=0.005)
    assert live.peaks.reached.all()

    _, live = run(by_name("Modes combined"), 30.0)
    bv = v.building_view(live, Rule.SRSS)
    assert bv is not None and bv.share[0] == pytest.approx(0.89, abs=0.005)
    assert {k: round(x) for k, x in bv.rules.items()} == {"ABS": 197, "SRSS": 154, "NRL": 186, "CQC": 154}
    assert bv.run.y[0] == pytest.approx(135, abs=0.5)


def test_the_earthquake_trials_notes():
    """Soft soil, a soft story and base isolation, on the five-story building (records' 1st)."""
    soft_soil = by_name("Soft soil")
    shears = {}
    for ground in (2, 3):
        s, live = run(v.ShockState("", "", **{**_quake(soft_soil), "ground": ground}), 30.0)
        dv = v.design_view(s, CHAIN)
        shears[ground] = (live.peaks.shear[0] / 1e3, dv.shear / 1e3)
        assert dv.modes.x[0] == pytest.approx(0.99, abs=0.005)
    assert shears[2] == pytest.approx((223, 230), abs=0.5) and shears[3] == pytest.approx((355, 357), abs=0.5)
    S, _, TC, _ = v.design(soft_soil).corners
    assert (S, TC) == pytest.approx((1.35, 0.8))

    s, live = run(by_name("A soft story"), 30.0)
    p = live.peaks
    assert v.design_view(s, CHAIN).modes.x[0] == pytest.approx(1.58, abs=0.005)
    assert p.shear[0] == pytest.approx(101e3, abs=500) and p.drift[0] == pytest.approx(0.101, abs=5e-4)
    assert p.floor[-1] == pytest.approx(0.151, abs=5e-4) and p.drift[0] / p.floor[-1] == pytest.approx(0.67, abs=0.005)
    _, fixed = run(v.ShockState("", "", **_quake(soft_soil)), 30.0)
    assert fixed.peaks.drift[0] == pytest.approx(0.045, abs=5e-4)

    s, live = run(by_name("Base isolation"), 30.0)
    p = live.peaks
    assert v.design_view(s, CHAIN).modes.x[0] == pytest.approx(2.94, abs=0.005)
    assert p.shear[1] == pytest.approx(56e3, abs=500) and p.drift[1] == pytest.approx(0.011, abs=5e-4)
    assert p.drift[0] == pytest.approx(0.184, abs=5e-4) and fixed.peaks.shear[0] == pytest.approx(223e3, abs=500)


def _quake(t: v.ShockState) -> dict:
    return dict(quake=True, masses=t.masses, springs=t.springs, dampers=t.dampers)
