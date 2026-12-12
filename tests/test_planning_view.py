"""Test planning's view model (`view_models/planning.py`): the state resolved on a chain, the placement and its
panels, a sensor toggled by hand, the ODS built live and settling onto the steady one, and every trial's numbers."""

from __future__ import annotations

import numpy as np
import pytest

from vib_tutorial.core.modal import mac
from vib_tutorial.core.model import ChainSystem
from vib_tutorial.core.test_planning import Method, at_phase, ods, ods_parts, place, quality, undamped_modes
from vib_tutorial.course.planning_trials import EIGHT, OPENING, TRIALS
from vib_tutorial.view_models import planning as v

UNIFORM = EIGHT


def trial(name: str) -> v.PlanningState:
    return next(t for t in TRIALS if t.name.startswith(name))


def run(t: v.PlanningState, seconds: float, system: ChainSystem | None = None):
    system = t.chain() or system or ChainSystem.uniform()
    s = v.resolve(t, system)
    p = v.plan(s, system)
    live = v.live(s, system, p)
    while live.t < seconds:
        live.advance(5.0)
    return s, p, live


def test_the_opening_resolves_on_the_chain_it_follows():
    four = ChainSystem.uniform()
    s = v.resolve(OPENING, four)
    assert (s.force, s.reference, s.targets, s.sensors) == (3, 3, 3, 3)
    assert s.hz == pytest.approx(round(float(undamped_modes(four)[0][0]), 3))
    assert v.resolve(s, four) == s
    s, p, live = run(OPENING, 0.0, four)
    assert live.t == 0 and not live.z.any() and v.ods_view(live, p).empty
    assert "Waiting for a whole period" in v.readout(live, v.ods_view(live, p))
    assert "Targets: the lowest 3 modes" in v.info(p)


def test_a_click_puts_a_sensor_on_by_hand_and_takes_it_off():
    s = v.resolve(trial("Three sensors"), EIGHT)
    p = v.plan(s, EIGHT)
    assert p.sensors == (1, 4, 7)
    on = v.toggled(s, p, 0)
    assert on.method is Method.HAND and on.hand == (0, 1, 4, 7) and on.sensors == 4
    off = v.toggled(on, v.plan(on, EIGHT), 4)
    assert off.hand == (0, 1, 7)
    two = v.resolve(v.PlanningState("", "", method=Method.HAND, hand=(0, 7)), EIGHT)
    pv = v.placement_view(v.plan(two, EIGHT))
    assert "singular" in pv.summary and not pv.steps.rows and "no steps" in pv.steps_note


def test_the_placement_panels():
    s = v.resolve(trial("Three sensors"), EIGHT)
    pv = v.placement_view(v.plan(s, EIGHT))
    assert len(pv.modes) == 3 and pv.modes[0].sensors.x.tolist() == [2.0, 5.0, 8.0]
    assert "Fisher information 10.5 %" in pv.summary and "0.041" in pv.summary
    assert [row[-1].text for row in pv.steps.rows] == ["m1", "m6", "m4", "m7", "m3", ""]
    dropped = [c for c in pv.steps.rows[0] if c.role == "force"]
    assert len(dropped) == 1 and dropped[0].text == "0.223"
    assert pv.compare.head == ("", "Here", "EfI", "EfI × DPR", "Evenly")
    assert pv.compare.rows[0][4].text == "m3, m5, m8" and pv.auto_mac.rows[0][1].text == "1"
    fewer = v.plan(v.resolve(v.PlanningState("", "", sensors=2), EIGHT), EIGHT)
    assert fewer.raised and len(fewer.sensors) == 3 and "needs a sensor per target" in v.placement_view(fewer).summary


def test_the_ods_builds_live_and_settles_onto_the_steady_one():
    t = trial("An ODS at mode 2")
    _, p, live = run(t, 3.0)
    early = v.ods_view(live, p)
    assert early.error > v.SETTLED and "Building" in v.readout(live, early)
    while live.t < 200.0:
        live.advance(10.0)
    late = v.ods_view(live, p)
    assert late.error < v.SETTLED and late.mode == 1 and late.macs[1] == pytest.approx(0.999, abs=5e-4)
    assert v.readout(live, late).startswith("Settled.")
    assert late.measured.x.tolist() == [2.0, 5.0, 8.0]
    assert late.measured.y == pytest.approx(late.ods.y[[2, 5, 8]], abs=1e-9)  # a ratio back on the ODS's scale
    dots = v.spectrum_dots(live)
    exact = np.abs(ods(EIGHT, 7, t.hz))
    assert dots.y == pytest.approx(exact, rel=0.02)
    parts = v.parts_view(live)
    assert parts.parts.y.argmax() == 1 and "mode 2 leads" in parts.note


def test_a_quiet_reference_is_flagged_and_the_pictures_are_drawn():
    t = trial("A reference that hardly moves")
    _, p, live = run(t, 150.0)
    view = v.ods_view(live, p)
    text = v.readout(live, view)
    assert "The reference, mass 1, moves 3.15 % as much as the most" in text and "up to 31.8 times" in text
    picture = v.chain_picture(live)
    assert picture.driven == 3 and picture.reference == 0 and picture.sensors == (1, 4, 7) and picture.peak > 0
    assert v.chain_picture(live, at=live.t - 1.0).x.shape == (8,)
    body = v.free_body(live, 3)
    assert "drive" in [a.name for a in body.arrows] and "drive" not in [a.name for a in v.free_body(live, 0).arrows]
    tv = v.trace(live, 3)
    assert tv.picked.x.size and tv.top > 0
    curves = v.spectrum_curves(live, p)
    assert len(curves) == 8 and curves[0][1] == "mass.0"


def test_the_trials_notes():
    """Each trial's numbers, the steady ODS's and the placement's (the live run settles onto them)."""
    by = {t.name: t for t in TRIALS}
    hz, phi = undamped_modes(UNIFORM)
    assert hz[:3] == pytest.approx([0.929, 2.755, 4.487], abs=5e-4)
    T = phi[:, :3]

    def placed(t):
        assert t.system().n == 8
        p = place(T, hz[:3], t.method, t.sensors, t.hand)
        return p, quality(T, p.sensors)

    p, q = placed(by["Three sensors by effective independence"])
    assert [s.dropped + 1 for s in p.steps] == [1, 6, 4, 7, 3] and list(p.sensors + 1) == [2, 5, 8]
    assert 100 * q.information == pytest.approx(10.5, abs=0.05)
    assert q.noise == pytest.approx([1.61, 1.55, 1.29], abs=0.005) and q.worst == pytest.approx(0.041, abs=5e-4)

    p, q = placed(by["Evenly spaced isn't as good"])
    assert list(p.sensors + 1) == [3, 5, 8]
    assert 100 * q.information == pytest.approx(7.75, abs=0.005)
    assert q.auto_mac[1, 2] == pytest.approx(0.188, abs=5e-4) and q.worst == q.auto_mac[1, 2]

    p, q = placed(by["Sensors bunched at the ground"])
    assert list(p.sensors + 1) == [1, 2, 3]
    assert q.auto_mac[0, 1] == pytest.approx(0.976, abs=5e-4)
    assert q.information == pytest.approx(7.8e-7, abs=5e-9) and q.noise[0] == pytest.approx(240, abs=0.5)

    t = by["One sensor more"]
    p, q = placed(t)
    assert list(p.sensors + 1) == [2, 3, 5, 8] and 100 * q.information == pytest.approx(19.9, abs=0.05)
    assert q.noise[1] == pytest.approx(1.23, abs=0.005)

    t = by["An ODS at mode 2's frequency"]
    assert t.hz == pytest.approx(hz[1], abs=5e-4)
    x = ods(t.system(), t.force, t.hz)
    assert mac(x, phi[:, 1]) == pytest.approx(0.999, abs=5e-4)
    size = np.max(np.abs(ods_parts(t.system(), t.force, t.hz)), axis=0)
    assert size[1] / np.delete(size, 1).max() == pytest.approx(49.5, abs=0.05)

    t = by["Between two modes: a mix"]
    assert t.hz == pytest.approx(0.5 * (hz[0] + hz[1]), abs=5e-4)
    x = ods(t.system(), t.force, t.hz)
    assert (mac(x, phi[:, 0]), mac(x, phi[:, 1])) == pytest.approx((0.734, 0.249), abs=5e-4)
    parts = ods_parts(t.system(), t.force, t.hz)
    size = np.max(np.abs(parts), axis=0) / np.max(np.abs(x))
    assert size[:2] == pytest.approx([0.86, 0.50], abs=0.005)
    assert np.real(parts[7, 0] * np.conj(parts[7, 1])) < 0  # opposite phase

    t = by["Move the force"]
    x = ods(t.system(), t.force, t.hz)
    assert (mac(x, phi[:, 0]), mac(x, phi[:, 1])) == pytest.approx((0.650, 0.331), abs=5e-4)
    shape = at_phase(x)
    shape *= np.sign(shape[7])
    assert np.all(np.abs(shape[:4]) < 0.1 * np.abs(shape).max()) and np.all(shape[4:] > 0)

    t = by["A reference that hardly moves"]
    x = ods(t.system(), t.force, t.hz)
    ratio = abs(x[t.reference]) / np.abs(x).max()
    assert 100 * ratio == pytest.approx(3.2, abs=0.05) and np.abs(x).max() == pytest.approx(abs(x[7]))
    assert 1 / ratio == pytest.approx(32, abs=0.5)
