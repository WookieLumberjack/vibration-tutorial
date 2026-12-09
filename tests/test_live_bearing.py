"""The Bearings page's model (#478 Phase 5): the live rotor watched at journal A (`view_models/live_bearing.py`), its
panels (`view_models/bearings.py`), and its trials and problems (`course/bearings_trials.py`)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vib_tutorial.core.fluid_bearing import pi_film
from vib_tutorial.core.rotor import XA, XD
from vib_tutorial.core.rotor_simulator import RPM
from vib_tutorial.core.rotor_stability import least_damped, stability_onset
from vib_tutorial.course.bearings_trials import JOURNAL, MAGNETIC, PROBLEMS, SHAKE, TRIALS, BearingsTrial
from vib_tutorial.view_models import bearings as view
from vib_tutorial.view_models.live_bearing import COL, LiveBearing


def trial(name: str) -> BearingsTrial:
    return next(t for t in TRIALS if t.name == name)


def run(live: LiveBearing, until: float) -> None:
    while live.t < until - 1e-9 and not live.tripped:
        if not live.advance(min(0.05, until - live.t)):  # less than half a step left
            break


def held(t: BearingsTrial, rpm: float | None = None, seconds: float = 2.0) -> LiveBearing:
    """The trial's rotor, at its speed (or `rpm`) from the start, held `seconds`."""
    live = LiveBearing(t.system(), t.running_rpm() if rpm is None else rpm)
    live.sim.omega = live.sim.target  # already at speed: no run-up
    run(live, seconds)
    return live


def test_the_journal_settles_where_the_film_holds_its_load_and_lands_a_locus_point():
    t = trial("Off center, sideways")
    s = t.system()
    film = view.film_at(s)
    assert film is not None and film.load == pytest.approx(5.886)
    st = film.on_rotor(1000 / RPM)
    assert (round(st.eccentricity, 3), round(math.degrees(st.attitude))) == (0.478, 55)
    live = held(t)
    assert len(live.loci) == 1
    p = live.loci[0]
    assert p.rpm == pytest.approx(1000.0) and not p.stale
    assert (p.x, p.y) == pytest.approx(st.position(), abs=2e-3)
    v = view.fluid_film(live, True)
    assert v.x.tolist() == pytest.approx([p.x]) and v.theory_x.size == view.LOCUS_POINTS
    assert v.eccentricity == pytest.approx(0.478, abs=1e-3) and "ε = 0.478" in v.note
    assert np.allclose(v.k, st.k) and np.allclose(v.c, st.c)
    live.set_system(s.with_(disc_mass=2.0))
    assert live.loci[0].stale


def test_up_the_locus_the_short_bearings_one_curve():
    s = trial("Up the locus").system()
    film = view.film_at(s)
    assert film is not None
    at = {rpm: film.on_rotor(rpm / RPM) for rpm in (500, 3000)}
    assert (round(at[500].eccentricity, 2), round(math.degrees(at[500].attitude))) == (0.61, 46)
    assert (round(at[3000].eccentricity, 3), round(math.degrees(at[3000].attitude))) == (0.248, 72)
    tx, ty = view.theory_locus(400)
    for st in at.values():  # every place lies on the one curve
        x, y = st.position()
        assert np.hypot(tx - x, ty - y).min() < 5e-3


def test_a_heavier_rotor_or_thinner_oil_sinks_the_journal():
    s = trial("A heavier rotor").system()
    film = view.film_at(s)
    assert film is not None and round(film.load, 1) == 20.6
    st = film.on_rotor(1000 / RPM)
    assert (round(st.eccentricity, 3), round(math.degrees(st.attitude))) == (0.697, 39)
    thin = view.film_at(BearingsTrial(viscosity=0.01).system())
    assert thin is not None and round(thin.on_rotor(1000 / RPM).eccentricity, 3) == 0.675


def test_the_whips_onset_and_a_loaded_film_resisting_it():
    o = stability_onset(trial("Push it, past the onset").system(), 6000 / RPM)
    assert o is not None and round(o.omega * RPM) == 3576
    loaded = BearingsTrial(bearing_length=2.5e-3, clearance=30e-6).system()
    o = stability_onset(loaded, 10_000 / RPM)
    assert o is not None and round(o.omega * RPM) == 7134  # the prediction's
    film = view.film_at(loaded)
    assert film is not None and round(film.on_rotor(4000 / RPM).eccentricity, 2) == 0.79


@pytest.mark.slow
def test_pushed_below_the_onset_it_returns_and_past_it_whips_near_the_wall():
    t = trial("Push it, past the onset")
    live = held(t, 3000.0, 1.0)
    place = complex(live.journal_value("x"), live.journal_value("y"))
    live.hand(-2j)
    assert live.sim.hand_at == XA
    run(live, 1.2)
    assert abs(complex(live.journal_value("x"), live.journal_value("y")) - place) > 0.05 * 15e-6  # pushed off
    live.hand(0)
    run(live, 3.0)
    _, rows = live.journal.window(0.5)
    z = rows[:, COL["x"]] + 1j * rows[:, COL["y"]]
    assert np.abs(z - z.mean()).max() < 0.05 * 15e-6  # back at its place
    whip = held(t, 4000.0, 16.0)
    t_, rows = whip.journal.window(2.0)
    z = rows[:, COL["x"]] + 1j * rows[:, COL["y"]]
    z = z - z.mean()
    assert np.abs(z).max() > 0.9 * 15e-6  # circling nearly at its wall
    f = np.fft.fftfreq(z.size, t_[1] - t_[0])
    assert 24.0 < f[np.argmax(np.abs(np.fft.fft(z)))] < 27.0  # about 25 Hz, not ½X's 33.3


def test_the_hand_pushes_the_journal_not_the_disk():
    live = held(trial("Off center, sideways"), seconds=0.5)
    live.hand(-3j)
    run(live, 0.7)
    f = live.sim.force(0.0, live.sim.omega, 0.0)
    live.hand(0)
    g = live.sim.force(0.0, live.sim.omega, 0.0)
    assert (f - g)[XA + 4] == pytest.approx(-3.0) and (f - g)[XD + 4] == 0


def test_the_pressure_drawn_carries_the_films_force():
    live = held(trial("Off center, sideways"), seconds=0.5)
    b = view.body(live)
    assert b.film and b.size == 15e-6 and b.pressure.min() >= 0 and b.peak > 0
    film = view.film_at(live.system)
    assert film is not None
    x, y = live.journal_value("x"), live.journal_value("y")
    vx, vy = live.journal_value("vx"), live.journal_value("vy")
    theta, p = view.pressure(film, x, y, vx, vy, live.sim.omega, 4000)
    # along the bearing the pressure is a parabola, its mean 2/3 of the middle's
    d = film.radius * 2 * math.pi / theta.size
    fx, fy = -(2 / 3) * film.length * d * np.array([p @ np.cos(theta), p @ np.sin(theta)])
    k, c = film.film_scale, film.clearance
    exact = pi_film(k, c, x, y, vx, vy, live.sim.omega)[:2]
    assert (fx, fy) == pytest.approx(exact, rel=1e-3)
    assert live.journal_value("fy") == pytest.approx(exact[1], rel=1e-6)


def test_magnets_hold_the_journal_at_the_center_with_a_steady_current():
    t = trial("Held in the middle")
    live = held(t, seconds=3.0)
    m = live.system.bearing_a.magnet
    assert m is not None
    _, rows = live.journal.window(1.0)
    assert np.abs(rows[:, COL["x"]] + 1j * rows[:, COL["y"]]).max() < 10e-6
    weight = abs(live.system.bearing_loads[0]) / m.current_gain
    assert round(weight, 2) == 0.29
    assert rows[:, COL["iy"]].mean() == pytest.approx(weight, abs=0.01)  # up
    b = view.body(live)
    assert not b.film and b.currents[2] > m.bias > b.currents[3]  # added to the upper magnet, taken from the lower
    sag = BearingsTrial(preset=MAGNETIC, ki=0.0).system()
    assert round(-sag.static_state(0.0)[4] * 1e6) == 117  # the prediction's: 117 µm low


def test_too_little_gain_lands_the_journal():
    t = trial("Too little gain")
    m = t.system().bearing_a.magnet
    assert m is not None and round(m.negative_stiffness / 1e3, 1) == 20.1
    assert m.negative_stiffness / m.current_gain == pytest.approx(1000.0)  # 1 A/mm
    live = LiveBearing(t.system(), 0.0)
    run(live, 2.0)
    assert live.landed and live.tripped and live.t < 1.5
    assert view.readout(live).startswith("Landed")


def test_the_shaker_lands_the_magnets_dynamic_stiffness():
    t = trial("A slow amplifier")
    live = LiveBearing(t.system(), 0.0)
    live.shake(SHAKE, t.shake_hz or 0.0)
    run(live, 1.0)
    assert len(live.stiffness) == 1
    p = live.stiffness[0]
    m = live.system.bearing_a.magnet
    assert m is not None
    k, c = m.equivalent(100.0)
    assert (p.k, p.c) == pytest.approx((float(k), float(c)), rel=5e-3)
    assert (round(p.k / 1e3, 1), round(p.c, 1)) == (58.8, 85.9)
    v = view.magnetic(live, True)
    assert v.hz.tolist() == [100.0] and v.theory_hz.size == view.THEORY_POINTS
    assert round(v.band[1]) == 1297 and "1297 Hz" in v.note.replace(",", "")
    assert m.equivalent(1500.0)[1] < 0
    live.set_system(live.system.with_(disc_mass=2.0))
    assert live.stiffness[0].stale
    slow = BearingsTrial(preset=MAGNETIC, amplifier_hz=100.0).system()
    zeta, hz, _ = least_damped(slow, 0.0)
    assert zeta < 0 and round(hz) == 107
    assert slow.bearing_a.magnet is not None and math.isnan(slow.bearing_a.magnet.damped_band()[0])


def test_the_boxes_change_both_bearings():
    s = BearingsTrial().system()
    assert [b.label for b in view.element_boxes(s, 1)][2] == "Clearance c:"
    s2 = view.edited(s, 1, 2, 25.0)
    assert s2.bearing_a.film is not None and s2.bearing_b.film is not None
    assert s2.bearing_a.film.clearance == s2.bearing_b.film.clearance == pytest.approx(25e-6)
    m = BearingsTrial(preset=MAGNETIC).system()
    assert view.element_boxes(m, 1)[0].value == pytest.approx(3.5)  # A/mm
    m2 = view.edited(m, 1, 0, 0.8)
    assert m2.bearing_a.magnet is not None and m2.bearing_a.magnet.kp == pytest.approx(800.0)
    assert view.edited(s, 0, 0, 4.0).disc_mass == 4.0


def test_the_trials_build_and_start():
    assert 5 <= len(TRIALS) <= 8
    for t in TRIALS:
        s = t.system()
        assert (s.bearing_a.film is not None) == (t.preset == JOURNAL)
        assert t.note and t.running_rpm() >= 0 and t.top() > 0


@pytest.mark.parametrize("problem", PROBLEMS, ids=lambda p: p.key)
def test_the_problems(problem):
    for seed in range(8):
        q = problem.question(seed)
        if q.goal is None:
            assert math.isfinite(q.answer)
            continue
        assert q.setup is not None and q.design is not None
        assert not all(r.met for r in q.goal(BearingsTrial(**q.setup)))
        assert all(r.met for r in q.goal(BearingsTrial(**q.design)))
