"""Self-excited vibration's view model (`view_models/self_excited.py`) against runs of the live model, and every
trial's numbers against its run (no Qt)."""

import dataclasses
import math
import re

import numpy as np
import pytest

from vib_tutorial.course.self_excited_trials import TRIALS
from vib_tutorial.view_models import live_self as ls
from vib_tutorial.view_models import self_excited as v
from vib_tutorial.view_models.live_self import BELT, COL, GALLOP, VIV, WING
from vib_tutorial.view_models.self_excited import SelfTrial


def trial(name: str) -> SelfTrial:
    return next(t for t in TRIALS if t.name == name)


def started(t: SelfTrial) -> ls.LiveSelf:
    """The trial's body as the page starts it: let go from `start_mm` off rest."""
    live = ls.LiveSelf(t.params())
    if t.start_mm:
        live.hold(live.params.rest + 1e-3 * t.start_mm)
        live.let_go()
    return live


def onset(live: ls.LiveSelf, longest: float = 60.0) -> ls.OnsetPoint:
    while live.t < longest:
        live.advance(0.2)
        point = ls.onset_point(live)
        if point is not None:
            return point
    raise AssertionError("no onset landed")


def settled(live: ls.LiveSelf, longest: float = 900.0) -> ls.AmplitudePoint:
    end = live.t + longest
    while live.t < end:
        live.advance(1.0)
        point = ls.amplitude_point(live)
        if point is not None:
            return point
    raise AssertionError("no steady swing")


def says(t: SelfTrial, *texts: str) -> None:
    words = set(re.findall(r"−?\d+(?:\.\d+)?", t.note))
    for text in texts:
        assert text in words, f"{t.name}: {text} not in its note"


def test_trials_are_eight_with_three_predictions_after_the_system():
    assert len(TRIALS) == 8
    assert sum(t.predict is not None for t in TRIALS) == 3
    assert [t.body for t in TRIALS] == [BELT, BELT, GALLOP, GALLOP, VIV, VIV, WING, WING]
    for t in TRIALS:  # a tap is small enough to be linear: its ring lands an onset
        p = t.params()
        assert 1e-3 * t.start_mm < ls.TAP_LIMIT * p.scale or t.body == VIV


def test_negative_damping_on_a_belt():
    t = trial("Negative damping on a belt")
    p = t.params()
    belt = p.belt()
    says(t, "1", "400", "0.5", "1.25", "0.1", "3.98", "−0.087", "7.47", "2.92")
    assert p.zeta == pytest.approx(0.0125)
    assert -belt.slope == pytest.approx(3.98, abs=0.005)
    live = started(t)
    point = onset(live)
    assert point.zeta[0] == pytest.approx(-0.087, abs=0.0005) and belt.zeta == pytest.approx(-0.087, abs=0.0005)
    swing = settled(live)
    assert (1000 * swing.amplitude, swing.freq_hz) == pytest.approx((7.47, 2.92), abs=0.005)


def test_stick_slip():
    t = trial("Stick-slip")
    p = t.params()
    says(t, "0.02", "3.92", "3.49", "1.88", "3.18", "0.2")
    assert p.belt().normal * p.static == pytest.approx(3.92, abs=0.005)
    assert p.natural_hz == pytest.approx(3.18, abs=0.005)
    assert round(p.belt().onset, 1) == 0.2
    live = started(t)
    swing = settled(live)
    assert (1000 * swing.amplitude, swing.freq_hz) == pytest.approx((3.49, 1.88), abs=0.005)
    _, y = live.since_change()
    assert y[:, COL["stuck"]].any()  # it sticks, riding the belt


def test_gallopings_onset():
    t = trial("Galloping's onset")
    p = t.params()
    says(t, "100", "5", "2", "0.5", "4.5", "3.81", "−0.0009", "0.20")
    assert v.onset_speed(p) == pytest.approx(3.81, abs=0.005)
    assert float(v.gallop_zeta(p, np.array([4.5]))[0]) == pytest.approx(-0.0009, abs=0.00005)
    live = started(t)
    assert onset(live).zeta[0] == pytest.approx(-0.0009, abs=0.0001)
    assert settled(live, 2000.0).amplitude / p.side == pytest.approx(0.20, abs=0.005)


def test_gallopings_hysteresis():
    t = trial("Galloping: the wind up to 7.5 m/s and back")
    p = t.params()
    says(t, "6", "0.50", "7.5", "1.64", "1.28", "4.7", "7.0")
    live = started(t)
    assert settled(live).amplitude / p.side == pytest.approx(0.50, abs=0.005)
    live.set_params(dataclasses.replace(p, speed=7.5))
    assert settled(live).amplitude / p.side == pytest.approx(1.64, abs=0.005)
    live.set_params(p)
    assert settled(live).amplitude / p.side == pytest.approx(1.28, abs=0.005)
    view = v.amplitude_view(dataclasses.replace(t, theory=True), [])
    lower = max(float(np.nanmax(np.where(c.y < 1.0, c.x, np.nan))) for c in view.stable if np.nanmin(c.y) < 1.0)
    assert lower == pytest.approx(7.0, abs=0.06)  # the lower swing ends at 7.0 m/s
    assert min(np.nanmin(c.x[np.isfinite(c.y)]) for c in view.unstable) == pytest.approx(
        4.7, abs=0.06
    )  # the band starts at 4.7


def test_lock_in():
    t = trial("Lock-in")
    p = t.params()
    says(t, "50", "20", "10.2", "1", "0.275", "5.5", "1.1", "0.21", "1.01")
    assert p.mass / p.added_mass == pytest.approx(10.2, abs=0.05)
    assert (p.natural_hz, p.reduced, p.shedding_hz) == pytest.approx((1.0, 5.5, 1.1))
    swing = settled(started(t))
    assert swing.amplitude / p.diameter == pytest.approx(0.21, abs=0.005)
    assert swing.ratio(p) == pytest.approx(1.01, abs=0.005)


def test_a_light_cylinder():
    t = trial("A light cylinder")
    p = t.params()
    says(t, "4", "2.04", "1", "0.5", "7", "0.035", "0.20", "1.15")
    assert p.mass / p.added_mass == pytest.approx(2.04, abs=0.005)
    assert (p.natural_hz, p.zeta, p.reduced) == pytest.approx((1.0, 0.005, 7.0), abs=5e-4)
    swing = settled(started(t))
    assert swing.amplitude / p.diameter == pytest.approx(0.20, abs=0.005)
    assert swing.ratio(p) == pytest.approx(1.15, abs=0.005)
    heavy = settled(ls.LiveSelf(dataclasses.replace(ls.defaults(VIV), speed=t.speed)))
    assert heavy.amplitude / p.diameter == pytest.approx(0.035, abs=0.0005)


def test_a_wing_speeding_up():
    t = trial("A wing speeding up")
    p = t.params()
    f = p.flutter()
    says(t, "3", "6", "0.2", "18", "3.33", "5.25", "2.93", "6.71", "0.0086", "20.7", "39.2", "0.21", "25")
    assert (p.natural_hz, p.pitch_hz) == pytest.approx((3.0, 6.0), abs=0.0005)
    point = onset(started(t))
    assert point.freq_hz == pytest.approx((3.33, 5.25), abs=0.005)
    assert point.zeta[0] == pytest.approx(0.0086, abs=0.00005)
    rest, _ = f.modes(np.array([0.0]))
    assert rest[0] == pytest.approx([2.93, 6.71], abs=0.005)
    assert (f.flutter_speed(), f.divergence_speed()) == pytest.approx((20.7, 39.2), abs=0.05)
    live = started(dataclasses.replace(t, speed=25.0))
    settled(live)
    _, y = live.since_change()
    assert float(np.abs(y[-2000:, COL["a"]]).max()) == pytest.approx(0.21, abs=0.005)


def test_mass_balance():
    t = trial("Mass balance")
    p = t.params()
    says(t, "25", "0.01", "39.2", "0.1", "22.8")
    assert math.isnan(p.flutter().flutter_speed()) and p.flutter().divergence_speed() == pytest.approx(39.2, abs=0.05)
    assert dataclasses.replace(p, x_cg=0.1).flutter().flutter_speed() == pytest.approx(22.8, abs=0.05)
    point = onset(started(t))
    assert all(z == pytest.approx(0.01, abs=0.0005) for z in point.zeta)
    assert settled(started(t)).amplitude == 0  # it comes to rest


def test_a_trials_state_resolves_to_its_bodys_defaults():
    for body in ls.BODIES:
        t = SelfTrial("", "", body=body)
        assert t.params() == ls.defaults(body)
        r = t.resolved()
        assert None not in (r.speed, r.mass, r.stiffness, r.damping)
        fields = {f.name: getattr(r, f.name) for f in dataclasses.fields(r) if f.name not in ("name", "note")}
        assert SelfTrial("", "", **fields).params() == t.params()


def test_the_onset_tab_keeps_each_bodys_points_apart():
    belt = SelfTrial("", "", theory=True)
    p = belt.params()
    live = started(TRIALS[0])
    point = onset(live)
    slower = dataclasses.replace(point, speed=0.05, key=ls._key(dataclasses.replace(p, damping=1.0)))
    wing = onset(started(trial("A wing speeding up")))
    view = v.onset_view(belt, [point, slower, wing])
    assert list(view.zeta.x) == [0.1] and list(view.zeta_earlier.x) == [0.05]  # the wing's isn't on the belt's
    (theory,) = view.zeta_theory
    assert np.interp(0.1, theory.x, theory.y) == pytest.approx(point.zeta[0], abs=0.0005)
    assert view.zeta_span[0] < point.zeta[0] < 0 < view.zeta_span[1]
    assert "0.204 m/s" in view.note
    wing_view = v.onset_view(trial("A wing speeding up"), [wing])
    assert len(wing_view.zeta.x) == 2 and wing_view.zeta_theory == ()  # both modes; no theory unless asked
    assert v.onset_view(SelfTrial("", "", body=VIV), []).note.startswith("The cylinder never rests")


def test_the_amplitude_tab_plots_the_cylinder_against_its_reduced_velocity():
    t = trial("Lock-in")
    swing = settled(started(t))
    view = v.amplitude_view(dataclasses.replace(t, theory=True), [swing])
    assert list(view.amplitude.x) == pytest.approx([5.5]) and view.amplitude.y[0] == pytest.approx(0.21, abs=0.005)
    assert view.ratio.y[0] == pytest.approx(swing.ratio(t.params()))
    assert view.onset == pytest.approx(5.0) and view.strouhal is not None
    assert "0.21 D" in view.note and "St U/D" in view.note
    rest = ls.AmplitudePoint(0.3, 0.0, math.nan, ls._key(trial("Stick-slip").params()))
    belt = v.amplitude_view(trial("Stick-slip"), [rest])
    assert belt.amplitude.y.size == 1 and belt.ratio.x.size == 0  # at rest: no frequency
    assert "came to rest" in belt.note


def test_the_phase_plane_books_the_last_cycle():
    live = started(trial("Negative damping on a belt"))
    live.advance(10.0)  # stick-slip: a limit cycle
    _, y = live.since_change()
    cycle = v.last_cycle(y[:, COL["v"]], y[:, COL["fed"]], y[:, COL["dissipated"]])
    assert cycle is not None
    fed, lost = cycle
    assert fed > 0 and lost > 0
    state = trial("Negative damping on a belt")
    view = v.phase_view(state, y[:, COL["x"]] - live.params.rest, y[:, COL["v"]], cycle)
    assert view.belt is not None and list(view.belt.y) == [0.1, 0.1]
    assert "the belt fed it" in view.note and "Stuck" in view.note
    assert "Set it going" in v.phase_view(state, np.zeros(0), np.zeros(0), None).note


def test_the_wings_forces_are_drawn_up():
    live = started(trial("A wing speeding up"))
    live.advance(0.3)
    body = ls.free_body(live)
    drawn = v.drawn_forces(live.params, body)
    assert [a.value for a in drawn.arrows] == [-a.value for a in body.arrows] and drawn.net.value == -body.net.value
    assert [a.label.split(" =")[0] for a in body.arrows] == ["kh", "cḣ", "L"]
    viv = ls.LiveSelf(ls.defaults(VIV))
    viv.advance(1.0)
    fb = ls.free_body(viv)
    assert [a.name for a in fb.arrows] == ["spring", "damper", "fluid", "wake"] and fb.net.symbol == "(m + mₐ)ÿ"


def test_the_readout_says_what_landed():
    belt = SelfTrial("", "")
    assert "Held" in v.readout(belt, 1.0, True, False, False, None)
    assert "At rest: tap it" in v.readout(belt, 0.0, False, False, False, None)
    assert "Stuck to the belt" in v.readout(belt, 1.0, False, True, True, None)
    swing = ls.AmplitudePoint(0.1, 0.00747, 2.92, ls._key(belt.params()))
    assert "it swings 7.47 mm at 2.92 Hz" in v.readout(belt, 6.0, False, True, False, swing)
    assert "U/f<sub>n</sub>D = 5" in v.readout(SelfTrial("", "", body=VIV), 1.0, False, True, False, None)


def test_info_says_what_runs_without_what_it_does():
    for body in ls.BODIES:
        text = v.info(SelfTrial("", "", body=body))
        assert "Hz" in text and "onset" not in text and "flutter" not in text
