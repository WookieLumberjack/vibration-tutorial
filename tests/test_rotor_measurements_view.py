"""The Rotor measurements page's panels (`view_models/rotor_measurements.py`) on runs of its trials, and what the
trials' notes claim (`course/rotor_measurements_trials.py`)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from helpers import degrees_apart

from vib_tutorial.core import rotor_fits as rf
from vib_tutorial.core import rotor_measurements as rm
from vib_tutorial.core import rotor_swept_fit as sf
from vib_tutorial.core.rotor_builder import Rotor
from vib_tutorial.course import rotor_measurements_trials as course
from vib_tutorial.course.rotor_builder_trials import OPENING, OPENING_ROTOR
from vib_tutorial.view_models import rotor_measurements as v
from vib_tutorial.view_models.live_measurement import Stage


def trial(name: str) -> v.MeasureState:
    return next(t for t in course.TRIALS if t.name == name)


def run(t: v.MeasureState):
    r = v.live(t, v.run_rotor(t, t.rotor or OPENING_ROTOR), v.run_top(t, t.top_rpm or course.SPLIT_TOP))
    assert r is not None
    while not r.finished:
        r.advance(5.0)
    return r


def row(f: v.FitView, leg: str) -> v.FitRow:
    """The leg's row nearest the critical the band centers on (the first Exact row): every mode the swept fit finds
    is a row (#705 note 7), LSCF's reading is its leg's first."""
    rows = [r for r in f.rows if r.leg == leg]
    exact = next((r for r in f.rows if r.leg == "Exact"), None)
    if leg == "Exact" or exact is None or f.rows[0].orders:  # LSCF: its reading, first
        return rows[0]
    return min(rows, key=lambda r: abs(r.rpm - exact.rpm))


def peak(r, t: v.MeasureState, stage: Stage, k: int) -> tuple[float, float]:
    rpm, V = v.measured(r, t, stage)
    j = int(np.argmax(np.abs(V[:, k])))
    return float(rpm[j]), float(abs(V[j, k]))


@pytest.fixture(scope="module")
def fast():
    t = trial("A fast run-up")
    return t, run(t)


def test_the_trials_are_a_single_modes_three_then_the_opening_rotors_page_standard_count():
    single = [t for t in course.TRIALS if t.system is v.System.SINGLE]
    rotor = [t for t in course.TRIALS if t.system is v.System.ROTOR]
    assert list(course.TRIALS[: len(single)]) == single and len(single) == 3  # the fundamentals first (#705)
    assert all(t.rotor is None and t.top_rpm is None for t in single)  # nothing loaded into the builder
    assert 5 <= len(rotor) <= 8 and all(t.rotor == OPENING_ROTOR for t in rotor)
    assert sum(t.predict is not None for t in single) == 3 and sum(t.predict is not None for t in rotor) >= 3


def test_compatibility_in_words():
    c = v.compatible(OPENING_ROTOR, course.SPLIT_TOP)
    assert c.ok and "2584, 2878 rpm" in v.compatibility_text(c)
    bare = dataclasses.replace(OPENING_ROTOR, bearings=())
    text = v.compatibility_text(v.compatible(bare, course.SPLIT_TOP))
    assert "can't be measured here" in text and "no bearing" in text
    assert v.live(v.MeasureState("", ""), bare, course.SPLIT_TOP) is None
    low = v.compatibility_text(v.compatible(OPENING_ROTOR, 1000.0))
    assert "no critical speed below 1000 rpm" in low


def test_the_layouts_angles_and_a_custom_pair():
    s = v.MeasureState("", "")
    assert v.angles(s, OPENING_ROTOR) == (rm.DIAGONAL, rm.DIAGONAL)
    assert v.angles(s.with_(layout=v.Layout.XY), OPENING_ROTOR) == (rm.XY, rm.XY)
    custom = s.with_(layout=v.Layout.CUSTOM, angles=((10.0, 100.0),))
    assert v.angles(custom, OPENING_ROTOR) == ((10.0, 100.0), rm.DIAGONAL)
    assert v.setup(custom, OPENING_ROTOR).angles[0] == (10.0, 100.0)


def test_the_sensors_are_named_by_the_probes_layout():
    s = v.MeasureState("", "")
    assert v.sensor_names(s, OPENING_ROTOR)[:2] == ["Bearing 1 45°L", "Bearing 1 45°R"]
    xy = v.sensor_names(s.with_(layout=v.Layout.XY), OPENING_ROTOR)
    assert xy[:2] == [f"Bearing 1 {rm.angle_label(a)}" for a in rm.XY] and xy[:2] != [
        "Bearing 1 45°L",
        "Bearing 1 45°R",
    ]
    assert v.sensor_names(s, dataclasses.replace(OPENING_ROTOR, bearings=())) == []


def test_a_band_from_0_is_kept_and_auto_is_round_the_runs_peaks(fast):
    """Auto spans the checked sensors' peaks on the legs shown, BAND beyond: the run-up's late one, the
    coast-down's early one (#705: a band round the critical cut the run-up's peak off)."""
    t, r = fast
    assert v.band(r, t.with_(band_lo=0.0, band_hi=4000.0)) == (0.0, 4000.0)
    auto = t.with_(band_lo=0.0, band_hi=0.0)
    up, down = peak(r, auto, Stage.UP, 1)[0], peak(r, auto, Stage.DOWN, 1)[0]
    assert down < up
    assert v.band(r, auto) == pytest.approx(((1 - v.BAND) * down, (1 + v.BAND) * up))
    assert v.band(r, auto.with_(legs=v.Legs.UP)) == pytest.approx(((1 - v.BAND) * up, (1 + v.BAND) * up))


def test_a_shape_fitted_at_one_sensor_shows_no_mac_and_says_why(fast):
    t, r = fast
    n = len(r.sensors)
    one = np.zeros(n, complex)
    one[0] = 1.0
    pair = t.with_(checked=(0, 1))
    alone = v.mac_view(r, pair, (rf.Found(2584.0, 0.01, one, sensor=0),))
    assert all(np.isnan(m).all() for _, m in alone.shapes)
    every = v.mac_view(r, pair, (rf.Found(2584.0, 0.01, np.ones(n, complex)),), ("Run-up, 2 together",))
    assert np.isfinite(every.shapes[0][1]).any() and every.shapes[0][0] == "Run-up, 2 together, at 2584 rpm"
    assert every.found_at == ((2584.0, "Run-up, 2 together, at 2584 rpm"),)  # marked on the chart
    single = v.mac_view(r, t.with_(checked=(1,)))
    assert "Check two or more" in single.note and single.auto is None


def test_every_fit_curve_says_its_leg_and_what_it_is(fast):
    t, r = fast
    fv = v.fit_view(r, t.with_(method=rf.Method.LSCF, legs=v.Legs.BOTH, checked=(1,)))
    assert [c.label for c in fv.data] == ["Bearing 1 45°R, run-up, measured", "Bearing 1 45°R, coast-down, measured"]
    assert all(c.role == "fit" and c.label.endswith("LSCF fit") for c in fv.fits)
    assert [c.dashed for c in fv.data] == [False, True]
    assert {c.role for c in fv.data} == {v.sensor_role(1)}  # the sensor's own color, as on the Bode


def test_the_checked_sensors_are_fitted_together_then_each_alone(fast):
    t, r = fast
    both = t.with_(checked=(0, 1), band_lo=2500.0, band_hi=3400.0)
    lscf = v.fit_view(r, both.with_(method=rf.Method.LSCF))
    who = list(dict.fromkeys(x.who for x in lscf.rows if x.leg != "Exact"))
    assert who == ["2 together", "Bearing 1 45°L", "Bearing 1 45°R"]  # the global fit, then each as a reference
    assert lscf.sensors == (0, 1) and len(lscf.data) == 2 * 2
    hp = v.fit_view(r, both.with_(method=rf.Method.HALF_POWER))
    assert list(dict.fromkeys(x.who for x in hp.rows if x.leg != "Exact")) == ["Bearing 1 45°L", "Bearing 1 45°R"]
    one = v.fit_view(r, both.with_(method=rf.Method.LSCF, checked=(1,)))
    assert {x.who for x in one.rows if x.leg != "Exact"} == {"Bearing 1 45°R"}  # one checked: no reference rows


def test_the_bode_and_polar_draw_the_checked_sensors_each_in_its_own_color(fast):
    t, r = fast
    pick = t.with_(checked=(1, 3))  # 45°R at bearing 1 and at bearing 2
    b, p = v.bode(r, pick), v.polar(r, pick)
    assert {c.role for c in b.curves} == {c.role for c in p.curves} == {v.sensor_role(1), v.sensor_role(3)}
    assert v.sensor_role(1) != v.sensor_role(3)  # the same probe at each bearing, told apart
    assert sum(c.steady for c in p.curves) == 2 and p.label == "1X"


def test_the_end_view_names_its_bearing_and_the_mac_its_sensors(fast):
    t, r = fast
    assert v.end_view(r, 0).title == "Bearing 1, seen from the far end"
    m = v.mac_view(r, t.with_(checked=(0, 1)))
    assert m.sensors == "Bearing 1 45°L and Bearing 1 45°R" and m.sensors in m.note
    assert v.KEYPHASOR == 90.0  # the mark (its angle φ from +x) passes the pickup at φ = 0


def test_the_stabilization_diagram_has_each_legs_poles_and_marks_those_used():
    t = trial("A slow run").with_(method=rf.Method.LSCF, legs=v.Legs.BOTH)
    r = run(t)
    fv = v.fit_view(r, t)
    legs = {p.leg for p in fv.stabilization}
    assert legs == {"Run-up", "Coast-down"}
    assert {p.status for p in fv.stabilization} <= {"new", "frequency", "stable"}
    used = [p for p in fv.stabilization if p.used]
    assert used and all(p.status in ("frequency", "stable") for p in used)  # a run's damping wanders: rf.run_select
    fitted = {p.leg for p in used}
    assert fitted == {"Run-up", "Coast-down"}  # both, every time (once 3 seeds in 10 for the run-up: #705)
    assert all(math.isfinite(row.rpm) for row in fv.rows if row.leg in fitted)
    # a pick on one leg's diagram is that leg's alone
    pick = next(p for p in fv.stabilization if p.leg == "Coast-down" and not p.used)
    picked = v.fit_view(r, t, [pick.key])
    assert {p.key for p in picked.stabilization if p.used and p.leg == "Coast-down"} == {pick.key}
    assert {p.key for p in picked.stabilization if p.used and p.leg == "Run-up"} == {
        p.key for p in used if p.leg == "Run-up"
    }


def test_the_end_view_reads_the_orbit_from_the_two_probes(fast):
    _, r = fast
    e = v.end_view(r, 0)
    assert e.probes == rm.DIAGONAL and e.labels == ("45°L", "45°R")
    assert e.orbit.shape[1] == 2 and e.orbit.shape[0] > 10 and e.pedestal
    assert e.heavy is not None and e.bow is None
    assert e.reach > np.abs(e.orbit).max()
    back = v.end_view(r, 0, at=r.t - 0.2, span=0.5)
    assert back.orbit.shape[1] == 2 and back.mark != e.mark


def test_the_waves_are_the_bearings_sensors_with_a_tick_a_revolution(fast):
    _, r = fast
    w = v.waves(r, 0, 0.5)
    assert [tr.label for tr in w.traces] == ["Bearing 1 45°L", "Bearing 1 45°R", "Pedestal 1 H", "Pedestal 1 V"]
    assert [tr.unit for tr in w.traces] == ["µm", "µm", "mm/s", "mm/s"]
    revs = 0.5 * r.rpm / 60
    assert abs(w.ticks.size - revs) <= 2


def test_the_bode_has_each_sensors_steady_curve_and_both_legs(fast):
    t, r = fast
    t = t.with_(checked=tuple(v.bearing_sensors(r, 0)))  # bearing 1's four: its probes, its pedestal's H and V
    b = v.bode(r, t)
    assert len(b.curves) == 4 * 3
    assert sum(c.steady for c in b.curves) == 4 and sum(c.dashed for c in b.curves) == 4
    up = v.bode(r, t.with_(legs=v.Legs.UP))
    assert len(up.curves) == 4 * 2
    raw = v.bode(r, t.with_(integrate=False))
    assert "mm/s" in raw.note


def test_the_lag_is_wrapped_and_left_out_where_the_amplitude_is_noise():
    values = np.array([1e-3, 1.0, 1j * -1.0, -1.0, 1j, 1.0])  # tiny, then lags of 0, 90, 180, 270, 360
    lag = v.lag(values)
    assert math.isnan(lag[0])
    assert lag[1:5] == pytest.approx([0.0, 90.0, 180.0, 270.0])
    assert math.isnan(lag[5])  # wrapped from 270 to 0: no line across the plot


def test_the_polar_draws_the_lag_clockwise_from_where_the_probe_is_mounted(fast):
    t, r = fast
    p = v.polar(r, t)
    assert p.label == "Bearing 1 45°R" and p.unit == "µm"
    steady = next(c for c in p.curves if c.steady)
    _, ev = v.exact(r)
    V = ev[:, 1] * 1e6
    assert np.abs(steady.values) == pytest.approx(np.abs(V))  # the amplitude out from the center
    k = int(np.argmax(np.abs(V)))
    clockwise_from_top = np.degrees(np.arctan2(steady.values[k].real, steady.values[k].imag))
    assert degrees_apart(clockwise_from_top, 45.0 + v.lag(V)[k]) < 1e-6  # the probe's 45°R, then its lag
    assert v.on_polar(np.array([2.0]), 90.0) == pytest.approx([2.0])  # a zero lag sits on its probe: 90°R, +x
    assert v.on_polar(np.array([-2.0j]), 0.0) == pytest.approx([2.0])  # 90° lag, clockwise from the top


def test_a_round_forward_orbit_puts_both_probes_points_together(fast):
    """The point is where the high spot was as the mark passed the pickup: the same for every probe on a round orbit."""
    A = 3.0 * np.exp(-0.7j)  # the orbit x + iy = A e^{iφ}: a probe at angle a reads Re(A e^{iφ} · conj(n)), n its unit
    for a in (0.0, 45.0, -45.0, 90.0):
        n = math.sin(math.radians(a)) + 1j * math.cos(math.radians(a))
        V = A * np.conj(n)  # its 1X vector (x n_x + y n_y = Re(z conj(n)))
        assert v.on_polar(np.array([V]), a)[0] == pytest.approx(v.on_polar(np.array([A * -1j]), 0.0)[0])


def test_the_polar_grid_rings_round_steps_out_past_the_largest_and_labels_the_first_probes_lag():
    g = v.polar_grid(37.0, [(45.0, "Bearing 1 45°R", "mass0"), (-45.0, "Bearing 1 45°L", "mass1")])
    assert g.rings == pytest.approx([10.0, 20.0, 30.0, 40.0]) and g.ring_labels == ("10", "20", "30", "40")
    assert g.ticks[0] == (45.0, "0°") and g.ticks[3] == (135.0, "90°")  # lag clockwise from its own zero
    assert [z[0] for z in g.zeros] == [45.0, -45.0]  # each probe's zero where it's mounted
    assert len(v.polar_grid(0.9, []).rings) in (3, 4, 5)


def test_a_slow_run_lands_on_the_critical_by_the_mean_of_its_legs():
    t = trial("A slow run")
    r = run(t)
    f = v.fit_view(r, t)
    assert row(f, "Exact").rpm == pytest.approx(2878.4, abs=0.5)
    assert row(f, "Exact").zeta == pytest.approx(0.0062, abs=5e-5)
    up, down = peak(r, t, Stage.UP, 1), peak(r, t, Stage.DOWN, 1)
    assert 1.005 < up[0] / 2878.4 < 1.015 and 0.985 < down[0] / 2878.4 < 0.995
    _, ev = v.exact(r)
    steady = float(np.abs(ev[:, 1]).max())
    assert up[1] < 0.9 * steady and down[1] < 0.9 * steady
    means = {m: row(v.fit_view(r, t.with_(method=m)), "Mean") for m in rf.SINGLE}
    assert all(abs(m.rpm_error) < 0.008 for m in means.values())  # within a fraction of a percent
    zeta = {m: x.zeta for m, x in means.items()}
    assert all(z > 0.0062 for z in zeta.values())
    assert sorted(zeta, key=zeta.get)[-1] is rf.Method.HALF_POWER  # the phase slope and the circle nearer


def test_one_mode_run_up_quickly_peaks_past_its_critical_lower():
    t = trial("One mode, run up quickly")
    r = run(t)
    _, ev = v.exact(r)
    steady = float(np.abs(ev[:, 0]).max())
    (up, a_up), (down, a_down) = peak(r, t, Stage.UP, 0), peak(r, t, Stage.DOWN, 0)
    # its prediction, at 50 rpm/s: nearly at the critical, nearly as high (0.5 % late, 99 %: the numbers' module)
    assert t.predict is not None and t.predict.answer == 1
    assert up > 1.05 * t.fn and down < 0.95 * t.fn and a_up < 0.8 * steady and a_down < 0.8 * steady


def test_one_mode_damped_more_peaks_nearly_at_its_steady_curve():
    t = trial("One mode, damped more")
    r = run(t)
    _, ev = v.exact(r)
    assert peak(r, t, Stage.UP, 0)[1] > 0.95 * float(np.abs(ev[:, 0]).max())
    # its prediction: damped 0.5 %, run up at 500 rpm/s, far below its steady curve, further than 2 % at 2000 (70 %)
    assert t.predict is not None and t.predict.answer == 2
    light = t.with_(zeta=0.5, accel=500.0, decel=500.0, noise=0.0)
    r = run(light)
    _, ev = v.exact(r)
    assert peak(r, light, Stage.UP, 0)[1] < 0.55 * float(np.abs(ev[:, 0]).max())


def test_one_mode_by_a_constant_force_reads_its_static_deflection_at_slow_roll():
    t = trial("One mode, a constant force")
    r = run(t)
    k = sum(b.kxx for b in r.rotor.bearings)
    assert abs(r.slow_roll[0]) == pytest.approx(r.setup.push / k, rel=0.05)  # with the noise on
    # its prediction: the unbalance, sized for the same peak, reads four times as much at the top speed
    assert t.predict is not None and t.predict.answer == 1
    unbalance = run(t.with_(drive=v.Drive.UNBALANCE))
    top = [abs(v.measured(x, t, Stage.UP)[1][-1, 0]) for x in (r, unbalance)]
    assert top[1] / top[0] == pytest.approx(4.0, rel=0.1)


def test_a_fast_run_reads_high_going_up_and_low_coming_down(fast):
    t, r = fast
    up, down = peak(r, t, Stage.UP, 1), peak(r, t, Stage.DOWN, 1)
    assert up[0] > 2878.4 and down[0] < 2878.4
    f = v.fit_view(r, t)
    assert row(f, "Run-up").rpm_error == pytest.approx(0.114, abs=0.01)  # as measured; 10 % over Ω²
    assert row(f, "Coast-down").rpm_error == pytest.approx(-0.065, abs=0.012)  # the noise moves it a percent
    assert 4 < row(f, "Run-up").zeta / 0.0062 < 6 and 4 < row(f, "Coast-down").zeta / 0.0062 < 6
    assert abs(row(f, "Mean").rpm_error) < 0.03


def test_a_narrow_band_filter_clips_and_delays_the_peak():
    t = trial("A narrow tracking filter")
    r = run(t)
    dft = peak(r, t.with_(tracking=v.Tracking.DFT), Stage.UP, 1)
    band = peak(r, t, Stage.UP, 1)
    assert band[1] < 0.2 * dft[1] and band[0] > dft[0]


def test_45_degree_probes_see_both_halves_and_the_mac_tells_them_apart():
    t = trial("45° probes on a split critical")
    r = run(t)
    f = v.fit_view(r, t)
    assert 2584 < row(f, "Mean").rpm < 2878.4 + 10
    assert 2.5 < row(f, "Mean").zeta / 0.0062 < 3
    m = v.mac_view(r, t.with_(checked=(0, 1)))  # both probes, as the trial says
    up = [c for c in m.curves if "run-up" in c.label]

    def mac(j: int, rpm: float) -> float:
        c = up[j]
        return float(c.values[np.argmin(np.abs(c.rpm - rpm))].real)

    assert mac(0, 2584) > 0.9 and mac(1, 2878) > 0.9  # at two probes, a fast enough run to lag a little
    assert mac(1, 2584) < 0.1 and mac(0, 2878) < 0.1


def test_probes_along_the_whirls_each_see_one_half():
    t = trial("Vertical and horizontal probes")
    r = run(t)
    er, ev = v.exact(r)
    at = {rpm: int(np.argmin(np.abs(er - rpm))) for rpm in (2584.4, 2878.4)}
    vertical, horizontal = np.abs(ev[:, 0]), np.abs(ev[:, 1])
    assert horizontal[at[2584.4]] > 5 * vertical[at[2584.4]]
    assert vertical[at[2878.4]] > 5 * horizontal[at[2878.4]]
    asked = trial("45° probes on a split critical").predict  # the 45° trial asks it: mostly one half each
    assert asked is not None and asked.answer == 1


def test_the_pedestal_moves_more_than_the_probe_sees():
    t = trial("The pedestal moves too")
    r = run(t)
    assert r.sensors[t.sensor].label == "Pedestal 1 H"
    rpm, V = v.measured(r, t, Stage.UP)
    band = (rpm > t.band_lo) & (rpm < t.band_hi)
    probe = float(np.abs(V[band, 1]).max())
    pedestal = float(np.abs(rm.integrate(V[band, t.sensor], rpm[band])).max())
    assert 2.2 < pedestal / probe < 2.8


def test_a_bow_against_the_heavy_spot_nulls_the_response_before_the_critical():
    t = trial("A bowed shaft")
    r = run(t)
    rpm, V = v.measured(r, t, Stage.UP)
    a = np.abs(V[:, 1])
    assert a[0] == pytest.approx(0.3e-6, abs=0.05e-6)  # the bow, read at slow roll
    below = rpm < 2500
    j = int(np.argmin(a[below]))
    assert a[below][j] < 0.1 * a[0] and 1500 < rpm[below][j] < 1700
    alone = run(t.with_(bow=0.0))
    ratio = a.max() / peak(alone, t, Stage.UP, 1)[1]
    assert 0.6 < ratio < 0.72
    comp = np.abs(v.measured(r, t.with_(compensate=True), Stage.UP)[1][:, 1])
    assert comp[0] < 0.1 * a[0] and comp.max() == pytest.approx(a.max(), rel=0.05)
    assert t.predict is not None and t.predict.answer == 1  # its prediction: compensated, the peak stays


def test_runout_moves_half_power_but_not_the_circle_until_compensated():
    t = trial("Runout")
    r = run(t)
    band = dict(band_lo=course.UPPER[0], band_hi=course.UPPER[1])

    def zeta(method: rf.Method, comp: bool) -> float:
        return row(v.fit_view(r, t.with_(method=method, compensate=comp, **band)), "Mean").zeta

    hp, hp_comp = zeta(rf.Method.HALF_POWER, False), zeta(rf.Method.HALF_POWER, True)
    circle, circle_comp = zeta(rf.Method.CIRCLE, False), zeta(rf.Method.CIRCLE, True)
    assert hp > 1.2 * hp_comp
    assert circle == pytest.approx(circle_comp, rel=0.03)


def test_the_readout_says_the_stage_and_the_bearings_1x(fast):
    t, r = fast
    text = v.readout(r, t)
    assert text.startswith("Done") and "Bearing 1 45°L" in text and "The run is done" in text


def test_the_builders_opening_rotor_runs_to_its_sweeps_top():
    c = v.compatible(OPENING.rotor, OPENING.top_rpm)
    assert c.ok and len(c.criticals) >= 4
    assert isinstance(OPENING.rotor, Rotor)


def test_the_swept_fit_finds_the_critical_half_power_misses_on_a_fast_run(fast):
    """The fast trial's band, both halves of the split critical in it: half-power's mean is off in speed and ζ
    several times high; the swept fit (grown from half-power's one mode to the band's two) lands on the exact
    critical, both legs together within 10 % in ζ (the trial claims "near the exact 0.62 %": 0.58 % on Windows's
    nightly run, 6.3 % off, against half-power's several times). Each leg alone is one fast leg's worth of data: its
    ζ spreads with the noise and the machine's rounding (17 % off once on CI, 38 % on Windows's nightly run), so a
    leg is held to what the trial claims, its ζ far nearer than half-power's, and its speed within 0.5 %; a third
    mode is sometimes grown where the misfit is."""
    t, r = fast
    hp = v.fit_view(r, t)
    swept = v.fit_view(r, t.with_(method=rf.Method.SWEPT))
    exact = row(swept, "Exact")
    assert row(hp, "Mean").zeta > 4 * exact.zeta
    assert t.predict is not None and t.predict.answer == 1  # its prediction: the swept fit's ζ near the exact
    half_power = abs(row(hp, "Mean").zeta_error)
    for leg, rpm_tol, zeta_tol in (("Run-up", 5e-3, half_power / 4), ("Coast-down", 5e-3, half_power / 4),
                                   ("Both legs", 1e-3, 0.1)):  # fmt: skip
        assert abs(row(swept, leg).rpm_error) < rpm_tol and abs(row(swept, leg).zeta_error) < zeta_tol, leg
    assert 2 <= len(swept.found) <= 3 and swept.misfit < 0.15 and "misses the vectors" in swept.note
    assert [c.steady for c in swept.fits] == [False, False, True]  # each leg's model, then the modes held steady
    assert swept.stabilization  # LSCF's diagram it started from


@pytest.mark.slow  # ~70 s on one BLAS thread: three forcings, each grown over both criticals
def test_the_forcing_barely_moves_the_swept_fit_on_a_bowed_shaft():
    """Round one critical an unbalance's response is a bow's plus a near constant, which the offset takes: each
    forcing fits the bowed trial's vectors about as well, and gives nearly the same speed and damping."""
    t = trial("A bowed shaft")
    r = run(t)
    fits = {f: v.fit_view(r, t.with_(method=rf.Method.SWEPT, forcing=f)) for f in sf.Forcing}
    exact = row(fits[sf.Forcing.UNBALANCE], "Exact")
    for f, fv in fits.items():
        both = row(fv, "Both legs")
        assert abs(both.rpm_error) < 1e-3 and abs(both.zeta_error) < 0.03, f
        assert fv.misfit < 0.03, f
    misfits = [fv.misfit for fv in fits.values()]
    assert max(misfits) < 1.5 * min(misfits) and exact.rpm == pytest.approx(2878.4, abs=0.1)  # the band's peak


def test_the_fit_plot_draws_each_leg_whole_scaled_to_the_band(fast):
    t, r = fast
    fv = v.fit_view(r, t)
    lo, hi = fv.band
    for c in fv.data:
        assert c.rpm.min() < lo and c.rpm.max() > hi  # the whole leg
    inside = max(float(np.abs(c.values[(c.rpm >= lo) & (c.rpm <= hi)]).max()) for c in fv.data)
    assert inside == pytest.approx(1.0)  # the band's largest is 1


def test_a_kept_fit_says_how_it_was_measured_and_keeps_its_rows(fast):
    t, r = fast
    s = t.with_(method=rf.Method.HALF_POWER, checked=(1,))
    fv = v.fit_view(r, s)
    k = v.keep(r, s, fv, 3)
    assert k.label == "Kept 3" and [x.leg for x in k.rows] == ["Run-up", "Coast-down", "Mean"]
    assert all(x.who == "Bearing 1 45°R" for x in k.rows)
    for words in ("Rotor to 3600 rpm", "up 2000 rpm/s, down 1000 rpm/s", "Half-power", "Bearing 1 45°R", "band "):
        assert words in k.setup
    lscf = v.fit_view(r, s.with_(method=rf.Method.LSCF, checked=(0, 1)))
    assert {x.who for x in v.keep(r, s.with_(method=rf.Method.LSCF, checked=(0, 1)), lscf, 1).rows} == {"2 together"}


def test_the_swept_fit_draws_its_modes_held_steady_beside_the_run(fast):
    """Dotted beside the modeled run: the found speed and ζ with no ramp. On the fast run, where the legs peak
    hundreds of rpm apart, it lands on the rotor's own steady response (#705 step 5)."""
    t, r = fast
    fv = v.fit_view(r, t.with_(method=rf.Method.SWEPT))
    steady = [c for c in fv.fits if c.steady]
    assert [c.label for c in steady] == [f"Bearing 1 45°R, steady, {v.STEADY_FIT}"] and not steady[0].dashed
    s = steady[0]
    assert fv.band[0] == pytest.approx(s.rpm[0]) and fv.band[1] == pytest.approx(s.rpm[-1])
    er, ev = v.exact(r)
    exact = np.interp(s.rpm, er, np.abs(ev[:, 1]))
    got = np.abs(s.values)
    assert s.rpm[np.argmax(got)] == pytest.approx(s.rpm[np.argmax(exact)], abs=10)
    assert np.max(np.abs(got / got.max() - exact / exact.max())) < 0.06
    assert not any(c.steady for c in v.fit_view(r, t).fits)  # half-power has none


def test_a_kept_mac_is_named_by_its_probes_layout(fast):
    t, r = fast
    mv = v.mac_view(r, t)
    k = v.keep_mac(mv, t)
    assert k.layout == "45°L and 45°R" and k.curves and not any(c.dashed for c in k.curves)
    assert all(c.label.endswith(", 45°L and 45°R (kept)") for c in k.curves)
    assert len(k.curves) == len(mv.modes)  # each mode once: the run-up's
    custom = t.with_(layout=v.Layout.CUSTOM, angles=((30.0, 120.0),))
    assert v.layout_name(custom) == "Probes at 30° and 120°"


@pytest.mark.slow  # three runs
def test_a_square_probe_pair_reads_the_same_mac_whatever_its_angle_and_a_skew_one_does_not():
    """What keeping a MAC a layout lets the reader see: a pair at right angles reads the whole orbit in a turned
    frame, and the MAC doesn't turn with it; a pair not at right angles reads less of it (#705 step 4)."""
    base = trial("45° probes on a split critical").with_(checked=(0, 1))  # the pair, as the trial says to check

    def mode(t: v.MeasureState, j: int) -> tuple[np.ndarray, np.ndarray]:
        c = [c for c in v.mac_view(run(t), t).curves if not c.dashed][j]
        return c.rpm, c.values.real

    for j in (0, 1):
        rpm, diagonal = mode(base, j)
        near = (rpm > 2400) & (rpm < 3100)
        for layout, angles, lo, hi in ((v.Layout.XY, (), 0.0, 0.02), (v.Layout.CUSTOM, ((0.0, 30.0),) * 2, 0.15, 1)):
            r2, other = mode(base.with_(layout=layout, angles=angles), j)
            moved = float(np.max(np.abs(diagonal[near] - np.interp(rpm[near], r2, other))))
            assert lo <= moved < hi, (layout, j, moved)


def test_the_high_spot_follows_the_heavy_spot_below_the_critical_and_sits_opposite_above():
    """#705 note 3: on the opening single mode (3000 rpm), quiet, the 1X orbit's high spot on the shaft's rim: with
    the heavy spot at 2400 rpm, about 90° behind it at the critical, across from it at 4200; lost in noise, none."""
    s = v.MeasureState("", "", system=v.System.SINGLE, noise=0.0, accel=200.0)
    r = v.live(s, v.run_rotor(s, OPENING_ROTOR), v.run_top(s, 6000.0))
    assert r is not None
    behind = {}
    for target in (2400.0, 3000.0, 4200.0):
        while r.omega * 60 / (2 * math.pi) < target:
            r.advance(0.02)
        e = v.end_view(r, 0)
        assert e.high is not None and e.heavy is not None
        behind[target] = math.degrees(e.heavy - e.high) % 360  # how far it trails, against the counterclockwise turn
    assert behind[2400.0] < 45.0 or behind[2400.0] > 330.0
    assert 45.0 < behind[3000.0] < 135.0
    assert 135.0 < behind[4200.0] < 225.0
    noisy = v.MeasureState("", "", system=v.System.SINGLE, noise=5.0)
    r = v.live(noisy, v.run_rotor(noisy, OPENING_ROTOR), v.run_top(noisy, 6000.0))
    assert r is not None
    r.advance(0.5)  # slow roll: the 1X far under the noise
    assert v.end_view(r, 0).high is None


def test_each_method_draws_what_it_read_and_the_axis_says_what_was_done(fast):
    """#705 note 6: half-power's marks on the amplitude; phase slope's lag and the circle's polar beside it."""
    t, r = fast
    hp = v.fit_view(r, t.with_(method=rf.Method.HALF_POWER))
    labels = [m.label for m in hp.marks]
    assert any(x.endswith("the peak") for x in labels) and any("peak/√2" in x for x in labels)
    assert any("half-power speed" in x for x in labels) and hp.method is None
    peak = next(m for m in hp.marks if m.label.endswith("the peak"))
    assert 0.0 < peak.y[0] <= 1.0 + 1e-9  # on the plot's scale, the band's largest 1
    ps = v.fit_view(r, t.with_(method=rf.Method.PHASE_SLOPE))
    assert ps.method is not None and ps.method.kind == "lag" and not ps.marks
    assert any("steepest" in m.label for m in ps.method.marks)
    cf = v.fit_view(r, t.with_(method=rf.Method.CIRCLE))
    assert cf.method is not None and cf.method.kind == "polar" and cf.method.grid is not None
    assert any("circle" in m.label for m in cf.method.marks)
    assert v.fit_view(r, t.with_(method=rf.Method.LSCF)).method is None
    assert (
        v.fit_axis(t.with_(weight=rf.Weight.UNBALANCE, compensate=True))
        == "1X ÷ Ω², slow roll off (the band's largest 1)"
    )
    assert v.fit_axis(t.with_(weight=rf.Weight.NONE, compensate=False)) == "1X (the band's largest 1)"


def test_the_band_filters_bandwidth_falls_as_its_settling_time_grows():
    assert rm.band_width(1.0) == pytest.approx(math.sqrt(math.sqrt(2) - 1) * rm.SETTLE_TAUS / (2 * math.pi))
    assert rm.band_width(3.0) == pytest.approx(rm.band_width(1.0) / 3)
    assert v.band_text(1.0) == "±36 rpm"


def test_the_mac_reads_the_exact_modes_off_a_grid_as_the_solve_at_each_speed_would(fast):
    """#705 G: the exact modes solved once on a grid, denser near the criticals; read there, the MAC is what solving
    at each measured speed gives, at the speeds the grid holds."""
    t, r = fast
    grid = v.exact_grid(r.rotor, r.sensors, r.top)
    crit = [c.rpm for c in v.compatible(r.rotor, r.top).criticals if c.rpm <= r.top]
    near = np.abs(grid.rpm[:, None] / np.array(crit)[None, :] - 1).min(axis=1) < rf.GRID_SPAN
    assert np.median(np.diff(grid.rpm[near])) < 0.5 * np.median(np.diff(grid.rpm[~near]))  # denser near them
    p = v.prepared(r, t.with_(integrate=True), v.Stage.UP)
    every = list(range(len(r.sensors)))
    on = rf.mac_on_grid(grid, p, every)
    pick = slice(0, None, 12)
    near_vectors = p.vectors[[int(np.argmin(np.abs(p.rpm - x))) for x in on.rpm[pick]]]
    solved = rf.mac_by_speed(v._assembly(r.rotor), r.sensors, rf.Prepared(on.rpm[pick], near_vectors, p.weight))
    k = min(solved.mac.shape[1], on.mac.shape[1])
    assert on.mac[pick, :k] == pytest.approx(solved.mac[:, :k], abs=0.02)  # the same MAC, solved once
    assert v.exact_grid(r.rotor, r.sensors, r.top) is grid  # cached: solved once a rotor, sensors and top


def test_the_mac_lists_every_mode_the_run_passes_and_its_autoMAC(fast):
    t, r = fast
    m = v.mac_view(r, t.with_(checked=(0, 1)))
    crit = sorted(c.rpm for c in v.compatible(r.rotor, r.top).criticals if c.rpm <= r.top)
    assert len(m.modes) >= len(crit) and m.auto is not None and m.auto.shape == (len(crit), len(crit))
    assert np.allclose(np.diag(m.auto), 1.0) and np.allclose(m.auto, m.auto.T)
    assert "straight-line: its orbit is a line" in m.note


def test_the_lag_wraps_where_no_curve_is():
    """#705: a lag hovering about 0° jumped to 360° and back; the plot's 360° start where no curve is."""
    near_zero = np.exp(-1j * np.radians(np.array([350.0, 355.0, 2.0, 8.0, 15.0])))  # lags 350° to 15°
    cut = v.lag_cut([near_zero])
    lag = v.lag(near_zero, cut)
    assert cut not in (0.0,) and np.all(np.isfinite(lag))  # no wrap inside the curve
    assert np.all(np.diff(lag) > 0)  # one climbing line, not a jump
    every = np.exp(-1j * np.radians(np.arange(0.0, 360.0, 5.0)))
    assert v.lag_cut([every]) == 0.0  # a curve in every bin: the usual 0 to 360°
    assert v.lag(np.exp(-1j * np.radians(np.array([10.0]))))[0] == pytest.approx(10.0)


def test_the_time_trace_says_its_units():
    probes = v.Waves(np.zeros(1), (v.Trace("a", "x", "µm", np.zeros(1)),), np.zeros(0))
    both = v.Waves(np.zeros(1), (v.Trace("a", "x", "µm", np.zeros(1)), v.Trace("b", "y", "mm/s", np.zeros(1))),
                   np.zeros(0))  # fmt: skip
    assert v.waves_unit(probes) == "Signal (µm)" and v.waves_unit(both) == "Probes (µm), pedestals (mm/s)"


def test_lsrf_sits_beside_lscf_with_its_own_diagram_and_finds_the_same_modes():
    """#705 PR I: LSRF just above LSCF, the same model in powers of iΩ, its own stabilization diagram and table;
    over a narrow band about one critical the two find the same modes within a percent or so (the notes)."""
    methods = list(rf.Method)
    assert methods.index(rf.Method.LSRF) == methods.index(rf.Method.LSCF) - 1
    t = trial("A slow run").with_(legs=v.Legs.UP)
    r = run(t)
    by = {m: v.fit_view(r, t.with_(method=m)) for m in rf.POLES}
    for m, fv in by.items():
        assert fv.stabilization and fv.pole_table and any(c.label.endswith(v.FIT_NAMES[m]) for c in fv.fits), m
    assert [p.key for p in by[rf.Method.LSRF].stabilization] != [p.key for p in by[rf.Method.LSCF].stabilization]
    exact = next(row for row in by[rf.Method.LSCF].rows if row.leg == "Exact")
    near = {m: min((row for row in fv.rows if row.leg != "Exact"), key=lambda row: abs(row.rpm - exact.rpm))
            for m, fv in by.items()}  # fmt: skip
    assert near[rf.Method.LSRF].rpm == pytest.approx(near[rf.Method.LSCF].rpm, rel=0.01)
