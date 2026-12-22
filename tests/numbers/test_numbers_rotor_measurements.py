"""The numbers `theory/rotor_measurements.html` quotes, worked out again on the page's own defaults (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call): the opening
rotor's criticals, the slow roll, the run's times, the ramp at the 2878 rpm critical, the band filter, and what the
default run measures and half-power fits from it."""

import math

import numpy as np
import pytest
from notes_quoting import quoted

from vib_tutorial.core import rotor_fits as rf
from vib_tutorial.core import rotor_measurements as rm
from vib_tutorial.course.rotor_builder_trials import OPENING
from vib_tutorial.view_models import rotor_measurements as v
from vib_tutorial.view_models.live_measurement import Stage


@pytest.fixture(scope="module")
def run():
    s = v.MeasureState("", "")
    r = v.live(s, OPENING.rotor, OPENING.top_rpm)
    assert r is not None
    while not r.finished:
        r.advance(5.0)
    return s, r


def test_the_settings_and_conventions():
    s = v.MeasureState("", "")
    assert (s.noise, s.settling, s.accel, s.decel, s.distance) == (
        quoted("rotor_measurements", "0.25"),
        1.0,
        500.0,
        250.0,
        40.0,
    )
    assert OPENING.top_rpm == 12000.0
    assert 100 * v.LAG_FLOOR == quoted("rotor_measurements", "10 %")
    two_lags = lambda x: 1 - (1 + x) * math.exp(-x)  # noqa: E731  # a step through two equal lags
    assert two_lags(rm.SETTLE_TAUS) == pytest.approx(quoted("rotor_measurements", "98 %") / 100, abs=1e-4)
    assert rm.SETTLE_TAUS == pytest.approx(quoted("rotor_measurements", "5.83"), abs=0.005)
    assert (
        quoted("rotor_measurements", "2.5") == 2.5
    )  # API 684's amplification factor past which a separation margin is asked


def test_the_criticals_slow_roll_and_the_run(run):
    c = v.compatible(OPENING.rotor, OPENING.top_rpm)
    assert [round(x.rpm) for x in c.criticals] == [2584, 2878, 3801, 4389, 7562, 7878]
    shown = [
        quoted("rotor_measurements", "1.32 %"),
        quoted("rotor_measurements", "0.62 %"),
        quoted("rotor_measurements", "3.99 %"),
        quoted("rotor_measurements", "3.23 %"),
        quoted("rotor_measurements", "2.07 %"),
        quoted("rotor_measurements", "1.96 %"),
    ]
    assert [100 * x.zeta for x in c.criticals] == pytest.approx(shown, abs=0.005)
    assert round(1 / (2 * quoted("rotor_measurements", "0.0062"))) == 81 and 1 / (
        2 * c.criticals[1].zeta
    ) == pytest.approx(80, abs=1)
    assert rm.SLOW_ROLL_SHARE * c.criticals[0].rpm == pytest.approx(517, abs=0.5) and c.slow_roll == 300.0
    assert (12000 - 300) / 500 == quoted("rotor_measurements", "23.4") and (12000 - 300) / 250 == quoted(
        "rotor_measurements", "46.8"
    )
    s, r = run
    counts = {g.stage: len(g.dft) for g in r.legs}
    assert counts[Stage.UP] == pytest.approx(2398, abs=3) and counts[Stage.DOWN] == pytest.approx(4797, abs=3)
    probes = np.abs(r.slow_roll[:4]) * 1e6
    assert (
        quoted("rotor_measurements", "0.01") <= probes.min()
        and probes.max() <= quoted("rotor_measurements", "0.03") + 0.005
    )
    every = v.mac_view(r, s.with_(checked=tuple(range(len(r.sensors)))))
    for c in every.curves:  # the unbalance at midspan hardly drives the 3801 rpm mode: not even at its critical
        if c.label.startswith("Mode 3"):
            assert c.values.real[np.argmin(np.abs(c.rpm - 3801))] < 0.05
    two = v.mac_view(r, s)  # bearing 1's two probes, as checked: they can't tell it from the first mode
    up = next(c for c in two.curves if c.label.startswith("Mode 3") and c.label.endswith("run-up"))
    assert up.values.real[np.argmin(np.abs(up.rpm - 3801))] == pytest.approx(
        quoted("rotor_measurements", "0.27"), abs=0.005
    )
    assert two.auto is not None and two.auto[0, 2] == pytest.approx(quoted("rotor_measurements", "0.98"), abs=0.005)
    assert every.auto is not None and every.auto[0, 2] < 0.05  # all eight tell them apart


def test_the_ramp_at_the_split_criticals_upper_half():
    nc, zeta = 2878.4, quoted("rotor_measurements", "0.0062")
    wn = nc * 2 * math.pi / 60
    assert wn == pytest.approx(quoted("rotor_measurements", "301.4"), abs=0.05)
    build = 1 / (zeta * quoted("rotor_measurements", "301.4"))
    assert build == pytest.approx(quoted("rotor_measurements", "0.535"), abs=5e-4)
    band = 2 * zeta * 2878
    assert band == pytest.approx(quoted("rotor_measurements", "35.7"), abs=0.05)
    assert (band / 500, band / 250) == pytest.approx(
        (quoted("rotor_measurements", "0.071"), quoted("rotor_measurements", "0.143")), abs=5e-4
    )
    assert (
        6.5 < build / quoted("rotor_measurements", "0.071") < 8
        and 3.5 < build / quoted("rotor_measurements", "0.143") < 4
    )  # about a seventh, and a quarter
    assert (
        60 / 2878 == pytest.approx(quoted("rotor_measurements", "0.021"), abs=5e-4)
        and 60 / 2878 < quoted("rotor_measurements", "0.071") / 3
    )
    assert 1.0 / quoted("rotor_measurements", "0.071") == pytest.approx(14, abs=0.2)


def test_the_band_filter():
    tau = 1.0 / rm.SETTLE_TAUS
    assert tau == pytest.approx(quoted("rotor_measurements", "0.171"), abs=5e-4)
    assert math.sqrt(math.sqrt(2) - 1) / (2 * math.pi * tau) == pytest.approx(
        quoted("rotor_measurements", "0.60"), abs=0.005
    )


def peak(r, s, stage: Stage, tracking: v.Tracking) -> tuple[float, float]:
    rpm, V = v.measured(r, s.with_(tracking=tracking), stage)
    band = (rpm > 2700) & (rpm < 3200)
    j = int(np.argmax(np.abs(V[band, 1])))
    return float(rpm[band][j]), float(abs(V[band][j, 1]) * 1e6)


def test_what_the_45R_probe_measures(run):
    s, r = run
    assert r.sensors[1].label == "Bearing 1 45°R"
    er, ev = v.exact(r)
    near = (er > 2700) & (er < 3000)
    j = int(np.argmax(np.abs(ev[near, 1])))
    assert er[near][j] == pytest.approx(2880, abs=3)
    assert abs(ev[near][j, 1]) * 1e6 == pytest.approx(quoted("rotor_measurements", "62.7"), abs=0.05)
    got = peak(r, s, Stage.UP, v.Tracking.DFT)
    assert got[0] == pytest.approx(2980, abs=10) and got[1] == pytest.approx(
        quoted("rotor_measurements", "32.0"), abs=0.5
    )
    got = peak(r, s, Stage.DOWN, v.Tracking.DFT)
    assert got[0] == pytest.approx(2804, abs=10) and got[1] == pytest.approx(
        quoted("rotor_measurements", "39.8"), abs=0.5
    )
    got = peak(r, s, Stage.UP, v.Tracking.BAND)
    assert got[0] == pytest.approx(3035, abs=10) and got[1] == pytest.approx(
        quoted("rotor_measurements", "16.2"), abs=0.5
    )
    got = peak(r, s, Stage.DOWN, v.Tracking.BAND)
    assert got[0] == pytest.approx(2769, abs=10) and got[1] == pytest.approx(
        quoted("rotor_measurements", "24.7"), abs=0.5
    )


def test_half_power_on_the_default_run(run):
    s, r = run
    f = v.fit_view(r, s.with_(method=rf.Method.HALF_POWER, checked=(1,), sensor=1, band_lo=2750.0, band_hi=3000.0))
    rows = {x.leg: x for x in f.rows}
    assert rows["Run-up"].rpm == pytest.approx(2980, abs=10)
    assert 100 * rows["Run-up"].zeta == pytest.approx(quoted("rotor_measurements", "1.92 %"), abs=0.01)
    assert rows["Coast-down"].rpm == pytest.approx(2804, abs=1)
    assert 100 * rows["Coast-down"].zeta == pytest.approx(quoted("rotor_measurements", "1.91 %"), abs=0.01)
    assert rows["Mean"].rpm == pytest.approx(2892, abs=1)
    assert 100 * abs(rows["Mean"].rpm_error) == pytest.approx(quoted("rotor_measurements", "0.5 %"), abs=0.05)
    assert rows["Mean"].zeta > 3 * rows["Exact"].zeta and 100 * rows["Exact"].zeta == pytest.approx(
        quoted("rotor_measurements", "0.62 %"), abs=0.005
    )


def test_the_swept_fit_on_the_default_run(run):
    s, r = run
    every = tuple(range(len(r.sensors)))  # every sensor checked
    f = v.fit_view(r, s.with_(method=rf.Method.SWEPT, checked=every, band_lo=2750.0, band_hi=3000.0))
    exact = next(x for x in f.rows if x.leg == "Exact")  # the critical the band centers on
    both = min((x for x in f.rows if x.leg == "Both legs" and x.who == "8 together"),
               key=lambda x: abs(x.rpm - exact.rpm))  # every mode found is a row (#705 note 7): the critical's  # fmt: skip
    assert both.rpm == pytest.approx(2879, abs=1)
    assert 100 * both.zeta == pytest.approx(quoted("rotor_measurements", "0.62 %"), abs=0.005)
    assert 100 * f.misfit == pytest.approx(quoted("rotor_measurements", "1.8 %"), abs=0.05)


# ------------------------------------------------------------------ a single mode
def _single_run(**fields):
    """The opening single mode (3000 rpm, ζ 2 %), quiet, run through: (its state, the run, its steady peak)."""
    s = v.MeasureState("", "", system=v.System.SINGLE, noise=0.0, **fields)
    r = v.live(s, v.run_rotor(s, OPENING.rotor), v.run_top(s, OPENING.top_rpm))
    assert r is not None
    while not r.finished:
        r.advance(5.0)
    _, ev = v.exact(r)
    return s, r, float(np.abs(ev[:, 0]).max())


def _peak(r, s, stage: Stage) -> tuple[float, float]:
    rpm, V = v.measured(r, s, stage)
    j = int(np.argmax(np.abs(V[:, 0])))
    return float(rpm[j]), float(abs(V[j, 0]))


def _late_and_height(rate: float) -> tuple[float, float, float]:
    """A run of the single mode at `rate` (rpm/s): its run-up peak's % late, its % of the steady peak, and its
    coast-down's % early."""
    st, r, steady = _single_run(accel=rate, decel=rate)
    (up, amp), (down, _) = _peak(r, st, Stage.UP), _peak(r, st, Stage.DOWN)
    return 100 * (up / 3000 - 1), 100 * amp / steady, 100 * (1 - down / 3000)


def test_a_single_mode_against_the_ramps_measure():
    s = v.MeasureState("", "", system=v.System.SINGLE)
    assert (s.fn, s.zeta) == (3000.0, quoted("rotor_measurements", "2 %"))
    wn, z = s.fn * 2 * math.pi / 60, s.zeta / 100
    assert 2 * z * z * wn * wn == pytest.approx(79, abs=0.5)
    ratio = lambda rate, z=z: 2 * z * z * wn * wn / (rate * 2 * math.pi / 60)  # noqa: E731
    assert 50 * 2 * math.pi / 60 == pytest.approx(quoted("rotor_measurements", "5.2"), abs=0.05)
    assert ratio(50) == pytest.approx(15, abs=0.5)
    assert ratio(500) == pytest.approx(quoted("rotor_measurements", "1.5"), abs=0.05)
    assert ratio(2000) == pytest.approx(quoted("rotor_measurements", "0.38"), abs=0.005)
    assert ratio(2000, z=quoted("rotor_measurements", "10 %") / 100) == pytest.approx(
        quoted("rotor_measurements", "9.4"), abs=0.05
    )
    late, height, _ = _late_and_height(50.0)
    assert late == pytest.approx(quoted("rotor_measurements", "0.5 %"), abs=0.1)
    assert height == pytest.approx(quoted("rotor_measurements", "99 %"), abs=0.6)
    late, height, _ = _late_and_height(500.0)
    assert late == pytest.approx(quoted("rotor_measurements", "3 %"), abs=0.5)
    assert height == pytest.approx(quoted("rotor_measurements", "88 %"), abs=0.6)
    late, height, early = _late_and_height(2000.0)
    assert late == pytest.approx(quoted("rotor_measurements", "8 %"), abs=0.5)
    assert height == pytest.approx(quoted("rotor_measurements", "70 %"), abs=0.6)
    assert early == pytest.approx(quoted("rotor_measurements", "7 %"), abs=0.5)
    st, r, steady = _single_run(accel=2000.0, decel=2000.0, zeta=10.0)
    assert _peak(r, st, Stage.UP)[1] == pytest.approx(steady, rel=0.01)  # the full steady height


def test_a_single_mode_by_a_constant_force_and_by_its_unbalance():
    st, r, _ = _single_run(drive=v.Drive.CONSTANT)
    a = np.abs(v.measured(r, st, Stage.UP)[1][:, 0]) * 1e6
    static = rm.ONE_MODE_PEAK * 1e6 * 2 * 0.02  # F/k: the peak's 2ζ, 2 µm
    assert a[0] == pytest.approx(static / (1 - 0.1**2), rel=0.01)  # amplified a little at slow roll, N_c/10
    assert a[-1] == pytest.approx(quoted("rotor_measurements", "0.67"), abs=0.01)  # a third of it at 2N_c
    st, r, _ = _single_run(drive=v.Drive.UNBALANCE)
    a = np.abs(v.measured(r, st, Stage.UP)[1][:, 0]) * 1e6
    assert a[0] < 0.05 and a[-1] == pytest.approx(quoted("rotor_measurements", "2.7"), abs=0.05)


def test_weighting_a_constant_force_by_omega_squared_puts_a_false_critical_near_slow_roll():
    """The notes' *When the weighting matters*: over the whole run, a constant force's vectors divided by Ω² grow
    toward slow roll, and half-power and the circle fit read a critical there; as measured, they find the mode."""
    s = v.MeasureState("", "", system=v.System.SINGLE, drive=v.Drive.CONSTANT, accel=200.0, decel=200.0, checked=(0,))
    r = v.live(s, v.run_rotor(s, OPENING.rotor), v.run_top(s, OPENING.top_rpm))
    assert r is not None
    while not r.finished:
        r.advance(5.0)
    whole = s.with_(band_lo=300.0, band_hi=6000.0)
    for method in (rf.Method.HALF_POWER, rf.Method.CIRCLE):
        weighted = next(x for x in v.fit_view(r, whole.with_(method=method, weight=rf.Weight.UNBALANCE)).rows
                        if x.leg == "Mean")  # fmt: skip
        assert weighted.rpm < 400 and 100 * weighted.zeta >= quoted("rotor_measurements", "20 %")
        measured = next(x for x in v.fit_view(r, whole.with_(method=method)).rows if x.leg == "Mean")
        assert measured.rpm == pytest.approx(3000, rel=0.01)


def test_the_dft_follows_a_fast_critical_and_its_ringing_and_the_band_filter_does_not():
    """The notes' "Which tracker is right?": the single mode run up at 2000 rpm/s, quiet; the largest raw reading in
    each revolution against both trackers, and the beat after the peak."""
    s = v.MeasureState("", "", system=v.System.SINGLE, accel=2000.0, decel=2000.0, noise=0.0, checked=(0,))
    r = v.live(s, v.run_rotor(s, OPENING.rotor), v.run_top(s, OPENING.top_rpm))
    assert r is not None
    chunks, last = [], -1.0
    while not r.finished:
        r.advance(0.02)
        t, y = r.raw.window(0.05)
        chunks.append(y[t > last])
        last = float(t[-1])
    y = np.concatenate(chunks)
    rpm, turn, x = y[:, 0], y[:, 1], np.abs(y[:, 2]) * 1e6
    up = np.arange(len(rpm)) < np.argmax(rpm)
    rev = np.floor(np.unwrap(turn[up]) / (2 * np.pi)).astype(int)
    speeds, peaks = [], []
    for k in np.unique(rev):
        m = rev == k
        if m.sum() > 3:
            speeds.append(float(rpm[up][m].mean()))
            peaks.append(float(x[up][m].max()))
    er, ea = np.array(speeds), np.array(peaks)
    i = int(np.argmax(ea))
    assert ea[i] == pytest.approx(quoted("rotor_measurements", "34.8"), abs=0.05)
    assert er[i] == pytest.approx(3245, abs=1)
    turns = [j for j in range(i + 1, len(ea) - 1) if (ea[j] - ea[j - 1]) * (ea[j + 1] - ea[j]) <= 0][:3]
    beat = [ea[j] for j in turns]  # down, up, down
    assert beat == pytest.approx(
        [
            quoted("rotor_measurements", "6.3"),
            quoted("rotor_measurements", "15.7"),
            quoted("rotor_measurements", "5.3"),
        ],
        abs=0.05,
    )
    R, V = v.measured(r, s.with_(tracking=v.Tracking.DFT), Stage.UP)
    dft = np.abs(V[:, 0]) * 1e6
    k = int(np.argmax(dft))
    assert dft[k] == pytest.approx(quoted("rotor_measurements", "34.9"), abs=0.05) and R[k] == pytest.approx(
        3245, abs=1
    )
    at = {j: float(np.interp(er[j], R, dft)) for j in turns}
    assert abs(at[turns[1]] - ea[turns[1]]) < 0.5  # on the crest, within half a micron
    assert (
        at[turns[0]] < ea[turns[0]] and at[turns[2]] < ea[turns[2]]
    )  # lower in the troughs: the free ringing isn't 1X
    R, V = v.measured(r, s.with_(tracking=v.Tracking.BAND), Stage.UP)
    band = np.abs(V[:, 0]) * 1e6
    k = int(np.argmax(band))
    assert band[k] == pytest.approx(quoted("rotor_measurements", "9.4"), abs=0.05) and R[k] == pytest.approx(
        3372, abs=1
    )
