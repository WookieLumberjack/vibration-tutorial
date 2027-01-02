"""Modal parameters from a running rotor's 1X vectors (`core/rotor_fits.py`, #478 Phase 6): each method on the steady
curve and on a run, LSCF on one sensor and on all, the weighting and the compensation, and the MAC against speed."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vib_tutorial.core import rotor_fits as rf
from vib_tutorial.core import rotor_measurements as rm
from vib_tutorial.core.rotor_builder import assemble
from vib_tutorial.course.rotor_builder_trials import OPENING_ROTOR
from vib_tutorial.view_models.live_measurement import LiveMeasurement, Setup, Stage

ASSEMBLY = assemble(OPENING_ROTOR)
SENSORS = rm.sensors(OPENING_ROTOR)
ALL = list(range(len(SENSORS)))
CRITICALS = rm.compatibility(OPENING_ROTOR, 6000.0).criticals  # 2584, 2878, 3801 and 4389 rpm
SECOND = (2750.0, 3100.0)  # round the 2878 rpm critical
B1_45R = 1  # bearing 1's 45°R probe


NO_BOW = rm.Bow()


def steady(bow=NO_BOW, n=1200):
    rpm = np.linspace(300.0, 6000.0, n)
    return rpm, rm.steady_vectors(ASSEMBLY, SENSORS, rpm, bow)


@pytest.fixture(scope="module")
def prepared():
    return rf.prepare(*steady(), SENSORS)


def test_lscf_on_every_sensor_finds_the_criticals_an_unbalance_drives(prepared):
    fit = rf.fit(prepared, rf.Method.LSCF, ALL, 2300.0, 4800.0)
    rows = rf.compare(fit.found, CRITICALS, 2300.0, 4800.0)
    found = {round(r.critical.rpm): r for r in rows}
    for rpm in (2584, 2878, 4389):
        assert abs(found[rpm].rpm_error) < 1e-4 and abs(found[rpm].zeta_error) < 1e-3
    assert found[3801].found is None  # the midspan unbalance doesn't drive it: nothing to find


def test_a_mode_the_unbalance_cant_drive_has_no_mac_with_the_response(prepared):
    mac = rf.mac_by_speed(ASSEMBLY, SENSORS, prepared)
    assert mac.mac[:, 2].max() < 1e-6  # the 3801 rpm mode, at every speed
    for branch, critical in ((0, 2584.4), (1, 2878.4), (3, 4389.0)):
        i = int(np.argmin(np.abs(prepared.rpm - critical)))
        assert mac.mac[i, branch] > 0.95  # at its own critical the response is its mode
    assert mac.hz[0, :4] * 60 == pytest.approx([2584, 2878, 3802, 4389], abs=2)


@pytest.mark.parametrize("method", rf.SINGLE)
def test_each_single_sensor_method_on_the_steady_curve(prepared, method):
    fit = rf.fit(prepared, method, [B1_45R], *SECOND)
    (f,) = fit.found
    assert f.rpm == pytest.approx(2878.4, rel=0.002)
    assert f.zeta == pytest.approx(0.00622, rel=0.15)  # the half-power's and the slope's few points a band
    assert f.sensor == B1_45R


def test_lscf_on_one_sensor_or_all(prepared):
    one = rf.fit(prepared, rf.Method.LSCF, [B1_45R], *SECOND)
    every = rf.fit(prepared, rf.Method.LSCF, ALL, *SECOND)
    for fit in (one, every):
        assert [round(f.rpm) for f in fit.found] == [2878]
        assert fit.curve is not None and fit.stabilization is not None
    _, curve = every.curve
    band = prepared.band(*SECOND)
    # one pole and two residual terms: the 2584 rpm mode's tail is in the band
    assert np.abs(curve - prepared.vectors[band]).max() < 0.01 * np.abs(prepared.vectors[band]).max()
    assert np.isnan(rf.shape_mac(ASSEMBLY, SENSORS, one.found[0])).all()  # one sensor: no shape to compare
    assert rf.shape_mac(ASSEMBLY, SENSORS, every.found[0])[1] > 0.999


def test_the_readers_picks(prepared):
    auto = rf.fit(prepared, rf.Method.LSCF, ALL, *SECOND)
    stab = auto.stabilization
    assert stab is not None
    order = stab.orders[-1]
    i = int(np.argmin(np.abs(np.abs(stab.poles[-1]) / (2 * np.pi) * 60 - 2878.4)))
    picked = rf.fit(prepared, rf.Method.LSCF, ALL, *SECOND, picks=[(order, i)])
    assert picked.found[0].rpm == pytest.approx(auto.found[0].rpm, rel=1e-6)
    assert rf.fit(prepared, rf.Method.LSCF, ALL, *SECOND, picks=[(99, 0)]).notes == ["unstable"]


def test_weighting_moves_the_amplitude_not_the_phase():
    rpm, V = steady()
    raw, weighted = (rf.prepare(rpm, V, SENSORS, weight=w) for w in rf.Weight)
    band = (4150.0, 4650.0)  # the 4389 rpm critical, ζ 3.2 %: the Ω² weighting tilts its peak
    slope = [rf.fit(p, rf.Method.PHASE_SLOPE, [0], *band).found[0] for p in (raw, weighted)]
    assert slope[0].rpm == slope[1].rpm and slope[0].zeta == pytest.approx(slope[1].zeta)
    half = [rf.fit(p, rf.Method.HALF_POWER, [0], *band).found[0] for p in (raw, weighted)]
    assert half[0].rpm > half[1].rpm  # Ω² lifts the high side
    assert half[1].rpm == pytest.approx(4389.0, rel=0.005)


def test_compensation_matters_to_the_half_power_not_the_circle():
    """A bow's slow-roll vector is a constant added to the response: it moves the half-power points, not the circle."""
    bow = rm.Bow(15e-6, np.pi)  # against the heavy spot
    rpm, V = steady(bow)
    slow = rm.steady_vectors(ASSEMBLY, SENSORS, np.array([300.0]), bow)[0]
    raw, comp = (rf.prepare(rpm, V, SENSORS, s, 300.0, weight=rf.Weight.NONE) for s in (None, slow))
    circles = [rf.fit(p, rf.Method.CIRCLE, [B1_45R], *SECOND).found[0] for p in (raw, comp)]
    assert circles[0].zeta == pytest.approx(circles[1].zeta, rel=0.05)
    assert circles[0].rpm == pytest.approx(circles[1].rpm, rel=1e-3)


def test_prepare_integrates_the_velocities_and_sorts():
    rpm = np.array([600.0, 300.0])
    V = np.ones((2, len(SENSORS)), dtype=complex)
    p = rf.prepare(rpm, V, SENSORS, weight=rf.Weight.NONE)
    assert list(p.rpm) == [300.0, 600.0]
    velocity = [k for k, s in enumerate(SENSORS) if s.kind is rm.Kind.VELOCITY]
    assert p.vectors[0, velocity[0]] == pytest.approx(1 / (1j * 300.0 * 2 * np.pi / 60))
    assert p.vectors[0, 0] == 1.0


@pytest.fixture(scope="module")
def run():
    quiet = Setup(probe_noise=0.0, velocity_noise=0.0, accel=100.0, decel=100.0)
    live = LiveMeasurement(OPENING_ROTOR, 3400.0, 300.0, quiet)
    while not live.finished:
        live.advance(1.0)
    return live


def test_a_run_up_reads_late_and_a_coast_down_early(run):
    """At 100 rpm/s the ramp passes the 2878 rpm critical's half-power band in under a second: the run-up's peak is
    late, the coast-down's early, both broadened."""
    found = {}
    for stage in (Stage.UP, Stage.DOWN):
        leg = run.leg(stage)
        assert leg is not None
        p = rf.prepare(*leg.arrays(), SENSORS, run.slow_roll, 300.0)
        found[stage] = rf.fit(p, rf.Method.HALF_POWER, [B1_45R], *SECOND).found[0]
    assert found[Stage.UP].rpm > 2878.4 + 20 > 2878.4 - 20 > found[Stage.DOWN].rpm
    assert found[Stage.UP].zeta > 1.5 * 0.00622 and found[Stage.DOWN].zeta > 1.5 * 0.00622


def test_compare_pairs_nearest_first():
    crit = CRITICALS[:2]
    near = rf.Found(2590.0, 0.02, np.ones(2))
    other = rf.Found(2870.0, 0.01, np.ones(2))
    far = rf.Found(3400.0, 0.01, np.ones(2))
    rows = rf.compare([far, other, near], crit)
    assert rows[0].found is near and rows[1].found is other
    assert rows[0].rpm_error == pytest.approx(2590.0 / crit[0].rpm - 1)
    assert rf.compare([far], crit)[0].found is None
    assert rf.amplification(0.05) == pytest.approx(10.0)


@pytest.mark.slow
def test_a_runs_lscf_finds_both_legs_on_every_noise_seed():
    """`run_select`: a run's pole holds its frequency as the order grows, not its damping; picking columns by
    frequency finds both legs where the measured peaks are, whatever the noise (#705)."""
    import dataclasses

    from vib_tutorial.course import rotor_measurements_trials as course
    from vib_tutorial.course.rotor_builder_trials import OPENING_ROTOR
    from vib_tutorial.view_models import rotor_measurements as v
    from vib_tutorial.view_models.live_measurement import LiveMeasurement

    t = next(x for x in course.TRIALS if x.name == "A slow run").with_(method=rf.Method.LSCF, legs=v.Legs.BOTH)
    c = v.compatible(OPENING_ROTOR, course.SPLIT_TOP)
    for seed in range(4):
        r = LiveMeasurement(
            OPENING_ROTOR, course.SPLIT_TOP, c.slow_roll, dataclasses.replace(v.setup(t, OPENING_ROTOR), seed=seed)
        )
        while not r.finished:
            r.advance(5.0)
        rows: dict[str, v.FitRow] = {}
        for x in v.fit_view(r, t).rows:
            rows.setdefault(x.leg, x)  # each leg's first row: its reading (the longest column); the rest follow
        # Each leg finds the split critical's two modes in columns of nearly the same length, so its reading (the
        # longest) is either, by the machine's round-off: 2803 on one of GitHub's runners, 2848 here.
        assert any(rows["Run-up"].rpm == pytest.approx(m, abs=15) for m in (2905, 2943)), rows["Run-up"].rpm
        assert any(rows["Coast-down"].rpm == pytest.approx(m, abs=15) for m in (2848, 2803)), rows["Coast-down"].rpm


@pytest.mark.slow  # six runs
def test_the_legs_reading_is_the_column_stable_in_damping_on_most_seeds():
    """The walkthrough's case (#705 note 5): the single mode run up at 500 rpm/s, four probes fitted together. The
    ringing after the critical gives some orders two poles at the critical's frequency, which used to cut its
    column short, and the row nearest the exact critical was reported (a computational pole at 2986 rpm, ζ 26 %).
    Now every mode used is listed, and the reading is the column with the most poles stable in damping too
    (3086–3122 rpm, ζ 3.8–4.7 %: the run-up's lag); not the longest column (the critical's poles can wander over
    2.5 % and fall into two columns, while a computational mode near 2790 rpm, ζ 0.3 %, stacks up, stable in
    frequency but never in damping), nor each mode's share of the response (3214 rpm once).

    How many poles hold their damping is a small count that turns on rounding: over 12 seeds on four BLAS kernels
    (thread counts, CPU paths), the reading found the critical 46 times in 48, the other two the steady column at
    3230 rpm, ζ 1.6 %, that the fixed-pole fit makes of the run, or a stray at 3289 rpm (no rule tried did better:
    the longest column 39, columns by both counts 45 and 46). So the critical's column is listed on every seed,
    the reading it on all but two at most, and it holds its damping on at least one pole: what holds on any
    machine, where "every seed" and "two poles" held on one (CI's Linux and Windows read the critical, its column
    one pole stable in damping, on a seed each). At 2 in 48 a seed, two misses in six come about once in 40 runs,
    as macOS's did (12-30, 01-02); three, once in 760 (#1073 TST2)."""
    import dataclasses

    from vib_tutorial.core import identification as ident
    from vib_tutorial.view_models import rotor_measurements as v

    s = v.MeasureState("", "", system=v.System.SINGLE, checked=(0, 1, 2, 3), legs=v.Legs.UP, method=rf.Method.LSCF)
    rotor, top = v.run_rotor(s, OPENING_ROTOR), v.run_top(s, 0.0)
    c = v.compatible(rotor, top)
    critical = lambda x: x.rpm == pytest.approx(3110, rel=0.01) and 0.03 < x.zeta < 0.05  # noqa: E731  (the lag's)
    missed = []
    for seed in range(6):
        r = LiveMeasurement(rotor, top, c.slow_roll, dataclasses.replace(v.setup(s, rotor), seed=seed))
        while not r.finished:
            r.advance(5.0)
        fv = v.fit_view(r, s)
        mine = [x for x in fv.rows if x.who == "4 together"]
        first = mine[0]  # the leg's reading: the column with the most poles stable in damping too
        assert first.damped == max(x.damped for x in mine) and first.damped >= 1, (seed, first)
        assert any(critical(x) for x in mine), (seed, mine)  # every mode used is listed: the critical among them
        assert all(x.orders >= ident.AUTO_RUN for x in mine), seed  # each a column of AUTO_RUN orders at least
        if not critical(first):
            missed.append((seed, first))
    assert len(missed) <= 2, missed


def test_each_single_sensor_method_says_what_it_read(prepared):
    """#705 note 6: what each method read, to draw, ties to what it found."""
    hp = rf.fit(prepared, rf.Method.HALF_POWER, [B1_45R], *SECOND)
    got = hp.inputs
    assert got is not None and got.peak is not None
    (f,) = hp.found
    n1, n2 = got.half
    assert n1 is not None and n2 is not None and n1 < got.peak[0] < n2 and got.peak[0] == f.rpm
    assert (n2 - n1) / (2 * got.peak[0]) == pytest.approx(f.zeta)  # its ζ is its half-power speeds' width
    ps = rf.fit(prepared, rf.Method.PHASE_SLOPE, [B1_45R], *SECOND)
    got = ps.inputs
    assert got is not None and got.steep is not None and got.window is not None
    (f,) = ps.found
    r0, _, slope = got.steep
    assert r0 == f.rpm and got.window[0] < r0 < got.window[1]
    assert 1.0 / (r0 * math.radians(slope)) == pytest.approx(f.zeta)  # ζ = 1/(Ω_n dφ/dΩ)
    cf = rf.fit(prepared, rf.Method.CIRCLE, [B1_45R], *SECOND)
    got = cf.inputs
    assert got is not None and got.points is not None and got.circle is not None and got.resonance is not None
    center, radius = got.circle
    assert np.abs(np.abs(got.points - center) - radius).max() < 0.02 * radius  # the points lie on its circle
    assert len(got.points) >= 6
