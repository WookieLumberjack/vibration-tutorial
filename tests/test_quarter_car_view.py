"""The Quarter-car's view model: each trial's note against the exact PSDs its drive settles to (and the drive's
RMS close to them), and the panels."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from vib_tutorial.core.quarter_car import Car, Output, response
from vib_tutorial.course.quarter_car_trials import TRIALS
from vib_tutorial.view_models import quarter_car as view


def trial(name: str):
    return next(t for t in TRIALS if t.name.startswith(name))


def numbers(name: str):
    t = trial(name)
    c = view.car(t)
    return c, response(c, view.road(t))


def test_each_trials_numbers():
    c, r = numbers("A car on an average road")
    assert c.modes() == pytest.approx((1.24, 11.8), abs=0.01)
    assert (r.rms[Output.BODY], 1e3 * r.rms[Output.TRAVEL], 100 * r.load_ratio) == pytest.approx(
        (1.48, 10.7, 23.9), abs=0.05
    )
    _, r = numbers("Rougher and faster")
    assert (r.rms[Output.BODY], 100 * r.lift_probability) == pytest.approx((3.63, 4.39), abs=0.005)
    assert 100 * r.load_ratio == pytest.approx(58.6, abs=0.05)
    c, r = numbers("A softer damper")
    assert (c.body_zeta(), r.rms[Output.BODY], 100 * r.load_ratio, 1e3 * r.rms[Output.TRAVEL]) == pytest.approx(
        (0.169, 1.36, 29.0, 14.4), abs=0.05
    )
    c, r = numbers("A firmer damper")
    assert (c.body_zeta(), r.rms[Output.BODY]) == pytest.approx((0.478, 1.72), abs=0.005)
    assert 100 * r.load_ratio == pytest.approx(22.7, abs=0.05)
    c, r = numbers("A softer spring")
    assert (c.modes()[0], r.rms[Output.BODY], 1e3 * c.sprung * 9.80665 / c.spring) == pytest.approx(
        (0.897, 1.35, 294), abs=0.5
    )
    assert c.modes()[0] == pytest.approx(0.897, abs=5e-4)
    c, r = numbers("A heavier wheel")
    assert c.modes()[1] == pytest.approx(9.65, abs=0.005)
    assert 100 * r.load_ratio == pytest.approx(26.4, abs=0.05)
    h = view.half_car(trial("Half a car"))
    assert h.wheelbase == pytest.approx(2.6)
    assert h.ends() == pytest.approx((1.19, 1.40), abs=0.005) and h.modes()[:2] == pytest.approx(h.ends(), abs=0.01)
    v = trial("Half a car").kmh / 3.6
    assert (h.wheelbase / v, v / (2 * h.wheelbase), v / h.wheelbase) == pytest.approx((0.13, 3.85, 7.69), abs=0.005)


def test_the_drive_settles_to_the_exact_values():
    """Five minutes of the opening drive: its RMS values within a few percent of the PSDs' areas."""
    s = TRIALS[0]
    run = view.live(s)
    for _ in range(300):
        run.advance(1.0)
    r = response(view.car(s), view.road(s))
    exact = (r.rms[Output.BODY], r.rms[Output.TRAVEL], r.rms[Output.TYRE])
    assert run.rms() == pytest.approx(exact, rel=0.05)


def test_the_panels():
    s = view.CarState("", "")
    run = view.live(s)
    assert view.readout(run).startswith("Counting")
    assert view.psd_view(run, view.BODY, False).note.startswith("Building")
    for _ in range(20):
        run.advance(1.0)
    p = view.car_picture(run, 3.0)
    assert len(p.wheels) == 1 and {n for n, *_ in p.spots} == {"sprung", "spring", "damper", "unsprung"}
    assert p.road.x.min() >= p.x_range[0] and p.road.x.max() <= p.x_range[1]
    fb = view.free_body(run)
    assert fb.net.value == pytest.approx(math.fsum(a.value for a in fb.arrows))
    accel = run.record.y[run.record.size - 1, 2]  # the body's acceleration, recorded
    assert fb.net.value == pytest.approx(s.sprung * accel, rel=1e-6, abs=1e-6)
    tv = view.trace(run)
    assert tv.road.x.size and tv.top > 0
    pv = view.psd_view(run, view.TYRE, True)
    assert pv.built.x.size and pv.theory.x.size and "leave the road" in pv.note
    tr = view.trade_view(s, run)
    assert len(tr.curves) == len(view.SPRING_FACTORS) and tr.drive.x.size == 1
    assert "comfort is best at 819" in tr.note

    view.configure(run, replace(s, half=True))
    assert run.n == 4
    for _ in range(5):
        run.advance(1.0)
    p = view.car_picture(run, 3.0)
    assert len(p.wheels) == 2
    fb = view.free_body(run)
    assert fb.outline is not None and len(fb.arrows) == 4
    hv = view.half_view(replace(s, half=True), run)
    assert hv.modes == pytest.approx(hv.ends, abs=0.01) and "pitches" in hv.note
    assert view.trace(run).rear.x.size


def test_configure_changes_only_what_differs():
    s = view.CarState("", "")
    run = view.live(s)
    run.advance(2.0)
    view.configure(run, s)
    assert not run.edits
    view.configure(run, replace(s, damper=2000.0))
    assert run.car == Car(damper=2000.0) and len(run.edits) == 1
    view.configure(run, replace(s, damper=2000.0, kmh=90.0))
    assert run.speed == pytest.approx(25.0)
