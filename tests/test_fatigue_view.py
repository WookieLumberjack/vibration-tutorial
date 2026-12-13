"""The Fatigue page's view model (`view_models/fatigue.py`): its panels, and every trial's note against the
spectral estimates the run settles toward (`live_fatigue.spectral`)."""

from __future__ import annotations

import re
from dataclasses import replace

import numpy as np
import pytest

from vib_tutorial.course.fatigue_trials import OPENING, TRIALS, dirlik_hours
from vib_tutorial.view_models import fatigue as v
from vib_tutorial.view_models.live_fatigue import spectral


def _run(state=OPENING, seconds=10.0):
    run = v.live(state)
    for _ in range(int(seconds)):
        run.advance(1.0)
    return run


def test_the_panels():
    run = _run()
    fb = v.free_body(run)
    assert fb.net.value == pytest.approx(run.bracket.arm * run.acceleration()[0], rel=1e-6)  # m₁ẍ₁: the sum
    assert [a.name for a in fb.arrows] == ["spring", "damper", "mount spring", "mount damper"]
    root = run.bracket.stress_per_newton * fb.arrows[0].value
    assert abs(root) == pytest.approx(abs(run.stress_trace(0.0)[1][-1]), rel=1e-6)  # the stress is the root spring's
    tv = v.trace(run)
    assert tv.stress.x[-1] == pytest.approx(run.t) and tv.sigma == pytest.approx(30.4, abs=0.05)
    rv = v.rainflow_view(run)
    assert len(rv.reversals.x) == v.SHOWN_REVERSALS and 0 < len(rv.open.x) <= len(run.rainflow.stack)
    assert rv.full and "reversals read" in rv.note
    gv = v.ranges_view(run)
    width = gv.counted.x[1] - gv.counted.x[0]
    assert np.sum(gv.counted.y) * width == pytest.approx(1.0, abs=0.02)  # a density (a few ranges past the axis)
    assert np.trapezoid(gv.dirlik_damage.y, gv.dirlik_damage.x) == pytest.approx(1.0)
    dv = v.damage_view(run)
    assert dv.counted.y[-1] == pytest.approx(run.damage()) and dv.spectrum.x[-1] <= run.cycles()
    assert dv.dirlik.y[-1] == pytest.approx(run.prediction().dirlik * dv.dirlik.x[-1])
    past = v.picture_at(run, run.t - 1.0)
    assert past.x.shape == (2,) and not np.allclose(past.x, v.chain_drawing(run).x)
    assert "a life of" in v.readout(run) and "Dirlik's 6.01 hours" in v.readout(run)


def test_what_a_change_restarts():
    run = _run(seconds=3.0)
    v.configure(run, replace(OPENING, b=5.0))
    assert run.cycles() > 0  # a curve only reweighs
    v.configure(run, replace(OPENING, b=5.0, payload=2.0))
    assert run.cycles() == 0 and run.edits


def _hours(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"([\d.]+) hours", text)]


def test_every_trial_s_note_is_what_the_spectrum_says():
    for t in TRIALS:
        s = spectral(v.bracket(t), v.shaking(t), v.curve(t))
        for quoted in _hours(t.note):
            lives = (1 / s.dirlik / v.HOUR, 1 / s.narrow_band / v.HOUR, dirlik_hours(OPENING))
            assert min(abs(quoted - life) for life in lives) < 0.006, (t.name, quoted)
    by = {t.name: t for t in TRIALS}

    def sp(name):
        t = by[name]
        return spectral(v.bracket(t), v.shaking(t), v.curve(t))

    open_ = sp("A bracket on a shaken base")
    assert open_.rates.sigma == pytest.approx(30.4, abs=0.05) and open_.rates.alpha2 == pytest.approx(0.81, abs=0.005)
    assert v.modes(v.live(OPENING)) == pytest.approx((30.1, 75.4), abs=0.05)
    heavy = sp("A heavier payload")
    assert heavy.rates.alpha2 == pytest.approx(0.68, abs=0.005)
    assert 100 * (heavy.narrow_band / heavy.dirlik - 1) == pytest.approx(24, abs=0.5)
    stiff = sp("A stiff mount")
    assert stiff.rates.alpha2 == pytest.approx(0.95, abs=0.005) and stiff.rates.sigma == pytest.approx(49.8, abs=0.05)
    assert 100 * (stiff.narrow_band / stiff.dirlik - 1) == pytest.approx(1.2, abs=0.05)
    twice = sp("Twice the RMS")
    assert twice.dirlik / open_.dirlik == pytest.approx(8.0, rel=1e-3)
    assert 1 / twice.dirlik / 60 == pytest.approx(45, abs=0.5)  # minutes
    steep = sp("A steeper S–N curve")
    assert 100 * (steep.narrow_band / steep.dirlik - 1) == pytest.approx(16, abs=0.5)
    damped = sp("More damping")
    assert damped.rates.sigma == pytest.approx(19.2, abs=0.05)
    assert 1 / damped.dirlik / v.HOUR == pytest.approx(24.2, abs=0.05)
    assert open_.dirlik / damped.dirlik == pytest.approx(4.0, abs=0.05)
    assert 2.5**1.5 == pytest.approx(4.0, abs=0.05)


def test_the_count_settles_toward_dirlik():
    run = _run(seconds=120.0)
    assert run.damage_rate() == pytest.approx(run.prediction().dirlik, rel=0.2)
