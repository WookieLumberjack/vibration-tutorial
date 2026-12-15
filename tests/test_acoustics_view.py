"""The Vibro-acoustics page's view model (`view_models/acoustics.py`): its panels, and every trial's note against the
panel's steady response (what a dwell's point lands on, within its 0.4 %) and the core's formulas."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from vib_tutorial.core import radiation as rad
from vib_tutorial.course.acoustics_trials import OPENING, TRIALS
from vib_tutorial.view_models import acoustics as v
from vib_tutorial.view_models.live_acoustics import Kind, first_mode, pace


def _landed(state=OPENING):
    run = v.live(state)
    envelope = v.Envelope()
    while not run.landed:
        run.advance(5 * pace(run.panel, run.drive))
        envelope.sample(run)
    return run, envelope


def _steady(state):
    """The point a dwell lands on, from the modes' exact steady response."""
    run = v.live(state)
    return run.measured(run.steady_phasors())


def test_the_panels():
    run, envelope = _landed()
    fb = v.free_body(run)
    assert [a.name for a in fb.arrows] == ["shaker", "edges", "damping"]
    assert fb.net.value == pytest.approx(sum(a.value for a in fb.arrows))
    # the modes' share of the shaker's force is the force, near enough (the modes up to 12 kHz)
    assert fb.arrows[0].value == pytest.approx(math.sin(run.theta()), abs=0.08)
    tv = v.trace(run, envelope)
    assert tv.span[1] >= run.t > tv.span[0] and tv.settled_at == pytest.approx(run.changed_at + run.settle_time())
    point = v.landed_now(run)
    assert point is not None
    peak = abs(complex(np.sum(run.landed_phasors * run.probe_weights())))
    assert tv.amplitude.y[-1] == pytest.approx(1e3 * peak, rel=0.01)  # mm/s: the envelope settles on the phasor's
    assert v.readout(run).startswith("Landed at 500 Hz") and f"σ = {v.sig(point.sigma)}" in v.readout(run)
    pd = v.panel_drawing(run)
    assert pd.u.shape == (pd.y.size, pd.x.size) and pd.shaker == pytest.approx((0.21, 0.132))
    empty = v.slice_drawing(run)
    assert empty.p is None and empty.caption.startswith("The sound lands")
    field = run.slice_job()()
    sd = v.slice_drawing(run, field, run.landed_hz)
    assert sd.p.shape == (sd.z.size, sd.x.size) and sd.caption == "The sound at 500 Hz"
    rv = v.radiation_view(run)
    assert rv.current.y[0] == pytest.approx(point.sigma) and rv.fc == pytest.approx(3988, abs=1)
    sv = v.sea_view(run)
    assert sv.power_in.y[0] == pytest.approx(point.power_in) and "small leak" in sv.note
    assert sv.p_infinite == pytest.approx(565e-6, rel=1e-3)
    assert "shaker's points aren't" in v.transmission_view(run).note
    v.configure(run, replace(OPENING, kind=Kind.SOUND, angle=60.0))
    assert not run.landed and v.slice_drawing(run, field, 500.0).incoming == pytest.approx(math.radians(60))
    tv2 = v.transmission_view(run)
    assert tv2.coincidence == pytest.approx(5317, abs=1) and not tv2.current.x.size
    assert v.free_body(run).arrows[0].name == "sound"


def test_a_change_measures_again_and_keeps_the_points():
    run, _ = _landed()
    v.configure(run, replace(OPENING, loss=0.02))
    assert not run.landed and len(run.recorder.points) == 1
    assert v.landed_now(run) is None and v.readout(run).startswith("Settling at 500 Hz")
    assert v.radiation_view(run).earlier.x.size == 1 and not v.radiation_view(run).current.x.size


def _trial(name):
    return next(t for t in TRIALS if t.name == name)


def test_every_trial_s_note_is_what_the_panel_does():
    assert len(TRIALS) == 8 and {t.tab for t in TRIALS} == {v.TAB_RADIATION, v.TAB_TRANSMISSION, v.TAB_SEA}
    steel = v.panel(OPENING)
    fc = rad.critical_frequency(steel.plate)
    assert fc == pytest.approx(3990, abs=5)  # 3.99 kHz
    # a corner mode
    t = _trial("A corner mode")
    assert first_mode(steel) == pytest.approx(t.freq, abs=0.05) and 343 / t.freq == pytest.approx(5.2, abs=0.05)
    p = _steady(t)
    one = float(rad.modal_efficiency(steel.plate, np.array([1]), np.array([1]), t.freq)[0, 0])
    assert p.sigma == pytest.approx(0.0369, abs=5e-5) and one == pytest.approx(0.0369, abs=5e-5)
    # above coincidence
    t = _trial("Above coincidence")
    p = _steady(t)
    assert p.sigma == pytest.approx(1.66, abs=0.005)
    assert float(rad.maidanik(steel.plate, t.freq)) == pytest.approx(1.65, abs=0.005)
    assert math.degrees(math.asin(math.sqrt(fc / t.freq))) == pytest.approx(52.7, abs=0.05)
    # sound is a small leak
    assert rad.radiation_loss_factor(steel.plate, 1000.0) == pytest.approx(0.000152, abs=5e-7)
    assert 0.01 / rad.radiation_loss_factor(steel.plate, 1000.0) == pytest.approx(66, abs=0.5)
    p = _steady(replace(OPENING, freq=1000.0))
    assert 100 * p.radiated / p.power_in == pytest.approx(2.1, abs=0.05)
    assert 1 / (16 * math.sqrt(steel.plate.rigidity * steel.plate.surface_mass)) == pytest.approx(565e-6, abs=5e-7)
    # the mass law
    assert steel.plate.surface_mass == pytest.approx(23.6, abs=0.051)
    for f, law, panel_tl in ((1000.0, 45.0, 45.9), (2000.0, 51.0, 51.3)):
        assert float(rad.mass_law(steel.plate, f)) == pytest.approx(law, abs=0.05)
        assert _steady(replace(OPENING, kind=Kind.SOUND, freq=f)).tl == pytest.approx(panel_tl, abs=0.05)
    # coincidence at an angle, and damped
    t = _trial("Coincidence at an angle")
    assert fc / math.sin(math.radians(60)) ** 2 == pytest.approx(t.freq, abs=0.5)
    assert _steady(t).tl == pytest.approx(20.5, abs=0.05)
    assert float(rad.mass_law(steel.plate, t.freq)) == pytest.approx(59.5, abs=0.05)
    damped = _trial("Damping at coincidence")
    assert damped.loss == 10 * OPENING.loss and _steady(damped).tl == pytest.approx(36.8, abs=0.05)
    below = replace(damped, freq=2000.0)
    assert _steady(replace(below, loss=0.01)).tl == pytest.approx(43.0, abs=0.05)
    assert _steady(below).tl == pytest.approx(43.3, abs=0.05)
    # a glass pane
    glass = v.panel(_trial("A glass pane"))
    assert rad.critical_frequency(glass.plate) == pytest.approx(1200, abs=5)


def test_glass_radiates_fully_from_its_critical_frequency():
    t = _trial("A glass pane")
    fc = rad.critical_frequency(v.panel(t).plate)
    assert _steady(replace(t, freq=1.6 * fc)).sigma > 0.8
    assert _steady(replace(OPENING, freq=1.6 * fc)).sigma < 0.3  # the steel's, well below 1
