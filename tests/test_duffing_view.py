"""Duffing & Mathieu's view model and trials (`view_models/duffing.py`, `course/duffing_trials.py`): every trial's
numbers against a run of the live model started as the page starts it, and the panels from those runs."""

import math

import numpy as np
import pytest

from vib_tutorial.core.duffing import Sweep, measured_jump, parametric_amplitudes, response_curve, tongue_hz
from vib_tutorial.course.duffing_trials import TRIALS
from vib_tutorial.view_models import duffing as v
from vib_tutorial.view_models import live_duffing as ld

TRIAL = {t.name: t for t in TRIALS}


def started(t: v.DuffingTrial) -> ld.LiveDuffing:
    """The live model as the page starts a trial: a hand on the upper branch, a pluck, or a sweep."""
    live = ld.LiveDuffing(t.params(), t.excitation())
    if t.upper:
        a, stable = v.steady_states(t, t.freq_hz)
        live.start_on(float(a[stable].max()))
    elif t.pluck_mm:
        live.hold(1e-3 * t.pluck_mm)
        live.let_go()
    if t.sweep is not Sweep.HOLD:
        live.sweep(t.sweep, *v.span(t), v.SWEEP_TIME)
    return live


def run(live: ld.LiveDuffing, seconds: float, chunk: float = 0.5):
    landed = pumped = None
    for _ in range(round(seconds / chunk)):
        live.advance(chunk)
        landed = ld.steady(live) or landed
        pumped = pumped or ld.pump_point(live)
    return landed, pumped


def folds(t: v.DuffingTrial) -> list[float]:
    return sorted(f.freq_hz for f in response_curve(t.oscillator(), 7.0).folds)


def test_eight_trials_and_their_predictions():
    assert len(TRIALS) == 8 and sum(t.predict is not None for t in TRIALS) == 6


def test_the_sweeps_jump_just_past_harmonic_balances_folds():
    hard = TRIAL["Hardening spring: up, then down"]
    assert v.span(hard) == pytest.approx((1.91, 6.05), abs=0.005)
    assert folds(hard) == pytest.approx([3.64, 4.45], abs=0.005)
    live = started(hard)
    run(live, 245.0, 1.0)
    up, down = measured_jump(live.cycles, "up"), measured_jump(live.cycles, "down")
    assert up is not None and 4.45 < up < 4.8 and down is not None and 3.45 < down < 3.64
    assert not live.sweeping and "Measured: the jump at" in v.readout(
        hard, live.t, live.freq_hz, False, live.cycles, None, False, False
    )
    hb = response_curve(hard.oscillator(), 7.0).folds
    assert max(f.amplitude for f in hb) == pytest.approx(0.0714, abs=5e-4)  # "about 71 mm to 5 mm"
    assert min(f.lands_at for f in hb) == pytest.approx(0.0052, abs=5e-4)
    assert folds(v.DuffingTrial("", "", damping=3.0)) == []  # the prediction: three times the damping, no jump

    soft = TRIAL["Softening spring: up, then down"]
    assert folds(soft) == pytest.approx([2.55, 2.97], abs=0.005)
    live = started(soft)
    run(live, 245.0, 1.0)
    up, down = measured_jump(live.cycles, "up"), measured_jump(live.cycles, "down")
    assert up is not None and 2.97 < up < 3.2 and down is not None and 2.3 < down < 2.55
    up_fold = next(f for f in response_curve(soft.oscillator(), 7.0).folds if f.freq_hz > 2.9)
    assert (up_fold.amplitude, up_fold.lands_at) == pytest.approx((0.036, 0.065), abs=5e-4)


def test_two_stable_states_at_four_hertz():
    t = TRIAL["Two stable states"]
    a, stable = v.steady_states(t, 4.0)
    assert 1e3 * a == pytest.approx([8.80, 52.0, 58.3], abs=0.05) and stable.tolist() == [True, False, True]
    upper, _ = run(started(t), 40.0)
    assert upper is not None and 1e3 * upper.amplitude == pytest.approx(57.8, abs=0.05)
    lower, _ = run(ld.LiveDuffing(t.params(), t.excitation()), 40.0)  # the prediction: from rest
    assert lower is not None and 1e3 * lower.amplitude == pytest.approx(8.80, abs=0.005)


def test_a_pluck_traces_the_backbone_and_a_harder_one_is_faster():
    t = TRIAL["Pluck it: the backbone"]
    live = started(t)
    run(live, 20.0)
    bone = ld.backbone(live)
    assert bone is not None
    assert 1e3 * bone.amplitude[0] == pytest.approx(43.2, abs=0.05) and bone.freq_hz[0] == pytest.approx(
        3.69, abs=0.005
    )
    assert bone.freq_hz[-1] == pytest.approx(3.18, abs=0.005)
    view = v.response_view(t, [], [], live.cycles, bone, live.freq_hz)
    assert view.bone.x.size == bone.amplitude.size and "swings since the pluck" in view.note
    harder = started(v.DuffingTrial("", "", mode=ld.FREE, pluck_mm=80.0))
    run(harder, 1.0)
    first = ld.backbone(harder)
    assert first is not None and first.freq_hz[0] > 3.69


def test_over_the_hilltop():
    t = TRIAL["Over the hilltop"]
    assert t.oscillator().escape == pytest.approx(0.1)
    live = started(t)
    run(live, 2.0)
    assert live.escaped and "ran away" in v.readout(t, live.t, live.freq_hz, False, [], None, True, False)
    inside = started(v.DuffingTrial("", "", mode=ld.FREE, cubic=-4e4, pluck_mm=95.0))  # the prediction
    run(inside, 10.0)
    bone = ld.backbone(inside)
    assert not inside.escaped and bone is not None and bone.freq_hz[0] == pytest.approx(2.65, abs=0.005)


def test_pumping_a_linear_spring_grows_it_without_bound():
    t = TRIAL["Pump a linear spring"]
    assert t.freq_hz == pytest.approx(2 * t.params().natural_hz, abs=5e-4)
    live = started(t)
    _, point = run(live, 30.0, 0.25)
    assert point is not None and point.grows and point.rate == pytest.approx(0.05, abs=0.0015)
    assert live.escaped
    chart = v.chart_view(t, [point], live.freq_hz)
    assert chart.grew.x.size == 1 and "grew as" in chart.note
    stays = v.DuffingTrial("", "", mode=ld.PUMP, cubic=0.0, freq_hz=t.params().natural_hz)  # the prediction
    _, rest = run(started(stays), 25.0, 0.25)
    assert rest is not None and not rest.grows


def test_pumping_a_hardening_spring_settles_on_its_branch():
    t = TRIAL["Pump a hardening spring"]
    landed, point = run(started(t), 60.0, 0.25)
    assert point is not None and point.grows
    # landed within its steadiness tolerance (`live_duffing.TOLERANCE`, 0.2 %) of harmonic balance's
    assert landed is not None and landed.half and 1e3 * landed.amplitude == pytest.approx(27.5, abs=0.1)
    a, stable = parametric_amplitudes(t.oscillator(), t.freq_hz)
    assert 1e3 * a[stable].max() == pytest.approx(27.5, abs=0.05)
    assert tongue_hz(t.oscillator()) == pytest.approx((5.89, 6.80), abs=0.005)
    lower = v.DuffingTrial("", "", mode=ld.PUMP, freq_hz=1.6 * t.params().natural_hz)  # the prediction
    assert lower.freq_hz == pytest.approx(5.09, abs=0.005)
    _, rest = run(started(lower), 25.0, 0.25)
    assert rest is not None and not rest.grows


def test_chaos_never_settles():
    t = TRIAL["Chaos"]
    w = 2 * math.pi
    assert (t.damping / w, t.cubic / w**2, t.force / w**2) == pytest.approx((0.05, 1.0, 7.5), rel=2e-3)  # Ueda's
    live = started(t)
    run(live, 200.0, 1.0)
    section = np.array(v.section(live.cycles, 0.0))
    assert section.shape[0] > 150
    late = section[-50:]
    assert np.ptp(late[:, 1]) > 10.0  # the section's dot lands all over: no steady swing, no subharmonic
    view = v.phase_view(np.zeros(2), np.zeros(2), list(map(tuple, section)), ld.harmonics(live))
    assert view.section.x.size == section.shape[0] and "Poincaré" in view.note


def test_the_panels_texts():
    t = v.DuffingTrial("", "")
    assert v.info(t).startswith("Small swings: f<sub>n</sub> = 3.18 Hz, ζ = 2.5 %.")
    assert "the cubic adds" in v.info(t)
    assert "Escape amplitude 100 mm" in v.info(v.DuffingTrial("", "", cubic=-4e4))
    assert v.readout(t, 0.0, 3.0, False, [], None, False, False).startswith("Start")
    shown = v.response_view(v.DuffingTrial("", "", theory=True), [], [], [], None, 3.0)
    assert shown.theory is not None and "stable" in shown.legend and "linear" in shown.legend
    assert v.response_view(t, [], [], [], None, 3.0).theory is None
    assert v.chart_view(v.DuffingTrial("", "", stiffness=0.0), [], 1.0).note == v.NO_SPRING


def test_floquets_chart():
    c = v.chart(0.025)
    assert c.growth.shape == (186, 61) and c.zeta == 0.025
    assert c.rect[0] < v.CHART_RATIOS[0] and c.rect[0] + c.rect[2] > v.CHART_RATIOS[-1]
    tip = np.nanmin(c.tongue.y[np.isfinite(c.tongue.x)])
    assert tip == pytest.approx(4 * 0.025, abs=v.CHART_DEPTHS[1])  # the first tongue's tip: μ = 4ζ
