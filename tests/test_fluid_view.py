"""Fluid–structure's view model (`view_models/fluid.py`) against runs of the live model, and every trial's numbers
against its run (no Qt)."""

import math

import numpy as np
import pytest

from vib_tutorial.course.fluid_trials import TRIALS
from vib_tutorial.view_models import fluid as v
from vib_tutorial.view_models import live_fluid as lf
from vib_tutorial.view_models.fluid import FluidTrial, Landed
from vib_tutorial.view_models.live_fluid import AIR, CYLINDER, DRIVE, TANK_HELD, TANK_ON


def trial(name: str) -> FluidTrial:
    return next(t for t in TRIALS if t.name == name)


def run(t: FluidTrial, longest: float = 400.0, settle: float = 0.0):
    """The trial run as the page starts it, until its point lands (then `settle` s more, measuring on)."""
    live = lf.LiveFluid(t.params(), t.excitation())
    if t.pluck_mm:
        live.hold("body", 1e-3 * t.pluck_mm)
        live.let_go()
    elif t.tap_mm:
        live.hold("surface", 1e-3 * t.tap_mm)
        live.let_go()
    measure = {CYLINDER: lf.added_point, TANK_HELD: lf.slosh_point, TANK_ON: lf.dwell}[t.body]
    point = None
    while live.t < longest:
        live.advance(0.2)
        point = measure(live) or point
        if point is not None and settle <= 0:
            break
        if point is not None:
            settle -= 0.2
    assert point is not None, f"{t.name}: nothing landed in {longest} s"
    return live, point


def numbers(note: str) -> set[str]:
    import re

    return set(re.findall(r"\d+(?:\.\d+)?", note.replace(",", "")))


def says(t: FluidTrial, value: float, digits: int = 3) -> None:
    from vib_tutorial.view_models.text import number

    text = number(value, digits, zeros=True)
    assert text in numbers(t.note), f"{t.name}: {text} not in its note"


def test_trials_are_eight_with_three_predictions():
    assert len(TRIALS) == 8
    assert sum(t.predict is not None for t in TRIALS) == 3
    assert {t.body for t in TRIALS} == {CYLINDER, TANK_HELD, TANK_ON}


@pytest.mark.parametrize(
    "name, wet, extra",
    [
        ("A cylinder in water", 1.91, ()),
        ("In air", 2.03, ()),
        ("A light body", 4.64, (("dry", 8.03), ("ratio", 0.577))),
        ("Close the gap", 1.07, (("C_a", 20.5), ("m_a", 161))),
    ],
)
def test_cylinder_trials_land_their_numbers(name, wet, extra):
    t = trial(name)
    _, point = run(t)
    p = t.params()
    assert point.natural_hz == pytest.approx(p.wet_hz, rel=1e-6)  # the FOH samples are exact
    says(t, point.natural_hz)
    assert point.natural_hz == pytest.approx(wet, abs=0.005)
    assert point.coefficient == pytest.approx(p.coefficient, rel=1e-4)
    measured = {"dry": p.dry_hz, "ratio": point.frequency_ratio, "C_a": point.coefficient, "m_a": point.added}
    for what, value in extra:
        assert measured[what] == pytest.approx(value, rel=0.005), f"{name}: {what}"
        says(t, value)


def test_cylinder_trials_other_numbers():
    water = trial("A cylinder in water").params()
    assert (water.mass, water.added, water.dry_hz) == pytest.approx((61.7, 7.85, 2.03), rel=0.0025)
    air = trial("In air").params()
    assert air.fluid == AIR and air.added == pytest.approx(9.50e-3, abs=5e-6)
    assert air.mass / air.added == pytest.approx(6500, rel=0.01)
    assert 100 * (1 - air.wet_hz / air.dry_hz) == pytest.approx(0.0077, abs=5e-5)
    light = trial("A light body").params()
    assert (light.mass, light.added / light.mass) == pytest.approx((3.93, 2.0), abs=0.005)
    gap = trial("Close the gap").params()
    assert 1000 * (gap.gap_ratio - 1) * gap.radius == pytest.approx(2.5)
    assert gap.radius / (gap.gap_ratio * gap.radius - gap.radius) == pytest.approx(20)
    assert gap.added / gap.mass == pytest.approx(2.6, abs=0.05)


def test_slosh_trials_land_their_numbers():
    t = trial("Sloshing in a tank")
    _, point = run(t)
    assert point.natural_hz == pytest.approx(t.params().slosh_hz(), rel=1e-6)
    says(t, point.natural_hz)
    m, _, _ = t.params().slosh()
    assert float(m[0]) == pytest.approx(1149, abs=0.5)
    assert t.params().tank().liquid_mass == pytest.approx(1600)

    shallow = trial("Shallow, then deep")
    _, point = run(shallow)
    says(shallow, point.natural_hz)
    assert math.sqrt(9.81 * shallow.depth) / (2 * shallow.length) == pytest.approx(0.175, abs=0.0005)
    deep = FluidTrial("", "", body=TANK_HELD, depth=2.0, tap_mm=10.0)
    _, point = run(deep)
    says(shallow, point.natural_hz)
    assert point.natural_hz == pytest.approx(0.624, abs=0.0005)
    assert point.natural_hz / 0.175 == pytest.approx(3.6, abs=0.05) and math.sqrt(40) == pytest.approx(6.3, abs=0.05)
    deepest = math.sqrt(9.81 * math.pi / deep.length) / (2 * math.pi)
    assert deepest == pytest.approx(0.625, abs=0.0005)
    says(shallow, deepest)


@pytest.mark.slow
@pytest.mark.parametrize("name, ratio", [("A tuned liquid damper", 4.88), ("The tank filled to 0.25 m", 16.3)])
def test_damper_trials_land_their_numbers(name, ratio):
    from vib_tutorial.core.sloshing import damper_response

    t = trial(name)
    _, point = run(t, settle=150.0)
    p = t.params()
    exact = abs(damper_response(p.structure(), p.damper(), np.array([t.freq_hz]))[0])
    assert point.ratio == pytest.approx(exact, rel=1e-3)
    assert point.ratio == pytest.approx(ratio, abs=0.005 if ratio < 10 else 0.05)
    says(t, point.ratio)
    assert abs(damper_response(p.structure(), None, np.array([0.5]))[0]) == pytest.approx(50.0, abs=0.05)
    assert p.slosh_hz() == pytest.approx(0.466 if t.depth == 0.4 else 0.382, abs=0.0005)


def test_added_view_points_and_theory():
    state = FluidTrial("", "")
    landed = Landed()
    first = v.added_view(state, landed.added)
    assert first.coefficient.x.size == 0 and first.fritz is None and "Pluck" in first.note
    _, point = run(trial("A cylinder in water"))
    landed.land(point)
    _, piped = run(trial("Close the gap"))
    landed.land(piped)
    view = v.added_view(FluidTrial("", "", theory=True), landed.added)
    assert view.coefficient.x.tolist() == pytest.approx([0.0, 1 / 1.05])
    assert view.coefficient.y.tolist() == pytest.approx([1.0, 20.51], abs=0.01)
    assert view.ratio.x.size == 1 and view.ratio_other.x.size == 1  # open now: the piped point is another gap's
    assert view.fritz is not None and view.fritz.y[0] == pytest.approx(1.0)
    assert view.ratio_curve is not None and view.ratio_curve.y[-1] == pytest.approx(1.0, abs=0.001)
    assert "20.51" in view.note and view.gap_now == 0.0


def test_slosh_view_splits_by_length():
    landed = Landed()
    _, point = run(trial("Sloshing in a tank"))
    landed.land(point)
    same = v.slosh_view(FluidTrial("", "", body=TANK_HELD, theory=True), landed.slosh)
    assert same.points.x.tolist() == [0.4] and same.other.x.size == 0
    assert same.exact is not None and np.interp(0.4, same.exact.x, same.exact.y) == pytest.approx(0.466, abs=0.001)
    other = v.slosh_view(FluidTrial("", "", body=TANK_HELD, length=1.0), landed.slosh)
    assert other.points.x.size == 0 and other.other.x.size == 1 and other.exact is None


def test_damper_view_theory_and_legend():
    state = FluidTrial("", "", body=TANK_ON, mode=DRIVE, theory=True)
    key = lf._key(lf.LiveFluid(state.params()))
    view = v.damper_view(state, [lf.DwellPoint(0.5, 4.88, key), lf.DwellPoint(0.45, 5.0, ("other",))], key)
    assert view.points.x.tolist() == [0.5] and view.earlier.x.tolist() == [0.45]
    assert view.legend == ("points", "earlier", "with", "bare", "hartog")
    assert view.hartog is not None and view.hartog.y[0] == pytest.approx(6.05, abs=0.005)
    assert view.bare is not None and view.bare.y.max() == pytest.approx(50.0, rel=0.02)
    assert "0.468 Hz" in view.note
    empty = v.damper_view(FluidTrial("", "", body=TANK_ON, depth=0.0, theory=True), [], key)
    assert empty.with_tank is None and empty.hartog is None and empty.legend == ("bare",)
    free = v.damper_view(FluidTrial("", "", body=TANK_ON), [], key)
    assert free.legend == () and "Drive the structure" in free.note


def test_texts():
    assert "61.7 kg a meter" in v.info(FluidTrial("", ""))
    assert "2.03 Hz" in v.info(FluidTrial("", ""))
    assert "1.05 times its radius" in v.info(FluidTrial("", "", walled=True, ratio=1.05))
    assert "1600 kg of water" in v.info(FluidTrial("", "", body=TANK_HELD))
    assert "empty tank" in v.info(FluidTrial("", "", body=TANK_HELD, depth=0.0))
    assert "20 t" in v.info(FluidTrial("", "", body=TANK_ON))
    assert v.strip_label(FluidTrial("", "", body=TANK_HELD)).startswith("Surface")
    state = FluidTrial("", "")
    assert "pluck it" in v.readout(state, 0.0, False, False, None)
    assert "Held" in v.readout(state, 1.0, True, False, None)
    _, point = run(trial("A cylinder in water"))
    assert "C<sub>a</sub> = 1" in v.readout(state, 3.0, False, True, point)
    driven = FluidTrial("", "", body=TANK_ON, mode=DRIVE)
    assert "settling" in v.readout(driven, 3.0, False, True, None)


def test_landed_keeps_a_dwell_up_to_date():
    landed = Landed()
    landed.land(lf.DwellPoint(0.5, 4.9, ("k",)))
    landed.land(lf.DwellPoint(0.5, 4.88, ("k",)))
    landed.land(lf.DwellPoint(0.45, 5.0, ("k",)))
    assert [(d.freq_hz, d.ratio) for d in landed.dwell] == [(0.5, 4.88), (0.45, 5.0)]
    assert landed.last() == landed.dwell[-1]
    landed.clear()
    assert landed.last() is None and not landed.dwell
