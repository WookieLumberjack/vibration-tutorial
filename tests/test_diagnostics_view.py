"""Machinery diagnostics' panels (`view_models/diagnostics.py`, #478 Phase 5) on the live machine: the body turning
with the shaft and flashing as a ball strikes, the spectra and the envelope from the record since the last change,
the run-up's maps and tracked orders, the shaft's orbit and 1X trend, a queued run-up and a trip."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vib_tutorial.core import diagnostics as dg
from vib_tutorial.core.diagnostics import BearingFault, Casing, GearFault
from vib_tutorial.course.diagnostics_trials import RAMP, TRIP, VIEW_CEPSTRUM, VIEW_MESH, VIEW_WHOLE
from vib_tutorial.view_models import diagnostics as v
from vib_tutorial.view_models.live_machine import LiveMachine, ShaftFault

BAND = (2550.0, 3450.0)
SHAFT_HZ = 1797.0 / 60.0


def running(rpm: float, until: float, fault: ShaftFault = ShaftFault.NONE, casing: Casing | None = None):
    m = LiveMachine(fault, casing)
    m.set_ramp(RAMP)
    m.set_speed(rpm)
    while m.t < until - 0.5 * m.sim.step_size():
        m.advance(min(1 / 60, until - m.t))
    return m


@pytest.fixture(scope="module")
def outer() -> LiveMachine:
    return running(1797.0, 5.0, casing=Casing(bearing_fault=BearingFault.OUTER, noise=1.0))


def test_the_body_turns_with_the_shaft_and_its_defect_flashes_when_struck(outer):
    b = v.body(outer)
    assert b.pinion == outer.sim.phase and b.wheel_teeth == round(1.5 * b.teeth)
    assert b.wheel == pytest.approx(-b.pinion * 27 / 40 + math.pi / 40)  # the teeth roll on each other
    assert b.defect == 0.0 and b.balls == 9  # an outer race's, at the bottom
    struck = outer.impacts[-1]
    assert v.body(outer, struck).flash == pytest.approx(1.0)
    assert v.body(outer, struck + 0.5 * v.FLASH_S).flash == pytest.approx(0.5, abs=0.01)
    then = v.body(outer, 2.0)  # a scrub's: the angle as recorded then
    t, y = outer.signal.window(10.0)
    assert then.pinion == pytest.approx(float(y[np.searchsorted(t, 2.0, side="right") - 1, 1]))
    assert v.strip(outer).t[-1] - v.strip(outer).t[0] == pytest.approx(v.STRIP_S, abs=2 / dg.FS)


def test_a_knock_shows_on_the_casing():
    m = running(600.0, 0.5)
    m.knock()
    assert v.body(m).knock == 1.0 and m.knocks == [m.t]
    m.advance(v.KNOCK_S)
    assert v.body(m).knock == pytest.approx(0.0, abs=0.05)


def test_the_gear_and_bearing_tab_reads_the_envelope_and_the_mesh(outer):
    g = v.gear_bearing(outer, BAND, VIEW_WHOLE)
    assert g.ready and g.freqs[-1] <= v.TOP_HZ and g.mesh == pytest.approx((808.65, 1617.3, 2425.95))
    bpfo = outer.casing.bearing.frequencies(SHAFT_HZ)["BPFO"]
    assert g.defect_lines[0] == pytest.approx(bpfo) and len(g.defect_lines) == 4
    assert dg.line_amplitude(g.env_f, g.env_a, bpfo) > 5 * float(np.median(g.env_a))
    assert outer.kurtosis(BAND) > 5.0 > 3.5 > g.kurtosis and "BPFO" in g.note
    mesh = v.gear_bearing(outer, BAND, VIEW_MESH)
    assert mesh.side_f == pytest.approx(808.65 + np.arange(-6, 7) * SHAFT_HZ)
    assert mesh.freqs.min() > 808.65 - 8 * SHAFT_HZ and mesh.freqs.max() < 808.65 + 8 * SHAFT_HZ
    cep = v.gear_bearing(outer, BAND, VIEW_CEPSTRUM)
    assert cep.rahmonics[0] == pytest.approx(1 / SHAFT_HZ) and cep.quefrency.max() <= v.CEPSTRUM_TOP_S


def test_an_inner_races_envelope_has_its_sidebands():
    m = running(1797.0, 5.0, casing=Casing(bearing_fault=BearingFault.INNER, noise=1.0))
    g = v.gear_bearing(m, BAND, VIEW_WHOLE)
    bpfi = m.casing.bearing.frequencies(SHAFT_HZ)["BPFI"]
    assert g.env_side_f == pytest.approx(bpfi + np.array([-1, 0, 1]) * SHAFT_HZ)
    assert min(g.env_side_a[[0, 2]]) > 0.25 * g.env_side_a[1]


def test_the_tab_waits_for_a_block_since_the_change():
    m = running(1797.0, 1.0)
    m.set_casing(Casing(gear=GearFault.ECCENTRIC))
    m.advance(0.1)
    g = v.gear_bearing(m, BAND, VIEW_WHOLE)
    assert not g.ready and g.note.startswith("Filling") and math.isnan(g.kurtosis)


def test_a_queued_run_up_starts_at_its_speed_and_builds_the_maps():
    m = LiveMachine()
    m.set_ramp(RAMP)
    m.set_speed(600.0)
    m.queue_run_up(4200.0, 20.0)
    assert v.run_up(m).frequency is None
    while m.t < 12.0:
        m.advance(1 / 60)
    assert m.queued is None and m.run_from == pytest.approx(0.6, abs=0.05)  # 600 rpm at 1000 rpm/s
    r = v.run_up(m)
    assert r.frequency is not None and r.order is not None
    assert r.frequency.db.shape[1] == r.order.db.shape[1] == v.MAP_SPEEDS
    assert r.frequency.db.max() == 0.0 and r.frequency.db.min() >= -v.MAP_DB
    assert r.frequency.axis[1] <= v.MAP_TOP_HZ and r.order.axis[1] <= v.MAP_TOP_ORDER
    assert r.frequency.rpm[0] == pytest.approx(600.0, abs=30.0) and r.rpm.size == r.one.size == r.two.size
    assert r.steady_one.max() == pytest.approx(10.57, abs=0.01)  # its steady curve, past the 40 Hz mode
    assert "1X peaks" in r.note and "running up to 4200" in v.readout(m)
    m.start(rpm=600.0)
    assert m.queued is None and v.run_up(m).frequency is None


def test_the_shaft_tab_reads_the_probes():
    m = running(1300.0, 6.0, ShaftFault.RUB)
    s = v.shaft(m)
    assert s.orbit_x.size == s.orbit_y.size > 100 and s.trend_im.size == s.trend_re.size
    assert len(s.orders) == 3 and s.orders[0].size == s.rpm.size
    assert s.trend_re[-1] + 1j * s.trend_im[-1] == pytest.approx(m.trend("x")[2][-1] * 1e6)
    assert "1X at the disk" in s.note


def test_a_rub_spirals_out_until_the_protection_trips():
    m = LiveMachine(ShaftFault.RUB)
    m.trip = TRIP
    m.set_ramp(RAMP)
    m.set_speed(1300.0)
    while not m.tripped and m.t < 60.0:
        m.advance(1 / 60)
    assert m.tripped and v.readout(m).startswith("Tripped at 1300 rpm")
    t = m.t
    assert m.advance(1.0) == 0 and m.t == t  # stopped there
