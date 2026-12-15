"""The Vibro-acoustics page's live panel (`view_models/live_acoustics.py`) and the whole panel's sound
(`core/radiation.py`'s `radiated_power`, `plane_wave_forces`, `pressure_slice`)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vib_tutorial.core import radiation as r
from vib_tutorial.core.beams_plates import Plate
from vib_tutorial.core.radiation import AIR
from vib_tutorial.view_models import live_acoustics as la
from vib_tutorial.view_models.live_acoustics import Drive, Kind, LiveAcoustics, Panel


def landed(run: LiveAcoustics, limit: float = 5.0) -> la.Point:
    """Run on, a frame of 60 drive periods at a time, till a point lands."""
    step = 1.0 / run.drive.freq_hz
    while not run.landed:
        assert run.t < limit, "no point landed"
        run.advance(step)
    return run.recorder.points[-1]


def far_field_power(plate: Plate, ms, ns, U, f: float, nodes: int = 96) -> float:
    """W by brute force: ṽ by quadrature over the panel at each direction of a θ, φ grid on the hemisphere."""
    k = 2 * math.pi * f / AIR.c
    gx, wx = np.polynomial.legendre.leggauss(80)
    xs, ys = 0.5 * plate.a * (gx + 1), 0.5 * plate.b * (gx + 1)
    wxs, wys = 0.5 * plate.a * wx, 0.5 * plate.b * wx
    v = sum(
        u * np.outer(np.sin(m * math.pi * xs / plate.a), np.sin(n * math.pi * ys / plate.b))
        for m, n, u in zip(ms, ns, U)
    )
    t, wt = np.polynomial.legendre.leggauss(nodes)
    th, wth = 0.25 * math.pi * (t + 1), 0.25 * math.pi * wt
    ph, wph = math.pi * (t + 1), math.pi * wt
    total = 0.0
    for a_, wa in zip(th, wth):
        for b_, wb in zip(ph, wph):
            ex = np.exp(1j * k * math.sin(a_) * math.cos(b_) * xs)
            ey = np.exp(1j * k * math.sin(a_) * math.sin(b_) * ys)
            vt = (wxs * ex) @ v @ (wys * ey)
            total += wa * wb * math.sin(a_) * abs(vt) ** 2
    w = 2 * math.pi * f
    return w * w * AIR.rho / (8 * math.pi**2 * AIR.c) * total


# ------------------------------------------------------------- the whole panel's sound (core)
@pytest.mark.parametrize(("m", "n", "f"), [(1, 1, 100.0), (1, 3, 435.0), (2, 2, 300.0), (3, 2, 2000.0), (5, 4, 5000.0)])
def test_one_mode_s_power_is_wallaces_efficiency(m, n, f):
    plate = Plate()
    w = r.radiated_power(plate, np.array([m]), np.array([n]), np.array([1.0 + 0j]), f)
    sigma = w / (AIR.impedance * plate.a * plate.b / 8)  # ⟨v²⟩ of a unit sin sin: ½ in time, ¼ over the panel
    assert sigma == pytest.approx(r.modal_efficiency(plate, np.array([m]), np.array([n]), f)[0, 0], rel=1e-9)


def test_the_modes_cross_terms_count():
    """Modes (1, 1) and (3, 1) in phase at a low frequency radiate together far more than each alone (the panel
    pumps as one): the power is the brute-force far field's, not the sum of the two."""
    plate, f = Plate(), 200.0
    ms, ns, U = np.array([1, 3]), np.array([1, 1]), np.array([1.0, 0.6 + 0.2j])
    w = r.radiated_power(plate, ms, ns, U, f)
    alone = sum(r.radiated_power(plate, ms[i : i + 1], ns[i : i + 1], U[i : i + 1], f) for i in range(2))
    assert w == pytest.approx(far_field_power(plate, ms, ns, U, f), rel=1e-4)
    assert w > 1.2 * alone


def test_a_sound_wave_s_modal_forces():
    """2 ∫∫ e^{−iκx} sin sin dA, by quadrature."""
    plate, f, angle = Plate(), 1800.0, math.radians(50.0)
    ms, ns = np.array([1, 2, 7, 4]), np.array([1, 3, 1, 2])
    kap = 2 * math.pi * f / AIR.c * math.sin(angle)
    g, w = np.polynomial.legendre.leggauss(200)
    xs, ys = 0.5 * plate.a * (g + 1), 0.5 * plate.b * (g + 1)
    for m, n, got in zip(ms, ns, r.plane_wave_forces(plate, ms, ns, angle, f)):
        fx = 0.5 * plate.a * w @ (np.exp(-1j * kap * xs) * np.sin(m * math.pi * xs / plate.a))
        fy = 0.5 * plate.b * w @ np.sin(n * math.pi * ys / plate.b)
        assert got == pytest.approx(2 * fx * fy, rel=1e-9, abs=1e-12)


def test_the_slice_far_off_is_rayleighs_far_field():
    plate, f = Plate(), 1000.0
    ms, ns, U = np.array([3]), np.array([1]), np.array([1.0 + 0j])
    k, R, th = 2 * math.pi * f / AIR.c, 30.0, math.radians(35.0)
    x, z = plate.a / 2 + R * math.sin(th), R * math.cos(th)
    p = r.pressure_slice(plate, ms, ns, U, f, np.array([x]), np.array([z]), plate.b / 2)[0, 0]
    vt = r.half_wave_transform(ms, plate.a, np.array([k * math.sin(th)]))[0, 0]
    vt *= r.half_wave_transform(ns, plate.b, np.array([0.0]))[0, 0]
    assert abs(p) == pytest.approx(2 * math.pi * f * AIR.rho / (2 * math.pi * R) * abs(vt), rel=0.03)


# ------------------------------------------------------------- the live panel
def test_a_dwell_lands_the_steady_response():
    run = LiveAcoustics(drive=Drive(freq_hz=500.0))
    point = landed(run)
    exact = run.measured(run.steady_phasors())
    assert run.t >= la.SETTLE / (run.panel.zeta * run.drive.omega)
    assert point.v2 == pytest.approx(exact.v2, rel=0.004)
    assert point.radiated == pytest.approx(exact.radiated, rel=0.004)
    assert point.sigma == pytest.approx(exact.sigma, rel=0.004)
    # steady, the shaker's power is what the loss factor takes; the sound is a small leak from it
    assert exact.power_in == pytest.approx(exact.dissipated, rel=1e-9)
    assert point.power_in == pytest.approx(point.dissipated, rel=0.01)
    assert point.eta_rad == pytest.approx(point.radiated / (run.drive.omega * point.v2 * run.plate.surface_mass * 0.24))
    assert point.eta_rad < 0.05 * run.panel.loss
    assert math.isnan(point.tl)
    assert run.landed_phasors is not None and run.landed_hz == run.drive.freq_hz
    assert run.slice_job()().shape == tuple(axis.size for axis in reversed(run.slice_axes()))


def test_a_point_lands_once_and_a_change_measures_again():
    run = LiveAcoustics(drive=Drive(freq_hz=1500.0))
    landed(run)
    assert run.advance(0.01) == 0  # landed: nothing more to sample
    run.set_drive(run.drive.with_(at=(0.2, 0.7)))
    assert not run.landed and run.changed_at == run.t
    landed(run)
    run.set_drive(run.drive.with_(at=(0.35, 0.33)))
    landed(run)  # the same frequency and point again: it takes the first's place
    assert len(run.recorder.points) == 2
    assert len(run.recorder.current(run.key)) == 1 and len(run.recorder.earlier(run.key)) == 1


def test_sound_through_the_panel_follows_the_mass_law_mid_band():
    """At normal incidence the forced wave's TL is the mass law's from 1 to 3 kHz (below, the small panel radiates
    its forced motion less; above, near f_c, its resonant modes carry more); at 60° the trace of sound matches the
    bending wave at f_c/sin²60°, and the TL dips there far below the mass law."""
    run = LiveAcoustics()
    plate = run.plate
    for f in (1000.0, 2000.0, 3000.0):
        run.set_drive(Drive(Kind.SOUND, f))
        assert run.measured(run.steady_phasors()).tl == pytest.approx(float(r.mass_law(plate, f)), abs=1.5)
    f = r.critical_frequency(plate) / math.sin(math.radians(60.0)) ** 2
    run.set_drive(Drive(Kind.SOUND, f, angle=60.0))
    point = landed(run)
    assert point.tl == pytest.approx(run.measured(run.steady_phasors()).tl, abs=0.05)
    assert point.tl < float(r.mass_law(plate, f)) - 30
    assert point.power_in == 0.0


def test_the_phase_carries_on_through_a_new_drive():
    run = LiveAcoustics(drive=Drive(freq_hz=800.0))
    run.advance(0.01)
    before, theta = run.shape(), run.theta()
    run.set_drive(run.drive.with_(freq_hz=900.0))
    assert run.theta() == pytest.approx(theta)
    assert run.shape() == pytest.approx(before, abs=1e-15)


def test_a_new_loss_factor_keeps_the_motion():
    run = LiveAcoustics(drive=Drive(freq_hz=800.0))
    run.advance(0.01)
    q, v = run.body.coords(run.t)
    run.set_panel(run.panel.with_(loss=0.05))
    q2, v2 = run.body.coords(run.t)
    assert q2 == pytest.approx(q) and v2 == pytest.approx(v)
    assert run.body.zeta[0] == pytest.approx(0.025)


def test_a_thicker_panel_keeps_its_shape_and_momentum():
    run = LiveAcoustics(drive=Drive(freq_hz=300.0))
    run.advance(0.02)
    u, v = run.body.outputs(run.t)
    run.set_panel(run.panel.with_(thickness=0.006))
    u2, v2 = run.body.outputs(run.t)
    scale = np.abs(u).max()
    assert np.abs(u2 - u).max() < 0.02 * scale  # the modes above F_MODES on the thicker panel left out
    assert np.abs(v2 - 0.5 * v).max() < 0.02 * 0.5 * np.abs(v).max()
    assert run.m.size == la.mode_count(run.plate) < 289


def test_mode_counts_and_pace():
    assert la.mode_count(Panel().plate) == 289
    assert la.mode_count(Panel(thickness=0.0008).plate) == la.MAX_MODES
    assert la.first_mode(Panel()) == pytest.approx(66.6, abs=0.1)
    assert la.pace(Panel(), Drive(freq_hz=500.0)) == pytest.approx(2 / 500)
    glass = Panel(1.2, 1.0, 0.01, "Glass")
    assert r.critical_frequency(glass.plate) == pytest.approx(1200, rel=0.01)
