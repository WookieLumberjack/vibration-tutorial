"""The box on its mounts live (Rigid body on mounts): a steady run lands the steady response, spinning too; a mode
released swings alone at its frequency and decays at its damping; a change while it runs keeps the box's place and
momentum; a ramp's speed and angle; a hand's hold; the disc's gyroscopic coupling."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vib_tutorial.core.rigid_mounts import (
    TWO_PI,
    Body,
    Drive,
    Excitation,
    Layout,
    amplitude,
    carry,
    corner_motion,
    live_system,
    loads_in_time,
    modes,
    spectrum,
    spinning_modes,
)
from vib_tutorial.view_models import live_mounts as lm
from vib_tutorial.view_models.live_mounts import COL, LiveMounts

FRAME = 1 / 60
SKEWED = Layout(drop=0.06, offset=0.05, tilt=0.2, zeta=0.05)  # every plane coupled


def run(live: LiveMounts, seconds: float) -> None:
    for _ in range(round(seconds / FRAME)):
        live.advance(FRAME)


def column(live: LiveMounts, name: str) -> tuple[np.ndarray, np.ndarray]:
    n = live.record.size
    return live.record.t[:n], live.record.y[:n, COL[name]]


def test_the_still_layout_is_unchanged_with_no_damping_and_no_spin():
    """`zeta` and `spin_inertia` default to zero, which leaves the hysteretic model as it was."""
    L = Layout()
    assert L.beta() == 0 and not np.any(L.damping()) and not np.any(Drive().gyroscopic())
    m = spinning_modes(L, Drive(), 0.0)
    np.testing.assert_allclose(m.frequencies, L.modes().frequencies, rtol=1e-12)


def test_a_pure_bounce_has_the_mounts_damping_ratio():
    """C = βK, β = 2ζ/ω_b: the level box's bounce has ζ itself, and each mode ζω/ω_b."""
    L = Layout(zeta=0.08)
    lam = np.linalg.eigvals(live_system(L, Drive(), 0.0).A)
    lam = lam[lam.imag > 0]
    wn = np.abs(lam)
    zeta = -lam.real / wn
    still = L.modes()
    bounce = TWO_PI * still.frequencies[next(r for r in range(6) if still.dominant(r) == 2)]  # z's mode
    assert bounce == pytest.approx(math.sqrt(4 * L.stiffness / L.body.mass))
    np.testing.assert_allclose(np.sort(zeta), np.sort(0.08 * wn / bounce), rtol=1e-9)
    assert zeta[np.argmin(np.abs(wn - bounce))] == pytest.approx(0.08, rel=1e-9)


@pytest.mark.parametrize("kind", list(Excitation))
@pytest.mark.parametrize("spin", [0.0, 0.1])
def test_the_live_state_space_is_the_steady_response(kind, spin):
    """At a steady speed the state space's frequency response is `spectrum`'s, mount by mount."""
    drive = Drive(kind=kind, spin_inertia=spin, at=(0.1, 0.05, 0.1), crank=0.3)
    for rpm in (600.0, 1500.0):
        s = live_system(SKEWED, drive, rpm)
        Q, (w,) = drive.loads(np.array([rpm]))
        z = np.linalg.solve(1j * w * np.eye(12) - s.A, s.B @ Q[0])
        f = (s.D @ z).reshape(4, 3)
        sp = spectrum(SKEWED, 0.0, drive, np.array([rpm]))
        np.testing.assert_allclose(amplitude(f), sp.mounts[0], rtol=1e-9)
        assert amplitude(f.sum(axis=0)) == pytest.approx(sp.total[0], rel=1e-9)


@pytest.mark.parametrize("spin", [0.0, 0.1])
def test_a_steady_run_lands_the_steady_floor_force(spin):
    drive = Drive(spin_inertia=spin, rpm=1500.0)
    live = LiveMounts(SKEWED, drive)
    run(live, 6.0)  # the slowest mode's ring (8 Hz, ζ ≈ 0.025) dies away
    t, floor = column(live, "floor")
    last = t > t[-1] - 0.2  # ten turns
    expected = spectrum(SKEWED, 0.0, drive, np.array([1500.0])).total[0]
    assert floor[last].max() == pytest.approx(expected, rel=2e-3)
    _, phase = column(live, "phase")
    assert phase[-1] == pytest.approx(TWO_PI * 25.0 * t[-1], rel=1e-9)


def test_the_loads_in_time_are_the_steady_loads():
    for kind in Excitation:
        drive = Drive(kind=kind, at=(0.1, 0.05, 0.1), crank=0.4)
        Q, _ = drive.loads(np.array([1200.0]))
        phi = np.linspace(0, TWO_PI, 7)
        speed = np.full(7, TWO_PI * 20.0)
        live = loads_in_time(drive, speed, phi, np.zeros(7))
        n = 1 if kind is Excitation.UNBALANCE else drive.order
        np.testing.assert_allclose(live, np.real(Q[0][None] * np.exp(1j * n * phi)[:, None]), atol=1e-9)


@pytest.mark.parametrize("spin", [0.0, 0.1])
def test_a_released_mode_swings_alone_at_its_frequency(spin):
    layout = Layout(drop=0.08, zeta=0.0)
    drive = Drive(unbalance=0.0, spin_inertia=spin, rpm=3000.0)
    live = LiveMounts(layout, drive)
    modes_now = spinning_modes(layout, drive, 3000.0)
    for mode in (0, 5):
        live.release(mode, 0.01)
        assert corner_motion(layout.body, live.q) == pytest.approx(0.01, rel=1e-9)
        start = len(live.record.t[: live.record.size])
        run(live, 1.0)
        n = live.record.size
        t = live.record.t[start:n]
        q = live.record.y[start:n, :6]
        psi = modes_now.states[:6, mode]
        w = TWO_PI * modes_now.frequencies[mode]
        scale = 0.01 / corner_motion(layout.body, psi.real)
        expected = np.real(psi[None] * np.exp(1j * w * (t - t[0] + (t[1] - t[0])))[:, None]) * scale
        np.testing.assert_allclose(q, expected, atol=1e-6 * np.abs(q).max())


def test_a_change_keeps_the_place_and_the_momentum():
    old, new = Layout(), Layout(body=Body(mass=40.0), drop=0.05, stiffness=80e3)
    z = np.arange(1.0, 13.0) * 1e-3
    out = carry(old, new, z)
    np.testing.assert_array_equal(out[:6], z[:6])
    np.testing.assert_allclose(new.body.mass_matrix() @ out[6:], old.body.mass_matrix() @ z[6:], rtol=1e-12)
    live = LiveMounts(old, Drive(rpm=1500.0))
    run(live, 0.5)
    before = live.z.copy()
    live.set_layout(new)
    np.testing.assert_allclose(live.z, carry(old, new, before))
    assert live.edits[-1] == pytest.approx(live.t)


def test_a_ramp_runs_the_speed_and_the_angle():
    live = LiveMounts(SKEWED, Drive(rpm=0.0, spin_inertia=0.1))
    live.set_speed(1200.0, 2.0)
    assert live.ramping
    run(live, 2.5)
    assert not live.ramping and live.rpm == pytest.approx(1200.0)
    t, speed = column(live, "speed")
    _, phase = column(live, "phase")
    during = t < 2.0
    np.testing.assert_allclose(speed[during], 10.0 * t[during], rtol=1e-9)  # 20 Hz over 2 s
    np.testing.assert_allclose(phase[during], math.pi * 10.0 * t[during] ** 2, rtol=1e-9)  # ∫2π·10t dt


def test_a_ramp_with_the_spin_is_stepped_with_the_speeds_system():
    """Ramping with the disc spinning, each piece is stepped at its own speed; finely enough that halving the
    pieces changes the motion by little."""
    results = []
    for piece in (lm.RAMP_STEP, lm.RAMP_STEP / 4):
        lm_step, lm.RAMP_STEP = lm.RAMP_STEP, piece
        try:
            live = LiveMounts(SKEWED, Drive(rpm=0.0, spin_inertia=0.2))
            live.set_speed(3000.0, 1.0)
            run(live, 1.0)
            results.append(live.q.copy())
        finally:
            lm.RAMP_STEP = lm_step
    np.testing.assert_allclose(results[0], results[1], atol=0.02 * np.abs(results[1]).max())


def test_a_hand_holds_it_still_and_lets_go():
    live = LiveMounts(SKEWED, Drive(unbalance=0.0))
    q = np.array([0.0, 0.004, 0.002, 0.01, 0.0, 0.0])
    live.hold(q)
    assert live.advance(1.0) == 0 and live.t == 0.0
    live.let_go()
    run(live, 0.1)
    assert live.record.size > 0
    np.testing.assert_allclose(live.record.y[0, :6], q, atol=2e-4)


def test_the_disc_couples_pitch_and_yaw_and_splits_them():
    layout = Layout()
    still = layout.modes().frequencies
    spun = spinning_modes(layout, Drive(spin_inertia=0.1), 3000.0)
    assert spun.frequencies[5] > still[5] and spun.frequencies[3] < still[3]  # forward up, backward down
    assert "yaw" in spun.name(5) and "pitch" in spun.name(3)
    np.testing.assert_allclose(spun.frequencies[:3], still[:3], rtol=1e-9)  # x, y and roll don't feel it
    level = modes(layout.body, layout.mounts())
    assert [spun.name(i) for i in range(3)] == [level.name(i) for i in range(3)]


def test_a_net_force_that_cancels_reads_zero_not_round_off():
    """The box let go in pitch with the disc spinning: its mounts' forces cancel to round-off (2×10⁻¹⁵ N of N),
    shown as 0."""
    from vib_tutorial.course.mounts_trials import TRIALS
    from vib_tutorial.view_models import mounts as view

    trial = next(t for t in TRIALS if t.name.startswith("The disc's spin"))
    live = LiveMounts(view.layout(trial), view.drive(trial))
    assert trial.release is not None, "it lets the box go"
    live.set_speed(trial.rpm)
    live.release(trial.release, 0.005)
    run(live, 2.0)
    fb = view.free_body(live)
    assert max(np.linalg.norm(f.vector) for f in fb.forces) > 1e-3
    assert fb.net.label == "m a = 0 N" and fb.net.vector == (0.0, 0.0, 0.0)
