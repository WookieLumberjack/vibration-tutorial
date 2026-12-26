"""The Rotor stability page's model (#478 Phase 5): a seal at the disk (`core/rotor.Seal`), the live rotor's
cross-coupled and ring forces on the disk, a ring's decay measured against the eigenvalues, the trip, the
waterfall fed from the run, the page's panels (`view_models/stability.py`) and its trials' numbers
(`course/stability_trials.py`)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from notes_quoting import quoted

from vib_tutorial.core.rotor import Bearing, RotorSystem, Seal
from vib_tutorial.core.rotor_modes import whirl_modes
from vib_tutorial.core.rotor_simulator import RPM
from vib_tutorial.core.rotor_stability import stability_onset
from vib_tutorial.course.stability_trials import MOVES, PROBLEMS, TRIALS, TRIP
from vib_tutorial.view_models import jeffcott
from vib_tutorial.view_models import stability as view
from vib_tutorial.view_models.live_rotor import COL, LiveRotor


def trial(name: str):
    return next(t for t in TRIALS if t.name == name)


def live(system: RotorSystem, rpm: float, ramp: float = 500.0, spectra: bool = False) -> LiveRotor:
    lr = LiveRotor(system, 0.0)
    lr.trip = TRIP
    lr.set_ramp(ramp)
    lr.set_speed(rpm)
    if spectra:
        lr.watch_spectra()
    return lr


def tapped(lr: LiveRotor, settle: float = 2.0):
    """Let it settle, tap it and let it ring: the decay it lands."""
    lr.advance(settle)
    n = len(lr.decays)
    lr.tap()
    lr.advance(1.1)
    assert len(lr.decays) == n + 1, "the ring landed a decay"
    return lr.decays[-1]


def disk_whirl(lr: LiveRotor, seconds: float = 0.5) -> float:
    _, y = lr.record.window(seconds)
    return float(np.hypot(y[:, COL["xD"]], y[:, COL["yD"]]).max())


def peak_hz(lr: LiveRotor, low: float = -math.inf, high: float = math.inf) -> float:
    """The latest spectrum's largest line between `low` and `high` Hz."""
    wf = lr.waterfall
    assert wf is not None and wf.blocks
    a = np.where((wf.freqs > low) & (wf.freqs < high), wf.blocks[-1].amps[0], 0.0)
    return float(wf.freqs[int(np.argmax(a))])


# ----------------------------------------------------------------- the seal
def test_a_swirling_seal_on_rigid_bearings_whirls_once_its_swirl_outruns_the_whirl():
    """Its only damping the seal's, the disk's push λcΩ along its whirl outweighs the damping cω once λΩ > ω."""
    rigid = Bearing(kx=1e10, ky=1e10, cx=0.0, cy=0.0)
    s = RotorSystem(bearing_a=rigid, bearing_b=rigid, seal=Seal(c=20.0, swirl=0.4))
    wn = 2 * math.pi * whirl_modes(s, 0.0).freq_hz[0]  # the disk's, far below the journals' on their springs
    onset = stability_onset(s, 5 * wn)
    assert onset is not None and onset.omega == pytest.approx(wn / 0.4, rel=2e-3)
    assert onset.whirl > 0  # forward


def test_a_seals_fixed_cross_coupling_feeds_the_forward_whirl_and_damps_the_backward():
    s = RotorSystem(seal=Seal(kxy=2000.0))
    m = whirl_modes(s, 0.0)
    first = np.argsort(np.abs(m.freq_hz))[:2]
    zeta = {m.whirl[i] > 0: m.zeta[i] for i in first}
    assert zeta[True] == pytest.approx(quoted("stability", "0.0099"), abs=1e-4)
    assert zeta[False] == pytest.approx(quoted("stability", "0.083"), abs=1e-3)
    with pytest.raises(ValueError):
        RotorSystem(seal=Seal(swirl=-0.1))


# ----------------------------------------------------------------- the live rotor
def test_the_disks_forces_sum_to_its_mass_times_its_acceleration_with_cross_coupling_and_a_ring():
    for system, rpm in (
        (RotorSystem(internal_damping=50.0, seal=Seal(c=50.0, swirl=0.5, kxy=500.0)), 1500.0),
        (trial("Full rub").system(), 1700.0),
    ):
        lr = live(system, rpm)
        lr.advance(rpm / 500 + 0.3)
        t, y = lr.record.window(0.1)
        parts = sum(y[:, COL[f"{f}_x"]] + 1j * y[:, COL[f"{f}_y"]] for f in jeffcott.SYMBOLS)
        net = y[:, COL["net_x"]] + 1j * y[:, COL["net_y"]]
        assert np.allclose(parts, net, rtol=1e-9, atol=1e-9)
        # the record's whirl differenced twice by np.gradient, over 2h each: a whirl at f reads short by
        # sinc²(2fh), a sixth at the full rub's 227 Hz backward whirl, a row every 0.5 ms (unevenly), so take
        # it out, and allow for the uneven rows
        z = y[:, COL["xD"]] + 1j * y[:, COL["yD"]]
        h = float(np.mean(np.diff(t)))
        f = np.polyfit(t, np.unwrap(np.angle(z)), 1)[0] / (2 * math.pi)  # the whirl's frequency, Hz
        a = np.gradient(np.gradient(z, t), t) / np.sinc(2 * f * h) ** 2
        mid = slice(10, -10)
        assert np.max(np.abs(system.disc_mass * a[mid] - net[mid])) < 0.06 * np.max(np.abs(net[mid]))


def test_the_cross_coupled_push_is_at_right_angles_to_the_disks_displacement_and_forward():
    lr = live(RotorSystem(seal=Seal(kxy=2000.0)), 1000.0)
    lr.advance(3.0)
    _, y = lr.record.window(0.2)
    d = y[:, COL["xD"]] + 1j * y[:, COL["yD"]]
    f = y[:, COL["cross_x"]] + 1j * y[:, COL["cross_y"]]
    # f = 2000 i d about the rest position (no gravity: the record's displacement is the whole of it)
    assert np.allclose(f, 2000j * d, rtol=1e-6, atol=1e-12)
    fb = jeffcott.free_body(lr)
    assert "cross" in [a.name for a in fb.arrows] and "rub" not in [a.name for a in fb.arrows]


@pytest.mark.parametrize(
    ("system", "rpm"),
    [
        (RotorSystem(internal_damping=50.0), 1000.0),
        (RotorSystem(internal_damping=50.0), 2000.0),
        (RotorSystem(seal=Seal(kxy=3000.0)), 1000.0),  # growing
        (RotorSystem(seal=Seal(c=100.0, swirl=0.5)), 3000.0),
    ],
)
def test_a_tap_measures_the_least_damped_whirls_damping(system, rpm):
    lr = live(system, rpm)
    d = tapped(lr, settle=rpm / 500 + 1.0)
    m = whirl_modes(system, rpm / RPM)
    disk = np.abs(m.freq_hz) < 100  # the disk's whirls, not the journals'
    i = np.flatnonzero(disk)[np.argmin(m.zeta[disk])]
    assert d.rpm == pytest.approx(rpm)
    assert d.zeta == pytest.approx(m.zeta[i], abs=quoted("stability", "0.0002"))
    assert abs(d.hz) == pytest.approx(m.freq_hz[i], rel=1e-3)
    assert d.hz > 0  # each case's least damped whirl is forward


def test_past_its_onset_the_whirl_grows_by_itself_until_the_run_trips():
    lr = live(trial("A seal's swirl").system(), 4000.0)
    lr.advance(40.0)
    assert lr.tripped and lr.rpm > 3657
    rows = lr.record.size
    assert lr.advance(1.0) == 0 and lr.record.size == rows  # stopped
    assert disk_whirl(lr, 0.05) == pytest.approx(TRIP, rel=0.05)
    assert view.readout(lr).startswith("Tripped at")
    lr.start(lr.system, 0.0)
    assert not lr.tripped and not lr.decays


# ----------------------------------------------------------------- the panels
def test_the_stability_tab_lands_each_tap_and_marks_the_old_rotors_stale():
    t = trial("Internal damping")
    lr = live(t.system(), 1000.0)
    tapped(lr, 3.0)
    lr.set_system(lr.system.with_(internal_damping=100.0))
    tapped(lr, 1.0)
    v = view.stability(lr, t.top(), True)
    assert v.rpm.tolist() == [1000.0, 1000.0] and v.stale.tolist() == [True, False]
    sweeps, decays = list(lr.sweeps), list(lr.decays)
    lr.start(lr.system, 1000.0)  # Reset: the points kept, as the page keeps them, the same rotor's still fresh
    lr.sweeps[:0], lr.decays[:0] = sweeps, decays
    assert view.stability(lr, t.top(), False).stale.tolist() == [True, False]
    assert v.zeta[1] > v.zeta[0]  # below the critical, more internal damping damps the whirl more
    assert v.onset == pytest.approx(2064, abs=2)  # the prediction's: lower, nearer the critical
    assert v.stable_again is None
    assert np.isfinite(v.theory_zeta).any() and np.nanmax(np.abs(v.theory_zeta)) < view.SHOWN_ZETA
    least = v.theory_zeta[:, 0]  # the least damped forward whirl: one unbroken curve, through zero at the onset
    assert v.theory_forward[:, 0].all() and np.isfinite(least).all()
    assert np.interp(0.0, -least, v.theory_rpm) == pytest.approx(2064, abs=10)
    bare = view.stability(lr, t.top(), False)
    assert bare.onset is None and bare.theory_rpm.size == 0


def test_the_parts_boxes_round_trip():
    s = trial("A seal's swirl").system().with_(stator=trial("Full rub").system().stator)
    assert view.element_names(s) == list(view.ELEMENTS)
    assert view.element_names(RotorSystem()) == list(view.ELEMENTS[:-1])
    for element in range(len(view.element_names(s))):
        for which, box in enumerate(view.element_boxes(s, element)):
            assert view.element_boxes(view.edited(s, element, which, box.value), element)[which].value == pytest.approx(
                box.value
            )
    s2 = view.edited(s, 3, 1, 0.25)
    assert s2.seal == Seal(c=100.0, swirl=0.25)
    assert view.edited(s, 2, 2, 0.3).bearing_b.swirl == 0.3
    assert view.element_boxes(trial("Oil whirl, then whip").system(), 2) == ()  # an oil film: Bearings', later


# ----------------------------------------------------------------- the trials' numbers
def test_internal_damping_trial():
    t = trial("Internal damping")
    s = t.system()
    for rpm, zeta in ((0.0, 0.125), (1000.0, 0.075), (2000.0, 0.025)):
        d = tapped(live(s, rpm), rpm / 500 + 1.0)
        assert d.zeta == pytest.approx(zeta, abs=6e-4)
    o = stability_onset(s, 4000 / RPM)
    assert o is not None and o.omega * RPM == pytest.approx(2526, abs=1) and o.freq_hz == pytest.approx(26.7, abs=0.05)
    assert t.predict is not None
    lower = stability_onset(s.with_(internal_damping=100.0), 4000 / RPM)
    assert lower is not None and lower.omega < o.omega


def test_pushed_along_its_whirl_trial():
    t = trial("Pushed along its whirl")
    s = t.system()
    d = tapped(live(s, 1000.0), 3.0)
    assert d.zeta == pytest.approx(0.0099, abs=2e-4)
    base = whirl_modes(RotorSystem(), 1000 / RPM)
    assert base.zeta[np.abs(base.freq_hz) < 50] == pytest.approx(0.046, abs=5e-4)  # both the disk's whirls
    grown = s.with_(seal=Seal(kxy=3000.0))
    for rpm in (1000.0, 3000.0):  # and the prediction: the speed doesn't enter
        z = whirl_modes(grown, rpm / RPM)
        assert z.zeta[np.abs(z.freq_hz) < 100].min() == pytest.approx(-quoted("stability", "0.0084"), abs=2e-4)


def test_a_seals_swirl_trial():
    s = trial("A seal's swirl").system()
    o = stability_onset(s, 10_000 / RPM)
    assert o is not None and o.omega * RPM == pytest.approx(3657, abs=1)
    braked = stability_onset(s.with_(seal=Seal(c=100.0, swirl=0.25)), 10_000 / RPM)
    assert braked is not None and braked.omega / o.omega == pytest.approx(2.0, rel=0.01)  # the prediction's
    lr = live(s, 4000.0)
    lr.advance(10.0)
    lr.set_system(view.edited(lr.system, 3, 1, 0.25))
    lr.advance(4.0)
    assert not lr.tripped and disk_whirl(lr) < 1e-4  # it settles


@pytest.mark.slow
def test_oil_whirl_then_whip_trial():
    t = trial("Oil whirl, then whip")
    lr = live(t.system(), t.running_rpm(), t.ramp, spectra=True)
    lr.advance(12.0)  # held at 3500 rpm: oil whirl, at half the speed
    assert lr.rpm == pytest.approx(3500)
    assert peak_hz(lr, 5, 50) == pytest.approx(29.2, abs=1.0)
    lr.set_speed(5000.0)
    lr.advance(8.0)  # held at 5000: oil whip, at the rotor's own frequency
    assert lr.rpm == pytest.approx(5000)
    assert peak_hz(lr, 5, 50) == pytest.approx(30.8, abs=1.0)


def test_a_shaft_stiffer_one_way_trial():
    t = trial("A shaft stiffer one way")
    s = t.system()
    o = stability_onset(s, 3000 / RPM)
    assert o is not None
    assert (o.omega * RPM, o.end * RPM) == pytest.approx((1527, 1631), abs=1)
    lr = live(s, t.running_rpm(), t.ramp)
    lr.advance(15.0)
    assert lr.tripped and lr.rpm == pytest.approx(1580)


def test_a_shaft_stiffer_one_way_runs_up_through_its_band():
    t = trial("A shaft stiffer one way")
    lr = live(t.system(), 3000.0, 200.0)
    lr.advance(17.0)
    assert not lr.tripped and lr.rpm == pytest.approx(3000)


@pytest.mark.slow
def test_partial_rub_trial():
    t = trial("Partial rub")
    lr = live(t.system(), t.running_rpm(), 500.0, spectra=True)
    lr.advance(15.0)
    assert abs(peak_hz(lr, -60, 60)) == pytest.approx(36.7, abs=1.0)  # ½X
    assert peak_hz(lr, 5, 60) == pytest.approx(-peak_hz(lr, -60, -5), abs=1.0)  # forward and backward alike


def test_full_rub_trial():
    t = trial("Full rub")
    lr = live(t.system(), t.running_rpm(), 500.0, spectra=True)
    lr.advance(8.0)
    assert not lr.tripped and lr.rpm == pytest.approx(2000)
    assert peak_hz(lr) == pytest.approx(-227, abs=2)  # backward, far above the speed
    assert 1e-3 < disk_whirl(lr) < TRIP  # millimeters past its 30 µm clearance
    assert "rub" in [a.name for a in jeffcott.free_body(lr).arrows]
    assert "backward" in view.readout(lr)


def test_the_waterfall_view_holds_the_runs_spectra():
    t = trial("Full rub")
    lr = live(t.system(), 1000.0, 500.0, spectra=True)
    lr.advance(3.0)
    w = view.waterfall(lr, t.top())
    assert w.amps.shape == w.heights.shape == (w.rpm.size, w.hz.size) and w.rpm.size >= 8
    assert np.all(np.diff(w.t) > 0) and w.rpm[-1] == pytest.approx(1000)
    assert w.one_x[-1] == pytest.approx(1000 / 60) and w.reach == pytest.approx(1.25 * t.top() / 60)
    assert w.heights.max() == pytest.approx(1.0) and w.heights.min() >= 0.0
    assert w.tallest is not None and w.tallest[0] == pytest.approx(1000 / 60, abs=2.0)  # 1X, below its critical
    flat = view.waterfall(lr, t.top(), log=False)
    assert flat.heights.max() == pytest.approx(1.0) and flat.heights.mean() < w.heights.mean()
    assert view.waterfall(LiveRotor(), 1000.0).rpm.size == 0


def test_it_takes_the_old_pages_problems():
    assert tuple(p.key for p in PROBLEMS) == MOVES


def test_under_gravity_the_drawn_rotor_stays_in_its_view():
    """#910: the 3D view sizes its gain on the record's whirl, which is about where gravity holds the rotor, and drew
    q, sag and all, at that gain: Partial rub's shaft landed thousands of display units off a view of ±3. Drawn about
    its sag, every point of the shaft is within the whirl it's magnified to."""
    t = trial("Partial rub")
    lr = live(t.system(), t.target_rpm)
    assert lr.system.gravity
    for _ in range(4):
        lr.advance(1.0)
        b = jeffcott.body(lr)
        gain = jeffcott.SWING / max(b.peak, 1e-9)
        z = np.linspace(0.0, lr.system.length, 41)
        drawn = np.abs(lr.system.deflection(b.q, z)).max() * gain
        assert drawn < 2 * jeffcott.SWING, f"at {lr.t:.1f} s the shaft is drawn {drawn:.3g} units off"
