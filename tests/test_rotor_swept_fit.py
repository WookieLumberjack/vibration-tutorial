"""The swept fit (`core/rotor_swept_fit.py`): its model against a brute-force run of an oscillator read by the page's
own trackers, its steady limit, and the fit on a fast live run of the opening rotor, where half-power is far off."""

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from vib_tutorial.core import rotor_fits as rf
from vib_tutorial.core import rotor_measurements as rm
from vib_tutorial.core import rotor_swept_fit as sf
from vib_tutorial.core.rotor_builder import RPM, assemble
from vib_tutorial.course.rotor_builder_trials import OPENING
from vib_tutorial.view_models import rotor_measurements as v
from vib_tutorial.view_models.live_measurement import Stage

BAND = (2400.0, 3100.0)  # both halves of the opening rotor's split first critical


def test_the_model_is_a_run_of_the_oscillator_as_the_trackers_read_it():
    """A real oscillator run up at 2000 rpm/s through 2880 rpm (ζ 0.62 %), integrated by brute force and read by the
    page's DFT and band filter, against the model's columns: c = its residue at λ, and λ̄'s own share."""
    rpm_c, zeta, rate, a0, a1 = 2880.0, 0.0062, 2000.0, 2400.0, 3300.0
    lam = sf.pole(rpm_c, zeta)
    wn, W0, alpha = abs(lam), a0 * RPM, rate * RPM

    def f(t, y):
        W = W0 + alpha * t
        return [y[1], W * W * math.cos(W0 * t + 0.5 * alpha * t * t) - 2 * zeta * wn * y[1] - wn * wn * y[0]]

    X = W0 * W0 / (wn * wn - W0 * W0 + 2j * zeta * wn * W0)  # steady at the start
    t = np.arange(0.0, (a1 - a0) / rate, 2e-5)
    x = solve_ivp(f, (0, t[-1]), [X.real, -W0 * X.imag], t_eval=t, rtol=1e-10, atol=1e-12, method="DOP853").y[0]
    W, phase = W0 + alpha * t, W0 * t + 0.5 * alpha * t * t
    R = 1 / (lam - lam.conjugate())  # the receptance's residue at λ
    readings = {
        0.0: rm.Revolutions(1).feed(phase, W, x[:, None]),
        1.0: rm.BandFilter(1.0, np.array([X]), W0).feed(t, phase, W, x[:, None]),
    }
    for settling, read in readings.items():
        rpm = np.array([w for w, _ in read]) / RPM
        V = np.array([z[0] for _, z in read])
        keep = (rpm > 2500) & (rpm < 3250)
        rpm, V = rpm[keep], V[keep]
        leg = sf.SweptLeg(np.array([a0, a1]), np.zeros((2, 1)), rate, settling, weighted=False)
        A, B = sf._columns(leg, sf._grid(leg, 2500, 3250, 1.1 * rpm_c * RPM), rpm, np.array([lam, lam.conjugate()]))
        model = R * A[:, 0] + R.conjugate() * B[:, 0] + R.conjugate() * A[:, 1] + R * B[:, 1]
        assert np.max(np.abs(model - V)) < 2e-3 * np.max(np.abs(V)), settling
        if not settling:  # without the image the DFT's model is 4 % off at this ramp
            assert np.max(np.abs(R * A[:, 0] - V)) > 0.03 * np.max(np.abs(V))


def test_the_steady_limit_gives_the_exact_criticals():
    a = assemble(OPENING.rotor)
    sensors = rm.sensors(OPENING.rotor)
    rpm = np.linspace(*BAND, 200)
    V = rm.steady_vectors(a, sensors, rpm, rm.Bow())
    p = rf.prepare(rpm, V, sensors)
    exact = [c for c in rm.compatibility(OPENING.rotor, OPENING.top_rpm).criticals if BAND[0] <= c.rpm <= BAND[1]]
    fit = sf.swept([sf.SweptLeg(p.rpm, p.vectors, 0.0)], [0, 1, 2, 3], *BAND, [(c.rpm * 1.02, 0.03) for c in exact])
    assert not fit.notes
    for c, found in zip(exact, fit.found, strict=True):
        assert found.rpm == pytest.approx(c.rpm, rel=1e-3) and found.zeta == pytest.approx(c.zeta, rel=0.02)


@pytest.fixture(scope="module")
def fast():
    """The opening rotor run up at 2000 rpm/s and down at 1000, read by both trackers (the fast trial's ramps)."""
    s = v.MeasureState("", "").with_(accel=2000.0, decel=1000.0)
    r = v.live(s, OPENING.rotor, OPENING.top_rpm)
    assert r is not None
    while not r.finished:
        r.advance(5.0)
    return s, r


def legs(s, r, band: bool) -> list[sf.SweptLeg]:
    state = s.with_(tracking=v.Tracking.BAND if band else v.Tracking.DFT)
    out = []
    for stage, rate in ((Stage.UP, s.accel), (Stage.DOWN, -s.decel)):
        p = v.prepared(r, state.with_(weight=rf.Weight.UNBALANCE), stage)  # the swept fit's own case: over Ω²
        out.append(sf.SweptLeg(p.rpm, p.vectors, rate, s.settling if band else 0.0, p.weight is rf.Weight.UNBALANCE))
    return out


@pytest.mark.parametrize(("band", "rpm_tol", "zeta_tol"), [(False, 1e-3, 0.03), (True, 2e-3, 0.1)])
def test_a_fast_run_fitted_as_run(fast, band, rpm_tol, zeta_tol):
    """Half-power on the run reads ζ several times too high; the swept fit, from a start 3 % off in speed and at
    three times the damping, comes back to the exact criticals, both legs fitted together."""
    s, r = fast
    exact = [c for c in v.compatible(OPENING.rotor, OPENING.top_rpm).criticals if BAND[0] <= c.rpm <= BAND[1]]
    up = v.prepared(r, s.with_(tracking=v.Tracking.BAND if band else v.Tracking.DFT), Stage.UP)
    assert rf.half_power(up, 1, *BAND).found[0].zeta > 4 * exact[1].zeta
    fit = sf.swept(legs(s, r, band), [0, 1, 2, 3], *BAND, [(c.rpm * 1.03, 3 * c.zeta) for c in exact])
    assert not fit.notes
    for c, found in zip(exact, fit.found, strict=True):
        assert found.rpm == pytest.approx(c.rpm, rel=rpm_tol) and found.zeta == pytest.approx(c.zeta, rel=zeta_tol)
    for (rpm, model), leg in zip(fit.curves, legs(s, r, band), strict=True):
        keep = (leg.rpm >= BAND[0]) & (leg.rpm <= BAND[1])
        measured = leg.vectors[keep][np.argsort(leg.rpm[keep])]
        assert np.allclose(rpm, np.sort(leg.rpm[keep]))
        assert np.linalg.norm(model[:, :4] - measured[:, :4]) < 0.1 * np.linalg.norm(measured[:, :4])


def test_what_it_cannot_fit(fast):
    s, r = fast
    both = legs(s, r, band=False)
    assert sf.swept(both, [0, 1], *BAND, []).notes == ["no start"]
    assert sf.swept(both, [0, 1], 2600.0, 2601.0, [(2600.0, 0.01)]).notes == ["few"]
    # the 3801 rpm mode the unbalance at midspan doesn't drive: nothing to fit, its ζ runs to the bound
    fit = sf.swept(both, [0, 1, 2, 3], 3500.0, 4700.0, [(3801.0, 0.04), (4389.0, 0.03)])
    assert "edge" in fit.notes and fit.found[1].zeta == pytest.approx(0.0323, rel=0.1)


def test_growing_finds_the_mode_the_start_missed(fast):
    """From half-power's one mode, the split critical's other half is added where the model misses most."""
    s, r = fast
    both = legs(s, r, band=False)
    one = sf.swept(both, [0, 1, 2, 3], *BAND, [(2900.0, 0.02)])
    grown = sf.grow(both, [0, 1, 2, 3], *BAND, [(2900.0, 0.02)])
    assert len(one.found) == 1 and len(grown.found) == 2 and grown.misfit < 0.5 * one.misfit
    assert sorted(round(f.rpm, -1) for f in grown.found) == [2580.0, 2880.0]
    assert len(grown.alone) == 2  # each leg's own fit, as the page's rows show


def test_a_mode_the_band_doesnt_hold_is_dropped(fast):
    """A start with noise in it (a near-undamped mode): the fit drops it, finding only the split critical's two
    halves (#717: LSCF's columns on a noisy fast run held such modes, and the
    steady curve drew the spike)."""
    s, r = fast
    both = legs(s, r, band=False)
    fit = sf.grow(both, [0, 1, 2, 3], *BAND, [(2590.0, 0.013), (2640.0, 0.0002), (2880.0, 0.006)])
    assert sorted(round(f.rpm, -1) for f in fit.found) == [2580.0, 2880.0]
    assert all(sf._held(f, *BAND) for f in fit.found)
