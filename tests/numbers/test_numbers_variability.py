"""The numbers `theory/variability.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_variability_trials():
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.core.variability import (
        Ring,
        Scatter,
        amplification,
        amplification_curve,
        monte_carlo,
        participation,
        ring_modes,
        sensitivity_sigma,
        tuned_band,
        whitehead,
    )

    chain = ChainSystem.uniform(4)
    f = np.linspace(0.1, 10.0, 200)
    springs = monte_carlo(chain, Scatter(0.0, 0.05, 0.0), 200, f, 3, 3)
    assert springs.nominal_freqs[0] == pytest.approx(quoted("variability", "1.105"), abs=5e-4)
    assert springs.freqs[:, 0].std() == pytest.approx(0.015, abs=5e-4)
    assert np.mean(springs.freqs.std(axis=0) / springs.nominal_freqs) == pytest.approx(0.014, abs=1e-3)
    assert sensitivity_sigma(chain, Scatter(0.0, 0.05, 0.0)) / springs.nominal_freqs == pytest.approx(0.0144, abs=5e-5)
    both = monte_carlo(chain, Scatter(0.05, 0.05, 0.0), 200, f, 3, 3)
    assert both.freqs[:, 0].std() == pytest.approx(0.022, abs=5e-4)
    assert np.mean(both.freqs.std(axis=0) / both.nominal_freqs) == pytest.approx(0.02, abs=1e-3)
    dampers = monte_carlo(chain, Scatter(0.0, 0.0, 0.3), 200, f, 3, 3)
    assert np.ptp(dampers.freqs, axis=0) == pytest.approx(0.0, abs=1e-12)

    tuned = Ring()
    assert tuned_band(tuned) == pytest.approx((15.9, 17.4), abs=0.05)
    p = participation(ring_modes(tuned)[1])
    assert (p.min(), p.max()) == pytest.approx((6.0, 12.0), abs=0.05)
    weak = Ring(coupling=0.005, mistuning=0.01)
    assert participation(ring_modes(weak)[1])[0] == pytest.approx(1.3, abs=0.05)
    strong = participation(ring_modes(Ring(coupling=0.2, mistuning=0.01))[1])
    assert (strong.min(), strong.max()) == pytest.approx((6.0, 11.7), abs=0.05)  # "6 to 12"

    forced = Ring(coupling=0.02, mistuning=0.01)
    assert amplification(forced, 3) == pytest.approx(1.25, abs=0.005)
    _, top = amplification_curve(forced, 3, np.array([0.01, 0.02, 0.05, 0.1]), 12)
    assert top == pytest.approx([1.43, 1.56, 1.68, 1.38], abs=0.005)
    assert whitehead(12) == pytest.approx(quoted("variability", "2.23"), abs=0.005)


def test_variability_worked_example():
    """The Variability & localization page's worked example: the lognormal factors, mode 1's strain-energy shares
    and first-order spread against Monte Carlo, the band at the peak, the tuned ring and its engine-order peak, two
    blades sharing a mode, and Whitehead's bound."""

    import scipy.stats

    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.core.variability import (
        Ring,
        Scatter,
        forced,
        monte_carlo,
        participation,
        ring_modes,
        sensitivity_sigma,
        sweep_grid,
        whitehead,
    )
    from vib_tutorial.course.variability_figures import pair_modes

    vk = quoted("variability", "5 %") / 100  # the springs' scatter
    s2 = math.log(1 + vk**2)
    assert s2 == pytest.approx(quoted("variability", "0.002497"), abs=5e-7)
    assert math.sqrt(s2) == pytest.approx(quoted("variability", "0.0500"), abs=5e-5)
    assert -s2 / 2 == pytest.approx(-quoted("variability", "0.00125"), abs=5e-6)
    assert scipy.stats.norm.ppf(0.95) == pytest.approx(quoted("variability", "1.645"), abs=5e-4)
    assert math.exp(-0.00125 + 1.645 * 0.05) == pytest.approx(quoted("variability", "1.084"), abs=5e-4)

    chain = ChainSystem.uniform(4)
    f, phi = chain.modes()
    assert f == pytest.approx(
        [1.105, quoted("variability", "3.183"), quoted("variability", "4.877"), quoted("variability", "5.982")],
        abs=5e-4,
    )
    w2 = (2 * math.pi * f) ** 2
    shares = np.diff(phi, prepend=0.0, axis=0) ** 2 * chain.stiffness[:, None] / w2
    assert shares[:, 0] == pytest.approx(
        [
            quoted("variability", "0.431"),
            quoted("variability", "0.333"),
            quoted("variability", "0.184"),
            quoted("variability", "0.052"),
        ],
        abs=5e-4,
    )
    assert (shares**2).sum(axis=0) == pytest.approx([1 / 3] * 4, abs=5e-4)
    assert 0.5 * 5 * math.sqrt(0.333) == pytest.approx(quoted("variability", "1.44"), abs=5e-3)
    scatter = Scatter(0.0, vk, 0.0)
    sigma = sensitivity_sigma(chain, scatter)
    assert sigma[0] == pytest.approx(quoted("variability", "0.0160"), abs=5e-5)
    assert 100 * sigma / f == pytest.approx([quoted("variability", "1.44 %")] * 4, abs=5e-3)

    grid = np.geomspace(0.3 * f[0], 1.8 * f[-1], 900)  # the page's
    mc = monte_carlo(chain, scatter, 200, grid, 3, 3)
    spread = mc.freqs.std(axis=0)
    assert spread[0] == pytest.approx(quoted("variability", "0.0152"), abs=5e-5)
    assert 100 * spread[0] / f[0] == pytest.approx(quoted("variability", "1.37 %"), abs=5e-3)
    rel = 100 * spread / f
    assert (rel.min(), rel.max()) == pytest.approx(
        (quoted("variability", "1.28"), quoted("variability", "1.41 %")), abs=5e-3
    )
    assert rel[2] == pytest.approx(quoted("variability", "1.28 %"), abs=5e-3)  # mode 3's, the lowest
    assert (1.44 - 1.28) / 1.44 / 0.05 == pytest.approx(2.2, abs=0.05)  # "some two such steps below"
    assert 1 / math.sqrt(398) == pytest.approx(quoted("variability", "0.05"), abs=5e-4)
    assert 100 / math.sqrt(398) == pytest.approx(
        quoted("variability", "5.0 %"), abs=0.05
    )  # 200 chains: σ_f to about 5 %
    assert 0.05 * 0.0160 == pytest.approx(quoted("variability", "0.0008"), abs=5e-5)

    _, C, _ = chain.matrices()
    zeta = np.diag(phi.T @ C @ phi) / (2 * np.sqrt(w2))
    assert zeta[0] == pytest.approx(quoted("variability", "0.0174"), abs=5e-5)
    assert 100 * zeta[0] == pytest.approx(quoted("variability", "1.74"), abs=5e-3)
    assert scipy.stats.norm.ppf(0.5 + quoted("variability", "95 %") / 200) == pytest.approx(
        quoted("variability", "1.96"), abs=5e-3
    )
    assert 1.96 * 1.44 == pytest.approx(quoted("variability", "2.82"), abs=5e-3)
    assert 1.96 * 1.44 == pytest.approx(quoted("variability", "2.82 %"), abs=5e-3)
    assert 1 / math.sqrt(1 + (2.82 / 1.74) ** 2) == pytest.approx(quoted("variability", "0.53"), abs=5e-3)
    low, high = mc.band()
    peak = int(np.argmax(mc.nominal_frf))
    assert low[peak] / mc.nominal_frf[peak] == pytest.approx(quoted("variability", "0.56"), abs=5e-3)
    assert high[peak] / mc.nominal_frf[peak] == pytest.approx(quoted("variability", "1.01"), abs=5e-3)

    ring = Ring()
    assert ring.blade_hz == pytest.approx(quoted("variability", "15.92"), abs=5e-3)
    tuned_hz, _ = ring_modes(ring)
    n = np.arange(7)
    assert 100 * ring.coupling == quoted("variability", "5 %")
    assert ring.zeta == quoted("variability", "0.003")
    assert 1 + 4 * ring.coupling == pytest.approx(quoted("variability", "1.2"))
    bands = ring.blade_hz * np.sqrt(1 + 4 * ring.coupling * np.sin(np.pi * n / 12) ** 2)
    assert bands == pytest.approx(
        [
            quoted("variability", "15.92"),
            quoted("variability", "16.02"),
            quoted("variability", "16.31"),
            quoted("variability", "16.69"),
            quoted("variability", "17.07"),
            quoted("variability", "17.34"),
            quoted("variability", "17.43"),
        ],
        abs=5e-3,
    )
    assert np.unique(tuned_hz.round(6)) == pytest.approx(bands, abs=1e-6)
    wb, w3 = 2 * math.pi * ring.blade_hz, 2 * math.pi * bands[3]
    assert (wb, w3) == pytest.approx((quoted("variability", "100.0"), quoted("variability", "104.9")), abs=0.05)
    assert 1 / (2 * 0.003 * 100.0 * 104.9) == pytest.approx(quoted("variability", "0.0159"), abs=5e-5)
    swept = forced(ring, 3, sweep_grid(ring))
    assert swept.max() == pytest.approx(quoted("variability", "0.0159"), abs=5e-5)
    assert np.ptp(swept.max(axis=0)) == pytest.approx(0.0, abs=1e-9)

    (a0, b0, p0), (a1, b1, p1), (a5, b5, p5) = pair_modes()
    from vib_tutorial.course.variability_figures import RATIOS

    assert RATIOS[1] == 1.0 and 100 * 0.01 == quoted("variability", "1 %")  # pair_modes' k_c = 0.01 k: blades 1 % apart
    assert (a0, b0, p0) == pytest.approx((0.707, 0.707, 2.00), abs=5e-3)
    assert math.degrees(0.5 * math.atan(2.0)) == pytest.approx(quoted("variability", "31.7"), abs=0.05)
    assert (a1, b1, p1) == pytest.approx(
        (quoted("variability", "0.85"), quoted("variability", "0.53"), quoted("variability", "1.67")), abs=5e-3
    )
    assert math.degrees(0.5 * math.atan(2 / 5)) == pytest.approx(quoted("variability", "10.9"), abs=0.05)
    assert (a5, b5, p5) == pytest.approx(
        (quoted("variability", "0.98"), quoted("variability", "0.19"), quoted("variability", "1.07")), abs=5e-3
    )
    assert participation(np.array([[math.cos(0.5 * math.atan(2.0))], [math.sin(0.5 * math.atan(2.0))]]))[0] == (
        pytest.approx(quoted("variability", "1.67"), abs=5e-3)
    )

    assert whitehead(12) == pytest.approx(quoted("variability", "2.23"), abs=5e-3)
    assert 2.23 * 0.0159 == pytest.approx(quoted("variability", "0.0355"), abs=5e-5)


def test_variability_live_ring():
    """The notes' live ring: one blade mistuned, the response built as it runs, a sweep's peak, and the opening
    settling."""
    from vib_tutorial.core.variability import Ring, forced
    from vib_tutorial.course.variability_trials import OPENING, TRIALS
    from vib_tutorial.view_models import variability as v

    ring = Ring()
    assert 2 * ring.zeta == quoted("variability", "0.006")
    assert 0.05 / 0.006 == pytest.approx(quoted("variability", "8.3"), abs=0.05)
    one = v.resolve(next(t for t in TRIALS if t.name == "Mistune one blade"))
    assert one.coupling == quoted("variability", "2 %") and one.pattern[0] == -5.0
    r = v.ring(one)
    x = forced(r, 3, np.array([one.hz]), v.deltas(one))[0] / v.tuned_amplitude(r, 3, one.hz)
    assert (x[0], x[1]) == pytest.approx((quoted("variability", "0.5"), quoted("variability", "1.45")), abs=0.005)
    assert np.log(100) == pytest.approx(quoted("variability", "4.6"), abs=0.05)
    assert v.SWEEP_RATE == quoted("variability", "0.01")
    f3 = 16.69
    assert 2 * ring.zeta * f3 == pytest.approx(quoted("variability", "0.1"), abs=0.005)
    assert 0.1 / v.SWEEP_RATE == pytest.approx(10.0) and 10.0 / (
        1 / (ring.zeta * 2 * math.pi * ring.blade_hz)
    ) == pytest.approx(3, abs=0.05)

    # a sweep through the tuned ring's band: every blade's peak 93 % of the steady one
    s = v.resolve(v.VariabilityState("", "", sweep=True))
    run = v.live(s)
    lo, hi = v.sweep_span(v.ring(s))
    while run.t < (hi - lo) / v.SWEEP_RATE + 10.0:
        run.advance(10.0)
    assert v.blades_view(run).ratio == pytest.approx(quoted("variability", "93 %") / 100, abs=0.01)

    # the opening, settling
    s = v.resolve(OPENING)
    assert s.hz == quoted("variability", "16.692")
    decay = ring.zeta * 2 * math.pi * ring.blade_hz
    assert decay == pytest.approx(quoted("variability", "0.300"), abs=5e-4)
    assert 1 / decay == pytest.approx(quoted("variability", "3.33"), abs=5e-3)
    assert 2 / s.hz == pytest.approx(quoted("variability", "0.12"), abs=5e-3)
    run = v.live(s)
    errors = {}
    for t in (5.0, 10.0, 15.0, 16.0):
        while run.t < t:
            run.advance(min(1.0, t - run.t))
        errors[t] = v.blades_view(run).error
    assert 100 * errors[5.0] == pytest.approx(quoted("variability", "23 %"), abs=0.5)
    assert 100 * errors[10.0] == pytest.approx(quoted("variability", "5.2 %"), abs=0.05)
    assert errors[15.0] > 0.01 > errors[16.0]
    assert np.log(100) / decay + 0.12 == pytest.approx(quoted("variability", "15.5"), abs=0.05)
    assert v.readout(run, v.blades_view(run)).startswith("Settled.")
