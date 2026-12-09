"""The numbers `theory/stability.html` (the Rotor stability page's notes) quote, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call). The trials'
and the moved sections' numbers are tied where their models are tested (`test_live_stability.py`,
`test_rotor_stability.py`, `test_rotor_asymmetric.py`, `test_rotor_balance.py`, `test_rotor_rub.py`)."""

import math

import pytest
from notes_quoting import quoted


def test_three_onsets_from_one_tap():
    """The worked example: the disk as one mass, from the defaults' tap at rest, against the model's onsets."""
    from vib_tutorial.core.rotor import RotorSystem, Seal
    from vib_tutorial.core.rotor_modes import whirl_modes
    from vib_tutorial.core.rotor_simulator import RPM
    from vib_tutorial.core.rotor_stability import least_damped, stability_onset

    s = RotorSystem()
    m = whirl_modes(s, 0.0)
    f, zeta = m.freq_hz[0], m.zeta[0]
    assert (round(f, 1), round(zeta, 4)) == (26.4, quoted("stability", "0.0464"))
    ks, kb = s.disc_stiffness, s.bearing_a.kx
    keq = 1 / (1 / ks + 1 / (2 * kb))
    assert (round(ks), round(2 * kb), round(keq)) == (37_699, 100_000, 27_378)
    w = 2 * math.pi * 26.4  # as the tap reads it
    assert round(w, 1) == quoted("stability", "165.9")
    ceq = 2 * 0.0464 * 27_378 / 165.9
    assert round(ceq, 1) == quoted("stability", "15.3")

    # a fixed k_xy: the threshold 2ζk_eq, and ζ moved by ∓k_xy/2k_eq
    assert round(2 * 0.0464 * 27_378) == 2541
    lo, hi = 0.0, 5000.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if least_damped(s.with_(seal=Seal(kxy=mid)), 0.0)[0] < 0 else (mid, hi)
    assert round(lo) == 2542
    shift = 2000 / (2 * 27_378)
    assert round(shift, 4) == quoted("stability", "0.0365")
    assert (round(0.0464 - shift, 4), round(0.0464 + shift, 4)) == (0.0099, quoted("stability", "0.0829"))

    # a seal's swirl: Ω = (ω/λ)(1 + c_eq/c_s)
    lam, cs = quoted("stability", "0.5"), 100.0
    seal = 165.9 / lam * (1 + 15.3 / cs)
    assert (round(seal, 1), round(seal * RPM)) == (quoted("stability", "382.6"), 3653)
    o = stability_onset(s.with_(seal=Seal(c=cs, swirl=lam)), 8000 / RPM)
    assert o is not None and round(o.omega * RPM) == 3657

    # internal damping: β = k_eq/k_s, c_i counting as β²c_i
    beta = 27_378 / 37_699
    assert round(beta, 3) == quoted("stability", "0.726") and round(beta**2 * 50, 1) == 26.4
    internal = 165.9 * (1 + 15.3 / 26.4)
    assert (round(internal, 1), round(internal * RPM)) == (quoted("stability", "262.0"), 2502)
    o = stability_onset(s.with_(internal_damping=50.0), 4000 / RPM)
    assert o is not None and round(o.omega * RPM) == 2526 and round(o.freq_hz, 1) == quoted("stability", "26.7")
    assert abs(2502 / 2526 - 1) < quoted("stability", "1 %") / 100
    assert round(2 * math.pi * 26.7 * (1 + 15.3 / 26.4) * RPM) == 2530


def test_oil_whip_past_the_onset():
    from vib_tutorial.core.rotor_presets import rotor_presets
    from vib_tutorial.core.rotor_simulator import RPM
    from vib_tutorial.core.rotor_stability import least_damped

    p = next(p for p in rotor_presets() if p.name == "Oil swirl λ = ½ (oil whip)")
    zeta, f, _ = least_damped(p.system, 5000.0 / RPM)
    assert round(f * 60 / 5000, 2) == quoted("stability", "0.32")
    assert 1 / (-zeta * 2 * math.pi * f) == pytest.approx(quoted("stability", "0.22"), abs=0.01)


def test_the_pages_constants():
    from vib_tutorial.core.rotor_presets import rotor_presets
    from vib_tutorial.view_models.live_rotor import RING_DRIFT, WATERFALL_BLOCK

    assert RING_DRIFT == quoted("stability", "3 %") / 100  # a ring whose speed moves more is dropped
    assert WATERFALL_BLOCK == quoted("stability", "0.5")  # s a block
    full = next(p for p in rotor_presets() if p.name == "Full rub (a tight seal)")
    assert full.system.stator is not None and full.system.stator.friction == quoted("stability", "0.3")
