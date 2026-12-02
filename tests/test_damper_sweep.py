"""The Simulation page's Damping tab's model (view_models/damper_sweep.py): one damper's c against every mode's ζ."""

from __future__ import annotations

import numpy as np
import pytest

from vib_tutorial.core import ChainSystem
from vib_tutorial.core.complex_modes import Parameter, with_element
from vib_tutorial.view_models import damper_sweep as d


def _chain(c: float, element: int = 0) -> ChainSystem:
    return with_element(ChainSystem.uniform(4), Parameter.DAMPER, element, c)


def test_a_landed_point_is_the_sweeps_track_at_that_value():
    """At a swept value the landed ζ is the sweep's own, mode by mode, light or heavy (where heavy damping has
    reshaped the modes past matching by shape)."""
    tracks = d.curves_of(_chain(2.0), 0)
    for i in (10, 80, 140):
        c = float(tracks.values[i])
        landed = d.exact_zeta(_chain(c), 0)
        np.testing.assert_allclose(landed, tracks.zeta_exact[i], rtol=1e-9, equal_nan=True)


def test_each_mode_peaks_then_falls_back_while_the_approximation_climbs():
    """Three modes rise, peak and fall back as the joint locks; the fourth, the one that stretches the damper, goes
    overdamped and leaves (the locked chain has one mode fewer). The approximation climbs for every one. Damper 1
    alone, so the locked chain is undamped."""
    alone = ChainSystem(np.ones(4), np.full(4, 400.0), np.zeros(4))
    tracks = d.curves_of(alone, 0)
    gone = [r for r in range(4) if np.isnan(tracks.zeta_exact[-1, r])]
    assert len(gone) == 1
    for r in range(4):
        z, a = tracks.zeta_exact[:, r], tracks.zeta_approx[:, r]
        assert np.all(np.diff(a) > 0)  # the approximation only climbs
        if r in gone:
            continue
        peak = int(np.nanargmax(z))
        assert 0 < peak < len(z) - 1 and z[-1] < 0.1 * z[peak]  # rises, then falls back
        assert a[-1] > 5 * z[-1]  # and ends many times too high


def test_points_land_fade_and_are_replaced():
    r = d.DamperRecord(0)
    r = d.land(r, _chain(10.0), 0)
    r = d.land(r, _chain(30.0), 0)
    r = d.land(r, _chain(30.0), 0)  # the same value again: in its place
    assert [p.c for p in r.points] == [10.0, 30.0]
    stiffer = _chain(30.0)
    stiffer.stiffness[2] = 600.0
    view = d.damping_view(r, stiffer, 0, curves=False)  # another change: both points now earlier
    assert view.modes[0].now[0].size == 0 and view.modes[0].earlier[0].size == 2
    assert d.land(r, _chain(30.0), 1).points[0].c == 2.0  # another damper: a new record
    assert d.land(d.DamperRecord(0), _chain(0.0), 0).points == ()  # c = 0 isn't on the log axis


def test_the_joint_locked():
    """Damper 1 locked holds m₁ to the wall: the three masses above it, 1.417, 3.969 and 5.736 Hz. Another locked
    joins its two masses into one."""
    assert d.locked_hz(ChainSystem.uniform(4), 0) == pytest.approx((1.417, 3.969, 5.736), abs=5e-4)
    two = d.locked(ChainSystem.uniform(4), 2)
    assert list(two.masses) == [1.0, 2.0, 1.0] and list(two.stiffness) == [400.0, 400.0, 400.0]
    tracks = d.curves_of(_chain(2.0), 0)
    top = tracks.fn[-1]  # the far end of the sweep: each surviving mode at a locked frequency
    finite = [abs(p) / (2 * np.pi) for p in tracks.poles[-1] if np.isfinite(p)]
    assert sorted(finite) == pytest.approx((1.417, 3.969, 5.736), rel=0.02)
    assert top.size == 4


def test_the_view_and_its_note():
    s = _chain(2.0)
    empty = d.damping_view(d.DamperRecord(0), s, 0, curves=False)
    assert empty.empty and "Change its c" in empty.note and empty.marker == 2.0
    assert all(m.exact is None and m.approx is None for m in empty.modes)
    r = d.land(d.DamperRecord(0), s, 0)
    view = d.damping_view(r, s, 0, curves=True)
    assert not view.empty and "1.42, 3.97, 5.74 Hz" in view.note and "greatest" in view.note
    assert view.modes[1].role == "mode.1" and view.modes[0].exact is not None
    assert view.x_range[0] < 2.0 < view.x_range[1] and view.y_range[0] == 0.0
    assert d.damping_view(r, s, 9, curves=False).title.startswith("Each mode's damping against damper 4")
