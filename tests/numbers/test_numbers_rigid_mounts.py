"""The numbers `theory/rigid_mounts.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_rigid_mounts_worked_example():
    """The Theory's worked example: the default box on level mounts, its inertias and six pure modes from the
    stiffnesses it quotes, the disc's spin splitting pitch and yaw, and the unbalance at 1500 rpm reaching the floor
    through bounce and sway; the focal tilt from its quadratic."""
    from vib_tutorial.core.rigid_mounts import Layout, modes, spectrum, spinning_modes
    from vib_tutorial.view_models.mounts import MountsTrial, drive, layout

    t = MountsTrial("", "")
    assert (t.mass, t.drop, t.offset, t.tilt, t.stiffness, t.rpm) == (20, 0, 0, 0, 50e3, 1500)
    assert (t.length, t.width, t.height) == (
        quoted("rigid_mounts", "0.6"),
        quoted("rigid_mounts", "0.5"),
        quoted("rigid_mounts", "0.6"),
    )
    assert (t.span, t.track) == (quoted("rigid_mounts", "0.25"), quoted("rigid_mounts", "0.12"))
    assert t.stiffness * t.shear_ratio / 1e3 == quoted("rigid_mounts", "12.5")  # k_s, kN/m
    assert (t.unbalance, t.at_x, t.at_z, t.spin_inertia, t.zeta) == (
        quoted("rigid_mounts", "0.002"),
        quoted("rigid_mounts", "0.1"),
        quoted("rigid_mounts", "0.1"),
        quoted("rigid_mounts", "0.1"),
        quoted("rigid_mounts", "0.05"),
    )
    assert t.length**2 == pytest.approx(quoted("rigid_mounts", "0.36"))
    L, D = layout(t), drive(t)
    assert L.body.inertia == pytest.approx((1.0167, quoted("rigid_mounts", "1.2"), 1.0167), abs=0.0001)
    assert 20 * (0.25 + 0.36) / 12 == pytest.approx(quoted("rigid_mounts", "1.017"), abs=0.0005)
    m = modes(L.body, L.mounts())
    assert m.frequencies == pytest.approx(
        [
            quoted("rigid_mounts", "7.96"),
            quoted("rigid_mounts", "7.96"),
            quoted("rigid_mounts", "8.47"),
            quoted("rigid_mounts", "9.79"),
            quoted("rigid_mounts", "15.9"),
            quoted("rigid_mounts", "16.2"),
        ],
        abs=0.05,
    )
    assert 100 * m.energy.max(axis=1) == pytest.approx(np.full(6, quoted("rigid_mounts", "100 %")))  # every mode pure
    tp = 2 * math.pi
    assert math.sqrt(4 * 12_500 / 20) / tp == pytest.approx(quoted("rigid_mounts", "7.96"), abs=0.005)
    assert 4 * 50_000 * 0.12**2 == pytest.approx(2880)
    assert math.sqrt(2880 / 1.017) / tp == pytest.approx(quoted("rigid_mounts", "8.47"), abs=0.005)
    assert 4 * 12_500 * (0.25**2 + 0.12**2) == pytest.approx(3845)
    assert math.sqrt(3845 / 1.017) / tp == pytest.approx(quoted("rigid_mounts", "9.79"), abs=0.005)
    assert math.sqrt(4 * 50_000 / 20) / tp == pytest.approx(quoted("rigid_mounts", "15.9"), abs=0.05)
    assert 4 * 50_000 * 0.25**2 == pytest.approx(12_500)
    assert math.sqrt(12_500 / 1.2) / tp == pytest.approx(quoted("rigid_mounts", "16.2"), abs=0.05)
    spun = spinning_modes(L, D, 1500.0).frequencies  # pitch and yaw pushed apart, the rest still
    assert (spun[3], spun[5]) == pytest.approx(
        (quoted("rigid_mounts", "9.64"), quoted("rigid_mounts", "16.5")), abs=0.05
    )
    assert np.delete(spun, [3, 5]) == pytest.approx(np.delete(m.frequencies, [3, 5]), rel=1e-9)
    assert 0.002 * (tp * 25) ** 2 == pytest.approx(quoted("rigid_mounts", "49.3"), abs=0.05)
    r = 25 / 15.9155
    assert r == pytest.approx(quoted("rigid_mounts", "1.571"), abs=0.0005)
    assert r * r == pytest.approx(quoted("rigid_mounts", "2.467"), abs=0.0005)
    assert 2 * 0.05 * r == pytest.approx(quoted("rigid_mounts", "0.157"), abs=0.0005)
    tr = abs(1 + 2j * 0.05 * r) / abs(1 - r * r + 2j * 0.05 * r)
    assert tr == pytest.approx(quoted("rigid_mounts", "0.686"), abs=0.0005)
    assert abs(1 + 0.157j) / abs(1 - 2.467 + 0.157j) == pytest.approx(quoted("rigid_mounts", "0.686"), abs=0.001)
    zeta_sway = 0.05 * 7.9577 / 15.9155  # ζ_j = ζω_j/ω_b
    assert zeta_sway == pytest.approx(quoted("rigid_mounts", "0.025"), abs=0.0005)
    r = 25 / 7.9577
    assert r == pytest.approx(quoted("rigid_mounts", "3.14"), abs=0.005)
    assert abs(1 + 2j * zeta_sway * r) / abs(1 - r * r + 2j * zeta_sway * r) == pytest.approx(
        quoted("rigid_mounts", "0.114"), abs=0.0005
    )
    sp = spectrum(L, 0.0, D, np.array([1500.0]))
    assert sp.applied[0] == pytest.approx(quoted("rigid_mounts", "49.3"), abs=0.05)
    # 33.85 N: the notes print the product of their rounded figures, 0.686 × 49.3 = 33.8
    assert sp.total[0] == pytest.approx(quoted("rigid_mounts", "33.8"), abs=0.1)
    assert 0.686 * 49.3 == pytest.approx(quoted("rigid_mounts", "33.8"), abs=0.05)
    # the focal tilt is the smaller root of d s² − t(1 − ρ)s + dρ = 0
    lay = Layout(drop=0.08)
    d, tt, rho = 0.08, lay.track, lay.shear_ratio
    s = (tt * (1 - rho) - math.sqrt((tt * (1 - rho)) ** 2 - 4 * d * d * rho)) / (2 * d)
    assert math.atan(s) == pytest.approx(lay.focus_tilt(), rel=1e-6)


def test_rigid_mounts_rubber_loss_factor():
    """The notes' rubber: a fixed loss factor η = 0.1 against the viscous mounts' growing 2ζω/ω_b, the bounce's
    share passed on at 1500 rpm, 3000 rpm and ten times its frequency, each way; and the page's own spectrum
    agreeing at 1500 and 3000 rpm (the floor's total over the load, both ways)."""
    import dataclasses

    from vib_tutorial.core.rigid_mounts import spectrum
    from vib_tutorial.view_models.mounts import MountsTrial, drive, layout

    eta, zeta = quoted("rigid_mounts", "0.1"), quoted("rigid_mounts", "0.05")
    assert eta == pytest.approx(2 * zeta)  # the same peak at the bounce's resonance

    def rubber(r):
        return abs(1 + 1j * eta) / abs(1 - r * r + 1j * eta)

    def viscous(r):
        return abs(1 + 2j * zeta * r) / abs(1 - r * r + 2j * zeta * r)

    r = quoted("rigid_mounts", "1.571")
    assert 2 * zeta * r == pytest.approx(quoted("rigid_mounts", "0.157"), abs=0.0005)
    assert rubber(r) == pytest.approx(quoted("rigid_mounts", "0.683"), abs=0.0005)
    assert viscous(r) == pytest.approx(quoted("rigid_mounts", "0.686"), abs=0.0005)
    r = quoted("rigid_mounts", "3.14")
    assert rubber(r) == pytest.approx(quoted("rigid_mounts", "0.113"), abs=0.0005)
    assert viscous(r) == pytest.approx(quoted("rigid_mounts", "0.118"), abs=0.0005)
    assert rubber(10) == pytest.approx(quoted("rigid_mounts", "0.0102"), abs=0.00005)
    assert viscous(10) == pytest.approx(quoted("rigid_mounts", "0.0143"), abs=0.00005)
    assert 2 * zeta * 10 == pytest.approx(1)  # the viscous loss grown to 1
    t = MountsTrial("", "")
    L, D = layout(t), drive(t)
    rpm = np.array([1500.0, 3000.0])
    hyst = spectrum(dataclasses.replace(L, zeta=0.0), eta, D, rpm)
    visc = spectrum(L, 0.0, D, rpm)
    # the floor's largest total is the bounce's vertical share (sway's sideways one is smaller), so its ratio is T_r
    assert (hyst.total / hyst.applied) == pytest.approx([0.683, 0.113], abs=0.001)
    assert (visc.total / visc.applied) == pytest.approx([0.686, 0.118], abs=0.001)
