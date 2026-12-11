"""Non-proportional damping (`core/complex_modes.py`): the complexity measures (`identification.complexity`), the
proportional approximation against the exact modes, first-order shapes and one damper's root locus; and a real-mode
fit (`identification.real_mode_lsfd`) against a complex one."""

import numpy as np
import pytest

from vib_tutorial.core.complex_modes import compare
from vib_tutorial.core.identification import band_mask, complexity, lsfd, real_mode_lsfd
from vib_tutorial.core.modal import modal_analysis, receptance
from vib_tutorial.core.model import ChainSystem

UNIFORM = ChainSystem.uniform(4)
BASE = ChainSystem(np.ones(4), np.full(4, 400.0), np.array([20.0, 0, 0, 0]))


def test_complexity_measures():
    real = np.array([1.0, -0.4, 0.2, 0.9])
    for psi in (real, real * np.exp(0.7j), -2j * real):
        m = complexity(psi)
        assert m.mpc == pytest.approx(1.0) and m.mpd == pytest.approx(0.0, abs=1e-12)
    # two entries θ apart: MPC = cos²θ, each half of θ off the line between them
    for theta in (0.2, 0.6, 1.2):
        psi = np.array([1.0, np.exp(1j * theta)]) * np.exp(0.3j)
        m = complexity(psi)
        assert m.mpc == pytest.approx(np.cos(theta) ** 2)
        assert m.mpd == pytest.approx(np.degrees(theta) / 2)
    # spread evenly round the origin: MPC 0
    assert complexity(np.exp(2j * np.pi * np.arange(3) / 3)).mpc == pytest.approx(0.0, abs=1e-12)


def test_proportional_damping_is_exact():
    """A damper per spring in proportion: real modes, the approximation's poles the exact ones."""
    r = modal_analysis(UNIFORM)
    assert r.is_proportional
    for c in compare(UNIFORM, r):
        assert c.measures.mpc == pytest.approx(1.0) and c.mac == pytest.approx(1.0)
        assert c.exact == pytest.approx(c.approx, rel=1e-10)


def test_non_proportional():
    """One damper at the base: complex modes, and an approximation whose poles miss."""
    r = modal_analysis(BASE)
    rows = compare(BASE, r)
    assert not r.is_proportional
    assert min(c.measures.mpc for c in rows) < 0.5
    assert max(abs(c.zeta_approx / c.zeta_exact - 1) for c in rows) > 1.0  # mode 4: twice the exact


def test_first_order_shapes():
    """Light damping: ψ ≈ φ_r + Σ iω_r c_sr / (ω_r² − ω_s²) φ_s, the imaginary part the coupling over the spacing."""
    light = ChainSystem(BASE.masses, BASE.stiffness, BASE.damping * 0.01)
    r = modal_analysis(light)
    phi = np.column_stack([m.shape_mass_normalized for m in r.modes])
    w = np.array([m.omega_n for m in r.modes])
    cm = phi.T @ light.matrices()[1] @ phi
    for k, m in enumerate(r.modes):
        guess = phi[:, k] + sum(1j * w[k] * cm[s, k] / (w[k] ** 2 - w[s] ** 2) * phi[:, s] for s in range(4) if s != k)
        psi = m.damped.shape
        scale = np.vdot(guess, psi) / np.vdot(guess, guess)
        assert np.max(np.abs(psi / scale - guess)) < 0.03 * np.max(np.abs(guess.imag))


def test_a_dampers_root_locus():
    """Sweeping the base damper: from the undamped modes to those of the chain with m1 held (the damper locked),
    one pair going overdamped on the way; each mode's damping peaks between, while the approximation's grows as c."""
    from vib_tutorial.core.complex_modes import Parameter, sweep, sweep_values

    values = sweep_values(BASE, Parameter.DAMPER, 0)
    assert 20.0 in values and values[0] == pytest.approx(0.2) and values[-1] == pytest.approx(2000.0)
    sw = sweep(BASE, Parameter.DAMPER, 0)
    undamped = [m.fn_hz for m in modal_analysis(ChainSystem(BASE.masses, BASE.stiffness, np.zeros(4))).modes]
    assert np.abs(sw.poles[0]) / (2 * np.pi) == pytest.approx(undamped, rel=1e-3)
    held = ChainSystem(np.ones(3), np.full(3, 400.0), np.zeros(3))  # m1 fixed: m2–m4 on k2
    locked = sorted(m.fn_hz for m in modal_analysis(held).modes)
    end = np.abs(sw.poles[-1]) / (2 * np.pi)
    assert np.isnan(end[1]) and sorted(end[[0, 2, 3]]) == pytest.approx(locked, rel=1e-3)
    assert sw.roots[-1].size == 2  # mode 2's pair, overdamped
    # followed by continuity: no jumps between neighboring values (but near critical damping, where a pair
    # meets on the real axis, its poles move as the square root of the distance)
    step = np.abs(np.diff(sw.poles, axis=0)) / np.abs(sw.poles[1:])
    assert np.nanmax(np.where(sw.zeta_exact[1:] < 0.7, step, np.nan)) < 0.1
    for k in range(4):
        value, zeta = sw.peak(k)
        assert sw.values[0] < value < sw.values[-1]
        assert k == 1 or zeta > 2 * sw.zeta_exact[-1, k]
    value, zeta = sw.peak(0)
    assert value == pytest.approx(59.7, abs=0.5) and zeta == pytest.approx(
        0.147, abs=0.001
    )  # the notes' and the README's
    assert sw.zeta_approx[:, 0] / sw.values == pytest.approx(np.full(values.size, sw.zeta_approx[0, 0] / values[0]))
    # nearly real at both ends: barely damped, then a chain with no damping left in it
    assert np.nanmax(sw.mpd[0]) < 1.0 and np.nanmax(sw.mpd[-1]) < 1.0 and np.nanmax(sw.mpd) > 30
    assert sweep(BASE, Parameter.SPRING, 2).values[0] == pytest.approx(20.0)


def test_a_real_mode_fit_misses_complex_modes():
    """LSFD on the exact poles: complex residues fit any damping; real modal constants (residues A/(λ − λ*), purely
    imaginary) fit proportional damping only."""

    def fits(system: ChainSystem):
        r = modal_analysis(system)
        top = max(m.fn_hz for m in r.modes) * 1.5
        f = np.linspace(top / 2000, top, 2000)
        M, C, K = system.matrices()
        H = receptance(M, C, K, f, np.eye(4)[0])
        poles = [m.damped.eigenvalue for m in r.modes]
        band = band_mask(f, (f[0], f[-1]))
        complex_fit = lsfd(f, H, (f[0], f[-1]), poles)
        real_modes, real_H = real_mode_lsfd(f[band], H[band], poles)
        miss = np.linalg.norm(real_H - H[band]) / np.linalg.norm(H[band])
        cmiss = np.linalg.norm(complex_fit.synthesize(f) - H) / np.linalg.norm(H)
        return real_modes, miss, cmiss

    modes, miss, cmiss = fits(UNIFORM)
    assert miss < 1e-8 and cmiss < 1e-8
    assert all(np.abs(m.plus.real).max() == 0.0 for m in modes)  # A/(λ − λ*): purely imaginary
    _, miss, cmiss = fits(BASE)
    assert cmiss < 1e-8 and miss > 0.05
