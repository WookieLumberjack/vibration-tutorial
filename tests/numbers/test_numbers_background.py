"""The numbers `theory/background.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from helpers import preset
from notes_quoting import quoted
from scipy.signal import find_peaks

from vib_tutorial.core import (
    ChainSystem,
    Simulator,
    frf,
    modal_analysis,
    modal_energies,
    transmissibility,
)
from vib_tutorial.core.model import state_space


def peaks(system: ChainSystem, dof: int, scale: float, lo: float = 0.5, hi: float = 8.0) -> list[float]:
    f = np.linspace(lo, hi, 100001)
    h = np.abs(frf(system, f, dof)[:, dof]) * scale
    return [float(h[i]) for i in find_peaks(h)[0]]


def with_c1(c1: float) -> ChainSystem:
    s = ChainSystem.uniform(4)
    s.damping[0] = c1
    return s


@pytest.mark.parametrize(
    ("c1", "coupling", "modal", "exact", "apart"),
    [
        (
            5,
            quoted("background", "0.36"),
            quoted("background", "0.0977"),
            quoted("background", "0.0979"),
            quoted("background", "0.2 %"),
        ),
        (
            15,
            quoted("background", "0.71"),
            quoted("background", "0.168"),
            quoted("background", "0.180"),
            quoted("background", "7 %"),
        ),
        (50, quoted("background", "0.90"), quoted("background", "0.45"), quoted("background", "0.98"), None),
    ],
)
def test_background_coupling_table(c1, coupling, modal, exact, apart):
    r = modal_analysis(with_c1(c1))
    assert r.coupling == pytest.approx(coupling, abs=0.005)
    pairs = [(m.zeta_modal, m.damped.zeta) for m in r.modes if m.damped]
    assert any(z_m == pytest.approx(modal, rel=0.01) and z_e == pytest.approx(exact, rel=0.01) for z_m, z_e in pairs)
    if apart is not None:  # how far apart, as the table rounds it
        assert 100 * (1 - modal / exact) == pytest.approx(apart, abs=0.5 if apart > 1 else 0.05)


def test_background_try_it_overdamped_at_c1_200():
    roots = modal_analysis(with_c1(200)).overdamped_roots
    assert len(roots) == 2 and roots[0] > -3 and roots[1] < -100  # one slow, one very fast


def test_background_try_it_energy_moves_to_mode_1():
    for c1, mode1_share in ((15, 0.85), (2, None)):
        s = with_c1(c1)
        r = modal_analysis(s)
        sim = Simulator(s)
        sim.set_state(0.02 * r.modes[2].shape, np.zeros(4))
        for _ in range(20):
            sim.advance(0.05)  # 1 s
        e = modal_energies(s, r, sim.displacement, sim.velocity)
        if mode1_share is None:
            assert e[2] / e.sum() == pytest.approx(1.0, abs=1e-6)  # mode 3 keeps it all
        else:
            assert e[0] / e.sum() > mode1_share  # "within a second most of what is left is in mode 1"


def test_presets_absorber_and_tuned_mass_damper():
    absorber = preset("absorber (undamped)").system
    f = modal_analysis(absorber).modes
    assert (f[1].fn_hz - f[0].fn_hz) / 3.183 == pytest.approx(0.1**0.5, abs=0.01)  # "√0.1 ≈ 32% apart"
    tmd = preset("Den Hartog").system
    assert max(peaks(tmd.resized(1), 0, 400.0)) == pytest.approx(40.0, rel=0.01)  # "40 times"
    assert max(peaks(tmd, 0, 400.0)) < 6.0  # "under 6"
    undamped = ChainSystem(tmd.masses, tmd.stiffness, [0.0, tmd.damping[1]])
    assert peaks(undamped, 0, 400.0) == pytest.approx(
        [quoted("background", "6.4"), quoted("background", "6.4")], rel=0.005
    )  # "about 6.4", equal
    for c2, count in ((0.0, 2), (5.0, 1)):  # "Set c2 to 0: two sharp peaks. Set it to 5: one"
        assert len(peaks(ChainSystem(tmd.masses, tmd.stiffness, [tmd.damping[0], c2]), 0, 400.0)) == count


def test_background_single_mass_numbers():
    s = ChainSystem.uniform(1)
    m, k, c = s.masses[0], s.stiffness[0], s.damping[0]
    wn = (k / m) ** 0.5
    zeta = c / (2 * (k * m) ** 0.5)
    assert (wn, wn / (2 * np.pi), zeta) == pytest.approx(
        (20.0, quoted("background", "3.18"), quoted("background", "0.05")), rel=0.002
    )
    assert 1 / (zeta * wn) == pytest.approx(1.0)  # time constant
    assert 2 * np.pi * zeta / (1 - zeta**2) ** 0.5 == pytest.approx(
        quoted("background", "0.31"), abs=0.005
    )  # log decrement
    assert max(peaks(s, 0, k, 1.0, 6.0)) == pytest.approx(1 / (2 * zeta), rel=0.002)  # Q = 10
    assert 2 * zeta * wn / (2 * np.pi) == pytest.approx(
        quoted("background", "0.32"), abs=0.005
    )  # half-power bandwidth, Hz


def test_background_rayleigh_damping_of_the_default_chain():
    zetas = [m.zeta_modal for m in modal_analysis(ChainSystem.uniform(4)).modes]
    assert zetas[0] == pytest.approx(0.017, abs=0.0005) and zetas[3] == pytest.approx(0.094, abs=0.0005)
    for m in modal_analysis(ChainSystem.uniform(4)).modes:
        assert m.zeta_modal == pytest.approx(quoted("background", "0.005") * m.omega_n / 2)  # zeta = beta omega / 2


def test_background_isolation_above_root_2_fn():
    for c in (0.5, 2.0, 20.0):
        s = ChainSystem([1.0], [400.0], [c])
        f = np.array([0.99, 1.01]) * 2**0.5 * 20 / (2 * np.pi)
        t = np.abs(transmissibility(s, f))[:, 0]
        assert t[0] > 1 > t[1]
    f = np.linspace(0.01, 20, 20001)
    t3 = np.abs(transmissibility(ChainSystem.uniform(4), f))[:, 2]
    assert f[np.nonzero(t3 > 1)[0][-1]] == pytest.approx(quoted("background", "1.65"), abs=0.01)  # m3's crossover


def test_best_damper_spec_base_damper_peak():
    """The Simulation page's best-damper spec: a damper at the base of the default chain, its others taken out,
    gives mode 1's ζ a peak of 0.147, near 60 N·s/m, as its answer says."""
    from vib_tutorial.core.complex_modes import Parameter, sweep
    from vib_tutorial.course.sim_trials import PROBLEMS

    base = ChainSystem(np.ones(4), np.full(4, 400.0), np.array([20.0, 0, 0, 0]))
    value, zeta = sweep(base, Parameter.DAMPER, 0).peak(0)
    assert value == pytest.approx(60, abs=1) and zeta == pytest.approx(0.147, abs=0.0005)
    spec = next(p for p in PROBLEMS if p.key == "best-damper-spec")
    answer = spec.make(np.random.default_rng(0)).solution
    assert "a peak of 0.147 at about 60 N·s/m" in answer


def test_background_friction_trial_loses_5_mm_a_cycle_and_sticks_after_four():
    from vib_tutorial.course.sim_trials import TRIALS

    note = next(t.note for t in TRIALS if t.name.startswith("Friction"))
    sim = Simulator(ChainSystem([1.0], [400.0], [0.01], [0.5]))
    sim.set_displacement(np.array([0.02]))
    out = []
    while sim.t < 2.0 - 1e-12:
        out.append(sim.advance(2.0 - sim.t)[:3])
    t, x, v = (np.concatenate(a)[:, 0] if a[0].ndim > 1 else np.concatenate(a) for a in zip(*out))
    turns = np.flatnonzero(v[:-1] * v[1:] < 0) + 1
    lost = 0.02 - np.abs(x[turns[1::2]])  # after each whole cycle
    np.testing.assert_allclose(np.diff(np.concatenate([[0.0], lost]))[:3], 0.005, atol=2e-4)
    still = t[np.flatnonzero(v != 0)[-1]]
    assert still == pytest.approx(1.3, abs=0.05) and abs(x[-1]) < 1.25e-3
    assert "= 5 mm" in note and "four cycles (1.3 s)" in note


def test_background_rayleigh_quotient_and_effective_masses():
    s = ChainSystem.uniform(4)
    M, _, K = s.matrices()
    v = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.sqrt(v @ K @ v / (v @ M @ v)) / (2 * np.pi) == pytest.approx(quoted("background", "1.162"), abs=5e-4)
    assert modal_analysis(s).modes[0].omega_n / (2 * np.pi) == pytest.approx(quoted("background", "1.105"), abs=5e-4)
    gamma2 = [(m.shape_mass_normalized @ M @ np.ones(4)) ** 2 for m in modal_analysis(s).modes]
    quoted_masses = [3.57, quoted("background", "0.33"), quoted("background", "0.08"), quoted("background", "0.01")]
    np.testing.assert_allclose(gamma2, quoted_masses, atol=0.006)


def test_background_worked_example():
    """The Simulation notes' worked example: the default chain's modes in closed form, from the rounded figures."""
    s = ChainSystem.uniform(4)
    M, C, K = s.matrices()
    np.testing.assert_allclose(M, np.eye(4))
    np.testing.assert_allclose(np.diag(K), [800, 800, 800, 400])
    np.testing.assert_allclose(np.diag(K, 1), [-400, -400, -400])
    np.testing.assert_allclose(C, K / 200)
    r = modal_analysis(s)
    # the closed form: γ_r = (2r − 1)π/(2N + 1), ω_r = 2√(k/m) sin(γ_r/2), φ_r,i = 2 sin(iγ_r)/√((2N + 1)m)
    gammas = [(2 * k - 1) * math.pi / 9 for k in range(1, 5)]
    assert np.degrees(gammas) == pytest.approx([20, 60, 100, 140])
    w = [40 * math.sin(g / 2) for g in gammas]
    assert w == pytest.approx(
        [
            quoted("background", "6.946"),
            quoted("background", "20.00"),
            quoted("background", "30.64"),
            quoted("background", "37.59"),
        ],
        abs=0.005,
    )
    assert [m.omega_n for m in r.modes] == pytest.approx(w)
    assert np.array([6.946, 20.00, 30.64, 37.59]) / (2 * math.pi) == pytest.approx(
        [
            quoted("background", "1.105"),
            quoted("background", "3.183"),
            quoted("background", "4.877"),
            quoted("background", "5.982"),
        ],
        abs=0.001,
    )
    assert [m.fn_hz for m in r.modes] == pytest.approx(
        [
            quoted("background", "1.105"),
            quoted("background", "3.183"),
            quoted("background", "4.877"),
            quoted("background", "5.982"),
        ],
        abs=0.0005,
    )
    for k, (g, m) in enumerate(zip(gammas, r.modes)):
        shape = 2 * np.sin(np.arange(1, 5) * g) / 3
        assert np.abs(m.shape_mass_normalized) == pytest.approx(np.abs(shape)), k
    assert 2 / 3 * np.sin(np.radians(20 * np.arange(1, 5))) == pytest.approx(
        [
            quoted("background", "0.228"),
            quoted("background", "0.429"),
            quoted("background", "0.577"),
            quoted("background", "0.657"),
        ],
        abs=5e-4,
    )
    # damping: ζ_r = βω_r/2, exact; the damped frequencies
    assert np.diag(C, 1) == pytest.approx(-2.0) and quoted("background", "0.0025") == pytest.approx(1 / 200 / 2)  # β/2
    zetas = 0.0025 * np.array([6.946, 20.00, 30.64, 37.59])
    assert zetas == pytest.approx(
        [
            quoted("background", "0.0174"),
            quoted("background", "0.0500"),
            quoted("background", "0.0766"),
            quoted("background", "0.0940"),
        ],
        abs=5e-5,
    )
    assert [m.zeta_modal for m in r.modes] == pytest.approx([m.damped.zeta for m in r.modes])
    assert [m.zeta_modal for m in r.modes] == pytest.approx(
        [
            quoted("background", "0.0174"),
            quoted("background", "0.0500"),
            quoted("background", "0.0766"),
            quoted("background", "0.0940"),
        ],
        abs=5e-5,
    )
    fd = np.array([1.105, 3.183, 4.877, 5.982]) * np.sqrt(1 - np.array([0.0174, 0.0500, 0.0766, 0.0940]) ** 2)
    assert fd == pytest.approx(
        [
            quoted("background", "1.105"),
            quoted("background", "3.179"),
            quoted("background", "4.862"),
            quoted("background", "5.956"),
        ],
        abs=0.001,
    )
    assert [m.damped.fd_hz for m in r.modes] == pytest.approx(
        [
            quoted("background", "1.105"),
            quoted("background", "3.179"),
            quoted("background", "4.862"),
            quoted("background", "5.956"),
        ],
        abs=0.0005,
    )
    # the straight-line guess
    v = np.arange(1.0, 5.0)
    assert v @ K @ v == 1600 and v @ M @ v == 30
    assert math.sqrt(1600 / 30) == pytest.approx(quoted("background", "7.303"), abs=5e-4)
    assert 7.303 / (2 * math.pi) == pytest.approx(quoted("background", "1.162"), abs=5e-4)
    assert 100 * (1.162 / 1.105 - 1) == pytest.approx(quoted("background", "5 %"), abs=0.5)
    assert 1600 / 30 == pytest.approx(quoted("background", "53.33"), abs=0.005)
    assert 6.946**2 == pytest.approx(quoted("background", "48.25"), abs=0.005)
    assert 100 * (53.33 / 48.25 - 1) == pytest.approx(quoted("background", "10.5 %"), abs=0.05)
    # the static deflection's guess, and Dunkerley's sum from below
    sag = np.linalg.solve(K, np.ones(4))
    assert 400 * sag == pytest.approx([4, 7, 9, 10])
    assert np.diff(np.concatenate(([0.0], 400 * sag))) == pytest.approx([4, 3, 2, 1])
    v = 400 * sag
    assert 30 * 400 / (v @ v) == pytest.approx(quoted("background", "48.78"), abs=0.005)
    f_ray = math.sqrt(v.sum() / (v @ M @ v) * 400) / (2 * math.pi)
    assert f_ray == pytest.approx(quoted("background", "1.112"), abs=5e-4)
    assert 100 * (f_ray / r.modes[0].fn_hz - 1) == pytest.approx(quoted("background", "0.55 %"), abs=0.005)
    assert np.diag(np.linalg.inv(K)) == pytest.approx(np.arange(1, 5) / 400)
    trace = float(np.diag(M) @ np.diag(np.linalg.inv(K)))
    assert trace == pytest.approx(quoted("background", "0.025"))
    assert 1 / trace == pytest.approx(40) and math.sqrt(40) == pytest.approx(quoted("background", "6.325"), abs=5e-4)
    f_dunk = math.sqrt(40) / (2 * math.pi)
    assert f_dunk == pytest.approx(quoted("background", "1.007"), abs=5e-4)
    assert 100 * (1 - f_dunk / r.modes[0].fn_hz) == pytest.approx(quoted("background", "8.9 %"), abs=0.05)
    assert f_dunk < r.modes[0].fn_hz < f_ray
    # the ground: mode 1's participation and effective mass
    assert 0.228 + 0.429 + 0.577 + 0.657 == pytest.approx(quoted("background", "1.890"), abs=0.0015)
    assert 1.890**2 == pytest.approx(quoted("background", "3.57"), abs=0.005)
    assert 100 * 3.57 / 4 == pytest.approx(quoted("background", "89 %"), abs=0.5)
    # the tuned mass damper at μ = 5 %
    mu = quoted("background", "5 %") / 100
    assert math.sqrt(1 + 2 / mu) == pytest.approx(math.sqrt(41))
    assert math.sqrt(41) == pytest.approx(quoted("background", "6.4"), abs=0.05)


def test_background_one_damper_from_nothing_to_rigid():
    """The Simulation notes' damper sweep, and the Damping tab's two trials: damper 1 on the default chain."""
    from vib_tutorial.core.complex_modes import Parameter, with_element
    from vib_tutorial.course.sim_trials import TRIALS
    from vib_tutorial.view_models import damper_sweep as d

    s = ChainSystem.uniform(4)
    locked = [quoted("background", "1.42"), quoted("background", "3.97"), quoted("background", "5.74")]
    assert d.locked_hz(s, 0) == pytest.approx(locked, abs=5e-3)
    tracks = d.curves_of(s, 0)
    peaks = {0: (quoted("background", "0.163"), 60), 1: (quoted("background", "0.243"), 25)}
    peaks[3] = (quoted("background", "0.118"), 17)
    for r, (zeta, at) in peaks.items():
        value, peak = tracks.peak(r)
        assert peak == pytest.approx(zeta, abs=5e-4) and value == pytest.approx(at, rel=0.05)

    def oscillating(c: float) -> int:
        modes = modal_analysis(with_element(s, Parameter.DAMPER, 0, c)).complex_modes
        return sum(m.is_oscillatory and m.eigenvalue.imag > 0 for m in modes)

    assert oscillating(quoted("background", "50.9") - 0.05) == 4 and oscillating(50.95) == 3  # mode 3 leaves
    at_200 = with_element(s, Parameter.DAMPER, 0, 200.0)
    exact = d.exact_zeta(at_200, 0)
    approx = [m.zeta_modal for m in modal_analysis(at_200).modes]
    assert approx[0] == pytest.approx(quoted("background", "0.758"), abs=5e-4)
    assert exact[0] == pytest.approx(quoted("background", "0.082"), abs=5e-4)
    assert approx[1] == pytest.approx(quoted("background", "1.70"), abs=5e-3)
    assert exact[1] == pytest.approx(quoted("background", "0.076"), abs=5e-4)
    assert round(approx[0] / exact[0]) == 9  # "nine times too high"

    stiff = next(t for t in TRIALS if t.name.startswith("A stiff damper"))
    held = d.locked_hz(s, 2)
    assert [f"{f:.2f}" for f in held] == ["1.21", "3.77", "4.98"] and "1.21, 3.77 and 4.98 Hz" in stiff.note
    damped = sorted(
        m.eigenvalue.imag / (2 * np.pi)
        for m in modal_analysis(with_element(s, Parameter.DAMPER, 2, 1000.0)).complex_modes
        if m.is_oscillatory and m.eigenvalue.imag > 0
    )
    assert len(damped) == 3 and max(abs(a / b - 1) for a, b in zip(damped, held)) < 0.004
    assert "within 0.4 %" in stiff.note


def test_a_damper_at_the_top_and_a_chain_that_slides():
    """One 20 N·s/m damper between m3 and m4: the approximation's ζ of mode 4 ten times the exact one; and a chain
    with only a damper to the ground slides at a real root close to −c₁/Σm."""
    top = modal_analysis(ChainSystem(np.ones(4), np.full(4, 400.0), np.array([0.0, 0.0, 0.0, 20.0]))).modes[3]
    assert top.damped is not None
    assert top.zeta_modal == pytest.approx(quoted("background", "0.17"), abs=5e-3)
    assert top.damped.zeta == pytest.approx(quoted("background", "0.017"), abs=5e-4)
    free = ChainSystem(np.ones(3), np.array([0.0, 400.0, 400.0]), np.array([2.0, 0.0, 0.0]))
    lam = np.linalg.eigvals(state_space(free)[0])
    real = lam[np.abs(lam.imag) < 1e-9]
    assert np.min(np.abs(real + 2.0 / 3.0)) < 0.01 * 2.0 / 3.0  # close to −c₁/Σm
