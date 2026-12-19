"""The Rotor builder's model: closed forms, the Jeffcott rotor page's model, editing, and the trials' numbers."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import scipy.optimize
from notes_quoting import quoted

from vib_tutorial.core import rotor as jeffcott
from vib_tutorial.core.fluid_bearing import JournalBearing
from vib_tutorial.core.frame import STEEL, Material
from vib_tutorial.core.magnetic_bearing import MagneticBearing
from vib_tutorial.core.rotor_builder import (
    DISC_LIBRARY,
    GRAVITY,
    RPM,
    Bearing,
    BearingKind,
    Disc,
    Pedestal,
    Rotor,
    RotorError,
    Seal,
    Section,
    Theory,
    assemble,
    deflection,
    dof_label,
    modes,
    pinned_ends,
    solid_disc,
    uniform,
)
from vib_tutorial.core.rotor_builder_sweep import lag, orbit, sweep, unbalance_response
from vib_tutorial.core.rotor_modes import synchronous_response, whirl_modes
from vib_tutorial.core.rotor_presets import JOURNAL_BEARING, MAGNETIC_BEARING


def euler_pinned(length: float, diameter: float, n: int = 3) -> np.ndarray:
    s = Section(length, diameter)
    return (np.arange(1, n + 1) * math.pi) ** 2 / (2 * math.pi) * math.sqrt(s.ei / (STEEL.rho * s.area * length**4))


def hz(rotor: Rotor, rpm: float = 0.0) -> np.ndarray:
    return modes(assemble(rotor), rpm * RPM).hz


# ------------------------------------------------------------------ closed forms
def test_a_pinned_shaft_comes_in_pairs_near_euler():
    rayleigh = pinned_ends(Rotor(uniform(1.0, 0.05, 4, 3), theory=Theory.RAYLEIGH))
    f = hz(rayleigh)
    assert f[0::2][:3] == pytest.approx(f[1::2][:3], rel=1e-9)  # each twice
    assert f[0::2][:3] == pytest.approx(euler_pinned(1.0, 0.05), rel=0.01)
    timoshenko = hz(dataclasses.replace(rayleigh, theory=Theory.TIMOSHENKO))
    assert np.all(timoshenko[:6] < f[:6])  # shear softens it


def test_a_free_shaft_has_rigid_roots_and_spins_into_nutation():
    free = Rotor(uniform(1.0, 0.05, 4, 3))
    a = assemble(free)
    m = modes(a, 0.0)
    assert m.rigid == 8  # two translations and two tilts, each a double root
    s = Section(1.0, 0.05)
    beta = 4.730041  # a free-free beam's first root
    euler = beta**2 / (2 * math.pi) * math.sqrt(s.ei / (STEEL.rho * s.area))
    assert m.hz[0] == pytest.approx(euler, rel=0.01)
    spinning = modes(a, 3000 * RPM)
    assert spinning.rigid == 6
    assert spinning.whirl[0] > 0.99
    assert spinning.hz[0] == pytest.approx(1.5 * 0.05**2 * 50, rel=0.02)  # I_p Ω / I_d of a slender rod


def test_the_spin_splits_forward_up_and_backward_down():
    rotor = pinned_ends(Rotor(uniform(1.0, 0.05, 4, 3), discs=(DISC_LIBRARY[1].at(0.25),)))
    a = assemble(rotor)
    rest, fast = modes(a, 0.0), modes(a, 6000 * RPM)
    for k in range(3):
        back, fwd = fast.hz[2 * k], fast.hz[2 * k + 1]
        assert fast.whirl[2 * k] < -0.99 and fast.whirl[2 * k + 1] > 0.99
        assert back < rest.hz[2 * k] < fwd
    assert np.allclose(a.G, -a.G.T) and np.allclose(a.M, a.M.T) and np.allclose(a.K, a.K.T)
    assert np.all(np.linalg.eigvalsh(a.M) > 0)
    assert np.abs(fast.zeta).max() == 0  # undamped: round-off is not growth


def test_a_disc_from_the_library():
    d = solid_disc(0.0, STEEL, 0.3, 0.04)
    assert d.mass == pytest.approx(7850 * math.pi * 0.15**2 * quoted("rotor_builder", "0.04"))
    assert d.ip == pytest.approx(d.mass * 0.15**2 / 2)
    assert d.id == pytest.approx(d.mass * (3 * 0.15**2 + quoted("rotor_builder", "0.04") ** 2) / 12)
    ring = solid_disc(0.0, STEEL, 0.3, 0.04, bore=0.1)
    assert ring.ip == pytest.approx(ring.mass * (0.15**2 + 0.05**2) / 2)


# ------------------------------------------------------------------ against the Jeffcott rotor page's model
def _jeffcott(system: jeffcott.RotorSystem, bearing: Bearing) -> Rotor:
    """The rotor page's rotor rebuilt: its journals' masses as disks, its shaft in Rayleigh beams."""
    mat = Material("steel", system.youngs, 0.3, jeffcott.STEEL)
    a = system.position * system.length
    sections = (
        Section(a, system.diameter, 0.0, mat, 3),
        Section(system.length - a, system.diameter, 0.0, mat, 5),
    )
    j = system.bearing_a.mass
    discs = (Disc(a, system.disc_mass, system.ip, system.id), Disc(0.0, j, 0.0, 0.0), Disc(system.length, j, 0.0, 0.0))
    bearings = (bearing, dataclasses.replace(bearing, z=system.length))
    return Rotor(sections, discs, bearings, theory=Theory.RAYLEIGH, gravity=system.gravity)


@pytest.mark.parametrize("kind", ["springs", "film", "magnet"])
def test_it_matches_the_jeffcott_rotor_page(kind):
    if kind == "springs":
        brg = jeffcott.Bearing()
        ours = Bearing(0.0, kxx=brg.kx, kyy=brg.ky, cxx=brg.cx, cyy=brg.cy)
    elif kind == "film":
        brg = JOURNAL_BEARING
        ours = Bearing(0.0, BearingKind.FILM, film=brg.film or JournalBearing())
    else:
        brg = MAGNETIC_BEARING
        ours = Bearing(0.0, BearingKind.MAGNET, magnet=brg.magnet or MagneticBearing())
    system = jeffcott.RotorSystem(
        density=jeffcott.STEEL, elements=8, position=0.3, bearing_a=brg, bearing_b=brg, gravity=GRAVITY
    )
    rotor = _jeffcott(system, ours)
    a = assemble(rotor)
    if kind == "film":
        assert a.loads == pytest.approx(system.bearing_loads, rel=1e-9)
    for rpm in (1000.0, 6000.0):
        theirs = whirl_modes(system, rpm * RPM)
        m = modes(a, rpm * RPM)
        # theirs reduces the shaft (Craig–Bampton), so the higher modes differ a little
        assert m.hz[:4] == pytest.approx(theirs.freq_hz[:4], rel=1e-3)
        assert m.zeta[:4] == pytest.approx(theirs.zeta[:4], rel=2e-3, abs=1e-5)


def test_the_bearings_carry_the_weight():
    rotor = Rotor(
        uniform(1.2, 0.05, 4, 3),
        discs=(DISC_LIBRARY[0].at(0.3),),
        bearings=(Bearing(0.0, BearingKind.FILM), Bearing(0.6), Bearing(1.2, BearingKind.FILM)),
    )
    loads = assemble(rotor).loads
    assert sum(loads) == pytest.approx(rotor.mass * GRAVITY)
    assert assemble(dataclasses.replace(rotor, gravity=0.0)).loads == (0.0, 0.0, 0.0)
    with pytest.raises(RotorError):
        assemble(dataclasses.replace(rotor, bearings=rotor.bearings[:1]))


def test_a_seals_swirl_feeds_the_forward_whirl():
    still = Rotor(
        uniform(1.0, 0.05, 4, 3),
        discs=(DISC_LIBRARY[1].at(0.5),),
        bearings=(Bearing(0.0, kxx=2e7, kyy=2e7), Bearing(1.0, kxx=2e7, kyy=2e7)),
        seals=(Seal(0.25, swirl=0.0),),
    )
    swirling = dataclasses.replace(still, seals=(Seal(0.25, swirl=0.5),))
    a = assemble(swirling)
    assert np.allclose(a.stiffness(100.0) - a.K, 100.0 * a.H)
    assert np.allclose(a.H, -a.H.T)
    m0, m1 = modes(assemble(still), 6000 * RPM), modes(a, 6000 * RPM)
    forward = [m.zeta[m.whirl > 0][0] for m in (m0, m1)]
    backward = [m.zeta[m.whirl < 0][0] for m in (m0, m1)]
    assert forward[1] < forward[0] and backward[1] > backward[0]


def _cases() -> dict:
    """The rotors the core's numbers are checked on, by name, with the speed each is looked at and swept to (the
    page's trials and the cases its earlier trials showed)."""
    from types import SimpleNamespace

    from vib_tutorial.course import rotor_builder_trials as rt

    rows = (
        ("A uniform shaft, pinned", rt.UNIFORM, 0.0, 12000.0),
        ("A stubby shaft: Timoshenko", rt.STUBBY, 0.0, 12000.0),
        ("A disk off center", rt.QUARTER_DISC, 3000.0, 12000.0),
        ("An overhung fan", rt.OVERHUNG, 3000.0, 12000.0),
        ("Free: no bearings", rt.FREE, 3000.0, 12000.0),
        ("A pedestal resonance", rt.ON_PEDESTALS, 4275.0, 9000.0),
        ("The opening rotor, on pedestals", rt.OPENING_ROTOR, 3000.0, 12000.0),
        ("A stepped compressor rotor", rt.COMPRESSOR, 6000.0, 12000.0),
        ("Oil-film bearings", rt.FILMS, 3000.0, 12000.0),
        ("Magnetic bearings", rt.MAGNETS, 0.0, 12000.0),
        ("A seal's swirl", rt.SEALED, 6000.0, 12000.0),
        ("Campbell diagram: the overhung fan", rt.OVERHUNG, 3000.0, 12000.0),
        ("The fan's unbalance", rt.OVERHUNG, 5480.0, 12000.0),
        ("The compressor's criticals", rt.COMPRESSOR, 6000.0, 15000.0),
        ("Stability map: oil whip", rt.FILMS, 6000.0, 9000.0),
        ("Internal damping", rt.INTERNAL, 3000.0, 8000.0),
    )
    return {name: SimpleNamespace(name=name, rotor=r, rpm=rpm, top_rpm=top) for name, r, rpm, top in rows}


# ------------------------------------------------------------------ pedestals
def _on(rotor: Rotor, pedestal: Pedestal | None) -> Rotor:
    return dataclasses.replace(rotor, bearings=tuple(dataclasses.replace(b, pedestal=pedestal) for b in rotor.bearings))


def _springs(kx: float, ky: float) -> tuple[Bearing, Bearing]:
    b = Bearing(0.0, kxx=kx, kyy=ky, cxx=0.0, cyy=0.0)
    return b, dataclasses.replace(b, z=1.0)


def test_a_pedestal_adds_two_dofs_after_the_shafts():
    rotor = Rotor(uniform(), bearings=(Bearing(0.0, pedestal=Pedestal()), Bearing(1.0)))
    a = assemble(rotor)
    ns = rotor.n_shaft
    assert rotor.n_dof == a.n == ns + 2 and rotor.pedestal_dof(0) == ns and rotor.pedestal_dof(1) is None
    assert rotor.points == rotor.nodes.size + 1
    assert [dof_label(rotor, d) for d in (0, 3, ns, ns + 1)] == ["x1", "θy1", "xp1", "yp1"]
    xs, ys = rotor.translations()
    assert xs[-1] == ns and ys[-1] == ns + 1 and ys[0] == 2
    ped = next(p for p in a.parts if p.owner == ("pedestal", 0))
    assert ped.dofs == (ns, ns + 1) and a.M[ns, ns] == a.M[ns + 1, ns + 1] == 100.0
    with pytest.raises(RotorError):
        assemble(_on(rotor, Pedestal(mx=0.0)))


def test_a_light_pedestal_is_a_spring_in_series_with_its_bearing():
    """A pedestal of next to no mass is its support's spring in series with the bearing's, each way its own:
    k_b k_p / (k_b + k_p), sideways 6.67 MN/m and up 13.3 MN/m here, the whirl elliptical."""
    kb, kx, ky = 2e7, 1e7, 4e7
    pedestal = Pedestal(mx=1e-3, my=1e-3, kx=kx, ky=ky, cx=0.0, cy=0.0)
    shaft = Rotor(uniform(), discs=(DISC_LIBRARY[1].at(0.5),))
    on = _on(dataclasses.replace(shaft, bearings=_springs(kb, kb)), pedestal)
    series = dataclasses.replace(shaft, bearings=_springs(kb * kx / (kb + kx), kb * ky / (kb + ky)))
    for rpm in (0.0, 4000.0):
        ours, theirs = modes(assemble(on), rpm * RPM), modes(assemble(series), rpm * RPM)
        assert ours.hz[:4] == pytest.approx(theirs.hz[:4], rel=1e-4)  # its gram of mass, all but nothing
        assert ours.whirl[:4] == pytest.approx(theirs.whirl[:4], abs=1e-4)
    assert abs(modes(assemble(on), 4000.0 * RPM).whirl[0]) < 0.9  # stiffer up than sideways: an ellipse
    disc = dataclasses.replace(DISC_LIBRARY[1].at(0.5), unbalance=1e-4)
    node = on.node_at(0.5)
    rpm = np.array([2000.0, 5000.0])
    ours = unbalance_response(assemble(dataclasses.replace(on, discs=(disc,))), rpm)
    theirs = unbalance_response(assemble(dataclasses.replace(series, discs=(disc,))), rpm)
    assert orbit(ours, node) == pytest.approx(orbit(theirs, node), rel=1e-4)


@pytest.mark.parametrize("kind", ["springs", "film", "magnet"])
def test_a_stiff_pedestal_is_the_ground(kind):
    """On a pedestal far stiffer than its bearing the rotor's modes are the ground's: the film's and the magnet's
    gap is the journal's in the pedestal, and the magnet's force pushes it back."""
    bearing = {
        "springs": Bearing(0.0, kxx=2e7, kyy=1e7, cxx=2e3, cyy=1e3),
        "film": Bearing(0.0, BearingKind.FILM),
        "magnet": Bearing(0.0, BearingKind.MAGNET),
    }[kind]
    ground = Rotor(uniform(), discs=(DISC_LIBRARY[1].at(0.5),), bearings=(bearing, dataclasses.replace(bearing, z=1.0)))
    on = _on(ground, Pedestal(mx=20.0, my=20.0, kx=1e13, ky=1e13, cx=0.0, cy=0.0))
    assert assemble(on).loads == pytest.approx(assemble(ground).loads)
    for rpm in (1000.0, 6000.0):
        ours, theirs = modes(assemble(on), rpm * RPM), modes(assemble(ground), rpm * RPM)
        assert ours.hz[:4] == pytest.approx(theirs.hz[:4], rel=1e-4), kind
        assert ours.zeta[:4] == pytest.approx(theirs.zeta[:4], rel=1e-3, abs=1e-6), kind
    disc = dataclasses.replace(DISC_LIBRARY[1].at(0.5), unbalance=1e-4)
    node, rpm = on.node_at(0.5), np.array([3000.0])
    ours = unbalance_response(assemble(dataclasses.replace(on, discs=(disc,))), rpm)
    theirs = unbalance_response(assemble(dataclasses.replace(ground, discs=(disc,))), rpm)
    assert orbit(ours, node) == pytest.approx(orbit(theirs, node), rel=1e-3)


def test_a_soft_heavy_pedestal_brings_its_own_mode_and_the_reduced_model_finds_it():
    """A 200 kg pedestal on 5 MN/m under each stiff bearing: a mode near √(k_p/(m_p + the rotor's half)), the
    shaft riding on the pedestals, found the same way in the reduced model."""
    rotor = _on(
        Rotor(uniform(), discs=(DISC_LIBRARY[1].at(0.5),), bearings=_springs(1e9, 1e9)),
        Pedestal(mx=200.0, my=200.0, kx=5e6, ky=5e6, cx=0.0, cy=0.0),
    )
    a = assemble(rotor)
    half = 0.5 * rotor.mass
    rigid = math.sqrt(5e6 / (200.0 + half)) / (2 * math.pi)  # the rotor rigid, bouncing on the pedestals
    full = modes(a, 0.0)
    assert full.hz[0] == pytest.approx(rigid, rel=0.02)
    for rpm in (0.0, 3000.0):
        w = rpm * RPM
        f, r = modes(a, w), modes(a, w, a.basis(w))
        assert r.hz[:6] == pytest.approx(f.hz[:6], rel=2e-3)


def test_a_pedestal_survives_json():
    from vib_tutorial.core.plain import from_plain, to_plain

    rotor = _on(Rotor(uniform(), bearings=_springs(1e7, 1e7)), Pedestal(mx=80.0, my=120.0, kx=1e7, ky=3e7))
    assert from_plain(Rotor, to_plain(rotor)) == rotor
    assert from_plain(Rotor, to_plain(_on(rotor, None))) == _on(rotor, None)


# ------------------------------------------------------------------ the sweeps
def test_the_reduced_model_matches_the_full_one():
    for t in _cases().values():
        a = assemble(t.rotor)
        for rpm in (0.0, 3000.0, 9000.0):
            w = rpm * RPM
            full, reduced = modes(a, w), modes(a, w, a.basis(w))
            f, r = full.zeta < 0.5, reduced.zeta < 0.5  # the modes that swing: near-overdamped ones may differ
            k = min(8, int(f.sum()))
            assert reduced.hz[r][:k] == pytest.approx(full.hz[f][:k], rel=2e-3), t.name
            assert reduced.zeta[r][:k] == pytest.approx(full.zeta[f][:k], abs=2e-3), t.name
            assert reduced.whirl[r][:k] == pytest.approx(full.whirl[f][:k], abs=0.02), t.name


def test_a_critical_is_where_a_branch_meets_1x():
    from vib_tutorial.course.rotor_builder_trials import OVERHUNG

    a = assemble(OVERHUNG)
    s = sweep(a, 12000.0)
    assert [c.forward for c in s.criticals] == [False, True, False]
    for c in s.criticals:
        f = modes(a, c.rpm * RPM).hz
        assert np.min(np.abs(f - c.hz)) < 1e-4 * c.hz
        assert c.amplification == pytest.approx(1 / (2 * c.zeta))
    assert s.hz.shape == (121, 8) and s.onset is None and np.all(s.least >= 0)


@pytest.mark.parametrize("name", ["Oil-film bearings", "A seal's swirl", "Internal damping"])
def test_the_onset_is_the_full_models(name):
    rotor = _cases()[name].rotor
    a = assemble(rotor)
    onset = sweep(a, 10000.0).onset
    assert onset is not None
    below, above = (modes(a, r * RPM).zeta[:8].min() for r in (onset - 2.0, onset + 2.0))
    assert below > 0 > above


def test_the_unbalance_response_matches_the_jeffcott_rotor_page():
    brg = jeffcott.Bearing()
    system = jeffcott.RotorSystem(density=jeffcott.STEEL, elements=8, position=0.3)
    rotor = _jeffcott(system, Bearing(0.0, kxx=brg.kx, kyy=brg.ky, cxx=brg.cx, cyy=brg.cy))
    disc = dataclasses.replace(rotor.discs[0], unbalance=system.unbalance)
    rotor = dataclasses.replace(rotor, discs=(disc, *rotor.discs[1:]))
    rpm = np.array([500.0, 1500.0, 1600.0, 3000.0])
    ours = unbalance_response(assemble(rotor), rpm)
    theirs = synchronous_response(system, rpm * RPM)
    j = 4 * rotor.node_at(disc.z)
    assert ours[:, j] == pytest.approx(theirs[:, jeffcott.XD], rel=2e-3)
    assert ours[:, j + 2] == pytest.approx(theirs[:, jeffcott.YD], rel=2e-3)
    node = rotor.node_at(disc.z)
    assert lag(ours[:1], node, rotor)[0] < 10 and lag(ours[-1:], node, rotor)[0] > 170
    assert orbit(ours, node) == pytest.approx(np.abs(ours[:, j]), rel=1e-6)  # a circle on round bearings
    assert not unbalance_response(assemble(rotor), np.array([0.0])).any()


# ------------------------------------------------------------------ editing
def test_the_mesh_puts_a_node_at_every_part():
    rotor = Rotor(uniform(1.0, 0.05, 2, 2), discs=(Disc(0.3),), bearings=(Bearing(0.05), Bearing(0.95)))
    z = rotor.nodes
    for p in (0.3, 0.05, 0.95, 0.5):
        assert np.min(np.abs(z - p)) < 1e-12
    assert rotor.element_sections.size == z.size - 1
    with pytest.raises(RotorError):
        assemble(rotor.with_part("disc", Disc(1.5)))


def test_editing_moves_the_parts_with_the_shaft():
    rotor = Rotor(uniform(1.0, 0.05, 4, 2), discs=(Disc(0.6),), bearings=(Bearing(0.0), Bearing(1.0)))
    split = rotor.split(1, 0.4)
    assert len(split.sections) == 5 and split.length == pytest.approx(1.0) and split.mass == pytest.approx(rotor.mass)
    longer = rotor.replace_section(1, dataclasses.replace(rotor.sections[1], length=0.5))
    assert longer.length == pytest.approx(1.25)
    assert [b.z for b in longer.bearings] == pytest.approx([0.0, 1.25]) and longer.discs[0].z == pytest.approx(0.85)
    shorter = rotor.without_section(2)  # the disk's (0.5 to 0.75): it goes too
    assert shorter.length == pytest.approx(0.75) and not shorter.discs
    assert [b.z for b in shorter.bearings] == pytest.approx([0.0, 0.75])
    assert len(rotor.without_section(3).bearings) == 1  # the far end's bearing goes with its section
    assert rotor.with_section().length == pytest.approx(1.25)
    assert rotor.section_at(0.6) == 2 and rotor.section_at(1.1) is None
    stepped = Rotor((Section(0.5, 0.05), Section(0.5, 0.08)))
    assert stepped.outer_at(0.5) == 0.08 and stepped.outer_at(0.2) == 0.05


def test_the_deflection_passes_through_the_nodes():
    rotor = pinned_ends(Rotor(uniform(1.0, 0.05, 4, 3)))
    m = modes(assemble(rotor), 0.0)
    q = m.shapes[:, 0].real
    z, x, y = deflection(rotor, q)
    assert np.interp(rotor.nodes, z, x) == pytest.approx(q[0::4], abs=1e-12)
    assert np.interp(rotor.nodes, z, y) == pytest.approx(q[2::4], abs=1e-12)


# ------------------------------------------------------------------ the trials' numbers
def test_trials():
    from vib_tutorial.course.rotor_builder_trials import TRIALS

    by = _cases()

    def at(name: str, rpm: float | None = None, theory: Theory | None = None):
        rotor = by[name].rotor
        if theory is not None:
            rotor = dataclasses.replace(rotor, theory=theory)
        a = assemble(rotor)
        return a, modes(a, (by[name].rpm if rpm is None else rpm) * RPM)

    _, m = at("A uniform shaft, pinned")
    assert m.hz[0:6:2] == pytest.approx(
        [quoted("rotor_builder", "101.25"), quoted("rotor_builder", "401.5"), quoted("rotor_builder", "891.3")],
        abs=0.05,
    )
    assert euler_pinned(1.0, 0.05) == pytest.approx(
        [quoted("rotor_builder", "101.56"), quoted("rotor_builder", "406.2"), quoted("rotor_builder", "914.0")],
        abs=0.05,
    )
    _, m = at("A uniform shaft, pinned", theory=Theory.RAYLEIGH)
    assert m.hz[0:6:2] == pytest.approx(
        [quoted("rotor_builder", "101.48"), 405.0, quoted("rotor_builder", "908.0")], abs=0.05
    )

    _, m = at("A stubby shaft: Timoshenko")
    assert m.hz[0:6:2] == pytest.approx([776.3, 2784, 5506], abs=0.51)
    _, e = at("A stubby shaft: Timoshenko", theory=Theory.RAYLEIGH)
    assert e.hz[0:6:2] == pytest.approx([802.5, 3099, 6610], abs=0.5)
    euler = euler_pinned(0.5, 0.1)
    assert euler == pytest.approx([812.4, 3250, 7312], abs=0.5)
    assert m.hz[4] / euler[2] == pytest.approx(0.75, abs=0.01)

    name = "A disk off center"
    assert by[name].rotor.discs[0].mass == pytest.approx(22.2, abs=0.05)
    _, m = at(name, 0.0)
    assert m.hz[0:6:2] == pytest.approx([62.28, 265.2, 501.4], abs=0.05)
    _, m = at(name)
    assert m.hz[:6] == pytest.approx([60.83, 63.70, 261.2, 268.6, 468.2, 538.2], abs=0.05)
    assert list(np.sign(m.whirl[:6])) == [-1, 1] * 3

    name = "An overhung fan"
    assert by[name].rotor.discs[0].mass == pytest.approx(17.4, abs=0.05)
    assert by[name].rotor.discs[0].ip / by[name].rotor.discs[0].id == pytest.approx(2, abs=0.01)
    assert at(name, 0.0)[1].hz[0] == pytest.approx(79.06, abs=0.005)
    assert at(name)[1].hz[:2] == pytest.approx([71.13, 86.24], abs=0.005)
    assert at(name, 6000.0)[1].hz[:2] == pytest.approx([63.10, 92.30], abs=0.005)

    name = "Free: no bearings"
    _, m = at(name, 0.0)
    assert m.rigid == 8 and m.hz[0:4:2] == pytest.approx([228.7, 623.3], abs=0.05)
    s = Section(1.0, 0.05)
    assert 4.730041**2 / (2 * math.pi) * math.sqrt(s.ei / (STEEL.rho * s.area)) == pytest.approx(230.2, abs=0.05)
    _, m = at(name)
    assert m.hz[0] == pytest.approx(0.19, abs=0.005) and m.whirl[0] > 0.99
    assert 1.5 * 0.05**2 == pytest.approx(quoted("rotor_builder", "0.00375"))  # the notes' nutation too (audit A4)

    name = "A pedestal resonance"
    trial = next(t for t in TRIALS if t.name == name)
    rotor = trial.rotor
    assert trial.picked == ("pedestal", 0) and trial.rpm == 4275.0
    ped, disc = rotor.bearings[0].pedestal, rotor.discs[0]
    assert ped is not None and (ped.mx, ped.kx, ped.ky, ped.cx) == (150.0, 2.5e7, 1.2e8, 1e3)
    assert round(disc.unbalance * 1e6) == 222 and disc.z == 0.3
    a, m = at(name)
    assert round(float(m.hz[3]), 2) == 71.25  # the pedestals swinging against the rotor
    q = m.shapes[:, 3]
    p = rotor.pedestal_dof(0)
    assert p is not None and (q[p] / q[4 * rotor.node_at(0.5)]).real < 0  # against it
    assert round(next(c.rpm for c in sweep(a, 9000.0).criticals if c.rpm > 4000)) == 4275
    node = rotor.node_at(0.3)

    def whirls(r: Rotor) -> tuple[float, float, float]:
        Q = unbalance_response(assemble(r), np.array([4275.0]))
        major = 0.5 * (abs(Q[0, p] + 1j * Q[0, p + 1]) + abs(Q[0, p] - 1j * Q[0, p + 1]))
        return float(orbit(Q, node)[0]) * 1e6, major * 1e6, abs(Q[0, p + 1]) * 1e6

    disk, pedestal, up = whirls(rotor)
    assert (round(pedestal, 1), round(disk, 1)) == (62.7, 81.1) and up < 0.02 * pedestal  # sideways only
    stiffer = dataclasses.replace(ped, kx=5e7)
    disk, pedestal, _ = whirls(
        dataclasses.replace(rotor, bearings=tuple(dataclasses.replace(b, pedestal=stiffer) for b in rotor.bearings))
    )
    assert (round(disk, 1), round(pedestal, 2)) == (16.6, 1.78)

    name = "A stepped compressor rotor"
    discs = by[name].rotor.discs
    assert [d.mass for d in discs] == pytest.approx([15.6, 15.6, 7.1], abs=0.05)
    _, m = at(name)
    assert m.hz[:6] == pytest.approx([167.8, 171.0, 199.3, 207.4, 422.5, 442.9], abs=0.05)

    name = "Oil-film bearings"
    a, m = at(name)
    assert a.loads == pytest.approx([184.5, 184.5], abs=0.05)
    assert by[name].rotor.mass == pytest.approx(37.6, abs=0.05)
    assert m.hz[:4] == pytest.approx([25.3, 25.6, 50.9, 51.1], abs=0.05)
    assert 100 * m.zeta[0] == pytest.approx(24, abs=0.5) and 100 * m.zeta[1] == pytest.approx(22.5, abs=0.5)
    onset = scipy.optimize.brentq(lambda rpm: modes(a, rpm * RPM).zeta.min(), 3000.0, 6000.0)
    assert onset == pytest.approx(5466, abs=1)
    whip = modes(a, 6000 * RPM)
    assert 100 * whip.zeta.min() == pytest.approx(-3.0, abs=0.05) and whip.whirl[np.argmin(whip.zeta)] > 0.9

    name = "Magnetic bearings"
    a, m = at(name)
    assert m.zeta.min() > 0 and by[name].rotor.internal == 1e-6
    bare = modes(assemble(dataclasses.replace(by[name].rotor, internal=0.0)), 0.0)
    i = int(np.argmin(bare.zeta))
    assert bare.hz[i] == pytest.approx(2.4e3, rel=0.05) and 100 * bare.zeta[i] == pytest.approx(-0.61, abs=0.005)
    assert by[name].rotor.bearings[0].magnet.damped_band()[1] == pytest.approx(1.2e3, rel=0.05)
    magnet = by[name].rotor.bearings[0].magnet
    assert magnet.negative_stiffness / 1e6 == pytest.approx(0.543, abs=0.0005)
    assert magnet.current_gain * magnet.kp / 1e6 == pytest.approx(2.71, abs=0.005)
    assert m.hz[0:4:2] == pytest.approx([37.85, 143.0], abs=0.05)
    assert 100 * m.zeta[0] == pytest.approx(4.57, abs=0.005) and 100 * m.zeta[2] == pytest.approx(38.4, abs=0.05)
    assert a.n_control == 12
    slow = m.roots[np.abs(m.roots) < 100]
    assert slow.size == 4 and slow == pytest.approx(-12.7, abs=0.05)

    name = "A seal's swirl"
    seal = by[name].rotor.seals[0]
    assert seal.swirl * 6000 * RPM * seal.c / 1e6 == pytest.approx(0.63, abs=0.005)
    _, m = at(name, 0.0)
    assert 100 * m.zeta[:2] == pytest.approx([4.17, 4.17], abs=0.005)
    a, m = at(name)
    forward, backward = m.zeta[:2][m.whirl[:2] > 0][0], m.zeta[:2][m.whirl[:2] < 0][0]
    assert (100 * forward, 100 * backward) == pytest.approx((0.516, 7.74), abs=0.005)
    onset = scipy.optimize.brentq(lambda rpm: modes(a, rpm * RPM).zeta[:2].min(), 6000.0, 9000.0)
    assert onset == pytest.approx(6845, abs=1)


def test_the_sweeps_trials():
    by = _cases()

    def run(name: str):
        t = by[name]
        a = assemble(t.rotor)
        return t, a, sweep(a, t.top_rpm)

    t, a, s = run("Campbell diagram: the overhung fan")
    assert [round(c.rpm) for c in s.criticals] == [4091, 5480, 9507]
    assert s.criticals[1].amplification == pytest.approx(116, abs=0.5)
    assert 100 * (s.criticals[0].rpm - t.rpm) / t.rpm == pytest.approx(36.4, abs=0.05)

    t, a, s = run("The fan's unbalance")
    disc = t.rotor.discs[0]
    assert disc.unbalance * 1e6 == pytest.approx(174, abs=0.5) and disc.mass == pytest.approx(17.4, abs=0.05)
    node = t.rotor.node_at(disc.z)
    Q = unbalance_response(a, np.array([c.rpm for c in s.criticals]))
    assert orbit(Q, node) * 1e6 == pytest.approx([quoted("rotor_builder", "12.5"), 1003, 13.7], abs=0.5)
    assert lag(Q[1:2], node, t.rotor)[0] == pytest.approx(90, abs=0.5)
    assert lag(Q[2:], node, t.rotor)[0] == pytest.approx(180, abs=1)

    t, a, s = run("The compressor's criticals")
    assert [round(c.rpm) for c in s.criticals] == [9985, 10308, 11758, 12748]
    assert [c.forward for c in s.criticals] == [False, True, False, True]
    assert [c.amplification for c in s.criticals] == pytest.approx([10.3, 10.1, 9.2, 10.0], abs=0.05)
    assert 100 * (s.criticals[0].rpm - t.rpm) / t.rpm == pytest.approx(66.4, abs=0.05)
    assert [d.unbalance * 1e6 for d in t.rotor.discs] == pytest.approx([156, 156, 71], abs=0.5)
    node = t.rotor.node_at(t.rotor.discs[0].z)
    Q = unbalance_response(a, np.array([6000.0, 10308.0]))
    assert orbit(Q, node) * 1e6 == pytest.approx([2.15, 35.4], abs=0.05)

    t, a, s = run("Stability map: oil whip")
    assert s.onset == pytest.approx(5466, abs=1)
    assert sum(c.damped for c in s.criticals) == 2 and all(c.zeta > 0.8 for c in s.criticals if c.damped)
    m = modes(a, 3000 * RPM)
    assert m.log_dec[2:4] == pytest.approx([0.193, 0.0632], abs=0.0005)
    m = modes(a, t.rpm * RPM)
    assert m.log_dec.min() == pytest.approx(-0.190, abs=0.0005)

    t, a, s = run("Internal damping")
    assert t.rotor.internal == 1e-4 and t.rotor.bearings[0].cxx == 1e4
    assert s.onset == pytest.approx(4245, abs=1)
    forward = next(c for c in s.criticals if c.forward)
    assert forward.rpm == pytest.approx(2947, abs=1) and 100 * forward.zeta == pytest.approx(0.62, abs=0.005)
    assert s.onset / forward.rpm == pytest.approx(1.44, abs=0.005)
    assert 100 * modes(a, 0.0).zeta[0] == pytest.approx(2.04, abs=0.005)
    bare = dataclasses.replace(t.rotor, internal=0.0)
    assert 100 * modes(assemble(bare), 0.0).zeta[0] == pytest.approx(0.62, abs=0.005)
    double = dataclasses.replace(t.rotor, internal=2e-4)
    assert sweep(assemble(double), t.top_rpm).onset == pytest.approx(3596, abs=1)


def test_a_crossing_is_found_in_a_few_steps_and_keeps_the_bisections_rules():
    """`_crossing` (regula falsi, Illinois) finds a smooth root to its tolerance in a few evaluations; ζ held at 0
    (a free rotor's rigid modes) isn't past for the onset; no mode (NaN) counts as past, as the bisection did."""
    import math

    from vib_tutorial.core.rotor_builder_sweep import CROSSING_TOL, _crossing

    calls = []

    def g(r):
        calls.append(r)
        return math.cos(r / 1000.0) - 0.5  # crosses at 1000 acos(0.5)

    r = _crossing(g, 0.0, 2000.0, g(0.0), g(2000.0))
    assert abs(r - 1000 * math.acos(0.5)) < 10 * CROSSING_TOL * 2000 and len(calls) < 15
    flat = lambda r: 0.0 if r < 160.0 else -1e-3 * (r - 160.0)  # noqa: E731
    assert abs(_crossing(flat, 100.0, 200.0, 0.0, -0.04, zero_past=False) - 160.0) < 1e-6
    gone = lambda r: 1.0 - r / 100.0 if r < 70.0 else math.nan  # noqa: E731
    assert abs(_crossing(gone, 0.0, 90.0, 1.0, math.nan) - 70.0) < 1e-6


def test_a_sweep_solves_the_modes_at_its_speeds_and_a_few_more_for_each_crossing(monkeypatch):
    from vib_tutorial.core import rotor_builder_sweep as rbs
    from vib_tutorial.course.rotor_builder_trials import TRIALS

    t = TRIALS[0]
    a = assemble(t.rotor)
    solved = []
    call = rbs._Speeds.__call__

    def counted(self, omega):
        solved.append(omega)
        return call(self, omega)

    monkeypatch.setattr(rbs._Speeds, "__call__", counted)
    s = rbs.sweep(a, t.top_rpm)
    crossings = len(s.criticals) + (s.onset is not None)
    assert len(solved) <= rbs.N_SPEEDS + 12 * crossings  # bisection took 41 a crossing
