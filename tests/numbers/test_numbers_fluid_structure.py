"""The numbers `theory/fluid_structure.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted
from scipy.signal import find_peaks


def test_fluid_structure_trials():
    from vib_tutorial.core.added_mass import (
        AIR,
        Body,
        Shape,
        avmi,
        plate_added_mass,
        plate_dry_frequency,
        plate_modal_mass,
        wet_frequency,
    )
    from vib_tutorial.core.beams_plates import Plate

    def wet(b):
        return wet_frequency(20.0, b.mass, b.added_mass)

    sphere = Body(Shape.SPHERE, 0.1)
    assert (sphere.added_mass, sphere.mass, wet(sphere)) == pytest.approx((2.09, 32.9, 19.4), rel=0.0025)
    rod = Body(Shape.CYLINDER, 0.025)
    assert (rod.added_mass, wet(rod)) == pytest.approx((1.96, 18.8), rel=0.0025)
    light = Body(Shape.CYLINDER, 0.025, 500.0)
    assert light.added_mass / light.mass == pytest.approx(2.0)
    assert wet(light) / 20 == pytest.approx(0.577, abs=0.0005)
    assert wet(light) == pytest.approx(11.5, abs=0.05)
    air = Body(Shape.CYLINDER, 0.025, fluid=AIR)
    assert air.added_mass == pytest.approx(0.00238, abs=5e-6)
    assert air.mass / air.added_mass == pytest.approx(6500, rel=0.01)
    assert 1 - wet(air) / 20 < 1e-4
    pipe = Body(Shape.CYLINDER, 0.025, outer=0.03)
    assert (pipe.coefficient, pipe.added_mass, wet(pipe)) == pytest.approx(
        (quoted("fluid_structure", "5.55"), 10.9, 15.3), rel=0.0025
    )
    tight = Body(Shape.CYLINDER, 0.025, outer=0.025 * 1.05)
    assert (tight.coefficient, tight.added_mass / tight.mass, wet(tight)) == pytest.approx((20.5, 2.6, 10.5), abs=0.05)
    r = 1.05  # the speed beside the rod: |A + B/R²| = C_a
    assert (r**2 + 1) / (r**2 - 1) == pytest.approx(20.5, abs=0.05)

    plate = Plate()
    assert plate_added_mass(plate, 1, 1) == pytest.approx(quoted("fluid_structure", "11.9"), abs=0.05)
    assert plate_modal_mass(plate) == pytest.approx(1.41, abs=0.005)
    beta = avmi(plate, 1, 1)
    f11 = plate_dry_frequency(plate, 1, 1)
    assert (beta, f11, f11 / math.sqrt(1 + beta)) == pytest.approx(
        (quoted("fluid_structure", "8.43"), quoted("fluid_structure", "66.6"), quoted("fluid_structure", "21.7")),
        rel=0.0025,
    )
    beta32 = avmi(plate, 3, 2)
    f32 = plate_dry_frequency(plate, 3, 2)
    assert (beta32, f32, f32 / math.sqrt(1 + beta32)) == pytest.approx((2.18, 369, 207), abs=0.5)
    assert beta32 == pytest.approx(2.18, abs=0.005)
    thick = Plate(thickness=0.010)
    assert plate_modal_mass(thick) / plate_modal_mass(plate) == pytest.approx(3.33, abs=0.005)
    bt, ft = avmi(thick, 1, 1), plate_dry_frequency(thick, 1, 1)
    assert (bt, ft, ft / math.sqrt(1 + bt)) == pytest.approx((2.53, 222, 118), abs=0.5)
    assert bt == pytest.approx(2.53, abs=0.005)
    assert 1 / math.sqrt(1 + bt) == pytest.approx(0.53, abs=0.005)


def test_sloshing_trials():
    from vib_tutorial.core.sloshing import (
        Damper,
        G,
        Structure,
        Tank,
        damper_response,
        mass_ratio,
        peak,
        peak_against_depth,
        response_band,
        rigid_mass,
        slosh_frequency,
        slosh_mass,
    )

    tank = Tank(1.0, 0.5)
    assert slosh_frequency(tank, 1) == pytest.approx(0.846, abs=5e-4)
    assert (float(slosh_mass(tank, 1)), rigid_mass(tank)) == pytest.approx((237, 250), abs=0.5)
    assert tank.liquid_mass == 500
    shallow = Tank(1.0, 0.05)
    assert (slosh_frequency(shallow, 1), math.sqrt(G * 0.05) / 2) == pytest.approx((0.349, 0.350), abs=5e-4)
    assert float(slosh_mass(shallow, 1)) == pytest.approx(40.2, abs=0.05)
    assert rigid_mass(shallow) == pytest.approx(2.71, abs=0.005)
    deep = Tank(1.0, 2.0)
    assert slosh_frequency(deep, 1) == pytest.approx(0.884, abs=5e-4)
    assert math.sqrt(G * math.pi) / (2 * math.pi) == pytest.approx(0.884, abs=5e-4)
    assert 1 / math.pi == pytest.approx(0.32, abs=0.005)
    assert float(slosh_mass(deep, 1)) == pytest.approx(258, abs=0.5)
    assert float(slosh_mass(deep, 1)) / deep.liquid_mass == pytest.approx(0.13, abs=0.005)
    assert rigid_mass(deep) == pytest.approx(1729, abs=0.5)
    assert slosh_frequency(tank, 3) == pytest.approx(1.53, abs=0.005)
    assert float(slosh_mass(tank, 3)) == pytest.approx(9.55, abs=0.005)
    assert float(slosh_mass(tank, 3)) / 500 == pytest.approx(0.02, abs=0.001)
    assert slosh_frequency(tank, 2) == pytest.approx(1.25, abs=0.005)
    assert float(slosh_mass(tank, 2)) == 0

    structure = Structure(20000, 0.5, 0.01)
    damper = Damper(Tank(2.0, 0.4, 2.0), 1, 0.13)
    assert slosh_frequency(damper.tank, 1) == pytest.approx(quoted("fluid_structure", "0.466"), abs=5e-4)
    assert (damper.liquid, float(damper.masses[0])) == pytest.approx((1600, 1149), abs=0.5)
    assert mass_ratio(structure, damper) == pytest.approx(quoted("fluid_structure", "0.0562"), abs=5e-5)
    f = response_band(structure)
    assert peak(structure, damper) == pytest.approx(quoted("fluid_structure", "5.58"), abs=0.005)
    bare = Damper(Tank(2.0, 0.4, 2.0), 1, 0.005)
    r = np.abs(damper_response(structure, bare, f))
    tops, _ = find_peaks(r)
    assert f[tops] == pytest.approx([0.426, 0.540], abs=5e-4)
    assert r[tops] == pytest.approx([34.5, 32.8], abs=0.05)
    mistuned = Damper(Tank(2.0, 0.25, 2.0), 1, 0.13)
    assert slosh_frequency(mistuned.tank, 1) == pytest.approx(0.382, abs=5e-4)
    assert peak(structure, mistuned) == pytest.approx(18.2, abs=0.05)
    four = Damper(Tank(2.0, 0.3, 2.0), 4, 0.13)
    assert four.liquid == pytest.approx(4800)
    assert (mass_ratio(structure, four), peak(structure, four)) == pytest.approx(
        (quoted("fluid_structure", "0.171"), quoted("fluid_structure", "4.41")), abs=5e-3
    )
    assert four.tank.depth == quoted("fluid_structure", "0.3")
    # Den Hartog's damping for so large a μ, and the peak at it (#1073 ACCC-1)
    mu = mass_ratio(structure, four)
    best = math.sqrt(3 * mu / (8 * (1 + mu) ** 3))
    assert 100 * best == pytest.approx(quoted("fluid_structure", "20 %"), abs=0.5)
    assert 100 * four.zeta == quoted("fluid_structure", "13 %")
    harder = Damper(Tank(2.0, 0.3, 2.0), 4, 0.20)
    assert peak(structure, harder) == pytest.approx(quoted("fluid_structure", "3.46"), abs=5e-3)
    assert math.sqrt(1 + 2 / mu) == pytest.approx(quoted("fluid_structure", "3.56"), abs=5e-3)
    # the page's tank's odd modes: 1149, 73.0 and 16.5 kg
    page = Tank(2.0, 0.4, 2.0)
    assert float(slosh_mass(page, 1)) == pytest.approx(1149, abs=0.5)
    assert [float(slosh_mass(page, n)) for n in (3, 5)] == pytest.approx(
        [quoted("fluid_structure", "73.0"), quoted("fluid_structure", "16.5")], abs=0.05
    )
    # the depth tunes it: the peak lowest near 0.4 m
    depths = np.linspace(0.1, 1.2, 111)
    peaks = peak_against_depth(structure, damper, depths)
    assert depths[np.argmin(peaks)] == pytest.approx(quoted("fluid_structure", "0.4"), abs=0.01)


def test_fluid_structure_plates():
    """The notes' plate (the page has none): a 600 × 400 × 3 mm steel panel, and Lamb's clamped disk."""
    from vib_tutorial.core import added_mass as am
    from vib_tutorial.core.beams_plates import Material, Plate

    plate = Plate(0.6, 0.4, 0.003, Material(210e9, 0.3, 7850.0))
    assert am.plate_dry_frequency(plate, 1, 1) == pytest.approx(quoted("fluid_structure", "66.6"), abs=0.05)
    assert am.plate_modal_mass(plate) == pytest.approx(quoted("fluid_structure", "1.413"), abs=0.0005)
    assert am.plate_added_mass(plate, 1, 1) == pytest.approx(quoted("fluid_structure", "11.9"), abs=0.05)
    assert am.avmi(plate, 1, 1) == pytest.approx(quoted("fluid_structure", "8.43"), abs=0.005)
    assert 1 + 8.43 == pytest.approx(quoted("fluid_structure", "9.43"))
    assert 66.6 / math.sqrt(9.43) == pytest.approx(quoted("fluid_structure", "21.7"), abs=0.05)
    assert am.avmi(plate, 1, 1, sides=2) == pytest.approx(quoted("fluid_structure", "16.86"), abs=0.005)
    assert 66.6 / math.sqrt(17.86) == pytest.approx(quoted("fluid_structure", "15.8"), abs=0.05)
    # Lamb: w = (1 − r²/a²)² on a baffled disk. Its transform is 16πa² J₃(κa)/(κa)³, so the fluid's kinetic
    # energy over the plate's, ρ_p h πa²/5, is (ρ_f/ρ_p)(a/h) 640 ∫ J₃(x)²/x⁶ dx, the integral by Weber and
    # Schafheitlin's Γ(λ)Γ(ν + (1 − λ)/2)/(2^λ Γ((1 + λ)/2)² Γ(ν + (1 + λ)/2)), ν = 3 and λ = 6.
    lam, nu = 6, 3
    integral = (
        math.gamma(lam)
        * math.gamma(nu + (1 - lam) / 2)
        / (2**lam * math.gamma((1 + lam) / 2) ** 2 * math.gamma(nu + (1 + lam) / 2))
    )
    assert 640 * integral == pytest.approx(quoted("fluid_structure", "0.669"), abs=5e-4)


def test_fluid_structure_worked_example():
    """The Fluid–structure notes' worked example, on the page's defaults, against its readouts."""
    import sys
    from pathlib import Path

    from vib_tutorial.core import sloshing as sl
    from vib_tutorial.view_models import fluid as v
    from vib_tutorial.view_models.fluid import FluidTrial

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from test_fluid_view import run

    t = FluidTrial("", "")  # the page's defaults
    assert (t.density, 1000 * v.RADIUS, t.stiffness, t.damping) == (7850.0, 50.0, 1e4, 5.0)
    assert v.RADIUS == quoted("fluid_structure", "0.05")
    p = t.params()
    m = 7850 * math.pi * 0.05**2
    assert m == pytest.approx(quoted("fluid_structure", "61.65"), abs=0.005)
    assert p.dry_hz == pytest.approx(quoted("fluid_structure", "2.027"), abs=5e-4)
    assert math.sqrt(1e4 / 61.65) / (2 * math.pi) == pytest.approx(2.027, abs=5e-4)
    ma = 1000 * math.pi * 0.05**2
    assert ma == pytest.approx(quoted("fluid_structure", "7.854"), abs=5e-4)
    assert m + ma == pytest.approx(quoted("fluid_structure", "69.51"), abs=0.005)
    assert p.wet_hz == pytest.approx(quoted("fluid_structure", "1.909"), abs=5e-4)
    assert 2.027 / math.sqrt(1 + 1000 / 7850) == pytest.approx(1.909, abs=5e-4)
    zeta = 5 / (2 * math.sqrt(1e4 * 69.51))
    assert 100 * zeta == pytest.approx(quoted("fluid_structure", "0.300 %"), abs=5e-4)
    live, point = run(FluidTrial("", "", pluck_mm=20.0))
    text = v.readout(t, live.t, False, True, point)
    for shown in ("1.91 Hz", "69.5 kg", "7.85 kg", "C<sub>a</sub> = 1."):
        assert shown in text
    assert (point.natural_hz, m + point.added, point.added) == pytest.approx(
        (quoted("fluid_structure", "1.91"), quoted("fluid_structure", "69.5"), quoted("fluid_structure", "7.85")),
        abs=0.05,
    )
    # in the pipe: 1.2 R, a 10 mm gap
    assert t.ratio == quoted("fluid_structure", "1.2")
    assert 1.2**2 == pytest.approx(quoted("fluid_structure", "1.44"))
    walled = FluidTrial("", "", walled=True, pluck_mm=5.0)
    q = walled.params()
    assert q.coefficient == pytest.approx(quoted("fluid_structure", "5.545"), abs=5e-4)
    assert q.coefficient * ma == pytest.approx(quoted("fluid_structure", "43.55"), abs=0.005)
    assert m + 43.55 == pytest.approx(quoted("fluid_structure", "105.2"), abs=0.05)
    assert q.wet_hz == pytest.approx(quoted("fluid_structure", "1.552"), abs=5e-4)
    live, point = run(walled)
    text = v.readout(walled, live.t, False, True, point)
    for shown in ("1.55 Hz", "105 kg", "43.6 kg", "C<sub>a</sub> = 5.545."):
        assert shown in text
    assert (point.natural_hz, point.added) == pytest.approx(
        (quoted("fluid_structure", "1.55"), quoted("fluid_structure", "43.6")), abs=0.05
    )
    # the tank: 2 m by 2 m at 0.4 m
    assert (t.length, t.depth) == (2.0, 0.4)
    assert t.depth / t.length == pytest.approx(quoted("fluid_structure", "0.2"))  # κ₁d = 0.2π
    assert math.tanh(0.2 * math.pi) == pytest.approx(quoted("fluid_structure", "0.5569"), abs=5e-5)
    assert sl.G == pytest.approx(quoted("fluid_structure", "9.81"))
    assert math.sqrt(9.81 * math.pi / 2 * 0.5569) / (2 * math.pi) == pytest.approx(
        quoted("fluid_structure", "0.466"), abs=5e-4
    )
    held = FluidTrial("", "", body=v.TANK_HELD, tap_mm=20.0)
    live, point = run(held)
    assert v.readout(held, live.t, False, True, point).endswith("It sloshed at 0.466 Hz.")
    big = sl.Tank(2.0, 0.4, 2.0)
    assert big.liquid_mass == pytest.approx(1600.0)
    assert 1600 * 8 * 0.5569 / (math.pi**3 * 0.2) == pytest.approx(1149, abs=0.5)
    assert float(sl.slosh_mass(big, 1)) == pytest.approx(1149, abs=0.5)
    # on the structure: 20 t at 0.5 Hz, 1 %, the screens at 13 %
    assert (t.structure_mass, t.structure_hz, t.screens, 100 * v.STRUCTURE_ZETA) == (
        20.0,
        quoted("fluid_structure", "0.5"),
        quoted("fluid_structure", "13 %"),
        quoted("fluid_structure", "1 %"),
    )
    structure = sl.Structure(20000.0, 0.5, 0.01)
    tuned = sl.Damper(big, 1, 0.13)
    assert 1149 / 20451 == pytest.approx(quoted("fluid_structure", "0.0562"), abs=5e-5)
    assert sl.mass_ratio(structure, tuned) == pytest.approx(quoted("fluid_structure", "0.0562"), abs=5e-5)
    assert 0.5 * math.sqrt(20000 / 20451) == pytest.approx(quoted("fluid_structure", "0.4945"), abs=5e-5)
    assert 0.4945 / 1.0562 == pytest.approx(quoted("fluid_structure", "0.468"), abs=5e-4)
    ratio, zd, top = sl.den_hartog(0.0562)
    assert ratio == pytest.approx(1 / quoted("fluid_structure", "1.0562"))
    assert 100 * zd == pytest.approx(quoted("fluid_structure", "13.4 %"), abs=0.05)
    assert top == pytest.approx(quoted("fluid_structure", "6.05"), abs=0.005)
    assert sl.peak(structure, tuned) == pytest.approx(quoted("fluid_structure", "5.58"), abs=0.005)
    assert sl.peak(structure, None) == pytest.approx(quoted("fluid_structure", "50.0"), abs=0.05)
    from vib_tutorial.course.fluid_trials import TRIALS

    trial = next(tr for tr in TRIALS if tr.name == "A tuned liquid damper")
    assert "4.88" in trial.note  # its run is checked in tests/test_fluid_view.py
    assert quoted("fluid_structure", "4.88")
    # Fritz's C_a: 1.67 with the pipe at twice the radius, 5.55 at 1.2 times
    assert (4 + 1) / (4 - 1) == pytest.approx(quoted("fluid_structure", "1.67"), abs=0.005)
    assert (1.44 + 1) / (1.44 - 1) == pytest.approx(quoted("fluid_structure", "5.55"), abs=0.005)
    # a bare tank's water damps itself at about 0.5 %, as the damper spec's setup has it
    from vib_tutorial.course.fluid_trials import PROBLEMS

    spec = next(pr for pr in PROBLEMS if pr.key == "damper-spec")
    question = spec.make(np.random.default_rng(0))
    assert question.setup["screens"] == quoted("fluid_structure", "0.5 %")
