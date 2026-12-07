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
        frozen_response,
        mass_ratio,
        peak,
        response_band,
        rigid_mass,
        slosh_frequency,
        slosh_mass,
    )

    tank = Tank(1.0, 0.5)
    assert slosh_frequency(tank, 1) == pytest.approx(quoted("fluid_structure", "0.846"), abs=5e-4)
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
    assert float(slosh_mass(tank, 3)) == pytest.approx(quoted("fluid_structure", "9.55"), abs=0.005)
    assert float(slosh_mass(tank, 3)) / 500 == pytest.approx(0.02, abs=0.001)
    assert slosh_frequency(tank, 2) == pytest.approx(1.25, abs=0.005)
    assert float(slosh_mass(tank, 2)) == 0

    structure = Structure(20000, 0.5, 0.01)
    damper = Damper(Tank(2.0, 0.4, 2.0), 1, 0.13)
    assert slosh_frequency(damper.tank, 1) == pytest.approx(quoted("fluid_structure", "0.466"), abs=5e-4)
    assert (damper.liquid, float(damper.masses[0])) == pytest.approx((1600, 1149), abs=0.5)
    assert mass_ratio(structure, damper) == pytest.approx(quoted("fluid_structure", "0.0562"), abs=5e-5)
    f = response_band(structure)
    assert float(np.abs(frozen_response(structure, damper, f)).max()) == pytest.approx(52.0, abs=0.05)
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
    assert (mass_ratio(structure, four), peak(structure, four)) == pytest.approx((0.171, 4.41), abs=5e-3)


def test_fluid_structure_worked_example():
    """The Fluid–structure page's worked example: its defaults (rod, plate, tank, structure) and the damper trial."""
    from vib_tutorial.core import added_mass as am
    from vib_tutorial.core import sloshing as sl
    from vib_tutorial.core.beams_plates import Material, Plate
    from vib_tutorial.gui.fluid_structure import TRIALS, FluidTrial

    t = FluidTrial("", "")
    assert (t.radius, t.density, t.f_dry, t.fluid) == (25.0, 7850.0, 20.0, 1000.0)
    assert t.ratio == quoted("fluid_structure", "1.5")
    assert t.radius / 1e3 == quoted("fluid_structure", "0.025")
    assert t.ratio**2 == pytest.approx(quoted("fluid_structure", "2.25"))
    assert t.fluid / t.density == pytest.approx(quoted("fluid_structure", "0.1274"), abs=5e-5)
    # Fritz's C_a: 1.67 with the pipe at twice the radius, 5.55 at 1.2 times
    assert am.Body(am.Shape.CYLINDER, 0.025, outer=0.05).coefficient == pytest.approx(
        quoted("fluid_structure", "1.67"), abs=0.005
    )
    assert am.Body(
        am.Shape.CYLINDER, 0.025, outer=0.025 * quoted("fluid_structure", "1.2")
    ).coefficient == pytest.approx(5.55, abs=0.005)
    # the rod: 15.41 kg and 1.963 kg a meter, 18.84 Hz
    rod = am.Body(am.Shape.CYLINDER, 0.025, 7850.0)
    assert rod.mass == pytest.approx(quoted("fluid_structure", "15.41"), abs=0.005)
    assert rod.added_mass == pytest.approx(quoted("fluid_structure", "1.963"), abs=0.0005)
    assert am.wet_frequency(20.0, rod.mass, rod.added_mass) == pytest.approx(
        quoted("fluid_structure", "18.84"), abs=0.005
    )
    assert 20 / math.sqrt(1 + 1000 / 7850) == pytest.approx(quoted("fluid_structure", "18.84"), abs=0.005)
    # in a pipe at 1.5R: C_a 2.6, 5.11 kg, 17.33 Hz
    piped = am.Body(am.Shape.CYLINDER, 0.025, 7850.0, outer=0.0375)
    assert piped.coefficient == pytest.approx(quoted("fluid_structure", "2.6"))
    assert piped.added_mass == pytest.approx(quoted("fluid_structure", "5.11"), abs=0.005)
    assert 20 / math.sqrt(1 + 2.6 * 0.1274) == pytest.approx(quoted("fluid_structure", "17.33"), abs=0.005)
    assert am.wet_frequency(20.0, piped.mass, piped.added_mass) == pytest.approx(
        quoted("fluid_structure", "17.33"), abs=0.005
    )
    # the plate: D 519.2, ρh 23.55, (1, 1) at 66.6 Hz; modal 1.413 kg, 11.9 kg of water, β 8.43, 21.7 Hz
    assert (t.plate_rho, t.E, t.sides) == (7850.0, 210.0, 1)
    assert (t.a, t.b, t.thickness / 1e3) == (
        quoted("fluid_structure", "0.6"),
        quoted("fluid_structure", "0.4"),
        quoted("fluid_structure", "0.003"),
    )
    assert 1 - 0.3**2 == pytest.approx(quoted("fluid_structure", "0.91"))
    plate = Plate(0.6, 0.4, 0.003, Material(210e9, 0.3, 7850.0))
    assert plate.rigidity == pytest.approx(quoted("fluid_structure", "519.2"), abs=0.05)
    assert plate.surface_mass == pytest.approx(quoted("fluid_structure", "23.55"))
    assert am.plate_dry_frequency(plate, 1, 1) == pytest.approx(quoted("fluid_structure", "66.6"), abs=0.05)
    assert math.pi / 2 * (1 / 0.6**2 + 1 / 0.4**2) * math.sqrt(519.2 / 23.55) == pytest.approx(
        quoted("fluid_structure", "66.6"), abs=0.05
    )
    assert am.plate_modal_mass(plate) == pytest.approx(quoted("fluid_structure", "1.413"), abs=0.0005)
    assert am.plate_added_mass(plate, 1, 1) == pytest.approx(quoted("fluid_structure", "11.9"), abs=0.05)
    assert am.avmi(plate, 1, 1) == pytest.approx(quoted("fluid_structure", "8.43"), abs=0.005)
    assert 1 + 8.43 == pytest.approx(quoted("fluid_structure", "9.43"))
    assert 66.6 / math.sqrt(9.43) == pytest.approx(quoted("fluid_structure", "21.7"), abs=0.05)
    assert am.avmi(plate, 1, 1, sides=2) == pytest.approx(quoted("fluid_structure", "16.86"), abs=0.005)
    assert 66.6 / math.sqrt(17.86) == pytest.approx(quoted("fluid_structure", "15.8"), abs=0.05)
    # the tank: tanh(π/2) 0.91715, ω² 28.27, 0.846 Hz; m_L 500, m₁ 236.6, m₃ 9.55, m₀ 250
    assert (t.length, t.depth, t.breadth) == (1.0, quoted("fluid_structure", "0.5"), 1.0)
    tank = sl.Tank(1.0, 0.5, 1.0)
    assert math.tanh(math.pi * 0.5) == pytest.approx(quoted("fluid_structure", "0.91715"), abs=0.000005)
    assert sl.G == pytest.approx(quoted("fluid_structure", "9.81"))
    assert math.sqrt(28.27) == pytest.approx(quoted("fluid_structure", "5.317"), abs=5e-4)
    assert 9.81 * math.pi * 0.91715 == pytest.approx(quoted("fluid_structure", "28.27"), abs=0.005)
    assert math.sqrt(28.27) / (2 * math.pi) == pytest.approx(quoted("fluid_structure", "0.846"), abs=0.0005)
    assert sl.slosh_frequency(tank, 1) == pytest.approx(quoted("fluid_structure", "0.846"), abs=0.0005)
    assert tank.liquid_mass == pytest.approx(500.0)
    assert 500 * 8 * 0.91715 / (math.pi**3 * 0.5) == pytest.approx(quoted("fluid_structure", "236.6"), abs=0.05)
    assert float(sl.slosh_mass(tank, 1)) == pytest.approx(quoted("fluid_structure", "236.6"), abs=0.05)
    assert float(sl.slosh_mass(tank, 3)) == pytest.approx(quoted("fluid_structure", "9.55"), abs=0.005)
    assert sl.rigid_mass(tank) == pytest.approx(250.0, abs=0.5)
    # as a damper on the default structure: μ 0.0117, f′ 0.497, Den Hartog 0.491 Hz; peak 50.0 → 47.7
    assert (t.structure_mass, t.structure_f) == (20.0, 0.5)
    assert (t.structure_zeta, t.damper_zeta) == (
        quoted("fluid_structure", "1 %"),
        quoted("fluid_structure", "13 %"),
    )  # %
    structure = sl.Structure(20000.0, 0.5, 0.01)
    damper = sl.Damper(tank, 1, 0.13)
    assert sl.mass_ratio(structure, damper) == pytest.approx(quoted("fluid_structure", "0.0117"), abs=0.00005)
    assert 236.6 / (20000 + 500 - 236.6) == pytest.approx(quoted("fluid_structure", "0.0117"), abs=0.00005)
    assert 0.5 * math.sqrt(20000 / 20263) == pytest.approx(quoted("fluid_structure", "0.497"), abs=0.0005)
    assert sl.loaded_frequency(structure, damper) == pytest.approx(quoted("fluid_structure", "0.497"), abs=0.0005)
    assert 1 + 0.0117 == pytest.approx(quoted("fluid_structure", "1.0117"))
    assert 0.497 / 1.0117 == pytest.approx(quoted("fluid_structure", "0.491"), abs=0.0005)
    assert sl.peak(structure, None) == pytest.approx(quoted("fluid_structure", "50.0"), abs=0.05)
    assert sl.peak(structure, damper) == pytest.approx(quoted("fluid_structure", "47.7"), abs=0.05)
    # tuned: the trial's 2 × 2 m tank at 0.4 m
    trial = next(tr for tr in TRIALS if tr.name == "A tuned liquid damper")
    assert (trial.length, trial.depth, trial.breadth) == (2.0, 0.4, 2.0)
    assert trial.depth / trial.length == pytest.approx(quoted("fluid_structure", "0.2"))  # κ₁h = (π/L)h = 0.2π
    big = sl.Tank(2.0, 0.4, 2.0)
    assert big.liquid_mass == pytest.approx(1600.0)
    assert math.tanh(0.2 * math.pi) == pytest.approx(quoted("fluid_structure", "0.5569"), abs=0.00005)
    assert math.sqrt(9.81 * math.pi / 2 * 0.5569) / (2 * math.pi) == pytest.approx(
        quoted("fluid_structure", "0.466"), abs=0.0005
    )
    assert 1600 * 8 * 0.5569 / (math.pi**3 * 0.2) == pytest.approx(1149, abs=0.5)
    assert float(sl.slosh_mass(big, 1)) == pytest.approx(1149, abs=0.5)
    tuned = sl.Damper(big, 1, 0.13)
    assert 1149 / 20451 == pytest.approx(quoted("fluid_structure", "0.0562"), abs=0.00005)
    assert sl.mass_ratio(structure, tuned) == pytest.approx(quoted("fluid_structure", "0.0562"), abs=0.00005)
    assert 0.5 * math.sqrt(20000 / 20451) == pytest.approx(quoted("fluid_structure", "0.4945"), abs=0.00005)
    assert 0.4945 / 1.0562 == pytest.approx(quoted("fluid_structure", "0.468"), abs=0.0005)
    ratio, zd, top = sl.den_hartog(0.0562)
    assert ratio == pytest.approx(1 / quoted("fluid_structure", "1.0562"))
    assert 100 * zd == pytest.approx(quoted("fluid_structure", "13.4 %"), abs=0.05)
    assert top == pytest.approx(quoted("fluid_structure", "6.05"), abs=0.005)
    assert sl.peak(structure, tuned) == pytest.approx(quoted("fluid_structure", "5.58"), abs=0.005)
