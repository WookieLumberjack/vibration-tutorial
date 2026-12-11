"""The numbers `theory/oma.html` quotes, worked out again on the page's own defaults (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call). What the
page's first record finds (EFDD's and SSI's modes, the machines' kurtosis) is tied in `tests/test_oma_view.py`,
on the record itself."""

import math

import numpy as np
import pytest
from notes_quoting import quoted

from vib_tutorial.core import ChainSystem, modal_analysis
from vib_tutorial.core.measurement import settle_time
from vib_tutorial.view_models import oma as v


def test_oma_worked_example():
    from vib_tutorial.core.oma import HARMONIC_ZETA, MAC_MIN

    chain = ChainSystem.uniform(4)
    result = modal_analysis(chain)
    f1, z1 = result.modes[0].fn_hz, result.modes[0].zeta_modal
    shown = [quoted("oma", "1.105"), quoted("oma", "3.183"), quoted("oma", "4.877"), quoted("oma", "5.982")]
    assert [m.fn_hz for m in result.modes] == pytest.approx(shown, abs=5e-4)
    shown = [quoted("oma", "1.74"), quoted("oma", "5.00"), quoted("oma", "7.66"), quoted("oma", "9.40 %")]
    assert [100 * m.zeta_modal for m in result.modes] == pytest.approx(shown, abs=5e-3)
    assert 100 * z1 == pytest.approx(quoted("oma", "1.74 %"), abs=5e-3)
    assert MAC_MIN == quoted("oma", "0.8") and 100 * HARMONIC_ZETA == quoted("oma", "1 %")
    s = v.resolve(v.OmaState("", ""), chain)
    assert s.noise == quoted("oma", "2 %") and (s.block, s.duration, s.speed) == (4096, 3600.0, 100.0)
    live = v.live(s)
    # the sample rate and the lines
    fs = live.fs
    assert (quoted("oma", "1.25") * quoted("oma", "2.56") * 5.982, fs) == pytest.approx(
        (quoted("oma", "19.1"), 20.0), abs=0.05
    )
    assert 1000 * fs / s.block == pytest.approx(quoted("oma", "4.88"), abs=5e-3)
    assert 2 * z1 * f1 == pytest.approx(quoted("oma", "0.0384"), abs=5e-5)
    assert live.lines_across()[0] == pytest.approx(quoted("oma", "7.9"), abs=0.05)
    assert v.lines_text(live) == "7.9, 65, 150, 230"
    assert 2 * z1 * f1 * 2048 / fs < 4  # a block half as long would leave mode 1 under four lines
    # settling
    decay = z1 * result.modes[0].omega_n
    assert (z1, result.modes[0].omega_n, decay) == pytest.approx(
        (quoted("oma", "0.0174"), quoted("oma", "6.95"), quoted("oma", "0.121")), abs=5e-3
    )
    assert settle_time(result) == pytest.approx(math.log(1000) / decay) and round(math.log(1000) / 0.121) == 57
    # the record
    assert (round(3600 * 1.105), round(3600 * fs)) == (3978, 72_000)
    assert (72_000 - 4096) / 2048 + 1 == pytest.approx(quoted("oma", "34.2"), abs=0.05)
    assert live.blocks_wanted() == 34 and 100 / math.sqrt(34) == pytest.approx(quoted("oma", "17 %"), abs=0.5)
    assert s.duration / s.speed == 36
    # SSI's size
    rows, order = v.ssi_settings(live)
    assert (2 * fs / f1, rows, 2 * rows - 1) == pytest.approx((quoted("oma", "36.2"), 36, 71), abs=0.05)
    assert (2 * rows - 1) / fs == pytest.approx(quoted("oma", "3.55"), abs=5e-3)
    assert (4 * rows, 2 * 4, order) == (144, 8, 60)
    # a short record
    assert (12_000 - 4096) / 2048 + 1 == pytest.approx(quoted("oma", "4.9"), abs=0.05)
    assert 100 / math.sqrt(4) == quoted("oma", "50 %")
    # the machines
    f2 = result.modes[1].fn_hz
    assert ((f1 + f2) / 2, (1 + quoted("oma", "2 %") / 100) * f2) == pytest.approx(
        (quoted("oma", "2.144"), quoted("oma", "3.247")), abs=5e-4
    )
    t = np.linspace(0, 2 * math.pi, 100001)
    assert np.mean(np.sin(t) ** 4) / np.mean(np.sin(t) ** 2) ** 2 == pytest.approx(quoted("oma", "1.5"), abs=1e-3)
    # scaling by 0.1 kg on m4
    heavier = modal_analysis(ChainSystem(np.array([1, 1, 1, 1.1]), chain.stiffness, chain.damping, chain.friction))
    g0, g1 = f1, heavier.modes[0].fn_hz
    assert (g0, g1, 100 * (g1 / g0 - 1)) == pytest.approx(
        (quoted("oma", "1.1055"), quoted("oma", "1.0823"), -quoted("oma", "2.1 %")), abs=5e-3
    )
    added = quoted("oma", "0.1")  # kg on m4
    assert (1.1055**2 - 1.0823**2) / (1.0823**2 * added) == pytest.approx(quoted("oma", "0.433"), abs=5e-4)
    psi = np.abs(result.modes[0].shape)
    assert psi[3] == 1.0 and 1 / float(np.sum(psi**2)) == pytest.approx(quoted("oma", "0.431"), abs=5e-4)
    alpha2 = (g0**2 - g1**2) / (g1**2 * 0.1)
    assert 100 * (alpha2 * float(np.sum(psi**2)) - 1) == pytest.approx(quoted("oma", "0.6 %"), abs=0.05)
    shape4 = np.abs(result.modes[3].shape)
    h4, k4 = result.modes[3].fn_hz, heavier.modes[3].fn_hz
    a4 = (h4**2 - k4**2) / (k4**2 * 0.1 * shape4[3] ** 2)
    assert shape4[3] == pytest.approx(quoted("oma", "0.347"), abs=5e-4)
    assert 100 * (1 - k4 / h4) == pytest.approx(quoted("oma", "0.23 %"), abs=5e-3)
    assert 100 * (1 - a4 * float(np.sum(shape4**2))) == pytest.approx(quoted("oma", "13 %"), abs=0.5)
    assert sorted(psi) == pytest.approx([0.347, quoted("oma", "0.653"), quoted("oma", "0.879"), 1.0], abs=5e-4)
