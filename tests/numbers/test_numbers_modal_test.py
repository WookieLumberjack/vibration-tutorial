"""The numbers `theory/modal_test.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted

from vib_tutorial.core import (
    ChainSystem,
    frf,
    modal_analysis,
)


def test_modal_test_worked_example():
    from vib_tutorial.core import impact_spectrum
    from vib_tutorial.core.measurement import suggested_fs

    chain = ChainSystem.uniform(4)  # 1 kg, 400 N/m, 2 N·s/m
    modes = [m.damped for m in modal_analysis(chain).modes]
    w = np.array([40 * math.sin(math.radians(a)) for a in (10, 30, 50, 70)])
    assert w == pytest.approx(
        [
            quoted("modal_test", "6.95"),
            quoted("modal_test", "20.0"),
            quoted("modal_test", "30.6"),
            quoted("modal_test", "37.6"),
        ],
        abs=0.05,
    )
    fn = np.array([d.fn_hz for d in modes])
    assert fn == pytest.approx(w / (2 * math.pi))
    assert fn == pytest.approx(
        [
            quoted("modal_test", "1.105"),
            quoted("modal_test", "3.183"),
            quoted("modal_test", "4.877"),
            quoted("modal_test", "5.982"),
        ],
        abs=5e-4,
    )
    zeta = np.array([d.zeta for d in modes])
    assert zeta == pytest.approx(w / 400)
    assert zeta == pytest.approx(
        [
            quoted("modal_test", "0.0174"),
            quoted("modal_test", "0.0500"),
            quoted("modal_test", "0.0766"),
            quoted("modal_test", "0.0940"),
        ],
        abs=5e-5,
    )
    assert [d.fd_hz for d in modes] == pytest.approx(
        [
            quoted("modal_test", "1.105"),
            quoted("modal_test", "3.179"),
            quoted("modal_test", "4.862"),
            quoted("modal_test", "5.956"),
        ],
        abs=5e-4,
    )
    from vib_tutorial.core.measurement import AA_CUTOFF, Processing

    assert 100 * AA_CUTOFF == quoted("modal_test", "80 %")
    assert AA_CUTOFF == quoted("modal_test", "0.8")
    assert 2 / AA_CUTOFF == quoted("modal_test", "2.5")  # fs = 2.5 f_max
    assert 100 / quoted("modal_test", "2.56") * 2 == pytest.approx(
        quoted("modal_test", "78 %"), abs=0.5
    )  # the analyzers' 2.56
    assert 100 * Processing().exp_end == quoted("modal_test", "5 %")
    fs = suggested_fs(modal_analysis(chain))
    assert fs >= quoted("modal_test", "1.25") * 5.956 * 2 / 0.8
    assert (1.25 * 5.956 * 2 / 0.8, fs, fs / 2, 0.8 * fs / 2) == pytest.approx(
        (quoted("modal_test", "18.6"), 19.0, quoted("modal_test", "9.5"), quoted("modal_test", "7.6")), abs=0.05
    )
    T = 1024 / fs
    assert (T, 1 / T, 10 * T / 60) == pytest.approx(
        (quoted("modal_test", "53.9"), quoted("modal_test", "0.0186"), 9.0), abs=0.05
    )
    widths = [2 * d.zeta * d.fn_hz for d in modes]
    assert widths == pytest.approx(
        [
            quoted("modal_test", "0.0384"),
            quoted("modal_test", "0.318"),
            quoted("modal_test", "0.747"),
            quoted("modal_test", "1.12"),
        ],
        rel=4e-3,
    )
    assert [b * T for b in widths] == pytest.approx(
        [
            quoted("modal_test", "2.07"),
            quoted("modal_test", "17.2"),
            quoted("modal_test", "40.3"),
            quoted("modal_test", "60.6"),
        ],
        rel=3e-3,
    )
    assert widths[0] * 2048 / fs == pytest.approx(quoted("modal_test", "4.1"), abs=0.05)
    decay = modes[0].zeta * w[0]
    assert math.exp(-decay * T) * 100 < quoted("modal_test", "1 %")  # no leakage
    assert (decay, decay * T, math.exp(-decay * T) * 100) == pytest.approx(
        (quoted("modal_test", "0.121"), quoted("modal_test", "6.50"), quoted("modal_test", "0.15 %")), abs=5e-3
    )
    tau_w = T / math.log(20)
    assert (tau_w, 1 / (tau_w * w[0])) == pytest.approx(
        (quoted("modal_test", "18.0"), quoted("modal_test", "0.0080")), abs=0.05
    )
    assert 1 / (tau_w * w[0]) == pytest.approx(quoted("modal_test", "0.0080"), abs=5e-5)
    pulse = quoted("modal_test", "0.05")  # the hammer's 50 ms
    levels = 20 * np.log10(impact_spectrum(pulse, np.array([d.fd_hz for d in modes])))
    assert levels[3] == pytest.approx(-quoted("modal_test", "0.73"), abs=0.005)
    assert [round(v) + 0 for v in levels] == [0, 0, 0, -1]
    assert impact_spectrum(pulse, np.array([quoted("modal_test", "1.5") / pulse]))[0] == pytest.approx(
        0.0, abs=1e-12
    )  # its first zero
    result = modal_analysis(chain)
    assert np.abs(result.modes[1].shape) == pytest.approx([1, 1, 0, 1], abs=1e-9)
    assert min(abs(m.shape[3]) for m in result.modes) > 0.3  # every mode moves at m4
    shape = np.array([quoted("modal_test", "0.347"), quoted("modal_test", "0.653"), quoted("modal_test", "0.879"), 1.0])
    assert np.abs(result.modes[0].shape) == pytest.approx(shape, abs=5e-4)
    phi2 = 1 / float(np.sum(shape**2))
    assert (phi2, phi2 / (2 * 0.0174)) == pytest.approx(
        (quoted("modal_test", "0.431"), quoted("modal_test", "12.4")), abs=0.05
    )
    assert 2 * 0.0174 == pytest.approx(quoted("modal_test", "0.0347"), abs=5e-4)
    assert 0.431 / 0.0347 == pytest.approx(quoted("modal_test", "12.4"), abs=0.05)
    accel = abs(-((2 * math.pi * modes[0].fn_hz) ** 2) * frf(chain, np.array([modes[0].fn_hz]), 3)[0, 3])
    assert accel == pytest.approx(quoted("modal_test", "12.4"), abs=0.05)
    armature = quoted("modal_test", "0.1")
    assert armature * accel == pytest.approx(quoted("modal_test", "1.24"), abs=0.005)
    assert 100 * (1 - abs(1 / (1 + 1.24j))) == pytest.approx(quoted("modal_test", "37 %"), abs=0.5)
    assert (abs(1 / (1 + 1.24j)), abs(1 / (1 + armature * accel * 1j))) == pytest.approx(
        (quoted("modal_test", "0.63"), quoted("modal_test", "0.63")), abs=5e-3
    )
