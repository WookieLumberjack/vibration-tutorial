"""The numbers `theory/modal_test.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from helpers import within_rounding
from notes_quoting import quoted

from vib_tutorial.core import (
    ChainSystem,
    frf,
    modal_analysis,
)


def test_modal_test_worked_example():
    from vib_tutorial.core import impact_spectrum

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
    from vib_tutorial.core.measurement import Processing
    from vib_tutorial.core.signals import FILTER_RATIO
    from vib_tutorial.view_models.live_modal_test import CLEARANCE, sample_rate

    assert FILTER_RATIO == quoted("modal_test", "2.56") and CLEARANCE == quoted("modal_test", "1.25")
    assert 100 * Processing().exp_end == quoted("modal_test", "5 %")
    result = modal_analysis(chain)
    fs = sample_rate(result)
    assert (CLEARANCE * FILTER_RATIO * 5.982, fs, fs / FILTER_RATIO) == pytest.approx(
        (quoted("modal_test", "19.1"), 20.0, quoted("modal_test", "7.81")), abs=0.05
    )
    T = 4096 / fs
    assert (T, 1000 / T, 5 * T / 60, 5 * T / 30) == pytest.approx(
        (quoted("modal_test", "204.8"), quoted("modal_test", "4.88"), 17, 34), abs=0.5
    )
    assert 1000 / T == pytest.approx(4.88, abs=0.005)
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
    lines = [b * T for b in widths]
    assert lines == pytest.approx([quoted("modal_test", "7.9"), 65, 150, 230], rel=0.025)  # two figures
    assert widths[0] * 1024 / fs == pytest.approx(quoted("modal_test", "2.0"), abs=0.05)
    decay = modes[0].zeta * w[0]
    assert (decay, decay * T) == pytest.approx((quoted("modal_test", "0.121"), quoted("modal_test", "24.7")), abs=5e-3)
    assert math.exp(-decay * T) * 100 < quoted("modal_test", "1 %")  # no leakage
    from vib_tutorial.core.measurement import SETTLE_TOL, settle_time

    assert 100 * SETTLE_TOL == quoted("modal_test", "0.1 %")
    assert settle_time(result) == pytest.approx(math.log(1000) / decay) and math.log(1000) / 0.121 == pytest.approx(
        57, abs=0.5
    )
    tau_w = T / math.log(20)
    dz = 1 / (tau_w * w[0])
    assert (tau_w, dz, 100 * dz / modes[0].zeta) == pytest.approx(
        (quoted("modal_test", "68.4"), quoted("modal_test", "0.0021"), quoted("modal_test", "12 %")), abs=0.5
    )
    assert dz == pytest.approx(0.0021, abs=5e-5)
    # the fourth trial's short block under the exponential window
    short = 256 / fs
    tau_s = short / math.log(20)
    dz_s = 1 / (tau_s * w[0])
    assert (short, tau_s) == pytest.approx((quoted("modal_test", "12.8"), quoted("modal_test", "4.27")), abs=5e-3)
    assert dz_s == pytest.approx(quoted("modal_test", "0.0337"), abs=5e-5)
    assert 100 * dz_s / modes[0].zeta == pytest.approx(quoted("modal_test", "194 %"), abs=0.5)
    pulse = quoted("modal_test", "0.05")  # the hammer's 50 ms
    levels = 20 * np.log10(impact_spectrum(pulse, np.array([d.fd_hz for d in modes])))
    assert levels[3] == pytest.approx(-quoted("modal_test", "0.73"), abs=0.005)
    assert impact_spectrum(pulse, np.array([quoted("modal_test", "1.5") / pulse]))[0] == pytest.approx(
        0.0, abs=1e-12
    )  # its first zero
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


def test_one_damper_at_the_base_complex_against_real_modes():
    """The eighth trial, run live to its averages: complex modes fit (MAC 1, the FRF missed by 0.2 %), mode 3 the most
    complex; real modes miss the FRF by 7 % and read mode 3's shape at a MAC of 0.70."""
    import re
    from dataclasses import replace

    from vib_tutorial.course.modal_test_trials import TRIALS
    from vib_tutorial.view_models import modal_test as v

    state = next(t for t in TRIALS if t.name.startswith("One damper at the base"))
    s = v.resolve(state, state.chain())
    live = v.live(s)
    while not live.done:
        live.advance(50.0)

    def miss(view: v.ModesView) -> float:
        found = re.search(r"misses the measured FRF by ([0-9.]+) %", view.note)
        assert found is not None
        return float(found.group(1))

    fit = v.modes_view(live, s)
    assert [r[7][0] for r in fit.rows] == ["1"] * 4
    assert miss(fit) == quoted("modal_test", "0.2 %")
    mpc = [float(r[8][0]) for r in fit.rows]
    assert max(range(4), key=lambda k: -mpc[k]) == 2 and mpc[2] == quoted("modal_test", "0.2")
    mpd = quoted("modal_test", "28.8")
    assert v.shape_view(fit, 3).title.endswith(f"MPD {mpd}°")
    real = v.modes_view(live, replace(s, real=True))
    # the notes round it; the page's two figures read 7 or 7.1 as a machine's last bits fall (Windows runners differ)
    assert within_rounding(miss(real), quoted("modal_test", "7 %"), 0)
    assert float(real.rows[2][7][0]) == pytest.approx(quoted("modal_test", "0.70"), abs=0.005)
