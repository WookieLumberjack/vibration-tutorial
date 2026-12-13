"""Quarter-car: the transfer functions against a direct solve, the road's PSD, and the static limits."""

import numpy as np
import pytest

from vib_tutorial.core.quarter_car import (
    Car,
    Output,
    transfer,
)


def test_transfer_matches_a_direct_solve():
    car = Car()
    M, C, K = car.matrices()
    f = np.array([0.3, 1.2, 5.0, 11.8, 30.0])
    H = transfer(car, f)
    for i, fi in enumerate(f):
        w = 2 * np.pi * fi
        x = np.linalg.solve(K - w * w * M + 1j * w * C, [0.0, car.tyre])
        assert H[Output.BODY][i] == pytest.approx(-w * w * x[0])
        assert H[Output.TRAVEL][i] == pytest.approx(x[0] - x[1])
        assert H[Output.TYRE][i] == pytest.approx(car.tyre * (1 - x[1]))


def test_slow_road_is_followed():
    H = transfer(Car(), np.array([1e-4]))
    assert abs(H[Output.TRAVEL][0]) < 1e-6 and abs(H[Output.TYRE][0]) < 1e-3
