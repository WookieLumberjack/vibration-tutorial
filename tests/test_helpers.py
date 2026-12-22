"""The shared helpers' comparisons (`tests/helpers.py`, #689 item 20)."""

import numpy as np
from helpers import degrees_apart, within_rounding


def test_angles_compare_the_short_way_round():
    assert degrees_apart(359.99, 0.0) < 0.02 and degrees_apart(-0.01, 360.0) < 0.02
    assert degrees_apart(10.0, 190.0) == 180.0 and degrees_apart(90.0, -90.0) == 180.0
    assert np.allclose(degrees_apart([1.0, 359.0], [359.0, 1.0]), [2.0, 2.0])


def test_a_value_is_within_its_quoted_figures_rounding():
    assert within_rounding(7.06, 7.0, 0) and within_rounding(6.5, 7.0, 0) and not within_rounding(7.51, 7.0, 0)
    assert within_rounding(0.695, 0.70, 2) and not within_rounding(0.6949, 0.70, 2)
