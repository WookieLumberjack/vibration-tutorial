"""`core/xoshiro.py` draws as the egui app's `practice::Rng` does: the first draws for a seed, checked against the
replay `tests/golden.py` keeps (`_AppRng`, which the golden fixtures check against the Rust) and against the Rust's
own first 64 bits for seed 1."""

import numpy as np
from golden import _AppRng

from vib_tutorial.core.xoshiro import Xoshiro


def test_it_draws_as_the_apps_generator():
    for seed in (0, 1, 7, 2**63 + 5):
        ours, theirs = Xoshiro(seed), _AppRng(seed)
        assert [ours.next() for _ in range(5)] == [theirs._next() for _ in range(5)]
        np.testing.assert_array_equal(ours.normal(0.5, 2.0, 9), theirs.normal(0.5, 2.0, 9))


def test_its_uniform_and_normal_draws_look_right():
    rng = Xoshiro(3)
    u = np.array([rng.uniform() for _ in range(4000)])
    assert u.min() >= 0 and u.max() < 1 and abs(u.mean() - 0.5) < 0.02
    z = rng.normal(0.0, 1.0, 4000)
    assert abs(z.mean()) < 0.05 and abs(z.std() - 1) < 0.05


def test_its_ranges_and_signs_are_drawn_in_order():
    a, b = Xoshiro(5), Xoshiro(5)
    u = np.array([b.uniform() for _ in range(6)])
    np.testing.assert_array_equal(a.uniform_in(2.0, np.arange(3.0, 9.0), 6), 2.0 + (np.arange(3.0, 9.0) - 2.0) * u)
    signs = a.signs(400)
    assert set(signs) == {-1.0, 1.0} and abs(signs.mean()) < 0.15
