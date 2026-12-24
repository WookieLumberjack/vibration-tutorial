"""The egui app's generator (`native/models/src/practice.rs`' `Rng`), for draws both apps must make alike.

xoshiro256** seeded through splitmix64; a uniform draw from the top 53 bits; a normal one by Box–Muller, one of
each pair. NumPy's generators give other numbers for the same seed, and a page whose notes quote what one seeded draw
gives (Variability's mistuning patterns and scattered chains; Shock's transient, its noise, a synthesized pulse's
delays and the earthquake records; the Duffing pump's noise) draws here instead, so the egui port reads the same.

Working on it: pure Python, a draw at a time: fine for the hundreds to tens of thousands a page draws, not for
millions. `tests/test_xoshiro.py` checks it against `tests/golden.py`'s replay of the Rust (which the golden fixtures
check against the Rust); the fixtures check what is drawn with it.
"""

from __future__ import annotations

import math
from typing import overload

import numpy as np

_MASK = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15


def _rotate(v: int, k: int) -> int:
    return ((v << k) | (v >> (64 - k))) & _MASK


class Xoshiro:
    """A generator seeded by `seed`, drawing as the egui app's `practice::Rng::new(seed)` does."""

    def __init__(self, seed: int) -> None:
        z, state = seed & _MASK, []
        for _ in range(4):
            z = (z + _GOLDEN) & _MASK
            x = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK
            state.append(x ^ (x >> 31))
        self.s = state

    def next(self) -> int:
        """The next 64 bits."""
        s = self.s
        out = (_rotate((s[1] * 5) & _MASK, 7) * 9) & _MASK
        t = (s[1] << 17) & _MASK
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = _rotate(s[3], 45)
        return out

    def uniform(self) -> float:
        """Uniform on [0, 1)."""
        return (self.next() >> 11) * (1.0 / (1 << 53))

    @overload
    def standard_normal(self) -> float: ...

    @overload
    def standard_normal(self, size: int) -> np.ndarray: ...

    def standard_normal(self, size: int | None = None) -> float | np.ndarray:
        """A standard normal draw (Box–Muller, one of the pair), or `size` of them in order (NumPy's
        `Generator.standard_normal`'s form, as `noise.Knots` draws a row)."""
        if size is not None:
            return np.array([self.standard_normal() for _ in range(size)])
        r = math.sqrt(-2.0 * math.log(1.0 - self.uniform()))
        return r * math.cos(math.tau * self.uniform())

    def normal(self, loc: float, scale: float, size: int) -> np.ndarray:
        """`size` draws of loc + scale·z, in order."""
        return loc + scale * np.array([self.standard_normal() for _ in range(size)])

    def uniform_in(self, low: float | np.ndarray, high: float | np.ndarray, size: int) -> np.ndarray:
        """`size` draws uniform on [low, high), in order: low + (high − low)·u (`low` and `high` may be arrays of
        that size)."""
        u = np.array([self.uniform() for _ in range(size)])
        return low + (high - low) * u

    def signs(self, size: int) -> np.ndarray:
        """`size` draws of −1 or +1, even odds: −1 for a uniform draw under ½."""
        return np.array([-1.0 if self.uniform() < 0.5 else 1.0 for _ in range(size)])
