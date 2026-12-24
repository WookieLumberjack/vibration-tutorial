"""The egui app's generator (`native/models/src/practice.rs`' `Rng`), for draws both apps must make alike.

xoshiro256** seeded through splitmix64; a uniform draw from the top 53 bits; a normal one by Box–Muller, one of
each pair. NumPy's generators give other numbers for the same seed, and a page whose notes quote what one seeded draw
gives (Variability's mistuning patterns and scattered chains) draws here instead, so the egui port reads the same.

Working on it: pure Python, a draw at a time: fine for the hundreds to tens of thousands a page draws, not for
millions. `tests/test_xoshiro.py` checks it against the Rust's first draws; the golden fixtures check what is drawn
with it.
"""

from __future__ import annotations

import math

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

    def standard_normal(self) -> float:
        """A standard normal draw (Box–Muller, one of the pair)."""
        r = math.sqrt(-2.0 * math.log(1.0 - self.uniform()))
        return r * math.cos(math.tau * self.uniform())

    def normal(self, loc: float, scale: float, size: int) -> np.ndarray:
        """`size` draws of loc + scale·z, in order."""
        return loc + scale * np.array([self.standard_normal() for _ in range(size)])
