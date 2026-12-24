"""Band-limited random inputs stepped live (#574 N12): white knots, a filter carried as states, and a chain they drive.

A live random input is exact under the FOH update when it's built from two parts:

- **White knots** (`Knots`): independent Gaussian samples, `rms` each, one every `per` steps and linear between
  (so the input is piecewise linear, which the FOH update steps exactly). Their one-sided PSD is
  `knot_psd`: 2 rms² h_s sinc⁴(f h_s), h_s the samples' spacing: flat, 2 rms² h_s, well below 1/h_s.
- **A shaping filter** (`Shaping`): a state space x' = A x + b w, out = c x, the knots w in, the shaped input out,
  carried as states beside the structure's. Its power gain |c(iω − A)⁻¹b|² (`Shaping.gain`) times `knot_psd` is
  the input's PSD, exactly. `butterworth(order, f_hi, f_lo)` is a band: low-pass at f_hi and, if f_lo > 0,
  high-pass at f_lo, each of `order` poles, unit gain across the band.

`driven_chain` puts them on the Simulation page's chain: each stream onto a mass as a force (N), or onto the base
as its acceleration (m/s²; the base then integrated, so it moves as it's shaken), through its filter or straight
in; and any number of other forces straight onto masses (a machine's sine). The chain is in absolute coordinates;
spring and damper 1 tie mass 1 to the base when there is one, to the ground when not.

Random vibration's live run (`view_models/live_random`) and OMA's (`view_models/live_oma`) are built on these;
the next are Quarter-car's road, Fatigue's random base motion and the shock table's records.

Working on it: Qt-free; `tests/test_noise.py` checks the knots' draws and spacing, the filters' gains against
scipy's, and `driven_chain`'s matrices against the chain's own.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .model import ChainSystem
from .xoshiro import Xoshiro

TWO_PI = 2.0 * np.pi
BASE = -1  # a stream's target: the base, not a mass


@dataclass(frozen=True)
class Shaping:
    """A filter white noise goes through, as states: x' = A x + b w, out = c x (nothing passed straight through)."""

    A: np.ndarray
    b: np.ndarray
    c: np.ndarray

    @property
    def order(self) -> int:
        return int(self.A.shape[0])

    def gain(self, f) -> np.ndarray:
        """|c(iω − A)⁻¹b|², the power gain at f (Hz)."""
        f = np.asarray(f, dtype=float)
        s = 1j * TWO_PI * f.reshape(-1)
        lam, V = np.linalg.eig(self.A)  # the poles, distinct for a Butterworth: by partial fractions, memory ∝ f
        h = 1.0 / (s[:, None] - lam) @ ((self.c @ V) * np.linalg.solve(V, self.b))
        return (np.abs(h) ** 2).reshape(f.shape)


def butterworth(order: int, f_hi: float, f_lo: float = 0.0) -> Shaping:
    """A Butterworth band as a `Shaping`: low-pass of `order` poles at f_hi, and high-pass at f_lo if it's above 0;
    unit gain across the band."""
    import scipy.signal  # deferred: scipy.signal adds to startup

    if order < 1:
        raise ValueError("a flat band has no filter")
    z, p, k = scipy.signal.butter(order, TWO_PI * f_hi, analog=True, output="zpk")
    if f_lo > 0:
        zh, ph, kh = scipy.signal.butter(order, TWO_PI * f_lo, btype="highpass", analog=True, output="zpk")
        z, p, k = np.concatenate([z, zh]), np.concatenate([p, ph]), k * kh
    A, B, C, D = scipy.signal.zpk2ss(z, p, k)
    if np.any(D):
        raise ValueError("the band's filter must not pass the noise straight through")
    return Shaping(np.asarray(A, dtype=float), np.asarray(B[:, 0], dtype=float), np.asarray(C[0], dtype=float))


def knot_psd(f, rms: float, spacing: float) -> np.ndarray:
    """The one-sided PSD of white knots `rms` each, `spacing` s apart and linear between: 2 rms² h sinc⁴(f h)."""
    f = np.asarray(f, dtype=float)
    return 2.0 * rms * rms * spacing * np.sinc(f * spacing) ** 4


class Knots:
    """White Gaussian knots, `rms` each, one every `per` steps and linear between, for `streams` streams.

    Sample i falls on step i·per; sample 0 (the start) is drawn only if a step falls between it and sample 1
    (per > 1). `next(steps)` gives the next steps' values and moves on; `last` is the value at the step now (0 at
    the start), where the FOH update's next input begins. Each sample is drawn once, in order, from `rng`, as
    unit normals scaled by `rms` when used (so a new `rms` applies from the next step)."""

    def __init__(self, streams: int, rms: float, rng: np.random.Generator | Xoshiro, per: int = 1) -> None:
        self.streams, self.rms, self.rng, self.per = streams, rms, rng, per
        self.step = 0
        self.last = np.zeros(streams)
        self._unit: dict[int, np.ndarray] = {}

    def forget(self) -> None:
        """Draw afresh from here (the samples ahead not kept)."""
        self._unit.clear()

    def next(self, steps: int) -> np.ndarray:
        """The values at the next `steps` steps: (steps, streams)."""
        first, last = self.step + 1, self.step + steps
        lo, hi = first // self.per, last // self.per + 1
        for i in range(lo, hi + 1):
            if i not in self._unit:
                self._unit[i] = self.rng.standard_normal(self.streams)
        for i in [i for i in self._unit if i < lo]:
            del self._unit[i]
        values = self.rms * np.array([self._unit[i] for i in range(lo, hi + 1)])
        idx = np.arange(first, last + 1)
        at, frac = idx // self.per - lo, ((idx % self.per) / self.per)[:, None]
        out = values[at] * (1.0 - frac) + values[np.minimum(at + 1, hi - lo)] * frac
        self.step = last
        self.last = out[-1].copy()
        return out

    def with_last(self, steps: int) -> np.ndarray:
        """`next(steps)` with the value now first, as `foh.run` takes its inputs: (steps + 1, streams)."""
        before = self.last
        return np.vstack([before[None, :], self.next(steps)])


@dataclass(frozen=True)
class DrivenChain:
    """The chain with its random streams (and other forces) as inputs: x' = A x + B u.

    The state is the masses' x, then v, then the base's x_g and v_g if a stream shakes it, then each stream's
    filter states; the inputs are the streams' knots, then the other forces. `stream_rows` gives each stream's
    output, the force on its mass (N) or the base's acceleration (m/s²), from [state, inputs]."""

    A: np.ndarray
    B: np.ndarray
    base: bool
    filters: int  # the first filter state
    stream_rows: np.ndarray  # (streams, states + inputs)


def driven_chain(
    system: ChainSystem,
    targets: Sequence[int],
    shaping: Shaping | None = None,
    forces: Sequence[int] = (),
    base: bool = False,
) -> DrivenChain:
    """The chain driven by one random stream a target (a mass's index, or `BASE`), each through `shaping` (None:
    straight in), and by other forces straight onto the masses `forces` (see the module). The base is in the state
    if a stream shakes it, or if `base` (it then stays where it is, a force's run on a base that has stopped)."""
    n = system.n
    base = base or BASE in targets
    _, C, K = system.matrices()
    m = system.masses
    nf = shaping.order if shaping is not None else 0
    first = 2 * n + (2 if base else 0)
    size = first + len(targets) * nf
    inputs = len(targets) + len(forces)
    A = np.zeros((size, size))
    B = np.zeros((size, inputs))
    A[:n, n : 2 * n] = np.eye(n)
    A[n : 2 * n, :n] = -K / m[:, None]
    A[n : 2 * n, n : 2 * n] = -C / m[:, None]
    if base:
        A[n, 2 * n] = system.stiffness[0] / m[0]  # spring and damper 1 pull mass 1 toward the base
        A[n, 2 * n + 1] = system.damping[0] / m[0]
        A[2 * n, 2 * n + 1] = 1.0  # x_g' = v_g
    rows = np.zeros((len(targets), size + inputs))
    for j, target in enumerate(targets):
        into = 2 * n + 1 if target == BASE else n + target  # v_g' = a_g, or v' = f/m on the mass
        scale = 1.0 if target == BASE else 1.0 / m[target]
        if shaping is not None:
            s = slice(first + j * nf, first + (j + 1) * nf)
            A[s, s] = shaping.A
            B[s, j] = shaping.b
            A[into, s] += shaping.c * scale
            rows[j, s] = shaping.c
        else:
            B[into, j] += scale
            rows[j, size + j] = 1.0
    for j, mass in enumerate(forces):
        B[n + mass, len(targets) + j] += 1.0 / m[mass]
    return DrivenChain(A, B, base, first, rows)
