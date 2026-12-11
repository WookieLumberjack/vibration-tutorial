"""Non-proportional damping: the exact modes against the proportional approximation, and one element swept.

The undamped modes φ_r diagonalize M and K. Damping is *proportional* (classical) when they diagonalize C too,
ΦᵀCΦ diagonal: then each mode keeps its real shape. Otherwise the off-diagonal terms couple the modes, and the
exact modes, the eigenvectors of the 2N × 2N state matrix, have complex shapes ψ (how complex: `identification.
complexity`, MPC and MPD). The usual approximation keeps only ΦᵀCΦ's diagonal, ζ_r = φ_rᵀCφ_r / 2ω_r: in effect
the chain with C_p = MΦ diag(ΦᵀCΦ) ΦᵀM (`proportional_damping`); `compare` sets its poles against the exact ones.

`sweep` follows every mode as one damper (or spring) changes, the Simulation page's Damping tab
(`view_models/damper_sweep.py`). A damper's root locus is the classic one: from nothing, each mode's damping rises
with c, peaks, and falls again as the damper grows so stiff that its two ends move together (it locks the joint,
and the modes are those of the chain with that joint rigid). The approximation's ζ rises in proportion to c for
ever. The poles are paired with the undamped modes (MAC) at the first value only, then by continuity
(`linear_sum_assignment` on the distance to each track's last pole, `match_poles`), since MAC pairing swaps modes
once heavy damping has reshaped them; a track is NaN while its mode is overdamped.

Working on it: `tests/test_complex_modes.py` (the approximation, the sweep), `test_damper_sweep.py`,
`tests/numbers/test_numbers_background.py` (the Damping tab's numbers in the notes).
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import numpy as np
import scipy.linalg
import scipy.optimize

from .identification import Complexity, complexity
from .modal import TWO_PI, ModalResult, mac, modal_analysis
from .model import ChainSystem


@dataclass(frozen=True)
class ModeComparison:
    """One mode: the exact pole and shape against the proportional approximation's."""

    index: int  # 1-based, as the undamped modes
    fn_hz: float  # undamped natural frequency
    zeta_approx: float  # φᵀCφ / 2ω
    exact: complex | None  # the matched exact pole (Im > 0); None when the mode is overdamped
    shape: np.ndarray | None  # its ψ, largest entry 1
    mac: float  # MAC(φ, ψ)
    measures: Complexity | None

    @property
    def approx(self) -> complex:
        """The approximation's pole, −ζω + iω√(1 − ζ²) (real when ζ ≥ 1)."""
        w, z = TWO_PI * self.fn_hz, self.zeta_approx
        return complex(-z * w, w * np.sqrt(max(1.0 - z * z, 0.0)))

    @property
    def zeta_exact(self) -> float:
        return -self.exact.real / abs(self.exact) if self.exact is not None else float("nan")


def compare(system: ChainSystem, result: ModalResult) -> list[ModeComparison]:
    """Each undamped mode with its exact damped mode, and how complex that is."""
    out = []
    for m in result.modes:
        d = m.damped
        out.append(
            ModeComparison(
                m.index,
                m.fn_hz,
                m.zeta_modal,
                d.eigenvalue if d is not None else None,
                d.shape if d is not None else None,
                mac(m.shape, d.shape) if d is not None else float("nan"),
                complexity(d.shape) if d is not None else None,
            )
        )
    return out


class Parameter(enum.Enum):
    DAMPER = "Damper"
    SPRING = "Spring"


SWEEP_POINTS = 161
DAMPER_DECADES = 2.0  # a damper swept this many decades either side of the chain's scale √(km)
SPRING_SPAN = (0.05, 20.0)  # a spring swept from these times its value


def sweep_values(system: ChainSystem, parameter: Parameter, element: int, points: int = SWEEP_POINTS) -> np.ndarray:
    """The values to sweep element `element` (0-based) over: log-spaced, and including its own value.

    A damper goes from 1/100 to 100 times √(k m) (the chain's mean spring and mass): ζ of a single mass
    on its spring is 1/2 at c = √(km). A spring goes from SPRING_SPAN times its value (or the mean
    spring's, if it has none).
    """
    if parameter is Parameter.DAMPER:
        scale = float(np.sqrt(np.mean(system.stiffness) * np.mean(system.masses))) or 1.0
        lo, hi = scale * 10**-DAMPER_DECADES, scale * 10**DAMPER_DECADES
        own = system.damping[element]
    else:
        own = system.stiffness[element]
        base = own if own > 0 else float(np.mean(system.stiffness)) or 1.0
        lo, hi = base * SPRING_SPAN[0], base * SPRING_SPAN[1]
    values = np.geomspace(lo, hi, points)
    if lo < own < hi:
        values = np.unique(np.append(values, own))
    return values


def with_element(system: ChainSystem, parameter: Parameter, element: int, value: float) -> ChainSystem:
    k, c = system.stiffness.copy(), system.damping.copy()
    (c if parameter is Parameter.DAMPER else k)[element] = value
    return ChainSystem(system.masses, k, c, system.friction, system.static_ratio)


@dataclass(frozen=True)
class Sweep:
    """Every mode as one element changes: (values, modes) arrays, NaN where a mode is overdamped."""

    parameter: Parameter
    element: int  # 0-based
    values: np.ndarray  # (V,)
    poles: np.ndarray  # (V, N) the exact pole matched to each undamped mode, Im > 0
    roots: list[np.ndarray]  # the real (overdamped) roots at each value
    fn: np.ndarray  # (V, N) undamped natural frequencies, Hz
    zeta_exact: np.ndarray
    zeta_approx: np.ndarray
    mpc: np.ndarray
    mpd: np.ndarray

    def peak(self, mode: int) -> tuple[float, float]:
        """(value, ζ) where mode `mode`'s exact damping is greatest over the sweep."""
        z = self.zeta_exact[:, mode]
        if not np.any(np.isfinite(z)):
            return float("nan"), float("nan")
        i = int(np.nanargmax(z))
        return float(self.values[i]), float(z[i])


def sweep(system: ChainSystem, parameter: Parameter, element: int, values: np.ndarray | None = None) -> Sweep:
    """Follow each mode's exact pole as the element changes.

    At the first value the poles are paired with the undamped modes (by MAC), and from there each one
    is followed by continuity: the poles at each value go to the nearest of the previous ones. Pairing
    by MAC at every value would swap modes where the damping has made the shapes unlike any undamped one.
    A mode that becomes overdamped leaves its track empty (NaN) until a pair comes back near it.
    """
    values = sweep_values(system, parameter, element) if values is None else np.asarray(values, dtype=float)
    n = system.n
    shape = (values.size, n)
    poles = np.full(shape, np.nan, dtype=complex)
    fn, ze, za, mpc, mpd = (np.full(shape, np.nan) for _ in range(5))
    roots = []
    last = np.full(n, np.nan, dtype=complex)  # each track's latest pole
    for v, value in enumerate(values):
        s = with_element(system, parameter, element, value)
        r = modal_analysis(s)
        rows = compare(s, r)
        for c in rows:
            fn[v, c.index - 1], za[v, c.index - 1] = c.fn_hz, c.zeta_approx
        found: list[tuple[int, complex, np.ndarray]] = []
        if v == 0:
            found = [(c.index - 1, c.exact, c.shape) for c in rows if c.exact is not None and c.shape is not None]
        else:
            pairs = [m for m in r.complex_modes if m.is_oscillatory and m.eigenvalue.imag > 0]
            known = np.flatnonzero(np.isfinite(last))
            if pairs and known.size:
                lams = np.array([m.eigenvalue for m in pairs])
                cost = np.abs(lams[:, None] - last[None, known]) / np.abs(last[None, known])
                rows_i, cols = scipy.optimize.linear_sum_assignment(cost)
                found = [(int(known[j]), pairs[i].eigenvalue, pairs[i].shape) for i, j in zip(rows_i, cols)]
        for k, lam, psi in found:
            measures = complexity(psi)
            poles[v, k], ze[v, k] = lam, -lam.real / abs(lam)
            mpc[v, k], mpd[v, k] = measures.mpc, measures.mpd
            last[k] = lam
        roots.append(np.array(r.overdamped_roots))
    return Sweep(parameter, element, values, poles, roots, fn, ze, za, mpc, mpd)


def match_poles(poles: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(rows, cols): each pole paired with the reference pole it's nearest, relatively, one to one (the assignment
    with the least total |λ − λ_ref| / |λ_ref|)."""
    cost = np.abs(poles[:, None] - reference[None, :]) / np.abs(reference[None, :])
    rows, cols = scipy.optimize.linear_sum_assignment(cost)
    return rows, cols
