"""The Simulation page's Damping tab (#478, Complex modes' physics half): what one damper does to every mode.

The reader picks a damper on the chain and changes its c as the chain runs. Each value lands a point for each mode,
its exact damping ratio ζ (from the state-space eigenvalues) at that c, so the plot is built a value at a time.
Once there are points, the curves can be shown over them: each mode's exact ζ over the whole range, and the usual
modal-damping approximation's, ζ = φᵀCφ/2ω, which only ever climbs with c.

What the points show: a damper only works while its two ends move apart. From nothing each mode's ζ rises with c,
as the approximation says; then it peaks and falls back, as the damper grows so stiff that it holds its ends
together and locks the joint. Locked, the chain's modes are those of the chain with that joint rigid
(`locked_hz`), one fewer of them, nearly undamped by that damper: the approximation's ζ, still climbing, can be
many times too high.

- `land(record, system, element)` adds the point for the damper's present c (or starts a new record for another
  damper). Each point keeps the key of the chain it was taken on, the other elements' values (`chain_key`), so a
  point from before another change stays and is drawn faded; a value already landed on this chain is landed
  again in its place.
- `damping_view(record, system, element, curves)` is the tab's plain data: each mode's points, now and earlier,
  the curves when shown, the damper's present c, the ranges and the note.
- `update(record, landing, system, element, curves)` is the page's job for a change: the values the damper took
  since the last landed in turn, then the view (run off the GUI thread: a new chain's sweep takes 0.05–0.3 s).

Each landed pole is given to a mode by `complex_modes.sweep`'s tracks (followed by continuity from the undamped
modes, since heavy damping reshapes the modes past matching by shape): the pole nearest the track's pole at the
nearest swept value. The sweep is worked out once per chain key and kept (`_sweep`), on a log grid that doesn't
depend on the damper's own value; a mode overdamped at a value has no point there.

Working on it: Qt-free (the package's docstring); `tests/test_damper_sweep.py` checks the points against the
sweep, the faded points, the locked frequencies and the note; `tests/test_readiness.py` that the view is plain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ..core import ChainSystem, modal_analysis
from .simulation import mode_role
from .text import number as sig

if TYPE_CHECKING:
    from ..core.complex_modes import Sweep

SAME_C = 1e-6  # relative: a damper value already landed


class ChainKey(NamedTuple):
    """The chain less the damper's own value: what a point was taken on (and the sweep's cache key)."""

    element: int
    masses: tuple[float, ...]
    stiffness: tuple[float, ...]
    damping: tuple[float, ...]  # the damper's own as 0


@dataclass(frozen=True)
class Landed:
    c: float  # N·s/m
    zeta: tuple[float, ...]  # each mode's exact ζ (NaN: overdamped there)
    key: ChainKey  # the chain it was taken on, less the damper


@dataclass(frozen=True)
class DamperRecord:
    element: int = 0  # the damper (0-based: damper i joins mass i − 1, or the wall, to mass i)
    points: tuple[Landed, ...] = field(default=())


def chain_key(system: ChainSystem, element: int) -> ChainKey:
    """The chain without the damper's own value: what a point was taken on."""
    damping = system.damping.copy()
    damping[element] = 0.0
    return ChainKey(
        element,
        tuple(float(v) for v in system.masses),
        tuple(float(v) for v in system.stiffness),
        tuple(float(v) for v in damping),
    )


@lru_cache(maxsize=16)
def _sweep(key: ChainKey) -> Sweep:
    from ..core.complex_modes import Parameter, sweep, sweep_values  # scipy.optimize: not at the window's start

    system = ChainSystem(np.array(key.masses), np.array(key.stiffness), np.array(key.damping))
    values = sweep_values(system, Parameter.DAMPER, key.element)
    return sweep(system, Parameter.DAMPER, key.element, values)


def curves_of(system: ChainSystem, element: int) -> Sweep:
    """The damper swept over its log grid, the rest of the chain as it is (kept per chain)."""
    return _sweep(chain_key(system, element))


def exact_zeta(system: ChainSystem, element: int) -> tuple[float, ...]:
    """Each mode's exact ζ at the damper's present value: its poles given to the sweep's tracks (the module)."""
    tracks = curves_of(system, element)
    n = system.n
    zeta = [math.nan] * n
    c = float(system.damping[element])
    near = int(np.argmin(np.abs(np.log(tracks.values) - math.log(c))))
    known = np.flatnonzero(np.isfinite(tracks.poles[near]))
    pairs = [m.eigenvalue for m in modal_analysis(system).complex_modes if m.is_oscillatory and m.eigenvalue.imag > 0]
    if pairs and known.size:
        import scipy.optimize  # not at the window's start (`test_startup_skips_scipy_signal`)

        lams = np.array(pairs)
        ref = tracks.poles[near, known]
        cost = np.abs(lams[:, None] - ref[None, :]) / np.abs(ref[None, :])
        rows, cols = scipy.optimize.linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            zeta[int(known[j])] = -lams[i].real / abs(lams[i])
    return tuple(float(z) for z in zeta)


def land(record: DamperRecord, system: ChainSystem, element: int) -> DamperRecord:
    """The record with the damper's present value landed (a new record for another damper; none for c = 0, which
    the log axis can't show)."""
    if element != record.element:
        record = DamperRecord(element)
    c = float(system.damping[element])
    if c <= 0:
        return record
    key = chain_key(system, element)
    kept = tuple(p for p in record.points if not (p.key == key and abs(p.c - c) <= SAME_C * c))
    return DamperRecord(element, kept + (Landed(c, exact_zeta(system, element), key),))


def locked(system: ChainSystem, element: int) -> ChainSystem:
    """The chain with the damper's joint rigid: damper 1 holds mass 1 to the wall; any other joins its two masses
    into one."""
    m, k, c = list(system.masses), list(system.stiffness), list(system.damping)
    if element == 0:
        m, k, c = m[1:], k[1:], c[1:]
    else:
        m[element - 1] += m[element]
        del m[element], k[element], c[element]
    return ChainSystem(np.array(m), np.array(k), np.array(c))


def locked_hz(system: ChainSystem, element: int) -> tuple[float, ...]:
    """The natural frequencies the chain's modes go to as the damper locks its joint (Hz)."""
    if system.n < 2:
        return ()
    return tuple(float(m.fn_hz) for m in modal_analysis(locked(system, element)).modes)


def joint_text(element: int) -> str:
    return "the wall and m<sub>1</sub>" if element == 0 else f"m<sub>{element}</sub> and m<sub>{element + 1}</sub>"


# ------------------------------------------------------------------ the tab


@dataclass(frozen=True)
class ModeSeries:
    label: str
    role: str  # its color, a theme role's name
    now: tuple[np.ndarray, np.ndarray]  # (c, ζ) landed on this chain
    earlier: tuple[np.ndarray, np.ndarray]  # landed before another change: drawn faded
    exact: tuple[np.ndarray, np.ndarray] | None  # the curves, once shown
    approx: tuple[np.ndarray, np.ndarray] | None


@dataclass(frozen=True)
class DampingView:
    title: str
    x_label: str
    y_label: str
    modes: tuple[ModeSeries, ...]
    marker: float | None  # the damper's present c, or None at 0
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    note: str
    empty: bool  # no points yet


def _pairs(points: list[Landed], r: int) -> tuple[np.ndarray, np.ndarray]:
    c = np.array([p.c for p in points if r < len(p.zeta) and np.isfinite(p.zeta[r])])
    z = np.array([p.zeta[r] for p in points if r < len(p.zeta) and np.isfinite(p.zeta[r])])
    return c, z


def damping_view(record: DamperRecord, system: ChainSystem, element: int, curves: bool) -> DampingView:
    """The Damping tab for damper `element` (see the module)."""
    element = min(element, system.n - 1)
    key = chain_key(system, element)
    points = list(record.points) if record.element == element else []
    now = [p for p in points if p.key == key]
    earlier = [p for p in points if p.key != key]
    tracks = curves_of(system, element)
    modes = []
    for r in range(system.n):
        exact = approx = None
        if curves:
            exact = (tracks.values, tracks.zeta_exact[:, r])
            approx = (tracks.values, tracks.zeta_approx[:, r])
        modes.append(ModeSeries(f"Mode {r + 1}", mode_role(r), _pairs(now, r), _pairs(earlier, r), exact, approx))
    c = float(system.damping[element])
    cs = [tracks.values[0], tracks.values[-1]] + [p.c for p in points]
    x_range = (min(cs), max(cs))
    shown = [p.zeta for p in points]
    if curves:
        shown.append(tuple(np.nanmax(tracks.zeta_exact, axis=0)))
    top = max([max((z for z in zs if np.isfinite(z)), default=0.0) for zs in shown], default=0.0)
    y_range = (0.0, max(0.1, min(1.0, 1.15 * top)))
    return DampingView(
        f"Each mode's damping against damper {element + 1}'s c",
        f"c<sub>{element + 1}</sub> [N·s/m]",
        "ζ",
        tuple(modes),
        c if c > 0 else None,
        x_range,
        y_range,
        damping_note(system, element, now, curves, tracks),
        not points,
    )


def damping_note(system: ChainSystem, element: int, now: list[Landed], curves: bool, tracks: Sweep) -> str:
    """What the tab says under its plot: what to do while it's empty, then the locked joint's frequencies, and the
    peaks once the curves show."""
    joint = joint_text(element)
    if not now:
        return (
            f"<p>Damper {element + 1} joins {joint}. Change its c in the chain's boxes as the chain runs (over a "
            "wide range: the axis is logarithmic): each value lands every mode's damping ratio here.</p>"
        )
    locked_f = ", ".join(sig(f) for f in locked_hz(system, element))
    text = (
        f"<p>Damper {element + 1} joins {joint}. Stiff enough, it holds them together: the modes go to those of "
        f"the chain with that joint rigid, at {locked_f} Hz.</p>"
    )
    if curves:
        peaks, gone = [], []
        for r in range(system.n):
            z = tracks.zeta_exact[:, r]
            past = np.flatnonzero(np.isnan(z))
            if past.size:  # it reaches ζ = 1 and leaves as two real roots
                gone.append(f"mode {r + 1} past {sig(tracks.values[max(past[0] - 1, 0)], 2)} N·s/m")
                continue
            value, zeta = tracks.peak(r)
            if np.isfinite(zeta):
                peaks.append(f"mode {r + 1} ζ = {sig(zeta, 3)} at {sig(value, 2)} N·s/m")
        if peaks:
            text += "<p>Each mode's exact damping is greatest at one c: " + "; ".join(peaks) + ".</p>"
        if gone:
            text += (
                "<p>Overdamped, leaving as two real roots: "
                + "; ".join(gone)
                + ". The approximation (dashed) only climbs.</p>"
            )
    return text


def update(
    record: DamperRecord, landing: tuple[ChainSystem, ...], system: ChainSystem, element: int, curves: bool
) -> tuple[DamperRecord, DampingView]:
    """The tab's work for a change (the page runs it off the GUI thread): each chain in `landing` landed in turn
    (the values the damper took since the last), then the view of `system`, the chain as it is now."""
    element = min(element, system.n - 1)
    for s in landing:
        if s.n == system.n:
            record = land(record, s, element)
    return record, damping_view(record, system, element, curves)
