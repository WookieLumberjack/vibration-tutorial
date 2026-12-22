"""What the Rotor stability page shows (#478 Phase 5), worked out from the live rotor with no Qt: one function per
panel. The page runs the Jeffcott page's live rotor (`live_rotor.LiveRotor`, with its waterfall fed and its trip
set) and shares its body, free-body diagram and strip (`jeffcott`).

- `stability`: the Stability tab, built by hand (#478 item 3): each tap's or let-go's ring at a held speed lands
  how fast its least damped whirl died away (ζ, negative where it grew), a point against the speed it rang at,
  the current rotor's and those on a rotor since changed apart; asked for, every lightly damped mode's ζ against
  the speed, forward and backward, ranked by ζ at each speed so each curve is unbroken (the k-th least damped
  forward whirl), and the onset, where the first goes negative (and, an asymmetric shaft's, where it is stable
  again).
- `waterfall`: the Waterfall tab: the disk's full spectrum a block at a time from the run, forward whirl at
  positive frequencies and backward at negative, each block a line at the time it was taken (a hold's lines
  would stack on one speed), its rise on a log or a linear scale; and the speed at each, 1X, where the unbalance
  drives (½X is half it).
- `readout`: what the run is doing, in words: the speed, the disk's whirl and the frequency it whirls at, and a
  trip.
- `element_names`, `element_boxes`, `edited`: the picked part's boxes: the disk, the shaft (its internal damping),
  the bearings (both alike; none for an oil film, Bearings' later), the seal at the disk, and the ring round it
  when there is one.

Working on it: Qt-free (the package's docstring); `tests/test_live_stability.py` checks the panels with the live
model and the trials' numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ..core.rotor import Bearing, RotorSystem, Seal
from ..core.rotor_modes import campbell as whirl_branches
from ..core.rotor_simulator import RPM
from ..core.rotor_stability import stability_onset
from .jeffcott import Box
from .live_rotor import COL, LiveRotor
from .text import fmt, number

BRANCHES = 8  # the whirl modes the theory follows
MODE_HZ = 150.0  # the theory shows modes below this (the journals' own, far above, a tap on the disk hardly rings)
SHOWN_ZETA = 0.5  # nor those damped past this
ELEMENTS = ("Disk", "Shaft", "Bearings", "Seal", "Ring")
WATERFALL_LINES = 120  # the waterfall's latest blocks, a line each: a minute of the run
DECADES = 3.0  # the log scale's range: 60 dB below the tallest line
MIN_REACH = 20.0  # Hz: the waterfall shows at least ± this

TIPS = {
    "mass": "<p>The disk's mass m. Changed as it runs, its momentum is kept.</p>",
    "unbalance": "<p>The disk's mass unbalance U = m e (g·mm). It drives the 1X whirl, not the whirl that grows by "
    "itself.</p>",
    "diameter": "<p>The shaft's diameter d. Its bending stiffness goes as d⁴.</p>",
    "internal": "<p>The shaft's internal damping c<sub>i</sub>, as a damper at the disk: its material's and its "
    "fits'. It turns with the shaft, so it damps the whirl only while the shaft turns slower than it whirls; above "
    "the critical it pushes the whirl along.</p>",
    "k": "<p>The supports' stiffness, both bearings alike, both ways.</p>",
    "c": "<p>The supports' damping, both bearings alike: it damps the whirl through the shaft.</p>",
    "swirl": "<p>The swirl ratio λ: how fast the oil in the bearings goes round, as a share of the shaft's speed. It "
    "adds a cross-coupled stiffness λcΩ, growing with the speed.</p>",
    "seal_c": "<p>The seal's damping c<sub>s</sub>: the fluid in its gap squeezed as the disk moves.</p>",
    "seal_swirl": "<p>The seal's swirl ratio λ: how fast its fluid goes round, as a share of the shaft's speed. Its "
    "cross-coupling is λc<sub>s</sub>Ω, growing with the speed; a swirl brake at the seal's inlet cuts λ.</p>",
    "seal_kxy": "<p>A fixed cross-coupled stiffness k<sub>xy</sub> at the disk: a push at right angles to its "
    "displacement, along its forward whirl, as a turbine wheel's steam gives.</p>",
    "clearance": "<p>The ring's radial clearance round the disk.</p>",
    "friction": "<p>The friction coefficient μ of the disk's rim on the ring.</p>",
}


def element_names(system: RotorSystem) -> list[str]:
    """The parts that can be picked: the ring only when there is one."""
    return list(ELEMENTS if system.stator is not None else ELEMENTS[:-1])


def element_boxes(system: RotorSystem, element: int) -> tuple[Box, ...]:
    """The picked part's boxes: the disk's m and U; the shaft's d and c_i; the bearings' k, c and λ (none for an oil
    film); the seal's c_s, λ and k_xy; the ring's clearance and μ."""
    if element == 0:
        return (
            Box("Mass m:", " kg", system.disc_mass, 1.0, 0.05, 100.0, 2, TIPS["mass"]),
            Box("Unbalance U:", " g·mm", system.unbalance * 1e6, 1e-6, 0.0, 1e4, 1, TIPS["unbalance"]),
        )
    if element == 1:
        return (
            Box("Diameter d:", " mm", system.diameter * 1e3, 1e-3, 2.0, 200.0, 1, TIPS["diameter"]),
            Box("Internal damping cᵢ:", " N·s/m", system.internal_damping, 1.0, 0.0, 1e4, 1, TIPS["internal"]),
        )
    if element == 2:
        b = system.bearing_a
        if b.film is not None or b.magnet is not None:
            return ()
        return (
            Box("Stiffness k:", " kN/m", b.kx / 1e3, 1e3, 0.1, 1e6, 1, TIPS["k"]),
            Box("Damping c:", " N·s/m", b.cx, 1.0, 0.0, 1e5, 1, TIPS["c"]),
            Box("Swirl λ:", "", b.swirl, 1.0, 0.0, 1.0, 2, TIPS["swirl"]),
        )
    if element == 3:
        seal = system.seal or Seal()
        return (
            Box("Damping cₛ:", " N·s/m", seal.c, 1.0, 0.0, 1e4, 1, TIPS["seal_c"]),
            Box("Swirl λ:", "", seal.swirl, 1.0, 0.0, 1.0, 2, TIPS["seal_swirl"]),
            Box("Cross k_xy:", " kN/m", seal.kxy / 1e3, 1e3, -1e3, 1e3, 2, TIPS["seal_kxy"]),
        )
    st = system.stator
    assert st is not None, "the ring is listed only when there is one"
    return (
        Box("Clearance:", " µm", st.clearance * 1e6, 1e-6, 1.0, 1e4, 0, TIPS["clearance"]),
        Box("Friction μ:", "", st.friction, 1.0, 0.0, 1.0, 2, TIPS["friction"]),
    )


def edited(system: RotorSystem, element: int, which: int, shown: float) -> RotorSystem:
    """`system` with the picked part's box `which` set to `shown` (in the box's units)."""
    value = shown * element_boxes(system, element)[which].scale
    if element == 0:
        return system.with_(**{("disc_mass", "unbalance")[which]: value})
    if element == 1:
        return system.with_(**{("diameter", "internal_damping")[which]: value})
    if element == 2:

        def change(b: Bearing) -> Bearing:
            return (replace(b, kx=value, ky=value), replace(b, cx=value, cy=value), replace(b, swirl=value))[which]

        return system.with_(bearing_a=change(system.bearing_a), bearing_b=change(system.bearing_b))
    if element == 3:
        return system.with_(seal=replace(system.seal or Seal(), **{("c", "swirl", "kxy")[which]: value}))
    assert system.stator is not None
    return system.with_(stator=replace(system.stator, **{("clearance", "friction")[which]: value}))


# ----------------------------------------------------------------- the Stability tab, built by hand
@dataclass(frozen=True)
class StabilityView:
    rpm: np.ndarray  # the rings' points: the speed each rang at
    zeta: np.ndarray  # its least damped whirl's damping ratio (negative: it grew)
    hz: np.ndarray  # and its frequency (+ forward, − backward)
    stale: np.ndarray  # bool: measured on a rotor since changed
    top_rpm: float
    theory_rpm: np.ndarray  # asked for: (n,), and the k-th least damped forward and backward whirls' ζ (n, curves),
    theory_zeta: np.ndarray  # NaN where there are fewer
    theory_forward: np.ndarray  # (n, curves) bool: forward curves first
    onset: float | None  # rpm, where the first mode's ζ goes negative (asked for)
    stable_again: float | None  # rpm, where it is stable again, below the top speed


def stability(live: LiveRotor, top_rpm: float, show_theory: bool) -> StabilityView:
    """The rings' decay points; asked for, the modes' ζ against the speed and the onset (see the module)."""
    pts = live.decays
    rpm = np.array([p.rpm for p in pts])
    zeta = np.array([p.zeta for p in pts])
    hz = np.array([p.hz for p in pts])
    stale = np.array([p.rotor >= len(live.sweeps) or live.sweeps[p.rotor].stale for p in pts], dtype=bool)
    if not show_theory:
        empty = np.empty((0, 0))
        return StabilityView(rpm, zeta, hz, stale, top_rpm, np.empty(0), empty, empty.astype(bool), None, None)
    s = live.system
    c = whirl_branches(s, top_rpm / RPM, 81, BRANCHES)
    shown = (np.abs(c.freq_hz) < MODE_HZ) & (c.zeta < SHOWN_ZETA)
    forward = c.whirl >= 0
    if (s.periodic or s.films) and forward.shape[0] > 1:
        # An asymmetric shaft's whirl at standstill is arbitrary, and oil films' pairs at rest split by round-off:
        # the way each branch whirls at rest is taken as just above it (the branches come sorted by frequency).
        forward[0] = forward[1]
    # The branches come sorted by frequency, so one heavily damped mode crossing the others swaps them: drawn as
    # they come, the curves would break. Ranked by ζ at each speed instead, forward and backward apart, the k-th
    # least damped forward whirl is one unbroken curve.
    ranked = np.full((c.zeta.shape[0], 2 * BRANCHES), np.nan)
    for i in range(c.zeta.shape[0]):
        for side, way in ((0, forward[i]), (BRANCHES, ~forward[i])):
            z = np.sort(c.zeta[i][shown[i] & way])
            ranked[i, side : side + z.size] = z
    used = np.isfinite(ranked).any(axis=0)
    o = stability_onset(s, top_rpm / RPM)
    onset = None if o is None else o.omega * RPM
    again = None if o is None or not math.isfinite(o.end) else o.end * RPM
    ways = np.broadcast_to(np.arange(2 * BRANCHES) < BRANCHES, ranked.shape)
    return StabilityView(rpm, zeta, hz, stale, top_rpm, c.omega * RPM, ranked[:, used], ways[:, used], onset, again)


# ----------------------------------------------------------------- the Waterfall tab
@dataclass(frozen=True)
class WaterfallView:
    hz: np.ndarray  # (f,) the spectra's frequencies shown: + forward, − backward
    rpm: np.ndarray  # (blocks,) the speed each block was taken at
    t: np.ndarray  # (blocks,) its middle (s): each line's baseline
    amps: np.ndarray  # (blocks, f) µm
    heights: np.ndarray  # (blocks, f) each line's rise, 0 to 1: log over DECADES below the tallest, or linear
    one_x: np.ndarray  # (blocks,) Hz: the speed at each block, where the unbalance drives
    reach: float  # Hz: the frequencies shown, ± this
    tallest: tuple[float, float] | None  # the tallest line's (Hz, µm)
    top_rpm: float


def waterfall(live: LiveRotor, top_rpm: float, log: bool = True) -> WaterfallView:
    """The disk's full spectra from the run, the latest `WATERFALL_LINES` blocks a line each (see the module): out
    to 1.25 times the top speed, or past the tallest line if it's further."""
    wf = live.waterfall
    blocks = [] if wf is None else wf.blocks[-WATERFALL_LINES:]
    if wf is None or not blocks:
        hz = np.empty(0)
        none = np.empty((0, 0))
        return WaterfallView(hz, hz, hz, none, none, hz, 1.25 * top_rpm / 60, None, top_rpm)
    amps = np.array([b.amps[0] for b in blocks], dtype=float) * 1e6
    k, j = np.unravel_index(int(np.argmax(amps)), amps.shape)
    peak_hz, peak = float(wf.freqs[j]), float(amps[k, j])
    reach = min(float(np.abs(wf.freqs).max()), max(1.25 * top_rpm / 60, 1.2 * abs(peak_hz), MIN_REACH))
    inside = np.abs(wf.freqs) <= reach
    amps = amps[:, inside]
    if peak <= 0:
        heights = np.zeros_like(amps)
    elif log:
        floor = peak * 10.0**-DECADES
        heights = np.log10(np.maximum(amps, floor) / floor) / DECADES
    else:
        heights = amps / peak
    rpm = np.array([b.omega * RPM for b in blocks])
    t = np.array([b.t for b in blocks])
    return WaterfallView(
        wf.freqs[inside], rpm, t, amps, heights, rpm / 60, reach, (peak_hz, peak) if peak > 0 else None, top_rpm
    )


# ----------------------------------------------------------------- the words
def readout(live: LiveRotor) -> str:
    """The speed (and where it's heading), the disk's whirl and what it whirls at (the latest spectrum's largest
    line, forward or backward, as a share of the speed), and a trip."""
    if live.tripped:
        trip = fmt(live.trip or 0.0, "m")
        return (
            f"Tripped at {number(live.rpm, 4)} rpm: the disk's whirl passed {trip}, and the run stopped, as a "
            "machine's protection would stop it. Start runs it again from rest: change the rotor first if you like."
        )
    parts = [f"The rotor turns at {number(live.rpm, 4)} rpm"]
    if abs(live.set_rpm - live.rpm) > 0.5:
        parts[0] += f", heading for {number(live.set_rpm, 4)}"
    parts[0] += "."
    _, y = live.record.window(0.5)
    if y.size:
        r = float(np.hypot(y[:, COL["xD"]], y[:, COL["yD"]]).max())
        text = f"The disk whirls {fmt(r, 'm')}"
        wf = live.waterfall
        if wf is not None and wf.blocks and r > 0:
            b = wf.blocks[-1]
            f = float(wf.freqs[int(np.argmax(b.amps[0]))])
            text += f", most at {number(abs(f), 3)} Hz, {'forward' if f >= 0 else 'backward'}"
            if live.rpm > 0:
                text += f" ({number(abs(f) * 60 / live.rpm, 2)}X)"
        parts.append(text + ".")
    return " ".join(parts)
