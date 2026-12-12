"""What every live model shares (#574 item 1): its record since the last change, and its energy books.

A live model (`live_mass`, `live_pendulum`, `live_bases`, ...) keeps a `SampleBuffer` record and `changed_at`, the
time of the last change that starts something new (the system, the drive, a let-go), set by `mark_change`, which
marks it on the time plots too (`edits`; a drag's run of changes is one mark). A reset's `clear_run` clears them.
What a hold keeps and a reset puts back differs by model, so `hold`, `let_go` and `reset` stay each model's own. `LiveRun.since_change` is the
record after it: the samples stepped under what the reader set last, not the one sample at `changed_at` stepped
before the change (`after`, `side="right"`; the Single oscillator, Pendulums and Forcing took it in, a sample of the
old system, till #574).

Its energy books are an `EnergyView`: the stored energy against what was put in, taken out, and the live changes'
own terms (each jump booked, never smoothed), a row each for the Energy tab's ledger, and the sentence saying how
closely it closes. A model works out its own columns and rows; `balance` does the rest, the same on every page.

A driven model's sine is a `SineDrive`: its phase φ carried from step to step (so a change of frequency, or a
sweep, never jumps) and recorded, the record's last column, at every sample. `LiveRun.at_drive` is what it
measures: each column's phasor at the drive, x = Re(X e^{iφ}), over the last whole periods since the last change,
fitted by least squares against φ (`core/signals.phasors_on`, the recorder's and every stepped sine's fit; #574
N10, N11). Test planning's ODS, Model updating's phasors and Variability's blades are measured so.

Working on it: keep the books' arithmetic here, not in a model: `tests/test_live_run.py` checks it, and each
model's tests check its balance closes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..core.signals import phasors_on
from .record import SampleBuffer
from .text import fmt, number


def after(record: SampleBuffer, t0: float) -> tuple[np.ndarray, np.ndarray]:
    """The record's samples after t0 (not at it): (t, columns)."""
    t, y = record.t[: record.size], record.y[: record.size]
    i0 = int(np.searchsorted(t, t0, side="right"))
    return t[i0:], y[i0:]


class _Clocked(Protocol):
    """What `LiveRun`'s methods use: a model's `t` and `edits` may be its stepper's (read-only properties)."""

    record: SampleBuffer
    changed_at: float

    @property
    def t(self) -> float: ...

    @property
    def edits(self) -> list[float]: ...

    def mark(self) -> None: ...


TWO_PI = 2.0 * np.pi


class SineDrive:
    """A sine drive's phase φ (rad, unwrapped), carried from step to step."""

    def __init__(self) -> None:
        self.phase = 0.0

    def run(self, h: float, freqs: float | np.ndarray, steps: int) -> np.ndarray:
        """φ at each of the next `steps` steps `h` s apart, at `freqs` Hz (a value, or one a step: a sweep's), carried
        on to the last."""
        f = np.broadcast_to(np.asarray(freqs, dtype=float), (steps,))
        phase = self.phase + TWO_PI * h * np.cumsum(f)
        self.phase = float(phase[-1])
        return phase


MARK_GAP = 0.25  # s: changes closer than this (a grip's drag) share one mark on the time plots


class LiveRun:
    """A live model's record (`record`), its clock (`t`), the time of its last change (`changed_at`) and the
    changes' marks (`edits`, for the time plots)."""

    record: SampleBuffer
    changed_at: float

    def mark(self: _Clocked) -> None:
        """A change's mark now: a drag's run of changes, each within MARK_GAP of the last, is one mark."""
        if self.edits and self.t - self.edits[-1] < MARK_GAP:
            self.edits[-1] = self.t
        else:
            self.edits.append(self.t)

    def mark_change(self: _Clocked, at: float | None = None) -> None:
        """A change now (or something new from `at`, if later): measured from, and marked."""
        self.changed_at = max(self.t if at is None else at, self.changed_at)
        self.mark()

    def clear_run(self: _Clocked) -> None:
        """The record, the last change and the marks cleared (a reset's)."""
        self.record.clear()
        self.changed_at = 0.0
        self.edits.clear()  # in place: a model's may be its stepper's (`LiveMass.edits`)

    def since_change(self) -> tuple[np.ndarray, np.ndarray]:
        """The record's samples after the last change (`changed_at`): (t, columns)."""
        return after(self.record, self.changed_at)

    def drive_periods(self) -> int:
        """The drive's whole periods since the last change (its phase the record's last column)."""
        _, y = self.since_change()
        return int((y[-1, -1] - y[0, -1]) / TWO_PI) if len(y) > 1 else 0

    def at_drive(self, columns: slice, periods: int) -> tuple[np.ndarray, int] | None:
        """Each of the record's `columns` as a phasor at the drive, x = Re(X e^{iφ}), and the periods it's fitted
        over: the last whole `periods` since the last change (fewer if that's all there is; None under one)."""
        _, y = self.since_change()
        whole = min(periods, self.drive_periods())
        if whole < 1:
            return None
        phase = y[:, -1]
        keep = phase > phase[-1] - whole * TWO_PI
        X, _ = phasors_on(phase[keep], y[keep][:, columns])
        return X, whole


@dataclass(frozen=True)
class EnergyRow:
    name: str
    value: float  # J
    role: str  # its color, as a theme role's name


@dataclass(frozen=True)
class EnergyView:
    t: np.ndarray
    stored: np.ndarray  # kinetic + potential
    put_in: np.ndarray  # the drive's work and the hand's
    taken_out: np.ndarray  # by the dampers and friction
    changes: np.ndarray  # the live changes' net: spring work − capture loss − carried off
    rows: tuple[EnergyRow, ...]  # the ledger now
    residual: float  # what the balance misses by (J): rounding
    text: str


def balance(
    t: np.ndarray,
    stored: np.ndarray,
    put_in: np.ndarray,
    taken_out: np.ndarray,
    changes: np.ndarray,
    rows: tuple[EnergyRow, ...],
    story: str,
) -> EnergyView:
    """The books: put in + changes − taken out against stored, at the end, and the sentence "Stored now …: `story`.
    It closes to …", the residual also as a share of the largest row."""
    residual = float(put_in[-1] + changes[-1] - taken_out[-1] - stored[-1])
    scale = max(abs(r.value) for r in rows)
    text = (
        f"Stored now {fmt(float(stored[-1]), 'J')}: {story}. It closes to {fmt(abs(residual), 'J', 2, smallest='p')}"
        + (f" ({number(abs(residual) / scale, 2)} of the largest term)." if scale > 0 else ".")
    )
    return EnergyView(t, stored, put_in, taken_out, changes, rows, residual, text)
