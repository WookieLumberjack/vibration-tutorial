"""What every live model shares (#574 item 1): its record since the last change, and its energy books.

A live model (`live_mass`, `live_pendulum`, `live_bases`, ...) keeps a `SampleBuffer` record and `changed_at`, the
time of the last change that starts something new (the system, the drive, a let-go). `LiveRun.since_change` is the
record after it: the samples stepped under what the reader set last, not the one sample at `changed_at` stepped
before the change (`after`, `side="right"`; the Single oscillator, Pendulums and Forcing took it in, a sample of the
old system, till #574).

Its energy books are an `EnergyView`: the stored energy against what was put in, taken out, and the live changes'
own terms (each jump booked, never smoothed), a row each for the Energy tab's ledger, and the sentence saying how
closely it closes. A model works out its own columns and rows; `balance` does the rest, the same on every page.

Working on it: keep the books' arithmetic here, not in a model: `tests/test_live_run.py` checks it, and each
model's tests check its balance closes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .record import SampleBuffer
from .text import fmt, number


def after(record: SampleBuffer, t0: float) -> tuple[np.ndarray, np.ndarray]:
    """The record's samples after t0 (not at it): (t, columns)."""
    t, y = record.t[: record.size], record.y[: record.size]
    i0 = int(np.searchsorted(t, t0, side="right"))
    return t[i0:], y[i0:]


class LiveRun:
    """A live model's record (`record`) and the time of its last change (`changed_at`), which it sets."""

    record: SampleBuffer
    changed_at: float

    def since_change(self) -> tuple[np.ndarray, np.ndarray]:
        """The record's samples after the last change (`changed_at`): (t, columns)."""
        return after(self.record, self.changed_at)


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
