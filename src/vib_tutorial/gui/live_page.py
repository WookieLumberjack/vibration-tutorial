"""The run shell every live page shares (#574 N2): the GUI twin of `view_models/live_run.py`'s `LiveRun`.

A page on the page standard (`docs/page-standard.md`) runs its body live in a `FrameLoop` and takes `LivePage` as a mix-in
(`class SdofPage(QtWidgets.QWidget, LivePage)`). It gives the loop its methods (`_tick`, `_runs`, `_sim_t`), the
run button its slot (`_on_run`), the tests their `step(duration)`, and the one rule for when the reader has
played (`_check_played`). The page fills in hooks; each has a default:

- `_advance(duration)`: run the body on by `duration` s of simulated time (`self.live.advance`).
- `_measure()`: what's measured after each advance (a dwell's point, a pulse's peak): nothing by default.
  `_measure_stepped()`, the same in a test's `step`, where a page that measures every so often measures each
  slice (Forcing's `_measure(force=True)`).
- `_before_draw()`: what's settled before a frame or a test's step draws (a drag's held-back redraw): nothing
  by default.
- `_draw_live(frame=...)`: what moves, drawn; `frame` is True from the loop, False after a test's step.
- `_drawn_after_step()`: anything a test's step draws besides (the tab showing): nothing by default.
- `_held()`: a grip is held, so a test's step stops there: False by default.
- `_run_t()`: the run's clock, in the units `_advance` takes (`self.live.t`; a page whose model runs at a pace of
  its own, Continuum and Frame builder, keeps its run's time at 1×). The budget, a test's step and "played" all
  count on it.
- `_resumed()` / `_paused()`: what else Start and Pause do; Pause shows the scrub over the record's last
  `SCRUB_SPAN` s by default (`_show_scrub`), if the page has one.

A frame (`_tick`) is the run at the page's speed, capped to `FRAME_BUDGET` of computing at the cost seen so far
(`core/stepping.Budget`: a stiff or fast case runs slower than asked rather than dropping frames), then measured,
checked for play and drawn. A page that budgets by steps rather than seconds (3D rigid body's spin, Random
vibration at 100×) overrides `_frame(duration)`.

A test's `step(duration)` runs the same hooks in slices of `STEP` s (each page's measuring grid: a dwell's
recorder wants several a period) until the time is up or a grip is held, then draws as a frame would.

The reader has played once the run has gone on `PLAYED_AFTER` s past their first change (`_handled_at`, on
`_run_t()`'s clock; None until they change something): their Things to try's predictions are offered from then
(`TrialBox.set_played`).

Working on it: every live page's tests drive `step`; `tests/test_live_page.py` checks the shell on its own.
"""

from __future__ import annotations

import time
from typing import Any

from ..core.stepping import FRAME_BUDGET, Budget
from . import frame_stats

PLAYED_AFTER = 2.0  # s of run after the reader's first change: they've handled it, predictions on


class LivePage:
    """A live page's run shell (see the module). The page sets `running`, `live`, `loop`, `trials`, `speed` and
    `_handled_at`, and `scrub` if it scrubs."""

    PLAYED_AFTER = PLAYED_AFTER
    STEP = 0.05  # s: a test's step's slice
    SCRUB_SPAN = 10.0  # s of record the scrub reaches back over

    live: Any
    running: bool
    loop: Any
    trials: Any
    speed: Any
    _handled_at: float | None
    _budget: Budget

    # ------------------------------------------------------------- hooks
    def _advance(self, duration: float) -> None:
        self.live.advance(duration)

    def _measure(self) -> None:
        pass

    def _measure_stepped(self) -> None:
        self._measure()

    def _before_draw(self) -> None:
        pass

    def _draw_live(self, frame: bool = False) -> None:
        raise NotImplementedError

    def _drawn_after_step(self) -> None:
        pass

    def _held(self) -> bool:
        return False

    def _run_t(self) -> float:
        return float(self.live.t)

    def _speed(self) -> float:
        return float(self.speed.currentData())

    def _resumed(self) -> None:
        pass

    def _paused(self) -> None:
        if getattr(self, "scrub", None) is not None:
            self._show_scrub()

    # ------------------------------------------------------------- the loop's
    def _runs(self) -> bool:
        return self.running

    def _sim_t(self) -> float:
        return float(self.live.t)

    def _tick(self, dt: float) -> None:
        self._frame(dt * self._speed())

    def _frame(self, duration: float) -> None:
        """A frame's run: `duration` s, capped to the frame's budget, then measured, checked and drawn."""
        if not hasattr(self, "_budget"):  # a page whose own step budgets keeps one; the rest get theirs here
            self._budget = Budget()
        duration = min(duration, self._budget.allows(duration, FRAME_BUDGET))
        began = time.perf_counter()
        before = self._run_t()
        self._advance(duration)
        stepped = time.perf_counter()
        if self._run_t() > before:
            self._budget.spent(stepped - began, self._run_t() - before)
        self._measure()
        self._check_played()
        measured = time.perf_counter()
        self._before_draw()
        self._draw_live(frame=True)
        frame_stats.part("step", stepped - began)  # the frame's split, for the frame log (free when off)
        frame_stats.part("measure", measured - stepped)
        frame_stats.part("draw", time.perf_counter() - measured)

    def step(self, duration: float) -> None:
        """Run on by `duration` s of simulated time at once (tests), measuring and drawing as the frames would."""
        end = self._run_t() + duration
        while self._run_t() < end - 1e-9 and not self._held():
            self._advance(min(self.STEP, end - self._run_t()) + 1e-12)
            self._measure_stepped()
        self._check_played()
        self._before_draw()
        self._draw_live()
        self._drawn_after_step()

    def _check_played(self) -> None:
        if self._handled_at is not None and self._run_t() - self._handled_at >= self.PLAYED_AFTER:
            self.trials.set_played()

    # ------------------------------------------------------------- Start and Pause
    def _on_run(self, on: bool) -> None:
        self.running = on
        scrub = getattr(self, "scrub", None)
        if on:
            self._resumed()
            if scrub is not None:
                scrub.hide()
            self.loop.start()
        else:
            self._paused()

    def _show_scrub(self) -> None:
        r = self.live.record
        if r.size > 1:
            end = float(r.t[r.size - 1])
            self.scrub.show(end, max(float(r.t[0]), end - self.SCRUB_SPAN))

    scrub: Any
