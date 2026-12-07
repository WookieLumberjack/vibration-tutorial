"""`gui/live_page.LivePage` on its own: a fake page with no Qt, its hooks counted (#574 N2)."""

from types import SimpleNamespace

from vib_tutorial.gui.live_page import LivePage


class Fake(LivePage):
    STEP = 0.1

    def __init__(self) -> None:
        self.live = SimpleNamespace(t=0.0)
        self.running = False
        self.loop = SimpleNamespace(started=0, start=self._started)
        self.trials = SimpleNamespace(played=False, set_played=self._set_played)
        self.speed = SimpleNamespace(currentData=lambda: 2.0)
        self._handled_at: float | None = None
        self.calls: list[str] = []
        self.hold_at: float | None = None

    def _started(self) -> None:
        self.loop.started += 1

    def _set_played(self) -> None:
        self.trials.played = True

    def _advance(self, duration: float) -> None:
        self.live.t += duration
        self.calls.append("advance")

    def _measure(self) -> None:
        self.calls.append("measure")

    def _held(self) -> bool:
        return self.hold_at is not None and self.live.t >= self.hold_at

    def _draw_live(self, frame: bool = False) -> None:
        self.calls.append("frame" if frame else "draw")

    def _drawn_after_step(self) -> None:
        self.calls.append("tab")


def test_a_frame_runs_at_the_speed_then_measures_and_draws():
    page = Fake()
    page._tick(0.01)
    assert abs(page.live.t - 0.02) < 1e-12
    assert page.calls == ["advance", "measure", "frame"]


def test_a_step_runs_in_slices_until_the_time_is_up_or_a_grip_holds():
    page = Fake()
    page.step(0.35)
    assert abs(page.live.t - 0.35) < 1e-9
    assert page.calls.count("advance") == 4
    assert page.calls[-2:] == ["draw", "tab"]
    page.hold_at = 0.5
    page.step(1.0)
    assert page.live.t < 0.65  # stopped at the grip


def test_played_counts_from_the_first_change():
    page = Fake()
    page.step(5.0)
    assert not page.trials.played  # not handled: never played
    page._handled_at = page.live.t
    page.step(page.PLAYED_AFTER - 0.2)
    assert not page.trials.played
    page.step(0.3)
    assert page.trials.played


def test_start_starts_the_loop_and_pause_does_nothing_without_a_scrub():
    page = Fake()
    page._on_run(True)
    assert page.running and page.loop.started == 1
    page._on_run(False)
    assert not page.running
