"""Helpers the test modules share (#409 S-14).

`advance_for(sim, duration, piece)` runs a simulator on by `duration` s past its cap on steps a call
(`MAX_STEPS_PER_ADVANCE`): it calls `advance` until the time is reached, in pieces of at most `piece` s if
given, and returns each call's samples. It stops early if a call takes no step (under a step left).
`preset(name)` is the Simulation page's preset whose name holds `name`. `pick_trial(page, name)` picks a page's
Thing to try as the reader would, answering its prediction if it asks one. `frames_on(widget)` turns on the
frame loops under a widget, which start held still under the tests (`gui/frame_loop.py`), for a test of the
loops themselves.
"""

from __future__ import annotations

import math


def advance_for(sim, duration: float, piece: float = math.inf) -> list:
    """Each `sim.advance` call's samples until `duration` s have passed (see the module)."""
    out: list = []
    end = sim.t + duration
    while sim.t < end - 1e-12:
        r = sim.advance(min(piece, end - sim.t))
        t = r.t if hasattr(r, "t") else r[0]
        if not t.size:
            break
        out.append(r)
    return out


def preset(name: str):
    """The preset whose name holds `name`."""
    from vib_tutorial.core.presets import presets

    return next(p for p in presets() if name in p.name)


def pick_trial(page, name: str) -> None:
    """Pick the Thing to try `name` as the reader would, answering its prediction if it asks one (#316 B3)."""
    box = page.trials
    box.combo.pick(name)
    if box.asking is not None:
        p = box.predictions[box.asking]
        assert p is not None, "asking one"
        box.answer(p.answer)


def frames_on(widget) -> list:
    """Turn on the frame loops under `widget` (held still under the tests) and return them: a test of the loops."""
    from vib_tutorial.gui.frame_loop import FrameLoop

    loops = widget.findChildren(FrameLoop)
    for loop in loops:
        loop.enabled = True
    return loops
