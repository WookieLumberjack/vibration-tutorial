"""What a page shows, worked out without Qt: its curves, markers, axis ranges and readout texts.

A page's widget does three jobs: it reads its controls, works out what to show, and draws it. A view
model is the middle job on its own, as plain functions from the page's settings (its trial dataclass, the
same one `practice_state()` returns and `load_setup` takes) to frozen dataclasses of NumPy arrays and
strings. The widget then only binds: controls → trial → view → `setData`/`setText`, with the colors
picked from the theme by what each curve is.

So a page's readouts can be tested as the reader sees them, without a QApplication, and its plots drawn
somewhere else (a practice problem's "read the plot", a handout).

Working on it:

- No Qt here, nor pyqtgraph, nor anything from `gui/` (`tests/test_view_models.py` imports every module
  in a fresh interpreter and checks none of them is loaded).
- One function per panel or tab, so a page still works out only what shows (the start-up's run, say).
- A view holds what's drawn, not how: no pens or colors (those are the theme's, at draw time).
- A page that runs keeps what the run measured in a plain object here too (`duffing.Record`), which the simulator's
  stretches go into; the frame loop, its budget and the Start/Pause stay the page's. A function the frame calls
  (`duffing.live`) takes views of the record and allocates only what it draws.
- A page gets one when it's next worked on, not all at once: Isolation (`isolation.py`) and Duffing & Mathieu
  (`duffing.py`) so far, and the parts two pages share: the Components tab's (`components.py`, the Gyroscope and
  the 3D rigid body) and Vibro-acoustics' slow tabs' work (`vibroacoustics.py`). #478's live pages share
  `live_mass.py` (one mass stepped and changed as it runs, its energy balance), `grips.py` (a drag on the body to
  m, k, c), `free_body.py` (the forces on the body as arrows) and `recorder.py` (a frequency response built from
  the live run); their colors are theme roles' names, `style.role`'s. `sdof.py` is the Single oscillator's (its
  damper's four laws matched and run live, a Zener arm by `core/arm_mass.py`), `damping.py` its laws' own panels. `pendulum.py` is Pendulums' (#478 Phase 4), stepping `live_pendulum.py` (a pendulum changed as it swings, Jθ' kept). `live_isolation.py` is Vibration isolation's machine on its mounts, live (#478 Phase 4: driven by its unbalance or its floor, the speed run up and down, a dwell's T). `live_forcing.py` is Forcing an oscillator's mass, live (#478 Phase 4: hit, pushed, pulsed or driven by a periodic wave as it runs; a pulse's peak, the harmonics and Duhamel's integral measured from the run). `integration.py` is Numerical integration's (#478 Phase 4), stepping `live_integration.py` (the true motion in closed form, two schemes' runs stepping it, a step at a time, changed as they run; the spectral plots built from the runs' own steps). `record.py` holds what a running
  page records (`SampleBuffer`, the chain's `History`); `plot.Curve` is a line's or a marker's points; `text`
  formats numbers as the pages do (`number`, `fmt`, `entry`: never e-notation).
"""
