# The page standard

Every page in the course meets this standard. It came from the curriculum rebuild (#478, 2026-11-21 to 2026-12-20),
which rebuilt all 39 pages to it. It holds for a new page, and for an existing page when it is reworked. CLAUDE.md
keeps the short form; this is the full one, with the reasons.

**Why.** Before the rebuild, the early pages worked out their response in advance and played it back, and Things to
try came first on every page, so the reader clicked through a prescribed sequence instead of discovering anything.
The test, in the user's words: if a set of PowerPoint slides could teach the page, the program adds nothing. The
course is for self-study first (with a presenter mode for two peers), so the program has to do the guiding.

## The nine items

1. **The body is on screen and runs live.** The thing that moves is drawn: a mass, a bob, a string, a beam. It is
   stepped as it runs (a `stepping.Stepper`, FOH where it's linear), not worked out in advance and played back. A
   drag changes what happens from then on; nothing is a cursor over a precomputed plot. Each time history shows the
   thing it is the displacement of. The Single oscillator is the model.

2. **What's hidden is drawn on the body.** Forces are a live free-body diagram beside the body, which is drawn held
   still: a row per force, its symbol and size in a column that never moves, only the arrows turning and growing (a
   diagram drawn on the moving body couldn't be read as it ran, #488). A body that turns or moves in the plane is
   drawn as itself, cut free. The same goes for reference frames, the center of mass and offsets.

3. **Each kind of plot is built by hand once.** The first time a kind of plot appears (an FRF, transmissibility, a
   spectrum, a PSD), the reader builds it from the live run, by dwelling or sweeping, before a later page shows many.

4. **Discovery comes from handling the system, not from a task.** The reader changes the system while it runs and
   sees the result at once; prompts can't stand in for that.
   - **Change it on the fly.** The mass, the spring and the damper (and friction, the drive, the base) change while
     it runs. The motion carries on from where it is, with no reset and no re-run. Wherever possible the change is
     made on the body (drag the mass bigger, stretch the spring stiffer); the boxes are a second way in.
   - **Changes obey the physics** (below). Where the physics gives a jump, the page shows the jump and its energy.
     It never smooths a change to look right.
   - **Before and after, together.** The trace, the free-body diagram and the readouts change at the instant of the
     change, and the trace keeps what came before, the change marked. Held curves (H) compare two runs.
   - **Nothing in the way.** A control is never more than one move away, and never hidden in a trial or a tab. No
     Apply buttons, no waiting.
   - **Then predict, observe, explain.** Once the reader has played, a question takes what they saw to a case they
     haven't tried ("4× the mass halved the frequency; what does 9× do?"). They run it, and the note ties the result
     back to what they did. A light prompt may point somewhere worth playing, but it's an invitation, never a gate.
     No text gives a result away before the reader could have seen it. The Theory is the reference afterwards, not
     the way in.
   - **Things to try comes after the system.** A page opens on its system; its trials are setups to go back to.
     Then Practice.

5. **It builds on the last page's system,** and says so on the page in one line: what it builds on and what it's
   needed for. A new system arrives only as an application.

6. **One goal.** About 8 controls in view, at most 3 tabs (the notes open in the browser, not in a tab), 5–8
   trials. These are targets, not caps: a page over them says why (the Single oscillator took in Damping models
   whole, so it has 16 trials).

7. **The view-model template.** State, trials and problems in a Qt-free module; one pure function per panel;
   controls bound declaratively (`bindings.py`), so Defaults round-trips by construction. A page that follows the
   chain holds it in a state inheriting `view_models/chain_state.py`'s `ChainFields`.

8. **Its notes meet the quality bar** (#218; the Single oscillator, #229, is the model), and are revised with the
   page, not after it. CLAUDE.md's *Notes* section lists what that takes.

9. **Ready for another front end.** The course may move to a Rust/WebAssembly front end (#689), so a page keeps
   nothing in Qt that another front end would have to rediscover:
   - view models return plain data: arrays, numbers, strings, colors as theme roles' names;
   - state, trials and problems survive a JSON round trip (`core/plain.py`);
   - interaction logic (what a live change keeps, how a grip maps to m, k and c, the recorder) is in the view
     model, not in Qt handlers: the widget forwards events and draws;
   - live pages step through `Stepper`, with the step in `vib-kernels` (Rust) where it's hot;
   - notes need nothing from Qt: they export as static HTML and SVG (`native/notes`, `vib-notes`).

   `tests/test_readiness.py` checks it, a `tests/readiness/<page>.py` a page.

## Live changes obey the physics

An instantaneous change can't in general keep both momentum and energy, so each change is a physical event, and
what it costs or adds is its own term in the energy balance (`Simulator.set_system`; `core/simulator.py`'s
docstring and its tests hold the rules):

- **k changed:** x and v carry on (no impulse, momentum kept). The potential energy jumps by ½Δk·x², the work of
  whoever changed the spring.
- **c changed:** x, v and the energy carry on; only the rate of loss changes.
- **Mass added:** the added mass brings no momentum: a lump at rest is captured and sticks. Momentum is kept,
  v′ = mv/(m + Δm), and ½mv²·Δm/(m + Δm) is lost in the capture: nothing at the end of a swing, most at mid-swing.
- **Mass removed:** the piece leaves at the body's speed: v carries on, and the piece takes its momentum and kinetic
  energy with it.
- A drag on a grip is a run of small changes, each by these rules. The new value takes effect at the next step
  boundary, where the FOH update is rebuilt, so it stays exact.

## Pages that follow the chain

FRF matrix, Modal coupling and Substructuring work on the chain the Simulation page sets up and show what's
computed from it, not a body of their own running live; that was decided page by page in the rebuild (Substructuring
keeps its six tabs). They meet items 5–9.
