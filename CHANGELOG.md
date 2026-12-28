# Changelog

What changed in each release, in brief. The pull requests have the detail, and each
[release](https://github.com/WookieLumberjack/vibration-tutorial/releases) lists them. What's merged but not
yet released is under *Unreleased*. A pull request that changes what the app does adds its line as a fragment in
[`changelog.d/`](changelog.d/README.md), which `scripts/changelog.py` folds in here; a release, about monthly or
when a group of pages is done, folds them and renames *Unreleased* to its version.

## 0.5.0 (2026-12-28)

Polish after the port (#950 B1–B7): the notes are exported and served by the app itself, with KaTeX throughout; F6 and F7 bring a pointer and ink for presenting; grips, the window and empty plots read better; a running page draws at most 60 times a second, and a large window's height goes to the plots.

- On a tall window a page's plots take its height, where 18 pages left a band empty under capped plots (Single
  oscillator among them), and a right-hand pane can be dragged wider on a wide screen, to nearly half the window;
  the docs' screenshots are taken again, B7's changes included (#950)
- Presenting and handling: F6 puts a pointer on the page and F7 ink (drag to draw; Esc clears it); a grip shows the
  open hand and a halo under the pointer, the closed hand while held. The window keeps its place and size, has a
  minimum size and an icon. The stub Theory tabs are gone (the notes are in the browser, F1); an empty plot says
  "Nothing yet" with no 0-to-1 numbers; a stopped rotor no longer shows "motion ×62,000,000"; the first-visit strip
  names F1 only where there are notes; a mass's label is never drawn under 12 px; every plot has a name a screen
  reader reads, and every page fits 1280×800 with the course list open (#950 B7)
- A running page is drawn at most 60 times a second, so a 120 Hz display no longer halves each frame's time;
  Substructuring's Time response and Back expansion now wait for Start and pause on Space, as other live runs do,
  and Modal coupling's swinging shapes pause on Space; paused, neither page keeps redrawing. A long curve is thinned
  for drawing, its peaks kept (#950 B6).
- The served notes keep their address from one run of the app to the next, so a bookmark or a restored tab works again
  once the app is running; Try it and Practice it say in the page whether the app took them ("Opened in the app", or
  "start it" when it isn't running); the pages' files load without stalling, and fonts and KaTeX come from the browser's
  cache (#950 B3).
- The notes' inline maths is typeset by KaTeX, as the display equations are, so the two look alike; a number written
  with a thin space (18 200) no longer shows a stray backslash (#950 B2).
- The notes in the browser: lines about 75 characters long, no title shown twice, a quiz's verdict said in words for a
  screen reader, the answers printed, symbols reached by Tab, and search finding a Greek letter by its name ("zeta") and
  a dash by any dash (#950 B2).
- The notes are exported by the Rust now (`cargo run -p vib-notes -- <folder>`), so the release needs no Python:
  the same pages, each page's Check yourself asked by the same problems as the app's Practice window (#950 B2).
- Every number box is one control now, drawn as a framed text field: a click types a value, a drag on its label (or on
  the field with Ctrl, Cmd on a Mac) changes it, and its tooltip is read out by a screen reader (#950 B1).

## 0.4.0 (2026-12-27)

The course is the egui app alone (#950 Phase A): the Python app is retired, and the download is the Rust app, 15–19
MB, for Windows, macOS and Linux. The Python stays in the repository as the course's content, the reference models
the Rust is checked against, and the notes' export.

- Every page's tabs pane scrolls, so a long caption under a plot can be read to its end; a plot's legend that covers data in every corner gets room above the data where it fits; State-space modes' plane titles fit their planes (#950 A11).
- Fixed what some pages showed wrong: the Rotor builder's forces on a rotor at rest and its Campbell branches joined across their gaps; Simulation's raw `<sub>` in an axis label and its crowded energy bars; Shock's spectrum keeping the last pulse's curve and its wrapped "Duration:"; the Gyroscope's empty Potential tab on the table; Active control's earlier points from the other feedback law; Diagnostics' "From 0.04883 rpm"; and OMA's "missed" before any fit (#950 A11).
- Free-body diagrams fit their pane: rows no longer run into each other and values no longer run together or off the edge, at 1440 px and in a 1280 px window; there, a time plot and its diagram stack rather than squeeze the plot, the run bar's note keeps to one line, and the body's labels stay clear of the wall. Duffing's Defaults leaves it at rest, as it opened (#950 A11).
- The Python app's code is gone: `gui/`, its tests and the scripts that drove it (parity, Mac timings, font metrics). The Python package keeps the course's content, its reference models and the notes' export, with no Qt; CLAUDE.md and the code layout describe the egui app (#950 A12).
- The Python app is no longer built or published: the release is the egui app alone, the PyInstaller packaging and the `vib-tutorial` command are gone, Qt is an optional dependency group the notes' export doesn't need, and the Frame timings workflow times the egui app (#950 A12).
- The README, *The window*, CONTRIBUTING and the port's parity table describe the egui app; the Keys window names the app's disclaimer and license, each download carries LICENSE, and the keys list says how to reach the last two groups (#950 A9).
- The notes' Check yourself shows each choice problem's options in an order of its own (the right answer was first in 138 of 149), leaves out the trials' predictions (the app asks them after play), a wide equation scrolls in its own box on a phone, and the keys table lists only the egui app's keys.
- The README's and docs' 77 screenshots are retaken from the egui app, drawn headless through wgpu by `scripts/egui_screenshots.py`, with their captions' numbers checked against the new pictures; the Qt screenshot script is retired.
- The nightly runs the Rust crates' tests on macOS and Windows too, treats a Windows launch that paints nothing as a failure, and runs a build again when it only lost its runner.
- The egui app's muted text (notes in the run bar, hints, secondary labels) is drawn in the theme's muted color, at 4.5:1 or more on every theme; egui's own faded text was 2.9:1 in Light.
- The release's downloads are the egui app, named `vib-tutorial-*` (no longer "preview"), its macOS bundle **Vibration Tutorial.app**; the app shows its version in its title and its Keys window, and the release notes say progress starts over.
- The egui app's plots have the right-click menu: copy or save their curves as CSV, save the plot as a PNG, and hold or clear one plot's curves. Files go to your Downloads folder.
- The egui app's Projector theme draws lines twice as wide and markers larger, on the plots and the drawn bodies, as the Python app's does.
- The egui app presents: F5 folds every page's controls, then its tabs too, then brings them back (the course list folds while presenting, and Show panes brings everything back); Size, beside Theme, draws the whole app larger at once (Ctrl+= / Ctrl+- / Ctrl+0 step it) and is remembered.
- The egui app's Simulation strip follows the motion again with Auto-scale on (it stayed at its at-rest span), and holds its range with Auto-scale off; plots on Fatigue, Virtual modal test, Quarter-car, Signals and Variability that fit their y axis only some frames no longer keep a stale range.
- The browser notes' fonts are WOFF2, the IBM Plex Sans and STIX Two Text projects' own files: 0.9 MB instead of 1.8 MB (#915).
- Each page of the browser notes ends with Check yourself: its Things to try's predictions and its practice problems, to answer right there, each wrong choice saying why and each answer's working a click away (#915).
- The browser notes fold a derivation away under its summary, to open when wanted (and opened for printing); the first are Jeffcott's gyroscopic moment and energy balance and Modal coupling's one-entry modal mass (#915).
- In the browser notes, a symbol from the page's notation table says what it means and its units when the pointer is over it, with a link to its row in the glossary (#915).
- The browser notes have a search box on every page and the contents: it finds the sections holding every word typed, and works offline (#915).
- The browser notes print as the notes alone, in Light whatever the theme on screen: no course list or contents, no equation or figure split across pages, and each link out printed with where it goes (#915).
- The notes' goals have their *Try it* and *Practice it* links again: the egui app serves the notes to the browser from this computer only, and a link sets up the page's trial, or opens its problem in Practice, in the app (#915).
- egui: Machinery diagnostics' Gear & bearing tab no longer stalls a frame every quarter second (its spectra by a
  mixed-radix FFT, 110 ms down to about 9 ms on a 4 s record), and the frame-timing report no longer reads a run that
  ended or the app's own start-up as a slow page (#922).
- The course ends with a closing note in Active control's notes, and the egui app shows a one-time strip pointing to it once every page is done.
- The egui app recaps a group once every page in it is done, and Practice can review a group: a round of its problems mixed together, with new numbers, counted as reviewed.
- The egui app's course list shows each group's progress: "n/N" pages done, and a ✓ once all are; the run bar's group name carries it too.
- FRF matrix notes: transfer paths, ranking each mount's contribution (and why the larger path isn't always the
  culprit), finding interface forces, and blocked forces (#689 C-18).
- Single oscillator notes: damping layers, a structure's loss factor as its parts' weighted by strain energy, the free
  layer (Oberst) with numbers on a steel bar, and the constrained layer (#689 C-20).
- Jeffcott rotor notes: five parts instead of four ("Beyond the classic case" takes spin, supports and the shaft's
  mass), sweeping through a critical under its own heading, the phase convention beside balancing, and the gyroscopic
  figure with the idea it shows (#689).
- The exported notes for a screen reader and a keyboard: each figure a named image in a `<figure>`, its caption a
  `<figcaption>`, the notation tables captioned with scoped headers, and a skip link past the course list (#915).
- The exported notes read like a site: the course down the side, a contents list and the pages either side on
  each page, an `<h1>` title, the "Before this page" sections as chips, and larger figures (#915).
- The exported notes follow the app's theme (it opens them with `?theme=`), or the system's light or dark: one
  stylesheet holds every theme's colors, and the figures paint with them rather than baked-in Light colors (#915).
- The egui app's displacement strips fit their own swing again after a visit to Torsional: each page's plots keep
  their own ranges, where a plot named alike on another page shared them and froze the strip flat, reading meters
  (#910).
- The exported notes typeset their equations with KaTeX, shipped beside them in `notes/katex/`, so they work offline,
  and the equations can be selected, searched and copied, with MathML for screen readers; the notes shrink from
  about 15 MB to 5 MB (#915).
- The egui Coordinates & bases plane draws its x₁ and x₂ axes across the whole view: on a wide window they
  stopped at ±60 mm (#910).
- The notes and tips no longer send an egui reader to a Theory tab or Theory window it doesn't have: they say
  "the notes" (F1), the egui app's keys list leaves out the Python app's own keys, and Notes, when the notes are
  missing, says to keep the notes folder beside the app (#915).
- The egui app opens the notes from a folder whose path has spaces or accents, and on Windows, and the Practice
  hint's *Read it in the notes* lands at its section in any browser (#915).
- The egui app shows a frame-rate overlay when started with `VIB_FRAME_STATS=1`, as the Python app does, and while
  `--timings` runs its scenarios, which now open with the pages panel folded (#910).
- The rotor pages' 3D view (both apps) draws the rotor about where gravity holds it, as its orbits are (#910): under
  gravity it drew the sag, hundreds of times the whirl, at the whirl's magnification, and Partial rub's shaft (in
  the egui app, its supports) landed far off the view.
- Coordinates & bases (both apps): the plane's grid fills the view however far v₁ turns toward v₂ (#910). It drew at
  most twelve lines a side, which skewed arrows crowd into a band down the middle; it now draws every line that
  reaches the plane, up to 150 a side, each across the whole view.
- The egui app's Rotor measurements keeps up again (#911): the rotor's criticals and the steady 1X curve are
  worked out once a run, and the controls' check once a change, not every frame (a frame took 0.3 s on the Bode
  tab, now about a millisecond). Machinery diagnostics' cracked shaft steps about five times faster: the rotor's
  matrices are built once a system, not at every speed of a run-up, and the crack's turning stiffness once a
  stretch of run.
- The egui app's Continuous systems scrubs: a time strip under the bodies follows the continuum and its mesh at
  0.4 of the length (on a plate, a dot), and paused, a press or drag on it draws the bodies as they were then. Every
  page with motion now scrubs but four, on purpose: FRF matrix, Random vibration, Signals and Vibro-acoustics.
- Jeffcott and Rotor stability: a run asked for less than one of the rotor's steps no longer loops for ever, as
  Bearings' no longer did.
- The egui app's Rotor builder scrubs: its Response tab gains a time strip of the probe's x over the last two
  seconds, and paused, a press or drag on it draws the rotor and its whirl as they were then (the forces stay at
  the pause: the kept shapes have no velocities).
- The egui app's Frame builder scrubs: paused, press or drag across the Response tab's trace to see the frame as it
  was then, its members' forces colored (the supports' reactions aren't drawn there: the record keeps no
  accelerations).
- Bearings: a run asked for less than one of the rotor's steps no longer loops for ever (the timing runs and tests
  could hang there).
- The egui app's P key plucks a page's body: hold P and it's pulled out and held, let go and it swings (18 pages; on
  Jeffcott, Rotor stability and Bearings it's a hand's push, held while P is down); on a page with nothing to
  pluck, P says what does move it. A page at rest ends the run bar on a muted note of how to set it going.
- The egui app keeps the Things to try you've tried between runs, and ticks a page in the course list (✓) once
  every goal on it is met: each goal's trial tried and its problem solved, as the Python app ticks its goals.
- The egui app opens a page you haven't seen before with a strip over it: the pages it builds on (each a link),
  its first goal with a Try it button that sets up that trial, and F1 for the notes. It shows once a page, ever,
  and closes with ✕ or when you move on.
- The egui app keeps its theme, the pages you've shown and the practice problems you've solved between runs, in
  `egui-settings.json` in your settings folder (or `$VIB_SETTINGS`); a file it can't read is put aside, not
  written over.
- Practice: **Rotor stability** gains a seal's onset problem, **Bearings** two (the magnets' net stiffness, the
  film's cross-coupling), **Rotor measurements** two (a band filter's width, whether a ramp is slow enough) and
  **Substructuring** a prediction on Guyan's back expansion, in both apps: every page now has at least 6 problems and
  2 predictions, and a test keeps it so.
- **Coordinates & bases** gains two practice problems (a mode's shape with unequal masses; each mode's share of a
  pluck's energy), and **State-space modes** three (a complex shape's lag, the swings before a mode halves, an
  overdamped pair's ζ) and a prediction on its heavier dampers' lag, in both apps.
- **The glossary** lists the notes' 58 abbreviations after the symbols (FRF, MAC, LSCF, PSD, SRSS, BPFO, …), each
  with what it stands for and the page that first uses it.
- **The notes**: every page after the first opens on the earlier page it builds on, as the page standard asks.
  Vibration isolation, FRF matrix, Modal coupling, Torsional vibration, Machinery diagnostics, Operational modal
  analysis and Test planning gain that line; Deriving the equations names the two pages its bodies come from.
- **The egui app**: every model's modes come from one eigensolver, faer's QR algorithm at every size. A model of
  128 or more degrees of freedom (the Rotor builder's shaft on a fine mesh) used faer's divide and conquer, which can
  land a stiff mesh's low modes up to 2 × 10⁻³ off the Python's; the Python app is unchanged.

## 0.3.0 (2026-12-25)

The course in Rust, as a preview (#689 item 14): every page now also runs in an egui app, offered beside the
Python app, which stays the main download for this release.

- **The egui app (preview):** all the course's pages, live, with Practice, Defaults and the notes (opened in the
  browser). A 15–19 MB download that opens its first window in about a second, against 87–114 MB and about
  3 s for the Python app. Each page's port was checked side by side against the Python's on every tab
  (`docs/port-parity.md`), and its numbers against the Python's golden fixtures. Tell us what differs: the
  next release is planned to make it the only download.
- **Frame timings for both apps:** `scripts/egui_timings.py` times the egui app as `scripts/mac_timings.py`
  times the Python, and `scripts/compare_timings.py` runs both back to back into one table.
- **Model updating**: when the auto-MAC's off-diagonal terms all round to zero, the Sensors tab's note named the
  pair of test modes round-off made largest, which differed by computer ("modes 3 and 2" on one, "2 and 3" on
  another); it now looks at each pair once and names the first of a tie, the same everywhere, in both apps.
- **Self-excited vibration**: as the page opened, the scale bar under the block read 570 µm, from before its first
  fit; it reads the 33.8 µm it's drawn at.
- **Self-excited vibration**: a tap's fit took a real pole for a mode whenever round-off gave it a tiny positive
  imaginary part, landing a ζ of 1; it now keeps only poles that oscillate, so the wing past flutter lands its two
  growing modes the same way on every computer.
- **Fluid–structure**: a mass under 1 kg reads in grams (the cylinder in air read "9.5 mkg"), and the *Several
  tanks* problem counts its tanks as whole numbers (it read "carries 2.0 identical liquid dampers").
- **Duffing & Mathieu**: the pump's noise is drawn with the egui app's generator, so both apps pump from the same
  noise. The pumped linear spring's growth now lands at 0.0497 ω<sub>n</sub>, Floquet's 0.0498 to 0.2 %.
- **Vibro-acoustics**: during a sweep, the slice's sound was labeled with the next band's frequency, and its axes
  worked out for it, rather than the band it landed at. The measured velocity's axis now reads its unit right (mm/s
  or µm/s, where it read "mmm/s").
- **Random vibration** and **Fatigue**: the random shaking is drawn with the egui app's generator, so both apps shake
  the same for a seed. Fatigue's minute on the opening bracket now counts 4620 cycles, a damage of 0.00307 and a life
  of 5.43 hours, 10 % short of Dirlik's 6.01; the notes say a minute's count is one sample, and another seed reads
  several percent either way. Random vibration's twenty-minute run reads 0.898 g RMS at the last mass.
- **Quarter-car**: the road is laid with the egui app's generator, so both apps drive the same road. The minute's
  drive on the opening car reads 1.46 m/s² at the body (it was 1.45), 10.2 mm of travel and ±24.5 % of the tire's
  load.
- **Shock and earthquakes**: the transient, the noise, a synthesized pulse's delays and the earthquake records are
  drawn with the egui app's generator, so both apps fire the same record for a seed. The earthquake runs move a
  little: on ground C the base shear in the run is 223 kN (it was 208), the isolated building's first story carries
  56 kN.
- **Variability & localization**: a tuned ring's pair of modes at one frequency is drawn the same way on every
  computer, as a cosine wave and a sine wave round the ring; which turn of the pair showed, and with it the mode's
  participation number at some orders, used to depend on the machine's linear algebra.
- **Variability & localization**: with only the dampers scattered, the Scatter tab's table reads σ = 0 for every
  mode, as the note says; it showed round-off (2.22×10⁻¹⁶ Hz). A tuned ring's blades, all alike, name blade 1 the
  worst in the readout, not whichever round-off put on top.
- **Variability & localization**: the scattered chains and the mistuning patterns are drawn with the egui app's
  generator, so both apps show the same ring for a seed. The numbers move a little (mode 1's spread 0.0152 Hz; the
  band at the peak from 0.56), the forced ring's more: the 1 % pattern's worst blade peaks at 1.25, and the worst of
  12 patterns reaches 1.68 at 5 %.
- **Operational modal analysis**: the clock no longer jumps when a live change alters the sample rate (a heavier mass,
  a softer spring); it carried on from the old step's count at the new step.
- **Virtual modal test**: the Friction box changes the chain's friction as it runs, and turns it off; once on, it
  used to stay at its first value whatever the box read.
- **Virtual modal test**: a live change that lowers the sample rate (a heavier mass, a softer spring) no longer
  jumps the clock and the time plots forward; time runs on from where it was.
- **Torsional vibration**: the critical-margin problem no longer draws a mode at 50 Hz with a running speed of
  1500 rpm, which put the 2× critical on the running speed (a 0 % margin no answer could be marked right for).
  A drive train's order tracker skips an order at 0 Hz instead of raising an error.
- **Frame builder**: a real mode's MPD on the Formulations tab reads 0°, not round-off such as 7.32×10⁻¹⁴°;
  the damper spec's goal reads an undamped frame's first ζ as 0 %, not −1.95×10⁻¹³ %.
- **Numerical integration**: the exact update's row reads its period as exact, not a round-off error such as
  1.1×10⁻¹⁴ % short.
- **Substructuring**: a reduced model's rigid-body mode reads 0 Hz with no damping ratio, not a round-off
  frequency with a spurious one (ζ 0.028 on a chain with no first spring); a mode shape whose largest entries tie
  takes the first's sign on every machine; a damping coupling of round-off size reads as none. An exact model's
  errors read 0 %, not round-offs such as −2.46×10⁻¹³ % that differed from machine to machine.
- **Modal coupling**: a 2-DOF frequency that is the chain's to round-off reads an error of 0 %, not
  −1.13×10⁻¹⁴ % (B on no spring); a sweep no longer adds the current point beside a grid point it already sits on.
- **Rigid body on mounts**' free-body diagram reads a net force or moment that cancels as 0, not round-off such as
  2.36×10⁻⁶ nN (the box let go in pitch with the disc spinning).
- **FRF matrix** opens its Forces tab on Tikhonov, its state's default, rather than the plain inverse; the decades
  G's singular values span leave out one that is round-off (H11's read 14.4, now 2.81).
- **FRF matrix**'s *as few modes as will do* problem: a mode with a node in the cell holds 0 % of its static
  compliance, and with every mode ticked the error reads 0 %, not round-offs like 6.67×10⁻³⁰ % that differed from
  machine to machine.
- **Rotor measurements reworked** (#705):
  - a single mode to measure first, before the Rotor builder's rotor;
  - the polar plot drawn as an instrument draws it, and the end view with the shaft, its heavy spot, bow
    and high spot;
  - each fit method draws what it read; LSCF's stabilization diagram with a pole table, picks and the
    columns it used; LSRF beside it for comparison;
  - the swept fit stoppable, and shown as it works;
  - kept fits and kept MACs to compare settings; the MAC tab at the checked sensors with their AutoMAC;
  - the tracker's settling time and band, and which tracker reads a fast critical right.
- **A trial picked before you play keeps its prediction**, and its note shows in the Theory once seen.
- **The notes export** has a KaTeX mode; every equation parses in it.
- **Simulation & modal analysis**: a mode whose largest entries tie (the uniform chain's second) is scaled by
  the first of them, so its sign is the same on every machine; a free chain's rigid-body mode reads 0 Hz, and its root λ = 0 (not ±7×10⁻¹⁴).
- **3D rigid body** and the **Gyroscope**: the equations at an instant write an entry that rounds to zero as
  0, not −0.00000, and a rotation's entries of 1 to the same places on every machine.
- **State-space modes**: a real mode's shape on the Matrices tab reads 0° (or 180°) between the masses, not a
  rounding error's tiny angle.
- **The Rotor 3D view** shows each support's springs both ways.
- **Under the hood:** PySide 6.12.1; a nightly full test run on all three platforms; frame timings split
  into stepping, measuring and drawing; golden fixtures for the Rust models; every GUI test's windows
  freed and checked by one fixture.

## 0.2.0 (2026-12-20)

Every page rebuilt to one standard (#478): what a page teaches now runs live on screen and is found by
handling it, not read off a finished plot.

- **The page standard:**
  - each page's body is drawn and runs live, stepped as it goes, with its time histories beside it;
  - forces show on a live free-body diagram beside the body; a body that turns or moves in the plane is
    drawn as itself, cut free;
  - the first plot of a kind (an FRF, a spectrum, a PSD, transmissibility) is built from the live run, by
    dwelling or sweeping, before later pages show many;
  - mass, stiffness, damping, friction, the drive and the base change while it runs, on the body and in
    the boxes, and the motion carries on by the physics, each change marked on the trace;
  - Things to try come after the system, and predictions come after you've played, about a case you
    haven't tried;
  - about eight controls in view, at most three tabs and the Theory, five to eight trials a page.
- **New pages:**
  - Forcing an oscillator (Transient response and Periodic forcing merged);
  - Coordinates & bases;
  - State-space modes;
  - Rotor stability and Bearings (from the Jeffcott rotor page);
  - Rotor measurements: the Rotor builder's rotor run up and coasted down, read by probes and pedestal
    transducers, its criticals fitted by half-power, phase slope, circle fit, LSCF or a swept fit that
    models the run at its ramps.
- **Pages merged or retired:** Damping models (into the Single oscillator), Energy methods (retired),
  Complex modes (into the Simulation page and the Virtual modal test), Beams & plates (into Continuous
  systems), Seismic response (into Shock and earthquakes, formerly Shock spectrum), Nonlinearity &
  forces (into the FRF matrix's Forces tab and the Duffing notes).
- **Rebuilt throughout:** the Rotor builder has pedestals under its bearings, and Rotor measurements
  runs its rotor; the testing pages measure live systems (a chain hammered, shaken or left to
  ambient forces, a model updated against its test, a bladed ring, a rotor run up); the derivation page
  uses a disc on a sliding block; numerical integration runs two schemes side by side on a live body.
- **Notes:** each rebuilt page's notes revised with it, every number they quote tied to a test.
- **Code:** each page's state, trials and problems in a Qt-free view model, ready for another front end;
  the app's text in US English; the unused background analysis process and lazy tabs retired.

## 0.1.5 (2026-11-17)

- **New pages:**
  - Gyroscope;
  - Rigid body on mounts;
  - Deriving the equations;
  - Frame builder;
  - Test planning;
  - Nonlinearity & forces;
  - Rotor builder;
  - Vibro-acoustics & SEA;
  - Fluid–structure.
- **Practice window:** problems with new numbers each time on most pages, predict-then-run, and
  tune-to-a-spec problems.
- **Notes:**
  - every page's notes brought to one quality bar: typeset equations, figures drawn in the
    theme, a symbols table, worked examples checked by the tests, and further reading with
    checked editions;
  - the Theory window, with search across the notes and a glossary of symbols;
  - one text size for every Theory view (Ctrl+= / Ctrl+-).
- **Guidance:**
  - a first-run *How a page works*;
  - a course map with progress and four shorter paths;
  - the app reopens on the page last shown;
  - one way to start a page's motion (Start / Pause, Space).
- **Presenter mode:** a *Size* box scales the whole app to 125–200 % for a projector.
- **Speed:** more Rust kernels, a shared frame loop on every page, the rotor's analysis and
  slow controls (Nonlinearity & forces, Seismic, Vibro-acoustics, Variability) off the UI
  thread, faster wide lines, and Duffing at 50× back to 60 fps.
- **Code:** ruff and mypy over the whole package, with a pre-commit hook. The large pages are
  split into smaller modules. The GUI tests free their windows. The README is split into
  `docs/` pages, with screenshots that a test keeps working.
- **Interactive lessons** (the second audit, #316):
  - predict first: most trials ask a question before they run, and each page's notes open
    with three goals;
  - on-page challenges with a live pass or fail; drag a value on a plot (lines, dots, the
    s-plane's poles);
  - a moving body on the One mass pages, and step-through trials;
  - hover crosshairs with linked time cursors, and a scrub back through a paused run;
  - hold a plot's curves in grey to compare;
  - a Present view, with the trial's note large;
  - one run bar along the window's foot.
- **Consistency:** next and previous page keys, matching units, every tab's name shown at
  1280 px, and legends kept off the data.
- **Fixed:** errors both course audits found in the notes; a deadlock in the rotor's analysis
  worker that hung the macOS builds.

## 0.1.4 (2026-10-28)

- The app opens on the course's first page, and the Theory notes can be popped out into a
  window of their own.

## 0.1.3 (2026-10-27)

- **New pages:**
  - Operational modal analysis;
  - Continuous systems;
  - Random vibration;
  - Complex modes;
  - Model updating;
  - Shock spectrum;
  - Duffing & Mathieu;
  - Torsional vibration;
  - the One mass group and Signals & spectra;
  - twelve more, from the first course audit.
- **The pages grouped into a course,** with links between their notes and one-click
  *Things to try*.
- **Rotor:** a rotor–stator rub and the Newkirk effect.
- **Speed:** the first Rust kernels (oil film, friction, rub), the frame-timing overlay
  (`VIB_FRAME_STATS`), and plots that paint once a frame.
- The window fits a 1280 px screen.

## 0.1.2 (2026-10-12)

- **The Jeffcott rotor page:**
  - Bode, polar and waterfall plots;
  - stability;
  - bow;
  - balancing in one and two planes;
  - an overhung disc;
  - fluid-film and magnetic bearings;
  - an asymmetric and a cracked shaft;
  - its notes audited and extended.
- **Coulomb friction on the masses:** stick-slip, and a describing-function FRF.
- Acceleration measured on the virtual modal test.
- Pages built when first opened, and the strip chart decimated incrementally.

## 0.1.1 (2026-10-01)

- Fixed an intermittent macOS crash in the GUI tests; macOS builds again.

## 0.1.0 (2026-09-27)

The first release: the chain simulator with classical and state-space modal analysis, the
FRF matrix, substructuring (Craig–Bampton and free-interface), modal coupling, the virtual
modal test with modal parameter extraction, the presets, colour themes, and standalone builds
for Linux, Windows and macOS.
