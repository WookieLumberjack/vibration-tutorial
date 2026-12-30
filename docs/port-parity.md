# The egui port's parity

A record of the port (#689 item 14): what each page of the egui app (`native/app/`) has of the Python page it
replaced, every control, tab, plot, key and button, each marked as one of these:

- **ported**: it's there and shows the same;
- **gap**: it was missing or showed differently, to be fixed (none is left: v0.4.0 marked every row ported or dropped);
- **dropped**: left out on purpose, for the reason given.

The Python app was retired after v0.3.0 (#950 A12), so the tables are no longer kept up: they say what the port
matched, as of each page's comparison. `scripts/parity.py` built the evidence (it's in the git history): both apps
put in the same states, as each page opens and a few of its Things to try run on by the same simulated time, shown
side by side on every tab, with the texts only one side showed.

The window chrome the pages share is listed once, under [The shell](#the-shell).

## The shell

| Python | egui | Status |
|---|---|---|
| Group tabs, page tabs | Pages: the course list, folded or shown (#744) | ported, as a list |
| Ctrl+1 … 9, Ctrl+PgDown/PgUp, Ctrl+Shift+PgDown/PgUp | the same | ported |
| Defaults, Ctrl+R | Defaults, Ctrl+R (#746) | ported |
| Practice, Ctrl+F2 | Practice, Ctrl+F2 (#748) | ported |
| Theme box | Theme box | ported |
| The Projector theme: every pen twice as wide, every marker 1.4 times as large (`plot_patches.mkPen`) | the plots' series and every stroke of a drawn body (`look::set_scales`, #950 A3); a page's own markers on a plot (a scrub line, a drive's line) keep their width | ported |
| Theory, F1 (the page's Theory tab) | Notes, F1: the page's notes in the browser; no Theory tab (#950 B7, U-2) | dropped: the notes are exported HTML, read in the browser (step 1) |
| Theory window, Ctrl+F1; Ctrl+F; Alt+← / →; Ctrl+= / − / 0 | the browser's own search, history and zoom | dropped: the notes are in the browser |
| Size box (scales the window, after a restart) | Size (egui's zoom factor, at once; Ctrl+= / − / 0 step it), kept between runs (#950 A3) | ported |
| About: the version, the keys, the disclaimer and the license | Keys: the keys, then the version, the disclaimer and the license (`shell::DISCLAIMER`, #950 A9); LICENSE in each download | ported, in the Keys window |
| Run bar: Start/Pause/Resume, Reset, Speed, the clock | the same; Speed and the clock on the page | ported |
| Run bar: what Start runs, where a page says ("Build H") | the same (`Page::motion_label`) | ported |
| The chain the pages follow: a trial on one replaces it on all, Defaults puts back the one they opened with | the same: the shell keeps it, hands it to a page that follows it as it shows and takes back the one it leaves (`Page::chain`) | ported |
| Run bar: Hold curves, Clear held, H / Shift+H; Defaults clears them | the same (`plots.rs`) | ported |
| A plot's right-click menu: Copy data as CSV, Save data as CSV…, Save image as PNG…, Show all, Hold these curves, Clear held curves; none on an editing canvas | the same but Show all (no plot can be zoomed or panned); the files go to Downloads (the home folder without one), with no dialog, named after the plot, and the run bar says where (`plots.rs`, #950 A4); none on the Frame builder's canvas | ported |
| Hovering a curve reads its value | none | not ported (optional in #950 A4) |
| F5 Present (its three levels), Show panes | the same, the course list folded too; for the session only (#689 decision 7), not kept (`present.rs`, #950 A3) | ported |
| F6 pointer, F7 ink, Esc | the same: the dot and the strokes in the force color, over the page only; Esc taken only while there's a pointer or ink (`ink.rs`, #950 B7) | ported |
| Alt+PgDown / PgUp (next and previous Thing to try) | the same | ported |
| Keys (the list of keys) | Keys | ported |
| Ctrl+Z / Ctrl+Shift+Z (builders only) | the same, on the Frame and Rotor builders (Ctrl+Y redoes too) | ported |

## Single oscillator (`sdof_page`)

Compared with `scripts/parity.py` on 2026-12-22. It covered the opening and four Things to try (Ringing down,
A rotating unbalance, the sweep, Four loops), on all 5 tabs, in Light and Dark. The fixes PR closed every gap
below except those marked.

### Controls

| Python | egui | Status |
|---|---|---|
| Mass m, Stiffness k, Damping c, Damper | the same | ported |
| The boxes' numbers ("1 kg", "3 × fₙ", "12,500 N/m") | the same (`text::box_text`) | ported |
| A value set into a box is rounded to its decimals (Tune gives 3.183 Hz) | the same (`round_to_boxes`) | ported |
| Input, Force F, Frequency, Unbalance mₑe | the same | ported |
| Tune to fₙ | the same | ported |
| Apply force / Force on: click to stop (bold red, then filled red) | the same (`controls::action_toggle`) | ported |
| Things to try: the combo and its note | the same | ported |
| ◂ ▸ beside the combo | the same | ported |
| fₙ, ζ readout under the boxes | the same | ported |
| Speed:, its box named "Speed" | the same | ported |

### The body and its forces

| Python | egui | Status |
|---|---|---|
| Mass, spring, damper and grips, labeled | the same | ported |
| A faint vertical line between the body's pane and the free-body diagram's | the same | ported |
| Scale bar; paused, it fits the swing at once | the same | ported |
| Scale bar at rest: creeps toward 1 µm with every redraw | holds still until the run starts | dropped: the Python's creep is a quirk, not a feature |
| Free-body diagram: its column, rows 0.32 apart, the body filled in the mass's color, the net on it | the same | ported |
| Screen-reader names: "The mass on its spring and damper, moving", "The forces on the mass" | the same | ported |

### Plots, on every tab

| Python | egui | Status |
|---|---|---|
| Units with pyqtgraph's SI prefix (mm, mN, mJ, mm/N) | the same (`plots::si_scale`) | ported |
| An empty plot over 0 to 1; a flat series ±0.5 about it | the same | ported |
| pyqtgraph's ticks: the major step from the axis' length, minor labels only while they fit, none sticking out past an end; each decade's 1, 2, 5 on log axes; the lag's 0, 45, 90, 135, 180 | the same (`plots.rs`'s `tick_spacing`, from Rotor stability's PR) | ported |
| The grid: three levels of line at the Python's alpha 0.15, the finer ones fainter | the same (`grid_mark`) | ported |
| Legends in the order added, moved off the data, every law listed even when empty | the same, in egui's four corners: the Python also has the middle of each edge, and above the plot where every spot covers data (the Energy tab's) | ported; above the plot dropped: egui_plot can't place a legend outside the plot |
| A plot's screen-reader name, "⟨y⟩ against ⟨x⟩" | the same | ported |
| The scrub: a line with a diamond on both time plots | the same | ported |
| Poles: red dots 14 px across, draggable | the same | ported |
| none | Storage K′/k against frequency | dropped from the egui: the Python computes it but doesn't plot it |

### Theory tab

| Python | egui | Status |
|---|---|---|
| The notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |

### Known differences the check lists

These show in every run of `scripts/parity.py` and aren't gaps:

- **The run button's name.** The Python's is named "Start or pause"; the egui's reads its label (Start, Pause,
  Resume). The Python's clock is named "Time".
- **The trials combo's name.** The egui names it "Trial" for a screen reader; the Python's has no name.
- **The loop plot's name.** The Python's reads "Force against Displacement x", from the label it was built
  with; the egui's follows the axis, "Damping force".
- **The amplification label** after a trial switches to the rotating unbalance: the egui's reads m|X|/mₑe at
  once; the Python's plot keeps |X|k/F until its frequency response is redrawn.
- **The energy balance's closing error** (of order 10⁻¹⁴ of the largest term) is floating-point noise.
- **Arrow lengths** in the free-body diagram after the check's runs: the egui's scale sees only the last frame,
  as the check steps the page without drawing between frames.

## Pendulums (`pendulum_page`)

Compared with `scripts/parity.py` on 2026-12-22. It covered the opening and five Things to try (A quarter of the
string, Nearly over the top, A rod, A disk on a wire, Inverted on a weaker spring), on all 4 tabs, in Light, and in
Dark for the first two. Past the run bar's names, the texts match.

### Controls

| Python | egui | Status |
|---|---|---|
| Kind (simple, rod, disk on a wire, inverted on a spring) | the same | ported |
| Mass m, Length L or Radius r, Pivot from center, Torsion spring, Gravity g, Damping ζ: each shown for the kinds it applies to | the same | ported |
| A box changed as it swings changes the pendulum live, Jθ̇ kept, the change booked and marked | the same (`LivePendulum::set_pendulum`) | ported |
| J, k_θ, fₙ, T₀, L_eq under the boxes; for a leaning one, why it can't stay at θ = 0 | the same (`pendulum_views::info`) | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play | the same | ported |
| The first trial's Placement: guess the period on the Period tab, the points hidden while you guess | the same | ported |
| Speed (0.1× to 5×) and the clock | under the body, named "Speed", as on the Single oscillator | ported |

### The pendulum and its moments

| Python | egui | Status |
|---|---|---|
| The pendulum drawn as itself: string and bob, rod, disk seen from above, or inverted on its spring; the pivot's hatching; the linearized ghost, dashed | the same (`pendulum_drawn.rs`) | ported |
| Press the body and drag to turn it; let go to swing; its grips (mass, length, pivot, spring) dragged as it runs | the same, the grip taken where the press was, as Qt's | ported |
| The drawing's reach follows the last 4 s of swing | the same | ported |
| The pendulum cut free beside it: forces and moments in one column, sizes rewritten every 0.2 s | the same (`plane_body.rs`, shared with Rotor stability) | ported |
| The kind's label ("Seen from above: the wire at the center") and its values (L, m, k_t), drawn off the view | none | dropped: the Python draws them outside the view, so they never show |

### The run

| Python | egui | Status |
|---|---|---|
| Opens at rest; a trial or a pluck starts it | the same | ported |
| A frame's work held to its budget | the same (`stepping::Budget`) | ported |
| Each whole swing lands its period on the Period tab; one at the same amplitude replaces it | the same (`PeriodRecorder`) | ported |
| Reset: from rest, the periods kept | the same | ported |
| Defaults: the simple pendulum as it opened, the Period tab | the same | ported |
| Practice: ten problems, the pivot's design spec among them | the same (`practice.rs`) | ported |

### Plots

| Python | egui | Status |
|---|---|---|
| Angle θ against time, 20 s, linearized and whole, legend top right, each change marked, the scrub | the same | ported |
| Moment against θ over the swing's reach, the tangent at 0, the angle now | the same | ported |
| Period against amplitude: measured, earlier ones muted; Show the theory: small swing, Duffing's first harmonic, exact; legend top left | the same (`Still::legend_top_left`) | ported |
| Phase plane: the trail over the orbits of constant energy, the separatrix bold | the same | ported |
| Energy: put in, taken out, the changes, stored; the time axis 25 % past now, stepped on as the run outgrows it; the ledger, its squares in the curves' colors | the same | ported |
| Clear points | the same | ported |

### Theory tab

| Python | egui | Status |
|---|---|---|
| The notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, as on the Single oscillator.
- **The boxes' names.** The egui names each box after its label ("Mass m"), as Rotor stability's; the Python's take
  their label as a buddy, which the check doesn't read as a name.
- **The swing plot's minor labels** can differ near a threshold: pyqtgraph's rule takes the plot's height, and the
  egui's is a few px taller (nearly over the top: every 50° against the Python's 100°).

## Vibration isolation (`isolation_page`)

Compared with `scripts/parity.py` on 2026-12-23. It covered the opening and four Things to try (Soft mounts,
Running up through resonance, Two stages, The floor shakes instead), on all 4 tabs, in Light, and in Dark for the
first two. Past the run bar's and boxes' names, the texts match; the readouts agree to the digit (T = 0.0916, 90.8 %
on the soft mounts; 111 N at 560 rpm on the run up; T = 0.038 on two stages).

### Controls

| Python | egui | Status |
|---|---|---|
| Machine: Mass M, Speed, Unbalance mₑe, Inertia block, Run up/down in | the same | ported |
| Run up, Run down: lit while the speed ramps, pressed again to hold the speed; greyed with nothing to do | the same (`controls::action_toggle`); greyed ones fade, where the Python's keep their color | ported |
| What shakes: the machine's unbalance or the floor | the same | ported |
| Mounts: Kind, Static sag δ, Damping ζ, and Damper's spring N or Intermediate mass for the kinds they apply to; the mounts' k, c, fₙ and r under them | the same (`isolation_views::mount_info`) | ported |
| A box changed as it runs changes the machine live, by `isolation.carry`'s rules, the change marked | the same (`LiveIsolation::set_isolator`) | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play | the same | ported |
| Stiff mounts' Placement: guess T on the Transmissibility tab's log axis, the plot emptied while you guess | the same (a Placement's `log`, new in `trials.rs`) | ported |
| Challenge: the three specs, picked to set the page up, each requirement ticked as it's met, Start over and New numbers; met, it counts in Practice | the same (`challenge.rs`, the port's first; `Page::take_solved`) | ported |
| Speed (0.1× to 5×) and the clock with the rpm, ▲ or ▼ while it ramps | under the body, named "Playback speed" as the Python's (Speed is the machine's here) | ported |

### The machine and its forces

| Python | egui | Status |
|---|---|---|
| The machine on its mounts: the unbalance turning, the floor moving when it shakes, the two stages' plate, the block; the force on the floor and the rigid mount's under it, to one scale | the same (`isolation_drawn.rs`) | ported |
| Pull the machine and let go; the grips on its corner, the spring and the damper dragged as it runs | the same, the grip taken where the press was, as Qt's | ported |
| The forces on it in columns, up and down, the net after a rule, the floor's aside on its own scale | the same (`drawn::free_body_columns`) | ported |

### The run

| Python | egui | Status |
|---|---|---|
| Opens at rest; a trial, a pull, Run up or Sweep starts it | the same | ported |
| A dwell lands T once the mounts' ring has died away (every 0.2 s), both ways; Sweep steps the speed from 0.4 to 5 fₙ | the same (`live_isolation::dwell`, `recorder::Sweep`) | ported |
| Reset: from rest, the points kept | the same | ported |
| Defaults: the machine as it opened, the tab kept, the challenge back at its prompt | the same | ported |
| Practice: eight problems, three of them specs | the same (`practice.rs`) | ported |

### Plots

| Python | egui | Status |
|---|---|---|
| Displacement against time, 8 s, the floor's too when it shakes; Force against time, the unbalance's and the floor's, legend; each change marked, the scrub | the same, 1 px as the Python's | ported |
| Transmissibility: points both ways (● and ◆), earlier ones faded; Show the theory: this isolator and plain mounts at ζ = 0, 0.1, 0.3, 0.7; T = 1 and √2 fₙ; the speed's line, dragged to set the speed | the same, the line's ◀▶ drawn near its top | ported |
| Floor force: each turn's largest against speed, the rigid mount's dashed, fₙ dotted, the theory on request; the floor shaking, the machine's motion | the same | ported |
| Design chart: Isolation wanted, its note, Use that sag; the sag each isolation needs against speed, the machine's circle | the same | ported |

### Theory tab

| Python | egui | Status |
|---|---|---|
| The notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, and the boxes' (named after their labels), as on
  Pendulums.
- **The Floor force plot's name with the floor shaking.** The Python's keeps "Force on the floor against Speed" as
  its axis turns to the machine's motion; the egui's is named from its axis: "Machine's motion against Speed".
- **The legends' corners**: the egui's move to the corner with least data under them, as on the other pages.

## Forcing an oscillator (`forcing_page`)

Compared with `scripts/parity.py` on 2026-12-22. It covered the opening and five Things to try (A step, Watch the
convolution build, A pulse half a period long, A square wave at a third, Hammer blows), on all 4 tabs, in Light, and
in Dark for the first two. Past the run bar's and boxes' names, the texts match; the readouts agree to the digit (the
step's 2.7 mm at 2 s both from Duhamel's integral and the run; the rectangle's peak at 1.85 times static; the square
wave's power 89.7 % in its 3rd harmonic; the hammer blows' 2.03 mm).

### Controls

| Python | egui | Status |
|---|---|---|
| Oscillator: Mass m, Stiffness k, Damping c; fₙ, Tₙ, ζ, ω_d and the static deflection under them | the same (`forcing_views::info`) | ported |
| A force: Kind; Force F or Impulse I; Length T or Rise time T for the kinds that have one; Apply, and Let go while a push is held | the same | ported |
| A periodic force: Wave; Height F or Each blow I; Frequency f₀, greyed while tuned; f₀ = fₙ / n (off, 1 to 9); Duty d for pulses; Switch the wave on | the same (`controls::action_toggle`), the tuning box named Harmonic on fₙ | ported |
| A box changed as it runs changes the mass (or the wave) live, the change marked | the same (`LiveForcing::set_params`, `set_wave`) | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play, a Placement on the displacement's plot | the same | ported |
| Speed (0.1× to 5×) and the clock | the same | ported |

### The mass and its forces

| Python | egui | Status |
|---|---|---|
| The mass on its spring and damper; pluck it, or drag the grips on its corner, the spring and the damper as it runs | the same (`drawn::BodyView`, the Single oscillator's) | ported |
| The forces on it held still: spring, damper, the force acting, the hand's while held, the net | the same (`drawn::free_body`) | ported |

### The run

| Python | egui | Status |
|---|---|---|
| Opens at rest; a trial, Apply, the wave or a pluck starts it | the same | ported |
| A pulse applied from rest, alone, lands its peak on the spectrum a period after it ends; the wave's harmonics measured from the steady run (every 0.25 s) | the same (`live_forcing::pulse_peak`, `harmonics`) | ported |
| Reset: from rest, every force off, the spectrum's points kept; a trial starts the spectrum afresh | the same | ported |
| Defaults: the page as it opened, the tab kept | the same | ported |
| Practice: eighteen problems, two of them specs | the same (`practice.rs`) | ported |

### Plots

| Python | egui | Status |
|---|---|---|
| Displacement x and Force f against time, 8 s, each hit a ▲, each change marked, the scrub | the same, 1 px as the Python's | ported |
| Convolution: f(τ) and h(t − τ) flipped and slid, the hits; their product shaded; at the scrubbed instant when paused; τ from the integral's start to 1.25 times past now | the same (`live_forcing::convolution`, `forcing_views::conv_view`) | ported |
| Pulse spectrum: the landed peaks by kind (■ ● ▼) against T/Tₙ on a log axis; Clear points; Show the theory, each kind's curve at this ζ | the same | ported |
| Harmonics: the force's and the response's lines as stems, the series' own lines and \|H\| scaled on request, fₙ dotted; Harmonics (1 to 50) | the same | ported |

### Theory tab

| Python | egui | Status |
|---|---|---|
| The notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, and the boxes' (named after their labels), as on
  Pendulums.
- **The body's scale bar at rest.** The Python's refits the drawing on every redraw, so as it opens, with nothing
  moving, its bar shrinks toward a few µm; the egui's keeps its scale until the mass moves, as the Single
  oscillator's.

## Deriving the equations (`deriving_page`)

Compared with `scripts/parity.py` on 2026-12-22. It covered the opening and five Things to try (Pull the block and
let go, No friction, The disc breaks it loose, A double pendulum in its slower mode, Let go from 120° and 150°), on all
4 tabs, in Light, and in Dark for the first two. Past the run bar's and boxes' names and the derivations (below), the
texts match: the free-body diagrams' rows, the readouts (the floor holding the block with 394 mN of its 589 mN; the
twin 6.07×10⁻⁷ rad away in the slower mode, 0.0013 rad at 4 s from 120°), the constraint forces' notes (|Fₜ| at most
1.74 N, μ ≥ 0.177) and the energy books.

### Controls

| Python | egui | Status |
|---|---|---|
| System: the disc rolling on a sliding block, or the double pendulum; switched, the other starts at rest | the same | ported |
| The disc and the block: Block m₁, Disc m₂, Rolling (a disc, a ring, a slider), Radius r, Wall spring k₁, Wall damper c₁, Axle spring k₂, Axle damper c₂, Floor friction μ; the numbers under them | the same (`deriving_views::disc_info`) | ported |
| The double pendulum: Upper bob m₁, Lower bob m₂, Upper rod L₁, Lower rod L₂, Joint damping c, Gravity g; the numbers under them | the same (`pendulum_info`) | ported |
| A box changed as it runs changes the system live, its momenta kept, the change marked | the same (`LiveDiscBlock::set_system`, `LiveDoublePendulum::set_pendulum`) | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play | the same | ported |
| Speed (0.1× to 5×) and the clock | the same | ported |

### The bodies and their forces

| Python | egui | Status |
|---|---|---|
| The disc on the block drawn to scale, the floor's hold a bar under the block; pluck the block or the disc; grips on the block's corner, the disc's axle and rim, each spring and damper | the same (`deriving_drawn::DiscBlockView`) | ported |
| The double pendulum drawn to scale with its ghost and twin; pluck either bob; grips on each rod and bob | the same (`DoublePendulumView`) | ported |
| Each body cut free beside it, drawn as it is: the block and the disc, the contact force on both, the disc's spin as an arc; or each bob at its rods; sizes rewritten every 0.2 s | the same (`plane_free_body`) | ported |

### The run

| Python | egui | Status |
|---|---|---|
| Opens at rest; a trial or a pluck starts it | the same | ported |
| Scrubbed back, the bodies and their forces as they were at the nearest sample | the same | ported |
| Reset: from rest at t = 0 | the same | ported |
| Defaults: the page as it opened | the same | ported |
| Practice: eight problems, one a prediction whose setup runs on the page | the same (`practice.rs`) | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Equations: Coordinates (or Angles), Lagrange's derivation in a text browser, its matrices a bracketed table, the coupling entries bold | the same, the matrices drawn bracketed beside their names; bold shows as the strong color, as everywhere in the egui's rich text | ported |
| Two ways: the free-body diagrams' derivation; the force of constraint against time, the last 10 s; its note | the same (`contact_view`, `pulls_view`) | ported |
| Energy: put in, taken out, the changes, stored; the ledger and its sentence | the same | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, and the boxes' (named after their labels), as on
  Pendulums.
- **The derivations.** The Python's text browsers are read by their names alone ("Lagrange's derivation", "The
  free-body diagrams' derivation"), so the egui's text, laid out as labels, shows on its side only, its matrices as
  "M = [3, 1; 1, 1.5]"; `tests/golden/deriving_views.json` holds the text to the Python's.
- **The energy sentence's residual**, which is round-off ("It closes to 0.001 pJ" against 0.0034 pJ).

## Coordinates & bases (`bases_page`)

Compared with `scripts/parity.py` on 2026-12-23. It covered the opening and five Things to try (Pluck one mass, The
arrows along the modes, One arrow along x₁, Unequal masses, mass-weighted, Coupled through the masses), on all 5 tabs,
in Light, and in Dark for the first two. Past the run bar's and boxes' names and the matrices (below), the texts
match: the masses', springs' and arrows' labels, the readouts (x = (−32.2, −15.4) mm = −32.2 v₁ + −15.4 v₂ at 3 s;
one arrow at 0°: 3.559 Hz, measured), the plane's and matrices' notes, the frequencies (3.183 and 3.898 Hz; 2.421
and 3.624 Hz unequal), the Coupling tab's notes and triangles' angles (102° apart along the axes), the One arrow
tab's note, and the energy books.

### Controls

| Python | egui | Status |
|---|---|---|
| Two masses: Mass m₁, Mass m₂, Spring k₁, Coupling k₂, Spring k₃, Each damper c; changed as it runs, the change marked | the same (`LiveBases::set_system`) | ported |
| Basis: One arrow (v₁ alone, the masses on a rail), Draw the modes, Mass-weighted plane | the same | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play | the same | ported |
| Speed (0.1× to 5×) and the clock | the same | ported |

### The masses and the plane

| Python | egui | Status |
|---|---|---|
| The two masses between their walls, magnified; pluck a mass (the other held); grips on each mass, each spring and the middle damper | the same (`bases_drawn::ChainView`) | ported |
| The plane: the point and its last 3 s, the arrows v₁ and v₂ (drag a tip: snapped onto a mode or an axis, never onto the other arrow's line), the parallelogram q₁v₁ + q₂v₂, the basis's grid, the modes, the rail; drag elsewhere to pluck | the same, on an `egui_plot` held square | ported |
| The coordinates q against time, the last 10 s, described again whenever the arrows move; the changes marked | the same | ported |

### The run

| Python | egui | Status |
|---|---|---|
| Opens at rest; a trial or a pluck starts it | the same | ported |
| On a rail, its frequency measured every 0.2 s and landed on the One arrow tab | the same | ported |
| Scrubbed back, the masses and the point as they were | the same | ported |
| Reset: from rest at t = 0, the angles measured kept | the same | ported |
| Defaults: the page as it opened | the same | ported |
| Practice: four problems | the same (`practice.rs`) | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Matrices: M, K and C; V and Vᵀ; VᵀMV, VᵀKV and VᵀCV as tables, tinted by block, a coupling entry bold in color; the frequencies and the note | the same, the tables painted (`matrix_table`) | ported |
| Coupling: the energy along each arrow and the cross term, the last 10 s; the sum in bars; the kinetic and potential triangles with their notes | the same | ported |
| One arrow: Show the theory, Clear points; the frequency against the angle, earlier points faded | the same | ported |
| Energy: put in, taken out, the changes, stored; the ledger and its sentence | the same | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, and the boxes' (named after their labels), as on
  Pendulums.
- **The matrices.** The Python's tables are one rich-text label, read cell by cell (its titles join the step above
  them); the egui's are painted, each named as a whole ("K (N/m) = [500, -100; -100, 500]"). Step 4 and the note under
  it are one label in the Python, two in the egui.
- **One arrow's legends.** With one arrow the Python keeps "q₂, along v₂" and "along v₂" in its legends with nothing
  drawn; the egui shows only what's drawn.
- **The energy sentence's residual**, which is round-off ("It closes to 0.02 pJ" against 0.079 pJ).
- **Pulling a mass on the mass-weighted plane** (not a check's state): the Python's `_on_mass_pulled` reads the drag
  in the plane's weighted units, so a pull there lands the mass off the pointer by √(m/m̄); the egui takes the mass
  where it's dragged.

## State-space modes (`state_page`)

Compared with `scripts/parity.py` on 2026-12-23. It covered the opening and six Things to try (Each mass's own
coordinates, The dampers couple the modes of M and K, One state-space mode alone, Heavier dampers: complex shapes, Find
A's modes by hand, Mode 2 overdamped), on all 3 tabs, in Light, and in Dark for the first two. Past the run bar's and
boxes' names and the matrices (as on Coordinates & bases), the texts match: the masses' labels, the start notes
(State-space mode 1: x = (11.7, 30) mm, ẋ = (−47, −18.7) mm/s), the readouts (the pairs' sizes 0.358 and 0.975 mm
at 3 s), the plane's note (the masses 6.7° out of step at most), the shapes' notes and columns (m₂/m₁ = 2.69 at 0°;
λ = −1.07 + 15.2i /s), the modes (2.421 and 3.619 Hz, ζ = 2.35 and 5.02 %), the Matrices tab's steps and the Sizes
tab's note.

### Controls

| Python | egui | Status |
|---|---|---|
| Two masses: Mass m₁, Mass m₂, Spring k₁, Coupling k₂, Spring k₃, Each damper c; changed as it runs, the change marked | the same (`LiveBases::set_system`) | ported |
| The planes' coordinates: each mass, the modes of M and K, the state-space modes, your own | the same | ported |
| Start from: the four buttons, the last start's x and ẋ under them | the same | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play | the same | ported |
| Speed (0.1× to 5×) and the clock | the same | ported |

### The masses and the planes

| Python | egui | Status |
|---|---|---|
| The two masses between their walls; pluck a mass; grips on each mass, each spring and the middle damper | the same (`bases_drawn::ChainView`) | ported |
| The (x₁, x₂) plane: each state-space mode's Re ψ and Im ψ, the ellipse a mode alone traces, the point and its last 2 s; drag to take the masses there | the same, on an `egui_plot` held square | ported |
| The two pairs' planes, each zoomed to its path (grown at once, shrunk past half); drag to set a pair, the other kept | the same | ported |
| The four coordinates against time, the last 8 s, described again in the basis picked; the changes marked | the same | ported |

### The run

| Python | egui | Status |
|---|---|---|
| Opens at rest; a start, a trial or a pluck starts it | the same | ported |
| Scrubbed back, the masses and the planes as they were | the same | ported |
| Reset: from rest at t = 0 | the same | ported |
| Defaults: the page as it opened, your own shapes cleared | the same | ported |
| Practice: three problems | the same (`practice.rs`) | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Matrices: each pair as a shape (m₂'s phasor beside m₁'s; in your own basis dragged, snapped onto A's own, with How near A's own and Back to the modes of M and K); the basis written real (T) or complex (Y); T and T⁻¹AT, the modes, M, C, K and A as tables, tinted by block, a coupling entry in color, the dragged pair's columns lit | the same, the tables painted (`tables.rs`) | ported |
| Sizes: each pair's size on a log axis in both modal bases, the last 8 s, and the note | the same | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, and the boxes', as on Pendulums.
- **The matrices**, as on Coordinates & bases: the Python's are one rich-text label read cell by cell, the egui's
  painted tables each named as a whole ("T⁻¹AT = [0, 15.2, 0, 0; …]").
- **The plots' names.** The Python names the coordinates and Sizes plots with their units ("Coordinates (mm) against
  Time"), the egui without, as on Coordinates & bases.
- **An overdamped pair at zero**, which is round-off: started in mode 2 with mode 1 overdamped, mode 1's pair reads
  2.15×10⁻²⁰ mm in the Python and 4.48×10⁻¹⁹ in the egui.

## 3D rigid body (`rigid_body_page`)

Compared with `scripts/parity.py` on 2026-12-23. It covered the opening and seven Things to try (Spun about the
middle axis, Spun about the greatest axis, An off-center mass tilts the principal axes, Pull the point mass in, A kick
from rest, Euler's rates blow up at the lock, Step it three ways), on all 5 tabs, in Light, and in Dark for the first
two. Past the boxes' names, the brackets and the empty plots' legends, the texts match: the moments and G under the
boxes (4.167, 15.83, 18.33 ×10⁻³ kg·m², G 50 mm along x), the readouts (ω 1.33° from L at 4 s on the middle axis),
the Principal axes tab's tensor and note, the components' note and the equations at the instant (t = 3.992 s, B,
I, L = Iω, dL/dt + ω × L = τ and how closely they agree), the orientation four ways (φ = 29.2°, θ = 48.3°, ψ = 92.6°;
φ̇ = 7.67 rad/s; χ = 127°), the Energy tab's ledger and the drift note.

### Controls

| Python | egui | Status |
|---|---|---|
| Body: Shape, Mass, Side a, b, c (a radius and a length for a cylinder, a radius for a sphere), the moments and G under them; changed as it turns, L kept | the same (`LiveRigidBody::set_body`) | ported |
| Point mass: Mass, At x, y, z | the same | ported |
| Let go: Spun about, Rate, Nudge | the same | ported |
| Kick: About, Size, the Kick button | the same | ported |
| Show: Vectors L, ω, τ; Principal axes; ω's path | the same | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play | the same | ported |
| Speed (0.1× to 5×) and the clock | the same | ported |

### The body

| Python | egui | Status |
|---|---|---|
| The body in 3D about G: lit faces toward the viewer, its lines on the visible side, its own axes from the shape's center (d from G), its principal axes (or the one it was nudged off) dashed, L, ω and τ, ω's trail in space and its path on the body, the point mass and G; drag off it to turn the view, double-click to reset | the same (`rigid_drawn::BodyView`); a sphere's gradient as shaded rings | ported |
| The grips: the faces' rings (out or in: the side), the corner's (up: the mass), the point mass's dot; a drag across the body let go kicks it | the same | ported |

### The run

| Python | egui | Status |
|---|---|---|
| Opens at rest; a trial, a kick or a drag across the body starts it | the same | ported |
| Its steps a frame budgeted (`stepping::Budget`): a fast spin plays slower than asked rather than stall the window | the same | ported |
| Reset: from the start at t = 0, held there | the same | ported |
| Defaults: the page as it opened | the same | ported |
| Practice: ten problems, the slow-flip spec among them | the same (`practice.rs`) | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Principal axes: the body held still and a frame x′, y′, z′ to turn by its arrows' tips, clicking onto the principal axes within 4°; Back to the body's axes; the tensor in the frame as a table, its products in bold; the note | the same (`rigid_drawn::FrameView`, `tables.rs`) | ported |
| Components: Show, In axes, Over; the components against time with |·| dashed; the note; the equations at an instant, the line dragged to pick it while paused | the same, the brackets painted (`equations_ui.rs`) | ported |
| Energy: the balance and the ledger, the changes marked | the same | ported |
| Orientation: the start's Euler angles; the orientation four ways at the instant; Step it three ways, the two log plots and the note | the same | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |

### Known differences the check lists

- **The boxes' names**, as on Pendulums.
- **The brackets.** The Python's equations are one rich-text label read cell by cell; the egui's brackets are painted,
  each named as a whole ("[4.167, 0, 0; 0, 8.333, 0; 0, 0, 10.83]").
- **The empty drift plots' legends.** Before *Step them* the Python's legend names the five curves; the egui's has
  none until there are curves.
- **The energy's residual**, round-off: "closes to 0 J" in the Python, a few 10⁻¹⁶ of the largest term in the egui.

## Simulation & modal analysis (`sim_page`)

Compared with `scripts/parity.py` on 2026-12-23. It covered the opening and six Things to try (Resonance building up,
Non-proportional damping: mode 3 released, A complex mode, released, One damper, from nothing to rigid, Friction: a
straight-line decay, Vibration absorber), on all 4 tabs, in Light, and in Dark for the first two. Past the run's
buttons, the opening note and the boxes' names, the texts match: the modal table both ways (1.105, 3.183, 4.877,
5.982 Hz; ζ 0.0174 to 0.0940; λ₅ = −5.433 + 29.66i with ζ 0.1802), the notes under it, the energy (96.7 J stored and
151 J in and out after 6 s at resonance; 377 mJ released for the complex mode), the FRF's title and curves (the
absorber's antiresonance, the chain without it dashed, friction's describing function at 10 N) and the Damping tab's
points and note (the locked joint's 1.42, 3.97, 5.74 Hz).

### Controls

| Python | egui | Status |
|---|---|---|
| System parameters: Preset (and its note), Number of masses, Defaults, Copy row 1 → all, m, k, c and F<sub>f</sub> for each mass, Static / sliding friction; changed as it runs | the same (`Simulator::set_system`) | ported |
| Excitation: Input (a force or the ground), Apply to, Type (step, harmonic, pulse, chirp), Amplitude, Frequency and Tune to, Pulse length, Sweep and Sweep time, Log sweep; the force button | the same | ported |
| Simulation: Speed, Plot window, Fit window (cycles of a mode), Auto-scale, the clock | the same | ported |
| Simulation: Pause/Run and Reset | the run bar's | dropped: see the shell |
| Things to try: the combo, its note, ◂ ▸; predictions after play | the same | ported |

### The chain

| Python | egui | Status |
|---|---|---|
| The chain: the wall (moving with the ground), a spring and a dashpot to each mass, the masses sized by their mass, the scale bar, the force's arrow; magnified to the motion | the same (`chain_drawn::ChainView`) | ported |
| A mass dragged and let go: the rest of the chain in static balance (with friction, where friction holds it), time held still, the arrow the hand's force | the same (`chain::drag_shape`) | ported |
| The energy: stored now and the balance since the reset, or each mode's share | the same (`sim_drawn::energy_bars`) | ported |
| The strip chart: physical, modal, energy or element-force coordinates over the force or the ground; the live changes marked; paused, a press looks back | the same | ported |

### The run

| Python | egui | Status |
|---|---|---|
| Runs from the start, the force switched by Space | opens at rest waiting for Start, as every ported page; the force button, a release, a mass let go and a trial set it going | dropped: the egui shell gives Space to Start/Pause |
| Its steps a frame budgeted (`stepping::Budget`) | the same | ported |
| Reset: from rest at t = 0, the force off | the same, held there | ported |
| Defaults: the page as it opened | the same | ported |
| Practice: sixteen problems, the two specs among them | the same (`practice.rs`) | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Modal analysis: Method; the table (a row picked); the note; the shapes (animated, the picked one wide, its envelope in state space) and, in state space, the complex plane with its table of \|ψ\| and phase; Animate, Initial displacement, Release selected mode | the same | ported |
| Frequency response: Compare with the chain without its last mass; friction's note; \|X/F\| or \|X/X<sub>g</sub>\| and the phase, the modes dotted, the drive dashed | the same | ported |
| Damping: Damper, Show the curves, Clear points; each mode's ζ against c, a point a value, the earlier chain's hollow; the note | the same; the sweep worked out in the frame, not a worker | ported |
| Damping: the c axis's log ticks, 1, 10, 100, 1000 at the tab's width | the same: a log axis labels its 2s and 5s only where a decade has the room | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |

### Known differences the check lists

- **The run and Space.** The Python's Pause, Run, *[Space]* on the force button and its opening note ("Press Space
  to switch the force on") are the egui's Start in the run bar and "Press Apply force".
- **The boxes' names**, as on Pendulums.
- **The Damping tab's ζ axis**: pyqtgraph scales it ("ζ (×0.001)"); the egui's reads ζ as it is.
- **The chain's scale after a jump.** The Python check draws once after the run, the egui after each slice of it, so
  the magnification (which grows slowly) has grown further in the egui.

## FRF matrix (`frf_page`)

Compared with `scripts/parity.py` on 2026-12-23. It covered the opening and six Things to try (A driving point (H22),
A force at a node, Truncate the high modes, Two forces at once, Opposite signs, two antiresonances anyway, Measure
where the force is), on all 4 tabs, in Light, and in Dark for the first two. Past the boxes' names and the grid's
painted labels, the texts match: every header (the static compliance's 0.0025 m/N and each mode's share, 43.1 %,
33.3 %, 18.4 %, 5.2 % at H11), the modes' boxes (1.11, 3.18, 4.88, 5.98 Hz), the Antiresonances tab's constants and
notes (H22's antiresonances at 1.97, 4.50 and 5.15 Hz) and the Forces tab's notes (Tikhonov at α = 0.0251 from m4's
acceleration: off by 5.05 %, the singular values over 3.06 decades).

### Controls

| Python | egui | Status |
|---|---|---|
| Number of masses (the course's chain resized), Show, Modal terms; a link to the Simulation page | the same; the link a note | ported |
| Modes included in the sum: a box each (its swatch, frequency and ζ), All, None, First (the first so many), Draw each mode's term in the grid too | the same | ported |
| Response and forces: Response of, Unit forces at (a box each), the note | the same | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play | the same | ported |

### The grid

| Python | egui | Status |
|---|---|---|
| N × N small plots of H<sub>jk</sub>: the full solution, the ticked terms' sum dashed, each term if asked; the driving points shaded; F at m<sub>k</sub> over each column, x<sub>j</sub> by each row; the selected cells outlined | the same, painted (`frf_page::grid_ui`) | ported |
| A click selects a cell; Ctrl+click adds its force in the row | the same | ported |
| The y axis: decades on a log one, 180° on a phase | the same | ported |

### The run

| Python | egui | Status |
|---|---|---|
| Build H on the run bar: the terms summed from one to all, a step each 0.9 s; Pause holds it, Resume carries on; Reset sums them all | the same | ported |
| Defaults: the page as it opened, the tab kept; the chain the pages follow back to the one they opened with | the same | ported |
| Practice: thirteen problems, the two specs among them | the same (`practice.rs`) | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Selected: the header (what the sum misses, the static compliance and each mode's share, colored); the cell large, its terms, their sum and the full solution, the natural frequencies dotted, the worst band shaded | the same | ported |
| Antiresonances: the header (each mode's constant); the cell undamped, its terms, their sum and the antiresonances; damped, the antiresonances marked; the note | the same | ported |
| Forces: Force, Lasting, Sensor reads, Noise, Solved by, log₁₀ α or Keep q, α at the corner, α from the noise; the force against the true one, the L-curve (its ticks at powers of ten), the Picard plot; their notes | the same | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |

### Known differences the check lists

- **The boxes' names**, as on Pendulums; the mode and force boxes are named by their text.
- **The grid's labels** (F at m<sub>k</sub>, x<sub>j</sub>, the axis and Frequency [Hz]): painted in both, and read
  only from the egui's.
- **The plots' titles**: the Python's are part of each plot, read as one text; the egui's are labels above them.
- **Fixed in the Python on the way**:
  - it opened its Forces tab on the plain inverse, the solver box's first item, though its state's default is
    Tikhonov;
  - the decades its singular values span counted one that is round-off (2.8×10⁻¹⁷ for a displacement at the force's
    own mass): it now cuts at NumPy's rank tolerance.

## Rigid body on mounts (`mounts_page`)

Compared with `scripts/parity.py` on 2026-12-23. It covered the opening and five Things to try (Level with the center
of mass: six pure modes, Tilted to the focus: decoupled again, Run up through the modes, A tilted crank: the torque
roll axis, The disc's spin: pitch and yaw split), on all 4 tabs, in Light, and in Dark for the first two. Past the
boxes' names, the texts match: the modes table (7.96, 7.96, 8.47, 9.79, 15.9, 16.2 Hz as it opens; roll at 7.56 Hz
once focused), the forces on the box (m a = 544 µN and I α = 2.21 N·m on the focused box; 116 N and 16.8 N·m on the
run up at 2250 rpm), the readouts and the tabs' notes.

### Controls

| Python | egui | Status |
|---|---|---|
| Box: Mass m, Length l, Width w, Height h, Center of mass ahead | the same | ported |
| Mounts: Fore and aft, half s<sub>x</sub>; Either side, half s<sub>y</sub>; Below the center of mass d; Tilt toward the middle β; Stiffness along, k<sub>a</sub>; Across over along, ρ<sub>s</sub>; Damping ζ; the focus's note under them | the same (`mounts_views::focus_note`) | ported |
| Disc: Load, Speed, Unbalance mₑe or Torque τ (the load's own), Axis tilt γ, Its inertia J<sub>p</sub>, Run up/down in; Run up and Run down, lit while the speed ramps, pressed again to hold it | the same (`controls::action_toggle`) | ported |
| A box changed as it runs changes the box live, by `rigid_mounts.carry`'s rules, the change marked | the same (`LiveMounts::set_layout`, `set_drive`) | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play | the same | ported |
| Speed (0.1× to 5×) and the clock with the rpm, ▲ or ▼ while it ramps | under the body, named "Playback speed" as the Python's | ported |

### The box and its forces

| Python | egui | Status |
|---|---|---|
| The box on its mounts in 3D, its motion magnified (× N under it): the floor, where it rests (dotted), the springs, the disc turning and its axis, the elastic center's cross, the torque roll axis for a torque; drag off the box to turn it, double-click to put it back | the same (`mounts_drawn::MountView`) | ported |
| Pull the box and let go; the grips: the center of mass, the front mount's foot (depth and track) and top (tilt), the disc, the end of its axis, a corner (the mass) | the same, the values rounded as the boxes hold them | ported |
| The forces on the box: their sizes in a column in their colors, the moment under them; the box's outline held still with each force's arrow where it acts, in the view's turn | the same (`mounts_drawn::forces_ui`) | ported |

### The run

| Python | egui | Status |
|---|---|---|
| Opens at rest; a trial, a pull, a row of the table or Run up starts it | the same | ported |
| The six modes at the speed now: frequency, each coordinate's share of the energy, how hard the load drives it, the cells shaded; a click lets the box go in the mode; updated every 0.2 s as the speed moves; its note | the same, painted (`mounts_page::table_ui`) | ported |
| Reset: from rest, the disc stopped, the points kept | the same | ported |
| Defaults: the page as it opened, the tab kept | the same | ported |
| Practice: twelve problems, two of them specs | the same (`practice.rs`) | ported |

### Plots

| Python | egui | Status |
|---|---|---|
| The translations (m) and the turns (rad) against time, 6 s, each change marked, the scrub | the same, their units SI-prefixed as pyqtgraph's | ported |
| Frequencies: Against, Show the curves, Clear points; a point a mode each time the system changes (against the speed, as the spinning disc runs up), colored by its main coordinate, earlier ones faded; the value now, the focus's tilt | the same | ported |
| Elastic center: the roll and pitch planes, square: the box, the mounts and their lines of action, the center of mass and each plane's elastic center; the note | the same | ported |
| Floor force: each turn's largest force against the speed (krpm), all four mounts' and each one's, the unbalance's own dashed, the modes' speeds dotted, the theory on request; the note rewritten every 0.1 s as it runs | the same | ported |

### Theory tab

| Python | egui | Status |
|---|---|---|
| The notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |

### Known differences the check lists

- **The run button's and trials combo's names**, and the boxes' (named after their labels), as on Pendulums; the
  table's rows are buttons named "Let the box go in mode n".
- **The Frequencies plot's name.** The Python's keeps the name it opened with ("… against The mounts' depth below the
  center of mass (mm)") as Against changes; the egui's follows its axis.
- **The strips' axes**: the Python's units-only labels aren't read by the check; the egui's are.
- **The legends**: one column in the egui's, in the corner with least data under it, as on the other pages.
- **Fixed in the Python on the way**: its free-body diagram printed a net force that cancels as round-off (m a =
  2.36×10⁻⁶ nN with the box let go in pitch, the disc spinning); a sum below 10⁻⁹ of its terms now reads 0, in both.

## Modal coupling (`coupling_page`)

Compared with `scripts/parity.py` on 2026-12-23. It covered the opening and five Things to try (An absorber is
already a 2-DOF model, Two equal halves, A light half, tuned, The wrong mass for A, A mode left out (8 masses)), on
all 5 tabs, in Light, and in Dark for the first two. Past the controls' names and the tables' cells, which the check
reads only on the egui side, the texts match: the summary (joined, 1.117 and 3.339 Hz as it opens), the shapes'
titles (error +1.07 %, MAC 0.999; −13.7 %, MAC 0.634 with a mode left out), the sweeps' and the FRF's titles and
notes, and the Matrices tab's steps.

### Controls

| Python | egui | Status |
|---|---|---|
| Number of masses (asks for the course's chain with that many) | the same | ported |
| Split after: a button a mass, the split's marked ✂ | the same, named "Split after m*n*" | ported |
| Mode of A, Mode of B (each side's modes and frequencies); a row of the subsystems' table clicked | the same | ported |
| Mass of A's oscillator; Add B's residual mass to A | the same | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play | the same | ported |
| The link to the Simulation page's elements | a note, as on FRF matrix | changed |

### The left column

| Python | egui | Status |
|---|---|---|
| The schematic: A and B on their own, then the equivalent 2-DOF system, its masses' labels | the same, painted | ported |
| The summary: the two modes, f<sub>B</sub>/f<sub>A</sub>, μ, what they become, strongly or weakly coupled | the same | ported |
| The 2-DOF model against the chain (error colored, low MAC flagged), its note; the equivalent oscillators; A and B on their own, the masses each oscillator takes in bold | the same (`coupling_views`' rows), headers with their tips | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Veering & splitting: Sweep (B's frequency or the mass ratio); the chain's frequencies (thick: the two paired), the 2-DOF model's dashed, A's and B's alone dotted, the current point circled under "now"; the note | the same | ported |
| Mode shapes: each 2-DOF mode on the chain over the chain's mode it stands for, the split marked; the chain's mode swinging, its nodes marked | the same; it swings while the tab shows, and Space pauses it (the run bar) | ported |
| Drive-point FRF: Force and response at (A's tip or B's); the chain, the 2-DOF model, A and B alone, the 2-DOF frequencies dotted | the same | ported |
| Matrices (step by step): the nine steps, the matrices tinted by block, the term-by-term tables with their totals; the notes' notation table at the end | the same; the notation is the notes' (Notes, F1) | changed |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened, the tab kept | the same | ported |
| Practice: eleven problems, one a spec | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The tables' cells and the split buttons' names**: the check reads neither on the Python side.
- **The axes' labels** are plain text in egui: f<sub>B</sub> / f<sub>A</sub> reads "fB / fA".
- **The legends** draw a dot for each series, not a stroke of its line, as on the other ported pages.
- **A swing's phase**: each app's shapes are caught at their own point in the cycle.

## Substructuring (`cms_page`)

Compared with `scripts/parity.py` on 2026-12-23. It covered the opening and five Things to try (One substructure:
Guyan, Cut at m4, one mode each, Cut at m4, two modes each, Free interface: Rubin, Three methods compared), on all 7
tabs, in Light, and in Dark for the first two. Past the controls' names and the tables' cells, which the check reads
only on the egui side, the texts match: the summary (2 DOFs instead of 4 as it opens, +2.71 % its largest error),
the mode's title (error +0.191 %, MAC 1.000), the FRF's title, the methods' header and convergence title, the
basis's titles, the live tabs' headers and chains' titles, and the Matrices tab's steps.

### Controls

| Python | egui | Status |
|---|---|---|
| Number of masses (asks for the course's chain with that many) | the same | ported |
| Method: Craig–Bampton, Rubin, MacNeal | the same | ported |
| Interfaces at: a button a mass, a cut marked ✂ and bold | the same, named "Interface at m*n*" | ported |
| Modes kept in each substructure (its color), what it keeps and the next; Guyan / Fewest modes, All modes | the same | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play | the same | ported |
| The link to the Simulation page's elements | a note, as on Modal coupling | changed |

### The left column

| Python | egui | Status |
|---|---|---|
| The schematic: the substructures banded, each spring in its substructure's color, the boundary masses outlined bold, their marks, the force at the tip | the same, painted | ported |
| The summary: the reduced model's size and coordinates, what kind of reduction, its largest errors | the same | ported |
| The reduced model against the chain (a row picked: the mode drawn); the substructures on their own (a row clicked: drawn over the coupled mode, again to clear), its note | the same (`cms_views`' rows), headers with their tips | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Modes & FRF: the picked mode, true and reduced, the interfaces marked, a component drawn over it; the tip's FRF and the interfaces', the reduced model's frequencies dotted | the same | ported |
| Time response: Force at tip (step, harmonic tuned to a mode, pulse), Apply force, Reset, Speed, Window; the two chains; the tip and interfaces full and reduced, their difference; the RMS note | the same; it runs while its tab shows, on the run bar (opens at rest; Start, Space, or a trial starts it) | ported |
| Back expansion: the same force controls; Interior mass, Spring, Lower chain; the true and the recovered chain, the recovered masses hollow; the mass, the errors and the spring's force, three recoveries; the note | the same | ported |
| Compare methods: the three methods' errors; each method's error as it keeps more, the settings circled; the note | the same | ported |
| Basis (T): every column of T a shape, two to a row | the same | ported |
| Matrices (step by step): the ten steps, the matrices tinted by block, discarded modes gray | the same | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened, the tab kept | the same | ported |
| Practice: twelve problems, one a spec | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The tables' cells and the cut buttons' names**: the check reads neither on the Python side.
- **The live tabs' time**: the Python's frame loop is held still under the check, the egui page's runs a few
  frames, so the RMS note's t and the chains' scale bars differ.
- **The legends** draw a dot for each series, not a stroke of its line, as on the other ported pages.
- **The axes' labels** are plain text in egui.

## Numerical integration (`integration_page`)

Compared with `scripts/parity.py` on 2026-12-23. It covered the opening and five Things to try (Ten steps a period,
Central difference's limit, RK4's numerical damping, A stiff mode beside the slow one, The exact update and a sine
force), on all 4 tabs, in Light, and in Dark for the first two. Past the controls' names, which the check reads only
on the egui side, the texts match: the captions (blew up at t = 838 ms, 19.8 ms), the info and step notes, the
schemes' rows (ρ = 1.8443, period 1.7 % short, ρ = 1880 at mode 2), the spectral plots' titles and notes, and the
trials' notes.

### Controls

| Python | egui | Status |
|---|---|---|
| Oscillator: Mass m, Stiffness k, Damping c, Stiff mode; the modes' note | the same | ported |
| Force: Force F, at f | the same | ported |
| Stepping: Steps a period, Scheme A, Scheme B, HHT α (shown while HHT is picked); the step's note | the same | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play | the same | ported |
| The grips on the bodies: m, k, c as it runs; a pluck holds both masses, letting go runs it | the same | ported |

### The center

| Python | egui | Status |
|---|---|---|
| Two masses, each as its scheme steps it, in its slot's color, against a dashed outline of the true motion; a blown-up run's mass gone | the same (`drawn::BodyView`, `gone`) | ported |
| Captions: the scheme's name, when it blew up | the same | ported |
| Displacement x₁: the true motion, each scheme's steps as dots, the changes marked | the same | ported |
| Error (log): each scheme's | the same | ported |
| The schemes' rows: ρ, period error, numerical damping, a stiff mode's ρ, unstable, blew up | the same | ported |
| Paused: the scrub over both strips, the masses where their steps left them | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Spectral radius, Period error, Numerical damping: Clear points, Show the theory; each run's measured point, the faded ones, the theory's curves, the unit line, the stiff mode's Δt/T dotted; the step line dragged to try another Δt; the note | the same | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened, the tab kept | the same | ported |
| Practice: ten problems, one a spec | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The scale bars**: the Python's page under the check draws once after its run, so its slow refit (3 % a draw) lags
  and its bar differs from tab to tab (16.4 to 18.9 mm); the egui page refits after each 1/60 s slice, as the Python
  does as it runs (10 mm for a 10 mm swing).
- **The log axis's ticks** read 1×10⁻⁶, not 10⁻⁶, as on the other ported pages.
- **The axes' labels** are plain text in egui.

## Continuous systems (`continuum_page`)

Compared with `scripts/parity.py` on 2026-12-23. It covered the opening and five Things to try (A string in beads,
Building the dispersion curve, A ruler's overtones, Two masses a cell, A plate's nodal lines), on all 4 tabs, in
Light, and in Dark for the first two. Past the controls' and plots' names, which the check reads only on the egui
side, the texts match: the medium's and the mesh's notes (c = 106.8 m/s, a gap from 363.5 Hz to 629.5 Hz), the
readout (Continuum: settling, Mesh: landed), the tabs' notes and legends, and the trials' notes. The bodies, the
plate's colors and nodal lines, and each tab's curves and points match pair by pair.

### Controls

| Python | egui | Status |
|---|---|---|
| Medium: Medium, Length L (Side a, Radius a), Side b, Tension T, Mass per length μ, Modulus E, Density ρ, Depth h, Thickness h, Ends (the kind's ends; Matched for a string or bar), Thick (Timoshenko); each shown for the media that take it; the medium's note | the same | ported |
| Mesh: Elements N, Masses (Two a cell for a string or bar), Heavy / light, A joint to a heavier stretch, Impedance ratio; the mesh's note | the same | ported |
| Drive: Shake the left end (Push the left end, Push the plate), Frequency f, Damping ζ | the same | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play | the same | ported |

### The center

| Python | egui | Status |
|---|---|---|
| The continuum over its mesh, each end drawn as held (wall, pin, free end, matched dashpot), a bar's sections, the joint and the heavier stretch, the heavy masses larger | the same | ported |
| The scale: grows at once with the motion, shrinks 2 % a frame, held while the hand pulls | the same (`Scale`) | ported |
| Drag a body to pluck it, click to tap it; the ring at the right end drags the length, the joint's the joint | the same | ported |
| A plate from above: its deflection in color, the zero isocurve, the outline, the drive's +, the hand | the same, the nodal lines by marching squares over the grid | ported |
| Speed, the clock, the readout | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Dispersion: Clear points, Show the theory; the landed points (hollow where no wave travels, faded from an earlier setup), the theory's curves, the cut-off dotted, the frequency line dragged; the note | the same | ported |
| Mesh error: each scheme's error by mode (click to choose a mode), the chosen mode's against N; the note | the same | ported |
| Modes per hertz: the continuum's and the mesh's staircases, the asymptote dashed; the note | the same | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened, the tab kept | the same | ported |
| Practice: twenty problems, two of them specs | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The frequency line's handle** is ▲▼ at its right end, as Numerical integration's step line, not pyqtgraph's diamond.
- **The legends' keys** are dots, as on the other ported pages, not short lines.
- **The axes' labels** are plain text in egui.

## Frame builder (`frame_page`)

Compared with `scripts/parity.py` on 2026-12-23. It covered the opening and five Things to try (A cantilever in four
beams, A portal frame: sway, A Warren truss: bars only, A damper in the first story, Resonance from rest), on all 4
tabs, in Light, and in Dark for the first two. Past the controls' and plots' names, which the check reads only on the
egui side, the texts match: the live readout (Drawn 80 times larger, the largest bending moment, where it's shaken),
the modes' table, the summary, the Assembly tab's note, its matrices entry by entry (tinted and struck alike) and the
element's text, the Response tab's note, and the Formulations tab's table (f, ζ, f exact, ζ exact, MPC) and its
shape's note (MPC = 0.796, MPD = 11.4°). The frame, its shading by force, its supports, links, masses, shaker arrow
and probe square, and each tab's curves match pair by pair.

### Controls

| Python | egui | Status |
|---|---|---|
| Selected: a node's x, y, Support, Point mass m and its J, Torsion spring, Torsion damper; a member's Kind, Material, Section, Depth (in plane), Width or Wall, its L, A, I and L/r, Divide into 2–16; a spring's or damper's value and length; Delete | the same | ported |
| Model: Mass (Consistent, Lumped), Beams (Euler–Bernoulli, Timoshenko), Damping ζ, Grid | the same | ported |
| Shaker: Shake the frame, At node (node and DOF), Force F, Frequency f, Plot at (node and DOF) | the same, the node and DOF boxes named Shaker node, Shaker DOF, Plotted node, Plotted DOF | ported |
| Show: Matrix, Free DOFs only, Shade by | the same | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play | the same | ported |

### The center

| Python | egui | Status |
|---|---|---|
| The ten tools, the support's kind for the Support tool, Undo, Redo, Clear, the tool's hint | the same; Ctrl+Z, Ctrl+Shift+Z (or Ctrl+Y), Del and Esc too | ported |
| The canvas: the frame at rest dotted, beams and bars, each member's shade by its force, springs, dampers and torsion springs, supports' symbols, masses as squares, node numbers, the selection, the shaker's arrow, the plotted DOF's square, the reactions' arrows | the same | ported |
| The Hand plucks (drag a node, let go) and taps (click); the other tools build; Select drags a node to a new place | the same | ported |
| Speed, the clock, the live readout | the same | ported |
| The modes' table (click a row to start that mode), the summary | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Assembly: the note; the global matrix (its power of ten in the corner, a dot for a zero, the picked element's share tinted, held and unused DOFs grayed and struck); the element's text and its own matrices, or the picked node's | the same, each matrix painted as a table | ported |
| Response: the note; the receptance by both models, the shaker's frequency dragged on it; the phase; the plotted DOF's trace | the same | ported |
| Formulations: the note; the table of undamped and state-space modes (click a row to start the damped mode); the picked mode's shape in the complex plane and its note | the same | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened, the tab kept | the same | ported |
| Practice: twelve problems, two of them specs | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The reactions' arrows** are scaled to the largest seen so far. The Python draws every frame from the trial's
  start; the check steps the egui page and draws it once, so its arrows can be larger at the same instant. Run live,
  the two scale alike.
- **The modes' table** marks the picked row cell by cell, as egui's selectable labels do, not as one band.
- **The frequency line's handle** is ◀▶ near its top, as Vibration isolation's, not pyqtgraph's diamond.
- **The legends' keys** are dots, as on the other ported pages, not short lines.
- **The axes' labels** are plain text in egui.

## Signals & spectra (`signals_page`)

Compared with `scripts/parity.py` on 2026-12-23. It covered the opening and five Things to try (A tone between
lines, Windows, Aliasing, A struck mode, A chirp's spectrogram), on all 4 tabs, in Light, and in Dark for the first
two. Past the controls' and plots' names, which the check reads only on the egui side, the texts match: the block's
note, the readout (what acts, how full the block is, when the next lands), the spectrum's note (each tone's truth and
reading, the scalloping, the PSD's area), the forces' sizes, the Windows tab's note, the spectrogram's note (61 blocks
of 250 ms, 62.5 ms apart, Δf Δt = 1) and the Transducers tab's note. The body and its accelerometer, the block
filling under its window, the spectrum against its truth and tones, the windows' spectra, the spectrogram's sweep and
the sensors' curves match pair by pair.

### Controls

| Python | egui | Status |
|---|---|---|
| The body: Mass m, Stiffness k, Damping c, its fₙ and ζ with the accelerometer on it | the same | ported |
| The force: Shaker, f₁ and f₂ (From f₁, To f₂ for a chirp), Force F₁, Force F₂, Sweep time, RMS, Hammer, Tip T, each shown for its shaker; Hit, At each block's start | the same | ported |
| The analyzer: Sample rate fₛ, Anti-alias filter, Block N, Window, Overlap, Averages, Noise RMS, Channel, the block's note | the same | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play | the same | ported |

### The center

| Python | egui | Status |
|---|---|---|
| The body on its spring and damper, the accelerometer on its top sized by its mass, the hammer's arrow while a blow lasts; a press on the mass strikes it; the grips set m, k and c as it runs | the same (`drawn::BodyView`, its `Accelerometer`) | ported |
| The forces on the body, beside it | the same | ported |
| Speed, the clock | the same | ported |
| The block filling: the analog signal, the samples as dots (or a line past 2048), the window over the block, the blows' marks; Close up: the last 64 samples | the same | ported |
| The readout | the same | ported |
| Spectrum as (Peak amplitude, PSD); the spectrum: the analyzer's average, the truth, the noise's expected level, the true tones, the band the filter cuts; the legend listing only what's drawn; its note | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Windows: the three windows' spectra about a line, the one in use thicker, the ±½ line marks; their shapes across the block; the note | the same | ported |
| Spectrogram: a column a block, filling as each lands, in dB below the strongest; the note | the same, painted as a texture | ported |
| Transducers: Its mass mₛ, Its fₙ, Its damping ζ; reading over truth for an accelerometer and a seismometer, the ±5 % band, the tones on the curve; the accelerometer's lag; the note | the same | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened, the tab kept | the same | ported |
| Practice: ten problems, one of them a spec | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The noise** is the port's own generator (`practice::Rng`), not NumPy's: a random force or measurement noise
  reads the same as the Python's on average, not draw by draw.
- **The body's scale bar** at rest and early on: the Python fits it a little each frame it draws, the check draws the
  egui page once, so the bar reads 1 µm there against the Python's 5–34 µm. Run live, the two fit alike.
- **A force at round-off**, such as the drive's arrow at an exact zero of its tone, prints as 0 N where it's under
  10⁻⁹ of the largest row, the net among them; the Python leaves the net out, so it can print 0.00186 nN.
- **An empty spectrogram** spans 0 to 1 s, as an empty plot does; the Python's empty image spans −400 to 400 ms.
- **The block's plot at rest** fits both halves of the window's envelope; the Python's fits only its upper half.
- **The Transducers plots' names** leave out "(the sensor's)", which the axes still show: the plots read text in
  brackets as a unit.
- **The legends' keys** are dots, as on the other ported pages, not short lines.
- **The axes' labels** are plain text in egui.

## Rotor stability (`stability_page`)

Compared with `scripts/parity.py` on 2026-12-22. It covered the opening and four Things to try (Internal damping,
A shaft stiffer one way, Oil whirl then whip, Full rub), on all 3 tabs, in Light, and in Dark for the first two.
Past the run bar's names listed under the Single oscillator, the texts differ only in the motion's scale at rest
(below).

### Controls

| Python | egui | Status |
|---|---|---|
| Rotor (the six presets), cut short in its box | the same | ported |
| Speed (rpm), Picked, and the picked part's boxes or the note that it has none | the same (`stability::element_boxes`) | ported |
| A box changed as it runs changes the rotor live, the disk's momentum kept | the same (`StabilitySession::edit`) | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play | the same | ported |
| Tap the disk | the same | ported |
| Speed (playback, 0.01× to 1×) and the clock in the run bar | beside Tap, named "Speed", as on the Single oscillator | ported |

### The rotor and its forces

| Python | egui | Status |
|---|---|---|
| The rotor in 3D: plate, walls, supports or film housings, shaft, disk, heavy spot, orbits, stations; A, B and the axes | the same (`rotor_drawn.rs`) | ported |
| Drag to turn it, double-click for the view it opened with; press the disk and drag to push it; press the shaft or a bearing to pick it | the same | ported |
| "motion ×": the gain shrinks at once, grows 8 % a frame | the same | ported |
| The gain at rest, as it opens | fitted at the first frame (×62,000,000) where the Python's has grown for as many redraws as it had (×9,600,000 in the check) | ported: a redraw count, not a rule |
| The disk cut free beside it: its forces' column, the disk's whirl and the forces on it, sizes rewritten every 0.2 s | the same (`plane_free_body`) | ported |
| A faint vertical line between the two | the same | ported |

### The run

| Python | egui | Status |
|---|---|---|
| Opens at rest; a trial starts it | the same | ported |
| A frame's work held to its budget (`Budget`) | the same (`stepping::Budget`) | ported |
| The whirl past 10 mm trips the run: it stops, the scrub at the end, the readout says why | the same | ported |
| Start after a trip runs it again from rest, the points kept | the same (`StabilitySession::resume`) | ported |
| Reset: from rest, held until started, the points kept | the same | ported |
| Defaults: the rotor as it opened, the Stability tab | the same | ported |
| Practice: five problems; the prediction's setup runs on the page | the same (`practice.rs`) | ported |

### Plots

| Python | egui | Status |
|---|---|---|
| The disk's whirl, x and y, 5 s, legend, each change marked, the scrub with its diamond | the same | ported |
| Stability: each tap's ζ against speed, forward filled and backward hollow, stale ones muted; the zero line and the speed now | the same | ported |
| Show the theory: each mode's ζ, forward solid and backward dashed, the onset dotted; its text | the same | ported |
| Clear points | the same | ported |
| Waterfall: each half second's spectrum, filled with the background, the earliest in front; 1X solid, ½X dashed; log scale or linear | the same, painted over the plot | ported |
| The speed axis in rpm, not krpm | the same (`Still::x_unprefixed`) | ported |

### Theory tab

| Python | egui | Status |
|---|---|---|
| The notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, as on the Single oscillator.
- **The waterfall's major step** can differ near a threshold: pyqtgraph's rule takes the plot's width, and the
  egui's is a few px narrower (in the oil whirl state, 100 Hz against the Python's 50 Hz).


## Random vibration (`random_page`)

Compared with `scripts/parity.py` on 2026-12-23. It covered the opening and five Things to try (Base shake, Force on
the last mass, Coarse lines, Narrow band on mode 2, The largest peak), on all 4 tabs, in Light, and in Dark for the
first two. Past the controls' and plots' names, which the check reads only on the egui side, and the numbers the run
draws (below), the texts match: the chain's note (its modes, the input's RMS), the analyzer's note (the lines'
spacing, how many across the narrowest peak, a block's length and when one is added), the readout's exact RMS and the
scatter a run that long allows, the PSD's note, the Statistics table's Gaussian and Rice column, Davenport's and
Vanmarcke's largest values, and the Miles table and note. The chain and its handles, the watched mass outlined, the
response against ±σ and ±3σ, the RMS settling inside its scatter, the input's band, the response PSD against
H G Hᴴ, the cumulative RMS against Miles', and the two histograms against the Gaussian and Rice match pair by pair.

### Controls

| Python | egui | Status |
|---|---|---|
| The chain: Masses (the course's chain), Element (the last mass's at first), Its mass m, Its spring k, Its damper c; the chain's note | the same | ported |
| The input: Input, Level, From, To, On mass (a force on one mass only) | the same | ported |
| The response: Watch, Of (a mass, or a spring for its force), Welch's block; the analyzer's note | the same | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play (5 s of run past a change) | the same | ported |

### The center

| Python | egui | Status |
|---|---|---|
| The chain, shaken: the base moving under it, a force's arrow and size; a handle on each mass's corner, spring and damper, dragged to change m, k and c as it runs; a press on a mass picks it; the watched mass or spring outlined | the same (`chain_drawn::ChainView` with `grips`) | ported |
| Speed, the clock | the same, beside the response | ported |
| The response: the last stretch of the run, ±σ dashed and ±3σ dotted of the exact RMS, the changes marked | the same | ported |
| The readout | the same | ported |
| RMS so far: the run's against the exact, inside the scatter a run that long allows | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| PSD: the input's PSD, its band's edges dragged; the response PSD, Welch's estimate so far against H G Hᴴ, the modes marked; the cumulative RMS, exact and estimated, against Miles'; the note | the same | ported |
| Statistics: the amplitude histogram against the Gaussian; the peaks' against Rice; the table (time beyond 1, 2, 3σ, skewness, kurtosis, the rates, α); Largest value over; the largest values' note | the same | ported |
| Miles: the table (mode, fn, ζ, Q, the input there, its RMS); the note | the same | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened, the tab kept | the same | ported |
| Practice: eleven problems, one of them a spec | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The knots** are the port's own generator's (`practice::Rng`), not NumPy's: the run's RMS, its histograms, its
  rates, its largest value and a force's size read the same as the Python's on average, not draw by draw.
- **The chain's scale bar**: the Python fits it a little each frame it draws, the check draws the egui page once, so
  the bar can read differently there (11.4 µm against 7.08 µm at the opening). Run live, the two fit alike.
- **The response's and RMS's axes** read mg where the Python's read g: pyqtgraph keeps the prefix it had before
  the page relabels the axis, so the Python's prefix lags the range; its Cumulative RMS reads mg as the port's does.
- **The band's edges' handles** are ◀▶ near their top, as Vibration isolation's, not pyqtgraph's diamonds.
- **The legends' keys** are dots, as on the other ported pages, not short lines.
- **The speed and the clock** sit above the response, as on Signals & spectra, not in the window's run bar.

## Gyroscope (`gyroscope_page`)

Compared with `scripts/parity.py` on 2026-12-23. It covered the opening and five Things to try (Let go at rest,
Steady precession, Nearly upright at 400 rpm, On a slippery table, A tippe top spun fast), on all 4 tabs, in Light,
and in Dark for the first two. Past the controls' and plots' names, which the check reads only on the egui side, and
the run bar's, the texts match: the top's moments (or a table's), the launch's steady rates, the readout (the nod's
ends, the precession since the last change, Jellett's λ and where it leads, the books), the free-body diagram's rows,
the notes under the tabs and the latest point. The top in 3D (the disk, square or ball, its trail, a table's track, L,
ω and τ or F), the top cut free, the tilt with its turning points, the path or track from above, the point against
the steady rates, and the potential or E_λ with the energy's trace match pair by pair.

### Controls

| Python | egui | Status |
|---|---|---|
| Top: Setting, Shape (not a ball's), Mass m, Disk radius r (Side s, Ball radius R), Height l (not a ball's), Tip radius R (a round tip's), Weight below center and I₁/I₃ (a tippe top's), Friction μ (on a table), Gravity g; the top's note | the same | ported |
| Mass, size, height, gravity and friction changed as it runs, L kept; the setting, shape, tip and launch let it go again | the same (`LiveTop::set_top`) | ported |
| Let go: Spin ω₃, Tilt θ₀, Precession and φ̇₀ (in the cup); the launch's note | the same | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play (2 s of run past a change) | the same | ported |

### The center

| Python | egui | Status |
|---|---|---|
| The top in 3D, turned by dragging off it: a push from the end of its axis, a spin up or down on the ring at its rim | the same (`gyroscope_drawn::TopView`) | ported |
| The top cut free: mg and R (or N and F), ma, gravity's moment and the parts across the plane, the hand's | the same (`plane_body`) | ported |
| Vectors, Speed, the clock | the same, in a row above the tilt | ported |
| The tilt: the last 10 s (a table's last minute), its turning points dashed, the changes marked; the scrub when paused | the same, drawn per pixel column's least and largest, as pyqtgraph's peak downsampling | ported |
| The readout | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Path: the axis's end from above since the last change, the turning points' circles; on a table the tip's track in mm | the same | ported |
| Precession (the cup's only): the points by dwelling 3 s, Show the theory, Clear points, the note | the same | ported |
| Potential: U(θ) about the nod with E′ and the turning points; on a table E_λ(θ) and the energy's trace | the same | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened, the tab kept | the same | ported |
| Practice: seventeen problems, two of them specs | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The Precession tab on a table**: the check opens it on the Python although it's disabled there, and shows the
  cup's contents; the egui keeps it shut and stays on the tab it was on.
- **The potential's axis and name**: the Python relabels the axis "U (J)" (or "E (J)") at run time, which drops its
  unit, so pyqtgraph scales it "(x0.001)", and its plot keeps the name it was built with, "U (J) against Tilt θ"; the
  egui's keeps the unit, "U (mJ)" or "E (mJ)", and its name follows the axis.
- **The log axis's labels** on the Precession tab: pyqtgraph labels more minor ticks (0.8, 0.9, 3, 4, 6, 7) than
  the egui's 1, 2, 5.
- **The legends' keys** are dots, as on the other ported pages, not short lines.

## Torsional vibration (`torsional_page`)

Compared with `scripts/parity.py` on 2026-12-23. It covered the opening and five Things to try (Twist it by hand,
Run up through a critical, Direct on line, The gears' own mode, A synchronous start), on all 3 tabs, in Light, and in
Dark for the first two. Past the controls' and plots' names, which the check reads only on the egui side, and the run
bar's, the texts match: the modes under the controls, the free-body diagram's rows, the readout, the points' note,
the mode list and Holzer's note. The train turning (its disks, marks, shafts colored by their torque, a mesh's gears,
the dial), the disk cut free, the strip's band, the interference diagram with its band, line and points, the swing
against speed, the mode shapes and Holzer's walk match pair by pair.

### Controls

| Python | egui | Status |
|---|---|---|
| Drive train: Train, Motor, Speed (a drive's), Picked, the picked element's two boxes (J and damping, k and c, a mesh's stiffness and error), Add a disk, Remove it, Order, Amplitude; the modes' note | the same | ported |
| J, k, damping and the order's amplitude changed as it runs, each disk's angular momentum kept; the drive's speed ramped there; a disk added or removed, a preset or a motor started again | the same (`LiveTrain::set_train`, `set_speed`) | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play (2 s of run past a change) | the same | ported |

### The center

| Python | egui | Status |
|---|---|---|
| The train turning, in a frame turning with it: a press picks a disk or a shaft, a drag twists a disk, letting go lets it ring | the same (`torsional_drawn::TrainDrawn`) | ported |
| The picked disk cut free, end on: its torques as arcs adding to J θ̈ | the same (`plane_body`) | ported |
| Speed, the clock, Reset | the same, in a row above the strip | ported |
| The strip: the picked shaft's torque over 5 s, each millisecond's band and its middle, the changes marked; the scrub when paused | the same, the band filled per pixel column | ported |
| The readout | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Criticals: the interference diagram built as it runs (points sized by their swing, the ±10 % band, the speed now), Show the theory (the modes, the orders' lines, the crossings, the steady response), Clear points, the swing against speed, the note | the same, the points' sizes in six steps | ported |
| Modes: the shapes ticked at each disk with the mode list (the gears made rigid), Holzer's frequency, Walk the train, Show the curve, the note | the same | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened, the tab kept | the same | ported |
| Practice: eleven problems, one a spec | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The drawing's words**: the Python's speed under the dial and the twist's magnification are pyqtgraph text items,
  which the check reads; the egui paints them, so the check doesn't.
- **Holzer's frequency** reads "40 Hz", not "40.0 Hz": the boxes' rule (`text::box_text`) drops trailing zeros.
- **The legends' keys** are dots, as on the other ported pages, not short lines.

## Jeffcott rotor (`rotor_page`)

Compared with `scripts/parity.py` on 2026-12-23. It covered the opening and four Things to try (Through the critical,
Tap it at speed, Supports stiffer one way, Balance it by hand), on all 4 tabs, in Light, and in Dark for the first two.
Past the run bar's names listed under the Single oscillator, the balancing boxes' names (which the check reads only
on the egui side) and the motion's scale at rest (as on Rotor stability), the texts match: the rest frequencies under
the controls, the free-body diagram's rows, the readout with the heavy spot's lag, the points' notes, the balancing
hint. The rotor in 3D, the disk cut free, the strip, the Bode plot through the critical (on round and anisotropic
supports), the Campbell diagram and the balancing form match pair by pair.

### Controls

| Python | egui | Status |
|---|---|---|
| Rotor (the five presets), cut short in its box; Speed (rpm); Picked (disk, shaft, bearing A or B) and its boxes; what it rings at at rest | the same (`jeffcott::element_boxes`, `rest_hz`) | ported |
| A box changed as it runs changes the rotor live, the disk's momentum kept; another preset starts it again, held | the same | ported |
| Balancing blind: the heavy spot and the unbalance's box hidden | the same (`JeffcottTrial::hidden`, `RotorView::show_heavy`) | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play (2 s of run past a change) | the same | ported |
| Tap the disk; Speed (playback) and the clock | beside Tap, as on Rotor stability | ported |

### The rotor and its forces

| Python | egui | Status |
|---|---|---|
| The rotor in 3D (a shaft with its mass drawn through its modes); drag to turn, press the disk and drag to push, press the shaft or a bearing to pick it | the same (`rotor_drawn.rs`) | ported |
| The disk cut free, its forces' column, the heavy spot's dot (hidden blind) and the bearings' axis | the same (`plane_free_body`) | ported |
| The gain at rest, as it opens | fitted at the first frame, as on Rotor stability | ported: a redraw count, not a rule |

### Tabs

| Python | egui | Status |
|---|---|---|
| Response: Station, Probe, Show the theory, Polar, Clear points; the amplitude and phase a revolution a point, stale ones muted; the steady response dashed and the criticals dotted asked for; the note | the same (`jeffcott::response`) | ported |
| The phase plot's speed axis linked to the amplitude's | both fixed to 0 to the top speed (the Python's link lets the phase plot's start follow its points) | ported |
| Polar: each revolution's vector, the steady one's loop asked for | the same, square | ported |
| Campbell: each ring's peaks (forward filled, backward hollow, sized by their share), 1X dashed, the speed now; the branches (forward solid, backward dashed) and the crossings asked for; the note | the same (`jeffcott::campbell`) | ported |
| Balancing: Planes, Trial weight, At, In (two planes), Read it, Stick it on, Put the correction on, Start over; the runs' table, the status, the influence and the correction | the same (`BalanceLog`, `jeffcott::stuck`, `corrected`, `with_planes`) | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened | the same | ported |
| Practice: eleven problems, three predictions with their setups, one a spec | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, as on the Single oscillator.
- **The balancing boxes' names** ("Trial weight", "At"): the check reads them only on the egui side.
- **The motion's scale at rest**, as on Rotor stability.
- **The legends' keys** are dots, as on the other ported pages, not short lines.

## Bearings (`bearings_page`)

Compared with `scripts/parity.py` on 2026-12-23. It covered the opening and four Things to try (Off center, sideways;
Push it, past the onset; Held in the middle; A slow amplifier), on all 3 tabs, in Light, and in Dark for the first two.
Past the run bar's names listed under the Single oscillator, the texts match: the free-body diagram's rows, the
readout, the film's eight coefficients, the locus's and the magnets' notes. The journal in its bearing (the film's
pressure round it, the four magnets' currents), the journal cut free, the strip, the locus with its point on the
short bearing's curve, and the spring and damper against frequency with the theory and the damped band match pair by
pair.

### Controls

| Python | egui | Status |
|---|---|---|
| Bearings (journal or magnetic), cut short in its box; Speed (rpm); Picked (the rotor or the bearings) and its boxes: m and U, an oil film's L, D, c and μ, a magnet's gains, bias and amplifier | the same (`bearings::element_boxes`, `edited`) | ported |
| A box changed as it runs changes the bearings live, the points on the old ones going pale; another rotor starts it again from rest, the tab turned to its bearings' | the same | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play (2 s of run past a change) | the same | ported |
| Speed (playback) and the clock | the same | ported |
| A magnet's journal landing on its backup bearing stops the run; Start runs it again from rest, the points kept | the same | ported |

### The journal and its forces

| Python | egui | Status |
|---|---|---|
| Journal A in its bearing, the clearance magnified: the bore, the reach of its center, its tick and recent path; the film's pressure (cavitated where it would pull) or the magnets each filled to its current; press the journal and drag to push it | the same, painted (`bearings::body`, `hand_force`) | ported |
| The journal cut free, its forces' column | the same (`plane_free_body`) | ported |
| The strip, x and y, each change marked; paused, the scrub | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Fluid film: Show the theory, Clear points; the locus a point per held speed, stale ones muted, the journal now, the short bearing's locus asked for; the coefficients' table; the note | the same (`bearings::fluid_film`), the table as a grid | ported |
| Magnetic: Shake journal A, its frequency, Show the theory; the spring and damper a point per frequency, the controller's asked for, the damped band dotted; the note | the same (`bearings::magnetic`) | ported |
| The two tabs' Show the theory, one box | one state field | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened | the same | ported |
| Practice: four problems, one a spec | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, as on the Single oscillator.
- **The strip's points**: the Python thins it to 2500 points, the egui draws every one, so a fast whirl's band can
  reach a little further.
- **The legends' keys** are dots, as on the other ported pages, not short lines.

## Rotor builder (`rotor_builder_page`)

Compared with `scripts/parity.py` on 2026-12-23. It covered the opening and four Things to try (A disk off center;
An overhung fan run up; A stepped compressor rotor; A seal's swirl), on all 4 tabs, in Light, and in Dark for the
first two. Past the run bar's names listed under the Single oscillator, the texts match: the side view's readout,
the free-body diagram's rows, the modes' table, the summary, the Campbell, response and Assembly notes, the matrices'
cells. The side view (the shaft bending as it runs, its sections, disks, bearings, pedestals and seals, the picked
part lit), the run in 3D, the part cut free, the Campbell diagram with its damping beneath, the response with the
run's points on it, and the global matrix with the picked part's share tinted match pair by pair.

### Controls

| Python | egui | Status |
|---|---|---|
| Selected: the picked section's, disk's, bearing's (and its pedestal's) or seal's boxes; Delete; Add a section | the same | ported |
| Model: Beams, Rotor (horizontal or vertical), Internal damping, Grid; Run: Speed, Ramp, Sweep to, Response at node, Matrix | the same | ported |
| A value changed as it runs carries the motion on; a part added, moved or removed, a section split or the element count stops it at rest | the same (`LiveBuilder::set_rotor`) | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play (2 s of run past a touch) | the same | ported |
| Challenge: the page's specs | the same (`challenge.rs`) | ported |
| Speed (playback) and the clock | the same | ported |

### The rotor and its run

| Python | egui | Status |
|---|---|---|
| The tools: Hand (drag a node to push, click to tap), Select (pick, drag along), Split, Disk (with its library), Bearing (with its kind), Seal; Undo, Redo (Ctrl+Z, Ctrl+Shift+Z), Clear; Del deletes | the same (`builder_drawn.rs`'s hit tests) | ported |
| The side view, the motion drawn larger and its recent sweep shaded; the hand's push arrows | the same (`builder_views::side_view`) | ported |
| The run in 3D, the shaft's whirl along it | the same, painted (`builder_drawn::whirl_view`) | ported |
| The picked part cut free, its forces' column | the same (`plane_free_body`) | ported |
| The modes at the speed now (ζ and δ in red when a mode grows); a click sets the rotor whirling in it | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Campbell: forward and backward branches, 1X, the criticals (sharp filled, soft hollow), the speed now; each branch's ζ, the onset | the same (`builder_views::campbell_view`) | ported |
| Response: the steady orbit and lag at the node, the criticals, the run's points (muted before a change) | the same (`response_view`) | ported |
| Assembly: the global matrix about the picked part, its share tinted, then the part's own | the same (`assembly_view`, the Frame builder's table) | ported |
| The sweeps worked out off the frame after a change (`Recompute`), at once for a trial | the same, on a worker thread | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened | the same | ported |
| Practice: twelve problems, one a spec | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, as on the Single oscillator.
- **The boxes' names**: the Python's boxes take theirs from their buddy labels, which a screen reader reads but the
  check doesn't; the egui names each box, so they show as egui only.
- **The modes' table's cells**: the check doesn't read a Python `QTableWidget`, so they show as egui only.
- **The modes' table's speed after a run-up**: the Python's table is worked out again at most every 0.2 s of the
  clock on the wall, so after a fast step it trails the speed by however far the step ran in the last of them (3475
  or 3875 rpm for 4000 rpm in two checks); the egui's brings it up to date as a step ends.
- **A sweep in flight**: the Python, still sweeping off the frame when the check reads it (A disk off center), shows
  "Sweeping to the top speed…" and "Updating…"; the egui waits for its worker as a step ends.
- **The orbit's axis**: pyqtgraph writes it in kµm once the orbit passes 1000 µm on its log axis; the egui keeps µm.
- **The legends' keys** are dots, as on the other ported pages, not short lines.

## Machinery diagnostics (`diagnostics_page`)

Compared with `scripts/parity.py` on 2026-12-24. It covered the opening and four Things to try (Outer race defect; A
cracked tooth; A run-up through a resonance; A cracked shaft run up), on all 4 tabs, in Light, and in Dark for the
first two. Past the run bar's names listed under the Single oscillator, the texts match: the drawing's labels and
reading, the readout, the run-up's, gear's and shaft's notes, every axis. The machine turning (the gears, the bearing
magnified with its defect flashing, the shaft side on with its whirl magnified, a crack's tick, the probes), the
accelerometer's record with each change marked, the frequency and order maps, the orders tracked against their steady
curves, the spectrum with its band, the cepstrum, the envelope's spectrum with the defect's lines, the orbit, the 1X
trend and the 1X, 2X and 3X against the speed match pair by pair.

### Controls

| Python | egui | Status |
|---|---|---|
| Machine: Speed, Pinion teeth, Gear fault, Bearing defect, Shaft fault, Noise; each changed as it runs, the motion carried on and the change marked | the same (`LiveMachine::set_speed`, `set_casing`, `set_shaft`) | ported |
| Run-up: To, Over, Run up (from the speed now) | the same | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play (2 s of run past a touch) | the same | ported |
| Speed (playback), the clock, Knock; a press on the casing knocks it | the same | ported |
| The protection: the disk's whirl past 0.5 mm trips the run; Start runs it again from rest | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Run-up: the frequency and order maps (viridis, 50 dB below the peak, its color bar), the casing's mode and the speed now; 1X and 2X tracked against their steady curves | the same, the maps painted as images | ported |
| Gear & bearing: Whole spectrum / Round the mesh / Cepstrum, the envelope's band from and to; the spectrum with the mesh's lines, its sidebands' dots and the band; the envelope's spectrum with the defect's lines | the same (`diagnostics_views::gear_bearing`) | ported |
| Shaft: the probes' orbit, the 1X vector's polar trend, the 1X, 2X and 3X against the speed | the same (`diagnostics_views::shaft`) | ported |
| The tab worked out again every 0.25 s as it runs (the maps every 0.5 s), at once after a change | the same | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened | the same | ported |
| Practice: eleven problems, one a spec | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, as on the Single oscillator.
- **The boxes' names**: the Python's boxes take theirs from their buddy labels, which a screen reader reads but the
  check doesn't; the egui names each box, so they show as egui only.
- **The color bar's ticks**: pyqtgraph's `ColorBarItem` ticks its axis −50 to 0 beside its label, which the check
  doesn't read; the egui writes −50, 0 and "dB below the peak" beside its key, so they show as egui only.
- **The numbers the noise moves**: the casing's noise and the defect's slips are random draws on both sides, so the
  notes' kurtosis and the tracked peak differ in their second or third digit (3.4 or 3.5; 0.471 or 0.477 m/s²), and
  the drawing's reading, the casing's acceleration at that instant, differs outright (−2.1 or −0.37 m/s²); with
  the draws replayed, `tests/golden/diagnostics_views.json` holds them to 1e-9.
- **An empty axis' prefix**: before a run-up, pyqtgraph writes the empty map's axis in mHz and the empty trend's in
  mµm; the egui keeps Hz and µm.
- **The legends' keys** are dots, as on the other ported pages, not short lines.

## Virtual modal test (`test_page`)

Compared with `scripts/parity.py` on 2026-12-24. It covered the opening and five Things to try (A force at a node;
Force noise: H1 against H2; A short block; Burst random needs no window; One damper at the base: complex modes), on
all 4 tabs, in Light, and in Dark for the first two. Past the run bar's names listed under the Single oscillator, the
texts match: the test's info and readout, the FRF's title and its note, the modes' table and note, the shape's title,
the MAC's cells, the stabilization's note, every axis. The chain under test with its accelerometers and the blow's
arrow, the struck mass's free body, the force and response strips with each change marked, the block filling under
its window, the FRF against the exact one with the modes' fit, its phase and the coherence, the shape in the complex
plane, the MAC matrix and the stabilization diagram match pair by pair.

### Controls

| Python | egui | Status |
|---|---|---|
| The chain: Masses, Element, Its mass m, Its spring k, Its damper c, Friction; each changed as it runs (this page's chain only), the change marked and the test started again | the same (`LiveModalTest::set_system`, `modal_test_trials::configure`) | ported |
| A handle on each mass, spring and damper, dragged as it runs | the same (`chain_drawn::Grips`) | ported |
| The test: Exciter (its usual window with it), On mass, Blow lasts (the hammer's), Force, the accelerometers (one at least), Block, Averages | the same | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play (10 s of run past a touch) | the same | ported |
| Speed (playback), the clock, Hit (a second blow inside a block rejects it), Measure again | the same | ported |
| Paused: the strips scrubbed back, the chain drawn then | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Measurement: Show, Window (to … % at the end for the exponential), Estimator, the noise on the force and the responses; the block under its window, the FRF against the exact one with the modes' fit, its phase, the coherence, the note | the same (`modal_test_views::block_view`, `frf_view`) | ported |
| Modes: Method, Highest order (LSCF's), Remove the window's damping, Real modes; the table against the exact modes, the note, the shape in the complex plane, the MAC matrix | the same (`modal_test_views::modes_view`, `shape_view`), the MAC painted cell by cell | ported |
| Stabilization: LSCF's poles at each order by status, those used ringed, the mode indicator behind; a pole clicked used or dropped; Pick automatically, Clear the poles | the same | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened | the same | ported |
| Practice: thirteen problems, one a spec | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, as on the Single oscillator.
- **The boxes' names**: the Python's boxes take theirs from their buddy labels, which a screen reader reads but the
  check doesn't; the egui names each box, so they show as egui only. The accelerometers' boxes read m1 … m4 in the
  Python and "An accelerometer on m1" … in the egui.
- **The plots' names**: the Python names each plot once, as the page is built (`accessible.name_plots`), so the FRF
  keeps its first title (A4,4) after a trial strikes another mass, though it draws the new one; and its strips and
  block are named with their units. The egui names each plot as it draws it.
- **The table's and MAC's texts**: the Python's table headers and the MAC's axes aren't read by the check; the egui's
  are.
- **The numbers the random draws move**: the chain's start, the shaker's signal and each block's noise are random
  draws on both sides, so the opening's scale bar (11.4 or 7.08 µm), and on a noisy test the poles LSCF finds stable
  (2 or 4 on Force noise), differ; with the draws replayed, `tests/golden/modal_test_views.json` holds every panel
  to 1e-9.
- **An empty axis' prefix**: before the averages are in, pyqtgraph writes the empty MAC's axes with a ×0.001; the egui
  leaves them plain.
- **The legends' keys** are dots, as on the other ported pages, not short lines.

## Operational modal analysis (`oma_page`)

Compared with `scripts/parity.py` on 2026-12-24. It covered the opening and five Things to try (A short record;
Forces at m3 only; Colored forces; Noisy sensors; A machine running), on all 4 tabs, in Light, and in Dark for the
first two. Past the names listed below, the texts match: the test's info and readout, the spectrum's note, the
modes' note, each EFDD fit's note, SSI's note, every axis. The chain under test with its accelerometers and the
ambient force's arrow on the picked mass, its free body (the ambient force and the machine's), the accelerations
strip with each change marked and where the record starts, the singular values with each peak's bell filled and a
machine's harmonic crossed out and labeled, the table of exact modes against EFDD's and SSI's, the bell and its
autocorrelation with the decay fitted, and SSI's stabilization diagram match pair by pair.

### Controls

| Python | egui | Status |
|---|---|---|
| The chain: Masses, Element, Its mass m, Its spring k, Its damper c; each changed as it runs (this page's chain only), the change marked and the record started again | the same (`LiveOma::set_system`) | ported |
| A handle on each mass, spring and damper, dragged as it runs | the same (`chain_drawn::Grips`) | ported |
| The test: Forces on, Spectrum (and its corner, low-passed), Machine on m1 (its frequency and force), the accelerometers (one at least), Record, Block, Sensor noise; the block and the noise reprocess the record | the same (`oma_trials::configure`) | ported |
| Things to try: the combo, its note, ◂ ▸; a trial's machine worked out from the chain; predictions after play (400 s of run past a touch) | the same | ported |
| Speed (playback), the clock, Record again, Fit now | the same | ported |
| Paused: the strip scrubbed back, the chain drawn then | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Spectrum: s₁ and the smaller singular values as the blocks come in, each peak's bell filled, the harmonics crossed out with their kurtosis, the exact modes' lines; a click near a peak drops it, elsewhere adds the highest line there | the same (`oma_views::spectrum_view`, `OmaPage::click_spectrum`) | ported |
| Modes: the exact modes against EFDD's and SSI's (harmonics and extras listed after), the note, EFDD of peak, its bell and autocorrelation with the decay fitted, the note | the same (`oma_views::modes_view`, `efdd_view`) | ported |
| Stabilization: SSI's poles at each order by status, those used ringed, s₁ behind; a pole clicked used or dropped; Pick automatically (the peaks too) | the same (`oma_views::ssi_view`) | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened | the same | ported |
| Practice: eleven problems, one a spec | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, as on the Single oscillator.
- **The boxes' names**: the Python's boxes take theirs from their buddy labels ("Spectrum, The forces' spectrum"),
  which a screen reader reads but the check doesn't; the egui names each box, so they show as egui only. The
  accelerometers' boxes read m1 … m4 in the Python and "An accelerometer on m1" … in the egui.
- **The plots' names and titles**: the Python names the strip once, as the page is built ("Time"); the egui names each
  plot as it draws it. The strip's title and the exact modes' numbers on the spectrum are pyqtgraph items the check
  doesn't read.
- **The table's texts**: the Python's table isn't read by the check; the egui's is.
- **The numbers the random draws move**: the ambient forces and the sensors' noise are random draws on both sides,
  so the free body's sizes, the scale bar, the peaks found and each method's fₙ and ζ differ; with the app's draws
  replayed in the Python, `tests/golden/oma_views.json` holds every panel to 1e-9 (1e-6 through an SVD or a fit).
- **The log axes' ticks**: the spectrum's are egui's 1-2-5, the bell's each decade as 10ⁿ; pyqtgraph thins its
  decades.
- **The legends' keys** are dots, as on the other ported pages, not short lines.

## Rotor measurements (`rotor_measurements_page`)

Compared with `scripts/parity.py` on 2026-12-24. It covered the opening and five Things to try (One mode, run up
quickly; One mode, a constant force; A fast run-up; A narrow tracking filter; Vertical and horizontal probes), on all
4 tabs, in Light, and in Dark for the first two. Past the names listed below, the texts match: the compatibility note,
the readout's wording, the Bode note, each fit's note, the fit table's columns and rows, the MAC note, every axis. The
rotor whirling in 3D, the bearing end on (its probes, the orbit, the shaft with its keyphasor notch, the heavy spot,
the high spot and the bow, the legend), the signals with the keyphasor's ticks, the Bode amplitude and lag, the polar
plot with its rings, the sensors' zeros and the rotation's arrow, the fit plot with its band, each method's own plot
(phase slope's lag, the circle fit's polar), the stabilization diagram and its pole table, and the MAC against speed
with its tables match pair by pair.

### Controls

| Python | egui | Status |
|---|---|---|
| System: Measure (single mode or rotor), Natural freq., Damping, Drive; the rotor's compatibility note, Load a rotor that can be measured, the link to the Rotor builder | the same; the link shows the builder (`Page::take_link`) | ported |
| The rotor: the Rotor builder's, handed over when the page shows; a trial's handed back to the builder | the same, through the shell (`Page::rotor`, `follow_rotor`) | ported |
| Measurement: Probes (and a custom pair's angles), From bearing, Top speed, Run-up, Coast-down, Noise; The shaft: Bow, Bow at, Runout, Scratch; each change starts the run again, held | the same | ported |
| Above the tabs: a checkbox a sensor in its curves' color (one at least), Tracker (and the band filter's settling and band), Legs, Compensate slow roll, Integrate velocity | the same | ported |
| A probe clicked on the end view: checked, and its bearing shown | the same | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play (2 s of run past a touch) | the same | ported |
| Speed (playback), the clock, Reset; done, Start runs it again; paused, the signals scrubbed back and the end view drawn then | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Bode & polar: each checked sensor's 1X amplitude and lag, each leg, beside the steady response; the polar plot; the note | the same (`rotor_measurements_views::bode`, `polar`) | ported |
| Fit: Method, Forcing (the swept fit), Weight, Band (dragged on the plot too), Keep this fit, Clear kept, Clear picks; the fit plot, phase slope's lag or the circle fit's polar, LSCF's and LSRF's stabilization diagram (a pole picked by a click, its speed and ζ on hover) and pole table (a cell picks its pole), the table with the kept fits on top, the note | the same (`fit_view`, `keep`); the swept fit on a thread of its own, its running model and its steps shown as it searches | ported |
| MAC: Keep this MAC, Clear kept; each exact mode's MAC against speed, the kept layouts' dotted, the found shapes' speeds; the found shapes' MAC table and the modes' AutoMAC; the note | the same (`mac_view`, `keep_mac`) | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened (a single mode) | the same | ported |
| Practice: four problems | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, as on the Single oscillator; the speed sits under the body,
  not in the run bar.
- **The boxes' names**: the Python's boxes take theirs from their buddy labels, which a screen reader reads but the
  check doesn't; the egui names each box, so they show as egui only.
- **The link to the Rotor builder** reads as three texts in the egui (the sentence's head, the link, its tail), one
  in the Python.
- **The plots' and the end view's titles**: the end view's title and legend are painted in the egui, items of a
  pyqtgraph plot in the Python; the check reads them on the egui side only.
- **The tables' texts**: the Python's tables aren't read by the check; the egui's are.
- **The numbers the random draws move**: the probes' and transducers' noise are random draws on both sides, so the
  readout's vectors, the fitted speeds and ζ and the MACs differ; with the app's draws replayed in the Python,
  `tests/golden/rotor_measurements_views.json` and `rotor_measurements_fit_views.json` hold every panel.
- **The lag's ticks**: the Python labels each tick mod 360°; the egui draws the lag a whole turn down where that keeps
  them under 360°.
- **The legends' keys** are dots, as on the other ported pages, not short lines.

## Model updating (`updating_page`)

Compared with `scripts/parity.py` on 2026-12-24. It covered the opening and five Things to try (One mass 20 % too
heavy; Two sensors; Dampers twice too strong; Update: find the stiff spring; Update: regularized), on all 4 tabs, in
Light, and in Dark for the first two. Past the names listed below, the texts match: the test's info, the model's note,
the readout's wording, the pairs' note, the auto-MAC's and COMAC's notes, the updating's note, every axis. The
structure as tested with its sensors and the model with its handles, drawn to one scale, the drive's arrow on m1, the
model's picked mass's free body, the picked mass's displacement in both with each change marked, the MAC with the
pairs outlined, the pairs' table, the frequency errors' bars, the auto-MAC, the COMAC's bars, each parameter's factor
press by press, the residual and the sensitivities match pair by pair.

### Controls

| Python | egui | Status |
|---|---|---|
| The test: Masses, Measured by (a hammer test on the page's worker), the sensors (one at least; the test read at them, nothing measured again), Driven at test mode; the test's info | the same; a hammer test measured at once (`updating_trials::measured`), a fraction of a second | ported |
| The model: Element, Its mass m, Its spring k, Its damper c; each changed as it runs (the model only), the change marked; the errors against the structure | the same (`LiveUpdating::set_model`) | ported |
| A handle on each of the model's masses, springs and dampers, dragged as it runs; the structure not to be handled | the same (`chain_drawn::Grips`; the structure's view `fixed`) | ported |
| The updating: Update the springs, masses, dampers; Regularization λ | the same (`updating_trials::configure`) | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play (20 s of run past a touch) | the same | ported |
| Speed (playback), the clock, Update (one Gauss–Newton step, live; off with nothing to fit), Measure again (the next seed) | the same | ported |
| Paused: the trace scrubbed back, the chains drawn then | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Correlation: the MAC of test against model shapes, the pairs outlined; the pairs' table; each pair's frequency error, a bar in its model mode's color; the note | the same (`updating_views::correlation_view`) | ported |
| Sensors: the test's auto-MAC and its note; the COMAC, a bar a sensor, and its note | the same (`sensors_view`) | ported |
| Updating: Fit the frequencies and the shapes, the damping ratios; each parameter's factor press by press (k solid, m dashed, c dotted); the residual on a log axis; the sensitivities ∂ln f/∂ln p, signed; the note | the same (`updating_view`) | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened (k3 30 % too stiff) | the same | ported |
| Practice: eleven problems, one a spec | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, as on the Single oscillator; the speed sits under the body,
  not in the run bar.
- **The boxes' names**: the Python's boxes take theirs from their buddy labels, which a screen reader reads but the
  check doesn't; the egui names each box, so they show as egui only. The sensors' boxes read m1 … m4 in the Python and
  "A sensor on m1" … in the egui, the kinds' springs … and "Update the springs" ….
- **The matrices' titles, axes and cells**: the MAC, auto-MAC and sensitivity plots are pyqtgraph plots in the Python,
  their axes read as axes and their cells not read; the egui paints them (`matrix_plot.rs`), and the check reads every
  text as a label.
- **The table's texts**: the Python's table isn't read by the check; the egui's is.
- **The numbers the random draws move**: the exact test's noise is a random draw on both sides, so its frequencies,
  the drive's, the phases, the free body's sizes and the MACs differ (a hammer test's agree to about 0.5 %); with the
  app's draws replayed in the Python, `tests/golden/updating_views.json` holds every panel.
- **The scale bar at rest**: both grow the chains' magnification slowly toward rest's, frame by frame, so at rest it
  reads what the frames so far left it at; once running, it agrees.
- **The legends' keys** are dots, as on the other ported pages, not short lines.

## Test planning (`planning_page`)

Compared with `scripts/parity.py` on 2026-12-24. It covered the opening and five Things to try (Three sensors by
effective independence; Sensors bunched at the ground; An ODS at mode 2's frequency; Between two modes: a mix; A
reference that hardly moves), on all 3 tabs, in Light, and in Dark for the first two. Past the names listed below, the
texts match: the targets' note, the readout's wording and numbers, the placement's summary, the steps' and the
comparison's notes, the parts' note, every axis. The chain with its sensor spots, the reference ringed and the force's
arrow, the picked mass's free body, the picked mass's and the reference's displacements with each change marked, the
ODS built so far with a quarter cycle on, the mode most like it and the sensors' points, the target modes with the
sensors on them, EfI's eliminations, the methods compared, the auto-MAC, every mass's response over frequency with the
ODS's dots and each mode's share match pair by pair.

### Controls

| Python | egui | Status |
|---|---|---|
| The sensors: Masses, Target modes, Sensors (off when placed by hand), Placed by (EfI, EfI × DPR, evenly, by hand); the targets' note | the same (`planning_trials::plan`) | ported |
| The operating point: Force on mass, Frequency, At mode (sets the frequency to a mode's), Reference on mass; a change of drive marked, the sensors and the reference not | the same (`planning_trials::configure`) | ported |
| The picked element: Element, Its mass m, Its spring k, Its damper c; each changed as it runs (this page's chain only), the change marked | the same (`LivePlanning::set_system`) | ported |
| A sensor spot above each mass, filled with a sensor, hollow without, the reference ringed; a click puts a sensor there or takes it off, placing them by hand | the same (`chain_drawn::SensorSpots`, `ChainDid::SensorToggled`) | ported |
| A handle on each mass, spring and damper, dragged as it runs | the same (`chain_drawn::Grips`) | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play (15 s of run past a touch) | the same | ported |
| Speed (playback), the clock | the same | ported |
| Paused: the trace scrubbed back, the chain drawn then | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Placement: the target modes along the chain with the sensors on them and a line at each; the summary; EfI's eliminations (the dropped one red, the kept bold) and their note; this placement against the methods' and its note; the auto-MAC (an off-diagonal over 0.5 marked) | the same (`planning_views::placement_view`) | ported |
| ODS: every mass's response per newton over frequency, log–log, the operating frequency dashed, the ODS's dots in each mass's color; each mode's share, a bar a mode; the note | the same (`spectrum_curves`, worked out again only when the chain or the driven mass changes; `spectrum_dots`, `parts_view`) | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened (three sensors by EfI, the force and the reference on the last mass, at mode 1) | the same | ported |
| Practice: eight problems, one a spec | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, as on the Single oscillator; the speed sits under the
  chain, not in the run bar.
- **The boxes' names**: the Python's boxes take theirs from their buddy labels, which a screen reader reads but the
  check doesn't; the egui names each box, so they show as egui only.
- **The tables' texts**: the Python's tables aren't read by the check; the egui's are. Their powers of ten read
  10^-5 in both, as the Python's table cells write them.
- **The scale bar while it runs**: both ease the chain's magnification toward its target a little each frame; the
  check draws the Python a frame every half second of a trial's run and the egui once, so a trial that changes the
  swing's size reads another bar length (4.38 mm against 16.4 mm). At rest, as on Model updating, it reads what the
  frames so far left it at.
- **The legends** sit in the corner with least data under them, as on the other pages; where every corner holds data
  (the target modes', the trace's) the Python's goes above the plot, which egui_plot can't do. Their keys are dots.

## Variability & localization (`variability_page`)

Compared with `scripts/parity.py` on 2026-12-24. It covered the opening and six Things to try (5 % scatter in the
springs; Damping scatter only; A tuned bladed disk; Mistune one blade; Strong coupling, 1 % mistuning; Forced response:
one blade takes more), on all 4 tabs, in Light, and in Dark for the first two. Past the names listed below, the texts
match: the readout's wording and numbers, the free body's sizes, the Scatter tab's table, peak and note, the Ring modes'
and Forced tab's notes, every axis. The bladed disk with its blades shaded by how hard they move and the force's
arrows, the picked blade's displacement with the tuned ring's amplitude and each change marked, its free body, the
blades over the tuned ring's with Whitehead's bound, the chains' band, samples and nominal receptance, the frequency
deviations' histograms with their first-order normals, the mode's shape tuned and mistuned, the participation numbers,
each blade's response over the band and the amplification against mistuning match pair by pair. Both apps draw the
chains and patterns with the egui app's generator (`core/xoshiro.py`, #861), so a seed gives the same ring.

### Controls

| Python | egui | Status |
|---|---|---|
| The ring: Blades (a new ring at rest, running on if it was), Coupling, Mistuning (another pattern at that level), Roll another pattern (the next seed), Engine order (its tuned resonance); each as it runs, the change marked | the same (`variability_trials::configure`, `rolled`) | ported |
| The drive: Frequency, Sweep through the band (0.01 Hz/s from below the band, past its top) | the same | ported |
| The picked blade: Blade, Its stiffness (a pattern by hand from then on) | the same (`with_blade`) | ported |
| A click on a blade picks it; a handle on each blade's spring (its stiffness) and on the coupling, dragged as it runs | the same (`ring_drawn::RingView`, `RingDid`) | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play (10 s of run past a touch) | the same | ported |
| Speed (playback), the clock | the same | ported |
| Paused: the trace scrubbed back, the ring drawn then | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Scatter: Masses (the course's chain), the masses', springs' and dampers' scatter, Chains drawn; the receptance's 5–95 % band, five chains and the nominal; each mode's spread by Monte Carlo and to first order; the peak's band; the deviations' histograms and normals; the note | the same (`variability_views::chains_view`, the chains worked out again only when the chain, a scatter or the count changes) | ported |
| Ring modes: Mode; its shape, tuned outlined and this ring's filled; the participation numbers, tuned and this ring's, the drive's frequency marked; the note | the same (`modes_view`) | ported |
| Forced: each blade's response over the band, the tuned ring's dashed, the drive's frequency; the worst blade against mistuning, the mean and worst of 12 patterns, this ring, Whitehead's bound; the note | the same (`forced_view`, the curve worked out once for each ring and order) | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened (12 tuned blades, engine order 3 at its resonance, 5 % scatter in the springs) | the same | ported |
| Practice: eleven problems, one a spec | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, as on the Single oscillator; the speed sits under the
  ring, not in the run bar.
- **The boxes' names**: the Python's boxes take theirs from their buddy labels, which a screen reader reads but the
  check doesn't; the egui names each box, so they show as egui only. The Scatter tab's scatter boxes read "Scatter in
  the masses" and so on, where the Python's buddy labels say "Masses:".
- **The table's name**: the egui names the Scatter tab's table "Each mode's spread"; its cells match.
- **The legends** sit in the corner with least data under them, as on the other pages. Their keys are dots.

### Found by the check, fixed

- The shell's run bar read Qt's "Variability && localization" (and "Signals && spectra" and the other titles with
  an ampersand): the titles are read with one ampersand now (`data::course`).
- The Python and the egui drew different mistuning patterns and scattered chains for the same seed, so the egui
  contradicted its trials' notes: both draw with the egui app's generator now (#861).
- The histograms' step curves came out as filled bands: egui_plot merges a line's points into bands when several
  share a pixel column, which a step's vertical pairs do; they are drawn with `allow_band(false)`.

## Shock and earthquakes (`shock_page`)

Compared with `scripts/parity.py` on 2026-12-24. It covered the opening and six Things to try (Half-sine;
Terminal-peak sawtooth; A component on the last mass; Modes combined; Soft soil; Base isolation), on all 4 tabs, in
Light, and in Dark for the first two. Past the names listed below, the texts match: the readout's wording and numbers,
the free body's sizes, the Spectrum, Building and Design tabs' notes, the modes' table, every axis. The table riding
with the shot, the row of oscillators swinging on it and the building swaying, the picked oscillator's free body, its
trace over the table's with each change marked, the dots of the spectrum built live with the building's modes dotted,
the whole spectrum with its primary and residual and on four-way paper, the story shears of the run against the
spectrum's, and the design spectrum with the records' mean and the building's modes match pair by pair. Both apps draw
the measured pulses and the ground motions with the egui app's generator (`core/xoshiro.py`, #863), so a seed gives
the same record.

### Controls

| Python | egui | Status |
|---|---|---|
| The shot: Input (the classical pulses, Earthquake), Peak, Duration (a pulse's own when picked; off for an earthquake), Fire | the same (`shock_trials::resolve`, `fire`) | ported |
| The row: Q, Mounted on (the table or a floor), each as it runs, the change marked | the same (`configure`) | ported |
| The building: Floors (the course's chain), On bearings, the link to the Simulation page | the same | ported |
| A click on an oscillator picks it; a handle on each floor (its story's stiffness), dragged as it runs | the same (`table_drawn::TableView`, `TableDid`) | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play (1 s of run past a touch) | the same | ported |
| Start with nothing fired fires the shot; Speed (playback), the clock | the same | ported |
| Paused: the trace scrubbed back, the table drawn then | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Spectrum: Primary and residual, Four-way paper; the maximax, the table's peak, the impulse's asymptote, the dots reached; the note | the same (`shock_views::spectrum_view`) | ported |
| Building: Rule; the run's story shears against the spectrum's; the modes' table; the note | the same (`building_view`) | ported |
| Design: a<sub>g</sub>, Ground, ζ, Record; the design spectrum, the records' mean, the building's modes; the note | the same (`design_view`, the records kept by the run's `Records`) | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened (a 10 g, 100 ms half-sine on the four-story chain) | the same | ported |
| Practice: twenty-four problems, three of them specs | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, as on the Single oscillator; the speed sits under the
  table, not in the run bar.
- **The boxes' names**: the Python's boxes take theirs from their buddy labels, which a screen reader reads but the
  check doesn't; the egui names each box, so they show as egui only.
- **The link's sentence**: the egui draws "Its floors, stories and dampers are the Simulation page's chain." in three
  runs around its link, which the check reads as pieces.
- **The legends** sit in the corner with least data under them, as on the other pages. Their keys are dots.

### Found by the check, fixed

- The Design tab's a<sub>g</sub> and S<sub>a</sub> read "a_g" and "S_a": the box's label is the course's rich text,
  subscripted, and the plot's axis "Sa", as the Python's names read.
- The dots plot had a legend the Python's hasn't, and the Design plot's axis didn't start at zero as the Python's does.

## Quarter-car (`quarter_car_page`)

Compared with `scripts/parity.py` on 2026-12-24. It covered the opening and five Things to try (A car on an average
road; A softer damper; A softer spring; A bump; Half a car), on all 4 tabs, in Light, and in Dark for the first two.
Past the names listed below, the texts match: the readout's wording and numbers (the notes' minute, 1.46 m/s², on the
road both apps lay), the free body's sizes, the PSDs, Trade-off and Half car tabs' notes, every axis. The car driving
over the road with its grips and their values, the body's free body, the trace of the road, the wheel and the body
with each change marked, the PSD built by driving with the exact one and the modes dotted, the Trade-off's curves with
this car and the drive's point, and the Half car's shares of the road with the body's modes match pair by pair. Both
apps lay the road with the egui app's generator (`core/xoshiro.py`, #867), so a seed gives the same road.

### Controls

| Python | egui | Status |
|---|---|---|
| The road: Class, Speed, Lay a bump (a bump laid ahead, the drive started) | the same (`LiveCar::bump`) | ported |
| The car: Body, Wheel, Spring, Damper, Tire, Half car, each as it drives, the change marked | the same (`quarter_car_trials::configure`) | ported |
| Grips on the body and the wheel (drag up or right: heavier), the spring and the damper (drag up: stiffer) | the same (`car_drawn::CarView`, `CarDid`) | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play (3 s of driving past a touch) | the same | ported |
| Start, Reset (the same road from its start, at rest); Speed (playback), the clock | the same | ported |
| Paused: the trace scrubbed back, the car drawn then | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| PSDs: Output, Exact PSD; the PSD built by driving, the exact one, the modes; the note | the same (`quarter_car_views::psd_view`) | ported |
| Trade-off: comfort against grip over dampers for four springs, this car, the drive's point; the note | the same (`trade_view`, the sweep kept by the page) | ported |
| Half car: Dynamic index, Rear spring; the shares of the road to bounce and to pitch, the body's modes; the note | the same (`half_view`) | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened (a quarter of a family car at 72 km/h on a class C road) | the same | ported |
| Practice: twelve problems, one of them a spec | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, as on the Single oscillator; the speed sits under the car,
  not in the run bar.
- **The boxes' names**: the Python's boxes take theirs from their buddy labels, which a screen reader reads but the
  check doesn't; the egui names each box, so they show as egui only.
- **The grips' values** (m = 300 kg, k = 20 kN/m, …): the Python's are text items in the scene, which the check reads;
  the egui paints them on the car, so they show as Python only.
- **The legends** sit in the corner with least data under them, as on the other pages. Their keys are dots.

### Found by the check, fixed

- The trace's legend left out the rear wheel on the quarter car; the Python's lists it always.
- The body's free body was drawn small and sideways: it's now the Python's column a force (`drawn::free_body_columns`),
  beside the car at its 3:2.
- The half car's free body crowded five columns: as the Python's, the beam is drawn cut free in the plane
  (`plane_body::plane_free_body`), its forces in rows.

## Fatigue (`fatigue_page`)

Compared with `scripts/parity.py` on 2026-12-24. It covered the opening and four Things to try (A bracket on a shaken
base; Rainflow, a cycle at a time; The ranges; A steeper S–N curve), on all 4 tabs, in Light, and in Dark for the first
two. Past the names listed below, the texts match: the readout's wording and numbers (the notes' minute, 4620 cycles
and a life of 5.43 hours, on the shaking both apps draw), the free body's sizes, the Rainflow, Ranges and Damage tabs'
notes, every axis. The bracket shaking with its grips, its free body, the root's stress with ±σ and each change marked,
the rainflow count with its open stack, the counted ranges against Rayleigh's and Dirlik's and their damage, the S–N
curve with the counted exceedance, and Miner's sum against the two estimates match pair by pair. Both apps shake the
base with the egui app's generator (`core/xoshiro.py`, #871), so a seed gives the same shaking.

### Controls

| Python | egui | Status |
|---|---|---|
| The shaking: Level (flat from 10 to 250 Hz), as it runs, the change marked | the same (`fatigue_trials::configure`) | ported |
| The bracket: Bracket, Payload, Root, Mount, Damping, each as it runs, the change marked | the same | ported |
| Grips on both masses, both springs and both dampers (one damping ratio) | the same (`chain_drawn::ChainView`, `ChainDid`) | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play (3 s of running past a touch) | the same | ported |
| Start, Reset (back to rest, the count emptied); Speed (playback), the clock | the same | ported |
| Paused: the trace scrubbed back, the bracket drawn then | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Rainflow: the last 40 reversals, the cycles counted full and half, the open stack; the note | the same (`fatigue_views::rainflow_view`) | ported |
| Ranges: the counted density against Rayleigh's and Dirlik's, each weighted by its damage; the note | the same (`ranges_view`) | ported |
| Damage: Slope b, Range at 2 million; the S–N curve with the counted exceedance, Miner's sum against the estimates; the note | the same (`damage_view`) | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened (a 2 kg bracket and a 1 kg payload at 0.02 g²/Hz) | the same | ported |
| Practice: nine problems, one of them a spec | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, as on the Single oscillator; the speed sits under the
  bracket, not in the run bar. The Python's Challenge box is the egui shell's Practice.
- **The boxes' names**: the Python's boxes take theirs from their buddy labels, which a screen reader reads but the
  check doesn't; the egui names each box, so they show as egui only.
- **The scale bar's length** (= 5.02 mm against 14.4 mm): each app sizes the bar to its drawing, which the panes'
  widths set.
- **The legends** sit in the corner with least data under them, as on the other pages. Their keys are dots.
- **The Rainflow plot at rest** spans ±3.5σ, where the Python's keeps pyqtgraph's 0 to 1 until a reversal is read.
- **The S–N plot's axes** are ticked at whole decades, where pyqtgraph's labels would crowd.

### Found by the check, fixed

- The free body was drawn as crowded columns: it's now the Python's rows (`drawn::free_body_named`).
- The trace's time axis kept seconds; as the Python's, it takes an SI prefix (ms) over a short span.
- The Ranges plots' names left out "(per MPa)", and the Damage tab's legend left out the counted series before a
  cycle was counted.
- The side panes were wider than the Python's, which squeezed the bracket's free body.

## Vibro-acoustics (`acoustics_page`)

Compared with `scripts/parity.py` on 2026-12-24. It covered the opening and four Things to try (A shaker on a steel
panel, A corner mode, The mass law, Coincidence at an angle), on all 4 tabs, in Light, and in Dark for the first two.
Past the names listed below, the texts match: the readout's wording and numbers, the free body's sizes, the slice's
caption, the Radiation, Transmission and SEA tabs' notes, every axis. The panel's deflection with its nodal lines and
the shaker, its free body, the slice with the landed sound, the panel's section and the incoming wave, the velocity
settling with each change marked, σ against Maidanik's and the infinite plate's with the wavenumbers, the TL against the
mass law, the infinite panel and field incidence, and the loss factors and powers against SEA's match pair by pair.

### Controls

| Python | egui | Status |
|---|---|---|
| The drive: Drive (a shaker or sound), Frequency, Sound's angle, Shaker at x and y (each on only for its drive), as it runs, the change marked | the same (`acoustics_trials::configure`) | ported |
| Sweep (a stepped sweep through the third octaves, a point landing at each; the reader's frequency stops it), Clear points | the same (`recorder::Sweep`) | ported |
| The panel: Thickness, Material, Loss factor η, as it runs | the same | ported |
| The shaker dragged on the panel, kept in from the edges | the same | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play (3 s of the page's clock past a touch) | the same | ported |
| Start, Reset (back to rest, the points kept); Speed (in drive periods), the clock | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Radiation: σ landed now and earlier against Maidanik's and the infinite plate's, f<sub>c</sub> and the drive marked; the wavenumbers; the note | the same (`acoustics_views::radiation_view`) | ported |
| Transmission: the TL landed now and earlier against the mass law, the infinite panel at the angle and field incidence, the angle's coincidence marked; the note | the same (`transmission_view`) | ported |
| SEA: η<sub>rad</sub> against ρcσ/ωm″ and η; the shaker's power in and the sound out against SEA's; the note | the same (`sea_view`) | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened (3 mm steel, the shaker at 500 Hz) | the same | ported |
| Practice: twelve problems, one of them a spec | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, as on the Single oscillator; the speed sits under the
  slice, not in the run bar. The Python's Challenge box is the egui shell's Practice.
- **The boxes' names**: the Python's boxes take theirs from their buddy labels, which a screen reader reads but the
  check doesn't; the egui names each box, so they show as egui only.
- **The legends' names** with a subscript (k<sub>b</sub>, η<sub>rad</sub>) read k_b and η_rad: egui's legends are
  plain text. The legends sit in the corner with least data under them, as on the other pages.
- **The slice's sound** shows in the egui app as soon as a test's step lands its point; the Python's works it out off
  the GUI thread, so its shot can catch it still "Updating…", the slice captioned "The sound lands with the first
  point."

### Found by the check, fixed

- The Python labeled a sweep's slice with the next band's frequency and worked its axes out for it: the slicer's
  request read a variable the sweep then rebound (`gui/vibroacoustics.py`'s `_measure`). Fixed there, and a check
  added to the Python page's tests.
- The Python's velocity axis read "mmm/s" and "µmm/s", pyqtgraph's prefix on a unit that had one: both apps now plot
  it in m/s, prefixed.
- The free body was drawn in rows: it's now the Python's columns (`drawn::free_body_columns`).
- The Sweep button takes the Python's action color, filled while it sweeps.

## Duffing & Mathieu (`duffing_page`)

Compared with `scripts/parity.py` on 2026-12-25. It covered the opening and four Things to try (Hardening spring: up,
then down, Two stable states, Pluck it: the backbone, Pump a linear spring), on all 4 tabs, in Light, and in Dark for
the first two. Past the names listed below, the texts match: the oscillator's info, the readout's wording and numbers,
the free body's sizes, the spring's k and k₃, the Response's, phase plane's and chart's notes, every axis. The mass on
its spring with its forces, the displacement with each change marked, the Response's landed points, sweep cycles and
backbone dots against harmonic balance, the phase plane with its section, and the Ince–Strutt chart's points match pair
by pair.

### Controls

| Python | egui | Status |
|---|---|---|
| The oscillator: Mass m, Stiffness k, Cubic k₃, Damping c, as it runs, the change marked; the info under them | the same (`duffing_trials::DuffingState::params`, `duffing_views::info`) | ported |
| What acts on it: Mode (free, drive, pump), Force F (driven only), Pump μ (pumped only), Frequency f, Sweep (not when free; the reader's frequency stops it) | the same (`live_duffing::LiveDuffing::sweep`) | ported |
| The mass plucked (past a softening spring's hilltop), its grips setting m, k and c as it runs; k₃ on the spring's label | the same (`drawn::BodyView::start_pluck_reaching`, `set_spring_label`) | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play (2 s of run past a touch) | the same | ported |
| Start, Reset (back to rest, the points kept); Speed, the clock; paused, the scrub | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Response: the points landed by dwelling now and before a change, a sweep's cycles by leg, a free swing's on the backbone, harmonic balance's curves on request; Show the theory, Clear points; the note | the same (`duffing_views::response_view`), worked out again every 0.2 s of run and on a change | ported |
| Phase plane: the path since the change, the Poincaré section, the harmonics in the note | the same (`phase_view`) | ported |
| Ince–Strutt: a point for each pump setting tried from rest, the pump now; Floquet's chart with its zero line and harmonic balance's tongue on request, off the GUI thread; a click pumps there from rest | the same (`chart_view`, `chart`; the chart on a worker thread, at once when its tab is picked) | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened (the hardening spring driven at 3 Hz, started as the Python's `apply_trial` starts it) | the same | ported |
| Practice: sixteen problems | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The run button's, clock's and trials combo's names**, as on the Single oscillator. The Python's Challenge box is
  the egui shell's Practice.
- **The boxes' names**: the Python's boxes take theirs from their buddy labels, which a screen reader reads but the
  check doesn't; the egui names each box, so they show as egui only.
- **The Response's name when pumped**: the Python names a plot once, when the page is built (`accessible.name_plots`),
  so its Response keeps "Amplitude (first harmonic) against Frequency" when the axis turns to the half harmonic; the
  egui's name follows the axis. The axes themselves match.
- **The scale bar at rest** (7.08 µm against the Python's 6 to 11 µm, as its tabs' sizes differ) and the phase plane's
  empty axes in mm against m: nothing has moved, so each app sizes an empty drawing its own way.

### Found by the check, fixed

- The Ince–Strutt tab carried the Response's Show the theory and Clear points: the Python's are on the Response tab
  only.
- Paused, the drawing kept the scale it had while running; the Python's pause scrubs to the end, which fits the scale
  at once (19.7 mm after the backbone trial's 6 s).

## Fluid–structure (`fluid_page`)

Compared with `scripts/parity.py` on 2026-12-25. It covered the opening and four Things to try (A cylinder in water,
Close the gap, Sloshing in a tank, A tuned liquid damper), on all 4 tabs, in Light, and in Dark for the first two. Past
the names listed below, the texts match: what runs, the readout's wording and numbers, the free body's sizes, the
springs' and masses' labels, every tab's note, the legend. The cylinder in its flow, the tank's surface, the structure
with its forces, the strip with each change marked, and every tab's landed points against the theory match pair by
pair.

### Controls

| Python | egui | Status |
|---|---|---|
| What runs: Body (the cylinder, the tank held, the tank on a structure), its info; another body starts at rest on its tab | the same (`fluid_views::info`, `fluid_trials::body_tab`) | ported |
| The cylinder: Density ρ<sub>s</sub>, Stiffness k, Damping c, Fluid, In a pipe, Pipe R<sub>o</sub>/R (in a pipe only), as it runs | the same (`FluidState::params`) | ported |
| The tank: Length L, Depth d, Screens ζ<sub>d</sub>; the structure: Mass M, Frequency f<sub>s</sub>, Drive, Frequency f (driven only) | the same | ported |
| The body plucked, the surface tapped, grips setting ρ<sub>s</sub>, k, c and M as it runs (M in kg on the grip, t in the box) | the same (`fluid_drawn::FluidView`) | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play (2 s of run past a touch) | the same | ported |
| Start, Reset (back to rest, the points kept); Speed, the clock; paused, the scrub | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Added mass: each ring's C<sub>a</sub> against the gap, and its frequency's fall against the density ratio, the theory on request; Show the theory, Clear points; the note | the same (`fluid_views::added_view`); the run looked at every 0.2 s by `fluid_trials::Lander`, the Python's `_measure` | ported |
| Sloshing: each tap's slosh frequency against the depth, shallow, deep and exact on request | the same (`slosh_view`) | ported |
| Damper: the structure's swing at each frequency held, now and before a change; bare, Den Hartog's and the tank's response on request | the same (`damper_view`) | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened (the cylinder in open water, at rest) | the same | ported |
| Practice: fourteen problems | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The run button's, clock's and trials combo's names, and the boxes'**, as on Duffing & Mathieu.
- **The strip's name for a tank**: the Python names its plot once, when the page is built, so it stays "Displacement
  x against Time" when the axis turns to the surface or the structure; the egui's name follows the axis. The axes
  themselves match.
- **The axes' subscripts**: the Python's rich text (C<sub>a</sub>, R<sub>o</sub>, k<sub>s</sub>) against Unicode's
  (Cₐ, Rₒ, kₛ; ρs/ρf, as Unicode has no subscript f), as on the other ported pages. The plots' names match.
- **The scale bar**: it eases toward its target 0.03 of the way at each draw, as the Python's does, and both begin
  from the same scale (the egui fits once as it builds, as the Python's first draw does). The egui harness draws more
  frames before its shot, so the bar sits nearer its target: 26.9 against 28.2 mm after the cylinder's 4 s, 26.4
  against 61.9 mm in the narrow pipe. At rest, as on Duffing & Mathieu, each sizes an empty drawing its own way.
- **A log axis's end ticks** (0.1 and 10,000 on the density ratio): egui labels them where pyqtgraph leaves them off.

### Found by the check, fixed

- The tab plots' names dropped their units (pyqtgraph keeps "(Hz)" in a label it doesn't prefix): named as the
  Python's.
- The form labels showed their `<sub>` tags, and then wrapped mid-word: rich text, on one line.
- The body and its forces were squashed, the forces' rows overlapping: the side panels at the Python's widths.
- The forces were grey: their energy colors, as the Python's.
- Paused, the scale bar snapped to its target: the Python's snaps only on a scrub.

## Self-excited vibration (`self_excited_page`)

Compared with `scripts/parity.py` on 2026-12-25. It covered the opening and four Things to try (Negative damping on
a belt, Stick-slip, Lock-in, A wing speeding up), on all 4 tabs, in Light, and in Dark for the opening and the first.
Past the names listed below, the texts match: what runs, the readout's wording and numbers, the free body's sizes,
the springs' and masses' labels, every tab's note. The block on its belt, the square, the cylinder with its wake and
the wing on their springs, the forces across or up, the strip with each change marked, every tab's landed points
against the theory and the phase plane's path match pair by pair.

### Controls

| Python | egui | Status |
|---|---|---|
| What runs: Body (the belt, the square, the cylinder, the wing), its info; another body starts at rest on its tab, its own boxes back to its defaults | the same (`self_views::info`, `self_trials::body_tab`, `SelfState::resolved`) | ported |
| Its source, mass, spring and damper: the speed (its label the body's), Mass m, Stiffness k, Damping c, as it runs | the same (`SelfState::params`) | ported |
| The belt's μ<sub>s</sub> and μ<sub>k</sub>; the section's side; the cylinder's diameter; the wing's center of mass | the same, each for its body only | ported |
| The body tapped by hand (at rest the whole drag a tap), grips setting m, k, c and the speed as it runs | the same (`self_drawn::SelfView`) | ported |
| Things to try: the combo, its note, ◂ ▸; predictions after play (2 s of run past a touch) | the same | ported |
| Start, Reset (back to rest, the points kept); Speed, the clock; paused, the scrub | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Onset: each tap's ζ and frequency against the speed (the wing's two modes), the linearized theory on request; Show the theory, Clear points; the note | the same (`self_views::onset_view`); the run looked at every 0.2 s by `self_trials::Lander`, the Python's `_measure` | ported |
| Amplitude: each steady swing and its frequency over the body's own against the speed (the cylinder's reduced velocity), the onset, galloping's branches and the Strouhal line on request | the same (`amplitude_view`) | ported |
| Phase plane: the path since the change over its last eight periods, the belt's speed, the last cycle's books | the same (`phase_view`) | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened (the block on its belt, at rest) | the same | ported |
| Practice: fifteen problems | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The run button's, clock's and trials combo's names, and the boxes'**, as on Duffing & Mathieu.
- **The plots' names after another body**: the Python names its plots once, when the page is built, so they stay
  "Block's x against Time" and "… against Belt speed V (m/s)" for the cylinder or the wing; the egui's follow the
  axes, as on Fluid–structure. The axes themselves match.
- **The reduced velocity's subscript**: U/f<sub>n</sub>D in the Python's rich text, U/fₙD in Unicode.
- **A force's last digit** after the cylinder's 40 s (798 against 799 mN): the run's round-off.

### Found by the check, fixed

- The phase plane drawn at rest asked egui_plot for a dashed line a million times the plot's width, which it cut into
  dashes until it ran out of memory: the belt's line is drawn across the plot only, as Qt clips it.
- The phase plane's name carried its units: named as the Python's.
- The Python opened with its scale bar reading 570 µm, written before its first fit; it reads the 33.8 µm it's drawn
  at, as the egui did.

## Active control (`active_control_page`)

Compared with `scripts/parity.py` on 2026-12-25. It covered the opening and five Things to try (Velocity feedback
at the tip, Position instead, Sensor and actuator apart, Active against a tuned mass damper, Skyhook on a shaking
floor), on all 4 tabs, in Light, and in Dark for the opening and the first. Past the names listed below, the texts
match: the readout's wording and numbers, the free body's sizes, the push's label under the actuator, every tab's
note. The chain with its sensor's diamonds and actuator's triangles and the absorber set on its mass, the traces
with each change marked, the taps' poles against each mode's exact ζ, the locus and the response against the exact
curves match pair by pair.

### Controls

| Python | egui | Status |
|---|---|---|
| The loop: Masses (the course's chain), Sensor on mass, Actuator on mass, Feeds back (velocity or displacement), Gain (its unit the law's), Lags τ, Actuator's limit ("none" at 0), Loop on, as it runs | the same (`control_trials::configure`) | ported |
| The disturbance: a tap, a sine force or the floor shaking; On mass, Frequency (each where it applies) | the same | ported |
| The picked element: m, k, c in boxes and on grips, as it runs (this page's chain only) | the same (`chain_drawn::ChainView`'s grips) | ported |
| A click on a mass taps it; on a diamond or triangle, moves the sensor or the actuator; Tap | the same (`chain_drawn::LoopSpots`) | ported |
| Things to try: the combo, its note, ◂ ▸; a trial sets it going and taps it; predictions after play (3 s of run past a touch) | the same | ported |
| Start, Reset (back to rest, a sweep started again); Speed, the clock; paused, the scrub | the same | ported |

### Tabs

| Python | egui | Status |
|---|---|---|
| Damping: each tap's poles landed once its ring is long enough, against the gain, each mode's exact ζ (a line that ends: overdamped), the gain set; Clear points; the note | the same (`control_views::damping_view`, `live_control::damping_point`) | ported |
| Root locus: the poles at the gain set, the gains visited, the open loop's poles, the whole locus on request; a pole dragged along its path sets the gain | the same (`locus_view`); the drag picks the path's point nearest the pointer on the screen, as the Python's `DragDot` | ported |
| Response: Response of mass, the tuned mass damper and its mass ratio; a dwell every 0.25 s once steady, Sweep (an action toggle), Clear points; the exact curves (no control, the loop, the absorber), the drive's line | the same (`response_view`, `recorder::Sweep`) | ported |
| Theory: the notes, in the tab | no tab: Notes in the run bar, or F1 (#950 B7) | dropped: see the shell |
| Defaults: the page as it opened (the course's four masses, at rest) | the same | ported |
| Practice: twelve problems | the same (`practice.rs`) | ported |

### Known differences the check lists

- **The run button's, clock's and trials combo's names, and the boxes'**, as on Duffing & Mathieu.
- **The chain's scale bar**: both ease the magnification toward its target a little each frame; the check draws the
  Python a frame at a time and the egui once, so it reads another length (16.9 µm against 7.08 µm at the opening).
  Run live, the two fit alike.
- **The plots' names after a change**: the Python names its plots once, when the page is built, so they stay
  "|X/F| against Frequency" and "… against Gain (N·s/m)"; the egui's follow the axes ("|X4/F| (receptance)", "Gain
  (N/m)" for displacement feedback), as on Self-excited vibration. The axes themselves match.
- **The push's axis on the shaking floor** reads N where the egui's reads mN: pyqtgraph keeps the prefix it had
  before the push grew, as on Random vibration.

### Found by the check, fixed

- The damping plot's name dropped the gain's unit: named with it, as the Python's.
- The actuator's limit at 0 read "none N": "none" alone, as Qt's special value text shows it.
- The push's axis with nothing pushed yet read mN round egui's default range: it spans about ±1 N, as pyqtgraph's
  does round a flat zero.
- Sweep was a plain button: an action toggle, as the Python's.
