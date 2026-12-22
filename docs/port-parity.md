# The egui port's parity

What each ported page of the egui app (`native/app/`, #689 item 14) has of the Python page it replaces: every
control, tab, plot, key and button, each marked as one of these:

- **ported**: it's there and shows the same;
- **gap**: it's missing or shows differently, to be fixed;
- **dropped**: left out on purpose, for the reason given.

A page's port PR adds its table. A PR that closes a gap marks its row in the same commit.

`scripts/parity.py` builds the evidence:

- It puts both apps in the same states: as each page opens, and a few of its Things to try run on by the same
  simulated time.
- It shows them side by side on every tab, in Light, and in Dark for the first two states.
- It lists the texts only one side shows, and the near-matches with the words that differ.

Every port PR runs it and says in its description what the pairs and texts showed. It needs the Rust toolchain, and
a display or `xvfb-run`:

```
uv run python scripts/parity.py sdof_page      # parity/sdof_page/report.html
```

The window chrome the pages share is listed once, under [The shell](#the-shell).

## The shell

| Python | egui | Status |
|---|---|---|
| Group tabs, page tabs | Pages: the course list, folded or shown (#744) | ported, as a list |
| Ctrl+1 … 9, Ctrl+PgDown/PgUp, Ctrl+Shift+PgDown/PgUp | the same | ported |
| Defaults, Ctrl+R | Defaults, Ctrl+R (#746) | ported |
| Practice, Ctrl+F2 | Practice, Ctrl+F2 (#748) | ported |
| Theme box | Theme box | ported |
| Theory, F1 (the page's Theory tab) | Notes, F1: the page's notes in the browser | dropped: the notes are exported HTML, read in the browser (step 1) |
| Theory window, Ctrl+F1; Ctrl+F; Alt+← / →; Ctrl+= / − / 0 | the browser's own search, history and zoom | dropped: the notes are in the browser |
| Size box (scales the window) | none | gap |
| About | none | gap |
| Run bar: Start/Pause/Resume, Reset, Speed, the clock | the same; Speed and the clock on the page | ported |
| Run bar: Hold curves, Clear held, H / Shift+H; Defaults clears them | the same (`plots.rs`) | ported |
| F5 Present; F6 pointer, F7 ink, Esc | none | gap |
| Alt+PgDown / PgUp (next and previous Thing to try) | the same | ported |
| Keys (the list of keys) | Keys | ported |
| Ctrl+Z / Ctrl+Shift+Z (builders only) | none | not yet: no builder is ported |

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
| Ticks about 45 px apart; each decade's 1, 2, 5 on log axes; the lag's 0, 45, 90, 135, 180 | the same | ported |
| Legends in the order added, moved off the data, every law listed even when empty | the same, in egui's four corners: the Python also has the middle of each edge, and above the plot where every spot covers data (the Energy tab's) | ported; above the plot, a gap egui_plot can't close |
| A plot's screen-reader name, "⟨y⟩ against ⟨x⟩" | the same | ported |
| The scrub: a line with a diamond on both time plots | the same | ported |
| Poles: red dots 14 px across, draggable | the same | ported |
| none | Storage K′/k against frequency | dropped from the egui: the Python computes it but doesn't plot it |

### Theory tab

| Python | egui | Status |
|---|---|---|
| The notes, in the tab | a pointer to the notes in the browser | dropped: see the shell |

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
