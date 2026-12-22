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
| Run bar: Start/Pause/Resume, Reset, Speed, the clock | Start/Pause, Reset; Speed and the clock on the page | ported |
| Run bar: Hold curves, Clear held, H / Shift+H | none | gap |
| F5 Present; F6 pointer, F7 ink, Esc | none | gap |
| Alt+PgDown / PgUp (next and previous Thing to try) | none | gap |
| Keys (the list of keys) | Keys | ported |
| Ctrl+Z / Ctrl+Shift+Z (builders only) | none | not yet: no builder is ported |

## Single oscillator (`sdof_page`)

Compared with `scripts/parity.py` on 2026-12-22. It covered the opening and four Things to try (Ringing down,
A rotating unbalance, the sweep, Four loops), on all 5 tabs, in Light and Dark.

### Controls

| Python | egui | Status |
|---|---|---|
| Mass m, Stiffness k, Damping c, Damper | the same | ported |
| The boxes' numbers ("1 kg", "3 × fₙ", "0.0001 kg·m") | "1.000 kg", "3.00 × fₙ", "0.000100 kg·m" | gap: trailing zeros (`entry`'s rule) |
| Input, Force F, Frequency, Unbalance mₑe | the same | ported |
| Tune to fₙ | the same | ported |
| Apply force / Force on: click to stop (filled, red) | the same, as a plain toggle | gap: its styling |
| Things to try: the combo and its note | the same | ported |
| ◂ ▸ beside the combo | none | gap |
| fₙ, ζ readout under the boxes | the same | ported |

### The body and its forces

| Python | egui | Status |
|---|---|---|
| Mass, spring, damper and grips, labeled | the same | ported |
| Scale bar, with its arrow marks | without the arrow marks; its length differs (= 10 mm against = 20 mm) | gap |
| Free-body diagram: kx, cẋ, f, mẍ with their sizes | the same | ported |
| The rotating unbalance's cẋ reads 23.1 mN | 23.2 mN | gap: a rounding to find |
| The body's and diagram's names for a screen reader ("The mass on its spring and damper, moving", "The forces on the mass") | none | gap |

### Time plots

| Python | egui | Status |
|---|---|---|
| Displacement x (mm), Drive f (mN) against Time (s) | in m and N | gap: units |
| Ticks every second | every 2 s | gap: ticks too sparse |
| A diamond on the cursor's line | the line only | gap |
| Peaks marked | the same | ported |
| Status line under the plots | the same | ported |
| Accessible names ("Displacement x against Time") | "Displacement against time" | gap: wording |

### Energy tab

| Python | egui | Status |
|---|---|---|
| Energy (mJ) against time, four curves, legend off the data | in J; the legend over the data, sorted alphabetically | gap: units, legend |
| Empty plot and its legend before a run ("Start it, or pluck the mass…") | a sentence only ("Pluck the mass or drive it…") | gap: wording, plot |
| The balance table (put in, taken out, stored, closing) | the same | ported |

### Frequency response tab

| Python | egui | Status |
|---|---|---|
| Sweep (filled, red), from, to, points; Clear points; Show the theory | the same; the sweep a plain toggle | gap: its styling |
| \|X\|k/F against Frequency (Hz); Lag (°) | "Amplitude \|X\|k/F" against "frequency"; lag ticks only 0 and 100 | gap: wording, ticks |
| Log ticks 1, 2, 5, 10 | 1, 10 | gap: ticks |
| Nyquist (Re H, Im H in mm/N) and the phasors | in m/N | gap: units |
| The verdict text under the plots | the same | ported |

### Loop & loss tab

| Python | egui | Status |
|---|---|---|
| Damping force alone (the checkbox) | the same | ported |
| Hysteresis loop in mm and mN, "This run" in the legend | in m and N; "this run"; the legend over the data | gap |
| Loss factor η against Frequency / fₙ | the same | ported |
| none | Storage K′/k against frequency | gap: the egui has a plot the Python doesn't. Drop it, or add it to the Python |

### Poles & phase plane tab

| Python | egui | Status |
|---|---|---|
| Poles: large red dots, draggable | small blue crosses | gap: the markers |
| The pole readout | the same | ported |
| Phase plane: Velocity / ωₙ (mm) against Displacement (mm) | in m | gap: units |

### Theory tab

| Python | egui | Status |
|---|---|---|
| The notes, in the tab | a pointer to the notes in the browser | dropped: see the shell |
