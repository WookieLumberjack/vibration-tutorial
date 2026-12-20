# The UI spike (#689 item 13)

Two front ends for the same page, the Single oscillator, to choose the app's next UI from (item 14): **egui**
(Rust, drawn on the GPU, native and in the browser) and a **TypeScript** web page over the same Rust model
compiled to WebAssembly. Nothing here is part of the app, and the app doesn't build it.

- `core/`: the model both drive. The Single oscillator, live and stepped by the exact first-order hold, with
  the app's live-change rules and energy books, in plain Rust with no dependencies. `cargo test -p spike-core`
  checks it against the Python's golden live run (`tests/golden/sdof.json`): all 13 columns of the record,
  to 1e-6.
- `egui/`: the page in egui, done first.
- `web/`: the page in TypeScript, to come.

Each page has: Start/Pause (Space) and Reset; m, k and c changed live; a harmonic drive; three things to try;
the mass to grab and let go; a live free-body diagram; x and f against time, the changes marked; the energy
books; and the notes, as the exported HTML (`scripts/export_notes.py`).

## Building and running

First export the notes the pages open: `uv run python scripts/export_notes.py spike/notes` (from the repo's
root; `spike/notes/` is ignored).

**egui, native:** `cargo run --release -p spike-egui` (in `spike/`). "The notes" opens them in the browser.
Linux needs `libxkbcommon-x11-0` (most desktops have it).

**egui, web:** `trunk serve --release` in `spike/egui/` (`cargo install --locked trunk`; trunk fetches its own
`wasm-opt`), then open http://127.0.0.1:8080. The notes sit beside the page, as HTML.

**Timings:** `SPIKE_BENCH=20 cargo run --release -p spike-egui` runs a scripted 20 s (plucked, then driven at
3.2 Hz, k changed every 3 s) and prints the frame and CPU times as JSON when it closes. On the web,
`index.html?bench=20` runs the same and puts them in the page title.

## What we found

### egui (2026-12-20, Linux, Xvfb at 1280 × 800, Mesa's software OpenGL)

| | Native | Web (Firefox 146) |
| --- | --- | --- |
| Frame rate | 110 fps unthrottled | 58.8 fps (the browser's 60 Hz) |
| CPU a frame, median / 95th % | 3.8 / 6.1 ms | 2 / 3 ms (Firefox rounds its timers to 1 ms) |
| Size | 11.4 MB binary, stripped | 4.6 MB wasm, 1.95 MB gzipped (with 0.4 MB of fonts) |

The Python app's Single oscillator, timed the same way (`scripts/mac_timings.py "single oscillator"`, same
Xvfb), takes about 8 ms a frame: work 3.6–4.2 ms (stepping 0.3) and paint 3.9–4.7 ms. It shows more,
though (more plots, the FRF recorder), so the two aren't like for like.

What it was like to build:

- **One language, one toolchain.** cargo alone builds the native app; trunk (a cargo install) builds the web
  one. No Node.
- **The same code runs natively and in the browser.** The only differences are the entry point, how the
  notes open, and where the timings go.
- **Immediate mode suits a live page.** Each frame the page is drawn from the model: no widget tree to keep
  in step, nothing to free, none of the lifetime bugs PySide gives us.
- **Text and maths are the weak spot.** egui's layout has no maths: a subscript is a smaller run set low
  (`fₙ` above), and a glyph the fonts lack shows as a box (egui's own fonts have no ₙ, ẋ or ▶). The app's
  own fonts (IBM Plex Sans, STIX Two) load in a few lines. Equations in the notes would need them as images.
- **The notes stay HTML.** In the browser they sit beside the canvas in an iframe, unchanged; natively they
  open in the browser. Showing them inside a native egui window would mean rewriting them or embedding a
  webview.
- **Accessibility.** Natively, egui speaks to screen readers through AccessKit. On the web the page is one
  canvas: browser find, text selection and screen readers see nothing in it (the notes beside it are fine).
- **Plots.** egui_plot did what the page needs: lines, markers for the changes, legends, axis labels.
  Decimating to two points a pixel column (min and max) is the page's own job, as it is in the Python app.
- **The look** is egui's own, the same on every platform, and follows the system's light or dark theme.
  Matching the app's theme roles is possible (egui's `Visuals`), but more work than CSS.
