# The UI spike (#689 item 13)

Two front ends for the same page, the Single oscillator, to choose the app's next UI from (item 14): **egui**
(Rust, drawn on the GPU, native and in the browser) and a **TypeScript** web page over the same Rust model
compiled to WebAssembly. Nothing here is part of the app, and the app doesn't build it.

- `core/`: the model both drive. The Single oscillator, live and stepped by the exact first-order hold, with
  the app's live-change rules and energy books, in plain Rust with no dependencies. `cargo test -p spike-core`
  checks it against the Python's golden live run (`tests/golden/sdof.json`): all 13 columns of the record,
  to 1e-6.
- `egui/`: the page in egui, done first.
- `wasm/`: the core for the TypeScript page, a thin `wasm-bindgen` binding (the numerics stay in `core/`).
- `web/`: the page in TypeScript.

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

**TypeScript, web:** in `spike/web/`, `npm ci` once, then `npm run build` and `npm run serve`, and open
http://127.0.0.1:8080. It needs Node (and npm), and `wasm-bindgen-cli` at the crate's version
(`cargo install --locked wasm-bindgen-cli --version 0.2.130`). It shows the notes exported for KaTeX: first
`uv run python scripts/export_notes.py spike/notes-katex --equations katex`.

**Timings:** `SPIKE_BENCH=20 cargo run --release -p spike-egui` runs a scripted 20 s (plucked, then driven at
3.2 Hz, k changed every 3 s) and prints the frame and CPU times as JSON when it closes. On the web, either
page's `index.html?bench=20` runs the same and puts them in the page title.

## What we found

### Timings (2026-12-20, Linux, Xvfb at 1280 × 800, Mesa's software OpenGL, Firefox 146)

The same scripted 20 s on each, run twice; the runs agreed to within 0.1 ms.

| | egui, native | egui, web | TypeScript, web |
| --- | --- | --- | --- |
| Frame rate | 111 fps (unthrottled) | 58.8 fps (the browser's 60 Hz) | 58.5 fps (the browser's 60 Hz) |
| CPU a frame: median / 95th % / mean | 3.8 / 6.1 / 4.1 ms | 2 / 3 / 1.85 ms | 4 / 6 / 4.4 ms |
| What it ships | Stripped binary: 11.4 MB on Linux, 5.5 MB on macOS | 4.6 MB wasm (1.95 MB gzipped) | 56 KB wasm + 334 KB JS + KaTeX's fonts |

Firefox rounds its timers to 1 ms, so its medians are whole numbers; the means are the better guide there.
The CPU columns don't count quite the same work. egui's is its frame up to handing it to the GPU, and the
rasterizing happens there (here a software GPU, in other threads). The TypeScript page's is its own script:
stepping, uPlot and the canvas drawing, which Firefox rasterizes on the CPU here. Both pages decimate their
plots the same way, to the min and max of each pixel column.

The Python app's Single oscillator, timed the same way (`scripts/mac_timings.py "single oscillator"`, same
Xvfb), takes about 8 ms a frame: work 3.6–4.2 ms (stepping 0.3) and paint 3.9–4.7 ms. It shows more,
though (more plots, the FRF recorder), so the two aren't like for like.

**Both are fast enough for this page with plenty to spare.** The numbers that matter are on a real GPU and a
Retina display: try both on the Mac.

### egui: what it was like to build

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

### TypeScript: what it was like to build

- **A second language and a JavaScript toolchain.** Node and npm, four packages pinned in `package-lock.json`
  (TypeScript 7, esbuild, uPlot, KaTeX; 52 MB of `node_modules`), and `wasm-bindgen-cli` to make the glue.
  npm 11 no longer runs packages' install scripts unless approved; esbuild and TypeScript work without theirs.
  The build is quick: esbuild bundles in about 50 ms, after cargo builds the wasm.
- **The boundary is small and typed.** `wasm-bindgen` writes the TypeScript types for the Rust side
  (`pkg/spike_wasm.d.ts`), so a wrong call fails `tsc`. Each frame the page takes only the new samples
  (`Live.take`), a few dozen numbers.
- **The notes are at home.** They go inline as the exported HTML, equations typeset by KaTeX from their LaTeX:
  real text, so browser find, selection, zoom and screen readers work, and links between pages load in the
  pane. Running them through Firefox's MathML found three equations whose `_{\max}` KaTeX writes as invalid
  MathML (a fix for main, separate from the spike).
- **Controls are the browser's own** (number boxes, a select, a checkbox): labels, keyboard and screen
  readers come free, and they follow the system's theme. CSS lays the page out in three columns in a few lines.
- **Drawing the body is as direct as in egui:** a 2D canvas, redrawn each frame from the model's state. uPlot
  needed a small plugin to mark the changes, and one x shared by a plot's series (the decimation keeps every
  series' min and max a column).
- **Desktop would need a wrapper.** This runs in a browser; as a desktop app it would go in Tauri (the
  system's webview) or Electron (its own Chromium).
- **The exported notes' figures** have their colors baked in at export (Light here). A web front end would
  want them drawn in `currentColor`, so they follow the page's theme.
