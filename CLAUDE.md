# vib_tutorial

A real-time course in mechanical vibration: 39 pages, each a system running live that the reader handles. The app is
Rust with an egui interface, in `native/`; the Python package in `src/vib_tutorial/`, managed with uv, holds the
course's content (each page's trials, problems and notes), the reference models the Rust is checked against, and
the notes' export. A module's docstring says how it works and, under *Working on it*, what to keep and which tests
check it: read it before changing the module, and keep it up to date there, not here. Each page's modules are listed
in [`docs/code-layout.md`](docs/code-layout.md#the-pages-module-by-module).

**Option (b) (#950 A12):** the Python app (PySide6) that drew the pages was retired after v0.3.0; its code is in the
git history. The Python stays as content and reference, with no Qt: the package, the notes' export and the tests must
not need it. New pages and features are written in the egui app.

**Where content is written (#950 decision 10):** a page's content stays in Python and is exported
(`course/<page>_trials.py` → `scripts/export_native_data.py` → `native/data/`): its trials, its controls' tips, its
problems, its notes (`theory/`) and figures. When a page's model changes on purpose (B8), Rust takes that page over
in the same PR: its model, readouts and problems become the Rust's, its tests and its notes' `quoted()` ties move to
Rust, and the Python copy is deleted. Python then keeps only what the export ships: the trials' text, the tips, and
the problems' keys, titles and hints. The Simulation page's takeover is the pilot (its content little changed) and sets the recipe for the
pages after it. A page not yet taken over keeps its Python as the reference.

## Running, testing, style

- Run: `cd native && VIB_NOTES=../notes cargo run --release -p vib-app`, after `cargo run -p vib-notes -- ../notes`
  once (F1 opens the notes from that folder). Build the tests in the dev profile, never
  `cargo test --release` (fat LTO across the test binaries).
- The egui app's tests: `cargo test -p vib-app` runs it headless through AccessKit (egui_kittest): every control
  named, every glyph in a font (`look.rs`). Each crate's tests are one program, `tests/main.rs`: give a new test file
  its `mod` there. The models': `cargo test -p vib-models`, against the Python's golden fixtures.
- The Python's: `uv run pytest` (up to 4 xdist workers); `-m "not slow"` is the quick loop a PR's CI runs, with the
  Rust crates' tests (`.github/workflows/tests.yml`). The whole Python suite and the crates' tests run nightly on all
  three platforms (`release.yml`): run the whole suite before pushing, and check the exit code, not just the
  summary. `-n0` debugs a test in one process. pytest-timeout fails a test past 300 s; a slower one takes
  `@pytest.mark.timeout(...)`. A core test over 10 s is marked `slow`.
- Style: `cargo fmt` and `cargo clippy -- -D warnings` in `native/`; `uv run ruff check` and `uv run ruff format` over
  the whole repo (the *Lint* workflow checks all four, and `cargo deny check` the dependencies, `native/deny.toml`). The
  Rust is `rust-toolchain.toml`'s version everywhere; cargo runs `--locked` in CI. The ignored ruff rules are deliberate
  (capital matrices, Unicode maths): keep to them rather than adding `noqa`s. `uv run mypy` checks the whole package and
  is clean: keep it so. `.pre-commit-config.yaml` runs ruff, mypy, rustfmt, clippy and vulture (dead code: delete what
  nothing calls, or keep it in `vulture_whitelist.txt` under its reason).
- Typing (Python): an attribute worked out later is `X | None`, and the code that uses it asserts it's set and why,
  or a getter makes it. A dataclass field `__post_init__` fills in is typed as what it becomes.

## The test policy (#950 decision 5)

- The golden fixtures (`tests/golden/`, written by `tests/golden.py`) stay, frozen, as the fallback, above all where
  SciPy is the reference. `LINUX_ONLY` masks the cases another platform's rounding moves.
- New code gets Rust unit tests.
- When a model changes on purpose, that page's Python unit tests move to Rust in the same PR, and its fixture is
  rewritten from Rust and the diff reviewed: `VIB_BLESS=1 cargo test -p vib-models <page>` writes the Rust's values
  where they moved (where its tests compare through `helpers::fixture` and `near`: so far 2 test files,
  `isolation_views.rs` and `sim_views.rs`; the rest, comparing by `close` or a `near` of their own, fail under it;
  convert a page's tests in or just before the PR that first changes its model, #950 decision 11), marks the
  fixture the Rust's (which `test_golden.py` then skips), and `scripts/golden_diff.py` lists what changed. A fixture
  records the machine that wrote it (`"written"`). Moving the rest in batches is an option for later.
- A fixture the Python still owns is rewritten from the Python with `VIB_WRITE_GOLDEN=1 uv run pytest
  tests/test_golden.py` (`-k <name>` for one), after a change that moves its numbers on purpose: review it with
  `scripts/golden_diff.py` and say why in the commit. The fixtures leave the trials' notes out and key a trial by its
  name (`golden.without_trial_notes`, #950 decision 12), so rewriting a note moves no fixture.
- The Python app's GUI tests weren't ported; the content tests (notes, numbers, problems, links) move with the content.

## Architecture

- `native/kernels/` (`vib-kernels`): plain-Rust numerics (no PyO3), so they build for WebAssembly too.
  `native/src/` (`vib-native`) is a thin PyO3 binding (abi3), built by maturin into `vib_tutorial._native`: put the
  numerics in the kernel crate, never the binding. Each kernel replaces a Python function that stays as the
  reference, named `<name>_reference`, the public name the dispatch (`core/native.py`'s `kernel(name, reference)`;
  `VIB_NATIVE=0` runs the Python; `tests/test_native.py` compares them). Declare each kernel in `_native.pyi`.
- `native/models/` (`vib-models`): the app's models on faer and the kernels, each named after the Python it mirrors
  and checked against `tests/golden/` (`tests/golden.py`): a page's model, its state, trials and problems
  (`<page>_trials.rs`, `<page>_problems.rs`) and what it shows (`<page>_views.rs`).
- `native/widgets/` (`vib-widgets`): the notes' few live figures, their numbers in Rust (only the drawing in
  `js/`), built for WebAssembly by `scripts/build_widgets.py` into `native/data/widgets/`: rerun it after changing
  them (CI checks). A notes figure marked `data-widget="name"` is its static fallback.
- `native/app/` (`vib-app`): the egui app. `shell.rs` is the window (the course list, the run bar, what spans the
  pages); a page implements `page::Page` (`page_methods!` writes the methods most pages share) and its line in
  `page::PAGES` makes it and asks its problems. It reads the course from `native/data/` (`data.rs`), which
  `scripts/export_native_data.py` writes from `course/native_data.py`: rerun it after changing a page's trials, a
  theme or the keys, or `tests/test_native_data.py` fails.
- `src/vib_tutorial/core/`: the reference models, NumPy/SciPy. `course/`: the course's content (`links`,
  `notation`, `abbreviations`, `references`, `style`, every page's `*_trials` and `*_figures`, `figures`, `maths`,
  `notes_pages`, `native_data`); it imports `core/`, `view_models/` and `course/` only.
  `view_models/`: what a page shows, worked out from its state, one function per panel: the reference for the
  Rust's views. Numbers print through `view_models/text.py`'s rules (`vib-models`' `text` mirrors them).
- The simulator uses an exact FOH matrix-exponential discretization, in both languages: don't replace it with an
  explicit integrator, because stiff user inputs must stay stable. BLAS runs on one thread in the tests (conftest).
- Units are SI throughout (kg, N/m, N·s/m, m, N; Hz in the UI, rad/s internally where named `omega`).
- The app's text (notes, tooltips, readouts, trials, docs) is in **US English**, spelling and wording ("color",
  "center", "zero", "toward"). Code names keep what they are (`colors.grey`) until a sweep renames them.

## The page standard

Every page meets it, a new page from the start and a page being reworked; [`docs/page-standard.md`](docs/page-standard.md)
holds it in full, with the reasons (its file names are the Python app's; the rules hold in egui). The short form:

1. Its body is on screen and runs live, stepped (FOH where linear), not worked out in advance and played back; each
   time history shows the thing it's the displacement of. The Single oscillator is the model (`sdof_page.rs`, on
   `vib-models`' `live_mass`, `grips`, `free_body`, `sdof_session`, drawn by `drawn.rs`).
2. What's hidden is drawn on the body: forces as a live free-body diagram beside the body held still (a row a force,
   its symbol and size in a column that never moves, only the arrows turning and growing); a body that turns or
   moves in the plane is drawn as itself, cut free (`plane_body.rs`).
3. The first plot of a kind (an FRF, transmissibility, a spectrum, a PSD) the reader builds from the live run, by
   dwelling or sweeping, before a later page shows many.
4. Discovery comes from handling the system: m, k, c (friction, the drive, the base) change while it runs, by a
   grip on the body and in the boxes, and the motion carries on by the physics (a capture keeps momentum, a spring
   change books ½Δk·x², each jump its own term in the energy balance; never smoothed to look right). The trace keeps
   what came before, the change marked. No Apply, nothing hidden in a trial or a tab. **Things to try comes after
   the system** in the controls. **Predictions come after play**, about a case the reader hasn't tried; a prompt is
   an invitation, never a gate, and no text gives a result away first.
5. It builds on the last page's system and says so in one line.
6. One goal: about 8 controls in view, at most 3 tabs (the notes in the browser), 5–8 trials.
7. State, trials and problems in plain data (`course/<page>_trials.py`, mirrored by `vib-models`' `<page>_trials`);
   one pure function per panel; Defaults round-trips by construction (`Page::defaults`).
8. Its notes meet #218's bar (below), revised with the page.
9. Its interaction logic (what a live change keeps, how a grip maps to m, k, c, the recorder) is in its model or
   view model, not in the page's UI code.

## Notes

- A page's notes are brought to #218's quality bar (Single oscillator, #229, is the model): every equation in `<eq>`
  and inline maths in `<m>`, the trials' notes too; a figure wherever the text describes geometry no plot shows; a
  `<notation>` table of every symbol the page uses, from `notation.SYMBOLS` (a letter one job per page); the page's
  gaps filled; a worked example on the page's defaults matching its readouts; Further reading with editions checked
  and a verified citation for each result named after someone.
- Every decimal and percentage the notes quote is tied to a test by `quoted("<notes>", "<number>")`
  (`tests/notes_quoting.py`), in Rust by `vib-models`' `helpers::quoted` (the numbers from `notes_numbers.json`,
  which `VIB_WRITE_GOLDEN=1 uv run pytest tests/test_tutorial_numbers.py` rewrites). `test_every_quoted_number_is_checked` fails on one no call ties; a number nothing can
  work out (a typical range, a rule of thumb) is tied in `tests/numbers/test_numbers_given.py`.
- The notes' text lives in `theory/<module>.html`, read by `links.load_notes(name, **parts)`: rich text plus
  `<before>`, `<takeaways>`, `<goals>`, `<derivation summary="…">`, `<eq>` (raw LaTeX), `<m>`, `<notation>`,
  `<cite>`/`<reading>` and `<!--PART-->` markers (the `links` docstring). A figure is `<img src="fig:name">` from the
  page's `course/<page>_figures.py` `FIGURES` (house style in `course/figures.py`; ~360 px). The notes are exported
  as static HTML by `native/notes` (`vib-notes`, KaTeX for the equations; #950 B2), which the app serves to the
  browser (`notes_server.rs`). It takes what the Python works out from `native/data/` (`notes.json`, the figures
  frozen in `figures/`): rerun `scripts/export_native_data.py` after changing a notes module's parts or a figure.
- Notes link with `page:<attribute>#<anchor>`. The course's order is `links.COURSE` (each page uses only ideas from
  the pages before it): a link to a later page says so in its sentence ("later", "ahead", "next"), and
  `tests/test_links.py` checks it, the anchors, the goals' trials and problems, and that `links.PATHS` hold every
  page they build on.

## Page machinery

- A page registers in `links.COURSE` and `links.NOTES_MODULES` (its course module) and in `page::PAGES`, and gets a
  section in its group's `docs/<group>.md` and a line in the README's Contents (`tests/test_docs.py`). A page once
  built stays built.
- Things to try are a `TRIALS` tuple in the page's course module, run by `trials.rs`; a trial may carry a
  `Prediction` (every wrong choice with its `why`) or a `Placement`.
- Practice: a page's `PROBLEMS` sit beside its `TRIALS` (`core/practice.py`), mirrored by `vib-models`'
  `<page>_problems` and asked by `practice.rs`. A problem's `make(rng)` prints its inputs round and works the answer
  from them as printed, with the page's own model; every choice has a `why`. A spec's `goal` returns `Requirement`s;
  its `setup` must fail and `design` pass. A page has at least 6 problems and 2 trials with a prediction
  (`test_every_page_meets_the_practice_floors`); `tests/test_practice.py` checks every problem over 50 seeds.
- *Defaults* (Ctrl+R) puts the page back as it first showed (`Page::defaults`). The motion has one control, Start /
  Pause (Space) and Reset on the run bar; a page that simulates opens at rest and waits for Start; a trial starts it;
  a control neither starts nor stops it. Paused, a page that simulates as it runs shows a scrub. The app's keys are
  listed once, in `links.KEYS`.
- Every plot gets `plots.rs`' right-click menu and keeps its legend off the data; every control needs a name a
  screen reader can read (the app's tests check through AccessKit).

## Layout and look

- The window fits a 1280 px screen: check a layout at 1280×800 too. Lay out for 100 % (Size scales); F5 folds a
  page's side panes (`present.rs`'s `left` and `right`).
- Colors come from the theme in `course/style.py` (exported to `native/data/themes.json`), read at draw time as
  theme roles; never hard-code one (aim for 3:1 contrast for curves, 4.5:1 for text: `style.contrast`,
  `tests/test_style.py`, and the app's `tests/contrast.rs`).
- To check a UI change, screenshot it headless: `native/app/examples/screenshots.rs` sets up the docs' shots, and
  `scripts/egui_screenshots.py` takes them (rerun the affected shots after a visible change and check the captions'
  numbers in `docs/`). Check Light and Dark at least.

## Releases

- A PR that changes what the app does adds its CHANGELOG line as a fragment, `changelog.d/<branch>.md` (one bullet;
  its README), never editing CHANGELOG.md itself; a release runs `scripts/changelog.py` to fold them under
  *Unreleased*, then renames that to its version (`test_docs`).
- Pushing a `v*` tag matching `pyproject.toml`'s and `native/Cargo.toml`'s version runs `release.yml`: the egui app,
  unsigned, with its notes, LICENSE and the third-party licenses (`scripts/stage_licenses.py`, cargo-about), on
  Linux, Windows and macOS, smoke-tested and published
  (`.github/release-notes.md`, a template whose `{changes}` `scripts/release_notes.py` fills with the version's
  CHANGELOG section). Try the builds on a branch with `gh workflow run release.yml --ref <branch>`.
