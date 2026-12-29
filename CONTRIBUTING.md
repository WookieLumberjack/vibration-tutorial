# Contributing

Thanks for helping. This is a teaching app, so a change is judged first on whether it's
correct and whether a reader learning alone can follow it.

[CLAUDE.md](CLAUDE.md) is the detailed guide to the code: how the pages, notes, tests and
builds fit together, and the rules that keep them working. Each module's docstring says how it
works and, under *Working on it*, which tests check it. Read those before changing a module.

## Setting up

You need the [Rust toolchain](https://rustup.rs/) for the app, in `native/`, and
[uv](https://docs.astral.sh/uv/) for the Python package in `src/vib_tutorial/`, which holds the course's
content (each page's trials, problems and notes, and the reference models the Rust is checked against) and exports
it for the app.

```bash
uv sync                                        # .venv and the dependencies
cd native && cargo run -p vib-notes -- ../notes   # the notes, for the app's F1
VIB_NOTES=../notes cargo run --release -p vib-app
uvx pre-commit install                         # ruff, mypy, vulture, rustfmt and clippy before each commit
```

The Python app that drew the pages with PySide6 was retired after v0.3.0 (#950 A12): the Python package holds the
course's content and reference models, with no Qt.

## Before you open a pull request

- In `native/`: `cargo fmt --check` and `cargo clippy -- -D warnings`, then `cargo test -p vib-app` and
  `cargo test -p vib-models`. Build the tests in the dev profile, never `cargo test --release`.
- `uv run ruff format` and `uv run ruff check` over the whole repository, and `uv run mypy`: the CI's *Lint*
  workflow checks them, and `cargo fmt` and `clippy`.
- `uv run pytest -m "not slow"`: the course's content, its notes' numbers and its problems (~30 s).
  After changing a page's trials, a theme or the keys, rerun `scripts/export_native_data.py`, or
  `tests/test_native_data.py` fails.
- After a visible change, rerun the affected shots with `scripts/egui_screenshots.py` and
  check that the captions' numbers in `docs/` still hold.

One change per pull request, based on `main`. Say in the description what changed, why, and
how you checked it. A change to what the app does adds its changelog line as a fragment, `changelog.d/<branch>.md`.

## Notes and numbers

A page's notes live in `src/vib_tutorial/theory/<module>.html`. A number the notes quote
is checked in `tests/numbers/test_numbers_<notes file>.py` (or in the page's own test module, where it is
worked out already), tied to the notes with `quoted("<notes file>", "1.7 %")` from
`tests/notes_quoting.py`: a test fails on a decimal or percentage in the notes that no
`quoted` call in any test module ties. A number nothing can work out (a typical range, a rule of thumb, a code's
requirement) is tied in `tests/numbers/test_numbers_given.py`, with what it is. A result named after someone gets a
citation from `course/references.py`. A new symbol goes in `course/notation.py`'s `SYMBOLS`.
CLAUDE.md lists the full quality bar a page's notes are held to.

## Adding a page

A new page touches several places. Each is checked by a test, but here is the list. Its content (trials, tips,
problems, notes, figures) is written in Python and exported to `native/data/`; its model, readouts and problems
are checked in Rust.

Where the model is written is changing (#950 decision 10). When a page's model changes on purpose, Rust takes the
page over: its model, readouts and problems are written in Rust, its tests and the notes' `quoted()` ties move to
Rust, and the Python copy is deleted (steps 1, 5 and 7 below). Python then keeps only what the export ships: the
trials' text, the tips, and the problems' keys, titles and hints. The Simulation rebuild is the first page done this
way, and sets the recipe for new pages. Until it lands, a new page follows the list as it stands, with the Python as
the reference.

1. `src/vib_tutorial/core/<topic>.py`: the reference model, in NumPy/SciPy, and `tests/test_<topic>.py`.
2. `src/vib_tutorial/course/<page>_trials.py`: its state, `TRIALS` and `PROBLEMS`, with no Qt; its notes'
   module in `links.NOTES_MODULES`. Rerun `scripts/export_native_data.py`.
3. `src/vib_tutorial/theory/<page>.html`: its notes, with `<before>`, `<takeaways>`,
   `<notation>` and *Further reading*. Add a figure module, `course/<page>_figures.py`, if the
   notes need figures.
4. `course/links.py`'s `COURSE`: where it sits in the course. It may use only ideas from the
   pages before it.
5. `native/models/src/`: the model in Rust (`<topic>.rs`), and the page's trials, problems and views
   (`<page>_trials.rs`, `_problems.rs`, `_views.rs`), checked against goldens from the Python
   (`tests/golden.py`).
6. `native/app/src/<page>.rs`: the page, implementing `page::Page`, with its `mod` in `lib.rs` and its line in
   `page::PAGES` (what makes it and asks its problems); its tests in `native/app/tests/<page>.rs`, with a `mod` line
   in `tests/main.rs`.
7. The notes' numbers in `tests/numbers/test_numbers_<notes file>.py`.
8. A `##` section in its group's `docs/<group>.md`, and a line in the README's Contents.

[The page standard](docs/page-standard.md) is what every page meets.

## License

By contributing you agree your work is released under the project's [MIT License](LICENSE).
