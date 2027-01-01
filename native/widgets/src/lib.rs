//! The notes' live figures (#950 B8): a few widgets in the browser, each showing what the app can't, with the
//! vibration worked out here, in Rust on `vib-models`, and only the drawing in JavaScript (`js/`). Built for
//! wasm32 by `scripts/build_widgets.py` into `native/data/widgets/`, which `vib-notes` copies beside the notes;
//! a figure in the notes marked `<img src="fig:…" data-widget="name">` is the widget's static fallback, shown
//! until `js/widgets.js` has loaded this and mounted `js/<name>.js` in its place.
//!
//! # Working on it
//!
//! - Keep the numbers here: a widget's JavaScript maps what this returns to pixels and theme colors, nothing
//!   more. Each exported function gets a native test in `tests/main.rs`.
//! - After changing this crate or `js/`, rerun `scripts/build_widgets.py` and commit `native/data/widgets/`: CI
//!   rebuilds it and fails if it differs.

use wasm_bindgen::prelude::*;

mod response_map;
pub use response_map::ResponseMap;

/// The crate's version, which `js/widgets.js` reads once loaded: the notes and their widgets come from one build.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}
