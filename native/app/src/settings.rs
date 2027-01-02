//! What the app keeps between runs: the theme, the pages the reader has shown, the Things to try tried, the
//! practice problems solved, the groups recapped and reviewed, in one JSON file, `egui-settings.json` in the platform's settings folder
//! (`vib-tutorial` under `%APPDATA%` on Windows, `~/Library/Application Support` on macOS, `$XDG_CONFIG_HOME` or
//! `~/.config` elsewhere), or in the folder `VIB_SETTINGS` names, as the Python app's tests point its settings
//! (`theming.settings`).
//!
//! - A file that's missing or can't be read starts the defaults; one that can't be parsed is kept aside, beside it
//!   as `egui-settings.json.bad`, rather than written over unread.
//! - It's written whole, to a temporary file renamed over the old, so a crash mid-write leaves the last one.
//! - `serve_notes` turns the notes server off by hand (`"serve_notes": false`): no control in the window sets it,
//!   and the app keeps what the file says.
//! - The trials tried are kept by name. A file from 0.5.0 or before kept them by number (`tried`): they're read
//!   through `trial_names_then`, the lists as those versions numbered them, and written back by name.
//! - `Settings::none()` keeps nothing: the tests' shells and the timing runs use it, so they never touch the
//!   reader's file.
//!
//! Working on it: a field added to `Saved` takes `#[serde(default)]`, so an older file still loads.
//! `tests/settings.rs` round-trips it through the shell.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// The file's name, in its folder.
pub const FILE: &str = "egui-settings.json";

/// What's kept.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Saved {
    /// The theme's name.
    #[serde(default)]
    pub theme: Option<String>,
    /// The pages shown at least once, by attribute.
    #[serde(default)]
    pub seen: BTreeSet<String>,
    /// The problems solved: each page's attribute, its problems' keys.
    #[serde(default)]
    pub solved: BTreeMap<String, BTreeSet<String>>,
    /// The Things to try tried: each page's attribute, its trials' names (#1073 TST1), so a trial cut or moved
    /// leaves the others' marks where they were.
    #[serde(default)]
    pub trials_tried: BTreeMap<String, BTreeSet<String>>,
    /// The Things to try tried as the app up to 0.5.0 kept them, by number from 1: read, never written
    /// (`trial_name_then` names them).
    #[serde(default, skip_serializing)]
    pub tried: BTreeMap<String, BTreeSet<usize>>,
    /// The groups whose recap has shown (once each, as the group is done), by name.
    #[serde(default)]
    pub recapped: BTreeSet<String>,
    /// Each group's review rounds finished in Practice, by name.
    #[serde(default)]
    pub reviewed: BTreeMap<String, usize>,
    /// Whether the course's end has shown (once, when every page is done).
    #[serde(default)]
    pub finished: bool,
    /// The Size in percent (egui's zoom factor × 100), if not 100.
    #[serde(default)]
    pub size: Option<u32>,
    /// Where the window was and how big, as a file from before 0.6.0 kept it: read for its size, the first time,
    /// and written no more; eframe keeps the window's place now, in `window.ron` (`main.rs`, #1073 DST-2).
    #[serde(default, skip_serializing)]
    pub window: Option<Place>,
    /// The path followed (`links.PATHS`), by name; None, the whole course.
    #[serde(default)]
    pub path: Option<String>,
    /// The paths whose end has shown (once each, as every page on it is done), by name.
    #[serde(default)]
    pub paths_done: BTreeSet<String>,
    /// Whether the app serves the notes to the browser on this computer's loopback address (`notes_server`):
    /// on unless the reader sets `"serve_notes": false` in the file (or runs it with `--no-notes-server`), when
    /// the notes open as files instead. The app writes it with the rest, so the file shows the switch.
    #[serde(default)]
    pub serve_notes: On,
}

/// A switch that's on unless the file says otherwise (`Saved::serve_notes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct On(pub bool);

impl Default for On {
    fn default() -> Self {
        On(true)
    }
}

/// A window's place: its outer top-left corner (where the platform says, not on Wayland) and its inner size, in
/// the platform's logical pixels (points at 100 % Size), as a window opens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Place {
    pub x: Option<f32>,
    pub y: Option<f32>,
    pub width: f32,
    pub height: f32,
}

impl Eq for Place {}

/// The settings and where they're kept (nowhere, for `none`).
#[derive(Debug, Default)]
pub struct Settings {
    path: Option<PathBuf>,
    saved: Saved,
}

impl Settings {
    /// Settings that keep nothing.
    pub fn none() -> Self {
        Self::default()
    }

    /// The settings kept in the file `path`, read from it if it's there.
    pub fn at(path: PathBuf) -> Self {
        let saved = match std::fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str(&text).unwrap_or_else(|why| {
                eprintln!("vib-tutorial-egui: {}: {why}; starting afresh", path.display());
                let _ = std::fs::rename(&path, path.with_extension("json.bad"));
                Saved::default()
            }),
            Err(_) => Saved::default(),
        };
        Self {
            path: Some(path),
            saved,
        }
    }

    /// The reader's settings: in `VIB_SETTINGS`, or the platform's folder (`None` if there's no home to find).
    pub fn user() -> Self {
        default_path().map_or_else(Self::none, Self::at)
    }

    /// What was read, or last saved.
    pub fn saved(&self) -> &Saved {
        &self.saved
    }

    /// The file they're kept in, if any.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Keep `saved`, writing the file if it changed; `none` keeps nothing.
    pub fn save(&mut self, saved: Saved) {
        let Some(path) = &self.path else {
            return; // `none`: nothing kept
        };
        if saved == self.saved {
            return;
        }
        if let Err(why) = write(path, &saved) {
            eprintln!("vib-tutorial-egui: {}: {why}", path.display());
        }
        self.saved = saved;
    }
}

fn write(path: &Path, saved: &Saved) -> std::io::Result<()> {
    if let Some(folder) = path.parent() {
        std::fs::create_dir_all(folder)?;
    }
    let text = serde_json::to_string_pretty(saved).map_err(std::io::Error::other)?;
    let temporary = path.with_extension("json.tmp");
    std::fs::write(&temporary, text)?;
    std::fs::rename(&temporary, path)
}

/// Where the reader's settings go: `$VIB_SETTINGS/egui-settings.json`, or the platform's folder's `vib-tutorial`.
pub fn default_path() -> Option<PathBuf> {
    if let Some(folder) = std::env::var_os("VIB_SETTINGS").filter(|f| !f.is_empty()) {
        return Some(PathBuf::from(folder).join(FILE));
    }
    let env = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    let base = if cfg!(target_os = "windows") {
        env("APPDATA")
    } else if cfg!(target_os = "macos") {
        env("HOME").map(|home| home.join("Library").join("Application Support"))
    } else {
        env("XDG_CONFIG_HOME").or_else(|| env("HOME").map(|home| home.join(".config")))
    }?;
    Some(base.join("vib-tutorial").join(FILE))
}

/// Page `attr`'s trial `n` (from 1) as the app up to 0.5.0 numbered it, for a file that kept the trials tried by
/// number: the Simulation's twelve, before 0.6.0 cut three, and every other page's list as it is now (`now`), which
/// 0.6.0 left as it was. None for a number past the list.
pub fn trial_name_then(attr: &str, n: usize, now: &[String]) -> Option<String> {
    const SIM_0_5: [&str; 12] = [
        "Resonance building up",
        "Proportional damping: mode 3 released",
        "Non-proportional damping: mode 3 released",
        "A complex mode, released",
        "An overdamped pair (c1 = 200)",
        "One damper, from nothing to rigid",
        "A stiff damper between two masses",
        "Friction: a straight-line decay",
        "A chirp through the modes",
        "Ground motion: isolation",
        "Vibration absorber (undamped)",
        "Tuned mass damper (Den Hartog)",
    ];
    let i = n.checked_sub(1)?;
    if attr == "sim_page" {
        SIM_0_5.get(i).map(|s| (*s).to_string())
    } else {
        now.get(i).cloned()
    }
}
