//! Every series and drawing a plot shows goes through `plots`' helpers (#950 U3-3): a raw `egui_plot::Line` or
//! `Points` misses the right-click menu's CSV and *Hold*, and the Projector's wider lines. A raw `Stroke::new` in a
//! body's drawing misses the Projector too (`look::stroke`); the interface's own lines (a table's borders, a control's
//! frame) keep theirs.

use std::fs;
use std::path::Path;

/// The app's sources but `plots.rs`, each with its text.
fn sources() -> Vec<(String, String)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut out: Vec<(String, String)> = fs::read_dir(&dir)
        .expect("the app's sources")
        .filter_map(|e| {
            let path = e.ok()?.path();
            let name = path.file_name()?.to_str()?.to_string();
            (name.ends_with(".rs") && name != "plots.rs").then(|| (name, fs::read_to_string(&path).unwrap()))
        })
        .collect();
    out.sort();
    out
}

#[test]
fn no_page_builds_a_plot_series_of_its_own() {
    let mut found = Vec::new();
    for (name, text) in sources() {
        for (i, line) in text.lines().enumerate() {
            let raw = ["Line::new(", "Points::new("].iter().any(|call| {
                line.match_indices(call)
                    .any(|(at, _)| !line[..at].ends_with('V') && !line[..at].ends_with('H'))
            });
            if raw {
                found.push(format!("{name}:{}", i + 1));
            }
        }
    }
    assert!(
        found.is_empty(),
        "use plots::line_of, dots_of, drawn_line or drawn_dots: {found:?}"
    );
}

#[test]
fn a_pages_drawings_scale_their_strokes() {
    // the interface's lines, not a body's: a table's borders and ticks, a legend's swatch, the sensors' table
    let allowed = [
        "frame_page.rs",
        "mounts_page.rs",
        "bases_page.rs",
        "measurements_page.rs",
        "frf_page.rs",
    ];
    let mut found = Vec::new();
    for (name, text) in sources() {
        if !name.ends_with("_page.rs") || allowed.contains(&name.as_str()) {
            continue;
        }
        for (i, line) in text.lines().enumerate() {
            if line.contains("Stroke::new(") {
                found.push(format!("{name}:{}", i + 1));
            }
        }
    }
    assert!(found.is_empty(), "a body's stroke is look::stroke: {found:?}");
}
