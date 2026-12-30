//! A tall window's height goes to the page (#950, after B7): each page's center leaves no band empty under its
//! plots, which take the height that's left (`present::measured` records what's left over), and so does each right
//! pane's tab, its plots growing into it (`present::filled`, #950 U3-10).

use egui_kittest::Harness;
use vib_app::look;
use vib_app::shell::Shell;
use vib_app::shown;

/// The empty height under each page's center (`what`: "center"), or its right pane's tab ("right"), each tab, in a
/// `w` × `h` window, worst first; a page without that pane left out.
fn gaps(w: f32, h: f32, what: &str) -> Vec<(f32, String)> {
    gaps_with(w, h, what, true)
}

/// `gaps`, the course list shown or not.
fn gaps_with(w: f32, h: f32, what: &str, list: bool) -> Vec<(f32, String)> {
    let key = format!("{what} gap: ");
    let mut harness = Harness::builder().with_size([w, h]).build_eframe(|cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(None, Box::new(|_| {}))
    });
    harness.state_mut().set_list(list);
    harness.run_steps(3);
    let mut out = Vec::new();
    for info in harness.state().order().to_vec() {
        harness.state_mut().show(&info.attr);
        let tabs = harness.state_mut().page_mut().tab_names().len().max(1);
        for tab in 0..tabs {
            harness.state_mut().page_mut().set_tab(tab);
            harness.run_steps(3);
            shown::start();
            harness.run();
            let gap = shown::take()
                .iter()
                .filter_map(|t| t.strip_prefix(key.as_str())?.parse::<f32>().ok())
                .reduce(f32::max);
            // a center that records nothing (a page laid out some other way) reads as filled
            let gap = if what == "center" {
                Some(gap.unwrap_or(0.0))
            } else {
                gap
            };
            if let Some(gap) = gap {
                out.push((gap, format!("{} tab {tab}", info.attr)));
            }
        }
    }
    out.sort_by(|a, b| b.0.total_cmp(&a.0));
    out
}

/// The pages and tabs whose empty height in a `w` × `h` window is outside `ok`.
fn outside(w: f32, h: f32, ok: std::ops::RangeInclusive<f32>) -> Vec<String> {
    outside_with(w, h, ok, true)
}

/// `outside`, the course list shown or not.
fn outside_with(w: f32, h: f32, ok: std::ops::RangeInclusive<f32>, list: bool) -> Vec<String> {
    gaps_with(w, h, "center", list)
        .into_iter()
        .filter(|(g, _)| !ok.contains(g))
        .map(|(g, at)| format!("{at}: {g:.0} px"))
        .collect()
}

#[test]
fn every_pages_center_fills_a_tall_window() {
    // a readout's reserved two lines may stand empty; a band under capped plots may not
    let bad = outside(1920.0, 1200.0, -2.0..=60.0);
    assert!(
        bad.is_empty(),
        "{} centers leave a band empty, or run past the bottom:\n{bad:#?}",
        bad.len()
    );
}

#[test]
fn every_pages_center_fits_1280_by_800() {
    // the course list folded (Pages), as the pages are laid out: beside it a center can be 190 px wide, and some
    // run past the bottom there (reported in #950)
    let bad = outside_with(1280.0, 800.0, -2.0..=f32::INFINITY, false);
    assert!(
        bad.is_empty(),
        "{} centers run past the window's bottom:\n{bad:#?}",
        bad.len()
    );
}

/// The right panes' tabs with nothing to grow: a table and its text (Jeffcott's Balancing, Random's Miles), the
/// principal axes drawn square; the Simulation page's, until its rebuild (#950 B8).
const RIGHT_FIXED: [&str; 5] = [
    "rotor_page tab 2",
    "random_page tab 2",
    "rigid_body_page tab 0",
    "sim_page tab 1",
    "sim_page tab 2",
];

#[test]
fn every_right_panes_tab_fills_a_tall_window() {
    let bad: Vec<String> = gaps(1920.0, 1200.0, "right")
        .into_iter()
        .filter(|(g, at)| *g > 40.0 && !RIGHT_FIXED.contains(&at.as_str()))
        .map(|(g, at)| format!("{at}: {g:.0} px"))
        .collect();
    assert!(
        bad.is_empty(),
        "{} right panes' tabs leave a band empty:\n{bad:#?}",
        bad.len()
    );
}
