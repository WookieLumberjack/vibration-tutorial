//! A tall window's height goes to the page (#950, after B7): each page's center leaves no band empty under its
//! plots, which take the height that's left (`present::measured` records what's left over).

use egui_kittest::Harness;
use vib_app::look;
use vib_app::shell::Shell;
use vib_app::shown;

/// The empty height under each page's center (each tab) in a `w` × `h` window, worst first.
fn gaps(w: f32, h: f32) -> Vec<(f32, String)> {
    let mut harness = Harness::builder().with_size([w, h]).build_eframe(|cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(None, Box::new(|_| {}))
    });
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
                .filter_map(|t| t.strip_prefix("center gap: ")?.parse::<f32>().ok())
                .fold(0.0_f32, f32::max);
            out.push((gap, format!("{} tab {tab}", info.attr)));
        }
    }
    out.sort_by(|a, b| b.0.total_cmp(&a.0));
    out
}

/// The pages and tabs whose empty height in a `w` × `h` window is outside `ok`.
fn outside(w: f32, h: f32, ok: std::ops::RangeInclusive<f32>) -> Vec<String> {
    gaps(w, h)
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
    let bad = outside(1280.0, 800.0, -2.0..=f32::INFINITY);
    assert!(
        bad.is_empty(),
        "{} centers run past the window's bottom:\n{bad:#?}",
        bad.len()
    );
}
