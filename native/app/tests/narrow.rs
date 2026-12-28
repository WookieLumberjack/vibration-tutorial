//! What a narrow window keeps readable (#950 A11, found at 1280 × 800 with the course list shown): a time plot and
//! its free-body diagram stack rather than squeeze the plot (`drawn::beside`), and the run bar's note keeps to one
//! line.

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use vib_app::look;
use vib_app::shell::Shell;

/// The widths `drawn::beside` gives the plot and the diagram in a pane `width` px wide, and whether the diagram sat
/// under the plot.
fn beside_in(width: f32) -> (f32, f32, bool) {
    let mut got = (0.0, 0.0, 0.0, 0.0);
    let mut h = Harness::builder().with_size([width, 600.0]).build_ui(|ui| {
        let mut plot = egui::Rect::NOTHING;
        let mut forces = egui::Rect::NOTHING;
        vib_app::drawn::beside(
            ui,
            200.0,
            0.6,
            |ui| {
                plot = ui
                    .allocate_exact_size(egui::vec2(ui.available_width(), 200.0), egui::Sense::hover())
                    .0
            },
            |ui| {
                forces = ui
                    .allocate_exact_size(egui::vec2(ui.available_width(), 100.0), egui::Sense::hover())
                    .0
            },
        );
        got = (plot.width(), forces.width(), plot.bottom(), forces.top());
    });
    h.run();
    drop(h);
    (got.0, got.1, got.3 >= got.2 - 0.5)
}

#[test]
fn a_plot_and_its_forces_sit_side_by_side_where_they_fit_and_stack_where_they_dont() {
    let (plot, forces, under) = beside_in(900.0);
    assert!(
        !under && plot >= 300.0 && forces >= 200.0,
        "wide: {plot} + {forces}, under {under}"
    );
    let (plot, forces, under) = beside_in(320.0);
    assert!(
        under && plot >= 290.0 && forces >= 290.0,
        "narrow: {plot} over {forces}, under {under}"
    );
}

#[test]
fn the_run_bars_note_keeps_to_one_line_at_1280_px() {
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_eframe(|cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(None, Box::new(|_| {}))
    });
    h.run();
    let bar = h.get_by_label("Pages").rect();
    let note = h.get_by_label_contains("At rest").rect();
    assert!(
        (note.center().y - bar.center().y).abs() < 4.0,
        "the note at y {} beside the bar's buttons at y {}",
        note.center().y,
        bar.center().y
    );
}

#[test]
fn every_page_and_tab_fits_1280_by_800_with_the_course_list_open() {
    // #950 B7 (U-3): the window as it opens (the course list shown), every page and tab: no named control reaches
    // past the window's right edge, where it can't be seen or reached
    let mut h = Harness::builder().with_size([1280.0, 800.0]).build_eframe(|cc| {
        look::install_fonts(&cc.egui_ctx);
        Shell::new(None, Box::new(|_| {}))
    });
    h.run_steps(3);
    assert!(h.state().list_shown(), "the course list is open as the window opens");
    let mut over = Vec::new();
    let mut seen = 0;
    let mut unnamed = Vec::new();
    for info in h.state().order().to_vec() {
        h.state_mut().show(&info.attr);
        let tabs = h.state_mut().page_mut().tab_names().len().max(1);
        for tab in 0..tabs {
            h.state_mut().page_mut().set_tab(tab);
            h.run_steps(3);
            // and every plot or drawing (an image to a screen reader) named (U-4)
            for node in h.query_all(egui_kittest::kittest::by().role(egui::accesskit::Role::Image)) {
                let label = node.accesskit_node().label().unwrap_or_default();
                if label.trim().is_empty() {
                    unnamed.push(format!("{} tab {tab}", info.attr));
                }
            }
            for node in h.query_all(egui_kittest::kittest::by().predicate(|n| n.label().is_some())) {
                let n = node.accesskit_node();
                let Some(r) = n.bounding_box() else { continue };
                seen += 1;
                if r.x1 - r.x0 > 0.0 && r.x1 > 1280.5 {
                    over.push(format!(
                        "{} tab {tab}: {:?} at {:.0}",
                        info.attr,
                        n.label().unwrap_or_default(),
                        r.x1
                    ));
                }
            }
        }
    }
    assert!(seen > 5000, "only {seen} named controls seen");
    unnamed.dedup();
    assert!(unnamed.is_empty(), "plots or drawings with no name: {unnamed:?}");
    assert!(over.is_empty(), "{} past the edge:\n{}", over.len(), over.join("\n"));
}
