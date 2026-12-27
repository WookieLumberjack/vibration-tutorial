//! What a narrow window keeps readable (#950 A11, found at 1280 × 800 with the course list shown): a time plot and
//! its free-body diagram stack rather than squeeze the plot (`drawn::beside`), and the run bar's note keeps to one
//! line.

use eframe::egui;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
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
