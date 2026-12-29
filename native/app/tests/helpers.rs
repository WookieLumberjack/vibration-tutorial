//! What the tests share, in place of a copy a file (#923).

use egui_kittest::Harness;
use vib_app::data;
use vib_app::look;
use vib_app::page::Page;

/// `page` alone in a 1280 × 800 window, in the first theme, its first frames run.
pub fn page_harness<P: Page + 'static>(page: P) -> Harness<'static, P> {
    let mut h = built(page);
    h.run();
    h
}

/// As `page_harness`, three frames run rather than until it settles: for a page that keeps repainting (a
/// prediction's setup, a run started).
pub fn page_harness_stepped<P: Page + 'static>(page: P) -> Harness<'static, P> {
    let mut h = built(page);
    h.run_steps(3);
    h
}

fn built<P: Page + 'static>(page: P) -> Harness<'static, P> {
    let theme = data::themes().remove(0);
    Harness::builder().with_size([1280.0, 800.0]).build_ui_state(
        move |ui, page: &mut P| {
            look::install_fonts(ui.ctx());
            page.ui(ui, &theme)
        },
        page,
    )
}

/// The CSV the plot named `plot` copies from its right-click menu's *Copy data as CSV* (#950 A4, U3-3).
pub fn copied_csv<S>(h: &mut Harness<'_, S>, plot: &str) -> String {
    use egui_kittest::kittest::Queryable;
    h.get_by_label(plot).click_secondary();
    h.run_steps(2);
    h.get_by_label("Copy data as CSV").click();
    let mut copied = None;
    for _ in 0..4 {
        h.step();
        for c in &h.output().platform_output.commands {
            if let eframe::egui::OutputCommand::CopyText(text) = c {
                copied = Some(text.clone());
            }
        }
    }
    copied.expect("the CSV copied")
}
