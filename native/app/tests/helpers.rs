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
