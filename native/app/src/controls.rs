//! Controls the pages share, as the Python's `lesson` draws them.

use eframe::egui::{self, Color32, RichText};

/// Black or white, whichever reads better on `fill` (WCAG contrast), as the Python's `style.text_on`.
pub fn text_on(fill: Color32) -> Color32 {
    let channel = |c: u8| {
        let c = f32::from(c) / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let l = 0.2126 * channel(fill.r()) + 0.7152 * channel(fill.g()) + 0.0722 * channel(fill.b());
    if (l + 0.05) / 0.05 >= 1.05 / (l + 0.05) {
        Color32::BLACK
    } else {
        Color32::WHITE
    }
}

/// An action that stays on until pressed again (a drive, a sweep), as the Python's `ActionToggle`: off, `off` in
/// bold in the force's color (set apart from a plain button); on, `on` (how to stop it) on a button filled with it.
pub fn action_toggle(
    ui: &mut egui::Ui,
    on: &mut bool,
    off_text: &str,
    on_text: &str,
    force: Color32,
) -> egui::Response {
    let button = if *on {
        egui::Button::new(RichText::new(on_text).strong().color(text_on(force))).fill(force)
    } else {
        egui::Button::new(RichText::new(off_text).strong().color(force))
    };
    let mut r = ui.add(button);
    if r.clicked() {
        *on = !*on;
        r.mark_changed();
    }
    let (name, state) = (if *on { on_text } else { off_text }.to_string(), *on);
    r.widget_info(move || egui::WidgetInfo::selected(egui::Role::Button, true, state, &name));
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_reads_on_its_fill() {
        assert_eq!(text_on(Color32::from_rgb(0xff, 0xff, 0xff)), Color32::BLACK);
        assert_eq!(text_on(Color32::from_rgb(0x1f, 0x4e, 0xd8)), Color32::WHITE);
        assert_eq!(text_on(Color32::from_rgb(0xd6, 0x2f, 0x2f)), Color32::WHITE);
    }
}
