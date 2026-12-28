//! Controls the pages share, as the Python's `lesson` draws them.
//!
//! *Working on it:* every page's number box is `number` (or `Number` for the variants), so a change to how a box
//! looks or drags is made here once. A box is drawn as a framed text field: a click types a value; a drag on its
//! label (a resize cursor shows it), or on the field with Ctrl (Cmd on a Mac) held, changes it; Shift makes a drag
//! slow. Its tooltip is also its AccessKit description (`rich::tip`). `tests/controls.rs` checks it.

use eframe::egui::{self, Color32, RichText};

use vib_models::text::{box_number, box_text};

use crate::rich;

/// A number box in a two-column grid: its label (rich text, as `rich::job`), then the box, then the row ended;
/// whether the value changed. `digits` is the most decimals it shows; `tip` is its tooltip and description.
pub fn number(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f64,
    range: (f64, f64),
    digits: usize,
    suffix: &str,
    tip: &str,
) -> bool {
    Number::new(label, value, range)
        .digits(digits)
        .suffix(suffix)
        .tip(tip)
        .show(ui)
}

/// A number box with its variants: a name apart from its label, greyed, shown scaled, "none" at zero, or alone
/// (no label cell, the row not ended).
pub struct Number<'a> {
    label: &'a str,
    name: Option<&'a str>,
    value: &'a mut f64,
    range: (f64, f64),
    digits: usize,
    suffix: &'a str,
    tip: &'a str,
    enabled: bool,
    scale: f64,
    none_at_zero: bool,
    floor: f64,
    row: bool,
}

impl<'a> Number<'a> {
    /// A box labelled `label` (rich text; "" for no label cell) for `value`, kept in `range` (in what it shows).
    pub fn new(label: &'a str, value: &'a mut f64, range: (f64, f64)) -> Self {
        Self {
            label,
            name: None,
            value,
            range,
            digits: 3,
            suffix: "",
            tip: "",
            enabled: true,
            scale: 1.0,
            none_at_zero: false,
            floor: 1e-3,
            row: true,
        }
    }

    pub fn digits(mut self, digits: usize) -> Self {
        self.digits = digits;
        self
    }

    pub fn suffix(mut self, suffix: &'a str) -> Self {
        self.suffix = suffix;
        self
    }

    pub fn tip(mut self, tip: &'a str) -> Self {
        self.tip = tip;
        self
    }

    /// Its name for a screen reader, where that isn't its label without the colon.
    pub fn name(mut self, name: &'a str) -> Self {
        self.name = Some(name);
        self
    }

    pub fn enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// It shows `value × scale` (mm for m, say), and its range is in what it shows.
    pub fn scale(mut self, scale: f64) -> Self {
        self.scale = scale;
        self
    }

    /// Zero shows as "none" (with no suffix), as Qt's special text, and "none" types zero.
    pub fn none_at_zero(mut self) -> Self {
        self.none_at_zero = true;
        self
    }

    /// The smallest a drag's step is worked from (a drag moves 0.5 % of the value a point, or of this).
    pub fn floor(mut self, floor: f64) -> Self {
        self.floor = floor;
        self
    }

    /// Only the box: no label cell and the row not ended (a table's cell, a row of its own).
    pub fn alone(mut self) -> Self {
        self.row = false;
        self
    }

    pub fn show(self, ui: &mut egui::Ui) -> bool {
        let Self {
            label,
            name,
            value,
            range,
            digits,
            suffix,
            tip,
            enabled,
            scale,
            none_at_zero,
            floor,
            row,
        } = self;
        let mut shown = *value * scale;
        let before = shown;
        let speed = shown.abs().max(range.0.abs().max(floor)) * 0.005;
        let label_response = (row && !label.is_empty()).then(|| {
            let v = ui.visuals();
            let job = rich::job(label, v.text_color(), v.strong_text_color(), f32::INFINITY);
            let r = ui.add_enabled(enabled, egui::Label::new(job).extend().sense(egui::Sense::DRAG));
            if r.hovered() || r.dragged() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            }
            if r.dragged() {
                let d = r.drag_delta();
                let slow = if ui.input(|i| i.modifiers.shift) { 0.1 } else { 1.0 };
                let to = shown + f64::from(d.x - d.y) * speed * slow;
                shown = round_to(to.clamp(range.0, range.1), digits);
            }
            r
        });
        let none = none_at_zero && shown == 0.0;
        let held = shown;
        let field = egui::DragValue::new(&mut shown)
            .range(range.0..=range.1)
            .speed(speed)
            .max_decimals(digits)
            .custom_formatter(move |v, _| {
                if none_at_zero && v == 0.0 {
                    "none".into()
                } else {
                    box_text(v, digits)
                }
            })
            .custom_parser(move |t| {
                if none_at_zero && t.trim() == "none" {
                    Some(0.0)
                } else {
                    box_number(t)
                }
            })
            .suffix(if none { "" } else { suffix })
            .min_size(egui::vec2(FIELD_PX, ui.spacing().interact_size.y));
        let r = ui.scope(|ui| {
            framed(ui);
            ui.add_enabled(enabled, field)
        });
        let mut r = r.inner;
        // A drag on the field without Ctrl leaves it be: the label is the grip, the field is for typing.
        let command = ui.input(|i| i.modifiers.command);
        if r.dragged() && !command {
            shown = held;
            ui.data_mut(|d| d.remove::<f64>(r.id));
        }
        if r.hovered() && !command && !r.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Text);
        }
        if let Some(l) = &label_response {
            r = r.labelled_by(l.id);
        }
        let name = name.map_or_else(|| rich::plain(label).trim_end_matches(':').to_string(), str::to_string);
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, enabled, &name));
        let changed = shown != before;
        if changed {
            *value = shown / scale;
        }
        if let Some(l) = label_response {
            rich::tip(l, tip);
        }
        rich::tip(r, tip);
        if row {
            ui.end_row();
        }
        changed
    }
}

/// A box's least width: a field to type in, not a button the size of its text.
const FIELD_PX: f32 = 72.0;

/// `x` rounded to `digits` decimals, as a drag on the label leaves it.
fn round_to(x: f64, digits: usize) -> f64 {
    let p = 10f64.powi(digits as i32);
    (x * p).round() / p
}

/// The look of a text field for what's drawn in `ui`: the field's fill and a frame that reads at 3:1.
fn framed(ui: &mut egui::Ui) {
    let v = ui.visuals_mut();
    let fill = v.text_edit_bg_color();
    let frame = egui::Stroke::new(1.0, v.weak_text_color());
    for w in [&mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active] {
        w.weak_bg_fill = fill;
        w.bg_fill = fill;
        w.corner_radius = egui::CornerRadius::same(2);
    }
    v.widgets.inactive.bg_stroke = frame;
}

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
