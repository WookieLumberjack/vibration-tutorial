//! Controls the pages share, as the Python's `lesson` draws them.
//!
//! *Working on it:* every page's number box is `number` (or `Number` for the variants), and every whole-number box
//! `count` (or `Count`), so a change to how a box looks or drags is made here once. A box is drawn as a framed text field: a click types a value; a drag on its
//! label (a resize cursor shows it), or on the field with Ctrl (Cmd on a Mac) held, changes it; Shift makes a drag
//! slow. Its tooltip is also its AccessKit description (`rich::tip`). `tests/controls.rs` checks it.

use eframe::egui::{self, Color32, RichText};

use vib_models::text::{box_number, box_text};

use crate::rich;

/// A run's clock, "t = …", with an SI prefix below a second ("24.27 ms"), for a page whose run lasts milliseconds
/// (#950 A11: "t = 0.02427 s").
pub fn clock(t: f64) -> String {
    vib_models::text::fmt_with(t, "s", 4, "", "m", false)
}

/// A group's heading, in the controls or atop a tab ("Oscillator", "Things to try"): bold, a point larger than a
/// label, in the strong text color, so a group reads apart from its boxes (#950 U3-10).
pub fn heading(ui: &mut egui::Ui, text: impl Into<String>) -> egui::Response {
    let color = ui.visuals().strong_text_color();
    ui.label(
        RichText::new(text)
            .family(egui::FontFamily::Name(crate::look::BOLD.into()))
            .size(crate::look::TEXT_PX + 1.0)
            .color(color),
    )
}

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

/// A whole-number box, drawn and handled as `Number` is (#950 A3-1): its label (rich text) in a two-column grid, then
/// the framed field, then the row ended; whether the value changed. A drag on the label steps it, a point at a time
/// over a few points of travel, whatever the value.
pub struct Count<'a, T: egui::emath::Numeric> {
    label: &'a str,
    name: Option<&'a str>,
    value: &'a mut T,
    range: (T, T),
    suffix: &'a str,
    tip: &'a str,
    enabled: bool,
    labelled: Option<egui::Id>,
    zero: Option<&'a str>,
    label_cell: bool,
    row: bool,
}

/// How far (points) a drag on a whole-number box's label goes for each step.
const COUNT_STEP_PX: f32 = 12.0;

impl<'a, T: egui::emath::Numeric> Count<'a, T> {
    /// A box labelled `label` (rich text; "" for no label) for `value`, kept in `range`.
    pub fn new(label: &'a str, value: &'a mut T, range: (T, T)) -> Self {
        Self {
            label,
            name: None,
            value,
            range,
            suffix: "",
            tip: "",
            enabled: true,
            labelled: None,
            zero: None,
            label_cell: true,
            row: true,
        }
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

    /// Labelled for a screen reader by a label drawn apart (`alone`'s).
    pub fn labelled_by(mut self, id: egui::Id) -> Self {
        self.labelled = Some(id);
        self
    }

    /// Zero shows as `text` (with no suffix), and `text` types zero ("off", "none").
    pub fn zero_reads(mut self, text: &'a str) -> Self {
        self.zero = Some(text);
        self
    }

    /// In a row of its own making (a horizontal layout): the label then the box, the row not ended.
    pub fn inline(mut self) -> Self {
        self.row = false;
        self
    }

    /// Only the box: no label and the row not ended (it needs a `name`).
    pub fn alone(mut self) -> Self {
        self.label_cell = false;
        self.row = false;
        self
    }

    pub fn show(self, ui: &mut egui::Ui) -> bool {
        let Self {
            label,
            name,
            value,
            range,
            suffix,
            tip,
            enabled,
            labelled,
            zero,
            label_cell,
            row,
        } = self;
        let (low, high) = (range.0.to_f64(), range.1.to_f64());
        let before = value.to_f64();
        let mut shown = before.clamp(low, high);
        let label_response = (label_cell && !label.is_empty()).then(|| {
            let v = ui.visuals();
            let job = rich::job(label, v.text_color(), v.strong_text_color(), f32::INFINITY);
            let r = ui.add_enabled(enabled, egui::Label::new(job).extend().sense(egui::Sense::DRAG));
            if r.hovered() || r.dragged() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            }
            // the travel not yet a whole step is kept between frames, under the label's id
            if r.drag_started() {
                ui.data_mut(|d| d.insert_temp(r.id, 0.0f32));
            }
            if r.dragged() {
                let d = r.drag_delta();
                let slow = if ui.input(|i| i.modifiers.shift) { 0.25 } else { 1.0 };
                let travel = ui.data(|d| d.get_temp::<f32>(r.id).unwrap_or(0.0)) + (d.x - d.y) * slow;
                let steps = (travel / COUNT_STEP_PX).trunc();
                ui.data_mut(|d| d.insert_temp(r.id, travel - steps * COUNT_STEP_PX));
                shown = (shown + f64::from(steps)).clamp(low, high);
            }
            r
        });
        let held = shown;
        let at_zero = zero.is_some() && shown == 0.0;
        let zero_text = zero.unwrap_or_default().to_string();
        let zero_typed = zero_text.clone();
        let field = egui::DragValue::new(&mut shown)
            .range(low..=high)
            .speed(0.05)
            .custom_formatter(move |v, _| {
                if zero.is_some() && v.round() == 0.0 {
                    zero_text.clone()
                } else {
                    format!("{v:.0}")
                }
            })
            .custom_parser(move |t| {
                if !zero_typed.is_empty() && t.trim() == zero_typed {
                    Some(0.0)
                } else {
                    box_number(t)
                }
            })
            .suffix(if at_zero { "" } else { suffix })
            .min_size(egui::vec2(COUNT_PX, ui.spacing().interact_size.y));
        let r = ui.scope(|ui| {
            framed(ui);
            ui.add_enabled(enabled, field)
        });
        let mut r = r.inner;
        // As `Number`: a drag on the field without Ctrl leaves it be.
        let command = ui.input(|i| i.modifiers.command);
        if r.dragged() && !command {
            shown = held;
            ui.data_mut(|d| d.remove::<f64>(r.id));
        }
        if r.hovered() && !command && !r.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Text);
        }
        if let Some(id) = label_response.as_ref().map(|l| l.id).or(labelled) {
            r = r.labelled_by(id);
        }
        let name = name.map_or_else(|| rich::plain(label).trim_end_matches(':').to_string(), str::to_string);
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, enabled, &name));
        if let Some(l) = label_response {
            rich::tip(l, tip);
        }
        rich::tip(r, tip);
        if row {
            ui.end_row();
        }
        let shown = shown.round();
        *value = T::from_f64(shown);
        shown != before
    }
}

/// A whole-number box's least width: room for a few digits and a short suffix.
const COUNT_PX: f32 = 48.0;

/// A whole-number box (`Count`, the row ended): whether it changed.
pub fn count<T: egui::emath::Numeric>(ui: &mut egui::Ui, label: &str, value: &mut T, range: (T, T), tip: &str) -> bool {
    Count::new(label, value, range).tip(tip).show(ui)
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
