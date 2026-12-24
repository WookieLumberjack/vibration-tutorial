//! A matrix drawn as colored cells (the Python's `MacPlot`): each cell colored from the background at 0 to the
//! theme's `mac_high` at 1, its value written on it (or another's: the signed sensitivities over their sizes), cells
//! outlined where asked (the pairs), titled, its rows and columns named. The Virtual modal test's MAC and Model
//! updating's MAC, auto-MAC and sensitivities.
//!
//! Working on it: `tests/test_page.rs`, `tests/updating_page.rs` (each one's name and labels).

use eframe::egui::{self, Align2, Color32, FontId, Rect, Sense, Stroke, pos2, vec2};

use crate::controls::text_on;
use crate::look::TEXT_PX;
use crate::rich;

/// What a matrix plot shows.
pub struct Matrix<'a> {
    pub title: &'a str, // also its name for a screen reader
    pub x_label: &'a str,
    pub y_label: &'a str,
    pub values: &'a [Vec<f64>], // rows × columns, 0 … 1: the cells' colors
    pub rows: &'a [String],
    pub columns: &'a [String],
    pub text: Option<&'a [Vec<f64>]>, // written on the cells instead of `values`
    pub signed: bool,                 // the text written with its sign (`{:+.2f}`)
    pub boxes: &'a [(usize, usize)],  // (row, column) outlined in the force's color
}

/// Draw `m` in `height` px of the width there is.
pub fn matrix_plot(ui: &mut egui::Ui, height: f32, m: &Matrix, tip: &str, paint: &dyn Fn(&str) -> Color32) {
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
    let title = m.title.to_string();
    response.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Image, true, &title));
    rich::tip(response, tip);
    let painter = ui.painter_at(rect);
    let font = FontId::proportional(TEXT_PX);
    let small = FontId::proportional(TEXT_PX - 1.0);
    let text = ui.visuals().text_color();
    crate::shown::record("label", m.title);
    painter.text(
        pos2(rect.center().x, rect.top()),
        Align2::CENTER_TOP,
        m.title,
        font.clone(),
        text,
    );
    let grid = Rect::from_min_max(
        pos2(rect.left() + 78.0, rect.top() + 22.0),
        pos2(rect.right() - 6.0, rect.bottom() - 34.0),
    );
    let label = |at, align, s: &str, f: &FontId| {
        crate::shown::record("label", s);
        painter.text(at, align, s, f.clone(), text);
    };
    label(
        pos2(grid.center().x, rect.bottom()),
        Align2::CENTER_BOTTOM,
        m.x_label,
        &font,
    );
    // turned up the left side, as pyqtgraph's axis label is, clear of the rows' names
    crate::shown::record("label", m.y_label);
    let galley = painter.layout_no_wrap(m.y_label.into(), font.clone(), text);
    let at = pos2(rect.left(), grid.center().y + galley.size().x / 2.0);
    painter.add(egui::epaint::TextShape::new(at, galley, text).with_angle(-std::f32::consts::FRAC_PI_2));
    if m.values.is_empty() || m.values[0].is_empty() {
        return;
    }
    let (r, c) = (m.values.len(), m.values[0].len());
    let (w, h) = (grid.width() / c as f32, grid.height() / r as f32);
    let (low, high) = (paint("background"), paint("mac_high"));
    let mix = |v: f64| {
        let t = v.clamp(0.0, 1.0) as f32;
        let m = |a: u8, b: u8| (f32::from(a) + t * (f32::from(b) - f32::from(a))).round() as u8;
        Color32::from_rgb(m(low.r(), high.r()), m(low.g(), high.g()), m(low.b(), high.b()))
    };
    let cell = |i: usize, j: usize| {
        Rect::from_min_size(pos2(grid.left() + j as f32 * w, grid.top() + i as f32 * h), vec2(w, h))
    };
    for (i, row) in m.values.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            let fill = mix(*v);
            painter.rect_filled(cell(i, j), 0.0, fill);
            let shown = m.text.and_then(|t| t.get(i)?.get(j).copied()).unwrap_or(*v);
            let s = if m.signed {
                format!("{shown:+.2}")
            } else {
                format!("{shown:.2}")
            };
            crate::shown::record("label", &s);
            painter.text(
                cell(i, j).center(),
                Align2::CENTER_CENTER,
                s,
                small.clone(),
                text_on(fill),
            );
        }
    }
    painter.rect_stroke(grid, 0.0, Stroke::new(1.0, paint("grey")), egui::StrokeKind::Middle);
    for &(i, j) in m.boxes {
        if i < r && j < c {
            painter.rect_stroke(
                cell(i, j).shrink(1.0),
                0.0,
                Stroke::new(2.0, paint("force")),
                egui::StrokeKind::Middle,
            );
        }
    }
    for (j, name) in m.columns.iter().enumerate() {
        label(
            pos2(grid.left() + (j as f32 + 0.5) * w, grid.bottom() + 3.0),
            Align2::CENTER_TOP,
            name,
            &small,
        );
    }
    for (i, name) in m.rows.iter().enumerate() {
        label(
            pos2(grid.left() - 4.0, grid.top() + (i as f32 + 0.5) * h),
            Align2::RIGHT_CENTER,
            name,
            &small,
        );
    }
}
