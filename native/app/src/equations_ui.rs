//! The equations written out with numbers, laid out: `vib_models::equations_snapshot`'s parts, as the Python's rich
//! text shows them. A paragraph is rich text; an equation is a row of words and brackets, each bracket its entries
//! right-aligned in columns between square brackets drawn as lines, its power of ten in front, the bold ones (the
//! products of inertia) in the strong color. Named for a screen reader by its entries, row by row.

use eframe::egui::{self, Align2, FontId, Sense, Stroke, pos2, vec2};
use vib_models::equations_snapshot::{Bracket, Part, Piece, superscript};

use crate::look::TEXT_PX;
use crate::rich;

const PAD: f32 = 4.0; // a cell's margin either side
const ARM: f32 = 4.0; // a bracket's top and bottom arms

/// One bracket, painted.
fn bracket_ui(ui: &mut egui::Ui, br: &Bracket) {
    if br.power != 0 {
        ui.label(format!("10{} ×", superscript(br.power)));
    }
    let font = FontId::proportional(TEXT_PX);
    let (text, strong) = (ui.visuals().text_color(), ui.visuals().strong_text_color());
    let measure = |t: &str| ui.fonts_mut(|f| f.layout_no_wrap(t.to_string(), font.clone(), text).size().x);
    let n_cols = br.cells.first().map_or(0, Vec::len);
    let widths: Vec<f32> = (0..n_cols)
        .map(|j| br.cells.iter().map(|r| measure(&r[j])).fold(0.0, f32::max) + 2.0 * PAD)
        .collect();
    let row_h = TEXT_PX + 4.0;
    let w = widths.iter().sum::<f32>() + 2.0 * ARM;
    let h = row_h * br.cells.len() as f32;
    let (rect, response) = ui.allocate_exact_size(vec2(w, h), Sense::hover());
    let words = br.cells.iter().map(|r| r.join(", ")).collect::<Vec<_>>().join("; ");
    response.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Label, true, format!("[{words}]")));
    let painter = ui.painter_at(rect.expand(1.0));
    for (i, row) in br.cells.iter().enumerate() {
        let mut x = rect.left() + ARM;
        let y = rect.top() + row_h * (i as f32 + 0.5);
        for (j, cell) in row.iter().enumerate() {
            x += widths[j];
            let color = if br.bold[i][j] { strong } else { text };
            painter.text(pos2(x - PAD, y), Align2::RIGHT_CENTER, cell, font.clone(), color);
        }
    }
    let stroke = Stroke::new(1.0, text);
    let (l, r, t, b) = (
        rect.left() + 0.5,
        rect.right() - 0.5,
        rect.top() + 1.0,
        rect.bottom() - 1.0,
    );
    painter.line(vec![pos2(l + ARM, t), pos2(l, t), pos2(l, b), pos2(l + ARM, b)], stroke);
    painter.line(vec![pos2(r - ARM, t), pos2(r, t), pos2(r, b), pos2(r - ARM, b)], stroke);
}

/// The parts laid out, top to bottom.
pub fn parts_ui(ui: &mut egui::Ui, parts: &[Part]) {
    for part in parts {
        match part {
            Part::Para(text) => {
                rich::label(ui, &format!("<p>{text}</p>"), false);
            }
            Part::Equation(pieces) => {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    for piece in pieces {
                        match piece {
                            Piece::Words(w) => {
                                rich::label(ui, w, false);
                            }
                            Piece::Bracket(br) => bracket_ui(ui, br),
                        }
                    }
                });
            }
        }
    }
}
