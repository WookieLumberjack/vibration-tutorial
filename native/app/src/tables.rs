//! A matrix painted as a table (`course/matrix_table.py`'s `table_html`): its title (symbol and unit) in the corner,
//! its columns' and rows' names, each cell tinted by its pair of groups (the theme's `block_tints`), a 0 gray, a
//! coupling term in the force's color, and a lit pair of columns (the shape being dragged) headed in its color, its
//! entries strong. Named for a screen reader as "K (N/m) = [500, -100; -100, 500]". Coordinates & bases' and
//! State-space modes' Matrices tabs draw theirs with it.

use eframe::egui::{self, Align2, Color32, FontId, Rect, Sense, Stroke, pos2, vec2};

use crate::look::TEXT_PX;
use crate::rich;

/// What a table shows.
pub struct Table<'a> {
    pub symbol: &'a str,
    pub unit: &'a str,
    pub entries: &'a [Vec<String>],
    pub rows: Vec<&'a str>,
    pub cols: Vec<&'a str>,
    pub row_groups: &'a [&'a str],
    pub col_groups: &'a [&'a str],
    pub marked: &'a [Vec<bool>],
    pub lit: Option<(usize, usize, Color32)>, // the columns lit, first and last, and their color
    pub dim_from: Option<usize>,              // the columns from this one on grayed (modes discarded)
    pub tip: &'a str,
}

/// Paint `mat` as a table, its tooltip `mat.tip`.
pub fn table(ui: &mut egui::Ui, mat: &Table<'_>, paint: &dyn Fn(&str) -> Color32) {
    let font = FontId::proportional(TEXT_PX);
    let text = ui.visuals().text_color();
    let strong = ui.visuals().strong_text_color();
    let (grey, force, border) = (paint("grey"), paint("force"), paint("cell_border"));
    let measure = |t: &str| ui.fonts_mut(|f| f.layout_no_wrap(t.to_string(), font.clone(), text).size().x);
    // a row's or a column's name may be rich text (q<sub>A1</sub>)
    let name_job = |t: &str, color: Color32| rich::job(t, color, color, f32::INFINITY);
    let measure_name = |t: &str| ui.fonts_mut(|f| f.layout_job(name_job(t, strong)).size().x);
    let pad = 6.0;
    let row_h = TEXT_PX + 2.0 * pad;
    let title_w = measure_name(mat.symbol).max(measure(mat.unit));
    let first_w = mat.rows.iter().map(|r| measure_name(r)).fold(title_w, f32::max) + 2.0 * pad;
    let col_w: Vec<f32> = (0..mat.cols.len())
        .map(|j| {
            mat.entries
                .iter()
                .map(|r| measure(&r[j]))
                .fold(measure_name(mat.cols[j]), f32::max)
                + 2.0 * pad
        })
        .collect();
    let head_h = if mat.unit.is_empty() {
        row_h
    } else {
        2.0 * TEXT_PX + 2.0 * pad
    };
    let w = first_w + col_w.iter().sum::<f32>();
    let h = head_h + row_h * mat.rows.len() as f32;
    let (rect, response) = ui.allocate_exact_size(vec2(w, h), Sense::hover());
    let words = {
        let rows: Vec<String> = mat.entries.iter().map(|r| r.join(", ")).collect();
        let symbol = rich::plain(mat.symbol);
        let unit = if mat.unit.is_empty() {
            String::new()
        } else {
            format!(" ({})", mat.unit)
        };
        format!("{symbol}{unit} = [{}]", rows.join("; "))
    };
    response.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Label, true, &words));
    rich::tip(response, mat.tip);
    let painter = ui.painter_at(rect.expand(1.0));
    let stroke = Stroke::new(1.0, border);
    let cell = |x: f32, y: f32, cw: f32, ch: f32| Rect::from_min_size(pos2(x, y), vec2(cw, ch));
    // the corner: the symbol, its unit under it
    let corner = cell(rect.left(), rect.top(), first_w, head_h);
    painter.rect_stroke(corner, 0.0, stroke, egui::StrokeKind::Inside);
    let title_y = if mat.unit.is_empty() {
        corner.center().y
    } else {
        corner.top() + pad + 0.5 * TEXT_PX
    };
    let galley = ui.fonts_mut(|f| f.layout_job(name_job(mat.symbol, strong)));
    let at = pos2(corner.center().x, title_y);
    painter.galley(Align2::CENTER_CENTER.anchor_size(at, galley.size()).min, galley, strong);
    if !mat.unit.is_empty() {
        painter.text(
            pos2(corner.center().x, corner.bottom() - pad - 0.5 * TEXT_PX),
            Align2::CENTER_CENTER,
            mat.unit,
            font.clone(),
            text,
        );
    }
    let mut x = rect.left() + first_w;
    for (j, name) in mat.cols.iter().enumerate() {
        let c = cell(x, rect.top(), col_w[j], head_h);
        painter.rect_stroke(c, 0.0, stroke, egui::StrokeKind::Inside);
        let head = match mat.lit {
            Some((a, b, color)) if (a..=b).contains(&j) => color,
            _ => strong,
        };
        let head = if mat.dim_from.is_some_and(|d| j >= d) {
            grey
        } else {
            head
        };
        let galley = ui.fonts_mut(|f| f.layout_job(name_job(name, head)));
        painter.galley(
            Align2::CENTER_CENTER.anchor_size(c.center(), galley.size()).min,
            galley,
            head,
        );
        x += col_w[j];
    }
    for (i, name) in mat.rows.iter().enumerate() {
        let y = rect.top() + head_h + row_h * i as f32;
        let c = cell(rect.left(), y, first_w, row_h);
        painter.rect_stroke(c, 0.0, stroke, egui::StrokeKind::Inside);
        let galley = ui.fonts_mut(|f| f.layout_job(name_job(name, strong)));
        painter.galley(
            Align2::CENTER_CENTER.anchor_size(c.center(), galley.size()).min,
            galley,
            strong,
        );
        let mut x = rect.left() + first_w;
        for (j, entry) in mat.entries[i].iter().enumerate() {
            let c = cell(x, y, col_w[j], row_h);
            let mut pair = [mat.row_groups[i], mat.col_groups[j]];
            pair.sort_unstable();
            painter.rect_filled(c, 0.0, paint(&format!("block_tints.{}|{}", pair[0], pair[1])));
            painter.rect_stroke(c, 0.0, stroke, egui::StrokeKind::Inside);
            let lit = mat.lit.is_some_and(|(a, b, _)| (a..=b).contains(&j));
            let ink = if mat.marked[i][j] {
                force
            } else if entry == "0" || mat.dim_from.is_some_and(|d| j >= d) {
                grey
            } else if lit {
                strong
            } else {
                text
            };
            painter.text(
                pos2(c.right() - pad, c.center().y),
                Align2::RIGHT_CENTER,
                entry,
                if lit {
                    FontId::proportional(TEXT_PX + 0.5)
                } else {
                    font.clone()
                },
                ink,
            );
            x += col_w[j];
        }
    }
}
