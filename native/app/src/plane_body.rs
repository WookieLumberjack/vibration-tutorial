//! A body cut free in the plane, drawn as it is (`gui/free_body_view.py`'s `_fit_planar` and `_show_planar`): the
//! words' column on the left (each row's symbol and size; a rule and a half row before each net and before the
//! aside rows), the body to its right in its own units (about 1.2 across, centered on 0), each force an arrow from
//! where it acts and each moment an arc about its point, + counterclockwise. A row with no point is listed, not
//! drawn (a wire's pull, out of the plane). Rotor stability's disk, Pendulums' pendulum and
//! Deriving the equations' bodies use it.

use crate::look;
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Sense, Shape, Stroke, pos2, vec2};
use vib_models::free_body::{Arrow, FreeBody};

const PLANAR: f64 = 1.15; // the body's room either side of 0, arrows and all
const PLANAR_ROOM: f64 = 0.65; // the largest force's arrow there
const ROW_PX: f32 = 21.0;
/// The most of the pane's width the words' column takes before its text shrinks.
const WORDS_SHARE: f32 = 0.6;
/// The least the text shrinks to.
const MIN_SHRINK: f32 = 0.9;
const WORDS_GAP_PX: f32 = 14.0;
const ROUNDING: f64 = 1e-9;
const ARC_POINTS: usize = 40;

/// Every row, in the order drawn: the forces (or moments), the net, the aside rows.
pub fn rows(body: &FreeBody) -> Vec<&Arrow> {
    body.arrows.iter().chain([&body.net]).chain(body.aside.iter()).collect()
}

/// Forces' sizes as printed, all in `unit`: 0 where one is only rounding left over beside the largest
/// (a free-body diagram's row read "5.85×10⁻²⁴ nN" for a force that's zero; #950 A11).
pub fn rounded(values: impl Iterator<Item = f64>, unit: &str) -> Vec<String> {
    let values: Vec<f64> = values.map(f64::abs).collect();
    let largest = values.iter().copied().fold(0.0, f64::max);
    values
        .iter()
        .map(|&v| vib_models::text::fmt(if v <= ROUNDING * largest { 0.0 } else { v }, unit))
        .collect()
}

/// Each row's size as printed: 0 where it's only rounding left over beside the largest in its unit (`_size`).
pub fn sizes(body: &FreeBody) -> Vec<String> {
    let all = rows(body);
    all.iter()
        .map(|a| {
            let largest = all
                .iter()
                .filter(|b| b.unit == a.unit)
                .map(|b| b.value.abs())
                .fold(0.0, f64::max);
            let value = a.value.abs();
            vib_models::text::fmt(if value <= ROUNDING * largest { 0.0 } else { value }, &a.unit)
        })
        .collect()
}

/// Each row's y in rows down from the first, and the rules' (`_planar_rows`).
fn layout(all: &[&Arrow], aside: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut ys, mut rules) = (Vec::new(), Vec::new());
    let first_aside = all.len() - aside;
    let mut y = 0.0f32;
    for (i, a) in all.iter().enumerate() {
        if i > 0 && (a.name == "net" || i == first_aside) {
            rules.push(y + 0.25);
            y -= 0.5;
        }
        ys.push(y);
        y -= 1.0;
    }
    (ys, rules)
}

fn head(painter: &egui::Painter, tip: Pos2, way: egui::Vec2, length: f32, color: Color32) -> Pos2 {
    let back = tip - way * length;
    let across = vec2(-way.y, way.x) * length * 20f32.to_radians().tan();
    painter.add(Shape::convex_polygon(
        vec![tip, back + across, back - across],
        color,
        Stroke::NONE,
    ));
    back
}

/// The body in `height` px of the width left: `name` for a screen reader, `tip` on hover, `sizes` the rows' sizes as
/// last written.
pub fn plane_free_body(
    ui: &mut egui::Ui,
    height: f32,
    body: &FreeBody,
    sizes: &[String],
    name: &str,
    tip: &str,
    color: impl Fn(&str) -> Color32,
) {
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
    let response = response.on_hover_ui(|ui| {
        ui.set_max_width(320.0);
        crate::rich::label(ui, tip, false);
    });
    let name = name.to_string();
    response.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Image, true, &name));
    let painter = ui.painter_at(rect);
    let all = rows(body);
    let (ys, rules) = layout(&all, body.aside.len());
    // the rows fit the pane's height, the text shrinking with them (#950 A11: a short pane cut the last row off)
    let lines = -ys.iter().copied().fold(0.0f32, f32::min) + 1.5; // the rows run down from 0
    let row_px = ROW_PX.min(rect.height() / lines);
    // the words' column at most WORDS_SHARE of the width, the text shrinking to fit it (#950 A11: in a narrow pane
    // the sizes ran off its right edge)
    let measure = |t: &str, font: &FontId| {
        ui.fonts_mut(|f| f.layout_no_wrap(t.to_string(), font.clone(), Color32::WHITE).size().x)
    };
    let words = |font: &FontId| {
        let symbols = all.iter().map(|a| measure(&a.symbol, font)).fold(0.0, f32::max);
        let widest = all
            .iter()
            .map(|a| measure(&format!("888.8 m{}", a.unit), font))
            .fold(0.0, f32::max);
        (symbols, widest)
    };
    let by_rows = (row_px / ROW_PX).max(MIN_SHRINK);
    let (symbols, widest) = words(&FontId::proportional(crate::look::TEXT_PX));
    let by_width = (WORDS_SHARE * rect.width() / (symbols + widest + 2.0 * WORDS_GAP_PX)).clamp(MIN_SHRINK, 1.0);
    let font = FontId::proportional(crate::look::TEXT_PX * by_rows.min(by_width));
    let (symbols, widest) = words(&font);
    let column = symbols + widest + 2.0 * WORDS_GAP_PX;
    let (w, h) = (rect.width().max(100.0), rect.height().max(100.0));
    let per = ((w - column) / (2.0 * PLANAR as f32))
        .min(h / (2.0 * PLANAR as f32))
        .max(10.0);
    let center = pos2(rect.left() + column + 0.5 * (w - column), rect.center().y);
    let to_screen = |x: f64, y: f64| pos2(center.x + x as f32 * per, center.y - y as f32 * per);

    // the words
    let left = rect.left() + WORDS_GAP_PX;
    let sizes_x = left + symbols + WORDS_GAP_PX + widest;
    // level with the body's top, but low enough for the last row to stay in the pane
    let half = 0.5 * rect.height();
    let top_y = ((half).min(PLANAR as f32 * per + 0.5 * row_px) - row_px)
        .max((lines - 1.0) * row_px - half)
        .min(half - 0.5 * row_px);
    let row_y = |r: f32| center.y - (top_y + r * row_px);
    for (i, a) in all.iter().enumerate() {
        let c = color(&a.role);
        let size = sizes.get(i).cloned().unwrap_or_default();
        crate::shown::record("label", &format!("{} {size}", a.symbol));
        painter.text(
            pos2(left, row_y(ys[i])),
            Align2::LEFT_CENTER,
            &a.symbol,
            font.clone(),
            c,
        );
        painter.text(pos2(sizes_x, row_y(ys[i])), Align2::RIGHT_CENTER, size, font.clone(), c);
    }
    for r in rules {
        painter.line_segment(
            [pos2(left, row_y(r)), pos2(sizes_x, row_y(r))],
            look::stroke(1.0, color("faint")),
        );
    }

    // the body
    let room = body.outline.as_ref().map_or(1.0, |o| o.room);
    if let Some(o) = &body.outline {
        let role = color(&o.role);
        let fill = Color32::from_rgba_unmultiplied(role.r(), role.g(), role.b(), 89);
        for c in &o.circles {
            painter.circle(to_screen(c[0], c[1]), c[2] as f32 * per, fill, look::stroke(2.0, role));
        }
        for b in &o.boxes {
            let r = egui::Rect::from_two_pos(to_screen(b[0], b[1]), to_screen(b[2], b[3]));
            painter.rect(r, 0.0, fill, look::stroke(2.0, role), egui::StrokeKind::Middle);
        }
        for l in &o.lines {
            painter.line_segment(
                [to_screen(l[0], l[1]), to_screen(l[2], l[3])],
                look::stroke(1.5, color("structure")),
            );
        }
        for b in &o.bars {
            painter.line_segment([to_screen(b[0], b[1]), to_screen(b[2], b[3])], look::stroke(7.0, role));
        }
        for (x, y) in &o.pins {
            painter.circle(
                to_screen(*x, *y),
                0.035 * per,
                color("background"),
                look::stroke(1.5, color("structure")),
            );
        }
    }

    // the arrows from where each acts, the arcs about their points
    for a in &all {
        let (Some((x0, y0)), Some((dx, dy))) = (a.at, a.direction) else {
            continue; // out of the plane: listed, not drawn
        };
        let c = color(&a.role);
        let dashed = a.name == "net";
        let force = a.unit == "N";
        let stroke = look::stroke(if force { 3.0 } else { 2.0 }, c);
        let points: Vec<Pos2> = if force {
            let length = a.value * body.scale * PLANAR_ROOM * room;
            if length <= 0.02 {
                continue;
            }
            vec![to_screen(x0, y0), to_screen(x0 + dx * length, y0 + dy * length)]
        } else {
            let sweep = a.value * body.turn;
            if sweep.abs() * a.radius <= 0.02 {
                continue;
            }
            let a0 = dy.atan2(dx);
            (0..ARC_POINTS)
                .map(|k| {
                    let t = a0 + sweep * k as f64 / (ARC_POINTS - 1) as f64;
                    to_screen(x0 + a.radius * t.cos(), y0 + a.radius * t.sin())
                })
                .collect()
        };
        let n = points.len();
        let tip = points[n - 1];
        let way = (tip - points[n - 2]).normalized();
        let length: f32 = if force { 12.0 } else { 9.0 };
        let back = head(&painter, tip, way, length.min((tip - points[0]).length()), c);
        let mut shaft = points;
        shaft[n - 1] = back;
        if dashed {
            painter.extend(Shape::dashed_line(&shaft, stroke, 5.0, 3.0));
        } else {
            painter.add(Shape::line(shaft, stroke));
        }
    }
}
