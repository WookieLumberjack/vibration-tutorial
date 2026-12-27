//! Simulation & modal analysis's painted pieces: the energy bars (`gui/energy.py`'s `EnergyBars`: the energy
//! stored now and the balance since the reset, or each mode's share) and the strip chart's thinning (the samples
//! that keep every curve's extremes, as `gui/plots.py`'s `Decimator`).

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, pos2};
use vib_models::sim_views::EnergyState;
use vib_models::text::fmt_with;

use crate::look;
use crate::look::TEXT_PX;

const MARGIN: f32 = 8.0;
const CAPTION: f32 = 18.0; // px for a group's caption above its bars
const LABEL: f32 = 30.0; // px for the labels below the bars
const MIN_SHARE_ENERGY: f64 = 1e-12; // J: below this the motion is round-off and its shares meaningless

/// The colors the bars take, the theme's.
pub struct EnergyPaint {
    pub kinetic: Color32,
    pub potential: Color32,
    pub stored: Color32,
    pub added: Color32,
    pub work: Color32,
    pub dissipated: Color32,
    pub friction: Color32,
    pub modes: Vec<Color32>,
    pub background: Color32,
    pub foreground: Color32,
    pub faint: Color32,
    pub grey: Color32,
}

/// An energy as the bars print it (`fmt_energy`).
pub fn energy_text(joules: f64) -> String {
    if joules.abs() < 1e-15 {
        "0 J".into()
    } else {
        fmt_with(joules, "J", 3, "", "p", false)
    }
}

/// (left, width) of k bars spread evenly across `bars` (`_slots`).
fn slots(bars: Rect, k: usize) -> Vec<(f32, f32)> {
    let pitch = bars.width() / k.max(1) as f32;
    let w = (0.6 * pitch).min(60.0);
    (0..k)
        .map(|i| (bars.left() + (i as f32 + 0.5) * pitch - w / 2.0, w))
        .collect()
}

/// A bar: its name, its stacked parts (size, color) and the total written under it.
type Column<'a> = (&'a str, Vec<(f64, Color32)>, f64);

/// The bars, `size` px, for `state`: `scale` J of stored energy is a full bar.
pub fn energy_bars(
    ui: &mut egui::Ui,
    size: egui::Vec2,
    state: &EnergyState,
    scale: f64,
    by_mode: bool,
    c: &EnergyPaint,
    tip: &str,
) {
    let (rect, response) = ui.allocate_exact_size(size, Sense::hover());
    crate::rich::tip(response.clone(), tip);
    let words = if by_mode {
        "The energy in each mode"
    } else {
        "The energy stored and its balance"
    };
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, words));
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, c.background);
    let font = FontId::proportional(TEXT_PX * 0.85);
    let area = rect.shrink(MARGIN);
    let bars_of = |group: Rect| {
        Rect::from_min_max(
            pos2(group.left(), group.top() + CAPTION),
            pos2(group.right(), group.bottom() - LABEL),
        )
    };
    // a text's font, shrunk (to 70 % at least) to fit `width` (#950 A11: in a narrow pane the bars' sizes and the
    // two captions ran together)
    let fitted = |text: &str, width: f32| {
        let w = text
            .split('\n')
            .map(|l| {
                painter
                    .layout_no_wrap(l.to_string(), font.clone(), c.foreground)
                    .size()
                    .x
            })
            .fold(1.0f32, f32::max);
        FontId::proportional(font.size * (width / w).clamp(0.7, 1.0))
    };
    let caption = |group: Rect, text: &str| {
        crate::shown::record("label", text);
        painter.text(
            group.left_top(),
            Align2::LEFT_TOP,
            text,
            fitted(text, group.width()),
            c.foreground,
        );
    };
    let label = |x: f32, w: f32, bars: Rect, lines: &str| {
        for line in lines.split('\n') {
            crate::shown::record("label", line);
        }
        painter.text(
            pos2(x + w / 2.0, bars.bottom() + 2.0),
            Align2::CENTER_TOP,
            lines,
            fitted(lines, w / 0.6 - 4.0), // the slot's pitch (`slots`: a bar is 0.6 of it)
            c.foreground,
        );
    };
    let stack = |bars: Rect, x: f32, w: f32, parts: &[(f64, Color32)], scale: f64| {
        let mut y = bars.bottom();
        for &(value, color) in parts {
            let h = if scale > 0.0 {
                bars.height() * (value / scale).min(1.0) as f32
            } else {
                0.0
            };
            painter.rect_filled(Rect::from_min_max(pos2(x, y - h), pos2(x + w, y)), 0.0, color);
            y -= h;
        }
    };
    let axis = |bars: Rect| {
        painter.line_segment([bars.left_bottom(), bars.right_bottom()], look::stroke(1.0, c.grey));
    };
    let stored = state.stored();
    if by_mode {
        let total = if state.relative {
            state.modal.iter().sum()
        } else {
            stored
        };
        caption(
            area,
            &if state.relative {
                format!(
                    "Share of the energy relative to the ground ({}) in each mode",
                    energy_text(total)
                )
            } else {
                format!("Share of the stored energy ({}) in each mode", energy_text(total))
            },
        );
        let bars = bars_of(area);
        for frac in [0.25f32, 0.5, 0.75, 1.0] {
            let y = bars.bottom() - frac * bars.height();
            dotted(&painter, pos2(bars.left(), y), pos2(bars.right(), y), c.faint);
        }
        let show = total > MIN_SHARE_ENERGY;
        for (r, (x, w)) in slots(bars, state.modal.len()).into_iter().enumerate() {
            let share = if show { state.modal[r] / total } else { 0.0 };
            stack(bars, x, w, &[(share, c.modes[r % c.modes.len()])], 1.0);
            let text = if show {
                format!("Mode {}\n{:.0}%", r + 1, 100.0 * share)
            } else {
                format!("Mode {}", r + 1)
            };
            label(x, w, bars, &text);
        }
        axis(bars);
        return;
    }
    let split = area.left() + area.width() * 0.55;
    let left = Rect::from_min_max(area.min, pos2(split - 4.0, area.bottom()));
    let right = Rect::from_min_max(pos2(split + 4.0, area.top()), area.max);
    // stored now: T, V and their sum, scaled to the largest stored lately
    caption(left, &format!("Stored now: {}", energy_text(stored)));
    let bars = bars_of(left);
    let scale = scale.max(stored);
    let cols: [Column; 3] = [
        ("T", vec![(state.kinetic, c.kinetic)], state.kinetic),
        ("V", vec![(state.potential, c.potential)], state.potential),
        (
            "T + V",
            vec![(state.kinetic, c.kinetic), (state.potential, c.potential)],
            stored,
        ),
    ];
    for ((name, parts, total), (x, w)) in cols.iter().zip(slots(bars, 3)) {
        stack(bars, x, w, parts, scale);
        label(x, w, bars, &format!("{name}\n{}", energy_text(*total)));
    }
    axis(bars);
    painter.line_segment(
        [
            pos2(right.left() - 4.0, area.top()),
            pos2(right.left() - 4.0, area.bottom()),
        ],
        look::stroke(1.0, c.faint),
    );
    // the balance since the reset: what came in, and where it is or went; a negative term changes sides
    let right = Rect::from_min_max(pos2(right.left() + 4.0, right.top()), right.max);
    caption(right, "Since reset");
    let bars = bars_of(right);
    let terms = [
        (state.added, c.added, true),
        (state.work, c.work, true),
        (stored, c.stored, false),
        (state.dissipated, c.dissipated, false),
        (state.friction, c.friction, false),
    ];
    let mut columns: [Vec<(f64, Color32)>; 2] = [Vec::new(), Vec::new()]; // in, out
    for (value, color, is_in) in terms {
        let side = if value >= 0.0 { is_in } else { !is_in };
        columns[usize::from(!side)].push((value.abs(), color));
    }
    let totals = columns.clone().map(|parts| parts.iter().map(|p| p.0).sum::<f64>());
    let scale = totals[0].max(totals[1]);
    for (k, (x, w)) in slots(bars, 2).into_iter().enumerate() {
        stack(bars, x, w, &columns[k], scale);
        label(x, w, bars, &format!("{}\n{}", ["In", "Out"][k], energy_text(totals[k])));
    }
    axis(bars);
}

fn dotted(painter: &egui::Painter, a: Pos2, b: Pos2, color: Color32) {
    let mut x = a.x;
    while x < b.x {
        painter.line_segment([pos2(x, a.y), pos2((x + 1.5).min(b.x), a.y)], look::stroke(1.0, color));
        x += 4.0;
    }
}

/// The rows of a strip chart worth drawing: with more than `most` of them, in `most / 2` runs of equal length
/// those holding each column's least and greatest (so every peak stays), each once and in order.
pub fn thinned(rows: &[Vec<f64>], most: usize) -> Vec<usize> {
    let n = rows.len();
    if n <= most || most < 4 {
        return (0..n).collect();
    }
    let runs = most / 2;
    let mut keep = vec![false; n];
    let cols = rows.first().map_or(0, Vec::len);
    for r in 0..runs {
        let (a, b) = (r * n / runs, ((r + 1) * n / runs).max(r * n / runs + 1));
        for col in 0..cols {
            let (mut lo, mut hi) = (a, a);
            for i in a..b {
                if rows[i][col] < rows[lo][col] {
                    lo = i;
                }
                if rows[i][col] > rows[hi][col] {
                    hi = i;
                }
            }
            keep[lo] = true;
            keep[hi] = true;
        }
    }
    keep[n - 1] = true;
    (0..n).filter(|&i| keep[i]).collect()
}

/// The energy legend: each name after a square in its color, wrapped to the width there is.
pub fn legend(ui: &mut egui::Ui, entries: &[(Color32, &str)]) {
    let mut job = egui::text::LayoutJob::default();
    let font = FontId::proportional(TEXT_PX);
    let text = ui.visuals().text_color();
    for (k, (color, name)) in entries.iter().enumerate() {
        let gap = if k == 0 { "" } else { "  " };
        job.append(&format!("{gap}■"), 0.0, egui::TextFormat::simple(font.clone(), *color));
        job.append(
            &format!("\u{a0}{}", name.replace(' ', "\u{a0}")),
            0.0,
            egui::TextFormat::simple(font.clone(), text),
        );
        crate::shown::record("label", name);
    }
    job.wrap.max_width = ui.available_width();
    ui.add(egui::Label::new(job).wrap());
}
