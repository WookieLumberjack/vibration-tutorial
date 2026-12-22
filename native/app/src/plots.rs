//! The page's plots as egui_plot draws them, kept to what the Python's pyqtgraph plots show (`scripts/parity.py`
//! compares them):
//!
//! - **Still.** No pan or zoom: what they show is the page's to set.
//! - **Units with an SI prefix.** An axis named "<name> (<unit>)" in its base unit is labeled and ticked with the
//!   prefix its range calls for, as pyqtgraph's auto SI prefix does (`si_scale`): a swing of 10 mm reads
//!   "Displacement x (mm)", ticks 5, 10. The data stay in SI; the prefix comes from the range the plot showed last
//!   frame (`PlotMemory`), as pyqtgraph's from its view's range.
//! - **Ticks.** 1, 2 or 5 a decade, spaced as pyqtgraph's (`steps`). Log axes are drawn as log₁₀ of the data with
//!   each decade's 1, 2 and 5 labeled (`log_spacer`); an axis may have ticks of its own (`Still::y_ticks`).
//! - **Legends.** In the order the page adds the series, and moved to the corner with least of the data under them
//!   (`best_corner`, the Python's `legend_place` on egui's four corners), staying while their corner stays clear.
//! - **Held curves.** *Hold curves* (H) copies every curve of every plot showing into a gray dashed one behind
//!   them, to compare a change against (`hold_next`); *Clear held* (Shift+H) and Defaults take them off
//!   (`clear_held`).
//!
//! The series a plot draws go through `line`, `dashed` and `dots` inside `Still::show`, which keeps them while it
//! needs them (a legend to place, curves to hold).

use std::cell::{Cell, RefCell};

use eframe::egui::{self, Color32, Id, Pos2, Rect, Ui, Vec2};
use egui_plot::{
    AxisHints, Corner, GridInput, GridMark, Legend, Line, LineStyle, Plot, PlotMemory, PlotPoints, PlotResponse,
    PlotUi, Points, uniform_grid_spacer,
};
use vib_models::plot::Curve;
use vib_models::text::number;

/// A plot that holds still, its axes named "<name> (<unit>)" in base units.
pub struct Still<'a> {
    plot: Plot<'a>,
    id: Id,
    y_label: (String, Option<String>),
    x_label: (String, Option<String>),
    logs: (bool, bool),
    legend: bool,
    y_ticks: Option<Vec<f64>>,
}

/// A still plot `id` (unique on the page), `height` px tall, its axes named `x` and `y`.
pub fn still<'a>(ui: &Ui, id: &str, height: f32, x: &str, y: &str) -> Still<'a> {
    let id = ui.make_persistent_id(("plot", id));
    let plot = Plot::new(id)
        .id(id)
        .height(height)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .allow_boxed_zoom(false)
        .allow_double_click_reset(false)
        .show_x(false)
        .show_y(false);
    Still {
        plot,
        id,
        x_label: split_unit(x),
        y_label: split_unit(y),
        logs: (false, false),
        legend: false,
        y_ticks: None,
    }
}

impl<'a> Still<'a> {
    /// Its x and y axes on log scales.
    pub fn logs(mut self, x: bool, y: bool) -> Self {
        self.logs = (x, y);
        self
    }

    /// With a legend naming its series.
    pub fn legend(mut self) -> Self {
        self.legend = true;
        self
    }

    /// Its y axis ticked at `values` only (the lag's 0, 45, 90, 135, 180°).
    pub fn y_ticks(mut self, values: &[f64]) -> Self {
        self.y_ticks = Some(values.to_vec());
        self
    }

    /// The plot changed by `f` (bounds it must include, an aspect ratio).
    pub fn with(mut self, f: impl FnOnce(Plot<'a>) -> Plot<'a>) -> Self {
        self.plot = f(self.plot);
        self
    }

    /// The plot drawn: its held curves first, then what `build` adds.
    pub fn show<R>(self, ui: &mut Ui, build: impl FnOnce(&mut PlotUi<'a>) -> R + 'a) -> PlotResponse<R> {
        let ctx = ui.ctx().clone();
        let id = self.id;
        let last = PlotMemory::load(&ctx, id).map(|m| *m.bounds());
        let range = |axis: usize| last.map(|b| [b.min()[axis], b.max()[axis]]);
        let mut plot = self.plot;
        // pyqtgraph's range where the data give none: 0 to 1 with nothing drawn, ±0.5 about a flat series
        match ctx.data(|d| d.get_temp::<Extent>(id.with("extent"))) {
            Some(Extent::Empty) => {
                if !self.logs.0 {
                    plot = plot.include_x(0.0).include_x(1.0);
                }
                if !self.logs.1 && self.y_ticks.is_none() {
                    plot = plot.include_y(0.0).include_y(1.0);
                }
            }
            Some(Extent::Spans(e)) => {
                if !self.logs.0 && e[1] - e[0] <= 1e-12 * e[1].abs().max(1e-300) {
                    plot = plot.include_x(e[0] - 0.5).include_x(e[1] + 0.5);
                }
                if !self.logs.1 && self.y_ticks.is_none() && e[3] - e[2] <= 1e-12 * e[3].abs().max(1e-300) {
                    plot = plot.include_y(e[2] - 0.5).include_y(e[3] + 0.5);
                }
            }
            None => {}
        }
        let x = axis_label(&self.x_label, self.logs.0, range(0));
        let y = axis_label(&self.y_label, self.logs.1, range(1));
        crate::shown::record("axis", &x.0);
        crate::shown::record("axis", &y.0);
        // labels as close as pyqtgraph's (egui_plot hides x labels under 60 px apart)
        let mut x_axis = AxisHints::new_x().label(x.0).label_spacing(36.0..=44.0);
        let mut y_axis = AxisHints::new_y()
            .label(y.0)
            .label_spacing(16.0..=20.0)
            .min_thickness(36.0);
        if self.logs.0 {
            plot = plot.x_grid_spacer(Box::new(log_spacer));
            x_axis = x_axis.formatter(log_ticks);
        } else {
            let scale = x.1;
            plot = plot.x_grid_spacer(uniform_grid_spacer(|i| steps(i, X_SPACING)));
            x_axis = x_axis.formatter(move |m, r| ticks(m, r, scale));
        }
        if let Some(values) = self.y_ticks {
            let scale = y.1;
            plot = plot.y_grid_spacer(Box::new(move |_| fixed(&values)));
            y_axis = y_axis.formatter(move |m, r| ticks(m, r, scale));
        } else if self.logs.1 {
            plot = plot.y_grid_spacer(Box::new(log_spacer));
            y_axis = y_axis.formatter(log_ticks);
        } else {
            let scale = y.1;
            plot = plot.y_grid_spacer(uniform_grid_spacer(|i| steps(i, Y_SPACING)));
            y_axis = y_axis.formatter(move |m, r| ticks(m, r, scale));
        }
        plot = plot.custom_x_axes(vec![x_axis]).custom_y_axes(vec![y_axis]);
        let corner_id = id.with("legend corner");
        let entries_id = id.with("legend entries");
        // egui_plot lays a bottom corner's legend out bottom up: there, last frame's entries go in first, reversed
        // and empty, so it reads top down in the page's order (an entry is placed where its name first comes)
        let mut lead: Vec<Held> = Vec::new();
        if self.legend {
            let corner = ctx.data(|d| d.get_temp::<usize>(corner_id)).unwrap_or(0);
            if corner >= 2 {
                lead = ctx.data(|d| d.get_temp::<Vec<Held>>(entries_id)).unwrap_or_default();
                lead.reverse();
            }
            plot = plot.legend(Legend::default().follow_insertion_order(true).position(CORNERS[corner]));
        }
        let holding = HOLDING.get();
        let keep = holding || self.legend;
        let held = ctx
            .data(|d| d.get_temp::<Vec<Held>>(id.with("held")))
            .unwrap_or_default();
        let grey = GREY.get();
        let outer = LEGEND.replace(self.legend);
        let outer_kept = KEPT.replace(keep.then(Vec::new));
        let outer_extent = EXTENT.replace(Some([
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ]));
        let response = plot.show(ui, move |p| {
            for e in &lead {
                if e.line {
                    p.line(Line::new(e.name.clone(), placeholder()).color(e.color));
                } else {
                    p.points(Points::new(e.name.clone(), placeholder()).color(e.color));
                }
            }
            for h in &held {
                let pts: PlotPoints<'static> = h.points.iter().copied().collect();
                if h.line {
                    p.line(
                        Line::new("", pts)
                            .color(grey)
                            .width(1.0)
                            .style(LineStyle::Dashed { length: 6.0 })
                            .allow_hover(false),
                    );
                } else {
                    p.points(Points::new("", pts).color(grey).radius(2.5).allow_hover(false));
                }
            }
            build(p)
        });
        // named for a screen reader as the Python's are: "<y> against <x>"
        named(
            &response.response,
            &format!("{} against {}", self.y_label.0, self.x_label.0),
        );
        LEGEND.set(outer);
        let kept = KEPT.replace(outer_kept).unwrap_or_default();
        let extent = match EXTENT.replace(outer_extent) {
            Some(e) if e[0] <= e[1] => Extent::Spans(e),
            _ => Extent::Empty,
        };
        ctx.data_mut(|d| d.insert_temp(id.with("extent"), extent));
        if holding && !kept.is_empty() {
            ctx.data_mut(|d| {
                let all = d.get_temp_mut_or_default::<Vec<Held>>(id.with("held"));
                all.extend(kept.iter().cloned());
            });
            HELD.with(|h| h.borrow_mut().push(id.with("held")));
        }
        if self.legend {
            let entries = kept.iter().filter(|k| !k.name.is_empty()).count();
            let widest = kept.iter().map(|k| k.name.chars().count()).max().unwrap_or(0);
            let size = Vec2::new(widest as f32 * 7.0 + 34.0, entries as f32 * 19.0 + 8.0);
            let t = &response.transform;
            let cells = covered_cells(kept.iter().map(|k| {
                let screen: Vec<Pos2> = k
                    .points
                    .iter()
                    .map(|p| t.position_from_point(&egui_plot::PlotPoint::new(p[0], p[1])))
                    .collect();
                (screen, k.line)
            }));
            let mut entries: Vec<Held> = Vec::new();
            for k in kept.iter().filter(|k| !k.name.is_empty()) {
                if !entries.iter().any(|e| e.name == k.name) {
                    entries.push(Held {
                        points: Vec::new(),
                        ..k.clone()
                    });
                }
            }
            ctx.data_mut(|d| d.insert_temp(entries_id, entries));
            let was = ctx.data(|d| d.get_temp::<usize>(corner_id)).unwrap_or(0);
            let now = best_corner(&cells, *t.frame(), size, was);
            ctx.data_mut(|d| d.insert_temp(corner_id, now));
        }
        response
    }
}

/// A series drawn, kept while a plot needs it: its name, its points (in plot units: log₁₀ on a log axis), and
/// whether it's a line or markers.
#[derive(Clone, Default)]
struct Held {
    name: String,
    points: Vec<[f64; 2]>,
    line: bool,
    color: Color32,
}

/// What a plot drew last frame: nothing, or its data's span (x min, x max, y min, y max).
#[derive(Clone, Copy)]
enum Extent {
    Empty,
    Spans([f64; 4]),
}

thread_local! {
    /// The span of what the plot being drawn has drawn.
    static EXTENT: Cell<Option<[f64; 4]>> = const { Cell::new(None) };
    /// Whether the plot being drawn shows a legend, so its series' names show.
    static LEGEND: Cell<bool> = const { Cell::new(false) };
    /// The series the plot being drawn has drawn, while it keeps them.
    static KEPT: RefCell<Option<Vec<Held>>> = const { RefCell::new(None) };
    /// Whether this frame's plots copy their curves into held ones (`hold_next`, then `frame_start`).
    static HOLDING: Cell<bool> = const { Cell::new(false) };
    static HOLD_NEXT: Cell<bool> = const { Cell::new(false) };
    /// Where held curves are kept, to clear them.
    static HELD: RefCell<Vec<Id>> = const { RefCell::new(Vec::new()) };
    /// The theme's gray, for held curves.
    static GREY: Cell<Color32> = const { Cell::new(Color32::GRAY) };
}

/// Hold the curves of every plot drawn next frame (*Hold curves*, H), which it asks for. Holding again adds another.
pub fn hold_next(ctx: &egui::Context) {
    HOLD_NEXT.set(true);
    ctx.request_repaint();
}

/// Every held curve taken off (*Clear held*, Shift+H, Defaults).
pub fn clear_held(ctx: &egui::Context) {
    let ids = HELD.with(|h| std::mem::take(&mut *h.borrow_mut()));
    ctx.data_mut(|d| {
        for id in ids {
            d.remove::<Vec<Held>>(id);
        }
    });
}

/// Whether any curve is held.
pub fn any_held() -> bool {
    HELD.with(|h| !h.borrow().is_empty())
}

/// A frame starts: a hold asked for last frame happens in this one; held curves take the theme's `grey`.
pub fn frame_start(grey: Color32) {
    HOLDING.set(HOLD_NEXT.replace(false));
    GREY.set(grey);
}

fn keep(name: &str, points: &[[f64; 2]], line: bool, color: Color32) {
    if let Some(mut e) = EXTENT.get() {
        for [x, y] in points {
            e = [e[0].min(*x), e[1].max(*x), e[2].min(*y), e[3].max(*y)];
        }
        EXTENT.set(Some(e));
    }
    KEPT.with(|k| {
        if let Some(kept) = k.borrow_mut().as_mut() {
            kept.push(Held {
                name: name.to_string(),
                points: points.to_vec(),
                line,
                color,
            });
        }
    });
}

/// "Name (unit)" as its name and unit.
fn split_unit(label: &str) -> (String, Option<String>) {
    match label.strip_suffix(')').and_then(|l| l.rsplit_once(" (")) {
        Some((name, unit)) => (name.to_string(), Some(unit.to_string())),
        None => (label.to_string(), None),
    }
}

/// An axis' label with its unit's SI prefix for `range` (none on a log axis), and the scale its ticks take.
fn axis_label((name, unit): &(String, Option<String>), log: bool, range: Option<[f64; 2]>) -> (String, f64) {
    let Some(unit) = unit else {
        return (name.clone(), 1.0);
    };
    let (scale, prefix) = match range {
        Some([lo, hi]) if !log => si_scale(lo.abs().max(hi.abs())),
        _ => (1.0, ""),
    };
    (format!("{name} ({prefix}{unit})"), scale)
}

/// pyqtgraph's `siScale`: the power of 1000 that brings `x` into [1, 1000), as (the scale, its prefix).
pub fn si_scale(x: f64) -> (f64, &'static str) {
    const PREFIXES: [&str; 17] = [
        "y", "z", "a", "f", "p", "n", "µ", "m", "", "k", "M", "G", "T", "P", "E", "Z", "Y",
    ];
    if !x.is_finite() || x.abs() < 1e-25 {
        return (1.0, "");
    }
    let m = (x.abs().log10() / 3.0).floor().clamp(-8.0, 8.0) as i32;
    (10f64.powi(-3 * m), PREFIXES[(m + 8) as usize])
}

/// The least spacing between grid steps, in egui_plot's 8 px steps: pyqtgraph's, about 45 px across and 24 up.
const X_SPACING: f64 = 5.0;
const Y_SPACING: f64 = 2.5;

/// A tick's value as the course writes numbers (no float noise at zero), at `scale` (its SI prefix).
fn ticks(mark: GridMark, _: &std::ops::RangeInclusive<f64>, scale: f64) -> String {
    let (value, step) = (mark.value * scale, mark.step_size * scale);
    let v = if value.abs() < 1e-9 * step { 0.0 } else { value };
    // as many figures as the step needs: 1.002 beside 1.004, not 1 beside 1
    let needed = if v != 0.0 && step > 0.0 {
        (v.abs().log10() - step.log10()).floor() as i64 + 1
    } else {
        0
    };
    number(v, needed.clamp(3, 8) as usize)
}

/// Grid steps of 1, 2 or 5 a decade, the middle one spaced at least `labels` of egui_plot's `base_step_size` (8 px)
/// apart: its own steps go 1 → 10, so a 10 s window labeled only its ends.
fn steps(input: GridInput, labels: f64) -> [f64; 3] {
    let want = labels * input.base_step_size;
    let decade = 10f64.powf(want.log10().floor());
    let lead = want / decade;
    match () {
        _ if lead <= 1.0 => [0.5 * decade, decade, 5.0 * decade],
        _ if lead <= 2.0 => [decade, 2.0 * decade, 10.0 * decade],
        _ if lead <= 5.0 => [decade, 5.0 * decade, 10.0 * decade],
        _ => [5.0 * decade, 10.0 * decade, 50.0 * decade],
    }
}

/// Marks at `values` only.
fn fixed(values: &[f64]) -> Vec<GridMark> {
    let step = values
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(f64::INFINITY, f64::min);
    let step = if step.is_finite() { step } else { 1.0 };
    values
        .iter()
        .map(|&value| GridMark { value, step_size: step })
        .collect()
}

/// A log axis' marks (in log₁₀ units): each decade's 1 strongest, its 2 and 5 next (both labeled), the rest faint.
fn log_spacer(input: GridInput) -> Vec<GridMark> {
    let (lo, hi) = input.bounds;
    if !(lo.is_finite() && hi.is_finite()) || hi - lo > 40.0 {
        return Vec::new();
    }
    let mut marks = Vec::new();
    for decade in (lo.floor() as i64)..=(hi.ceil() as i64) {
        for k in 1..=9 {
            let value = decade as f64 + (k as f64).log10();
            if value < lo || value > hi {
                continue;
            }
            let step_size = match k {
                1 => 1.0,
                2 | 5 => 0.3,
                _ => 0.1,
            };
            marks.push(GridMark { value, step_size });
        }
    }
    marks
}

fn log_ticks(mark: GridMark, _: &std::ops::RangeInclusive<f64>) -> String {
    let v = 10f64.powf(mark.value);
    // only the decades and their 2s and 5s
    let lead = v / 10f64.powf(mark.value.floor());
    if [1.0, 2.0, 5.0].iter().any(|l| (lead - l).abs() < 1e-6) {
        number(v, 3)
    } else {
        String::new()
    }
}

const CORNERS: [Corner; 4] = [
    Corner::RightTop,
    Corner::LeftTop,
    Corner::RightBottom,
    Corner::LeftBottom,
];
const CELL: f32 = 4.0; // px a side
const KEEP: usize = 2; // cells a legend may cover before it looks for a better corner

/// The 4 px cells the series cover on screen: their points, and the lines between a line's points.
fn covered_cells(series: impl Iterator<Item = (Vec<Pos2>, bool)>) -> std::collections::HashSet<(i32, i32)> {
    let mut cells = std::collections::HashSet::new();
    let cell = |p: Pos2| ((p.x / CELL).floor() as i32, (p.y / CELL).floor() as i32);
    for (points, line) in series {
        for p in points.iter().filter(|p| p.x.is_finite() && p.y.is_finite()) {
            cells.insert(cell(*p));
        }
        if line {
            for w in points.windows(2) {
                let (a, b) = (w[0], w[1]);
                if !(a.x.is_finite() && a.y.is_finite() && b.x.is_finite() && b.y.is_finite()) {
                    continue;
                }
                let n = ((b - a).length() / (CELL * 0.5)).ceil().min(10_000.0) as usize;
                for i in 1..n {
                    cells.insert(cell(a + (b - a) * (i as f32 / n as f32)));
                }
            }
        }
    }
    cells
}

/// The legend's corner: `was` while it covers at most `KEEP` cells, else the one covering fewest (ties: `was`,
/// then the corners' order).
fn best_corner(cells: &std::collections::HashSet<(i32, i32)>, frame: Rect, size: Vec2, was: usize) -> usize {
    let margin = 6.0;
    let place = |i: usize| -> Rect {
        let x = if i.is_multiple_of(2) {
            frame.right() - margin - size.x
        } else {
            frame.left() + margin
        };
        let y = if i < 2 {
            frame.top() + margin
        } else {
            frame.bottom() - margin - size.y
        };
        Rect::from_min_size(Pos2::new(x, y), size)
    };
    let count = |r: Rect| {
        cells
            .iter()
            .filter(|(cx, cy)| {
                r.intersects(Rect::from_min_size(
                    Pos2::new(*cx as f32 * CELL, *cy as f32 * CELL),
                    Vec2::splat(CELL),
                ))
            })
            .count()
    };
    let counts: Vec<usize> = (0..4).map(|i| count(place(i))).collect();
    if counts[was] <= KEEP {
        return was;
    }
    let least = *counts.iter().min().unwrap();
    if counts[was] == least {
        was
    } else {
        counts.iter().position(|&c| c == least).unwrap()
    }
}

/// The curve's points, x and y each through log₁₀ if asked (a point that can't be: left out).
pub fn points(c: &Curve, lx: bool, ly: bool) -> Vec<[f64; 2]> {
    let f = |v: f64, log: bool| {
        if log {
            if v > 0.0 { v.log10() } else { f64::NAN }
        } else {
            v
        }
    };
    c.x.iter()
        .zip(&c.y)
        .map(|(x, y)| [f(*x, lx), f(*y, ly)])
        .filter(|[x, y]| x.is_finite() && y.is_finite())
        .collect()
}

pub fn line(name: &str, c: &Curve, color: Color32, width: f32, logs: (bool, bool)) -> Line<'static> {
    let pts = points(c, logs.0, logs.1);
    if LEGEND.get() {
        crate::shown::record("series", name); // a name shows only in a legend
    }
    keep(name, &pts, true, color);
    Line::new(name.to_string(), shown(name, pts))
        .color(color)
        .width(width)
        .allow_hover(false)
}

pub fn dashed(name: &str, c: &Curve, color: Color32, width: f32, logs: (bool, bool)) -> Line<'static> {
    line(name, c, color, width, logs).style(LineStyle::Dashed { length: 6.0 })
}

pub fn dots(name: &str, c: &Curve, color: Color32, radius: f32, filled: bool, logs: (bool, bool)) -> Points<'static> {
    let pts = points(c, logs.0, logs.1);
    if LEGEND.get() {
        crate::shown::record("series", name); // a name shows only in a legend
    }
    keep(name, &pts, false, color);
    Points::new(name.to_string(), shown(name, pts))
        .color(color)
        .radius(radius)
        .filled(filled)
        .allow_hover(false)
}

/// A series' points for egui_plot, which drops a series with none, its legend entry too: a named one on a plot
/// with a legend keeps its entry, as the Python's empty items do, by a point that draws nothing.
fn shown(name: &str, pts: Vec<[f64; 2]>) -> PlotPoints<'static> {
    if pts.is_empty() && !name.is_empty() && LEGEND.get() {
        placeholder()
    } else {
        PlotPoints::from(pts)
    }
}

/// A point that draws nothing and widens no range (NaN), for a series that must be in the legend.
fn placeholder() -> PlotPoints<'static> {
    PlotPoints::from(vec![[f64::NAN, f64::NAN]])
}

/// A plot's name read by a screen reader (it has no text of its own to read).
pub fn named(response: &egui::Response, name: &str) {
    let name = name.to_string();
    response.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Image, true, &name));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_si_prefix_is_pyqtgraphs() {
        assert_eq!(si_scale(0.0105), (1e3, "m"));
        assert_eq!(si_scale(0.6).1, "m");
        assert_eq!(si_scale(1.0), (1.0, ""));
        assert_eq!(si_scale(999.0).1, "");
        assert_eq!(si_scale(3.5e-6).1, "µ");
        assert_eq!(si_scale(0.0).1, "");
        let label = |l: &str, r| axis_label(&split_unit(l), false, Some(r)).0;
        assert_eq!(label("Displacement x (m)", [-0.012, 0.011]), "Displacement x (mm)");
        assert_eq!(label("Time (s)", [0.0, 10.0]), "Time (s)");
        assert_eq!(label("Re H (m/N)", [-0.02, 0.02]), "Re H (mm/N)");
        assert_eq!(label("Frequency / fₙ", [0.1, 10.0]), "Frequency / fₙ");
    }

    #[test]
    fn a_log_axis_marks_each_decades_1_2_and_5() {
        let input = GridInput {
            bounds: (0.0, 1.0),
            base_step_size: 0.01,
        };
        let labeled: Vec<String> = log_spacer(input)
            .into_iter()
            .map(|m| log_ticks(m, &(0.0..=1.0)))
            .filter(|t| !t.is_empty())
            .collect();
        assert_eq!(labeled, ["1", "2", "5", "10"]);
    }

    #[test]
    fn a_legend_moves_off_the_data_and_stays_while_clear() {
        let frame = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 200.0));
        let size = Vec2::new(80.0, 40.0);
        // a line along the top right: the legend goes top left
        let top_right = covered_cells(std::iter::once((
            vec![Pos2::new(250.0, 20.0), Pos2::new(395.0, 20.0)],
            true,
        )));
        assert_eq!(best_corner(&top_right, frame, size, 0), 1);
        // nothing under the corner it's in: it stays
        assert_eq!(best_corner(&top_right, frame, size, 3), 3);
    }
}
