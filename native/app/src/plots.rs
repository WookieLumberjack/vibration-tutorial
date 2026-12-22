//! The page's plots as egui_plot draws them: still (no pan or zoom: what they show is the page's to set), log axes
//! drawn as log₁₀ of the data with the ticks written as the values, and a curve from a view model's `Curve`.

use eframe::egui::{self, Color32};
use egui_plot::{GridInput, GridMark, Line, LineStyle, Plot, PlotPoints, Points, log_grid_spacer, uniform_grid_spacer};
use vib_models::plot::Curve;
use vib_models::text::number;

/// A plot that holds still, its axes named "<name> (<unit>)".
pub fn still<'a>(id: &str, height: f32, x: &str, y: &str) -> Plot<'a> {
    LEGEND.set(false);
    crate::shown::record("axis", x);
    crate::shown::record("axis", y);
    Plot::new(id)
        .height(height)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .allow_boxed_zoom(false)
        .allow_double_click_reset(false)
        .show_x(false)
        .show_y(false)
        .x_axis_label(x.to_string())
        .y_axis_label(y.to_string())
        .y_axis_min_width(36.0)
        .x_grid_spacer(uniform_grid_spacer(|i| steps(i, 8.5)))
        .y_grid_spacer(uniform_grid_spacer(|i| steps(i, 3.5)))
        .x_axis_formatter(ticks)
        .y_axis_formatter(ticks)
}

thread_local! {
    /// Whether the plot being built shows a legend (`legend`), so its series' names show.
    static LEGEND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `plot` with a legend, which shows its series' names.
pub fn legend(plot: Plot<'_>) -> Plot<'_> {
    LEGEND.set(true);
    plot.legend(egui_plot::Legend::default())
}

/// A tick's value as the course writes numbers (no float noise at zero).
fn ticks(mark: GridMark, _: &std::ops::RangeInclusive<f64>) -> String {
    let v = if mark.value.abs() < 1e-9 * mark.step_size {
        0.0
    } else {
        mark.value
    };
    // as many figures as the step needs: 1.002 beside 1.004, not 1 beside 1
    let needed = if v != 0.0 && mark.step_size > 0.0 {
        (v.abs().log10() - mark.step_size.log10()).floor() as i64 + 1
    } else {
        0
    };
    number(v, needed.clamp(3, 8) as usize)
}

/// Grid steps of 1, 2 or 5 a decade, the middle one spaced at least as egui_plot wants between labels (60 px on an
/// x axis, 20 on a y: `labels`, in units of `base_step_size`, which is 8 px): its own steps go 1 → 10, so a 10 s
/// window labeled only its ends.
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

pub fn log_x(plot: Plot<'_>) -> Plot<'_> {
    plot.x_grid_spacer(log_grid_spacer(10)).x_axis_formatter(log_ticks)
}

pub fn log_y(plot: Plot<'_>) -> Plot<'_> {
    plot.y_grid_spacer(log_grid_spacer(10)).y_axis_formatter(log_ticks)
}

/// The curve's points, x and y each through log₁₀ if asked (a point that can't be: left out).
pub fn points(c: &Curve, lx: bool, ly: bool) -> PlotPoints<'static> {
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
    if LEGEND.get() {
        crate::shown::record("series", name); // a name shows only in a legend
    }
    Line::new(name.to_string(), points(c, logs.0, logs.1))
        .color(color)
        .width(width)
        .allow_hover(false)
}

pub fn dashed(name: &str, c: &Curve, color: Color32, width: f32, logs: (bool, bool)) -> Line<'static> {
    line(name, c, color, width, logs).style(LineStyle::Dashed { length: 6.0 })
}

pub fn dots(name: &str, c: &Curve, color: Color32, radius: f32, filled: bool, logs: (bool, bool)) -> Points<'static> {
    if LEGEND.get() {
        crate::shown::record("series", name); // a name shows only in a legend
    }
    Points::new(name.to_string(), points(c, logs.0, logs.1))
        .color(color)
        .radius(radius)
        .filled(filled)
        .allow_hover(false)
}

/// A plot's name read by a screen reader (it has no text of its own to read).
pub fn named(response: &egui::Response, name: &str) {
    let name = name.to_string();
    response.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Image, true, &name));
}
