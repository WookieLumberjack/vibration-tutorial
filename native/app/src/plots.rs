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
//!   Where every corner covers data, the plot makes room on the legend's side: a margin, or, on a y range the page
//!   sets, a wider range (`bounds_y`, which every page sets its y range through). Each entry shows a sample of its
//!   series, a stroke as it's drawn or its marker, over egui_plot's dot (`samples`; a series' dashes go through
//!   `Styled::styled`, and a named mark with no data, a bar chart, through `listed`, so the entries line up). A
//!   plot too short for a legend inside puts it in a row above (`Still::legend_above`). `tests/legends.rs` checks
//!   every legend's entries match.
//! - **Held curves.** *Hold curves* (H) copies every curve of every plot showing into a gray dashed one behind
//!   them, to compare a change against (`hold_next`); *Clear held* (Shift+H) and Defaults take them off
//!   (`clear_held`).
//!
//! - **The right-click menu** (`plot_menu`, #950 A4; the Python's `plot_export`): Copy data as CSV, Save data as
//!   CSV, Save image as PNG, Hold these curves, Clear held curves. A pick is done the next frame, when the plot keeps
//!   its curves for it; the files go to Downloads (`save_folder`) and the run bar says so (`take_note`). A canvas
//!   whose right-click edits has none (`Still::editing`).
//!
//! The series a plot draws go through `line`, `dashed` and `dots` (a `Curve`) or `line_of` and `dots_of` (points the
//! page worked out), which `Still::show` keeps while it needs them (a legend to place, curves to hold, a CSV): built
//! inside its closure, or just before it (a series built outside any plot waits for the next one shown); a drawing on a plot (an axis, a rail, a grip) goes through `drawn_line` and `drawn_dots`, widened for the
//! Projector but not kept. A page builds no `Line` or `Points` of its own (#950 U3-3).

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;

use eframe::egui::{self, Color32, Id, Pos2, Rect, Ui, Vec2, vec2};
use egui_plot::{
    Axis, AxisHints, Corner, GridInput, GridMark, Legend, Line, LineStyle, MarkerShape, Plot, PlotMemory, PlotPoints,
    PlotResponse, PlotUi, Points,
};
use image::ImageEncoder;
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
    above: bool, // its legend a key row above it, out of a plot too short for one inside (`legend_above`)
    height: f32, // its height asked, and a key row's (`legend_above` takes the row out of the plot's)
    row: f32,
    legend_first: usize, // the corner a legend starts in (`CORNERS`), as the Python's offset puts it
    y_ticks: Option<Vec<f64>>,
    x_prefixed: bool,
    y_prefixed: bool,
    x_names: Option<Vec<String>>, // the x axis ticked by name at 0, 1, 2… (a bar chart's)
    decades: bool,                // its log axes ticked at powers of ten only, labeled 10ⁿ
    menu: bool,                   // the right-click menu (`MenuAction`); off on a canvas whose right-click edits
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
        .show_y(false)
        // pyqtgraph's grid, in the axis' color at the Python's alpha 0.15: each line at its level's share of it
        // (`grid_mark`), not faded by its spacing alone as egui_plot's own would
        .grid_color(ui.visuals().strong_text_color().gamma_multiply(GRID_ALPHA))
        .grid_spacing(GRID_PX as f32..=(GRID_PX + GRID_RANGE_PX) as f32)
        .grid_fade(1.0);
    Still {
        plot,
        id,
        x_label: split_unit(x),
        y_label: split_unit(y),
        logs: (false, false),
        legend: false,
        above: false,
        height,
        row: ui.text_style_height(&egui::TextStyle::Body) + ui.spacing().item_spacing.y,
        legend_first: 0,
        y_ticks: None,
        x_prefixed: true,
        y_prefixed: true,
        x_names: None,
        decades: false,
        menu: true,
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

    /// With its legend a row above it, each series' sample and name, for a plot too short for a legend inside to
    /// clear its data (#950 B9).
    pub fn legend_above(mut self) -> Self {
        self.above = true;
        // the row and the plot together the height asked, so the page's layout stays as it was
        self.plot = self.plot.height((self.height - self.row).max(0.5 * self.height));
        self
    }

    /// With a legend that starts at the top left (the Python's `add_legend(offset=(10, 10))`).
    pub fn legend_top_left(mut self) -> Self {
        self.legend = true;
        self.legend_first = 1;
        self
    }

    /// With a legend that starts at the bottom right (the Python's `add_legend(offset=(-10, -10))`).
    pub fn legend_bottom_right(mut self) -> Self {
        self.legend = true;
        self.legend_first = 2;
        self
    }

    /// With a legend that starts at the bottom left (the Python's `add_legend(offset=(10, -10))`).
    pub fn legend_bottom_left(mut self) -> Self {
        self.legend = true;
        self.legend_first = 3;
        self
    }

    /// Its x axis in its unit as written, with no SI prefix (Rotor stability's speeds read 1000 rpm, as the Python's
    /// do, not 1 krpm).
    pub fn x_unprefixed(mut self) -> Self {
        self.x_prefixed = false;
        self
    }

    /// Its y axis in its unit as written, with no SI prefix (a plane in mm stays in mm, zoomed in or not).
    pub fn y_unprefixed(mut self) -> Self {
        self.y_prefixed = false;
        self
    }

    /// Its y axis ticked at `values` only (the lag's 0, 45, 90, 135, 180°).
    pub fn y_ticks(mut self, values: &[f64]) -> Self {
        self.y_ticks = Some(values.to_vec());
        self
    }

    /// Its x axis ticked at 0, 1, 2… with `names` (a bar chart's bars, as the Python's `setTicks`).
    pub fn x_names(mut self, names: &[String]) -> Self {
        self.x_names = Some(names.to_vec());
        self
    }

    /// Its log axes ticked at each power of ten only (every few over a wide span), labeled 10ⁿ: the Python's
    /// `frf_forces.decades`, where pyqtgraph's own labels crowd.
    pub fn decades(mut self) -> Self {
        self.decades = true;
        self
    }

    /// No right-click menu: a canvas whose right-click is the page's own (the Frame builder's), as the Python's
    /// `plot_export.handles_mouse` leaves such a view out.
    pub fn editing(mut self) -> Self {
        self.menu = false;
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
        // room for a legend that covered data in every corner (`best_corner`): a margin above and below, so a
        // top corner sits clear of it (#950 A11), kept while the plot shows the same series
        let room_id = id.with("legend room");
        let mut room_y = None; // for a page that sets its y range (`bounds_y`): the room, and whether it's on top
        if self.legend
            && let Some((room, _)) = ctx.data(|d| d.get_temp::<(f32, Vec<String>)>(room_id))
        {
            plot = plot.set_margin_fraction(Vec2::new(0.05, room));
            let corner = ctx
                .data(|d| d.get_temp::<usize>(id.with("legend corner")))
                .unwrap_or(self.legend_first);
            room_y = Some((room, corner < 2));
        }
        // pyqtgraph's range where the data give none: 0 to 1 with nothing drawn, ±0.5 about a flat series
        match ctx.data(|d| d.get_temp::<Extent>(id.with("extent"))) {
            Some(Extent::Empty) => {
                // exactly 0 to 1, as pyqtgraph's empty view is: no margin, so its end labels stick out and go
                plot = plot.set_margin_fraction(Vec2::ZERO);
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
        let x = axis_label(&self.x_label, self.logs.0 || !self.x_prefixed, range(0));
        let y = axis_label(&self.y_label, self.logs.1 || !self.y_prefixed, range(1));
        crate::shown::record("axis", &x.0);
        crate::shown::record("axis", &y.0);
        // which ticks are labeled is pyqtgraph's rule, decided by the spacer (egui_plot's own fade and spacing off)
        let mut x_axis = AxisHints::new_x().label(x.0).label_spacing(0.0..=1.0);
        let mut y_axis = AxisHints::new_y()
            .label(y.0)
            .label_spacing(0.0..=1.0)
            .min_thickness(36.0);
        let ticked = self.y_ticks.is_some() || self.x_names.is_some(); // its axes labeled its own way
        if let Some(names) = self.x_names {
            let n = names.len();
            plot = plot.x_grid_spacer(Box::new(move |_| {
                (0..n)
                    .map(|k| GridMark {
                        value: k as f64,
                        step_size: 1.0,
                    })
                    .collect()
            }));
            x_axis = x_axis.formatter(move |m, _| {
                let k = m.value.round();
                if (m.value - k).abs() < 1e-6 && k >= 0.0 {
                    names.get(k as usize).cloned().unwrap_or_default()
                } else {
                    String::new()
                }
            });
        } else if self.logs.0 && self.decades {
            plot = plot.x_grid_spacer(Box::new(decade_spacer));
            x_axis = x_axis.formatter(move |m, r| short_of_the_end(m, r, decade_ticks));
        } else if self.logs.0 {
            let fives = Rc::new(Cell::new(true));
            let decided = fives.clone();
            plot = plot.x_grid_spacer(Box::new(move |i| log_spacer(i, Axis::X, &decided)));
            x_axis = x_axis.formatter(move |m, r| short_of_the_end(m, r, |m, r| log_ticks(m, r, fives.get())));
        } else {
            let (scale, labeled) = (x.1, Rc::new(Cell::new(Labeled::new(Axis::X))));
            let decided = labeled.clone();
            plot = plot.x_grid_spacer(Box::new(move |i| pyqtgraph_ticks(i, Axis::X, scale, &decided)));
            x_axis =
                x_axis.formatter(move |m, r| short_of_the_end(m, r, |m, r| labeled_tick(m, r, scale, labeled.get())));
        }
        if let Some(values) = self.y_ticks {
            let (scale, labeled) = (y.1, Rc::new(Cell::new(Labeled::new(Axis::Y))));
            let decided = labeled.clone();
            plot = plot.y_grid_spacer(Box::new(move |i| fixed(&values, i, &decided)));
            y_axis = y_axis.formatter(move |m, r| labeled_tick(m, r, scale, labeled.get()));
        } else if self.logs.1 && self.decades {
            plot = plot.y_grid_spacer(Box::new(decade_spacer));
            y_axis = y_axis.formatter(decade_ticks);
        } else if self.logs.1 {
            let fives = Rc::new(Cell::new(true));
            let decided = fives.clone();
            plot = plot.y_grid_spacer(Box::new(move |i| log_spacer(i, Axis::Y, &decided)));
            y_axis = y_axis.formatter(move |m, r| log_ticks(m, r, fives.get()));
        } else {
            let (scale, labeled) = (y.1, Rc::new(Cell::new(Labeled::new(Axis::Y))));
            let decided = labeled.clone();
            plot = plot.y_grid_spacer(Box::new(move |i| pyqtgraph_ticks(i, Axis::Y, scale, &decided)));
            y_axis = y_axis.formatter(move |m, r| labeled_tick(m, r, scale, labeled.get()));
        }
        // drawn empty last frame (nothing in it, its view pyqtgraph's bare 0 to 1): the numbers along its axes
        // would only label that, so it shows none, and says it waits (#950 B7, U-6)
        // (x too where its span is the bare 0 to 1; a page may set a time plot's, which keeps its numbers)
        let was_empty = ctx
            .data(|d| d.get_temp::<(bool, bool)>(id.with("empty")))
            .unwrap_or_default();
        if was_empty.0 {
            y_axis = y_axis.formatter(|_, _| String::new());
        }
        if was_empty.0 && was_empty.1 {
            x_axis = x_axis.formatter(|_, _| String::new());
        }
        plot = plot.custom_x_axes(vec![x_axis]).custom_y_axes(vec![y_axis]);
        let corner_id = id.with("legend corner");
        let first = self.legend_first;
        let entries_id = id.with("legend entries");
        // egui_plot lays a bottom corner's legend out bottom up: there, last frame's entries go in first, reversed
        // and empty, so it reads top down in the page's order (an entry is placed where its name first comes)
        let mut lead: Vec<Held> = Vec::new();
        if self.legend {
            let corner = ctx.data(|d| d.get_temp::<usize>(corner_id)).unwrap_or(first);
            if corner >= 2 {
                lead = ctx.data(|d| d.get_temp::<Vec<Held>>(entries_id)).unwrap_or_default();
                lead.reverse();
            }
            // opaque, so its samples (`samples`) cover the dots it draws
            plot = plot.legend(
                Legend::default()
                    .follow_insertion_order(true)
                    .position(CORNERS[corner])
                    .background_alpha(1.0),
            );
        }
        // a menu item picked last frame acts on this frame's curves, kept for it
        let action = ctx.data_mut(|d| d.remove_temp::<MenuAction>(id.with("menu")));
        let holding = HOLDING.get() || action == Some(MenuAction::Hold);
        let keep =
            holding || self.legend || self.above || matches!(action, Some(MenuAction::Copy | MenuAction::SaveCsv));
        let held = ctx
            .data(|d| d.get_temp::<Vec<Held>>(id.with("held")))
            .unwrap_or_default();
        let has_held = !held.is_empty();
        let grey = GREY.get();
        let outer = LEGEND.replace(self.legend || self.above);
        let outer_room = ROOM.replace(room_y);
        let outer_kept = KEPT.replace(keep.then(Vec::new));
        let outer_whole = WHOLE.replace(keep && !((self.legend || self.above) && !holding && action.is_none()));
        let outer_extent = EXTENT.replace(Some([
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ]));
        // the series the page built for this plot before showing it, kept as if built here
        for h in PENDING.with(|p| std::mem::take(&mut *p.borrow_mut())) {
            if self.legend || self.above {
                crate::shown::record("series", &h.name); // a name shows only in a legend
            }
            if h.listed {
                self::listed(&h.name, h.color, h.look);
            } else {
                self::keep(&h.name, &h.points, h.line, h.color, h.look);
            }
        }
        let led = lead.clone(); // (no points: last frame's entries)
        let keys: Option<Vec<Held>> = self
            .above
            .then(|| ctx.data(|d| d.get_temp(entries_id)).unwrap_or_default());
        // in a scope, so its whole rect (the axes too) is known, for a PNG
        let draw = |ui: &mut Ui| {
            ui.scope(|ui| {
                plot.show(ui, move |p| {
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
                })
            })
        };
        // a key row above it stacked with it, even in a row of other things (`legend_above`)
        let shown = match &keys {
            Some(entries) => {
                ui.vertical(|ui| {
                    key_row(ui, entries);
                    draw(ui)
                })
                .inner
            }
            None => draw(ui),
        };
        let (whole, response) = (shown.response.rect, shown.inner);
        // named for a screen reader as the Python's are: "<y> against <x>", or the one axis with a name
        let (y, x) = (&self.y_label.0, &self.x_label.0);
        let name = match (y.is_empty(), x.is_empty()) {
            (false, false) => format!("{y} against {x}"),
            (true, _) => x.clone(),
            (false, true) => y.clone(),
        };
        named(&response.response, &name);
        if self.menu {
            plot_menu(&ctx, &response.response, id, has_held);
        }
        LEGEND.set(outer);
        ROOM.set(outer_room);
        let kept = KEPT.replace(outer_kept).unwrap_or_default();
        WHOLE.set(outer_whole);
        let extent = match EXTENT.replace(outer_extent) {
            Some(e) if e[0] <= e[1] => Extent::Spans(e),
            _ => Extent::Empty,
        };
        ctx.data_mut(|d| d.insert_temp(id.with("extent"), extent));
        // empty: no series of its own, and nothing drawn straight into it either (a bare view's y is exactly 0 to 1,
        // no margin; a line drawn widens it or gives it one)
        let bounds = response.transform.bounds();
        let empty = matches!(extent, Extent::Empty)
            && !self.logs.1
            && !ticked
            && bounds.min()[1] == 0.0
            && bounds.max()[1] == 1.0;
        let bare_x = !self.logs.0 && bounds.min()[0] == 0.0 && bounds.max()[0] == 1.0;
        if (empty, bare_x) != was_empty {
            ctx.data_mut(|d| d.insert_temp(id.with("empty"), (empty, bare_x)));
            ctx.request_repaint_after(std::time::Duration::from_secs_f64(1.0 / 60.0)); // its axes' numbers follow
        }
        if empty {
            crate::shown::record("empty plot", &name);
            let frame = *response.transform.frame();
            ui.painter_at(frame).text(
                frame.center(),
                egui::Align2::CENTER_CENTER,
                EMPTY_NOTE,
                egui::FontId::proportional(13.0 * crate::look::line_scale().max(1.0)),
                ui.visuals().weak_text_color(),
            );
        }
        let held = || {
            ctx.data(|d| d.get_temp::<Vec<Held>>(id.with("held")))
                .unwrap_or_default()
        };
        match action {
            Some(MenuAction::Copy) => {
                ctx.copy_text(csv(&data(&kept), &held(), &self.x_label, &self.y_label, self.logs))
            }
            Some(MenuAction::SaveCsv) => {
                let text = csv(&data(&kept), &held(), &self.x_label, &self.y_label, self.logs);
                saved_note(save(&name, "csv", text.as_bytes()));
            }
            Some(MenuAction::SavePng) => {
                let (rect, ppp, name, wake) = (whole, ctx.pixels_per_point(), name.clone(), ctx.clone());
                let done = egui::ScreenshotCallback::new(move |image| {
                    saved_note(png(&image, rect, ppp).and_then(|b| save(&name, "png", &b)));
                    wake.request_repaint();
                });
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(done));
            }
            _ => {}
        }
        if action == Some(MenuAction::Hold) && kept.is_empty() {
            ctx.request_repaint();
        }
        if holding && !kept.is_empty() {
            ctx.data_mut(|d| {
                let all = d.get_temp_mut_or_default::<Vec<Held>>(id.with("held"));
                all.extend(kept.iter().filter(|k| !k.listed).cloned());
            });
            HELD.with(|h| h.borrow_mut().push(id.with("held")));
        }
        if self.above {
            let mut entries: Vec<Held> = Vec::new();
            for k in kept.iter().filter(|k| !k.name.is_empty()) {
                if !entries.iter().any(|e| e.name == k.name) {
                    entries.push(Held {
                        points: Vec::new(),
                        ..k.clone()
                    });
                }
            }
            let was: Vec<Held> = ctx.data(|d| d.get_temp(entries_id)).unwrap_or_default();
            if was.iter().map(|e| &e.name).ne(entries.iter().map(|e| &e.name)) {
                crate::present::discard_after("a plot's key row follows its series");
            }
            ctx.data_mut(|d| d.insert_temp(entries_id, entries));
        }
        if self.legend {
            let corner = ctx.data(|d| d.get_temp::<usize>(corner_id)).unwrap_or(first);
            samples(ui, &response, id, corner, led.iter().chain(kept.iter()));
            let entries = kept.iter().filter(|k| !k.name.is_empty()).count();
            let widest = kept.iter().map(|k| k.name.chars().count()).max().unwrap_or(0);
            let size = Vec2::new(widest as f32 * 7.0 + 34.0, entries as f32 * 19.0 + 8.0);
            let t = &response.transform;
            let cells = covered_cells(
                t.frame(),
                kept.iter().map(|k| {
                    let screen: Vec<Pos2> = k
                        .points
                        .iter()
                        .map(|p| t.position_from_point(&egui_plot::PlotPoint::new(p[0], p[1])))
                        .collect();
                    (screen, k.line)
                }),
            );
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
            let was = ctx.data(|d| d.get_temp::<usize>(corner_id)).unwrap_or(first);
            let (now, least) = best_corner(&cells, *t.frame(), size, was);
            ctx.data_mut(|d| d.insert_temp(corner_id, now));
            let names: Vec<String> = kept
                .iter()
                .filter(|k| !k.name.is_empty())
                .map(|k| k.name.clone())
                .collect();
            let room_id = id.with("legend room");
            let had = ctx.data(|d| d.get_temp::<(f32, Vec<String>)>(room_id));
            match had {
                Some((_, was_names)) if was_names != names => {
                    ctx.data_mut(|d| d.remove_temp::<(f32, Vec<String>)>(room_id));
                }
                // only where the room clears it: a legend taller than that would just squash the data
                None if least > KEEP && t.frame().height() > 0.0 && size.y / t.frame().height() + 0.05 <= MAX_ROOM => {
                    let room = size.y / t.frame().height() + 0.05;
                    ctx.data_mut(|d| d.insert_temp(room_id, (room, names)));
                    ctx.request_repaint();
                }
                _ => {}
            }
        }
        response
    }
}

/// The y range `range` set on the plot being drawn, as egui_plot's `set_plot_bounds_y`, widened on its legend's side
/// by the room it makes where its legend covered data in every corner (the margin that makes it otherwise is lost on
/// a range the page sets; #950 B9). Every page sets a plot's y range through this.
pub fn bounds_y(p: &mut PlotUi, range: std::ops::RangeInclusive<f64>) {
    let (lo, hi) = (*range.start(), *range.end());
    match ROOM.get() {
        Some((room, top)) if room > 0.0 && room < 1.0 && hi > lo => {
            let more = (hi - lo) * room as f64 / (1.0 - room as f64);
            if top {
                p.set_plot_bounds_y(lo..=hi + more);
            } else {
                p.set_plot_bounds_y(lo - more..=hi);
            }
        }
        _ => p.set_plot_bounds_y(range),
    }
}

/// The series kept, without the legend's named marks (`listed`): what a CSV writes.
fn data(kept: &[Held]) -> Vec<Held> {
    kept.iter().filter(|k| !k.listed).cloned().collect()
}

/// Each legend entry's dot painted over by a sample of its series, a short stroke as it's drawn (solid, dashed,
/// dotted) or its marker (filled or hollow), as pyqtgraph's legend draws them (#950 B9): the entries are egui_plot's
/// widgets just laid out, matched to the plot's series by order; where they don't match one to one, the dots stay.
fn samples<'h>(
    ui: &Ui,
    response: &PlotResponse<impl Sized>,
    id: Id,
    corner: usize,
    series: impl Iterator<Item = &'h Held>,
) {
    // egui_plot's entries: one a name, in the order added, its first series' look
    let mut entries: Vec<&Held> = Vec::new();
    for h in series.filter(|h| !h.name.is_empty()) {
        if !entries.iter().any(|e| e.name == h.name) {
            entries.push(h);
        }
    }
    if entries.is_empty() {
        return;
    }
    let frame = *response.transform.frame();
    let plot_id = response.response.id;
    let layer = ui.layer_id();
    // the legend's entries: clickable widgets inside the plot, one row each, sharing a parent
    let rows: Option<Option<Vec<Rect>>> = ui.ctx().viewport(|v| {
        let mut groups: Vec<(Id, Vec<Rect>)> = Vec::new();
        for w in v.this_pass.widgets.get_layer(layer) {
            if w.id == plot_id || !w.sense.senses_click() || !frame.intersects(w.rect) || w.rect.height() > 40.0 {
                continue;
            }
            match groups.iter_mut().find(|(p, _)| *p == w.parent_id) {
                Some((_, g)) => g.push(w.rect),
                None => groups.push((w.parent_id, vec![w.rect])),
            }
        }
        // (none: egui_plot drew no legend, its series all empty)
        (!groups.is_empty()).then(|| groups.into_iter().map(|(_, g)| g).find(|g| g.len() == entries.len()))
    });
    let Some(rows) = rows else {
        return;
    };
    let Some(rows) = rows else {
        crate::shown::record("legend unmatched", &entries[0].name); // its dots stay (`tests/legends.rs`)
        return;
    };
    let hidden = PlotMemory::load(ui.ctx(), id)
        .map(|m| m.hidden_items)
        .unwrap_or_default();
    let right = matches!(CORNERS[corner], Corner::RightTop | Corner::RightBottom);
    let painter = ui.painter(); // clipped as the legend is (a tall one runs past the frame)
    let bg = ui.visuals().extreme_bg_color;
    for (h, r) in entries.iter().zip(rows) {
        let size = r.height();
        let cx = if right {
            r.right() - size / 2.0
        } else {
            r.left() + size / 2.0
        };
        let icon = Rect::from_center_size(egui::pos2(cx, r.center().y), Vec2::splat(size));
        painter.rect_filled(icon, 0.0, bg);
        let color = if hidden.contains(&egui_plot::ItemId::new(h.name.as_str())) {
            h.color.gamma_multiply(0.25)
        } else {
            h.color
        };
        sample(painter, icon, h.look, color);
    }
}

/// A series' sample in `icon`: a short stroke as it's drawn, or its marker.
fn sample(painter: &egui::Painter, icon: Rect, look: Look, color: Color32) {
    let size = icon.height();
    let (a, b) = (icon.left_center() + Vec2::X, icon.right_center() - Vec2::X);
    match look {
        Look::Line { width, style } => {
            let stroke = egui::Stroke::new(width.max(1.0), color);
            match style {
                LineStyle::Solid => {
                    painter.line_segment([a, b], stroke);
                }
                LineStyle::Dashed { length } => {
                    let gap = length * (std::f32::consts::GOLDEN_RATIO - 1.0);
                    painter.extend(egui::Shape::dashed_line(&[a, b], stroke, length, gap));
                }
                LineStyle::Dotted { spacing } => {
                    painter.extend(egui::Shape::dotted_line(&[a, b], color, spacing, width.max(1.0)));
                }
            }
        }
        Look::Dots { radius, filled, shape } => {
            let r = radius.min(size * 0.4);
            let c = icon.center();
            let stroke = egui::Stroke::new(1.0, color);
            let fill = if filled { color } else { Color32::TRANSPARENT };
            let poly = |points: Vec<Pos2>| egui::Shape::convex_polygon(points, fill, stroke);
            let s3 = 0.5 * 3f32.sqrt();
            // the marker as the plot draws it (#950 A11: OMA's crosses showed as rings)
            match shape {
                MarkerShape::Circle if filled => {
                    painter.circle_filled(c, r, color);
                }
                MarkerShape::Circle => {
                    painter.circle_stroke(c, r, stroke);
                }
                MarkerShape::Square => {
                    painter.add(poly(vec![
                        c + vec2(-r, -r) * std::f32::consts::FRAC_1_SQRT_2,
                        c + vec2(r, -r) * std::f32::consts::FRAC_1_SQRT_2,
                        c + vec2(r, r) * std::f32::consts::FRAC_1_SQRT_2,
                        c + vec2(-r, r) * std::f32::consts::FRAC_1_SQRT_2,
                    ]));
                }
                MarkerShape::Diamond => {
                    painter.add(poly(vec![
                        c + vec2(0.0, -r),
                        c + vec2(r, 0.0),
                        c + vec2(0.0, r),
                        c + vec2(-r, 0.0),
                    ]));
                }
                MarkerShape::Up | MarkerShape::Down | MarkerShape::Left | MarkerShape::Right => {
                    let tri = [vec2(0.0, -r), vec2(r * s3, 0.5 * r), vec2(-r * s3, 0.5 * r)];
                    let turn = |v: Vec2| match shape {
                        MarkerShape::Down => vec2(v.x, -v.y),
                        MarkerShape::Left => vec2(v.y, v.x),
                        MarkerShape::Right => vec2(-v.y, v.x),
                        _ => v,
                    };
                    painter.add(poly(tri.iter().map(|v| c + turn(*v)).collect()));
                }
                MarkerShape::Cross => {
                    let d = r * std::f32::consts::FRAC_1_SQRT_2;
                    painter.line_segment([c + vec2(-d, -d), c + vec2(d, d)], stroke);
                    painter.line_segment([c + vec2(d, -d), c + vec2(-d, d)], stroke);
                }
                MarkerShape::Plus => {
                    painter.line_segment([c + vec2(-r, 0.0), c + vec2(r, 0.0)], stroke);
                    painter.line_segment([c + vec2(0.0, -r), c + vec2(0.0, r)], stroke);
                }
                MarkerShape::Asterisk => {
                    for k in 0..3 {
                        let a = std::f32::consts::FRAC_PI_3 * k as f32;
                        let v = vec2(a.sin(), a.cos()) * r;
                        painter.line_segment([c - v, c + v], stroke);
                    }
                }
            }
        }
    }
}

/// A plot's legend as a row above it (`Still::legend_above`): each series' sample, then its name, wrapping; the row
/// kept while it waits for its series, so the plot doesn't jump.
fn key_row(ui: &mut Ui, entries: &[Held]) {
    ui.horizontal_wrapped(|ui| {
        let h = ui.text_style_height(&egui::TextStyle::Body);
        ui.set_min_height(h);
        let text = ui.visuals().text_color();
        for e in entries {
            // a sample and its name one piece, so they wrap together
            let galley = ui
                .painter()
                .layout_no_wrap(e.name.clone(), egui::TextStyle::Body.resolve(ui.style()), text);
            let icon_w = 1.5 * h;
            let gap = 0.3 * h;
            let (rect, response) = ui.allocate_exact_size(
                Vec2::new(icon_w + gap + galley.size().x, h.max(galley.size().y)),
                egui::Sense::hover(),
            );
            let name = e.name.clone();
            response.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Label, true, &name));
            sample(
                ui.painter(),
                Rect::from_min_size(rect.min, Vec2::new(icon_w, h)),
                e.look,
                e.color,
            );
            ui.painter().galley(
                rect.min + Vec2::new(icon_w + gap, 0.5 * (rect.height() - galley.size().y)),
                galley,
                text,
            );
            ui.add_space(8.0);
        }
    });
}

/// A series drawn, kept while a plot needs it: its name, its points (in plot units: log₁₀ on a log axis), and
/// whether it's a line or markers.
#[derive(Clone, Default)]
struct Held {
    name: String,
    points: Vec<[f64; 2]>,
    line: bool,
    color: Color32,
    look: Look,
    listed: bool, // only a legend entry (a named mark: a change, a guess), no data of its own
}

/// How a series is drawn, for its legend's sample (`samples`): egui_plot's legend draws a dot of its color alone,
/// the same for a solid line and a dashed one (#950 B9).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Look {
    Line {
        width: f32,
        style: LineStyle,
    },
    Dots {
        radius: f32,
        filled: bool,
        shape: MarkerShape,
    },
}

impl Default for Look {
    fn default() -> Self {
        Look::Line {
            width: 1.0,
            style: LineStyle::Solid,
        }
    }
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
    /// The room the plot being drawn makes for its legend where it covered data in every corner (a share of its
    /// height, and whether on top), for a y range the page sets (`bounds_y`).
    static ROOM: Cell<Option<(f32, bool)>> = const { Cell::new(None) };
    /// Whether the plot being drawn shows a legend, so its series' names show.
    static LEGEND: Cell<bool> = const { Cell::new(false) };
    /// The series the plot being drawn has drawn, while it keeps them.
    static KEPT: RefCell<Option<Vec<Held>>> = const { RefCell::new(None) };
    /// Whether this frame's plot keeps its series whole (a Hold, a copy or a save asked of it), not only thinned for
    /// its legend's corner.
    static WHOLE: Cell<bool> = const { Cell::new(false) };
    /// Series built outside any plot, for the next one shown to take (`Still::show`; cleared by `frame_start`).
    static PENDING: RefCell<Vec<Held>> = const { RefCell::new(Vec::new()) };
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
    PENDING.with(|p| p.borrow_mut().clear());
    HOLDING.set(HOLD_NEXT.replace(false));
    GREY.set(grey);
}

fn keep(name: &str, points: &[[f64; 2]], line: bool, color: Color32, look: Look) {
    // whole for a Hold, a copy or a save; for the legend's corner alone, thinned, as a long record kept every frame
    // was copied whole and every segment of it walked (#950 P3-6); built before its plot, whole (its plot's ask unknown)
    let held = |whole: bool| Held {
        name: name.to_string(),
        points: if whole {
            points.to_vec()
        } else {
            thinned(points, LEGEND_POINTS)
        },
        line,
        color,
        look,
        listed: false,
    };
    let Some(mut e) = EXTENT.get() else {
        // built before its plot's `show` (a page building its lines first, then showing them): the next plot takes it
        PENDING.with(|p| p.borrow_mut().push(held(true)));
        return;
    };
    for [x, y] in points {
        e = [e[0].min(*x), e[1].max(*x), e[2].min(*y), e[3].max(*y)];
    }
    EXTENT.set(Some(e));
    KEPT.with(|k| {
        if let Some(kept) = k.borrow_mut().as_mut() {
            kept.push(held(WHOLE.get()));
        }
    });
}

/// How near the right edge of an x axis, as a share of its span, a tick goes unlabeled: its number, centered on it,
/// would run past the plot and be clipped ("10,00" for 10,000; #950 A11).
const END_ROOM: f64 = 0.03;

/// An x tick's label by `label`, or none where it sits within `END_ROOM` of the axis' right edge.
fn short_of_the_end(
    mark: GridMark,
    range: &std::ops::RangeInclusive<f64>,
    label: impl Fn(GridMark, &std::ops::RangeInclusive<f64>) -> String,
) -> String {
    let (lo, hi) = (*range.start(), *range.end());
    if hi > lo && hi - mark.value < END_ROOM * (hi - lo) {
        return String::new();
    }
    label(mark, range)
}

/// "Name (unit)" as its name and unit.
fn split_unit(label: &str) -> (String, Option<String>) {
    if let Some(unit) = label.strip_prefix('(').and_then(|l| l.strip_suffix(')')) {
        return (String::new(), Some(unit.to_string())); // "(m)": units only
    }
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
    // a unit SI prefixes don't apply to stays as written: Jeffcott's small phases read "(m°)" (#950 A11)
    let unprefixable = unit.starts_with('°') || unit == "%" || unit == "dB" || unit == "deg";
    let (scale, prefix) = match range {
        Some([lo, hi]) if !log && !unprefixable => si_scale(lo.abs().max(hi.abs())),
        _ => (1.0, ""),
    };
    if name.is_empty() {
        return (format!("({prefix}{unit})"), scale); // units only, as pyqtgraph writes a label with no text
    }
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

/// A tick's value as the course writes numbers (no float noise at zero), at `scale` (its SI prefix).
fn ticks(mark: GridMark, _: &std::ops::RangeInclusive<f64>, scale: f64) -> String {
    let (value, step) = (mark.value * scale, mark.step_size * scale);
    let v = if value.abs() < 1e-9 * step { 0.0 } else { value };
    // as many figures as the step needs: 1.002 beside 1.004, not 1 beside 1
    let needed = if v != 0.0 && step > 0.0 {
        v.abs().log10().floor() as i64 - step.log10().floor() as i64 + 1 // 1292 on a step of 2: four
    } else {
        0
    };
    number(v, needed.clamp(3, 8) as usize)
}

/// egui_plot's `grid_spacing.min`, the px its `base_step_size` spans: what turns a spacer's input into the axis' px.
const GRID_PX: f64 = 8.0;
/// The grid's alpha (`lesson.plot`'s `showGrid(alpha=0.15)`) and pyqtgraph's share of it for each tick level (major,
/// minor, the finest): 1, ½, ⅓, each scaled by its ticks' spacing up to `GRID_FULL_PX`.
const GRID_ALPHA: f32 = 0.15;
const LEVEL_SHARE: [f64; 3] = [1.0, 0.5, 1.0 / 3.0];
const GRID_FULL_PX: f64 = 20.0;
/// egui_plot sets a grid line's strength from its mark's step alone, from nothing at `GRID_PX` to full this many px
/// further: a mark reports the step that gives its level's share (`grid_mark`).
const GRID_RANGE_PX: f64 = 60.0;
/// A tick label's width as pyqtgraph measures it (`QPainter.boundingRect` in the app's 9 pt Plex): 7.19 px a figure
/// or minus sign, 3.25 px a point, 4.78 px a hyphen.
const TICK_GAP_PX: f64 = 6.0; // the least room between two tick numbers

fn text_px(text: &str) -> f64 {
    text.chars()
        .map(|c| match c {
            '.' => 3.25,
            '-' => 4.78125,
            _ => 7.1875,
        })
        .sum()
}
/// A tick label's height as pyqtgraph measures it: a line's (15.6 px) cut to 0.8.
const LINE_PX: f64 = 12.475;
/// pyqtgraph's `textFillLimits`: with this many labels drawn, a finer level's labels go in only while all of them fill
/// less than this share of the axis.
const FILL_LIMITS: [(usize, f64); 4] = [(0, 0.8), (2, 0.6), (4, 0.4), (6, 0.2)];

/// Which of a linear axis' ticks are labeled, as its spacer decided: the multiples of `step` whose label lies inside
/// the axis (between `lo` and `hi`, `px` a unit; a label's size along it from `axis`).
#[derive(Clone, Copy)]
struct Labeled {
    step: f64,
    axis: Axis,
    lo: f64,
    hi: f64,
    px: f64,
}

impl Labeled {
    fn new(axis: Axis) -> Self {
        Self {
            step: 0.0,
            axis,
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
            px: 1.0,
        }
    }

    /// Whether `v` is one of the labeled steps.
    fn steps_on(&self, v: f64) -> bool {
        self.step > 0.0 && ((v / self.step).round() * self.step - v).abs() < 1e-6 * self.step
    }

    /// Whether the label `text` at `v` lies inside the axis (pyqtgraph draws none that would stick out: an empty
    /// plot's 0 and 1, a time axis' ends).
    fn inside(&self, v: f64, text: &str) -> bool {
        let size = match self.axis {
            Axis::X => text_px(text),
            Axis::Y => LINE_PX,
        };
        (v - self.lo) * self.px >= size / 2.0 && (self.hi - v) * self.px >= size / 2.0
    }
}

/// A grid mark at `value` on tick level `level` whose ticks are `spacing` px apart (pyqtgraph's: the axis' length
/// over the level's own ticks and one), reporting to egui_plot, `px` a unit, the step that draws its line at the
/// level's alpha. (The formatter reads the labeled step from `Labeled`, not the mark's.)
fn grid_mark(value: f64, level: usize, spacing: f64, px: f64) -> GridMark {
    let strength = LEVEL_SHARE[level] * (spacing / GRID_FULL_PX).clamp(0.0, 1.0);
    GridMark {
        value,
        step_size: (GRID_PX + GRID_RANGE_PX * strength) / px,
    }
}

/// A linear axis' ticks as pyqtgraph's `AxisItem` places them (`tick_spacing`): its three levels' grid lines, and
/// its labels: the major ticks', and the minor ones' too while all their labels (at `scale`, the unit's prefix) fit
/// pyqtgraph's limits. Writes what's labeled into `labeled` for the formatter.
fn pyqtgraph_ticks(input: GridInput, axis: Axis, scale: f64, labeled: &Cell<Labeled>) -> Vec<GridMark> {
    let (lo, hi) = input.bounds;
    let dif = hi - lo;
    if !(dif.is_finite() && dif > 0.0 && input.base_step_size > 0.0) {
        return Vec::new();
    }
    let size = dif / input.base_step_size * GRID_PX;
    let px = size / dif;
    // each level's values, less those of the levels above it
    let mut levels: Vec<Vec<f64>> = Vec::new();
    for step in tick_spacing(dif, size) {
        let (first, last) = ((lo / step).ceil() as i64, (hi / step).floor() as i64);
        let above = |v: f64| levels.iter().flatten().any(|u| (u - v).abs() < 1e-9 * step);
        let own: Vec<f64> = (first..=last).map(|k| k as f64 * step).filter(|v| !above(*v)).collect();
        levels.push(own);
    }
    let steps = tick_spacing(dif, size);
    let label = |v: f64, step: f64| {
        ticks(
            GridMark {
                value: v,
                step_size: step,
            },
            &(lo..=hi),
            scale,
        )
    };
    let room = |v: f64, step: f64| match axis {
        Axis::X => text_px(&label(v, step)),
        Axis::Y => LINE_PX,
    };
    let mut decided = Labeled {
        step: steps[0],
        axis,
        lo,
        hi,
        px,
    };
    if let (Some(majors), Some(minors)) = (levels.first(), levels.get(1)) {
        // the space every label takes counts, but only those drawn count as drawn
        let filled: f64 = majors.iter().map(|v| room(*v, steps[0])).sum::<f64>()
            + minors.iter().map(|v| room(*v, steps[1])).sum::<f64>();
        let drawn = majors
            .iter()
            .filter(|v| decided.inside(**v, &label(**v, steps[0])))
            .count();
        let crowded = FILL_LIMITS
            .iter()
            .any(|(least, limit)| drawn >= *least && filled / size >= *limit);
        if !crowded && !minors.is_empty() {
            decided.step = steps[1];
        }
    }
    // on a plot too small for even its major numbers, every other one, and so on, until they clear each other
    // ("-40-20 0 20 40" on a small plane; #950 A11)
    for _ in 0..4 {
        let step = decided.step;
        if step.is_nan() || step <= 0.0 {
            break;
        }
        let widest = ((lo / step).ceil() as i64..=(hi / step).floor() as i64)
            .map(|k| room(k as f64 * step, step))
            .fold(0.0, f64::max);
        if step * px >= widest + TICK_GAP_PX {
            break;
        }
        decided.step = 2.0 * step;
    }
    labeled.set(decided);
    levels
        .iter()
        .enumerate()
        .flat_map(|(level, values)| {
            let spacing = size / (values.len() + 1) as f64;
            values.iter().map(move |v| grid_mark(*v, level, spacing, px))
        })
        .collect()
}

/// pyqtgraph's `AxisItem.tickSpacing` for a span `dif` over `size` px: its major step, the largest 1, 2 or 5 a decade
/// under the span over max(2.25, 2.25 √(px/300)); a minor one and a finer one, each at least 2 px apart. Its power
/// of ten is found from the float's binary exponent as pyqtgraph's is (which can land a decade low, and then steps by
/// 10).
fn tick_spacing(dif: f64, size: f64) -> Vec<f64> {
    let intervals = (2.25 * (size / 300.0).sqrt()).max(2.25);
    let most = dif / intervals;
    let exp2 = most.log2().floor() + 1.0; // frexp's exponent: most = m 2^exp2, m in [0.5, 1)
    let mut unit = 10f64.powf(((exp2 - 1.0) / std::f64::consts::LOG2_10).floor() - 1.0);
    let factor = if 100.0 * unit <= most {
        unit *= 10.0;
        10.0
    } else {
        [50.0, 20.0, 10.0]
            .into_iter()
            .find(|f| f * unit <= most)
            .unwrap_or(10.0)
    };
    let least = 2.0 * dif / size;
    let first_fit = |trials: &[f64]| {
        trials
            .iter()
            .map(|f| f * unit)
            .find(|m| *m >= least)
            .unwrap_or(trials[trials.len() - 1] * unit)
    };
    let minor = first_fit(if factor == 10.0 {
        &[5.0, 10.0]
    } else {
        &[10.0, 20.0, 50.0]
    });
    let trials: &[f64] = match factor as i64 {
        10 => &[1.0, 2.0, 5.0, 10.0],
        20 => &[2.0, 5.0, 10.0, 20.0],
        _ => &[5.0, 10.0, 50.0],
    };
    let finest = trials
        .iter()
        .map(|f| f * unit)
        .find(|m| *m >= least || (*m - minor).abs() < 1e-12 * minor)
        .unwrap_or(minor);
    let mut steps = vec![factor * unit, minor];
    if finest < minor * (1.0 - 1e-9) {
        steps.push(finest);
    }
    steps
}

/// A tick's label at `labeled`'s step, or none for a tick between them or whose label would stick out.
fn labeled_tick(mark: GridMark, range: &std::ops::RangeInclusive<f64>, scale: f64, labeled: Labeled) -> String {
    if !labeled.steps_on(mark.value) {
        return String::new();
    }
    let text = ticks(
        GridMark {
            value: mark.value,
            step_size: labeled.step,
        },
        range,
        scale,
    );
    if !labeled.inside(mark.value, &text) {
        return String::new();
    }
    text
}

/// Marks at `values` only, all labeled, their grid lines a major level's.
fn fixed(values: &[f64], input: GridInput, labeled: &Cell<Labeled>) -> Vec<GridMark> {
    let step = values
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(f64::INFINITY, f64::min);
    let step = if step.is_finite() { step } else { 1.0 };
    let px = GRID_PX / input.base_step_size.max(1e-300);
    labeled.set(Labeled {
        step,
        ..Labeled::new(Axis::Y)
    });
    values.iter().map(|&value| grid_mark(value, 0, step * px, px)).collect()
}

/// The least room between a log axis' 2 and 5 labels (and 5 and 10, 0.3 decades): px across, px up.
const LOG_LABEL_PX: [f64; 2] = [30.0, 16.0];

/// A log axis' marks (in log₁₀ units): each decade's 1 strongest, its 2 and 5 next (labeled where a decade has the
/// room, `LOG_LABEL_PX`, written into `fives` for the formatter), the rest faint.
fn log_spacer(input: GridInput, axis: Axis, fives: &Cell<bool>) -> Vec<GridMark> {
    let (lo, hi) = input.bounds;
    if !(lo.is_finite() && hi.is_finite()) || hi - lo > 40.0 || input.base_step_size <= 0.0 {
        return Vec::new();
    }
    let px = GRID_PX / input.base_step_size;
    fives.set(0.3 * px >= LOG_LABEL_PX[if axis == Axis::X { 0 } else { 1 }]);
    let mut marks = Vec::new();
    for decade in (lo.floor() as i64)..=(hi.ceil() as i64) {
        for k in 1..=9 {
            let value = decade as f64 + (k as f64).log10();
            if value < lo || value > hi {
                continue;
            }
            let (level, spacing) = match k {
                1 => (0, 1.0),
                2 | 5 => (1, 0.3),
                _ => (2, 0.1),
            };
            marks.push(grid_mark(value, level, spacing * px, px));
        }
    }
    marks
}

fn log_ticks(mark: GridMark, range: &std::ops::RangeInclusive<f64>, fives: bool) -> String {
    let v = 10f64.powf(mark.value);
    // only the decades, and their 2s and 5s where there's room
    let decade = mark.value.floor();
    let lead = v / 10f64.powf(decade);
    let labeled: &[f64] = if fives { &[1.0, 2.0, 5.0] } else { &[1.0] };
    if !labeled.iter().any(|l| (lead - l).abs() < 1e-6) {
        return String::new();
    }
    // an axis reaching below 10⁻⁴ writes all its numbers under 0.01 as a×10ⁿ, not "0.00005" above "5×10⁻⁶"
    // (#950 A11)
    if *range.start() < -4.0 && v < 0.0099 {
        let e = decade as i64;
        let digits: String = e
            .to_string()
            .chars()
            .map(|c| match c {
                '-' => '⁻',
                d => ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'][d.to_digit(10).unwrap_or(0) as usize],
            })
            .collect();
        return format!("{}×10{digits}", lead.round());
    }
    number(v, 3)
}

/// A log axis' marks at its powers of ten only, every `step` of them for about six (`frf_forces.decades`).
fn decade_spacer(input: GridInput) -> Vec<GridMark> {
    let (lo, hi) = input.bounds;
    if !(lo.is_finite() && hi.is_finite()) || hi - lo > 400.0 || input.base_step_size <= 0.0 {
        return Vec::new();
    }
    // inside the bounds only: egui_plot paints a mark's label outside them too, over whatever is there
    let (first, last) = (lo.ceil() as i64, hi.floor() as i64);
    let step = ((last - first) / 6).max(1);
    let px = GRID_PX / input.base_step_size;
    (first..=last)
        .filter(|e| (e - first) % step == 0)
        .map(|e| grid_mark(e as f64, 0, step as f64 * px, px))
        .collect()
}

/// 10ⁿ at a power of ten.
fn decade_ticks(mark: GridMark, _: &std::ops::RangeInclusive<f64>) -> String {
    let e = mark.value.round();
    if (mark.value - e).abs() > 1e-6 {
        return String::new();
    }
    let digits: String = (e as i64)
        .to_string()
        .chars()
        .map(|c| match c {
            '-' => '⁻',
            d => ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'][d.to_digit(10).unwrap_or(0) as usize],
        })
        .collect();
    format!("10{digits}")
}

const CORNERS: [Corner; 4] = [
    Corner::RightTop,
    Corner::LeftTop,
    Corner::RightBottom,
    Corner::LeftBottom,
];
const CELL: f32 = 4.0; // px a side
const KEEP: usize = 2; // cells a legend may cover before it looks for a better corner
const MAX_ROOM: f32 = 0.5; // the most of a plot's height a legend's room takes, either side

/// The 4 px cells the series cover on screen inside `frame` (where a legend can go): their points, and the lines
/// between a line's points, clipped to it. A plot whose bounds just jumped draws its data far outside for a frame:
/// unclipped, each of those lines filled 10 000 cells.
fn covered_cells(
    frame: &Rect,
    series: impl Iterator<Item = (Vec<Pos2>, bool)>,
) -> std::collections::HashSet<(i32, i32)> {
    let mut cells = std::collections::HashSet::new();
    let cell = |p: Pos2| ((p.x / CELL).floor() as i32, (p.y / CELL).floor() as i32);
    for (points, line) in series {
        for p in points.iter().filter(|p| frame.contains(**p)) {
            cells.insert(cell(*p));
        }
        if line {
            for w in points.windows(2) {
                let Some((a, b)) = clipped(w[0], w[1], frame) else {
                    continue;
                };
                let n = ((b - a).length() / (CELL * 0.5)).ceil().min(10_000.0) as usize;
                for i in 1..n {
                    cells.insert(cell(a + (b - a) * (i as f32 / n as f32)));
                }
            }
        }
    }
    cells
}

/// The part of the segment a–b inside `rect` (Liang–Barsky), if any.
fn clipped(a: Pos2, b: Pos2, rect: &Rect) -> Option<(Pos2, Pos2)> {
    if !(a.x.is_finite() && a.y.is_finite() && b.x.is_finite() && b.y.is_finite()) {
        return None;
    }
    let d = b - a;
    let (mut t0, mut t1) = (0.0f32, 1.0f32);
    for (p, q) in [
        (-d.x, a.x - rect.left()),
        (d.x, rect.right() - a.x),
        (-d.y, a.y - rect.top()),
        (d.y, rect.bottom() - a.y),
    ] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                t0 = t0.max(r);
            } else {
                t1 = t1.min(r);
            }
        }
    }
    (t0 <= t1).then(|| (a + d * t0, a + d * t1))
}

/// The legend's corner: `was` while it covers at most `KEEP` cells, else the one covering fewest (ties: `was`,
/// then the corners' order); and the fewest cells a corner covers.
fn best_corner(cells: &std::collections::HashSet<(i32, i32)>, frame: Rect, size: Vec2, was: usize) -> (usize, usize) {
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
    let least = *counts.iter().min().unwrap();
    if counts[was] <= KEEP || counts[was] == least {
        return (was, least);
    }
    (counts.iter().position(|&c| c == least).unwrap(), least)
}

/// A curve's stretches between NaNs, each a line of its own (egui_plot joins across a gap).
pub fn pieces(c: &Curve) -> Vec<Curve> {
    let mut out = Vec::new();
    let mut piece = Curve::empty();
    for (x, y) in c.x.iter().zip(&c.y) {
        if x.is_finite() && y.is_finite() {
            piece.x.push(*x);
            piece.y.push(*y);
        } else if !piece.is_empty() {
            out.push(std::mem::take(&mut piece));
        }
    }
    if !piece.is_empty() {
        out.push(piece);
    }
    out
}

/// A curve with NaN gaps drawn as its stretches (`pieces`), each a line of its own, named once for the legend
/// (#950 A11: one `line` joined the Rotor builder's Campbell branches straight across their gaps).
pub fn broken(
    p: &mut egui_plot::PlotUi,
    name: &str,
    c: &Curve,
    color: Color32,
    width: f32,
    logs: (bool, bool),
    dash: bool,
) {
    let mut parts = pieces(c);
    if parts.is_empty() {
        parts.push(Curve::empty()); // its name still in the legend
    }
    for (i, piece) in parts.iter().enumerate() {
        let n = if i == 0 { name } else { "" };
        p.line(if dash {
            dashed(n, piece, color, width, logs)
        } else {
            line(n, piece, color, width, logs)
        });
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

/// What an empty plot says in its middle (#950 B7, U-6), as its run waits for Start.
pub const EMPTY_NOTE: &str = "Nothing yet";

/// The most points a line is drawn with (#950 B6): a longer one is thinned (`decimated`) to about this, more than
/// a plot at 1280 px has pixels across (a few to a pixel), so the line looks the same and costs a fraction to draw.
pub const MOST_POINTS: usize = 8192;

/// `pts` thinned to at most `most`, in order: split into runs, and each run's points at its least and greatest x and
/// y kept (the first and last too). A peak, a spike and the turn of an orbit stay, as plain every-kth thinning
/// would lose them, and x need not rise (a phase plane, an orbit) for it to keep the shape.
pub fn decimated(pts: Vec<[f64; 2]>, most: usize) -> Vec<[f64; 2]> {
    if pts.len() <= most || most < 8 {
        return pts;
    }
    thinned(&pts, most)
}

/// The most points of a series kept to place its plot's legend: its 4 px cells, a few to each across a wide plot.
const LEGEND_POINTS: usize = 2048;

/// `decimated` from a borrowed series: copied as it is if it's no longer than `most`.
fn thinned(pts: &[[f64; 2]], most: usize) -> Vec<[f64; 2]> {
    if pts.len() <= most || most < 8 {
        return pts.to_vec();
    }
    let runs = (most - 2) / 4;
    let size = pts.len().div_ceil(runs);
    let mut out = Vec::with_capacity(most);
    out.push(pts[0]);
    for (r, run) in pts.chunks(size).enumerate() {
        let at = |key: fn(&[f64; 2]) -> f64, least: bool| {
            let pick = run.iter().enumerate().map(|(i, p)| (i, key(p)));
            let best = if least {
                pick.min_by(|a, b| a.1.total_cmp(&b.1))
            } else {
                pick.max_by(|a, b| a.1.total_cmp(&b.1))
            };
            best.map_or(0, |b| b.0)
        };
        let mut keep = [
            at(|p| p[0], true),
            at(|p| p[0], false),
            at(|p| p[1], true),
            at(|p| p[1], false),
        ];
        keep.sort_unstable();
        let mut last = usize::MAX;
        for i in keep {
            if i != last && !(r == 0 && i == 0) {
                out.push(run[i]);
            }
            last = i;
        }
    }
    let end = *pts.last().expect("more than most");
    if out.last() != Some(&end) {
        out.push(end);
    }
    out
}

pub fn line(name: &str, c: &Curve, color: Color32, width: f32, logs: (bool, bool)) -> Line<'static> {
    line_of(name, points(c, logs.0, logs.1), color, width)
}

pub fn dashed(name: &str, c: &Curve, color: Color32, width: f32, logs: (bool, bool)) -> Line<'static> {
    line(name, c, color, width, logs).styled(LineStyle::Dashed { length: 6.0 })
}

/// A line's style, set as egui_plot's `style` is, and given to its legend's sample (`samples`): every series and named
/// mark on a plot with a legend is styled through this, not `style`.
pub trait Styled: Sized {
    fn styled(self, style: LineStyle) -> Self;
}

impl Styled for Line<'_> {
    fn styled(self, style: LineStyle) -> Self {
        restyle(egui_plot::PlotItem::name(&self), style);
        self.style(style)
    }
}

impl Styled for egui_plot::VLine {
    fn styled(self, style: LineStyle) -> Self {
        let (name, color) = (egui_plot::PlotItem::name(&self), egui_plot::PlotItem::color(&self));
        listed(name, color, mark_look(style));
        self.style(style)
    }
}

impl Styled for egui_plot::HLine {
    fn styled(self, style: LineStyle) -> Self {
        let (name, color) = (egui_plot::PlotItem::name(&self), egui_plot::PlotItem::color(&self));
        listed(name, color, mark_look(style));
        self.style(style)
    }
}

/// Points drawn with `shape`, their legend's sample drawn the same (`.shape` leaves the legend's sample a dot).
pub trait Marked: Sized {
    fn marked(self, shape: MarkerShape) -> Self;
}

impl Marked for Points<'_> {
    fn marked(self, shape: MarkerShape) -> Self {
        reshape(egui_plot::PlotItem::name(&self), shape);
        self.shape(shape)
    }
}

/// The last series kept under `name` marked with `shape` (its legend's sample).
fn reshape(name: &str, shape: MarkerShape) {
    if name.is_empty() {
        return;
    }
    let set = |all: &mut Vec<Held>| {
        if let Some(h) = all.iter_mut().rev().find(|h| h.name == name)
            && let Look::Dots { radius, filled, .. } = h.look
        {
            h.look = Look::Dots { radius, filled, shape };
        }
    };
    if EXTENT.get().is_none() {
        PENDING.with(|p| set(&mut p.borrow_mut()));
    } else {
        KEPT.with(|k| {
            if let Some(kept) = k.borrow_mut().as_mut() {
                set(kept);
            }
        });
    }
}

fn mark_look(style: LineStyle) -> Look {
    Look::Line {
        width: crate::look::line_scale(),
        style,
    }
}

/// The last series kept under `name` drawn in `style` (its legend's sample).
fn restyle(name: &str, style: LineStyle) {
    if name.is_empty() {
        return;
    }
    let set = |all: &mut Vec<Held>| {
        if let Some(h) = all.iter_mut().rev().find(|h| h.name == name)
            && let Look::Line { width, .. } = h.look
        {
            h.look = Look::Line { width, style };
        }
    };
    if EXTENT.get().is_none() {
        PENDING.with(|p| set(&mut p.borrow_mut()));
    } else {
        KEPT.with(|k| {
            if let Some(kept) = k.borrow_mut().as_mut() {
                set(kept);
            }
        });
    }
}

/// A legend entry with no data of its own (a named mark: a vertical line, a bar chart), in the order it's added to
/// the plot, so the legend's samples (`samples`) line up with egui_plot's entries.
pub fn listed(name: &str, color: Color32, look: Look) {
    if name.is_empty() {
        return;
    }
    let held = Held {
        name: name.to_string(),
        color,
        look,
        line: matches!(look, Look::Line { .. }),
        listed: true,
        ..Held::default()
    };
    if EXTENT.get().is_none() {
        PENDING.with(|p| p.borrow_mut().push(held));
    } else {
        KEPT.with(|k| {
            if let Some(kept) = k.borrow_mut().as_mut() {
                kept.push(held);
            }
        });
    }
}

pub fn dots(name: &str, c: &Curve, color: Color32, radius: f32, filled: bool, logs: (bool, bool)) -> Points<'static> {
    dots_of(name, points(c, logs.0, logs.1), color, radius, filled)
}

/// A data series from points the page worked out itself (already on the plot's axes, log₁₀ where they're log): kept
/// as `line`'s are, for the legend's corner, *Hold*, the menu's CSV and the plot's extent, thinned past
/// `MOST_POINTS`, and widened for the Projector (#950 U3-3).
pub fn line_of(name: &str, pts: Vec<[f64; 2]>, color: Color32, width: f32) -> Line<'static> {
    if LEGEND.get() {
        crate::shown::record("series", name); // a name shows only in a legend
    }
    let width = width * crate::look::line_scale();
    let look = Look::Line {
        width,
        style: LineStyle::Solid,
    };
    keep(name, &pts, true, color, look); // every point: a held curve and a CSV keep the data whole
    Line::new(name.to_string(), shown(name, decimated(pts, MOST_POINTS)))
        .color(color)
        .width(width)
        .allow_hover(false)
}

/// Data marks from points the page worked out itself, kept as `dots`' are (`line_of`).
pub fn dots_of(name: &str, pts: Vec<[f64; 2]>, color: Color32, radius: f32, filled: bool) -> Points<'static> {
    if LEGEND.get() {
        crate::shown::record("series", name); // a name shows only in a legend
    }
    let radius = radius * crate::look::marker_scale();
    keep(
        name,
        &pts,
        false,
        color,
        Look::Dots {
            radius,
            filled,
            shape: MarkerShape::Circle,
        },
    );
    Points::new(name.to_string(), shown(name, pts))
        .color(color)
        .radius(radius)
        .filled(filled)
        .allow_hover(false)
}

/// A line that's part of a drawing on a plot (an axis, a grid, a rail, a body), not data: widened for the
/// Projector, but kept out of the CSV and *Hold* (#950 U3-3).
pub fn drawn_line(pts: impl Into<PlotPoints<'static>>, color: Color32, width: f32) -> Line<'static> {
    Line::new("", pts.into())
        .color(color)
        .width(width * crate::look::line_scale())
        .allow_hover(false)
}

/// Marks that are part of a drawing on a plot (a grip, a node, a tip), not data: sized for the Projector only.
pub fn drawn_dots(pts: impl Into<PlotPoints<'static>>, color: Color32, radius: f32, filled: bool) -> Points<'static> {
    Points::new("", pts.into())
        .color(color)
        .radius(radius * crate::look::marker_scale())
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

/// The scrub's diamond, at the top of its line at time `s`, to take it by, as the Python's `Scrub`: painted over the
/// plot, not a point in it, which would widen its range.
pub fn scrub_diamond(ui: &egui::Ui, transform: &egui_plot::PlotTransform, s: f64, color: Color32) {
    let frame = transform.frame();
    let x = transform.position_from_point_x(s);
    if !(frame.left() - 0.5..=frame.right() + 0.5).contains(&x) {
        // (half a px of play: a scrub at the end, paused or tripped, sits on the frame's edge)
        return;
    }
    let (y, r) = (frame.top() + 7.0, 6.0);
    ui.painter().add(egui::Shape::convex_polygon(
        vec![
            egui::pos2(x, y - r),
            egui::pos2(x + r, y),
            egui::pos2(x, y + r),
            egui::pos2(x - r, y),
        ],
        color,
        egui::Stroke::NONE,
    ));
}

/// A plot's name read by a screen reader (it has no text of its own to read).
pub fn named(response: &egui::Response, name: &str) {
    let name = name.to_string();
    response.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Image, true, &name));
}

/// What a plot's right-click menu asks of it (#950 A4, the Python's `plot_export.menu`), done the frame after it's
/// picked, when the plot keeps its curves for it.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum MenuAction {
    #[default]
    Copy,
    SaveCsv,
    SavePng,
    Hold,
}

/// The menu: Copy data as CSV, Save data as CSV, Save image as PNG, Hold these curves and Clear held curves.
fn plot_menu(ctx: &egui::Context, response: &egui::Response, id: Id, has_held: bool) {
    let ask = |a: MenuAction| {
        ctx.data_mut(|d| d.insert_temp(id.with("menu"), a));
        ctx.request_repaint();
    };
    response.context_menu(|ui| {
        for (text, action) in [
            ("Copy data as CSV", MenuAction::Copy),
            ("Save data as CSV", MenuAction::SaveCsv),
            ("Save image as PNG", MenuAction::SavePng),
            ("Hold these curves", MenuAction::Hold),
        ] {
            if ui.button(text).clicked() {
                ask(action);
                ui.close();
            }
        }
        if ui
            .add_enabled(has_held, egui::Button::new("Clear held curves"))
            .clicked()
        {
            ctx.data_mut(|d| d.remove::<Vec<Held>>(id.with("held")));
            HELD.with(|h| h.borrow_mut().retain(|&k| k != id.with("held")));
            ui.close();
        }
        ui.weak(format!("Files are saved in {}", save_folder().display()));
    });
}

/// The part of `image` (the whole window, in physical pixels) under `rect` (points), as PNG bytes.
fn png(image: &egui::ColorImage, rect: Rect, pixels_per_point: f32) -> Result<Vec<u8>, String> {
    let part = image.region(&rect, Some(pixels_per_point));
    let [w, h] = part.resolution();
    let rgba: Vec<u8> = part.pixels().iter().flat_map(|c| c.to_array()).collect();
    let mut bytes = Vec::new();
    image::codecs::png::PngEncoder::new(&mut bytes)
        .write_image(&rgba, w as u32, h as u32, image::ExtendedColorType::Rgba8)
        .map_err(|e| e.to_string())?;
    Ok(bytes)
}

/// The plot's curves as CSV, the Python's (`plot_export.csv_text`): an x and a y column for each, named after the
/// axes and the curve, as long as the longest, the rest blank; held curves last, "held: …". On a log axis the
/// values are the data's, not their log₁₀.
fn csv(
    kept: &[Held],
    held: &[Held],
    x: &(String, Option<String>),
    y: &(String, Option<String>),
    logs: (bool, bool),
) -> String {
    let axis = |(name, unit): &(String, Option<String>), fallback: &str| match (name.is_empty(), unit) {
        (false, Some(u)) => format!("{name} ({u})"),
        (false, None) => name.clone(),
        (true, Some(u)) => format!("({u})"),
        (true, None) => fallback.to_string(),
    };
    let (xn, yn) = (axis(x, "x"), axis(y, "y"));
    let mut columns: Vec<(String, String, Vec<[f64; 2]>)> = Vec::new();
    for (k, c) in kept.iter().enumerate() {
        let name = if c.name.is_empty() {
            format!("curve {}", k + 1)
        } else {
            c.name.clone()
        };
        columns.push((xn.clone(), format!("{yn}, {name}"), c.points.clone()));
    }
    for (k, c) in held.iter().enumerate() {
        let name = if c.name.is_empty() {
            format!("curve {}", k + 1)
        } else {
            c.name.clone()
        };
        columns.push((xn.clone(), format!("{yn}, held: {name}"), c.points.clone()));
    }
    let unlog = |v: f64, log: bool| if log { 10f64.powf(v) } else { v };
    for c in &mut columns {
        c.2.retain(|p| p[0].is_finite() && p[1].is_finite());
        for p in &mut c.2 {
            *p = [unlog(p[0], logs.0), unlog(p[1], logs.1)];
        }
    }
    let quote = |s: &str| {
        if s.contains([',', '"', '\n']) {
            format!("\"{}\"", s.replace('"', "\"\""))
        } else {
            s.to_string()
        }
    };
    let mut out: Vec<String> = vec![
        columns
            .iter()
            .flat_map(|(x, y, _)| [quote(x), quote(y)])
            .collect::<Vec<_>>()
            .join(","),
    ];
    let rows = columns.iter().map(|c| c.2.len()).max().unwrap_or(0);
    for r in 0..rows {
        let cells: Vec<String> = columns
            .iter()
            .flat_map(|c| match c.2.get(r) {
                Some(p) => [g10(p[0]), g10(p[1])],
                None => [String::new(), String::new()],
            })
            .collect();
        out.push(cells.join(","));
    }
    out.join("\n") + "\n"
}

/// `v` as C's `%.10g` (Python's `f"{v:.10g}"`, which the Python's CSV writes): 10 significant figures, trailing
/// zeros dropped, an exponent below 1e-4 or from 1e10.
fn g10(v: f64) -> String {
    if v == 0.0 {
        return "0".to_string();
    }
    let e = format!("{v:.9e}");
    let (mantissa, exp) = e.split_once('e').expect("an exponent");
    let exp: i32 = exp.parse().expect("an integer");
    let trim = |s: String| {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    };
    if (-4..10).contains(&exp) {
        trim(format!("{v:.*}", (9 - exp) as usize))
    } else {
        format!(
            "{}e{}{:02}",
            trim(mantissa.to_string()),
            if exp < 0 { '-' } else { '+' },
            exp.abs()
        )
    }
}

/// Where a plot's files go: the reader's Downloads folder, or their home folder without one.
pub fn save_folder() -> PathBuf {
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let downloads = home.join("Downloads");
    if downloads.is_dir() { downloads } else { home }
}

/// `bytes` written to a new file in `save_folder`, named after the plot ("<name>.<ext>", or "<name> 2.<ext>"…).
fn save(name: &str, ext: &str, bytes: &[u8]) -> Result<PathBuf, String> {
    save_in(&save_folder(), name, ext, bytes)
}

fn save_in(folder: &std::path::Path, name: &str, ext: &str, bytes: &[u8]) -> Result<PathBuf, String> {
    let stem: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || " -_.()".contains(c) {
                c
            } else {
                '_'
            }
        })
        .take(60)
        .collect();
    let stem = if stem.trim().is_empty() {
        "plot".to_string()
    } else {
        stem.trim().to_string()
    };
    let path = (1..1000)
        .map(|n| {
            folder.join(if n == 1 {
                format!("{stem}.{ext}")
            } else {
                format!("{stem} {n}.{ext}")
            })
        })
        .find(|p| !p.exists())
        .ok_or("too many files of that name")?;
    std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

/// What the last save did, until the run bar takes it (`take_note`): a PNG is saved when its screenshot comes,
/// from eframe's paint, so not inside a frame.
static SAVED: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

fn saved_note(saved: Result<PathBuf, String>) {
    let note = match saved {
        Ok(p) => {
            let (file, folder) = (p.file_name(), p.parent().and_then(|f| f.file_name()));
            let name = |n: Option<&std::ffi::OsStr>| n.map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            format!("Saved {} in {}", name(file), name(folder))
        }
        Err(why) => format!("Not saved: {why}"),
    };
    *SAVED.lock().unwrap_or_else(|e| e.into_inner()) = Some(note);
}

/// The note of a plot's file saved since last asked, for the run bar.
pub fn take_note() -> Option<String> {
    SAVED.lock().unwrap_or_else(|e| e.into_inner()).take()
}

/// The y axis: `y` where there's a range, egui_plot's own fit of the data where there isn't. A set range turns
/// egui_plot's y auto-bounds off in its memory, and nothing turns them back on, so a plot that sets one only some
/// frames would keep its last range for good (#950 A2: the Simulation strip stayed at its rest span once the
/// motion grew). Call it after `set_plot_bounds_x`: the x axis stays as that set it.
pub fn y_range(p: &mut PlotUi, y: Option<(f64, f64)>) {
    match y {
        Some((lo, hi)) => bounds_y(p, lo..=hi),
        None => p.set_auto_bounds(egui::Vec2b::new(false, true)),
    }
}

/// The y axis held where it was last frame, after `set_plot_bounds_x`.
pub fn y_frozen(p: &mut PlotUi) {
    p.set_auto_bounds(egui::Vec2b::new(false, false));
}

/// One axis following its data's span with `HEADROOM` round it, but moved only when the data passes the range or
/// shrinks to under `SHRINK` of it: the Python's `plots.SteadyRange` (an axis refitted every frame jitters).
#[derive(Clone, Copy, Debug, Default)]
pub struct SteadyRange {
    pub shown: Option<(f64, f64)>,
}

impl SteadyRange {
    pub const HEADROOM: f64 = 1.15;
    pub const SHRINK: f64 = 0.5;

    /// The data now spans lo to hi; the range shown after it.
    pub fn fit(&mut self, lo: f64, hi: f64) -> Option<(f64, f64)> {
        if lo.is_finite() && hi.is_finite() && hi - lo > 0.0 {
            let inside = self
                .shown
                .is_some_and(|(a, b)| a <= lo && hi <= b && hi - lo >= Self::SHRINK * (b - a));
            if !inside {
                let (mid, half) = ((lo + hi) / 2.0, (hi - lo) / 2.0 * Self::HEADROOM);
                self.shown = Some((mid - half, mid + half));
            }
        }
        self.shown
    }

    /// Fit afresh at the next `fit`.
    pub fn reset(&mut self) {
        self.shown = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_numbers_read_as_pythons_10g() {
        let cases = [
            (0.0, "0"),
            (0.1, "0.1"),
            (3.0, "3"),
            (1.0 / 3.0, "0.3333333333"),
            (-2.5e-5, "-2.5e-05"),
            (1e-7, "1e-07"),
            (123456789012.0, "1.23456789e+11"),
            (9999999999.0, "9999999999"),
            (0.0001, "0.0001"),
        ];
        for (v, want) in cases {
            assert_eq!(g10(v), want, "{v}");
        }
    }

    #[test]
    fn the_csv_has_an_x_and_a_y_column_a_curve_and_held_ones_last() {
        let curve = |name: &str, points: Vec<[f64; 2]>| Held {
            name: name.into(),
            points,
            line: true,
            color: Color32::RED,
            ..Held::default()
        };
        let kept = [
            curve("x₁", vec![[0.0, 1.0], [1.0, 2.0]]),
            curve("", vec![[0.0, f64::NAN], [0.5, 3.0], [1.0, 4.0]]),
        ];
        let held = [curve("x₁", vec![[0.0, 0.0]])];
        let x = ("Frequency".to_string(), Some("Hz".to_string()));
        let y = ("Receptance".to_string(), Some("m/N".to_string()));
        let text = csv(&kept, &held, &x, &y, (false, true)); // y on a log axis: written as the data, not log₁₀
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[0],
            "Frequency (Hz),\"Receptance (m/N), x₁\",Frequency (Hz),\"Receptance (m/N), curve 2\",Frequency (Hz),\"Receptance (m/N), held: x₁\""
        );
        assert_eq!(lines[1], "0,10,0.5,1000,0,1");
        assert_eq!(lines[2], "1,100,1,10000,,");
        assert_eq!(lines.len(), 3);
    }

    #[test]
    fn a_file_saved_twice_takes_a_new_name() {
        let dir = std::env::temp_dir().join(format!("vib-plot-save-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let first = save_in(&dir, "Displacement x against Time", "csv", b"a").unwrap();
        let second = save_in(&dir, "Displacement x against Time", "csv", b"b").unwrap();
        assert_eq!(first.file_name().unwrap(), "Displacement x against Time.csv");
        assert_eq!(second.file_name().unwrap(), "Displacement x against Time 2.csv");
        assert_eq!(
            save_in(&dir, "a/b: c?", "png", b"c").unwrap().file_name().unwrap(),
            "a_b_ c_.png"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_png_is_the_plots_part_of_the_window() {
        // a 40 × 20 px window at 2 px a point, the plot's rect 5 × 5 points from (2, 1): 10 × 10 px
        let mut window = egui::ColorImage::filled([40, 20], Color32::WHITE);
        window[(4, 2)] = Color32::RED;
        let rect = Rect::from_min_size(Pos2::new(2.0, 1.0), Vec2::splat(5.0));
        let bytes = png(&window, rect, 2.0).unwrap();
        let decoded = image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)
            .unwrap()
            .to_rgba8();
        assert_eq!(decoded.dimensions(), (10, 10));
        assert_eq!(decoded.get_pixel(0, 0).0, [255, 0, 0, 255], "the plot's corner pixel");
    }

    #[test]
    fn a_range_set_some_frames_gives_the_fit_back_the_others() {
        // (#950 A2) the data small and the range set, then the data a hundred times larger and no range set
        let mut h = egui_kittest::Harness::new_ui_state(
            |ui, (big, top): &mut (bool, f64)| {
                let big = *big;
                let peak = if big { 100.0 } else { 0.5 };
                let r = still(ui, "y range", 200.0, "", "").show(ui, move |p| {
                    p.set_plot_bounds_x(0.0..=1.0);
                    y_range(p, (!big).then_some((-1.0, 1.0)));
                    p.line(Line::new("", PlotPoints::from(vec![[0.0, 0.0], [1.0, peak]])));
                });
                *top = r.transform.bounds().max()[1];
            },
            (false, 0.0),
        );
        h.run_steps(2);
        assert_eq!(h.state().1, 1.0);
        h.state_mut().0 = true;
        h.run_steps(2);
        assert!(h.state().1 >= 100.0, "{}", h.state().1);
    }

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
    fn a_tick_keeps_the_figures_its_step_needs() {
        let tick = |value: f64, step_size: f64| ticks(GridMark { value, step_size }, &(0.0..=1.0), 1.0);
        assert_eq!(tick(1292.0, 2.0), "1292", "a long run's clock, not 1290");
        assert_eq!(tick(1.002, 0.002), "1.002");
        assert_eq!(tick(1.5, 0.5), "1.5");
        assert_eq!(tick(40.0, 20.0), "40");
        assert_eq!(tick(0.25, 0.05), "0.25");
    }

    #[test]
    fn a_log_axis_marks_each_decades_1_2_and_5_where_theres_room() {
        let labeled = |bounds: (f64, f64), base_step_size: f64| -> Vec<String> {
            let fives = Cell::new(true);
            let marks = log_spacer(GridInput { bounds, base_step_size }, Axis::Y, &fives);
            marks
                .into_iter()
                .map(|m| log_ticks(m, &(bounds.0..=bounds.1), fives.get()))
                .filter(|t| !t.is_empty())
                .collect()
        };
        assert_eq!(labeled((0.0, 1.0), 0.01), ["1", "2", "5", "10"]); // a decade 2400 px tall
        assert_eq!(labeled((0.0, 3.0), 1.0), ["1", "10", "100", "1000"]); // 24 px: decades alone
    }

    #[test]
    fn decades_alone_are_labeled_ten_to_the_n() {
        let marks = decade_spacer(GridInput {
            bounds: (-14.2, 0.3),
            base_step_size: 0.1,
        });
        let labels: Vec<String> = marks.into_iter().map(|m| decade_ticks(m, &(-14.2..=0.3))).collect();
        assert_eq!(
            labels,
            ["10⁻¹⁴", "10⁻¹²", "10⁻¹⁰", "10⁻⁸", "10⁻⁶", "10⁻⁴", "10⁻²", "10⁰"]
        );
    }

    #[test]
    fn a_legend_moves_off_the_data_and_stays_while_clear() {
        let frame = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 200.0));
        let size = Vec2::new(80.0, 40.0);
        // a line along the top right: the legend goes top left
        let top_right = covered_cells(
            &frame,
            std::iter::once((vec![Pos2::new(250.0, 20.0), Pos2::new(395.0, 20.0)], true)),
        );
        assert_eq!(best_corner(&top_right, frame, size, 0).0, 1);
        // nothing under the corner it's in: it stays
        assert_eq!(best_corner(&top_right, frame, size, 3).0, 3);
    }

    #[test]
    fn a_line_far_outside_the_frame_covers_only_what_shows() {
        let frame = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 200.0));
        // a swing a million px tall, as a plot draws for a frame after its bounds jump
        let swing = covered_cells(
            &frame,
            std::iter::once((
                vec![Pos2::new(100.0, -1e6), Pos2::new(104.0, 1e6), Pos2::new(500.0, 1e6)],
                true,
            )),
        );
        assert!(swing.len() <= 60, "{}", swing.len());
        assert!(swing.iter().all(|(x, y)| (24..=26).contains(x) && (0..=50).contains(y)));
        assert_eq!(clipped(Pos2::new(-10.0, 50.0), Pos2::new(-5.0, 60.0), &frame), None);
    }

    #[test]
    fn a_long_line_is_thinned_keeping_its_peaks_ends_and_order() {
        // a sine sampled 100 000 times with one spike: thinned to at most MOST_POINTS, the spike, both ends and the
        // swing's full height kept, x still rising
        let n = 100_000;
        let mut pts: Vec<[f64; 2]> = (0..n)
            .map(|i| {
                let t = i as f64 / n as f64;
                [t, (std::f64::consts::TAU * 50.0 * t).sin()]
            })
            .collect();
        pts[61_234][1] = 7.0;
        let thin = decimated(pts.clone(), MOST_POINTS);
        assert!(
            thin.len() <= MOST_POINTS && thin.len() > MOST_POINTS / 2,
            "{}",
            thin.len()
        );
        assert_eq!((thin[0], *thin.last().unwrap()), (pts[0], pts[n - 1]));
        assert!(thin.windows(2).all(|w| w[0][0] < w[1][0]), "in order");
        assert!(thin.contains(&pts[61_234]), "the spike");
        let low = thin.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        assert!(low < -0.9999, "{low}");
        // an orbit (x going back and forth) keeps its extent too
        let orbit: Vec<[f64; 2]> = (0..n)
            .map(|i| {
                let a = std::f64::consts::TAU * 30.0 * i as f64 / n as f64;
                [a.cos(), a.sin()]
            })
            .collect();
        let thin = decimated(orbit, MOST_POINTS);
        let (x0, x1) = thin
            .iter()
            .fold((1.0f64, -1.0f64), |(a, b), p| (a.min(p[0]), b.max(p[0])));
        assert!(x0 < -0.9999 && x1 > 0.9999 && thin.len() <= MOST_POINTS);
        // a short line is left as it is
        assert_eq!(decimated(pts[..100].to_vec(), MOST_POINTS), pts[..100].to_vec());
    }

    #[test]
    fn a_series_kept_for_its_legend_alone_is_thinned() {
        // #950 P3-6: a legend plot kept its series every frame, every point copied; only a Hold, a copy or a save
        // needs them whole
        let pts: Vec<[f64; 2]> = (0..100_000).map(|i| [i as f64, (i as f64 * 0.01).sin()]).collect();
        let kept = |whole: bool| {
            EXTENT.set(Some([
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ]));
            KEPT.replace(Some(Vec::new()));
            WHOLE.set(whole);
            keep("x", &pts, true, Color32::RED, Look::default());
            let held = KEPT.replace(None).unwrap();
            EXTENT.set(None);
            WHOLE.set(false);
            held[0].points.len()
        };
        assert!(kept(false) <= LEGEND_POINTS, "{}", kept(false));
        assert_eq!(kept(true), pts.len());
    }
}
