//! Modal coupling, ported (#689 item 14, port step 3): the course's chain split into A (grounded, masses 1..j) and B
//! (the rest, its first spring and damper tied to ground), one mode of each made an oscillator, and the two joined,
//! B's on A's, as `gui/modal_coupling.py` is. What each panel shows is `vib_models::coupling_views`' (golden-checked
//! against the Python); this binds the controls to the state (`CouplingTrial`) and draws.
//!
//! Left: the number of masses, where to split, each side's mode, A's oscillator's mass and B's residual; the Things
//! to try (`native/data/coupling_page.json`, the Python's); the schematic (A and B on their own, then the 2-DOF model
//! they become), the summary, and the tables: the 2-DOF model against the chain, the two oscillators, and A's and
//! B's modes on their own (click a row to couple that mode). Right: Veering & splitting (B's frequency or mass
//! swept), Mode shapes (each 2-DOF mode on the chain over the chain's own, which swings), Drive-point FRF, Matrices
//! (every step from the chain to the 2-DOF model, with the current numbers) and Theory.
//!
//! The page follows the course's chain (`Page::chain`): the Simulation page edits it, a trial here replaces it. It
//! has no motion of its own: the shapes swing whenever they show, as the Python's do.
//!
//! Working on it: `tests/coupling_page.rs` runs it headless (every trial, a split, a mode picked from its row, each
//! tab, Defaults, a practice design, every control named).

use std::collections::HashMap;

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, Vec2};
use egui_plot::{HLine, LineStyle, MarkerShape, PlotPoints, Points, Text, VLine};
use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::coupling_views::{
    Coupling, CouplingTrial, Curve as ViewCurve, FrfView, MatrixSteps, SchematicView, ShapePanel, TAB_FRF,
    TAB_MATRICES, TAB_SHAPES, TAB_VEERING, VeeringView, couple, frf_view, matrix_steps, mode_choices, oscillator_rows,
    result_note, result_rows, schematic_view, shapes_view, sub_role, subsystem_rows, summary, veering_view,
};
use vib_models::modal::{ModalResult, modal_analysis};
use vib_models::modal_coupling::{A_MASSES, CoupledModel, FRF_POINTS, SWEEPS};
use vib_models::plot::Curve;
use vib_models::table::Row;
use vib_models::text::{entry, number};

use crate::data::ThemeData;
use crate::look;
use crate::page::Page;
use crate::plots::{dashed, line, still};
use crate::present;
use crate::rich;
use crate::trials::{Run, TrialBox};

pub(crate) const DATA: &str = include_str!("../../data/coupling_page.json");

pub const TABS: [&str; 5] = [
    "Veering & splitting",
    "Mode shapes",
    "Drive-point FRF",
    "Matrices (step by step)",
    "Theory",
];
pub const MAX_DOF: usize = 8;
pub const SECONDS_PER_CYCLE: f64 = 2.0; // a mode shape's swing (`mode_swing.SECONDS_PER_CYCLE`)
const SCHEMATIC_PX: f32 = 250.0;
const SHAPE_PX: f32 = 220.0; // each shape's plot, at least
const GAP: f64 = 0.6; // the schematic's extra room before B, for its own ground
const MASS_WIDTH: f64 = 0.4; // `animation.MASS_WIDTH`
const THEORY: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run \
bar (F1).</p>";
const EDIT_NOTE: &str = "Masses, springs and dampers are edited on the Simulation page.";
const A_MASS_NAMES: [&str; 2] = ["Modal mass at the interface", "Effective mass (base)"]; // `A_MASS_NAMES`, capitalized
const SCHEMATIC_NAME: &str = "The two subsystems and their coupling";

/// A state from its plain JSON (`plain(CouplingTrial)`, the export's).
pub fn trial(v: &Value) -> CouplingTrial {
    let d = CouplingTrial::default();
    let list = |k: &str, default: &[f64]| -> Vec<f64> {
        v[k].as_array()
            .map(|a| a.iter().filter_map(Value::as_f64).collect())
            .unwrap_or_else(|| default.to_vec())
    };
    let named = |k: &str, default: &str| v[k].as_str().unwrap_or(default).to_string();
    let at = |k: &str, default: usize| v[k].as_u64().map_or(default, |i| i as usize);
    CouplingTrial {
        name: named("name", ""),
        note: named("note", ""),
        masses: list("masses", &d.masses),
        springs: list("springs", &d.springs),
        dampers: list("dampers", &d.dampers),
        split: at("split", d.split),
        mode_a: at("mode_a", d.mode_a),
        mode_b: at("mode_b", d.mode_b),
        a_mass: named("a_mass", &d.a_mass),
        residual: v["residual"].as_bool().unwrap_or(d.residual),
        sweep: named("sweep", &d.sweep),
        frf_point: named("frf_point", &d.frf_point),
        tab: at("tab", d.tab),
    }
}

/// A theme role's color by name.
fn paint_of(theme: &ThemeData) -> impl Fn(&str) -> Color32 + '_ {
    move |role: &str| theme.role(role).and_then(look::color).unwrap_or(Color32::GRAY)
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
        .unwrap_or_default()
}

/// What the tabs draw, worked out with the coupling.
struct Views {
    veering: Result<VeeringView, String>,
    shapes: Vec<ShapePanel>,
    frf: Option<FrfView>,
    steps: Option<MatrixSteps>,
}

pub struct CouplingPage {
    pub system: ChainSystem,
    pub full: ModalResult,
    pub shown: CouplingTrial, // the controls: A's mass, the residual, the sweep, the FRF's point and the tab
    split_wanted: Option<usize>, // None: the middle of the chain
    modes_wanted: [usize; 2],
    pub coupling: Coupling,
    views: Views,
    pub trials: Vec<CouplingTrial>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    headers: HashMap<String, (Vec<String>, Vec<String>)>,
    sweep_names: HashMap<String, String>,
    point_names: HashMap<String, String>,
    pub wall: f64, // s, the shapes' swing
    practice: CouplingTrial,
}

impl CouplingPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/coupling_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<CouplingTrial> = list.iter().map(trial).collect();
        let asks = list
            .iter()
            .map(|t| crate::trials::Ask::from_json(&t["predict"]))
            .collect();
        let trial_box = TrialBox::new(
            trials.iter().map(|t| t.name.clone()).collect(),
            trials.iter().map(|t| t.note.clone()).collect(),
            asks,
        );
        let texts = |k: &str| -> HashMap<String, String> {
            data[k]
                .as_object()
                .map(|o| {
                    o.iter()
                        .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
                        .collect()
                })
                .unwrap_or_default()
        };
        let headers = ["subsystems", "oscillators", "results"]
            .into_iter()
            .map(|k| {
                (
                    k.to_string(),
                    (strings(&data["headers"][k]), strings(&data["header_tips"][k])),
                )
            })
            .collect();
        let shown = CouplingTrial::default();
        let system = shown.system();
        let full = modal_analysis(&system).expect("the default chain's modes");
        let coupling = couple(&shown, full.clone(), Some(&system));
        let views = Self::views_of(&coupling, &shown);
        let mut page = Self {
            system,
            full,
            shown,
            split_wanted: None,
            modes_wanted: [0, 0],
            coupling,
            views,
            trials,
            trial_box,
            tips: texts("tips"),
            headers,
            sweep_names: texts("sweeps"),
            point_names: texts("points"),
            wall: 0.0,
            practice: CouplingTrial::default(),
        };
        page.refresh();
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    // ------------------------------------------------------------- the state

    /// The chain and how it's split and coupled, as the page's state, the split and modes clipped to the chain
    /// (`state`).
    pub fn state(&self) -> CouplingTrial {
        let n = self.system.n();
        let split = self.split_wanted.unwrap_or(n / 2).clamp(1, (n.max(2)) - 1);
        CouplingTrial {
            name: String::new(),
            note: String::new(),
            split,
            mode_a: self.modes_wanted[0].min(split.saturating_sub(1)),
            mode_b: self.modes_wanted[1].min((n - split).saturating_sub(1)),
            ..self.shown.with_system(&self.system)
        }
    }

    fn views_of(c: &Coupling, s: &CouplingTrial) -> Views {
        Views {
            veering: veering_view(c, &s.sweep),
            shapes: shapes_view(c),
            frf: frf_view(c, &s.frf_point),
            steps: c.model.as_ref().map(matrix_steps),
        }
    }

    /// Split and couple again, and work out what the tabs draw (`refresh`).
    pub fn refresh(&mut self) {
        let state = self.state();
        self.coupling = couple(&state, self.full.clone(), Some(&self.system));
        self.views = Self::views_of(&self.coupling, &state);
        self.practice = state;
    }

    /// A new chain: its modes worked out again, the split and the modes kept as far as it has them (`set_system`).
    pub fn set_system(&mut self, system: ChainSystem) {
        if system.same_as(&self.system) {
            return;
        }
        let Ok(full) = modal_analysis(&system) else {
            eprintln!("the chain's modes weren't found");
            return;
        };
        self.system = system;
        self.full = full;
        self.refresh();
    }

    /// Split after mass `split` (1-based: A is masses 1..split) (`_on_split`).
    pub fn set_split(&mut self, split: usize) {
        self.split_wanted = Some(split);
        self.refresh();
    }

    /// Couple side `s`'s (0: A, 1: B) mode `r` (0-based) (`_on_mode`).
    pub fn set_mode(&mut self, s: usize, r: usize) {
        self.modes_wanted[s] = r;
        self.refresh();
    }

    /// The sweep or the FRF's point changed: only its tab is drawn again (`_on_changed`).
    fn redraw_tab(&mut self) {
        let state = self.state();
        self.views.veering = veering_view(&self.coupling, &state.sweep);
        self.views.frf = frf_view(&self.coupling, &state.frf_point);
        self.practice = state;
    }

    /// A state: its chain (handed to the course's), then how it's split and coupled and what shows (`apply_trial`).
    pub fn apply_trial(&mut self, t: &CouplingTrial) {
        self.shown = CouplingTrial {
            name: String::new(),
            note: String::new(),
            ..t.clone()
        };
        self.split_wanted = Some(t.split);
        self.modes_wanted = [t.mode_a, t.mode_b];
        let system = t.system();
        if system.same_as(&self.system) {
            self.refresh();
        } else {
            self.set_system(system);
        }
    }

    pub fn practice(&self) -> &CouplingTrial {
        &self.practice
    }

    pub fn model(&self) -> Option<&CoupledModel> {
        self.coupling.model.as_ref()
    }

    // ------------------------------------------------------------- the left: the controls

    fn controls(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        ui.strong("Modal coupling");
        let n = self.system.n();
        let mut next = None;
        let (mut split_to, mut mode_to, mut a_mass_to, mut residual_to) = (None, None, None, None);
        let (a_items, b_items) = mode_choices(&self.coupling);
        let (split_tip, mode_tip, a_mass_tip) = (self.tip("split"), self.tip("mode"), self.tip("a_mass"));
        egui::Grid::new("coupling form")
            .num_columns(2)
            .spacing([6.0, 4.0])
            .show(ui, |ui| {
                let l = ui.label("Number of masses:");
                let mut count = n;
                let r = ui
                    .add(egui::DragValue::new(&mut count).range(1..=MAX_DOF).speed(0.05))
                    .labelled_by(l.id);
                r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Number of masses"));
                if count != n {
                    next = self.system.resized(count).ok();
                }
                ui.end_row();
                rich::tip(ui.label("Split after:"), &split_tip);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 3.0;
                    for i in 0..n.saturating_sub(1) {
                        let on = i + 1 == self.coupling.split;
                        let text = if on {
                            egui::RichText::new(format!("m{} ✂", i + 1)).strong()
                        } else {
                            egui::RichText::new(format!("m{}", i + 1))
                        };
                        let r = ui.add(egui::Button::selectable(on, text));
                        let name = format!("Split after m{}", i + 1);
                        r.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, on, &name));
                        if rich::tip(r, &split_tip).clicked() {
                            split_to = Some(i + 1);
                        }
                    }
                });
                ui.end_row();
                for (s, items, r) in [(0, &a_items, self.coupling.mode_a), (1, &b_items, self.coupling.mode_b)] {
                    let name = ["A", "B"][s];
                    let l = ui.label(
                        egui::RichText::new(format!("Mode of {name}:"))
                            .strong()
                            .color(paint(sub_role(name))),
                    );
                    let mut picked = r;
                    let resp = egui::ComboBox::from_id_salt(("mode", s))
                        .selected_text(items.get(r).cloned().unwrap_or_default())
                        .width(200.0)
                        .show_ui(ui, |ui| {
                            for (k, item) in items.iter().enumerate() {
                                ui.selectable_value(&mut picked, k, item);
                            }
                        })
                        .response
                        .labelled_by(l.id);
                    let label = format!("{name}'s mode");
                    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, &label));
                    rich::tip(resp, &mode_tip);
                    if picked != r {
                        mode_to = Some((s, picked));
                    }
                    ui.end_row();
                }
                let l = rich::tip(ui.label("Mass of A's oscillator:"), &a_mass_tip);
                let now = A_MASSES.iter().position(|m| *m == self.shown.a_mass).unwrap_or(0);
                let mut picked = now;
                let resp = egui::ComboBox::from_id_salt("a mass")
                    .selected_text(A_MASS_NAMES[now])
                    .width(200.0)
                    .show_ui(ui, |ui| {
                        for (k, item) in A_MASS_NAMES.iter().enumerate() {
                            ui.selectable_value(&mut picked, k, *item);
                        }
                    })
                    .response
                    .labelled_by(l.id);
                resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Mass of A's oscillator"));
                rich::tip(resp, &a_mass_tip);
                if picked != now {
                    a_mass_to = Some(A_MASSES[picked].to_string());
                }
                ui.end_row();
            });
        let mut residual = self.shown.residual;
        let r = ui.checkbox(&mut residual, "Add B's residual mass to A");
        rich::tip(r, &self.tip("residual"));
        if residual != self.shown.residual {
            residual_to = Some(residual);
        }
        rich::label(ui, EDIT_NOTE, true);
        if let Some(s) = next {
            self.set_system(s);
        }
        if let Some(s) = split_to {
            self.set_split(s);
        }
        if let Some((s, r)) = mode_to {
            self.set_mode(s, r);
        }
        if let Some(m) = a_mass_to {
            self.shown.a_mass = m;
            self.refresh();
        }
        if let Some(on) = residual_to {
            self.shown.residual = on;
            self.refresh();
        }
        ui.separator();
        let runs = self.trial_box.ui(ui, &self.tip("trials"));
        self.act(runs);
        ui.separator();
        let view = schematic_view(&self.coupling);
        schematic_ui(ui, &view, paint);
        rich::painted(ui, &summary(&self.coupling), false, paint);
        ui.add_space(6.0);
        ui.strong("Coupled: the 2-DOF model against the whole chain");
        self.table(ui, "results", &result_rows(&self.coupling.comparisons), false, paint);
        rich::label(ui, &result_note(&self.coupling), true);
        ui.add_space(6.0);
        ui.strong("Equivalent oscillators");
        let rows = self.coupling.model.as_ref().map(oscillator_rows).unwrap_or_default();
        self.table(ui, "oscillators", &rows, false, paint);
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.strong("A and B on their own");
            ui.label("(click a row to couple that mode)");
        });
        let rows = subsystem_rows(&self.coupling);
        if let Some(i) = self.table(ui, "subsystems", &rows, true, paint) {
            let row = &rows[i];
            let s = if row.sub == "A" { 0 } else { 1 };
            self.set_mode(s, row.mode);
        }
    }

    /// One of the tables (`setup_table`, `set_rows`): its headers with their tips, each cell in its role's color
    /// and bold where the view says; a row clicked, if `click`.
    fn table(
        &self,
        ui: &mut egui::Ui,
        which: &str,
        rows: &[Row],
        click: bool,
        paint: &dyn Fn(&str) -> Color32,
    ) -> Option<usize> {
        let (heads, tips) = self.headers.get(which).cloned().unwrap_or_default();
        let mut clicked = None;
        egui::Frame::group(ui.style()).show(ui, |ui| {
            egui::Grid::new(("coupling table", which))
                .num_columns(heads.len())
                .spacing([10.0, 3.0])
                .striped(true)
                .show(ui, |ui| {
                    for (c, h) in heads.iter().enumerate() {
                        let r = ui.label(egui::RichText::new(h).strong().small());
                        rich::tip(r, tips.get(c).map_or("", String::as_str));
                    }
                    ui.end_row();
                    for (i, row) in rows.iter().enumerate() {
                        for (c, cell) in row.cells.iter().enumerate() {
                            let mut text = egui::RichText::new(&cell.text);
                            if let Some(role) = &cell.role {
                                text = text.color(paint(role));
                            }
                            if cell.bold {
                                text = text.strong();
                            }
                            let sense = if click { Sense::click() } else { Sense::hover() };
                            let r = ui.add(egui::Label::new(text).sense(sense).extend());
                            let r = rich::tip(r, tips.get(c).map_or("", String::as_str));
                            if click && r.clicked() {
                                clicked = Some(i);
                            }
                        }
                        ui.end_row();
                    }
                });
        });
        clicked
    }

    fn act(&mut self, runs: Vec<Run>) {
        for run in runs {
            if let Run::Trial(i) = run {
                let t = self.trials[i].clone();
                self.apply_trial(&t);
            }
        }
    }

    // ------------------------------------------------------------- the right: the tabs

    fn tabs(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        ui.horizontal_wrapped(|ui| {
            for (i, name) in TABS.iter().enumerate() {
                if ui.selectable_label(self.shown.tab == i, *name).clicked() {
                    self.shown.tab = i;
                }
            }
        });
        ui.separator();
        match self.shown.tab {
            TAB_VEERING => self.veering_tab(ui, paint),
            TAB_SHAPES => {
                let theta = std::f64::consts::TAU * self.wall / SECONDS_PER_CYCLE;
                egui::ScrollArea::vertical()
                    .id_salt("shapes")
                    .auto_shrink(false)
                    .show(ui, |ui| shapes_ui(ui, &self.views.shapes, theta, paint));
            }
            TAB_FRF => self.frf_tab(ui, paint),
            TAB_MATRICES => {
                egui::ScrollArea::vertical()
                    .id_salt("matrices")
                    .auto_shrink(false)
                    .show(ui, |ui| match (&self.coupling.model, &self.views.steps) {
                        (Some(model), Some(steps)) => matrices_ui(ui, model, &self.full, steps, paint),
                        _ => {
                            rich::label(ui, &self.coupling.reason, false);
                        }
                    });
            }
            _ => {
                rich::label(ui, THEORY, false);
            }
        }
    }

    /// A combo of a few named choices, its label first (`kind`, `point`).
    fn choice(
        &mut self,
        ui: &mut egui::Ui,
        label: &str,
        keys: &[&str],
        names: &HashMap<String, String>,
        now: &str,
        tip: &str,
    ) -> Option<String> {
        let mut out = None;
        ui.horizontal(|ui| {
            let l = rich::tip(ui.label(format!("{label}:")), tip);
            let mut picked = now.to_string();
            let name = |k: &str| names.get(k).cloned().unwrap_or_else(|| k.to_string());
            let resp = egui::ComboBox::from_id_salt(label)
                .selected_text(name(now))
                .width(240.0)
                .show_ui(ui, |ui| {
                    for k in keys {
                        ui.selectable_value(&mut picked, k.to_string(), name(k));
                    }
                })
                .response
                .labelled_by(l.id);
            resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, label));
            rich::tip(resp, tip);
            if picked != now {
                out = Some(picked);
            }
        });
        out
    }

    fn veering_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let names = self.sweep_names.clone();
        let now = self.shown.sweep.clone();
        if let Some(k) = self.choice(ui, "Sweep", &SWEEPS, &names, &now, &self.tip("sweep")) {
            self.shown.sweep = k;
            self.redraw_tab();
        }
        match &self.views.veering {
            Err(why) => {
                rich::label(ui, why, true);
            }
            Ok(view) => veering_ui(ui, view, paint),
        }
    }

    fn frf_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let names = self.point_names.clone();
        let now = self.shown.frf_point.clone();
        let tip = self.tip("frf_point");
        if let Some(k) = self.choice(ui, "Force and response at", &FRF_POINTS, &names, &now, &tip) {
            self.shown.frf_point = k;
            self.redraw_tab();
        }
        if let Some(view) = &self.views.frf {
            frf_ui(ui, view, paint);
        }
    }
}

// ------------------------------------------------------------- the schematic

/// A zig-zag spring from x0 to x1 with straight leads at both ends (`animation.spring_path`).
fn spring_path(x0: f64, x1: f64, y: f64) -> Vec<(f64, f64)> {
    let (coils, amp) = (6, 0.05);
    let lead = 0.12 * (x1 - x0);
    let mut out = vec![(x0, y), (x0 + lead, y)];
    let (a, b) = (x0 + lead, x1 - lead);
    for j in 1..2 * coils {
        let x = a + (b - a) * j as f64 / (2 * coils) as f64;
        out.push((x, y + if (j - 1) % 2 == 0 { amp } else { -amp }));
    }
    out.extend([(x1 - lead, y), (x1, y)]);
    out
}

/// A and B on their own (top), and the equivalent 2-DOF system they become (bottom) (`CouplingSchematic`).
fn schematic_ui(ui: &mut egui::Ui, view: &SchematicView, paint: &dyn Fn(&str) -> Color32) {
    let width = ui.available_width();
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, SCHEMATIC_PX), Sense::hover());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, SCHEMATIC_NAME));
    let n = view.n;
    // the Python's range, its aspect locked: x −0.4 … n + 1.8, y −1.45 … 1.1
    let (x0, x1, y0, y1) = (-0.4, n as f64 + 1.0 + GAP - 0.2, -1.45, 1.1);
    let scale = (rect.width() as f64 / (x1 - x0)).min(rect.height() as f64 / (y1 - y0));
    let origin = Pos2::new(
        rect.center().x - ((x0 + x1) / 2.0 * scale) as f32,
        rect.center().y + ((y0 + y1) / 2.0 * scale) as f32,
    );
    let at = |x: f64, y: f64| Pos2::new(origin.x + (x * scale) as f32, origin.y - (y * scale) as f32);
    let painter = ui.painter_at(rect);
    let structure = paint("structure");
    let font = FontId::proportional(look::TEXT_PX);
    let wall = |x: f64, y: f64| {
        painter.line_segment([at(x, y - 0.3), at(x, y + 0.3)], Stroke::new(4.0, structure));
        for k in 0..6 {
            let yy = y - 0.25 + 0.55 * k as f64 / 5.0;
            painter.line_segment([at(x, yy), at(x - 0.08, yy - 0.08)], Stroke::new(2.0, structure));
        }
    };
    let spring = |a: f64, b: f64, y: f64, color: Color32| {
        let pts: Vec<Pos2> = spring_path(a, b, y).into_iter().map(|(x, y)| at(x, y)).collect();
        painter.line(pts, Stroke::new(2.0, color));
    };
    let text = |s: &str, x: f64, y: f64, color: Color32, align: Align2| {
        let job = rich::job(s, color, color, f32::INFINITY);
        let galley = ui.fonts_mut(|f| f.layout_job(job));
        let pos = align.anchor_size(at(x, y), galley.size()).min;
        crate::shown::record("label", &rich::plain(s));
        painter.galley(pos, galley, color);
    };
    let mass = |xc: f64, y: f64, fill: Color32, label: &str, w: f64| {
        let r = Rect::from_two_pos(at(xc - w / 2.0, y - 0.2), at(xc + w / 2.0, y + 0.2));
        painter.rect_filled(r, 0.0, fill);
        painter.rect_stroke(r, 0.0, Stroke::new(1.0, structure), egui::StrokeKind::Inside);
        text(label, xc, y, crate::controls::text_on(fill), Align2::CENTER_CENTER);
    };
    let _ = &font;
    let (muted, fg) = (paint("muted"), paint("foreground"));
    let (ca, cb) = (paint(sub_role("A")), paint(sub_role("B")));
    // --- top: A and B on their own
    let y = 0.75;
    text("on their own", -0.25, y + 0.5, muted, Align2::LEFT_CENTER);
    wall(0.0, y);
    let half = MASS_WIDTH / 2.0;
    let split = view.split;
    let mut right = 0.0;
    for i in 0..n {
        let b = i >= split;
        let xc = i as f64 + 1.0 + if b { GAP } else { 0.0 };
        if i == split {
            right = split as f64 + 0.35 + GAP / 2.0;
            wall(right, y);
        }
        spring(right, xc - half, y, if b { cb } else { ca });
        mass(xc, y, paint(&format!("mass.{i}")), &format!("m{}", i + 1), MASS_WIDTH);
        right = xc + half;
    }
    text("A", split as f64 / 2.0 + 0.5, y - 0.4, ca, Align2::CENTER_CENTER);
    text(
        "B",
        split as f64 + 1.0 + GAP + (n as f64 - split as f64 - 1.0) / 2.0,
        y - 0.4,
        cb,
        Align2::CENTER_CENTER,
    );
    // --- bottom: the equivalent 2-DOF system
    let y = -0.85;
    text("equivalent 2-DOF", -0.25, y + 0.55, muted, Align2::LEFT_CENTER);
    wall(0.0, y);
    let (xa, xb, w) = (1.5, 3.2, 0.6);
    if !view.model {
        text("—", 1.5, y, muted, Align2::CENTER_CENTER);
    } else {
        spring(0.0, xa - w / 2.0, y, ca);
        spring(xa + w / 2.0, xb - w / 2.0, y, cb);
        mass(xa, y, ca, "m<sub>a</sub>", w);
        mass(xb, y, cb, "m<sub>b</sub>", w);
        text(&view.label_a, xa / 2.0 - 0.1, y + 0.3, ca, Align2::CENTER_CENTER);
        text(&view.label_b, (xa + xb) / 2.0, y + 0.3, cb, Align2::CENTER_CENTER);
        text(&view.mass_a, xa, y - 0.25, fg, Align2::CENTER_TOP);
        text(&view.mass_b, xb + 0.2, y - 0.25, fg, Align2::LEFT_TOP);
    }
}

// ------------------------------------------------------------- the plots

fn curve_of(c: &ViewCurve) -> Curve {
    Curve::new(c.x.clone(), c.y.clone())
}

/// A view's curve in its style (`view_tables.pen`).
fn styled(c: &ViewCurve, paint: &dyn Fn(&str) -> Color32) -> egui_plot::Line<'static> {
    let l = line(
        &rich::plain(&c.name),
        &curve_of(c),
        paint(&c.role),
        c.width as f32,
        (true, true),
    );
    match c.style {
        "dash" => l.style(LineStyle::Dashed { length: 6.0 }),
        "dot" => l.width(c.width as f32 * 0.5).style(LineStyle::Dotted { spacing: 4.0 }),
        _ => l,
    }
}

/// The Veering tab (`VeeringPlot`): the chain's frequencies and the 2-DOF model's as B's frequency or mass is swept,
/// the current parameters circled.
fn veering_ui(ui: &mut egui::Ui, view: &VeeringView, paint: &dyn Fn(&str) -> Color32) {
    rich::painted(ui, &view.title, false, paint);
    let lines: Vec<_> = view.curves.iter().map(|c| styled(c, paint)).collect();
    let (grey, muted, strong) = (paint("grey"), paint("muted"), paint("strong"));
    let x_now = view.x_now.log10();
    let now: Vec<[f64; 2]> = view.now.iter().map(|f| [x_now, f.log10()]).collect();
    let (xr, yr) = (
        (view.x_range.0.log10(), view.x_range.1.log10()),
        (view.y_range.0.log10(), view.y_range.1.log10()),
    );
    let height = (ui.available_height() - 90.0).max(300.0);
    still(
        ui,
        "veering",
        height,
        &rich::plain(&view.bottom),
        "Natural frequency (Hz)",
    )
    .logs(true, true)
    .legend_top_left()
    .show(ui, move |p| {
        p.set_plot_bounds_x(xr.0..=xr.1);
        p.set_plot_bounds_y(yr.0..=yr.1);
        for l in lines {
            p.line(l);
        }
        p.vline(VLine::new("", x_now).color(grey).width(1.0));
        p.text(
            Text::new("", egui_plot::PlotPoint::new(x_now, yr.0 + 0.95 * (yr.1 - yr.0)), "now")
                .color(muted)
                .anchor(Align2::LEFT_CENTER),
        );
        p.points(
            Points::new("", PlotPoints::from(now))
                .shape(MarkerShape::Circle)
                .radius(5.0)
                .filled(false)
                .color(strong),
        );
    });
    rich::label(ui, &view.note, true);
}

/// Where a shape drawn at `x`, `y` crosses zero, between points (a fixed first end isn't one) (`ModeSwing.nodes`).
pub fn nodes(x: &[f64], y: &[f64], scale: f64) -> Vec<f64> {
    let top = y.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    if y.is_empty() || top < 1e-9 {
        return Vec::new();
    }
    let tiny = 1e-9 * scale;
    let mut out = Vec::new();
    for i in 0..y.len() {
        if y[i].abs() <= tiny {
            if i != 0 {
                out.push(x[i]);
            }
        } else if i + 1 < y.len() && y[i + 1].abs() > tiny && y[i] * y[i + 1] < 0.0 {
            out.push(x[i] + (x[i + 1] - x[i]) * y[i] / (y[i] - y[i + 1]));
        }
    }
    out
}

/// The Mode shapes tab (`ShapePlots`): each 2-DOF mode on the chain over the chain's mode it stands for, which
/// swings (`ModeSwing`), its nodes marked.
fn shapes_ui(ui: &mut egui::Ui, panels: &[ShapePanel], theta: f64, paint: &dyn Fn(&str) -> Color32) {
    let height = ((ui.available_height() - 60.0) / 2.0).max(SHAPE_PX);
    let (grey, faint, strong, force) = (paint("grey"), paint("faint"), paint("strong"), paint("force"));
    let muted = paint("muted");
    for (r, panel) in panels.iter().enumerate() {
        rich::painted(ui, &panel.title, false, paint);
        let n = panel.x.len() - 1;
        let names: Vec<String> = std::iter::once("ground".to_string())
            .chain((1..=n).map(|i| format!("m{i}")))
            .collect();
        let color = paint(&panel.role);
        let chain = line(
            &panel.chain_name,
            &Curve::new(panel.x.clone(), panel.chain.clone()),
            color,
            3.0,
            (false, false),
        );
        let chain_marks = Points::new(
            "",
            PlotPoints::from(
                panel
                    .x
                    .iter()
                    .zip(&panel.chain)
                    .map(|(x, y)| [*x, *y])
                    .collect::<Vec<_>>(),
            ),
        )
        .shape(MarkerShape::Square)
        .radius(4.5)
        .filled(true)
        .color(color);
        let model = dashed(
            &panel.model_name,
            &Curve::new(panel.x.clone(), panel.model.clone()),
            strong,
            2.0,
            (false, false),
        );
        let model_marks = Points::new(
            "",
            PlotPoints::from(
                panel
                    .x
                    .iter()
                    .zip(&panel.model)
                    .map(|(x, y)| [*x, *y])
                    .collect::<Vec<_>>(),
            ),
        )
        .shape(MarkerShape::Circle)
        .radius(5.5)
        .filled(false)
        .color(strong);
        let now: Vec<f64> = panel.chain.iter().map(|v| v * theta.cos()).collect();
        let swing = Curve::new(panel.x.clone(), now.clone());
        let swing_dots: Vec<[f64; 2]> = panel.x.iter().zip(&now).skip(1).map(|(x, y)| [*x, *y]).collect();
        let marks: Vec<[f64; 2]> = nodes(&panel.x, &now, 1.0).into_iter().map(|x| [x, 0.0]).collect();
        let split_at = panel.split_at;
        let x_label = if r + 1 == panels.len() {
            "Position along chain (0 = ground)"
        } else {
            ""
        };
        let pad = 0.05 * n as f64;
        still(ui, &format!("shape {r}"), height, x_label, "Normalized amplitude")
            .legend()
            .x_names(&names)
            .y_ticks(&[-1.0, -0.5, 0.0, 0.5, 1.0])
            .y_unprefixed()
            .show(ui, move |p| {
                p.set_plot_bounds_x(-pad..=n as f64 + pad);
                p.set_plot_bounds_y(-1.15..=1.6);
                p.vline(
                    VLine::new("", split_at)
                        .color(grey)
                        .width(1.0)
                        .style(LineStyle::Dashed { length: 6.0 }),
                );
                p.text(
                    Text::new("", egui_plot::PlotPoint::new(split_at, -1.15 + 0.08 * 2.75), "split")
                        .color(muted)
                        .anchor(Align2::LEFT_CENTER),
                );
                p.hline(HLine::new("", 0.0).color(faint).width(1.0));
                p.line(chain);
                p.points(chain_marks);
                p.line(model);
                p.points(model_marks);
                p.line(line("", &swing, color, 3.0, (false, false)));
                p.points(
                    Points::new("", PlotPoints::from(swing_dots))
                        .radius(5.0)
                        .filled(true)
                        .color(color),
                );
                p.points(
                    Points::new("", PlotPoints::from(marks))
                        .shape(MarkerShape::Diamond)
                        .radius(6.5)
                        .filled(true)
                        .color(force),
                );
            });
    }
}

/// The Drive-point FRF tab (`DrivePointFrf`): the chain, the 2-DOF model, and A and B alone.
fn frf_ui(ui: &mut egui::Ui, view: &FrfView, paint: &dyn Fn(&str) -> Color32) {
    rich::painted(ui, &view.title, false, paint);
    let lines: Vec<_> = view.curves.iter().map(|c| styled(c, paint)).collect();
    let grey = paint("grey");
    let marks: Vec<f64> = view.lines.iter().map(|f| f.log10()).collect();
    let span = (view.freqs[0].log10(), view.freqs[view.freqs.len() - 1].log10());
    let height = (ui.available_height() - 8.0).max(300.0);
    still(ui, "drive point", height, "Frequency (Hz)", "|X / F|  [m/N]")
        .logs(true, true)
        .y_unprefixed()
        .legend()
        .show(ui, move |p| {
            p.set_plot_bounds_x(span.0..=span.1);
            for l in lines {
                p.line(l);
            }
            for x in &marks {
                p.vline(
                    VLine::new("", *x)
                        .color(grey)
                        .width(1.0)
                        .style(LineStyle::Dotted { spacing: 4.0 }),
                );
            }
        });
}

// ------------------------------------------------------------- the Matrices tab

/// One matrix as a table (`matrix_html`): its entries to 4 figures, 0 below 10⁻¹⁰ of its largest.
fn matrix(
    ui: &mut egui::Ui,
    (symbol, unit): (&str, &str),
    rows: Vec<String>,
    cols: Vec<String>,
    groups: (&[&str], &[&str]),
    value: impl Fn(usize, usize) -> f64,
    paint: &dyn Fn(&str) -> Color32,
) {
    let (nr, nc) = (rows.len(), cols.len());
    let scale = (0..nr)
        .flat_map(|i| (0..nc).map(move |j| (i, j)))
        .fold(0.0f64, |a, (i, j)| a.max(value(i, j).abs()));
    let entries: Vec<Vec<String>> = (0..nr)
        .map(|i| (0..nc).map(|j| entry(value(i, j), scale, 4)).collect())
        .collect();
    let marked = vec![vec![false; nc]; nr];
    let table = crate::tables::Table {
        symbol,
        unit,
        entries: &entries,
        rows: rows.iter().map(String::as_str).collect(),
        cols: cols.iter().map(String::as_str).collect(),
        row_groups: groups.0,
        col_groups: groups.1,
        marked: &marked,
        lit: None,
        dim_from: None,
        tip: "",
    };
    crate::tables::table(ui, &table, paint);
}

/// A term-by-term table (`_vec_table`): a row a DOF, a column a quantity, and a totals row.
fn vec_table(
    ui: &mut egui::Ui,
    id: &str,
    headers: &[&str],
    columns: &[&[f64]],
    rows: &[String],
    total: &[String],
    bold_row: Option<usize>,
) {
    let scale: Vec<f64> = columns
        .iter()
        .map(|c| {
            if c.is_empty() {
                1.0
            } else {
                c.iter().fold(0.0f64, |a, v| a.max(v.abs()))
            }
        })
        .collect();
    egui::Frame::group(ui.style()).show(ui, |ui| {
        egui::Grid::new(("vec table", id))
            .num_columns(headers.len())
            .spacing([12.0, 3.0])
            .striped(true)
            .show(ui, |ui| {
                for h in headers {
                    one_line(ui, &format!("<b>{h}</b>"));
                }
                ui.end_row();
                for (r, label) in rows.iter().enumerate() {
                    one_line(ui, &format!("<b>{label}</b>"));
                    for (c, s) in columns.iter().zip(&scale) {
                        let t = egui::RichText::new(entry(c[r], *s, 4));
                        ui.label(if bold_row == Some(r) { t.strong() } else { t });
                    }
                    ui.end_row();
                }
                if !total.is_empty() {
                    ui.strong("Σ");
                    for t in total {
                        one_line(ui, &format!("<b>{t}</b>"));
                    }
                    ui.end_row();
                }
            });
    });
}

/// Rich text on one line, not wrapped (a table's cell).
fn one_line(ui: &mut egui::Ui, text: &str) {
    let (color, strong) = (ui.visuals().text_color(), ui.visuals().strong_text_color());
    crate::shown::record("label", &rich::plain(text));
    ui.add(egui::Label::new(rich::job(text, color, strong, f32::INFINITY)).extend());
}

fn g(v: f64) -> String {
    number(v, 4)
}

fn joined(v: &[f64]) -> String {
    v.iter().map(|x| g(*x)).collect::<Vec<_>>().join(", ")
}

/// The Matrices tab (`matrices_html`): every step from the chain to the 2-DOF model, with the current numbers.
fn matrices_ui(
    ui: &mut egui::Ui,
    model: &CoupledModel,
    full: &ModalResult,
    s: &MatrixSteps,
    paint: &dyn Fn(&str) -> Color32,
) {
    let system = &model.system;
    let (j, n) = (model.split, system.n());
    let (a, b) = (&model.a, &model.b);
    let (ra, rb) = (model.mode_a, model.mode_b);
    let (m, c, k) = system.matrices();
    let labels: Vec<String> = (0..n).map(|i| format!("x{}", i + 1)).collect();
    let (la, lb) = (labels[..j].to_vec(), labels[j..].to_vec());
    let groups: Vec<&str> = (0..n).map(|i| if i < j { "i" } else { "b" }).collect();
    let (gi, gb, gq) = (vec!["i"; j], vec!["b"; n - j], vec!["q"; 2]);
    let text = |ui: &mut egui::Ui, t: &str| {
        rich::painted(ui, t, false, paint);
    };
    let heading = |ui: &mut egui::Ui, t: &str| {
        ui.add_space(8.0);
        ui.label(egui::RichText::new(t).strong().size(look::TEXT_PX + 2.0));
    };
    let row = |ui: &mut egui::Ui, add: &mut dyn FnMut(&mut egui::Ui)| {
        ui.horizontal_wrapped(|ui| add(ui));
    };
    rich::label(
        ui,
        "<p><i>Every number below follows the current parameters and choices. Symbols are defined in the notes' \
         Notation table (Notes, F1).</i></p>",
        true,
    );
    ui.horizontal_wrapped(|ui| {
        ui.small("Cell colors:");
        for (pair, name) in [
            ("i|i", "A"),
            ("b|b", "B"),
            ("b|i", "A–B coupling"),
            ("q|q", "2-DOF model"),
        ] {
            let fill = paint(&format!("block_tints.{pair}"));
            let galley = ui.fonts_mut(|f| {
                f.layout_no_wrap(
                    format!(" {name} "),
                    FontId::proportional(11.0),
                    ui.visuals().text_color(),
                )
            });
            let (r, _) = ui.allocate_exact_size(galley.size(), Sense::hover());
            ui.painter().rect_filled(r, 0.0, fill);
            ui.painter().galley(r.min, galley, ui.visuals().text_color());
        }
    });

    // 1. The chain and the split
    let (kj, cj) = (system.stiffness()[j], system.damping()[j]);
    heading(ui, &format!("1. The chain, split after m{j}"));
    text(
        ui,
        &format!(
            "K [N/m], C [N·s/m] and M [kg] of the whole chain. A is {}; B is {}. They are joined by k<sub>{}</sub> = \
             {} N/m and c<sub>{}</sub> = {} N·s/m, the off-diagonal (coupling) entries.",
            la.join(", "),
            lb.join(", "),
            j + 1,
            g(kj),
            j + 1,
            g(cj)
        ),
    );
    row(ui, &mut |ui| {
        for (x, t, u) in [(&k, "K", "N/m"), (&c, "C", "N·s/m"), (&m, "M", "kg")] {
            matrix(
                ui,
                (t, u),
                labels.clone(),
                labels.clone(),
                (&groups, &groups),
                |i, jj| x.at(i, jj),
                paint,
            );
            ui.add_space(10.0);
        }
    });
    text(
        ui,
        &format!(
            "<b>A on its own</b> is the top-left block with k<sub>{}</sub> taken off its tip entry: K<sub>A,{j}{j}</sub> = \
             {} − {} = {}. <b>B on its own</b>, with k<sub>{}</sub>, c<sub>{}</sub> tied to ground, is exactly the \
             bottom-right block: its first entry k<sub>{}</sub>{} is unchanged, only the spring's other end is now the \
             ground (B's <i>base</i>). M<sub>A</sub> and M<sub>B</sub> are the diagonals of each side's own masses.",
            j + 1,
            g(k.at(j - 1, j - 1)),
            g(kj),
            g(a.k.at(j - 1, j - 1)),
            j + 1,
            j + 1,
            j + 1,
            if n - j > 1 {
                format!(" + k<sub>{}</sub>", j + 2)
            } else {
                String::new()
            }
        ),
    );
    row(ui, &mut |ui| {
        matrix(
            ui,
            ("K (A)", "N/m"),
            la.clone(),
            la.clone(),
            (&gi, &gi),
            |i, jj| a.k.at(i, jj),
            paint,
        );
        ui.add_space(10.0);
        matrix(
            ui,
            ("M (A)", "kg"),
            la.clone(),
            la.clone(),
            (&gi, &gi),
            |i, jj| a.m.at(i, jj),
            paint,
        );
        ui.add_space(10.0);
        matrix(
            ui,
            ("K (B)", "N/m"),
            lb.clone(),
            lb.clone(),
            (&gb, &gb),
            |i, jj| b.k.at(i, jj),
            paint,
        );
        ui.add_space(10.0);
        matrix(
            ui,
            ("M (B)", "kg"),
            lb.clone(),
            lb.clone(),
            (&gb, &gb),
            |i, jj| b.m.at(i, jj),
            paint,
        );
    });

    // 2. Modes of each
    heading(ui, "2. The modes of each, on its own");
    text(
        ui,
        "Kφ̃ = ω²Mφ̃ for each subsystem. The eigenproblem fixes each mode's <i>shape</i> but not its size: any \
         multiple of φ̃ is the same mode.",
    );
    for (sub, r) in [(a, ra), (b, rb)] {
        let freqs: Vec<String> = sub
            .fn_hz()
            .iter()
            .enumerate()
            .map(|(kk, f)| {
                let t = format!("{}{}: {} Hz", sub.name, kk + 1, g(*f));
                if kk == r { format!("<b>{t}</b>") } else { t }
            })
            .collect();
        text(
            ui,
            &format!(
                "{}: {}. Coupled here: {}{} (ω = {} rad/s).",
                sub.name,
                freqs.join(", "),
                sub.name,
                r + 1,
                g(sub.omegas[r])
            ),
        );
    }

    // 3. Scaling
    let phi_a = a.mode(ra);
    let phi_b = b.mode(rb);
    let diag = |x: &vib_kernels::linalg::Mat| -> Vec<f64> { (0..x.rows).map(|i| x.at(i, i)).collect() };
    let (ma, mb) = (diag(&a.m), diag(&b.m));
    heading(
        ui,
        "3. Giving each mode a size: generalized mass and mass normalization",
    );
    text(
        ui,
        "Pick a scale, φ̃, dimensionless. Its <b>generalized mass</b> φ̃<sup>T</sup>Mφ̃ = Σ m<sub>i</sub>φ̃<sub>i</sub>² is \
         in kg, and depends on the scale. The <b>mass-normalized</b> mode divides the shape by its square root, φ = \
         φ̃/√(φ̃<sup>T</sup>Mφ̃), so φ<sup>T</sup>Mφ = 1 whatever φ̃ was, and φ is in <b>1/√kg</b>.",
    );
    text(
        ui,
        &format!("<b>A{}</b>, scaled to 1 at its tip x{j} (the interface):", ra + 1),
    );
    let msq = |mm: &[f64], p: &[f64]| -> Vec<f64> { mm.iter().zip(p).map(|(m, p)| m * p * p).collect() };
    vec_table(
        ui,
        "A scaled",
        &[
            "",
            "m<sub>i</sub> [kg]",
            "φ̃<sub>i</sub>",
            "m<sub>i</sub>φ̃<sub>i</sub>² [kg]",
            "φ<sub>i</sub> = φ̃<sub>i</sub>/√(φ̃<sup>T</sup>Mφ̃) [1/√kg]",
        ],
        &[&ma, &s.psi_a, &msq(&ma, &s.psi_a), &phi_a],
        &la,
        &[
            String::new(),
            String::new(),
            format!("φ̃<sup>T</sup>Mφ̃ = {}", g(s.gm_a)),
            String::new(),
        ],
        Some(j - 1),
    );
    text(
        ui,
        &format!("<b>B{}</b>, scaled to 1 at its largest entry, {}:", rb + 1, lb[s.peak]),
    );
    vec_table(
        ui,
        "B scaled",
        &[
            "",
            "m<sub>i</sub> [kg]",
            "φ̃<sub>i</sub>",
            "m<sub>i</sub>φ̃<sub>i</sub>² [kg]",
            "φ<sub>i</sub> [1/√kg]",
        ],
        &[&mb, &s.psi_b, &msq(&mb, &s.psi_b), &phi_b],
        &lb,
        &[
            String::new(),
            String::new(),
            format!("φ̃<sup>T</sup>Mφ̃ = {}", g(s.gm_b)),
            String::new(),
        ],
        None,
    );

    // 4. How the joint loads each subsystem
    heading(ui, "4. How the joint loads each subsystem");
    text(
        ui,
        "A mode's mass depends on <i>where and how</i> it is pushed. Write the load on the subsystem as a vector \
         times one number, and project the mode on that vector: that is the mode's <b>participation</b>. The two \
         sides of this joint are loaded in different ways.",
    );
    let e_tip: Vec<f64> = (0..j).map(|i| if i + 1 == j { 1.0 } else { 0.0 }).collect();
    text(
        ui,
        &format!(
            "<b>A is loaded at one point.</b> B pushes on A with the interface force F, on A's tip x{j} only. The load \
             is F·<b>e</b><sub>tip</sub>, with <b>e</b><sub>tip</sub> = [{}]<sup>T</sup>: a <i>point load vector</i>, 1 at \
             the loaded DOF and 0 elsewhere.",
            e_tip
                .iter()
                .map(|v| if *v != 0.0 { "1" } else { "0" })
                .collect::<Vec<_>>()
                .join(", ")
        ),
    );
    let r_text = if kj > 0.0 {
        format!(
            "K<sub>B</sub><b>r</b> = k<sub>{}</sub><b>e</b><sub>1</sub> = [{}]<sup>T</sup> gives <b>r</b> = [{}]<sup>T</sup>",
            j + 1,
            joined(&s.rhs),
            joined(&s.r)
        )
    } else {
        format!(
            "k<sub>{}</sub> = 0, so B floats and any base motion leaves it where it is; its rigid motion is still \
             <b>r</b> = <b>1</b>",
            j + 1
        )
    };
    text(
        ui,
        &format!(
            "<b>B is loaded by moving its base.</b> When the base moves by u, B's masses follow it by <b>r</b>u plus \
             the mode's own motion. <b>r</b> is the <b>influence (direction) vector</b>: each DOF's static displacement \
             for a unit base motion in the direction of excitation. The base pulls on B only through k<sub>{}</sub> on \
             its first mass, so {r_text}: every mass moves with the base, as a rigid body. In a 3-D model each node \
             would have x, y and z DOFs, and <b>r</b> for a shake along x would have 1 at the x DOFs and 0 at the y and \
             z DOFs (and lever arms for rotations). The chain has only x DOFs, so there is only the one direction and \
             <b>r</b> = <b>1</b>. Moving the base accelerates every mass, so the load on B is inertial, \
             −M<sub>B</sub><b>r</b>ü: spread over <i>every</i> mass, in proportion to its mass.",
            j + 1
        ),
    );

    // 5. Participation
    heading(ui, "5. Participation: project the mode on the load");
    let tip_part: Vec<f64> = e_tip.iter().zip(&phi_a).map(|(e, p)| e * p).collect();
    ui.horizontal_wrapped(|ui| {
        ui.vertical(|ui| {
            text(ui, &format!("<b>A{}</b>: φ<sup>T</sup><b>e</b><sub>tip</sub>", ra + 1));
            vec_table(
                ui,
                "A part",
                &[
                    "",
                    "e<sub>tip,i</sub>",
                    "φ<sub>i</sub>",
                    "e<sub>tip,i</sub>φ<sub>i</sub>",
                ],
                &[&e_tip, &phi_a, &tip_part],
                &la,
                &[String::new(), String::new(), format!("φ<sub>tip</sub> = {}", g(s.tip))],
                Some(j - 1),
            );
        });
        ui.add_space(14.0);
        ui.vertical(|ui| {
            text(
                ui,
                &format!("<b>B{}</b>: Γ = φ<sup>T</sup>M<sub>B</sub><b>r</b>", rb + 1),
            );
            vec_table(
                ui,
                "B part",
                &[
                    "",
                    "m<sub>i</sub>",
                    "r<sub>i</sub>",
                    "φ<sub>i</sub>",
                    "m<sub>i</sub>r<sub>i</sub>φ<sub>i</sub>",
                ],
                &[&mb, &s.r, &phi_b, &s.part_b],
                &lb,
                &[
                    String::new(),
                    String::new(),
                    String::new(),
                    format!("Γ = {}", g(s.gamma)),
                ],
                None,
            );
        });
    });
    text(
        ui,
        "This is why only <b>one entry</b> of φ counts for A: the point load vector is zero at every DOF but the tip, \
         so the projection keeps φ<sub>tip</sub> alone. For B the load is at every mass, so every entry counts, \
         weighted by its mass: Γ = Σ m<sub>i</sub>r<sub>i</sub>φ<sub>i</sub>. Units: φ<sub>tip</sub> in 1/√kg; Γ in \
         (kg)(1)(1/√kg) = √kg.",
    );

    // 6. From participation to the oscillator's mass
    heading(ui, "6. From participation to the oscillator's mass");
    text(
        ui,
        &format!(
            "<b>A: m<sub>a</sub> = 1/φ<sub>tip</sub>²</b>. With the modal coordinate q (x = φq), the mode obeys q̈ + ω²q = \
             φ<sub>tip</sub>F, and the joint sees the tip move by u<sub>a</sub> = φ<sub>tip</sub>q. Multiply by \
             φ<sub>tip</sub>: ü<sub>a</sub> + ω²u<sub>a</sub> = φ<sub>tip</sub>²F, which is an oscillator of mass \
             1/φ<sub>tip</sub>². The participation appears <i>twice</i> (in how F drives q, and in how q moves the tip) \
             and <i>divides</i>: a large tip motion per unit q makes the mode look light.<br>&nbsp;&nbsp;m<sub>tip</sub> \
             = 1/φ<sub>tip</sub>² = 1/{}² = <b>{} kg</b> = φ̃<sup>T</sup>Mφ̃ of step 3 ({} kg): the tip-scaled shape's \
             generalized mass. Normalizing put the whole mode's mass into the tip entry, and squaring and inverting it \
             gets that mass back.",
            g(s.tip),
            g(s.m_tip),
            g(s.gm_a)
        ),
    );
    text(
        ui,
        &format!(
            "<b>B: m<sub>b</sub> = Γ²</b>. The base motion drives the mode, q̈ + ω²q = −Γü, and the mode pushes back on \
             the base with Γq̈ (on top of m<sub>B</sub>ü for B moving rigidly). With y = q/Γ this is ÿ + ω²y = −ü and a \
             base force Γ²ÿ + m<sub>B</sub>ü: an oscillator of mass Γ² on the base. The participation again appears \
             twice (driving and pushing back) and here <i>multiplies</i>.<br>&nbsp;&nbsp;m<sub>eff</sub> = Γ² = {}² = \
             <b>{} kg</b>; scale-free, (φ̃<sup>T</sup>M<b>r</b>)²/(φ̃<sup>T</sup>Mφ̃) = {}²/{} = {} kg.",
            g(s.gamma),
            g(s.gamma * s.gamma),
            g(s.psi_mr),
            g(s.gm_b),
            g(s.psi_mr * s.psi_mr / s.gm_b)
        ),
    );
    let eff = b.effective_masses();
    let total: f64 = eff.iter().sum();
    text(
        ui,
        &format!(
            "Every mode of B, with its share. They add up to <b>r</b><sup>T</sup>M<sub>B</sub><b>r</b> = m<sub>B</sub> = {} \
             kg:",
            g(b.total_mass())
        ),
    );
    let share: Vec<f64> = eff.iter().map(|e| e / b.total_mass()).collect();
    vec_table(
        ui,
        "B modes",
        &["Mode", "f [Hz]", "Γ [√kg]", "Γ² [kg]", "share"],
        &[&b.fn_hz(), &b.participation(), &eff, &share],
        &(0..eff.len()).map(|kk| format!("B{}", kk + 1)).collect::<Vec<_>>(),
        &[
            String::new(),
            String::new(),
            g(total),
            number(total / b.total_mass(), 3),
        ],
        Some(rb),
    );
    text(
        ui,
        &format!(
            "Residual mass: m<sub>B</sub> − Γ² = {} − {} = <b>{} kg</b>, B's other modes moving with the base (A's tip){}",
            g(b.total_mass()),
            g(s.gamma * s.gamma),
            g(model.m_residual),
            if model.residual {
                ", added to m<sub>a</sub>."
            } else {
                "; not added here (the check box is off)."
            }
        ),
    );
    text(
        ui,
        &format!(
            "<b>For comparison, A's effective mass</b> uses A's own base motion, <b>r</b><sub>A</sub> = <b>1</b>: \
             Γ<sub>A</sub> = Σ m<sub>i</sub>φ<sub>i</sub> = {} √kg, Γ<sub>A</sub>² = <b>{} kg</b>, against m<sub>tip</sub> = \
             {} kg. It projects A's mode on a load at every mass, but the joint loads A at its tip only{}",
            g(s.gamma_a),
            g(s.gamma_a * s.gamma_a),
            g(s.m_tip),
            if model.a_mass == "effective" {
                " (and it is the mass in use now: <i>Mass of A's oscillator</i> is set to the effective mass)."
            } else {
                "."
            }
        ),
    );

    // 7. The oscillators
    let (oa, ob) = (&model.osc_a, &model.osc_b);
    let (ca, cb) = (a.modal_damping()[ra], b.modal_damping()[rb]);
    heading(ui, "7. The two oscillators");
    let ma_text = if model.residual {
        format!(
            "; m<sub>a</sub> = {} + {} (residual) = <b>{} kg</b>",
            g(oa.m),
            g(model.m_residual),
            g(model.m_a())
        )
    } else {
        format!("; m<sub>a</sub> = <b>{} kg</b>", g(model.m_a()))
    };
    text(
        ui,
        &format!(
            "Each keeps its mode's frequency and modal damping: k = mω², c = m·φ<sup>T</sup>Cφ (= 2ζωm).<br>&nbsp;&nbsp;A{}: \
             m = {} kg, k<sub>a</sub> = {} × {}² = <b>{} N/m</b>, φ<sup>T</sup>C<sub>A</sub>φ = {} 1/s, c<sub>a</sub> = \
             <b>{} N·s/m</b>{ma_text}<br>&nbsp;&nbsp;B{}: m<sub>b</sub> = <b>{} kg</b>, k<sub>b</sub> = {} × {}² = <b>{} \
             N/m</b>, φ<sup>T</sup>C<sub>B</sub>φ = {} 1/s, c<sub>b</sub> = <b>{} N·s/m</b>",
            ra + 1,
            g(oa.m),
            g(oa.m),
            g(a.omegas[ra]),
            g(oa.k),
            g(ca),
            g(oa.c),
            rb + 1,
            g(ob.m),
            g(ob.m),
            g(b.omegas[rb]),
            g(ob.k),
            g(cb),
            g(ob.c)
        ),
    );

    // 8. The 2-DOF model
    let l2 = vec!["u_a".to_string(), "u_b".to_string()];
    heading(ui, "8. The 2-DOF model");
    text(
        ui,
        "ground — k<sub>a</sub>, c<sub>a</sub> — m<sub>a</sub> — k<sub>b</sub>, c<sub>b</sub> — m<sub>b</sub>, assembled \
         like a 2-mass chain:",
    );
    row(ui, &mut |ui| {
        for (x, t, u) in [(&model.k, "K", "N/m"), (&model.c, "C", "N·s/m"), (&model.m, "M", "kg")] {
            matrix(
                ui,
                (t, u),
                l2.clone(),
                l2.clone(),
                (&gq, &gq),
                |i, jj| x.at(i, jj),
                paint,
            );
            ui.add_space(10.0);
        }
    });
    let zs: Vec<String> = model
        .zetas
        .iter()
        .map(|z| z.map_or("overdamped".to_string(), |z| format!("{z:.4}")))
        .collect();
    let fns = model.fn_hz();
    text(
        ui,
        &format!(
            "K φ = ω² M φ gives <b>{}</b> and <b>{} Hz</b> (ζ = {}, exact, from the damped eigenvalues). The chain's \
             lowest two: {}{} Hz. μ = m<sub>b</sub>/m<sub>a</sub> = {}.",
            g(fns[0]),
            g(fns[1]),
            zs.join(", "),
            g(full.modes[0].fn_hz()),
            full.modes
                .get(1)
                .map_or(String::new(), |m| format!(" and {}", g(m.fn_hz()))),
            g(model.mass_ratio())
        ),
    );

    // 9. Rayleigh–Ritz check
    heading(ui, "9. Check: the 2-DOF model is a Rayleigh–Ritz model of the chain");
    text(
        ui,
        "The chain restricted to two shapes, x = T[u<sub>a</sub>; u<sub>b</sub>]: column 1 is A's mode scaled to 1 at the \
         tip with B carried rigidly (<b>r</b>) minus B's mode, column 2 is B's mode relative to its base, \
         Γφ<sub>B</sub>. Projecting the chain's matrices, T<sup>T</sup>MT and T<sup>T</sup>KT:",
    );
    row(ui, &mut |ui| {
        matrix(
            ui,
            ("T", ""),
            labels.clone(),
            l2.clone(),
            (&groups, &gq),
            |i, jj| s.t.at(i, jj),
            paint,
        );
        ui.add_space(10.0);
        matrix(
            ui,
            ("TᵀKT", "N/m"),
            l2.clone(),
            l2.clone(),
            (&gq, &gq),
            |i, jj| s.tk.at(i, jj),
            paint,
        );
        ui.add_space(10.0);
        matrix(
            ui,
            ("TᵀMT", "kg"),
            l2.clone(),
            l2.clone(),
            (&gq, &gq),
            |i, jj| s.tm.at(i, jj),
            paint,
        );
    });
    if s.same {
        text(
            ui,
            "These are the 2-DOF K and M of step 8 exactly: the oscillator model <i>is</i> this Rayleigh–Ritz model, so \
             its frequencies are upper bounds of the chain's lowest two. (T<sup>T</sup>MT is diagonal: B's mode, \
             relative to its base, does not share inertia with the rigid motion, since Γ·Γ − Γ²·φ<sup>T</sup>Mφ = 0.)",
        );
    } else {
        let why = if !model.residual {
            "no residual mass"
        } else {
            "A's effective mass"
        };
        text(
            ui,
            &vib_models::text::tint(
                "poor",
                &format!(
                    "These differ from the 2-DOF matrices of step 8: with {why} the oscillator model is not this \
                     Rayleigh–Ritz model, so it gives no bound."
                ),
                false,
            ),
        );
    }
}

impl Default for CouplingPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for CouplingPage {
    fn chain(&self) -> Option<&ChainSystem> {
        Some(&self.system)
    }

    fn follow_chain(&mut self, system: &ChainSystem) {
        self.set_system(system.clone());
    }

    fn has_defaults(&self) -> bool {
        true
    }

    fn defaults(&mut self) {
        let tab = self.shown.tab;
        self.apply_trial(&CouplingTrial::default());
        self.shown.tab = tab;
        self.trial_box.unpick();
    }

    fn trial_box(&mut self) -> Option<&mut crate::trials::TrialBox> {
        Some(&mut self.trial_box)
    }

    fn trial_names(&self) -> Vec<String> {
        self.trials.iter().map(|t| t.name.clone()).collect()
    }

    fn load_trial(&mut self, i: usize) {
        let t = self.trials[i].clone();
        self.apply_trial(&t);
        self.trial_box.show_note(i);
    }

    fn step_trial(&mut self, by: i32) {
        let run = self.trial_box.step(by);
        self.act(run.into_iter().collect());
    }

    fn tab_names(&self) -> Vec<String> {
        TABS.iter().map(|t| t.to_string()).collect()
    }

    fn set_tab(&mut self, i: usize) {
        self.shown.tab = i.min(TABS.len() - 1);
    }

    fn practice_state(&self) -> Option<&dyn std::any::Any> {
        Some(&self.practice)
    }

    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<CouplingTrial>()
            .expect("Modal coupling's setup is its state");
        self.apply_trial(t);
    }

    fn frame(&mut self, dt: f64) {
        self.wall += dt;
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = paint_of(theme);
        present::left("coupling controls")
            .resizable(true)
            .default_size(560.0)
            .size_range(420.0..=700.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui, &paint));
            });
        egui::CentralPanel::default().show(ui, |ui| self.tabs(ui, &paint));
        if self.shown.tab == TAB_SHAPES && !self.views.shapes.is_empty() {
            ui.ctx().request_repaint(); // the shapes swing
        }
    }
}
