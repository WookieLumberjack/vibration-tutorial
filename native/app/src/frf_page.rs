//! FRF matrix, ported (#689 item 14, port step 3): every receptance H_jk of the course's chain, and how its modes
//! and forces build it up, as `gui/frf_matrix.py` is. What each panel shows is `vib_models::frf_views`' and
//! `frf_forces`' (golden-checked against the Python); this binds the controls to the state (`FrfTrial`) and draws.
//!
//! Left: the number of masses, what the plots show and which expansion splits H into modal terms; the terms summed
//! (each ticked or not, all or none, the first so many); the response and the forces; then the Things to try
//! (`native/data/frf_page.json`, the Python's). Center: the N × N grid, row j the response x_j, column k the force
//! at m_k; click a cell to select it, Ctrl+click more in its row to add their forces. Right: Selected (the cell large,
//! its terms, their sum and the full solution, the band where they differ shaded), Antiresonances, Forces (a force
//! worked back from a noisy sensor) and Theory.
//!
//! The page follows the course's chain (`Page::chain`): the Simulation page edits it, a trial here replaces it. The
//! run bar builds H mode by mode (Build H), as the Python's does.
//!
//! Working on it: `tests/frf_page.rs` runs it headless (every trial, a cell picked, the terms built up, each tab,
//! the Forces tab's α buttons, Defaults, every control named).

use std::collections::HashMap;

use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke, Vec2};
use egui_plot::{HLine, LineStyle, MarkerShape, PlotPoints, Points, Polygon, VLine};
use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::force_id::{self as fid, Method, Output, SAMPLES, Shape};
use vib_models::frf_forces::{
    FLOOR, ForceView, Identified, LCurveView, PicardView, force_view, identify, lcurve_view, picard_view,
};
use vib_models::frf_views::{
    AntiresonanceView, DetailView, Expansion, FrfData, FrfTrial, GridView, Quantity, antiresonance_view, detail_view,
    frf_data, grid_view, log_ticks, mode_items,
};
use vib_models::modal::{ModalResult, modal_analysis};
use vib_models::plot::Curve;
use vib_models::text::number;

use crate::controls;
use crate::data::ThemeData;
use crate::look;
use crate::page::Page;
use crate::plots::{dashed, dots, line, still};
use crate::present;
use crate::rich;
use crate::trials::{Run, TrialBox};

pub(crate) const DATA: &str = include_str!("../../data/frf_page.json");

pub const TABS: [&str; 4] = ["Selected", "Antiresonances", "Forces", "Theory"];
pub const TAB_SELECTED: usize = 0;
pub const TAB_ANTIRESONANCES: usize = 1;
pub const TAB_FORCES: usize = 2;
pub const MAX_DOF: usize = 8;
pub const BUILD_S: f64 = 0.9; // each step of the build-up
const PLOTS_PX: f32 = 480.0; // the Antiresonances tab's two plots together, at least
const FORCE_PLOT_PX: f32 = 190.0;
const THEORY: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run \
bar (F1).</p>";
const IO_NOTE: &str = "Click a plot to select it. Ctrl+click more plots in the same row, or tick more forces, to apply \
several forces at once: x<sub>j</sub> = Σ<sub>k</sub> H<sub>jk</sub>F<sub>k</sub>, the sum along the row.";
const EDIT_NOTE: &str = "Masses, springs and dampers are edited on the Simulation page.";
const PICARD_TITLE: &str = "G's singular values s<sub>i</sub> and the data's |u<sub>i</sub>ᵀy|";

/// A state from its plain JSON (`plain(FrfTrial)`, the export's).
pub fn trial(v: &Value) -> FrfTrial {
    let d = FrfTrial::default();
    let list = |k: &str| -> Vec<f64> {
        v[k].as_array()
            .map(|a| a.iter().filter_map(Value::as_f64).collect())
            .unwrap_or_default()
    };
    let indices = |k: &str| -> Vec<usize> {
        v[k].as_array()
            .map(|a| a.iter().filter_map(Value::as_u64).map(|i| i as usize).collect())
            .unwrap_or_default()
    };
    let named = |k: &str| v[k].as_str().unwrap_or("").to_string();
    FrfTrial {
        name: named("name"),
        note: named("note"),
        output: v["output"].as_u64().map_or(d.output, |i| i as usize),
        inputs: {
            let i = indices("inputs");
            if i.is_empty() { d.inputs.clone() } else { i }
        },
        quantity: Quantity::ALL
            .into_iter()
            .find(|q| q.name() == named("quantity"))
            .unwrap_or(d.quantity),
        unticked: indices("unticked"),
        damping: list("damping"),
        expansion: [Expansion::Exact, Expansion::Classical]
            .into_iter()
            .find(|e| e.name() == named("expansion"))
            .unwrap_or(d.expansion),
        show_terms: v["show_terms"].as_bool().unwrap_or(false),
        stiffness: list("stiffness"),
        shape: Shape::ALL
            .into_iter()
            .find(|s| s.name() == named("shape"))
            .unwrap_or(d.shape),
        width: v["width"].as_f64().unwrap_or(d.width),
        measure: Output::ALL
            .into_iter()
            .find(|o| o.name() == named("measure"))
            .unwrap_or(d.measure),
        noise: v["noise"].as_f64().unwrap_or(d.noise),
        method: Method::ALL
            .into_iter()
            .find(|m| m.name() == named("method"))
            .unwrap_or(d.method),
        log_lam: v["log_lam"].as_f64().unwrap_or(d.log_lam),
        keep: v["keep"].as_u64().map_or(d.keep, |k| k as usize),
        tab: v["tab"].as_u64().map_or(d.tab, |t| t as usize),
    }
}

/// `t`'s Forces tab numbers as its boxes hold them (the Python's spin boxes round what they're given): log₁₀ α and
/// the noise to two decimals, the width to a whole ms.
fn boxed(t: &mut FrfTrial) {
    let round = |v: f64, places: i32| {
        let f = 10f64.powi(places);
        (v * f).round() / f
    };
    t.log_lam = round(t.log_lam, 2);
    t.noise = round(t.noise, 2);
    t.width = round(t.width * 1e3, 0) * 1e-3;
}

/// A theme role's color by name.
fn paint_of(theme: &ThemeData) -> impl Fn(&str) -> Color32 + '_ {
    move |role: &str| theme.role(role).and_then(look::color).unwrap_or(Color32::GRAY)
}

/// What every panel draws from, worked out for one state of the page.
#[derive(Clone, PartialEq)]
struct Key {
    shown: FrfTrial,
    unchecked: Vec<String>,
    generation: u64,
}

/// The Forces tab's identification and its three views.
#[derive(Clone)]
pub struct Forces {
    pub found: Identified,
    pub force: ForceView,
    pub lcurve: LCurveView,
    pub picard: PicardView,
}

pub struct FrfPage {
    pub system: ChainSystem,
    pub result: ModalResult,
    pub data: FrfData,
    generation: u64,            // the data's: a new one each time they're worked out again
    pub shown: FrfTrial,        // the state the controls show (the chain's dampers and springs are `system`'s)
    pub unchecked: Vec<String>, // the terms left out of the sum, by label (kept across a new chain, as the Python)
    pub slider: usize,          // the first terms summed
    pub building: bool,         // Build H running
    build_paused: bool,         // paused mid-build: Resume carries on from the slider, Start from one term
    build_clock: f64,
    pub trials: Vec<FrfTrial>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    views: Option<(Key, GridView, DetailView)>,
    anti: Option<(Key, AntiresonanceView)>,
    forces: Option<(Key, Result<Forces, String>)>,
    practice: FrfTrial,
}

impl FrfPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/frf_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<FrfTrial> = list.iter().map(trial).collect();
        let asks = list
            .iter()
            .map(|t| crate::trials::Ask::from_json(&t["predict"]))
            .collect();
        let trial_box = TrialBox::new(
            trials.iter().map(|t| t.name.clone()).collect(),
            trials.iter().map(|t| t.note.clone()).collect(),
            asks,
        );
        let tips = data["tips"]
            .as_object()
            .map(|o| {
                o.iter()
                    .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
                    .collect()
            })
            .unwrap_or_default();
        let system = FrfTrial::default().system();
        let result = modal_analysis(&system).expect("the default chain's modes");
        let data = frf_data(&system, &result, Expansion::Exact);
        let mut page = Self {
            slider: data.terms.len(),
            system,
            result,
            data,
            generation: 0,
            shown: FrfTrial::default(),
            unchecked: Vec::new(),
            building: false,
            build_paused: false,
            build_clock: 0.0,
            trials,
            trial_box,
            tips,
            views: None,
            anti: None,
            forces: None,
            practice: FrfTrial::default(),
        };
        page.refresh_practice();
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    // ------------------------------------------------------------- the state

    /// A new chain: its modes and terms worked out again; a new size selects H11 again (`set_system`, `refresh`).
    pub fn set_system(&mut self, system: ChainSystem) {
        if system.same_as(&self.system) {
            return;
        }
        let resized = system.n() != self.system.n();
        let Ok(result) = modal_analysis(&system) else {
            eprintln!("the chain's modes weren't found");
            return;
        };
        self.system = system;
        self.result = result;
        if resized {
            self.shown.output = 0; // H11, the worked example's
            self.shown.inputs = vec![0];
        }
        self.recompute_terms();
    }

    /// H split again by the expansion shown (`_recompute_terms`).
    fn recompute_terms(&mut self) {
        self.data = frf_data(&self.system, &self.result, self.shown.expansion);
        self.generation += 1;
        self.sync_build();
    }

    /// Which terms are summed: those whose label isn't left out (`selected_terms`).
    pub fn selected(&self) -> Vec<bool> {
        self.data
            .terms
            .iter()
            .map(|t| !self.unchecked.contains(&t.label))
            .collect()
    }

    pub fn set_ticked(&mut self, i: usize, on: bool) {
        let label = self.data.terms[i].label.clone();
        self.unchecked.retain(|l| *l != label);
        if !on {
            self.unchecked.push(label);
        }
        self.sync_build();
    }

    pub fn tick_all(&mut self, on: bool) {
        self.unchecked = if on {
            Vec::new()
        } else {
            self.data.terms.iter().map(|t| t.label.clone()).collect()
        };
        self.sync_build();
    }

    /// The first `r` terms ticked, the rest not (the slider, `_on_build`).
    pub fn set_first(&mut self, r: usize) {
        self.unchecked = self.data.terms.iter().skip(r).map(|t| t.label.clone()).collect();
        self.slider = r;
        self.sync_build();
    }

    /// The slider at how many terms are ticked, when they're the first ones; otherwise a pick of its own
    /// (`_sync_build`).
    fn sync_build(&mut self) {
        if let Some(r) = self.first_ticked() {
            self.slider = r;
        }
        self.slider = self.slider.min(self.data.terms.len());
    }

    /// How many terms are ticked, if they're the first ones.
    fn first_ticked(&self) -> Option<usize> {
        let on = self.selected();
        let r = on.iter().filter(|s| **s).count();
        on[..r].iter().all(|s| *s).then_some(r)
    }

    pub fn build_count(&self) -> String {
        match self.first_ticked() {
            Some(r) => format!("{r} of {}", self.data.terms.len()),
            None => "a pick".into(),
        }
    }

    /// A cell clicked: selected, or (Ctrl, in the output's row) its force added or taken away (`_on_cell`).
    pub fn pick_cell(&mut self, j: usize, k: usize, add: bool) {
        if add && j == self.shown.output {
            let mut inputs = self.shown.inputs.clone();
            if let Some(i) = inputs.iter().position(|x| *x == k) {
                inputs.remove(i);
            } else {
                inputs.push(k);
                inputs.sort_unstable();
            }
            self.shown.inputs = if inputs.is_empty() { vec![k] } else { inputs };
        } else {
            self.shown.output = j;
            self.shown.inputs = vec![k];
        }
    }

    /// A force's box ticked or not (`_on_input_toggled`): at least one force stays.
    pub fn set_input(&mut self, k: usize, on: bool) {
        let mut inputs: Vec<usize> = self.shown.inputs.iter().copied().filter(|x| *x != k).collect();
        if on {
            inputs.push(k);
            inputs.sort_unstable();
        }
        if !inputs.is_empty() {
            self.shown.inputs = inputs;
        }
    }

    pub fn set_expansion(&mut self, e: Expansion) {
        if e != self.shown.expansion {
            self.shown.expansion = e;
            self.recompute_terms();
        }
    }

    /// Trial `t` set up: its chain (handed to the course's), cells, quantity, terms and tab (`apply_trial`).
    pub fn apply_trial(&mut self, t: &FrfTrial) {
        self.unchecked.clear();
        self.shown = FrfTrial {
            name: String::new(),
            note: String::new(),
            ..t.clone()
        };
        boxed(&mut self.shown);
        let system = t.system();
        if system.same_as(&self.system) {
            self.recompute_terms(); // its expansion
        } else {
            self.set_system(system);
        }
        self.unchecked = self
            .data
            .terms
            .iter()
            .filter(|term| term.mode.is_some_and(|m| t.unticked.contains(&m)))
            .map(|term| term.label.clone())
            .collect();
        self.stop_build();
        self.sync_build();
        self.shown.output = t.output.min(self.system.n() - 1);
        self.shown.inputs = t.inputs.clone();
    }

    /// The page's cell, what it shows and the modes left out, as a trial: what a practice spec checks
    /// (`practice_state`).
    fn refresh_practice(&mut self) {
        let mut unticked: Vec<usize> = self
            .data
            .terms
            .iter()
            .filter(|t| self.unchecked.contains(&t.label))
            .filter_map(|t| t.mode)
            .collect();
        unticked.sort_unstable();
        unticked.dedup();
        let mut inputs = self.shown.inputs.clone();
        inputs.sort_unstable();
        self.practice = FrfTrial {
            inputs,
            unticked,
            damping: self.system.damping().to_vec(),
            stiffness: self.system.stiffness().to_vec(),
            ..self.shown.clone()
        };
    }

    pub fn practice(&self) -> &FrfTrial {
        &self.practice
    }

    // ------------------------------------------------------------- building H up

    /// Back at Start (a build run to its end, a new trial) (`_stop_build`).
    fn stop_build(&mut self) {
        self.building = false;
        self.build_paused = false;
        self.build_clock = 0.0;
    }

    fn build_step(&mut self) {
        let max = self.data.terms.len();
        if self.slider >= max {
            self.stop_build();
            return;
        }
        self.set_first(self.slider + 1);
        if self.slider >= max {
            self.stop_build();
        }
    }

    // ------------------------------------------------------------- the views

    fn key(&self) -> Key {
        Key {
            shown: self.shown.clone(),
            unchecked: self.unchecked.clone(),
            generation: self.generation,
        }
    }

    /// The grid and the selected cell, worked out again if the state changed.
    pub fn views(&mut self) -> (GridView, DetailView) {
        let key = self.key();
        if self.views.as_ref().is_none_or(|(k, _, _)| *k != key) {
            let sel = self.selected();
            let s = &self.shown;
            let grid = grid_view(&self.data, s.quantity, &sel, s.show_terms);
            let detail = detail_view(&self.data, s.quantity, s.output, &s.inputs, &sel);
            self.views = Some((key, grid, detail));
        }
        let (_, g, d) = self.views.as_ref().expect("just worked out");
        (g.clone(), d.clone())
    }

    pub fn antiresonances(&mut self) -> AntiresonanceView {
        let key = self.key();
        if self.anti.as_ref().is_none_or(|(k, _)| *k != key) {
            let mut inputs = self.shown.inputs.clone();
            inputs.sort_unstable();
            let view = antiresonance_view(&self.system, &self.result, &self.data, self.shown.output, &inputs);
            self.anti = Some((key, view));
        }
        self.anti.as_ref().expect("just worked out").1.clone()
    }

    /// The Forces tab's identification, worked out again if the state changed (`_draw_forces`).
    pub fn identified(&mut self) -> Result<Forces, String> {
        self.refresh_practice();
        let key = self.key();
        if self.forces.as_ref().is_none_or(|(k, _)| *k != key) {
            let state = self.practice.clone();
            let found = identify(&state, &self.system)
                .map(|found| Forces {
                    force: force_view(&state, &found),
                    lcurve: lcurve_view(&found),
                    picard: picard_view(&state, &found),
                    found,
                })
                .map_err(|e| e.to_string());
            self.forces = Some((key, found));
        }
        self.forces.as_ref().expect("just worked out").1.clone()
    }

    /// Tikhonov at `lam` (`_set_lam`).
    fn set_lam(&mut self, lam: f64) {
        self.shown.method = Method::Tikhonov;
        self.shown.log_lam = lam.log10();
        boxed(&mut self.shown);
    }

    /// α at the L-curve's corner.
    pub fn lam_at_corner(&mut self) {
        if let Ok(f) = self.identified() {
            self.set_lam(f.found.curve.corner);
        }
    }

    /// α from the noise: the discrepancy principle.
    pub fn lam_from_noise(&mut self) {
        if let Ok(f) = self.identified() {
            self.set_lam(fid::discrepancy(&f.found.problem));
        }
    }

    // ------------------------------------------------------------- the left: the controls

    fn controls(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        ui.strong("FRF matrix H(Ω) = (K − Ω²M + iΩC)⁻¹");
        let mut next = None;
        egui::Grid::new("frf form")
            .num_columns(2)
            .spacing([6.0, 4.0])
            .show(ui, |ui| {
                let l = ui.label("Number of masses:");
                let mut n = self.system.n();
                let r = ui
                    .add(egui::DragValue::new(&mut n).range(1..=MAX_DOF).speed(0.05))
                    .labelled_by(l.id);
                r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Number of masses"));
                if n != self.system.n() {
                    next = self.system.resized(n).ok();
                }
                ui.end_row();
                let mut q = self.shown.quantity;
                let items: Vec<(Quantity, String)> =
                    Quantity::ALL.iter().map(|q| (*q, q.label().to_string())).collect();
                combo(ui, "quantity", "Show:", &mut q, &items, &self.tip("quantity"));
                self.shown.quantity = q;
                let mut e = self.shown.expansion;
                let items: Vec<(Expansion, String)> = [Expansion::Exact, Expansion::Classical]
                    .iter()
                    .map(|e| (*e, e.label().to_string()))
                    .collect();
                if combo(ui, "expansion", "Modal terms:", &mut e, &items, &self.tip("expansion")) {
                    self.set_expansion(e);
                }
            });
        if let Some(s) = next {
            self.set_system(s);
        }
        rich::label(ui, EDIT_NOTE, true);
        ui.separator();
        self.mode_box(ui, paint);
        ui.separator();
        self.io_box(ui, paint);
        ui.separator();
        let runs = self.trial_box.ui(ui, &self.tip("trials"));
        self.act(runs);
    }

    fn mode_box(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        ui.strong("Modes included in the sum");
        let sel = self.selected();
        let mut toggled = None;
        for (i, (text, role)) in mode_items(&self.data).into_iter().enumerate() {
            ui.horizontal(|ui| {
                let mut on = sel[i];
                let r = ui.checkbox(&mut on, "");
                let name = text.clone();
                r.widget_info(move || egui::WidgetInfo::selected(egui::Role::CheckBox, true, on, &name));
                ui.colored_label(paint(&role), "■");
                ui.label(text);
                if on != sel[i] {
                    toggled = Some((i, on));
                }
            });
        }
        if let Some((i, on)) = toggled {
            self.set_ticked(i, on);
        }
        ui.horizontal(|ui| {
            if ui.button("All").clicked() {
                self.tick_all(true);
            }
            if ui.button("None").clicked() {
                self.tick_all(false);
            }
        });
        let build_tip = self.tip("build");
        ui.horizontal(|ui| {
            let l = ui.label("First:");
            let max = self.data.terms.len();
            let mut r = self.slider;
            let resp = ui
                .add(egui::Slider::new(&mut r, 0..=max).show_value(false))
                .labelled_by(l.id);
            resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Slider, true, "Modes summed, from the first"));
            let changed = resp.changed();
            rich::tip(resp, &build_tip);
            ui.label(self.build_count());
            if changed && r != self.slider {
                self.set_first(r);
            }
        });
        let mut show = self.shown.show_terms;
        let r = ui.checkbox(&mut show, "Draw each mode's term in the grid too");
        rich::tip(r, &self.tip("show_terms"));
        self.shown.show_terms = show;
    }

    fn io_box(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        ui.strong("Response and forces");
        let n = self.system.n();
        ui.horizontal(|ui| {
            let l = ui.label("Response of:");
            let mut j = self.shown.output;
            let r = egui::ComboBox::from_id_salt("output")
                .selected_text(format!("m{}  (x{})", j + 1, j + 1))
                .width(ui.available_width().max(120.0) - 8.0)
                .show_ui(ui, |ui| {
                    for i in 0..n {
                        ui.selectable_value(&mut j, i, format!("m{}  (x{})", i + 1, i + 1));
                    }
                })
                .response
                .labelled_by(l.id);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Response of"));
            self.shown.output = j;
        });
        ui.label("Unit forces (in phase) at:");
        let mut toggled = None;
        egui::Grid::new("forces at").num_columns(4).show(ui, |ui| {
            for k in 0..n {
                ui.horizontal(|ui| {
                    let mut on = self.shown.inputs.contains(&k);
                    let before = on;
                    let r = ui.checkbox(&mut on, "");
                    let name = format!("m{}", k + 1);
                    let label = name.clone();
                    r.widget_info(move || egui::WidgetInfo::selected(egui::Role::CheckBox, true, on, &label));
                    ui.colored_label(paint(&format!("mass.{k}")), "■");
                    ui.label(name);
                    if on != before {
                        toggled = Some((k, on));
                    }
                });
                if k % 4 == 3 {
                    ui.end_row();
                }
            }
        });
        if let Some((k, on)) = toggled {
            self.set_input(k, on);
        }
        rich::label(ui, IO_NOTE, true);
    }

    fn act(&mut self, runs: Vec<Run>) {
        for run in runs {
            if let Run::Trial(i) = run {
                let t = self.trials[i].clone();
                self.apply_trial(&t);
            }
        }
    }

    // ------------------------------------------------------------- the center: the grid

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let (grid, _) = self.views();
        rich::painted(ui, &grid.title, false, paint);
        let picked = grid_ui(ui, &grid, self.shown.output, &self.shown.inputs, paint);
        if let Some((j, k, add)) = picked {
            self.pick_cell(j, k, add);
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
            TAB_SELECTED => {
                let (_, detail) = self.views();
                detail_ui(ui, &detail, paint);
            }
            TAB_ANTIRESONANCES => {
                let view = self.antiresonances();
                egui::ScrollArea::vertical()
                    .id_salt("antiresonances")
                    .auto_shrink(false)
                    .show(ui, |ui| antiresonance_ui(ui, &view, paint));
            }
            TAB_FORCES => {
                egui::ScrollArea::vertical()
                    .id_salt("forces")
                    .auto_shrink(false)
                    .show(ui, |ui| self.forces_tab(ui, paint));
            }
            _ => {
                rich::label(ui, THEORY, false);
            }
        }
    }

    fn forces_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        ui.strong("The force and its measurement");
        let (mut corner, mut noise_lam) = (false, false);
        egui::Grid::new("force form")
            .num_columns(2)
            .spacing([6.0, 4.0])
            .show(ui, |ui| {
                let mut s = self.shown.clone();
                let items: Vec<(Shape, String)> = Shape::ALL.iter().map(|v| (*v, v.label().to_string())).collect();
                combo(ui, "shape", "Force:", &mut s.shape, &items, &self.tip("shape"));
                ui.label("Lasting:");
                let mut ms = s.width * 1e3;
                if controls::Number::new("", &mut ms, (10.0, 2000.0))
                    .name("Lasting")
                    .digits(0)
                    .suffix(" ms")
                    .tip(&self.tip("width"))
                    .alone()
                    .show(ui)
                {
                    s.width = ms * 1e-3;
                }
                ui.end_row();
                let items: Vec<(Output, String)> = Output::ALL.iter().map(|v| (*v, v.label().to_string())).collect();
                combo(
                    ui,
                    "measure",
                    "Sensor reads:",
                    &mut s.measure,
                    &items,
                    &self.tip("measure"),
                );
                ui.label("Noise:");
                controls::Number::new("", &mut s.noise, (0.0, 100.0))
                    .name("Noise")
                    .digits(2)
                    .suffix(" %")
                    .tip(&self.tip("noise"))
                    .alone()
                    .show(ui);
                ui.end_row();
                let items: Vec<(Method, String)> = Method::ALL.iter().map(|v| (*v, v.label().to_string())).collect();
                combo(ui, "method", "Solved by:", &mut s.method, &items, &self.tip("method"));
                match s.method {
                    Method::Tikhonov => {
                        ui.label("log₁₀ α:");
                        controls::Number::new("", &mut s.log_lam, (-16.0, 6.0))
                            .name("log₁₀ α")
                            .digits(2)
                            .suffix("")
                            .tip(&self.tip("lam"))
                            .alone()
                            .show(ui);
                        ui.end_row();
                    }
                    Method::Tsvd => {
                        ui.label("Keep q:");
                        let mut keep = s.keep as f64;
                        if controls::Number::new("", &mut keep, (1.0, SAMPLES as f64))
                            .name("Keep q")
                            .digits(0)
                            .suffix("")
                            .tip(&self.tip("keep"))
                            .alone()
                            .show(ui)
                        {
                            s.keep = keep.round() as usize;
                        }
                        ui.end_row();
                    }
                    Method::Inverse => {}
                }
                boxed(&mut s);
                self.shown = s;
            });
        ui.horizontal(|ui| {
            corner = rich::tip(ui.button("α at the corner"), &self.tip("corner")).clicked();
            noise_lam = rich::tip(ui.button("α from the noise"), &self.tip("discrepancy")).clicked();
        });
        if corner {
            self.lam_at_corner();
        }
        if noise_lam {
            self.lam_from_noise();
        }
        match self.identified() {
            Ok(f) => forces_ui(ui, &f, paint),
            Err(e) => {
                ui.label(format!("Not identified: {e}"));
            }
        }
    }
}

/// A labeled combo box in a two-column grid, named for a screen reader; whether it changed.
fn combo<T: PartialEq + Copy>(
    ui: &mut egui::Ui,
    id: &str,
    label: &str,
    value: &mut T,
    items: &[(T, String)],
    tip: &str,
) -> bool {
    let before = *value;
    let l = ui.label(label);
    let shown = items
        .iter()
        .find(|(v, _)| v == value)
        .map_or("", |(_, t)| t.as_str())
        .to_string();
    let r = egui::ComboBox::from_id_salt(id)
        .selected_text(shown)
        .width(ui.available_width().max(150.0) - 8.0)
        .show_ui(ui, |ui| {
            for (v, text) in items {
                ui.selectable_value(value, *v, text.as_str());
            }
        })
        .response
        .labelled_by(l.id);
    let name = label.trim_end_matches(':').to_string();
    r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::ComboBox, true, &name));
    rich::tip(r, tip);
    ui.end_row();
    *value != before
}

// ------------------------------------------------------------- the grid, painted

const ROW_LABEL_PX: f32 = 26.0;
const AXIS_PX: f32 = 44.0;
const HEADER_PX: f32 = 18.0;
const BOTTOM_PX: f32 = 16.0;
const FOOTER_PX: f32 = 16.0;
const GAP_PX: f32 = 4.0;
const TICK_PX: f32 = 9.0;

/// The ticks of a cell's y axis, in its view units: decades on a log one, 180° on a phase, about three otherwise.
fn grid_y_ticks(q: Quantity, range: (f64, f64)) -> Vec<(f64, String)> {
    let (lo, hi) = range;
    match q {
        Quantity::Magnitude => {
            let step = ((hi - lo) / 4.0).ceil().max(1.0) as i64;
            ((lo.ceil() as i64)..=(hi.floor() as i64))
                .filter(|e| e.rem_euclid(step) == 0)
                .map(|e| (e as f64, decade(e)))
                .collect()
        }
        Quantity::Phase => {
            let step = if hi - lo > 540.0 { 360.0 } else { 180.0 };
            let mut v = (lo / step).ceil() * step;
            let mut out = Vec::new();
            while v <= hi {
                out.push((v, number(v, 3)));
                v += step;
            }
            out
        }
        _ => {
            let raw = (hi - lo) / 3.0;
            if raw.is_nan() || raw <= 0.0 {
                return Vec::new();
            }
            let unit = 10f64.powf(raw.log10().floor());
            let step = [1.0, 2.0, 5.0, 10.0]
                .iter()
                .map(|f| f * unit)
                .find(|s| *s >= raw)
                .unwrap_or(10.0 * unit);
            let mut v = (lo / step).ceil() * step;
            let mut out = Vec::new();
            while v <= hi + 1e-12 * step {
                out.push((v, number(if v.abs() < 1e-9 * step { 0.0 } else { v }, 2)));
                v += step;
            }
            out
        }
    }
}

/// A power of ten as pyqtgraph's log axis writes it: 0.0001 to 10000 in figures, 10ⁿ beyond.
fn decade(e: i64) -> String {
    match e {
        -4..=-1 => format!("0.{}1", "0".repeat((-e - 1) as usize)),
        0..=4 => format!("1{}", "0".repeat(e as usize)),
        _ => {
            let digits: String = e
                .to_string()
                .chars()
                .map(|c| match c {
                    '-' => '⁻',
                    d => ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'][d.to_digit(10).unwrap_or(0) as usize],
                })
                .collect();
            format!("10{digits}")
        }
    }
}

/// A polyline broken where its values aren't finite.
fn runs(points: impl Iterator<Item = Option<Pos2>>) -> Vec<Vec<Pos2>> {
    let mut out = vec![Vec::new()];
    for p in points {
        match p {
            Some(p) => out.last_mut().expect("one").push(p),
            None => {
                if !out.last().expect("one").is_empty() {
                    out.push(Vec::new());
                }
            }
        }
    }
    out.retain(|r| r.len() > 1);
    out
}

/// The N × N grid (`FrfGrid`): each cell's full solution, the sum and the terms it draws, the selected cells
/// outlined; a click picks a cell (Ctrl: adds its force in the row).
fn grid_ui(
    ui: &mut egui::Ui,
    view: &GridView,
    output: usize,
    inputs: &[usize],
    paint: &dyn Fn(&str) -> Color32,
) -> Option<(usize, usize, bool)> {
    let n = view.full[0].len();
    let size = ui.available_size();
    let (area, response) = ui.allocate_exact_size(size.max(Vec2::new(200.0, 200.0)), Sense::hover());
    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::Role::Image, true, "The FRF matrix: each force to each response")
    });
    let painter = ui.painter_at(area);
    let text = ui.visuals().text_color();
    let small = egui::FontId::proportional(TICK_PX);
    let label_font = egui::FontId::proportional(11.0);
    let left = area.left() + ROW_LABEL_PX + AXIS_PX;
    let top = area.top() + HEADER_PX;
    let cell_w = ((area.right() - left - GAP_PX * (n as f32 - 1.0)) / n as f32).max(10.0);
    let cell_h = ((area.bottom() - top - BOTTOM_PX - FOOTER_PX - GAP_PX * (n as f32 - 1.0)) / n as f32).max(10.0);
    let cell = |j: usize, k: usize| {
        Rect::from_min_size(
            Pos2::new(left + k as f32 * (cell_w + GAP_PX), top + j as f32 * (cell_h + GAP_PX)),
            Vec2::new(cell_w, cell_h),
        )
    };
    let x0 = view.freqs[0].log10();
    let x1 = view.freqs[view.freqs.len() - 1].log10();
    let (y0, y1) = view.y_range;
    let log_y = view.quantity == Quantity::Magnitude;
    let at = |rect: Rect, x: f64, y: f64| -> Option<Pos2> {
        let y = if log_y {
            if y > 0.0 { y.log10() } else { return None }
        } else {
            y
        };
        if !y.is_finite() {
            return None;
        }
        let u = ((x - x0) / (x1 - x0)) as f32;
        let v = ((y - y0) / (y1 - y0)) as f32;
        Some(Pos2::new(
            rect.left() + u * rect.width(),
            rect.bottom() - v * rect.height(),
        ))
    };
    let xs: Vec<f64> = view.freqs.iter().map(|f| f.log10()).collect();
    let corner = view.quantity.axis_label().to_string();
    crate::shown::record("label", &corner);
    painter.text(
        area.left_top(),
        egui::Align2::LEFT_TOP,
        corner,
        egui::FontId::proportional(10.0),
        text,
    );
    let (border, tint, strong, force) = (
        paint("cell_border"),
        paint("diagonal_tint"),
        paint("strong"),
        paint("force"),
    );
    let y_ticks = grid_y_ticks(view.quantity, view.y_range);
    let mantissas: &[u32] = if n <= 4 { &[1, 2, 5] } else { &[1] };
    let [major, minor] = log_ticks(view.freqs[0], view.freqs[view.freqs.len() - 1], mantissas);
    let mut picked = None;
    for k in 0..n {
        let head = format!("F at m{}", k + 1);
        crate::shown::record("label", &head);
        let r = cell(0, k);
        painter.text(
            Pos2::new(r.center().x, area.top() + HEADER_PX / 2.0),
            egui::Align2::CENTER_CENTER,
            head,
            label_font.clone(),
            paint(&format!("mass.{k}")),
        );
    }
    for j in 0..n {
        let r = cell(j, 0);
        let row = format!("x{}", j + 1);
        crate::shown::record("label", &row);
        painter.text(
            Pos2::new(area.left() + ROW_LABEL_PX / 2.0, r.center().y),
            egui::Align2::CENTER_CENTER,
            row,
            label_font.clone(),
            paint(&format!("mass.{j}")),
        );
        for (y, label) in &y_ticks {
            if let Some(p) = at(r, x0, if log_y { 10f64.powf(*y) } else { *y }) {
                painter.line_segment(
                    [Pos2::new(r.left() - 3.0, p.y), Pos2::new(r.left(), p.y)],
                    Stroke::new(1.0, text),
                );
                painter.text(
                    Pos2::new(r.left() - 5.0, p.y),
                    egui::Align2::RIGHT_CENTER,
                    label,
                    small.clone(),
                    text,
                );
            }
        }
        for k in 0..n {
            let rect = cell(j, k);
            if j == k {
                painter.rect_filled(rect, 0.0, tint);
            }
            let clip = painter.with_clip_rect(rect.intersect(area));
            for (role, values) in view.terms.iter().flatten() {
                let color = paint(role);
                for run in runs(xs.iter().zip(values).map(|(x, v)| at(rect, *x, v[j][k]))) {
                    clip.add(egui::Shape::line(run, Stroke::new(1.0, color)));
                }
            }
            for run in runs(xs.iter().zip(&view.full).map(|(x, v)| at(rect, *x, v[j][k]))) {
                clip.add(egui::Shape::line(run, Stroke::new(1.0, strong)));
            }
            for run in runs(xs.iter().zip(&view.total).map(|(x, v)| at(rect, *x, v[j][k]))) {
                clip.extend(egui::Shape::dashed_line(&run, Stroke::new(1.0, force), 5.0, 3.0));
            }
            let picked_here = j == output && inputs.contains(&k);
            let stroke = if picked_here {
                Stroke::new(3.0, force)
            } else {
                Stroke::new(1.0, border)
            };
            painter.rect_stroke(rect, 0.0, stroke, egui::StrokeKind::Inside);
            let click = ui.interact(rect, ui.scope_id().with(("frf cell", j, k)), Sense::click());
            if click.clicked() {
                picked = Some((j, k, ui.input(|i| i.modifiers.command)));
            }
        }
    }
    for k in 0..n {
        let r = cell(n - 1, k);
        for (x, label) in major.iter().chain(&minor) {
            let u = ((x - x0) / (x1 - x0)) as f32;
            let px = r.left() + u * r.width();
            let long = !label.is_empty();
            painter.line_segment(
                [
                    Pos2::new(px, r.bottom()),
                    Pos2::new(px, r.bottom() + if long { 4.0 } else { 2.0 }),
                ],
                Stroke::new(1.0, text),
            );
            if long {
                painter.text(
                    Pos2::new(px, r.bottom() + 4.0),
                    egui::Align2::CENTER_TOP,
                    label,
                    small.clone(),
                    text,
                );
            }
        }
    }
    let footer = "Frequency [Hz]";
    crate::shown::record("label", footer);
    let last = cell(n - 1, 0).union(cell(n - 1, n - 1));
    painter.text(
        Pos2::new(last.center().x, last.bottom() + BOTTOM_PX + FOOTER_PX / 2.0),
        egui::Align2::CENTER_CENTER,
        footer,
        egui::FontId::proportional(10.0),
        text,
    );
    picked
}

// ------------------------------------------------------------- the plots

/// The finite (and, on a log axis, positive) runs of `ys` against `xs`, each its own curve.
fn finite_runs(xs: &[f64], ys: &[f64], log_y: bool) -> Vec<Curve> {
    let mut out = Vec::new();
    let mut run = (Vec::new(), Vec::new());
    for (x, y) in xs.iter().zip(ys) {
        if y.is_finite() && (!log_y || *y > 0.0) {
            run.0.push(*x);
            run.1.push(*y);
        } else if !run.0.is_empty() {
            out.push(Curve::new(std::mem::take(&mut run.0), std::mem::take(&mut run.1)));
        }
    }
    if !run.0.is_empty() {
        out.push(Curve::new(run.0, run.1));
    }
    out
}

/// Phase ticks: every 90°, or 180° over a wide range (`set_phase_ticks`).
fn phase_ticks(range: (f64, f64)) -> Vec<f64> {
    let step = if range.1 - range.0 > 540.0 { 180.0 } else { 90.0 };
    let mut v = (range.0 / step).ceil() * step;
    let mut out = Vec::new();
    while v <= range.1 {
        out.push(v);
        v += step;
    }
    out
}

/// The selected cell large (`FrfDetail`): its header, then its two panels.
fn detail_ui(ui: &mut egui::Ui, view: &DetailView, paint: &dyn Fn(&str) -> Color32) {
    rich::painted(ui, &view.header, false, paint);
    let f = view.freqs.clone();
    let span = (f[0].log10(), f[f.len() - 1].log10());
    let total = (ui.available_height() - 8.0).max(300.0);
    let (strong, force) = (paint("strong"), paint("force"));
    for (i, panel) in view.panels.iter().enumerate() {
        let log_y = panel.quantity == Quantity::Magnitude;
        let logs = (true, log_y);
        let height = if i == 0 { total * 0.6 - 4.0 } else { total * 0.4 - 4.0 };
        let x_label = if i == 1 { "Frequency (Hz)" } else { "" };
        let mut plot = still(
            ui,
            &format!("frf detail {i}"),
            height,
            x_label,
            panel.quantity.axis_label(),
        )
        .logs(true, log_y)
        .y_unprefixed();
        if i == 0 {
            plot = plot.legend();
        }
        if panel.quantity == Quantity::Phase {
            plot = plot.y_ticks(&phase_ticks(panel.y_range));
        }
        let mut terms = Vec::new();
        for c in &panel.terms {
            for (k, run) in finite_runs(&f, &c.values, log_y).into_iter().enumerate() {
                terms.push(line(if k == 0 { &c.name } else { "" }, &run, paint(&c.role), 1.5, logs));
            }
        }
        let mut full = Vec::new();
        for (k, run) in finite_runs(&f, &panel.full, log_y).into_iter().enumerate() {
            full.push(line(if k == 0 { "Full solution" } else { "" }, &run, strong, 2.5, logs));
        }
        for (k, run) in finite_runs(&f, &panel.total, log_y).into_iter().enumerate() {
            full.push(dashed(
                if k == 0 { "Sum of the terms shown" } else { "" },
                &run,
                force,
                2.0,
                logs,
            ));
        }
        let lines: Vec<(f64, Color32)> = view.lines.iter().map(|(fn_hz, r)| (fn_hz.log10(), paint(r))).collect();
        let worst = view.worst.map(|(lo, hi, peak)| (lo.log10(), hi.log10(), peak.log10()));
        let yr = panel.y_range;
        plot.show(ui, move |p| {
            p.set_plot_bounds_x(span.0..=span.1);
            p.set_plot_bounds_y(yr.0..=yr.1);
            if let Some((lo, hi, peak)) = worst {
                let band = vec![[lo, yr.0], [hi, yr.0], [hi, yr.1], [lo, yr.1]];
                p.polygon(
                    Polygon::new("", PlotPoints::from(band))
                        .fill_color(Color32::from_rgba_unmultiplied(force.r(), force.g(), force.b(), 40))
                        .stroke(Stroke::NONE),
                );
                p.vline(
                    VLine::new("", peak)
                        .color(force)
                        .width(1.5)
                        .style(LineStyle::Dashed { length: 8.0 }),
                );
            }
            for (x, c) in &lines {
                p.vline(VLine::new("", *x).color(*c).style(LineStyle::Dotted { spacing: 4.0 }));
            }
            for l in terms {
                p.line(l);
            }
            for l in full {
                p.line(l);
            }
        });
    }
}

/// The Antiresonances tab (`AntiresonanceTab`): the cell undamped, its terms and where they cancel; then damped,
/// the antiresonances marked.
fn antiresonance_ui(ui: &mut egui::Ui, view: &AntiresonanceView, paint: &dyn Fn(&str) -> Color32) {
    rich::painted(ui, &view.header, false, paint);
    if view.single {
        let f = view.freqs.clone();
        let span = (f[0].log10(), f[f.len() - 1].log10());
        let total = (ui.available_height() - 140.0).max(PLOTS_PX);
        let (strong, force, muted) = (paint("strong"), paint("force"), paint("muted"));
        let peaks: Vec<(f64, Color32)> = view.peaks.iter().map(|(fn_hz, r)| (fn_hz.log10(), paint(r))).collect();
        let title = "No damping: each mode's term and their sum";
        crate::shown::record("label", title);
        ui.label(egui::RichText::new(title).small());
        let mut lines = Vec::new();
        for c in &view.terms {
            for run in finite_runs(&f, &c.values, false) {
                lines.push(line("", &run, paint(&c.role), 1.5, (true, false)));
            }
        }
        for (k, run) in finite_runs(&f, &view.total, false).into_iter().enumerate() {
            lines.push(line(
                if k == 0 { "Their sum: H, undamped" } else { "" },
                &run,
                strong,
                2.5,
                (true, false),
            ));
        }
        let zeros = (!view.zeros.is_empty()).then(|| {
            Points::new(
                "Antiresonance",
                PlotPoints::from(view.zeros.iter().map(|z| [z.log10(), 0.0]).collect::<Vec<_>>()),
            )
            .shape(MarkerShape::Circle)
            .radius(4.5)
            .filled(true)
            .color(force)
        });
        let (yr, top_peaks) = (view.y_range, peaks.clone());
        still(ui, "antiresonance terms", total * 0.6 - 24.0, "", "H  [m/N]")
            .logs(true, false)
            .y_unprefixed()
            .legend()
            .show(ui, move |p| {
                p.set_plot_bounds_x(span.0..=span.1);
                p.set_plot_bounds_y(yr.0..=yr.1);
                p.hline(HLine::new("", 0.0).color(muted).width(1.0));
                for (x, c) in &top_peaks {
                    p.vline(VLine::new("", *x).color(*c).style(LineStyle::Dotted { spacing: 4.0 }));
                }
                for l in lines {
                    p.line(l);
                }
                if let Some(z) = zeros {
                    p.points(z);
                }
            });
        let title = "With the chain's damping: |H|, the antiresonances marked";
        crate::shown::record("label", title);
        ui.label(egui::RichText::new(title).small());
        let damped: Vec<_> = finite_runs(&f, &view.damped, true)
            .into_iter()
            .map(|run| line("", &run, strong, 2.0, (true, true)))
            .collect();
        let zero_lines: Vec<f64> = view.zeros.iter().map(|z| z.log10()).collect();
        let dr = view.damped_range;
        still(
            ui,
            "antiresonance damped",
            total * 0.4 - 24.0,
            "Frequency (Hz)",
            "|H|  [m/N]",
        )
        .logs(true, true)
        .y_unprefixed()
        .show(ui, move |p| {
            p.set_plot_bounds_x(span.0..=span.1);
            p.set_plot_bounds_y(dr.0..=dr.1);
            for (x, c) in &peaks {
                p.vline(VLine::new("", *x).color(*c).style(LineStyle::Dotted { spacing: 4.0 }));
            }
            for x in &zero_lines {
                p.vline(
                    VLine::new("", *x)
                        .color(force)
                        .width(1.5)
                        .style(LineStyle::Dashed { length: 8.0 }),
                );
            }
            for l in damped {
                p.line(l);
            }
        });
    }
    rich::painted(ui, &view.note, false, paint);
}

/// The Forces tab's plots (`ForcesTab.set_views`): the force against the true one, the L-curve, the Picard plot.
fn forces_ui(ui: &mut egui::Ui, f: &Forces, paint: &dyn Fn(&str) -> Color32) {
    let (strong, force, muted, fg, first) = (
        paint("strong"),
        paint("force"),
        paint("muted"),
        paint("foreground"),
        paint("mass.0"),
    );
    rich::label(ui, &f.force.title, false);
    let truth = line("", &f.force.truth, fg, 1.5, (false, false));
    let estimate = line("", &f.force.estimate, force, 2.0, (false, false));
    let t_end = f.force.truth.x[f.force.truth.x.len() - 1];
    let y_range = f.force.y_range;
    still(ui, "force", FORCE_PLOT_PX, "Time (s)", "Force  [N]")
        .y_unprefixed()
        .show(ui, move |p| {
            p.set_plot_bounds_x(0.0..=t_end);
            if let Some((lo, hi)) = y_range {
                p.set_plot_bounds_y(lo..=hi);
            }
            p.line(truth);
            p.line(estimate);
        });
    rich::label(ui, &f.force.note, false);
    let title = "The L-curve";
    crate::shown::record("label", title);
    ui.label(egui::RichText::new(title).small());
    let l = line("", &f.lcurve.curve, strong, 1.5, (true, true));
    let corner = dots("", &f.lcurve.corner, force, 5.5, true, (true, true)).shape(MarkerShape::Diamond);
    let now = (!f.lcurve.now.x.is_empty()).then(|| dots("", &f.lcurve.now, first, 4.5, true, (true, true)));
    still(ui, "lcurve", FORCE_PLOT_PX, "‖Gf − y‖", "‖f‖")
        .logs(true, true)
        .decades()
        .x_unprefixed()
        .y_unprefixed()
        .show(ui, move |p| {
            p.line(l);
            p.points(corner);
            if let Some(now) = now {
                p.points(now);
            }
        });
    rich::label(ui, &f.lcurve.note, true);
    rich::label(ui, PICARD_TITLE, false);
    let s = line("", &f.picard.singular, strong, 1.5, (false, true));
    let beta = dots("", &f.picard.data, force, 2.0, true, (false, true));
    let lam = f.picard.lam.map(|l| l.max(FLOOR).log10());
    let (lo, hi) = f.picard.y_range;
    let pad = 0.02 * (hi - lo);
    still(ui, "picard", FORCE_PLOT_PX, "i", "")
        .logs(false, true)
        .x_unprefixed()
        .show(ui, move |p| {
            p.set_plot_bounds_y(lo - pad..=hi + pad);
            p.line(s);
            p.points(beta);
            if let Some(y) = lam {
                p.hline(
                    HLine::new("", y)
                        .color(muted)
                        .width(1.2)
                        .style(LineStyle::Dashed { length: 6.0 }),
                );
            }
        });
    rich::label(ui, &f.picard.note, true);
}

impl Default for FrfPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for FrfPage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.building
    }

    /// Start (from one term), Pause or Resume the build (`_on_build_play`).
    fn set_running(&mut self, on: bool) {
        if !on {
            if self.building {
                self.building = false;
                self.build_paused = true;
            }
            return;
        }
        if !self.build_paused || self.slider >= self.data.terms.len() {
            self.set_first(1);
        }
        self.build_paused = false;
        self.building = true;
        self.build_clock = 0.0;
    }

    /// Back at rest with every term summed: H whole (`_on_build_reset`).
    fn reset(&mut self) {
        self.stop_build();
        self.set_first(self.data.terms.len());
    }

    fn started(&self) -> bool {
        self.build_paused
    }

    fn motion_label(&self) -> &str {
        "Build H"
    }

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
        self.apply_trial(&FrfTrial::default());
        self.shown.tab = tab;
        self.trial_box.unpick();
    }

    fn no_pluck(&self) -> String {
        "Nothing to pluck: Space starts the force.".into()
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
            .downcast_ref::<FrfTrial>()
            .expect("FRF matrix's setup is its state");
        self.apply_trial(t);
        self.refresh_practice();
    }

    fn frame(&mut self, dt: f64) {
        if !self.building {
            return;
        }
        self.build_clock += dt;
        while self.building && self.build_clock >= BUILD_S {
            self.build_clock -= BUILD_S;
            self.build_step();
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = paint_of(theme);
        present::left("frf controls")
            .resizable(true)
            .default_size(320.0)
            .size_range(280.0..=420.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui, &paint));
            });
        present::right("frf tabs")
            .resizable(true)
            .default_size(420.0)
            .size_range(320.0..=640.0)
            .show(ui, |ui| {
                // scrolled, so a long caption under a plot can be read (#950 A11)
                egui::ScrollArea::vertical()
                    .id_salt("tabs scroll")
                    .auto_shrink(false)
                    .show(ui, |ui| self.tabs(ui, &paint));
            });
        egui::CentralPanel::default().show(ui, |ui| self.center(ui, &paint));
        if self.building {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_secs_f64(BUILD_S / 3.0));
        }
        self.refresh_practice();
    }
}
