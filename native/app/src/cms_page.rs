//! Substructuring, ported (#689 item 14, port step 3): the course's chain cut at interface masses into substructures
//! A, B, C, … (or left whole), each reduced to its boundary DOFs and a few of its own modes by Craig–Bampton (fixed
//! interface), Rubin or MacNeal (free interface), and joined again, as `gui/substructuring.py` does. What each panel
//! shows is `vib_models::cms_views`' (golden-checked against the Python); this binds the controls to the state
//! (`CmsTrial`) and draws.
//!
//! Left: the number of masses, the method, the cuts (a button a mass), the modes kept in each substructure with the
//! Fewest and All presets; the Things to try (`native/data/cms_page.json`, the Python's); the schematic (the
//! substructures banded, the boundary masses outlined bold, the force at the tip); the summary; the table of the
//! reduced model's modes against the chain's (click a row to pick the mode); and the substructures' own modes (click
//! a row to draw it over the coupled mode it becomes, again to clear). Right: Modes & FRF, Time response and Back
//! expansion (live runs, `cms_runs`), Compare methods (all three on the same cut, and how each converges), Basis
//! (every column of T as a shape), Matrices (every step, `cms_matrices`) and Theory.
//!
//! The page follows the course's chain (`Page::chain`): the Simulation page edits it, a trial here replaces it. The
//! cuts and the modes kept are kept as the reader wants them and fitted to the chain when drawn (`fit`), so a
//! shorter chain and back puts them back; a new number of masses starts again from one substructure.
//!
//! Working on it: `tests/cms_page.rs` runs it headless (every trial, a cut, a mode picked, a component overlay, the
//! live tabs stepped, Defaults, a practice design, every control named).

use std::collections::HashMap;

use eframe::egui::{self, Align2, Color32, Pos2, Rect, Sense, Stroke, Vec2};
use egui_plot::{HLine, LineStyle, MarkerShape, PlotPoints, Points, Text, VLine};
use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::cms_views::{
    BasisView, COMPONENT_HEADERS, CONVERGENCE_NOTE, Cms, CmsTrial, ConvergenceView, Curve as ViewCurve, FrfView,
    Methods, SUB_NAMES, SchematicView, ShapeView, TAB_BASIS, TAB_COMPARE, TAB_MATRICES, TAB_MODES, TAB_RECOVERY,
    TAB_TIME, basis_view, comparison_headers, comparison_rows, component_note, component_rows, component_tips,
    convergence_view, frf_view, kept_rows, method_text, methods, methods_header, methods_headers, methods_rows,
    methods_tips, reduce, schematic_view, shape_view, summary,
};
use vib_models::forcing::ForceKind;
use vib_models::modal::{ModalResult, modal_analysis};
use vib_models::plot::Curve;
use vib_models::substructure::METHODS;
use vib_models::table::Row;

use crate::cms_runs::{RecoveryRun, TimeRun};
use crate::data::ThemeData;
use crate::look;
use crate::page::Page;
use crate::plots::{dashed, line, still};
use crate::present;
use crate::rich;
use crate::trials::{Run, TrialBox};

pub(crate) const DATA: &str = include_str!("../../data/cms_page.json");

pub const TABS: [&str; 7] = [
    "Modes & FRF",
    "Time response",
    "Back expansion",
    "Compare methods",
    "Basis (T)",
    "Matrices (step by step)",
    "Theory",
];
pub const MAX_DOF: usize = 8;
const SCHEMATIC_PX: f32 = 190.0;
const MASS_WIDTH: f64 = 0.4; // `animation.MASS_WIDTH`
const THEORY: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run \
bar (F1).</p>";
const EDIT_NOTE: &str = "Masses, springs and dampers are edited on the Simulation page.";
const SCHEMATIC_NAME: &str = "The substructures and their interfaces";

/// A state from its plain JSON (`plain(CmsTrial)`, the export's).
pub fn trial(v: &Value) -> CmsTrial {
    let d = CmsTrial::default();
    let floats = |k: &str, default: &[f64]| -> Vec<f64> {
        v[k].as_array()
            .map(|a| a.iter().filter_map(Value::as_f64).collect())
            .unwrap_or_else(|| default.to_vec())
    };
    let ints = |k: &str, default: &[usize]| -> Vec<usize> {
        v[k].as_array()
            .map(|a| a.iter().filter_map(Value::as_u64).map(|i| i as usize).collect())
            .unwrap_or_else(|| default.to_vec())
    };
    let named = |k: &str, default: &str| v[k].as_str().unwrap_or(default).to_string();
    let at = |k: &str, default: usize| v[k].as_u64().map_or(default, |i| i as usize);
    let force = match v["force"].as_str() {
        Some("STEP") => Some(ForceKind::Step),
        Some("HARMONIC") => Some(ForceKind::Harmonic),
        Some("PULSE") => Some(ForceKind::Pulse),
        _ => None,
    };
    CmsTrial {
        name: named("name", ""),
        note: named("note", ""),
        masses: floats("masses", &d.masses),
        springs: floats("springs", &d.springs),
        dampers: floats("dampers", &d.dampers),
        interfaces: ints("interfaces", &d.interfaces),
        kept: ints("kept", &d.kept),
        method: named("method", &d.method),
        tab: at("tab", d.tab),
        force,
        tune: at("tune", d.tune),
        mode: at("mode", d.mode),
    }
}

/// A theme role's color by name.
fn paint_of(theme: &ThemeData) -> impl Fn(&str) -> Color32 + '_ {
    move |role: &str| theme.role(role).and_then(look::color).unwrap_or(Color32::GRAY)
}

/// What the tabs draw, worked out with the reduction.
struct Views {
    frf: FrfView,
    basis: Option<BasisView>,
    methods: Methods,
    shape: Option<ShapeView>,
    convergence: Option<ConvergenceView>,
}

pub struct CmsPage {
    pub system: ChainSystem,
    pub full: ModalResult,
    pub shown: CmsTrial, // the controls bound to the state: the method and the tab
    interfaces_wanted: Vec<usize>,
    kept_wanted: Vec<usize>,      // per substructure, kept across changes; fitted to the chain
    pub row: usize,               // the comparison table's row picked: the mode drawn
    pub component: Option<usize>, // the component mode drawn over the coupled one, if any
    pub cms: Cms,
    views: Views,
    pub trials: Vec<CmsTrial>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    method_items: Vec<String>,
    pub time: TimeRun,
    pub recovery: RecoveryRun,
    practice: CmsTrial,
}

impl CmsPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/cms_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<CmsTrial> = list.iter().map(trial).collect();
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
        let method_items = data["methods"]
            .as_array()
            .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
            .unwrap_or_default();
        let shown = CmsTrial::default();
        let system = shown.system();
        let full = modal_analysis(&system).expect("the default chain's modes");
        let cms = reduce(&shown, full.clone(), Some(&system));
        let views = Self::views_of(&cms, 0, None);
        let mut page = Self {
            system,
            full,
            interfaces_wanted: shown.interfaces.clone(),
            kept_wanted: shown.kept_in(SUB_NAMES.len()),
            shown,
            row: 0,
            component: None,
            cms,
            views,
            trials,
            trial_box,
            tips,
            method_items,
            time: TimeRun::new(),
            recovery: RecoveryRun::new(),
            practice: CmsTrial::default(),
        };
        page.refresh();
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    // ------------------------------------------------------------- the state

    /// The chain and how it's cut and reduced, as the page's state, the cuts and modes fitted to the chain (`state`).
    pub fn state(&self) -> CmsTrial {
        let wanted = CmsTrial {
            name: String::new(),
            note: String::new(),
            interfaces: self.interfaces_wanted.clone(),
            kept: self.kept_wanted.clone(),
            force: None,
            tune: 0,
            mode: 0,
            ..self.shown.with_system(&self.system)
        };
        let (interfaces, _, kept) = vib_models::cms_views::fit(&wanted, &self.system);
        CmsTrial {
            interfaces,
            kept,
            ..wanted
        }
    }

    fn views_of(c: &Cms, row: usize, component: Option<usize>) -> Views {
        let m = methods(c);
        let convergence = convergence_view(&m, row);
        Views {
            frf: frf_view(c),
            basis: basis_view(c),
            shape: shape_view(c, row, component),
            convergence,
            methods: m,
        }
    }

    /// Cut and reduce again, and work out what the tabs draw; the live runs restart if the model changed
    /// (`refresh`).
    pub fn refresh(&mut self) {
        let state = self.state();
        self.cms = reduce(&state, self.full.clone(), Some(&self.system));
        self.component = None;
        self.row = self.row.min(self.cms.comparisons.len().saturating_sub(1));
        if self.cms.model.is_none() {
            self.row = 0;
        }
        self.views = Self::views_of(&self.cms, self.row, None);
        let model = self.cms.model.as_ref();
        self.time.set_model(model, &self.full, &self.cms.reason);
        self.recovery.set_model(model, &self.full, &self.cms.reason);
        self.practice = state;
    }

    /// The mode picked, or a component drawn over it: only the shape and the convergence are drawn again
    /// (`_draw_mode`).
    fn redraw_mode(&mut self) {
        self.views.shape = shape_view(&self.cms, self.row, self.component);
        self.views.convergence = convergence_view(&self.views.methods, self.row);
    }

    /// A new chain: its modes worked out again; a new number of masses starts again from one substructure
    /// (`set_system`).
    pub fn set_system(&mut self, system: ChainSystem) {
        if system.same_as(&self.system) {
            return;
        }
        let Ok(full) = modal_analysis(&system) else {
            eprintln!("the chain's modes weren't found");
            return;
        };
        if system.n() != self.system.n() {
            self.interfaces_wanted.clear();
        }
        self.system = system;
        self.full = full;
        self.refresh();
    }

    /// Cut at mass `i` (0-based), or join it again (`_on_cut`).
    pub fn toggle_cut(&mut self, i: usize) {
        if let Some(at) = self.interfaces_wanted.iter().position(|&c| c == i) {
            self.interfaces_wanted.remove(at);
        } else {
            self.interfaces_wanted.push(i);
            self.interfaces_wanted.sort_unstable();
        }
        self.refresh();
    }

    /// Keep `value` modes in substructure `s` (`_on_kept`).
    pub fn set_kept(&mut self, s: usize, value: usize) {
        self.kept_wanted[s] = value;
        self.refresh();
    }

    /// Keep `value` modes in every substructure: a preset (`_set_all_kept`).
    pub fn set_all_kept(&mut self, value: usize) {
        self.kept_wanted = vec![value; SUB_NAMES.len()];
        self.refresh();
    }

    pub fn set_method(&mut self, method: &str) {
        self.shown.method = method.to_string();
        self.refresh();
    }

    /// Pick the comparison table's row `r`: a different coupled mode drops a component drawn over it (`_on_row`).
    pub fn pick_row(&mut self, r: usize) {
        if self
            .component
            .and_then(|c| self.cms.components.get(c))
            .is_some_and(|c| c.closest != r + 1)
        {
            self.component = None;
        }
        self.row = r;
        self.redraw_mode();
    }

    /// Draw component mode `i` over the coupled mode it becomes, or clear it if it's drawn (`_on_component_row`).
    pub fn toggle_component(&mut self, i: usize) {
        if self.component == Some(i) {
            self.component = None;
        } else if let Some(comp) = self.cms.components.get(i) {
            self.component = Some(i);
            self.row = comp.closest - 1;
            self.shown.tab = TAB_MODES;
        }
        self.redraw_mode();
    }

    /// A state: its chain (handed to the course's), then how it's cut and reduced and what shows (`apply_trial`).
    pub fn apply_trial(&mut self, t: &CmsTrial) {
        self.shown = CmsTrial {
            name: String::new(),
            note: String::new(),
            ..t.clone()
        };
        self.kept_wanted = t.kept_in(SUB_NAMES.len());
        let system = t.system();
        if !system.same_as(&self.system) {
            if system.n() != self.system.n() {
                self.interfaces_wanted.clear();
            }
            if let Ok(full) = modal_analysis(&system) {
                self.system = system;
                self.full = full;
            }
        }
        self.interfaces_wanted = t.interfaces.clone(); // after the chain: a new N clears them
        self.refresh();
    }

    /// A trial's mode row and force, on the model just made (`_finish_trial`).
    fn finish_trial(&mut self, t: &CmsTrial) {
        if t.mode > 0 {
            self.pick_row(t.mode - 1);
        }
        let Some(kind) = t.force else { return };
        let tune = (t.tune > 0)
            .then(|| self.full.modes.get(t.tune - 1).map(|m| m.fn_hz()))
            .flatten();
        if t.tab == TAB_RECOVERY {
            let run = &mut self.recovery;
            run.reset();
            run.drive.set_kind(kind);
            if let Some(f) = tune {
                run.drive.force.settings.freq_hz = f;
            }
            run.select(1, Some(1)); // m2 and k2
            run.drive.press();
        } else {
            let run = &mut self.time;
            run.reset();
            run.drive.set_kind(kind);
            if let Some(f) = tune {
                run.drive.force.settings.freq_hz = f;
            }
            run.drive.press();
        }
    }

    pub fn practice(&self) -> &CmsTrial {
        &self.practice
    }

    // ------------------------------------------------------------- the left: the controls

    fn controls(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        ui.strong("Component mode synthesis");
        let n = self.system.n();
        let mut next = None;
        let (mut method_to, mut cut, mut kept_to, mut all_to) = (None, None, None, None);
        let (interface_tip, method_tip) = (self.tip("interface"), self.tip("method"));
        let rows = kept_rows(&self.cms);
        let text = method_text(&self.shown.method);
        egui::Grid::new("cms form")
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
                let l = ui.label("Method:");
                let now = METHODS.iter().position(|m| *m == self.shown.method).unwrap_or(0);
                let mut picked = now;
                let resp = egui::ComboBox::from_id_salt("cms method")
                    .selected_text(self.method_items.get(now).cloned().unwrap_or_default())
                    .width(260.0)
                    .show_ui(ui, |ui| {
                        for (k, item) in self.method_items.iter().enumerate() {
                            ui.selectable_value(&mut picked, k, item);
                        }
                    })
                    .response
                    .labelled_by(l.id);
                resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Method"));
                resp.on_hover_text(&method_tip);
                if picked != now {
                    method_to = Some(METHODS[picked]);
                }
                ui.end_row();
                rich::tip(ui.label("Interfaces at:"), &interface_tip);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 3.0;
                    for i in 0..n.saturating_sub(1) {
                        // a cut reads as such in any theme: scissors and bold, not only the button's pressed shade
                        let on = self.cms.interfaces.contains(&i);
                        let label = if on {
                            egui::RichText::new(format!("✂ m{}", i + 1)).strong()
                        } else {
                            egui::RichText::new(format!("m{}", i + 1))
                        };
                        let r = ui.add(egui::Button::selectable(on, label));
                        let name = format!("Interface at m{}", i + 1);
                        r.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, on, &name));
                        if rich::tip(r, &interface_tip).clicked() {
                            cut = Some(i);
                        }
                    }
                });
                ui.end_row();
                for (s, row) in rows.iter().enumerate() {
                    let l = rich::painted(ui, &row.label, false, paint);
                    ui.horizontal(|ui| {
                        let mut value = row.value;
                        let r = ui
                            .add_enabled(
                                row.hi > row.lo,
                                egui::DragValue::new(&mut value)
                                    .range(row.lo..=row.hi)
                                    .speed(0.05)
                                    .suffix(format!(" of {}", row.hi)),
                            )
                            .labelled_by(l.id);
                        let name = rich::plain(&row.label).trim_end_matches(':').to_string();
                        r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
                        rich::tip(r, &row.tip);
                        if value != row.value {
                            kept_to = Some((s, value));
                        }
                        ui.label(egui::RichText::new(&row.info).weak());
                    });
                    ui.end_row();
                }
            });
        ui.horizontal(|ui| {
            if ui.button(&text.fewest).on_hover_text(&text.fewest_tip).clicked() {
                all_to = Some(0);
            }
            if ui.button(&text.most).on_hover_text(&text.most_tip).clicked() {
                all_to = Some(MAX_DOF);
            }
        });
        rich::label(ui, EDIT_NOTE, true);
        if let Some(s) = next {
            self.set_system(s);
        }
        if let Some(m) = method_to {
            self.set_method(m);
        }
        if let Some(i) = cut {
            self.toggle_cut(i);
        }
        if let Some((s, v)) = kept_to {
            self.set_kept(s, v);
        }
        if let Some(v) = all_to {
            self.set_all_kept(v);
        }
        ui.separator();
        let runs = self.trial_box.ui(ui, &self.tip("trials"));
        self.act(runs);
        ui.separator();
        schematic_ui(ui, &schematic_view(&self.cms), paint);
        rich::painted(ui, &summary(&self.cms), false, paint);
        ui.add_space(4.0);
        let (heads, tips) = comparison_headers(&self.shown.method);
        let rows = comparison_rows(&self.cms);
        let picked = self.cms.model.as_ref().map(|_| self.row);
        if let Some(r) = table(ui, "comparison", &heads, &tips, &rows, picked, paint) {
            self.pick_row(r);
        }
        ui.add_space(8.0);
        rich::tip(
            rich::painted(ui, &text.components_title, false, paint),
            &self.tip("components"),
        );
        let heads: Vec<String> = COMPONENT_HEADERS.iter().map(|h| h.to_string()).collect();
        let tips: Vec<String> = component_tips(&self.shown.method)
            .iter()
            .map(|t| t.to_string())
            .collect();
        let rows = component_rows(&self.cms);
        if let Some(i) = table(ui, "components", &heads, &tips, &rows, self.component, paint) {
            self.toggle_component(i);
        }
        rich::label(ui, &component_note(&self.cms), true);
    }

    fn act(&mut self, runs: Vec<Run>) {
        for run in runs {
            if let Run::Trial(i) = run {
                let t = self.trials[i].clone();
                self.apply_trial(&t);
                self.finish_trial(&t);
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
            TAB_MODES => {
                let height = (ui.available_height() - 40.0).max(400.0);
                if let Some(view) = &self.views.shape {
                    shape_ui(ui, view, height * 0.4, paint);
                } else {
                    ui.allocate_space(Vec2::new(ui.available_width(), height * 0.4));
                }
                frf_ui(ui, &self.views.frf, height * 0.6, paint);
            }
            TAB_TIME => {
                let tip = self.tip("time");
                egui::ScrollArea::vertical()
                    .id_salt("cms time")
                    .auto_shrink(false)
                    .show(ui, |ui| self.time.ui(ui, &tip, paint));
            }
            TAB_RECOVERY => {
                let tip = self.tip("recovery");
                egui::ScrollArea::vertical()
                    .id_salt("cms recovery")
                    .auto_shrink(false)
                    .show(ui, |ui| self.recovery.ui(ui, &tip, paint));
            }
            TAB_COMPARE => self.compare_tab(ui, paint),
            TAB_BASIS => {
                egui::ScrollArea::vertical()
                    .id_salt("cms basis")
                    .auto_shrink(false)
                    .show(ui, |ui| {
                        if let Some(view) = &self.views.basis {
                            basis_ui(ui, view, paint);
                        }
                    });
            }
            TAB_MATRICES => {
                egui::ScrollArea::both()
                    .id_salt("cms matrices")
                    .auto_shrink(false)
                    .show(ui, |ui| match &self.cms.model {
                        Some(model) => crate::cms_matrices::matrices_ui(ui, model, &self.full, paint),
                        None => {
                            rich::label(ui, &self.cms.reason, false);
                        }
                    });
            }
            _ => {
                rich::label(ui, THEORY, false);
            }
        }
    }

    fn compare_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let m = &self.views.methods;
        rich::painted(ui, &methods_header(m), false, paint);
        let heads = methods_headers();
        let mut tips = vec![String::new(), String::new()];
        tips.extend(methods_tips());
        table(ui, "methods", &heads, &tips, &methods_rows(m), None, paint);
        let Some(view) = &self.views.convergence else { return };
        let height = (ui.available_height() - 70.0).max(240.0);
        convergence_ui(ui, view, height, paint);
        rich::label(ui, CONVERGENCE_NOTE, true);
    }
}

/// One of the tables (`setup_table`, `set_rows`): its headers with their tips, each cell in its role's color and
/// bold where the view says, the picked row lit; the row clicked, if any.
fn table(
    ui: &mut egui::Ui,
    which: &str,
    heads: &[String],
    tips: &[String],
    rows: &[Row],
    picked: Option<usize>,
    paint: &dyn Fn(&str) -> Color32,
) -> Option<usize> {
    let mut clicked = None;
    egui::Frame::group(ui.style()).show(ui, |ui| {
        egui::Grid::new(("cms table", which))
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
                        let r = ui.add(egui::Button::selectable(picked == Some(i), text));
                        let tip = if cell.tip.is_empty() {
                            tips.get(c).map_or("", String::as_str)
                        } else {
                            &cell.tip
                        };
                        if rich::tip(r, tip).clicked() {
                            clicked = Some(i);
                        }
                    }
                    ui.end_row();
                }
            });
    });
    clicked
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

/// The chain with the substructures banded and the boundary (master) DOFs outlined (`SubstructureSchematic`).
fn schematic_ui(ui: &mut egui::Ui, view: &SchematicView, paint: &dyn Fn(&str) -> Color32) {
    let width = ui.available_width();
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, SCHEMATIC_PX), Sense::hover());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, SCHEMATIC_NAME));
    let n = view.n as f64;
    // the Python's range, its aspect locked: x −0.4 … n + 1, y −0.95 … 0.8
    let (x0, x1, y0, y1) = (-0.4, n + 1.0, -0.95, 0.8);
    let scale = (rect.width() as f64 / (x1 - x0)).min(rect.height() as f64 / (y1 - y0));
    let origin = Pos2::new(
        rect.center().x - ((x0 + x1) / 2.0 * scale) as f32,
        rect.center().y + ((y0 + y1) / 2.0 * scale) as f32,
    );
    let at = |x: f64, y: f64| Pos2::new(origin.x + (x * scale) as f32, origin.y - (y * scale) as f32);
    let painter = ui.painter_at(rect);
    let structure = paint("structure");
    let dark = ui.visuals().dark_mode;
    let text = |s: &str, x: f64, y: f64, color: Color32, align: Align2| {
        let job = rich::job(s, color, color, f32::INFINITY);
        let galley = ui.fonts_mut(|f| f.layout_job(job));
        let pos = align.anchor_size(at(x, y), galley.size()).min;
        crate::shown::record("label", &rich::plain(s));
        painter.galley(pos, galley, color);
    };
    painter.line_segment([at(0.0, -0.35), at(0.0, 0.35)], Stroke::new(4.0, structure));
    for band in &view.bands {
        let color = paint(&band.role);
        let r = Rect::from_two_pos(at(band.x0, band.y0), at(band.x1, band.y1));
        painter.rect_filled(r, 0.0, color.gamma_multiply(if dark { 45.0 } else { 28.0 } / 255.0));
        let corners = [
            r.left_top(),
            r.right_top(),
            r.right_bottom(),
            r.left_bottom(),
            r.left_top(),
        ];
        painter.extend(egui::Shape::dashed_line(&corners, Stroke::new(1.5, color), 6.0, 4.0));
        if band.above {
            text(&band.label, band.x0, band.y1, color, Align2::LEFT_BOTTOM);
        } else {
            text(&band.label, band.x1, band.y0, color, Align2::RIGHT_TOP);
        }
    }
    let mut right_prev = 0.0;
    for i in 0..view.n {
        let xc = i as f64 + 1.0;
        let pts: Vec<Pos2> = spring_path(right_prev, xc - MASS_WIDTH / 2.0, 0.0)
            .into_iter()
            .map(|(x, y)| at(x, y))
            .collect();
        painter.line(pts, Stroke::new(2.0, paint(&view.springs[i])));
        right_prev = xc + MASS_WIDTH / 2.0;
        let master = view.boundary.contains(&i);
        let fill = paint(&format!("mass.{i}"));
        let r = Rect::from_two_pos(at(xc - MASS_WIDTH / 2.0, -0.2), at(xc + MASS_WIDTH / 2.0, 0.2));
        painter.rect_filled(r, 0.0, fill);
        painter.rect_stroke(
            r,
            0.0,
            Stroke::new(if master { 4.0 } else { 1.0 }, structure),
            egui::StrokeKind::Middle,
        );
        text(
            &format!("m{}", i + 1),
            xc,
            0.0,
            crate::controls::text_on(fill),
            Align2::CENTER_CENTER,
        );
        if let Some(mark) = view.marks.get(i) {
            let color = paint(if master { "strong" } else { "muted" });
            text(mark, xc, -0.2, color, Align2::CENTER_TOP);
        }
    }
    // the force at the tip
    let force = paint("force");
    let y = 0.28;
    let (a, b) = (at(n + MASS_WIDTH / 2.0, y), at(n + 0.6, y));
    painter.line_segment([a, Pos2::new(b.x - 10.0, b.y)], Stroke::new(3.0, force));
    painter.add(egui::Shape::convex_polygon(
        vec![b, Pos2::new(b.x - 12.0, b.y - 5.0), Pos2::new(b.x - 12.0, b.y + 5.0)],
        force,
        Stroke::NONE,
    ));
    text("F", n + 0.65, y, force, Align2::LEFT_CENTER);
}

// ------------------------------------------------------------- the plots

fn curve_of(c: &ViewCurve) -> Curve {
    Curve::new(c.x.clone(), c.y.clone())
}

/// A view's curve in its style (`view_tables.pen`), on `logs` axes.
fn styled(c: &ViewCurve, logs: (bool, bool), paint: &dyn Fn(&str) -> Color32) -> egui_plot::Line<'static> {
    let name = rich::plain(&c.name);
    let color = paint(&c.role);
    match c.style {
        "dash" => dashed(&name, &curve_of(c), color, c.width as f32, logs),
        "dot" => line(&name, &curve_of(c), color, c.width as f32 * 0.5, logs).style(LineStyle::Dotted { spacing: 4.0 }),
        _ => line(&name, &curve_of(c), color, c.width as f32, logs),
    }
}

/// A view's curve's markers, filled or outlined in its color (`_plot`), if it has any.
fn markers(c: &ViewCurve, logs: (bool, bool), paint: &dyn Fn(&str) -> Color32) -> Option<Points<'static>> {
    let shape = match c.symbol {
        "o" => MarkerShape::Circle,
        "s" => MarkerShape::Square,
        "t" => MarkerShape::Down,
        _ => return None,
    };
    let pts: Vec<[f64; 2]> = crate::plots::points(&curve_of(c), logs.0, logs.1);
    Some(
        Points::new("", PlotPoints::from(pts))
            .shape(shape)
            .radius(if c.filled { 4.5 } else { 5.5 })
            .filled(c.filled)
            .color(paint(&c.role)),
    )
}

/// The picked mode, true and reduced, and a component drawn over it (`ComparisonPlots.set_shape`).
fn shape_ui(ui: &mut egui::Ui, view: &ShapeView, height: f32, paint: &dyn Fn(&str) -> Color32) {
    rich::painted(ui, &view.title, false, paint);
    let n = view.n;
    let names: Vec<String> = std::iter::once("ground".to_string())
        .chain((1..=n).map(|i| format!("m{i}")))
        .collect();
    let lin = (false, false);
    let lines: Vec<_> = view.curves.iter().map(|c| styled(c, lin, paint)).collect();
    let marks: Vec<_> = view.curves.iter().filter_map(|c| markers(c, lin, paint)).collect();
    let (grey, muted, faint) = (paint("grey"), paint("muted"), paint("faint"));
    let interfaces = view.interfaces.clone();
    let pad = 0.05 * n as f64;
    still(
        ui,
        "cms shape",
        height,
        "Position along chain (0 = ground)",
        "Normalized amplitude",
    )
    .legend()
    .x_names(&names)
    .y_ticks(&[-1.0, -0.5, 0.0, 0.5, 1.0])
    .y_unprefixed()
    .show(ui, move |p| {
        p.set_plot_bounds_x(-pad..=n as f64 + pad);
        p.set_plot_bounds_y(-1.15..=1.5);
        p.hline(HLine::new("", 0.0).color(faint).width(1.0));
        for x in &interfaces {
            p.vline(
                VLine::new("", *x)
                    .color(grey)
                    .width(1.0)
                    .style(LineStyle::Dashed { length: 6.0 }),
            );
            p.text(
                Text::new("", egui_plot::PlotPoint::new(*x, -1.15 + 0.08 * 2.65), "interface")
                    .color(muted)
                    .anchor(Align2::LEFT_CENTER),
            );
        }
        for l in lines {
            p.line(l);
        }
        for m in marks {
            p.points(m);
        }
    });
}

/// The tip's FRF, full and reduced, the reduced model's frequencies dotted (`ComparisonPlots.set_frf`).
fn frf_ui(ui: &mut egui::Ui, view: &FrfView, height: f32, paint: &dyn Fn(&str) -> Color32) {
    rich::painted(ui, &view.title, false, paint);
    let logs = (true, true);
    let lines: Vec<_> = view.curves.iter().map(|c| styled(c, logs, paint)).collect();
    let grey = paint("grey");
    let marks: Vec<f64> = view.lines.iter().map(|f| f.log10()).collect();
    let span = (view.span.0.log10(), view.span.1.log10());
    still(ui, "cms frf", height, "Frequency (Hz)", "|X / F|  [m/N]")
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

/// How the picked mode's error converges as each method keeps more modes, the settings now circled
/// (`MethodComparison.set_view`).
fn convergence_ui(ui: &mut egui::Ui, view: &ConvergenceView, height: f32, paint: &dyn Fn(&str) -> Color32) {
    rich::painted(ui, &view.title, false, paint);
    let logs = (false, true);
    let lines: Vec<_> = view.curves.iter().map(|c| styled(c, logs, paint)).collect();
    let marks: Vec<_> = view.curves.iter().filter_map(|c| markers(c, logs, paint)).collect();
    let now: Vec<_> = view
        .now
        .iter()
        .map(|c| {
            Points::new("", PlotPoints::from(crate::plots::points(&curve_of(c), false, true)))
                .shape(MarkerShape::Circle)
                .radius(7.5)
                .filled(false)
                .color(paint(&c.role))
        })
        .collect();
    let first = view.ticks.first().copied().unwrap_or(0) as f64;
    let last = view.ticks.last().copied().unwrap_or(1) as f64;
    still(
        ui,
        "cms convergence",
        height,
        "Reduced-model coordinates (modes kept + boundary DOFs)",
        "|frequency error|  [%]",
    )
    .logs(false, true)
    .y_unprefixed()
    .legend()
    .with(move |p| p.include_x(first - 0.3).include_x(last + 0.3))
    .show(ui, move |p| {
        for l in lines {
            p.line(l);
        }
        for m in marks {
            p.points(m);
        }
        for m in now {
            p.points(m);
        }
    });
}

/// Every column of the global T drawn as a shape along the chain, two to a row (`BasisPlots`).
fn basis_ui(ui: &mut egui::Ui, view: &BasisView, paint: &dyn Fn(&str) -> Color32) {
    rich::painted(ui, &view.header, false, paint);
    let n = view.n;
    let names: Vec<String> = std::iter::once("gnd".to_string())
        .chain((1..=n).map(|i| format!("m{i}")))
        .collect();
    let xs: Vec<f64> = (0..=n).map(|i| i as f64).collect();
    let faint = paint("faint");
    let width = (ui.available_width() - 12.0) / 2.0;
    let height = 170.0;
    for (pair, columns) in view.columns.chunks(2).enumerate() {
        ui.horizontal_top(|ui| {
            for (j, col) in columns.iter().enumerate() {
                ui.vertical(|ui| {
                    ui.set_width(width);
                    rich::painted(ui, &col.title, false, paint);
                    let color = paint(&col.role);
                    let curve = Curve::new(xs.clone(), col.y.clone());
                    let dots: Vec<[f64; 2]> = xs.iter().zip(&col.y).map(|(x, y)| [*x, *y]).collect();
                    let boundary = view.boundary.clone();
                    let (lo, hi) = col.y_range;
                    let pad = 0.05 * n as f64;
                    still(ui, &format!("cms basis {}", 2 * pair + j), height, "", "")
                        .x_names(&names)
                        .y_unprefixed()
                        .with(move |p| p.width(width))
                        .show(ui, move |p| {
                            p.set_plot_bounds_x(-pad..=n as f64 + pad);
                            p.set_plot_bounds_y(lo..=hi);
                            p.hline(HLine::new("", 0.0).color(faint).width(1.0));
                            for b in &boundary {
                                p.vline(
                                    VLine::new("", *b)
                                        .color(faint)
                                        .width(1.0)
                                        .style(LineStyle::Dashed { length: 6.0 }),
                                );
                            }
                            p.line(line("", &curve, color, 2.0, (false, false)));
                            p.points(
                                Points::new("", PlotPoints::from(dots))
                                    .radius(3.5)
                                    .filled(true)
                                    .color(color),
                            );
                        });
                });
            }
        });
    }
}

impl Page for CmsPage {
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
        self.row = 0;
        self.apply_trial(&CmsTrial::default());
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
        self.finish_trial(&t);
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
            .downcast_ref::<CmsTrial>()
            .expect("Substructuring's setup is its state");
        self.apply_trial(t);
    }

    /// The live tab showing runs on, as the Python's frame loop does while its tab shows.
    fn frame(&mut self, dt: f64) {
        match self.shown.tab {
            TAB_TIME => self.time.step(dt * self.time.drive.speed),
            TAB_RECOVERY => self.recovery.step(dt * self.recovery.drive.speed),
            _ => {}
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = paint_of(theme);
        present::left("cms controls")
            .resizable(true)
            .default_size(560.0)
            .size_range(420.0..=700.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui, &paint));
            });
        egui::CentralPanel::default().show(ui, |ui| self.tabs(ui, &paint));
        if matches!(self.shown.tab, TAB_TIME | TAB_RECOVERY) {
            ui.ctx().request_repaint(); // the live runs move
        }
    }
}

impl Default for CmsPage {
    fn default() -> Self {
        Self::new()
    }
}
