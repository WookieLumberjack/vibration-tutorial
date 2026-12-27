//! Model updating, ported (#689 item 14, port step 3) from `gui/model_updating.py`: the tested chain and its model
//! side by side, driven live at a measured mode's frequency, the model handled as it runs and updated a Gauss–Newton
//! step a press.
//!
//! The structure is the course's chain (the Simulation page's), followed when it changes there; it's the thing
//! tested, and isn't changed here. The model is the structure with errors in it, this page's own: m, k and c of the
//! model change as it runs, on its handles and in the boxes (`vib_models::live_updating::LiveUpdating`). Both chains
//! are driven on m1 at the picked test mode's frequency: the structure on its resonance, the model ahead or behind
//! it. Left: the test (how it's measured, the sensors, the mode driven), the model's picked element, what an
//! *Update* fits (the kinds of parameter, the regularization), then the Things to try (`native/data/updating_page.json`,
//! the Python's). Center: the two chains, the model's picked mass's free body, the speed, the clock, *Update* and
//! *Measure again*, the picked mass's displacement in both (scrubbed when paused), and the readout of the model's
//! response against the structure's. Right: the Correlation (the MAC of test against model shapes, the pairs, their
//! frequency errors), the Sensors (the test's auto-MAC and the COMAC), the Updating (each parameter's factor press by
//! press, the residual, the sensitivities) and Theory, which points to the notes.
//!
//! What the page shows is `vib_models::updating_views`' (golden-checked against the Python); this binds the controls
//! to the state (`UpdatingState`) and draws. The state keeps the model's errors as the run has them, so Defaults and
//! a practice spec read the page as it is. A hammer test is measured at once, not on a worker as the Python's is: it
//! takes a fraction of a second in Rust.
//!
//! Working on it: `tests/updating_page.rs` (every control named, the model settling against the structure and
//! Update bringing it into step, the handles, the sensors and measuring, the updating's settings, the trials and
//! predictions after play, Reset and Defaults, a practice setup, following the chain).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32};
use egui_plot::{Bar, BarChart, HLine, LineStyle, VLine};
use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::free_body::ArrowScale;
use vib_models::grips::Grip;
use vib_models::live_updating::{LiveUpdating, MAX_STEPS};
use vib_models::model_updating::{Kind, Source};
use vib_models::plot::Curve;
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, number};
use vib_models::updating_trials::{
    self as trials, KINDS, SEED, SPEEDS, TAB_CORRELATION, TAB_SENSORS, TAB_UPDATING, UpdatingState,
};
use vib_models::updating_views::{self as view, HEADERS, MODE_COLORS};

use crate::chain_drawn::{ChainDid, ChainPaint, ChainState, ChainView, Grips, MAX_SWING, Sensors};
use crate::data::ThemeData;
use crate::drawn::free_body_named;
use crate::look::color;
use crate::matrix_plot::{Matrix, matrix_plot};
use crate::page::Page;
use crate::plots::{SteadyRange, dashed, dots, line, named, scrub_diamond, still};
use crate::present;
use crate::rich;
use crate::trials::{Ask, Run, TrialBox};

pub const DATA: &str = include_str!("../../data/updating_page.json");
pub const TABS: [&str; 4] = ["Correlation", "Sensors", "Updating", "Theory"];
pub const STRUCTURE_NAME: &str = "The structure, as tested";
pub const MODEL_NAME: &str = "The model, to handle as it runs";
pub const FORCES_NAME: &str = "The forces on the model's picked mass";
pub const SOURCES: [Source; 2] = [Source::Hammer, Source::Exact];
const MAX_DOF: usize = 8;
const PLAYED_AFTER: f64 = 20.0; // s of run: long enough for the model's response to settle after a change
const STEP: f64 = 0.5; // s: a test's step's slice
const TEXT_EVERY: f64 = 0.2; // s between rewrites of the free-body diagram's sizes
const DOF_TIP: &str = "Same chain as the Simulation page; changing it here changes it there too.";
const TRIALS_TIP: &str = "<p>Errors to come back to, each set going at once. Once you've watched the model against \
                          the structure, some ask you to predict what you'll see first.</p>";
const THEORY: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run \
                      bar, or F1.</p>";

/// A handle's limits and feel (`GRIPS`).
pub fn grip(name: &str) -> Grip {
    match name {
        "mass" => Grip::new("mass", 0.001, 1e5, 0.4, 0.0),
        "stiffness" => Grip::new("stiffness", 0.01, 1e9, 0.3, 0.0),
        _ => Grip::new("damping", 0.0, 1e7, 0.3, 0.002),
    }
}

/// What an Update fits, as its box reads (`KIND_NAMES`).
pub fn kind_name(k: Kind) -> &'static str {
    match k {
        Kind::Spring => "springs",
        Kind::Mass => "masses",
        Kind::Damper => "dampers",
    }
}

/// A trial from the exported JSON (`core/plain.py`'s form of `UpdatingState`), its prediction left to the trial
/// box: a field it leaves out, the default's.
pub fn trial(v: &Value) -> UpdatingState {
    let d = UpdatingState::default();
    let f = |k: &str, x: f64| v[k].as_f64().unwrap_or(x);
    let list = |k: &str| -> Vec<f64> {
        v[k].as_array()
            .map(|a| a.iter().filter_map(Value::as_f64).collect())
            .unwrap_or_default()
    };
    let kinds = v["kinds"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|k| match k.as_str()? {
                    "MASS" => Some(Kind::Mass),
                    "SPRING" => Some(Kind::Spring),
                    "DAMPER" => Some(Kind::Damper),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_else(|| d.kinds.clone());
    UpdatingState {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        masses: list("masses"),
        springs: list("springs"),
        dampers: list("dampers"),
        source: match v["source"].as_str() {
            Some("HAMMER") => Source::Hammer,
            Some("EXACT") => Source::Exact,
            _ => d.source,
        },
        sensors: v["sensors"]
            .as_array()
            .map(|a| a.iter().filter_map(Value::as_i64).collect())
            .unwrap_or_default(),
        mass_factors: list("mass_factors"),
        spring_factors: list("spring_factors"),
        damper_factors: list("damper_factors"),
        changes: v["changes"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|c| Some((c[0].as_str()?.to_string(), c[1].as_i64()?, c[2].as_f64()?)))
                    .collect()
            })
            .unwrap_or_default(),
        scale_springs: f("scale_springs", d.scale_springs),
        scale_dampers: f("scale_dampers", d.scale_dampers),
        mode: v["mode"].as_u64().map_or(d.mode, |m| m as usize),
        kinds,
        shapes: v["shapes"].as_bool().unwrap_or(d.shapes),
        damping: v["damping"].as_bool().unwrap_or(d.damping),
        regularization: f("regularization", d.regularization),
        speed: f("speed", d.speed),
        tab: v["tab"].as_u64().map_or(d.tab, |t| t as usize),
    }
}

fn opening_chain() -> ChainSystem {
    ChainSystem::uniform(4, 1.0, 400.0, 2.0).expect("the course's chain")
}

/// What a control's change does to the run (`_on_field`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Changed {
    /// The model's errors, the mode driven or the updating's settings: the run set to the state as it runs.
    Run,
    /// The source: the structure measured again, from the first seed.
    Source,
    /// Only what's drawn (the tab, the speed).
    View,
}

pub struct UpdatingPage {
    pub live: LiveUpdating,
    pub state: UpdatingState, // the controls' values, resolved: the structure, the model's errors as the run has them
    pub followed: ChainSystem, // the course's chain, as last followed
    pub trials: Vec<UpdatingState>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub structure_view: ChainView,
    pub model_view: ChainView,
    pub element: usize,
    pub seed: u64,
    handled_at: Option<f64>,
    grip_start: f64,
    arrows: ArrowScale,
    labels: Vec<String>, // the free-body diagram's sizes as last written
    labels_at: f64,
    /// Paused: the time the chains are drawn at, scrubbed back on the trace.
    pub scrub: Option<f64>,
    trace_y: SteadyRange,
    budget: Budget,
}

impl UpdatingPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/updating_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<UpdatingState> = list.iter().map(trial).collect();
        let asks = list.iter().map(|t| Ask::from_json(&t["predict"])).collect();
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
        let chain = opening_chain();
        let start = trials::resolve(&trials::opening(), &chain);
        let mut structure_view = ChainView::default();
        structure_view.name = STRUCTURE_NAME;
        structure_view.fixed = true;
        structure_view.auto_scale = false; // both drawn to one scale, set from both
        let mut model_view = ChainView::default();
        model_view.name = MODEL_NAME;
        model_view.auto_scale = false;
        model_view.grips = Some(Grips {
            fill: Color32::WHITE,
            edge: Color32::BLACK,
        });
        let mut page = Self {
            live: trials::live(&start, None).expect("the opening chain's run"),
            state: start,
            followed: chain.clone(),
            trials,
            trial_box,
            tips,
            running: false,
            structure_view,
            model_view,
            element: 0,
            seed: SEED,
            handled_at: None,
            grip_start: 0.0,
            arrows: ArrowScale::new(1.0),
            labels: Vec::new(),
            labels_at: f64::NEG_INFINITY,
            scrub: None,
            trace_y: SteadyRange::default(),
            budget: Budget::default(),
        };
        page.setup(&trials::opening(), &chain, false);
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    /// The page set up as `t` says on `system`, measured with the first seed, its run from rest, started if `start`
    /// (`_setup`).
    pub fn setup(&mut self, t: &UpdatingState, system: &ChainSystem, start: bool) {
        let resolved = trials::resolve(t, system);
        self.seed = SEED;
        let test = trials::measured(&resolved, self.seed).expect("the structure measured");
        self.live = trials::live(&resolved, Some(test)).expect("a chain's run");
        self.state = UpdatingState {
            name: String::new(),
            note: String::new(),
            ..resolved
        };
        if self.element >= self.live.n() {
            self.element = 0; // as the Python's lists fill: a place past the end is the first
        }
        self.masses_drawn();
        self.arrows = ArrowScale::new(1.0);
        self.labels_at = f64::NEG_INFINITY;
        self.budget.forget();
        self.handled_at = None;
        self.scrub = None;
        self.trace_y.reset();
        self.running = start;
    }

    fn masses_drawn(&mut self) {
        self.structure_view.set_masses(self.live.structure.masses());
        if let Ok(model) = self.live.model() {
            self.model_view.set_masses(model.masses());
        }
    }

    /// The model's errors and the drive's mode as the run has them, into the state (Defaults and a spec read it).
    fn sync(&mut self) {
        let (m, k, c) = trials::errors_fields(&self.live.errors);
        self.state.mass_factors = m;
        self.state.spring_factors = k;
        self.state.damper_factors = c;
        self.state.mode = self.live.drive.mode + 1;
    }

    /// A Thing to try on the chain the page has (or its own): set up as it says, and set going (`apply_trial`).
    pub fn apply_trial(&mut self, t: &UpdatingState) {
        let system = t.chain().unwrap_or_else(|| self.live.structure.clone());
        self.setup(t, &system, true);
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t);
        }
    }

    /// Whether the reader has handled the run (a change, a grip, a press).
    pub fn handled_yet(&self) -> bool {
        self.handled_at.is_some()
    }

    /// What a control's change does to the run (`_on_field`): resolved against the run's structure.
    pub fn changed(&mut self, what: Changed) {
        match what {
            Changed::View => return,
            Changed::Source => {
                self.seed = SEED;
                self.measure();
            }
            Changed::Run => {
                let state = trials::resolve(&self.state, &self.live.structure.clone());
                self.state = state;
                if trials::configure(&mut self.live, &self.state).is_ok() {
                    self.masses_drawn();
                }
                self.sync();
            }
        }
        self.handled();
    }

    /// The structure measured again as the state says, with this seed; the run goes on (`_measure_later`).
    fn measure(&mut self) {
        let mut s = self.state.with_system(&self.live.structure);
        s.sensors = self.state.sensors.clone();
        if let Ok(test) = trials::measured(&s, self.seed)
            && self.live.set_test(test).is_ok()
        {
            self.sync();
        }
    }

    /// The same structure measured again, with other noise (`measure_again`).
    pub fn measure_again(&mut self) {
        self.handled();
        self.seed += 1;
        self.measure();
    }

    /// The sensors ticked: the test read at them, nothing measured again (`_on_sensor`).
    pub fn set_sensors(&mut self, sensors: Vec<i64>) {
        self.handled();
        self.state.sensors = sensors;
        let mask = trials::mask(&self.state, self.live.n());
        let test = self.live.test.with_sensors(mask);
        let _ = self.live.set_test(test);
    }

    /// One Gauss–Newton step, applied to the model as it runs (`update_step`).
    pub fn update_step(&mut self) {
        self.handled();
        if self.live.update_step().is_ok() {
            self.masses_drawn();
            self.sync();
        }
    }

    /// The model's picked element's mass, spring or damper set to `value`, as it runs.
    pub fn set_element(&mut self, name: &str, value: f64) {
        let Ok(model) = self.live.model() else {
            return;
        };
        let (mut m, mut k, mut c) = (
            model.masses().to_vec(),
            model.stiffness().to_vec(),
            model.damping().to_vec(),
        );
        let i = self.element;
        match name {
            "mass" => m[i] = value,
            "stiffness" => k[i] = value,
            _ => c[i] = value,
        }
        let n = m.len();
        if let Ok(system) = ChainSystem::new(m, k, c, vec![0.0; n], 1.0) {
            self.handled();
            if self.live.set_model(&system).is_ok() {
                self.masses_drawn();
                self.sync();
            }
        }
    }

    pub fn element_value(&self, name: &str) -> f64 {
        let Ok(model) = self.live.model() else {
            return 0.0;
        };
        let i = self.element;
        match name {
            "mass" => model.masses()[i],
            "stiffness" => model.stiffness()[i],
            _ => model.damping()[i],
        }
    }

    /// The course's chain, as the page shows when it's changed there: set up as the trial showing says (or as it
    /// opens), at rest (`set_system`).
    pub fn follow(&mut self, system: &ChainSystem) {
        self.followed = system.clone();
        let t = self
            .trial_box
            .picked
            .and_then(|i| self.trials.get(i).cloned())
            .map(|t| if t.chain().is_none() { t } else { t.with_system(system) })
            .unwrap_or_else(trials::opening);
        self.setup(&t, system, false);
    }

    /// Back to rest at t = 0, the model as it is, waiting (`reset`).
    fn reset_run(&mut self) {
        let _ = self.live.reset();
        self.arrows = ArrowScale::new(1.0);
        self.labels_at = f64::NEG_INFINITY;
        self.scrub = None;
        self.budget.forget();
        self.trace_y.reset();
        self.running = false;
    }

    fn after_step(&mut self) {
        if let Some(at) = self.handled_at
            && self.live.t - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    /// Run on by `duration` s of simulated time at once (tests and the parity check), in slices.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.live.t + duration;
        while self.live.t < end - 1e-9 {
            let before = self.live.t;
            let _ = self.live.advance((end - self.live.t).min(STEP) + 1e-12, MAX_STEPS);
            if self.live.t <= before {
                break;
            }
        }
        self.after_step();
    }

    /// The factors off 1, as the model's note reads them.
    pub fn factors_text(&self) -> String {
        let e = &self.live.errors;
        let off: Vec<String> = [("m", &e.mass), ("k", &e.stiffness), ("c", &e.damping)]
            .iter()
            .flat_map(|(name, a)| {
                a.iter()
                    .enumerate()
                    .filter(|(_, f)| (*f - 1.0).abs() > 1e-9)
                    .map(move |(i, f)| format!("{name}{} × {}", i + 1, number(*f, 3)))
            })
            .collect();
        let off = if off.is_empty() {
            "no error".to_string()
        } else {
            off.join(", ")
        };
        format!("Against the structure: {off} (only this page can know).")
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let mut names: Vec<String> = [
            "force",
            "structure",
            "grey",
            "muted",
            "strong",
            "faint",
            "background",
            "mac_high",
            "good",
            "fair",
            "poor",
            "energy.potential",
            "energy.dissipated",
            "energy.added",
            "energy.kinetic",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        names.extend((0..8).map(|i| format!("mass.{i}")));
        names.extend((0..8).map(|i| format!("mode.{i}")));
        let roles: HashMap<String, Color32> = names
            .iter()
            .filter_map(|r| Some((r.clone(), color(theme.role(r)?)?)))
            .collect();
        move |name: &str| {
            roles
                .get(name)
                .copied()
                .unwrap_or(if dark { Color32::LIGHT_GRAY } else { Color32::DARK_GRAY })
        }
    }

    // ------------------------------------------------------------- the left: the controls

    /// A number box in a form's grid, labelled `label` and named `name`: whether it changed.
    #[allow(clippy::too_many_arguments)]
    fn number(
        ui: &mut egui::Ui,
        label: &str,
        name: &str,
        value: &mut f64,
        range: (f64, f64),
        digits: usize,
        suffix: &str,
        tip: &str,
    ) -> bool {
        let l = ui.label(label);
        let speed = (*value).abs().max(range.0.max(1e-3)) * 0.005;
        let r = ui
            .add(
                egui::DragValue::new(value)
                    .range(range.0..=range.1)
                    .speed(speed)
                    .max_decimals(digits)
                    .custom_formatter(move |v, _| box_text(v, digits))
                    .custom_parser(box_number)
                    .suffix(suffix),
            )
            .labelled_by(l.id);
        let name = name.to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    /// A combo box of `items` (their names), named `name`: whether it changed.
    fn pick<T: Copy + PartialEq>(
        ui: &mut egui::Ui,
        name: &str,
        value: &mut T,
        items: &[T],
        text: impl Fn(T) -> String,
        tip: &str,
    ) -> bool {
        let before = *value;
        let r = egui::ComboBox::from_id_salt(name)
            .selected_text(text(before))
            .show_ui(ui, |ui| {
                for it in items {
                    ui.selectable_value(value, *it, text(*it));
                }
            })
            .response;
        let title = name.to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::ComboBox, true, &title));
        rich::tip(r, tip);
        *value != before
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let tips: HashMap<&str, String> = [
            "source",
            "sensors",
            "mode",
            "element",
            "element_m",
            "element_k",
            "element_c",
            "kinds",
            "regularization",
        ]
        .into_iter()
        .map(|k| (k, self.tip(k)))
        .collect();
        let n = self.live.n();
        let mut what = None;
        let mut next_chain = None;
        let mut sensors = None;
        let mut element_change: Option<(&str, f64)> = None;

        ui.strong("The test");
        egui::Grid::new("updating test").num_columns(2).show(ui, |ui| {
            let l = ui.label("Masses:");
            let mut count = self.followed.n();
            let r = ui
                .add(egui::DragValue::new(&mut count).range(1..=MAX_DOF).speed(0.05))
                .labelled_by(l.id);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Masses"));
            rich::tip(r, DOF_TIP);
            if count != self.followed.n() {
                next_chain = self.followed.resized(count).ok();
            }
            ui.end_row();
            ui.label("Measured by:");
            if Self::pick(
                ui,
                "Measured by",
                &mut self.state.source,
                &SOURCES,
                |s| s.name().into(),
                &tips["source"],
            ) {
                what = Some(Changed::Source);
            }
            ui.end_row();
            let l = ui.label("Sensors:");
            let r = ui
                .horizontal_wrapped(|ui| {
                    let s = &self.state;
                    let ticked: Vec<bool> = (0..n)
                        .map(|i| s.sensors.is_empty() || s.sensors.contains(&(i as i64)))
                        .collect();
                    let mut now = ticked.clone();
                    for (i, on) in now.iter_mut().enumerate() {
                        let name = format!("A sensor on m{}", i + 1);
                        let r = ui.checkbox(on, format!("m{}", i + 1));
                        r.widget_info(move || egui::WidgetInfo::selected(egui::Role::CheckBox, true, *on, &name));
                        rich::tip(r, &tips["sensors"]);
                    }
                    if now != ticked && now.iter().any(|t| *t) {
                        // one at least: the last one stays
                        sensors = Some(if now.iter().all(|t| *t) {
                            vec![]
                        } else {
                            (0..n).filter(|i| now[*i]).map(|i| i as i64).collect()
                        });
                    }
                })
                .response
                .labelled_by(l.id);
            rich::tip(r, &tips["sensors"]);
            ui.end_row();
            let l = ui.label("Driven at test mode:");
            let most = self.live.test.modes.len().max(1);
            let mut mode = self.state.mode.clamp(1, most);
            let r = ui
                .add(egui::DragValue::new(&mut mode).range(1..=most).speed(0.05))
                .labelled_by(l.id);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Driven at test mode"));
            rich::tip(r, &tips["mode"]);
            if mode != self.state.mode {
                self.state.mode = mode;
                what = Some(Changed::Run);
            }
            ui.end_row();
        });
        rich::label(ui, &view::info(&self.live).unwrap_or_default(), true);
        ui.separator();

        ui.strong("The model");
        egui::Grid::new("updating model").num_columns(2).show(ui, |ui| {
            ui.label("Element:");
            let names: Vec<usize> = (0..n).collect();
            Self::pick(
                ui,
                "Element",
                &mut self.element,
                &names,
                |i| format!("m{0}, k{0}, c{0}", i + 1),
                &tips["element"],
            );
            ui.end_row();
            for (name, label, range, digits, suffix, key) in [
                ("mass", "Its mass m:", (0.001, 1e5), 3, " kg", "element_m"),
                ("stiffness", "Its spring k:", (0.01, 1e9), 1, " N/m", "element_k"),
                ("damping", "Its damper c:", (0.0, 1e7), 3, " N·s/m", "element_c"),
            ] {
                let mut v = self.element_value(name);
                let title = label.trim_end_matches(':');
                if Self::number(ui, label, title, &mut v, range, digits, suffix, &tips[key]) {
                    element_change = Some((name, v));
                }
            }
        });
        rich::label(ui, &self.factors_text(), true);
        ui.separator();

        ui.strong("The updating");
        egui::Grid::new("updating updating").num_columns(2).show(ui, |ui| {
            let l = ui.label("Update the:");
            let r = ui
                .horizontal_wrapped(|ui| {
                    for k in KINDS {
                        let mut on = self.state.kinds.contains(&k);
                        let name = format!("Update the {}", kind_name(k));
                        let r = ui.checkbox(&mut on, kind_name(k));
                        let shown = on;
                        r.widget_info(move || egui::WidgetInfo::selected(egui::Role::CheckBox, true, shown, &name));
                        let changed = r.changed();
                        rich::tip(r, &tips["kinds"]);
                        if changed {
                            if on {
                                self.state.kinds.push(k);
                            } else {
                                self.state.kinds.retain(|x| *x != k);
                            }
                            what = Some(Changed::Run);
                        }
                    }
                })
                .response
                .labelled_by(l.id);
            rich::tip(r, &tips["kinds"]);
            ui.end_row();
            if Self::number(
                ui,
                "Regularization λ:",
                "Regularization λ",
                &mut self.state.regularization,
                (0.0, 1e3),
                2,
                "",
                &tips["regularization"],
            ) {
                what = Some(Changed::Run);
            }
        });
        if let Some(system) = next_chain {
            self.follow(&system);
        } else {
            if let Some((name, v)) = element_change {
                self.set_element(name, v);
            }
            if let Some(s) = sensors {
                self.set_sensors(s);
            }
            if let Some(w) = what {
                self.changed(w);
            }
        }
        ui.separator();
        let runs = self.trial_box.ui(ui, TRIALS_TIP);
        self.act(runs);
    }

    /// What picking a trial asks of the page.
    fn act(&mut self, runs: Vec<Run>) {
        for run in runs {
            match run {
                Run::Trial(i) => {
                    let t = self.trials[i].clone();
                    self.apply_trial(&t);
                }
                Run::StartPlacing(..) | Run::StopPlacing => {}
            }
        }
    }

    // ------------------------------------------------------------- the center

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let scrubbed = self.scrub.filter(|t| *t < self.live.t - 1e-9);
        let element = self.element.min(self.live.n() - 1);
        let d = view::chain_views(&self.live, scrubbed);
        // both drawn to the larger chain's recent peak: shrunk at once, grown slowly (`_draw_chains`)
        let gain = MAX_SWING / d.peak.max(1e-6);
        for v in [&mut self.structure_view, &mut self.model_view] {
            v.gain = if v.gain <= 0.0 || gain < v.gain {
                gain
            } else {
                v.gain + 0.03 * (gain - v.gain)
            };
        }
        self.structure_view.sensors = Some(Sensors {
            on: d.sensors.clone(),
            fill: paint("strong"),
            edge: paint("background"),
        });
        self.model_view.grips = Some(Grips {
            fill: paint("background"),
            edge: paint("strong"),
        });
        let chain_paint = ChainPaint {
            structure: paint("structure"),
            masses: ["mass.0", "mass.1", "mass.2", "mass.3"]
                .iter()
                .map(|r| paint(r))
                .collect(),
            force: paint("force"),
            grey: paint("grey"),
            muted: paint("muted"),
        };
        // the Python's center column: the body 3 parts, the trace 2, the rows between
        let parts = (ui.available_height() - 120.0).max(300.0) / 5.0;
        let height = (3.0 * parts).clamp(180.0, 420.0);
        let chain_height = ((height - 40.0) / 2.0).max(70.0);
        let tip = self.tip("chains");
        let fb = view::free_body(&self.live, element, Some(&mut self.arrows)).unwrap_or_default();
        let t = self.live.t;
        if t - self.labels_at >= TEXT_EVERY || self.labels.len() != fb.arrows.len() + 1 || t < self.labels_at {
            self.labels = crate::plane_body::sizes(&fb);
            self.labels_at = t;
        }
        let forces_tip = self.tip("forces_plot");
        let width = ui.available_width();
        let did = ui
            .horizontal(|ui| {
                // the chains a little wider than the free body, whose rows need its width (the Python's give it
                // a third of a wider column)
                let did = ui
                    .allocate_ui(egui::vec2(0.55 * width, height), |ui| {
                        ui.vertical(|ui| {
                            ui.label("The structure, as tested");
                            let state = ChainState {
                                x: &d.structure.x,
                                force: d.structure.force,
                                target: 0,
                                force_scale: d.structure.force_scale,
                                ground: 0.0,
                            };
                            self.structure_view.ui(ui, chain_height, &state, &chain_paint, &tip);
                            ui.label("The model");
                            let state = ChainState {
                                x: &d.model.x,
                                force: d.model.force,
                                target: 0,
                                force_scale: d.model.force_scale,
                                ground: 0.0,
                            };
                            self.model_view.ui(ui, chain_height, &state, &chain_paint, &tip)
                        })
                        .inner
                    })
                    .inner;
                let r = ui
                    .allocate_ui(egui::vec2(ui.available_width(), height), |ui| {
                        free_body_named(ui, height, &fb, &self.labels, FORCES_NAME, paint)
                    })
                    .response;
                rich::tip(r, &forces_tip);
                did
            })
            .inner;
        self.hand(did);

        let mut update = false;
        let mut again = false;
        let (update_tip, again_tip, speed_tip) = (self.tip("update"), self.tip("again"), self.tip("speed"));
        ui.horizontal_wrapped(|ui| {
            ui.label("Speed:");
            let before = self.state.speed;
            let speed = egui::ComboBox::from_id_salt("speed")
                .selected_text(speed_text(before))
                .show_ui(ui, |ui| {
                    for s in SPEEDS {
                        ui.selectable_value(&mut self.state.speed, s, speed_text(s));
                    }
                })
                .response;
            speed.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Playback speed"));
            rich::tip(speed, &speed_tip);
            let clock = match scrubbed {
                Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(self.live.t, 4)),
                None => format!("t = {} s", number(self.live.t, 4)),
            };
            ui.label(clock);
            let can = !self.state.kinds.is_empty();
            update = rich::tip(ui.add_enabled(can, egui::Button::new("Update")), &update_tip).clicked();
            again = rich::tip(ui.button("Measure again"), &again_tip).clicked();
        });
        if update {
            self.update_step();
        }
        if again {
            self.measure_again();
        }
        self.trace(ui, 2.0 * parts, element, paint, scrubbed);
        rich::label(ui, &view::readout(&self.live), false);
    }

    fn hand(&mut self, did: Vec<ChainDid>) {
        for d in did {
            match d {
                ChainDid::Picked(i) => self.element = i.min(self.live.n() - 1),
                ChainDid::GripTaken(name, i) => {
                    self.element = i.min(self.live.n() - 1);
                    self.grip_start = self.element_value(name);
                }
                ChainDid::GripMoved(name, _, distance) => {
                    let v = grip(name).dragged(self.grip_start, distance);
                    self.set_element(name, v);
                }
                _ => {}
            }
        }
    }

    /// The picked mass's displacement in both chains as they run, the changes marked; paused, pressed to scrub.
    fn trace(
        &mut self,
        ui: &mut egui::Ui,
        height: f32,
        element: usize,
        paint: &dyn Fn(&str) -> Color32,
        scrubbed: Option<f64>,
    ) {
        let tv = view::trace(&self.live, element);
        let lin = (false, false);
        let scrub_at = scrubbed.or(self.scrub);
        let tip = self.tip("trace_plot");
        let y = if tv.top > 0.0 {
            self.trace_y.fit(-tv.top, tv.top)
        } else {
            self.trace_y.shown
        };
        let first = self.live.record.t.first().copied();
        let model = paint(&format!("mass.{}", element % MODE_COLORS));
        let response = still(ui, "trace", height.max(100.0), "Time (s)", "Displacement (m)")
            .x_unprefixed()
            .legend_top_left()
            .show(ui, |p| {
                p.set_plot_bounds_x(tv.span.0..=tv.span.1);
                if let Some((lo, hi)) = y {
                    p.set_plot_bounds_y(lo..=hi);
                }
                for m in &tv.marks {
                    p.vline(
                        VLine::new("", *m)
                            .color(paint("grey"))
                            .style(LineStyle::Dashed { length: 6.0 }),
                    );
                }
                p.line(line("structure", &tv.structure, paint("strong"), 2.0, lin));
                p.line(line("model", &tv.model, model, 2.0, lin));
                if let Some(s) = scrub_at {
                    p.vline(VLine::new("", s).color(paint("strong")).width(1.5));
                }
                (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
            });
        if let Some(s) = scrub_at {
            scrub_diamond(ui, &response.transform, s, paint("strong"));
        }
        named(&response.response, "Displacement against Time (s)"); // the Python's axis reads "Time (s)"
        rich::tip(response.response.clone(), &tip);
        let (pointer, pressed) = response.inner;
        if pressed
            && let Some(at) = pointer
            && !self.running
            && let Some(first) = first
        {
            self.scrub = Some(at.x.clamp(first.max(tv.span.0), self.live.t));
        }
    }

    // ------------------------------------------------------------- the right: the tabs

    fn tabs(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        ui.horizontal_wrapped(|ui| {
            for (i, name) in TABS.iter().enumerate() {
                ui.selectable_value(&mut self.state.tab, i, *name);
            }
        });
        ui.separator();
        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .show(ui, |ui| match self.state.tab {
                TAB_CORRELATION => self.correlation_tab(ui, paint),
                TAB_SENSORS => self.sensors_tab(ui, paint),
                TAB_UPDATING => self.updating_tab(ui, paint),
                _ => {
                    rich::label(ui, THEORY, false);
                }
            });
    }

    fn correlation_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let Ok(cv) = view::correlation_view(&mut self.live) else {
            return;
        };
        matrix_plot(
            ui,
            240.0,
            &Matrix {
                title: "MAC: test against model shapes",
                x_label: "Model mode",
                y_label: "Test mode",
                values: &cv.mac.values,
                rows: &cv.mac.rows,
                columns: &cv.mac.columns,
                text: None,
                signed: false,
                boxes: &cv.mac.boxes,
            },
            &self.tip("mac_plot"),
            paint,
        );
        let r = egui::Frame::group(ui.style())
            .show(ui, |ui| {
                egui::Grid::new("updating pairs table")
                    .num_columns(HEADERS.len())
                    .spacing([8.0, 3.0])
                    .striped(true)
                    .show(ui, |ui| {
                        for h in HEADERS {
                            ui.label(egui::RichText::new(h).strong().small());
                        }
                        ui.end_row();
                        for row in &cv.rows {
                            for (text, role, tip) in row {
                                let mut t = egui::RichText::new(text);
                                if let Some(role) = role {
                                    t = t.color(paint(role));
                                }
                                let r = ui.label(t);
                                if !tip.is_empty() {
                                    r.on_hover_text(tip);
                                }
                            }
                            ui.end_row();
                        }
                    });
            })
            .response;
        r.widget_info(|| {
            egui::WidgetInfo::labeled(
                egui::Role::Grid,
                true,
                "The test's modes, the model modes they pair with, and their errors",
            )
        });
        rich::tip(r, &self.tip("pairs_table"));
        let found = cv.mac.rows.len().max(1);
        let span = cv.errors.y.iter().fold(0.0f64, |m, v| m.max(1.2 * v.abs())).max(1.0);
        let names: Vec<String> = (1..=found).map(|i| format!("T{i}")).collect();
        let bars: Vec<Bar> = cv
            .errors
            .x
            .iter()
            .zip(&cv.errors.y)
            .zip(&cv.roles)
            .map(|((x, y), role)| {
                Bar::new(x - 1.0, *y)
                    .width(0.6)
                    .fill(paint(role))
                    .stroke((0.0, paint(role)))
            })
            .collect();
        let tip = self.tip("error_plot");
        let response = still(ui, "errors", 150.0, "Test mode", "Frequency error (%)")
            .x_names(&names)
            .y_unprefixed()
            .show(ui, |p| {
                p.set_plot_bounds_x(-0.6..=(found as f64 - 0.4));
                p.set_plot_bounds_y(-span..=span);
                p.hline(HLine::new("", 0.0).color(paint("faint")).width(1.0));
                p.bar_chart(BarChart::new("", bars).allow_hover(false));
            });
        rich::tip(response.response, &tip);
        rich::label(ui, &cv.note, true);
    }

    fn sensors_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let Ok(sv) = view::sensors_view(&mut self.live) else {
            return;
        };
        matrix_plot(
            ui,
            240.0,
            &Matrix {
                title: "Auto-MAC: the test's shapes against each other",
                x_label: "Test mode",
                y_label: "Test mode",
                values: &sv.auto.values,
                rows: &sv.auto.rows,
                columns: &sv.auto.columns,
                text: None,
                signed: false,
                boxes: &sv.auto.boxes,
            },
            &self.tip("auto_plot"),
            paint,
        );
        rich::label(ui, &sv.auto_note, true);
        let n = self.live.n();
        let names: Vec<String> = (0..n)
            .map(|i| {
                if sv.comac.x.iter().any(|x| (*x - (i + 1) as f64).abs() < 0.5) {
                    format!("m{}", i + 1)
                } else {
                    String::new()
                }
            })
            .collect();
        let low = sv.comac.y.iter().fold(0.8f64, |m, v| m.min(v - 0.02));
        let bars: Vec<Bar> = sv
            .comac
            .x
            .iter()
            .zip(&sv.comac.y)
            .zip(&sv.roles)
            .map(|((x, y), role)| {
                Bar::new(x - 1.0, y - low)
                    .base_offset(low)
                    .width(0.6)
                    .fill(paint(role))
                    .stroke((0.0, paint(role)))
            })
            .collect();
        let tip = self.tip("comac_plot");
        let response = still(ui, "comac", 180.0, "Sensor", "COMAC")
            .x_names(&names)
            .show(ui, |p| {
                p.set_plot_bounds_x(-0.6..=(n as f64 - 0.4));
                p.set_plot_bounds_y(low..=1.005);
                p.bar_chart(BarChart::new("", bars).allow_hover(false));
            });
        rich::tip(response.response, &tip);
        rich::label(ui, &sv.comac_note, true);
    }

    fn updating_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let fit_tip = self.tip("fit");
        let mut changed = false;
        ui.horizontal_wrapped(|ui| {
            ui.label("Fit the frequencies and:");
            for (on, text) in [
                (&mut self.state.shapes, "the shapes"),
                (&mut self.state.damping, "the damping ratios"),
            ] {
                let r = ui.checkbox(on, text);
                changed |= r.changed();
                rich::tip(r, &fit_tip);
            }
        });
        if changed {
            self.changed(Changed::Run);
        }
        let Ok(uv) = view::updating_view(&mut self.live) else {
            return;
        };
        let presses = uv.cost.x.len().saturating_sub(1).max(1) as f64;
        let lin = (false, false);
        let (lo, hi) = uv
            .factors
            .iter()
            .flat_map(|l| l.curve.y.iter())
            .fold((1.0f64, 1.0f64), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
        let pad = 0.08 * (hi - lo) + 0.02;
        let tip = self.tip("factor_plot");
        let response = still(ui, "factors", 200.0, "Press", "Model over structure")
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(0.0..=presses);
                if !uv.factors.is_empty() {
                    p.set_plot_bounds_y((lo - pad)..=(hi + pad));
                }
                p.hline(HLine::new("", 1.0).color(paint("faint")).width(1.0));
                for l in &uv.factors {
                    let c = paint(&l.role);
                    let drawn = match l.kind.as_str() {
                        "m" => dashed(&l.name, &l.curve, c, 2.0, lin),
                        "c" => line(&l.name, &l.curve, c, 2.0, lin).style(LineStyle::Dotted { spacing: 4.0 }),
                        _ => line(&l.name, &l.curve, c, 2.0, lin),
                    };
                    p.line(drawn);
                }
            });
        rich::tip(response.response, &tip);
        let cost = Curve::new(uv.cost.x.clone(), uv.cost.y.iter().map(|v| v.max(1e-12)).collect());
        let tip = self.tip("cost_plot");
        let strong = paint("strong");
        let response = still(ui, "cost", 120.0, "Press", "‖Residual‖")
            .logs(false, true)
            .show(ui, |p| {
                p.set_plot_bounds_x(0.0..=presses);
                p.line(line("", &cost, strong, 2.0, (false, true)));
                p.points(dots("", &cost, strong, 2.5, true, (false, true)));
            });
        rich::tip(response.response, &tip);
        matrix_plot(
            ui,
            200.0,
            &Matrix {
                title: "Sensitivity ∂ln f/∂ln p",
                x_label: "Parameter",
                y_label: "Model mode",
                values: &uv.sensitivity.values,
                rows: &uv.sensitivity.rows,
                columns: &uv.sensitivity.columns,
                text: Some(&uv.sensitivity_text),
                signed: true,
                boxes: &uv.sensitivity.boxes,
            },
            &self.tip("sensitivity_plot"),
            paint,
        );
        rich::label(ui, &uv.note, true);
    }
}

fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

impl Default for UpdatingPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for UpdatingPage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, on: bool) {
        self.running = on;
        let t = self.live.t;
        self.scrub = (!on && t > 0.0).then_some(t);
    }

    fn reset(&mut self) {
        self.reset_run();
    }

    fn chain(&self) -> Option<&ChainSystem> {
        Some(&self.followed)
    }

    fn follow_chain(&mut self, system: &ChainSystem) {
        self.follow(system);
    }

    fn started(&self) -> bool {
        self.live.t > 0.0
    }

    fn has_defaults(&self) -> bool {
        true
    }

    fn defaults(&mut self) {
        let tab = self.state.tab;
        self.followed = opening_chain();
        let chain = self.followed.clone();
        self.trial_box.unpick();
        self.setup(&trials::opening(), &chain, false);
        self.state.tab = tab;
    }

    fn no_pluck(&self) -> String {
        "Nothing to pluck: Space starts the drive at the test frequency.".into()
    }

    fn scrub(&self) -> Option<f64> {
        self.scrub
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
        self.state.tab = i.min(TABS.len() - 1);
    }

    fn practice_state(&self) -> Option<&dyn std::any::Any> {
        Some(&self.state)
    }

    /// A practice problem's setup (or Defaults'): its chain handed to the course, then the settings, at rest
    /// (`load_setup`).
    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<UpdatingState>()
            .expect("Model updating's setup is its state")
            .clone();
        self.trial_box.unpick();
        let system = match t.chain() {
            Some(system) => {
                self.followed = system.clone();
                system
            }
            None => self.live.structure.clone(),
        };
        self.setup(&t, &system, false);
    }

    fn step(&mut self, seconds: f64) {
        self.run_for(seconds);
    }

    fn sim_clock(&self) -> Option<(f64, f64)> {
        Some((self.live.t, self.state.speed))
    }

    fn set_speed(&mut self, speed: f64) -> bool {
        let Some(i) = crate::timing::speed_index(&SPEEDS, speed) else {
            return false;
        };
        self.state.speed = SPEEDS[i];
        true
    }

    fn frame(&mut self, dt: f64) {
        if !self.running {
            return;
        }
        let wanted = dt * self.state.speed;
        let duration = wanted.min(self.budget.allows(wanted));
        let (began, before) = (Instant::now(), self.live.t);
        let _ = crate::timing::stepping(|| self.live.advance(duration, MAX_STEPS));
        let ran = self.live.t - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.after_step();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        present::left("updating controls")
            .resizable(true)
            .default_size(350.0)
            .size_range(230.0..=400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("updating tabs")
            .resizable(true)
            .default_size(430.0)
            .size_range(340.0..=680.0)
            .show(ui, |ui| {
                // scrolled, so a long caption under a plot can be read (#950 A11)
                egui::ScrollArea::vertical()
                    .id_salt("tabs scroll")
                    .auto_shrink(false)
                    .show(ui, |ui| self.tabs(ui, &paint));
            });
        egui::CentralPanel::default().show(ui, |ui| self.center(ui, &paint));
    }
}
