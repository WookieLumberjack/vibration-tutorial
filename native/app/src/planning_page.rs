//! Test planning, ported (#689 item 14, port step 3) from `gui/test_planning.py`: where to put a test's sensors, and
//! what the chain does at one frequency, its operational deflection shape (ODS) built live as the chain runs.
//!
//! The chain is the course's (the Simulation page's), followed when it changes there; it runs live under a sine
//! force on one mass (`vib_models::live_planning::LivePlanning`), and its m, k and c change as it runs, on its handles
//! and in the boxes (this page's own: the course's chain isn't changed). Left: the sensors (how many target modes, how
//! many sensors, how they're placed: effective independence, EfI weighted by the driving-point residue, evenly
//! spaced, or by hand, a click on a mass's sensor spot), the operating point (the mass the force is on, its frequency,
//! the reference sensor), the picked element, then the Things to try (`native/data/planning_page.json`, the
//! Python's). Center: the chain with its sensors and the reference, the run's controls, the picked mass's and the
//! reference's displacements (scrubbed when paused) beside the picked mass's free body, the ODS built so far beside
//! the mode most like it, and the readout. Right: the Placement (the target modes with the sensors on them, EfI's
//! eliminations, the placement against the methods', its auto-MAC), the ODS (every mass's response over frequency
//! with the live ODS's dots at the drive, each mode's share) and Theory, which points to the notes.
//!
//! What the page shows is `vib_models::planning_views`' (golden-checked against the Python); this binds the controls
//! to the state (`PlanningState`) and draws. The state keeps the chain as the run has it, so Defaults and a practice
//! spec read the page as it is.
//!
//! Working on it: `tests/planning_page.rs` (every control named, the ODS settling, the sensors placed by method and
//! by a click, the operating point, the handles, the trials and predictions after play, Reset and Defaults, a
//! practice setup, following the chain).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32};
use egui_plot::{Bar, BarChart, LineStyle, MarkerShape, PlotPoints, Points, VLine};
use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::free_body::ArrowScale;
use vib_models::grips::Grip;
use vib_models::live_planning::{LivePlanning, MAX_STEPS};
use vib_models::planning_trials::{self as trials, Plan, PlanningState, SPEEDS, TAB_ODS, TAB_PLACEMENT};
use vib_models::planning_views::{self as view, COLORS, Table};
use vib_models::plot::Curve;
use vib_models::stepping::Budget;
use vib_models::test_planning::{METHODS, Method};
use vib_models::text::{box_number, box_text, fixed, number};

use crate::chain_drawn::{ChainDid, ChainPaint, ChainState, ChainView, Grips, MAX_SWING, SensorSpots};
use crate::data::ThemeData;
use crate::drawn::free_body_named;
use crate::look::color;
use crate::page::Page;
use crate::plots::{SteadyRange, dashed, dots, line, named, scrub_diamond, still};
use crate::present;
use crate::rich;
use crate::trials::{Ask, Run, TrialBox};

pub const DATA: &str = include_str!("../../data/planning_page.json");
pub const TABS: [&str; 3] = ["Placement", "ODS", "Theory"];
pub const CHAIN_NAME: &str = "The chain under its operating force, its sensors marked";
pub const FORCES_NAME: &str = "The forces on the picked mass";
const MAX_DOF: usize = 8;
const PLAYED_AFTER: f64 = 15.0; // s of run: long enough for an ODS to build after a change
const STEP: f64 = 0.5; // s: a test's step's slice
const TEXT_EVERY: f64 = 0.2; // s between rewrites of the free-body diagram's sizes
const DOF_TIP: &str = "Same chain as the Simulation page; changing it here changes it there too.";
const TRIALS_TIP: &str = "<p>Placements and operating points to come back to, each set running at once. Once you've \
                          watched an ODS build, some ask you to predict what you'll see first.</p>";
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

/// A trial from the exported JSON (`core/plain.py`'s form of `PlanningState`), its prediction left to the trial box:
/// a field it leaves out, the default's.
pub fn trial(v: &Value) -> PlanningState {
    let d = PlanningState::default();
    let list = |k: &str| -> Vec<f64> {
        v[k].as_array()
            .map(|a| a.iter().filter_map(Value::as_f64).collect())
            .unwrap_or_default()
    };
    PlanningState {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        masses: list("masses"),
        springs: list("springs"),
        dampers: list("dampers"),
        targets: v["targets"].as_u64().map_or(d.targets, |x| x as usize),
        sensors: v["sensors"].as_u64().map_or(d.sensors, |x| x as usize),
        method: v["method"].as_str().and_then(Method::from_key).unwrap_or(d.method),
        hand: v["hand"]
            .as_array()
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|i| i as usize)).collect())
            .unwrap_or_default(),
        force: v["force"].as_i64().unwrap_or(d.force),
        hz: v["hz"].as_f64(),
        reference: v["reference"].as_i64().unwrap_or(d.reference),
        speed: v["speed"].as_f64().unwrap_or(d.speed),
        tab: v["tab"].as_u64().map_or(d.tab, |t| t as usize),
    }
}

fn opening_chain() -> ChainSystem {
    ChainSystem::uniform(4, 1.0, 400.0, 2.0).expect("the course's chain")
}

/// Python's `round(x, 3)`.
fn round3(x: f64) -> f64 {
    format!("{x:.3}").parse().unwrap_or(x)
}

/// The axis' names along the chain: the ground, then each mass.
fn along(n: usize) -> Vec<String> {
    (0..=n)
        .map(|i| if i == 0 { "ground".into() } else { format!("m{i}") })
        .collect()
}

/// Each mass's response over frequency, and its color's role.
type Spectrum = Vec<(Curve, String)>;

pub struct PlanningPage {
    pub live: LivePlanning,
    pub state: PlanningState, // the controls' values, resolved, the chain as the run has it
    pub plan: Plan,
    pub followed: ChainSystem, // the course's chain, as last followed
    pub trials: Vec<PlanningState>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub chain_view: ChainView,
    pub element: usize,
    handled_at: Option<f64>,
    grip_start: f64,
    arrows: ArrowScale,
    labels: Vec<String>, // the free-body diagram's sizes as last written
    labels_at: f64,
    /// Paused: the time the chain is drawn at, scrubbed back on the trace.
    pub scrub: Option<f64>,
    trace_y: SteadyRange,
    budget: Budget,
    spectrum: Option<(Vec<u64>, Spectrum)>, // the spectrum's curves, and what they were worked out from
}

impl PlanningPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/planning_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<PlanningState> = list.iter().map(trial).collect();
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
        let start = trials::resolve(&trials::opening(), &chain)
            .expect("the opening chain's modes")
            .with_system(&chain);
        let plan = trials::plan(&start, &chain).expect("the opening's plan");
        let mut chain_view = ChainView::default();
        chain_view.name = CHAIN_NAME;
        chain_view.auto_scale = false;
        chain_view.grips = Some(Grips {
            fill: Color32::WHITE,
            edge: Color32::BLACK,
        });
        let mut page = Self {
            live: trials::live(&start, &chain, Some(&plan)).expect("the opening chain's run"),
            state: start,
            plan,
            followed: chain.clone(),
            trials,
            trial_box,
            tips,
            running: false,
            chain_view,
            element: 0,
            handled_at: None,
            grip_start: 0.0,
            arrows: ArrowScale::new(1.0),
            labels: Vec::new(),
            labels_at: f64::NEG_INFINITY,
            scrub: None,
            trace_y: SteadyRange::default(),
            budget: Budget::default(),
            spectrum: None,
        };
        page.setup(&trials::opening(), &chain, false);
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    /// The page set up as `t` says on `system`, its run from rest, started if `start` (`_setup`).
    pub fn setup(&mut self, t: &PlanningState, system: &ChainSystem, start: bool) {
        let Ok(resolved) = trials::resolve(t, system) else {
            return;
        };
        let resolved = PlanningState {
            name: String::new(),
            note: String::new(),
            ..resolved.with_system(system)
        };
        let Ok(plan) = trials::plan(&resolved, system) else {
            return;
        };
        let Ok(live) = trials::live(&resolved, system, Some(&plan)) else {
            return;
        };
        self.live = live;
        self.plan = plan;
        self.state = resolved;
        if self.element >= self.live.n() {
            self.element = 0; // as the Python's lists fill: a place past the end is the first
        }
        self.chain_view.set_masses(system.masses());
        self.arrows = ArrowScale::new(1.0);
        self.labels_at = f64::NEG_INFINITY;
        self.budget.forget();
        self.handled_at = None;
        self.scrub = None;
        self.trace_y.reset();
        self.spectrum = None;
        self.running = start;
    }

    /// A Thing to try on the chain the page has (or its own): set up as it says, and set going (`apply_trial`).
    pub fn apply_trial(&mut self, t: &PlanningState) {
        let system = match t.chain() {
            Some(system) => {
                self.followed = system.clone();
                system
            }
            None => self.live.system.clone(),
        };
        self.setup(t, &system, true);
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t);
        }
    }

    /// Whether the reader has handled the run (a change, a grip, a click).
    pub fn handled_yet(&self) -> bool {
        self.handled_at.is_some()
    }

    /// The settings changed as the chain runs: the sensors placed again, the drive changed if it differs (`_apply`).
    pub fn apply(&mut self, state: PlanningState) {
        self.handled();
        let system = self.live.system.clone();
        let Ok(resolved) = trials::resolve(&state, &system) else {
            return;
        };
        let Ok(plan) = trials::plan(&resolved, &system) else {
            return;
        };
        if trials::configure(&mut self.live, &resolved, &plan).is_ok() {
            self.state = resolved;
            self.plan = plan;
        }
    }

    /// A sensor put on mass i, or taken off it: the placement by hand (`_on_sensor_toggled`).
    pub fn toggle(&mut self, i: usize) {
        let state = trials::toggled(&self.state, &self.plan, i);
        self.apply(state);
    }

    /// The frequency set to mode r's (0-based), as *At mode* does (`_on_at_mode`).
    pub fn at_mode(&mut self, r: usize) {
        if let Some(f) = self.plan.hz.get(r) {
            let state = PlanningState {
                hz: Some(round3(*f)),
                ..self.state.clone()
            };
            self.apply(state);
        }
    }

    /// The picked element's mass, spring or damper set to `value`, as it runs (`_on_element_value`).
    pub fn set_element(&mut self, name: &str, value: f64) {
        let s = &self.live.system;
        let (mut m, mut k, mut c) = (s.masses().to_vec(), s.stiffness().to_vec(), s.damping().to_vec());
        let i = self.element;
        match name {
            "mass" => m[i] = value,
            "stiffness" => k[i] = value,
            _ => c[i] = value,
        }
        let n = m.len();
        let Ok(system) = ChainSystem::new(m, k, c, vec![0.0; n], 1.0) else {
            return;
        };
        self.handled();
        if self.live.set_system(&system).is_ok()
            && let Ok(plan) = trials::plan(&self.state, &system)
        {
            self.plan = plan;
            self.state = self.state.with_system(&system);
            self.chain_view.set_masses(system.masses());
        }
    }

    pub fn element_value(&self, name: &str) -> f64 {
        let s = &self.live.system;
        let i = self.element;
        match name {
            "mass" => s.masses()[i],
            "stiffness" => s.stiffness()[i],
            _ => s.damping()[i],
        }
    }

    /// The course's chain, as the page shows when it's changed there: set up as the trial showing says (or with the
    /// settings as they are, placed as the page opens), at rest (`set_system`).
    pub fn follow(&mut self, system: &ChainSystem) {
        self.followed = system.clone();
        let s = &self.live.system;
        if system.n() == s.n()
            && system.masses() == s.masses()
            && system.stiffness() == s.stiffness()
            && system.damping() == s.damping()
        {
            return; // the chain this page is running
        }
        let t = match self.trial_box.picked.and_then(|i| self.trials.get(i).cloned()) {
            Some(t) => t,
            None => {
                let opening = trials::opening();
                PlanningState {
                    method: opening.method,
                    hand: opening.hand,
                    ..self.state.clone()
                }
            }
        };
        let t = PlanningState {
            masses: vec![],
            springs: vec![],
            dampers: vec![],
            ..t
        };
        self.setup(&t, system, false);
    }

    /// Back to rest at t = 0, the chain as it is, waiting (`reset`).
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
            self.live.advance((end - self.live.t).min(STEP) + 1e-12, MAX_STEPS);
            if self.live.t <= before {
                break;
            }
        }
        self.after_step();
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
            "fit",
            "poor",
            "energy.potential",
            "energy.dissipated",
            "energy.added",
            "energy.kinetic",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        names.extend((0..COLORS).map(|i| format!("mass.{i}")));
        names.extend((0..COLORS).map(|i| format!("mode.{i}")));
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

    /// A whole-number box from 1 to `most`, labelled `label` and named `name`: whether it changed.
    fn count(ui: &mut egui::Ui, label: &str, name: &str, value: &mut usize, most: usize, on: bool, tip: &str) -> bool {
        let l = ui.label(label);
        let r = ui
            .add_enabled(on, egui::DragValue::new(value).range(1..=most).speed(0.05))
            .labelled_by(l.id);
        let name = name.to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let tips: HashMap<&str, String> = [
            "targets",
            "sensors",
            "method",
            "element",
            "element_m",
            "element_k",
            "element_c",
            "force",
            "hz",
            "at_mode",
            "reference",
        ]
        .into_iter()
        .map(|k| (k, self.tip(k)))
        .collect();
        let n = self.live.n();
        let mut next = None;
        let mut next_chain = None;
        let mut mode_picked = None;
        let mut element_change: Option<(&str, f64)> = None;
        let mut s = self.state.clone();

        ui.strong("The sensors");
        egui::Grid::new("planning sensors").num_columns(2).show(ui, |ui| {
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
            let mut changed = Self::count(
                ui,
                "Target modes:",
                "Target modes",
                &mut s.targets,
                n,
                true,
                &tips["targets"],
            );
            let by_hand = s.method == Method::Hand;
            changed |= Self::count(ui, "Sensors:", "Sensors", &mut s.sensors, n, !by_hand, &tips["sensors"]);
            ui.label("Placed by:");
            let before = s.method;
            let r = egui::ComboBox::from_id_salt("Placed by")
                .selected_text(before.name())
                .width(180.0)
                .show_ui(ui, |ui| {
                    for m in METHODS {
                        ui.selectable_value(&mut s.method, m, m.name());
                    }
                })
                .response;
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Placed by"));
            rich::tip(r, &tips["method"]);
            changed |= s.method != before;
            ui.end_row();
            if changed {
                next = Some(s.clone());
            }
        });
        rich::label(ui, &view::info(&self.plan), true);
        ui.separator();

        ui.strong("The operating point");
        egui::Grid::new("planning operating").num_columns(2).show(ui, |ui| {
            let mut force = s.force_mass() + 1;
            let mut changed = Self::count(
                ui,
                "Force on mass:",
                "Force on mass",
                &mut force,
                n,
                true,
                &tips["force"],
            );
            let mut hz = s.freq();
            changed |= Self::number(
                ui,
                "Frequency:",
                "Frequency",
                &mut hz,
                (0.001, 1e3),
                3,
                " Hz",
                &tips["hz"],
            );
            ui.label("At mode:");
            let r = egui::ComboBox::from_id_salt("At mode")
                .selected_text("Pick a mode…")
                .show_ui(ui, |ui| {
                    for (r, f) in self.plan.hz.iter().enumerate() {
                        if ui
                            .selectable_label(false, format!("Mode {} ({} Hz)", r + 1, number(*f, 4)))
                            .clicked()
                        {
                            mode_picked = Some(r);
                        }
                    }
                })
                .response;
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "At mode"));
            rich::tip(r, &tips["at_mode"]);
            ui.end_row();
            let mut reference = s.reference_mass() + 1;
            changed |= Self::count(
                ui,
                "Reference on mass:",
                "Reference on mass",
                &mut reference,
                n,
                true,
                &tips["reference"],
            );
            if changed {
                next = Some(PlanningState {
                    force: force as i64 - 1,
                    hz: Some(hz),
                    reference: reference as i64 - 1,
                    ..next.clone().unwrap_or_else(|| s.clone())
                });
            }
        });
        ui.separator();

        ui.strong("The picked element");
        egui::Grid::new("planning element").num_columns(2).show(ui, |ui| {
            ui.label("Element:");
            let before = self.element;
            let r = egui::ComboBox::from_id_salt("Element")
                .selected_text(format!("m{0}, k{0}, c{0}", before + 1))
                .show_ui(ui, |ui| {
                    for i in 0..n {
                        ui.selectable_value(&mut self.element, i, format!("m{0}, k{0}, c{0}", i + 1));
                    }
                })
                .response;
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Element"));
            rich::tip(r, &tips["element"]);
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
        if let Some(system) = next_chain {
            self.follow(&system);
        } else {
            if let Some((name, v)) = element_change {
                self.set_element(name, v);
            }
            if let Some(state) = next {
                self.apply(state);
            }
            if let Some(r) = mode_picked {
                self.at_mode(r);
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
        let d = view::chain_picture(&self.live, scrubbed);
        // drawn to the recent peak: shrunk at once, grown slowly (`_draw_chain`)
        let gain = MAX_SWING / d.peak.max(1e-6);
        let v = &mut self.chain_view;
        v.gain = if v.gain <= 0.0 || gain < v.gain {
            gain
        } else {
            v.gain + 0.03 * (gain - v.gain)
        };
        v.grips = Some(Grips {
            fill: paint("background"),
            edge: paint("strong"),
        });
        v.sensor_spots = Some(SensorSpots {
            on: d.sensors.clone(),
            reference: d.reference,
            fill: paint("strong"),
            edge: paint("background"),
            off: paint("grey"),
            ring: paint("strong"),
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
        // the Python's center column: the chain 2 parts, the motion 2, the ODS 3, the rows between
        let parts = (ui.available_height() - 150.0).max(350.0) / 7.0;
        let tip = self.tip("chain");
        let state = ChainState {
            x: &d.x,
            force: d.force,
            target: d.driven,
            force_scale: d.force_scale,
            ground: 0.0,
        };
        let did = self
            .chain_view
            .ui(ui, (2.0 * parts).clamp(110.0, 260.0), &state, &chain_paint, &tip);
        self.hand(did);

        let speed_tip = self.tip("speed");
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
        });

        let fb = view::free_body(&self.live, element, Some(&mut self.arrows));
        let t = self.live.t;
        if t - self.labels_at >= TEXT_EVERY || self.labels.len() != fb.arrows.len() + 1 || t < self.labels_at {
            self.labels = crate::plane_body::sizes(&fb);
            self.labels_at = t;
        }
        let forces_tip = self.tip("forces_plot");
        let height = (2.0 * parts).clamp(150.0, 300.0);
        let labels = self.labels.clone();
        crate::drawn::beside(
            ui,
            height,
            0.6,
            |ui| {
                self.trace(ui, height, element, paint, scrubbed);
            },
            |ui| {
                let h = ui.available_height().min(height);
                let r = ui
                    .scope(|ui| free_body_named(ui, h, &fb, &labels, FORCES_NAME, paint))
                    .response;
                rich::tip(r, &forces_tip);
            },
        );
        let ov = view::ods_view(&self.live, &self.plan);
        self.ods(ui, (3.0 * parts).clamp(150.0, 320.0), &ov, paint);
        rich::label(ui, &view::readout(&self.live, &ov), false);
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
                ChainDid::SensorToggled(i) => self.toggle(i),
                _ => {}
            }
        }
    }

    /// The picked mass's and the reference's displacements as it runs, the changes marked; paused, pressed to scrub.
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
        let picked = paint(&format!("mass.{}", element % COLORS));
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
                p.line(line("reference", &tv.reference, paint("strong"), 2.0, lin));
                p.line(line("picked mass", &tv.picked, picked, 2.0, lin));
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

    /// The ODS built so far along the chain, a quarter cycle on, the mode most like it, the sensors' points, the
    /// reference and the force (`_draw_ods`).
    fn ods(&self, ui: &mut egui::Ui, height: f32, ov: &view::OdsView, paint: &dyn Fn(&str) -> Color32) {
        let n = self.live.n();
        let lin = (false, false);
        let span = if ov.is_empty() {
            1.1
        } else {
            ov.quarter.y.iter().fold(1.1f64, |m, v| m.max(1.1 * v.abs()))
        };
        let names = along(n);
        let strong = paint("strong");
        let force = paint("force");
        let ods_name = format!("ODS at {} Hz", number(self.live.drive.freq, 4));
        let mode_name = format!(
            "mode {} (MAC {})",
            ov.mode + 1,
            fixed(ov.macs.get(ov.mode).copied().unwrap_or(0.0), 3)
        );
        let response = still(ui, "ods", height, "Mass", "ODS (largest 1)")
            .x_names(&names)
            .legend_top_left()
            .show(ui, |p| {
                p.set_plot_bounds_x(-0.03 * n as f64..=1.03 * n as f64);
                p.set_plot_bounds_y(-span..=span);
                if ov.is_empty() {
                    return;
                }
                // in the Python's legend's order: the ODS, a quarter cycle on, the mode
                p.line(line(&ods_name, &ov.ods, strong, 2.0, lin));
                p.line(
                    line("a quarter cycle on", &ov.quarter, paint("grey"), 1.5, lin)
                        .style(LineStyle::Dotted { spacing: 4.0 }),
                );
                p.line(dashed(&mode_name, &ov.mode_shape, paint("fit"), 2.0, lin));
                p.points(dots("", &ov.ods, strong, 3.5, true, lin));
                p.points(
                    Points::new("", PlotPoints::from(points(&ov.measured)))
                        .shape(MarkerShape::Diamond)
                        .radius(5.5)
                        .filled(false)
                        .color(force)
                        .allow_hover(false),
                );
                let at = |i: usize| [i as f64 + 1.0, ov.ods.y[i + 1]];
                p.points(
                    Points::new("", PlotPoints::from(vec![at(ov.reference)]))
                        .shape(MarkerShape::Square)
                        .radius(8.0)
                        .filled(false)
                        .color(strong)
                        .allow_hover(false),
                );
                p.points(
                    Points::new("", PlotPoints::from(vec![at(ov.driven)]))
                        .shape(MarkerShape::Down)
                        .radius(7.0)
                        .filled(true)
                        .color(force)
                        .allow_hover(false),
                );
            });
        named(&response.response, "ODS (largest 1) against Mass");
        rich::tip(response.response, &self.tip("ods_plot"));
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
                TAB_PLACEMENT => self.placement_tab(ui, paint),
                TAB_ODS => self.spectrum_tab(ui, paint),
                _ => {
                    rich::label(ui, THEORY, false);
                }
            });
    }

    fn placement_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let Ok(pv) = view::placement_view(&self.plan) else {
            return;
        };
        let lin = (false, false);
        let names = along(pv.n);
        let grey = paint("grey");
        let response = still(ui, "shapes", 170.0, "Mass", "Mode (largest 1)")
            .x_names(&names)
            .legend_top_left()
            .show(ui, |p| {
                p.set_plot_bounds_x(-0.03 * pv.n as f64..=1.03 * pv.n as f64);
                p.set_plot_bounds_y(-1.1..=1.1);
                for s in &pv.sensors {
                    p.vline(VLine::new("", *s as f64 + 1.0).color(grey).width(1.0));
                }
                for m in &pv.modes {
                    let c = paint(&m.role);
                    p.line(line(&m.name, &m.curve, c, 2.0, lin));
                    p.points(dots("", &m.sensors, c, 5.0, false, lin));
                }
            });
        named(&response.response, "Mode (largest 1) against Mass");
        rich::tip(response.response, &self.tip("shapes_plot"));
        rich::label(ui, &pv.summary, false);
        rich::label(ui, &pv.steps_note, true);
        if !pv.steps.rows.is_empty() {
            table(
                ui,
                "planning steps",
                &pv.steps,
                "Effective independence's eliminations, step by step",
                &self.tip("steps_table"),
                paint,
            );
        }
        rich::label(ui, &pv.compare_note, true);
        table(
            ui,
            "planning compare",
            &pv.compare,
            "This placement against the methods'",
            &self.tip("compare_table"),
            paint,
        );
        if !pv.auto_mac.rows.is_empty() {
            table(
                ui,
                "planning auto",
                &pv.auto_mac,
                "The target modes' auto-MAC at the sensors",
                &self.tip("auto_table"),
                paint,
            );
        }
    }

    /// What the spectrum's curves are worked out from: the chain and the driven mass.
    fn spectrum_key(&self) -> Vec<u64> {
        let s = &self.live.system;
        s.masses()
            .iter()
            .chain(s.stiffness())
            .chain(s.damping())
            .map(|v| v.to_bits())
            .chain([self.live.drive.mass as u64])
            .collect()
    }

    fn spectrum_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let key = self.spectrum_key();
        if self.spectrum.as_ref().is_none_or(|(k, _)| *k != key) {
            // the curves only change with the chain or the driven mass
            self.spectrum = Some((key, view::spectrum_curves(&self.live, &self.plan)));
        }
        let curves = &self.spectrum.as_ref().expect("worked out").1;
        let logs = (true, true);
        let dots_now = view::spectrum_dots(&self.live);
        let freq = self.live.drive.freq;
        let response = still(ui, "spectrum", 220.0, "Frequency (Hz)", "|X| per N (m/N)")
            .logs(true, true)
            .show(ui, |p| {
                if let Some((c, _)) = curves.first()
                    && let (Some(lo), Some(hi)) = (c.x.first(), c.x.last())
                {
                    p.set_plot_bounds_x(lo.log10()..=hi.log10());
                }
                for (c, role) in curves {
                    p.line(line("", c, paint(role), 1.5, logs));
                }
                p.vline(
                    VLine::new("", freq.log10())
                        .color(paint("force"))
                        .width(1.5)
                        .style(LineStyle::Dashed { length: 6.0 }),
                );
                for (i, (x, y)) in dots_now.x.iter().zip(&dots_now.y).enumerate() {
                    p.points(dots(
                        "",
                        &Curve::point(*x, *y),
                        paint(&format!("mass.{}", i % COLORS)),
                        4.0,
                        true,
                        logs,
                    ));
                }
            });
        named(&response.response, "|X| per N against Frequency");
        rich::tip(response.response, &self.tip("spectrum_plot"));
        let Ok(sv) = view::parts_view(&self.live) else {
            return;
        };
        let n = self.live.n();
        let names: Vec<String> = (1..=n).map(|r| r.to_string()).collect();
        let fill = paint("mode.0");
        let bars: Vec<Bar> = sv
            .parts
            .x
            .iter()
            .zip(&sv.parts.y)
            .map(|(x, y)| Bar::new(x - 1.0, *y).width(0.6).fill(fill).stroke((0.0, fill)))
            .collect();
        let top = sv.parts.y.iter().fold(0.0f64, |m, v| m.max(*v)).max(1e-9);
        let response = still(ui, "parts", 160.0, "Mode", "Share (of the ODS's largest)")
            .x_names(&names)
            .show(ui, |p| {
                p.set_plot_bounds_x(-0.6..=(n as f64 - 0.4));
                p.set_plot_bounds_y(0.0..=1.05 * top);
                p.bar_chart(BarChart::new("", bars).allow_hover(false));
            });
        named(&response.response, "Share (of the ODS's largest) against Mode");
        rich::tip(response.response, &self.tip("parts_plot"));
        rich::label(ui, &sv.note, true);
    }
}

fn points(c: &Curve) -> Vec<[f64; 2]> {
    c.x.iter().zip(&c.y).map(|(x, y)| [*x, *y]).collect()
}

/// A table of cells (`_table`): its head, then each row, a cell's role its color and bold kept.
fn table(ui: &mut egui::Ui, id: &str, t: &Table, name: &'static str, tip: &str, paint: &dyn Fn(&str) -> Color32) {
    let r = egui::Frame::group(ui.style())
        .show(ui, |ui| {
            egui::Grid::new(id)
                .num_columns(t.head.len())
                .spacing([8.0, 3.0])
                .striped(true)
                .show(ui, |ui| {
                    for h in &t.head {
                        ui.label(egui::RichText::new(h).strong().small());
                    }
                    ui.end_row();
                    for row in &t.rows {
                        for cell in row {
                            let text = cell.text.replace("<sup>", "^").replace("</sup>", "");
                            let mut rt = egui::RichText::new(text);
                            if let Some(role) = &cell.role {
                                rt = rt.color(paint(role));
                            }
                            if cell.bold {
                                rt = rt.strong();
                            }
                            ui.label(rt);
                        }
                        ui.end_row();
                    }
                });
        })
        .response;
    r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Grid, true, name));
    rich::tip(r, tip);
}

fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

impl Default for PlanningPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for PlanningPage {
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
        "Nothing to pluck: Space starts the sine.".into()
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
            .downcast_ref::<PlanningState>()
            .expect("Test planning's setup is its state")
            .clone();
        self.trial_box.unpick();
        let system = match t.chain() {
            Some(system) => {
                self.followed = system.clone();
                system
            }
            None => self.live.system.clone(),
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
        crate::timing::stepping(|| self.live.advance(duration, MAX_STEPS));
        let ran = self.live.t - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.after_step();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        present::left("planning controls")
            .resizable(true)
            .default_size(300.0)
            .size_range(230.0..=400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("planning tabs")
            .resizable(true)
            .default_size(470.0)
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
