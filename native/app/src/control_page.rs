//! Active control, ported (#689 item 14, port step 3) from `gui/active_control.py`: the chain running live with a
//! feedback loop on it, tapped, driven or shaken by the floor, its gain, sensor, actuator and lag changed as it runs.
//!
//! The chain is the course's (the Simulation page's), followed when it changes there; on this page it runs live with
//! its loop (`vib_models::live_control::LiveControl`), m, k and c changed as it runs on its handles and in the boxes
//! (this page's own: the course's chain isn't changed). Left: the loop (where it measures and pushes, what it feeds
//! back, the gain, the lags, the actuator's limit, on or off), the disturbance (a tap, a sine on a mass, the floor),
//! the picked element, then the Things to try (`native/data/active_control_page.json`, the Python's). Center: the
//! chain, its sensor (the diamond above a mass) and actuator (the triangle under one, its push the arrow) and the
//! absorber (`chain_drawn::ChainView` with `loop_spots`); the run's speed, clock and Tap; the watched mass's and the
//! sensor's displacements and the actuator's push (scrubbed when paused) beside the actuator's mass's free body; the
//! readout. Right: Damping (each tap's poles landed against the gain, each mode's exact ζ beside them), Root locus
//! (the poles at the gain set, the gains visited, the whole locus; a pole dragged along it sets the gain), Response
//! (the receptance or the transmissibility by dwelling or sweeping, against the exact curves) and Theory, which
//! points to the notes.
//!
//! What the page shows is `vib_models::control_views`' (golden-checked against the Python); this binds the controls
//! to the state (`ControlState`) and draws. A tab's view is worked out again only when what it shows changes
//! (`version`): the exact damping and the locus take a hundred and sixty eigensolves.
//!
//! Working on it: `tests/control_page.rs` (every control named, a tap landing its poles, the spots on the chain, the
//! grips, a dwell and a sweep, a pole dragged, the trials and predictions after play, Reset and Defaults, a practice
//! setup, following the chain).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32};
use egui_plot::{HLine, LineStyle, PlotPoint, VLine};
use serde_json::Value;
use vib_models::active_control::Law;
use vib_models::chain::ChainSystem;
use vib_models::control_trials::{
    self as trials, COLORS, ControlState, Landed, SPEEDS, TAB_DAMPING, TAB_LOCUS, TAB_RESPONSE, gain_unit, round3,
};
use vib_models::control_views::{self as view, DampingView, LocusView, ResponseKey, ResponseView};
use vib_models::free_body::ArrowScale;
use vib_models::grips::Grip;
use vib_models::live_control::{self as lc, Key, Kind, LiveControl, MAX_STEPS};
use vib_models::recorder::{Recorder, Sweep};
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, fmt, number};

use crate::chain_drawn::{ChainDid, ChainPaint, ChainState, ChainView, Grips, LoopSpots, Watched};
use crate::controls::action_toggle;
use crate::data::ThemeData;
use crate::drawn::free_body_named;
use crate::look::color;
use crate::page::Page;
use crate::plots::{SteadyRange, dots, line, named, pieces, scrub_diamond, still};
use crate::present;
use crate::rich;
use crate::trials::{Ask, Run, TrialBox};

pub const DATA: &str = include_str!("../../data/active_control_page.json");
pub const TABS: [&str; 4] = ["Damping", "Root locus", "Response", "Theory"];
pub const CHAIN_NAME: &str = "The chain with its loop: the sensor, the actuator and its push";
pub const FORCES_NAME: &str = "The forces on the actuator's mass";
const MAX_DOF: usize = 8;
const PLAYED_AFTER: f64 = 3.0; // s of run after the reader handles it
const STEP: f64 = 0.05; // s: a test's step's slice
const MEASURE_EVERY: f64 = 0.25; // s of run between dwell measurements
const TEXT_EVERY: f64 = 0.2; // s between rewrites of the free-body diagram's sizes
const POLE_REACH_PX: f32 = 12.0; // how near a press must be to take a pole on the locus
const LAWS: [Law; 2] = [Law::Velocity, Law::Position];
const DOF_TIP: &str = "Same chain as the Simulation page; changing it here changes it there too.";
const SPEED_TIP: &str = "<p>Simulated seconds per second.</p>";
const TRIALS_TIP: &str = "<p>Loops to come back to, each set running (and tapped, when a tap disturbs it). Once \
                          you've handled the loop, some ask you to predict what you'll see first.</p>";
const TAP_TIP: &str = "<p>A hammer's tap on the disturbance's mass (or click a mass).</p>";
const CLEAR_TAPS_TIP: &str = "<p>Forget the taps' points.</p>";
const CLEAR_DWELLS_TIP: &str = "<p>Forget the measured points.</p>";
const SWEEP_TIP: &str = "<p>Step the drive's frequency across the modes, dwelling at each until its point lands. \
                         Press again to stop.</p>";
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

/// A trial from the exported JSON (`core/plain.py`'s form of `ControlState`), its prediction left to the trial box:
/// a field it leaves out, the default's.
pub fn trial(v: &Value) -> ControlState {
    let d = ControlState::default();
    let list = |k: &str| -> Vec<f64> {
        v[k].as_array()
            .map(|a| a.iter().filter_map(Value::as_f64).collect())
            .unwrap_or_default()
    };
    let f = |k: &str, dv: f64| v[k].as_f64().unwrap_or(dv);
    let i = |k: &str, dv: i64| v[k].as_i64().unwrap_or(dv);
    ControlState {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        masses: list("masses"),
        springs: list("springs"),
        dampers: list("dampers"),
        sensor: i("sensor", d.sensor),
        actuator: i("actuator", d.actuator),
        law: v["law"].as_str().and_then(Law::from_text).unwrap_or(d.law),
        gain: f("gain", d.gain),
        lag_ms: f("lag_ms", d.lag_ms),
        limit: f("limit", d.limit),
        on: v["on"].as_bool().unwrap_or(d.on),
        kind: v["kind"].as_str().and_then(Kind::from_text).unwrap_or(d.kind),
        mass: i("mass", d.mass),
        hz: v["hz"].as_f64(),
        absorber: v["absorber"].as_bool().unwrap_or(d.absorber),
        ratio: f("ratio", d.ratio),
        out: i("out", d.out),
        speed: f("speed", d.speed),
        tab: v["tab"].as_u64().map_or(d.tab, |t| t as usize),
    }
}

fn opening_chain() -> ChainSystem {
    ChainSystem::uniform(4, 1.0, 400.0, 2.0).expect("the course's chain")
}

fn law_name(law: Law) -> String {
    match law {
        Law::Velocity => "velocity",
        Law::Position => "displacement",
    }
    .into()
}

fn kind_name(kind: Kind) -> String {
    match kind {
        Kind::Tap => "a tap",
        Kind::Sine => "a sine force",
        Kind::Floor => "the floor shaking",
    }
    .into()
}

fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

/// The tabs' views as last worked out, and the `version` they were worked out at.
#[derive(Default)]
struct Views {
    version: u64,
    damping: Option<DampingView>,
    locus: Option<LocusView>,
    response: Option<ResponseView>,
}

pub struct ControlPage {
    pub live: LiveControl,
    pub state: ControlState,   // the controls' values, resolved, the chain as the run has it
    pub followed: ChainSystem, // the course's chain, as last followed
    pub trials: Vec<ControlState>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub chain_view: ChainView,
    pub element: usize,
    pub landed: Landed,
    pub recorder: Recorder<ResponseKey>,
    pub sweep: Option<Sweep>,
    pub whole: bool, // the whole locus drawn
    trail: Vec<f64>, // the gains set since the last change of the loop but its gain
    trail_key: Option<Key>,
    handled_at: Option<f64>,
    grip_start: f64,
    measured_at: f64,
    landed_at: f64, // the tap (its change's time) whose ring has landed
    arrows: ArrowScale,
    labels: Vec<String>, // the free-body diagram's sizes as last written
    labels_at: f64,
    /// Paused: the time the chain is drawn at, scrubbed back on the trace.
    pub scrub: Option<f64>,
    trace_y: SteadyRange,
    force_y: SteadyRange,
    budget: Budget,
    version: u64, // bumped by anything a tab shows
    views: Views,
    dragging_pole: bool,
    poles_px: Vec<egui::Pos2>, // the poles at the gain set, on the screen, as last drawn (tests drag them)
    path_px: Vec<(egui::Pos2, f64)>, // the locus' points and their gains, on the screen
}

impl ControlPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/active_control_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<ControlState> = list.iter().map(trial).collect();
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
        let mut chain_view = ChainView::default();
        chain_view.name = CHAIN_NAME;
        chain_view.grips = Some(Grips {
            fill: Color32::WHITE,
            edge: Color32::BLACK,
        });
        let mut page = Self {
            live: trials::live(&start, &chain).expect("the opening chain's run"),
            state: start,
            followed: chain.clone(),
            trials,
            trial_box,
            tips,
            running: false,
            chain_view,
            element: 0,
            landed: Landed::default(),
            recorder: Recorder::default(),
            sweep: None,
            whole: false,
            trail: Vec::new(),
            trail_key: None,
            handled_at: None,
            grip_start: 0.0,
            measured_at: -1.0,
            landed_at: -1.0,
            arrows: ArrowScale::new(1.0),
            labels: Vec::new(),
            labels_at: f64::NEG_INFINITY,
            scrub: None,
            trace_y: SteadyRange::default(),
            force_y: SteadyRange::default(),
            budget: Budget::default(),
            version: 0,
            views: Views::default(),
            dragging_pole: false,
            poles_px: Vec::new(),
            path_px: Vec::new(),
        };
        page.setup(&trials::opening(), &chain, false);
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    fn changed_view(&mut self) {
        self.version += 1;
    }

    /// The page set up as `t` says on `system`, its run from rest, started (and tapped, with a tap) if `start`
    /// (`_setup`).
    pub fn setup(&mut self, t: &ControlState, system: &ChainSystem, start: bool) {
        let Ok(resolved) = trials::resolve(t, system) else {
            return;
        };
        let resolved = ControlState {
            name: String::new(),
            note: String::new(),
            ..resolved.with_system(system)
        };
        let Ok(live) = trials::live(&resolved, system) else {
            return;
        };
        self.live = live;
        self.state = resolved;
        if self.element >= self.live.n() {
            self.element = 0; // as the Python's lists fill: a place past the end is the first
        }
        self.chain_view.set_masses(system.masses());
        self.arrows = ArrowScale::new(1.0);
        self.labels_at = f64::NEG_INFINITY;
        self.budget.forget();
        self.handled_at = None;
        self.landed_at = -1.0;
        self.measured_at = -1.0;
        self.trail.clear();
        self.trail_key = None;
        self.sweep = None;
        self.scrub = None;
        self.trace_y.reset();
        self.force_y.reset();
        self.running = start;
        if start && self.state.kind == Kind::Tap {
            self.live.tap(None);
        }
        self.changed_view();
    }

    /// A Thing to try: its chain handed to the course, set up as it says, set going (`apply_trial`).
    pub fn apply_trial(&mut self, t: &ControlState) {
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

    /// Whether the reader has handled the run (a change, a grip, a tap).
    pub fn handled_yet(&self) -> bool {
        self.handled_at.is_some()
    }

    /// The settings changed as the chain runs (`_apply`): a sweep stops if the loop's system changes under it.
    pub fn apply(&mut self, state: ControlState) {
        self.handled();
        self.set_state(state, false);
    }

    fn set_state(&mut self, state: ControlState, sweeping: bool) {
        let system = self.live.system.clone();
        let Ok(resolved) = trials::resolve(&state, &system) else {
            return;
        };
        let before = self.live.key(false);
        if trials::configure(&mut self.live, &resolved).is_ok() {
            self.state = resolved.with_system(&system);
        }
        if self.live.key(false) != before && self.sweep.is_some() && !sweeping {
            self.sweep = None;
        }
        self.changed_view();
    }

    /// A tap on `mass` (the disturbance's by default): the run set going if it waits (`tap`).
    pub fn tap(&mut self, mass: Option<usize>) {
        self.handled();
        self.live.tap(mass);
        self.landed_at = -1.0;
        self.scrub = None;
        self.running = true;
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
        if self.live.set_system(&system).is_ok() {
            self.sweep = None;
            self.state = self.state.with_system(&system);
            self.chain_view.set_masses(system.masses());
            self.changed_view();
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
    /// settings as they are, the masses from the last), at rest (`set_system`).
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
            None => ControlState {
                sensor: -1,
                actuator: -1,
                mass: -1,
                out: -1,
                ..self.state.clone()
            },
        };
        let t = ControlState {
            masses: vec![],
            springs: vec![],
            dampers: vec![],
            ..t
        };
        self.setup(&t, system, false);
    }

    /// Back to rest at t = 0, the chain and the loop as they are, waiting (`reset`): a sweep starts again.
    fn reset_run(&mut self) {
        let _ = self.live.reset();
        self.arrows = ArrowScale::new(1.0);
        self.labels_at = f64::NEG_INFINITY;
        self.landed_at = -1.0;
        self.measured_at = -1.0;
        if let Some(sweep) = &self.sweep {
            self.sweep = Some(Sweep::new(sweep.freqs.clone()));
            self.sweep_frequency();
        }
        self.scrub = None;
        self.budget.forget();
        self.trace_y.reset();
        self.force_y.reset();
        self.running = false;
        self.changed_view();
    }

    // ------------------------------------------------------------- what's measured

    /// Land a tap's ring once it's long enough, and a dwell's point once it's steady, and step a sweep on
    /// (`_measure`).
    pub fn measure(&mut self) {
        let live = &self.live;
        if live.tapped && self.landed_at != live.changed_at && lc::ring_ready(live).unwrap_or(false) {
            let point = lc::damping_point(live);
            self.landed_at = live.changed_at;
            if let Some(p) = point {
                self.landed.land(p);
                self.changed_view();
            }
        }
        if self.live.t - self.measured_at < MEASURE_EVERY {
            return;
        }
        self.measured_at = self.live.t;
        let out = self.state.out_mass();
        let Some(m) = lc::response_measurement(&self.live, out) else {
            return;
        };
        if !m.steady || self.recorder.land(&m, &view::response_key(&self.live, out)).is_none() {
            return;
        }
        self.changed_view();
        if let Some(sweep) = &mut self.sweep {
            if sweep.landed().is_none() {
                self.sweep = None;
            } else {
                self.sweep_frequency();
            }
        }
    }

    /// A sweep across the modes, started (and the run set going), or stopped (`_on_sweep`).
    pub fn set_sweep(&mut self, on: bool) {
        if !on {
            self.sweep = None;
            return;
        }
        self.handled();
        let Ok(freqs) = view::sweep_frequencies(&self.live) else {
            return;
        };
        self.sweep = Some(Sweep::new(freqs));
        self.sweep_frequency();
        self.scrub = None;
        self.running = true;
    }

    fn sweep_frequency(&mut self) {
        let Some(f) = self.sweep.as_ref().and_then(Sweep::frequency) else {
            return;
        };
        let state = ControlState {
            hz: Some(round3(f)),
            ..self.state.clone()
        };
        self.set_state(state, true);
    }

    /// Pole j as last drawn on the locus, on the screen, and a point of its path nearby at another gain (tests drag
    /// from one to the other).
    pub fn pole_on_screen(&self, j: usize) -> Option<(egui::Pos2, egui::Pos2)> {
        let from = *self.poles_px.get(j)?;
        let gain = self.state.gain;
        let to = self
            .path_px
            .iter()
            .filter(|(p, g)| (g / gain - 1.0).abs() > 0.2 && p.distance(from) > 4.0)
            .min_by(|a, b| a.0.distance(from).total_cmp(&b.0.distance(from)))?;
        Some((from, to.0))
    }

    pub fn clear_damping(&mut self) {
        self.landed.clear();
        self.changed_view();
    }

    pub fn clear_response(&mut self) {
        self.recorder.clear();
        self.changed_view();
    }

    fn after_step(&mut self) {
        self.measure();
        if let Some(at) = self.handled_at
            && self.live.t - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    /// Run on by `duration` s of simulated time at once (tests and the parity check), in slices, measured after each.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.live.t + duration;
        while self.live.t < end - 1e-9 {
            let before = self.live.t;
            self.live.advance((end - self.live.t).min(STEP) + 1e-12, MAX_STEPS);
            if self.live.t <= before {
                break;
            }
            self.after_step();
        }
    }

    // ------------------------------------------------------------- the tabs' views

    fn refresh_views(&mut self) {
        // the locus follows the gains the reader sets: a new trail once the loop but its gain changes
        let key = self.live.key(false);
        if self.trail_key.as_ref() != Some(&key) {
            self.trail_key = Some(key);
            self.trail.clear();
            self.changed_view();
        }
        let gain = self.live.control.gain;
        if self.trail.last() != Some(&gain) {
            self.trail.push(gain);
            self.changed_view();
        }
        if self.views.version == self.version {
            return;
        }
        self.views = Views {
            version: self.version,
            ..Views::default()
        };
    }

    fn damping_view(&mut self) -> DampingView {
        self.refresh_views();
        if self.views.damping.is_none() {
            self.views.damping = Some(view::damping_view(&self.live, &self.landed));
        }
        self.views.damping.clone().expect("worked out")
    }

    fn locus_view(&mut self) -> Option<LocusView> {
        self.refresh_views();
        if self.views.locus.is_none() {
            self.views.locus = view::locus_view(&self.live, &self.trail, self.whole).ok();
        }
        self.views.locus.clone()
    }

    fn response_view(&mut self) -> Option<ResponseView> {
        self.refresh_views();
        if self.views.response.is_none() {
            self.views.response = view::response_view(&self.live, &self.recorder, self.state.out_mass()).ok();
        }
        self.views.response.clone()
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
            "energy.potential",
            "energy.dissipated",
            "energy.added",
            "energy.stored",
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

    /// A number box in a form's grid, labelled `label` and named after it: whether it changed. `none` reads 0 as
    /// "none" (the actuator's limit).
    #[allow(clippy::too_many_arguments)]
    fn number(
        ui: &mut egui::Ui,
        label: &str,
        value: &mut f64,
        range: (f64, f64),
        digits: usize,
        suffix: &str,
        on: bool,
        none: bool,
        tip: &str,
    ) -> bool {
        let l = ui.label(label);
        let speed = (*value).abs().max(range.0.max(1e-3)) * 0.005;
        let shown_suffix = if none && *value == 0.0 { "" } else { suffix };
        let r = ui
            .add_enabled(
                on,
                egui::DragValue::new(value)
                    .range(range.0..=range.1)
                    .speed(speed)
                    .max_decimals(digits)
                    .custom_formatter(move |v, _| {
                        if none && v == 0.0 {
                            "none".into()
                        } else {
                            box_text(v, digits)
                        }
                    })
                    .custom_parser(move |t| {
                        if none && t.trim() == "none" {
                            Some(0.0)
                        } else {
                            box_number(t)
                        }
                    })
                    .suffix(shown_suffix), // "none" alone, as Qt's special text
            )
            .labelled_by(l.id);
        let name = label.trim_end_matches(':').to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    /// A mass's box, 1-based, labelled `label`: whether it changed.
    fn mass_box(ui: &mut egui::Ui, label: &str, value: &mut i64, n: usize, on: bool, tip: &str) -> bool {
        let l = ui.label(label);
        let mut shown = *value + 1;
        let r = ui
            .add_enabled(on, egui::DragValue::new(&mut shown).range(1..=n as i64).speed(0.05))
            .labelled_by(l.id);
        let name = label.trim_end_matches(':').to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        *value = shown - 1;
        changed
    }

    /// A combo box of `items` (their names), named `label`, in a form's grid: whether it changed.
    fn combo<T: Copy + PartialEq>(
        ui: &mut egui::Ui,
        label: &str,
        value: &mut T,
        items: &[T],
        name: impl Fn(T) -> String,
        tip: &str,
    ) -> bool {
        let l = ui.label(label);
        let before = *value;
        let r = egui::ComboBox::from_id_salt(label)
            .selected_text(name(before))
            .show_ui(ui, |ui| {
                for it in items {
                    ui.selectable_value(value, *it, name(*it));
                }
            })
            .response
            .labelled_by(l.id);
        let title = label.trim_end_matches(':').to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::ComboBox, true, &title));
        rich::tip(r, tip);
        ui.end_row();
        *value != before
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let tips: HashMap<&str, String> = [
            "sensor",
            "actuator",
            "law",
            "gain",
            "lag",
            "limit",
            "on",
            "kind",
            "mass",
            "hz",
            "element",
            "element_m",
            "element_k",
            "element_c",
        ]
        .into_iter()
        .map(|k| (k, self.tip(k)))
        .collect();
        let n = self.live.n();
        let mut next_chain = None;
        let mut element_change: Option<(&str, f64)> = None;
        let mut s = self.state.clone();
        let mut changed = false;

        ui.strong("The loop");
        egui::Grid::new("control loop").num_columns(2).show(ui, |ui| {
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
            changed |= Self::mass_box(ui, "Sensor on mass:", &mut s.sensor, n, true, &tips["sensor"]);
            changed |= Self::mass_box(ui, "Actuator on mass:", &mut s.actuator, n, true, &tips["actuator"]);
            changed |= Self::combo(ui, "Feeds back:", &mut s.law, &LAWS, law_name, &tips["law"]);
            let unit = format!(" {}", gain_unit(s.law));
            changed |= Self::number(
                ui,
                "Gain:",
                &mut s.gain,
                (0.0, 50000.0),
                2,
                &unit,
                true,
                false,
                &tips["gain"],
            );
            changed |= Self::number(
                ui,
                "Lags τ:",
                &mut s.lag_ms,
                (0.0, 500.0),
                1,
                " ms",
                true,
                false,
                &tips["lag"],
            );
            changed |= Self::number(
                ui,
                "Actuator's limit:",
                &mut s.limit,
                (0.0, 1e4),
                3,
                " N",
                true,
                true,
                &tips["limit"],
            );
            let r = ui.checkbox(&mut s.on, "Loop on");
            changed |= r.changed();
            rich::tip(r, &tips["on"]);
            ui.end_row();
        });
        ui.separator();

        ui.strong("The disturbance");
        egui::Grid::new("control disturbance").num_columns(2).show(ui, |ui| {
            changed |= Self::combo(ui, "Disturbed by:", &mut s.kind, &Kind::ALL, kind_name, &tips["kind"]);
            changed |= Self::mass_box(ui, "On mass:", &mut s.mass, n, s.kind != Kind::Floor, &tips["mass"]);
            let mut hz = s.hz.unwrap_or(1.0);
            if Self::number(
                ui,
                "Frequency:",
                &mut hz,
                (0.001, 1e3),
                3,
                " Hz",
                s.kind != Kind::Tap,
                false,
                &tips["hz"],
            ) {
                s.hz = Some(hz);
                changed = true;
            }
        });
        ui.separator();

        ui.strong("The picked element");
        egui::Grid::new("control element").num_columns(2).show(ui, |ui| {
            let names: Vec<usize> = (0..n).collect();
            Self::combo(
                ui,
                "Element:",
                &mut self.element,
                &names,
                |i| format!("m{0}, k{0}, c{0}", i + 1),
                &tips["element"],
            );
            for (name, label, range, digits, suffix, key) in [
                ("mass", "Its mass m:", (0.001, 1e5), 3, " kg", "element_m"),
                ("stiffness", "Its spring k:", (0.01, 1e9), 1, " N/m", "element_k"),
                ("damping", "Its damper c:", (0.0, 1e7), 3, " N·s/m", "element_c"),
            ] {
                let mut v = self.element_value(name);
                if Self::number(ui, label, &mut v, range, digits, suffix, true, false, &tips[key]) {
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
            if changed {
                self.apply(s);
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
        let t = self.live.t;
        let scrubbed = self.scrub.filter(|s| !self.running && *s < t - 1e-9);
        let d = view::chain_picture(&self.live, scrubbed);
        self.chain_view.fit(d.peak);
        self.chain_view.grips = Some(Grips {
            fill: paint("background"),
            edge: paint("strong"),
        });
        self.chain_view.watched = Some(Watched::Mass(self.element));
        self.chain_view.loop_spots = Some(LoopSpots {
            sensor: d.sensor,
            actuator: d.actuator,
            absorber: d.absorber,
            limited: d.saturated,
            fill: paint("strong"),
            off: paint("grey"),
            background: paint("background"),
        });
        let chain_paint = ChainPaint {
            structure: paint("structure"),
            masses: (0..COLORS).map(|i| paint(&format!("mass.{i}"))).collect(),
            force: paint("force"),
            grey: paint("grey"),
            muted: paint("muted"),
        };
        // the Python's center column: the chain 3 parts, the motion 4, the rows between
        let parts = (ui.available_height() - 130.0).max(350.0) / 7.0;
        let tip = self.tip("chain");
        let state = ChainState {
            x: &d.x,
            force: d.force,
            target: d.actuator,
            force_scale: d.force_scale,
            ground: d.floor,
        };
        let did = self
            .chain_view
            .ui(ui, (3.0 * parts).clamp(130.0, 280.0), &state, &chain_paint, &tip);
        self.hand(did);

        let mut tapped = false;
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
            rich::tip(speed, SPEED_TIP);
            let clock = match scrubbed {
                Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(t, 4)),
                None => format!("t = {} s", number(t, 4)),
            };
            ui.label(clock);
            let r = ui.button("Tap");
            tapped = r.clicked();
            rich::tip(r, TAP_TIP);
        });
        if tapped {
            self.tap(None);
        }

        let fb = lc::free_body(&self.live, Some(&mut self.arrows));
        if t - self.labels_at >= TEXT_EVERY || self.labels.len() != fb.arrows.len() + 1 || t < self.labels_at {
            self.labels = crate::plane_body::sizes(&fb);
            self.labels_at = t;
        }
        let forces_tip = self.tip("forces_plot");
        let height = (4.0 * parts).clamp(200.0, 420.0);
        let labels = self.labels.clone();
        crate::drawn::beside(
            ui,
            height,
            0.6,
            |ui| {
                ui.vertical(|ui| self.traces(ui, height, paint, scrubbed));
            },
            |ui| {
                let h = ui.available_height().min(height);
                let r = ui
                    .scope(|ui| free_body_named(ui, h, &fb, &labels, FORCES_NAME, paint))
                    .response;
                rich::tip(r, &forces_tip);
            },
        );
        if let Ok(text) = view::readout(&self.live) {
            rich::label(ui, &text, false);
        }
    }

    fn hand(&mut self, did: Vec<ChainDid>) {
        for d in did {
            match d {
                ChainDid::Picked(i) => self.element = i.min(self.live.n() - 1),
                ChainDid::Tapped(i) => self.tap(Some(i)),
                ChainDid::GripTaken(name, i) => {
                    self.element = i.min(self.live.n() - 1);
                    self.grip_start = self.element_value(name);
                }
                ChainDid::GripMoved(name, _, distance) => {
                    let v = grip(name).dragged(self.grip_start, distance);
                    self.set_element(name, v);
                }
                ChainDid::SensorMoved(i) => {
                    let s = ControlState {
                        sensor: i as i64,
                        ..self.state.clone()
                    };
                    self.apply(s);
                }
                ChainDid::ActuatorMoved(i) => {
                    let s = ControlState {
                        actuator: i as i64,
                        ..self.state.clone()
                    };
                    self.apply(s);
                }
                _ => {}
            }
        }
    }

    /// The watched mass's and the sensor's displacements, and the actuator's push under them, the changes marked;
    /// paused, pressed to scrub.
    fn traces(&mut self, ui: &mut egui::Ui, height: f32, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let tv = view::trace(&self.live, self.state.out_mass());
        let lin = (false, false);
        let scrub_at = scrubbed.or(self.scrub);
        let tip = self.tip("trace_plot");
        let y = if tv.top > 0.0 {
            self.trace_y.fit(-tv.top, tv.top)
        } else {
            self.trace_y.shown
        };
        let limited = tv.limit.is_finite();
        let top = tv.force_top.max(if limited { tv.limit } else { 0.0 });
        let fy = if top > 0.0 {
            self.force_y.fit(-1.1 * top, 1.1 * top)
        } else {
            self.force_y.shown.or(Some((-1.2, 1.2))) // no push yet: about pyqtgraph's ±1 N round a flat zero
        };
        let first = self.live.record.t.first().copied();
        let mut pressed_at = None;
        for (id, h, plot) in [("trace", 0.6 * height, 0), ("push", 0.4 * height - 8.0, 1)] {
            let (x, ylabel) = if plot == 0 {
                ("", "Displacement (m)")
            } else {
                ("Time (s)", "Push u (N)")
            };
            let mut p = still(ui, id, h.max(80.0), x, ylabel).x_unprefixed();
            if plot == 0 {
                p = p.legend_top_left();
            }
            let response = p.show(ui, |p| {
                p.set_plot_bounds_x(tv.span.0..=tv.span.1);
                let range = if plot == 0 { y } else { fy };
                if let Some((lo, hi)) = range {
                    p.set_plot_bounds_y(lo..=hi);
                }
                for m in &tv.marks {
                    p.vline(
                        VLine::new("", *m)
                            .color(paint("grey"))
                            .style(LineStyle::Dashed { length: 6.0 }),
                    );
                }
                if plot == 0 {
                    p.line(
                        line("sensor's mass", &tv.sensor, paint("strong"), 1.5, lin)
                            .style(LineStyle::Dashed { length: 6.0 }),
                    );
                    p.line(line("watched mass", &tv.watched, paint("mass.0"), 2.0, lin));
                } else {
                    p.line(line("", &tv.force, paint("force"), 1.5, lin));
                    if limited {
                        for sign in [1.0, -1.0] {
                            p.hline(
                                HLine::new("", sign * tv.limit)
                                    .color(paint("grey"))
                                    .width(1.0)
                                    .style(LineStyle::Dotted { spacing: 4.0 }),
                            );
                        }
                    }
                }
                if let Some(s) = scrub_at {
                    p.vline(VLine::new("", s).color(paint("strong")).width(1.5));
                }
                (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
            });
            if let Some(s) = scrub_at {
                scrub_diamond(ui, &response.transform, s, paint("strong"));
            }
            if plot == 1 {
                named(&response.response, "Push u against Time (s)"); // the Python's axis reads "Time (s)"
            }
            rich::tip(response.response.clone(), &tip);
            let (pointer, pressed) = response.inner;
            if pressed && let Some(at) = pointer {
                pressed_at = Some(at.x);
            }
        }
        if let Some(x) = pressed_at
            && !self.running
            && let Some(first) = first
        {
            let end = self.live.t;
            self.scrub = Some(x.clamp(first.max(tv.span.0), end));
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
        match self.state.tab {
            TAB_DAMPING => self.damping_tab(ui, paint),
            TAB_LOCUS => self.locus_tab(ui, paint),
            TAB_RESPONSE => {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.response_tab(ui, paint));
            }
            _ => {
                rich::label(ui, THEORY, false);
            }
        }
    }

    fn damping_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let r = ui.button("Clear points");
        let clear = r.clicked();
        rich::tip(r, CLEAR_TAPS_TIP);
        if clear {
            self.clear_damping();
        }
        let dv = self.damping_view();
        let h = (ui.available_height() - 70.0).max(240.0);
        let lx = (true, false);
        let x_label = format!("Gain ({})", dv.unit);
        let response = still(ui, "damping", h, &x_label, "Damping ratio ζ (%)")
            .logs(true, false)
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(dv.x_range.0.log10()..=dv.x_range.1.log10());
                p.set_plot_bounds_y(dv.y_range.0..=dv.y_range.1);
                p.hline(HLine::new("", 0.0).color(paint("grey")).width(1.0));
                p.vline(
                    VLine::new("", dv.gain.log10())
                        .color(paint("force"))
                        .width(1.5)
                        .style(LineStyle::Dashed { length: 6.0 }),
                );
                for (r, c) in dv.exact.iter().enumerate() {
                    let color = paint(&format!("mode.{}", r % COLORS));
                    let name = format!("mode {}", r + 1);
                    let parts = pieces(c);
                    if parts.is_empty() {
                        p.line(line(&name, c, color, 1.5, lx));
                    }
                    for (k, piece) in parts.iter().enumerate() {
                        p.line(line(if k == 0 { &name } else { "" }, piece, color, 1.5, lx));
                    }
                }
                p.points(dots("", &dv.earlier, paint("faint"), 3.0, true, lx));
                p.points(dots("", &dv.now, paint("strong"), 4.0, true, lx));
            });
        named(&response.response, &format!("Damping ratio ζ (%) against {x_label}")); // the unit kept, as the Python's
        rich::tip(response.response, &self.tip("damping_plot"));
        rich::label(ui, &dv.note, true);
    }

    fn locus_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let r = ui.checkbox(&mut self.whole, "Show the whole locus");
        let toggled = r.changed();
        rich::tip(r, &self.tip("whole"));
        if toggled {
            self.changed_view();
        }
        let Some(lv) = self.locus_view() else {
            return;
        };
        let on = self.live.control.on;
        let h = (ui.available_height() - 60.0).max(240.0);
        let lin = (false, false);
        let pad_x = 0.05 * (lv.x_range.1 - lv.x_range.0);
        let pad_y = 0.02 * (lv.y_range.1 - lv.y_range.0);
        let shown = if on { lv.now.x.len() } else { 0 };
        let response = still(ui, "locus", h, "Re λ (1/s)", "Im λ / 2π (Hz)")
            .x_unprefixed()
            .y_unprefixed()
            .show(ui, |p| {
                p.set_plot_bounds_x(lv.x_range.0 - pad_x..=lv.x_range.1 + pad_x);
                p.set_plot_bounds_y(lv.y_range.0 - pad_y..=lv.y_range.1 + pad_y);
                p.vline(VLine::new("", 0.0).color(paint("grey")).width(1.0));
                if lv.whole {
                    p.points(dots("", &lv.path, paint("faint"), 1.5, true, lin));
                }
                p.points(dots("", &lv.trail, paint("mass.0"), 2.5, true, lin));
                p.points(dots("", &lv.open, paint("strong"), 5.0, false, lin));
                let mut now = lv.now.clone();
                now.x.truncate(shown);
                now.y.truncate(shown);
                p.points(dots("", &now, paint("force"), 6.0, true, lin));
                let to = |x: f64, y: f64| p.screen_from_plot(PlotPoint::new(x, y));
                let r = p.response();
                let at = r.interact_pointer_pos();
                let near_pole =
                    at.is_some_and(|a| (0..shown).any(|j| to(now.x[j], now.y[j]).distance(a) <= POLE_REACH_PX));
                let nearest = at.and_then(|a| {
                    (0..lv.path.x.len())
                        .min_by(|&i, &j| {
                            let (di, dj) = (to(lv.path.x[i], lv.path.y[i]), to(lv.path.x[j], lv.path.y[j]));
                            di.distance(a).total_cmp(&dj.distance(a))
                        })
                        .map(|i| lv.path_gains[i])
                });
                let poles: Vec<egui::Pos2> = (0..shown).map(|j| to(now.x[j], now.y[j])).collect();
                let path: Vec<(egui::Pos2, f64)> = (0..lv.path.x.len())
                    .map(|i| (to(lv.path.x[i], lv.path.y[i]), lv.path_gains[i]))
                    .collect();
                (
                    r.drag_started() && near_pole,
                    r.dragged(),
                    r.drag_stopped(),
                    nearest,
                    poles,
                    path,
                )
            });
        rich::tip(response.response.clone(), &self.tip("locus_plot"));
        let (started, dragged, stopped, nearest, poles, path) = response.inner;
        self.poles_px = poles;
        self.path_px = path;
        if started {
            self.dragging_pole = true;
        }
        if self.dragging_pole
            && (dragged || started)
            && let Some(g) = nearest
        {
            let g = (g * 100.0).round() / 100.0; // the gain's box keeps two decimals
            if g != self.state.gain {
                let s = ControlState {
                    gain: g,
                    ..self.state.clone()
                };
                self.apply(s);
            }
        }
        if stopped {
            self.dragging_pole = false;
        }
        rich::label(ui, &lv.note, true);
    }

    fn response_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let n = self.live.n();
        let mut s = self.state.clone();
        let mut changed = false;
        let (out_tip, absorber_tip, ratio_tip) = (self.tip("out"), self.tip("absorber"), self.tip("ratio"));
        ui.strong("The response");
        egui::Grid::new("control response").num_columns(2).show(ui, |ui| {
            changed |= Self::mass_box(ui, "Response of mass:", &mut s.out, n, true, &out_tip);
            let r = ui.checkbox(&mut s.absorber, "Hang a tuned mass damper");
            changed |= r.changed();
            rich::tip(r, &absorber_tip);
            ui.end_row();
            changed |= Self::number(
                ui,
                "Its mass ratio:",
                &mut s.ratio,
                (0.005, 0.5),
                3,
                "",
                s.absorber,
                false,
                &ratio_tip,
            );
        });
        if changed {
            self.apply(s);
        }
        let tap = self.state.kind == Kind::Tap;
        let mut sweep_on = self.sweep.is_some();
        let mut clear = false;
        ui.horizontal_wrapped(|ui| {
            let r = ui
                .add_enabled_ui(!tap, |ui| {
                    action_toggle(ui, &mut sweep_on, "Sweep", "Sweeping: click to stop", paint("force"))
                })
                .inner;
            rich::tip(r, SWEEP_TIP);
            let r = ui.button("Clear points");
            clear = r.clicked();
            rich::tip(r, CLEAR_DWELLS_TIP);
        });
        if sweep_on != self.sweep.is_some() {
            self.set_sweep(sweep_on);
        }
        if clear {
            self.clear_response();
        }
        let Some(rv) = self.response_view() else {
            return;
        };
        let h = (ui.available_height() - 50.0).max(220.0);
        let ll = (true, true);
        let y_label = match rv.units {
            Some(u) => format!("{} ({u})", rv.label),
            None => rv.label.clone(),
        };
        let response = still(ui, "response", h, "Frequency (Hz)", &y_label)
            .logs(true, true)
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(rv.x_range.0.log10()..=rv.x_range.1.log10());
                p.vline(
                    VLine::new("", rv.hz.max(1e-6).log10())
                        .color(paint("force"))
                        .width(1.5)
                        .style(LineStyle::Dashed { length: 6.0 }),
                );
                for (i, (c, name)) in rv.exact.iter().enumerate() {
                    let l = match i {
                        0 => line(name, c, paint("strong"), 1.5, ll).style(LineStyle::Dashed { length: 6.0 }),
                        1 => line(name, c, paint("mass.0"), 1.5, ll),
                        _ => line(name, c, paint("mass.1"), 1.5, ll).style(LineStyle::Dotted { spacing: 4.0 }),
                    };
                    p.line(l);
                }
                p.points(dots("", &rv.earlier, paint("faint"), 3.0, true, ll));
                p.points(dots("", &rv.now, paint("strong"), 4.0, true, ll));
            });
        rich::tip(response.response, &self.tip("response_plot"));
        let sweeping = if self.sweep.is_some() {
            format!(" Sweeping: {}.", fmt(rv.hz, "Hz"))
        } else {
            String::new()
        };
        rich::label(ui, &format!("{}{sweeping}", rv.note), true);
    }
}

impl Default for ControlPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for ControlPage {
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
        "Nothing to pluck: click a mass to tap it. Space starts it.".into()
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
            .downcast_ref::<ControlState>()
            .expect("Active control's setup is its state")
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
        present::left("control controls")
            .resizable(true)
            .default_size(290.0)
            .size_range(230.0..=400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("control tabs")
            .resizable(true)
            .default_size(500.0)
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
