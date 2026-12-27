//! Variability & localization, ported (#689 item 14, port step 3) from `gui/variability.py` and `gui/ring_view.py`:
//! the chain with scattered properties, and a bladed disk running live under an engine-order force, its blades'
//! stiffnesses changed as it runs.
//!
//! The ring is the chain closed on itself: twelve blades, each a mass on its spring to the disk, joined to their
//! neighbors by the coupling springs (`vib_models::live_ring::LiveRing`). It runs under a force on every blade, its
//! phase stepping 2πE/N, dwelling at one frequency or sweeping up through the band; a blade's spring and the coupling
//! change as it runs, on their handles and in the boxes. Left: the ring (blades, coupling, mistuning and Roll, the
//! engine order), the drive (its frequency, or a sweep), the picked blade and its stiffness, then the Things to try
//! (`native/data/variability_page.json`, the Python's). Center: the ring, the run's controls, the picked blade's
//! displacement (scrubbed when paused) beside its free body, each blade's response over the tuned ring's, and the
//! readout. Right: the Scatter tab (the course's chain with every property scattered: the receptance's band, each
//! mode's spread by Monte Carlo and to first order), the Ring modes (tuned against this ring's, how many blades each
//! moves), the Forced response over the band (this ring's, and the amplification against mistuning) and Theory, which
//! points to the notes.
//!
//! What the page shows is `vib_models::variability_views`' (golden-checked against the Python); this binds the
//! controls to the state (`VariabilityState`) and draws. The scattered chains are worked out when the Scatter tab
//! shows and the chain, a scatter or the count has changed; the amplification curve once for each ring and order.
//!
//! Working on it: `tests/variability_page.rs` (every control named, the amplitudes settling, the handles and a click
//! on a blade, Roll, the sweep, the tabs, the trials and predictions after play, Reset and Defaults, a practice setup,
//! following the chain).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32, Stroke};
use egui_plot::{Bar, BarChart, HLine, LineStyle, MarkerShape, PlotPoints, Points, Polygon, VLine};
use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::free_body::ArrowScale;
use vib_models::grips::Grip;
use vib_models::live_ring::{LiveRing, MAX_STEPS};
use vib_models::plot::Curve;
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, number};
use vib_models::variability::MonteCarlo;
use vib_models::variability_trials::{
    self as trials, MAX_BLADES, SPEEDS, TAB_FORCED, TAB_MODES, TAB_SCATTER, VariabilityState,
};
use vib_models::variability_views::{self as view, COLORS, MAX_SWING, TRACE_S};

use crate::data::ThemeData;
use crate::drawn::free_body_named;
use crate::look::color;
use crate::page::Page;
use crate::plots::{self, SteadyRange, dashed, dots, line, named, scrub_diamond, still};
use crate::present;
use crate::rich;
use crate::ring_drawn::{RingDid, RingPaint, RingView};
use crate::trials::{Ask, Run, TrialBox};

pub const DATA: &str = include_str!("../../data/variability_page.json");
pub const TABS: [&str; 4] = ["Scatter", "Ring modes", "Forced", "Theory"];
pub const FORCES_NAME: &str = "The forces on the picked blade";
const MAX_DOF: usize = 8;
const PLAYED_AFTER: f64 = 10.0; // s of run: long enough for the response to settle after a change
const STEP: f64 = 0.25; // s: a test's step's slice
const TEXT_EVERY: f64 = 0.2; // s between rewrites of the free-body diagram's sizes
const DOF_TIP: &str = "Same chain as the Simulation page; changing it here changes it there too.";
const TRIALS_TIP: &str = "<p>Scatter and rings to come back to, the ring set running at once. Once you've handled \
                          it, some ask you to predict what you'll see first.</p>";
const THEORY: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run \
                      bar, or F1.</p>";
const EDIT_NOTE: &str = "Its nominal masses, springs and dampers are edited on the Simulation page.";

/// A handle's limits and feel (`GRIPS`): the blade's stiffness factor 1 + δ, the coupling k_c / k.
pub fn grip(name: &str) -> Grip {
    match name {
        "blade" => Grip::new("blade", 0.5, 2.0, 5.0, 0.0),
        _ => Grip::new("coupling", 0.0005, 1.0, 0.4, 0.0),
    }
}

/// A trial from the exported JSON (`core/plain.py`'s form of `VariabilityState`), its prediction left to the trial
/// box: a field it leaves out, the default's.
pub fn trial(v: &Value) -> VariabilityState {
    let d = VariabilityState::default();
    let list = |k: &str| -> Vec<f64> {
        v[k].as_array()
            .map(|a| a.iter().filter_map(Value::as_f64).collect())
            .unwrap_or_default()
    };
    let f = |k: &str, d: f64| v[k].as_f64().unwrap_or(d);
    let u = |k: &str, d: usize| v[k].as_u64().map_or(d, |x| x as usize);
    VariabilityState {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        masses: list("masses"),
        springs: list("springs"),
        dampers: list("dampers"),
        mass: f("mass", d.mass),
        stiffness: f("stiffness", d.stiffness),
        damping: f("damping", d.damping),
        count: u("count", d.count),
        blades: u("blades", d.blades),
        coupling: f("coupling", d.coupling),
        mistuning: f("mistuning", d.mistuning),
        seed: v["seed"].as_u64().unwrap_or(d.seed),
        pattern: list("pattern"),
        engine_order: v["engine_order"].as_i64().unwrap_or(d.engine_order),
        hz: v["hz"].as_f64(),
        sweep: v["sweep"].as_bool().unwrap_or(d.sweep),
        blade: u("blade", d.blade),
        mode: u("mode", d.mode),
        tab: u("tab", d.tab),
        speed: f("speed", d.speed),
    }
}

fn opening_chain() -> ChainSystem {
    ChainSystem::uniform(4, 1.0, 400.0, 2.0).expect("the course's chain")
}

/// What the Scatter tab's chains are worked out from: the chain, the scatter and the count.
fn chains_key(system: &ChainSystem, s: &VariabilityState) -> Vec<u64> {
    system
        .masses()
        .iter()
        .chain(system.stiffness())
        .chain(system.damping())
        .chain(&[s.mass, s.stiffness, s.damping])
        .map(|v| v.to_bits())
        .chain([s.count as u64])
        .collect()
}

type Amplification = (Vec<f64>, Vec<f64>);

pub struct VariabilityPage {
    pub live: LiveRing,
    pub state: VariabilityState, // the controls' values, resolved, the Scatter tab's chain in its chain fields
    pub followed: ChainSystem,   // the course's chain, as last followed: the Scatter tab's
    pub trials: Vec<VariabilityState>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub ring_view: RingView,
    handled_at: Option<f64>,
    grip_start: f64,
    arrows: ArrowScale,
    labels: Vec<String>, // the free-body diagram's sizes as last written
    labels_at: f64,
    /// Paused: the time the ring is drawn at, scrubbed back on the trace.
    pub scrub: Option<f64>,
    trace_y: SteadyRange,
    budget: Budget,
    gain: f64,
    /// The scattered chains: what they were worked out from, the frequencies, the draws.
    pub chains: Option<(Vec<u64>, Vec<f64>, MonteCarlo)>,
    curves: HashMap<(usize, u64, i64), Amplification>,
}

impl VariabilityPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/variability_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<VariabilityState> = list.iter().map(trial).collect();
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
        let start = trials::resolve(&VariabilityState::default());
        let mut page = Self {
            live: trials::live(&start).expect("the opening ring's run"),
            state: start,
            followed: opening_chain(),
            trials,
            trial_box,
            tips,
            running: false,
            ring_view: RingView::default(),
            handled_at: None,
            grip_start: 0.0,
            arrows: ArrowScale::new(1.0),
            labels: Vec::new(),
            labels_at: f64::NEG_INFINITY,
            scrub: None,
            trace_y: SteadyRange::default(),
            budget: Budget::default(),
            gain: 0.0,
            chains: None,
            curves: HashMap::new(),
        };
        page.setup(&VariabilityState::default(), false);
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    /// The page set up as `t` says, a new ring at rest, started if `start` (`_setup`).
    pub fn setup(&mut self, t: &VariabilityState, start: bool) {
        let resolved = trials::resolve(t);
        let Ok(live) = trials::live(&resolved) else {
            return;
        };
        self.live = live;
        self.state = VariabilityState {
            name: String::new(),
            note: String::new(),
            ..resolved.with_system(&self.followed)
        };
        self.arrows = ArrowScale::new(1.0);
        self.labels_at = f64::NEG_INFINITY;
        self.budget.forget();
        self.gain = 0.0;
        self.handled_at = None;
        self.scrub = None;
        self.trace_y.reset();
        self.running = start;
    }

    /// The trial's chain, if it has one, taken as the course's (`_take_chain`).
    fn take_chain(&mut self, t: &VariabilityState) {
        if let Some(system) = t.chain() {
            self.followed = system;
        }
    }

    /// A Thing to try: its chain through the course, set up as it says, and set going (`apply_trial`).
    pub fn apply_trial(&mut self, t: &VariabilityState) {
        self.take_chain(t);
        self.setup(t, true);
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t);
        }
    }

    /// Whether the reader has handled the ring (a change, a grip).
    pub fn handled_yet(&self) -> bool {
        self.handled_at.is_some()
    }

    /// The settings changed as the ring runs: the ring and the drive changed where they differ (`_apply`).
    pub fn apply(&mut self, state: VariabilityState) {
        let resolved = trials::resolve(&state);
        if trials::configure(&mut self.live, &resolved).is_ok() {
            self.state = resolved;
        }
    }

    /// A field changed in its box, as `_on_field` takes it: the blades a new ring (going on if it was), the mistuning
    /// a new pattern, the engine order its tuned resonance.
    pub fn field(&mut self, name: &str, next: VariabilityState) {
        self.handled();
        match name {
            "blades" => {
                let running = self.running;
                let t = VariabilityState {
                    pattern: vec![],
                    hz: None,
                    ..next
                };
                self.setup(&t, running);
                self.handled_at = Some(self.live.t);
            }
            "mistuning" => self.apply(VariabilityState {
                pattern: vec![],
                ..next
            }),
            "engine_order" => self.apply(VariabilityState { hz: None, ..next }),
            _ => self.apply(next),
        }
    }

    /// Another pattern at the same mistuning, as the ring runs (`_on_roll`).
    pub fn roll(&mut self) {
        self.handled();
        let s = trials::rolled(&self.state);
        self.apply(s);
    }

    /// Blade j's stiffness change set (%), as it runs (`_on_blade_k`).
    pub fn set_blade(&mut self, j: usize, change: f64) {
        self.handled();
        let s = trials::with_blade(&self.state, j, change);
        self.apply(s);
    }

    /// The picked blade's stiffness change (%).
    pub fn blade_change(&self) -> f64 {
        let d = trials::deltas(&self.state);
        100.0 * d[self.state.blade.min(d.len() - 1)]
    }

    /// The course's chain, as the page shows when it's changed there: the Scatter tab's (`set_system`).
    pub fn follow(&mut self, system: &ChainSystem) {
        self.followed = system.clone();
        self.state = self.state.with_system(system);
    }

    /// Back to rest at t = 0, the ring as it is, waiting (`reset`).
    fn reset_run(&mut self) {
        self.live.reset();
        self.arrows = ArrowScale::new(1.0);
        self.labels_at = f64::NEG_INFINITY;
        self.gain = 0.0;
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

    /// The scattered chains for the chain and scatter there are, worked out if they've changed.
    pub fn worked_chains(&mut self) -> Option<&(Vec<u64>, Vec<f64>, MonteCarlo)> {
        let key = chains_key(&self.followed, &self.state);
        if self.chains.as_ref().is_none_or(|(k, _, _)| *k != key) {
            let f = view::frf_grid(&self.followed).ok()?;
            let mc = view::chains(&self.followed, trials::scatter(&self.state), self.state.count, &f).ok()?;
            self.chains = Some((key, f, mc));
        }
        self.chains.as_ref()
    }

    /// The amplification against mistuning for the ring and order there are, worked out once for each.
    fn amplification(&mut self) -> Amplification {
        let r = &self.live.ring;
        let key = (r.blades, r.coupling.to_bits(), self.live.drive.engine_order);
        self.curves
            .entry(key)
            .or_insert_with(|| view::curve(key.0, f64::from_bits(key.1), key.2))
            .clone()
    }

    /// Display units a meter, so the largest swing lately is MAX_SWING: it shrinks at once, grows slowly (`_gain`).
    fn gain(&mut self) -> f64 {
        let r = &self.live.record;
        let from = r.window_start(TRACE_S);
        let n = self.live.n();
        let peak = (from..r.len())
            .flat_map(|i| r.row(i)[..n].iter().map(|v| v.abs()).collect::<Vec<f64>>())
            .fold(0.0f64, f64::max);
        if peak > 0.0 {
            let gain = MAX_SWING / peak;
            self.gain = if self.gain <= 0.0 || gain < self.gain {
                gain
            } else {
                self.gain + 0.03 * (gain - self.gain)
            };
        }
        self.gain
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
            "energy.potential",
            "energy.dissipated",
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
        let speed = (*value).abs().max(range.0.abs().max(0.1)) * 0.005;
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

    /// A whole-number box from `low` to `most`, labelled `label` and named `name`: whether it changed.
    fn count(
        ui: &mut egui::Ui,
        label: &str,
        name: &str,
        value: &mut usize,
        (low, most): (usize, usize),
        tip: &str,
    ) -> bool {
        let l = ui.label(label);
        let r = ui
            .add(egui::DragValue::new(value).range(low..=most).speed(0.05))
            .labelled_by(l.id);
        let name = name.to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let tip = |k: &str| self.tip(k);
        let (t_blades, t_coupling, t_mistuning, t_roll, t_eo) =
            (tip("blades"), tip("coupling"), tip("mistuning"), tip("roll"), tip("eo"));
        let (t_hz, t_sweep, t_blade, t_blade_k) = (tip("hz"), tip("sweep"), tip("blade"), tip("blade_k"));
        let mut s = self.state.clone();
        let mut changed: Option<&str> = None;
        let mut roll = false;
        let mut blade_k = None;

        ui.strong("The ring");
        egui::Grid::new("variability ring").num_columns(2).show(ui, |ui| {
            if Self::count(ui, "Blades:", "Blades", &mut s.blades, (2, MAX_BLADES), &t_blades) {
                changed = Some("blades");
            }
            if Self::number(
                ui,
                "Coupling:",
                "Coupling",
                &mut s.coupling,
                (0.05, 100.0),
                2,
                " %",
                &t_coupling,
            ) {
                changed = Some("coupling");
            }
            if Self::number(
                ui,
                "Mistuning:",
                "Mistuning",
                &mut s.mistuning,
                (0.0, 20.0),
                2,
                " %",
                &t_mistuning,
            ) {
                changed = Some("mistuning");
            }
        });
        let r = ui.button("Roll another pattern");
        roll = r.clicked() || roll;
        rich::tip(r, &t_roll);
        egui::Grid::new("variability order").num_columns(2).show(ui, |ui| {
            let l = ui.label("Engine order:");
            let mut eo = s.engine_order.max(0) as usize;
            let r = ui
                .add(egui::DragValue::new(&mut eo).range(0..=s.blades / 2).speed(0.05))
                .labelled_by(l.id);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Engine order"));
            if r.changed() {
                s.engine_order = eo as i64;
                changed = Some("engine_order");
            }
            rich::tip(r, &t_eo);
            ui.end_row();
        });
        ui.separator();

        ui.strong("The drive");
        egui::Grid::new("variability drive").num_columns(2).show(ui, |ui| {
            let mut hz = s.hz.unwrap_or(0.0);
            if Self::number(ui, "Frequency:", "Frequency", &mut hz, (0.1, 100.0), 3, " Hz", &t_hz) {
                s.hz = Some(hz);
                changed = Some("hz");
            }
        });
        let r = ui.checkbox(&mut s.sweep, "Sweep through the band");
        if r.changed() {
            changed = Some("sweep");
        }
        rich::tip(r, &t_sweep);
        ui.separator();

        ui.strong("The picked blade");
        egui::Grid::new("variability blade").num_columns(2).show(ui, |ui| {
            let mut blade = self.state.blade + 1;
            if Self::count(ui, "Blade:", "Blade", &mut blade, (1, self.state.blades), &t_blade) {
                self.state.blade = blade - 1;
                s.blade = blade - 1;
            }
            let mut k = self.blade_change();
            if Self::number(
                ui,
                "Its stiffness:",
                "Its stiffness",
                &mut k,
                (-50.0, 100.0),
                2,
                " %",
                &t_blade_k,
            ) {
                blade_k = Some(k);
            }
        });
        if roll {
            self.roll();
        } else if let Some(k) = blade_k {
            self.set_blade(self.state.blade, k);
        } else if let Some(name) = changed {
            self.field(name, s);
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
        let blade = self.state.blade.min(self.live.n() - 1);
        let gain = self.gain();
        let picture = view::ring_picture(&self.live, gain, blade, scrubbed);
        let ring_paint = RingPaint {
            structure: paint("structure"),
            grey: paint("grey"),
            force: paint("force"),
            strong: paint("strong"),
            background: paint("background"),
        };
        // the Python's center column: the ring 4 parts, the motion 2, the blades 2, the rows between
        let parts = (ui.available_height() - 140.0).max(400.0) / 8.0;
        let tip = self.tip("ring");
        let did = self
            .ring_view
            .ui(ui, (4.0 * parts).clamp(220.0, 420.0), picture, &ring_paint, &tip);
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

        let fb = view::free_body(&self.live, blade, Some(&mut self.arrows));
        let t = self.live.t;
        if t - self.labels_at >= TEXT_EVERY || self.labels.len() != fb.arrows.len() + 1 || t < self.labels_at {
            self.labels = crate::plane_body::sizes(&fb);
            self.labels_at = t;
        }
        let forces_tip = self.tip("forces_plot");
        let height = (2.0 * parts).clamp(150.0, 260.0);
        let labels = self.labels.clone();
        crate::drawn::beside(
            ui,
            height,
            0.6,
            |ui| {
                self.trace(ui, height, blade, paint, scrubbed);
            },
            |ui| {
                let h = ui.available_height().min(height);
                let r = ui
                    .scope(|ui| free_body_named(ui, h, &fb, &labels, FORCES_NAME, paint))
                    .response;
                rich::tip(r, &forces_tip);
            },
        );
        let bv = view::blades_view(&self.live);
        self.blades(ui, (2.0 * parts).clamp(120.0, 220.0), &bv, paint);
        rich::label(ui, &view::readout(&self.live, &bv), false);
    }

    fn hand(&mut self, did: Vec<RingDid>) {
        for d in did {
            match d {
                RingDid::Picked(j) => self.state.blade = j.min(self.live.n() - 1),
                RingDid::GripTaken(name, j) => {
                    self.grip_start = if name == "blade" {
                        self.state.blade = j.min(self.live.n() - 1);
                        1.0 + trials::deltas(&self.state)[self.state.blade]
                    } else {
                        self.state.coupling / 100.0
                    };
                }
                RingDid::GripMoved(name, j, distance) => {
                    let value = grip(name).dragged(self.grip_start, distance);
                    if name == "blade" {
                        self.set_blade(j, 100.0 * (value - 1.0));
                    } else {
                        self.handled();
                        let s = VariabilityState {
                            coupling: 100.0 * value,
                            ..self.state.clone()
                        };
                        self.apply(s);
                    }
                }
                RingDid::GripReleased(..) => {}
            }
        }
    }

    /// The picked blade's displacement as it runs, the tuned ring's steady amplitude either side, the changes
    /// marked; paused, pressed to scrub.
    fn trace(
        &mut self,
        ui: &mut egui::Ui,
        height: f32,
        blade: usize,
        paint: &dyn Fn(&str) -> Color32,
        scrubbed: Option<f64>,
    ) {
        let tv = view::trace(&self.live, blade);
        let lin = (false, false);
        let scrub_at = scrubbed.or(self.scrub);
        let tip = self.tip("trace_plot");
        let y = if tv.top > 0.0 {
            self.trace_y.fit(-tv.top, tv.top)
        } else {
            self.trace_y.shown
        };
        let first = self.live.record.t.first().copied();
        let marks: Vec<f64> = self.live.edits.iter().copied().filter(|e| *e >= tv.span.0).collect();
        let response = still(ui, "trace", height.max(100.0), "Time (s)", "Displacement (m)")
            .x_unprefixed()
            .show(ui, |p| {
                p.set_plot_bounds_x(tv.span.0..=tv.span.1);
                plots::y_range(p, y);
                for m in &marks {
                    p.vline(
                        VLine::new("", *m)
                            .color(paint("grey"))
                            .style(LineStyle::Dashed { length: 6.0 }),
                    );
                }
                if tv.tuned > 0.0 {
                    for sign in [1.0, -1.0] {
                        p.hline(
                            HLine::new("", sign * tv.tuned)
                                .color(paint("fit"))
                                .width(1.5)
                                .style(LineStyle::Dashed { length: 6.0 }),
                        );
                    }
                }
                p.line(line("", &tv.picked, paint("strong"), 2.0, lin));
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

    /// Each blade's response over the tuned ring's, the tuned ring's 1 dashed and Whitehead's bound dotted.
    fn blades(&self, ui: &mut egui::Ui, height: f32, bv: &view::BladesView, paint: &dyn Fn(&str) -> Color32) {
        let n = self.live.n();
        let force = paint("force");
        let bars: Vec<Bar> = bv
            .bars
            .x
            .iter()
            .zip(&bv.bars.y)
            .map(|(x, y)| Bar::new(*x, *y).width(0.7).fill(force).stroke((0.0, force)))
            .collect();
        let top = bv.bars.y.iter().fold(bv.bound, |m, v| m.max(*v)) * 1.08;
        let response = still(ui, "blades", height, "Blade", "Response / tuned").show(ui, |p| {
            p.set_plot_bounds_x(0.4..=(n as f64 + 0.6));
            p.set_plot_bounds_y(0.0..=top);
            p.bar_chart(BarChart::new("", bars).allow_hover(false));
            p.hline(
                HLine::new("", 1.0)
                    .color(paint("strong"))
                    .width(1.5)
                    .style(LineStyle::Dashed { length: 6.0 }),
            );
            p.hline(
                HLine::new("", bv.bound)
                    .color(paint("grey"))
                    .width(1.5)
                    .style(LineStyle::Dotted { spacing: 4.0 }),
            );
        });
        named(&response.response, "Response / tuned against Blade");
        rich::tip(response.response, &self.tip("blades_plot"));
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
                TAB_SCATTER => self.scatter_tab(ui, paint),
                TAB_MODES => self.modes_tab(ui, paint),
                TAB_FORCED => self.forced_tab(ui, paint),
                _ => {
                    rich::label(ui, THEORY, false);
                }
            });
    }

    fn scatter_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let t_cov = self.tip("cov");
        let t_count = self.tip("count");
        let mut s = self.state.clone();
        let mut next_chain = None;
        ui.strong("The chain");
        egui::Grid::new("variability chain").num_columns(2).show(ui, |ui| {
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
        });
        ui.weak(EDIT_NOTE);
        ui.strong("Scatter (CoV)");
        let mut changed = false;
        egui::Grid::new("variability scatter").num_columns(2).show(ui, |ui| {
            changed |= Self::number(
                ui,
                "Masses:",
                "Scatter in the masses",
                &mut s.mass,
                (0.0, 30.0),
                1,
                " %",
                &t_cov,
            );
            changed |= Self::number(
                ui,
                "Springs:",
                "Scatter in the springs",
                &mut s.stiffness,
                (0.0, 30.0),
                1,
                " %",
                &t_cov,
            );
            changed |= Self::number(
                ui,
                "Dampers:",
                "Scatter in the dampers",
                &mut s.damping,
                (0.0, 100.0),
                1,
                " %",
                &t_cov,
            );
            changed |= Self::count(ui, "Chains drawn:", "Chains drawn", &mut s.count, (20, 2000), &t_count);
        });
        if let Some(system) = next_chain {
            self.follow(&system);
        } else if changed {
            self.state = s;
        }
        let system = self.followed.clone();
        let sc = trials::scatter(&self.state);
        let Some((_, f, mc)) = self.worked_chains() else {
            return;
        };
        let Ok(cv) = view::chains_view(&system, sc, f, mc) else {
            return;
        };
        let logs = (true, true);
        let band = paint("mass.0");
        let fill = Color32::from_rgba_unmultiplied(band.r(), band.g(), band.b(), 60);
        let lg = |v: f64| v.max(1e-300).log10();
        let response = still(ui, "frf", 200.0, "Frequency (Hz)", "|Receptance| (m/N)")
            .logs(true, true)
            .legend()
            .show(ui, |p| {
                if let (Some(lo), Some(hi)) = (cv.nominal.x.first(), cv.nominal.x.last()) {
                    p.set_plot_bounds_x(lo.log10()..=hi.log10());
                }
                // the band, a trapezoid a segment (egui fills a convex shape)
                let (x, lo, hi) = (&cv.low.x, &cv.low.y, &cv.high.y);
                for i in 0..x.len().saturating_sub(1) {
                    let pts = vec![
                        [lg(x[i]), lg(lo[i])],
                        [lg(x[i + 1]), lg(lo[i + 1])],
                        [lg(x[i + 1]), lg(hi[i + 1])],
                        [lg(x[i]), lg(hi[i])],
                    ];
                    p.polygon(
                        Polygon::new("", PlotPoints::from(pts))
                            .fill_color(fill)
                            .stroke(Stroke::NONE)
                            .allow_hover(false),
                    );
                }
                p.line(line("", &cv.low, band, 1.0, logs));
                p.line(line("", &cv.high, band, 1.0, logs));
                for c in &cv.samples {
                    p.line(line("", c, paint("grey"), 1.0, logs));
                }
                p.line(line("nominal", &cv.nominal, paint("strong"), 2.5, logs));
            });
        named(&response.response, "|Receptance| against Frequency");
        rich::tip(response.response, &self.tip("frf_plot"));
        text_table(ui, "variability chains", &cv.head, &cv.rows, "Each mode's spread");
        rich::label(ui, &cv.peak, false);
        let response = still(ui, "histograms", 180.0, "Frequency deviation (%)", "Chains (density)")
            .x_unprefixed()
            .y_unprefixed()
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(-cv.span..=cv.span);
                for h in &cv.histograms {
                    let c = paint(&h.role);
                    let steps = steps(&h.edges, &h.density);
                    p.line(line(&h.name, &steps, c, 1.5, (false, false)).allow_band(false));
                    if !h.normal.is_empty() {
                        p.line(dashed("", &h.normal, c, 1.5, (false, false)));
                    }
                }
            });
        named(&response.response, "Chains (density) against Frequency deviation");
        rich::tip(response.response, &self.tip("hist_plot"));
        rich::label(ui, &cv.note, true);
    }

    fn modes_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let t_mode = self.tip("mode");
        ui.strong("The mode drawn");
        egui::Grid::new("variability mode").num_columns(2).show(ui, |ui| {
            let mut m = self.state.mode;
            if Self::count(ui, "Mode:", "Mode", &mut m, (1, self.live.n()), &t_mode) {
                self.state.mode = m;
            }
        });
        let Ok(mv) = view::modes_view(&self.live.ring, &self.live.deltas, self.state.mode) else {
            return;
        };
        let tip = self.tip("modes_plot");
        let (grey, mass) = (paint("grey"), paint("mass.0"));
        let tuned: Vec<Bar> = mv
            .tuned
            .x
            .iter()
            .zip(&mv.tuned.y)
            .map(|(x, y)| {
                Bar::new(*x, *y)
                    .width(0.8)
                    .fill(Color32::TRANSPARENT)
                    .stroke((1.5, grey))
            })
            .collect();
        let mistuned: Vec<Bar> = mv
            .mistuned
            .x
            .iter()
            .zip(&mv.mistuned.y)
            .map(|(x, y)| Bar::new(*x, *y).width(0.5).fill(mass).stroke((0.0, mass)))
            .collect();
        let n = mv.n as f64;
        let response = still(ui, "shape", 220.0, "Blade", "Blade amplitude").show(ui, |p| {
            p.set_plot_bounds_x(0.4..=(n + 0.6));
            p.set_plot_bounds_y(-1.1..=1.1);
            p.bar_chart(BarChart::new("", tuned).allow_hover(false));
            p.bar_chart(BarChart::new("", mistuned).allow_hover(false));
        });
        named(&response.response, "Blade amplitude against Blade");
        rich::tip(response.response, &tip);
        let lin = (false, false);
        let response = still(ui, "participation", 220.0, "Mode frequency (Hz)", "Blades moving")
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_y(0.0..=(n + 1.0));
                p.points(dots("tuned", &mv.pn_tuned, grey, 4.5, false, lin));
                crate::shown::record("series", "this ring"); // a name shows only in a legend
                p.points(
                    Points::new("this ring", PlotPoints::from(pairs(&mv.pn_mistuned)))
                        .shape(MarkerShape::Square)
                        .radius(4.5)
                        .filled(true)
                        .color(mass),
                );
                p.points(dots("", &mv.now, paint("force"), 7.5, false, lin));
            });
        named(&response.response, "Blades moving against Mode frequency");
        rich::tip(response.response, &tip);
        rich::label(ui, &mv.note, true);
    }

    fn forced_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let amp = self.amplification();
        let fv = view::forced_view(&self.live.ring, &self.live.deltas, self.live.drive.engine_order, &amp);
        let tip = self.tip("forced_plot");
        let lin = (false, false);
        let freq = self.live.drive.freq;
        let response = still(ui, "sweep", 250.0, "Frequency (Hz)", "Blade amplitude (m/N)").show(ui, |p| {
            if let (Some(lo), Some(hi)) = (fv.f.first(), fv.f.last()) {
                p.set_plot_bounds_x(*lo..=*hi);
            }
            for c in &fv.blades {
                p.line(line("", c, paint("mass.0"), 1.0, lin));
            }
            p.line(dashed("", &fv.tuned, paint("strong"), 2.5, lin));
            p.vline(
                VLine::new("", freq)
                    .color(paint("force"))
                    .width(1.5)
                    .style(LineStyle::Dashed { length: 6.0 }),
            );
        });
        named(&response.response, "Blade amplitude against Frequency");
        rich::tip(response.response, &tip);
        let logs = (true, false);
        let (mass, grey) = (paint("mass.0"), paint("grey"));
        let response = still(ui, "amplification", 250.0, "Mistuning (%)", "Worst blade / tuned")
            .logs(true, false)
            .legend_top_left()
            .show(ui, |p| {
                p.set_plot_bounds_y(0.9..=(fv.bound + 0.15));
                p.hline(
                    HLine::new("", fv.bound)
                        .color(grey)
                        .width(1.5)
                        .style(LineStyle::Dotted { spacing: 4.0 }),
                );
                p.line(line("mean", &fv.mean, mass, 2.0, logs));
                p.points(dots("", &fv.mean, mass, 2.5, true, logs));
                p.line(line("worst pattern", &fv.top, grey, 2.0, logs));
                p.points(
                    Points::new("", PlotPoints::from(crate::plots::points(&fv.top, true, false)))
                        .shape(MarkerShape::Up)
                        .radius(3.0)
                        .filled(true)
                        .color(grey),
                );
                // in the legend even tuned, where there's no point (`dots` draws an empty series as a placeholder)
                p.points(dots("this ring", &fv.now, paint("force"), 7.0, true, logs));
            });
        named(&response.response, "Worst blade / tuned against Mistuning");
        rich::tip(response.response, &tip);
        rich::label(ui, &fv.note, true);
    }
}

/// A table of texts: its head, then each row (the Python's rich-text table).
fn text_table(ui: &mut egui::Ui, id: &str, head: &[String], rows: &[Vec<String>], name: &'static str) {
    let r = egui::Frame::group(ui.style())
        .show(ui, |ui| {
            egui::Grid::new(id)
                .num_columns(head.len())
                .spacing([8.0, 3.0])
                .striped(true)
                .show(ui, |ui| {
                    for h in head {
                        ui.label(egui::RichText::new(h).strong().small());
                    }
                    ui.end_row();
                    for row in rows {
                        for cell in row {
                            ui.label(cell.replace("<sup>", "^").replace("</sup>", ""));
                        }
                        ui.end_row();
                    }
                });
        })
        .response;
    r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Grid, true, name));
}

/// A histogram's edges and densities as a step curve, no point twice in a row (drawn with `allow_band(false)`: egui
/// would merge its vertical pairs into a band).
fn steps(edges: &[f64], density: &[f64]) -> Curve {
    let (mut x, mut y): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    let mut put = |px: f64, py: f64| {
        if x.last() != Some(&px) || y.last() != Some(&py) {
            x.push(px);
            y.push(py);
        }
    };
    for (k, d) in density.iter().enumerate() {
        put(edges[k], *d);
        put(edges[k + 1], *d);
    }
    Curve::new(x, y)
}

fn pairs(c: &Curve) -> Vec<[f64; 2]> {
    c.x.iter().zip(&c.y).map(|(x, y)| [*x, *y]).collect()
}

fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

impl Default for VariabilityPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for VariabilityPage {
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
        self.trial_box.unpick();
        self.setup(&VariabilityState::default(), false);
        self.state.tab = tab;
    }

    fn no_pluck(&self) -> String {
        "Nothing to pluck: Space starts the engine-order force.".into()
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
            .downcast_ref::<VariabilityState>()
            .expect("Variability's setup is its state")
            .clone();
        self.trial_box.unpick();
        self.take_chain(&t);
        self.setup(&t, false);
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
        present::left("variability controls")
            .resizable(true)
            .default_size(290.0)
            .size_range(230.0..=400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("variability tabs")
            .resizable(true)
            .default_size(560.0)
            .size_range(340.0..=700.0)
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
