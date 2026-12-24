//! The Virtual modal test, ported (#689 item 14, port step 3) from `gui/modal_test.py` and `gui/modal_extraction.py`:
//! the chain struck or shaken live, its FRFs measured block by block from the force and the accelerometers, and its
//! modes extracted from them, against the exact ones.
//!
//! The chain is the course's (the Simulation page's), followed when it changes there; on this page it's tested as it
//! runs (`vib_models::live_modal_test::LiveModalTest`): the hammer strikes (or the shaker drives) a mass, the
//! accelerometers ride on theirs (marked on the chain), and m, k and c change as it runs, on the chain's handles and
//! in the boxes, this page's copy only (the test starts again on the new chain). Left: the chain's picked element and
//! its friction, the test (the exciter, where it acts, the hammer's blow, the accelerometers, the block and the
//! averages), then the Things to try (`native/data/test_page.json`, the Python's). Center: the chain beside the
//! struck mass's free body, the speed, the clock, Hit (a second blow inside a block rejects it) and Measure again,
//! the force and the response as they run (scrubbed when paused), and what the test is doing. Right: the Measurement
//! (the block filling, the FRF so far against the exact one, its phase and the coherence, under the processing,
//! which reprocesses the blocks in without measuring again), the Modes (extracted once the averages are in: peak
//! picking, the circle fit or LSCF, complex or real, against the exact ones, with the MAC matrix and the picked
//! mode's shape in the complex plane), the Stabilization diagram (LSCF's poles, picked by a click) and Theory, which
//! points to the notes.
//!
//! What the page shows is `vib_models::modal_test_views`' (golden-checked against the Python); this binds the
//! controls to the state (`ModalTestState`) and draws. The shaker's signal and each block's noise are the port's own
//! generator's, not NumPy's: a random test reads the same as the Python's only on average.
//!
//! Working on it: `tests/test_page.rs` (every control named, a hammer test filling its blocks, a hit inside a block,
//! the live changes and the friction box, the modes and their poles picked, the scrub, predictions after play,
//! Defaults, a practice setup, following the chain).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Align2, Color32, FontId, Rect, Sense, Stroke, pos2, vec2};
use egui_plot::{LineStyle, VLine};
use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::free_body::ArrowScale;
use vib_models::grips::Grip;
use vib_models::identification::{Method, Stability};
use vib_models::live_modal_test::{BLOCKS, Exciter, LiveModalTest, MAX_STEPS, Measurement};
use vib_models::measurement::{Estimator, Processing, Window};
use vib_models::modal_test_trials::{
    self as trials, ModalTestState, SPEEDS, TAB_MEASUREMENT, TAB_MODES, TAB_STABILIZATION, WINDOWS,
};
use vib_models::modal_test_views::{self as view, FrfView, HEADERS, ModesView};
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, number};

use crate::chain_drawn::{ChainDid, ChainPaint, ChainState, ChainView, Grips, Sensors};
use crate::controls::text_on;
use crate::data::ThemeData;
use crate::drawn::free_body_named;
use crate::look::{TEXT_PX, color};
use crate::page::Page;
use crate::plots::{SteadyRange, dashed, dots, line, scrub_diamond, still};
use crate::rich;
use crate::trials::{Ask, Run, TrialBox};

pub const DATA: &str = include_str!("../../data/test_page.json");
pub const TABS: [&str; 4] = ["Measurement", "Modes", "Stabilization", "Theory"];
pub const CHAIN_NAME: &str = "The chain under test";
pub const FORCES_NAME: &str = "The forces on the struck mass";
const MAX_DOF: usize = 8;
const PLAYED_AFTER: f64 = 10.0; // s of run: a test needs a block or two to show what changed
const HOLD_FRAMES: f64 = 0.25; // s (real): a blow's arrow stays this long on the chain, however fast it runs
const TEXT_EVERY: f64 = 0.2; // s between rewrites of the free-body diagram's sizes
const STEP: f64 = 10.0; // s: a test's step's slice
const POLE_REACH_PX: f32 = 8.0; // how near a click must be to pick a pole
const DOF_TIP: &str = "Same chain as the Simulation page; changing it here changes it there too.";
const TRIALS_TIP: &str = "<p>Setups to come back to, each set going at once. Once you've run a test, some ask you to \
                          predict what you'll see first.</p>";
const SPEED_TIP: &str = "<p>Simulated seconds per second. A block lasts minutes on a lightly damped chain: run it \
                         fast to watch the average build; slow it to 1× to see a blow.</p>";
const HIT_TIP: &str = "<p>Strike the mass now. The hammer strikes on its own once each block is full and the ring \
                       has died; a blow of yours inside a block is a double hit, and the block is thrown away.</p>";
const AGAIN_TIP: &str = "<p>Empty the average and measure again, the chain ringing on.</p>";
const AUTO_TIP: &str = "<p>One pole from each column that stays stable over five orders or more.</p>";
const CLEAR_TIP: &str = "<p>Use none, then click poles to add them one at a time.</p>";
const FORCES_TIP: &str = "<p>The forces on the struck (or shaken) mass now, a row each: the spring and the damper \
                          below it and above, the hammer's or the shaker's force, and friction's. The dashed row is \
                          their sum, m·ẍ. Slow the run to 1× to catch a blow.</p>";
const STAB_TIP: &str = "<p>LSCF's poles at every model order: gray where a pole is new, orange where its frequency \
                        held from the order below, dark where its damping held too. The poles used are ringed. \
                        <b>Click</b> a pole to use it or drop it; the fitted FRF and the Modes tab follow.</p>";
const MAC_TIP: &str = "<p>The MAC of each identified shape (rows) with each exact one (columns), at the \
                       accelerometers: 1 where they're the same shape, 0 where they share nothing.</p>";
const HEADER_TIPS: [&str; 9] = [
    "Exact mode number; 'extra' is an identified mode that matches none (a noise or computational pole)",
    "The exact natural frequency |λ|/2π (Hz)",
    "The identified one (Hz)",
    "Its error",
    "The exact damping ratio −Re λ/|λ|",
    "The identified one",
    "Its error. Damping is always the hardest to measure.",
    "The modal assurance criterion between the identified and exact shapes at the accelerometers: 1, the same",
    "The modal phase collinearity of the identified shape: 1 when its entries lie on one line in the complex plane \
     (a real mode), less the more they spread",
];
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

/// A trial from the exported JSON (`core/plain.py`'s form of `ModalTestState`), its prediction left to the trial
/// box: a field it leaves out, the default's.
pub fn trial(v: &Value) -> ModalTestState {
    let d = ModalTestState::default();
    let f = |k: &str, x: f64| v[k].as_f64().unwrap_or(x);
    let u = |k: &str, x: usize| v[k].as_u64().map_or(x, |n| n as usize);
    let i = |k: &str, x: i64| v[k].as_i64().unwrap_or(x);
    let b = |k: &str, x: bool| v[k].as_bool().unwrap_or(x);
    let list = |k: &str| -> Vec<f64> {
        v[k].as_array()
            .map(|a| a.iter().filter_map(Value::as_f64).collect())
            .unwrap_or_default()
    };
    ModalTestState {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        masses: list("masses"),
        springs: list("springs"),
        dampers: list("dampers"),
        exciter: v["exciter"].as_str().and_then(Exciter::from_name).unwrap_or(d.exciter),
        at: i("at", d.at),
        sensors: v["sensors"]
            .as_array()
            .map(|a| a.iter().filter_map(Value::as_i64).collect())
            .unwrap_or_default(),
        tip: f("tip", d.tip),
        blow: f("blow", d.blow),
        block: u("block", d.block),
        averages: u("averages", d.averages),
        window: v["window"].as_str().and_then(Window::from_name),
        exp_end: f("exp_end", d.exp_end),
        estimator: v["estimator"]
            .as_str()
            .and_then(Estimator::from_name)
            .unwrap_or(d.estimator),
        force_noise: f("force_noise", d.force_noise),
        response_noise: f("response_noise", d.response_noise),
        shown: i("shown", d.shown),
        method: v["method"].as_str().and_then(Method::from_name).unwrap_or(d.method),
        order: u("order", d.order),
        correct: b("correct", d.correct),
        real: b("real", d.real),
        shape: u("shape", d.shape),
        friction: f("friction", d.friction),
        speed: f("speed", d.speed),
        tab: u("tab", d.tab),
    }
}

fn opening_chain() -> ChainSystem {
    ChainSystem::uniform(4, 1.0, 400.0, 2.0).expect("the course's chain")
}

/// What a control's change does to the run (`_on_field`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Changed {
    /// The test, the analyzer or the chain's friction: the run set to the state as it runs.
    Run,
    /// Another exciter: its usual window too.
    Exciter,
    /// Another method: the poles picked by hand dropped.
    Method,
    /// Only what's drawn (the tab, the speed, the shape shown).
    View,
}

/// What the modes extracted depend on: worked out again when it changes (`_modes_view`'s key).
#[derive(Clone, Debug, PartialEq)]
struct ModesKey {
    blocks: usize,
    changed_at: f64,
    t: f64, // only when the run isn't done: past then the blocks don't change
    processing: Processing,
    method: Method,
    order: usize,
    correct: bool,
    real: bool,
    picked: Option<Vec<(usize, f64)>>,
    test: Measurement,
}

pub struct ModalTestPage {
    pub live: LiveModalTest,
    pub state: ModalTestState, // the controls' values, resolved, the run's chain in it
    pub followed: ChainSystem, // the course's chain, as last followed
    pub trials: Vec<ModalTestState>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub chain_view: ChainView,
    pub element: usize,
    handled_at: Option<f64>,
    grip_start: f64,
    /// LSCF's poles picked by hand, (order, Hz); None: picked automatically.
    pub picked: Option<Vec<(usize, f64)>>,
    modes: Option<(ModesKey, ModesView)>,
    arrows: ArrowScale,
    labels: Vec<String>, // the free-body diagram's sizes as last written
    labels_at: f64,
    /// Paused: the time the chain is drawn at, scrubbed back on the strip.
    pub scrub: Option<f64>,
    force_y: SteadyRange,
    response_y: SteadyRange,
    budget: Budget,
}

impl ModalTestPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/test_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<ModalTestState> = list.iter().map(trial).collect();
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
        let start = trials::resolve(&ModalTestState::default(), &chain);
        let mut chain_view = ChainView::default();
        chain_view.name = CHAIN_NAME;
        chain_view.grips = Some(Grips {
            fill: Color32::WHITE,
            edge: Color32::BLACK,
        });
        let mut page = Self {
            live: trials::live(&start, 1).expect("the opening chain's test"),
            state: start,
            followed: chain.clone(),
            trials,
            trial_box,
            tips,
            running: false,
            chain_view,
            element: usize::MAX, // the last mass's, once set up
            handled_at: None,
            grip_start: 0.0,
            picked: None,
            modes: None,
            arrows: ArrowScale::new(1.0),
            labels: Vec::new(),
            labels_at: f64::NEG_INFINITY,
            scrub: None,
            force_y: SteadyRange::default(),
            response_y: SteadyRange::default(),
            budget: Budget::default(),
        };
        page.setup(&ModalTestState::default(), &chain, false);
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    /// The page set up as `t` says on `system`, its run from rest, started if `start` (`_setup`).
    pub fn setup(&mut self, t: &ModalTestState, system: &ChainSystem, start: bool) {
        let resolved = trials::resolve(t, system);
        self.live = trials::live(&resolved, 1).expect("a chain's test");
        self.state = ModalTestState {
            name: String::new(),
            note: String::new(),
            ..resolved
        };
        if self.element >= self.live.n() {
            self.element = self.live.n() - 1; // as the Python's lists fill: a place past the end is the last
        }
        self.state.shape = self.state.shape.clamp(1, self.live.n());
        self.chain_view.set_masses(self.live.system.masses());
        self.arrows = ArrowScale::new(1.0);
        self.labels_at = f64::NEG_INFINITY;
        self.budget.forget();
        self.handled_at = None;
        self.picked = None;
        self.modes = None;
        self.scrub = None;
        self.force_y.reset();
        self.response_y.reset();
        self.running = start;
    }

    /// A Thing to try on the chain the page has (or its own): set up as it says, and set going (`apply_trial`).
    pub fn apply_trial(&mut self, t: &ModalTestState) {
        let system = t.chain().unwrap_or_else(|| self.frictionless());
        self.setup(t, &system, true);
    }

    /// The run's chain without its friction: what a trial that leaves the chain to the page starts from.
    fn frictionless(&self) -> ChainSystem {
        let s = &self.live.system;
        let n = s.n();
        ChainSystem::new(
            s.masses().to_vec(),
            s.stiffness().to_vec(),
            s.damping().to_vec(),
            vec![0.0; n],
            1.0,
        )
        .expect("the run's chain")
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t);
        }
    }

    /// Whether the reader has handled the run (a change, a grip, a hit).
    pub fn handled_yet(&self) -> bool {
        self.handled_at.is_some()
    }

    /// What a control's change does to the run (`_on_field`): resolved against the state's own chain, its friction
    /// the box's.
    pub fn changed(&mut self, what: Changed) {
        if what == Changed::View {
            return;
        }
        let n = self.live.n() as i64;
        self.state.at = self.state.at.clamp(0, n - 1);
        self.state.shown = self.state.shown.clamp(0, n - 1);
        let mut state = self.state.with_system(&self.live.system);
        if what == Changed::Exciter {
            state.window = None; // the exciter's usual one
            state.exp_end = 100.0;
        }
        let system = state.system();
        let state = trials::resolve(&state, &system);
        if what == Changed::Method {
            self.picked = None;
        }
        self.state = state;
        if trials::configure(&mut self.live, &self.state).is_ok() {
            self.chain_view.set_masses(self.live.system.masses());
        }
        self.handled();
    }

    /// A live change of this page's chain, not the course's.
    pub fn change_chain(&mut self, system: &ChainSystem) {
        self.handled();
        if self.live.set_system(system.clone()).is_ok() {
            self.budget.forget();
            self.chain_view.set_masses(self.live.system.masses());
            self.state = self.state.with_system(&self.live.system);
        }
    }

    /// The picked element's mass, spring or damper set to `value`, as it runs.
    pub fn set_element(&mut self, name: &str, value: f64) {
        let s = &self.live.system;
        let (mut m, mut k, mut c) = (s.masses().to_vec(), s.stiffness().to_vec(), s.damping().to_vec());
        let i = self.element;
        match name {
            "mass" => m[i] = value,
            "stiffness" => k[i] = value,
            _ => c[i] = value,
        }
        if let Ok(system) = ChainSystem::new(m, k, c, s.friction().to_vec(), 1.0) {
            self.change_chain(&system);
        }
    }

    fn element_value(&self, name: &str) -> f64 {
        let (s, i) = (&self.live.system, self.element);
        match name {
            "mass" => s.masses()[i],
            "stiffness" => s.stiffness()[i],
            _ => s.damping()[i],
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
            .unwrap_or_default();
        self.setup(&t, system, false);
    }

    /// Strike the mass at the next step (a hammer test).
    pub fn hit(&mut self) {
        self.handled();
        self.live.hit();
    }

    /// Empty the average and measure again, the chain ringing on.
    pub fn measure_again(&mut self) {
        self.handled();
        self.live.restart();
        self.picked = None;
    }

    /// Back to rest at t = 0, nothing measured, waiting (`reset`).
    fn reset_run(&mut self) {
        let _ = self.live.reset();
        self.arrows = ArrowScale::new(1.0);
        self.labels_at = f64::NEG_INFINITY;
        self.picked = None;
        self.modes = None;
        self.scrub = None;
        self.budget.forget();
        self.force_y.reset();
        self.response_y.reset();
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

    /// The modes extracted, worked out again only when what they depend on changed.
    pub fn modes_view(&mut self) -> &ModesView {
        let key = ModesKey {
            blocks: self.live.blocks.len(),
            changed_at: self.live.changed_at,
            t: if self.live.done() { 0.0 } else { self.live.t },
            processing: self.live.processing,
            method: self.state.method,
            order: self.state.order,
            correct: self.state.correct,
            real: self.state.real,
            picked: self.picked.clone(),
            test: self.live.test.clone(),
        };
        if self.modes.as_ref().is_none_or(|(k, _)| *k != key) {
            let mv = view::modes_view(&mut self.live, &self.state, self.picked.as_deref());
            self.modes = Some((key, mv));
        }
        &self.modes.as_ref().expect("worked out above").1
    }

    /// The poles used now, as (order, Hz).
    fn used(&mut self) -> Vec<(usize, f64)> {
        match &self.modes_view().stabilization {
            Some(s) => s.used.x.iter().zip(&s.used.y).map(|(x, o)| (*o as usize, *x)).collect(),
            None => vec![],
        }
    }

    /// A pole clicked on the diagram: used if it wasn't, dropped if it was (`_on_pole_clicked`).
    pub fn toggle_pole(&mut self, order: usize, hz: f64) {
        let mut picked = match &self.picked {
            Some(p) => p.clone(),
            None => self.used(),
        };
        if let Some(k) = picked
            .iter()
            .position(|(o, f)| *o == order && (f - hz).abs() <= 1e-6 * hz.max(1.0))
        {
            picked.remove(k);
        } else {
            picked.push((order, hz));
        }
        self.picked = Some(picked);
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let mut names: Vec<String> = [
            "force",
            "fit",
            "structure",
            "grey",
            "muted",
            "strong",
            "faint",
            "background",
            "stab_new",
            "stab_freq",
            "stab_stable",
            "mac_high",
            "good",
            "fair",
            "poor",
            "energy.potential",
            "energy.dissipated",
            "energy.friction",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        names.extend((0..4).map(|i| format!("mass.{i}")));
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
        let r = ui.add(
            egui::DragValue::new(value)
                .range(range.0..=range.1)
                .speed(speed)
                .max_decimals(digits)
                .custom_formatter(move |v, _| box_text(v, digits))
                .custom_parser(box_number)
                .suffix(suffix),
        );
        let name = name.to_string();
        let r = r.labelled_by(l.id);
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    /// A combo box of `items` (their names), named `name`, labelled `label` in a form's grid: whether it changed.
    fn combo<T: Copy + PartialEq>(
        ui: &mut egui::Ui,
        label: &str,
        name: &str,
        value: &mut T,
        items: &[T],
        text: impl Fn(T) -> String,
        tip: &str,
    ) -> bool {
        let l = ui.label(label);
        let before = *value;
        let r = egui::ComboBox::from_id_salt(name)
            .selected_text(text(before))
            .show_ui(ui, |ui| {
                for it in items {
                    ui.selectable_value(value, *it, text(*it));
                }
            })
            .response
            .labelled_by(l.id);
        let title = name.to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::ComboBox, true, &title));
        rich::tip(r, tip);
        ui.end_row();
        *value != before
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let tip = |k: &str| self.tip(k);
        let tips: HashMap<&str, String> = [
            "element",
            "element_m",
            "element_k",
            "element_c",
            "friction",
            "exciter",
            "at",
            "tip",
            "blow",
            "sensors",
            "block",
            "averages",
        ]
        .into_iter()
        .map(|k| (k, tip(k)))
        .collect();
        let n = self.live.n();
        let mut what = None;
        let mut next_chain = None;
        let mut element_change: Option<(&str, f64)> = None;
        ui.strong("The chain");
        egui::Grid::new("modal chain").num_columns(2).show(ui, |ui| {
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
            let names: Vec<usize> = (0..n).collect();
            Self::combo(
                ui,
                "Element:",
                "Element",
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
                let title = label.trim_end_matches(':');
                if Self::number(ui, label, title, &mut v, range, digits, suffix, &tips[key]) {
                    element_change = Some((name, v));
                }
            }
            let s = &mut self.state;
            if Self::number(
                ui,
                "Friction:",
                "Friction",
                &mut s.friction,
                (0.0, 100.0),
                2,
                " N",
                &tips["friction"],
            ) {
                what = Some(Changed::Run);
            }
        });
        ui.separator();

        ui.strong("The test");
        egui::Grid::new("modal test").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            if Self::combo(
                ui,
                "Exciter:",
                "Exciter",
                &mut s.exciter,
                &Exciter::ALL,
                |e| e.name().into(),
                &tips["exciter"],
            ) {
                what = Some(Changed::Exciter);
            }
            let mut at = s.at.max(0) as usize;
            let masses: Vec<usize> = (0..n).collect();
            if Self::combo(
                ui,
                "On mass:",
                "On mass",
                &mut at,
                &masses,
                |i| format!("m{}", i + 1),
                &tips["at"],
            ) {
                s.at = at as i64;
                what = what.or(Some(Changed::Run));
            }
            let hammer = s.exciter == Exciter::Hammer;
            ui.add_enabled_ui(hammer, |ui| {
                if Self::number(
                    ui,
                    "Blow lasts:",
                    "Blow lasts",
                    &mut s.tip,
                    (1.0, 500.0),
                    0,
                    " ms",
                    &tips["tip"],
                ) {
                    what = what.or(Some(Changed::Run));
                }
            });
            if Self::number(ui, "Force:", "Force", &mut s.blow, (0.1, 1e5), 1, " N", &tips["blow"]) {
                what = what.or(Some(Changed::Run));
            }
            let l = ui.label("Accelerometers:");
            let r = ui
                .horizontal_wrapped(|ui| {
                    let ticked: Vec<bool> = (0..n)
                        .map(|i| s.sensors.is_empty() || s.sensors.contains(&(i as i64)))
                        .collect();
                    let mut now = ticked.clone();
                    for (i, on) in now.iter_mut().enumerate() {
                        let name = format!("An accelerometer on m{}", i + 1);
                        let r = ui.checkbox(on, format!("m{}", i + 1));
                        r.widget_info(move || egui::WidgetInfo::selected(egui::Role::CheckBox, true, *on, &name));
                        rich::tip(r, &tips["sensors"]);
                    }
                    if now != ticked && now.iter().any(|t| *t) {
                        // one at least: the last one stays
                        s.sensors = if now.iter().all(|t| *t) {
                            vec![]
                        } else {
                            (0..n).filter(|i| now[*i]).map(|i| i as i64).collect()
                        };
                        what = what.or(Some(Changed::Run));
                    }
                })
                .response
                .labelled_by(l.id);
            rich::tip(r, &tips["sensors"]);
            ui.end_row();
            if Self::combo(
                ui,
                "Block:",
                "Block",
                &mut s.block,
                &BLOCKS,
                |b| b.to_string(),
                &tips["block"],
            ) {
                what = what.or(Some(Changed::Run));
            }
            let l = ui.label("Averages:");
            let r = ui
                .add(egui::DragValue::new(&mut s.averages).range(1..=50).speed(0.05))
                .labelled_by(l.id);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Averages"));
            if r.changed() {
                what = what.or(Some(Changed::Run));
            }
            rich::tip(r, &tips["averages"]);
            ui.end_row();
        });
        rich::label(ui, &view::info(&self.live), true);
        if let Some(system) = next_chain {
            self.follow(&system);
        } else {
            if let Some((name, v)) = element_change {
                self.set_element(name, v);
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
        let hold = if self.running {
            HOLD_FRAMES * self.state.speed
        } else {
            0.0
        };
        let d = view::chain_view(&self.live, scrubbed, hold);
        self.chain_view.fit(d.peak);
        self.chain_view.grips = Some(Grips {
            fill: paint("background"),
            edge: paint("strong"),
        });
        self.chain_view.sensors = Some(Sensors {
            on: d.sensors.clone(),
            fill: paint("strong"),
            edge: paint("background"),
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
        let state = ChainState {
            x: &d.x,
            force: d.force,
            target: d.target,
            force_scale: d.force_scale,
            ground: 0.0,
        };
        // the Python's center column: the body 3 parts, the force 2, the response 3, the rows between
        let parts = (ui.available_height() - 110.0).max(320.0) / 8.0;
        let height = (3.0 * parts).clamp(130.0, 260.0);
        let tip = self.tip("chain");
        let fb = view::free_body(&self.live, Some(&mut self.arrows));
        let t = self.live.t;
        if t - self.labels_at >= TEXT_EVERY || self.labels.len() != fb.arrows.len() + 1 || t < self.labels_at {
            self.labels = crate::plane_body::sizes(&fb);
            self.labels_at = t;
        }
        let width = ui.available_width();
        let did = ui
            .horizontal(|ui| {
                // the chain wider than its free body, as on Signals & spectra
                let did = ui
                    .allocate_ui(egui::vec2(0.6 * width, height), |ui| {
                        self.chain_view.ui(ui, height, &state, &chain_paint, &tip)
                    })
                    .inner;
                let r = ui
                    .allocate_ui(egui::vec2(ui.available_width(), height), |ui| {
                        free_body_named(ui, height, &fb, &self.labels, FORCES_NAME, paint)
                    })
                    .response;
                rich::tip(r, FORCES_TIP);
                did
            })
            .inner;
        self.hand(did);

        let mut hit = false;
        let mut again = false;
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
                Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(self.live.t, 4)),
                None => format!("t = {} s", number(self.live.t, 4)),
            };
            ui.label(clock);
            let hammer = self.live.test.exciter == Exciter::Hammer;
            hit = rich::tip(ui.add_enabled(hammer, egui::Button::new("Hit")), HIT_TIP).clicked();
            again = rich::tip(ui.button("Measure again"), AGAIN_TIP).clicked();
        });
        if hit {
            self.hit();
        }
        if again {
            self.measure_again();
        }
        self.strips(ui, parts, paint, scrubbed);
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

    /// The force and the response shown as the test runs, the changes marked; paused, pressed to scrub.
    fn strips(&mut self, ui: &mut egui::Ui, parts: f32, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let sv = view::strip(&self.live, &self.state);
        let lin = (false, false);
        let scrub_at = scrubbed.or(self.scrub);
        let strip_tip = self.tip("strip_plot");
        let force_y = self.force_y.fit(-sv.force_top, sv.force_top);
        let response_y = if sv.response_top > 0.0 {
            self.response_y.fit(-sv.response_top, sv.response_top)
        } else {
            self.response_y.shown
        };
        let first = self.live.record.t.first().copied();
        let mut pressed_at = None;
        for (id, label, curve, color, y, h) in [
            (
                "force strip",
                "Force (N)",
                &sv.force,
                paint("force"),
                force_y,
                2.0 * parts,
            ),
            (
                "response strip",
                &format!("{} (m/s²)", sv.label) as &str,
                &sv.response,
                paint("mass.0"),
                response_y,
                3.0 * parts,
            ),
        ] {
            let response = still(ui, id, h.max(70.0), "Time (s)", label)
                .x_unprefixed()
                .show(ui, |p| {
                    p.set_plot_bounds_x(sv.span.0..=sv.span.1);
                    if let Some((lo, hi)) = y {
                        p.set_plot_bounds_y(lo..=hi);
                    }
                    for m in &sv.marks {
                        p.vline(
                            VLine::new("change", *m)
                                .color(paint("grey"))
                                .style(LineStyle::Dashed { length: 6.0 }),
                        );
                    }
                    p.line(line("", curve, color, 1.0, lin));
                    if let Some(s) = scrub_at {
                        p.vline(VLine::new("", s).color(paint("strong")).width(1.5));
                    }
                    (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
                });
            if let Some(s) = scrub_at {
                scrub_diamond(ui, &response.transform, s, paint("strong"));
            }
            rich::tip(response.response.clone(), &strip_tip);
            let (pointer, pressed) = response.inner;
            if pressed && let Some(at) = pointer {
                pressed_at = Some(at.x);
            }
        }
        if let Some(x) = pressed_at
            && !self.running
            && let Some(first) = first
        {
            self.scrub = Some(x.clamp(first.max(sv.span.0), self.live.t));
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
            TAB_MEASUREMENT => {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.measurement_tab(ui, paint));
            }
            TAB_MODES => {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.modes_tab(ui, paint));
            }
            TAB_STABILIZATION => self.stabilization_tab(ui, paint),
            _ => {
                rich::label(ui, THEORY, false);
            }
        }
    }

    fn measurement_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let tips: HashMap<&str, String> = ["shown", "window", "estimator", "noise"]
            .into_iter()
            .map(|k| (k, self.tip(k)))
            .collect();
        let sensors = self.live.sensors();
        let mut what = None;
        ui.horizontal_wrapped(|ui| {
            let s = &mut self.state;
            let row = |ui: &mut egui::Ui, label: &str, add: &mut dyn FnMut(&mut egui::Ui) -> bool| {
                ui.label(label);
                add(ui)
            };
            let mut shown = s.shown.max(0) as usize;
            if row(ui, "Show:", &mut |ui| {
                let before = shown;
                let r = egui::ComboBox::from_id_salt("shown")
                    .selected_text(format!("m{}", shown + 1))
                    .show_ui(ui, |ui| {
                        for &i in &sensors {
                            ui.selectable_value(&mut shown, i, format!("m{}", i + 1));
                        }
                    })
                    .response;
                r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Show the response of"));
                rich::tip(r, &tips["shown"]);
                shown != before
            }) {
                s.shown = shown as i64;
                what = Some(Changed::Run);
            }
            let mut window = s.window.unwrap_or(Window::ForceExponential);
            if row(ui, "Window:", &mut |ui| {
                let before = window;
                let r = egui::ComboBox::from_id_salt("window")
                    .selected_text(window.name())
                    .show_ui(ui, |ui| {
                        for w in WINDOWS {
                            ui.selectable_value(&mut window, w, w.name());
                        }
                    })
                    .response;
                r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Window"));
                rich::tip(r, &tips["window"]);
                window != before
            }) {
                s.window = Some(window);
                what = Some(Changed::Run);
            }
            ui.end_row();
            if window == Window::ForceExponential {
                ui.label("to");
                let r = ui.add(
                    egui::DragValue::new(&mut s.exp_end)
                        .range(1.0..=100.0)
                        .speed(0.5)
                        .custom_formatter(|v, _| box_text(v, 0))
                        .custom_parser(box_number)
                        .suffix(" %"),
                );
                r.widget_info(|| {
                    egui::WidgetInfo::labeled(
                        egui::Role::SpinButton,
                        true,
                        "The exponential window at the block's end",
                    )
                });
                if r.changed() {
                    what = Some(Changed::Run);
                }
                rich::tip(r, &tips["window"]);
                ui.label("at the end");
            }
            let mut estimator = s.estimator;
            if row(ui, "Estimator:", &mut |ui| {
                let before = estimator;
                let r = egui::ComboBox::from_id_salt("estimator")
                    .selected_text(estimator.name())
                    .show_ui(ui, |ui| {
                        for e in [Estimator::H1, Estimator::H2] {
                            ui.selectable_value(&mut estimator, e, e.name());
                        }
                    })
                    .response;
                r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Estimator"));
                rich::tip(r, &tips["estimator"]);
                estimator != before
            }) {
                s.estimator = estimator;
                what = Some(Changed::Run);
            }
            ui.end_row();
            for (label, name, value) in [
                ("Noise, force:", "Noise on the force", &mut s.force_noise),
                ("responses:", "Noise on the responses", &mut s.response_noise),
            ] {
                ui.label(label);
                let r = ui.add(
                    egui::DragValue::new(value)
                        .range(0.0..=50.0)
                        .speed(0.1)
                        .custom_formatter(|v, _| box_text(v, 1))
                        .custom_parser(box_number)
                        .suffix(" %"),
                );
                r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, name));
                if r.changed() {
                    what = Some(Changed::Run);
                }
                rich::tip(r, &tips["noise"]);
            }
        });
        if let Some(w) = what {
            self.changed(w);
        }
        let parts = (ui.available_height() - 60.0).max(380.0) / 10.0;
        let lin = (false, false);
        let bv = view::block_view(&mut self.live, &self.state);
        let block_tip = self.tip("block_plot");
        let response = still(ui, "block", (2.0 * parts).max(80.0), "Time in the block (s)", "").show(ui, |p| {
            let pad = 0.01 * (bv.span.1 - bv.span.0);
            p.set_plot_bounds_x(bv.span.0 - pad..=bv.span.1 + pad);
            p.line(dashed("", &bv.window, paint("grey"), 1.0, lin));
            p.line(line("", &bv.force, paint("force"), 1.0, lin));
            p.line(line("", &bv.response, paint("mass.0"), 1.0, lin));
        });
        rich::tip(response.response, &block_tip);
        let modes = if self.live.done() {
            Some(self.modes_view().clone())
        } else {
            None
        };
        let fv = view::frf_view(&mut self.live, &self.state, modes.as_ref());
        self.frf_plots(ui, &fv, parts, paint);
        rich::label(ui, &fv.note, true);
    }

    fn frf_plots(&self, ui: &mut egui::Ui, fv: &FrfView, parts: f32, paint: &dyn Fn(&str) -> Color32) {
        let frf_tip = self.tip("frf_plot");
        let top = fv.exact.y.iter().fold(f64::MIN_POSITIVE, |m, v| m.max(*v));
        let (lo, hi) = (top.log10() - 4.0, top.log10() + 0.5);
        let ly = (false, true);
        let faint = paint("faint");
        ui.label(egui::RichText::new(&fv.label).small());
        crate::shown::record("label", &fv.label);
        let response = still(ui, "frf", (4.0 * parts).max(150.0), "Frequency (Hz)", "|A| (m/s²/N)")
            .logs(false, true)
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(fv.band.0..=fv.band.1);
                p.set_plot_bounds_y(lo..=hi);
                for f in &fv.modes {
                    p.vline(
                        VLine::new("", *f)
                            .color(faint)
                            .style(LineStyle::Dotted { spacing: 3.0 }),
                    );
                }
                p.line(dashed("exact", &fv.exact, paint("strong"), 1.5, ly));
                p.line(line("measured", &fv.estimate, paint("mass.0"), 1.5, ly));
                // in the legend from the start, as the Python's: drawn once the modes are in
                p.line(
                    line("the modes' fit", &fv.fit, paint("fit"), 1.5, ly).style(LineStyle::Dotted { spacing: 5.0 }),
                );
            });
        rich::tip(response.response, &frf_tip);
        let lin = (false, false);
        let response = still(ui, "phase", (2.0 * parts).max(70.0), "Frequency (Hz)", "Phase (°)").show(ui, |p| {
            p.set_plot_bounds_x(fv.band.0..=fv.band.1);
            p.set_plot_bounds_y(-185.0..=185.0);
            p.line(dashed("", &fv.exact_phase, paint("strong"), 1.5, lin));
            p.line(line("", &fv.phase, paint("mass.0"), 1.5, lin));
        });
        rich::tip(response.response, &frf_tip);
        let response = still(ui, "coherence", (2.0 * parts).max(70.0), "Frequency (Hz)", "Coherence").show(ui, |p| {
            p.set_plot_bounds_x(fv.band.0..=fv.band.1);
            p.set_plot_bounds_y(0.0..=1.05);
            p.line(line("", &fv.coherence, paint("mass.0"), 1.5, lin));
        });
        rich::tip(response.response, &frf_tip);
    }

    fn modes_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let tips: HashMap<&str, String> = ["method", "order", "correct", "real", "shape"]
            .into_iter()
            .map(|k| (k, self.tip(k)))
            .collect();
        let method_tips: Vec<String> = ["method_peak", "method_circle", "method_lscf"]
            .iter()
            .map(|k| self.tip(k))
            .collect();
        let mut what = None;
        let exponential = self.state.window == Some(Window::ForceExponential);
        ui.horizontal_wrapped(|ui| {
            let s = &mut self.state;
            ui.label("Method:");
            let before = s.method;
            let r = egui::ComboBox::from_id_salt("method")
                .selected_text(s.method.name())
                .show_ui(ui, |ui| {
                    for (m, tip) in Method::ALL.iter().zip(&method_tips) {
                        let r = ui.selectable_value(&mut s.method, *m, m.name());
                        rich::tip(r, tip);
                    }
                })
                .response;
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Method"));
            rich::tip(r, &tips["method"]);
            if s.method != before {
                what = Some(Changed::Method);
            }
            if s.method == Method::Lscf {
                ui.label("Highest order:");
                let r = ui.add(egui::DragValue::new(&mut s.order).range(4..=80).speed(0.1));
                r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Highest model order"));
                if r.changed() {
                    what = what.or(Some(Changed::Run));
                }
                rich::tip(r, &tips["order"]);
            }
            if exponential {
                let r = ui.checkbox(&mut s.correct, "Remove the window's damping");
                if r.changed() {
                    what = what.or(Some(Changed::Run));
                }
                rich::tip(r, &tips["correct"]);
            }
            let r = ui.checkbox(&mut s.real, "Real modes");
            if r.changed() {
                what = what.or(Some(Changed::Run));
            }
            rich::tip(r, &tips["real"]);
        });
        if let Some(w) = what {
            self.changed(w);
        }
        let mv = self.modes_view().clone();
        let r = egui::Frame::group(ui.style())
            .show(ui, |ui| {
                egui::Grid::new("modes table")
                    .num_columns(HEADERS.len())
                    .spacing([8.0, 3.0])
                    .striped(true)
                    .show(ui, |ui| {
                        for (h, tip) in HEADERS.iter().zip(HEADER_TIPS) {
                            ui.label(egui::RichText::new(*h).strong().small()).on_hover_text(tip);
                        }
                        ui.end_row();
                        for row in &mv.rows {
                            for (text, role) in row {
                                let mut t = egui::RichText::new(text);
                                if let Some(role) = role {
                                    t = t.color(paint(role));
                                }
                                ui.label(t);
                            }
                            ui.end_row();
                        }
                    });
            })
            .response;
        r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Grid, true, "The modes found against the exact ones"));
        rich::label(ui, &mv.note, true);
        ui.columns(2, |cols| {
            let ui = &mut cols[0];
            ui.horizontal(|ui| {
                ui.label("Shape of mode:");
                let r = ui.add(
                    egui::DragValue::new(&mut self.state.shape)
                        .range(1..=self.live.n())
                        .speed(0.05),
                );
                r.widget_info(|| {
                    egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "The identified mode whose shape is drawn")
                });
                rich::tip(r, &tips["shape"]);
            });
            let sv = view::shape_view(&mv, self.state.shape);
            ui.label(egui::RichText::new(&sv.title).small());
            crate::shown::record("label", &sv.title);
            let shape_tip = self.tip("shape_plot");
            let lin = (false, false);
            let response = still(ui, "shape", 200.0, "Real", "Imaginary")
                .with(|p| p.data_aspect(1.0))
                .show(ui, |p| {
                    p.set_plot_bounds_x(-1.2..=1.2);
                    p.set_plot_bounds_y(-1.2..=1.2);
                    p.line(dashed("", &sv.line, paint("grey"), 1.0, lin));
                    p.points(dots("", &sv.exact, paint("strong"), 5.5, false, lin));
                    p.points(dots("", &sv.found, paint("mass.0"), 3.0, true, lin));
                });
            rich::tip(response.response, &shape_tip);
            mac_plot(&mut cols[1], 220.0, &mv.macs, &mv.found, &mv.exact, paint);
        });
    }

    fn stabilization_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let done = self.live.done();
        let mv = self.modes_view().clone();
        let sv = mv.stabilization.as_ref();
        let lin = (false, false);
        let h = (ui.available_height() - 80.0).max(260.0);
        let colors = [
            (Stability::New, "new", paint("stab_new"), true),
            (Stability::Frequency, "f held", paint("stab_freq"), false),
            (Stability::Stable, "f and ζ held", paint("stab_stable"), true),
        ];
        let response = still(ui, "stabilization", h, "Frequency (Hz)", "Model order")
            .legend()
            .show(ui, |p| {
                if let Some(sv) = sv {
                    let pad = 0.02 * (sv.band.1 - sv.band.0);
                    p.set_plot_bounds_x(sv.band.0 - pad..=sv.band.1 + pad);
                    p.set_plot_bounds_y(-0.02 * sv.top as f64..=1.02 * (sv.top + 1) as f64);
                    p.line(line("", &sv.indicator, paint("grey"), 1.0, lin));
                    for (r, f) in mv.exact_hz.iter().enumerate() {
                        if sv.band.0 <= *f && *f <= sv.band.1 {
                            p.vline(
                                VLine::new("", *f)
                                    .color(paint(&format!("mode.{}", r % 8)))
                                    .style(LineStyle::Dotted { spacing: 3.0 }),
                            );
                        }
                    }
                }
                // every status in the legend from the start, as the Python's
                for (status, name, c, filled) in &colors {
                    let curve = sv
                        .and_then(|sv| sv.points.iter().find(|(s, _, _)| s == status))
                        .map(|(_, curve, _)| curve.clone())
                        .unwrap_or_default();
                    let mut points = dots(name, &curve, *c, 3.5, *filled, lin);
                    if *status == Stability::Frequency {
                        points = points.shape(egui_plot::MarkerShape::Cross).radius(4.0);
                    }
                    p.points(points);
                }
                let used = sv.map(|sv| sv.used.clone()).unwrap_or_default();
                p.points(dots("used", &used, paint("force"), 7.0, false, lin));
                (p.response().clicked(), p.response().interact_pointer_pos())
            });
        rich::tip(response.response.clone(), STAB_TIP);
        let (clicked, at) = response.inner;
        if clicked
            && let Some(at) = at
            && let Some(sv) = sv
        {
            let mut best: Option<(f32, usize, f64)> = None;
            for (_, curve, ids) in &sv.points {
                for ((x, y), (order, _)) in curve.x.iter().zip(&curve.y).zip(ids) {
                    let pos = response
                        .transform
                        .position_from_point(&egui_plot::PlotPoint::new(*x, *y));
                    let d = pos.distance(at);
                    if d <= POLE_REACH_PX && best.is_none_or(|b| d < b.0) {
                        best = Some((d, *order, *x));
                    }
                }
            }
            if let Some((_, order, x)) = best {
                self.toggle_pole(order, x);
            }
        }
        let mut auto = false;
        let mut clear = false;
        ui.horizontal_wrapped(|ui| {
            auto = rich::tip(ui.button("Pick automatically"), AUTO_TIP).clicked();
            clear = rich::tip(ui.button("Clear the poles"), CLEAR_TIP).clicked();
        });
        if auto {
            self.picked = None;
        }
        if clear {
            self.picked = Some(vec![]);
        }
        let note = match sv {
            Some(sv) => {
                let how = if self.picked.is_some() {
                    "picked by hand"
                } else {
                    "picked automatically"
                };
                format!(
                    "{} poles used, {how}. The mode indicator is drawn gray behind.",
                    sv.used.x.len()
                )
            }
            // another method's modes, or none yet (`_draw_stabilization`)
            None if done => "The diagram is LSCF's, once the averages are in.".to_string(),
            None => mv.note.split("<br>").next().unwrap_or_default().to_string(),
        };
        rich::label(ui, &note, true);
    }
}

/// The MAC of each identified shape (rows) with each exact one (columns): each cell colored from the background at
/// 0 to the theme's `mac_high` at 1, its value written on it (`MacPlot`).
fn mac_plot(
    ui: &mut egui::Ui,
    height: f32,
    macs: &[Vec<f64>],
    rows: &[String],
    cols: &[String],
    paint: &dyn Fn(&str) -> Color32,
) {
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, "MAC: identified vs exact shapes"));
    rich::tip(response, MAC_TIP);
    let painter = ui.painter_at(rect);
    let font = FontId::proportional(TEXT_PX);
    let small = FontId::proportional(TEXT_PX - 1.0);
    let text = ui.visuals().text_color();
    let title = "MAC: identified vs exact shapes";
    crate::shown::record("label", title);
    painter.text(
        pos2(rect.center().x, rect.top()),
        Align2::CENTER_TOP,
        title,
        font.clone(),
        text,
    );
    let grid = Rect::from_min_max(
        pos2(rect.left() + 78.0, rect.top() + 22.0),
        pos2(rect.right() - 6.0, rect.bottom() - 34.0),
    );
    let label = |at, align, s: &str, f: &FontId| {
        crate::shown::record("label", s);
        painter.text(at, align, s, f.clone(), text);
    };
    label(
        pos2(grid.center().x, rect.bottom()),
        Align2::CENTER_BOTTOM,
        "Exact mode",
        &font,
    );
    // turned up the left side, as pyqtgraph's axis label is, clear of the rows' names
    crate::shown::record("label", "Identified");
    let galley = painter.layout_no_wrap("Identified".into(), font.clone(), text);
    let at = pos2(rect.left(), grid.center().y + galley.size().x / 2.0);
    painter.add(egui::epaint::TextShape::new(at, galley, text).with_angle(-std::f32::consts::FRAC_PI_2));
    if macs.is_empty() || macs[0].is_empty() {
        return;
    }
    let (r, c) = (macs.len(), macs[0].len());
    let (w, h) = (grid.width() / c as f32, grid.height() / r as f32);
    let (low, high) = (paint("background"), paint("mac_high"));
    let mix = |v: f64| {
        let t = v.clamp(0.0, 1.0) as f32;
        let m = |a: u8, b: u8| (f32::from(a) + t * (f32::from(b) - f32::from(a))).round() as u8;
        Color32::from_rgb(m(low.r(), high.r()), m(low.g(), high.g()), m(low.b(), high.b()))
    };
    for (i, row) in macs.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            let cell = Rect::from_min_size(pos2(grid.left() + j as f32 * w, grid.top() + i as f32 * h), vec2(w, h));
            let fill = mix(*v);
            painter.rect_filled(cell, 0.0, fill);
            let s = format!("{v:.2}");
            crate::shown::record("label", &s);
            painter.text(cell.center(), Align2::CENTER_CENTER, s, small.clone(), text_on(fill));
        }
    }
    painter.rect_stroke(grid, 0.0, Stroke::new(1.0, paint("grey")), egui::StrokeKind::Middle);
    for (j, name) in cols.iter().enumerate() {
        label(
            pos2(grid.left() + (j as f32 + 0.5) * w, grid.bottom() + 3.0),
            Align2::CENTER_TOP,
            name,
            &small,
        );
    }
    for (i, name) in rows.iter().enumerate() {
        label(
            pos2(grid.left() - 4.0, grid.top() + (i as f32 + 0.5) * h),
            Align2::RIGHT_CENTER,
            name,
            &small,
        );
    }
}

fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

impl Default for ModalTestPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for ModalTestPage {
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
        self.setup(&ModalTestState::default(), &chain, false);
        self.state.tab = tab;
        self.trial_box.unpick();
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
            .downcast_ref::<ModalTestState>()
            .expect("the Virtual modal test's setup is its state")
            .clone();
        self.trial_box.unpick();
        let system = match t.chain() {
            Some(system) => {
                self.followed = system.clone();
                system
            }
            None => self.frictionless(),
        };
        self.setup(&t, &system, false);
    }

    fn step(&mut self, seconds: f64) {
        self.run_for(seconds);
    }

    fn frame(&mut self, dt: f64) {
        if !self.running {
            return;
        }
        let wanted = dt * self.state.speed;
        let duration = wanted.min(self.budget.allows(wanted));
        let (began, before) = (Instant::now(), self.live.t);
        let _ = self.live.advance(duration, MAX_STEPS);
        let ran = self.live.t - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.after_step();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        egui::Panel::left("modal test controls")
            .resizable(true)
            .default_size(290.0)
            .size_range(230.0..=400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        egui::Panel::right("modal test tabs")
            .resizable(true)
            .default_size(470.0)
            .size_range(340.0..=680.0)
            .show(ui, |ui| self.tabs(ui, &paint));
        egui::CentralPanel::default().show(ui, |ui| self.center(ui, &paint));
    }
}
