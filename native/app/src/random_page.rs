//! Random vibration, ported (#689 item 14, port step 3) from `gui/random_vibration.py` and `gui/random_chain_view.py`:
//! the chain shaken at its base or by random forces, live, its response's PSD, RMS and statistics built up as it runs
//! against the exact ones.
//!
//! The chain is the course's (the Simulation page's), followed when it changes there; on this page it's shaken as it
//! runs (`vib_models::live_random::LiveRandom`): its base moves with a base input, a force's arrow shows it as it
//! acts, and m, k and c change as it runs, on the chain's handles (`chain_drawn::ChainView` with `grips`) and in the
//! boxes, this page's copy only (`chain()` is the chain it follows, not its edits; a practice setup's own chain is
//! handed back to the course, as the Python's `hand_over`). Left: the chain's picked element, the input, the response
//! watched, the analyzer, then the Things to try (`native/data/random_page.json`, the Python's). Center: the chain,
//! the run's speed and clock, the response with ±σ and ±3σ of the exact RMS, the readout, and the RMS so far settling
//! toward the exact one within its expected scatter. Right: the PSD (the input's, its band's edges dragged; Welch's
//! estimate against H G Hᴴ; the cumulative RMS beside Miles'), the Statistics, Miles mode by mode, and Theory, which
//! points to the notes.
//!
//! What the page shows is `vib_models::random_views`' (golden-checked against the Python); this binds the controls to
//! the state (`RandomState`) and draws. The run's knots are the port's own generator's, not NumPy's: a trial reads
//! the same as the Python's only on average.
//!
//! Working on it: `tests/random_page.rs` (every control named, the run's estimates filling, the grips, a live change,
//! the band's edges, the kinds of input, predictions after play, Defaults, a practice setup, following the chain).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32};
use egui_plot::{HLine, LineStyle, PlotPoint, VLine};
use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::grips::Grip;
use vib_models::live_random::{LiveRandom, MAX_STEPS, shaped};
use vib_models::plot::Curve;
use vib_models::random_vibration::{BLOCKS, INPUTS, Input, QUANTITIES, Quantity};
use vib_models::random_views::{
    self as view, RandomState, SPEEDS, STRETCHES, TAB_MILES, TAB_PSD, TAB_STATISTICS, psd_units,
};
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, fmt, number};

use crate::chain_drawn::{ChainDid, ChainPaint, ChainState, ChainView, Grips, Watched};
use crate::data::ThemeData;
use crate::look::color;
use crate::page::Page;
use crate::plots::{SteadyRange, dashed, line, still};
use crate::present;
use crate::rich;
use crate::trials::{Ask, Run, TrialBox};

pub const DATA: &str = include_str!("../../data/random_page.json");
pub const TABS: [&str; 4] = ["PSD", "Statistics", "Miles", "Theory"];
const STEP: f64 = 10.0; // s: a test's step's slice (the Python page's `step`)
const PLAYED_AFTER: f64 = 5.0; // s: a random run needs longer than a swing to show what changed
const MAX_DOF: usize = 8;
const DECADES_SHOWN: (f64, f64) = (3.0, 6.0); // below the top of the input's PSD, and of the response's
const LINE_REACH_PX: f32 = 8.0; // how near a press must be to drag a band's edge
const CHAIN_NAME: &str = "The chain, shaken as it runs";
const DOF_TIP: &str = "Same chain as the Simulation page; changing it here changes it there too.";
const SPEED_TIP: &str = "<p>Simulated seconds per second. A lightly damped mode needs minutes of run for fine lines: \
speed it up to watch the estimates settle.</p>";
const TRIALS_TIP: &str = "<p>Setups to come back to, each started as a long-shaken chain would be. Once you've \
handled the chain, some ask you to predict what you'll see first.</p>";
const THEORY: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run \
bar, or F1.</p>";

/// What a control belongs to: the chain's element, the input's kind, the rest of the input or the response or the
/// analyzer (each changes the run), or the view alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Changed {
    Kind,
    Run,
    View,
}

/// The grips' meaning (the Python page's `GRIPS`).
pub fn grip(name: &str) -> Grip {
    match name {
        "mass" => Grip::new("mass", 0.001, 1e5, 0.4, 0.0),
        "stiffness" => Grip::new("stiffness", 0.01, 1e9, 0.3, 0.0),
        _ => Grip::new("damping", 0.0, 1e7, 0.3, 0.002),
    }
}

/// A trial from the exported JSON (`core/plain.py`'s form of `RandomState`), its prediction left to the trial box.
pub fn trial(v: &Value) -> RandomState {
    let num = |k: &str| v[k].as_f64().unwrap_or_else(|| panic!("{k}"));
    let opt = |k: &str| v[k].as_f64();
    let list = |k: &str| -> Vec<f64> {
        v[k].as_array()
            .map(|a| a.iter().filter_map(Value::as_f64).collect())
            .unwrap_or_default()
    };
    RandomState {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        masses: list("masses"),
        springs: list("springs"),
        dampers: list("dampers"),
        kind: match v["kind"].as_str() {
            Some("FORCE_ONE") => Input::ForceOne,
            Some("FORCE_ALL") => Input::ForceAll,
            Some("BASE") => Input::Base,
            k => panic!("an input {k:?}"),
        },
        level: opt("level"),
        f_lo: opt("f_lo"),
        f_hi: opt("f_hi"),
        mass: v["mass"].as_i64().unwrap_or(-1),
        quantity: match v["quantity"].as_str() {
            Some("DISPLACEMENT") => Quantity::Displacement,
            Some("ACCELERATION") => Quantity::Acceleration,
            Some("SPRING") => Quantity::Spring,
            q => panic!("a quantity {q:?}"),
        },
        index: v["index"].as_i64().unwrap_or(-1),
        block: v["block"].as_u64().map(|b| b as usize),
        stretch: num("stretch"),
        speed: num("speed"),
        tab: v["tab"].as_u64().unwrap_or(0) as usize,
        band: v["band"]
            .as_array()
            .map(|b| (b[0].as_f64().expect("a band"), b[1].as_f64().expect("a band"))),
        block_scale: num("block_scale"),
        settled: v["settled"].as_bool().unwrap_or(true),
    }
}

/// The course's opening chain: four masses of 1 kg on 400 N/m springs and 2 N·s/m dampers.
fn opening_chain() -> ChainSystem {
    ChainSystem::uniform(4, 1.0, 400.0, 2.0).expect("the opening chain")
}

pub struct RandomPage {
    pub live: LiveRandom,
    pub state: RandomState, // the controls' values, the run's chain in it: what Defaults and a practice spec read
    pub followed: ChainSystem, // the course's chain, as last followed
    pub trials: Vec<RandomState>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub chain_view: ChainView,
    pub element: usize,
    handled_at: Option<f64>,
    grip_start: f64,
    pub dragging_edge: Option<usize>, // the band's edge dragged (0 its bottom, 1 its top)
    time_y: SteadyRange,
    budget: Budget,
}

impl RandomPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/random_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<RandomState> = list.iter().map(trial).collect();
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
        let start = view::resolve(&RandomState::default(), &chain, None);
        let mut chain_view = ChainView::default();
        chain_view.name = CHAIN_NAME;
        chain_view.grips = Some(Grips {
            fill: Color32::WHITE,
            edge: Color32::BLACK,
        });
        let mut page = Self {
            live: view::live(
                &RandomState {
                    settled: false,
                    ..start.clone()
                },
                1,
            ),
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
            dragging_edge: None,
            time_y: SteadyRange::default(),
            budget: Budget::default(),
        };
        page.setup(&RandomState::default(), &chain, false);
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    /// The page set up as `t` says on `system`, its run from rest (settled if it says so), started if `start`
    /// (`_setup`).
    pub fn setup(&mut self, t: &RandomState, system: &ChainSystem, start: bool) {
        let resolved = view::resolve(t, system, None);
        self.live = view::live(&resolved, 1);
        self.state = RandomState {
            name: String::new(),
            note: String::new(),
            settled: false,
            ..resolved
        };
        if self.element >= self.live.n() {
            self.element = self.live.n() - 1; // as the Python's lists fill: a place past the end is the last
        }
        self.chain_view.set_masses(self.live.system.masses());
        self.budget.forget();
        self.handled_at = None;
        self.time_y.reset();
        self.running = start;
    }

    /// A Thing to try on the chain the page has: set up as it says, settled and started (`apply_trial`).
    pub fn apply_trial(&mut self, t: &RandomState) {
        let system = self.live.system.clone();
        self.setup(t, &system, t.settled);
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t);
        }
    }

    /// Whether the reader has handled the run (a change, a grip, an edge).
    pub fn handled_yet(&self) -> bool {
        self.handled_at.is_some()
    }

    /// What a control's change does to the run (`_on_field`): a band that can't be (its bottom over its top, a base's
    /// from 0) goes back as it was.
    pub fn changed(&mut self, what: Changed) {
        if what == Changed::View {
            return;
        }
        let n = self.live.n() as i64;
        self.state.mass = self.state.mass.clamp(0, n - 1);
        self.state.index = self.state.index.clamp(0, n - 1);
        if what == Changed::Kind {
            // another kind of input: its own level and, for a base, a band from above 0
            let fresh = RandomState {
                level: None,
                f_lo: None,
                ..self.state.clone()
            };
            let resolved = view::resolve(&fresh, &self.live.system, Some(&self.live.result));
            self.state.level = resolved.level;
            self.state.f_lo = resolved.f_lo;
        }
        if shaped(&view::random_input(&self.state)).checked().is_err() {
            let inp = self.live.input;
            self.state.level = Some(inp.level);
            self.state.f_lo = Some(inp.f_lo);
            self.state.f_hi = Some(inp.f_hi);
            return;
        }
        self.handled();
        view::configure(&mut self.live, &self.state);
    }

    /// A live change of this page's chain, not the course's (`_change_chain`).
    pub fn change_chain(&mut self, system: &ChainSystem) {
        self.handled();
        self.live.set_system(system);
        self.budget.forget();
        self.chain_view.set_masses(self.live.system.masses());
        self.state = self.state.with_system(&self.live.system);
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
        let n = m.len();
        if let Ok(system) = ChainSystem::new(m, k, c, vec![0.0; n], 1.0) {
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
        self.setup(&RandomState { settled: false, ..t }, system, false);
    }

    /// Back to rest at t = 0, everything counted emptied, waiting (`reset`).
    fn reset_run(&mut self) {
        self.live.reset();
        self.budget.forget();
        self.time_y.reset();
        self.running = false;
    }

    fn after_step(&mut self) {
        if let Some(at) = self.handled_at
            && self.live.t - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    /// Run on by `duration` s of simulated time at once (tests and the parity check), in the Python's slices.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.live.t + duration;
        while self.live.t < end - 1e-9 {
            self.live.advance((end - self.live.t).min(STEP) + 1e-12, MAX_STEPS);
        }
        self.after_step();
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let roles: HashMap<String, Color32> = [
            "force",
            "fit",
            "mass.0",
            "mass.1",
            "mass.2",
            "mass.3",
            "structure",
            "grey",
            "muted",
            "strong",
            "faint",
            "background",
        ]
        .iter()
        .filter_map(|r| Some((r.to_string(), color(theme.role(r)?)?)))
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
        let name = label.trim_end_matches(':').to_string();
        let r = r.labelled_by(l.id);
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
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
        let tip = |k: &str| self.tip(k);
        let tips: HashMap<&str, String> = [
            "element",
            "element_m",
            "element_k",
            "element_c",
            "kind",
            "level",
            "band",
            "mass",
            "quantity",
            "index",
            "block",
        ]
        .into_iter()
        .map(|k| (k, tip(k)))
        .collect();
        let n = self.live.n();
        let mut what = None;
        let mut next_chain = None;
        let mut element_change: Option<(&str, f64)> = None;
        ui.strong("The chain");
        egui::Grid::new("random chain").num_columns(2).show(ui, |ui| {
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
                if Self::number(ui, label, &mut v, range, digits, suffix, &tips[key]) {
                    element_change = Some((name, v));
                }
            }
        });
        rich::label(ui, &view::info(&self.live), true);
        ui.separator();

        ui.strong("The input");
        egui::Grid::new("random input").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            if Self::combo(ui, "Input:", &mut s.kind, &INPUTS, |k| k.name().into(), &tips["kind"]) {
                what = Some(Changed::Kind);
            }
            let units = format!(" {}", psd_units(s.kind));
            let mut run = false;
            for (label, value, range, digits, suffix, key) in [
                ("Level:", &mut s.level, (1e-6, 1e6), 4, units.as_str(), "level"),
                ("From:", &mut s.f_lo, (0.0, 1e5), 2, " Hz", "band"),
                ("To:", &mut s.f_hi, (0.01, 1e5), 2, " Hz", "band"),
            ] {
                let mut v = value.unwrap_or(0.0);
                if Self::number(ui, label, &mut v, range, digits, suffix, &tips[key]) {
                    *value = Some(v);
                    run = true;
                }
            }
            if s.kind == Input::ForceOne {
                let mut m = s.mass.max(0) as usize;
                let masses: Vec<usize> = (0..n).collect();
                if Self::combo(
                    ui,
                    "On mass:",
                    &mut m,
                    &masses,
                    |i| format!("m{}", i + 1),
                    &tips["mass"],
                ) {
                    s.mass = m as i64;
                    run = true;
                }
            }
            if run && what.is_none() {
                what = Some(Changed::Run);
            }
        });
        ui.separator();

        ui.strong("The response");
        egui::Grid::new("random response").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            let mut run = Self::combo(
                ui,
                "Watch:",
                &mut s.quantity,
                &QUANTITIES,
                |q| q.name().into(),
                &tips["quantity"],
            );
            let spring = s.quantity == Quantity::Spring;
            let mut i = s.index.max(0) as usize;
            let items: Vec<usize> = (0..n).collect();
            let name = |i: usize| {
                if spring {
                    format!("k{}", i + 1)
                } else {
                    format!("m{}", i + 1)
                }
            };
            if Self::combo(ui, "Of:", &mut i, &items, name, &tips["index"]) {
                s.index = i as i64;
                run = true;
            }
            let mut block = s.block.unwrap_or(BLOCKS[0]);
            if Self::combo(
                ui,
                "Welch's block:",
                &mut block,
                &BLOCKS,
                |b| b.to_string(),
                &tips["block"],
            ) {
                s.block = Some(block);
                run = true;
            }
            if run && what.is_none() {
                what = Some(Changed::Run);
            }
        });
        rich::label(ui, &view::analyzer_note(&self.live), true);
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
        let d = view::chain_view(&self.live);
        self.chain_view.fit(d.peak);
        self.chain_view.grips = Some(Grips {
            fill: paint("background"),
            edge: paint("strong"),
        });
        let index = self.state.index.max(0) as usize;
        self.chain_view.watched = Some(if self.state.quantity == Quantity::Spring {
            Watched::Spring(index)
        } else {
            Watched::Mass(index)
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
        let n = self.live.n();
        let state = ChainState {
            x: &d.x,
            force: d.force,
            target: d.target.unwrap_or(n),
            force_scale: d.force_scale,
            ground: d.ground,
        };
        // the Python's center column: the chain 3 parts, the time plot 3, the RMS 2, the rows between
        let parts = (ui.available_height() - 120.0).max(320.0) / 8.0;
        let tip = self.tip("chain");
        let did = self
            .chain_view
            .ui(ui, (3.0 * parts).clamp(130.0, 260.0), &state, &chain_paint, &tip);
        self.hand(did);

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
            ui.label(format!("t = {} s", number(self.live.t, 4)));
        });
        self.time_plot(ui, 3.0 * parts, paint);
        rich::label(ui, &view::readout(&self.live), false);
        let h = (ui.available_height() - 10.0).max(100.0);
        self.rms_plot(ui, h, paint);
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

    /// The response as it runs, ±σ and ±3σ of the exact RMS, the changes marked.
    fn time_plot(&mut self, ui: &mut egui::Ui, h: f32, paint: &dyn Fn(&str) -> Color32) {
        let tv = view::time_view(&self.live);
        let y = self.time_y.fit(-3.5 * tv.sigma, 3.5 * tv.sigma);
        let lin = (false, false);
        let pad = 0.01 * (tv.span.1 - tv.span.0);
        let (x0, x1) = (tv.span.0 - pad, tv.span.1 + pad);
        let y_label = format!("{} ({})", tv.label, tv.units);
        let response = still(ui, "time", h.max(90.0), "Time (s)", &y_label).show(ui, |p| {
            p.set_plot_bounds_x(x0..=x1);
            if let Some((lo, hi)) = y {
                p.set_plot_bounds_y(lo..=hi);
            }
            for t in &tv.marks {
                p.vline(
                    VLine::new("", *t)
                        .color(paint("grey"))
                        .style(LineStyle::Dashed { length: 6.0 }),
                );
            }
            p.line(line("", &tv.response, paint("mass.0"), 1.0, lin));
            for (k, style) in [
                (1.0, LineStyle::Dashed { length: 6.0 }),
                (-1.0, LineStyle::Dashed { length: 6.0 }),
                (3.0, LineStyle::Dotted { spacing: 5.0 }),
                (-3.0, LineStyle::Dotted { spacing: 5.0 }),
            ] {
                p.hline(HLine::new("", k * tv.sigma).color(paint("fit")).width(1.0).style(style));
            }
        });
        rich::tip(response.response, &self.tip("time"));
    }

    /// The RMS so far, settling toward the exact one inside its expected scatter.
    fn rms_plot(&mut self, ui: &mut egui::Ui, h: f32, paint: &dyn Fn(&str) -> Color32) {
        let rv = view::rms_view(&self.live);
        let lin = (false, false);
        let pad = 0.02 * (rv.span.1 - rv.span.0);
        let top = if rv.exact > 0.0 { 1.6 * rv.exact } else { 1.0 };
        let y_label = format!("RMS so far ({})", self.live.output.unit());
        let response = still(ui, "rms", h, "Time counted (s)", &y_label).show(ui, |p| {
            p.set_plot_bounds_x(rv.span.0 - pad..=rv.span.1 + pad);
            p.set_plot_bounds_y(0.0..=top);
            for c in [&rv.upper, &rv.lower] {
                p.line(line("", c, paint("grey"), 1.0, lin).style(LineStyle::Dotted { spacing: 3.0 }));
            }
            p.hline(
                HLine::new("", rv.exact)
                    .color(paint("strong"))
                    .width(1.5)
                    .style(LineStyle::Dashed { length: 6.0 }),
            );
            p.line(line("", &rv.run, paint("mass.0"), 1.5, lin));
        });
        rich::tip(response.response, &self.tip("rms"));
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
            TAB_PSD => self.psd_tab(ui, paint),
            TAB_STATISTICS => {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.statistics_tab(ui, paint));
            }
            TAB_MILES => self.miles_tab(ui),
            _ => {
                rich::label(ui, THEORY, false);
            }
        }
    }

    fn psd_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let iv = view::input_view(&self.live);
        let pv = view::psd_view(&self.live);
        let ll = (true, true);
        let parts = (ui.available_height() - 80.0).max(300.0) / 9.0;
        let top_in = iv.psd.y.iter().fold(f64::MIN_POSITIVE, |m, v| m.max(*v));
        let lo = (pv.x_range.1 / 2000.0).max(pv.exact.x.first().copied().unwrap_or(pv.x_range.1 / 2000.0));
        let (x0, x1) = (lo.log10(), pv.x_range.1.log10());
        let (band_lo, band_hi) = (self.state.f_lo.unwrap_or(0.0), self.state.f_hi.unwrap_or(1.0));
        let y_in = (top_in.log10() - DECADES_SHOWN.0, top_in.log10() + 0.5);
        let force = paint("force");
        let response = still(
            ui,
            "input psd",
            (2.0 * parts).max(90.0),
            "Frequency (Hz)",
            &format!("Input PSD ({})", iv.units),
        )
        .logs(true, true)
        .show(ui, |p| {
            p.set_plot_bounds_x(x0..=x1);
            p.set_plot_bounds_y(y_in.0..=y_in.1);
            p.line(line("", &iv.psd, force, 1.5, ll));
            if band_lo > 0.0 {
                p.vline(VLine::new("", band_lo.log10()).color(force).width(2.0));
            }
            p.vline(VLine::new("", band_hi.log10()).color(force).width(2.0));
            let r = p.response();
            let x_of = |f: f64| p.screen_from_plot(PlotPoint::new(f.log10(), y_in.1)).x;
            let near = |f: f64| {
                f > 0.0
                    && r.interact_pointer_pos()
                        .or(r.hover_pos())
                        .is_some_and(|at| (at.x - x_of(f)).abs() <= LINE_REACH_PX)
            };
            let edge = if near(band_lo) {
                Some(0)
            } else if near(band_hi) {
                Some(1)
            } else {
                None
            };
            (
                p.pointer_coordinate(),
                r.drag_started(),
                r.dragged(),
                r.drag_stopped(),
                edge,
                [band_lo, band_hi]
                    .map(|f| p.screen_from_plot(PlotPoint::new(f.max(1e-9).log10(), y_in.0 + 0.9 * (y_in.1 - y_in.0)))),
            )
        });
        let (pointer, started, dragged, stopped, edge, grips) = response.inner;
        for (i, at) in grips.iter().enumerate() {
            if i == 1 || band_lo > 0.0 {
                ui.painter().text(
                    *at,
                    egui::Align2::CENTER_CENTER,
                    "◀▶",
                    egui::FontId::proportional(10.0),
                    force,
                );
            }
        }
        let tip = if edge.is_some() || self.dragging_edge.is_some() {
            self.tip("band_edge")
        } else {
            self.tip("input")
        };
        rich::tip(response.response.clone(), &tip);
        if started && edge.is_some() {
            self.dragging_edge = edge;
        }
        if let Some(e) = self.dragging_edge
            && dragged
            && let Some(at) = pointer
        {
            let f = 10f64.powf(at.x);
            if e == 0 {
                self.state.f_lo = Some(f.min(0.9 * band_hi));
            } else {
                self.state.f_hi = Some(f.max(1.1 * band_lo).max(0.01));
            }
        }
        if stopped && self.dragging_edge.take().is_some() {
            self.changed(Changed::Run);
        }

        let peak = pv.exact.y.iter().fold(f64::MIN_POSITIVE, |m, v| m.max(*v));
        let y_psd = (peak.log10() - DECADES_SHOWN.1, peak.log10() + 0.5);
        let faint = paint("faint");
        let response = still(
            ui,
            "response psd",
            (4.0 * parts).max(150.0),
            "Frequency (Hz)",
            &format!("Response PSD ({})", pv.units),
        )
        .logs(true, true)
        .legend()
        .show(ui, |p| {
            p.set_plot_bounds_x(x0..=x1);
            p.set_plot_bounds_y(y_psd.0..=y_psd.1);
            for f in &pv.modes {
                p.vline(
                    VLine::new("", f.log10())
                        .color(faint)
                        .style(LineStyle::Dotted { spacing: 3.0 }),
                );
            }
            p.line(dashed("exact, H G Hᴴ", &pv.exact, paint("strong"), 1.5, ll));
            p.line(line("Welch's estimate so far", &pv.estimate, paint("mass.0"), 1.5, ll));
        });
        rich::tip(response.response, &self.tip("psd"));
        let lx = (true, false);
        let cum_top = pv
            .cumulative_exact
            .y
            .iter()
            .chain(&pv.cumulative_estimate.y)
            .fold(pv.miles, |m, v| m.max(*v));
        let y_label = format!("Cumulative RMS ({})", self.live.output.unit());
        let response = still(ui, "cumulative", (3.0 * parts).max(110.0), "Frequency (Hz)", &y_label)
            .logs(true, false)
            .legend_top_left()
            .show(ui, |p| {
                p.set_plot_bounds_x(x0..=x1);
                p.set_plot_bounds_y(0.0..=1.08 * cum_top.max(f64::MIN_POSITIVE));
                p.line(dashed("exact", &pv.cumulative_exact, paint("strong"), 1.5, lx));
                p.line(line("estimated", &pv.cumulative_estimate, paint("mass.0"), 1.5, lx));
                p.hline(
                    HLine::new("", pv.miles)
                        .color(paint("mass.1"))
                        .width(1.0)
                        .style(LineStyle::Dotted { spacing: 5.0 }),
                );
            });
        rich::tip(response.response, &self.tip("cumulative"));
        rich::label(ui, &pv.note, true);
    }

    fn statistics_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let sv = view::statistics_view(&self.live);
        let lin = (false, false);
        for (id, label, hist, theory, x_range, run_name, theory_name, tip) in [
            (
                "amplitude",
                "Value / σ",
                &sv.histogram,
                &sv.gaussian,
                (-4.5, 4.5),
                "the run",
                "Gaussian",
                "amplitude",
            ),
            (
                "peaks",
                "Peak height / σ",
                &sv.peaks,
                &sv.rice,
                (-2.0, 4.5),
                "the run's peaks",
                "Rice",
                "peaks",
            ),
        ] {
            let steps = steps(hist);
            let top = steps.y.iter().chain(&theory.y).fold(0.0f64, |m, v| m.max(*v));
            let response = still(ui, id, 140.0, label, "Probability density")
                .legend()
                .show(ui, |p| {
                    p.set_plot_bounds_x(x_range.0..=x_range.1);
                    p.set_plot_bounds_y(0.0..=1.1 * top.max(0.05));
                    // a step curve isn't a dense trace: egui_plot's band (its columns' extent) would fill its steps
                    p.line(line(run_name, &steps, paint("mass.0"), 1.5, lin).allow_band(false));
                    p.line(dashed(theory_name, theory, paint("strong"), 1.5, lin));
                });
            rich::tip(response.response, &self.tip(tip));
        }
        egui::Frame::group(ui.style()).show(ui, |ui| {
            egui::Grid::new("random statistics")
                .num_columns(3)
                .spacing([10.0, 3.0])
                .striped(true)
                .show(ui, |ui| {
                    for h in ["", "The run", "Gaussian, Rice"] {
                        ui.label(egui::RichText::new(h).strong().small());
                    }
                    ui.end_row();
                    for row in &sv.rows {
                        for cell in row {
                            let (text, strong) = (ui.visuals().text_color(), ui.visuals().strong_text_color());
                            ui.add(egui::Label::new(rich::job(cell, text, strong, f32::INFINITY)).extend());
                        }
                        ui.end_row();
                    }
                });
        });
        let mut changed = false;
        let tip = self.tip("stretch");
        egui::Grid::new("random stretch").num_columns(2).show(ui, |ui| {
            changed = Self::combo(
                ui,
                "Largest value over:",
                &mut self.state.stretch,
                &STRETCHES,
                |s| fmt(s, "s"),
                &tip,
            );
        });
        if changed {
            self.changed(Changed::Run);
        }
        rich::label(ui, &sv.largest, true);
    }

    fn miles_tab(&mut self, ui: &mut egui::Ui) {
        let mv = view::miles_view(&self.live);
        let tip = self.tip("miles");
        let r = egui::Frame::group(ui.style())
            .show(ui, |ui| {
                egui::Grid::new("random miles")
                    .num_columns(6)
                    .spacing([10.0, 3.0])
                    .striped(true)
                    .show(ui, |ui| {
                        for h in ["Mode", "fn", "ζ", "Q", "Input there", "Its RMS"] {
                            ui.label(egui::RichText::new(h).strong().small());
                        }
                        ui.end_row();
                        for row in &mv.rows {
                            for cell in row {
                                ui.add(egui::Label::new(cell).extend());
                            }
                            ui.end_row();
                        }
                    });
            })
            .response;
        rich::tip(r, &tip);
        rich::label(ui, &mv.note, true);
    }
}

/// A histogram's edges and densities (its last 0) as a step curve.
fn steps(c: &Curve) -> Curve {
    let (mut x, mut y): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    let mut put = |px: f64, py: f64| {
        if x.last() != Some(&px) || y.last() != Some(&py) {
            x.push(px);
            y.push(py);
        }
    };
    for i in 0..c.x.len().saturating_sub(1) {
        put(c.x[i], c.y[i]);
        put(c.x[i + 1], c.y[i]);
    }
    Curve::new(x, y)
}

fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

impl Default for RandomPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for RandomPage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, on: bool) {
        self.running = on;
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
        self.setup(
            &RandomState {
                settled: false,
                ..RandomState::default()
            },
            &chain,
            false,
        );
        self.state.tab = tab;
        self.trial_box.unpick();
    }

    fn no_pluck(&self) -> String {
        "Nothing to pluck: Space starts the random force.".into()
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

    /// A practice problem's setup (or Defaults'): its chain handed to the course, then the settings; a problem's
    /// starts as a trial does (`load_setup`).
    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<RandomState>()
            .expect("Random vibration's setup is its state")
            .clone();
        self.trial_box.unpick();
        let system = match t.chain() {
            Some(system) => {
                self.followed = system.clone();
                system
            }
            None => self.live.system.clone(),
        };
        self.setup(&t, &system, t.settled);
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
        present::left("random controls")
            .resizable(true)
            .default_size(290.0)
            .size_range(230.0..=400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("random tabs")
            .resizable(true)
            .default_size(430.0)
            .size_range(320.0..=640.0)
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
