//! Shock and earthquakes, ported (#689 item 14, port step 3) from `gui/shock.py` and `gui/table_view.py`: a short base
//! motion fired on a shaking table under a row of oscillators and a building, run live.
//!
//! The table carries twelve oscillators, their frequencies spread over the shot's band, and the course's chain stood
//! up as a building (`vib_models::live_shock::LiveShock`). Fired, a pulse (its shape, peak and duration) or an
//! earthquake matched to a design spectrum shakes the table; each oscillator's largest absolute acceleration is a dot
//! on the shock response spectrum, solid once no later swing can pass it. The row stands on the table or on a floor (a
//! component mounted there); a floor's handle changes its story's stiffness as it runs; the building goes on
//! bearings. Left: the shot, the row, the building, then the Things to try (`native/data/shock_page.json`, the
//! Python's). Center: the table and the picked oscillator's free body, the run's controls, its trace (scrubbed when
//! paused) and the spectrum built live, and the readout. Right: the Spectrum tab (the shot's whole spectrum, primary
//! and residual, four-way paper), the Building (the modes from the spectrum combined, against the run's story shears),
//! the Design (a code's spectrum, the records matched to it, the building's modes on it) and Theory, which points to
//! the notes.
//!
//! What the page shows is `vib_models::shock_views`' (golden-checked against the Python); this binds the controls to
//! the state (`ShockState`) and draws. The tabs are worked out again only when what they're drawn from changes (the
//! shot, the building, the row, whether the peaks are in, the tab: the Python's `_news`); the records matched to a
//! design spectrum once for each ground and ζ.
//!
//! Working on it: `tests/shock_page.rs` (every control named, a shot fired and its peaks reached, Start firing the
//! shot, a floor's handle and a click on a reed, the mount and bearings, the tabs, the trials and predictions after
//! play, Reset and Defaults, a practice setup, following the chain).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32};
use egui_plot::{Bar, BarChart, HLine, LineStyle, VLine};
use serde_json::Value;
use vib_models::chain::ChainSystem;
use vib_models::free_body::ArrowScale;
use vib_models::grips::Grip;
use vib_models::live_shock::{LiveShock, MAX_STEPS};
use vib_models::seismic::{GROUND, RECORDS, RULES, Rule};
use vib_models::shock::{SHAPES, Shape};
use vib_models::shock_trials::{
    self as trials, SPEEDS, ShockState, TAB_BUILDING, TAB_DESIGN, TAB_SPECTRUM, building, resolve,
};
use vib_models::shock_views::{self as view, BuildingView, DesignView, SpectrumView};
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, number};

use crate::data::ThemeData;
use crate::drawn::free_body_named;
use crate::look::color;
use crate::page::Page;
use crate::plots::{SteadyRange, dashed, dots, line, named, scrub_diamond, still};
use crate::present;
use crate::rich;
use crate::table_drawn::{TableDid, TablePaint, TableView};
use crate::trials::{Ask, Run, TrialBox};

pub const TABS: [&str; 4] = ["Spectrum", "Building", "Design", "Theory"];
pub const FORCES_NAME: &str = "The forces on the picked oscillator";
pub const DATA: &str = include_str!("../../data/shock_page.json");
const MAX_DOF: usize = 8;
const PLAYED_AFTER: f64 = 1.0; // s of run after a change: a shot's spectrum is built by then
const STEP: f64 = 0.02; // s: a test's step's slice
const TEXT_EVERY: f64 = 0.2; // s between rewrites of the free-body diagram's sizes
const DOF_TIP: &str = "Same chain as the Simulation page; changing it here changes it there too.";
const TRIALS_TIP: &str = "<p>Shots to come back to, fired at once. Once you've handled the table, some ask you to \
predict what you'll see first.</p>";
const THEORY: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run \
bar, or F1.</p>";
const EDIT_LINK: &str = "Its floors, stories and dampers are the <a href='#sim'>Simulation page</a>'s chain.";

/// A story's stiffness factor: e times every 0.5 display units sideways (`STORY`).
pub fn story() -> Grip {
    Grip::new("story", 0.05, 20.0, 0.5, 0.0)
}

/// The inputs: the classical pulses, then the earthquake (`INPUTS`).
fn classical() -> Vec<Shape> {
    SHAPES.into_iter().filter(|s| s.classical()).collect()
}

/// A trial from the exported JSON (`core/plain.py`'s form of `ShockState`), its prediction left to the trial box: a
/// field it leaves out, the default's.
pub fn trial(v: &Value) -> ShockState {
    let d = ShockState::default();
    let list = |k: &str| -> Vec<f64> {
        v[k].as_array()
            .map(|a| a.iter().filter_map(Value::as_f64).collect())
            .unwrap_or_default()
    };
    let f = |k: &str, d: f64| v[k].as_f64().unwrap_or(d);
    let u = |k: &str, d: usize| v[k].as_u64().map_or(d, |x| x as usize);
    ShockState {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        masses: list("masses"),
        springs: list("springs"),
        dampers: list("dampers"),
        shape: v["shape"].as_str().and_then(Shape::from_key).unwrap_or(d.shape),
        quake: v["quake"].as_bool().unwrap_or(d.quake),
        peak: f("peak", d.peak),
        duration: v["duration"].as_f64(),
        q: f("q", d.q),
        pga: f("pga", d.pga),
        ground: u("ground", d.ground),
        zeta_design: f("zeta_design", d.zeta_design),
        record: v["record"].as_u64().unwrap_or(d.record),
        mount: u("mount", d.mount),
        bearings: v["bearings"].as_bool().unwrap_or(d.bearings),
        rule: v["rule"].as_str().and_then(Rule::from_name).unwrap_or(d.rule),
        picked: u("picked", d.picked),
        tab: u("tab", d.tab),
        speed: f("speed", d.speed),
    }
}

fn opening_chain() -> ChainSystem {
    ChainSystem::uniform(4, 1.0, 400.0, 2.0).expect("the course's chain")
}

fn bits(v: &[f64]) -> impl Iterator<Item = u64> + '_ {
    v.iter().map(|x| x.to_bits())
}

pub struct ShockPage {
    pub live: LiveShock,
    pub state: ShockState, // the controls' values, resolved, the building's chain in its chain fields
    pub chain: ChainSystem, // the course's chain: the building, off its bearings
    pub trials: Vec<ShockState>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub table_view: TableView,
    handled_at: Option<f64>,
    story_chain: Option<ChainSystem>, // the chain a story's drag began from
    arrows: ArrowScale,
    labels: Vec<String>, // the free-body diagram's sizes as last written
    labels_at: f64,
    /// Paused: the time the table is drawn at, scrubbed back on the trace.
    pub scrub: Option<f64>,
    trace_y: SteadyRange,
    budget: Budget,
    pub split: bool,      // the Spectrum tab's primary and residual
    pub tripartite: bool, // and its four-way paper
    link: Option<&'static str>,
    spectrum: Option<(Vec<u64>, Option<SpectrumView>)>,
    building_tab: Option<(Vec<u64>, Option<BuildingView>)>,
    design: Option<(Vec<u64>, DesignView)>,
}

impl ShockPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/shock_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<ShockState> = list.iter().map(trial).collect();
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
        let start = resolve(&ShockState::default(), &chain).expect("the opening state");
        let mut page = Self {
            live: trials::live(&start, &chain).expect("the opening run"),
            state: start,
            chain,
            trials,
            trial_box,
            tips,
            running: false,
            table_view: TableView::default(),
            handled_at: None,
            story_chain: None,
            arrows: ArrowScale::new(1.0),
            labels: Vec::new(),
            labels_at: f64::NEG_INFINITY,
            scrub: None,
            trace_y: SteadyRange::default(),
            budget: Budget::default(),
            split: false,
            tripartite: false,
            link: None,
            spectrum: None,
            building_tab: None,
            design: None,
        };
        let opening = page.trials[0].clone();
        page.setup(&opening, false);
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    /// The state with its numbers, the building's chain in it.
    fn resolved(&self, s: &ShockState) -> Option<ShockState> {
        Some(resolve(s, &self.chain).ok()?.with_system(&self.chain))
    }

    /// The page set up as `t` says, at rest, or fired and going: a new run (`_setup`).
    pub fn setup(&mut self, t: &ShockState, start: bool) {
        let Some(resolved) = self.resolved(&t.with_system(&self.chain)) else {
            return;
        };
        let Ok(mut live) = trials::live(&resolved, &self.chain) else {
            return;
        };
        live.records = std::mem::take(&mut self.live.records); // the ground motions made so far
        self.live = live;
        self.state = ShockState {
            name: String::new(),
            note: String::new(),
            ..resolved
        };
        self.arrows = ArrowScale::new(1.0);
        self.labels_at = f64::NEG_INFINITY;
        self.budget.forget();
        self.handled_at = None;
        self.scrub = None;
        self.trace_y.reset();
        self.running = false;
        if start {
            let _ = trials::fire(&mut self.live, &self.state);
            self.running = true;
        }
    }

    /// The trial's chain, if it has one, taken as the course's (`_take_chain`).
    fn take_chain(&mut self, t: &ShockState) {
        if let Some(system) = t.chain() {
            self.chain = system;
        }
    }

    /// A Thing to try: its building through the course, set up as it says, and fired (`apply_trial`).
    pub fn apply_trial(&mut self, t: &ShockState) {
        self.take_chain(t);
        self.setup(t, true);
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t);
        }
    }

    /// Whether the reader has handled the table (a change, a shot, a grip).
    pub fn handled_yet(&self) -> bool {
        self.handled_at.is_some()
    }

    /// The settings changed as the table runs: the building, the row and its mount changed where they differ; the
    /// shot as it was until the next one's fired (`_apply`).
    pub fn apply(&mut self, state: ShockState) {
        let Some(resolved) = self.resolved(&state.with_system(&self.chain)) else {
            return;
        };
        if trials::configure(&mut self.live, &resolved, &self.chain).is_ok() {
            self.state = resolved;
        }
    }

    /// A field changed in its box (`_on_field`, `_on_input`, `_on_mount`): a pulse picked takes its duration from
    /// the building again.
    pub fn field(&mut self, name: &str, next: ShockState) {
        self.handled();
        if name == "input" && !next.quake {
            self.apply(ShockState { duration: None, ..next });
        } else {
            self.apply(next);
        }
    }

    /// The shot on the table now, and the table running (`_on_fire`).
    pub fn fire(&mut self) {
        self.handled();
        if let Some(s) = self.resolved(&self.state.clone()) {
            self.state = s;
        }
        let _ = trials::fire(&mut self.live, &self.state);
        self.arrows = ArrowScale::new(1.0);
        self.running = true;
        self.scrub = None;
    }

    /// The course's chain, as the page shows when it's changed there: the building, changed as it runs
    /// (`set_system`).
    pub fn follow(&mut self, system: &ChainSystem) {
        self.chain = system.clone();
        let s = self.state.clone();
        self.apply(s);
    }

    /// Back to rest at t = 0, nothing fired, the table as it is, waiting (`reset`).
    fn reset_run(&mut self) {
        self.live.reset().ok();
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

    /// What the tabs are drawn from: the shot, the building, the row, whether the peaks are in (`_news`).
    fn news(&self) -> Vec<u64> {
        let l = &self.live;
        let b = &l.building;
        let shot = l.rec.as_ref().map_or(0, |r| r.a.len() as u64);
        // the shot's samples too: a pulse of another shape and the same length is news (#950 A11: the sawtooth's
        // spectrum kept the half-sine's curve)
        let samples = l
            .rec
            .as_ref()
            .map_or(0, |r| r.a.iter().fold(0u64, |h, v| h.rotate_left(5) ^ v.to_bits()));
        [
            samples,
            l.changed_at.to_bits(),
            shot,
            l.zeta.to_bits(),
            u64::from(l.peaks.reached.iter().all(|r| *r)),
        ]
        .into_iter()
        .chain(bits(b.masses()))
        .chain(bits(b.stiffness()))
        .chain(bits(b.damping()))
        .chain(bits(&l.freqs))
        .collect()
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let names = [
            "force",
            "structure",
            "grey",
            "strong",
            "background",
            "mass.0",
            "mass.1",
            "mass.2",
            "energy.potential",
            "energy.dissipated",
        ];
        let roles: HashMap<String, Color32> = names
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
        enabled: bool,
    ) -> bool {
        let l = rich::line(ui, label, false); // the Python's rich text: a<sub>g</sub>
        let speed = (*value).abs().max(range.0.abs().max(0.1)) * 0.005;
        let r = ui
            .add_enabled(
                enabled,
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

    /// A combo box in a form's grid, labelled `label` and named `name`, over `items`: whether it changed.
    fn combo(ui: &mut egui::Ui, label: &str, name: &str, at: &mut usize, items: &[String], tip: &str) -> bool {
        let l = ui.label(label);
        let before = *at;
        let shown = items.get(*at).cloned().unwrap_or_default();
        let r = egui::ComboBox::from_id_salt(name)
            .selected_text(shown)
            .show_ui(ui, |ui| {
                for (i, item) in items.iter().enumerate() {
                    ui.selectable_value(at, i, item);
                }
            })
            .response
            .labelled_by(l.id);
        let name = name.to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::ComboBox, true, &name));
        rich::tip(r, tip);
        ui.end_row();
        *at != before
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let tip = |k: &str| self.tip(k);
        let (t_input, t_peak, t_duration, t_fire) = (tip("input"), tip("peak"), tip("duration"), tip("fire"));
        let (t_q, t_mount, t_bearings) = (tip("q"), tip("mount"), tip("bearings"));
        let mut s = self.state.clone();
        let mut changed: Option<&str> = None;
        let mut fire = false;
        let mut next_chain = None;
        let shapes = classical();

        ui.strong("The shot");
        egui::Grid::new("shock shot").num_columns(2).show(ui, |ui| {
            let items: Vec<String> = shapes
                .iter()
                .map(|s| s.name().to_string())
                .chain(["Earthquake".to_string()])
                .collect();
            let mut input = if s.quake {
                shapes.len()
            } else {
                shapes.iter().position(|x| *x == s.shape).unwrap_or(0)
            };
            if Self::combo(ui, "Input:", "Input", &mut input, &items, &t_input) {
                s.quake = input == shapes.len();
                if !s.quake {
                    s.shape = shapes[input];
                }
                changed = Some("input");
            }
            if Self::number(
                ui,
                "Peak:",
                "Peak",
                &mut s.peak,
                (0.1, 1000.0),
                2,
                " g",
                &t_peak,
                !s.quake,
            ) {
                changed = Some("peak");
            }
            let mut ms = s.duration.unwrap_or(100.0);
            if Self::number(
                ui,
                "Duration:",
                "Duration",
                &mut ms,
                (0.1, 2000.0),
                2,
                " ms",
                &t_duration,
                !s.quake,
            ) {
                s.duration = Some(ms);
                changed = Some("duration");
            }
        });
        let r = ui.button("Fire");
        fire = r.clicked() || fire;
        rich::tip(r, &t_fire);
        ui.separator();

        ui.strong("The row");
        egui::Grid::new("shock row").num_columns(2).show(ui, |ui| {
            if Self::number(ui, "Q:", "Q", &mut s.q, (1.0, 200.0), 1, "", &t_q, true) {
                changed = Some("q");
            }
            let floors = building(&s, &self.chain).map_or(self.chain.n(), |b| b.n());
            let items: Vec<String> = ["The table".to_string()]
                .into_iter()
                .chain((1..=floors).map(|k| format!("Floor {k}")))
                .collect();
            if Self::combo(ui, "Mounted on:", "Mounted on", &mut s.mount, &items, &t_mount) {
                changed = Some("mount");
            }
        });
        ui.separator();

        ui.strong("The building");
        egui::Grid::new("shock building").num_columns(2).show(ui, |ui| {
            let l = ui.label("Floors:");
            let mut count = self.chain.n();
            let r = ui
                .add(egui::DragValue::new(&mut count).range(1..=MAX_DOF).speed(0.05))
                .labelled_by(l.id);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Floors"));
            rich::tip(r, DOF_TIP);
            if count != self.chain.n() {
                next_chain = self.chain.resized(count).ok();
            }
            ui.end_row();
        });
        let r = ui.checkbox(&mut s.bearings, "On bearings");
        if r.changed() {
            changed = Some("bearings");
        }
        rich::tip(r, &t_bearings);
        self.edit_link(ui);
        if let Some(system) = next_chain {
            self.handled();
            self.follow(&system);
        } else if let Some(name) = changed {
            self.field(name, s);
        }
        if fire {
            self.fire();
        }
        ui.separator();
        let runs = self.trial_box.ui(ui, TRIALS_TIP);
        self.act(runs);
    }

    /// "Its floors, stories and dampers are the Simulation page's chain.", its link showing that page.
    fn edit_link(&mut self, ui: &mut egui::Ui) {
        let (head, rest) = EDIT_LINK.split_once("<a").unwrap_or((EDIT_LINK, ""));
        let (link, tail) = rest
            .split_once('>')
            .and_then(|(_, r)| r.split_once("</a>"))
            .unwrap_or(("", rest));
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.label(egui::RichText::new(head).weak());
            if !link.is_empty() && ui.link(link).clicked() {
                self.link = Some("sim_page");
            }
            ui.label(egui::RichText::new(tail).weak());
        });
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
        let j = self.state.picked.min(self.live.m() - 1);
        let picture = view::table_picture(&self.live, j, scrubbed);
        let table_paint = TablePaint {
            structure: paint("structure"),
            slab: paint("mass.0"),
            reed: paint("mass.1"),
            strong: paint("strong"),
            background: paint("background"),
        };
        // the Python's center column: the table and the free body 4 parts, the trace 2, the dots 2
        let parts = (ui.available_height() - 140.0).max(400.0) / 8.0;
        let height = (4.0 * parts).clamp(240.0, 420.0);
        let fb = view::free_body(&self.live, j, Some(&mut self.arrows));
        let t = self.live.t;
        if t - self.labels_at >= TEXT_EVERY || self.labels.len() != fb.arrows.len() + 1 || t < self.labels_at {
            self.labels = crate::plane_body::sizes(&fb);
            self.labels_at = t;
        }
        let (table_tip, forces_tip) = (self.tip("table"), self.tip("forces_plot"));
        let width = ui.available_width();
        let mut did = Vec::new();
        ui.horizontal(|ui| {
            ui.allocate_ui(egui::vec2(0.6 * width, height), |ui| {
                did = self.table_view.ui(ui, height, picture, &table_paint, &table_tip);
            });
            let r = ui
                .allocate_ui(egui::vec2(ui.available_width(), height), |ui| {
                    free_body_named(ui, height, &fb, &self.labels, FORCES_NAME, paint)
                })
                .response;
            rich::tip(r, &forces_tip);
        });
        self.hand(did);

        let speed_tip = "<p>Simulated seconds per second: slow the shot down to watch the reeds swing.</p>";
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
            rich::tip(speed, speed_tip);
            let clock = match scrubbed {
                Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(self.live.t, 4)),
                None => format!("t = {} s", number(self.live.t, 4)),
            };
            ui.label(clock);
        });
        self.trace(ui, (2.0 * parts).clamp(110.0, 220.0), j, paint, scrubbed);
        self.dots(ui, (2.0 * parts).clamp(150.0, 260.0), j, paint);
        rich::label(ui, &view::readout(&self.live, j), false);
    }

    fn hand(&mut self, did: Vec<TableDid>) {
        for d in did {
            match d {
                TableDid::Picked(j) => {
                    self.state.picked = j.min(self.live.m() - 1);
                    self.arrows = ArrowScale::new(1.0);
                }
                TableDid::GripTaken(_) => self.story_chain = Some(self.chain.clone()),
                TableDid::GripMoved(i, distance) => {
                    let Some(base) = self.story_chain.clone() else {
                        continue;
                    };
                    let mut k = base.stiffness().to_vec();
                    if i >= k.len() {
                        continue;
                    }
                    k[i] *= story().dragged(1.0, distance);
                    let n = base.n();
                    if let Ok(system) =
                        ChainSystem::new(base.masses().to_vec(), k, base.damping().to_vec(), vec![0.0; n], 1.0)
                    {
                        self.handled();
                        self.follow(&system);
                    }
                }
                TableDid::GripReleased(_) => self.story_chain = None,
            }
        }
    }

    /// The picked oscillator's absolute acceleration since the shot, the table's behind it, the changes marked;
    /// paused, pressed to scrub.
    fn trace(
        &mut self,
        ui: &mut egui::Ui,
        height: f32,
        j: usize,
        paint: &dyn Fn(&str) -> Color32,
        scrubbed: Option<f64>,
    ) {
        let tv = view::trace(&self.live, j);
        let lin = (false, false);
        let since = self.live.changed_at;
        let scrub_at = scrubbed.or(self.scrub).map(|s| s - since);
        let tip = self.tip("trace_plot");
        let y = if tv.top > 0.0 {
            self.trace_y.fit(-tv.top, tv.top)
        } else {
            self.trace_y.shown
        };
        let first = self.live.record.t.get(self.live.since_change()).copied();
        let marks: Vec<f64> = self
            .live
            .edits
            .iter()
            .map(|e| e - since)
            .filter(|e| *e >= tv.span.0)
            .collect();
        let response = still(
            ui,
            "trace",
            height.max(100.0),
            "Time since the shot (s)",
            "Acceleration (g)",
        )
        .x_unprefixed()
        .show(ui, |p| {
            p.set_plot_bounds_x(tv.span.0..=tv.span.1);
            if let Some((lo, hi)) = y {
                p.set_plot_bounds_y(lo..=hi);
            }
            for m in &marks {
                p.vline(
                    VLine::new("", *m)
                        .color(paint("grey"))
                        .style(LineStyle::Dashed { length: 6.0 }),
                );
            }
            p.line(line("", &tv.table, paint("grey"), 1.5, lin));
            p.line(line("", &tv.picked, paint("mass.1"), 2.0, lin));
            if let Some(s) = scrub_at {
                p.vline(VLine::new("", s).color(paint("strong")).width(1.5));
            }
            (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
        });
        if let Some(s) = scrub_at {
            scrub_diamond(ui, &response.transform, s, paint("strong"));
        }
        named(&response.response, "Acceleration against Time since the shot (s)");
        rich::tip(response.response.clone(), &tip);
        let (pointer, pressed) = response.inner;
        if pressed
            && let Some(at) = pointer
            && !self.running
            && let Some(first) = first
        {
            self.scrub = Some((at.x + since).clamp(first, self.live.t));
        }
    }

    /// The spectrum the row builds: each oscillator's peak so far, solid once reached; the building's modes dotted.
    fn dots(&self, ui: &mut egui::Ui, height: f32, j: usize, paint: &dyn Fn(&str) -> Color32) {
        let Ok(d) = view::dots(&self.live, j) else {
            return;
        };
        let logs = (true, true);
        let (mass, f) = (paint("mass.1"), &self.live.freqs);
        let (lo, hi) = ((f[0] / 1.3).log10(), (f[f.len() - 1] * 1.3).log10());
        let response = still(ui, "dots", height, "Frequency (Hz)", "Peak acceleration (g)")
            .logs(true, true)
            .show(ui, |p| {
                p.set_plot_bounds_x(lo..=hi);
                for m in &d.modes {
                    if *m > 0.0 {
                        p.vline(
                            VLine::new("", m.log10())
                                .color(paint("mass.0"))
                                .width(1.2)
                                .style(LineStyle::Dotted { spacing: 4.0 }),
                        );
                    }
                }
                p.points(dots("reached", &d.reached, mass, 4.5, true, logs));
                p.points(dots("still rising", &d.rising, mass, 4.5, false, logs));
                if !d.picked.is_empty() {
                    p.points(dots("", &d.picked, paint("strong"), 8.0, false, logs));
                }
            });
        named(&response.response, "Peak acceleration against Frequency");
        rich::tip(response.response, &self.tip("dots_plot"));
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
                TAB_SPECTRUM => self.spectrum_tab(ui, paint),
                TAB_BUILDING => self.building_tab(ui, paint),
                TAB_DESIGN => self.design_tab(ui, paint),
                _ => {
                    rich::label(ui, THEORY, false);
                }
            });
    }

    fn spectrum_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let r = ui.checkbox(&mut self.split, "Primary and residual");
        rich::tip(r, &self.tip("split"));
        let r = ui.checkbox(&mut self.tripartite, "Four-way paper");
        rich::tip(r, &self.tip("tripartite"));
        let news = self.news();
        if self.spectrum.as_ref().is_none_or(|(k, _)| *k != news) {
            self.spectrum = Some((news, view::spectrum_view(&self.live).ok().flatten()));
        }
        let tip = self.tip("spectrum_plot");
        let Some((_, Some(sv))) = &self.spectrum else {
            let response = still(ui, "spectrum", 260.0, "Frequency (Hz)", "Peak acceleration (g)")
                .logs(true, true)
                .show(ui, |_| {});
            named(&response.response, "Peak acceleration against Frequency");
            rich::tip(response.response, &tip);
            rich::label(ui, "Fire a shot to see its whole spectrum.", true);
            return;
        };
        let four_way = self.tripartite;
        let split = self.split && !four_way;
        let logs = (true, true);
        let top = if four_way { &sv.pseudo_velocity } else { &sv.maximax };
        let positive: Vec<f64> = top.y.iter().copied().filter(|v| *v > 0.0).collect();
        let lo = positive.iter().copied().fold(f64::INFINITY, f64::min);
        let lo = if lo.is_finite() { lo } else { 1e-3 };
        let hi = top.y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let x = &sv.maximax.x;
        let reached = view::dots(&self.live, self.state.picked).map(|d| d.reached).ok();
        let y_name = if four_way {
            "Pseudo-velocity (m/s)"
        } else {
            "Peak acceleration (g)"
        };
        let response = still(ui, "spectrum", 260.0, "Frequency (Hz)", y_name)
            .logs(true, true)
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(x[0].log10()..=x[x.len() - 1].log10());
                p.set_plot_bounds_y((lo / 2.0).log10()..=(hi * 2.0).log10());
                if four_way {
                    p.line(line("maximax", &sv.pseudo_velocity, paint("strong"), 2.5, logs));
                } else {
                    p.line(dashed("", &sv.impulse, paint("grey"), 1.5, logs));
                    p.line(line("maximax", &sv.maximax, paint("strong"), 2.5, logs));
                    p.hline(
                        HLine::new("", sv.peak.log10())
                            .color(paint("grey"))
                            .width(1.5)
                            .style(LineStyle::Dashed { length: 6.0 }),
                    );
                }
                if split {
                    p.line(line("primary", &sv.primary, paint("mass.0"), 1.5, logs));
                    p.line(dashed("residual", &sv.residual, paint("mass.2"), 1.5, logs));
                }
                if !four_way && let Some(r) = &reached {
                    p.points(dots("", r, paint("mass.1"), 4.0, true, logs));
                }
            });
        let name = if four_way {
            "Pseudo-velocity against Frequency"
        } else {
            "Peak acceleration against Frequency"
        };
        named(&response.response, name);
        rich::tip(response.response, &tip);
        rich::label(ui, &sv.note, true);
    }

    fn building_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        ui.strong("The modes combined");
        egui::Grid::new("shock rules").num_columns(2).show(ui, |ui| {
            let items: Vec<String> = RULES.iter().map(|r| r.name().to_string()).collect();
            let mut at = RULES.iter().position(|r| *r == self.state.rule).unwrap_or(1);
            if Self::combo(ui, "Rule:", "Rule", &mut at, &items, &self.tip("rule")) {
                self.state.rule = RULES[at];
            }
        });
        let mut news = self.news();
        news.push(RULES.iter().position(|r| *r == self.state.rule).unwrap_or(0) as u64);
        if self.building_tab.as_ref().is_none_or(|(k, _)| *k != news) {
            self.building_tab = Some((news, view::building_view(&self.live, self.state.rule).ok().flatten()));
        }
        let tip = self.tip("building_plot");
        let Some((_, Some(bv))) = &self.building_tab else {
            let response = still(ui, "shears", 220.0, "Story", "Story shear (N)").show(ui, |_| {});
            named(&response.response, "Story shear against Story");
            rich::tip(response.response, &tip);
            rich::label(ui, "Fire a shot to see the building's peaks.", true);
            return;
        };
        let force = paint("force");
        let bars: Vec<Bar> = bv
            .run
            .x
            .iter()
            .zip(&bv.run.y)
            .map(|(x, y)| Bar::new(*x, *y).width(0.6).fill(force).stroke((0.0, force)))
            .collect();
        let n = bv.run.x.len() as f64;
        let top = bv.run.y.iter().chain(&bv.rule.y).fold(0.0f64, |a, v| a.max(*v)) * 1.1;
        let lin = (false, false);
        let response = still(ui, "shears", 220.0, "Story", "Story shear (N)")
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(0.4..=(n + 0.6));
                p.set_plot_bounds_y(0.0..=top.max(1e-12));
                p.bar_chart(BarChart::new("the run", bars).allow_hover(false));
                p.line(line("from the spectrum", &bv.rule, paint("strong"), 2.0, lin));
                p.points(dots("", &bv.rule, paint("strong"), 3.5, true, lin));
            });
        named(&response.response, "Story shear against Story");
        rich::tip(response.response, &tip);
        let head: Vec<String> = ["Mode", "f", "Mass", "Base shear"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let rows: Vec<Vec<String>> = bv.rows.iter().map(|r| r.to_vec()).collect();
        text_table(ui, "shock modes", &head, &rows, "The modes from the spectrum");
        rich::label(ui, &bv.note, true);
    }

    fn design_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let (t_pga, t_ground, t_zeta, t_record) = (
            self.tip("pga"),
            self.tip("ground"),
            self.tip("zeta_design"),
            self.tip("record"),
        );
        let mut s = self.state.clone();
        let mut changed = false;
        ui.strong("The design spectrum");
        egui::Grid::new("shock design").num_columns(2).show(ui, |ui| {
            changed |= Self::number(
                ui,
                "a<sub>g</sub>:",
                "ag",
                &mut s.pga,
                (0.05, 1.0),
                2,
                " g",
                &t_pga,
                true,
            );
            let items: Vec<String> = GROUND.iter().map(|g| g.0.to_string()).collect();
            changed |= Self::combo(ui, "Ground:", "Ground", &mut s.ground, &items, &t_ground);
            changed |= Self::number(ui, "ζ:", "ζ", &mut s.zeta_design, (1.0, 30.0), 1, " %", &t_zeta, true);
            let l = ui.label("Record:");
            let mut record = s.record as usize;
            let r = ui
                .add(egui::DragValue::new(&mut record).range(1..=RECORDS).speed(0.05))
                .labelled_by(l.id);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Record"));
            if r.changed() {
                s.record = record as u64;
                changed = true;
            }
            rich::tip(r, &t_record);
            ui.end_row();
        });
        if changed {
            self.field("design", s);
        }
        let s = &self.state;
        let key: Vec<u64> = [
            s.pga.to_bits(),
            s.ground as u64,
            s.zeta_design.to_bits(),
            u64::from(s.bearings),
        ]
        .into_iter()
        .chain(bits(self.chain.masses()))
        .chain(bits(self.chain.stiffness()))
        .chain(bits(self.chain.damping()))
        .collect();
        if self.design.as_ref().is_none_or(|(k, _)| *k != key) {
            let s = self.state.clone();
            if let Ok(dv) = view::design_view(&s, &self.chain, &mut self.live.records) {
                self.design = Some((key, dv));
            }
        }
        let Some((_, dv)) = &self.design else {
            return;
        };
        let lin = (false, false);
        let top = dv
            .target
            .y
            .iter()
            .chain(&dv.mean.y)
            .chain(&dv.modes.y)
            .fold(0.0f64, |a, v| a.max(*v));
        let response = still(ui, "design", 240.0, "Period (s)", "Sa (g)")
            .x_unprefixed()
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(0.0..=4.0);
                p.set_plot_bounds_y(0.0..=(top * 1.1).max(1e-12));
                p.line(line("design", &dv.target, paint("strong"), 2.5, lin));
                p.line(dashed("records' mean", &dv.mean, paint("mass.0"), 1.5, lin));
                p.points(dots("the building's modes", &dv.modes, paint("force"), 5.0, true, lin));
            });
        named(&response.response, "Sa against Period");
        rich::tip(response.response, &self.tip("design_plot"));
        rich::label(ui, &dv.note, true);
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
                            ui.label(cell);
                        }
                        ui.end_row();
                    }
                });
        })
        .response;
    r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Grid, true, name));
}

fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

impl Default for ShockPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for ShockPage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    /// Start, or Pause: started with nothing fired, it fires the shot (`_resumed`).
    fn set_running(&mut self, on: bool) {
        if on && self.live.rec.is_none() {
            let _ = trials::fire(&mut self.live, &self.state);
        }
        self.running = on;
        let t = self.live.t;
        self.scrub = (!on && t > 0.0).then_some(t);
    }

    fn reset(&mut self) {
        self.reset_run();
    }

    fn chain(&self) -> Option<&ChainSystem> {
        Some(&self.chain)
    }

    fn follow_chain(&mut self, system: &ChainSystem) {
        if !system.same_as(&self.chain) {
            self.follow(system);
        }
    }

    fn take_link(&mut self) -> Option<&'static str> {
        self.link.take()
    }

    fn started(&self) -> bool {
        self.live.t > 0.0
    }

    fn has_defaults(&self) -> bool {
        true
    }

    fn defaults(&mut self) {
        let tab = self.state.tab;
        self.chain = opening_chain();
        self.trial_box.unpick();
        let opening = self.trials[0].clone();
        self.setup(&opening, false);
        self.state.tab = tab;
    }

    fn no_pluck(&self) -> String {
        "Nothing to pluck: Space starts the shaking.".into()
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

    /// A practice problem's setup (or Defaults'): its building handed to the course, then the settings, at rest
    /// (`load_setup`).
    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<ShockState>()
            .expect("Shock's setup is its state")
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
        present::left("shock controls")
            .resizable(true)
            .default_size(290.0)
            .size_range(230.0..=400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("shock tabs")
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
