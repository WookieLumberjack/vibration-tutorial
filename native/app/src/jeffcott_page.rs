//! The Jeffcott rotor, ported (#689 item 14, port step 3): a disk on a spinning shaft, run up through its critical
//! speed, pushed and tapped by hand, changed as it runs and balanced, as `gui/jeffcott.py` is. The run is
//! `vib_models::live_rotor`'s; what each panel shows is `vib_models::jeffcott`'s (golden-checked against the
//! Python); this binds the controls to the state (`JeffcottTrial`) and draws.
//!
//! Left: the rotor (a preset, the speed it heads for, the part picked and its boxes, what it rings at at rest), then
//! the Things to try (`native/data/rotor_page.json`, the Python's). Center: the rotor whirling in 3D (`rotor_drawn`:
//! press the disk and drag to push it, press a bearing or the shaft to pick it) beside the disk cut free, the run's
//! Tap, speed and clock, the disk's whirl against time with each change marked, and what it's doing now. Right:
//! Response (the Bode plot built from the run, a revolution a point, or the polar plot; the steady response and the
//! criticals asked for), Campbell (built by tapping at speeds; the branches asked for), Balancing (readings, trial
//! weights and the correction, in one plane or two) and Theory, which points to the notes.
//!
//! Working on it: `tests/jeffcott_page.rs` runs it headless (a trial, a box changed, a tap landing its rings, the
//! Bode points, balancing by hand, Defaults, every control named).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32};
use egui_plot::{Line, MarkerShape, PlotPoints, Points, VLine};
use faer::c64;
use serde_json::Value;
use vib_models::free_body::ArrowScale;
use vib_models::jeffcott::{self, BalanceLog, Body, CampbellView, ResponseView};
use vib_models::jeffcott_trials::{JeffcottTrial, PLAYBACK, REAL_TIME, TAB_BALANCING, TAB_CAMPBELL, TAB_RESPONSE};
use vib_models::live_rotor::LiveRotor;
use vib_models::plot::Curve;
use vib_models::rotor_modes::{ANISOTROPIC, CLASSIC, LONG, OFF_CENTER, OVERHUNG};
use vib_models::rotor_system::RotorSystem;
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, number};

use crate::data::ThemeData;
use crate::look::color;
use crate::page::Page;
use crate::plane_body::{self, plane_free_body};
use crate::plots::{self, dashed, line, still};
use crate::rich;
use crate::rotor_drawn::{BEARING_A, BEARING_B, DISK, RotorDid, RotorPaint, RotorView, SHAFT};
use crate::trials::{Ask, Run, TrialBox};

pub(crate) const DATA: &str = include_str!("../../data/rotor_page.json");
/// The rotors the page offers, in its order (`jeffcott_trials.PRESETS`).
pub const PRESETS: [&str; 5] = [CLASSIC, OFF_CENTER, ANISOTROPIC, OVERHUNG, LONG];
pub const TABS: [&str; 4] = ["Response", "Campbell", "Balancing", "Theory"];
pub const PROBES: [&str; 2] = ["x", "y"];
pub const PLANES: [usize; 2] = [1, 2];
pub const TRIAL_PLANES: [&str; 2] = ["Plane 1, near A", "Plane 2, near B"];
pub const STRIP_SECONDS: f64 = 5.0;
const STEP: f64 = 0.02; // s: a test's step's slice
const TEXT_EVERY: f64 = 0.1; // s between rewrites of the readout, the Bode plot's points and the free body's sizes
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const SPEED_RANGE: (f64, f64) = (0.0, 20000.0);
const PRESET_WIDTH: f32 = 130.0; // px: the preset's box, as narrow as the Python's
const NOT_STEADY: &str = "Not yet: hold a steady speed for 10 revolutions, then read it.";
const CORRECTED: &str = "The correction is on: read it again.";

/// A trial from the exported JSON (`core/plain.py`'s form of `JeffcottTrial`; no trial sets a whole rotor).
pub fn trial(v: &Value) -> JeffcottTrial {
    let o = |k: &str| v[k].as_f64();
    let u = |k: &str, d: usize| v[k].as_u64().map_or(d, |x| x as usize);
    let d = JeffcottTrial::default();
    JeffcottTrial {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        preset: v["preset"].as_str().unwrap_or(CLASSIC).into(),
        length: o("length"),
        diameter: o("diameter"),
        position: o("position"),
        disc_mass: o("disc_mass"),
        internal_damping: o("internal_damping"),
        kx: o("kx"),
        ky: o("ky"),
        cx: o("cx"),
        target_rpm: o("target_rpm"),
        top_rpm: o("top_rpm"),
        rotor: None,
        unbalance: o("unbalance"),
        unbalance_angle: o("unbalance_angle"),
        skew: o("skew"),
        element: u("element", d.element),
        station: u("station", d.station),
        direction: v["direction"].as_str().unwrap_or("x").into(),
        tab: u("tab", d.tab),
        theory: v["theory"].as_bool().unwrap_or(false),
        polar: v["polar"].as_bool().unwrap_or(false),
        playback: u("playback", REAL_TIME),
        planes: u("planes", 1),
        ramp: o("ramp").unwrap_or(d.ramp),
    }
}

fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

/// The theory a plot showed, kept with what it was worked out for.
type Kept<K, V> = Option<(K, V)>;

pub struct JeffcottPage {
    pub live: LiveRotor,
    pub system: RotorSystem,  // the rotor as changed
    loaded: JeffcottTrial,    // the setup the rotor came from (its hidden unbalance, its fields)
    pub state: JeffcottTrial, // the controls' values over it: what Defaults and a practice spec read
    opening: JeffcottTrial,
    pub trials: Vec<JeffcottTrial>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    stations: Vec<String>,
    probes: Vec<String>,
    plane_names: Vec<String>,
    pub running: bool,
    pub view: RotorView,
    arrows: ArrowScale,
    sizes: Vec<String>, // the free-body diagram's sizes as last written
    sizes_at: f64,
    readout: String,
    readout_at: f64,
    pub log: BalanceLog,
    pub trial_weight: f64, // g·mm
    pub trial_angle: f64,  // degrees from the mark
    pub trial_plane: usize,
    pub balance_status: String,
    handled_at: Option<f64>,
    response_theory: Kept<(RotorSystem, usize, String, f64), ResponseView>,
    campbell_theory: Kept<(RotorSystem, f64), CampbellView>,
    pub scrub: Option<f64>,
    budget: Budget,
    pub error: Option<String>,
}

impl JeffcottPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/rotor_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<JeffcottTrial> = list.iter().map(trial).collect();
        let asks = list.iter().map(|t| Ask::from_json(&t["predict"])).collect();
        let trial_box = TrialBox::new(
            trials.iter().map(|t| t.name.clone()).collect(),
            trials.iter().map(|t| t.note.clone()).collect(),
            asks,
        );
        let texts = |k: &str| -> Vec<String> {
            data[k]
                .as_array()
                .expect("the export's names")
                .iter()
                .map(|s| s.as_str().unwrap_or_default().to_string())
                .collect()
        };
        let tips = data["tips"]
            .as_object()
            .expect("tips")
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
            .collect();
        let first = trials[0].clone();
        let system = first.system();
        let mut page = Self {
            live: LiveRotor::new(system.clone(), 0.0).expect("the first trial's rotor"),
            system,
            loaded: first.clone(),
            state: first.clone(),
            opening: first.clone(),
            trials,
            trial_box,
            tips,
            stations: texts("stations"),
            probes: texts("probes"),
            plane_names: texts("planes"),
            running: false,
            view: RotorView::default(),
            arrows: ArrowScale::new(1.0),
            sizes: Vec::new(),
            sizes_at: f64::NEG_INFINITY,
            readout: String::new(),
            readout_at: f64::NEG_INFINITY,
            log: BalanceLog::default(),
            trial_weight: 20.0,
            trial_angle: 0.0,
            trial_plane: 0,
            balance_status: String::new(),
            handled_at: None,
            response_theory: None,
            campbell_theory: None,
            scrub: None,
            budget: Budget::default(),
            error: None,
        };
        page.apply(&first);
        page.opening = JeffcottTrial {
            name: String::new(),
            note: String::new(),
            ..first
        };
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    fn report<T>(&mut self, r: vib_models::Result<T>) -> Option<T> {
        match r {
            Ok(v) => Some(v),
            Err(e) => {
                self.error = Some(e.to_string());
                None
            }
        }
    }

    /// The unbalance hidden, for balancing blind: the setup the rotor came from set where it is.
    pub fn hidden(&self) -> bool {
        self.loaded.hidden()
    }

    /// A setup: the rotor as `t` says, from rest (not started).
    fn apply(&mut self, t: &JeffcottTrial) {
        self.loaded = t.clone();
        self.state = JeffcottTrial {
            name: String::new(),
            note: String::new(),
            rotor: None,
            target_rpm: Some(t.running_rpm()),
            ..t.clone()
        };
        self.system = t.system();
        self.handled_at = None;
        self.log = jeffcott::new_log(t.planes, &self.system);
        self.balance_status.clear();
        self.start();
    }

    /// A trial: set up and running.
    pub fn apply_trial(&mut self, t: &JeffcottTrial) {
        self.apply(t);
        self.running = true;
    }

    /// From rest, as the controls say: its scales start again.
    fn start(&mut self) {
        self.live.set_ramp(self.state.ramp);
        let r = self.live.start(self.system.clone(), 0.0);
        self.report(r);
        self.live.set_speed(self.state.running_rpm());
        self.view.show_heavy = !self.hidden();
        self.at_rest();
    }

    fn at_rest(&mut self) {
        self.arrows.reset();
        self.scrub = None;
        self.sizes_at = f64::NEG_INFINITY;
        self.budget.forget();
        self.readout = jeffcott::readout(&self.live, self.hidden());
        self.readout_at = self.live.t();
    }

    /// The page's state: the controls over the loaded setup, the rotor as changed if it has been.
    pub fn practice(&self) -> JeffcottTrial {
        let state = JeffcottTrial {
            rotor: None,
            ..self.state.clone()
        };
        let own = state.system();
        JeffcottTrial {
            rotor: (self.system != own).then(|| self.system.clone()),
            ..state
        }
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t());
        }
    }

    /// A change as it runs: the motion carries on.
    pub fn set_system(&mut self, system: RotorSystem) {
        if system == self.system {
            return;
        }
        self.system = system.clone();
        let r = self.live.set_system(system);
        self.report(r);
    }

    pub fn tap(&mut self) {
        self.handled();
        self.live.tap();
    }

    /// Another preset: the rotor as it comes, from rest and held, the page's views kept.
    fn change_preset(&mut self) {
        let fresh = JeffcottTrial {
            preset: self.state.preset.clone(),
            ..JeffcottTrial::default()
        };
        let s = &self.state;
        self.loaded = JeffcottTrial {
            element: s.element,
            station: s.station,
            direction: s.direction.clone(),
            tab: s.tab,
            theory: s.theory,
            polar: s.polar,
            playback: s.playback,
            ..fresh.clone()
        };
        self.state = JeffcottTrial {
            target_rpm: Some(fresh.running_rpm()),
            ..self.loaded.clone()
        };
        self.system = fresh.system();
        self.log = jeffcott::new_log(self.loaded.planes, &self.system);
        self.balance_status.clear();
        self.running = false;
        self.start();
    }

    /// Run on by `duration` s of simulated time at once (tests and the parity check), in the Python's slices.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.live.t() + duration;
        while self.live.t() < end - 1e-9 && !self.view.held() {
            let slice = (end - self.live.t()).min(STEP) + 1e-12;
            let before = self.live.t();
            let r = self.live.advance(slice);
            if self.report(r).is_none() || self.live.t() <= before {
                break; // the rotor steps on its own grid: what's left is under one of its steps
            }
        }
        self.after_run(true);
    }

    /// After a stretch of run: the reader may have played; the readout follows.
    fn after_run(&mut self, now: bool) {
        if let Some(at) = self.handled_at
            && self.live.t() - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
        if now || self.live.t() - self.readout_at >= TEXT_EVERY || self.live.t() < self.readout_at {
            self.readout = jeffcott::readout(&self.live, self.hidden());
            self.readout_at = self.live.t();
        }
    }

    // ------------------------------------------------------------- balancing

    /// Read the probes now (a steady speed's 10 revolutions), or say why not.
    pub fn read_balance(&mut self) {
        self.handled();
        let missed = self.log.measure(&self.live).is_none();
        self.balance_status = if missed { NOT_STEADY.into() } else { String::new() };
    }

    /// The trial weight on in the plane picked, any other trial weight off.
    pub fn stick_weight(&mut self) {
        self.handled();
        let plane = if self.log.planes.len() > 1 { self.trial_plane } else { 0 };
        let angle = self.trial_angle.to_radians();
        let w = c64::new(angle.cos(), angle.sin()) * (self.trial_weight * 1e-6);
        let s = jeffcott::stuck(&self.system, &self.log, plane, w);
        self.set_system(s);
    }

    pub fn put_correction(&mut self) {
        let Some(add) = self.log.correction() else { return };
        self.handled();
        let s = jeffcott::corrected(&self.system, &self.log, &add);
        self.set_system(s);
        self.balance_status = CORRECTED.into();
    }

    /// Every weight back off, to the rotor as found, and the readings forgotten.
    pub fn start_over(&mut self) {
        let found = jeffcott::found(&self.log, &self.system);
        let zeros = vec![c64::new(0.0, 0.0); found.len()];
        let s = jeffcott::with_planes(&self.system, &self.log, &found, &zeros);
        self.set_system(s);
        self.log = jeffcott::new_log(self.log.planes.len(), &self.system);
        self.balance_status.clear();
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let roles: HashMap<String, Color32> = [
            "force",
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
            "energy.potential",
            "energy.dissipated",
            "energy.friction",
            "energy.added",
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
        // named as the Python's box is, its label without the colon
        let name = label.trim_end_matches(':').to_string();
        let r = r.labelled_by(l.id);
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.strong("Rotor");
        let mut preset_changed = false;
        let mut speed_changed = false;
        let mut element_changed = false;
        let mut edit: Option<(usize, f64)> = None;
        let hidden = self.hidden();
        let boxes = jeffcott::element_boxes(&self.system, self.state.element, hidden);
        let (preset_tip, speed_tip, element_tip) = (self.tip("preset"), self.tip("speed"), self.tip("element"));
        egui::Grid::new("rotor").num_columns(2).show(ui, |ui| {
            let l = ui.label("Rotor:");
            let before = self.state.preset.clone();
            // as wide as the Python's box, the name cut short there
            let r = ui
                .scope(|ui| {
                    ui.set_max_width(PRESET_WIDTH);
                    egui::ComboBox::from_id_salt("preset")
                        .selected_text(self.state.preset.as_str())
                        .width(PRESET_WIDTH)
                        .truncate()
                        .show_ui(ui, |ui| {
                            for p in PRESETS {
                                ui.selectable_value(&mut self.state.preset, p.to_string(), p);
                            }
                        })
                        .response
                })
                .inner
                .labelled_by(l.id);
            rich::tip(r, &preset_tip);
            preset_changed = self.state.preset != before;
            ui.end_row();
            let mut rpm = self.state.running_rpm();
            if Self::number(ui, "Speed:", &mut rpm, SPEED_RANGE, 0, " rpm", &speed_tip) {
                self.state.target_rpm = Some(rpm.round());
                speed_changed = true;
            }
            let l = ui.label("Picked:");
            let before = self.state.element;
            let r = egui::ComboBox::from_id_salt("element")
                .selected_text(jeffcott::ELEMENTS[self.state.element.min(3)])
                .show_ui(ui, |ui| {
                    for (i, n) in jeffcott::ELEMENTS.iter().enumerate() {
                        ui.selectable_value(&mut self.state.element, i, *n);
                    }
                })
                .response
                .labelled_by(l.id);
            rich::tip(r, &element_tip);
            element_changed = self.state.element != before;
            ui.end_row();
            for (i, b) in boxes.iter().enumerate() {
                let mut v = b.value;
                if Self::number(ui, b.label, &mut v, (b.low, b.high), b.decimals, b.unit, b.tip) {
                    let d = 10f64.powi(b.decimals as i32);
                    edit = Some((i, (v * d).round() / d));
                }
            }
        });
        let rings = jeffcott::rest_hz(&self.system, 3).unwrap_or_default();
        let text: Vec<String> = rings.iter().map(|f| format!("{} Hz", number(*f, 3))).collect();
        rich::label(ui, &format!("At rest it rings at {}.", text.join(", ")), true);
        if let Some(e) = &self.error {
            ui.colored_label(Color32::RED, e);
        }
        if preset_changed {
            self.change_preset();
        } else if speed_changed {
            self.handled();
            self.live.set_speed(self.state.running_rpm());
        }
        if element_changed {
            self.arrows.reset();
        }
        if let Some((which, value)) = edit {
            self.handled();
            let s = jeffcott::edited(&self.system, self.state.element, which, value);
            self.set_system(s);
        }
        ui.separator();
        let runs = self.trial_box.ui(ui, &self.tip("trials"));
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
                Run::StartPlacing(..) => self.running = false,
                Run::StopPlacing => {}
            }
        }
    }

    // ------------------------------------------------------------- the center

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let live = &self.live;
        let scrubbed = self.scrub.filter(|t| *t < live.t() - 1e-9);
        let body: Body = jeffcott::body(live, scrubbed);
        let fb = jeffcott::free_body(live, Some(&mut self.arrows), scrubbed, self.loaded.hidden());
        let t = scrubbed.unwrap_or(live.t());
        if !self.running
            || t - self.sizes_at >= TEXT_EVERY
            || self.sizes.len() != plane_body::rows(&fb).len()
            || t < self.sizes_at
        {
            self.sizes = plane_body::sizes(&fb);
            self.sizes_at = t;
        }
        let height = (ui.available_height() * 0.5).clamp(200.0, 420.0);
        let rotor_paint = RotorPaint {
            faint: paint("faint"),
            structure: paint("structure"),
            force: paint("force"),
            strong: paint("strong"),
            muted: paint("muted"),
            background: paint("background"),
            mass: [paint("mass.0"), paint("mass.1"), paint("mass.2"), paint("mass.3")],
        };
        let width = ui.available_width();
        let system = self.system.clone();
        let forces_tip = self.tip("forces");
        let did = ui
            .horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let did = ui
                    .allocate_ui(egui::vec2(0.6 * width, height), |ui| {
                        self.view.ui(ui, height, &body, &system, &rotor_paint)
                    })
                    .inner;
                ui.add(egui::Separator::default().vertical().spacing(0.0));
                ui.allocate_ui(egui::vec2(ui.available_width(), height), |ui| {
                    plane_free_body(
                        ui,
                        height,
                        &fb,
                        &self.sizes,
                        "The forces on the disk",
                        &forces_tip,
                        paint,
                    )
                });
                did
            })
            .inner;
        self.hand(did);

        let tap_tip = self.tip("tap");
        ui.horizontal_wrapped(|ui| {
            let r = ui.button("Tap the disk");
            if rich::tip(r, &tap_tip).clicked() {
                self.tap();
            }
            ui.label("Speed:");
            let speed = egui::ComboBox::from_id_salt("playback")
                .selected_text(speed_text(PLAYBACK[self.state.playback]))
                .show_ui(ui, |ui| {
                    for (i, s) in PLAYBACK.iter().enumerate() {
                        ui.selectable_value(&mut self.state.playback, i, speed_text(*s));
                    }
                })
                .response
                .on_hover_text("Simulated seconds per second.");
            speed.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Speed"));
            let clock = match scrubbed {
                Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(self.live.t(), 4)),
                None => format!("t = {} s", number(self.live.t(), 4)),
            };
            ui.label(clock);
        });
        self.strip(ui, paint, scrubbed);
        rich::label(ui, &self.readout.clone(), false);
    }

    fn hand(&mut self, did: Vec<RotorDid>) {
        for d in did {
            match d {
                RotorDid::Picked(part) => {
                    self.state.element = match part {
                        DISK => 0,
                        SHAFT => 1,
                        BEARING_A => 2,
                        BEARING_B => 3,
                        _ => 0,
                    };
                    self.arrows.reset();
                }
                RotorDid::Pushed(dx, dy) => {
                    self.scrub = None;
                    self.handled();
                    let push = jeffcott::hand_force(&self.system, c64::new(dx, dy));
                    self.live.hand(push);
                }
                RotorDid::LetGo => self.live.hand(c64::new(0.0, 0.0)),
            }
        }
    }

    fn strip(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let live = &self.live;
        let sv = jeffcott::strip(live, STRIP_SECONDS);
        let end = sv.t.last().copied().unwrap_or(0.0).max(STRIP_SECONDS);
        let marks: Vec<f64> = sv.edits.iter().copied().filter(|m| *m > end - STRIP_SECONDS).collect();
        let lin = (false, false);
        let x = Curve::new(sv.t.clone(), sv.x);
        let y = Curve::new(sv.t, sv.y);
        let h = (ui.available_height() - 40.0).clamp(110.0, 320.0);
        let scrub_at = scrubbed.or(self.scrub);
        let response = still(ui, "whirl", h, "Time (s)", "Disk's whirl (µm)")
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x((end - STRIP_SECONDS)..=end);
                p.line(line("x", &x, paint("mass.0"), 1.5, lin));
                p.line(line("y", &y, paint("mass.1"), 1.5, lin));
                for m in &marks {
                    p.vline(
                        VLine::new("change", *m)
                            .color(paint("faint"))
                            .style(egui_plot::LineStyle::Dashed { length: 5.0 }),
                    );
                }
                if let Some(s) = scrub_at {
                    p.vline(VLine::new("", s).color(paint("strong")).width(1.5));
                }
                (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
            });
        if let Some(s) = scrub_at {
            plots::scrub_diamond(ui, &response.transform, s, paint("strong"));
        }
        rich::tip(response.response.clone(), &self.tip("strip_plot"));
        let (pointer, pressed) = response.inner;
        if pressed
            && !self.running
            && let Some(at) = pointer
            && let Some(first) = live.record.t.first()
        {
            self.scrub = Some(at.x.clamp(first.max(end - STRIP_SECONDS), live.t()));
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
            TAB_RESPONSE => self.response_tab(ui, paint),
            TAB_CAMPBELL => self.campbell_tab(ui, paint),
            TAB_BALANCING => self.balancing_tab(ui),
            _ => {
                rich::label(
                    ui,
                    "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run bar, or F1.</p><p>They are the Python app's, exported as HTML (<i>scripts/export_notes.py</i>).</p>",
                    false,
                );
            }
        }
    }

    /// A combo named as the Python's, its choices by index.
    fn pick(ui: &mut egui::Ui, id: &str, name: &str, names: &[String], value: &mut usize, tip: &str) {
        let r = egui::ComboBox::from_id_salt(id)
            .selected_text(names.get(*value).cloned().unwrap_or_default())
            .show_ui(ui, |ui| {
                for (i, n) in names.iter().enumerate() {
                    ui.selectable_value(value, i, n);
                }
            })
            .response;
        let name = name.to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::ComboBox, true, &name));
        rich::tip(r, tip);
    }

    /// The steady response and the criticals, worked out once for each rotor, station, probe and top speed.
    fn response_theory(&mut self, top: f64) -> Option<ResponseView> {
        if !self.state.theory {
            return None;
        }
        let key = (
            self.system.clone(),
            self.state.station,
            self.state.direction.clone(),
            top,
        );
        if self.response_theory.as_ref().is_none_or(|(k, _)| *k != key) {
            let rv = jeffcott::response(&self.live, self.state.station, &self.state.direction, top, true);
            let rv = self.report(rv)?;
            self.response_theory = Some((key, rv));
        }
        self.response_theory.as_ref().map(|(_, rv)| rv.clone())
    }

    fn response_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let (stations, probes) = (self.stations.clone(), self.probes.clone());
        let mut probe = PROBES.iter().position(|p| *p == self.state.direction).unwrap_or(0);
        let (station_tip, probe_tip, theory_tip, polar_tip, clear_tip) = (
            self.tip("station"),
            self.tip("probe"),
            self.tip("theory"),
            self.tip("polar"),
            self.tip("clear"),
        );
        ui.horizontal_wrapped(|ui| {
            Self::pick(
                ui,
                "station",
                "Station",
                &stations,
                &mut self.state.station,
                &station_tip,
            );
            Self::pick(ui, "probe", "Probe", &probes, &mut probe, &probe_tip);
            rich::tip(ui.checkbox(&mut self.state.theory, "Show the theory"), &theory_tip);
            rich::tip(ui.checkbox(&mut self.state.polar, "Polar"), &polar_tip);
            if rich::tip(ui.button("Clear points"), &clear_tip).clicked() {
                self.live.clear_sweeps();
            }
        });
        self.state.direction = PROBES[probe].into();
        let top = self.practice().top();
        let known = self.response_theory(top);
        let rv = match jeffcott::response(&self.live, self.state.station, &self.state.direction, top, false) {
            Ok(rv) => rv,
            Err(e) => {
                self.error = Some(e);
                return;
            }
        };
        let color_of = |stale: bool| if stale { paint("muted") } else { paint("mass.0") };
        let strong = paint("strong");
        let dotted = egui_plot::LineStyle::Dotted { spacing: 4.0 };
        let lin = (false, false);
        let avail = ui.available_height() - 50.0;
        if self.state.polar {
            let h = avail.clamp(200.0, 420.0);
            let response = still(ui, "polar", h, "Horizontal (µm)", "Vertical (µm)")
                .with(|p| p.data_aspect(1.0))
                .show(ui, |p| {
                    for tr in &rv.traces {
                        let c = Curve::new(
                            tr.vector.iter().map(|v| v.re * 1e6).collect(),
                            tr.vector.iter().map(|v| v.im * 1e6).collect(),
                        );
                        p.points(plots::dots("", &c, color_of(tr.stale), 2.0, true, lin));
                    }
                    if let Some(k) = &known {
                        let c = Curve::new(
                            k.theory.iter().map(|v| v.re * 1e6).collect(),
                            k.theory.iter().map(|v| v.im * 1e6).collect(),
                        );
                        p.line(dashed("", &c, strong, 1.5, lin));
                    }
                });
            rich::tip(response.response, &self.tip("polar_plot"));
        } else {
            let pad = 0.02 * top;
            let bode = |ui: &mut egui::Ui, id: &str, h: f32, y: &str, value: &dyn Fn(&[c64]) -> Vec<f64>| {
                still(ui, id, h, "Speed (rpm)", y).x_unprefixed().show(ui, |p| {
                    p.set_plot_bounds_x(-pad..=(top + pad));
                    for tr in &rv.traces {
                        let c = Curve::new(tr.rpm.clone(), value(&tr.vector));
                        p.points(plots::dots("", &c, color_of(tr.stale), 2.0, true, lin));
                    }
                    if let Some(k) = &known
                        && !k.theory.is_empty()
                    {
                        let c = Curve::new(k.theory_rpm.clone(), value(&k.theory));
                        p.line(dashed("", &c, strong, 1.5, lin));
                    }
                    if id == "amplitude"
                        && let Some(k) = &known
                    {
                        for r in &k.criticals {
                            p.vline(VLine::new("", *r).color(strong).width(1.0).style(dotted));
                        }
                    }
                })
            };
            let amplitude = bode(ui, "amplitude", (0.55 * avail).max(150.0), "Amplitude (µm)", &|v| {
                ResponseView::amplitude(v)
            });
            rich::tip(amplitude.response, &self.tip("bode_plot"));
            let phase = bode(ui, "phase", (0.45 * avail).max(120.0), "Phase (°)", &|v| {
                ResponseView::phase(v)
            });
            rich::tip(phase.response, &self.tip("bode_plot"));
        }
        let n: usize = rv.traces.iter().map(|t| t.rpm.len()).sum();
        let at = self
            .stations
            .get(self.state.station)
            .cloned()
            .unwrap_or_default()
            .to_lowercase();
        rich::label(
            ui,
            &format!(
                "{n} revolution{} measured at the {at}: run up, coast down or dwell to add more.",
                if n != 1 { "s" } else { "" }
            ),
            true,
        );
    }

    /// The branches and the criticals, worked out once for each rotor and top speed.
    fn campbell_theory(&mut self, top: f64) -> Option<CampbellView> {
        if !self.state.theory {
            return None;
        }
        let key = (self.system.clone(), top);
        if self.campbell_theory.as_ref().is_none_or(|(k, _)| *k != key) {
            let cv = jeffcott::campbell(&self.live, top, true);
            let cv = self.report(cv)?;
            self.campbell_theory = Some((key, cv));
        }
        self.campbell_theory.as_ref().map(|(_, cv)| cv.clone())
    }

    fn campbell_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let (theory_tip, clear_tip) = (self.tip("theory"), self.tip("clear"));
        ui.horizontal_wrapped(|ui| {
            rich::tip(ui.checkbox(&mut self.state.theory, "Show the theory"), &theory_tip);
            if rich::tip(ui.button("Clear points"), &clear_tip).clicked() {
                self.live.clear_rings();
            }
        });
        let top = self.practice().top();
        let known = self.campbell_theory(top);
        let cv = match jeffcott::campbell(&self.live, top, false) {
            Ok(cv) => cv,
            Err(e) => {
                self.error = Some(e);
                return;
            }
        };
        let hz_top = cv.hz.iter().copied().fold(top / 60.0 * 1.2, |m, f| m.max(f * 1.1));
        let rpm_now = self.live.rpm();
        let (forward, backward, strong) = (paint("mass.0"), paint("mass.1"), paint("strong"));
        let h = (ui.available_height() - 60.0).max(200.0);
        let response = still(ui, "campbell", h, "Speed (rpm)", "Whirl frequency (Hz)")
            .x_unprefixed()
            .show(ui, |p| {
                let pad = 0.02;
                p.set_plot_bounds_x((-pad * top)..=(top * (1.0 + pad)));
                p.set_plot_bounds_y((-pad * hz_top)..=(hz_top * (1.0 + pad)));
                p.line(
                    Line::new("", PlotPoints::from(vec![[0.0, 0.0], [top, top / 60.0]]))
                        .color(paint("muted"))
                        .width(1.0)
                        .style(egui_plot::LineStyle::Dashed { length: 6.0 })
                        .allow_hover(false),
                );
                p.vline(
                    VLine::new("", rpm_now)
                        .color(strong)
                        .width(1.0)
                        .style(egui_plot::LineStyle::Dotted { spacing: 4.0 }),
                );
                if let Some(k) = &known {
                    let modes = k.branches_hz.first().map_or(0, Vec::len);
                    for j in 0..modes {
                        for fwd in [true, false] {
                            let (c, dashed) = if fwd { (forward, false) } else { (backward, true) };
                            // one line a stretch of the mode's points whirling this way
                            let mut run: Vec<[f64; 2]> = Vec::new();
                            let flush = |run: &mut Vec<[f64; 2]>, p: &mut egui_plot::PlotUi| {
                                if run.len() > 1 {
                                    let mut l = Line::new("", PlotPoints::from(std::mem::take(run)))
                                        .color(c)
                                        .width(1.5)
                                        .allow_hover(false);
                                    if dashed {
                                        l = l.style(egui_plot::LineStyle::Dashed { length: 6.0 });
                                    }
                                    p.line(l);
                                }
                                run.clear();
                            };
                            for (i, r) in k.branches_rpm.iter().enumerate() {
                                let f = k.branches_hz[i][j];
                                if f.is_finite() && k.branches_forward[i][j] == fwd {
                                    run.push([*r, f]);
                                } else {
                                    flush(&mut run, p);
                                }
                            }
                            flush(&mut run, p);
                        }
                    }
                    let crossings: Vec<[f64; 2]> = k.criticals.iter().map(|r| [*r, r / 60.0]).collect();
                    p.points(
                        Points::new("", crossings)
                            .shape(MarkerShape::Cross)
                            .radius(5.0)
                            .color(strong)
                            .allow_hover(false),
                    );
                }
                for i in 0..cv.rpm.len() {
                    let fwd = cv.forward[i];
                    let radius = 0.5 * (5.0 + 7.0 * cv.size[i].sqrt()) as f32;
                    p.points(
                        Points::new("", vec![[cv.rpm[i], cv.hz[i]]])
                            .color(if fwd { forward } else { backward })
                            .radius(radius)
                            .filled(fwd)
                            .allow_hover(false),
                    );
                }
            });
        rich::tip(response.response, &self.tip("campbell_plot"));
        let n = cv.rpm.len();
        let ask = "Tap the disk at a steady speed: a second later what it rang at lands at that speed.";
        let text = if self.live.ringing() {
            "It's ringing: hold the speed a second and what it rings at lands here.".to_string()
        } else if n > 0 {
            format!("{n} frequenc{} landed. {ask}", if n != 1 { "ies" } else { "y" })
        } else {
            ask.into()
        };
        rich::label(ui, &text, true);
    }

    fn balancing_tab(&mut self, ui: &mut egui::Ui) {
        ui.strong("Balancing");
        let two = self.log.planes.len() > 1;
        let mut planes = PLANES.iter().position(|p| *p == self.state.planes).unwrap_or(0);
        let plane_names = self.plane_names.clone();
        let trial_planes: Vec<String> = TRIAL_PLANES.iter().map(|s| s.to_string()).collect();
        let (planes_tip, weight_tip, stick_tip) = (self.tip("planes"), self.tip("weight"), self.tip("stick"));
        egui::Grid::new("balancing").num_columns(2).show(ui, |ui| {
            let l = ui.label("Planes:");
            let r = egui::ComboBox::from_id_salt("planes")
                .selected_text(plane_names[planes].clone())
                .show_ui(ui, |ui| {
                    for (i, n) in plane_names.iter().enumerate() {
                        ui.selectable_value(&mut planes, i, n);
                    }
                })
                .response
                .labelled_by(l.id);
            rich::tip(r, &planes_tip);
            ui.end_row();
            Self::number(
                ui,
                "Trial weight:",
                &mut self.trial_weight,
                (0.0, 1e4),
                1,
                " g·mm",
                &weight_tip,
            );
            Self::number(
                ui,
                "At:",
                &mut self.trial_angle,
                (0.0, 359.0),
                0,
                "° from the mark",
                &weight_tip,
            );
            if two {
                let l = ui.label("In:");
                let r = egui::ComboBox::from_id_salt("trial plane")
                    .selected_text(trial_planes[self.trial_plane.min(1)].clone())
                    .show_ui(ui, |ui| {
                        for (i, n) in trial_planes.iter().enumerate() {
                            ui.selectable_value(&mut self.trial_plane, i, n);
                        }
                    })
                    .response
                    .labelled_by(l.id);
                rich::tip(r, &stick_tip);
                ui.end_row();
            }
        });
        if PLANES[planes] != self.state.planes {
            self.state.planes = PLANES[planes];
            self.handled();
            self.log = jeffcott::new_log(self.state.planes, &self.system);
            self.balance_status.clear();
        }
        let bv = jeffcott::balancing(&self.log);
        let tips = [
            self.tip("read"),
            self.tip("stick"),
            self.tip("correct"),
            self.tip("again"),
        ];
        let mut pressed = None;
        ui.horizontal_wrapped(|ui| {
            for (i, (name, tip)) in ["Read it", "Stick it on", "Put the correction on", "Start over"]
                .iter()
                .zip(&tips)
                .enumerate()
            {
                let enabled = i != 2 || bv.add.is_some();
                let r = ui.add_enabled(enabled, egui::Button::new(*name));
                if rich::tip(r, tip).clicked() {
                    pressed = Some(i);
                }
            }
        });
        match pressed {
            Some(0) => self.read_balance(),
            Some(1) => self.stick_weight(),
            Some(2) => self.put_correction(),
            Some(3) => self.start_over(),
            _ => {}
        }
        let bv = jeffcott::balancing(&self.log);
        if !bv.rows.is_empty() {
            egui::Grid::new("balance runs")
                .num_columns(4)
                .striped(true)
                .show(ui, |ui| {
                    for head in ["Run", "Weights", "Speed", "Reading"] {
                        ui.strong(head);
                    }
                    ui.end_row();
                    for r in &bv.rows {
                        for cell in [&r.label, &r.weights, &r.rpm, &r.readings] {
                            ui.label(cell.as_str());
                        }
                        ui.end_row();
                    }
                });
        }
        if !self.balance_status.is_empty() {
            rich::label(ui, &self.balance_status.clone(), true);
        }
        let note = if bv.correction.is_empty() {
            bv.influence
        } else {
            format!("{} {}", bv.influence, bv.correction)
        };
        rich::label(ui, &note, true);
    }
}

impl Default for JeffcottPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for JeffcottPage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, on: bool) {
        self.running = on;
        let t = self.live.t();
        self.scrub = (!on && t > 0.0).then_some(t);
    }

    fn reset(&mut self) {
        // from rest again, held there until started; the points kept
        let (sweeps, rings) = (self.live.sweeps.clone(), self.live.rings.clone());
        self.running = false;
        self.start();
        self.live.sweeps.splice(0..0, sweeps);
        self.live.rings.splice(0..0, rings);
    }

    fn started(&self) -> bool {
        self.live.t() > 0.0
    }

    fn has_defaults(&self) -> bool {
        true
    }

    fn defaults(&mut self) {
        let setup = self.opening.clone(); // the tab too, as the Python's load_setup sets it
        self.error = None;
        self.apply(&setup);
        self.running = false;
        self.trial_box.unpick();
    }

    fn can_pluck(&self) -> bool {
        true
    }

    /// The disk pushed aside by a hand, held while P is down.
    fn pluck_hold(&mut self) {
        self.hand(vec![RotorDid::Pushed(0.2, 0.0)]);
        self.running = true; // a push shows only while it runs
    }

    fn pluck_release(&mut self) {
        self.hand(vec![RotorDid::LetGo]);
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

    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<JeffcottTrial>()
            .expect("the Jeffcott rotor's setup is its state");
        self.apply_trial(t);
    }

    fn step(&mut self, seconds: f64) {
        self.run_for(seconds);
    }

    fn sim_clock(&self) -> Option<(f64, f64)> {
        Some((self.live.t(), PLAYBACK[self.state.playback]))
    }

    fn set_speed(&mut self, speed: f64) -> bool {
        let Some(i) = crate::timing::speed_index(&PLAYBACK, speed) else {
            return false;
        };
        self.state.playback = i;
        true
    }

    fn frame(&mut self, dt: f64) {
        if !self.running {
            return;
        }
        let wanted = dt * PLAYBACK[self.state.playback];
        let duration = wanted.min(self.budget.allows(wanted));
        let (began, before) = (Instant::now(), self.live.t());
        let r = crate::timing::stepping(|| self.live.advance(duration));
        self.report(r);
        let ran = self.live.t() - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.after_run(false);
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        egui::Panel::left("jeffcott controls")
            .resizable(true)
            .default_size(255.0)
            .size_range(220.0..=380.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        egui::Panel::right("jeffcott tabs")
            .resizable(true)
            .default_size(420.0)
            .size_range(320.0..=640.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.tabs(ui, &paint));
            });
        egui::CentralPanel::default().show(ui, |ui| self.center(ui, &paint));
    }
}
