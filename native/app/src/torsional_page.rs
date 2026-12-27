//! Torsional vibration, ported (#689 item 14, port step 3): a drive train run up, held at a speed, twisted by hand
//! and changed as it runs, as `gui/torsional.py` is. It is stepped as it runs (`vib_models::live_train`, the
//! Newton kernel's train); what each panel shows is `vib_models::torsional_views`' (golden-checked against the
//! Python), and this binds the controls to the state (`TorsionalState`) and draws.
//!
//! Left: the train (a preset; its motor, a drive set to a speed or a motor on the line; the disk or shaft picked,
//! its two boxes, add and remove; the excitation's order and its amplitude), then the Things to try
//! (`native/data/torsional_page.json`, the Python's). Center: the train turning (`torsional_drawn::TrainDrawn`:
//! press a disk or shaft to pick it, drag a disk to twist it) beside the picked disk cut free (`plane_body`, its
//! torques as arcs), the run's speed and clock, the picked shaft's torque against time (each millisecond's band,
//! each change marked), and what it's doing now. Right: Criticals (the interference diagram built from the run,
//! with the theory and the steady response asked for), Modes (the shapes, Holzer's walk by hand) and the Theory.
//!
//! J, k, damping and the order's amplitude change it as it runs (each disk's angular momentum kept); the drive's
//! speed ramps there; a disk added or removed, another preset or another kind of motor starts it again.
//!
//! Working on it: `tests/torsional_page.rs` runs it headless (a trial, a live change, a twist by hand, the points
//! landing, Holzer's walk, add and remove, the tabs, every control named).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32, Stroke};
use egui_plot::{HLine, LineStyle, MarkerShape, PlotPoints, Polygon, VLine};
use serde_json::Value;
use vib_models::free_body::ArrowScale;
use vib_models::live_train::LiveTrain;
use vib_models::plot::Curve;
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, number};
use vib_models::torsional::{Disc, DriveTrain, Excitation, Link, Mesh, Shaft, modes};
use vib_models::torsional_startup::MotorKind;
use vib_models::torsional_views::{
    self as view, HolzerLog, MARGIN, MOTOR_KINDS, PLAYBACK, PRESET_NAMES, Steady, TAB_CRITICALS, TAB_MODES, TABS,
    TorsionalState, motor_name, picked_disc, picked_link, preset_train,
};

use crate::data::ThemeData;
use crate::look::color;
use crate::page::Page;
use crate::plane_body::{self, plane_free_body};
use crate::plots::{self, dots, line, still};
use crate::present;
use crate::rich;
use crate::sdof_page::speed_text;
use crate::torsional_drawn::{TrainDid, TrainDrawn, TrainPaint};
use crate::trials::{Ask, Run, TrialBox};

pub const DATA: &str = include_str!("../../data/torsional_page.json");
const STEP: f64 = 0.02; // s: a test's step's slice (the Python page's `STEP`)
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const STRIP_SECONDS: f64 = 5.0;
const TEXT_EVERY: usize = 6; // frames between the readout's and the points' rewrites
const RESPONSE_SPEEDS: usize = 240; // the steady response's speeds
const HOLZER_TOP: f64 = 1.3; // the Holzer curve runs to this times the highest mode it shows
const SIZES_EVERY: f64 = 0.2; // s between rewrites of the free-body diagram's sizes
const READOUT_PX: f32 = 54.0;
const CAPACITY: usize = 60_000; // rows: a minute at a row a millisecond
const TRIALS_TIP: &str = "<p>Setups to come back to, each showing one idea from the notes. Once you've handled \
the train, some ask you to predict what you'll see first.</p>";
const THEORY: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run \
bar, or F1.</p>";
const CLEAR_TIP: &str = "<p>Forget the measured points.</p>";
const RESET_TIP: &str = "<p>Start the train again from rest, held until started; your points are kept.</p>";
const NO_WALK: &str = "Walk the train at a frequency: what's left over past the last disk is zero at a natural \
frequency.";

/// A drive train from the exported JSON (`core/plain.py`'s form of `DriveTrain`).
pub fn train_from(v: &Value) -> DriveTrain {
    let f = |v: &Value| v.as_f64().unwrap_or(0.0);
    let s = |v: &Value| v.as_str().unwrap_or_default().to_string();
    let discs = v["discs"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|d| Disc::new(&s(&d["name"]), f(&d["inertia"]), f(&d["damping"])))
                .collect()
        })
        .unwrap_or_default();
    let links = v["links"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|l| {
                    if l.get("teeth_in").is_some() {
                        Link::Mesh(Mesh {
                            teeth_in: l["teeth_in"].as_u64().unwrap_or(1) as u32,
                            teeth_out: l["teeth_out"].as_u64().unwrap_or(1) as u32,
                            base_radius: f(&l["base_radius"]),
                            stiffness: f(&l["stiffness"]),
                            damping: f(&l["damping"]),
                            error: f(&l["error"]),
                            name: s(&l["name"]),
                        })
                    } else {
                        Link::Shaft(Shaft::new(f(&l["stiffness"]), f(&l["damping"]), &s(&l["name"])))
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    let excitation = v["excitation"].as_object().map(|e| Excitation {
        disc: e["disc"].as_u64().unwrap_or(0) as usize,
        harmonics: e["harmonics"]
            .as_array()
            .map(|a| a.iter().map(|h| (f(&h[0]), f(&h[1]))).collect())
            .unwrap_or_default(),
        name: s(&e["name"]),
    });
    DriveTrain::new(discs, links, excitation).expect("an exported train is a train")
}

/// A trial from the exported JSON (`core/plain.py`'s form of `TorsionalTrial`).
pub fn trial(v: &Value) -> TorsionalState {
    let d = TorsionalState::default();
    let u = |k: &str, dv: usize| v[k].as_u64().map_or(dv, |n| n as usize);
    TorsionalState {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        preset: v["preset"].as_str().unwrap_or(&d.preset).into(),
        train: (!v["train"].is_null()).then(|| train_from(&v["train"])),
        motor: v["motor"].as_str().and_then(MotorKind::from_name).unwrap_or(d.motor),
        rpm: v["rpm"].as_f64().unwrap_or(d.rpm),
        element: u("element", d.element),
        harmonic: u("harmonic", d.harmonic),
        playback: u("playback", d.playback),
        tab: u("tab", d.tab),
        theory: v["theory"].as_bool().unwrap_or(d.theory),
    }
}

/// A dense pair of curves as each pixel column's lowest low and highest high, in turn: drawn as a line, egui_plot
/// fills each column (its band), so the strip shades between them as the Python's fill does.
fn band(t: &[f64], high: &[f64], low: &[f64], x0: f64, x1: f64, columns: usize) -> Curve {
    if t.is_empty() || x1 <= x0 {
        return Curve::new(vec![], vec![]);
    }
    let per = columns.max(1) as f64 / (x1 - x0);
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    let mut i = 0;
    while i < t.len() {
        let bin = ((t[i] - x0) * per).floor();
        let (mut lo, mut hi, mut j) = (low[i], high[i], i);
        while j < t.len() && ((t[j] - x0) * per).floor() == bin {
            lo = lo.min(low[j]);
            hi = hi.max(high[j]);
            j += 1;
        }
        let x = x0 + (bin + 0.5) / per;
        xs.extend([x, x]);
        ys.extend([lo, hi]);
        i = j;
    }
    Curve::new(xs, ys)
}

/// A number box named `label` in a form's grid: whether it changed.
#[allow(clippy::too_many_arguments)]
fn number_box(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f64,
    range: (f64, f64),
    digits: usize,
    suffix: &str,
    tip: &str,
) -> bool {
    let l = ui.label(label);
    let speed = value.abs().max(range.0.abs().max(1e-3)) * 0.005;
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
    rich::tip(l, tip);
    rich::tip(r, tip);
    ui.end_row();
    changed
}

/// A combo box of `items` by index, named `label`, in a form's grid: whether it changed.
fn combo(ui: &mut egui::Ui, label: &str, value: &mut usize, items: &[String], tip: &str) -> bool {
    let l = ui.label(label);
    let before = *value;
    let r = egui::ComboBox::from_id_salt(label)
        .selected_text(items.get(before).cloned().unwrap_or_default())
        .show_ui(ui, |ui| {
            for (i, it) in items.iter().enumerate() {
                ui.selectable_value(value, i, it);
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

/// What a control's change does (`_on_field`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    Preset, // another train: its own, the first link picked, started again
    Motor,  // another kind of motor: started again
    Speed,  // the drive's speed: it ramps there
}

pub struct TorsionalPage {
    pub live: LiveTrain,
    pub train: DriveTrain,     // the train as the boxes have it (a refused change leaves the run's)
    pub state: TorsionalState, // the controls' values: what Defaults and a practice spec read
    pub trials: Vec<TorsionalState>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub drawn: TrainDrawn,
    pub holzer_log: HolzerLog,
    pub holzer_hz: f64,
    pub holzer_curve: bool,
    pub scrub: Option<f64>,
    twist: ArrowScale,
    arcs: ArrowScale,
    response: Option<(DriveTrain, f64, f64, Vec<f64>, Steady)>, // (train, load, set rpm, speeds, steady)
    sizes: Vec<String>,
    sizes_at: f64,
    readout: String,
    frames: usize,
    handled_at: Option<f64>,
    budget: Budget,
}

impl TorsionalPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/torsional_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<TorsionalState> = list.iter().map(trial).collect();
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
        let first = TorsionalState {
            name: String::new(),
            note: String::new(),
            ..trials[0].clone()
        };
        let train = first.drive_train();
        let mut page = Self {
            live: LiveTrain::new(
                train.clone(),
                first.drive_motor(),
                first.load(),
                Some(first.rpm),
                CAPACITY,
            ),
            train,
            state: first,
            trials,
            trial_box,
            tips,
            running: false,
            drawn: TrainDrawn::default(),
            holzer_log: HolzerLog::default(),
            holzer_hz: 40.0,
            holzer_curve: false,
            scrub: None,
            twist: view::twist_scale(),
            arcs: ArrowScale::new(1.0),
            response: None,
            sizes: Vec::new(),
            sizes_at: f64::NEG_INFINITY,
            readout: String::new(),
            frames: 0,
            handled_at: None,
            budget: Budget::default(),
        };
        page.start();
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    /// The shaft the strip and the Criticals show.
    pub fn link(&self) -> usize {
        picked_link(&self.train, self.state.element)
    }

    /// The disk cut free.
    pub fn disc(&self) -> usize {
        picked_disc(self.state.element)
    }

    /// The state with its train: none if it's the preset's own (`practice_state`).
    fn sync_train(&mut self) {
        self.state.train = (self.train != preset_train(&self.state.preset)).then(|| self.train.clone());
    }

    /// From rest as the controls say, running if it was, held there if not (`_start`).
    pub fn start(&mut self) {
        self.sync_train();
        let s = &self.state;
        self.live
            .start(self.train.clone(), s.drive_motor(), s.load(), Some(s.rpm));
        self.drawn.set_train(&self.train, s.element);
        self.twist.reset();
        self.arcs.reset();
        self.response = None;
        self.sizes_at = f64::NEG_INFINITY;
        self.budget.forget();
        self.scrub = None;
        self.readout = view::readout(&self.live, self.link());
    }

    /// A setup: the train as it says, started and running (`apply_trial`).
    pub fn apply_trial(&mut self, t: &TorsionalState) {
        self.state = TorsionalState {
            name: String::new(),
            note: String::new(),
            ..t.clone()
        };
        self.train = t.drive_train();
        self.state.element = self.state.element.min(2 * self.train.n() - 2);
        self.handled_at = None;
        self.start();
        self.running = true;
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t());
        }
    }

    /// Whether the reader has handled the train (a change, a twist).
    pub fn handled_yet(&self) -> bool {
        self.handled_at.is_some()
    }

    /// What a field's change does (`_on_field`).
    pub fn changed(&mut self, what: Field) {
        self.handled();
        match what {
            Field::Speed => self.live.set_speed(self.state.rpm),
            Field::Preset => {
                self.train = preset_train(&self.state.preset);
                self.state.element = 1;
                self.state.harmonic = 0;
                self.start();
            }
            Field::Motor => self.start(),
        }
    }

    /// A change as it runs; a new shape starts again (`_set_train`).
    pub fn set_train(&mut self, train: DriveTrain) {
        if train == self.train {
            return;
        }
        self.handled();
        self.train = train;
        self.sync_train();
        if !self.live.set_train(self.train.clone()) {
            self.start();
            return;
        }
        self.readout = view::readout(&self.live, self.link());
    }

    /// The picked element's box `which` set to `shown`, in its units (`_edit`).
    pub fn edit(&mut self, which: usize, shown: f64) {
        if let Ok(t) = view::edited(&self.train, self.state.element, which, shown) {
            self.set_train(t);
        }
    }

    /// The picked order's amplitude (`_on_amplitude`).
    pub fn set_amplitude(&mut self, amplitude: f64) {
        if self.train.excitation.is_some() {
            let t = view::with_amplitude(&self.train, self.state.harmonic, amplitude);
            self.set_train(t);
        }
    }

    pub fn pick(&mut self, element: usize) {
        self.state.element = element.min(2 * self.train.n() - 2);
        self.drawn.element = self.state.element;
        self.arcs.reset();
        self.sizes_at = f64::NEG_INFINITY;
    }

    pub fn add_disc(&mut self) {
        let i = self.state.element / 2;
        self.handled();
        self.train = self.train.inserted(i);
        self.state.element = 2 * (i + 1);
        self.state.harmonic = 0;
        self.start();
    }

    pub fn remove_disc(&mut self) {
        let i = self.state.element / 2;
        if !view::can_remove(&self.train, i) {
            return;
        }
        let Ok(t) = self.train.removed(i) else {
            return;
        };
        self.handled();
        self.train = t;
        self.state.element = (2 * i).saturating_sub(2);
        self.state.harmonic = 0;
        self.start();
    }

    /// The hand on disk `disc`, dragged `drag` up (drawing units) (`_on_twisted`).
    pub fn twist(&mut self, disc: usize, drag: f64) {
        self.handled();
        let torque = view::hand_torque(self.live.motor().breakdown, drag);
        self.live.hand(disc, torque);
        self.scrub = None;
    }

    pub fn let_go(&mut self) {
        let disc = self.live.sim.hand_disc;
        self.live.hand(disc, 0.0);
    }

    pub fn clear_points(&mut self) {
        self.live.tracker.clear();
    }

    /// Holzer's walk at the frequency in the box.
    pub fn walk(&mut self) {
        self.holzer_log.walk(&self.train, self.holzer_hz);
    }

    fn after_step(&mut self) {
        if let Some(at) = self.handled_at
            && self.live.t() - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    /// Run on by `duration` s of simulated time at once (tests and the parity check), in the Python's slices.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.live.t() + duration;
        while self.live.t() < end - 1e-9 {
            self.live.advance((end - self.live.t()).min(STEP) + 1e-12);
        }
        self.after_step();
        self.readout = view::readout(&self.live, self.link());
        self.sizes_at = f64::NEG_INFINITY;
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let mut roles: HashMap<String, Color32> = [
            "force",
            "structure",
            "grey",
            "muted",
            "strong",
            "faint",
            "background",
            "energy.added",
            "energy.dissipated",
            "energy.friction",
        ]
        .into_iter()
        .map(String::from)
        .chain((0..8).map(|i| format!("mass.{i}")))
        .chain((0..8).map(|i| format!("mode.{i}")))
        .filter_map(|r| Some((r.clone(), color(theme.role(&r)?)?)))
        .collect();
        if let Some([r, g, b, a]) = theme.rgba("band_shade") {
            roles.insert("band".into(), Color32::from_rgba_unmultiplied(r, g, b, a));
        }
        move |name: &str| {
            roles
                .get(name)
                .copied()
                .unwrap_or(if dark { Color32::LIGHT_GRAY } else { Color32::DARK_GRAY })
        }
    }

    // ------------------------------------------------------------- the left: the controls

    fn controls(&mut self, ui: &mut egui::Ui) {
        let tips: HashMap<&str, String> = [
            "preset",
            "motor",
            "speed",
            "element",
            "add",
            "remove",
            "order",
            "amplitude",
        ]
        .into_iter()
        .map(|k| (k, self.tip(k)))
        .collect();
        let mut what = None;
        let mut edit = None;
        let mut amplitude = None;
        let mut picked = None;
        ui.strong("Drive train");
        let presets: Vec<String> = PRESET_NAMES.iter().map(|s| s.to_string()).collect();
        let motors: Vec<String> = MOTOR_KINDS.iter().map(|k| motor_name(*k).to_string()).collect();
        let elements = view::element_names(&self.train);
        let orders = view::order_names(&self.train);
        let (box_a, box_b) = view::element_boxes(&self.train, self.state.element);
        egui::Grid::new("torsional train").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            let mut p = PRESET_NAMES.iter().position(|n| *n == s.preset).unwrap_or(0);
            if combo(ui, "Train:", &mut p, &presets, &tips["preset"]) {
                s.preset = PRESET_NAMES[p].into();
                what = Some(Field::Preset);
            }
            let mut m = MOTOR_KINDS.iter().position(|k| *k == s.motor).unwrap_or(0);
            if combo(ui, "Motor:", &mut m, &motors, &tips["motor"]) {
                s.motor = MOTOR_KINDS[m];
                what = Some(Field::Motor);
            }
            if s.motor == MotorKind::Drive
                && number_box(ui, "Speed:", &mut s.rpm, (0.0, 6000.0), 0, " rpm", &tips["speed"])
            {
                what = what.or(Some(Field::Speed));
            }
            let mut e = s.element;
            if combo(ui, "Picked:", &mut e, &elements, &tips["element"]) {
                picked = Some(e);
            }
            for (which, b) in [(0, &box_a), (1, &box_b)] {
                let mut shown = b.value;
                let tip = self.tips.get(b.tip).cloned().unwrap_or_default();
                if number_box(ui, b.label, &mut shown, (b.low, b.high), b.decimals, b.unit, &tip) {
                    edit = Some((which, shown));
                }
            }
        });
        let disc = self.state.element.is_multiple_of(2);
        let mut add = false;
        let mut remove = false;
        ui.horizontal_wrapped(|ui| {
            let r = ui.add_enabled(disc && view::can_add(&self.train), egui::Button::new("Add a disk"));
            add = r.clicked();
            rich::tip(r, &tips["add"]);
            let can = disc && view::can_remove(&self.train, self.state.element / 2);
            let r = ui.add_enabled(can, egui::Button::new("Remove it"));
            remove = r.clicked();
            rich::tip(r, &tips["remove"]);
        });
        if let Some(exc) = &self.train.excitation
            && !orders.is_empty()
        {
            let k = self.state.harmonic.min(orders.len() - 1);
            let mut a = exc.harmonics[k].1;
            egui::Grid::new("torsional order").num_columns(2).show(ui, |ui| {
                combo(ui, "Order:", &mut self.state.harmonic, &orders, &tips["order"]);
                if number_box(ui, "Amplitude:", &mut a, (0.0, 1e6), 1, " N·m", &tips["amplitude"]) {
                    amplitude = Some(a);
                }
            });
        }
        let ms: Vec<f64> = modes(&self.train)
            .iter()
            .map(|m| m.freq_hz)
            .filter(|f| *f > 1e-6)
            .collect();
        let text: Vec<String> = ms.iter().take(4).map(|f| format!("{} Hz", number(*f, 4))).collect();
        rich::label(
            ui,
            &format!("Modes: {}{}.", text.join(", "), if ms.len() > 4 { ", …" } else { "" }),
            true,
        );
        if let Some(w) = what {
            self.changed(w);
        }
        if let Some(e) = picked {
            self.pick(e);
        }
        if let Some((which, shown)) = edit {
            self.edit(which, shown);
        }
        if let Some(a) = amplitude {
            self.set_amplitude(a);
        }
        if add {
            self.add_disc();
        }
        if remove {
            self.remove_disc();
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

    /// The record's row at the scrub, if paused back in it.
    fn scrubbed_row(&self) -> Option<(f64, Vec<f64>)> {
        let t = self.scrub.filter(|t| *t < self.live.t() - 1e-9)?;
        let r = &self.live.record;
        let i = r.t.partition_point(|v| *v < t).min(r.len().checked_sub(1)?);
        Some((t, r.row(i).to_vec()))
    }

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let parts = (ui.available_height() - READOUT_PX - 40.0).max(300.0) / 5.0;
        let body_h = (3.0 * parts).clamp(200.0, 400.0);
        let scrubbed = self.scrubbed_row();
        // the train three fifths, the disk cut free two, as the Python's stretch factors
        let w = ui.available_width();
        let row = scrubbed.as_ref().map(|s| s.1.as_slice());
        let did = ui
            .horizontal(|ui| {
                let did = ui
                    .allocate_ui(egui::vec2(0.6 * w - 4.0, body_h), |ui| {
                        self.train_view(ui, body_h, row, paint)
                    })
                    .inner;
                ui.allocate_ui(egui::vec2(0.4 * w - 4.0, body_h), |ui| {
                    self.forces(ui, body_h, row, paint)
                });
                did
            })
            .inner;
        for d in did {
            match d {
                TrainDid::Picked(e) => self.pick(e),
                TrainDid::Twisted(disc, drag) => self.twist(disc, drag),
                TrainDid::LetGo => self.let_go(),
            }
        }
        ui.horizontal_wrapped(|ui| {
            ui.label("Speed:");
            let before = self.state.playback;
            let speed = egui::ComboBox::from_id_salt("speed")
                .selected_text(speed_text(PLAYBACK[before]))
                .show_ui(ui, |ui| {
                    for (i, s) in PLAYBACK.iter().enumerate() {
                        ui.selectable_value(&mut self.state.playback, i, speed_text(*s));
                    }
                })
                .response
                .on_hover_text("Simulated seconds per second.");
            speed.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Speed"));
            let clock = match &scrubbed {
                Some((s, _)) => format!("t = {} s (paused at {} s)", number(*s, 4), number(self.live.t(), 4)),
                None => format!("t = {} s", number(self.live.t(), 4)),
            };
            ui.label(clock);
            let r = ui.button("Reset");
            if r.clicked() {
                self.reset_run();
            }
            rich::tip(r, RESET_TIP);
        });
        let strip_h = (ui.available_height() - READOUT_PX).max(100.0);
        self.strip(ui, strip_h, paint);
        if self.frames.is_multiple_of(TEXT_EVERY) || !self.running {
            self.readout = view::readout(&self.live, self.link());
        }
        rich::label(ui, &self.readout, false);
    }

    fn train_view(
        &mut self,
        ui: &mut egui::Ui,
        h: f32,
        row: Option<&[f64]>,
        paint: &dyn Fn(&str) -> Color32,
    ) -> Vec<TrainDid> {
        let d = view::drawing(&self.live, Some(&mut self.twist), row);
        let tp = TrainPaint {
            structure: paint("structure"),
            strong: paint("strong"),
            force: paint("force"),
            mass: paint("mass.0"),
            muted: paint("muted"),
            fill: paint,
        };
        self.drawn.ui(ui, h, &d, &tp)
    }

    fn forces(&mut self, ui: &mut egui::Ui, h: f32, row: Option<&[f64]>, paint: &dyn Fn(&str) -> Color32) {
        let disc = self.disc().min(self.train.n() - 1);
        let fb = view::free_body(&self.live, disc, Some(&mut self.arcs), row);
        let t = self.live.t();
        if t - self.sizes_at >= SIZES_EVERY || self.sizes.len() != plane_body::rows(&fb).len() || t < self.sizes_at {
            self.sizes = plane_body::sizes(&fb);
            self.sizes_at = t;
        }
        let tip = self.tip("forces");
        plane_free_body(ui, h, &fb, &self.sizes, "The torques on the picked disk", &tip, paint);
    }

    /// The picked shaft's torque as it runs: each millisecond's band and the line through its middle, each change
    /// marked (`_draw_strip`).
    fn strip(&mut self, ui: &mut egui::Ui, h: f32, paint: &dyn Fn(&str) -> Color32) {
        let sv = view::strip(&self.live, self.link(), STRIP_SECONDS);
        let end = sv.t.last().copied().unwrap_or(0.0).max(STRIP_SECONDS);
        let x0 = end - STRIP_SECONDS;
        let columns = ui.available_width().max(1.0) as usize;
        let shade = band(&sv.t, &sv.high, &sv.low, x0, end, columns);
        let middle: Vec<f64> = sv.high.iter().zip(&sv.low).map(|(a, b)| 0.5 * (a + b)).collect();
        let k = sv.t.len().div_ceil(2500).max(1);
        let mid = Curve::new(
            sv.t.iter().step_by(k).copied().collect(),
            middle.iter().step_by(k).copied().collect(),
        );
        let lo = sv.low.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = sv.high.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let c = paint("mass.0");
        let fill = Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 70);
        let scrub_at = self.scrub;
        let lin = (false, false);
        let response = still(ui, "strip", h, "Time (s)", "Torque (N·m)").show(ui, |p| {
            p.set_plot_bounds_x(x0..=end);
            if lo.is_finite() && hi.is_finite() {
                // flat (at rest), ±0.5 about it, as pyqtgraph ranges a flat curve
                let pad = if hi - lo > 1e-12 { 0.05 * (hi - lo) } else { 0.5 };
                p.set_plot_bounds_y((lo - pad)..=(hi + pad));
            }
            for m in &sv.marks {
                p.vline(
                    VLine::new("", *m)
                        .color(paint("faint"))
                        .style(LineStyle::Dashed { length: 5.0 }),
                );
            }
            p.line(line("", &shade, fill, 1.0, lin));
            p.line(line("", &mid, c, 1.5, lin).allow_band(false));
            if let Some(s) = scrub_at {
                p.vline(VLine::new("", s).color(paint("strong")).width(1.5));
            }
            (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
        });
        if let Some(s) = scrub_at {
            plots::scrub_diamond(ui, &response.transform, s, paint("strong"));
        }
        plots::named(&response.response, "The picked shaft's torque");
        rich::tip(response.response.clone(), &self.tip("strip_plot"));
        let (pointer, pressed) = response.inner;
        if pressed
            && !self.running
            && let Some(at) = pointer
            && let Some(first) = self.live.record.t.first()
        {
            self.scrub = Some(at.x.clamp(first.max(x0), self.live.t()));
        }
    }

    /// From rest again, held there until started; the points kept (`reset`).
    fn reset_run(&mut self) {
        self.running = false;
        let points = self.live.tracker.points.clone();
        self.start();
        self.live.tracker.points.extend(points);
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
            TAB_CRITICALS => self.criticals_tab(ui, paint),
            TAB_MODES => self.modes_tab(ui, paint),
            _ => {
                rich::label(ui, THEORY, false);
            }
        }
    }

    /// The steady response at RESPONSE_SPEEDS speeds, worked out again when the train, the load or the drive's
    /// speed changes (`_draw_response`'s key).
    fn steady(&mut self) -> (Vec<f64>, Steady) {
        let sim = &self.live.sim;
        let key = (self.train.clone(), sim.load, (sim.set_rpm() * 1e3).round() / 1e3);
        let fresh = match &self.response {
            Some((t, l, r, ..)) => (t, *l, *r) != (&key.0, key.1, key.2),
            None => true,
        };
        if fresh {
            let top = self.state.top_rpm();
            let rpm = vib_models::transient::linspace(top / RESPONSE_SPEEDS as f64, top, RESPONSE_SPEEDS);
            let steady = view::steady_response(sim, &rpm);
            self.response = Some((key.0, key.1, key.2, rpm, steady));
        }
        let (.., rpm, steady) = self.response.as_ref().expect("just made");
        (rpm.clone(), steady.clone())
    }

    fn criticals_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        ui.horizontal_wrapped(|ui| {
            let r = ui.checkbox(&mut self.state.theory, "Show the theory");
            rich::tip(r, &self.tip("theory"));
            let r = ui.button("Clear points");
            rich::tip(r.clone(), CLEAR_TIP);
            if r.clicked() {
                self.clear_points();
            }
        });
        let link = self.link();
        let top = self.state.top_rpm();
        let running = self.state.running_rpm();
        let cv = view::criticals(&self.live, link, top, self.state.theory);
        let now = self.live.sim.rpm();
        let biggest = cv
            .traces
            .iter()
            .flat_map(|t| t.swing.iter().copied())
            .fold(0.0f64, f64::max);
        let lin = (false, false);
        let room = (ui.available_height() - 50.0).max(320.0);
        let band = paint("band");
        let response = still(ui, "interference", 0.6 * room, "Motor speed (rpm)", "Frequency (Hz)")
            .x_unprefixed()
            .legend_top_left()
            .show(ui, |p| {
                p.set_plot_bounds_x((-0.02 * top)..=(1.02 * top));
                p.set_plot_bounds_y((-0.02 * cv.top_hz)..=(1.02 * cv.top_hz));
                let (a, b) = (running * (1.0 - MARGIN / 100.0), running * (1.0 + MARGIN / 100.0));
                let pts = vec![
                    [a, -cv.top_hz],
                    [b, -cv.top_hz],
                    [b, 2.0 * cv.top_hz],
                    [a, 2.0 * cv.top_hz],
                ];
                p.polygon(
                    Polygon::new("", PlotPoints::from(pts))
                        .fill_color(band)
                        .stroke(Stroke::NONE),
                );
                if let Some(th) = &cv.theory {
                    for (j, hz) in th.modes_hz.iter().enumerate() {
                        if *hz > 0.0 && *hz <= cv.top_hz {
                            p.hline(HLine::new("", *hz).color(paint(&format!("mode.{}", j % 8))).width(1.5));
                        }
                    }
                    for (_, order) in &th.lines {
                        let c = Curve::new(vec![0.0, top], vec![0.0, order * top / 60.0]);
                        p.line(line("", &c, paint("muted"), 1.0, lin).style(LineStyle::Dashed { length: 6.0 }));
                    }
                    let at: Vec<&(f64, f64, String)> = th.crossings.iter().filter(|c| c.1 <= cv.top_hz).collect();
                    let cross = Curve::new(at.iter().map(|c| c.0).collect(), at.iter().map(|c| c.1).collect());
                    p.points(
                        dots("", &cross, paint("strong"), 5.0, false, lin)
                            .shape(MarkerShape::Cross)
                            .filled(false),
                    );
                }
                p.vline(
                    VLine::new("", now)
                        .color(paint("strong"))
                        .style(LineStyle::Dotted { spacing: 3.0 }),
                );
                // each point sized by its swing, in a few sizes: a series a size
                for (k, tr) in cv.traces.iter().enumerate() {
                    let color = paint(&format!("mass.{}", k % 8));
                    let mut by_size: Vec<(Vec<f64>, Vec<f64>)> = vec![(vec![], vec![]); 6];
                    for ((r, hz), s) in tr.rpm.iter().zip(&tr.hz).zip(&tr.swing) {
                        let share = if biggest > 0.0 { (s / biggest).sqrt() } else { 0.0 };
                        let b = ((share * 5.0).round() as usize).min(5);
                        by_size[b].0.push(*r);
                        by_size[b].1.push(*hz);
                    }
                    let mut named = false;
                    for (b, (x, y)) in by_size.into_iter().enumerate() {
                        if x.is_empty() {
                            continue;
                        }
                        let radius = 0.5 * (2.0 + 9.0 * b as f32 / 5.0);
                        p.points(dots(&tr.label, &Curve::new(x, y), color, radius, true, lin));
                        named = true;
                    }
                    if !named {
                        p.points(dots(&tr.label, &Curve::new(vec![], vec![]), color, 3.0, true, lin));
                    }
                }
            });
        plots::named(&response.response, "The interference diagram");
        rich::tip(response.response, &self.tip("interference_plot"));

        let steady = self.state.theory.then(|| self.steady());
        let rv = view::response(&self.live, link, steady.as_ref().map(|(r, s)| (r.as_slice(), s)));
        let logs = (false, true);
        let response = still(ui, "response", 0.4 * room, "Motor speed (rpm)", "Swing (N·m)")
            .logs(false, true)
            .show(ui, |p| {
                for (k, tr) in rv.traces.iter().enumerate() {
                    let color = paint(&format!("mass.{}", k % 8));
                    if let Some(y) = rv.theory.get(k) {
                        let (x, y): (Vec<f64>, Vec<f64>) = rv
                            .rpm
                            .iter()
                            .zip(y)
                            .filter(|(_, v)| **v > 0.0)
                            .map(|(a, b)| (*a, *b))
                            .unzip();
                        if !x.is_empty() {
                            p.line(line("", &Curve::new(x, y), color, 1.5, logs));
                        }
                    }
                    let (x, y): (Vec<f64>, Vec<f64>) = tr
                        .rpm
                        .iter()
                        .zip(&tr.swing)
                        .filter(|(_, v)| **v > 0.0)
                        .map(|(a, b)| (*a, *b))
                        .unzip();
                    if !x.is_empty() {
                        p.points(dots("", &Curve::new(x, y), color, 2.5, true, logs));
                    }
                }
            });
        plots::named(&response.response, "The picked shaft's swing against speed");
        rich::tip(response.response, &self.tip("response_plot"));
        let n: usize = cv.traces.iter().map(|t| t.rpm.len()).sum();
        let name = self.train.links[link].name().to_lowercase();
        rich::label(
            ui,
            &format!(
                "{n} point{} measured in the {name}: run up, coast down or dwell to add more. Each point is an \
                 order's swing where it ran.",
                if n != 1 { "s" } else { "" }
            ),
            true,
        );
    }

    fn modes_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let shapes = view::mode_shapes(&self.train);
        let x: Vec<f64> = (1..=self.train.n()).map(|i| i as f64).collect();
        let meshes = !self.train.meshes().is_empty();
        let shown: Vec<_> = shapes.iter().filter(|s| s.hz > 1e-6).take(6).collect();
        let lin = (false, false);
        let room = (ui.available_height() - 110.0).max(300.0);
        // ticked at each disk, as the Python's tick spacing of 1 (a tick at 0 named nothing)
        let ticks: Vec<String> = (0..=self.train.n())
            .map(|i| if i == 0 { String::new() } else { i.to_string() })
            .collect();
        let response = still(ui, "shapes", 0.5 * room, "Disk", "Swing (referred)")
            .x_names(&ticks)
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(0.8..=(self.train.n() as f64 + 0.2));
                p.hline(HLine::new("", 0.0).color(paint("muted")).width(1.0));
                for (j, ms) in shown.iter().enumerate() {
                    let c = Curve::new(x.clone(), ms.shape.clone());
                    let color = paint(&format!("mode.{}", j % 8));
                    let name = format!("{} Hz", number(ms.hz, 4));
                    p.line(line(&name, &c, color, 2.0, lin));
                    p.points(dots(&name, &c, color, 3.0, true, lin));
                }
            });
        plots::named(&response.response, "The mode shapes");
        rich::tip(response.response, &self.tip("shapes_plot"));
        let lines: Vec<String> = shown
            .iter()
            .map(|ms| {
                let rigid = match ms.rigid_hz {
                    Some(r) => format!(", {} Hz with the gears rigid", number(r, 4)),
                    None if meshes => ", gone with the gears rigid".into(),
                    None => String::new(),
                };
                format!("{} Hz, ζ = {}{rigid}", number(ms.hz, 4), number(ms.zeta, 2))
            })
            .collect();
        if !lines.is_empty() {
            rich::label(ui, &format!("The modes: {}.", lines.join("; ")), true);
        }
        let tip = self.tip("holzer");
        ui.horizontal_wrapped(|ui| {
            let r = ui.add(
                egui::DragValue::new(&mut self.holzer_hz)
                    .range(0.1..=1e5)
                    .speed(0.5)
                    .max_decimals(1)
                    .custom_formatter(|v, _| box_text(v, 1))
                    .custom_parser(box_number)
                    .suffix(" Hz"),
            );
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Holzer's frequency"));
            rich::tip(r, &tip);
            let r = ui.button("Walk the train");
            if r.clicked() {
                self.walk();
            }
            rich::tip(r, &tip);
            let r = ui.checkbox(&mut self.holzer_curve, "Show the curve");
            rich::tip(r, &tip);
        });
        let ms: Vec<f64> = modes(&self.train)
            .iter()
            .map(|m| m.freq_hz)
            .filter(|f| *f > 1e-6)
            .collect();
        let near: Vec<f64> = ms
            .iter()
            .copied()
            .filter(|f| *f <= ms.first().copied().unwrap_or(1.0).max(1.0) * 6.0)
            .collect();
        let top = HOLZER_TOP * near.last().copied().unwrap_or(100.0);
        let hv = view::holzer_view(&self.train, &self.holzer_log, top, self.holzer_curve);
        let curve = Curve::new(hv.hz.clone(), hv.share.iter().map(|v| v.clamp(-2.0, 2.0)).collect());
        let points: Vec<_> = hv.points.iter().filter(|p| p.hz <= top).collect();
        let walked = Curve::new(
            points.iter().map(|p| p.hz).collect(),
            points.iter().map(|p| p.share.clamp(-2.0, 2.0)).collect(),
        );
        let response = still(ui, "holzer", 0.5 * room, "Frequency (Hz)", "Left over").show(ui, |p| {
            p.set_plot_bounds_x((-0.02 * top)..=(1.02 * top));
            p.set_plot_bounds_y(-2.08..=2.08);
            p.hline(
                HLine::new("", 0.0)
                    .color(paint("muted"))
                    .style(LineStyle::Dashed { length: 6.0 }),
            );
            if !curve.x.is_empty() {
                p.line(line("", &curve, paint("mass.0"), 2.0, lin));
            }
            if !walked.x.is_empty() {
                p.points(dots("", &walked, paint("strong"), 4.0, true, lin));
            }
        });
        plots::named(&response.response, "Holzer's walk");
        rich::tip(response.response, &tip);
        let note = match hv.points.last() {
            Some(p) => format!(
                "At {} Hz, {} of the train's J ω² is left over past the last disk: {}",
                number(p.hz, 4),
                number(p.share, 3),
                if p.share.abs() < 0.01 {
                    "about zero, a mode."
                } else {
                    "not a mode yet; try another frequency."
                }
            ),
            None => NO_WALK.into(),
        };
        rich::label(ui, &note, true);
    }
}

impl Default for TorsionalPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for TorsionalPage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, on: bool) {
        self.running = on;
        let t = self.live.t();
        self.scrub = (!on && self.live.record.len() > 1).then_some(t);
    }

    fn reset(&mut self) {
        self.reset_run();
    }

    fn started(&self) -> bool {
        self.live.t() > 0.0
    }

    fn has_defaults(&self) -> bool {
        true
    }

    fn defaults(&mut self) {
        let tab = self.state.tab;
        let first = self.trials[0].clone();
        self.apply_trial(&first);
        self.state.tab = tab;
        self.running = false;
        self.trial_box.unpick();
    }

    fn no_pluck(&self) -> String {
        "Nothing to pluck: drag a disc to twist the train. Space starts it.".into()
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

    /// A practice problem's setup (or Defaults'): the train as it says, started and running (`load_setup`).
    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<TorsionalState>()
            .expect("Torsional vibration's setup is its state")
            .clone();
        self.trial_box.unpick();
        self.apply_trial(&t);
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
        self.frames += 1;
        let wanted = dt * PLAYBACK[self.state.playback];
        let duration = wanted.min(self.budget.allows(wanted));
        let (began, before) = (Instant::now(), self.live.t());
        crate::timing::stepping(|| self.live.advance(duration));
        let ran = self.live.t() - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.after_step();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        present::left("torsional controls")
            .resizable(true)
            .default_size(300.0)
            .size_range(230.0..=400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("torsional tabs")
            .resizable(true)
            .default_size(470.0)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_trial_parses_from_the_export() {
        let page = TorsionalPage::new();
        assert_eq!(page.trials.len(), 8);
        assert_eq!(
            page.trials[0].drive_train().excitation.as_ref().unwrap().harmonics[0].1,
            0.0
        );
        assert!(page.trials.iter().any(|t| t.motor == MotorKind::Synchronous));
    }
}
