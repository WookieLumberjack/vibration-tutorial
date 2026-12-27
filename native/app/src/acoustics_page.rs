//! Vibro-acoustics, ported (#689 item 14, port step 3) from `gui/vibroacoustics.py` and `gui/acoustics_view.py`: a
//! panel in a wall, live, driven by a shaker or by sound from the next room, its radiation efficiency, transmission
//! loss and loss factors built point by point by dwelling.
//!
//! The panel (Continuous systems' simply supported plate, 600 × 400 mm, by its modes) is stepped exactly
//! (`vib_models::live_acoustics::LiveAcoustics`); a point lands at each drive frequency once the start-up has died
//! away. Left: the drive (a shaker or sound, its frequency, the shaker's point, the sound's angle, a stepped sweep),
//! the panel (thickness, material, loss factor), changed as it runs, then the Things to try
//! (`native/data/acoustics_page.json`, the Python's). Center: the panel from the room, its deflection in color and its
//! nodal lines, the shaker a dot to drag; beside it the forces on the panel; a slice out into the room with the sound
//! that landed; the run's speed and clock; the measured velocity settling; the readout. Right: the Radiation tab (σ
//! against Maidanik's and the infinite plate's, and the wavenumbers), Transmission (the TL against the mass law, the
//! infinite panel at the angle and field incidence), SEA (η_rad against ρcσ/ωm″ and η, the shaker's power in and
//! the sound out against SEA's band averages) and Theory, which points to the notes.
//!
//! The run's speed is in drive periods: 1× is two a second, so a point lands in the same time at any frequency. The
//! page keeps its own clock (s at 1×): the budget, a test's step and "played" count on it. What the page shows is
//! `vib_models::acoustics_views`' (golden-checked against the Python); this binds the controls to the state
//! (`AcousticsState`), steps the sweep and draws. A landed point's sound (0.04 to 0.3 s to work out) goes to a worker
//! thread from a frame, the newest landing's kept (the Python's `Recompute`); a test's step works it out at once.
//!
//! Working on it: `tests/acoustics_page.rs` (every control named, a point landing, a sweep, the shaker dragged, the
//! tabs, the trials and predictions after play, Reset and Defaults, a practice setup).

use std::collections::HashMap;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

use eframe::egui::{self, Color32, Pos2, Stroke};
use egui_plot::{LineStyle, MarkerShape, PlotPoint, PlotTransform, VLine};
use faer::c64;
use serde_json::Value;
use vib_models::acoustics_trials::{
    self as trials, AcousticsState, F_LOW, F_TOP, SPEEDS, TAB_RADIATION, TAB_SEA, TAB_TRANSMISSION, material_names,
    sweep,
};
use vib_models::acoustics_views::{
    self as view, Envelope, PanelDrawing, RadiationView, SeaView, SliceDrawing, TransmissionView,
};
use vib_models::free_body::ArrowScale;
use vib_models::live_acoustics::{Kind, LiveAcoustics, pace};
use vib_models::plot::Curve;
use vib_models::recorder::Sweep;
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, number};

use crate::data::ThemeData;
use crate::drawn::free_body_columns;
use crate::look::color;
use crate::page::Page;
use crate::plots::{dashed, dots, line, named, still};
use crate::present;
use crate::rich;
use crate::trials::{Ask, Run, TrialBox};

pub const TABS: [&str; 4] = ["Radiation", "Transmission", "SEA", "Theory"];
pub const PANEL_NAME: &str = "The panel from the room, its deflection in color";
pub const SLICE_NAME: &str = "The sound in a slice across the panel's middle, out into the room";
pub const FORCES_NAME: &str = "The forces on the panel";
pub const KINDS: [Kind; 2] = [Kind::Shaker, Kind::Sound];
pub const DATA: &str = include_str!("../../data/acoustics_page.json");
pub const EDGE: f64 = 0.05; // the shaker stays this fraction of a side in from the edges
const PLAYED_AFTER: f64 = 3.0; // s of the page's clock after a touch before a prediction is asked
const STEP: f64 = 0.5; // s of the page's clock: a test's step's slice (the run samples itself)
const TEXT_EVERY: f64 = 0.2; // s between rewrites of the free-body diagram's sizes
const GROW: f64 = 1.0; // a color scale grows at once to fit ...
const SHRINK: f64 = 0.4; // ... and shrinks only once what it shows is below this share of it
const GRAB_PX: f32 = 14.0; // how near the shaker a press takes it
const SPEED_TIP: &str = "<p>Drive periods a second, over two: 1× is two periods a second.</p>";
const CLEAR_TIP: &str = "<p>Take every landed point off the tabs.</p>";
const TRIALS_TIP: &str = "<p>Setups to come back to, started at once. Once you've handled the panel, some ask you to \
predict what you'll see first.</p>";
const THEORY: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run \
bar, or F1.</p>";

/// A trial from the exported JSON (`core/plain.py`'s form of `AcousticsState`), its prediction left to the trial
/// box: a field it leaves out, the default's.
pub fn trial(v: &Value) -> AcousticsState {
    let d = AcousticsState::default();
    let f = |k: &str, d: f64| v[k].as_f64().unwrap_or(d);
    AcousticsState {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        kind: match v["kind"].as_str() {
            Some("SOUND") => Kind::Sound,
            _ => Kind::Shaker,
        },
        freq: f("freq", d.freq),
        at_x: f("at_x", d.at_x),
        at_y: f("at_y", d.at_y),
        angle: f("angle", d.angle),
        sweep: v["sweep"].as_bool().unwrap_or(d.sweep),
        thickness: f("thickness", d.thickness),
        material: v["material"].as_str().map_or(d.material.clone(), String::from),
        loss: f("loss", d.loss),
        tab: v["tab"].as_u64().map_or(d.tab, |x| x as usize),
        speed: f("speed", d.speed),
    }
}

fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

/// A color (or deflection) scale that holds still while what it shows stays about the same size.
#[derive(Clone, Copy, Debug, Default)]
pub struct Scale {
    pub size: f64,
}

impl Scale {
    pub fn fit(&mut self, peak: f64) -> f64 {
        if peak > GROW * self.size || peak < SHRINK * self.size {
            self.size = peak;
        }
        if self.size > 0.0 { self.size } else { 1.0 }
    }
}

/// A box in a form: its label, its name, its field, its range, its digits and its unit.
type Field = (
    &'static str,
    &'static str,
    &'static str,
    (f64, f64),
    usize,
    &'static str,
);

const FREQ: Field = ("Frequency:", "Frequency", "freq", (50.0, 8000.0), 1, " Hz");
const ANGLE: Field = ("Sound's angle:", "Sound's angle", "angle", (0.0, 80.0), 0, "°");
const AT: [Field; 2] = [
    ("Shaker at x:", "Shaker at x", "at_x", (EDGE, 1.0 - EDGE), 2, " a"),
    ("Shaker at y:", "Shaker at y", "at_y", (EDGE, 1.0 - EDGE), 2, " b"),
];
const THICKNESS: Field = ("Thickness:", "Thickness", "thickness", (0.5, 20.0), 1, " mm");
const LOSS: Field = ("Loss factor η:", "Loss factor η", "loss", (0.001, 0.3), 3, "");

fn value_of<'a>(s: &'a mut AcousticsState, field: &str) -> &'a mut f64 {
    match field {
        "freq" => &mut s.freq,
        "angle" => &mut s.angle,
        "at_x" => &mut s.at_x,
        "at_y" => &mut s.at_y,
        "thickness" => &mut s.thickness,
        _ => &mut s.loss,
    }
}

/// A landed point's sound worked out: which request it answers, its frequency, the field.
type Sliced = (u64, f64, Vec<Vec<c64>>);

/// The tab shown, as last worked out.
enum TabView {
    Radiation(Box<RadiationView>),
    Transmission(Box<TransmissionView>),
    Sea(Box<SeaView>),
}

pub struct AcousticsPage {
    pub live: LiveAcoustics,
    pub state: AcousticsState, // the controls' values
    pub trials: Vec<AcousticsState>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub page_t: f64, // the page's clock (s at 1×)
    handled_at: Option<f64>,
    pub sweep: Option<Sweep>,
    sweeping_now: bool, // the sweep, not the reader, is setting the frequency
    was_landed: bool,
    pub envelope: Envelope,
    /// The last landed point's sound, and its frequency.
    pub field: Option<(Vec<Vec<c64>>, f64)>,
    asked: u64, // the newest request for a landed point's sound: an older answer is dropped
    tx: Sender<Sliced>,
    rx: Receiver<Sliced>,
    arrows: ArrowScale,
    labels: Vec<String>, // the free-body diagram's sizes as last written
    labels_at: f64,
    panel_scale: Scale,
    slice_scale: Scale,
    bend_scale: Scale,
    /// The shaker held, dragged on the panel.
    pub dragging: bool,
    /// The panel's plot as last drawn: where the shaker is on screen (a test's drag).
    pub panel_at: Option<PlotTransform>,
    budget: Budget,
    tab_view: Option<TabView>,
}

impl AcousticsPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/acoustics_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<AcousticsState> = list.iter().map(trial).collect();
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
        let opening = AcousticsState::default();
        let (tx, rx) = channel();
        let mut page = Self {
            live: trials::live(&opening),
            state: opening.clone(),
            trials,
            trial_box,
            tips,
            running: false,
            page_t: 0.0,
            handled_at: None,
            sweep: None,
            sweeping_now: false,
            was_landed: false,
            envelope: Envelope::default(),
            field: None,
            asked: 0,
            tx,
            rx,
            arrows: ArrowScale::new(1.0),
            labels: Vec::new(),
            labels_at: f64::NEG_INFINITY,
            panel_scale: Scale::default(),
            slice_scale: Scale::default(),
            bend_scale: Scale::default(),
            dragging: false,
            panel_at: None,
            budget: Budget::default(),
            tab_view: None,
        };
        page.setup(&opening, false);
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    /// Set up as `t` says: a new run from rest, no points yet, waiting or going, a sweep from its start (`_setup`).
    pub fn setup(&mut self, t: &AcousticsState, start: bool) {
        self.sweep = t.sweep.then(|| Sweep::new(sweep()));
        let mut t = AcousticsState {
            name: String::new(),
            note: String::new(),
            ..t.clone()
        };
        if self.sweep.is_some() {
            t.freq = (sweep()[0] * 10.0).round() / 10.0; // through its box, to its digit
        }
        self.state = t;
        self.live = trials::live(&self.state);
        self.restarted();
        self.handled_at = None;
        self.stop();
        self.running = start;
    }

    /// A run from t = 0: the clock, the trace, the sound and the scales from scratch (`_restarted`).
    fn restarted(&mut self) {
        self.page_t = 0.0;
        self.field = None;
        self.asked += 1;
        self.was_landed = false;
        self.envelope.clear();
        self.arrows = ArrowScale::new(1.0);
        self.labels_at = f64::NEG_INFINITY;
        self.panel_scale = Scale::default();
        self.slice_scale = Scale::default();
        self.bend_scale = Scale::default();
        self.budget.forget();
        self.tab_view = None;
    }

    fn stop(&mut self) {
        self.running = false;
        self.dragging = false;
    }

    /// A Thing to try: set up as it says, and running (`apply_trial`).
    pub fn apply_trial(&mut self, t: &AcousticsState) {
        self.setup(t, true);
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.page_t);
        }
    }

    /// Whether the reader has handled the panel (a change in a box or by the shaker).
    pub fn handled_yet(&self) -> bool {
        self.handled_at.is_some()
    }

    /// A field changed in its box (`_on_field`): the speed and the tab only redraw; the sweep starts or stops; the
    /// rest change the run as it goes, the reader's frequency stopping a sweep.
    pub fn field(&mut self, name: &str, next: AcousticsState) {
        self.state = next;
        self.tab_view = None;
        if matches!(name, "speed" | "tab") {
            return;
        }
        self.handled();
        if name == "sweep" {
            self.on_sweep();
            return;
        }
        if name == "freq" && self.sweep.is_some() && !self.sweeping_now {
            self.stop_sweep(); // the reader took the frequency over
        }
        trials::configure(&mut self.live, &self.state);
        self.was_landed = self.live.landed;
    }

    /// The shaker dragged to (x, y) (m) on the panel: its point, kept in from the edges (`_on_shaker_moved`).
    pub fn shaker_moved(&mut self, x: f64, y: f64) {
        let (a, b) = (self.live.plate.a, self.live.plate.b);
        let mut s = self.state.clone();
        s.at_x = (x / a).clamp(EDGE, 1.0 - EDGE);
        s.at_y = (y / b).clamp(EDGE, 1.0 - EDGE);
        self.field("at_x", s);
    }

    /// Every landed point off the tabs (`clear_points`).
    pub fn clear_points(&mut self) {
        self.live.recorder.clear();
        self.tab_view = None;
    }

    fn on_sweep(&mut self) {
        if !self.state.sweep {
            self.sweep = None;
            return;
        }
        let freqs = sweep();
        let first = freqs[0];
        self.sweep = Some(Sweep::new(freqs));
        self.sweep_to(first);
        if !self.running {
            self.running = true;
        }
    }

    /// The drive moved on by the sweep, through the frequency's box as the reader's would (`_sweep_to`).
    fn sweep_to(&mut self, f: f64) {
        let f = (f * 10.0).round() / 10.0;
        if f == self.state.freq {
            return; // the box unchanged: no change to make
        }
        self.sweeping_now = true;
        let mut s = self.state.clone();
        s.freq = f;
        self.field("freq", s);
        self.sweeping_now = false;
    }

    fn stop_sweep(&mut self) {
        self.sweep = None;
        self.state.sweep = false;
    }

    /// What's measured after each advance (`_measure`): the envelope's sample; a point just landed redraws the tab,
    /// asks for its sound (at once from a test's step, `now`; else from the worker) and moves a sweep on.
    fn measure(&mut self, now: bool) {
        self.envelope.sample(&self.live);
        if self.live.landed && !self.was_landed {
            self.was_landed = true;
            self.tab_view = None;
            let (job, f) = (self.live.slice_job(None), self.live.landed_hz);
            self.asked += 1;
            if now {
                self.field = Some((job(), f));
            } else {
                let (tx, id) = (self.tx.clone(), self.asked);
                std::thread::spawn(move || {
                    let _ = tx.send((id, f, job())); // the page may be gone
                });
            }
            if let Some(sw) = self.sweep.as_mut() {
                match sw.landed() {
                    None => self.stop_sweep(),
                    Some(next) => self.sweep_to(next),
                }
            }
        }
        self.was_landed = self.live.landed;
    }

    /// The worker's answers in: the newest request's sound kept.
    fn collect(&mut self) {
        while let Ok((id, f, field)) = self.rx.try_recv() {
            if id == self.asked {
                self.field = Some((field, f));
            }
        }
    }

    /// Back to rest at t = 0, the panel and the drive as they are, waiting; the points kept (`reset`).
    fn reset_run(&mut self) {
        self.live.reset();
        self.restarted();
        self.stop();
    }

    fn after_step(&mut self) {
        if let Some(at) = self.handled_at
            && self.page_t - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    fn advance(&mut self, duration: f64) {
        crate::timing::stepping(|| self.live.advance(duration * pace(&self.live.panel, &self.live.drive)));
        self.page_t += duration;
    }

    /// Run on by `duration` s of the page's clock at once (tests and the parity check), in slices, measuring each.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.page_t + duration;
        while self.page_t < end - 1e-9 && !self.dragging {
            self.advance((end - self.page_t).min(STEP) + 1e-12);
            self.measure(true);
        }
        self.tab_view = None;
        self.after_step();
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let names = [
            "force",
            "structure",
            "grey",
            "strong",
            "muted",
            "background",
            "faint",
            "mass.0",
            "mass.2",
            "mode.0",
            "mode.1",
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
        let l = ui.add_enabled(enabled, egui::Label::new(label));
        let speed = (*value).abs().max(range.0.abs().max(1e-3)) * 0.005;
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
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, enabled, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    /// The box `f` in a grid row, enabled or not: its field, if it changed.
    fn row(&self, ui: &mut egui::Ui, s: &mut AcousticsState, f: &Field, tip: &str, on: bool) -> Option<&'static str> {
        let (label, name, key, range, digits, unit) = *f;
        Self::number(ui, label, name, value_of(s, key), range, digits, unit, tip, on).then_some(key)
    }

    /// A combo box in a grid row, labelled `label` and named `name`: the index picked, if it changed.
    fn combo(ui: &mut egui::Ui, label: &str, name: &str, items: &[&str], at: usize, tip: &str) -> Option<usize> {
        let l = ui.label(label);
        let mut picked = at;
        let r = egui::ComboBox::from_id_salt(name)
            .selected_text(items[at])
            .show_ui(ui, |ui| {
                for (i, item) in items.iter().enumerate() {
                    ui.selectable_value(&mut picked, i, *item);
                }
            })
            .response
            .labelled_by(l.id);
        let name = name.to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::ComboBox, true, &name));
        rich::tip(r, tip);
        ui.end_row();
        (picked != at).then_some(picked)
    }

    fn controls(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let mut s = self.state.clone();
        let mut changed: Option<&'static str> = None;
        let shaker = s.kind == Kind::Shaker;
        ui.strong("The drive");
        egui::Grid::new("acoustics drive").num_columns(2).show(ui, |ui| {
            let kinds: Vec<&str> = KINDS.iter().map(|k| k.text()).collect();
            let at = KINDS.iter().position(|k| *k == s.kind).unwrap_or(0);
            if let Some(i) = Self::combo(ui, "Drive:", "Drive", &kinds, at, &self.tip("kind")) {
                s.kind = KINDS[i];
                changed = Some("kind");
            }
            changed = changed.or(self.row(ui, &mut s, &FREQ, &self.tip("freq"), true));
            changed = changed.or(self.row(ui, &mut s, &ANGLE, &self.tip("angle"), !shaker));
            for f in &AT {
                changed = changed.or(self.row(ui, &mut s, f, &self.tip("at"), shaker));
            }
        });
        ui.horizontal_wrapped(|ui| {
            let text = if s.sweep { "Sweeping: click to stop" } else { "Sweep" };
            // the Python's action toggle: the force's color, filled while it sweeps
            let button = if s.sweep {
                egui::Button::new(egui::RichText::new(text).strong().color(Color32::WHITE)).fill(paint("force"))
            } else {
                egui::Button::new(egui::RichText::new(text).strong().color(paint("force")))
            };
            let r = ui.add(button.selected(s.sweep));
            if r.clicked() {
                s.sweep = !s.sweep;
                changed = Some("sweep");
            }
            rich::tip(r, &self.tip("sweep"));
            let r = ui.button("Clear points");
            if r.clicked() {
                self.clear_points();
            }
            rich::tip(r, CLEAR_TIP);
        });
        ui.separator();
        ui.strong("The panel, 600 × 400 mm");
        egui::Grid::new("acoustics panel").num_columns(2).show(ui, |ui| {
            changed = changed.or(self.row(ui, &mut s, &THICKNESS, &self.tip("thickness"), true));
            let names = material_names();
            let at = names.iter().position(|n| *n == s.material).unwrap_or(0);
            if let Some(i) = Self::combo(ui, "Material:", "Material", &names, at, &self.tip("material")) {
                s.material = names[i].to_string();
                changed = Some("material");
            }
            changed = changed.or(self.row(ui, &mut s, &LOSS, &self.tip("loss"), true));
        });
        if let Some(name) = changed {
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
        // the Python's center column: the panel and its free body 3 parts, the slice 3, the trace 2
        let parts = (ui.available_height() - 120.0).max(400.0) / 8.0;
        let height = (3.0 * parts).clamp(170.0, 330.0);
        let fb = view::free_body(&self.live, Some(&mut self.arrows), Some(self.page_t));
        let t = self.page_t;
        if t - self.labels_at >= TEXT_EVERY || self.labels.len() != fb.arrows.len() + 1 || t < self.labels_at {
            self.labels = crate::plane_body::sizes(&fb);
            self.labels_at = t;
        }
        let forces_tip = self.tip("forces_plot");
        let width = ui.available_width();
        // the Python's 3:2, the panel to its free body
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.allocate_ui(egui::vec2(0.6 * width, height), |ui| self.panel_ui(ui, height, paint));
            ui.add(egui::Separator::default().vertical().spacing(0.0));
            ui.allocate_ui(egui::vec2(ui.available_width(), height), |ui| {
                free_body_columns(ui, height, &fb, &self.labels, FORCES_NAME, &forces_tip, paint)
            });
        });
        self.slice_ui(ui, height, paint);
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
        self.trace(ui, (2.0 * parts).clamp(110.0, 220.0), paint);
        rich::label(ui, &view::readout(&self.live), false);
    }

    /// The panel from the room: its deflection in color, its nodal lines, its outline, the shaker to drag.
    fn panel_ui(&mut self, ui: &mut egui::Ui, height: f32, paint: &dyn Fn(&str) -> Color32) {
        let d = view::panel_drawing(&self.live);
        let size = self.panel_scale.fit(d.peak);
        let pad = 0.06 * d.a;
        let (a, b) = (d.a, d.b);
        let pressed = ui.input(|i| i.pointer.press_origin());
        let response = still(ui, "acoustics panel", height, "x (m)", "y (m)")
            .with(|p| p.data_aspect(1.0).show_grid(false))
            .show(ui, move |pu| {
                pu.set_plot_bounds(egui_plot::PlotBounds::from_min_max([-pad, -pad], [a + pad, b + pad]));
                let r = pu.response();
                let started = r.drag_started().then_some(pressed).flatten();
                (started, pu.pointer_coordinate(), r.drag_stopped())
            });
        let transform = response.transform;
        self.panel_at = Some(transform);
        let painter = ui.painter_at(*transform.frame());
        paint_panel(&painter, &transform, &d, size, paint);
        rich::tip(response.response.clone(), &self.tip("panel"));
        named(&response.response, PANEL_NAME);
        let (started, now, stopped) = response.inner;
        if let (Some(origin), Some((sx, sy))) = (started, d.shaker) {
            let at = transform.position_from_point(&PlotPoint::new(sx, sy));
            self.dragging = origin.distance(at) <= GRAB_PX;
        }
        if self.dragging
            && let Some(p) = now
        {
            self.shaker_moved(p.x, p.y);
        }
        if stopped {
            self.dragging = false;
        }
    }

    /// The slice out into the room: the landed sound, the walls, the panel's section, the incoming wave's way.
    fn slice_ui(&mut self, ui: &mut egui::Ui, height: f32, paint: &dyn Fn(&str) -> Color32) {
        let d = match &self.field {
            Some((field, f)) => view::slice_drawing(&self.live, Some(field), *f),
            None => view::slice_drawing(&self.live, None, 0.0),
        };
        let size = self.slice_scale.fit(d.peak);
        let bend = self.bend_scale.fit(d.section_peak);
        let (x0, x1) = (d.x[0], d.x[d.x.len() - 1]);
        let (dx, dz) = (d.x[1] - d.x[0], d.z[1] - d.z[0]);
        let top = d.z[d.z.len() - 1] + dz / 2.0;
        let a = d.a;
        let response = still(ui, "acoustics slice", height, "x (m)", "Into the room (m)")
            .with(|p| p.data_aspect(1.0).show_grid(false))
            .show(ui, move |pu| {
                pu.set_plot_bounds(egui_plot::PlotBounds::from_min_max(
                    [x0 - dx, -0.25 * a],
                    [x1 + dx, top],
                ));
            });
        let transform = response.transform;
        let painter = ui.painter_at(*transform.frame());
        paint_slice(&painter, &transform, &d, size, bend, paint);
        rich::tip(response.response.clone(), &self.tip("slice"));
        named(&response.response, SLICE_NAME);
    }

    /// The measured velocity's amplitude a drive period, the changes marked, where the latest may land dashed.
    fn trace(&mut self, ui: &mut egui::Ui, height: f32, paint: &dyn Fn(&str) -> Color32) {
        let tv = view::trace(&self.live, &self.envelope);
        let lin = (false, false);
        // in m/s, its axis prefixed (the view's mm/s: pyqtgraph's prefix on a prefixed unit read "mmm/s")
        let amplitude = Curve::new(
            tv.amplitude.x.clone(),
            tv.amplitude.y.iter().map(|v| 1e-3 * v).collect(),
        );
        let top = amplitude
            .y
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(0.0, f64::max);
        let top = if top > 0.0 { 1.1 * top } else { 1e-3 };
        let response = still(ui, "acoustics trace", height, "Time (s)", "Velocity (m/s)").show(ui, |p| {
            p.set_plot_bounds_x(tv.span.0..=tv.span.1);
            p.set_plot_bounds_y(0.0..=top);
            for m in tv.marks.iter().filter(|m| **m >= tv.span.0) {
                p.vline(
                    VLine::new("", *m)
                        .color(paint("faint"))
                        .width(1.0)
                        .style(LineStyle::Dashed { length: 6.0 }),
                );
            }
            p.line(line("", &amplitude, paint("mass.0"), 1.5, lin));
            if let Some(s) = tv.settled_at {
                p.vline(
                    VLine::new("", s)
                        .color(paint("faint"))
                        .width(1.2)
                        .style(LineStyle::Dashed { length: 6.0 }),
                );
            }
        });
        named(&response.response, "Velocity against Time");
        rich::tip(response.response, &self.tip("trace_plot"));
    }

    // ------------------------------------------------------------- the right: the tabs

    fn tabs(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let before = self.state.tab;
        ui.horizontal_wrapped(|ui| {
            for (i, name) in TABS.iter().enumerate() {
                ui.selectable_value(&mut self.state.tab, i, *name);
            }
        });
        if self.state.tab != before {
            self.tab_view = None;
        }
        ui.separator();
        if self.tab_view.is_none() {
            self.tab_view = match self.state.tab {
                TAB_RADIATION => Some(TabView::Radiation(Box::new(view::radiation_view(&self.live)))),
                TAB_TRANSMISSION => Some(TabView::Transmission(Box::new(view::transmission_view(&self.live)))),
                TAB_SEA => Some(TabView::Sea(Box::new(view::sea_view(&self.live)))),
                _ => None,
            };
        }
        let tips = [
            self.tip("sigma_plot"),
            self.tip("waves_plot"),
            self.tip("tl_plot"),
            self.tip("eta_plot"),
            self.tip("power_plot"),
        ];
        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .show(ui, |ui| match &self.tab_view {
                Some(TabView::Radiation(rv)) => radiation_tab(ui, rv, paint, &tips),
                Some(TabView::Transmission(tv)) => transmission_tab(ui, tv, paint, &tips),
                Some(TabView::Sea(sv)) => sea_tab(ui, sv, paint, &tips),
                None => {
                    rich::label(ui, THEORY, false);
                }
            });
    }
}

/// The frequency axis' bounds (log), the tabs'.
fn freq_bounds() -> std::ops::RangeInclusive<f64> {
    F_LOW.log10()..=F_TOP.log10()
}

/// A log axis' bounds over the positive values of `curves`, padded, if there are any.
fn log_bounds(curves: &[&Curve]) -> Option<std::ops::RangeInclusive<f64>> {
    let ys: Vec<f64> = curves
        .iter()
        .flat_map(|c| c.y.iter().copied())
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(f64::log10)
        .collect();
    let lo = ys.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !lo.is_finite() {
        return None;
    }
    let pad = (0.05 * (hi - lo)).max(0.1);
    Some(lo - pad..=hi + pad)
}

fn level(value: f64) -> Curve {
    Curve::new(vec![F_LOW, F_TOP], vec![value, value])
}

fn drive_line(f: f64, paint: &dyn Fn(&str) -> Color32) -> VLine {
    VLine::new("", f.log10())
        .color(paint("force"))
        .width(1.2)
        .style(LineStyle::Dashed { length: 6.0 })
}

fn radiation_tab(ui: &mut egui::Ui, rv: &RadiationView, paint: &dyn Fn(&str) -> Color32, tips: &[String; 5]) {
    let logs = (true, true);
    let response = still(ui, "acoustics sigma", 220.0, "Frequency (Hz)", "Radiation efficiency σ")
        .logs(true, true)
        .legend_bottom_right()
        .show(ui, |p| {
            p.set_plot_bounds_x(freq_bounds());
            p.set_plot_bounds_y(-4.0..=1.0);
            p.line(dashed(
                "Maidanik's band average",
                &rv.maidanik,
                paint("strong"),
                1.5,
                logs,
            ));
            p.line(
                line("infinite plate", &rv.infinite, paint("mass.2"), 1.5, logs)
                    .style(LineStyle::Dotted { spacing: 4.0 }),
            );
            p.points(dots("earlier", &rv.earlier, paint("grey"), 3.5, false, logs));
            p.points(dots("landed", &rv.current, paint("mass.0"), 4.5, true, logs));
            p.vline(VLine::new("", rv.fc.log10()).color(paint("faint")).width(1.2));
            p.vline(drive_line(rv.drive, paint));
        });
    named(&response.response, "Radiation efficiency σ against Frequency");
    rich::tip(response.response, &tips[0]);
    let y = log_bounds(&[&rv.k_bending, &rv.k_sound]);
    let response = still(ui, "acoustics waves", 170.0, "Frequency (Hz)", "Wavenumber (rad/m)")
        .logs(true, true)
        .legend_top_left()
        .show(ui, |p| {
            p.set_plot_bounds_x(freq_bounds());
            if let Some(y) = y {
                p.set_plot_bounds_y(y);
            }
            p.line(line("bending, k_b", &rv.k_bending, paint("mass.0"), 2.0, logs));
            p.line(dashed("sound, k", &rv.k_sound, paint("strong"), 1.5, logs));
            p.vline(drive_line(rv.drive, paint));
        });
    named(&response.response, "Wavenumber against Frequency");
    rich::tip(response.response, &tips[1]);
    rich::label(ui, &rv.note, true);
}

fn transmission_tab(ui: &mut egui::Ui, tv: &TransmissionView, paint: &dyn Fn(&str) -> Color32, tips: &[String; 5]) {
    let logs = (true, false);
    let response = still(ui, "acoustics tl", 300.0, "Frequency (Hz)", "Transmission loss (dB)")
        .logs(true, false)
        .legend_top_left()
        .show(ui, |p| {
            p.set_plot_bounds_x(freq_bounds());
            p.set_plot_bounds_y(0.0..=80.0);
            p.line(dashed(
                "mass law, straight on",
                &tv.mass_law,
                paint("strong"),
                1.5,
                logs,
            ));
            p.line(line(
                "infinite panel, this angle",
                &tv.infinite,
                paint("mass.2"),
                1.5,
                logs,
            ));
            p.line(
                line("field incidence", &tv.field, paint("grey"), 1.5, logs).style(LineStyle::Dotted { spacing: 4.0 }),
            );
            p.points(dots("earlier", &tv.earlier, paint("grey"), 3.5, false, logs));
            p.points(dots(
                "landed, this angle",
                &tv.current,
                paint("mass.0"),
                4.5,
                true,
                logs,
            ));
            p.vline(drive_line(tv.drive, paint));
            if let Some(c) = tv.coincidence {
                p.vline(VLine::new("", c.log10()).color(paint("faint")).width(1.2));
            }
        });
    named(&response.response, "Transmission loss against Frequency");
    rich::tip(response.response, &tips[2]);
    rich::label(ui, &tv.note, true);
}

fn sea_tab(ui: &mut egui::Ui, sv: &SeaView, paint: &dyn Fn(&str) -> Color32, tips: &[String; 5]) {
    let logs = (true, true);
    let eta = level(sv.eta);
    let y = log_bounds(&[&eta, &sv.eta_rad, &sv.eta_current, &sv.eta_earlier]);
    let response = still(ui, "acoustics eta", 190.0, "Frequency (Hz)", "Loss factor")
        .logs(true, true)
        .legend()
        .show(ui, |p| {
            p.set_plot_bounds_x(freq_bounds());
            if let Some(y) = y {
                p.set_plot_bounds_y(y);
            }
            p.line(line("the panel's η", &eta, paint("energy.dissipated"), 1.5, logs));
            p.line(dashed("ρcσ/ωm″", &sv.eta_rad, paint("strong"), 1.5, logs));
            p.points(dots("earlier", &sv.eta_earlier, paint("grey"), 3.5, false, logs));
            p.points(dots("η_rad landed", &sv.eta_current, paint("mass.0"), 4.5, true, logs));
        });
    named(&response.response, "Loss factor against Frequency");
    rich::tip(response.response, &tips[3]);
    let p_inf = level(sv.p_infinite);
    let y = log_bounds(&[&p_inf, &sv.radiated_sea, &sv.power_in, &sv.radiated]);
    let response = still(ui, "acoustics power", 190.0, "Frequency (Hz)", "Power (W)")
        .logs(true, true)
        .legend_bottom_right()
        .show(ui, |p| {
            p.set_plot_bounds_x(freq_bounds());
            if let Some(y) = y {
                p.set_plot_bounds_y(y);
            }
            p.line(dashed("SEA: in", &p_inf, paint("force"), 1.5, logs));
            p.line(dashed("SEA: out", &sv.radiated_sea, paint("mass.0"), 1.5, logs));
            p.points(dots("the shaker's, in", &sv.power_in, paint("force"), 4.5, true, logs));
            p.points(dots("sound, out", &sv.radiated, paint("mass.0"), 4.5, true, logs).shape(MarkerShape::Up));
        });
    named(&response.response, "Power against Frequency");
    rich::tip(response.response, &tips[4]);
    rich::label(ui, &sv.note, true);
}

/// A diverging color: `neg` at −1, the background at 0, `pos` at +1.
fn diverging(v: f64, neg: Color32, mid: Color32, pos: Color32) -> Color32 {
    let lerp = |a: Color32, b: Color32, t: f32| -> Color32 {
        let m = |p: u8, q: u8| (p as f32 + (q as f32 - p as f32) * t).round() as u8;
        Color32::from_rgb(m(a.r(), b.r()), m(a.g(), b.g()), m(a.b(), b.b()))
    };
    let t = (v.clamp(-1.0, 1.0) * 0.5 + 0.5) as f32;
    if t < 0.5 {
        lerp(neg, mid, t * 2.0)
    } else {
        lerp(mid, pos, t * 2.0 - 1.0)
    }
}

/// A grid of values `v(i, j)` (row i at `ys[i]`, column j at `xs[j]`) as colored cells, in one mesh.
fn cells(
    painter: &egui::Painter,
    transform: &PlotTransform,
    xs: &[f64],
    ys: &[f64],
    v: impl Fn(usize, usize) -> f64,
    colors: (Color32, Color32, Color32),
) {
    let (dx, dy) = (xs[1] - xs[0], ys[1] - ys[0]);
    let at = |x: f64, y: f64| transform.position_from_point(&PlotPoint::new(x, y));
    let mut mesh = egui::Mesh::default();
    for (i, y) in ys.iter().enumerate() {
        for (j, x) in xs.iter().enumerate() {
            let rect = egui::Rect::from_two_pos(at(x - dx / 2.0, y - dy / 2.0), at(x + dx / 2.0, y + dy / 2.0));
            mesh.add_colored_rect(rect.expand(0.5), diverging(v(i, j), colors.0, colors.1, colors.2));
        }
    }
    painter.add(egui::Shape::mesh(mesh));
}

/// The panel's deflection in color, its nodal lines (u = 0 by marching squares), its outline and the shaker.
fn paint_panel(
    painter: &egui::Painter,
    transform: &PlotTransform,
    d: &PanelDrawing,
    size: f64,
    paint: &dyn Fn(&str) -> Color32,
) {
    let (nx, ny) = (d.x.len(), d.y.len());
    let u = |i: usize, j: usize| -> f64 {
        let v = d.u[i * nx + j];
        if v.is_nan() { 0.0 } else { v }
    };
    let at = |x: f64, y: f64| -> Pos2 { transform.position_from_point(&PlotPoint::new(x, y)) };
    cells(
        painter,
        transform,
        &d.x,
        &d.y,
        |i, j| u(i, j) / size,
        (paint("mode.1"), paint("background"), paint("mode.0")),
    );
    let stroke = Stroke::new(1.5, paint("strong"));
    let cross = |a: (f64, f64, f64), b: (f64, f64, f64)| -> (f64, f64) {
        let t = a.2 / (a.2 - b.2);
        (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))
    };
    if d.peak > 0.0 {
        for i in 0..ny - 1 {
            for j in 0..nx - 1 {
                let c = [
                    (d.x[j], d.y[i], u(i, j)),
                    (d.x[j + 1], d.y[i], u(i, j + 1)),
                    (d.x[j + 1], d.y[i + 1], u(i + 1, j + 1)),
                    (d.x[j], d.y[i + 1], u(i + 1, j)),
                ];
                let mut hits = Vec::new();
                for k in 0..4 {
                    let (a, b) = (c[k], c[(k + 1) % 4]);
                    if (a.2 > 0.0) != (b.2 > 0.0) {
                        hits.push(cross(a, b));
                    }
                }
                for pair in hits.chunks(2) {
                    if pair.len() == 2 {
                        painter.line_segment([at(pair[0].0, pair[0].1), at(pair[1].0, pair[1].1)], stroke);
                    }
                }
            }
        }
    }
    let outline = vec![at(0.0, 0.0), at(d.a, 0.0), at(d.a, d.b), at(0.0, d.b), at(0.0, 0.0)];
    painter.add(egui::Shape::line(outline, Stroke::new(2.0, paint("structure"))));
    if let Some((x, y)) = d.shaker {
        let p = at(x, y);
        painter.circle(p, 8.0, paint("force"), Stroke::new(1.5, paint("background")));
    }
}

/// The slice: the landed sound at the drive's phase now (pushing in the force's color, pulling in the first mode
/// color's), the walls, the panel's section exaggerated, the incoming wave's way under sound, and its caption.
fn paint_slice(
    painter: &egui::Painter,
    transform: &PlotTransform,
    d: &SliceDrawing,
    size: f64,
    bend: f64,
    paint: &dyn Fn(&str) -> Color32,
) {
    let at = |x: f64, y: f64| -> Pos2 { transform.position_from_point(&PlotPoint::new(x, y)) };
    let (x0, x1) = (d.x[0], d.x[d.x.len() - 1]);
    let (dx, dz) = (d.x[1] - d.x[0], d.z[1] - d.z[0]);
    if let Some(p) = &d.p {
        cells(
            painter,
            transform,
            &d.x,
            &d.z,
            |i, j| p[i][j] / size,
            (paint("mode.0"), paint("background"), paint("force")),
        );
    }
    let wall = Stroke::new(4.0, paint("structure"));
    painter.line_segment([at(x0 - dx, 0.0), at(0.0, 0.0)], wall);
    painter.line_segment([at(d.a, 0.0), at(x1 + dx, 0.0)], wall);
    let depth = 0.06 * d.a; // the panel's largest deflection, drawn
    let section: Vec<Pos2> = d
        .section
        .x
        .iter()
        .zip(&d.section.y)
        .map(|(x, y)| at(*x, depth * y / bend))
        .collect();
    painter.add(egui::Shape::line(section, Stroke::new(3.0, paint("mass.0"))));
    if let Some(angle) = d.incoming {
        // the wave's way, toward the panel's middle from behind, at its angle from the normal
        let (s, c) = (angle.sin(), angle.cos());
        let length = 0.2 * d.a;
        let tip = (0.5 * d.a, -0.04 * d.a);
        let tail = (tip.0 - length * s, tip.1 - length * c);
        let head = 0.05 * d.a;
        let left = (tip.0 - head * (angle + 0.4).sin(), tip.1 - head * (angle + 0.4).cos());
        let right = (tip.0 - head * (angle - 0.4).sin(), tip.1 - head * (angle - 0.4).cos());
        let stroke = Stroke::new(2.0, paint("force"));
        let points: Vec<Pos2> = [tail, tip, left, tip, right].iter().map(|(x, y)| at(*x, *y)).collect();
        painter.add(egui::Shape::line(points, stroke));
    }
    let corner = at(x0, d.z[d.z.len() - 1] + dz / 2.0);
    painter.text(
        corner + egui::vec2(2.0, 2.0),
        egui::Align2::LEFT_TOP,
        &d.caption,
        egui::FontId::proportional(12.0),
        paint("muted"),
    );
    crate::shown::record("label", &d.caption);
}

impl Default for AcousticsPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for AcousticsPage {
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

    fn started(&self) -> bool {
        self.live.t > 0.0
    }

    fn has_defaults(&self) -> bool {
        true
    }

    fn defaults(&mut self) {
        let tab = self.state.tab;
        self.trial_box.unpick();
        self.setup(&AcousticsState::default(), false);
        self.state.tab = tab;
    }

    fn no_pluck(&self) -> String {
        "Nothing to pluck: Space starts the sound.".into()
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
        self.tab_view = None;
    }

    fn practice_state(&self) -> Option<&dyn std::any::Any> {
        Some(&self.state)
    }

    /// A practice problem's setup (or Defaults'): set up as it says, at rest (`load_setup`).
    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<AcousticsState>()
            .expect("Vibro-acoustics' setup is its state")
            .clone();
        self.trial_box.unpick();
        self.setup(&t, false);
    }

    fn step(&mut self, seconds: f64) {
        self.run_for(seconds);
    }

    fn sim_clock(&self) -> Option<(f64, f64)> {
        Some((self.page_t, self.state.speed))
    }

    fn set_speed(&mut self, speed: f64) -> bool {
        let Some(i) = crate::timing::speed_index(&SPEEDS, speed) else {
            return false;
        };
        self.state.speed = SPEEDS[i];
        true
    }

    fn frame(&mut self, dt: f64) {
        self.collect();
        if !self.running {
            return;
        }
        let wanted = dt * self.state.speed;
        let duration = wanted.min(self.budget.allows(wanted));
        let began = Instant::now();
        self.advance(duration);
        if duration > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), duration);
        }
        self.measure(false);
        self.after_step();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        self.collect();
        let paint = self.paint(theme);
        present::left("acoustics controls")
            .resizable(true)
            .default_size(250.0)
            .size_range(220.0..=400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui, &paint));
            });
        present::right("acoustics tabs")
            .resizable(true)
            .default_size(460.0)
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
