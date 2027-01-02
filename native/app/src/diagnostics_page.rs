//! Machinery diagnostics, ported (#689 item 14, port step 3): one machine run live, a shaft on two bearings driving a
//! pinion in a gearbox, watched by an accelerometer on the casing and two proximity probes at the disk, as
//! `gui/diagnostics.py` is. The run is `vib_models::live_machine`'s; what each panel shows is
//! `vib_models::diagnostics_views`'s (golden-checked against the Python); this binds the controls to the state
//! (`DiagnosticsTrial`) and draws.
//!
//! Left: the machine (the speed it heads for, the pinion's teeth, a gear fault, a bearing defect, a shaft fault, the
//! noise) and a run-up (to a speed over a time, Run up), then the Things to try (`native/data/diagnostics_page.json`,
//! the Python's). Center: the machine turning (`diagnostics_drawn`; press the casing to knock it), the run's speed,
//! clock and Knock, the accelerometer's record with each change marked, and what it's doing now. Right: Run-up (the
//! frequency and order maps a run-up builds, its 1X and 2X tracked against their steady curves), Gear & bearing (the
//! spectrum, round the mesh or the cepstrum, with the envelope's band; the envelope's spectrum), Shaft (the probes'
//! orbit, the 1X vector's polar trend, the 1X, 2X and 3X against the speed) and Theory, which points to the notes.
//! The disk's whirl past `TRIP` stops the run, as a machine's protection would; Start runs it again from rest.
//!
//! The tab showing is worked out afresh after a change, and as it runs: the Shaft tab every frame (its orbit and
//! trend are cheap, and at 4 a second the orbit jumped), Gear & bearing every `TAB_EVERY` s, as the Python's is, on
//! a worker (`gear_tab_view`: its spectra take about 8 ms, which made every 15th frame late), and
//! the run-up's maps, worked out from the whole run each time, as often as keeps them to a tenth of the time
//! (`maps_every`: every `MAPS_EVERY` s at first, less often as the run grows).
//!
//! Working on it: `tests/diagnostics_page.rs` runs it headless (a trial, a live fault, a knock, the band, a run-up,
//! a trip, a practice setup, every control named).

use crate::plots::Styled;
use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32, vec2};
use egui_plot::{HLine, LineStyle, PlotImage, PlotPoint, VLine};
use serde_json::Value;
use vib_models::diagnostics::{BearingFault, Casing, GearFault};
use vib_models::diagnostics_trials::{
    DiagnosticsTrial, PLAYBACK, RAMP, TAB_GEAR, TAB_RUNUP, TAB_SHAFT, TRIP, VIEW_CEPSTRUM, VIEW_MESH, VIEWS,
};
use vib_models::diagnostics_views::{
    self as view, GearView, MAP_DB, MAP_TOP_HZ, MAP_TOP_ORDER, MapImage, RunUpView, STRIP_S, ShaftView, TOP_HZ,
};
use vib_models::live_machine::{LiveMachine, SHAFT_FAULTS, ShaftFault};
use vib_models::plot::Curve;
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, number};

use crate::controls;
use crate::data::ThemeData;
use crate::diagnostics_drawn::machine;
use crate::jobs::Worker;
use crate::look::color;
use crate::page::Page;
use crate::plots::{dashed, dots, line, still};
use crate::present;
use crate::rich;
use crate::trials::{Run, TrialBox};

pub(crate) const DATA: &str = include_str!("../../data/diagnostics_page.json");
pub const TABS: [&str; 3] = ["Run-up", "Gear & bearing", "Shaft"];
pub const GEAR_FAULTS: [GearFault; 3] = [GearFault::None, GearFault::Eccentric, GearFault::Crack];
pub const BEARING_FAULTS: [BearingFault; 4] = [
    BearingFault::None,
    BearingFault::Outer,
    BearingFault::Inner,
    BearingFault::Ball,
];
const STEP: f64 = 0.02; // s: a test's step's slice
const TEXT_EVERY: f64 = 0.1; // s between the readout's rewrites
const TAB_EVERY: f64 = 0.25; // s (wall) between the tab's redraws as it runs
const MAPS_EVERY: f64 = 0.1; // s (wall) between the run-up's maps, at least
const MAPS_MOST: f64 = 1.0; // s (wall) between them, at most
const MAPS_SHARE: f64 = 0.1; // the share of the time the maps may take
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const STRIP_POINTS: usize = 2000;
const SPEED_RANGE: (f64, f64) = (0.0, 6000.0);
const BAND_RANGE: (f64, f64) = (100.0, 9000.0);
/// pyqtgraph's viridis at its stops: the maps' colors, dB below the peak from -MAP_DB to 0.
const VIRIDIS: [(u8, u8, u8); 5] = [
    (68, 1, 84),
    (59, 82, 139),
    (33, 145, 140),
    (94, 201, 98),
    (253, 231, 37),
];

/// A trial from the exported JSON (`core/plain.py`'s form of `DiagnosticsTrial`).
pub fn trial(v: &Value) -> DiagnosticsTrial {
    crate::data::trial(v)
}

fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

/// `v` (0 to 1) through viridis.
fn viridis(v: f64) -> Color32 {
    let x = v.clamp(0.0, 1.0) * (VIRIDIS.len() - 1) as f64;
    let i = (x.floor() as usize).min(VIRIDIS.len() - 2);
    let u = x - i as f64;
    let (a, b) = (VIRIDIS[i], VIRIDIS[i + 1]);
    let mix = |p: u8, q: u8| (p as f64 + (q as f64 - p as f64) * u).round() as u8;
    Color32::from_rgb(mix(a.0, b.0), mix(a.1, b.1), mix(a.2, b.2))
}

/// Every `k`th of each, at most `most` points.
fn thin(t: &[f64], x: &[f64], most: usize) -> Curve {
    let k = t.len().div_ceil(most).max(1);
    Curve::new(
        t.iter().step_by(k).copied().collect(),
        x.iter().step_by(k).copied().collect(),
    )
}

/// A tab's view, worked out afresh after a change or once its time has passed as it runs.
struct Cached<V> {
    view: Option<V>,
    at: Option<Instant>,
    stale: bool,
}

impl<V> Default for Cached<V> {
    fn default() -> Self {
        Self {
            view: None,
            at: None,
            stale: true,
        }
    }
}

impl<V> Cached<V> {
    /// Due: changed since, never drawn, or `every` s gone by as it runs.
    fn due(&self, running: bool, every: f64) -> bool {
        self.stale || self.view.is_none() || (running && self.at.is_none_or(|a| a.elapsed().as_secs_f64() >= every))
    }

    fn set(&mut self, v: V) {
        self.view = Some(v);
        self.at = Some(Instant::now());
        self.stale = false;
    }
}

pub struct DiagnosticsPage {
    pub live: LiveMachine,
    loaded: DiagnosticsTrial,    // the setup the machine came from (its fields no control shows)
    pub state: DiagnosticsTrial, // the controls' values over it: what Defaults and a practice spec read
    opening: DiagnosticsTrial,
    pub trials: Vec<DiagnosticsTrial>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    readout: String,
    text_at: f64,
    handled_at: Option<f64>,
    pub scrub: Option<f64>,
    budget: Budget,
    run_view: Cached<RunUpView>,
    gear_view: Cached<GearView>,
    gear_jobs: Worker<GearView>, // Gear & bearing worked out off the frame (about 8 ms over a full record)
    shaft_view: Cached<ShaftView>,
    maps: [Option<egui::TextureHandle>; 2], // the run-up's maps, made when its view is
    maps_made: bool,
    maps_every: f64, // s (wall) between the run-up's maps: MAPS_SHARE of the time, as the last took
    pub error: Option<String>,
}

impl DiagnosticsPage {
    /// Whether the Gear & bearing tab's worker is at a view not yet shown (the tests).
    pub fn gear_working(&self) -> bool {
        self.gear_jobs.busy()
    }

    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/diagnostics_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<DiagnosticsTrial> = list.iter().map(trial).collect();
        let trial_box = TrialBox::exported(
            list,
            trials.iter().map(|t| t.name.clone()).collect(),
            trials.iter().map(|t| t.note.clone()).collect(),
        );
        let tips = crate::trials::tips(&data);
        let first = trials[0].clone();
        let mut live = LiveMachine::new(first.shaft, first.casing(), 0.0).expect("the first trial's machine");
        live.live.trip = Some(TRIP);
        let mut page = Self {
            live,
            loaded: first.clone(),
            state: first.clone(),
            opening: first.clone(),
            trials,
            trial_box,
            tips,
            running: false,
            readout: String::new(),
            text_at: f64::NEG_INFINITY,
            handled_at: None,
            scrub: None,
            budget: Budget::default(),
            run_view: Cached::default(),
            gear_view: Cached::default(),
            gear_jobs: Worker::new(),
            shaft_view: Cached::default(),
            maps: [None, None],
            maps_made: false,
            maps_every: MAPS_EVERY,
            error: None,
        };
        page.apply(&first);
        page.opening = DiagnosticsTrial {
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

    /// Every tab worked out afresh when next shown.
    fn stale(&mut self) {
        self.run_view.stale = true;
        self.gear_view.stale = true;
        self.gear_jobs.cancel(); // what it was working out is of the machine before
        self.shaft_view.stale = true;
    }

    /// A setup: the machine as `t` says, from rest, a run-up queued if it asks for one (not started).
    fn apply(&mut self, t: &DiagnosticsTrial) {
        self.loaded = t.clone();
        self.state = DiagnosticsTrial {
            name: String::new(),
            note: String::new(),
            ..t.clone()
        };
        self.handled_at = None;
        self.start();
        if t.run {
            self.live.queue_run_up(t.run_to, t.run_s);
        }
    }

    /// A trial: set up and running.
    pub fn apply_trial(&mut self, t: &DiagnosticsTrial) {
        self.apply(t);
        self.running = true;
    }

    /// From rest as the controls say (running if it was; held there if not).
    fn start(&mut self) {
        self.live.casing = self.state.casing();
        self.live.fault = self.state.shaft;
        self.live.set_ramp(RAMP);
        let r = self.live.start(None, self.state.rpm);
        self.report(r);
        self.scrub = None;
        self.budget.forget();
        self.stale();
        self.write_texts();
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t());
        }
    }

    /// The casing as the controls set it, over the one running (its resonance and low mode kept).
    fn casing(&self) -> Casing {
        let c = self.state.casing();
        Casing {
            teeth: c.teeth,
            gear: c.gear,
            bearing_fault: c.bearing_fault,
            noise: c.noise,
            ..self.live.casing
        }
    }

    /// The speed box changed: the machine heads there.
    pub fn set_speed(&mut self, rpm: f64) {
        self.state.rpm = rpm;
        self.handled();
        self.live.set_ramp(RAMP);
        self.live.set_speed(rpm);
        self.stale();
    }

    /// A shaft fault as it runs: the motion carries on.
    pub fn set_shaft(&mut self, fault: ShaftFault) {
        self.state.shaft = fault;
        self.handled();
        let r = self.live.set_shaft(fault);
        self.report(r);
        self.stale();
    }

    /// The casing's boxes changed as it runs (teeth, a gear or bearing fault, the noise).
    pub fn set_casing(&mut self) {
        self.handled();
        let c = self.casing();
        self.live.set_casing(c);
        self.stale();
    }

    /// Run up (or down) from the speed now, as the Run-up boxes say.
    pub fn run_up(&mut self) {
        self.handled();
        self.live.run_up(self.state.run_to, self.state.run_s);
        self.state.rpm = self.state.run_to;
        self.running = true;
        self.scrub = None;
        self.stale();
    }

    pub fn knock(&mut self) {
        self.handled();
        self.live.knock();
        self.stale();
    }

    /// On by `duration` s; a slice under half the simulator's step rounds to none, so it takes one whole step.
    fn advance(&mut self, duration: f64) {
        let queued = self.live.queued;
        let r = crate::timing::stepping(|| self.live.advance(duration));
        if let Some(0) = self.report(r)
            && !self.live.live.tripped
        {
            let h = self.live.live.sim.step_size();
            if let Some(h) = self.report(h) {
                let r = crate::timing::stepping(|| self.live.advance(h));
                self.report(r);
            }
        }
        if let Some((rpm, _)) = queued
            && self.live.queued.is_none()
        {
            self.state.rpm = rpm; // a trial's run-up began: the box heads there too
        }
    }

    /// Run on by `duration` s of simulated time at once (tests and the parity check), in the Python's slices; a
    /// trip stops it there.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.live.t() + duration;
        while self.live.t() < end - 1e-9 && !self.live.live.tripped {
            let slice = (end - self.live.t()).min(STEP) + 1e-12;
            self.advance(slice);
            if self.error.is_some() {
                break;
            }
        }
        self.stale();
        self.after_run(true);
    }

    /// After a stretch of run: a trip stops it; the reader may have played; the readout follows.
    fn after_run(&mut self, now: bool) {
        if self.live.live.tripped && self.running {
            self.running = false;
            self.scrub = Some(self.live.t());
        }
        if let Some(at) = self.handled_at
            && self.live.t() - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
        if now || self.live.t() - self.text_at >= TEXT_EVERY || self.live.t() < self.text_at {
            self.write_texts();
        }
    }

    fn write_texts(&mut self) {
        self.readout = view::readout(&self.live);
        self.text_at = self.live.t();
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

    /// A labeled combo over `items`, the picked one's index in `at`; true if it changed.
    fn combo(ui: &mut egui::Ui, id: &str, label: &str, items: &[&str], at: &mut usize, tip: &str) -> bool {
        let l = ui.label(label);
        let before = *at;
        let r = egui::ComboBox::from_id_salt(id)
            .selected_text(items[(*at).min(items.len() - 1)])
            .show_ui(ui, |ui| {
                for (i, n) in items.iter().enumerate() {
                    ui.selectable_value(at, i, *n);
                }
            })
            .response
            .labelled_by(l.id);
        rich::tip(r, tip);
        ui.end_row();
        *at != before
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        crate::controls::heading(ui, "Machine");
        let tip = |k: &str| self.tip(k);
        let tips: HashMap<&str, String> = [
            "rpm", "teeth", "gear", "bearing", "shaft", "noise", "run_to", "run_s", "run_up",
        ]
        .into_iter()
        .map(|k| (k, tip(k)))
        .collect();
        let (mut speed, mut shaft, mut casing) = (false, false, false);
        egui::Grid::new("machine").num_columns(2).show(ui, |ui| {
            let mut rpm = self.state.rpm;
            if controls::Number::new("Speed:", &mut rpm, SPEED_RANGE)
                .digits(0)
                .suffix(" rpm")
                .tip(&tips["rpm"])
                .floor(1e-2)
                .show(ui)
            {
                self.state.rpm = rpm.round();
                speed = true;
            }
            let mut teeth = f64::from(self.state.teeth);
            if controls::Number::new("Pinion teeth:", &mut teeth, (8.0, 80.0))
                .digits(0)
                .tip(&tips["teeth"])
                .floor(1e-2)
                .show(ui)
            {
                self.state.teeth = teeth.round() as u32;
                casing = true;
            }
            let mut g = GEAR_FAULTS.iter().position(|f| *f == self.state.gear).unwrap_or(0);
            let names: Vec<&str> = GEAR_FAULTS.iter().map(|f| f.name()).collect();
            if Self::combo(ui, "gear", "Gear fault:", &names, &mut g, &tips["gear"]) {
                self.state.gear = GEAR_FAULTS[g];
                casing = true;
            }
            let mut b = BEARING_FAULTS
                .iter()
                .position(|f| *f == self.state.bearing)
                .unwrap_or(0);
            let names: Vec<&str> = BEARING_FAULTS.iter().map(|f| f.name()).collect();
            if Self::combo(ui, "bearing", "Bearing defect:", &names, &mut b, &tips["bearing"]) {
                self.state.bearing = BEARING_FAULTS[b];
                casing = true;
            }
            let mut s = SHAFT_FAULTS.iter().position(|f| *f == self.state.shaft).unwrap_or(0);
            let names: Vec<&str> = SHAFT_FAULTS.iter().map(|f| f.name()).collect();
            if Self::combo(ui, "shaft", "Shaft fault:", &names, &mut s, &tips["shaft"]) {
                self.state.shaft = SHAFT_FAULTS[s];
                shaft = true;
            }
            let mut noise = self.state.noise;
            if controls::Number::new("Noise:", &mut noise, (0.0, 5.0))
                .digits(2)
                .suffix(" m/s²")
                .tip(&tips["noise"])
                .floor(1e-2)
                .show(ui)
            {
                self.state.noise = (noise * 100.0).round() / 100.0;
                casing = true;
            }
        });
        if speed {
            self.set_speed(self.state.rpm);
        }
        if shaft {
            self.set_shaft(self.state.shaft);
        }
        if casing {
            self.set_casing();
        }
        ui.separator();
        crate::controls::heading(ui, "Run-up");
        let mut run_up = false;
        egui::Grid::new("run-up").num_columns(2).show(ui, |ui| {
            let mut to = self.state.run_to;
            if controls::Number::new("To:", &mut to, (60.0, 6000.0))
                .digits(0)
                .suffix(" rpm")
                .tip(&tips["run_to"])
                .floor(1e-2)
                .show(ui)
            {
                self.state.run_to = to.round();
            }
            let mut over = self.state.run_s;
            if controls::Number::new("Over:", &mut over, (1.0, 60.0))
                .digits(1)
                .suffix(" s")
                .tip(&tips["run_s"])
                .floor(1e-2)
                .show(ui)
            {
                self.state.run_s = (over * 10.0).round() / 10.0;
            }
            run_up = rich::tip(ui.button("Run up"), &tips["run_up"]).clicked();
            ui.end_row();
        });
        if run_up {
            self.run_up();
        }
        if let Some(e) = &self.error {
            ui.colored_label(Color32::RED, e);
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
        let scrubbed = self.scrub.filter(|t| *t < self.live.t() - 1e-9);
        let body = view::body(&self.live, scrubbed);
        let height = (ui.available_height() * 0.4).clamp(200.0, 380.0);
        if machine(ui, height, &body, &self.tip("body"), paint) {
            self.knock();
        }
        let knock_tip = self.tip("knock");
        let mut knocked = false;
        ui.horizontal_wrapped(|ui| {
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
            knocked = rich::tip(ui.button("Knock"), &knock_tip).clicked();
        });
        if knocked {
            self.knock();
        }
        self.strip(ui, paint, scrubbed);
        rich::label(ui, &self.readout.clone(), false);
    }

    fn strip(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let sv = view::strip(&self.live, STRIP_S);
        let end = sv.t.last().copied().unwrap_or(0.0).max(STRIP_S);
        let marks: Vec<f64> = self
            .live
            .live
            .edits
            .iter()
            .copied()
            .filter(|m| *m > end - STRIP_S)
            .collect();
        let lin = (false, false);
        let curve = thin(&sv.t, &sv.x, STRIP_POINTS);
        let h = present::rest(ui, present::READOUT_PX, 110.0); // the height left (#950, after B7)
        let scrub_at = scrubbed.or(self.scrub);
        let response = still(ui, "accelerometer", h, "Time (s)", "Accelerometer (m/s²)").show(ui, |p| {
            p.set_plot_bounds_x((end - STRIP_S)..=end);
            p.line(line("", &curve, paint("mass.0"), 1.0, lin));
            for m in &marks {
                p.vline(
                    VLine::new("change", *m)
                        .color(paint("faint"))
                        .styled(LineStyle::Dashed { length: 5.0 }),
                );
            }
            if let Some(s) = scrub_at {
                p.vline(VLine::new("", s).color(paint("strong")).width(1.5));
            }
            (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
        });
        if let Some(s) = scrub_at {
            crate::plots::scrub_diamond(ui, &response.transform, s, paint("strong"));
        }
        rich::tip(response.response.clone(), &self.tip("strip_plot"));
        let (pointer, pressed) = response.inner;
        if pressed
            && !self.running
            && let Some(at) = pointer
            && let Some(first) = self.live.signal().t.first()
        {
            self.scrub = Some(at.x.clamp(first.max(end - STRIP_S), self.live.t()));
        }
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
            self.stale();
        }
        ui.separator();
        match self.state.tab {
            TAB_RUNUP => self.run_up_tab(ui, paint),
            TAB_GEAR => self.gear_tab(ui, paint),
            TAB_SHAFT => self.shaft_tab(ui, paint),
            _ => {}
        }
    }

    /// The run-up's maps as pictures, remade with its view.
    fn map_pictures(&mut self, ctx: &egui::Context) {
        if self.maps_made {
            return;
        }
        let rv = self.run_view.view.as_ref().expect("the run-up's view");
        for (k, (m, name)) in [(&rv.frequency, "frequency map"), (&rv.order, "order map")]
            .into_iter()
            .enumerate()
        {
            self.maps[k] = m.as_ref().map(|m| {
                let (rows, cols) = (m.db.len(), m.db[0].len());
                let mut pixels = Vec::with_capacity(rows * cols);
                for row in m.db.iter().rev() {
                    // the texture's top row is the highest line
                    for v in row {
                        pixels.push(viridis((v + MAP_DB) / MAP_DB));
                    }
                }
                ctx.load_texture(
                    name,
                    egui::ColorImage::new([cols, rows], pixels),
                    egui::TextureOptions::NEAREST,
                )
            });
        }
        self.maps_made = true;
    }

    fn run_up_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        if self.run_view.due(self.running, self.maps_every) {
            let began = Instant::now();
            self.run_view.set(view::run_up(&self.live));
            let took = began.elapsed().as_secs_f64();
            self.maps_every = (took / MAPS_SHARE).clamp(MAPS_EVERY, MAPS_MOST);
            self.maps_made = false;
        }
        self.map_pictures(ui.ctx());
        let rv = self.run_view.view.clone().expect("the run-up's view");
        let rpm = self.live.rpm();
        let h = ((ui.available_height() - 110.0) / 3.0).clamp(120.0, 260.0);
        let map_tip = self.tip("map_plot");
        let span = rv.frequency.as_ref().map(|m| m.rpm);
        for (k, m, axis, top, id) in [
            (0, &rv.frequency, "Frequency (Hz)", MAP_TOP_HZ, "frequency map"),
            (1, &rv.order, "Order", MAP_TOP_ORDER, "order map"),
        ] {
            let texture = self.maps[k].as_ref().map(|t| t.id());
            let place = m.as_ref().map(|m: &MapImage| (m.rpm, m.axis));
            let strong = paint("strong");
            let mode = rv.mode_hz;
            let response = still(ui, id, present::grows(h), "Shaft speed (rpm)", axis)
                .x_unprefixed()
                .show(ui, move |p| {
                    if let (Some(id), Some(((r0, r1), (a0, a1)))) = (texture, place) {
                        p.image(PlotImage::new(
                            "",
                            id,
                            PlotPoint::new(0.5 * (r0 + r1), 0.5 * (a0 + a1)),
                            vec2((r1 - r0) as f32, (a1 - a0) as f32),
                        ));
                    }
                    if let Some((r0, r1)) = span {
                        p.set_plot_bounds_x(r0..=r1);
                        crate::plots::bounds_y(p, 0.0..=top);
                    }
                    if k == 0 {
                        p.hline(
                            HLine::new("", mode)
                                .color(strong)
                                .width(1.0)
                                .styled(LineStyle::Dashed { length: 5.0 }),
                        );
                    }
                    p.vline(VLine::new("", rpm).color(strong).width(1.5));
                });
            rich::tip(response.response, &map_tip);
        }
        colorbar(ui);
        let lin = (false, false);
        // in m/s², as the readout under it (#950 A11)
        let response = still(ui, "orders", present::grows(h), "Shaft speed (rpm)", "Amplitude (m/s²)")
            .x_unprefixed()
            .y_unprefixed()
            .legend()
            .show(ui, |p| {
                if let Some((r0, r1)) = span {
                    p.set_plot_bounds_x(r0..=r1);
                }
                for (k, (steady, track)) in [(&rv.steady_one, &rv.one), (&rv.steady_two, &rv.two)]
                    .into_iter()
                    .enumerate()
                {
                    let mass = paint(&format!("mass.{k}"));
                    let s = Curve::new(rv.steady_rpm.clone(), steady.clone());
                    p.line(dashed(&format!("{}X steady", k + 1), &s, mass, 1.5, lin));
                    let t = Curve::new(rv.rpm.clone(), track.clone());
                    // no band: held at a speed, the tracked values stack at one x and egui filled them as a wedge
                    p.line(line(&format!("{}X tracked", k + 1), &t, mass, 2.0, lin).allow_band(false));
                }
                p.vline(VLine::new("", rpm).color(paint("strong")).width(1.5));
            });
        rich::tip(response.response, &self.tip("orders_plot"));
        rich::label(ui, &rv.note, true);
    }

    fn gear_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let (view_tip, band_tip) = (self.tip("view"), self.tip("band"));
        let (was_view, was_band) = (self.state.view, (self.state.low, self.state.high));
        ui.horizontal_wrapped(|ui| {
            let r = egui::ComboBox::from_id_salt("spectrum view")
                .selected_text(VIEWS[self.state.view.min(2)])
                .show_ui(ui, |ui| {
                    for (i, v) in VIEWS.iter().enumerate() {
                        ui.selectable_value(&mut self.state.view, i, *v);
                    }
                })
                .response;
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Spectrum view"));
            rich::tip(r, &view_tip);
            rich::tip(ui.label("Band:"), &band_tip);
            for (value, name) in [
                (&mut self.state.low, "Envelope band from"),
                (&mut self.state.high, "Envelope band to"),
            ] {
                let r = ui.add(
                    egui::DragValue::new(value)
                        .range(BAND_RANGE.0..=BAND_RANGE.1)
                        .speed(5.0)
                        .max_decimals(0)
                        .custom_formatter(|v, _| box_text(v, 0))
                        .custom_parser(box_number)
                        .suffix(" Hz"),
                );
                r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, name));
                rich::tip(r, &band_tip);
                *value = value.round();
            }
        });
        if self.state.view != was_view || (self.state.low, self.state.high) != was_band {
            self.gear_view.stale = true;
            self.gear_jobs.cancel();
        }
        self.gear_tab_view();
        let gv = self.gear_view.view.clone().expect("the gear's view");
        let h = ((ui.available_height() - 80.0) / 2.0).clamp(140.0, 300.0);
        let lin = (false, false);
        let muted = paint("muted");
        let dotted = LineStyle::Dotted { spacing: 4.0 };
        let v = self.state.view;
        if v == VIEW_CEPSTRUM {
            let c = Curve::new(gv.quefrency.clone(), gv.cepstrum.clone());
            let response = still(ui, "cepstrum", present::grows(h), "Quefrency (s)", "Cepstrum").show(ui, |p| {
                p.line(line("", &c, paint("mass.0"), 1.2, lin));
                for r in &gv.rahmonics {
                    p.vline(VLine::new("", *r).color(muted).width(1.0).style(dotted));
                }
                if gv.ready {
                    p.vline(
                        VLine::new("", gv.mesh_period)
                            .color(muted)
                            .width(1.0)
                            .styled(LineStyle::Dashed { length: 5.0 }),
                    );
                }
            });
            rich::tip(response.response, &self.tip("cepstrum_plot"));
        } else {
            let floor = |a: &[f64]| a.iter().map(|v| v.max(1e-6)).collect::<Vec<_>>();
            let spec = Curve::new(gv.freqs.clone(), floor(&gv.amplitude));
            let side = Curve::new(gv.side_f.clone(), floor(&gv.side_a));
            let band = self.state.band();
            let band_color = paint("mass.1");
            let mesh_view = v == VIEW_MESH;
            let xs = if mesh_view && !gv.freqs.is_empty() {
                (gv.freqs[0], gv.freqs[gv.freqs.len() - 1])
            } else {
                (0.0, TOP_HZ)
            };
            let response = still(ui, "spectrum", present::grows(h), "Frequency (Hz)", "Amplitude (m/s²)")
                .logs(false, true)
                .show(ui, |p| {
                    p.set_plot_bounds_x(xs.0..=xs.1);
                    if !mesh_view {
                        let lo = gv.amplitude.iter().copied().fold(f64::INFINITY, f64::min).max(1e-6);
                        let hi = gv.amplitude.iter().copied().fold(0.0, f64::max).max(1e-5);
                        let (y0, y1) = (lo.log10() - 0.2, hi.log10() + 0.2);
                        p.polygon(
                            egui_plot::Polygon::new(
                                "",
                                egui_plot::PlotPoints::from(vec![
                                    [band.0, y0],
                                    [band.1, y0],
                                    [band.1, y1],
                                    [band.0, y1],
                                ]),
                            )
                            .fill_color(band_color.gamma_multiply(0.15))
                            .stroke(crate::look::stroke(2.0, band_color)),
                        );
                    }
                    p.line(line("", &spec, paint("mass.0"), 1.2, (false, true)));
                    for (i, m) in gv.mesh.iter().enumerate() {
                        if !mesh_view || i == 0 {
                            p.vline(VLine::new("", *m).color(muted).width(1.0).style(dotted));
                        }
                    }
                    p.points(dots("", &side, paint("force"), 4.5, true, (false, true)));
                });
            rich::tip(response.response, &self.tip("spectrum_plot"));
        }
        let env = Curve::new(gv.env_f.clone(), gv.env_a.clone());
        let side = Curve::new(gv.env_side_f.clone(), gv.env_side_a.clone());
        let response = still(ui, "envelope", present::grows(h), "Frequency (Hz)", "Envelope (m/s²)")
            .y_unprefixed()
            .show(ui, |p| {
                p.line(line("", &env, paint("mass.0"), 1.2, lin));
                for l in &gv.defect_lines {
                    p.vline(VLine::new("", *l).color(muted).width(1.0).style(dotted));
                }
                p.points(dots("", &side, paint("force"), 4.5, true, lin));
            });
        rich::tip(response.response, &self.tip("envelope_plot"));
        rich::label(ui, &gv.note, true);
    }

    /// The Gear & bearing view, worked out on the worker when due: the record, speed and casing moved in. Its
    /// refresh as the machine runs shows the last view until the new one comes (a frame or so later), so no frame
    /// carries its 8 ms; a view the reader's own change made stale (a trial, a step, the tab, the band), or the first,
    /// is waited for, so what they did shows on the frame they did it (and a headless run settles the same on any
    /// machine: a view landing frames later moved the layout past `Harness::run`'s steps on a slow runner).
    fn gear_tab_view(&mut self) {
        if let Some(v) = self.gear_jobs.heard().pop() {
            self.gear_view.view = Some(v);
        }
        if self.gear_view.due(self.running, TAB_EVERY) && !self.gear_jobs.busy() {
            let waited = self.gear_view.stale || self.gear_view.view.is_none();
            let (_, x) = self.live.recent(vib_models::live_machine::SIGNAL_S);
            let (speed, casing, band, which) = (
                self.live.rpm() / 60.0,
                self.live.casing,
                self.state.band(),
                self.state.view,
            );
            self.gear_jobs.ask(move |tell| {
                tell.say(view::gear_bearing_of(&x, speed, &casing, band, which));
            });
            self.gear_view.at = Some(Instant::now());
            self.gear_view.stale = false;
            if waited && let Some(v) = self.gear_jobs.wait().pop() {
                self.gear_view.view = Some(v);
            }
        }
        // Running, the refresh shows on a later frame, which the shell asks for at 60 a second anyway; paused (the
        // reader stopped it while one was out), it's waited for, once. The page asks for no frame of its own: a
        // repaint while its thread worked made a headless run's steps hang on the thread's timing (#1073 TST2).
        if self.gear_jobs.busy()
            && !self.running
            && let Some(v) = self.gear_jobs.wait().pop()
        {
            self.gear_view.view = Some(v);
        }
    }

    fn shaft_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        if self.shaft_view.due(self.running, 0.0) {
            self.shaft_view.set(view::shaft(&self.live));
        }
        let sv = self.shaft_view.view.clone().expect("the shaft's view");
        let lin = (false, false);
        let h = ((ui.available_height() - 60.0) / 2.0).clamp(150.0, 300.0);
        let half = (ui.available_width() - 8.0) / 2.0;
        ui.horizontal(|ui| {
            ui.allocate_ui(vec2(half, h), |ui| {
                let orbit = Curve::new(sv.orbit_x.clone(), sv.orbit_y.clone());
                let response = still(ui, "orbit", present::grows(h), "x (µm)", "y (µm)")
                    .x_unprefixed()
                    .y_unprefixed()
                    .with(|p| p.data_aspect(1.0).width(half))
                    .show(ui, |p| {
                        p.line(line("", &orbit, paint("mass.1"), 1.5, lin));
                    });
                rich::tip(response.response, &self.tip("orbit_plot"));
            });
            ui.allocate_ui(vec2(half, h), |ui| {
                let trend = Curve::new(sv.trend_re.clone(), sv.trend_im.clone());
                let n = sv.trend_re.len();
                let now = Curve::new(
                    sv.trend_re[n.saturating_sub(1)..].to_vec(),
                    sv.trend_im[n.saturating_sub(1)..].to_vec(),
                );
                let origin = Curve::new(vec![0.0], vec![0.0]);
                let response = still(ui, "trend", present::grows(h), "1X, real (µm)", "1X, imaginary (µm)")
                    .x_unprefixed()
                    .y_unprefixed()
                    .with(|p| p.data_aspect(1.0).width(half))
                    .show(ui, |p| {
                        p.line(line("", &trend, paint("mass.0"), 1.5, lin));
                        p.points(dots("", &origin, paint("muted"), 2.5, true, lin));
                        p.points(dots("", &now, paint("force"), 4.5, true, lin));
                    });
                rich::tip(response.response, &self.tip("trend_plot"));
            });
        });
        let response = still(ui, "bode", present::grows(h), "Shaft speed (rpm)", "Amplitude (µm)")
            .x_unprefixed()
            .y_unprefixed()
            .legend()
            .show(ui, |p| {
                for (k, y) in sv.orders.iter().enumerate() {
                    let c = Curve::new(sv.rpm[..y.len().min(sv.rpm.len())].to_vec(), y.clone());
                    p.line(line(&format!("{}X", k + 1), &c, paint(&format!("mass.{k}")), 1.5, lin));
                }
            });
        rich::tip(response.response, &self.tip("bode_plot"));
        rich::label(ui, &sv.note, true);
    }
}

/// The maps' color key, the Python's `ColorBarItem`: viridis from -MAP_DB to 0 dB below the peak.
fn colorbar(ui: &mut egui::Ui) {
    ui.horizontal(|ui| {
        ui.label(format!("−{}", number(MAP_DB, 3)));
        let (rect, _) = ui.allocate_exact_size(vec2(140.0, 10.0), egui::Sense::hover());
        let painter = ui.painter_at(rect);
        let n = 28;
        for k in 0..n {
            let x0 = rect.left() + rect.width() * k as f32 / n as f32;
            let x1 = rect.left() + rect.width() * (k + 1) as f32 / n as f32;
            painter.rect_filled(
                egui::Rect::from_min_max(egui::pos2(x0, rect.top()), egui::pos2(x1, rect.bottom())),
                0.0,
                viridis((k as f64 + 0.5) / n as f64),
            );
        }
        ui.label("0");
        ui.label("dB below the peak");
    });
}

impl Default for DiagnosticsPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for DiagnosticsPage {
    crate::page_methods!(trials, tab_names, practice, defaults, motion, scrub, step);

    fn set_running(&mut self, on: bool) {
        if on && self.live.live.tripped {
            self.start(); // tripped: Start runs it again from rest
        }
        self.running = on;
        let t = self.live.t();
        self.scrub = (!on && t > 0.0).then_some(t);
    }

    fn reset(&mut self) {
        self.running = false;
        self.start();
    }

    fn started(&self) -> bool {
        self.live.t() > 0.0
    }

    fn defaults(&mut self) {
        let setup = self.opening.clone(); // the tab too, as the Python's load_setup sets it
        self.error = None;
        self.apply(&setup);
        self.running = false;
        self.trial_box.unpick();
    }

    fn no_pluck(&self) -> String {
        "Nothing to pluck: Space starts the machine.".into()
    }

    fn set_tab(&mut self, i: usize) {
        self.state.tab = i.min(TABS.len() - 1);
        self.stale();
    }

    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<DiagnosticsTrial>()
            .expect("the Machinery diagnostics page's setup is its state");
        self.apply_trial(t);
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
        self.advance(duration);
        let ran = self.live.t() - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.after_run(false);
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        present::left("diagnostics controls")
            .resizable(true)
            .default_size(255.0)
            .size_range(220.0..=380.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("diagnostics tabs")
            .resizable(true)
            .default_size(460.0)
            .size_range(320.0..=680.0)
            .show(ui, |ui| {
                egui::ScrollArea::both()
                    .auto_shrink(false)
                    .show(ui, |ui| present::filled(ui, self.state.tab, |ui| self.tabs(ui, &paint)));
            });
        present::center(ui, |ui| self.center(ui, &paint));
    }
}
