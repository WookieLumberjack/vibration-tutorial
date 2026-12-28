//! Rotor measurements, ported (#689 item 14, port step 3) from `gui/rotor_measurements.py`: the Rotor builder's
//! rotor run up through its critical speeds and coasted down, measured as a machine is, by probes at its bearings and
//! transducers on its pedestals, the force never measured; then its criticals and their damping fitted from the 1X
//! vectors.
//!
//! Left: the system (a single mode, its natural frequency, damping and drive, the page's opening; or the Rotor
//! builder's rotor, whether it can be measured here, and a button to load one that can; a single mode hides the
//! probes' layout and distance, the shaft and the MAC tab), how it's measured (the probes, the top speed, the ramps,
//! the noise), the shaft's bow and runout, then the Things to try (`native/data/rotor_measurements_page.json`, the
//! Python's). Center: the rotor whirling in 3D (`builder_drawn::whirl_view`) beside the shown bearing end on (its
//! probes, the orbit they read, the keyphasor notch, the heavy spot and the bow the probes never see; a probe clicked
//! is checked), the speed and the clock, the bearing's raw signals with the keyphasor's pulses (scrubbed when
//! paused), and the readout. Right: a checkbox a sensor, grouped by bearing, each in its curves' color, the tracker,
//! the legs, compensation and integration; then Bode & polar, Fit (its band dragged on its plot; LSCF's and LSRF's
//! stabilization diagram and pole table, a pole picked by a click; the kept fits), MAC and Theory.
//!
//! The rotor is the Rotor builder's: the shell hands it over when the page shows (`Page::follow_rotor`) and takes
//! back a trial's (`Page::rotor`), as the Python's main window does. What the page shows is
//! `vib_models::rotor_measurements_views`' (golden-checked against the Python); this binds the controls to the state
//! (`MeasureState`) and draws. The swept fit runs on a thread of its own, its steps reported as it goes, as the
//! Python's worker does.
//!
//! Working on it: `tests/measurements_page.rs` (every control named, a run through and its fits, the tabs, the
//! sensors, a pick, kept fits and MACs, an incompatible rotor, the rotor handed over, Defaults, a practice setup).

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::time::Instant;

use eframe::egui::{self, Color32, Pos2, Sense, Stroke, vec2};
use egui_plot::{LineStyle, MarkerShape, PlotPoint, Polygon, Text, VLine};
use serde_json::Value;
use vib_models::builder_views as vb;
use vib_models::live_builder::MAX_STEP;
use vib_models::live_measurement::{LiveMeasurement, Stage};
use vib_models::plot::Curve;
use vib_models::rotor_builder::Rotor;
use vib_models::rotor_builder_trials as builder_trials;
use vib_models::rotor_fits::{ExactGrid, MAX_ORDER, Method, Weight};
use vib_models::rotor_measurements::{self as rm, Compatibility, Kind, Sensor};
use vib_models::rotor_measurements_trials::{
    self as trials, Drive, Layout, Legs, MeasureState, PLAYBACK, System, TAB_BODE, TAB_FIT, TAB_MAC, Tracking,
};
use vib_models::rotor_measurements_views::{
    self as view, EndView, FitView, KeptFit, KeptMac, MacView, Mark, MethodView, Pick, PolarGrid, Progress,
};
use vib_models::rotor_swept_fit::Forcing;
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, fixed, number};

use crate::builder_drawn;
use crate::builder_page::rotor_of;
use crate::controls;
use crate::data::ThemeData;
use crate::look::color;
use crate::page::Page;
use crate::plots::{dots, line, scrub_diamond, still};
use crate::present;
use crate::rich;
use crate::trials::{Ask, Run, TrialBox};

pub const DATA: &str = include_str!("../../data/rotor_measurements_page.json");
pub const TABS: [&str; 4] = ["Bode & polar", "Fit", "MAC", "Theory"];
pub const END_NAME: &str = "The bearing end on";
const WAVE_SECONDS: f64 = 0.5;
const SCRUB_SPAN: f64 = WAVE_SECONDS;
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const STEP: f64 = 0.02; // s: a test's step's slice
const LEGS_EVERY: usize = 6; // frames between looks at how far the legs have got (the tab's redraws)
const BAND_STEP: f64 = 10.0; // rpm: a dragged band's edges round to this
const BAND_REACH_PX: f32 = 6.0; // how near a press must be to take a band's edge
const POLE_REACH_PX: f32 = 8.0; // how near a click must be to pick a pole
const STAB_LIFT: f64 = 0.35; // the coast-down's poles, this much of a row up, beside the run-up's
const SHAFT: f64 = 0.4; // the end view's shaft disk, its radius over the orbit's reach
const KEPT_STYLES: [LineStyle; 3] = [
    LineStyle::Dotted { spacing: 3.0 },
    LineStyle::Dashed { length: 10.0 },
    LineStyle::Dashed { length: 3.0 },
]; // a kept MAC's, by layout
const THEORY: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run \
                      bar, or F1.</p>";
const SPEED_TIP: &str = "<p>How fast the run plays against real time.</p>";
const NO_RUN: &str = "No run: the rotor can't be measured here.";

/// The page's opening rotor and top speed: the Rotor builder's opening, which the shell hands over too.
fn opening_rotor() -> (Rotor, f64) {
    (builder_trials::opening_rotor(), builder_trials::opening().top_rpm)
}

/// What the "Load a rotor that can be measured" button loads (`COMPATIBLE`): the builder's opening at 3600 rpm.
fn compatible() -> (Rotor, f64) {
    (builder_trials::opening_rotor(), 3600.0)
}

fn text_of(v: &Value) -> String {
    v.as_str().unwrap_or_default().to_string()
}

/// A trial from the exported JSON (`core/plain.py`'s form of `MeasureState`): a field it leaves out, the default's.
pub fn trial(v: &Value) -> MeasureState {
    let d = MeasureState::default();
    let f = |k: &str, x: f64| v[k].as_f64().unwrap_or(x);
    let b = |k: &str, x: bool| v[k].as_bool().unwrap_or(x);
    let u = |k: &str, x: usize| v[k].as_u64().map_or(x, |n| n as usize);
    let key = |k: &str| v[k].as_str().unwrap_or_default().to_string();
    MeasureState {
        name: text_of(&v["name"]),
        note: text_of(&v["note"]),
        system: System::from_key(&key("system")).unwrap_or(d.system),
        fn_: f("fn", d.fn_),
        zeta: f("zeta", d.zeta),
        drive: Drive::from_key(&key("drive")).unwrap_or(d.drive),
        rotor: (!v["rotor"].is_null()).then(|| rotor_of(&v["rotor"])),
        top_rpm: v["top_rpm"].as_f64(),
        layout: Layout::from_key(&key("layout")).unwrap_or(d.layout),
        angles: v["angles"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|p| (p[0].as_f64().unwrap_or(0.0), p[1].as_f64().unwrap_or(0.0)))
                    .collect()
            })
            .unwrap_or_default(),
        distance: f("distance", d.distance),
        bow: f("bow", d.bow),
        bow_angle: f("bow_angle", d.bow_angle),
        runout: f("runout", d.runout),
        scratch: f("scratch", d.scratch),
        noise: f("noise", d.noise),
        accel: f("accel", d.accel),
        decel: f("decel", d.decel),
        settling: f("settling", d.settling),
        tracking: Tracking::from_key(&key("tracking")).unwrap_or(d.tracking),
        legs: Legs::from_key(&key("legs")).unwrap_or(d.legs),
        checked: v["checked"]
            .as_array()
            .map(|a| a.iter().filter_map(Value::as_u64).map(|k| k as usize).collect())
            .unwrap_or(d.checked.clone()),
        sensor: u("sensor", d.sensor),
        compensate: b("compensate", d.compensate),
        integrate: b("integrate", d.integrate),
        weight: Weight::ALL
            .into_iter()
            .find(|w| w.key() == key("weight"))
            .unwrap_or(d.weight),
        method: Method::from_key(&key("method")).unwrap_or(d.method),
        forcing: Forcing::ALL
            .into_iter()
            .find(|w| w.key() == key("forcing"))
            .unwrap_or(d.forcing),
        band_lo: f("band_lo", d.band_lo),
        band_hi: f("band_hi", d.band_hi),
        tab: u("tab", d.tab),
        playback: u("playback", d.playback),
    }
}

/// Whether a field the run depends on changed (`RUN_FIELDS`): the run starts again, held.
fn run_changed(a: &MeasureState, b: &MeasureState) -> bool {
    (a.system, a.fn_, a.zeta, a.drive, a.layout, a.distance) != (b.system, b.fn_, b.zeta, b.drive, b.layout, b.distance)
        || a.angles != b.angles
        || (a.bow, a.bow_angle, a.runout, a.scratch, a.noise) != (b.bow, b.bow_angle, b.runout, b.scratch, b.noise)
        || (a.accel, a.decel, a.settling) != (b.accel, b.decel, b.settling)
}

/// Whether a change drops the poles picked (`_on_field`: the band, the method, the forcing, the weight, the legs, the
/// tracker).
fn picks_changed(a: &MeasureState, b: &MeasureState) -> bool {
    (a.band_lo, a.band_hi) != (b.band_lo, b.band_hi)
        || (a.method, a.forcing, a.weight, a.legs, a.tracking) != (b.method, b.forcing, b.weight, b.legs, b.tracking)
}

/// What a fit was made from (`_fit_key`): the state, the picks and how far the legs had got.
#[derive(Clone, Debug, PartialEq)]
struct FitKey {
    state: MeasureState,
    picks: Vec<Pick>,
    legs: Vec<(Stage, usize)>,
}

/// What the exact modes were worked out for: the run's rotor, its sensors and its top speed.
type GridKey = (Rotor, Vec<Sensor>, f64);

/// What the swept fit's thread says.
enum Said {
    Step(String, Vec<view::Curve>),
    Done(Box<(FitKey, FitView)>),
}

/// The swept fit, off the frame (`Recompute`): asked once for a key, stopped when another is asked.
struct Swept {
    key: FitKey,
    stop: Arc<AtomicBool>,
    said: Receiver<Said>,
}

impl Drop for Swept {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// A band dragged on the Fit plot: which part, and the band and the pointer when it was taken.
#[derive(Clone, Copy, Debug)]
enum BandPart {
    Low,
    High,
    Whole,
}

pub struct MeasurementsPage {
    /// The Rotor builder's rotor, as last handed over (or a trial's, handed back).
    pub rotor: Rotor,
    /// rpm: the run's top speed (the builder's unless the reader or a trial set it).
    pub top: f64,
    /// rpm: the builder's top speed, as last handed over.
    builders_top: f64,
    /// The controls' values: the page's practice state (its rotor a trial's, or None; its top `top`).
    pub state: MeasureState,
    pub live: Option<LiveMeasurement>,
    pub trials: Vec<MeasureState>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    handled_at: Option<f64>,
    /// Poles picked on the stabilization diagram or the pole table.
    pub picks: Vec<Pick>,
    frames: usize,
    legs_seen: Vec<(Stage, usize)>,
    fit: Option<(FitKey, FitView)>,
    /// The last fit drawn, kept while the swept fit's thread makes the next.
    pub fit_shown: Option<FitView>,
    swept: Option<Swept>,
    pub step_text: String,
    step_curves: Vec<view::Curve>,
    pub kept: Vec<KeptFit>,
    /// MACs kept, one a probe layout, in the order kept.
    pub kept_mac: Vec<KeptMac>,
    grid: Option<(GridKey, ExactGrid)>,
    /// The controls' rotor and top speed, and whether it can be measured: a Campbell sweep, worked out on a change
    /// only (#911).
    compat: Option<((Rotor, f64), Compatibility)>,
    /// Paused: the time the end view is drawn at, scrubbed back on the waves.
    pub scrub: Option<f64>,
    end_reach: f64,
    end_probes: Vec<f64>,
    band_drag: Option<(BandPart, (f64, f64), f64)>,
    link: Option<&'static str>,
    budget: Budget,
}

impl MeasurementsPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/rotor_measurements_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<MeasureState> = list.iter().map(trial).collect();
        let asks = list.iter().map(|t| Ask::from_json(&t["predict"])).collect();
        let trial_box = TrialBox::new(
            trials.iter().map(|t| t.name.clone()).collect(),
            trials.iter().map(|t| t.note.clone()).collect(),
            asks,
        );
        let tips = data["tips"]
            .as_object()
            .map(|o| o.iter().map(|(k, v)| (k.clone(), text_of(v))).collect())
            .unwrap_or_default();
        let (rotor, top) = opening_rotor();
        let mut page = Self {
            rotor,
            top,
            builders_top: top,
            state: MeasureState::opening(),
            live: None,
            trials,
            trial_box,
            tips,
            running: false,
            handled_at: None,
            picks: Vec::new(),
            frames: 0,
            legs_seen: Vec::new(),
            fit: None,
            fit_shown: None,
            swept: None,
            step_text: String::new(),
            step_curves: Vec::new(),
            kept: Vec::new(),
            kept_mac: Vec::new(),
            grid: None,
            compat: None,
            scrub: None,
            end_reach: 0.0,
            end_probes: Vec::new(),
            band_drag: None,
            link: None,
            budget: Budget::default(),
        };
        page.apply(&MeasureState::opening());
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    // ------------------------------------------------------------- the state

    /// A setup: its rotor handed to the Rotor builder, its settings, its run from slow roll, held (`_apply`).
    pub fn apply(&mut self, t: &MeasureState) {
        if let Some(r) = &t.rotor {
            self.rotor = r.clone();
            self.top = t.top_rpm.unwrap_or(self.top);
            self.builders_top = self.top; // the shell hands it to the builder (`rotor_requested`)
        } else if let Some(top) = t.top_rpm {
            self.top = top;
        }
        self.state = MeasureState {
            name: String::new(),
            note: String::new(),
            top_rpm: Some(self.top),
            ..t.clone()
        };
        self.picks.clear();
        self.handled_at = None;
        self.reset_run();
    }

    /// A Thing to try: set up and its run started (`apply_trial`).
    pub fn apply_trial(&mut self, t: &MeasureState) {
        self.apply(t);
        if self.live.is_some() {
            self.running = true;
        }
    }

    /// What's measured: the single mode, or the Rotor builder's rotor.
    pub fn run_rotor(&self) -> Rotor {
        trials::run_rotor(&self.state, &self.rotor)
    }

    /// `rm::compatibility` of the rotor and top speed the controls show, worked out again only when either changes.
    fn compatibility(&mut self) -> Compatibility {
        let key = (self.run_rotor(), trials::run_top(&self.state, self.top));
        match &self.compat {
            Some((k, c)) if *k == key => c.clone(),
            _ => {
                let c = rm::compatibility(&key.0, key.1);
                self.compat = Some((key, c.clone()));
                c
            }
        }
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.run_t());
        }
    }

    fn run_t(&self) -> f64 {
        self.live.as_ref().map_or(0.0, |l| l.live.t())
    }

    /// The sensors checked and the one shown, kept to the sensors there are (`_fill_sensors`).
    fn fit_sensors(&mut self) {
        let n = trials::sensor_names(&self.state, &self.run_rotor()).len();
        let s = &mut self.state;
        s.checked.retain(|k| *k < n);
        if s.checked.is_empty() && n > 0 {
            s.checked = vec![0];
        }
        if s.sensor >= n {
            s.sensor = s.checked.first().copied().unwrap_or(0);
        }
    }

    /// The run again from slow roll as the controls say, held until started (`_reset_run`).
    pub fn reset_run(&mut self) {
        self.running = false;
        self.scrub = None;
        self.fit_sensors();
        self.state.top_rpm = Some(self.top);
        let rotor = self.run_rotor();
        let top = trials::run_top(&self.state, self.top);
        self.live = trials::live(&self.state, &rotor, top).ok().flatten();
        if let (Some(run), Some(((r, t), c))) = (&self.live, &self.compat) {
            run.knows(r, *t, c);
        }
        self.fit = None;
        self.swept = None;
        self.step_curves.clear();
        self.step_text.clear();
        self.legs_seen.clear();
        self.end_reach = 0.0;
        self.budget.forget();
    }

    /// The controls changed from `before` (`_on_field`).
    fn changed(&mut self, before: &MeasureState) {
        if run_changed(before, &self.state) {
            self.handled();
            self.reset_run();
            return;
        }
        if picks_changed(before, &self.state) {
            self.picks.clear();
        }
        if *before != self.state {
            self.fit = None;
        }
    }

    /// The run's top speed set here (`_on_top`): the run starts again, held.
    pub fn set_top(&mut self, top: f64) {
        self.top = top;
        self.handled();
        self.reset_run();
    }

    /// The shown bearing's probes set to `pair` (custom angles, `_on_angle`).
    pub fn set_angles(&mut self, pair: (f64, f64)) {
        let Some(run) = &self.live else { return };
        let mut pairs = trials::angles(&self.state, &self.run_rotor());
        let b = view::shown_bearing(run, &self.state);
        if b < pairs.len() {
            pairs[b] = pair;
        }
        self.state.angles = pairs;
        self.handled();
        self.reset_run();
    }

    /// A sensor checked or not (`_on_sensor_toggled`): never none; the last one checked is the one shown.
    pub fn toggle_sensor(&mut self, k: usize) {
        let s = &mut self.state;
        let mut now = s.checked.clone();
        if let Some(i) = now.iter().position(|x| *x == k) {
            now.remove(i);
        } else {
            now.push(k);
            now.sort_unstable();
        }
        if now.is_empty() {
            return;
        }
        let added = !s.checked.contains(&k);
        s.checked = now;
        if added {
            s.sensor = k;
        } else if !s.checked.contains(&s.sensor) {
            s.sensor = *s.checked.last().unwrap();
        }
        self.picks.clear();
        self.fit = None;
    }

    /// A probe clicked on the end view (`_on_probe_clicked`): checked, and the one drawn.
    pub fn click_probe(&mut self, i: usize) {
        let Some(run) = &self.live else { return };
        let b = view::shown_bearing(run, &self.state);
        let probes: Vec<usize> = view::bearing_sensors(run, b)
            .into_iter()
            .filter(|k| run.sensors[*k].kind == Kind::Probe)
            .collect();
        let Some(&k) = probes.get(i) else { return };
        if self.state.checked.contains(&k) {
            self.state.sensor = k;
        } else {
            self.toggle_sensor(k);
        }
    }

    /// A pole picked, or dropped if it was (`_toggle_pick`).
    pub fn toggle_pick(&mut self, key: Pick) {
        if let Some(i) = self.picks.iter().position(|p| *p == key) {
            self.picks.remove(i);
        } else {
            self.picks.push(key);
        }
        self.fit = None;
    }

    /// The fit shown, kept under the table (`keep_fit`).
    pub fn keep_fit(&mut self) {
        let (Some(run), Some(fv)) = (&self.live, &self.fit_shown) else {
            return;
        };
        let k = view::keep(run, &self.state, fv, self.kept.len() + 1);
        self.kept.push(k);
    }

    /// The MAC shown, kept under its probes' layout, replacing that layout's last (`keep_mac`).
    pub fn keep_mac(&mut self) {
        let Some(mv) = self.mac() else { return };
        if mv.curves.is_empty() {
            return;
        }
        let k = view::keep_mac(&mv, &self.state);
        if let Some(i) = self.kept_mac.iter().position(|m| m.layout == k.layout) {
            self.kept_mac[i] = k;
        } else {
            if self.kept_mac.len() == KEPT_STYLES.len() {
                self.kept_mac.remove(0); // the oldest makes room
            }
            self.kept_mac.push(k);
        }
    }

    // ------------------------------------------------------------- the run

    /// How far each leg has got (`_legs_now`).
    fn legs_now(&self) -> Vec<(Stage, usize)> {
        self.live
            .as_ref()
            .map(|r| r.legs.iter().map(|g| (g.stage, g.dft.len())).collect())
            .unwrap_or_default()
    }

    fn advance(&mut self, duration: f64) {
        let Some(run) = self.live.as_mut() else { return };
        if run.advance(duration) == 0 && !run.finished() {
            run.advance(MAX_STEP);
        }
    }

    fn after_step(&mut self) {
        self.frames += 1;
        if self.frames.is_multiple_of(LEGS_EVERY) || self.live.as_ref().is_some_and(|r| r.finished()) {
            self.legs_seen = self.legs_now();
        }
        if let Some(at) = self.handled_at
            && self.run_t() - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
        if self.running && self.live.as_ref().is_some_and(|r| r.finished()) {
            self.running = false;
            self.scrub = Some(self.run_t());
        }
    }

    /// Run on by `duration` s of the run at once (tests and the parity check), in slices.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.run_t() + duration;
        while self.live.as_ref().is_some_and(|r| !r.finished()) && self.run_t() < end - 1e-9 {
            let slice = STEP.min(end - self.run_t());
            self.advance(slice);
            self.after_step();
        }
        self.legs_seen = self.legs_now();
    }

    /// Run to the end (tests).
    pub fn run_through(&mut self) {
        while self.live.as_ref().is_some_and(|r| !r.finished()) {
            self.advance(1.0);
        }
        self.legs_seen = self.legs_now();
        self.running = false;
    }

    // ------------------------------------------------------------- the fits

    fn fit_key(&self) -> FitKey {
        FitKey {
            state: self.state.clone(),
            picks: self.picks.clone(),
            legs: self.legs_seen.clone(),
        }
    }

    /// The swept fit's thread's news: its steps as they come, its fit when done (`_on_step`, `_on_fitted`).
    fn hear(&mut self) {
        let Some(swept) = &self.swept else { return };
        let mut done = None;
        while let Ok(said) = swept.said.try_recv() {
            match said {
                Said::Step(text, curves) => {
                    self.step_text = text;
                    if !curves.is_empty() {
                        self.step_curves = curves;
                    }
                }
                Said::Done(fit) => done = Some(*fit),
            }
        }
        if let Some((key, fv)) = done {
            self.swept = None;
            self.step_text.clear();
            self.step_curves.clear();
            if key == self.fit_key() {
                self.fit_shown = Some(fv.clone());
                self.fit = Some((key, fv));
            }
        }
    }

    /// The fit for the controls as they are (`_current_fit`): worked out here, or, the swept fit, asked of its
    /// thread, the last one shown meanwhile (None: none yet).
    pub fn current_fit(&mut self) -> Option<FitView> {
        self.hear();
        let run = self.live.as_ref()?;
        let key = self.fit_key();
        if let Some((k, fv)) = &self.fit
            && *k == key
        {
            return Some(fv.clone());
        }
        let data = view::fit_data(run, &self.state);
        let picks = (!self.picks.is_empty()).then(|| self.picks.clone());
        if self.state.method == Method::Swept {
            if self.swept.as_ref().is_none_or(|s| s.key != key) {
                let ks = view::checked(run, &self.state);
                let labels: Vec<String> = run.sensors.iter().map(|s| s.label()).collect();
                self.ask_swept(key, data, picks, ks, labels);
            }
            return self.fit_shown.clone();
        }
        let fv = view::fit_from(&data, &self.state, picks.as_deref(), &mut |_| true).ok()?;
        self.fit_shown = Some(fv.clone());
        self.fit = Some((key, fv.clone()));
        Some(fv)
    }

    fn ask_swept(
        &mut self,
        key: FitKey,
        data: view::FitData,
        picks: Option<Vec<Pick>>,
        ks: Vec<usize>,
        labels: Vec<String>,
    ) {
        self.swept = None; // the last one stops
        let (tx, rx) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        let state = self.state.clone();
        let asked = key.clone();
        std::thread::spawn(move || {
            let mut report = |p: Progress| {
                let curves = match &p {
                    Progress::Step(step) if !step.curves.is_empty() => view::step_curves(step, &ks, &labels),
                    _ => Vec::new(),
                };
                let _ = tx.send(Said::Step(view::step_text(&p), curves));
                !stopped.load(Ordering::Relaxed)
            };
            if let Ok(fv) = view::fit_from(&data, &state, picks.as_deref(), &mut report) {
                let _ = tx.send(Said::Done(Box::new((asked, fv))));
            }
        });
        self.swept = Some(Swept { key, stop, said: rx });
    }

    /// Wait for the swept fit's thread (tests and the parity check).
    pub fn settle(&mut self) {
        let _ = self.current_fit();
        while self.swept.is_some() {
            std::thread::sleep(std::time::Duration::from_millis(20));
            self.hear();
        }
    }

    /// The MAC view for the run and the fit shown (`_draw_mac`), its exact modes worked out once a rotor.
    pub fn mac(&mut self) -> Option<MacView> {
        let fv = self.current_fit();
        let run = self.live.as_ref()?;
        let key = (run.live.rotor.clone(), run.sensors.clone(), run.top);
        if self.grid.as_ref().is_none_or(|(k, _)| *k != key) {
            let grid = view::exact_grid(&run.live.rotor, &run.sensors, run.top);
            self.grid = Some((key, grid));
        }
        let grid = &self.grid.as_ref()?.1;
        let (found, names) = fv.map(|f| (f.found, f.found_names)).unwrap_or_default();
        Some(view::mac_view(run, &self.state, grid, &found, &names))
    }

    // ------------------------------------------------------------- drawing

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let mut names: Vec<String> = [
            "force",
            "structure",
            "muted",
            "strong",
            "faint",
            "fit",
            "background",
            "grey",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        names.extend((0..8).map(|i| format!("mass.{i}")));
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

    /// A combo box of `items` named `name`: whether it changed.
    fn pick<T: Copy + PartialEq>(
        ui: &mut egui::Ui,
        name: &str,
        value: &mut T,
        items: &[T],
        text: impl Fn(T) -> String,
        tip: &str,
    ) -> bool {
        let before = *value;
        let r = egui::ComboBox::from_id_salt(("measure", name))
            .selected_text(text(before))
            .show_ui(ui, |ui| {
                for it in items {
                    ui.selectable_value(value, *it, text(*it));
                }
            })
            .response;
        let title = name.to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::ComboBox, true, &title));
        rich::tip(r, tip);
        *value != before
    }

    // ------------------------------------------------------------- the left: the controls

    fn controls(&mut self, ui: &mut egui::Ui) {
        let before = self.state.clone();
        let tip = |k: &str| self.tip(k);
        let tips: HashMap<&str, String> = [
            "system",
            "fn",
            "zeta",
            "drive",
            "layout",
            "angle",
            "distance",
            "accel",
            "decel",
            "noise",
            "bow",
            "bow_angle",
            "runout",
            "scratch",
            "load",
            "builder_link",
            "trials",
        ]
        .into_iter()
        .map(|k| (k, tip(k)))
        .collect();
        let top_tip = self
            .tip("top")
            .replace("{}", &format!("{} rpm", number(self.builders_top, 6)));
        let single = self.state.system == System::Single;
        let c = self.compatibility();
        let mut load = false;
        let mut top = self.top;
        let mut pair: Option<(f64, f64)> = None;
        ui.strong("System");
        egui::Grid::new("measure system").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            ui.label("Measure:");
            Self::pick(
                ui,
                "Measure",
                &mut s.system,
                System::ALL,
                |m| m.name().into(),
                &tips["system"],
            );
            ui.end_row();
            if single {
                controls::Number::new("Natural freq.:", &mut s.fn_, (600.0, 12000.0))
                    .digits(0)
                    .suffix(" rpm")
                    .tip(&tips["fn"])
                    .floor(1.0)
                    .show(ui);
                controls::Number::new("Damping:", &mut s.zeta, (0.2, 20.0))
                    .digits(1)
                    .suffix(" %")
                    .tip(&tips["zeta"])
                    .floor(1.0)
                    .show(ui);
                ui.label("Drive:");
                Self::pick(
                    ui,
                    "Drive",
                    &mut s.drive,
                    Drive::ALL,
                    |m| m.name().into(),
                    &tips["drive"],
                );
                ui.end_row();
            }
        });
        if !single {
            self.builder_link(ui, &tips["builder_link"]);
        }
        rich::label(ui, &view::compatibility_text(&c), true);
        if !c.ok() {
            load = rich::tip(ui.button("Load a rotor that can be measured"), &tips["load"]).clicked();
        }
        ui.separator();

        ui.strong("Measurement");
        let custom = !single && self.state.layout == Layout::Custom;
        let shown_pair = self.live.as_ref().and_then(|run| {
            let b = view::shown_bearing(run, &self.state);
            run.setup.angles.get(b).copied()
        });
        egui::Grid::new("measure measurement").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            if !single {
                ui.label("Probes:");
                Self::pick(
                    ui,
                    "Probes",
                    &mut s.layout,
                    Layout::ALL,
                    |m| m.name().into(),
                    &tips["layout"],
                );
                ui.end_row();
                if custom && let Some((mut a, mut b)) = shown_pair {
                    let was = (a, b);
                    controls::Number::new("Probe 1:", &mut a, (-180.0, 180.0))
                        .digits(0)
                        .suffix("°")
                        .tip(&tips["angle"])
                        .floor(1.0)
                        .show(ui);
                    controls::Number::new("Probe 2:", &mut b, (-180.0, 180.0))
                        .digits(0)
                        .suffix("°")
                        .tip(&tips["angle"])
                        .floor(1.0)
                        .show(ui);
                    if (a, b) != was {
                        pair = Some((a, b));
                    }
                }
                controls::Number::new("From bearing:", &mut s.distance, (-500.0, 500.0))
                    .digits(0)
                    .suffix(" mm")
                    .tip(&tips["distance"])
                    .floor(1.0)
                    .show(ui);
                controls::Number::new("Top speed:", &mut top, (500.0, 60000.0))
                    .digits(0)
                    .suffix(" rpm")
                    .tip(&top_tip)
                    .floor(1.0)
                    .show(ui);
            }
            controls::Number::new("Run-up:", &mut s.accel, (10.0, 2000.0))
                .digits(0)
                .suffix(" rpm/s")
                .tip(&tips["accel"])
                .floor(1.0)
                .show(ui);
            controls::Number::new("Coast-down:", &mut s.decel, (10.0, 2000.0))
                .digits(0)
                .suffix(" rpm/s")
                .tip(&tips["decel"])
                .floor(1.0)
                .show(ui);
            controls::Number::new("Noise:", &mut s.noise, (0.0, 20.0))
                .digits(2)
                .suffix(" µm")
                .tip(&tips["noise"])
                .floor(1.0)
                .show(ui);
        });
        if !single {
            ui.separator();
            ui.strong("The shaft");
            egui::Grid::new("measure shaft").num_columns(2).show(ui, |ui| {
                let s = &mut self.state;
                controls::Number::new("Bow:", &mut s.bow, (0.0, 200.0))
                    .digits(1)
                    .suffix(" µm")
                    .tip(&tips["bow"])
                    .floor(1.0)
                    .show(ui);
                controls::Number::new("Bow at:", &mut s.bow_angle, (-180.0, 180.0))
                    .digits(0)
                    .suffix("°")
                    .tip(&tips["bow_angle"])
                    .floor(1.0)
                    .show(ui);
                controls::Number::new("Runout:", &mut s.runout, (0.0, 50.0))
                    .digits(1)
                    .suffix(" µm")
                    .tip(&tips["runout"])
                    .floor(1.0)
                    .show(ui);
                controls::Number::new("Scratch:", &mut s.scratch, (0.0, 50.0))
                    .digits(1)
                    .suffix(" µm")
                    .tip(&tips["scratch"])
                    .floor(1.0)
                    .show(ui);
            });
        }
        if self.state.system == System::Single && self.state.tab == TAB_MAC {
            self.state.tab = TAB_BODE; // a single mode has no MAC tab
        }
        if load {
            let (r, t) = compatible();
            self.rotor = r;
            self.top = t;
            self.builders_top = t;
            self.reset_run();
        } else if top != self.top {
            self.set_top(top);
        } else if let Some(p) = pair {
            self.set_angles(p);
        } else {
            self.changed(&before);
        }
        ui.separator();
        let runs = self.trial_box.ui(ui, &tips["trials"]);
        self.act(runs);
    }

    /// "The rotor is the Rotor builder's: change it there.", its link showing the builder (`builder_requested`).
    fn builder_link(&mut self, ui: &mut egui::Ui, text: &str) {
        let (head, rest) = text.split_once("<a").unwrap_or((text, ""));
        let (link, tail) = rest
            .split_once('>')
            .and_then(|(_, r)| r.split_once("</a>"))
            .unwrap_or(("", rest));
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.label(egui::RichText::new(head).weak());
            if !link.is_empty() && ui.link(link).clicked() {
                self.link = Some("rotor_builder_page");
            }
            ui.label(egui::RichText::new(tail).weak());
        });
    }

    fn act(&mut self, runs: Vec<Run>) {
        for run in runs {
            if let Run::Trial(i) = run {
                let t = self.trials[i].clone();
                self.apply_trial(&t);
            }
        }
    }

    // ------------------------------------------------------------- the center

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let scrubbed = self.scrub.filter(|t| *t < self.run_t() - 1e-9);
        let rotor = self.run_rotor();
        // the Python's center column: the body 3 parts, the waves 2, the rows between
        let body_h = ((ui.available_height() - 90.0) * 0.6).clamp(200.0, 460.0);
        let width = ui.available_width();
        let frame = vb::whirl_view(self.live.as_ref().map(|r| &r.live));
        let end = self.live.as_ref().map(|run| {
            let b = view::shown_bearing(run, &self.state);
            view::end_view(run, b, scrubbed, SCRUB_SPAN)
        });
        let end_tip = self.tip("end_view");
        let mut clicked = None;
        ui.horizontal(|ui| {
            ui.allocate_ui(vec2(0.6 * width, body_h), |ui| {
                let drawn = self.live.as_ref().map_or(&rotor, |r| &r.live.rotor);
                builder_drawn::whirl_view(ui, body_h, drawn, frame.as_ref(), paint);
            });
            ui.allocate_ui(vec2(ui.available_width(), body_h), |ui| {
                let r = self.end_view(ui, body_h, end.as_ref(), paint);
                if let Some(i) = r.1 {
                    clicked = Some(i);
                }
                rich::tip(r.0, &end_tip);
            });
        });
        if let Some(i) = clicked {
            self.click_probe(i);
        }
        let mut reset = false;
        ui.horizontal_wrapped(|ui| {
            ui.label("Speed:");
            let before = self.state.playback;
            let r = egui::ComboBox::from_id_salt("measure speed")
                .selected_text(speed_text(PLAYBACK[before]))
                .show_ui(ui, |ui| {
                    for (i, s) in PLAYBACK.iter().enumerate() {
                        ui.selectable_value(&mut self.state.playback, i, speed_text(*s));
                    }
                })
                .response;
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Playback speed"));
            rich::tip(r, SPEED_TIP);
            let t = self.run_t();
            let clock = match scrubbed {
                Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(t, 4)),
                None => format!("t = {} s", number(t, 4)),
            };
            ui.label(clock);
            reset = rich::tip(ui.button("Reset"), &self.tip("reset")).clicked();
        });
        if reset {
            self.reset_run();
        }
        self.waves(ui, (ui.available_height() - 60.0).clamp(110.0, 260.0), paint, scrubbed);
        let text = self
            .live
            .as_ref()
            .map(|run| view::readout(run, &self.state))
            .unwrap_or_default();
        rich::label(ui, &text, false);
    }

    /// The bearing end on (`EndView`): the response, and the probe clicked if one was.
    fn end_view(
        &mut self,
        ui: &mut egui::Ui,
        height: f32,
        e: Option<&EndView>,
        paint: &dyn Fn(&str) -> Color32,
    ) -> (egui::Response, Option<usize>) {
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click());
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, END_NAME));
        let painter = ui.painter_at(rect);
        let Some(e) = e else {
            return (response, None);
        };
        if (e.reach - self.end_reach).abs() > 0.2 * self.end_reach || e.probes != self.end_probes {
            // the frame: only when it grows
            self.end_reach = if e.reach > self.end_reach {
                1.3 * e.reach
            } else {
                e.reach
            };
            self.end_probes = e.probes.clone();
        }
        let r_ = self.end_reach.max(1e-12);
        let galley = ui.painter().layout(
            e.title.clone(),
            egui::FontId::proportional(14.0),
            ui.visuals().text_color(),
            rect.width() - 8.0,
        );
        let title_h = galley.size().y + 4.0;
        let area = egui::Rect::from_min_max(rect.min + vec2(0.0, title_h), rect.max);
        let per = (area.width().min(area.height()) as f64) / (4.2 * r_);
        let mid = area.center();
        let at = |x: f64, y: f64| Pos2::new(mid.x + (x * per) as f32, mid.y - (y * per) as f32);
        let (structure, strong, muted, force, m0) = (
            paint("structure"),
            paint("strong"),
            paint("muted"),
            paint("force"),
            paint("mass.0"),
        );
        let title_at = Pos2::new(rect.center().x - 0.5 * galley.size().x, rect.top() + 2.0);
        painter.galley(title_at, galley, ui.visuals().text_color());
        crate::shown::record("title", &e.title);
        let ring = |r: f64, c: (f64, f64), n: usize| -> Vec<Pos2> {
            (0..=n)
                .map(|i| {
                    let a = std::f64::consts::TAU * i as f64 / n as f64;
                    at(c.0 + r * a.cos(), c.1 + r * a.sin())
                })
                .collect()
        };
        painter.add(egui::Shape::line(
            ring(1.25 * r_, (0.0, 0.0), 96),
            Stroke::new(2.0, structure),
        ));
        let unit = |deg: f64| {
            let a = deg.to_radians();
            (a.sin(), a.cos())
        };
        for (p, label) in e.probes.iter().zip(&e.labels) {
            let n = unit(*p);
            painter.line_segment(
                [at(1.25 * r_ * n.0, 1.25 * r_ * n.1), at(1.6 * r_ * n.0, 1.6 * r_ * n.1)],
                Stroke::new(4.0, strong),
            );
            painter.text(
                at(1.85 * r_ * n.0, 1.85 * r_ * n.1),
                egui::Align2::CENTER_CENTER,
                label,
                egui::FontId::proportional(12.0),
                strong,
            );
            crate::shown::record("label", label);
        }
        let k = unit(view::KEYPHASOR);
        painter.line_segment(
            [
                at(1.25 * r_ * k.0, 1.25 * r_ * k.1),
                at(1.45 * r_ * k.0, 1.45 * r_ * k.1),
            ],
            Stroke::new(5.0, muted),
        );
        painter.text(
            at(1.66 * r_ * k.0, 1.66 * r_ * k.1 - 0.08 * r_),
            egui::Align2::CENTER_TOP,
            "Keyphasor",
            egui::FontId::proportional(12.0),
            muted,
        );
        let orbit: Vec<Pos2> = e.orbit.iter().map(|p| at(p[0], p[1])).collect();
        if orbit.len() > 1 {
            painter.add(egui::Shape::line(orbit.clone(), Stroke::new(1.5, m0)));
        }
        let c = e.orbit.last().map_or((0.0, 0.0), |p| (p[0], p[1]));
        painter.circle_filled(at(c.0, c.1), 4.0, m0);
        let rho = SHAFT * r_;
        painter.add(egui::Shape::line(ring(rho, c, 48), Stroke::new(2.0, structure)));
        let cut = (e.mark.cos(), e.mark.sin());
        painter.line_segment(
            [
                at(c.0 + 0.7 * rho * cut.0, c.1 + 0.7 * rho * cut.1),
                at(c.0 + rho * cut.0, c.1 + rho * cut.1),
            ],
            Stroke::new(4.0, strong),
        );
        let on_rim = |a: f64| at(c.0 + rho * a.cos(), c.1 + rho * a.sin());
        if let Some(h) = e.high {
            painter.circle_stroke(on_rim(h), 6.0, Stroke::new(2.5, m0));
        }
        if let Some(h) = e.heavy {
            painter.circle_filled(on_rim(h), 5.0, force);
        }
        if let Some(b) = e.bow {
            let p = on_rim(b);
            painter.add(egui::Shape::convex_polygon(
                vec![p + vec2(0.0, -6.0), p + vec2(5.5, 4.0), p + vec2(-5.5, 4.0)],
                force,
                Stroke::NONE,
            ));
        }
        // the legend, top left: the notch, the heavy spot, the high spot, the bow when there is one
        let mut rows: Vec<(&str, Color32, u8)> = vec![
            ("Keyphasor notch", strong, 0),
            ("Heavy spot", force, 1),
            ("High spot (1X)", m0, 2),
        ];
        if e.bow.is_some() {
            rows.push(("Bow, high side", force, 3));
        }
        for (i, (name, col, shape)) in rows.iter().enumerate() {
            let y = area.top() + 8.0 + 15.0 * i as f32;
            let x = area.left() + 10.0;
            let p = Pos2::new(x, y);
            match shape {
                0 => {
                    painter.line_segment([p - vec2(6.0, 0.0), p + vec2(6.0, 0.0)], Stroke::new(4.0, *col));
                }
                1 => {
                    painter.circle_filled(p, 4.0, *col);
                }
                2 => {
                    painter.circle_stroke(p, 5.0, Stroke::new(2.0, *col));
                }
                _ => {
                    painter.add(egui::Shape::convex_polygon(
                        vec![p + vec2(0.0, -5.0), p + vec2(4.5, 3.5), p + vec2(-4.5, 3.5)],
                        *col,
                        Stroke::NONE,
                    ));
                }
            }
            painter.text(
                p + vec2(12.0, 0.0),
                egui::Align2::LEFT_CENTER,
                *name,
                egui::FontId::proportional(11.0),
                ui.visuals().text_color(),
            );
            crate::shown::record("series", name);
        }
        let mut picked = None;
        if response.clicked()
            && let Some(pos) = response.interact_pointer_pos()
        {
            for (i, p) in e.probes.iter().enumerate() {
                let n = unit(*p);
                for r in [1.4, 1.85] {
                    // the stem's middle, the label
                    if pos.distance(at(r * r_ * n.0, r * r_ * n.1)) < (0.3 * r_ * per) as f32 {
                        picked = Some(i);
                    }
                }
            }
        }
        (response, picked)
    }

    /// The shown bearing's raw signals over the last half second, the keyphasor's pulses ticked; paused, pressed to
    /// scrub.
    fn waves(&mut self, ui: &mut egui::Ui, height: f32, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let w = self.live.as_ref().map(|run| {
            let b = view::shown_bearing(run, &self.state);
            view::waves(run, b, WAVE_SECONDS)
        });
        let unit = w.as_ref().map(view::waves_unit).unwrap_or_default();
        let tip = self.tip("waves_plot");
        let lin = (false, false);
        let scrub_at = scrubbed.or(self.scrub);
        let end = w
            .as_ref()
            .and_then(|w| w.t.last().copied())
            .unwrap_or(0.0)
            .max(WAVE_SECONDS);
        let y_name = if unit.is_empty() {
            "Signal".to_string()
        } else {
            unit.clone()
        };
        let response = still(ui, "waves", height, "Time (s)", &y_name)
            .y_unprefixed()
            .legend_top_left()
            .show(ui, |p| {
                p.set_plot_bounds_x(end - WAVE_SECONDS..=end);
                let Some(w) = &w else { return (None, false) };
                if w.t.is_empty() {
                    p.text(
                        Text::new(
                            "",
                            PlotPoint::new(0.5 * WAVE_SECONDS, 0.0),
                            "Start the run: the bearing's signals scroll here.",
                        )
                        .color(paint("muted")),
                    );
                }
                let (mut low, mut high) = (0.0_f64, 0.0_f64);
                for t in &w.traces {
                    let c = Curve::new(w.t.clone(), t.values.clone());
                    p.line(line(&t.label, &c, paint(&t.role), 1.0, lin));
                    for v in &t.values {
                        low = low.min(*v);
                        high = high.max(*v);
                    }
                }
                let span = (high - low).max(1e-9);
                for tick in &w.ticks {
                    let c = Curve::new(vec![*tick, *tick], vec![high + 0.05 * span, high + 0.15 * span]);
                    p.line(line("", &c, paint("muted"), 1.0, lin));
                }
                if let Some(s) = scrub_at {
                    p.vline(VLine::new("", s).color(paint("strong")).width(1.5));
                }
                (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
            });
        if let Some(s) = scrub_at {
            scrub_diamond(ui, &response.transform, s, paint("strong"));
        }
        plot_name(&response.response, "Signal (µm) against Time");
        rich::tip(response.response.clone(), &tip);
        let (pointer, pressed) = response.inner;
        if pressed
            && let Some(at) = pointer
            && !self.running
            && self.live.as_ref().is_some_and(|r| r.raw.len() > 1)
        {
            let t = self.run_t();
            self.scrub = Some(at.x.clamp((t - SCRUB_SPAN).max(0.0), t));
        }
    }

    // ------------------------------------------------------------- the right: the sensors and the tabs

    fn sensors(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let names = trials::sensor_names(&self.state, &self.run_rotor());
        let tip = self.tip("sensor");
        let mut toggled = None;
        let mut groups: Vec<(String, Vec<(usize, String)>)> = Vec::new();
        for (k, name) in names.iter().enumerate() {
            let (where_, what) = name.rsplit_once(' ').unwrap_or(("", name));
            match groups.last_mut() {
                Some((w, list)) if w == where_ => list.push((k, what.to_string())),
                _ => groups.push((where_.to_string(), vec![(k, what.to_string())])),
            }
        }
        ui.horizontal_wrapped(|ui| {
            for (where_, list) in &groups {
                ui.label(format!("{where_}:"));
                for (k, what) in list {
                    let mut on = self.state.checked.contains(k);
                    let swatch = paint(&view::sensor_role(*k));
                    let (rect, _) = ui.allocate_exact_size(vec2(14.0, 14.0), Sense::hover());
                    ui.painter().line_segment(
                        [rect.left_center() + vec2(1.0, 0.0), rect.right_center()],
                        Stroke::new(3.0, swatch),
                    );
                    let r = ui.checkbox(&mut on, what.as_str());
                    let full = names[*k].clone();
                    r.widget_info(move || egui::WidgetInfo::selected(egui::Role::CheckBox, true, on, &full));
                    if r.changed() {
                        toggled = Some(*k);
                    }
                    rich::tip(r, &tip);
                }
                ui.add_space(8.0);
            }
        });
        if let Some(k) = toggled {
            self.toggle_sensor(k);
        }
        let before = self.state.clone();
        let tips: HashMap<&str, String> = ["tracking", "settling", "legs", "compensate", "integrate"]
            .into_iter()
            .map(|k| (k, self.tip(k)))
            .collect();
        let single = self.state.system == System::Single;
        ui.horizontal_wrapped(|ui| {
            let s = &mut self.state;
            ui.label("Tracker:");
            Self::pick(
                ui,
                "Tracker",
                &mut s.tracking,
                Tracking::ALL,
                |m| m.name().into(),
                &tips["tracking"],
            );
            if s.tracking == Tracking::Band {
                ui.label("Settling:");
                controls::Number::new("", &mut s.settling, (0.05, 10.0))
                    .name("Settling")
                    .digits(2)
                    .suffix(" s")
                    .tip(&tips["settling"])
                    .floor(1.0)
                    .alone()
                    .show(ui);
                rich::tip(
                    ui.label(egui::RichText::new(view::band_text(s.settling)).weak()),
                    &tips["settling"],
                );
            }
            ui.label("Legs:");
            Self::pick(ui, "Legs", &mut s.legs, Legs::ALL, |m| m.name().into(), &tips["legs"]);
            rich::tip(
                ui.checkbox(&mut s.compensate, "Compensate slow roll"),
                &tips["compensate"],
            );
            if !single {
                rich::tip(ui.checkbox(&mut s.integrate, "Integrate velocity"), &tips["integrate"]);
            }
        });
        self.changed(&before);
    }

    fn tabs(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        self.sensors(ui, paint);
        ui.separator();
        let single = self.state.system == System::Single;
        ui.horizontal_wrapped(|ui| {
            for (i, name) in TABS.iter().enumerate() {
                if i == TAB_MAC && single {
                    continue;
                }
                ui.selectable_value(&mut self.state.tab, i, *name);
            }
        });
        ui.separator();
        if self.live.is_none() && self.state.tab != trials::TAB_THEORY {
            rich::label(ui, NO_RUN, true);
            return;
        }
        match self.state.tab {
            TAB_BODE => {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.bode_tab(ui, paint));
            }
            TAB_FIT => {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.fit_tab(ui, paint));
            }
            TAB_MAC => {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.mac_tab(ui, paint));
            }
            _ => {
                rich::label(ui, THEORY, false);
            }
        }
    }

    fn bode_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let Some(run) = &self.live else { return };
        let bv = view::bode(run, &self.state);
        let pv = view::polar(run, &self.state);
        let top = run.top;
        let lin = (false, false);
        let tip = self.tip("bode_plot");
        let checked = view::checked(run, &self.state);
        let labels: Vec<String> = checked.iter().map(|k| run.sensors[*k].label()).collect();
        let legs = view::legs(&self.state);
        let cut = view::lag_cut(&bv.curves.iter().map(|c| c.values.as_slice()).collect::<Vec<_>>());
        // drawn a whole turn down where that keeps the ticks' labels under 360°, as the Python's read v mod 360
        let turns = 360.0 * (cut / 360.0).round();
        let x_range = (-0.02 * top, 1.02 * top);
        let amp_name = format!("1X amplitude ({})", bv.unit);
        let response = still(ui, "bode amplitude", 230.0, "Speed (rpm)", &amp_name)
            .x_unprefixed()
            .y_unprefixed()
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(x_range.0..=x_range.1);
                for c in &bv.curves {
                    let curve = Curve::new(c.rpm.clone(), c.values.iter().map(|z| z.norm()).collect());
                    p.line(styled(&curve, c, paint, 1.5, lin));
                }
                sensor_rows(p, &checked, &labels, paint);
                style_rows(p, legs, true, paint);
            });
        rich::tip(response.response, &tip);
        let ticks: Vec<f64> = {
            let first = ((cut - turns) / 90.0).ceil() * 90.0;
            (0..5)
                .map(|i| first + 90.0 * i as f64)
                .filter(|v| *v <= cut - turns + 360.0)
                .collect()
        };
        let response = still(ui, "bode lag", 120.0, "Speed (rpm)", "Phase lag (°)")
            .x_unprefixed()
            .y_unprefixed()
            .y_ticks(&ticks)
            .show(ui, |p| {
                p.set_plot_bounds_x(x_range.0..=x_range.1);
                p.set_plot_bounds_y(cut - turns - 7.2..=cut - turns + 367.2);
                for c in &bv.curves {
                    let lag: Vec<f64> = view::lag(&c.values, cut).iter().map(|v| v - turns).collect();
                    let curve = Curve::new(c.rpm.clone(), lag);
                    p.line(styled(&curve, c, paint, 1.5, lin));
                }
            });
        rich::tip(response.response, &tip);
        let title = if pv.label == "1X" {
            format!("{} ({})", pv.label, pv.unit)
        } else {
            format!("{}, 1X ({})", pv.label, pv.unit)
        };
        ui.vertical_centered(|ui| ui.label(egui::RichText::new(&title).size(15.0)));
        crate::shown::record("title", &title);
        let polar_tip = self.tip("polar_plot");
        let curves: Vec<(Curve, &view::Curve)> = pv
            .curves
            .iter()
            .map(|c| {
                (
                    Curve::new(
                        c.values.iter().map(|z| z.re).collect(),
                        c.values.iter().map(|z| z.im).collect(),
                    ),
                    c,
                )
            })
            .collect();
        let response = polar_plot(ui, "bode polar", 200.0, pv.grid.as_ref(), paint, |p| {
            for (curve, c) in &curves {
                p.line(styled(curve, c, paint, 1.5, lin));
            }
        });
        plot_name(&response.response, "Polar plot of the checked sensors' 1X vectors");
        rich::tip(response.response, &polar_tip);
        rich::label(ui, &bv.note, true);
    }

    fn fit_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let before = self.state.clone();
        let tips: HashMap<&str, String> = [
            "method",
            "forcing",
            "weight",
            "band",
            "keep",
            "clear_kept",
            "clear_picks",
        ]
        .into_iter()
        .map(|k| (k, self.tip(k)))
        .collect();
        let poles = matches!(self.state.method, Method::Lscf | Method::Lsrf | Method::Swept);
        let (mut keep, mut clear_kept, mut clear_picks) = (false, false, false);
        let can_keep = self
            .fit_shown
            .as_ref()
            .is_some_and(|fv| fv.rows.iter().any(|r| r.leg != "Exact" && r.rpm.is_finite()))
            && self.fit.is_some();
        let (kept_any, picked_any) = (!self.kept.is_empty(), !self.picks.is_empty());
        ui.horizontal_wrapped(|ui| {
            let s = &mut self.state;
            ui.label("Method:");
            Self::pick(
                ui,
                "Method",
                &mut s.method,
                &Method::ALL,
                |m| m.name().into(),
                &tips["method"],
            );
            if s.method == Method::Swept {
                ui.label("Forcing:");
                Self::pick(
                    ui,
                    "Forcing",
                    &mut s.forcing,
                    &Forcing::ALL,
                    |m| m.name().into(),
                    &tips["forcing"],
                );
            }
            ui.label("Weight:");
            Self::pick(
                ui,
                "Weight",
                &mut s.weight,
                &Weight::ALL,
                |m| m.name().into(),
                &tips["weight"],
            );
            ui.label("Band:");
            controls::Number::new("", &mut s.band_lo, (0.0, 100_000.0))
                .name("Band from")
                .digits(0)
                .suffix(" rpm")
                .tip(&tips["band"])
                .floor(1.0)
                .alone()
                .show(ui);
            ui.label("to");
            let r = ui.add(
                egui::DragValue::new(&mut s.band_hi)
                    .range(0.0..=100_000.0)
                    .speed(5.0)
                    .custom_formatter(|v, _| if v == 0.0 { "Auto".into() } else { box_text(v, 0) })
                    .custom_parser(|t| if t.trim() == "Auto" { Some(0.0) } else { box_number(t) })
                    .suffix(" rpm"),
            );
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Band to"));
            rich::tip(r, &tips["band"]);
            keep = rich::tip(
                ui.add_enabled(can_keep, egui::Button::new("Keep this fit")),
                &tips["keep"],
            )
            .clicked();
            clear_kept = rich::tip(
                ui.add_enabled(kept_any, egui::Button::new("Clear kept")),
                &tips["clear_kept"],
            )
            .clicked();
            if poles {
                clear_picks = rich::tip(
                    ui.add_enabled(picked_any, egui::Button::new("Clear picks")),
                    &tips["clear_picks"],
                )
                .clicked();
            }
        });
        self.changed(&before);
        if keep {
            self.keep_fit();
        }
        if clear_kept {
            self.kept.clear();
        }
        if clear_picks {
            self.picks.clear();
            self.fit = None;
        }
        let fv = self.current_fit();
        let Some(run) = &self.live else { return };
        let top = run.top;
        let Some(fv) = fv else {
            rich::label(
                ui,
                if self.step_text.is_empty() {
                    "Fitting…"
                } else {
                    &self.step_text
                },
                true,
            );
            return;
        };
        let lin = (false, false);
        let fit_tip = self.tip("fit_plot");
        let searching = self.swept.is_some() && !self.step_curves.is_empty();
        let tallest = fv
            .fits
            .iter()
            .filter(|c| c.steady)
            .flat_map(|c| c.values.iter().map(|z| z.norm()))
            .filter(|v| v.is_finite())
            .fold(0.0_f64, f64::max);
        let y_top = 1.25_f64.max(1.1 * tallest);
        let fill = paint("fit").gamma_multiply(0.12);
        let edge = paint("fit");
        let labels: Vec<String> = fv.sensors.iter().map(|k| run.sensors[*k].label()).collect();
        let legs = view::legs(&self.state);
        let step_curves = self.step_curves.clone();
        let band = match self.band_drag {
            Some((_, b, _)) => b,
            None => fv.band,
        };
        let axis = view::fit_axis(&self.state);
        let response = still(ui, "fit", 240.0, "Speed (rpm)", &axis)
            .x_unprefixed()
            .y_unprefixed()
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(-0.02 * top..=1.02 * top);
                p.set_plot_bounds_y(0.0..=y_top);
                p.polygon(
                    Polygon::new("", vec![[band.0, 0.0], [band.1, 0.0], [band.1, y_top], [band.0, y_top]])
                        .fill_color(fill)
                        .stroke(Stroke::NONE)
                        .allow_hover(false),
                );
                for x in [band.0, band.1] {
                    p.vline(VLine::new("", x).color(edge).width(2.0));
                }
                for c in &fv.data {
                    let curve = Curve::new(c.rpm.clone(), c.values.iter().map(|z| z.norm()).collect());
                    p.line(styled(&curve, c, paint, 1.5, lin));
                }
                if !searching {
                    for c in &fv.fits {
                        let curve = Curve::new(c.rpm.clone(), c.values.iter().map(|z| z.norm()).collect());
                        p.line(styled(&curve, c, paint, 2.5, lin));
                    }
                }
                for c in &step_curves {
                    let curve = Curve::new(c.rpm.clone(), c.values.iter().map(|z| z.norm()).collect());
                    p.line(styled(&curve, c, paint, 2.5, lin));
                }
                draw_marks(p, &fv.marks, paint);
                sensor_rows(p, &fv.sensors, &labels, paint);
                style_rows(p, legs, false, paint);
                if searching {
                    p.line(line("Modeled so far", &Curve::default(), edge, 2.5, lin));
                } else {
                    if let Some(first) = fv.fits.first() {
                        let name = sentence(first.label.rsplit(", ").next().unwrap_or_default());
                        p.line(line(&name, &Curve::default(), edge, 2.5, lin));
                    }
                    if fv.fits.iter().any(|c| c.steady) {
                        let name = sentence(view::STEADY_FIT);
                        p.line(
                            line(&name, &Curve::default(), edge, 2.5, lin).style(LineStyle::Dotted { spacing: 3.0 }),
                        );
                    }
                }
                let r = p.response();
                (
                    p.pointer_coordinate(),
                    r.drag_started(),
                    r.dragged(),
                    r.drag_stopped(),
                    r.interact_pointer_pos(),
                )
            });
        let (pointer, started, dragging, stopped, press) = response.inner;
        let transform = response.transform;
        plot_name(&response.response, "1X (the band's largest 1) against Speed");
        rich::tip(response.response, &fit_tip);
        if started && let (Some(at), Some(press)) = (pointer, press) {
            let px = |x: f64| transform.position_from_point_x(x);
            let part = if (press.x - px(fv.band.0)).abs() <= BAND_REACH_PX {
                Some(BandPart::Low)
            } else if (press.x - px(fv.band.1)).abs() <= BAND_REACH_PX {
                Some(BandPart::High)
            } else if fv.band.0 < at.x && at.x < fv.band.1 {
                Some(BandPart::Whole)
            } else {
                None
            };
            self.band_drag = part.map(|p| (p, fv.band, at.x));
        }
        if let Some((part, start, from)) = self.band_drag {
            if dragging && let Some(at) = pointer {
                let d = at.x - from;
                let b = match part {
                    BandPart::Low => ((start.0 + d).min(start.1), start.1),
                    BandPart::High => (start.0, (start.1 + d).max(start.0)),
                    BandPart::Whole => (start.0 + d, start.1 + d),
                };
                self.band_drag = Some((part, b, from));
            }
            if stopped {
                self.band_drag = None;
                let (lo, hi) = (
                    (band.0 / BAND_STEP).round() * BAND_STEP,
                    (band.1 / BAND_STEP).round() * BAND_STEP,
                );
                if hi > lo {
                    let before = self.state.clone();
                    self.state.band_lo = lo.max(0.0);
                    self.state.band_hi = hi;
                    self.changed(&before);
                }
            }
        }
        if let Some(mv) = &fv.method {
            self.method_plot(ui, mv, paint);
        }
        if poles {
            self.stabilization(ui, &fv, paint);
            self.pole_table(ui, &fv, paint);
        }
        self.fit_table(ui, &fv, paint);
        let names: Vec<String> = fv
            .sensors
            .iter()
            .filter_map(|k| self.live.as_ref().map(|r| r.sensors[*k].label()))
            .collect();
        let on = if names.len() == 1 {
            names[0].clone()
        } else {
            format!("{} sensors", names.len())
        };
        let note = if !self.step_text.is_empty() {
            self.step_text.clone()
        } else {
            format!(
                "{} on {on}, {} to {} rpm. {}",
                self.state.method.name(),
                number(fv.band.0, 4),
                number(fv.band.1, 4),
                fv.note
            )
            .trim()
            .to_string()
        };
        rich::label(ui, &note, true);
        if let Some(k) = self.kept.last() {
            rich::label(ui, &view::kept_text(k), true);
        }
    }

    /// Phase slope's lag plot or the circle fit's polar plot: what the method read (`_draw_method`).
    fn method_plot(&mut self, ui: &mut egui::Ui, mv: &MethodView, paint: &dyn Fn(&str) -> Color32) {
        let lin = (false, false);
        if mv.kind == "lag" {
            let tip = self.tip("slope_plot");
            let response = still(ui, "slope", 170.0, "Speed (rpm)", "Phase lag (°)")
                .x_unprefixed()
                .y_unprefixed()
                .show(ui, |p| {
                    for c in &mv.curves {
                        let curve = Curve::new(c.rpm.clone(), c.values.iter().map(|z| z.re).collect());
                        p.line(styled(&curve, c, paint, 1.5, lin));
                    }
                    draw_marks(p, &mv.marks, paint);
                });
            rich::tip(response.response, &tip);
        } else {
            let tip = self.tip("circle_plot");
            ui.vertical_centered(|ui| ui.label(egui::RichText::new(&mv.title).size(15.0)));
            crate::shown::record("title", &mv.title);
            let curves: Vec<(Curve, &view::Curve)> = mv
                .curves
                .iter()
                .map(|c| {
                    (
                        Curve::new(
                            c.values.iter().map(|z| z.re).collect(),
                            c.values.iter().map(|z| z.im).collect(),
                        ),
                        c,
                    )
                })
                .collect();
            let response = polar_plot(ui, "circle", 220.0, mv.grid.as_ref(), paint, |p| {
                for (curve, c) in &curves {
                    p.line(styled(curve, c, paint, 1.0, lin));
                }
                draw_marks(p, &mv.marks, paint);
            });
            plot_name(&response.response, "The circle fit's polar plot");
            rich::tip(response.response, &tip);
        }
    }

    /// Each leg's poles at every order, marked by how stable, a ring round each the fit used, the reader's picks in the
    /// force color, each leg's data faint behind (`_draw_stabilization`); a click picks a pole.
    fn stabilization(&mut self, ui: &mut egui::Ui, fv: &FitView, paint: &dyn Fn(&str) -> Color32) {
        let lin = (false, false);
        let top = fv.stabilization.iter().map(|p| p.order).max().unwrap_or(1) as f64;
        let tip = self.tip("stabilization_plot");
        let (force, fit, faint) = (paint("force"), paint("fit"), paint("faint"));
        let picks = self.picks.clone();
        let spots: Vec<(f64, f64, &view::StabPoint)> = fv
            .stabilization
            .iter()
            .map(|p| {
                let lift = if p.leg == Stage::Down { STAB_LIFT } else { 0.0 };
                (p.rpm, p.order as f64 + lift, p)
            })
            .collect();
        let pad = 0.02 * (fv.band.1 - fv.band.0);
        let response = still(ui, "stabilization", 170.0, "Speed (rpm)", "Model order")
            .x_unprefixed()
            .y_unprefixed()
            .show(ui, |p| {
                p.set_plot_bounds_x(fv.band.0 - pad..=fv.band.1 + pad);
                for d in fv.data.iter().take(2) {
                    let curve = Curve::new(d.rpm.clone(), d.values.iter().map(|z| z.norm() * top).collect());
                    let l = line("", &curve, faint, 1.5, lin);
                    p.line(if d.dashed {
                        l.style(LineStyle::Dashed { length: 6.0 })
                    } else {
                        l
                    });
                }
                for (x, y, s) in &spots {
                    let leg = paint(if s.leg == Stage::Up { "mass.0" } else { "mass.1" });
                    let at = Curve::point(*x, *y);
                    let mut m = match s.status {
                        "new" => dots("", &at, leg, 2.5, false, lin),
                        "frequency" => dots("", &at, leg, 4.0, false, lin).shape(MarkerShape::Up),
                        _ => dots("", &at, leg, 4.0, true, lin),
                    };
                    if picks.contains(&s.key()) {
                        m = dots("", &at, force, 5.5, true, lin);
                    }
                    p.points(m);
                    if s.used {
                        p.points(dots("", &at, fit, 8.0, false, lin));
                    }
                }
                p.response().clicked()
            });
        let clicked = response.inner;
        if clicked && let Some(at) = response.response.interact_pointer_pos() {
            let mut best: Option<(f32, Pick)> = None;
            for (x, y, s) in &spots {
                let pos = response.transform.position_from_point(&PlotPoint::new(*x, *y));
                let d = pos.distance(at);
                if d <= POLE_REACH_PX && best.is_none_or(|b| d < b.0) {
                    best = Some((d, s.key()));
                }
            }
            if let Some((_, key)) = best {
                self.toggle_pick(key);
            }
        }
        let hover = response.response.hover_pos().and_then(|at| {
            spots
                .iter()
                .map(|(x, y, s)| {
                    (
                        response
                            .transform
                            .position_from_point(&PlotPoint::new(*x, *y))
                            .distance(at),
                        s,
                    )
                })
                .filter(|(d, _)| *d <= POLE_REACH_PX)
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, s)| {
                    format!(
                        "{}, order {}: {} rpm, ζ {} %",
                        s.leg.label(),
                        s.order,
                        number(s.rpm, 4),
                        number(100.0 * s.zeta, 3)
                    )
                })
        });
        let r = rich::tip(response.response, &tip);
        if let Some(h) = hover {
            r.on_hover_text_at_pointer(h);
        }
        let fitted = fv
            .rows
            .iter()
            .find(|r| !r.who.is_empty())
            .map_or("the sensors".to_string(), |r| r.who.clone());
        let data = fv.data.first().map_or("the first sensor".to_string(), |d| {
            d.label.split(',').next().unwrap_or_default().to_string()
        });
        rich::label(ui, &stab_key(&fitted, &data), true);
    }

    /// Each column of poles a row, each order a cell (`_fill_pole_table`): a click picks a pole.
    fn pole_table(&mut self, ui: &mut egui::Ui, fv: &FitView, paint: &dyn Fn(&str) -> Color32) {
        let tip = self.tip("pole_table");
        let (used_bg, picked_bg) = (
            paint("fit").gamma_multiply(55.0 / 255.0),
            paint("force").gamma_multiply(70.0 / 255.0),
        );
        let mut clicked: Option<Pick> = None;
        let used: Vec<Pick> = fv.stabilization.iter().filter(|p| p.used).map(|p| p.key()).collect();
        let top = fv
            .pole_table
            .iter()
            .flat_map(|c| c.cells.iter().map(|x| x.0))
            .max()
            .unwrap_or(0)
            .min(MAX_ORDER);
        let r = egui::ScrollArea::horizontal()
            .id_salt("pole table")
            .max_height(180.0)
            .show(ui, |ui| {
                egui::Grid::new("measure pole table")
                    .num_columns(4 + top)
                    .spacing([4.0, 2.0])
                    .striped(true)
                    .show(ui, |ui| {
                        for h in ["Leg", "Speed (rpm)", "ζ (%)", "Stable over"] {
                            ui.label(egui::RichText::new(h).strong().small());
                        }
                        for k in 1..=top {
                            ui.label(egui::RichText::new(k.to_string()).strong().small());
                        }
                        ui.end_row();
                        for col in &fv.pole_table {
                            let leg = paint(if col.leg == Stage::Up { "mass.0" } else { "mass.1" });
                            let middle = (col.leg, col.middle.0, col.middle.1);
                            let bg = if self.picks.contains(&middle) {
                                Some(picked_bg)
                            } else if col.used {
                                Some(used_bg)
                            } else {
                                None
                            };
                            for text in [
                                col.leg.label().to_string(),
                                number(col.rpm, 4),
                                number(100.0 * col.zeta, 3),
                                stable(col.orders, col.damped),
                            ] {
                                let mut t = egui::RichText::new(text).color(leg);
                                if let Some(b) = bg {
                                    t = t.background_color(b);
                                }
                                if ui.add(egui::Label::new(t).sense(Sense::click())).clicked() {
                                    clicked = Some(middle);
                                }
                            }
                            for o in 1..=top {
                                let here: Vec<(usize, &str)> =
                                    col.cells.iter().filter(|c| c.0 == o).map(|c| (c.1, c.2)).collect();
                                let text: String = here.iter().map(|(_, st)| pole_text(st)).collect();
                                let mut t = egui::RichText::new(text).color(leg);
                                if here.iter().any(|(i, _)| self.picks.contains(&(col.leg, o, *i))) {
                                    t = t.background_color(picked_bg);
                                } else if here.iter().any(|(i, _)| used.contains(&(col.leg, o, *i))) {
                                    t = t.background_color(used_bg);
                                }
                                let r = ui.add(egui::Label::new(t).sense(Sense::click()));
                                if r.clicked() && !here.is_empty() {
                                    let i = if here.iter().any(|(i, _)| (o, *i) == col.middle) {
                                        col.middle.1
                                    } else {
                                        here[0].0
                                    };
                                    clicked = Some((col.leg, o, i));
                                }
                            }
                            ui.end_row();
                        }
                    });
            });
        let r = r.inner_rect;
        let resp = ui.interact(r, ui.scope_id().with("measure pole table"), Sense::hover());
        resp.widget_info(|| {
            egui::WidgetInfo::labeled(egui::Role::Grid, true, "Columns of poles to pick from, a cell an order")
        });
        rich::tip(resp, &tip);
        if let Some(key) = clicked {
            self.toggle_pick(key);
        }
    }

    /// Each kept fit's rows at the top, muted, then the fit's own (`_fill_table`).
    fn fit_table(&mut self, ui: &mut egui::Ui, fv: &FitView, paint: &dyn Fn(&str) -> Color32) {
        let muted = paint("muted");
        let rows: Vec<(String, &view::FitRow, String)> = self
            .kept
            .iter()
            .flat_map(|k| k.rows.iter().map(move |r| (k.label.clone(), r, k.setup.clone())))
            .chain(fv.rows.iter().map(|r| (r.who.clone(), r, String::new())))
            .collect();
        let r = egui::Frame::group(ui.style())
            .show(ui, |ui| {
                egui::Grid::new("measure fit table")
                    .num_columns(7)
                    .spacing([8.0, 3.0])
                    .striped(true)
                    .show(ui, |ui| {
                        for h in [
                            "Sensors",
                            "Leg",
                            "Speed (rpm)",
                            "ζ (%)",
                            "Speed error",
                            "ζ error",
                            "Stable over",
                        ] {
                            ui.label(egui::RichText::new(h).strong().small());
                        }
                        ui.end_row();
                        for (who, row, setup) in &rows {
                            for text in [
                                who.clone(),
                                row.leg.clone(),
                                number(row.rpm, 4),
                                number(100.0 * row.zeta, 3),
                                share(row.rpm_error),
                                share(row.zeta_error),
                                stable(row.orders, row.damped),
                            ] {
                                let mut t = egui::RichText::new(text);
                                if !setup.is_empty() {
                                    t = t.color(muted);
                                }
                                let r = ui.label(t);
                                if !setup.is_empty() {
                                    rich::tip(r, &format!("<p>{setup}</p>"));
                                }
                            }
                            ui.end_row();
                        }
                    });
            })
            .response;
        r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Grid, true, "The fit against the exact critical"));
    }

    fn mac_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let (keep_tip, clear_tip) = (self.tip("keep_mac"), self.tip("clear_mac"));
        let Some(mv) = self.mac() else { return };
        let Some(run) = &self.live else { return };
        let top = run.top;
        let (mut keep, mut clear) = (false, false);
        ui.horizontal_wrapped(|ui| {
            keep = rich::tip(
                ui.add_enabled(!mv.curves.is_empty(), egui::Button::new("Keep this MAC")),
                &keep_tip,
            )
            .clicked();
            clear = rich::tip(
                ui.add_enabled(!self.kept_mac.is_empty(), egui::Button::new("Clear kept")),
                &clear_tip,
            )
            .clicked();
        });
        let lin = (false, false);
        let tip = self.tip("mac_plot");
        let legs = view::legs(&self.state);
        let kept = self.kept_mac.clone();
        let fit = paint("fit");
        let response = still(ui, "mac", 300.0, "Speed (rpm)", "MAC")
            .x_unprefixed()
            .y_unprefixed()
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x(-0.02 * top..=1.02 * top);
                p.set_plot_bounds_y(0.0..=1.05);
                let mut listed: Vec<String> = Vec::new();
                for c in &mv.curves {
                    let mode = c
                        .label
                        .rsplit_once(',')
                        .map_or(c.label.as_str(), |(m, _)| m)
                        .to_string();
                    let curve = Curve::new(c.rpm.clone(), c.values.iter().map(|z| z.re).collect());
                    let name = if listed.contains(&mode) {
                        String::new()
                    } else {
                        mode.clone()
                    };
                    listed.push(mode);
                    let l = line(&name, &curve, paint(&c.role), 1.5, lin);
                    p.line(if c.dashed {
                        l.style(LineStyle::Dashed { length: 6.0 })
                    } else {
                        l
                    });
                }
                for (style, k) in KEPT_STYLES.iter().zip(&kept) {
                    for c in &k.curves {
                        let curve = Curve::new(c.rpm.clone(), c.values.iter().map(|z| z.re).collect());
                        p.line(line("", &curve, paint(&c.role), 1.5, lin).style(*style));
                    }
                }
                style_rows(p, legs, false, paint);
                for (style, k) in KEPT_STYLES.iter().zip(&kept) {
                    p.line(
                        line(
                            &format!("{} (kept)", k.layout),
                            &Curve::default(),
                            paint("muted"),
                            1.5,
                            lin,
                        )
                        .style(*style),
                    );
                }
                for (rpm, _) in &mv.found_at {
                    p.vline(
                        VLine::new("", *rpm)
                            .color(fit)
                            .width(1.5)
                            .style(LineStyle::Dashed { length: 6.0 }),
                    );
                }
            });
        rich::tip(response.response, &tip);
        if keep {
            self.keep_mac();
        }
        if clear {
            self.kept_mac.clear();
        }
        let n = mv.modes.len();
        let r = egui::Frame::group(ui.style())
            .show(ui, |ui| {
                egui::Grid::new("measure mac table")
                    .num_columns(1 + n)
                    .striped(true)
                    .show(ui, |ui| {
                        ui.label(egui::RichText::new("Shape found").strong().small());
                        for j in 0..n {
                            ui.label(egui::RichText::new(format!("Mode {}", j + 1)).strong().small());
                        }
                        ui.end_row();
                        for (name, macs) in &mv.shapes {
                            ui.label(name);
                            for m in macs {
                                ui.label(mac_cell(*m));
                            }
                            ui.end_row();
                        }
                    });
            })
            .response;
        r.widget_info(|| {
            egui::WidgetInfo::labeled(egui::Role::Grid, true, "The found shapes' MAC with each exact mode")
        });
        if let Some(auto) = &mv.auto
            && n > 1
        {
            let auto_tip = self.tip("auto_table");
            let r = egui::Frame::group(ui.style())
                .show(ui, |ui| {
                    egui::Grid::new("measure auto table")
                        .num_columns(1 + n)
                        .striped(true)
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new("Exact modes, at the checked sensors")
                                    .strong()
                                    .small(),
                            );
                            for j in 0..n {
                                ui.label(egui::RichText::new(format!("Mode {}", j + 1)).strong().small());
                            }
                            ui.end_row();
                            for (i, row) in auto.iter().enumerate() {
                                ui.label(&mv.modes[i]);
                                for m in row {
                                    ui.label(mac_cell(*m));
                                }
                                ui.end_row();
                            }
                        });
                })
                .response;
            r.widget_info(|| {
                egui::WidgetInfo::labeled(
                    egui::Role::Grid,
                    true,
                    "The exact modes' MAC with each other at the checked sensors",
                )
            });
            rich::tip(r, &auto_tip);
        }
        rich::label(ui, &mv.note, true);
    }
}

/// A view curve drawn as the Python's `_curve_pen`: its role's color, dotted if steady, dashed on the coast-down.
fn styled(
    c: &Curve,
    v: &view::Curve,
    paint: &dyn Fn(&str) -> Color32,
    width: f32,
    logs: (bool, bool),
) -> egui_plot::Line<'static> {
    if v.steady {
        line("", c, paint(&v.role), 1.0, logs).style(LineStyle::Dotted { spacing: 4.0 })
    } else if v.dashed {
        line("", c, paint(&v.role), width, logs).style(LineStyle::Dashed { length: 6.0 })
    } else {
        line("", c, paint(&v.role), width, logs)
    }
}

/// A legend's row for each sensor: its color, solid, and its name (`_sensor_rows`).
fn sensor_rows(p: &mut egui_plot::PlotUi, sensors: &[usize], labels: &[String], paint: &dyn Fn(&str) -> Color32) {
    for (k, label) in sensors.iter().zip(labels) {
        p.line(line(
            label,
            &Curve::default(),
            paint(&view::sensor_role(*k)),
            2.0,
            (false, false),
        ));
    }
}

/// A legend's rows for what each line style means, muted (`_style_key`, `_leg_rows`).
fn style_rows(p: &mut egui_plot::PlotUi, legs: &[Stage], steady: bool, paint: &dyn Fn(&str) -> Color32) {
    let muted = paint("muted");
    for stage in legs {
        let down = *stage == Stage::Down;
        let name = format!("{}: {}", stage.label(), if down { "dashed" } else { "solid" });
        let l = line(&name, &Curve::default(), muted, 1.5, (false, false));
        p.line(if down {
            l.style(LineStyle::Dashed { length: 6.0 })
        } else {
            l
        });
    }
    if steady {
        p.line(
            line("Steady: dotted", &Curve::default(), muted, 1.5, (false, false))
                .style(LineStyle::Dotted { spacing: 3.0 }),
        );
    }
}

/// A method's inputs (`_draw_marks`): lines in the sensor's color, dashed on the coast-down, or dots.
fn draw_marks(p: &mut egui_plot::PlotUi, marks: &[Mark], paint: &dyn Fn(&str) -> Color32) {
    let lin = (false, false);
    for m in marks {
        let c = Curve::new(m.x.clone(), m.y.clone());
        let color = paint(&m.role);
        if m.dots {
            let big = m.label.contains("the peak") || m.label.contains("steepest") || m.label.contains("Ω_n");
            let r = if big {
                5.0
            } else if m.label.contains("points") {
                2.0
            } else {
                3.0
            };
            let d = dots("", &c, color, r, true, lin);
            p.points(if m.label.contains("center") {
                d.shape(MarkerShape::Plus).radius(5.0)
            } else {
                d
            });
        } else {
            let l = line("", &c, color, 2.5, lin);
            p.line(if m.dashed {
                l.style(LineStyle::Dashed { length: 6.0 })
            } else {
                l
            });
        }
    }
}

/// A polar plot with no axes, its frame (`PolarFrame`) drawn in: rings and spokes, each ring's amplitude, the first
/// sensor's lag round the rim, each sensor's zero, the rotation's arrow; then what `build` adds.
fn polar_plot<'a>(
    ui: &mut egui::Ui,
    id: &str,
    height: f32,
    grid: Option<&PolarGrid>,
    paint: &dyn Fn(&str) -> Color32,
    build: impl FnOnce(&mut egui_plot::PlotUi<'a>) + 'a,
) -> egui_plot::PlotResponse<()> {
    let lin = (false, false);
    let (faint, muted) = (paint("faint"), paint("muted"));
    let mut frame_lines: Vec<(Curve, Color32, f32)> = Vec::new();
    let mut texts: Vec<(f64, f64, String, Color32, egui::Align2)> = Vec::new();
    let mut reach = 1.0;
    if let Some(g) = grid {
        let r_ = g.rings.last().copied().unwrap_or(1.0);
        reach = 1.5 * r_;
        let circle = |r: f64| {
            let n = 121;
            let a: Vec<f64> = (0..n)
                .map(|i| std::f64::consts::TAU * i as f64 / (n - 1) as f64)
                .collect();
            Curve::new(
                a.iter().map(|t| r * t.sin()).collect(),
                a.iter().map(|t| r * t.cos()).collect(),
            )
        };
        for r in &g.rings {
            frame_lines.push((circle(*r), faint, 1.0));
        }
        for (angle, label) in &g.ticks {
            let n = angle.to_radians();
            frame_lines.push((Curve::new(vec![0.0, r_ * n.sin()], vec![0.0, r_ * n.cos()]), faint, 1.0));
            texts.push((
                1.13 * r_ * n.sin(),
                1.13 * r_ * n.cos(),
                label.clone(),
                muted,
                egui::Align2::CENTER_CENTER,
            ));
        }
        let labeled = if g.rings.len() > 2 {
            &g.rings[..g.rings.len() - 1]
        } else {
            &g.rings[..]
        };
        let n = g
            .ticks
            .first()
            .map_or(0.0, |(a, _)| (a + 0.5 * view::POLAR_TICK as f64).to_radians());
        for (r, label) in labeled.iter().zip(&g.ring_labels) {
            texts.push((
                r * n.sin(),
                r * n.cos(),
                label.clone(),
                muted,
                egui::Align2::CENTER_CENTER,
            ));
        }
        for (angle, name, role) in &g.zeros {
            let n = angle.to_radians();
            frame_lines.push((
                Curve::new(
                    vec![r_ * n.sin(), 1.05 * r_ * n.sin()],
                    vec![r_ * n.cos(), 1.05 * r_ * n.cos()],
                ),
                paint(role),
                4.0,
            ));
            texts.push((
                1.24 * r_ * n.sin(),
                1.24 * r_ * n.cos(),
                name.clone(),
                paint(role),
                egui::Align2::CENTER_CENTER,
            ));
        }
        // the rotation: an arc low on the left, its head pointing the way the shaft turns
        let ends: (f64, f64) = if g.rotation > 0 { (250.0, 205.0) } else { (205.0, 250.0) };
        let r = 1.3 * r_;
        let span: Vec<f64> = (0..25)
            .map(|i| (ends.0 + (ends.1 - ends.0) * i as f64 / 24.0).to_radians())
            .collect();
        let (ax, ay): (Vec<f64>, Vec<f64>) = span.iter().map(|t| (r * t.sin(), r * t.cos())).unzip();
        let tip = (ax[24], ay[24]);
        let back = (ax[22], ay[22]);
        let len = ((tip.0 - back.0).powi(2) + (tip.1 - back.1).powi(2)).sqrt();
        let ahead = ((tip.0 - back.0) / len, (tip.1 - back.1) / len);
        let side = (-ahead.1, ahead.0);
        let h = 0.07 * r_;
        frame_lines.push((Curve::new(ax, ay), muted, 1.5));
        for sign in [1.0, -1.0] {
            let p = (
                tip.0 - h * ahead.0 + sign * 0.6 * h * side.0,
                tip.1 - h * ahead.1 + sign * 0.6 * h * side.1,
            );
            frame_lines.push((Curve::new(vec![tip.0, p.0], vec![tip.1, p.1]), muted, 1.5));
        }
        let mid = 228.0_f64.to_radians();
        texts.push((
            1.4 * r_ * mid.sin(),
            1.4 * r_ * mid.cos(),
            "Rotation".into(),
            muted,
            egui::Align2::RIGHT_CENTER,
        ));
    }
    for (_, _, t, _, _) in &texts {
        crate::shown::record("label", t);
    }
    egui_plot::Plot::new(ui.make_persistent_id(("polar", id)))
        .height(height)
        .data_aspect(1.0)
        .show_axes([false, false])
        .show_grid([false, false])
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .allow_boxed_zoom(false)
        .allow_double_click_reset(false)
        .show_x(false)
        .show_y(false)
        .include_x(-reach)
        .include_x(reach)
        .include_y(-reach)
        .include_y(reach)
        .show(ui, move |p| {
            for (c, col, w) in &frame_lines {
                p.line(line("", c, *col, *w, lin));
            }
            for (x, y, t, col, align) in texts {
                p.text(Text::new("", PlotPoint::new(x, y), t).color(col).anchor(align));
            }
            build(p);
        })
}

fn plot_name(response: &egui::Response, name: &str) {
    crate::plots::named(response, name);
}

/// What the diagram's markers mean (`_stab_key`).
fn stab_key(fitted: &str, data: &str) -> String {
    format!(
        "○ new · △ stable in frequency · ● stable in frequency and damping (each against the order below: within \
         {} % and {} %) · ◯ used by the fit · ● picked by you. Run-up, coast-down (a third of a row up); {data}'s run \
         faint behind. The diagram is the fit in the table's first rows ({fitted}). With nothing picked, the fit takes \
         each column of poles stable in frequency over {} orders or more; a pick replaces that choice on its own leg.",
        number(100.0 * vib_models::identification::STABLE_FREQ, 2),
        number(100.0 * vib_models::identification::STABLE_DAMPING, 2),
        vib_models::identification::AUTO_RUN,
    )
}

fn pole_text(status: &str) -> &'static str {
    match status {
        "new" => "○",
        "frequency" => "△",
        _ => "●",
    }
}

/// `text` with its first letter capitalized, the rest kept (`_sentence`).
fn sentence(text: &str) -> String {
    let mut c = text.chars();
    c.next().map_or(String::new(), |f| f.to_uppercase().chain(c).collect())
}

/// A mode's column in words: its orders, and its poles stable in damping too (`_stable`).
fn stable(orders: usize, damped: usize) -> String {
    if orders == 0 {
        String::new()
    } else {
        format!("{orders} orders, {damped} ●")
    }
}

fn share(x: f64) -> String {
    if x.is_finite() {
        format!("{} %", vib_models::text::number_with(100.0 * x, 2, false, true))
    } else {
        "–".into()
    }
}

fn mac_cell(x: f64) -> String {
    if x.is_finite() { fixed(x, 2) } else { "–".into() }
}

fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

impl Default for MeasurementsPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for MeasurementsPage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    /// Start, or Pause; done, Start runs it again (`_resumed`).
    fn set_running(&mut self, on: bool) {
        if on && self.live.as_ref().is_some_and(|r| r.finished()) {
            self.reset_run();
        }
        self.running = on && self.live.is_some();
        let t = self.run_t();
        self.scrub = (!on && t > 0.0).then_some(t);
    }

    fn reset(&mut self) {
        self.reset_run();
    }

    fn rotor(&self) -> Option<(&Rotor, f64)> {
        Some((&self.rotor, self.builders_top))
    }

    /// The Rotor builder's rotor and its top speed (`set_rotor`): a new one starts again, held at slow roll.
    fn follow_rotor(&mut self, rotor: &Rotor, top_rpm: f64) {
        if (rotor, top_rpm) == (&self.rotor, self.builders_top) {
            return;
        }
        self.rotor = rotor.clone();
        self.top = top_rpm;
        self.builders_top = top_rpm;
        if self.state.system == System::Rotor {
            self.reset_run(); // a single mode keeps its run
        } else {
            self.state.top_rpm = Some(top_rpm);
        }
    }

    fn take_link(&mut self) -> Option<&'static str> {
        self.link.take()
    }

    fn started(&self) -> bool {
        self.run_t() > 0.0
    }

    fn has_defaults(&self) -> bool {
        true
    }

    fn defaults(&mut self) {
        let tab = self.state.tab;
        let (_, top) = opening_rotor();
        self.apply(&MeasureState {
            top_rpm: Some(top),
            ..MeasureState::opening()
        });
        self.state.tab = if tab == TAB_MAC { TAB_BODE } else { tab };
        self.trial_box.unpick();
    }

    fn no_pluck(&self) -> String {
        "Nothing to pluck: Space starts the run.".into()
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

    /// A practice problem's setup (or Defaults'): its fields, at rest (`load_setup`).
    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<MeasureState>()
            .expect("Rotor measurements' setup is its state")
            .clone();
        self.trial_box.unpick();
        self.apply(&t);
    }

    fn step(&mut self, seconds: f64) {
        self.run_for(seconds);
        self.settle();
    }

    fn sim_clock(&self) -> Option<(f64, f64)> {
        Some((self.run_t(), PLAYBACK[self.state.playback.min(PLAYBACK.len() - 1)]))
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
        let wanted = dt * PLAYBACK[self.state.playback.min(PLAYBACK.len() - 1)];
        let duration = wanted.min(self.budget.allows(wanted));
        let (began, before) = (Instant::now(), self.run_t());
        crate::timing::stepping(|| self.advance(duration));
        let ran = self.run_t() - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.after_step();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        if self.swept.is_some() {
            self.hear();
            ui.ctx().request_repaint(); // the swept fit's steps as they come
        }
        present::left("measure controls")
            .resizable(true)
            .default_size(300.0)
            .size_range(230.0..=400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("measure tabs")
            .resizable(true)
            .default_size(470.0)
            .size_range(380.0..=720.0)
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
