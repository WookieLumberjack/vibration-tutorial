//! Duffing & Mathieu, ported (#689 item 14, port step 3) from `gui/duffing.py`: a mass on a spring that stiffens or
//! softens as it stretches, free, driven or with its spring pumped, running live and changed as it runs.
//!
//! The oscillator is stepped as it runs (`vib_models::live_duffing::LiveDuffing`, golden-checked against the
//! Python), not worked out in advance. Left: the oscillator (m, k, k₃, c), what acts on it (free, a force F or a pump
//! μ, at f, and a sweep), then the Things to try (`native/data/duffing_page.json`, the Python's). Center: the mass on
//! its spring (the Single oscillator's `drawn::BodyView`, its spring labeled with k₃ too: pluck it, past a softening
//! spring's hilltop, or drag its grips to change m, k and c as it runs) with the forces on it, the run's speed and
//! clock, the displacement (the change marked; paused, scrubbed) and the readout. Right: the Response the reader
//! builds (a point lands each time a held swing settles, a sweep's drive cycles by leg, a pluck's swings on the
//! backbone; harmonic balance's curves on request), the Phase plane (the Poincaré section and the harmonics), the
//! Ince–Strutt chart (a point for each pump setting tried from rest; Floquet's chart on request, worked out on a
//! worker as the Python's is; click it to pump there) and Theory, which points to the notes.
//!
//! What each panel shows is `vib_models::duffing_views`'; this binds the controls to the state (`DuffingState`) and
//! draws. As the Python's, the run is looked at every `MEASURE_EVERY` s for a landed point, and the Response redrawn
//! then and on a change, not every frame.
//!
//! Working on it: `tests/duffing_page.rs` (every control named, a dwell landing a point, a sweep, a pluck on the
//! backbone, a pump's point and a chart click, the grips, the predictions after play, Defaults, a practice setup).

use std::collections::HashMap;
use std::sync::mpsc::{Receiver, channel};
use std::time::Instant;

use eframe::egui::{self, Color32, Stroke};
use egui_plot::{LineStyle, PlotPoint, PlotTransform, VLine};
use serde_json::Value;
use vib_models::duffing::Sweep;
use vib_models::duffing_trials::{
    self as trials, DuffingState, GROWTH_TOP, MODE_NAMES, MODES, PHASE_CYCLES, SWEEP_NAMES, SWEEP_TIME, SWEEPS,
    TAB_CHART, TAB_PHASE, TAB_RESPONSE,
};
use vib_models::duffing_views::{
    self as view, Chart, ChartView, LEGEND, PhaseView, ResponseView, chart_depths, chart_ratios,
};
use vib_models::free_body::ArrowScale;
use vib_models::live_duffing::{self as ld, Dwell, Landed, LiveDuffing, Mode, ORDERS, PumpPoint};
use vib_models::plot::Curve;
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, fmt, fmt_with, number};

use crate::data::ThemeData;
use crate::drawn::{BodyView, Did, Paint, free_body};
use crate::look::color;
use crate::page::Page;
use crate::plots::{self, dots, line, pieces, still};
use crate::present;
use crate::rich;
use crate::trials::{Ask, Run, TrialBox};

pub const TABS: [&str; 4] = ["Response", "Phase plane", "Ince–Strutt", "Theory"];
pub const DATA: &str = include_str!("../../data/duffing_page.json");
pub const BODY_NAME: &str = "The mass on its spring and damper, moving";
pub const CHART_NAME: &str = "Pump depth μ against Pump frequency / natural frequency";
pub const SPEEDS: [f64; 7] = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0];
pub const STRIP_SECONDS: f64 = 20.0; // the displacement plot's window
const PEAK_SECONDS: f64 = 4.0; // the drawing's magnification follows the swing this recent
const MEASURE_EVERY: f64 = 0.2; // s of run between looks for a landed point
pub const PLUCK_REACH: f64 = 0.12; // m: a pluck's full pull, from rest (past a softening spring's hilltop)
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const STEP: f64 = 0.05; // s: a test's step's slice (the Python's LivePage.STEP)
const TEXT_EVERY: f64 = 0.2; // s between rewrites of the free-body diagram's sizes
const READOUT_PX: f32 = 40.0; // the readout under the plot: room for two lines
const LEVELS: (f64, f64) = (-0.05, GROWTH_TOP); // the chart's color scale, σ / ω_n
const TRIALS_TIP: &str = "<p>Setups to come back to, each showing one idea from the notes. Once you've handled \
the oscillator, some ask you to predict what you'll see first.</p>";
const THEORY: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run \
bar, or F1.</p>";
const CLEAR_TIP: &str = "<p>Forget the landed points, the sweep's dots and the chart's points.</p>";

/// The sweeps as the export names them (`Sweep`'s Python names), in `SWEEPS`' order.
const SWEEP_KEYS: [&str; 5] = ["HOLD", "UP", "DOWN", "UP_DOWN", "DOWN_UP"];

fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// A trial from the exported JSON (`core/plain.py`'s form of `DuffingTrial`): a field it leaves out, the default's.
pub fn trial(v: &Value) -> DuffingState {
    let d = DuffingState::default();
    let f = |k: &str, dv: f64| v[k].as_f64().unwrap_or(dv);
    DuffingState {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        mode: v["mode"].as_str().and_then(Mode::from_text).unwrap_or(d.mode),
        mass: f("mass", d.mass),
        stiffness: f("stiffness", d.stiffness),
        damping: f("damping", d.damping),
        cubic: f("cubic", d.cubic),
        force: f("force", d.force),
        pump: f("pump", d.pump),
        freq_hz: f("freq_hz", d.freq_hz),
        sweep: v["sweep"]
            .as_str()
            .and_then(|s| SWEEP_KEYS.iter().position(|k| *k == s))
            .map_or(d.sweep, |i| SWEEPS[i]),
        pluck_mm: f("pluck_mm", d.pluck_mm),
        upper: v["upper"].as_bool().unwrap_or(d.upper),
        theory: v["theory"].as_bool().unwrap_or(d.theory),
        tab: v["tab"].as_u64().map_or(d.tab, |x| x as usize),
    }
}

/// What a control changed this frame (`_on_field`'s groups).
#[derive(Clone, Copy, PartialEq)]
enum Changed {
    Params,
    Excitation,
    Sweep,
}

pub struct DuffingPage {
    pub live: LiveDuffing,
    pub state: DuffingState, // the controls' values: what Defaults and a practice spec read
    pub trials: Vec<DuffingState>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub body: BodyView,
    pub speed: usize,
    pub dwell: Dwell,
    pub pumped: Vec<PumpPoint>, // the chart's points: each pump setting tried from rest
    pub landed: Option<Landed>, // the last point landed
    pumped_from: Option<f64>,   // the change the last pump point was measured from
    swept_from: f64,            // the last sweep's start: its drive cycles are drawn
    pub response: Option<ResponseView>, // as last worked out (on a look at the run, or a change)
    arrows: ArrowScale,
    labels: Vec<String>, // the free-body diagram's sizes as last written
    labels_at: f64,
    handled_at: Option<f64>,
    grip_start: f64,
    measured_at: f64,
    budget: Budget,
    pub scrub: Option<f64>,
    pub chart: Option<Chart>, // Floquet's chart, for the damping ratio `chart_zeta` once it's in
    chart_zeta: Option<f64>,
    chart_job: Option<Receiver<Chart>>,
}

impl DuffingPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/duffing_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<DuffingState> = list.iter().map(trial).collect();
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
        let state = DuffingState::default();
        let mut page = Self {
            live: LiveDuffing::new(state.params(), state.excitation(), ld::CAPACITY),
            state,
            trials,
            trial_box,
            tips,
            running: false,
            body: BodyView::default(), // named BODY_NAME
            speed: 2,
            dwell: Dwell::default(),
            pumped: Vec::new(),
            landed: None,
            pumped_from: None,
            swept_from: 0.0,
            response: None,
            arrows: ArrowScale::new(1.0),
            labels: Vec::new(),
            labels_at: f64::NEG_INFINITY,
            handled_at: None,
            grip_start: 0.0,
            measured_at: -1.0,
            budget: Budget::default(),
            scrub: None,
            chart: None,
            chart_zeta: None,
            chart_job: None,
        };
        page.push_params();
        page.push_excitation();
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    // ------------------------------------------------------------- the state

    /// A setup: the oscillator as it says, the run from rest, then started its way (a hand on the upper branch, a
    /// pluck, a sweep, or the drive or pump from rest) (`apply_trial`).
    pub fn apply_trial(&mut self, t: &DuffingState) {
        self.state = DuffingState {
            name: String::new(),
            note: String::new(),
            pluck_mm: 0.0, // how it starts is the trial's, not a control's
            upper: false,
            ..t.clone()
        };
        self.dwell.clear();
        self.pumped.clear();
        self.push_params();
        self.push_excitation();
        self.reset_run();
        self.handled_at = None;
        if t.upper {
            let (a, stable) = view::steady_states(&self.state, t.freq_hz);
            let top = a
                .iter()
                .zip(&stable)
                .filter(|(_, s)| **s)
                .map(|(a, _)| *a)
                .fold(f64::NEG_INFINITY, f64::max);
            self.live.start_on(top);
        } else if t.pluck_mm != 0.0 {
            let x = 1e-3 * t.pluck_mm;
            self.body.start_pluck_reaching(x, PLUCK_REACH);
            self.live.hold(x);
            self.live.let_go();
        }
        if t.sweep != Sweep::Hold {
            self.start_sweep(Some(t.sweep));
        }
        if t.upper || t.pluck_mm != 0.0 || t.mode != Mode::Free {
            self.running = true;
        }
        self.redraw_response();
        self.work_out_chart(true);
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t());
        }
    }

    /// The live oscillator to the boxes: a live change, the motion kept (`_push_params`).
    fn push_params(&mut self) {
        let s = &self.state;
        self.live.set_params(s.params());
        self.body.set_values(s.mass, s.stiffness, s.damping, None);
        self.body.set_spring_label(format!(
            "k = {}\nk₃ = {} N/m³",
            fmt_with(s.stiffness, "N/m", 3, "M", "m", false),
            number(s.cubic, 3)
        ));
        self.redraw_response();
        self.work_out_chart(false);
    }

    /// What acts on it to the boxes; the sweep's box back to Hold if the reader took the frequency over
    /// (`_push_excitation`).
    fn push_excitation(&mut self) {
        self.live.set_excitation(self.state.excitation());
        if !self.live.sweeping() && self.state.sweep != Sweep::Hold {
            self.state.sweep = Sweep::Hold;
        }
        self.redraw_response();
    }

    /// Sweep as the box says (or `sweep`, a trial's), across the plot's frequencies (`_start_sweep`).
    pub fn start_sweep(&mut self, sweep: Option<Sweep>) {
        let sweep = sweep.unwrap_or(self.state.sweep);
        if self.state.mode == Mode::Free {
            self.state.sweep = Sweep::Hold;
            return;
        }
        self.state.sweep = sweep;
        let (lo, hi) = trials::span(&self.state, None);
        self.live.sweep(sweep, lo, hi, SWEEP_TIME);
        self.swept_from = self.live.t();
        self.follow_sweep();
        if sweep != Sweep::Hold {
            self.running = true;
        }
    }

    /// The frequency box at the sweep's frequency, and the sweep's box back to Hold once it's over.
    fn follow_sweep(&mut self) {
        self.state.freq_hz = round3(self.live.freq_hz());
        if !self.live.sweeping() && self.state.sweep != Sweep::Hold {
            self.state.sweep = Sweep::Hold;
        }
    }

    /// What a control's change does (`_on_field`).
    fn changed(&mut self, what: Changed) {
        self.handled();
        match what {
            Changed::Params => self.push_params(),
            Changed::Excitation => self.push_excitation(),
            Changed::Sweep => self.start_sweep(None),
        }
    }

    /// A box's change, as the reader's: `field` set to `value` (tests and the parity check).
    pub fn set_field(&mut self, field: &str, value: f64) {
        let s = &mut self.state;
        let what = match field {
            "mass" => {
                s.mass = value;
                Changed::Params
            }
            "stiffness" => {
                s.stiffness = value;
                Changed::Params
            }
            "cubic" => {
                s.cubic = value;
                Changed::Params
            }
            "damping" => {
                s.damping = value;
                Changed::Params
            }
            "force" => {
                s.force = value;
                Changed::Excitation
            }
            "pump" => {
                s.pump = value;
                Changed::Excitation
            }
            "freq_hz" => {
                s.freq_hz = value;
                Changed::Excitation
            }
            _ => panic!("no field {field}"),
        };
        self.changed(what);
    }

    /// The mode or the sweep picked, as the reader's.
    pub fn set_mode(&mut self, mode: Mode) {
        self.state.mode = mode;
        self.changed(Changed::Excitation);
    }

    pub fn set_sweep(&mut self, sweep: Sweep) {
        self.state.sweep = sweep;
        self.changed(Changed::Sweep);
    }

    fn grip_field(&mut self, name: &str) -> &mut f64 {
        match name {
            "mass" => &mut self.state.mass,
            "stiffness" => &mut self.state.stiffness,
            _ => &mut self.state.damping,
        }
    }

    /// Pump where the chart was clicked, from rest (`_on_chart_click`).
    pub fn pump_at(&mut self, ratio: f64, depth: f64) {
        let (ratios, depths) = (chart_ratios(), chart_depths());
        let p = self.live.params;
        if p.stiffness <= 0.0
            || !(ratios[0] <= ratio
                && ratio <= ratios[ratios.len() - 1]
                && 0.0 <= depth
                && depth <= depths[depths.len() - 1])
        {
            return;
        }
        self.state.mode = Mode::Pump;
        self.state.pump = round3(depth);
        self.state.freq_hz = round3(ratio * p.natural_hz());
        self.handled();
        self.live.hold(0.0);
        self.push_excitation();
        self.live.let_go();
        self.scrub = None;
        self.running = true;
    }

    // ------------------------------------------------------------- the run

    /// Held by the hand, or run away: the clock has stopped, so a test's step stops there.
    fn held(&self) -> bool {
        self.live.held.is_some() || self.live.escaped()
    }

    /// Back to rest at t = 0, waiting for Start; the landed points kept (`reset`).
    fn reset_run(&mut self) {
        self.live.reset();
        self.arrows.reset();
        self.measured_at = -1.0;
        self.swept_from = 0.0;
        self.pumped_from = None;
        self.landed = None;
        self.scrub = None;
        self.running = false;
        self.labels_at = f64::NEG_INFINITY;
        self.budget.forget();
        self.follow_sweep();
        self.redraw_response();
    }

    /// Every MEASURE_EVERY s of run: land a settled swing's point, and a pump's from rest (`_measure`).
    fn measure(&mut self) {
        let t = self.live.t();
        if self.live.held.is_some() || t - self.measured_at < MEASURE_EVERY {
            return;
        }
        self.measured_at = t;
        if self.live.sweeping() || self.state.sweep != Sweep::Hold {
            self.follow_sweep();
        }
        if let Some(point) = ld::steady(&self.live)
            && Some(point) != self.landed
        {
            self.landed = Some(self.dwell.land(point));
        }
        if let Some(q) = ld::pump_point(&self.live)
            && self.pumped_from != Some(self.live.changed_at)
        {
            self.pumped_from = Some(self.live.changed_at);
            self.pumped.push(q);
        }
        self.redraw_response();
    }

    /// Forget the landed points, the sweep's dots and the chart's points (`clear_points`).
    pub fn clear_points(&mut self) {
        self.dwell.clear();
        self.pumped.clear();
        self.live.cycles.clear();
        self.landed = None;
        self.redraw_response();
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
        while self.live.t() < end - 1e-9 && !self.held() {
            let left = end - self.live.t();
            self.live.advance(left.min(STEP) + 1e-12);
            self.measure();
        }
        self.after_step();
    }

    /// The drive cycles since the last sweep's start (they're kept in time order).
    fn cycles(&self) -> &[vib_models::duffing::Cycle] {
        let all = &self.live.cycles;
        &all[all.partition_point(|c| c.t <= self.swept_from)..]
    }

    /// The Response as the run stands (`_draw_response`).
    fn redraw_response(&mut self) {
        let key = ld::key(&self.live);
        self.response = Some(view::response_view(
            &self.state,
            &self.dwell.current(&key),
            &self.dwell.earlier(&key),
            self.cycles(),
            ld::backbone(&self.live).as_ref(),
            self.live.freq_hz(),
        ));
    }

    /// The readout under the plot.
    pub fn readout(&self) -> String {
        let key = ld::key(&self.live);
        let last = self.landed.filter(|l| l.key == key);
        view::readout(
            &self.state,
            self.live.t(),
            self.live.freq_hz(),
            self.live.sweeping(),
            self.cycles(),
            last.as_ref(),
            self.live.escaped(),
            self.live.held.is_some(),
        )
    }

    /// The phase plane as the run stands (`_draw_phase`).
    pub fn phase(&self) -> PhaseView {
        let live = &self.live;
        let fn_hz = trials::natural_hz(&live.params);
        let f = if live.excitation.mode != Mode::Free {
            live.freq_hz()
        } else {
            fn_hz
        };
        let r = &live.record;
        let from = r.window_start(PHASE_CYCLES as f64 / f.max(1e-3));
        let x = ld::col("x");
        let v = ld::col("v");
        let (mut xs, mut vs) = (Vec::new(), Vec::new());
        for (t, row) in r.t.range(from..).zip(r.rows.range(from..)) {
            if *t > live.changed_at {
                xs.push(row[x]);
                vs.push(row[v]);
            }
        }
        view::phase_view(
            &xs,
            &vs,
            &view::section(&live.cycles, live.changed_at),
            ld::harmonics(live, &ORDERS).as_ref(),
        )
    }

    pub fn chart_view(&self) -> ChartView {
        view::chart_view(&self.state, &self.pumped, self.live.freq_hz())
    }

    /// Floquet's chart at the damping now, if it shows (~0.2 s): on a worker after a change, the chart keeping the
    /// last meanwhile; `now` when its tab is picked (`_work_out_chart`).
    pub fn work_out_chart(&mut self, now: bool) {
        let s = &self.state;
        if !(s.theory && s.stiffness > 0.0 && s.tab == TAB_CHART) {
            return;
        }
        let zeta = s.oscillator().zeta();
        if self.chart_zeta == Some(zeta) {
            return;
        }
        self.chart_zeta = Some(zeta);
        if now {
            self.chart = Some(view::chart(zeta));
            self.chart_job = None;
        } else {
            let (tx, rx) = channel();
            std::thread::spawn(move || {
                let _ = tx.send(view::chart(zeta)); // the page may have moved on: nothing to tell
            });
            self.chart_job = Some(rx);
        }
    }

    /// The worker's chart in, if it's for the damping now.
    fn collect_chart(&mut self) {
        let Some(rx) = &self.chart_job else { return };
        if let Ok(c) = rx.try_recv() {
            self.chart_job = None;
            if Some(c.zeta) == self.chart_zeta {
                self.chart = Some(c);
            }
        }
    }

    fn set_tab_to(&mut self, tab: usize) {
        self.state.tab = tab.min(TABS.len() - 1);
        self.work_out_chart(true);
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
        let speed = (*value).abs().max(range.0.abs().max(1e-3)) * 0.005;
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

    fn combo(ui: &mut egui::Ui, label: &str, at: &mut usize, names: &[&str], tip: &str, enabled: bool) -> bool {
        let l = ui.label(label);
        let before = *at;
        let r = ui
            .add_enabled_ui(enabled, |ui| {
                egui::ComboBox::from_id_salt(label)
                    .selected_text(names[before])
                    .width(170.0)
                    .show_ui(ui, |ui| {
                        for (i, n) in names.iter().enumerate() {
                            ui.selectable_value(at, i, *n);
                        }
                    })
                    .response
            })
            .inner
            .labelled_by(l.id);
        let name = label.trim_end_matches(':').to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::ComboBox, enabled, &name));
        rich::tip(r, tip);
        ui.end_row();
        *at != before
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let tips: HashMap<&str, String> = [
            "mass",
            "stiffness",
            "cubic",
            "damping",
            "mode",
            "force",
            "pump",
            "freq",
            "sweep",
        ]
        .into_iter()
        .map(|k| (k, self.tip(k)))
        .collect();
        let mut what = None;
        ui.strong("Oscillator");
        egui::Grid::new("oscillator").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            let mut params = Self::number(ui, "Mass m:", &mut s.mass, (0.05, 50.0), 3, " kg", &tips["mass"]);
            params |= Self::number(
                ui,
                "Stiffness k:",
                &mut s.stiffness,
                (0.0, 1e4),
                1,
                " N/m",
                &tips["stiffness"],
            );
            params |= Self::number(ui, "Cubic k₃:", &mut s.cubic, (-1e6, 1e6), 1, " N/m³", &tips["cubic"]);
            params |= Self::number(
                ui,
                "Damping c:",
                &mut s.damping,
                (0.0, 100.0),
                3,
                " N·s/m",
                &tips["damping"],
            );
            if params {
                what = Some(Changed::Params);
            }
        });
        rich::label(ui, &view::info(&self.state), true);
        ui.separator();

        ui.strong("What acts on it");
        egui::Grid::new("what acts on it").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            let mut mode = MODES.iter().position(|m| *m == s.mode).unwrap_or(0);
            let mut excitation = Self::combo(ui, "Mode:", &mut mode, &MODE_NAMES, &tips["mode"], true);
            s.mode = MODES[mode];
            if s.mode == Mode::Drive {
                excitation |= Self::number(ui, "Force F:", &mut s.force, (0.0, 1e4), 3, " N", &tips["force"]);
            }
            if s.mode == Mode::Pump {
                excitation |= Self::number(ui, "Pump μ:", &mut s.pump, (0.0, 1.0), 3, "", &tips["pump"]);
            }
            excitation |= Self::number(
                ui,
                "Frequency f:",
                &mut s.freq_hz,
                (0.01, 100.0),
                3,
                " Hz",
                &tips["freq"],
            );
            if excitation {
                what = what.or(Some(Changed::Excitation));
            }
            let mut sweep = SWEEPS.iter().position(|w| *w == s.sweep).unwrap_or(0);
            if Self::combo(
                ui,
                "Sweep:",
                &mut sweep,
                &SWEEP_NAMES,
                &tips["sweep"],
                s.mode != Mode::Free,
            ) {
                s.sweep = SWEEPS[sweep];
                what = Some(Changed::Sweep); // one control changes in a frame
            }
        });
        if let Some(w) = what {
            self.changed(w);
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
                Run::StartPlacing(..) | Run::StopPlacing => {} // its trials ask for a choice, not a line
            }
        }
    }

    // ------------------------------------------------------------- the center

    /// The swing and its velocity at the scrubbed instant, or now.
    fn shown_at(&self, scrubbed: Option<f64>) -> (f64, f64) {
        let r = &self.live.record;
        match scrubbed {
            Some(t) => (
                r.interp(ld::col("x"), t).unwrap_or(0.0),
                r.interp(ld::col("v"), t).unwrap_or(0.0),
            ),
            None => (self.live.x(), self.live.v()),
        }
    }

    /// The largest swing in the PEAK_SECONDS up to `until`.
    fn peak(&self, until: f64) -> f64 {
        let r = &self.live.record;
        let x = ld::col("x");
        r.t.iter()
            .zip(&r.rows)
            .filter(|(t, _)| **t >= until - PEAK_SECONDS && **t <= until)
            .fold(0.0f64, |m, (_, row)| m.max(row[x].abs()))
    }

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let t = self.live.t();
        let scrubbed = self.scrub.filter(|s| *s < t - 1e-9);
        let (x, _) = self.shown_at(scrubbed);
        match scrubbed {
            Some(s) => self.body.fit(self.peak(s).max(x.abs()), true),
            None => {
                let mut peak = self.peak(t);
                if let Some(h) = self.live.held {
                    peak = peak.max(h.abs());
                }
                // paused, the scrub at the end: fitted at once, as the Python's `_on_scrubbed` there
                let paused = !self.running && self.scrub.is_some();
                self.body.fit(if paused { peak.max(x.abs()) } else { peak }, paused);
            }
        }
        self.body.gone = self.live.escaped() && scrubbed.is_none();
        let fb = ld::free_body(&self.live, Some(&mut self.arrows));
        if !self.running
            || t - self.labels_at >= TEXT_EVERY
            || self.labels.len() != fb.arrows.len() + 1
            || t < self.labels_at
        {
            self.labels = fb
                .arrows
                .iter()
                .chain([&fb.net])
                .map(|a| fmt(a.value.abs(), "N"))
                .collect();
            self.labels_at = t;
        }
        let height = (ui.available_height() * 0.36).clamp(170.0, 280.0);
        let body_paint = Paint {
            structure: paint("structure"),
            mass: paint("mass.0"),
            grey: paint("grey"),
            muted: paint("muted"),
            strong: paint("strong"),
            background: paint("background"),
        };
        let width = ui.available_width();
        let did = ui
            .horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let did = ui
                    .allocate_ui(egui::vec2(0.58 * width, height), |ui| {
                        self.body.ui(ui, height, x, None, &body_paint)
                    })
                    .inner;
                ui.add(egui::Separator::default().vertical().spacing(0.0));
                ui.allocate_ui(egui::vec2(ui.available_width(), height), |ui| {
                    free_body(ui, height, &fb, &self.labels, paint)
                });
                did
            })
            .inner;
        self.hand(did);

        ui.horizontal_wrapped(|ui| {
            ui.label("Speed:");
            let speed = egui::ComboBox::from_id_salt("speed")
                .selected_text(speed_text(SPEEDS[self.speed]))
                .show_ui(ui, |ui| {
                    for (i, s) in SPEEDS.iter().enumerate() {
                        ui.selectable_value(&mut self.speed, i, speed_text(*s));
                    }
                })
                .response
                .on_hover_text("Simulated seconds per second.");
            speed.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Speed"));
            ui.label(self.clock(scrubbed));
        });
        let rest = ui.available_height() - ui.spacing().item_spacing.y - READOUT_PX;
        self.strip(ui, rest.max(120.0), paint, scrubbed);
        rich::label(ui, &self.readout(), false);
    }

    /// The run's clock (paused and scrubbed, the instant shown and where it's paused).
    pub fn clock(&self, scrubbed: Option<f64>) -> String {
        let t = self.live.t();
        match scrubbed {
            Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(t, 4)),
            None => format!("t = {} s", number(t, 4)),
        }
    }

    fn hand(&mut self, did: Vec<Did>) {
        for d in did {
            match d {
                Did::Grabbed => {
                    self.scrub = None;
                    self.handled();
                    let x = self.live.x();
                    self.body.start_pluck_reaching(x, PLUCK_REACH);
                    self.live.hold(x);
                }
                Did::Pulled(x) => self.live.hold(x),
                Did::LetGo => {
                    self.live.let_go();
                    self.running = true; // a pluck sets it going
                }
                Did::GripTaken(name) => self.grip_start = *self.grip_field(name),
                Did::GripMoved(name, distance) => {
                    let grip = trials::grips()
                        .into_iter()
                        .find(|g| g.name == name)
                        .expect("a grip on the mass, the spring or the damper");
                    *self.grip_field(name) = grip.dragged(self.grip_start, distance);
                    self.changed(Changed::Params);
                }
            }
        }
    }

    fn strip(&mut self, ui: &mut egui::Ui, h: f32, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let live = &self.live;
        let end = live.t();
        let r = &live.record;
        let from = r.window_start(STRIP_SECONDS);
        let t: Vec<f64> = r.t.range(from..).copied().collect();
        let x = Curve::new(t, r.column(ld::col("x"), from));
        let (x0, x1) = ((end - STRIP_SECONDS).max(0.0), end.max(STRIP_SECONDS));
        let marks: Vec<f64> = live
            .edits
            .iter()
            .copied()
            .filter(|m| *m > end - STRIP_SECONDS)
            .collect();
        let scrub_at = scrubbed.or(self.scrub);
        let lin = (false, false);
        let response = still(ui, "strip", h, "Time (s)", "Displacement x (m)").show(ui, |p| {
            p.set_plot_bounds_x(x0..=x1);
            p.line(line("x", &x, paint("mass.0"), 1.0, lin));
            for m in &marks {
                p.vline(
                    VLine::new("change", *m)
                        .color(paint("faint"))
                        .style(LineStyle::Dashed { length: 5.0 }),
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
            && let Some(first) = self.live.record.t.front()
        {
            self.scrub = Some(at.x.clamp(first.max(end - STRIP_SECONDS), end));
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
            self.set_tab_to(self.state.tab);
        }
        ui.separator();
        match self.state.tab {
            TAB_RESPONSE => self.response_tab(ui, paint),
            TAB_PHASE => self.phase_tab(ui, paint),
            TAB_CHART => self.chart_tab(ui, paint),
            _ => {
                rich::label(ui, THEORY, false);
            }
        }
    }

    /// "Show the theory" and "Clear points", above the Response and the chart.
    fn buttons(&mut self, ui: &mut egui::Ui) {
        let theory_tip = self.tip("theory");
        let (mut theory, mut clear) = (false, false);
        ui.horizontal_wrapped(|ui| {
            let r = ui.checkbox(&mut self.state.theory, "Show the theory");
            theory = r.changed();
            rich::tip(r, &theory_tip);
            let r = ui.button("Clear points");
            clear = r.clicked();
            rich::tip(r, CLEAR_TIP);
        });
        if theory {
            self.redraw_response();
            self.work_out_chart(false);
        }
        if clear {
            self.clear_points();
        }
    }

    fn response_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        self.buttons(ui);
        if self.response.is_none() {
            self.redraw_response();
        }
        let v = self.response.as_ref().expect("worked out above");
        let lin = (false, false);
        let shown = |key: &str| if v.legend.contains(&key) { legend_name(key) } else { "" };
        let h = (ui.available_height() - 60.0).max(220.0);
        let (x0, x1) = v.x_span;
        let (y0, y1) = v.y_span;
        let response = still(ui, "response", h, "Frequency (Hz)", &format!("{} (m)", v.y_label))
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds(egui_plot::PlotBounds::from_min_max([x0, y0], [x1, y1]));
                if let Some(th) = &v.theory {
                    let curves: [(&str, &Curve, Color32, f32, bool); 4] = [
                        ("linear", &th.linear, paint("faint"), 1.0, false),
                        ("backbone", &th.backbone, paint("grey"), 1.5, true),
                        ("unstable", &th.unstable, paint("strong"), 1.5, true),
                        ("stable", &th.stable, paint("strong"), 1.5, false),
                    ];
                    for (key, curve, c, w, broken) in curves {
                        for (i, piece) in pieces(curve).iter().enumerate() {
                            let name = if i == 0 { shown(key) } else { "" };
                            let l = line(name, piece, c, w, lin);
                            p.line(match (broken, key) {
                                (true, "backbone") => l.style(LineStyle::Dotted { spacing: 4.0 }),
                                (true, _) => l.style(LineStyle::Dashed { length: 6.0 }),
                                _ => l,
                            });
                        }
                    }
                    for pair in th.jumps.x.chunks(2).zip(th.jumps.y.chunks(2)) {
                        let seg = Curve::new(pair.0.to_vec(), pair.1.to_vec());
                        p.line(line("", &seg, paint("strong"), 1.0, lin));
                    }
                }
                p.points(dots(shown("up"), &v.up, paint("mass.0"), 2.0, true, lin));
                p.points(dots(shown("down"), &v.down, paint("mass.1"), 2.0, true, lin));
                p.points(dots(shown("bone"), &v.bone, paint("mass.2"), 2.5, true, lin));
                p.points(dots(shown("earlier"), &v.earlier, paint("grey"), 3.5, false, lin));
                p.points(dots(shown("points"), &v.points, paint("force"), 4.5, true, lin));
                p.points(dots("", &v.now, paint("mass.0"), 5.0, true, lin));
            });
        rich::tip(response.response, &self.tip("response_plot"));
        rich::label(ui, &v.note, true);
    }

    fn phase_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let t = self.live.t();
        let scrubbed = self.scrub.filter(|s| *s < t - 1e-9);
        let (x, v) = self.shown_at(scrubbed);
        let pv = self.phase();
        let now = Curve::new(vec![x], vec![v]);
        let lin = (false, false);
        let h = (ui.available_height() - 60.0).max(220.0);
        let response = still(ui, "phase plane", h, "Displacement (m)", "Velocity (m/s)").show(ui, |p| {
            p.line(line("", &pv.path, paint("mass.0"), 1.5, lin));
            p.points(dots("", &pv.section, paint("force"), 2.0, true, lin));
            p.points(dots("", &now, paint("mass.0"), 5.0, true, lin));
        });
        rich::tip(response.response, &self.tip("phase_plot"));
        rich::label(ui, &pv.note, true);
    }

    fn chart_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        self.collect_chart();
        if self.chart_job.is_some() {
            ui.ctx().request_repaint(); // the worker's chart comes in on a later frame
        }
        let cv = self.chart_view();
        let (ratios, depths) = (chart_ratios(), chart_depths());
        let (r0, r1) = (ratios[0], ratios[ratios.len() - 1]);
        let (d0, d1) = (depths[0], depths[depths.len() - 1]);
        let shown = self.state.theory && self.state.stiffness > 0.0;
        let chart = self.chart.as_ref().filter(|_| shown);
        let lin = (false, false);
        let h = (ui.available_height() - 60.0).max(220.0);
        let pressed = ui.input(|i| i.pointer.primary_clicked());
        let response = still(
            ui,
            "ince-strutt",
            h,
            "Pump frequency / natural frequency",
            "Pump depth μ",
        )
        .with(|p| p.show_grid(false))
        .show(ui, |p| {
            p.set_plot_bounds(egui_plot::PlotBounds::from_min_max([r0, d0], [r1, d1]));
            if chart.is_none() {
                // with the colors, these are painted over them below
                p.points(dots("", &cv.grew, paint("strong"), 4.5, true, lin));
                p.points(dots("", &cv.stayed, paint("strong"), 4.5, false, lin));
                p.points(dots("", &cv.now, paint("strong"), 7.0, false, lin));
            }
            let clicked = p.response().clicked() || (pressed && p.response().hovered());
            (p.pointer_coordinate(), clicked)
        });
        if let Some(c) = chart {
            let painter = ui.painter_at(*response.transform.frame());
            paint_chart(&painter, &response.transform, c, &ratios, &depths, paint);
            // the tongue and the points over the colors, as the Python's items stack
            let at = |x: f64, y: f64| response.transform.position_from_point(&PlotPoint::new(x, y));
            for piece in pieces(&c.tongue) {
                let pts: Vec<_> = piece.x.iter().zip(&piece.y).map(|(x, y)| at(*x, *y)).collect();
                painter.add(egui::Shape::dashed_line(
                    &pts,
                    Stroke::new(1.5, paint("strong")),
                    6.0,
                    4.0,
                ));
            }
            for (curve, filled, radius) in [(&cv.grew, true, 4.5), (&cv.stayed, false, 4.5), (&cv.now, false, 7.0)] {
                for (x, y) in curve.x.iter().zip(&curve.y) {
                    let p = at(*x, *y);
                    if filled {
                        painter.circle(p, radius, paint("strong"), Stroke::new(1.0, paint("background")));
                    } else {
                        painter.circle_stroke(p, radius, Stroke::new(1.5, paint("strong")));
                    }
                }
            }
        }
        rich::tip(response.response.clone(), &self.tip("chart_plot"));
        if let (Some(at), true) = response.inner {
            self.pump_at(at.x, at.y);
        }
        rich::label(ui, &cv.note, true);
    }
}

/// A Response series' name in the legend.
fn legend_name(key: &str) -> &'static str {
    LEGEND.iter().find(|(k, _)| *k == key).map_or("", |(_, name)| name)
}

/// The chart's color for a growth rate: blank where the swing dies away, shading up to the force's color as it grows
/// faster, a step at zero so the faintest growth shows (`_chart_lut`, through pyqtgraph's 256-entry table).
pub fn chart_color(growth: f64, back: Color32, hot: Color32) -> Color32 {
    let n = 256.0;
    let (lo, hi) = LEVELS;
    let index = ((growth - lo) * n / (hi - lo)).floor().clamp(0.0, n - 1.0);
    let zero = (n * -lo / (hi - lo)).round();
    let w = ((index - zero) / (n - 1.0 - zero)).clamp(0.0, 1.0);
    let w = if w > 0.0 { 0.25 + 0.75 * w } else { 0.0 };
    let mix = |a: u8, b: u8| (a as f64 * (1.0 - w) + b as f64 * w) as u8;
    Color32::from_rgb(mix(back.r(), hot.r()), mix(back.g(), hot.g()), mix(back.b(), hot.b()))
}

/// Floquet's chart in color, a cell a (ratio, depth), and its zero isocurve (rest's stability boundary) by marching
/// squares, under the tongue and the points.
fn paint_chart(
    painter: &egui::Painter,
    transform: &PlotTransform,
    c: &Chart,
    ratios: &[f64],
    depths: &[f64],
    paint: &dyn Fn(&str) -> Color32,
) {
    let (dr, dm) = (ratios[1] - ratios[0], depths[1] - depths[0]);
    let at = |x: f64, y: f64| transform.position_from_point(&PlotPoint::new(x, y));
    let (back, hot) = (paint("background"), paint("force"));
    let mut mesh = egui::Mesh::default();
    for (i, r) in ratios.iter().enumerate() {
        for (j, m) in depths.iter().enumerate() {
            let rect = egui::Rect::from_two_pos(at(r - dr / 2.0, m - dm / 2.0), at(r + dr / 2.0, m + dm / 2.0));
            mesh.add_colored_rect(rect.expand(0.5), chart_color(c.growth[i][j], back, hot));
        }
    }
    painter.add(egui::Shape::mesh(mesh));
    let g = |i: usize, j: usize| c.growth[i][j];
    let cross = |a: (f64, f64, f64), b: (f64, f64, f64)| {
        let t = a.2 / (a.2 - b.2);
        at(a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))
    };
    let stroke = Stroke::new(1.5, hot);
    for i in 0..ratios.len() - 1 {
        for j in 0..depths.len() - 1 {
            let corners = [
                (ratios[i], depths[j], g(i, j)),
                (ratios[i + 1], depths[j], g(i + 1, j)),
                (ratios[i + 1], depths[j + 1], g(i + 1, j + 1)),
                (ratios[i], depths[j + 1], g(i, j + 1)),
            ];
            if corners.iter().any(|c| !c.2.is_finite()) {
                continue;
            }
            let mut hits = Vec::new();
            for k in 0..4 {
                let (a, b) = (corners[k], corners[(k + 1) % 4]);
                if (a.2 > 0.0) != (b.2 > 0.0) {
                    hits.push(cross(a, b));
                }
            }
            for pair in hits.chunks(2) {
                if pair.len() == 2 {
                    painter.line_segment([pair[0], pair[1]], stroke);
                }
            }
        }
    }
}

impl Default for DuffingPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for DuffingPage {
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
        self.apply_trial(&DuffingState {
            tab,
            ..DuffingState::default()
        });
        self.running = false; // as it opened: at rest, waiting for Start (a trial's setup starts a drive)
        self.trial_box.unpick();
    }

    fn can_pluck(&self) -> bool {
        true
    }

    /// The mass pulled 50 mm.
    fn pluck_hold(&mut self) {
        self.hand(vec![Did::Grabbed, Did::Pulled(0.05)]);
    }

    fn pluck_release(&mut self) {
        self.hand(vec![Did::LetGo]);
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
        self.set_tab_to(i);
    }

    fn practice_state(&self) -> Option<&dyn std::any::Any> {
        Some(&self.state)
    }

    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<DuffingState>()
            .expect("Duffing & Mathieu's setup is its state");
        self.apply_trial(t);
    }

    fn step(&mut self, seconds: f64) {
        self.run_for(seconds);
    }

    fn sim_clock(&self) -> Option<(f64, f64)> {
        Some((self.live.t(), SPEEDS[self.speed]))
    }

    fn set_speed(&mut self, speed: f64) -> bool {
        let Some(i) = crate::timing::speed_index(&SPEEDS, speed) else {
            return false;
        };
        self.speed = i;
        true
    }

    fn frame(&mut self, dt: f64) {
        if !self.running {
            return;
        }
        let wanted = dt * SPEEDS[self.speed];
        let duration = wanted.min(self.budget.allows(wanted));
        let (began, before) = (Instant::now(), self.live.t());
        crate::timing::stepping(|| self.live.advance(duration));
        let ran = self.live.t() - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.measure();
        self.after_step();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        present::left("duffing controls")
            .resizable(true)
            .default_size(280.0)
            .size_range(220.0..=380.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("duffing tabs")
            .resizable(true)
            .default_size(440.0)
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
