//! Self-excited vibration, ported (#689 item 14, port step 3) from `gui/self_excited.py`: Fluid–structure's cylinder on
//! a spring, now in a flow that feeds it. A block on a moving belt, a square section in wind, a cylinder in a current
//! or a wing section runs live, each drawing on a steady source until it swings, and is changed as it runs.
//!
//! The body is stepped as it runs (`vib_models::live_self::LiveSelf`, golden-checked against the Python), not worked
//! out in advance. Left: what runs (the switch), then its boxes: the speed that feeds it, its mass, spring and damper,
//! and its own (the belt's friction, the section's side, the cylinder's diameter, the wing's center of mass); then the
//! Things to try (`native/data/self_excited_page.json`, the Python's). Center: the body (`self_drawn::SelfView`: tap
//! it, drag the grips to change it as it runs, the momentum kept), the forces on it beside it, the run's speed and
//! clock, its displacement (the change marked; paused, scrubbed) and the readout. Right: the points the reader lands,
//! by tab: Onset (each tap's ζ and frequency against the speed), Amplitude (each steady swing, and its frequency,
//! against the speed), Phase plane (the path, and what the source fed and the damper took over the last cycle), with
//! the theory on request; and Theory, which points to the notes.
//!
//! What each panel shows is `vib_models::self_views`'; what lands, and when, is `self_trials::Lander`'s (the Python's
//! `_measure`); this binds the controls to the state (`SelfState`) and draws.
//!
//! Working on it: `tests/self_page.rs` (every control named, a tap landing its onset, a swing its amplitude, the
//! grips, the predictions after play, Defaults, a practice setup).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32};
use egui_plot::{LineStyle, PlotBounds, VLine};
use serde_json::Value;
use vib_models::free_body::ArrowScale;
use vib_models::live_self::{self as ls, Body, CAPACITY, LiveSelf, REST, TAP_LIMIT, col};
use vib_models::plot::Curve;
use vib_models::self_trials::{
    BODIES, BODY_NAMES, Lander, SelfState, TAB_AMPLITUDE, TAB_ONSET, TAB_PHASE, body_tab, grips,
};
use vib_models::self_views::{
    self as view, AmplitudeView, OnsetView, PHASE_PERIODS, amplitude_label, speed_axis, speed_label,
};
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, fmt, number};

use crate::data::ThemeData;
use crate::drawn::{free_body_columns, free_body_named};
use crate::look::color;
use crate::page::Page;
use crate::plots::{self, dashed, dots, line, still};
use crate::present;
use crate::rich;
use crate::self_drawn::{MAX_DRAG, SWING, SelfDid, SelfPaint, SelfView, Trail, WAKE_WAVE};
use crate::trials::{Ask, Run, TrialBox};

pub const TABS: [&str; 4] = ["Onset", "Amplitude", "Phase plane", "Theory"];
pub const DATA: &str = include_str!("../../data/self_excited_page.json");
pub const SPEEDS: [f64; 8] = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0];
pub const STRIP_SECONDS: f64 = 20.0; // the strip's window
const PEAK_SECONDS: f64 = 4.0; // the drawing's magnification follows the swing this recent
const TAP_ROOM: f64 = 0.9; // a drag from rest reaches this share of the tap's limit (`live_self::TAP_LIMIT`)
const WAKE_SECONDS: f64 = 6.0; // the cylinder's wake drawn this far back, at most
const WAKE_POINTS: usize = 240;
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const STEP: f64 = 0.05; // s: a test's step's slice (the Python's LivePage.STEP)
const TEXT_EVERY: f64 = 0.2; // s between rewrites of the free-body diagram's sizes
const READOUT_PX: f32 = 40.0; // the readout under the plot: room for two lines
const FORCES_NAME: &str = "The forces on the mass";
const TRIALS_TIP: &str = "<p>Setups to come back to, each showing one idea from the notes. Once you've handled \
the body, some ask you to predict what you'll see first.</p>";
const THEORY: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run \
bar, or F1.</p>";
const CLEAR_TIP: &str = "<p>Forget the landed points, on every tab.</p>";

fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

/// A trial from the exported JSON (`core/plain.py`'s form of `SelfTrial`): a field it leaves out, the default's.
pub fn trial(v: &Value) -> SelfState {
    let d = SelfState::default();
    let f = |k: &str, dv: f64| v[k].as_f64().unwrap_or(dv);
    SelfState {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        body: v["body"].as_str().and_then(Body::from_text).unwrap_or(d.body),
        speed: v["speed"].as_f64(),
        mass: v["mass"].as_f64(),
        stiffness: v["stiffness"].as_f64(),
        damping: v["damping"].as_f64(),
        static_mu: f("static", d.static_mu),
        kinetic: f("kinetic", d.kinetic),
        side: f("side", d.side),
        diameter: f("diameter", d.diameter),
        x_cg: f("x_cg", d.x_cg),
        start_mm: f("start_mm", d.start_mm),
        theory: v["theory"].as_bool().unwrap_or(d.theory),
        tab: v["tab"].as_u64().map_or(d.tab, |x| x as usize),
    }
}

/// A curve's pieces between its NaNs (the Python's `connect="finite"`).
fn pieces(c: &Curve) -> Vec<Curve> {
    let mut out = Vec::new();
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for (a, b) in c.x.iter().zip(&c.y) {
        if a.is_finite() && b.is_finite() {
            x.push(*a);
            y.push(*b);
        } else if !x.is_empty() {
            out.push(Curve::new(std::mem::take(&mut x), std::mem::take(&mut y)));
        }
    }
    if !x.is_empty() {
        out.push(Curve::new(x, y));
    }
    out
}

/// A label's Python rich text as an axis reads it: U/f<sub>n</sub>D as U/fₙD.
fn axis_text(label: &str) -> String {
    label.replace("f<sub>n</sub>", "fₙ")
}

/// The same, as a screen reader names the Python's plot.
fn axis_name(label: &str) -> String {
    label.replace("<sub>", "").replace("</sub>", "")
}

/// The landed tabs' views, kept until the state or the points change (the theory's curves take a while).
struct Views {
    state: SelfState,
    counts: (usize, usize),
    onset: OnsetView,
    amplitude: AmplitudeView,
}

pub struct SelfPage {
    pub live: LiveSelf,
    pub state: SelfState, // the controls' values, resolved: what Defaults and a practice spec read
    pub trials: Vec<SelfState>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub body: SelfView,
    pub speed: usize,
    pub lander: Lander,
    arrows: ArrowScale,
    labels: Vec<String>, // the free-body diagram's sizes as last written
    labels_at: f64,
    handled_at: Option<f64>,
    grip_start: f64,
    budget: Budget,
    pub scrub: Option<f64>,
    views: Option<Views>,
}

impl SelfPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/self_excited_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<SelfState> = list.iter().map(trial).collect();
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
        let state = SelfState::default().resolved();
        let mut page = Self {
            live: LiveSelf::new(state.params(), CAPACITY),
            state,
            trials,
            trial_box,
            tips,
            running: false,
            body: SelfView::default(),
            speed: 3,
            lander: Lander::default(),
            arrows: ArrowScale::new(1.0),
            labels: Vec::new(),
            labels_at: f64::NEG_INFINITY,
            handled_at: None,
            grip_start: 0.0,
            budget: Budget::default(),
            scrub: None,
            views: None,
        };
        page.push_params();
        page.fit(None, true);
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    // ------------------------------------------------------------- the state

    /// A setup: the body as it says, from rest, then let go from `start_mm` and run (a cylinder just runs).
    pub fn apply_trial(&mut self, t: &SelfState) {
        self.state = SelfState {
            name: String::new(),
            note: String::new(),
            start_mm: 0.0, // how it starts is the trial's, not a control's
            ..t.resolved()
        };
        self.push_params();
        self.reset_run();
        self.handled_at = None;
        if t.start_mm != 0.0 {
            let rest = self.live.params.rest();
            self.live.hold(rest + 1e-3 * t.start_mm);
            self.let_go();
            self.fit(None, true);
        }
        if t.start_mm != 0.0 || t.body == Body::Viv {
            self.running = true;
        }
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t);
        }
    }

    /// The live body to the boxes: a live change (the motion kept); another body starts at rest (`_push_params`).
    fn push_params(&mut self) {
        let p = self.state.params();
        self.live.set_params(p);
        self.body.set_body(p);
    }

    /// A box's change, as the reader's: `field` set to `value` (tests and the parity check).
    pub fn set_field(&mut self, field: &str, value: f64) {
        let s = &mut self.state;
        match field {
            "speed" => s.speed = Some(value),
            "mass" => s.mass = Some(value),
            "stiffness" => s.stiffness = Some(value),
            "damping" => s.damping = Some(value),
            "static" => s.static_mu = value,
            "kinetic" => s.kinetic = value,
            "side" => s.side = value,
            "diameter" => s.diameter = value,
            "x_cg" => s.x_cg = value,
            _ => panic!("no field {field}"),
        }
        self.handled();
        self.push_params();
    }

    /// The body picked, as the reader's: its own boxes, from rest (`_on_field("body")`).
    pub fn set_body(&mut self, body: Body) {
        self.handled();
        let s = SelfState {
            body,
            speed: None,
            mass: None,
            stiffness: None,
            damping: None,
            ..self.state.clone()
        };
        self.state = SelfState {
            tab: body_tab(body),
            ..s.resolved()
        };
        self.push_params();
        self.reset_run();
    }

    /// The box a grip moves.
    fn grip_field(&mut self, name: &str) -> &mut Option<f64> {
        match name {
            "mass" => &mut self.state.mass,
            "stiffness" => &mut self.state.stiffness,
            "damping" => &mut self.state.damping,
            _ => &mut self.state.speed,
        }
    }

    // ------------------------------------------------------------- the run

    fn held(&self) -> bool {
        self.live.held.is_some()
    }

    fn let_go(&mut self) {
        self.live.let_go();
        self.lander.tapped(&self.live);
    }

    /// Back to rest at t = 0, waiting for Start; the landed points kept (`reset`).
    fn reset_run(&mut self) {
        self.live.reset();
        self.arrows.reset();
        self.lander.restart();
        self.scrub = None;
        self.running = false;
        self.labels_at = f64::NEG_INFINITY;
        self.budget.forget();
        self.fit(None, true);
    }

    /// Forget the landed points, on every tab (`clear_points`).
    pub fn clear_points(&mut self) {
        self.lander.clear();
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
        while self.live.t < end - 1e-9 && !self.held() {
            let left = end - self.live.t;
            self.live.advance(left.min(STEP) + 1e-12);
            self.lander.measure(&self.live);
        }
        self.after_step();
    }

    /// The body's largest swing from rest over the last PEAK_SECONDS (to `at`), a hand's pull too (`_peak`).
    fn peak(&self, at: Option<f64>) -> f64 {
        let live = &self.live;
        let end = at.unwrap_or(live.t);
        let rest = live.params.rest();
        let x = col("x");
        let r = &live.record;
        let from = r.window_start(STRIP_SECONDS);
        let mut peak =
            r.t.range(from..)
                .zip(r.rows.range(from..))
                .filter(|(t, _)| **t >= end - PEAK_SECONDS && **t <= end)
                .fold(0.0f64, |m, (_, row)| m.max((row[x] - rest).abs()));
        if let (Some(h), None) = (live.held, at) {
            peak = peak.max((h - rest).abs());
        }
        peak
    }

    /// The drawing's magnification: the recent swing's, or at rest a tap's (a whole drag from rest a tap) (`_fit`).
    fn fit(&mut self, at: Option<f64>, at_once: bool) {
        let tap = TAP_ROOM * TAP_LIMIT * self.live.params.scale() * SWING / MAX_DRAG;
        let peak = self.peak(at);
        self.body.fit(peak.max(tap), at_once);
    }

    /// The readout under the strip.
    pub fn readout(&self) -> String {
        let p = &self.live.params;
        let moving = self.peak(None) > REST * p.scale();
        view::readout(
            &self.state,
            self.live.t,
            self.held(),
            moving,
            self.live.stuck,
            self.lander.fresh(&self.live),
        )
    }

    fn set_tab_to(&mut self, tab: usize) {
        self.state.tab = tab.min(TABS.len() - 1);
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let roles: HashMap<String, Color32> = [
            "force",
            "fit",
            "energy.potential",
            "energy.dissipated",
            "energy.added",
            "energy.kinetic",
            "mass.0",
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
        let v = ui.visuals(); // the Python's rich text, μ<sub>s</sub>, on one line
        let job = rich::job(label, v.text_color(), v.strong_text_color(), f32::INFINITY);
        let l = ui.add(egui::Label::new(job).extend());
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
        let name = rich::plain(label.trim_end_matches(':'));
        let r = r.labelled_by(l.id);
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    /// A box for a value the body gives until set (`None`): it shows the resolved value.
    #[allow(clippy::too_many_arguments)]
    fn own(
        ui: &mut egui::Ui,
        label: &str,
        value: &mut Option<f64>,
        range: (f64, f64),
        digits: usize,
        suffix: &str,
        tip: &str,
    ) -> bool {
        let mut v = value.unwrap_or(range.0);
        let changed = Self::number(ui, label, &mut v, range, digits, suffix, tip);
        if changed {
            *value = Some(v);
        }
        changed
    }

    fn combo(ui: &mut egui::Ui, label: &str, at: &mut usize, names: &[&str], tip: &str) -> bool {
        let l = ui.label(label);
        let before = *at;
        let r = egui::ComboBox::from_id_salt(label)
            .selected_text(names[before])
            .width(190.0)
            .show_ui(ui, |ui| {
                for (i, n) in names.iter().enumerate() {
                    ui.selectable_value(at, i, *n);
                }
            })
            .response
            .labelled_by(l.id);
        let name = label.trim_end_matches(':').to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::ComboBox, true, &name));
        rich::tip(r, tip);
        ui.end_row();
        *at != before
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let tips: HashMap<&str, String> = [
            "body",
            "speed",
            "mass",
            "stiffness",
            "damping",
            "static",
            "kinetic",
            "side",
            "diameter",
            "x_cg",
        ]
        .into_iter()
        .map(|k| (k, self.tip(k)))
        .collect();
        ui.strong("What runs");
        let mut picked = None;
        egui::Grid::new("what runs").num_columns(2).show(ui, |ui| {
            let mut body = BODIES.iter().position(|b| *b == self.state.body).unwrap_or(0);
            if Self::combo(ui, "Body:", &mut body, &BODY_NAMES, &tips["body"]) {
                picked = Some(BODIES[body]);
            }
        });
        if let Some(b) = picked {
            self.set_body(b);
        }
        rich::label(ui, &view::info(&self.state), true);
        ui.separator();
        let body = self.state.body;
        let mut changed = false;
        ui.strong("Its source, mass, spring and damper");
        egui::Grid::new("its own").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            let belt = body == Body::Belt;
            changed |= Self::own(ui, speed_label(s), &mut s.speed, (0.0, 50.0), 3, " m/s", &tips["speed"]);
            changed |= Self::own(
                ui,
                "Mass m:",
                &mut s.mass,
                (0.1, 1000.0),
                3,
                if belt { " kg" } else { " kg/m" },
                &tips["mass"],
            );
            changed |= Self::own(
                ui,
                "Stiffness k:",
                &mut s.stiffness,
                (1.0, 1e5),
                2,
                " N/m",
                &tips["stiffness"],
            );
            changed |= Self::own(
                ui,
                "Damping c:",
                &mut s.damping,
                (0.0, 1000.0),
                4,
                " N·s/m",
                &tips["damping"],
            );
        });
        ui.separator();
        let s = &mut self.state;
        match body {
            Body::Belt => {
                ui.strong("The belt's friction");
                egui::Grid::new("the belt").num_columns(2).show(ui, |ui| {
                    changed |= Self::number(
                        ui,
                        "Static μ<sub>s</sub>:",
                        &mut s.static_mu,
                        (0.01, 1.5),
                        3,
                        "",
                        &tips["static"],
                    );
                    changed |= Self::number(
                        ui,
                        "Sliding μ<sub>k</sub>:",
                        &mut s.kinetic,
                        (0.01, 1.5),
                        3,
                        "",
                        &tips["kinetic"],
                    );
                });
            }
            Body::Gallop => {
                ui.strong("The section");
                egui::Grid::new("the section").num_columns(2).show(ui, |ui| {
                    changed |= Self::number(ui, "Side D:", &mut s.side, (0.01, 1.0), 3, " m", &tips["side"]);
                });
            }
            Body::Viv => {
                ui.strong("The cylinder");
                egui::Grid::new("the cylinder").num_columns(2).show(ui, |ui| {
                    changed |= Self::number(
                        ui,
                        "Diameter D:",
                        &mut s.diameter,
                        (0.01, 1.0),
                        3,
                        " m",
                        &tips["diameter"],
                    );
                });
            }
            Body::Wing => {
                ui.strong("The wing");
                egui::Grid::new("the wing").num_columns(2).show(ui, |ui| {
                    changed |= Self::number(
                        ui,
                        "Center of mass x<sub>cg</sub>:",
                        &mut s.x_cg,
                        (-0.5, 0.5),
                        2,
                        " b",
                        &tips["x_cg"],
                    );
                });
            }
        }
        if changed {
            self.handled();
            self.push_params();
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

    /// The cylinder's wake as shed up to `at`: each bit's age, the cylinder's displacement and q then (`_trail`).
    fn trail(&self, at: f64) -> Option<Trail> {
        let live = &self.live;
        if live.params.body != Body::Viv {
            return None;
        }
        let span = WAKE_SECONDS.min(3.2 / (WAKE_WAVE * live.params.shedding_hz().max(1e-3)));
        let r = &live.record;
        let from = r.window_start(span + (live.t - at));
        let kept: Vec<(f64, &[f64; ls::N_COLUMNS])> =
            r.t.range(from..)
                .copied()
                .zip(r.rows.range(from..))
                .filter(|(t, _)| *t <= at)
                .collect();
        let every = (kept.len() / WAKE_POINTS).max(1);
        let (x, a) = (col("x"), col("a"));
        let picked: Vec<&(f64, &[f64; ls::N_COLUMNS])> = kept.iter().rev().step_by(every).collect();
        Some(Trail {
            ages: picked.iter().map(|(t, _)| at - t).collect(),
            x: picked.iter().map(|(_, row)| row[x]).collect(),
            q: picked.iter().map(|(_, row)| row[a]).collect(),
        })
    }

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let t = self.live.t;
        let scrubbed = self.scrub.filter(|s| *s < t - 1e-9);
        let rest = self.live.params.rest();
        let (x, a, stuck) = match scrubbed {
            Some(s) => {
                let r = &self.live.record;
                let at = |c: &str| r.interp(col(c), s).unwrap_or(0.0);
                (at("x"), at("a"), at("stuck") > 0.5)
            }
            None => (self.live.x(), self.live.a(), self.live.stuck),
        };
        self.fit(scrubbed, scrubbed.is_some());
        let forces_tip = self.tip("forces_plot");
        let fb = view::drawn_forces(&self.live.params, ls::free_body(&self.live, Some(&mut self.arrows)));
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
        let height = (ui.available_height() * 0.45).clamp(200.0, 360.0);
        let body_paint = SelfPaint {
            structure: paint("structure"),
            fill: paint("mass.0"),
            grey: paint("grey"),
            faint: paint("faint"),
            muted: paint("muted"),
            strong: paint("strong"),
            background: paint("background"),
            on_fill: crate::controls::text_on(paint("mass.0")),
        };
        let trail = self.trail(scrubbed.unwrap_or(t));
        let belt = self.live.params.body == Body::Belt;
        let width = ui.available_width();
        let did = ui
            .horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let did = ui
                    .allocate_ui(egui::vec2(0.6 * width, height), |ui| {
                        self.body.ui(
                            ui,
                            height,
                            x - rest,
                            a,
                            stuck,
                            scrubbed.unwrap_or(t),
                            trail.as_ref(),
                            &body_paint,
                        )
                    })
                    .inner;
                ui.add(egui::Separator::default().vertical().spacing(0.0));
                let forces = ui
                    .allocate_ui(egui::vec2(ui.available_width(), height), |ui| {
                        if belt {
                            free_body_named(ui, height, &fb, &self.labels, FORCES_NAME, paint);
                        } else {
                            free_body_columns(ui, height, &fb, &self.labels, FORCES_NAME, &forces_tip, paint);
                        }
                    })
                    .response;
                if belt {
                    rich::tip(forces, &forces_tip);
                }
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
        let room = ui.available_height() - ui.spacing().item_spacing.y - READOUT_PX;
        self.strip(ui, room.max(120.0), paint, scrubbed);
        rich::label(ui, &self.readout(), false);
    }

    /// The run's clock (paused and scrubbed, the instant shown and where it's paused).
    pub fn clock(&self, scrubbed: Option<f64>) -> String {
        let t = self.live.t;
        match scrubbed {
            Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(t, 4)),
            None => format!("t = {} s", number(t, 4)),
        }
    }

    fn hand(&mut self, did: Vec<SelfDid>) {
        for d in did {
            match d {
                SelfDid::Grabbed => {
                    self.scrub = None;
                    self.handled();
                    let scale = self.live.params.scale();
                    if self.peak(None) < TAP_LIMIT * scale {
                        self.fit(None, true); // at rest: the whole drag a tap
                    }
                    let x = self.live.x();
                    self.live.hold(x);
                }
                SelfDid::Pulled(offset) => {
                    let rest = self.live.params.rest();
                    self.live.hold(rest + offset);
                }
                SelfDid::LetGo => {
                    self.let_go();
                    self.running = true; // a tap sets it going
                }
                SelfDid::GripTaken(name) => {
                    self.grip_start = self.grip_field(name).unwrap_or(0.0);
                }
                SelfDid::GripMoved(name, distance) => {
                    let grip = grips()
                        .into_iter()
                        .find(|g| g.name == name)
                        .expect("a grip on the body, the spring, the damper or the source");
                    let start = self.grip_start;
                    *self.grip_field(name) = Some(grip.dragged(start, distance));
                    self.handled();
                    self.push_params();
                }
                SelfDid::GripReleased(_) => {}
            }
        }
    }

    fn strip(&mut self, ui: &mut egui::Ui, h: f32, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let live = &self.live;
        let end = live.t;
        let r = &live.record;
        let from = r.window_start(STRIP_SECONDS);
        let t: Vec<f64> = r.t.range(from..).copied().collect();
        let x = Curve::new(t, r.column(col("x"), from));
        let (x0, x1) = ((end - STRIP_SECONDS).max(0.0), end.max(STRIP_SECONDS));
        let marks: Vec<f64> = live
            .edits
            .iter()
            .copied()
            .filter(|m| *m > end - STRIP_SECONDS)
            .collect();
        let scrub_at = scrubbed.or(self.scrub);
        let lin = (false, false);
        let label = format!("{} (m)", view::strip_label(&self.state));
        let response = still(ui, "strip", h, "Time (s)", &label).x_unprefixed().show(ui, |p| {
            p.set_plot_bounds_x(x0..=x1);
            p.line(line("x", &x, paint("mass.0"), 2.0, lin));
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

    /// The Onset and Amplitude tabs' views, worked out again only when the state or the points change.
    fn views(&mut self) -> &Views {
        let counts = (
            self.lander.landed.points.onsets.len(),
            self.lander.landed.points.amplitudes.len(),
        );
        let stale = self
            .views
            .as_ref()
            .is_none_or(|v| v.state != self.state || v.counts != counts);
        if stale {
            let pts = &self.lander.landed.points;
            self.views = Some(Views {
                state: self.state.clone(),
                counts,
                onset: view::onset_view(&self.state, &pts.onsets, None),
                amplitude: view::amplitude_view(&self.state, &pts.amplitudes, None),
            });
        }
        self.views.as_ref().expect("worked out above")
    }

    fn tabs(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let theory_tip = self.tip("theory");
        let mut clear = false;
        ui.horizontal_wrapped(|ui| {
            let r = ui.checkbox(&mut self.state.theory, "Show the theory");
            rich::tip(r, &theory_tip);
            let r = ui.button("Clear points");
            clear = r.clicked();
            rich::tip(r, CLEAR_TIP);
        });
        if clear {
            self.clear_points();
        }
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
            TAB_ONSET => self.onset_tab(ui, paint),
            TAB_AMPLITUDE => self.amplitude_tab(ui, paint),
            TAB_PHASE => self.phase_tab(ui, paint),
            _ => {
                rich::label(ui, THEORY, false);
            }
        }
    }

    /// The tabs' speed axis: the Onset tab's cylinder reads its current.
    fn across(&self, onset: bool) -> String {
        if onset && self.state.body == Body::Viv {
            "Current U (m/s)".into()
        } else {
            speed_axis(self.state.body).into()
        }
    }

    fn onset_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let across = self.across(true);
        let (zeta_tip, freq_tip) = (self.tip("zeta_plot"), self.tip("freq_plot"));
        let v = &self.views().onset;
        let lin = (false, false);
        let h = ((ui.available_height() - 70.0) / 2.0).max(170.0);
        let (x0, x1) = v.x_span;
        let response = still(ui, "zeta", h, &axis_text(&across), "Damping ratio ζ")
            .x_unprefixed()
            .y_unprefixed()
            .show(ui, |p| {
                p.set_plot_bounds(PlotBounds::from_min_max([x0, v.zeta_span.0], [x1, v.zeta_span.1]));
                p.line(line(
                    "",
                    &Curve::new(vec![x0, x1], vec![0.0, 0.0]),
                    paint("faint"),
                    1.0,
                    lin,
                ));
                for c in &v.zeta_theory {
                    for piece in pieces(c) {
                        p.line(line("", &piece, paint("strong"), 1.5, lin));
                    }
                }
                let now = Curve::new(vec![v.speed_now; 2], vec![v.zeta_span.0, v.zeta_span.1]);
                p.line(line("", &now, paint("mass.0"), 1.5, lin));
                p.points(dots("", &v.zeta_earlier, paint("grey"), 3.5, false, lin));
                p.points(dots("", &v.zeta, paint("force"), 4.5, true, lin));
            });
        plots::named(
            &response.response,
            &format!("Damping ratio ζ against {}", axis_name(&across)),
        );
        rich::tip(response.response, &zeta_tip);
        let response = still(ui, "frequency", h, &axis_text(&across), "Frequency (Hz)")
            .x_unprefixed()
            .y_unprefixed()
            .show(ui, |p| {
                p.set_plot_bounds(PlotBounds::from_min_max([x0, v.freq_span.0], [x1, v.freq_span.1]));
                for c in &v.freq_theory {
                    for piece in pieces(c) {
                        p.line(line("", &piece, paint("strong"), 1.5, lin));
                    }
                }
                let now = Curve::new(vec![v.speed_now; 2], vec![v.freq_span.0, v.freq_span.1]);
                p.line(line("", &now, paint("mass.0"), 1.5, lin));
                p.points(dots("", &v.freq_earlier, paint("grey"), 3.5, false, lin));
                p.points(dots("", &v.freq, paint("force"), 4.5, true, lin));
            });
        plots::named(
            &response.response,
            &format!("Frequency (Hz) against {}", axis_name(&across)),
        );
        rich::tip(response.response, &freq_tip);
        let note = v.note.clone();
        rich::label(ui, &note, true);
    }

    fn amplitude_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let across = self.across(false);
        let up = amplitude_label(self.state.body);
        let (amp_tip, ratio_tip) = (self.tip("amplitude_plot"), self.tip("ratio_plot"));
        let v = &self.views().amplitude;
        let lin = (false, false);
        let h = ((ui.available_height() - 70.0) / 2.0).max(170.0);
        let (x0, x1) = v.x_span;
        let response = still(ui, "amplitude", h, &axis_text(&across), up)
            .x_unprefixed()
            .y_unprefixed()
            .show(ui, |p| {
                p.set_plot_bounds(PlotBounds::from_min_max([x0, v.y_span.0], [x1, v.y_span.1]));
                for c in &v.unstable {
                    for piece in pieces(c) {
                        p.line(dashed("", &piece, paint("strong"), 1.5, lin));
                    }
                }
                for c in &v.stable {
                    for piece in pieces(c) {
                        p.line(line("", &piece, paint("strong"), 1.5, lin));
                    }
                }
                if v.onset.is_finite() {
                    let onset = Curve::new(vec![v.onset; 2], vec![v.y_span.0, v.y_span.1]);
                    p.line(dashed("", &onset, paint("fit"), 1.5, lin));
                }
                let now = Curve::new(vec![v.speed_now; 2], vec![v.y_span.0, v.y_span.1]);
                p.line(line("", &now, paint("mass.0"), 1.5, lin));
                p.points(dots("", &v.amplitude_earlier, paint("grey"), 3.5, false, lin));
                p.points(dots("", &v.amplitude, paint("force"), 4.5, true, lin));
            });
        plots::named(&response.response, &format!("{up} against {}", axis_name(&across)));
        rich::tip(response.response, &amp_tip);
        let response = still(ui, "ratio", h, &axis_text(&across), "Frequency over its own")
            .x_unprefixed()
            .y_unprefixed()
            .show(ui, |p| {
                p.set_plot_bounds(PlotBounds::from_min_max([x0, v.ratio_span.0], [x1, v.ratio_span.1]));
                p.line(line(
                    "",
                    &Curve::new(vec![x0, x1], vec![1.0, 1.0]),
                    paint("faint"),
                    1.0,
                    lin,
                ));
                if let Some(c) = &v.strouhal {
                    p.line(line("", c, paint("grey"), 1.5, lin).style(LineStyle::Dotted { spacing: 4.0 }));
                }
                let now = Curve::new(vec![v.speed_now; 2], vec![v.ratio_span.0, v.ratio_span.1]);
                p.line(line("", &now, paint("mass.0"), 1.5, lin));
                p.points(dots("", &v.ratio_earlier, paint("grey"), 3.5, false, lin));
                p.points(dots("", &v.ratio, paint("force"), 4.5, true, lin));
            });
        plots::named(
            &response.response,
            &format!("Frequency over its own against {}", axis_name(&across)),
        );
        rich::tip(response.response, &ratio_tip);
        let note = v.note.clone();
        rich::label(ui, &note, true);
    }

    fn phase_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let live = &self.live;
        let p = live.params;
        let rest = p.rest();
        let r = &live.record;
        let from_t = live.t - PHASE_PERIODS / p.natural_hz();
        let i0 = live.since_change();
        let kept: Vec<&[f64; ls::N_COLUMNS]> =
            r.t.range(i0..)
                .zip(r.rows.range(i0..))
                .filter(|(t, _)| **t >= from_t)
                .map(|(_, row)| row)
                .collect();
        let column = |c: &str| kept.iter().map(|row| row[col(c)]).collect::<Vec<f64>>();
        let x: Vec<f64> = column("x").iter().map(|x| x - rest).collect();
        let v = column("v");
        let cycle = view::last_cycle(&v, &column("fed"), &column("dissipated"));
        let reach_x = x
            .iter()
            .fold(0.0f64, |m, a| m.max(a.abs()))
            .max((live.x() - rest).abs())
            .max(1e-9);
        let reach_v = v
            .iter()
            .fold(0.0f64, |m, a| m.max(a.abs()))
            .max(live.v().abs())
            .max(if p.body == Body::Belt { p.speed } else { 0.0 })
            .max(1e-9);
        let now = Curve::new(vec![live.x() - rest], vec![live.v()]);
        let pv = view::phase_view(&self.state, x, v, cycle);
        let lin = (false, false);
        let h = (ui.available_height() - 60.0).max(220.0);
        let response = still(ui, "phase plane", h, "Displacement from rest (m)", "Velocity (m/s)").show(ui, |pl| {
            pl.set_plot_bounds(PlotBounds::from_min_max(
                [-1.15 * reach_x, -1.15 * reach_v],
                [1.15 * reach_x, 1.15 * reach_v],
            ));
            if let Some(b) = &pv.belt {
                // level: drawn across the plot only, as Qt clips it (egui_plot would dash it all, off the plot too)
                let across = Curve::new(vec![-1.15 * reach_x, 1.15 * reach_x], vec![b.y[0], b.y[1]]);
                pl.line(dashed("", &across, paint("grey"), 1.5, lin));
            }
            pl.line(line("", &pv.path, paint("mass.0"), 1.5, lin));
            pl.points(dots("", &now, paint("mass.0"), 5.0, true, lin));
        });
        plots::named(&response.response, "Velocity against Displacement from rest"); // its units in its axes, as the Python's
        rich::tip(response.response, &self.tip("phase_plot"));
        rich::label(ui, &pv.note, true);
    }
}

impl Default for SelfPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for SelfPage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, on: bool) {
        self.running = on;
        let t = self.live.t;
        self.scrub = (!on && self.live.record.len() > 1).then_some(t);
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
        self.apply_trial(&SelfState {
            tab,
            ..SelfState::default()
        });
        self.trial_box.unpick();
    }

    fn can_pluck(&self) -> bool {
        true
    }

    /// The body pulled one of its swings' scale off rest: a tap to set it going.
    fn pluck_hold(&mut self) {
        self.hand(vec![SelfDid::Grabbed]);
        let offset = self.live.params.scale();
        self.hand(vec![SelfDid::Pulled(offset)]);
    }

    fn pluck_release(&mut self) {
        self.hand(vec![SelfDid::LetGo]);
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
            .downcast_ref::<SelfState>()
            .expect("Self-excited vibration's setup is its state");
        self.apply_trial(t);
    }

    fn step(&mut self, seconds: f64) {
        self.run_for(seconds);
    }

    fn sim_clock(&self) -> Option<(f64, f64)> {
        Some((self.live.t, SPEEDS[self.speed]))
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
        let (began, before) = (Instant::now(), self.live.t);
        crate::timing::stepping(|| self.live.advance(duration));
        let ran = self.live.t - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.lander.measure(&self.live);
        self.after_step();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        present::left("self controls")
            .resizable(true)
            .default_size(260.0)
            .size_range(220.0..=380.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("self tabs")
            .resizable(true)
            .default_size(420.0)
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
