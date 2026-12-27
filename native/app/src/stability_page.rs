//! Rotor stability, ported (#689 item 14, port step 3): the Jeffcott page's rotor, where the whirl grows by
//! itself (the shaft's internal damping, a seal's cross-coupling and swirl, oil whirl and whip, a shaft stiffer one
//! way, rub), as `gui/stability.py` is. Its rotor, run and rules are `vib_models::stability_session`'s; what each
//! panel shows is `vib_models::stability`'s and `jeffcott`'s (golden-checked against the Python); this binds the
//! controls to the state (`StabilityTrial`) and draws.
//!
//! Left: the rotor (a preset, the speed it heads for, the part picked and its boxes), then the Things to try
//! (`native/data/stability_page.json`, the Python's). Center: the rotor whirling in 3D (`rotor_drawn`: press the disk
//! and drag to push it, press a bearing or the shaft to pick it) beside the disk cut free, the run's Tap, speed and
//! clock, the disk's whirl against time with each change marked, and what it's doing now. Right: Stability (each
//! tap's ζ against the speed it rang at; the modes' ζ and the onset asked for), Waterfall (the disk's full spectra
//! from the run) and Theory, which points to the notes.
//!
//! Working on it: `tests/stability_page.rs` runs it headless (a trial, a box changed, a tap landing its ζ, the
//! trip and the restart, the waterfall, every control named).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32, Mesh, Shape, Stroke};
use egui_plot::{HLine, Line, PlotPoints, Points, VLine};
use serde_json::Value;
use vib_models::free_body::ArrowScale;
use vib_models::jeffcott::{self, Body};
use vib_models::plot::Curve;
use vib_models::rotor_modes::{ASYMMETRIC, CLASSIC, FULL_RUB, OIL_WHIRL, PARTIAL_RUB, SWIRL};
use vib_models::rotor_system::RotorSystem;
use vib_models::stability::{self, SHOWN_ZETA, StabilityView, WaterfallView};
use vib_models::stability_session::{StabilitySession, boxes_note};
use vib_models::stability_trials::{PLAYBACK, REAL_TIME, StabilityTrial, TAB_STABILITY, TAB_WATERFALL};
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, number};

use crate::data::ThemeData;
use crate::look::color;
use crate::page::Page;
use crate::plane_body::{self, plane_free_body};
use crate::plots::{self, line, still};
use crate::present;
use crate::rich;
use crate::rotor_drawn::{BEARING_A, BEARING_B, DISK, RotorDid, RotorPaint, RotorView, SHAFT};
use crate::trials::{Ask, Run, TrialBox};

pub(crate) const DATA: &str = include_str!("../../data/stability_page.json");
pub const PRESETS: [&str; 6] = [CLASSIC, SWIRL, OIL_WHIRL, ASYMMETRIC, PARTIAL_RUB, FULL_RUB];
pub const TABS: [&str; 3] = ["Stability", "Waterfall", "Theory"];
pub const STRIP_SECONDS: f64 = 5.0;
const STEP: f64 = 0.02; // s: a test's step's slice
const TEXT_EVERY: f64 = 0.2; // s between rewrites of the free-body diagram's sizes
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const SPEED_RANGE: (f64, f64) = (0.0, 20000.0);
const PRESET_WIDTH: f32 = 130.0; // px: the preset's box, as narrow as the Python's

const PRESET_TIP: &str = "<p>A rotor: the classic Jeffcott rotor; with its bearings' oil swirling round at half the \
speed; upright in plain journal bearings; a two-pole rotor, its shaft stiffer one way; a seal ring the sagging disk \
brushes; a tight ring it rubs all round. Changing it starts again, held until Start.</p>";
const SPEED_TIP: &str = "<p>The speed the rotor heads for. Change it as it runs to run up, hold or coast down.</p>";
const ELEMENT_TIP: &str = "<p>The part to change: the disk, the shaft, the bearings, the seal at the disk, or the \
ring round it. Or press the disk, the shaft or a bearing in the drawing.</p>";
const TAP_TIP: &str = "<p>Hit the disk sharply: it rings. Held at one speed for a second, how fast the ring died away \
(or grew) lands on the Stability tab.</p>";
const THEORY_TIP: &str = "<p>Draw what the model predicts: each lightly damped whirl mode's damping ratio against the \
speed, forward solid and backward dashed, and the onset, where the first goes negative.</p>";
const CLEAR_TIP: &str = "<p>Forget the measured points.</p>";
const LOG_TIP: &str = "<p>Draw the spectra on a log scale, 60 dB below the tallest line, so a small whirl shows beside \
a large one; or linear, each line's height its amplitude.</p>";
const TRIALS_TIP: &str = "<p>Setups to come back to, each showing one way a rotor whirls by itself. Once you've \
handled the rotor, some ask you to predict what you'll see first.</p>";
const STABILITY_TIP: &str = "<p>How damped the disk's least damped whirl is, against the speed, built by hand: hold a \
speed, tap the disk, and a second later its ring's damping ratio ζ lands here, forward whirls filled and backward \
ones hollow. Below zero the whirl grew. Points on a rotor since changed are paler; the vertical line is the speed \
now. <i>Show the theory</i> adds every lightly damped mode's ζ and the onset.</p>";
const WATERFALL_TIP: &str = "<p>The disk's full spectrum, half a second at a time, stacked up the plot as the run \
goes: forward whirl to the right, backward to the left. Each line rises from the time it was taken. The solid line \
is 1X, the speed, where the unbalance drives; the dashed one ½X. A whirl that grows by itself stays at its own \
frequency while 1X moves.</p>";
const DISK_TIP: &str = "<p>The disk cut free, seen end on, held still: each arrow grows and turns as its force does; \
the dashed one under the rule is their sum, m·a. The pin is where the bearings' axis is, seen from the disk's center.</p>";
const STRIP_TIP: &str = "<p>The disk's whirl as a probe reads it, sideways (x) and up and down (y), each change \
marked. A whirl that grows by itself swells here before the run trips.</p>";

/// A trial from the exported JSON (`core/plain.py`'s form of `StabilityTrial`; no trial sets a whole rotor).
pub fn trial(v: &Value) -> StabilityTrial {
    let o = |k: &str| v[k].as_f64();
    let u = |k: &str, d: usize| v[k].as_u64().map_or(d, |x| x as usize);
    StabilityTrial {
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
        seal_c: o("seal_c"),
        seal_swirl: o("seal_swirl"),
        seal_kxy: o("seal_kxy"),
        swirl: o("swirl"),
        element: u("element", 0),
        tab: u("tab", TAB_STABILITY),
        theory: v["theory"].as_bool().unwrap_or(false),
        log: v["log"].as_bool().unwrap_or(true),
        playback: u("playback", REAL_TIME),
        ramp: o("ramp").unwrap_or(200.0),
    }
}

fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

pub struct StabilityPage {
    pub session: StabilitySession,
    pub state: StabilityTrial, // the controls' values: what Defaults and a practice spec read
    opening: StabilityTrial,
    pub trials: Vec<StabilityTrial>,
    pub trial_box: TrialBox,
    pub running: bool,
    pub view: RotorView,
    arrows: ArrowScale,
    sizes: Vec<String>, // the free-body diagram's sizes as last written
    sizes_at: f64,
    readout: String,
    theory: Option<((RotorSystem, f64), StabilityView)>, // kept with the rotor and top speed it's for
    pub scrub: Option<f64>,
    budget: Budget,
    pub error: Option<String>,
}

impl StabilityPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/stability_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<StabilityTrial> = list.iter().map(trial).collect();
        let asks = list.iter().map(|t| Ask::from_json(&t["predict"])).collect();
        let trial_box = TrialBox::new(
            trials.iter().map(|t| t.name.clone()).collect(),
            trials.iter().map(|t| t.note.clone()).collect(),
            asks,
        );
        let session = StabilitySession::new(trials[0].clone()).expect("the first trial's rotor");
        let mut page = Self {
            session,
            state: StabilityTrial::default(),
            opening: StabilityTrial::default(),
            trials,
            trial_box,
            running: false,
            view: RotorView::default(),
            arrows: ArrowScale::new(1.0),
            sizes: Vec::new(),
            sizes_at: f64::NEG_INFINITY,
            readout: String::new(),
            theory: None,
            scrub: None,
            budget: Budget::default(),
            error: None,
        };
        let first = page.trials[0].clone();
        page.setup(&first);
        page.opening = StabilityTrial {
            name: String::new(),
            note: String::new(),
            ..first
        };
        page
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

    /// A setup: the rotor as `t` says, from rest (not started).
    fn setup(&mut self, t: &StabilityTrial) {
        let shown = self.session.load(t.clone());
        if let Some(shown) = self.report(shown) {
            self.state = StabilityTrial {
                name: String::new(),
                note: String::new(),
                ..shown
            };
        }
        self.at_rest();
    }

    /// A trial: set up and running.
    pub fn apply_trial(&mut self, t: &StabilityTrial) {
        self.setup(t);
        self.running = true;
    }

    /// The run just started from rest: its scales start again.
    fn at_rest(&mut self) {
        self.arrows.reset();
        self.scrub = None;
        self.sizes_at = f64::NEG_INFINITY;
        self.budget.forget();
        self.readout = stability::readout(&self.session.live);
        self.clamp_element();
    }

    fn clamp_element(&mut self) {
        let n = stability::element_names(&self.session.system).len();
        if self.state.element >= n {
            self.state.element = 0;
        }
    }

    /// The page's state: the controls over the loaded setup, the rotor as changed.
    pub fn practice(&self) -> StabilityTrial {
        self.session.state(&self.state)
    }

    pub fn tap(&mut self) {
        self.session.tap();
    }

    /// Run on by `duration` s of simulated time at once (tests and the parity check), in the Python's slices.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.session.live.t() + duration;
        while self.session.live.t() < end - 1e-9 && !self.view.held() && !self.session.live.tripped {
            let slice = (end - self.session.live.t()).min(STEP) + 1e-12;
            let before = self.session.live.t();
            let r = self.session.advance(slice);
            self.report(r);
            if self.session.live.t() <= before {
                break; // the rotor steps on its own grid: what's left is under one of its steps
            }
        }
        self.after_run();
    }

    /// After a stretch of run: a trip stops it, the reader may have played, the readout follows.
    fn after_run(&mut self) {
        if self.session.live.tripped && self.running {
            self.running = false;
            self.scrub = Some(self.session.live.t());
        }
        if let Some(at) = self.session.handled_at
            && self.session.live.t() - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
        self.readout = stability::readout(&self.session.live);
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
        let mut edit: Option<(usize, f64)> = None;
        let names = stability::element_names(&self.session.system);
        let boxes = stability::element_boxes(&self.session.system, self.state.element);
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
            rich::tip(r, PRESET_TIP);
            preset_changed = self.state.preset != before;
            ui.end_row();
            let mut rpm = self.state.running_rpm();
            if Self::number(ui, "Speed:", &mut rpm, SPEED_RANGE, 0, " rpm", SPEED_TIP) {
                self.state.target_rpm = Some(rpm.round());
                speed_changed = true;
            }
            let l = ui.label("Picked:");
            let r = egui::ComboBox::from_id_salt("element")
                .selected_text(names.get(self.state.element).copied().unwrap_or("Disk"))
                .show_ui(ui, |ui| {
                    for (i, n) in names.iter().enumerate() {
                        ui.selectable_value(&mut self.state.element, i, *n);
                    }
                })
                .response
                .labelled_by(l.id);
            rich::tip(r, ELEMENT_TIP);
            ui.end_row();
            for (i, b) in boxes.iter().enumerate() {
                let mut v = b.value;
                if Self::number(ui, b.label, &mut v, (b.low, b.high), b.decimals, b.unit, b.tip) {
                    let d = 10f64.powi(b.decimals as i32);
                    edit = Some((i, (v * d).round() / d));
                }
            }
        });
        let note = boxes_note(!boxes.is_empty());
        if !note.is_empty() {
            rich::label(ui, note, true);
        }
        if let Some(e) = &self.error {
            ui.colored_label(Color32::RED, e);
        }
        if preset_changed {
            let shown = self.session.preset(&self.state);
            if let Some(shown) = self.report(shown) {
                self.state = StabilityTrial {
                    name: String::new(),
                    note: String::new(),
                    ..shown
                };
            }
            self.running = false;
            self.at_rest();
        } else if speed_changed {
            self.session.set_speed(&self.state);
        }
        if let Some((which, value)) = edit {
            let r = self.session.edit(self.state.element, which, value);
            self.report(r);
            self.clamp_element();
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
                Run::StartPlacing(..) => self.running = false,
                Run::StopPlacing => {}
            }
        }
    }

    // ------------------------------------------------------------- the center

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let live = &self.session.live;
        let scrubbed = self.scrub.filter(|t| *t < live.t() - 1e-9);
        let body: Body = jeffcott::body(live, scrubbed);
        let fb = jeffcott::free_body(live, Some(&mut self.arrows), scrubbed, false);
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
        let system = self.session.system.clone();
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
                    plane_free_body(ui, height, &fb, &self.sizes, "The forces on the disk", DISK_TIP, paint)
                });
                did
            })
            .inner;
        self.hand(did);

        ui.horizontal_wrapped(|ui| {
            let r = ui.button("Tap the disk");
            if rich::tip(r, TAP_TIP).clicked() {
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
                Some(s) => self.session.clock(s),
                None => format!("t = {} s", number(self.session.live.t(), 4)),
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
                        BEARING_A | BEARING_B => 2,
                        _ => 0,
                    };
                    self.arrows.reset();
                }
                RotorDid::Pushed(dx, dy) => {
                    self.scrub = None;
                    self.session.push(dx, dy);
                }
                RotorDid::LetGo => self.session.let_go(),
            }
        }
    }

    fn strip(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let live = &self.session.live;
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
        rich::tip(response.response.clone(), STRIP_TIP);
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
            TAB_STABILITY => self.stability_tab(ui, paint),
            TAB_WATERFALL => self.waterfall_tab(ui, paint),
            _ => {
                rich::label(
                    ui,
                    "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run bar, or F1.</p>",
                    false,
                );
            }
        }
    }

    /// The theory's curves and onset, worked out once for each rotor and top speed.
    fn known(&mut self, top: f64) -> Option<StabilityView> {
        if !self.state.theory {
            return None;
        }
        let key = (self.session.system.clone(), top);
        if self.theory.as_ref().is_none_or(|(k, _)| *k != key) {
            let sv = stability::stability(&self.session.live, top, true);
            let sv = self.report(sv)?;
            self.theory = Some((key, sv));
        }
        self.theory.as_ref().map(|(_, sv)| sv.clone())
    }

    fn stability_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        ui.horizontal_wrapped(|ui| {
            let r = ui.checkbox(&mut self.state.theory, "Show the theory");
            rich::tip(r, THEORY_TIP);
            if rich::tip(ui.button("Clear points"), CLEAR_TIP).clicked() {
                self.session.live.clear_rings();
            }
        });
        let top = self.practice().top();
        let known = self.known(top);
        let sv = match stability::stability(&self.session.live, top, false) {
            Ok(sv) => sv,
            Err(e) => {
                self.error = Some(e);
                return;
            }
        };
        let mut lows: Vec<f64> = sv
            .zeta
            .iter()
            .copied()
            .fold(None, |m: Option<f64>, z| Some(m.map_or(z, |m| m.min(z))))
            .into_iter()
            .collect();
        let mut highs: Vec<f64> = sv
            .zeta
            .iter()
            .copied()
            .fold(None, |m: Option<f64>, z| Some(m.map_or(z, |m| m.max(z))))
            .into_iter()
            .collect();
        if let Some(k) = &known {
            let finite = k.theory_zeta.iter().flatten().copied().filter(|z| z.is_finite());
            let (lo, hi) = finite.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), z| (a.min(z), b.max(z)));
            if lo.is_finite() {
                lows.push(lo);
                highs.push(hi);
            }
        }
        let low = (lows.iter().copied().fold(-0.05, f64::min) * 1.1).max(-SHOWN_ZETA);
        let high = (highs.iter().copied().fold(0.15, f64::max) * 1.1).min(SHOWN_ZETA);
        let rpm_now = self.session.live.rpm();
        let h = (ui.available_height() - 70.0).max(200.0);
        let lin = (false, false);
        let response = still(ui, "zeta", h, "Speed (rpm)", "Damping ratio ζ")
            .x_unprefixed()
            .show(ui, |p| {
                let pad = 0.02;
                p.set_plot_bounds_x((-pad * top)..=(top * (1.0 + pad)));
                let span = high - low;
                p.set_plot_bounds_y((low - pad * span)..=(high + pad * span));
                p.hline(HLine::new("", 0.0).color(paint("muted")).width(1.0));
                p.vline(
                    VLine::new("", rpm_now)
                        .color(paint("strong"))
                        .width(1.0)
                        .style(egui_plot::LineStyle::Dotted { spacing: 4.0 }),
                );
                if let Some(k) = &known {
                    for j in 0..k.theory_forward.len() {
                        let fwd = k.theory_forward[j];
                        let (c, dashed) = if fwd {
                            (paint("mass.0"), false)
                        } else {
                            (paint("mass.1"), true)
                        };
                        // one line a stretch of finite points
                        let mut run: Vec<[f64; 2]> = Vec::new();
                        let flush = |run: &mut Vec<[f64; 2]>, p: &mut egui_plot::PlotUi| {
                            if run.len() > 1 {
                                let mut l = Line::new("", PlotPoints::from(std::mem::take(run))).color(c).width(1.5);
                                if dashed {
                                    l = l.style(egui_plot::LineStyle::Dashed { length: 6.0 });
                                }
                                p.line(l);
                            }
                            run.clear();
                        };
                        for (i, r) in k.theory_rpm.iter().enumerate() {
                            let z = k.theory_zeta[i][j];
                            if z.is_finite() {
                                run.push([*r, z]);
                            } else {
                                flush(&mut run, p);
                            }
                        }
                        flush(&mut run, p);
                    }
                    for at in [k.onset, k.stable_again].into_iter().flatten() {
                        p.vline(
                            VLine::new("", at)
                                .color(paint("force"))
                                .width(1.5)
                                .style(egui_plot::LineStyle::Dotted { spacing: 4.0 }),
                        );
                    }
                }
                for i in 0..sv.rpm.len() {
                    let forward = sv.hz[i] >= 0.0;
                    let c = if sv.stale[i] {
                        paint("muted")
                    } else if forward {
                        paint("mass.0")
                    } else {
                        paint("mass.1")
                    };
                    p.points(
                        Points::new("", vec![[sv.rpm[i], sv.zeta[i]]])
                            .color(c)
                            .radius(4.5)
                            .filled(forward)
                            .allow_hover(false),
                    );
                }
                let _ = lin;
            });
        rich::tip(response.response, STABILITY_TIP);
        rich::label(ui, &self.stability_text(&sv, known.as_ref()), true);
    }

    fn stability_text(&self, sv: &StabilityView, known: Option<&StabilityView>) -> String {
        if self.session.live.ringing() {
            return "It's ringing: hold the speed a second and how fast it dies away lands here.".into();
        }
        let n = sv.rpm.len();
        let ask = "Tap the disk at a steady speed: a second later how damped its whirl is lands at that speed.";
        let mut text = if n > 0 {
            format!("{n} point{} landed. {ask}", if n != 1 { "s" } else { "" })
        } else {
            ask.into()
        };
        if let Some(k) = known {
            match k.onset {
                None => text += &format!(" The theory finds no onset below {} rpm.", number(k.top_rpm, 4)),
                Some(o) => {
                    text += &format!(" The theory's onset: {} rpm", number(o, 4));
                    text += &match k.stable_again {
                        Some(a) => format!(", stable again from {} rpm.", number(a, 4)),
                        None => ".".into(),
                    };
                }
            }
        }
        text
    }

    fn waterfall_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let r = ui.checkbox(&mut self.state.log, "Log scale");
        rich::tip(r, LOG_TIP);
        let top = self.practice().top();
        let wv: WaterfallView = stability::waterfall(&self.session.live, top, self.state.log);
        let n = wv.t.len();
        let h = (ui.available_height() - 70.0).max(200.0);
        let (span, scale) = if n > 0 {
            let span = wv.t[n - 1] - wv.t[0];
            let spacing = if n > 1 { span / (n - 1) as f64 } else { 0.0 };
            let scale = (0.2 * span).max(2.5 * spacing);
            (span, if scale > 0.0 { scale } else { 0.5 })
        } else {
            (0.0, 0.5)
        };
        let reach = wv.reach;
        let (y0, y1) = if n > 0 {
            (wv.t[0], wv.t[n - 1] + scale)
        } else {
            (0.0, 1.0)
        };
        let response = still(
            ui,
            "waterfall",
            h,
            "Whirl frequency (− backward, + forward) (Hz)",
            "Time (s)",
        )
        .show(ui, |p| {
            p.set_plot_bounds_x(-reach..=reach);
            let pad = 0.02 * (y1 - y0);
            p.set_plot_bounds_y((y0 - pad)..=(y1 + pad));
            p.vline(VLine::new("", 0.0).color(paint("faint")).width(1.0));
        });
        // the lines painted over the plot, the earliest in front (each hides those behind it), 1X and ½X on top
        let tr = &response.transform;
        let painter = ui.painter_at(*tr.frame());
        let at = |x: f64, y: f64| tr.position_from_point(&egui_plot::PlotPoint::new(x, y));
        let (bg, strong, force) = (paint("background"), paint("strong"), paint("force"));
        for i in (0..n).rev() {
            let base = wv.t[i];
            let pts: Vec<egui::Pos2> = wv
                .hz
                .iter()
                .zip(&wv.heights[i])
                .map(|(f, hgt)| at(*f, base + scale * hgt))
                .collect();
            let mut mesh = Mesh::default();
            for k in 0..pts.len().saturating_sub(1) {
                let (a, b) = (pts[k], pts[k + 1]);
                let (fa, fb) = (at(wv.hz[k], base), at(wv.hz[k + 1], base));
                let i0 = mesh.vertices.len() as u32;
                for p in [fa, a, b, fb] {
                    mesh.colored_vertex(p, bg);
                }
                mesh.add_triangle(i0, i0 + 1, i0 + 2);
                mesh.add_triangle(i0, i0 + 2, i0 + 3);
            }
            painter.add(Shape::mesh(mesh));
            painter.add(Shape::line(pts, Stroke::new(1.0, strong)));
        }
        if n > 0 {
            let one: Vec<egui::Pos2> = wv.one_x.iter().zip(&wv.t).map(|(f, t)| at(*f, *t)).collect();
            let half: Vec<egui::Pos2> = wv.one_x.iter().zip(&wv.t).map(|(f, t)| at(f / 2.0, *t)).collect();
            painter.add(Shape::line(one, Stroke::new(2.0, force)));
            painter.extend(Shape::dashed_line(&half, Stroke::new(1.5, force), 6.0, 4.0));
        }
        rich::tip(response.response, WATERFALL_TIP);
        let text = if n == 0 {
            "Run it: a spectrum of the disk's whirl stacks up here each half second.".to_string()
        } else {
            let mut text = format!(
                "{n} spectr{}, the latest {} s of the run.",
                if n != 1 { "a" } else { "um" },
                number(span + 0.5, 3)
            );
            if let Some((f, amp)) = wv.tallest {
                let side = if f >= 0.0 { "forward" } else { "backward" };
                text += &format!(
                    " The tallest line: {} µm at {} Hz, {side}.",
                    number(amp, 3),
                    number(f.abs(), 3)
                );
            }
            text
        };
        rich::label(ui, &text, true);
    }
}

impl Default for StabilityPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for StabilityPage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, on: bool) {
        if on && self.session.live.tripped {
            // tripped: Start runs it again from rest, the points kept
            let state = self.practice();
            let r = self.session.resume(&state);
            self.report(r);
            self.at_rest();
        }
        self.running = on;
        let t = self.session.live.t();
        self.scrub = (!on && t > 0.0).then_some(t);
    }

    fn reset(&mut self) {
        let state = self.practice();
        let r = self.session.restart(&state);
        self.report(r);
        self.running = false;
        self.at_rest();
    }

    fn started(&self) -> bool {
        self.session.live.t() > 0.0
    }

    fn has_defaults(&self) -> bool {
        true
    }

    fn defaults(&mut self) {
        let setup = self.opening.clone(); // the tab too, as the Python's load_setup sets it
        self.error = None;
        self.setup(&setup);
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
            .downcast_ref::<StabilityTrial>()
            .expect("Rotor stability's setup is its state");
        self.apply_trial(t);
    }

    fn step(&mut self, seconds: f64) {
        self.run_for(seconds);
    }

    fn sim_clock(&self) -> Option<(f64, f64)> {
        Some((self.session.live.t(), PLAYBACK[self.state.playback]))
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
        let (began, before) = (Instant::now(), self.session.live.t());
        let r = crate::timing::stepping(|| self.session.advance(duration));
        self.report(r);
        let ran = self.session.live.t() - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.after_run();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        present::left("stability controls")
            .resizable(true)
            .default_size(255.0)
            .size_range(220.0..=380.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("stability tabs")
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
