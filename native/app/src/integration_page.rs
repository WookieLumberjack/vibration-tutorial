//! Numerical integration, ported from `gui/integration.py`: what a time-stepping scheme does to a vibration, watched
//! as it steps.
//!
//! The oscillator runs live (`vib_models::live_integration::LiveIntegration`): its true motion in closed form, and two
//! schemes stepping it beside it, each in a slot the reader picks (A and B). Left: the oscillator (m, k, c and a stiff
//! mode hung from it), the force, the step and the two schemes, then the Things to try (their predictions asked once
//! the reader has handled the run). Center: each scheme's mass (`drawn::BodyView`, in its slot's color), jumping once
//! a step and waiting for the next, against a dashed outline of where the mass really is; pluck either, or drag its
//! grips to change m, k and c as it runs. Under them the run's speed and clock, the first mass's displacement (the
//! true motion as a line, each scheme's steps as dots), each scheme's error and the schemes' rows. Right: the Spectral
//! radius, Period error and Numerical damping against Δt/T, built by hand: each run lands a point measured from its
//! own steps, and dragging the step line on the plot tries another Δt; the theory's curves come on with *Show the
//! theory*. Then the Theory.
//!
//! What the page shows is `vib_models::integration_views`'s; its trials, tips and problems' names are the export's
//! (`native/data/integration_page.json`). The start x₀ isn't a control: a trial sets it, a pluck replaces it, and
//! Reset goes back to it.
//!
//! Working on it: `tests/integration_page.rs` (every control named, the trials and tabs, a pluck, a step dragged, a
//! blow-up, a live change of k keeping Δt, Defaults, a practice design).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32};
use egui_plot::{HLine, LineStyle, MarkerShape, PlotPoint, VLine};
use serde_json::Value;
use vib_models::grips::Grip;
use vib_models::integration::{SCHEMES, Scheme};
use vib_models::integration_views::{self as view, IntegrationTrial, ROLES, SpectralRecorder, TABS as SPECTRAL_TABS};
use vib_models::live_integration::{LiveIntegration, period};
use vib_models::plot::Curve;
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, fmt, number, tint};

use crate::data::ThemeData;
use crate::drawn::{BodyView, Did, Paint};
use crate::look::color;
use crate::page::Page;
use crate::plots::{self, SteadyRange, dots, line, still};
use crate::present;
use crate::rich;
use crate::sdof_page::{SPEEDS, speed_text};
use crate::trials::{Ask, Run, TrialBox};

pub const DATA: &str = include_str!("../../data/integration_page.json");
pub const TABS: [&str; 4] = ["Spectral radius", "Period error", "Numerical damping", "Theory"];
const STEP: f64 = 1.0 / 60.0; // s: a test's step's slice (the Python's IntegrationPage.STEP)
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const RATIO_BOUNDS: (f64, f64) = (0.01, 10.0); // Δt/T the step line drags between (the plots' span)
const LINE_REACH_PX: f32 = 8.0; // how near the step line a press takes it
const SPEED: usize = 3; // 1×
const TRIALS_TIP: &str = "<p>Setups to come back to, each showing one idea from the notes. Once you've handled \
the run, some ask you to predict what you'll see first.</p>";
const BODY_NAMES: [&str; 2] = ["The mass as scheme A steps it", "The mass as scheme B steps it"];

/// A grip on the body: the Single oscillator's (`GRIPS`).
fn grip(name: &str) -> Grip {
    match name {
        "mass" => Grip::new("mass", 0.01, 1e4, 0.4, 0.0),
        "stiffness" => Grip::new("stiffness", 0.01, 1e8, 0.3, 0.0),
        _ => Grip::new("damping", 0.01, 1e6, 0.3, 0.02),
    }
}

/// A trial from the exported JSON (`core/plain.py`'s form of `IntegrationTrial`): its state, name and note.
pub fn trial(v: &Value) -> (IntegrationTrial, String, String) {
    let d = IntegrationTrial::default();
    let f = |k: &str, dv: f64| v[k].as_f64().unwrap_or(dv);
    let scheme = |k: &str, dv: Scheme| v[k].as_str().and_then(Scheme::from_key).unwrap_or(dv);
    let t = IntegrationTrial {
        per_period: f("per_period", d.per_period),
        mass: f("mass", d.mass),
        stiffness: f("stiffness", d.stiffness),
        damping: f("damping", d.damping),
        stiff_hz: f("stiff_hz", d.stiff_hz),
        x0: f("x0", d.x0),
        force: f("force", d.force),
        freq_hz: f("freq_hz", d.freq_hz),
        scheme_a: scheme("scheme_a", d.scheme_a),
        scheme_b: scheme("scheme_b", d.scheme_b),
        alpha: f("alpha", d.alpha),
        tab: v["tab"].as_u64().map_or(d.tab, |n| n as usize),
        theory: v["theory"].as_bool().unwrap_or(false),
    };
    let s = |k: &str| v[k].as_str().unwrap_or_default().to_string();
    (t, s("name"), s("note"))
}

/// What a control changed this frame (`_on_field`'s groups).
#[derive(Clone, Copy, PartialEq)]
pub enum Changed {
    System,
    Step,
    Drive,
    Schemes,
    Alpha,
}

pub struct IntegrationPage {
    pub live: LiveIntegration,
    pub state: IntegrationTrial, // the controls' values: what Defaults and a practice spec read
    pub recorder: SpectralRecorder,
    pub trials: Vec<IntegrationTrial>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub bodies: [BodyView; 2],
    pub speed: usize,
    pub scrub: Option<f64>,
    handled_at: Option<f64>,
    grip_start: f64,
    dragging_step: bool,
    x_range: SteadyRange,
    err_range: SteadyRange,
    budget: Budget,
}

impl IntegrationPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/integration_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let parsed: Vec<(IntegrationTrial, String, String)> = list.iter().map(trial).collect();
        let asks = list.iter().map(|t| Ask::from_json(&t["predict"])).collect();
        let trial_box = TrialBox::new(
            parsed.iter().map(|t| t.1.clone()).collect(),
            parsed.iter().map(|t| t.2.clone()).collect(),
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
        let state = IntegrationTrial::default();
        let mut bodies: [BodyView; 2] = Default::default();
        for (body, name) in bodies.iter_mut().zip(BODY_NAMES) {
            body.name = name;
        }
        let mut page = Self {
            live: view::live(&state),
            state,
            recorder: SpectralRecorder::default(),
            trials: parsed.into_iter().map(|t| t.0).collect(),
            trial_box,
            tips,
            running: false,
            bodies,
            speed: SPEED,
            scrub: None,
            handled_at: None,
            grip_start: 0.0,
            dragging_step: false,
            x_range: SteadyRange::default(),
            err_range: SteadyRange::default(),
            budget: Budget::default(),
        };
        let tip = page.tip("body");
        for body in &mut page.bodies {
            body.tip = Some(tip.clone());
        }
        page.show_values();
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    /// A setup: the oscillator, the step and the schemes as it says, let go from its start at t = 0 (`apply_trial`).
    pub fn apply_trial(&mut self, t: &IntegrationTrial) {
        self.state = t.clone();
        self.live = view::live(t);
        self.recorder.clear();
        self.handled_at = None;
        self.scrub = None;
        self.budget.forget();
        self.running = true;
        self.show_values();
    }

    /// The bodies' labels and sizes to the model.
    fn show_values(&mut self) {
        let m = self.live.model;
        for body in &mut self.bodies {
            body.set_values(m.mass, m.stiffness, m.damping, None);
        }
    }

    fn handled(&mut self) {
        self.scrub = None;
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t);
        }
    }

    /// What a control's change does to the run (`_on_field`).
    pub fn changed(&mut self, what: Changed) {
        self.handled();
        let s = self.state.clone();
        match what {
            Changed::System => {
                self.live.set_model(s.model());
                self.state.per_period = period(&self.live.model) / self.live.h; // Δt kept in seconds
                self.show_values();
            }
            Changed::Step => self.live.set_step(s.step()),
            Changed::Drive => self.live.set_drive(s.drive()),
            Changed::Schemes => self.live.set_schemes(s.schemes()),
            Changed::Alpha => self.live.set_alpha(s.alpha),
        }
    }

    /// Back to the start at t = 0, waiting; the measured points kept (`reset`).
    fn reset_run(&mut self) {
        self.live.x0 = self.state.x0;
        self.live.reset();
        self.scrub = None;
        self.budget.forget();
        self.running = false;
    }

    pub fn clear_points(&mut self) {
        self.recorder.clear();
    }

    fn after_step(&mut self) {
        self.recorder.take(&self.live);
        let tv = view::time_view(&self.live);
        let peak = (tv.y_range.1.abs() / 1.4).max(1e-9); // the largest recent swing, as the Python's `_draw`
        for body in &mut self.bodies {
            body.fit(peak, false);
        }
        if let Some(at) = self.handled_at
            && self.live.t - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    /// Run on by `duration` s of simulated time at once (tests and the parity check), in the Python's slices.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.live.t + duration;
        while self.live.t < end - 1e-9 && self.live.held.is_none() {
            let before = self.live.t;
            self.live.advance((end - self.live.t).min(STEP) + 1e-12);
            self.after_step();
            if self.live.t <= before {
                break;
            }
        }
    }

    /// The step line dragged on a spectral plot, to Δt/T₁ = `ratio`.
    pub fn drag_step(&mut self, ratio: f64) {
        self.state.per_period = 1.0 / ratio.clamp(RATIO_BOUNDS.0, RATIO_BOUNDS.1);
        self.changed(Changed::Step);
    }

    /// A pluck from where the first mass is: held at `x`, then let go (tests).
    pub fn pluck(&mut self, x: f64) {
        self.hand(vec![Did::Grabbed, Did::Pulled(x), Did::LetGo]);
    }

    fn paint(theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let roles: HashMap<String, Color32> = [
            "mode.0",
            "mode.1",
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
        name: &str,
        value: &mut f64,
        range: (f64, f64),
        digits: usize,
        suffix: &str,
        tip: &str,
    ) -> bool {
        let l = ui.label(label);
        let speed = (*value).abs().max(range.0.abs().max(1e-3)) * 0.005;
        let r = ui
            .add(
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

    fn scheme_combo(ui: &mut egui::Ui, label: &str, value: &mut Scheme, tip: &str) -> bool {
        let l = ui.label(label);
        let before = *value;
        let r = egui::ComboBox::from_id_salt(label)
            .selected_text(before.name())
            .width(190.0)
            .show_ui(ui, |ui| {
                for s in SCHEMES {
                    ui.selectable_value(value, s, s.name());
                }
            })
            .response
            .labelled_by(l.id);
        let name = label.trim_end_matches(':').to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::ComboBox, true, &name));
        rich::tip(r, tip);
        ui.end_row();
        *value != before
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let t = |k: &str| self.tip(k);
        let tips: HashMap<&str, String> = [
            "mass",
            "stiffness",
            "damping",
            "stiff",
            "per_period",
            "force",
            "freq",
            "scheme",
            "alpha",
        ]
        .into_iter()
        .map(|k| (k, t(k)))
        .collect();
        let mut changes = Vec::new();
        ui.strong("Oscillator");
        let s = &mut self.state;
        egui::Grid::new("oscillator").num_columns(2).show(ui, |ui| {
            for (label, name, value, range, digits, suffix, tip) in [
                ("Mass m:", "Mass m", &mut s.mass, (0.01, 1e4), 3, " kg", "mass"),
                (
                    "Stiffness k:",
                    "Stiffness k",
                    &mut s.stiffness,
                    (0.01, 1e8),
                    2,
                    " N/m",
                    "stiffness",
                ),
                (
                    "Damping c:",
                    "Damping c",
                    &mut s.damping,
                    (0.0, 1e6),
                    3,
                    " N·s/m",
                    "damping",
                ),
                (
                    "Stiff mode:",
                    "Stiff mode",
                    &mut s.stiff_hz,
                    (0.0, 1e5),
                    1,
                    " Hz",
                    "stiff",
                ),
            ] {
                if Self::number(ui, label, name, value, range, digits, suffix, &tips[tip]) {
                    changes.push(Changed::System);
                }
            }
        });
        rich::label(ui, &view::info(&self.live.model), true);
        ui.add_space(6.0);
        ui.strong("Force");
        let s = &mut self.state;
        egui::Grid::new("force").num_columns(2).show(ui, |ui| {
            if Self::number(
                ui,
                "Force F:",
                "Force F",
                &mut s.force,
                (0.0, 1e4),
                3,
                " N",
                &tips["force"],
            ) {
                changes.push(Changed::Drive);
            }
            if Self::number(
                ui,
                "at f:",
                "at f",
                &mut s.freq_hz,
                (0.01, 1e4),
                3,
                " Hz",
                &tips["freq"],
            ) {
                changes.push(Changed::Drive);
            }
        });
        ui.add_space(6.0);
        ui.strong("Stepping");
        let s = &mut self.state;
        let hht = self.live.schemes.contains(&Scheme::Hht);
        egui::Grid::new("stepping").num_columns(2).show(ui, |ui| {
            if Self::number(
                ui,
                "Steps a period:",
                "Steps a period",
                &mut s.per_period,
                (0.1, 1000.0),
                2,
                "",
                &tips["per_period"],
            ) {
                changes.push(Changed::Step);
            }
            if Self::scheme_combo(ui, "Scheme A:", &mut s.scheme_a, &tips["scheme"]) {
                changes.push(Changed::Schemes);
            }
            if Self::scheme_combo(ui, "Scheme B:", &mut s.scheme_b, &tips["scheme"]) {
                changes.push(Changed::Schemes);
            }
            if hht
                && Self::number(
                    ui,
                    "HHT α:",
                    "HHT α",
                    &mut s.alpha,
                    (-1.0 / 3.0, 0.0),
                    3,
                    "",
                    &tips["alpha"],
                )
            {
                changes.push(Changed::Alpha);
            }
        });
        rich::label(ui, &view::step_text(&self.live.model, self.live.h), true);
        for c in changes {
            self.changed(c);
        }
        ui.separator();
        let runs = self.trial_box.ui(ui, TRIALS_TIP);
        for run in runs {
            if let Run::Trial(i) = run {
                let t = self.trials[i].clone();
                self.apply_trial(&t);
            }
        }
    }

    // ------------------------------------------------------------- the center

    fn hand(&mut self, did: Vec<Did>) {
        for d in did {
            match d {
                Did::Grabbed => {
                    self.handled();
                    let x = self.live.held.unwrap_or_else(|| self.live.x());
                    for body in &mut self.bodies {
                        body.start_pluck(x);
                    }
                    self.live.hold(x);
                }
                Did::Pulled(x) => self.live.hold(x),
                Did::LetGo => {
                    self.live.let_go();
                    self.running = true; // a pluck sets it going
                }
                Did::GripTaken(name) => self.grip_start = *self.field(name),
                Did::GripMoved(name, distance) => {
                    *self.field(name) = grip(name).dragged(self.grip_start, distance);
                    self.changed(Changed::System);
                }
            }
        }
    }

    fn field(&mut self, name: &str) -> &mut f64 {
        match name {
            "mass" => &mut self.state.mass,
            "stiffness" => &mut self.state.stiffness,
            _ => &mut self.state.damping,
        }
    }

    /// Each mass where its last step before `t` left it (None: not yet, or blown up), and the true x₁ then.
    fn at(&self, t: f64) -> ([Option<f64>; 2], f64) {
        let live = &self.live;
        let truth = live.record.interp(0, t).unwrap_or(live.x());
        let xs = std::array::from_fn(|i| {
            let b = &live.steps[i];
            let k = b.t.partition_point(|s| *s <= t);
            let gone = k == 0 || live.blew_at[i].is_some_and(|blew| t >= blew);
            (!gone).then(|| b.rows[k - 1][0])
        });
        (xs, truth)
    }

    pub fn clock(&self, scrubbed: Option<f64>) -> String {
        match scrubbed {
            Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(self.live.t, 4)),
            None => format!("t = {} s", number(self.live.t, 4)),
        }
    }

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let scrubbed = self.scrub.filter(|t| *t < self.live.t - 1e-9);
        let bv = view::body_view(&self.live);
        let (xs, truth) = match (scrubbed, self.live.held) {
            (_, Some(h)) => ([Some(h), Some(h)], h),
            (Some(s), None) => self.at(s),
            (None, None) => (
                std::array::from_fn(|i| bv.bodies[i].x.as_ref().map(|x| x[0])),
                bv.truth[0],
            ),
        };
        let height = (ui.available_height() * 0.30).clamp(130.0, 240.0);
        let width = ui.available_width();
        let mut did = Vec::new();
        ui.horizontal(|ui| {
            for i in 0..2 {
                let role = ROLES[i];
                let mut caption = tint(
                    role,
                    &format!("{}: {}", ["A", "B"][i], self.live.schemes[i].name()),
                    true,
                );
                if let Some(blew) = self.live.blew_at[i] {
                    caption.push_str(&format!(": blew up at t = {}", fmt(blew, "s")));
                }
                let body_paint = Paint {
                    structure: paint("structure"),
                    mass: paint(role),
                    grey: paint("grey"),
                    muted: paint("muted"),
                    strong: paint("strong"),
                    background: paint("background"),
                };
                ui.allocate_ui(egui::vec2(0.5 * width - 6.0, height + 24.0), |ui| {
                    ui.vertical(|ui| {
                        rich::painted(ui, &caption, false, paint);
                        let body = &mut self.bodies[i];
                        body.gone = xs[i].is_none();
                        did.extend(body.ui(ui, height, xs[i].unwrap_or(truth), Some(truth), &body_paint));
                    });
                });
            }
        });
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
        let rest = (ui.available_height() - 3.0 * ui.spacing().item_spacing.y - 56.0).max(180.0);
        self.strips(ui, rest * 0.58, rest * 0.42, paint, scrubbed);
        let rows = view::scheme_rows(&self.live);
        let text: Vec<String> = rows
            .iter()
            .map(|r| format!("{} {}", tint(&r.role, "■", false), r.text))
            .collect();
        rich::painted(ui, &text.join("<br>"), false, paint);
    }

    fn strips(&mut self, ui: &mut egui::Ui, h: f32, he: f32, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let tv = view::time_view(&self.live);
        let ev = view::error_view(&self.live);
        let (x0, x1) = tv.span;
        let truth = Curve::new(tv.t.clone(), tv.x.clone());
        let scrub_at = scrubbed.or(self.scrub);
        let edits = tv.edits.clone();
        let x_shown = self.x_range.fit(tv.y_range.0, tv.y_range.1);
        let mark = |p: &mut egui_plot::PlotUi| {
            for m in &edits {
                p.vline(
                    VLine::new("change", *m)
                        .color(paint("faint"))
                        .style(LineStyle::Dashed { length: 5.0 }),
                );
            }
            if let Some(s) = scrub_at {
                p.vline(VLine::new("", s).color(paint("strong")).width(1.5));
            }
        };
        let lin = (false, false);
        let response = still(ui, "x strip", h, "Time (s)", "Displacement x₁ (m)").show(ui, |p| {
            p.set_plot_bounds_x(x0..=x1);
            if let Some((lo, hi)) = x_shown {
                p.set_plot_bounds_y(lo..=hi);
            }
            p.line(line("", &truth, paint("strong"), 1.0, lin));
            for (d, role) in tv.dots.iter().zip(ROLES) {
                let c = Curve::new(d.t.clone(), d.y.clone());
                p.points(dots("", &c, paint(role), 3.0, true, lin));
            }
            mark(p);
            (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
        });
        if let Some(s) = scrub_at {
            plots::scrub_diamond(ui, &response.transform, s, paint("strong"));
        }
        rich::tip(response.response.clone(), &self.tip("time"));
        let first = response.inner;
        let logs: Vec<f64> = ev
            .curves
            .iter()
            .flat_map(|d| d.y.iter().map(|y| y.log10()))
            .filter(|v| v.is_finite())
            .collect();
        let span = logs.iter().fold(None, |s: Option<(f64, f64)>, v| {
            Some(s.map_or((*v, *v), |(a, b)| (a.min(*v), b.max(*v))))
        });
        let err_shown = match span {
            Some((lo, hi)) => self.err_range.fit(lo - 0.5, hi + 0.5),
            None => self.err_range.shown,
        };
        let response = still(ui, "error strip", he, "Time (s)", "Error (m)")
            .logs(false, true)
            .show(ui, |p| {
                p.set_plot_bounds_x(x0..=x1);
                if let Some((lo, hi)) = err_shown {
                    p.set_plot_bounds_y(lo..=hi);
                }
                for (d, role) in ev.curves.iter().zip(ROLES) {
                    let c = Curve::new(d.t.clone(), d.y.clone());
                    p.line(line("", &c, paint(role), 1.5, (false, true)));
                }
                mark(p);
                (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
            });
        if let Some(s) = scrub_at {
            plots::scrub_diamond(ui, &response.transform, s, paint("strong"));
        }
        rich::tip(response.response.clone(), &self.tip("error"));
        for (pointer, pressed) in [first, response.inner] {
            if pressed
                && !self.running
                && let Some(at) = pointer
                && let Some(start) = self.live.record.t.front()
            {
                self.scrub = Some(at.x.clamp(start.max(x0), self.live.t));
            }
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
        if self.state.tab < SPECTRAL_TABS.len() {
            self.spectral(ui, paint);
        } else {
            rich::label(
                ui,
                "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run bar, or F1.</p>",
                false,
            );
        }
    }

    fn spectral(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        ui.horizontal_wrapped(|ui| {
            let clear = ui.button("Clear points");
            if rich::tip(clear, &self.tip("clear")).clicked() {
                self.clear_points();
            }
            let theory = ui.checkbox(&mut self.state.theory, "Show the theory");
            rich::tip(theory, &self.tip("theory"));
        });
        let tab = self.state.tab;
        let v = view::spectral_view(tab, &self.live, &self.recorder, self.state.theory);
        let lx = (true, false);
        let (lo, hi) = (RATIO_BOUNDS.0.log10(), RATIO_BOUNDS.1.log10());
        let step = v.steps[0].clamp(RATIO_BOUNDS.0, RATIO_BOUNDS.1).log10();
        let left = match &v.units {
            Some(u) => format!("{} ({u})", v.left),
            None => v.left.clone(),
        };
        ui.label(egui::RichText::new(&v.title).strong());
        let h = (ui.available_height() - 60.0).max(200.0);
        let response = still(ui, "spectral", h, "Δt / T", &left)
            .logs(true, false)
            .show(ui, |p| {
                p.set_plot_bounds_x(lo..=hi);
                p.set_plot_bounds_y(v.y_range.0..=v.y_range.1);
                if let Some(u) = v.unit_line {
                    p.hline(HLine::new("", u).color(paint("faint")).width(1.0));
                }
                if v.steps.len() > 1 {
                    let other = v.steps[v.steps.len() - 1].max(1e-9).log10();
                    p.vline(
                        VLine::new("", other)
                            .color(paint("grey"))
                            .width(1.5)
                            .style(LineStyle::Dotted { spacing: 3.0 }),
                    );
                }
                for c in &v.curves {
                    p.line(line(
                        &c.name,
                        &Curve::new(c.x.clone(), c.y.clone()),
                        paint(&c.role),
                        2.0,
                        lx,
                    ));
                }
                for m in v.points.iter().filter(|m| m.faded) {
                    let c = Curve::new(m.x.clone(), m.y.clone());
                    p.points(dots("", &c, paint("faint"), 3.5, true, lx));
                }
                for m in v.points.iter().filter(|m| !m.faded) {
                    let c = Curve::new(m.x.clone(), m.y.clone());
                    p.points(dots(&m.name, &c, paint(&m.role), 4.5, true, lx).shape(MarkerShape::Circle));
                }
                p.vline(VLine::new("", step).color(paint("strong")).width(2.0));
                let r = p.response();
                let line_x = p.screen_from_plot(PlotPoint::new(step, v.y_range.1)).x;
                let near = r
                    .interact_pointer_pos()
                    .is_some_and(|at| (at.x - line_x).abs() <= LINE_REACH_PX);
                let top = p.screen_from_plot(PlotPoint::new(step, v.y_range.0 + 0.985 * (v.y_range.1 - v.y_range.0)));
                (
                    p.pointer_coordinate(),
                    r.drag_started(),
                    r.dragged(),
                    r.drag_stopped(),
                    near,
                    top,
                )
            });
        let (pointer, started, dragged, stopped, near, top) = response.inner;
        ui.painter().text(
            top,
            egui::Align2::CENTER_CENTER,
            "◀▶",
            egui::FontId::proportional(10.0),
            paint("strong"),
        );
        let tip = if near || self.dragging_step {
            self.tip("step")
        } else {
            self.tip("spectral")
        };
        rich::tip(response.response.clone(), &tip);
        if started && near {
            self.dragging_step = true;
        }
        if self.dragging_step
            && dragged
            && let Some(at) = pointer
        {
            self.drag_step(10f64.powf(at.x));
        }
        if stopped {
            self.dragging_step = false;
        }
        rich::label(ui, &v.note, true);
    }
}

impl Default for IntegrationPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for IntegrationPage {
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
        self.apply_trial(&IntegrationTrial {
            tab,
            ..IntegrationTrial::default()
        });
        self.running = false;
        self.trial_box.unpick();
    }

    fn can_pluck(&self) -> bool {
        true
    }

    /// The mass pulled 10 mm.
    fn pluck_hold(&mut self) {
        self.hand(vec![Did::Grabbed, Did::Pulled(0.01)]);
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
        self.trial_box.names.clone()
    }

    fn load_trial(&mut self, i: usize) {
        let t = self.trials[i].clone();
        self.apply_trial(&t);
        self.trial_box.show_note(i);
    }

    fn step_trial(&mut self, by: i32) {
        if let Some(Run::Trial(i)) = self.trial_box.step(by) {
            let t = self.trials[i].clone();
            self.apply_trial(&t);
        }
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
            .downcast_ref::<IntegrationTrial>()
            .expect("Numerical integration's setup is its state");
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
        self.after_step();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = Self::paint(theme);
        present::left("integration controls")
            .resizable(true)
            .default_size(290.0)
            .size_range(230.0..=400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("integration tabs")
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
