//! 3D rigid body, ported (#689 item 14, port step 3): a body tumbling in space, live, changed and kicked as it
//! turns, as `gui/rigid_body.py` is. It is stepped as it runs (`vib_models::live_rigid_body`: RK4 on its quaternion
//! and its angular momentum); what each panel shows is `vib_models::rigid_body_views`' (golden-checked against the
//! Python), and this binds the controls to the state (`RigidTrial`) and draws.
//!
//! Left: the body (a box, a cylinder or a sphere, and a point mass anywhere on it), how it's let go (spun about a
//! principal axis, nudged off it), the Kick, the view's options, then the Things to try
//! (`native/data/rigid_body_page.json`, the Python's). Center: the body in 3D (`rigid_drawn::BodyView`: drag its
//! faces' rings to change its size, its corner's for its mass, the point mass to move it, or across the body to kick
//! it, all as it turns, L kept), the run's speed and clock, and the readout. Right: Principal axes (turn a frame by
//! hand until the products of inertia vanish: `FrameView`), Components (ω, L, τ or I against time in any axes, with
//! the equations at an instant written out: `equations_ui`), Energy (the balance through every kick and change),
//! Orientation (the start's pose, the orientation four ways, and stepping it three ways) and Theory.
//!
//! Working on it: `tests/rigid_body_page.rs` runs it headless (the grips, the point mass, a kick, the frame, the
//! tabs, every control named).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32};
use egui_plot::VLine;
use serde_json::Value;
use vib_models::components::{SHOWS, SPANS, series};
use vib_models::equations_snapshot::snapshot_parts;
use vib_models::live_rigid_body::{self as lrb, LiveRigidBody, N_COLUMNS};
use vib_models::live_run::EnergyView;
use vib_models::plot::Curve;
use vib_models::rigid_body::{Drift, MAX_STEPS_PER_ADVANCE, SHAPES, Shape, Torque, compare};
use vib_models::rigid_body_trials::{
    self as rt, Axes, DRIFT_SPANS, DRIFT_STEPS, FRAMES, KICKS, PATHS, RigidTrial, SPIN_AXES, TAB_AXES, TAB_COMPONENTS,
    TAB_ENERGY, TAB_ORIENTATION,
};
use vib_models::rigid_body_views::{self as views, OrientationView};
use vib_models::rotation::{self as rot, EYE, M3, Q, Turning, V3};
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, entry, fmt_with, number};

use crate::data::ThemeData;
use crate::equations_ui::parts_ui;
use crate::look::color;
use crate::page::Page;
use crate::plots::{self, dashed, line, still};
use crate::present;
use crate::rich;
use crate::rigid_drawn::{BodyView, FrameView, RigidDid, RigidPaint};
use crate::sdof_page::{SPEEDS, speed_text};
use crate::tables::{Table, table};
use crate::trials::{Run, TrialBox};

pub(crate) const DATA: &str = include_str!("../../data/rigid_body_page.json");
pub const TABS: [&str; 5] = ["Principal axes", "Components", "Energy", "Orientation", "Theory"];
const PROBE_STEPS: f64 = 200.0; // steps in a frame while the cost of a step isn't known yet
const CHECK_POINTS: usize = 2000; // the plots' samples, at most
const TRAIL: f64 = 3.0; // s of ω's direction drawn
const POLHODE: f64 = 20.0; // s of ω's path on the body drawn
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const ENERGY_SECONDS: f64 = 60.0; // the Energy tab's window
const T_HEADROOM: f64 = 1.25;
const SHRINK: f64 = 0.5;
const FINE: usize = 8; // the true orientation, stepped this much finer (`compare`'s default)
const FLOOR: f64 = 1e-12; // the drift plots' floor
const READOUT_PX: f32 = 52.0;
const TRIALS_TIP: &str = "<p>Setups to come back to, each showing one idea from the notes. Once you've handled \
the body, some ask you to predict what you'll see first.</p>";
const SNAPSHOT_TIP: &str = "<p>The equations of motion at one instant, in the axes picked, with the numbers. While it \
runs it is the latest instant; pause it and drag the line across the plot to see any other.</p>";
const DRIFT_TIP: &str = "<p>The body's start (its shape, spin and pose; no kicks) stepped by RK4 three ways at one \
coarse step: its rotation matrix, never corrected; its Euler angles; and its quaternion, made unit each step. Top: how \
far each orientation is from the true one (a quaternion stepped 8 times finer), in degrees. Below: how far the matrix \
has strayed from being a rotation, and how far a quaternion's length does if it isn't made unit.</p>";
const ENERGY_TIP: &str = "<p>The energy, all of it kinetic (no springs, no gravity), against what it started with, \
what the kicks' torque did (its work ∫τ·ω dt, stepped with the motion) and what changing the body did (L kept, so a \
smaller moment of inertia means more energy: your hand's work). What's left is RK4's own error.</p>";
const AXES_TIP: &str = "<p>The body's inertia tensor about G as the frame x′, y′, z′ sees it, RᵀIR (kg·m², ×10⁻³): \
moments on the diagonal, products of inertia off it (tinted). In the principal axes there are none.</p>";
const FRAME_NOTE: &str = "AᵀB = Pᵀ, the body's axes in its principal ones: constant, as both turn with it.";
const NO_DRIFT: &str = "Press <i>Step them</i> to step the body's start three ways.";

/// A trial from the exported JSON (`core/plain.py`'s form of `RigidTrial`).
pub fn trial(v: &Value) -> RigidTrial {
    let d = RigidTrial::default();
    let f = |k: &str, dv: f64| v[k].as_f64().unwrap_or(dv);
    let u = |k: &str, dv: usize| v[k].as_u64().map_or(dv, |n| n as usize);
    let b = |k: &str, dv: bool| v[k].as_bool().unwrap_or(dv);
    RigidTrial {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        shape: v["shape"].as_str().map_or(d.shape, Shape::from_key),
        mass: f("mass", d.mass),
        a: f("a", d.a),
        b: f("b", d.b),
        c: f("c", d.c),
        point: f("point", d.point),
        point_x: f("point_x", d.point_x),
        point_y: f("point_y", d.point_y),
        point_z: f("point_z", d.point_z),
        spin_axis: u("spin_axis", d.spin_axis),
        rate: f("rate", d.rate),
        nudge: f("nudge", d.nudge),
        pose_phi: f("pose_phi", d.pose_phi),
        pose_theta: f("pose_theta", d.pose_theta),
        pose_psi: f("pose_psi", d.pose_psi),
        kick_axis: u("kick_axis", d.kick_axis),
        kick_size: f("kick_size", d.kick_size),
        kicked: b("kicked", d.kicked),
        tab: u("tab", d.tab),
        show: u("show", d.show),
        frame: v["frame"].as_str().map_or(d.frame, Axes::from_key),
        vectors: b("vectors", d.vectors),
        principal: b("principal", d.principal),
        path: u("path", d.path),
        drift_step: u("drift_step", d.drift_step),
        drift_span: u("drift_span", d.drift_span),
        speed: f("speed", d.speed),
    }
}

/// The Components tab's samples: times, the body's axes as rows, L and τ.
type Samples = (Vec<f64>, Vec<M3>, Vec<V3>, Vec<V3>);

/// A value as its box holds it: to `decimals` places, within its range (the Python's spin boxes round).
fn boxed(v: f64, decimals: i32, range: (f64, f64)) -> f64 {
    let k = 10f64.powi(decimals);
    ((v * k).round() / k).clamp(range.0, range.1)
}

pub struct RigidBodyPage {
    pub live: LiveRigidBody,
    pub state: RigidTrial, // the controls' values: what Defaults and a practice spec read
    pub trials: Vec<RigidTrial>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub view: BodyView,
    pub frame_view: FrameView,
    pub r: M3, // the Principal axes tab's frame, in the body's axes
    pub speed: usize,
    pub span: usize,         // the Components tab's `SPANS`
    pub snap_t: Option<f64>, // the instant dragged to; None: the latest
    budget: Budget,
    pace: f64,
    handled_at: Option<f64>,
    grip_start: f64,
    point_start: V3,
    pub drift: Option<(Drift, f64)>, // the three ways stepped, and their step
    drift_note: String,
    energy_shown: Option<(f64, f64)>,
}

impl RigidBodyPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/rigid_body_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<RigidTrial> = list.iter().map(trial).collect();
        let asks = list
            .iter()
            .map(|t| crate::trials::Ask::from_json(&t["predict"]))
            .collect();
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
        let state = RigidTrial::default();
        let mut page = Self {
            live: LiveRigidBody::new(rt::body_of(&state), lrb::CAPACITY),
            state,
            trials,
            trial_box,
            tips,
            running: false,
            view: BodyView::default(),
            frame_view: FrameView::default(),
            r: EYE,
            speed: 3,
            span: 1,
            snap_t: None,
            budget: Budget::default(),
            pace: 1.0,
            handled_at: None,
            grip_start: 0.0,
            point_start: [0.0; 3],
            drift: None,
            drift_note: NO_DRIFT.into(),
            energy_shown: None,
        };
        page.push_body();
        page.restart();
        page.view_options();
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    pub fn t(&self) -> f64 {
        self.live.t()
    }

    /// A setup: the body as it says, let go as it says (kicked too with `kicked`), at its speed (`apply_trial`).
    pub fn apply_trial(&mut self, t: &RigidTrial) {
        self.state = RigidTrial {
            name: String::new(),
            note: String::new(),
            kicked: false,
            speed: 1.0,
            ..t.clone()
        };
        self.speed = SPEEDS
            .iter()
            .position(|s| *s == t.speed)
            .unwrap_or_else(|| SPEEDS.iter().position(|s| *s == 1.0).unwrap());
        self.handled_at = None;
        self.push_body();
        self.r = EYE;
        self.restart();
        if t.kicked {
            let (j, held) = rt::kick_impulse(t.kick_axis, t.kick_size);
            self.live.kick(j, held);
        }
        self.running = true; // a trial lets it go
        if t.tab == TAB_ORIENTATION && t.name == "Step it three ways" {
            self.step_three();
        }
        self.view_options();
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.t());
        }
    }

    /// The body to the controls: a live change as it turns (L kept).
    fn push_body(&mut self) {
        let body = rt::body_of(&self.state);
        self.live.set_body(body);
        self.view.body = body;
    }

    fn view_options(&mut self) {
        self.view.show_vectors = self.state.vectors;
        self.view.show_principal = self.state.principal;
        self.view.path_mode = self.state.path;
    }

    /// Let the body go again from the start (running on if it is; held there if not).
    fn restart(&mut self) {
        let s = &self.state;
        self.drift = None;
        self.drift_note = NO_DRIFT.into();
        self.snap_t = None;
        self.live.start(s.spin_axis, s.rate, s.nudge, rt::pose(s));
        self.view.nudged = (s.rate != 0.0 && s.nudge != 0.0).then_some(s.spin_axis);
        self.pace = 1.0;
        self.energy_shown = None;
    }

    /// Back to the start, held there until started.
    fn reset_run(&mut self) {
        self.running = false;
        self.budget.forget();
        self.restart();
    }

    fn check_played(&mut self) {
        if let Some(at) = self.handled_at
            && self.t() - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    /// Run on by `duration` s of simulated time; with a frame's `budget`, no more steps than it allows at the cost
    /// seen so far (the rest is dropped: a fast spin plays slower than asked); None, all of it (`step`).
    fn advance(&mut self, duration: f64, budgeted: bool) {
        let steps = if budgeted {
            (self.budget.allows(PROBE_STEPS) as usize).max(1)
        } else {
            MAX_STEPS_PER_ADVANCE
        };
        let began = Instant::now();
        crate::timing::stepping(|| self.live.advance_most(duration, steps.min(MAX_STEPS_PER_ADVANCE)));
        let n = self.live.last_steps();
        if n > 0 {
            self.budget.spent(began.elapsed().as_secs_f64(), n as f64);
        }
        if duration > 0.0 {
            self.pace = 0.8 * self.pace + 0.2 * (1.0 - self.live.dropped() / duration);
        }
        self.check_played();
    }

    /// Run on by `duration` s at once (tests and the parity check), as the Python's `step`.
    pub fn run_for(&mut self, duration: f64) {
        self.advance(duration, false);
    }

    /// The Kick button: its impulse, from now (a body at rest is set going).
    pub fn kick(&mut self) {
        self.handled();
        let (j, held) = rt::kick_impulse(self.state.kick_axis, self.state.kick_size);
        self.live.kick(j, held);
        self.running = true;
    }

    /// Step the body's start (no kicks) three ways at the step picked (`step_three`).
    pub fn step_three(&mut self) {
        let s = &self.state;
        let body = rt::body_of(s);
        let omega = lrb::start_rate(&body, s.spin_axis, s.rate, s.nudge);
        let rate = rot::norm(&omega);
        if rate == 0.0 {
            self.drift = None;
            self.drift_note = "It isn't turning: give it a rate under <i>Let go</i> to step.".into();
            return;
        }
        let h = 2.0 * std::f64::consts::PI / rate / DRIFT_STEPS[s.drift_step].1 as f64;
        let [phi, theta, psi] = rt::pose(s).map(f64::to_radians);
        let q0 = rot::quaternion(&rot::from_euler(phi, theta, psi));
        let d = compare(&body, &omega, &q0, DRIFT_SPANS[s.drift_span], h, FINE);
        self.drift_note = views::drift_note(&d, h);
        self.drift = Some((d, h));
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let roles: HashMap<String, Color32> = [
            "force",
            "mass.0",
            "mass.1",
            "mass.2",
            "mass.3",
            "mass.4",
            "mass.5",
            "mass.6",
            "structure",
            "grey",
            "muted",
            "strong",
            "faint",
            "background",
            "cell_border",
            "energy.dissipated",
            "energy.added",
            "energy.stored",
            "block_tints.i|i",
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
        scale: f64,
    ) -> bool {
        let l = ui.label(label);
        let mut shown = *value * scale;
        let speed = shown.abs().max(range.0.abs().max(1e-3)) * 0.005;
        let r = ui.add(
            egui::DragValue::new(&mut shown)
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
        if changed {
            *value = shown / scale;
        }
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    fn combo(ui: &mut egui::Ui, id: &str, label: &str, value: &mut usize, names: &[&str], tip: &str) -> bool {
        let l = ui.label(label);
        let before = *value;
        let r = egui::ComboBox::from_id_salt(id)
            .selected_text(names[*value])
            .show_ui(ui, |ui| {
                for (i, n) in names.iter().enumerate() {
                    ui.selectable_value(value, i, *n);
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
        let tip = |k: &str| self.tip(k);
        let tips: HashMap<&str, String> = [
            "shape",
            "mass",
            "a",
            "b",
            "c",
            "point",
            "offset",
            "spin_axis",
            "rate",
            "nudge",
            "kick_axis",
            "kick_size",
            "kick",
            "vectors",
            "principal",
            "path",
        ]
        .into_iter()
        .map(|k| (k, tip(k)))
        .collect();
        let (mut body_changed, mut start_changed) = (false, false);
        ui.strong("Body");
        egui::Grid::new("body").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            let mut shape = SHAPES.iter().position(|x| *x == s.shape).unwrap_or(0);
            let names: Vec<&str> = SHAPES.iter().map(|x| x.name()).collect();
            if Self::combo(ui, "shape", "Shape:", &mut shape, &names, &tips["shape"]) {
                s.shape = SHAPES[shape];
                body_changed = true;
            }
            body_changed |= Self::number(ui, "Mass:", &mut s.mass, (0.1, 50.0), 2, " kg", &tips["mass"], 1.0);
            let (a_name, c_name) = if s.shape == Shape::Cuboid {
                ("Side a (x):", "Side c (z):")
            } else {
                ("Radius a:", "Length c (z):")
            };
            body_changed |= Self::number(ui, a_name, &mut s.a, (10.0, 1000.0), 0, " mm", &tips["a"], 1000.0);
            if s.shape == Shape::Cuboid {
                body_changed |= Self::number(
                    ui,
                    "Side b (y):",
                    &mut s.b,
                    (10.0, 1000.0),
                    0,
                    " mm",
                    &tips["b"],
                    1000.0,
                );
            }
            if s.shape != Shape::Sphere {
                body_changed |= Self::number(ui, c_name, &mut s.c, (10.0, 1000.0), 0, " mm", &tips["c"], 1000.0);
            }
        });
        rich::label(ui, &views::info(&self.live.body), true);
        ui.separator();
        ui.strong("Point mass");
        egui::Grid::new("point").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            body_changed |= Self::number(ui, "Mass:", &mut s.point, (0.0, 10.0), 2, " kg", &tips["point"], 1.0);
            for (axis, v) in [
                ("At x:", &mut s.point_x),
                ("At y:", &mut s.point_y),
                ("At z:", &mut s.point_z),
            ] {
                body_changed |= Self::number(ui, axis, v, (-500.0, 500.0), 0, " mm", &tips["offset"], 1000.0);
            }
        });
        ui.separator();
        ui.strong("Let go");
        egui::Grid::new("let go").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            start_changed |= Self::combo(
                ui,
                "spin",
                "Spun about:",
                &mut s.spin_axis,
                &SPIN_AXES,
                &tips["spin_axis"],
            );
            start_changed |= Self::number(ui, "Rate:", &mut s.rate, (0.0, 30.0), 2, " rad/s", &tips["rate"], 1.0);
            start_changed |= Self::number(ui, "Nudge:", &mut s.nudge, (0.0, 90.0), 1, "°", &tips["nudge"], 1.0);
        });
        ui.separator();
        ui.strong("Kick");
        let mut kicked = false;
        egui::Grid::new("kick").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            Self::combo(ui, "kick axis", "About:", &mut s.kick_axis, &KICKS, &tips["kick_axis"]);
            Self::number(
                ui,
                "Size:",
                &mut s.kick_size,
                (0.0005, 1.0),
                4,
                " N·m·s",
                &tips["kick_size"],
                1.0,
            );
        });
        if rich::tip(ui.button("Kick"), &tips["kick"]).clicked() {
            kicked = true;
        }
        ui.separator();
        ui.strong("Show");
        let mut view_changed = false;
        view_changed |= rich::tip(
            ui.checkbox(&mut self.state.vectors, "Vectors L, ω, τ"),
            &tips["vectors"],
        )
        .changed();
        view_changed |= rich::tip(
            ui.checkbox(&mut self.state.principal, "Principal axes"),
            &tips["principal"],
        )
        .changed();
        egui::Grid::new("show").num_columns(2).show(ui, |ui| {
            view_changed |= Self::combo(ui, "path", "ω's path:", &mut self.state.path, &PATHS, &tips["path"]);
        });
        if body_changed {
            self.handled();
            self.push_body();
        }
        if start_changed {
            self.restart();
        }
        if kicked {
            self.kick();
        }
        if view_changed {
            self.view_options();
        }
        ui.separator();
        let runs = self.trial_box.ui(ui, TRIALS_TIP);
        self.act(runs);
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

    /// The record's last sample: q, L, τ.
    fn now(&self) -> Option<(Q, V3, V3)> {
        let row = self.live.record.rows.back()?;
        let c = lrb::col;
        Some((
            [row[c("q0")], row[c("q1")], row[c("q2")], row[c("q3")]],
            [row[c("L1")], row[c("L2")], row[c("L3")]],
            [row[c("tau1")], row[c("tau2")], row[c("tau3")]],
        ))
    }

    /// The record's q and L over its last `seconds`, thinned to about `most`.
    fn window(&self, seconds: f64, most: usize) -> (Vec<Q>, Vec<V3>) {
        let r = &self.live.record;
        let from = r.window_start(seconds);
        let n = r.len() - from;
        let stride = (n / most).max(1);
        let c = lrb::col;
        let rows: Vec<&[f64; N_COLUMNS]> = r.rows.range(from..).step_by(stride).collect();
        (
            rows.iter()
                .map(|row| [row[c("q0")], row[c("q1")], row[c("q2")], row[c("q3")]])
                .collect(),
            rows.iter()
                .map(|row| [row[c("L1")], row[c("L2")], row[c("L3")]])
                .collect(),
        )
    }

    fn body_paint(paint: &dyn Fn(&str) -> Color32) -> RigidPaint {
        RigidPaint {
            body: paint("mass.0"),
            body_axes: paint("mass.6"),
            frame: [paint("mass.1"), paint("mass.2"), paint("mass.3")],
            strong: paint("strong"),
            grey: paint("grey"),
            force: paint("force"),
            background: paint("background"),
        }
    }

    pub fn readout(&self) -> String {
        let Some((q, l, _)) = self.now() else {
            return String::new();
        };
        let body = self.live.body;
        let w = views::spin_in_space(&body, &[q], &[l])[0];
        views::readout(
            self.t(),
            &w,
            &l,
            0.5 * rot::dot(&w, &l),
            &views::nudge_note(&self.state),
            self.pace,
        )
    }

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let body = self.live.body;
        let (q, l, tau) = self.now().unwrap_or(([1.0, 0.0, 0.0, 0.0], [0.0; 3], [0.0; 3]));
        let omega = views::spin_in_space(&body, &[q], &[l])[0];
        let (qs, ls) = self.window(TRAIL, 600);
        let trail = views::directions(&views::spin_in_space(&body, &qs, &ls));
        let (qs, ls) = self.window(POLHODE, 1200);
        let on_body = views::directions(&views::spin_in_body(&body, &qs, &ls));
        let h = (ui.available_height() - READOUT_PX - 40.0).max(260.0);
        let did = self
            .view
            .ui(ui, h, &Self::body_paint(paint), &q, &l, &tau, &omega, &trail, &on_body);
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
            ui.label(format!("t = {} s", number(self.t(), 4)));
        });
        rich::label(ui, &self.readout(), false);
    }

    fn hand(&mut self, did: Vec<RigidDid>) {
        for d in did {
            match d {
                RigidDid::GripTaken(name) => {
                    self.grip_start = match name {
                        "mass" => self.state.mass,
                        "a" => self.state.a,
                        "b" => self.state.b,
                        _ => self.state.c,
                    };
                }
                RigidDid::GripMoved(name, value) => {
                    let start = self.grip_start;
                    let s = &mut self.state;
                    match name {
                        "mass" => s.mass = boxed(rt::grip("mass").dragged(start, value), 2, (0.1, 50.0)),
                        side => {
                            let new = boxed(rt::side_dragged(start, value), 3, (0.01, 1.0));
                            match side {
                                "a" => s.a = new,
                                "b" => s.b = new,
                                _ => s.c = new,
                            }
                        }
                    }
                    self.handled();
                    self.push_body();
                }
                RigidDid::PointTaken => {
                    let s = &self.state;
                    self.point_start = [s.point_x, s.point_y, s.point_z];
                }
                RigidDid::PointMoved(d) => {
                    let p = rt::offset_dragged(&self.point_start, &d);
                    let s = &mut self.state;
                    [s.point_x, s.point_y, s.point_z] = p.map(|v| boxed(v, 3, (-0.5, 0.5)));
                    self.handled();
                    self.push_body();
                }
                RigidDid::Kicked(j) => {
                    self.handled();
                    self.live.kick(j, Torque::Space);
                    self.running = true;
                }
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
        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .show(ui, |ui| match self.state.tab {
                TAB_AXES => self.axes_tab(ui, paint),
                TAB_COMPONENTS => self.components_tab(ui, paint),
                TAB_ENERGY => self.energy_tab(ui, paint),
                TAB_ORIENTATION => self.orientation_tab(ui, paint),
                _ => {
                    rich::label(
                        ui,
                        "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run bar, or F1.</p>",
                        false,
                    );
                }
            });
    }

    fn axes_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let body = self.live.body;
        let h = (ui.available_height() - 250.0).max(220.0); // the rest: the button, the tensor and the note
        if let Some((from, to)) = self.frame_view.ui(ui, h, &Self::body_paint(paint), &body, &self.r) {
            let (_, p) = body.principal();
            self.r = views::frame_after_drag(&self.r, &p, &from, &to);
        }
        if rich::tip(
            ui.button("Back to the body's axes"),
            "<p>Put the frame back along the body's own x, y, z.</p>",
        )
        .clicked()
        {
            self.r = EYE;
        }
        let v = views::axes_view(&body, &self.r);
        let t = v.tensor.map(|r| r.map(|x| 1e3 * x));
        let big = t.iter().flatten().fold(0.0f64, |m, x| m.max(x.abs()));
        let texts: Vec<Vec<String>> = t
            .iter()
            .map(|r| r.iter().map(|x| entry(*x, big, 4).replace('-', "−")).collect())
            .collect();
        let marked: Vec<Vec<bool>> = (0..3)
            .map(|i| (0..3).map(|j| i != j && texts[i][j] != "0").collect())
            .collect();
        rich::label(
            ui,
            "<p><b>I</b> in the frame, ×10⁻³ kg·m² (products of inertia in bold):</p>",
            false,
        );
        let names = vec!["x′", "y′", "z′"];
        table(
            ui,
            &Table {
                symbol: "",
                unit: "",
                entries: &texts,
                rows: names.clone(),
                cols: names,
                row_groups: &["i", "i", "i"],
                col_groups: &["i", "i", "i"],
                marked: &marked,
                lit: None,
                dim_from: None,
                tip: AXES_TIP,
            },
            paint,
        );
        rich::label(ui, &v.note, true);
    }

    /// The record over the span picked, thinned to CHECK_POINTS: (t, body rows, L, τ); None before a run.
    fn samples(&self) -> Option<Samples> {
        let r = &self.live.record;
        let n = r.len();
        if n < 2 {
            return None;
        }
        let last = *r.t.back()?;
        let first = SPANS[self.span].1.map_or(0, |s| r.t.partition_point(|t| *t < last - s));
        let stride = (n - first).div_ceil(CHECK_POINTS).max(1);
        let c = lrb::col;
        let (mut t, mut q, mut l, mut tau) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for i in (first..n).step_by(stride) {
            let row = &r.rows[i];
            t.push(r.t[i]);
            q.push([row[c("q0")], row[c("q1")], row[c("q2")], row[c("q3")]]);
            l.push([row[c("L1")], row[c("L2")], row[c("L3")]]);
            tau.push([row[c("tau1")], row[c("tau2")], row[c("tau3")]]);
        }
        Some((t, views::body_rows(&q), l, tau))
    }

    /// The sample the snapshot and the orientation are of (`_instant`).
    fn instant(&self) -> usize {
        let r = &self.live.record;
        let n = r.len();
        match self.snap_t {
            Some(s) if !self.running => r.t.partition_point(|t| *t < s).min(n.saturating_sub(1)),
            _ => n.saturating_sub(3),
        }
    }

    fn snapshot_now(&self) -> Option<rot::Snapshot> {
        let r = &self.live.record;
        let n = r.len();
        if n < 2 {
            return None;
        }
        let k = self.instant();
        let (lo, hi) = (k.saturating_sub(2), (k + 3).min(n));
        let c = lrb::col;
        let t: Vec<f64> = r.t.range(lo..hi).copied().collect();
        let rows: Vec<&[f64; N_COLUMNS]> = r.rows.range(lo..hi).collect();
        let q: Vec<Q> = rows
            .iter()
            .map(|row| [row[c("q0")], row[c("q1")], row[c("q2")], row[c("q3")]])
            .collect();
        let l: Vec<V3> = rows
            .iter()
            .map(|row| [row[c("L1")], row[c("L2")], row[c("L3")]])
            .collect();
        let tau: Vec<V3> = rows
            .iter()
            .map(|row| [row[c("tau1")], row[c("tau2")], row[c("tau3")]])
            .collect();
        let body_rows = views::body_rows(&q);
        let frame = self.state.frame;
        let body = self.live.body;
        let axes = views::frame_rows(frame, &body_rows, &body.principal().1);
        let turning = if frame == Axes::Space {
            Turning::Fixed
        } else {
            Turning::Body
        };
        Some(rot::snapshot(
            &t,
            &body_rows,
            &axes,
            &l,
            &tau,
            &body.inertia(),
            turning,
            k - lo,
            None,
        ))
    }

    fn components_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let comp_tips = (self.tip("comp_show"), self.tip("comp_frame"), self.tip("comp_span"));
        let mut frame = FRAMES.iter().position(|f| *f == self.state.frame).unwrap_or(2);
        egui::Grid::new("components").num_columns(2).show(ui, |ui| {
            Self::combo(ui, "show", "Show:", &mut self.state.show, &SHOWS, &comp_tips.0);
            let names: Vec<&str> = FRAMES.iter().map(|f| f.name()).collect();
            Self::combo(ui, "frame", "In axes:", &mut frame, &names, &comp_tips.1);
            let spans: Vec<&str> = SPANS.iter().map(|(n, _)| *n).collect();
            Self::combo(ui, "span", "Over:", &mut self.span, &spans, &comp_tips.2);
        });
        self.state.frame = FRAMES[frame];
        let body = self.live.body;
        let data = self.samples();
        let (show, frame) = (self.state.show, self.state.frame);
        let drawn = data.as_ref().map(|(t, rows, l, tau)| {
            let got = views::components(&body, show, frame, rows, l, tau);
            let kicked = tau.iter().flatten().any(|v| *v != 0.0);
            (
                t.clone(),
                series(show, &frame.axis_names(), &got),
                views::components_note(show, frame, kicked),
            )
        });
        let snap = self.snapshot_now();
        let (name, unit) = drawn
            .as_ref()
            .map_or(("ω".to_string(), "rad/s".to_string()), |(_, s, _)| {
                (s.name.clone(), s.unit.clone())
            });
        let y = format!("{name} ({unit})");
        let snap_line = snap.as_ref().map(|s| s.t);
        let mass: Vec<Color32> = (0..6).map(|k| paint(&format!("mass.{k}"))).collect();
        let strong = paint("strong");
        let response = still(ui, "components", 240.0, "Time (s)", &y)
            .legend_top_left()
            .show(ui, |p| {
                if let Some((t, s, _)) = &drawn {
                    for (k, (label, values)) in s.curves.iter().enumerate() {
                        p.line(line(
                            label,
                            &Curve::new(t.clone(), values.clone()),
                            mass[k % 6],
                            1.0,
                            (false, false),
                        ));
                    }
                    if let Some(size) = &s.size {
                        p.line(dashed(
                            &s.size_label,
                            &Curve::new(t.clone(), size.clone()),
                            strong,
                            1.0,
                            (false, false),
                        ));
                    }
                }
                if let Some(at) = snap_line {
                    p.vline(VLine::new("", at).color(strong).width(1.5));
                }
                (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
            });
        if let Some(at) = snap_line {
            plots::scrub_diamond(ui, &response.transform, at, strong);
        }
        rich::tip(response.response.clone(), SNAPSHOT_TIP);
        let (pointer, pressed) = response.inner;
        if pressed
            && !self.running
            && let Some(at) = pointer
        {
            self.snap_t = Some(at.x);
        }
        match &drawn {
            Some((_, _, note)) => rich::label(ui, note, true),
            None => rich::label(ui, "Let it go to see its components.", true),
        };
        if let Some(s) = snap {
            let parts = snapshot_parts(&s, self.state.frame.where_(), FRAME_NOTE, "");
            parts_ui(ui, &parts);
        }
    }

    fn energy_view(&self) -> Option<EnergyView> {
        let r = &self.live.record;
        let from = r.window_start(ENERGY_SECONDS);
        let t: Vec<f64> = r.t.range(from..).copied().collect();
        let rows: Vec<_> = r.rows.range(from..).copied().collect();
        lrb::energy_view(&t, &rows)
    }

    fn energy_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let e = self.energy_view();
        let empty = Vec::new();
        let times = e.as_ref().map_or(&empty, |e| &e.t);
        let curves = [
            ("put in", e.as_ref().map_or(&empty, |e| &e.put_in), "force"),
            (
                "taken out",
                e.as_ref().map_or(&empty, |e| &e.taken_out),
                "energy.dissipated",
            ),
            ("the changes", e.as_ref().map_or(&empty, |e| &e.changes), "energy.added"),
            ("stored", e.as_ref().map_or(&empty, |e| &e.stored), "energy.stored"),
        ];
        if let (Some(&lo), Some(&hi)) = (times.first(), times.last())
            && times.len() >= 2
        {
            let refit = self
                .energy_shown
                .is_none_or(|(a, b)| a != lo || hi > b || hi - lo < SHRINK * (b - lo));
            if refit {
                let span = (hi - lo).max(1e-9);
                let end = if span >= ENERGY_SECONDS * (1.0 - 1e-6) {
                    span
                } else {
                    (span * T_HEADROOM).min(ENERGY_SECONDS)
                };
                self.energy_shown = Some((lo, lo + end));
            }
        }
        let shown = self.energy_shown;
        let marks: Vec<f64> = self
            .live
            .edits
            .iter()
            .copied()
            .filter(|m| *m > self.t() - 30.0)
            .collect();
        let faint = paint("faint");
        let h = (ui.available_height() - 160.0).max(200.0);
        let response = still(ui, "energy", h, "Time (s)", "Energy (J)").legend().show(ui, |p| {
            if let Some((lo, hi)) = shown {
                p.set_plot_bounds_x(lo..=hi);
            }
            for (name, y, role) in curves {
                p.line(line(
                    name,
                    &Curve::new(times.clone(), y.clone()),
                    paint(role),
                    2.0,
                    (false, false),
                ));
            }
            for m in &marks {
                p.vline(
                    VLine::new("change", *m)
                        .color(faint)
                        .style(egui_plot::LineStyle::Dashed { length: 5.0 }),
                );
            }
        });
        rich::tip(response.response, ENERGY_TIP);
        let Some(e) = e else {
            ui.label("Let it go to see its energy.");
            return;
        };
        egui::Grid::new("ledger").num_columns(2).show(ui, |ui| {
            for row in e.rows.iter().filter(|r| r.value != 0.0 || r.name.starts_with("Stored")) {
                ui.label(crate::rich::ledger_name(ui, &row.name, paint(&row.role)));
                ui.label(fmt_with(row.value, "J", 3, "k", "n", false));
                ui.end_row();
            }
        });
        rich::label(ui, &e.text, false);
    }

    fn orientation_now(&self) -> Option<OrientationView> {
        let r = &self.live.record;
        if r.is_empty() {
            return None;
        }
        let k = self.instant();
        let row = &r.rows[k];
        let c = lrb::col;
        let q = [row[c("q0")], row[c("q1")], row[c("q2")], row[c("q3")]];
        let l = [row[c("L1")], row[c("L2")], row[c("L3")]];
        Some(views::orientation_view(r.t[k], &q, &l, &self.live.body))
    }

    fn orientation_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let pose_tip = self.tip("pose");
        ui.strong("Let go turned (Euler's angles, z-x-z)");
        let mut posed = false;
        egui::Grid::new("pose").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            posed |= Self::number(
                ui,
                "φ, about Z:",
                &mut s.pose_phi,
                (-180.0, 180.0),
                1,
                "°",
                &pose_tip,
                1.0,
            );
            posed |= Self::number(
                ui,
                "θ, then about x:",
                &mut s.pose_theta,
                (0.0, 180.0),
                1,
                "°",
                &pose_tip,
                1.0,
            );
            posed |= Self::number(
                ui,
                "ψ, then about z:",
                &mut s.pose_psi,
                (-180.0, 180.0),
                1,
                "°",
                &pose_tip,
                1.0,
            );
        });
        if posed {
            self.restart();
        }
        if let Some(o) = self.orientation_now() {
            parts_ui(ui, &views::orientation_parts(&o));
        }
        ui.separator();
        ui.strong("Step it three ways (torque-free)");
        let (step_tip, span_tip) = (self.tip("drift_step"), self.tip("drift_span"));
        let mut cleared = false;
        egui::Grid::new("drift").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            let steps: Vec<&str> = DRIFT_STEPS.iter().map(|(n, _)| *n).collect();
            cleared |= Self::combo(ui, "drift step", "Step:", &mut s.drift_step, &steps, &step_tip);
            let spans: Vec<String> = DRIFT_SPANS.iter().map(|v| format!("{} s", number(*v, 3))).collect();
            let spans: Vec<&str> = spans.iter().map(String::as_str).collect();
            cleared |= Self::combo(ui, "drift span", "For:", &mut s.drift_span, &spans, &span_tip);
        });
        if cleared {
            self.drift = None;
            self.drift_note = NO_DRIFT.into();
        }
        if rich::tip(ui.button("Step them"), DRIFT_TIP).clicked() {
            self.step_three();
        }
        let mass = [paint("mass.0"), paint("mass.1"), paint("mass.2")];
        let logs = (false, true);
        let drift = self.drift.as_ref().map(|(d, _)| d);
        let response = still(ui, "drift", 180.0, "Time (s)", "Off by (°)")
            .logs(false, true)
            .legend()
            .show(ui, |p| {
                if let Some(d) = drift {
                    for (k, (name, values)) in [
                        ("rotation matrix", &d.matrix),
                        ("Euler angles", &d.euler),
                        ("quaternion", &d.quaternion),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let (t, y): (Vec<f64>, Vec<f64>) =
                            d.t.iter()
                                .zip(values)
                                .filter(|(_, v)| v.is_finite())
                                .map(|(t, v)| (*t, v.max(FLOOR)))
                                .unzip();
                        p.line(line(name, &Curve::new(t, y), mass[k], 1.5, logs));
                    }
                }
            });
        rich::tip(response.response, DRIFT_TIP);
        let response = still(ui, "strayed", 150.0, "Time (s)", "Not a rotation by")
            .logs(false, true)
            .legend()
            .show(ui, |p| {
                if let Some(d) = drift {
                    for (k, (name, values)) in [
                        ("matrix: ‖BᵀB − 1‖", &d.orthogonality),
                        ("quaternion left alone: ||q| − 1|", &d.length),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let y = values.iter().map(|x| x.max(FLOOR)).collect();
                        p.line(line(name, &Curve::new(d.t.clone(), y), mass[2 * k], 1.5, logs));
                    }
                }
            });
        rich::tip(response.response, DRIFT_TIP);
        rich::label(ui, &self.drift_note.clone(), true);
    }
}

impl Default for RigidBodyPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for RigidBodyPage {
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
        self.t() > 0.0
    }

    fn has_defaults(&self) -> bool {
        true
    }

    fn defaults(&mut self) {
        let tab = self.state.tab;
        self.apply_trial(&RigidTrial {
            tab,
            ..RigidTrial::default()
        });
        self.reset_run();
        self.trial_box.unpick();
    }

    fn no_pluck(&self) -> String {
        "Nothing to pluck: the body turns freely as it's thrown. Space starts it.".into()
    }

    fn scrub(&self) -> Option<f64> {
        // paused, the instant shown: the one dragged to, or the latest sample's
        let r = &self.live.record;
        if self.running || r.len() < 2 {
            return None;
        }
        Some(self.snap_t.unwrap_or(r.t[self.instant()]))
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
            .downcast_ref::<RigidTrial>()
            .expect("3D rigid body's setup is its state");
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
        self.advance(dt * SPEEDS[self.speed], true);
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        present::left("rigid body controls")
            .resizable(true)
            .default_size(270.0)
            .size_range(230.0..=380.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("rigid body tabs")
            .resizable(true)
            .default_size(460.0)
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
