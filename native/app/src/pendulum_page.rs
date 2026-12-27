//! Pendulums, ported (#689 item 14, port step 3): oscillators whose stiffness is gravity, swinging live and
//! changed as they swing, as `gui/pendulum.py` is. The pendulum and its run are `vib_models::live_pendulum`'s; what
//! each panel shows is `vib_models::pendulum_views`' (golden-checked against the Python); this binds the controls to
//! the state (`PendulumTrial`) and draws.
//!
//! Left: the pendulum (its kind, mass, length, the rod's pivot, the spring, gravity, damping, and what that makes of
//! it), then the Things to try (`native/data/pendulum_page.json`, the Python's). Center: the pendulum swinging
//! (`pendulum_drawn`: pluck it, or drag its grips) beside it cut free at its pivot (`plane_body`: its forces where
//! they act, then its moments about the pivot), the run's speed and clock, the swing against time beside its
//! linearized ghost with each change marked, the restoring moment against the angle, and what it's doing now. Right:
//! Period (built swing by swing, the theory's curves on request), Phase plane, Energy and Theory, which points to
//! the notes.
//!
//! Working on it: `tests/pendulum_page.rs` runs it headless (a pluck, a grip, a trial landing its swings, a change
//! keeping Jθ̇, the theory, every control named).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Color32};
use egui_plot::{HLine, VLine};
use serde_json::Value;
use vib_models::free_body::ArrowScale;
use vib_models::live_pendulum::{self as lp, LivePendulum, col};
use vib_models::pendulum::{Kind, Pendulum, period};
use vib_models::pendulum_trials::{PendulumTrial, TAB_ENERGY, TAB_PERIOD, TAB_PHASE};
use vib_models::pendulum_views::{
    self as views, MomentView, PeriodRecorder, PhaseView, grip, key, longer, moment_view, period_view, phase_reach,
    phase_view, pivot_dragged,
};
use vib_models::plot::Curve;
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, fmt_with, number};

use crate::data::ThemeData;
use crate::look::color;
use crate::page::Page;
use crate::pendulum_drawn::{Did, PendulumPaint, PendulumView};
use crate::plane_body::{self, plane_free_body};
use crate::plots::{self, dashed, dots, line, still};
use crate::present;
use crate::rich;
use crate::sdof_page::speed_text;
use crate::trials::{Ask, Run, TrialBox};

/// How far P turns the bob: 10°.
const PLUCK_RAD: f64 = 10.0 * std::f64::consts::PI / 180.0;

/// The theory's exact and Duffing periods over `theory_degrees`.
type Curves = (Vec<f64>, Vec<f64>);

pub(crate) const DATA: &str = include_str!("../../data/pendulum_page.json");
/// The readout under the plots: two lines at the panel's width.
const READOUT_PX: f32 = 34.0;
pub const TABS: [&str; 4] = ["Period", "Phase plane", "Energy", "Theory"];
pub use crate::sdof_page::SPEEDS; // the Python's `live_parts.SPEEDS`, shared
pub const STRIP_SECONDS: f64 = 20.0; // the swing plot's window: ten swings of the 1 m pendulum
const PEAK_SECONDS: f64 = 4.0; // the drawing's half or whole plane, and the moment plot's reach, follow this recent
const TRAIL_PERIODS: f64 = 1.5; // the phase plane's trail
const MEASURE_EVERY: f64 = 0.2; // s of run between the period recorder's looks
const REACH_STEP: f64 = 10.0 * std::f64::consts::PI / 180.0; // the reaches are redrawn in steps of this
const ENERGY_SECONDS: f64 = 60.0; // the Energy tab's window
const T_HEADROOM: f64 = 1.25; // the Energy tab's time axis runs this far past now, as the Python's
const SHRINK: f64 = 0.5; // a span shrunk below this share of the shown one is fitted again (`SteadyRange.SHRINK`)
const STEP: f64 = 0.1; // s: a test's step's slice
const TEXT_EVERY: f64 = 0.2; // s between rewrites of the free-body diagram's sizes
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const KINDS: [Kind; 4] = Kind::ALL;

const SWING_TIP: &str = "<p>The angle as it swings, the last 20 s: the whole equation (color) and the linearized \
one, sin θ ≈ θ (gray), which drifts ahead on a large swing. A dashed line marks a change: the swing carries on \
through it. Paused, drag the line at the end back to see the pendulum then.</p>";
const MOMENT_TIP: &str = "<p>The restoring moment against the angle: the whole one (color) and its tangent at 0, the \
linearized stiffness (gray). The dot is where the pendulum is now. Gravity's sin θ bends a hanging pendulum's below \
its tangent: a softening spring.</p>";
const PERIOD_TIP: &str = "<p>The period, built by hand: each whole swing lands a point, the time it took against how \
far it swung. Points from another pendulum (before a change of L, m, g or the spring) are faded. <i>Show the \
theory</i> draws the curves they should lie on: exact (the energy integral), Duffing's first harmonic balance, and \
the small swing's T₀.</p>";
const PHASE_TIP: &str = "<p>The swing as a path in the (θ, θ̇) plane, the last swing and a half, over the undamped \
orbits of constant energy (gray), with the separatrix (bold) where there is one: the orbit through the upside-down \
balance, dividing swinging from going round.</p>";
const MOMENTS_TIP: &str = "<p>The pendulum cut free at its pivot, as it is now. Its forces, where they act: its \
weight, straight down, and the string's pull (the pivot's push on the rod or the arm), which is greatest at the \
bottom of a swing, where it also turns the bob. Their sum, dashed, is its mass times its center's acceleration, ma. \
Under them its moments about the pivot, as arcs there: the weight's mgd sin θ (the pendulum's spring), the torsion \
spring's, the damper's, your hand's while you hold it, and (dashed) their sum, Jθ̈. The string's pull passes \
through the pivot, so it has no moment. The disk on its wire, seen from above, has only moments; its wire's pull \
holds up its weight, out of the page.</p>";
const ENERGY_TIP: &str = "<p>Where the energy went: what your hand put in (a pluck), what the damper took out, what \
each change did (shortening the string as it swings, a heavier bob caught, gravity changed), and what's stored now. \
Put in, less taken out, with the changes, is what's stored, at every instant.</p>";
const TRIALS_TIP: &str = "<p>Setups to come back to, each showing one idea from the notes. Once you've handled \
the pendulum, some ask you to predict what you'll see first.</p>";

/// A trial from the exported JSON (`core/plain.py`'s form of `PendulumTrial`).
pub fn trial(v: &Value) -> PendulumTrial {
    let d = PendulumTrial::default();
    let f = |k: &str, dv: f64| v[k].as_f64().unwrap_or(dv);
    let kind = match v["kind"].as_str() {
        Some("ROD") => Kind::Rod,
        Some("TORSION") => Kind::Torsion,
        Some("INVERTED") => Kind::Inverted,
        _ => Kind::Simple,
    };
    PendulumTrial {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        kind,
        mass: f("mass", d.mass),
        length: f("length", d.length),
        pivot: f("pivot", d.pivot),
        spring: f("spring", d.spring),
        gravity: f("gravity", d.gravity),
        zeta: f("zeta", d.zeta),
        angle: f("angle", d.angle),
        theory: v["theory"].as_bool().unwrap_or(false),
        tab: v["tab"].as_u64().map_or(TAB_PERIOD, |t| t as usize),
    }
}

/// A curve's stretches between NaNs, each a line of its own (egui_plot joins across a gap).
fn pieces(c: &Curve) -> Vec<Curve> {
    let mut out = Vec::new();
    let mut piece = Curve::empty();
    for (x, y) in c.x.iter().zip(&c.y) {
        if x.is_finite() && y.is_finite() {
            piece.x.push(*x);
            piece.y.push(*y);
        } else if !piece.is_empty() {
            out.push(std::mem::take(&mut piece));
        }
    }
    if !piece.is_empty() || out.is_empty() {
        out.push(piece);
    }
    out
}

/// A grip's field in the state.
#[derive(Clone, Copy, PartialEq)]
enum Field {
    Mass,
    Length,
    Pivot,
    Spring,
}

impl Field {
    fn named(name: &str) -> Self {
        match name {
            "mass" => Field::Mass,
            "length" => Field::Length,
            "pivot" => Field::Pivot,
            _ => Field::Spring,
        }
    }

    fn get(self, t: &mut PendulumTrial) -> &mut f64 {
        match self {
            Field::Mass => &mut t.mass,
            Field::Length => &mut t.length,
            Field::Pivot => &mut t.pivot,
            Field::Spring => &mut t.spring,
        }
    }
}

/// What the phase plane's orbits and the moment curve were drawn for: the pendulum (damping aside) and the reaches.
type Reach = (Pendulum, f64, f64);

pub struct PendulumPage {
    pub live: LivePendulum,
    pub recorder: PeriodRecorder,
    pub state: PendulumTrial, // the controls' values: what Defaults and a practice spec read
    pub trials: Vec<PendulumTrial>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub view: PendulumView,
    pub speed: usize,
    arrows: ArrowScale,
    pulls: ArrowScale,  // the moments' arcs, on a scale of their own
    sizes: Vec<String>, // the free-body diagram's sizes as last written
    sizes_at: f64,
    handled_at: Option<f64>,
    grip_start: f64,
    measured_at: f64,
    budget: Budget,
    theory: Option<(Pendulum, Curves)>, // the Period tab's curves, kept with the pendulum they're for
    reach: Option<(Reach, MomentView, PhaseView)>,
    energy_shown: Option<(f64, f64)>, // the Energy tab's time axis, stepped on only as the run outgrows it
    pub scrub: Option<f64>,
}

impl PendulumPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/pendulum_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<PendulumTrial> = list.iter().map(trial).collect();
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
        let mut page = Self {
            live: LivePendulum::new(Pendulum::default(), 200_000),
            recorder: PeriodRecorder::default(),
            state: PendulumTrial::default(),
            trials,
            trial_box,
            tips,
            running: false,
            view: PendulumView::default(),
            speed: 3,
            arrows: ArrowScale::new(1.0),
            pulls: ArrowScale::new(1.0),
            sizes: Vec::new(),
            sizes_at: f64::NEG_INFINITY,
            handled_at: None,
            grip_start: 0.0,
            measured_at: -1.0,
            budget: Budget::default(),
            theory: None,
            reach: None,
            energy_shown: None,
            scrub: None,
        };
        page.push_pendulum();
        page
    }

    fn tip(&self, key: &str) -> &str {
        self.tips.get(key).map_or("", String::as_str)
    }

    /// A setup: the pendulum as `t` says, the run from rest, then plucked from its angle (`apply_trial`).
    pub fn apply_trial(&mut self, t: &PendulumTrial) {
        self.state = PendulumTrial {
            name: String::new(),
            note: String::new(),
            ..t.clone()
        };
        self.recorder.clear();
        self.push_pendulum();
        self.reset_run();
        self.handled_at = None;
        if t.angle != 0.0 {
            self.live.hold(t.angle.to_radians());
            self.live.let_go();
            self.running = true;
        }
    }

    /// Back to rest at t = 0, waiting for Start; the measured periods kept.
    fn reset_run(&mut self) {
        self.live.reset();
        self.arrows.reset();
        self.pulls.reset();
        self.recorder.restart();
        self.measured_at = -1.0;
        self.scrub = None;
        self.sizes_at = f64::NEG_INFINITY;
        self.budget.forget();
        self.energy_shown = None;
        self.running = false;
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t);
        }
    }

    /// The live pendulum to the controls: a live change (its angular momentum kept).
    fn push_pendulum(&mut self) {
        let p = self.state.pendulum();
        self.live.set_pendulum(p);
        self.view.set_pendulum(p);
    }

    /// Land the whole swings made since the last look (every MEASURE_EVERY s of run).
    fn measure(&mut self) {
        let live = &self.live;
        if live.held.is_some() || live.t - self.measured_at < MEASURE_EVERY {
            return;
        }
        self.measured_at = live.t;
        let (t, theta) = live.since_change();
        self.recorder.update(&t, &theta, live.changed_at, &key(&live.pendulum));
    }

    fn check_played(&mut self) {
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
            self.live.advance((end - self.live.t).min(STEP) + 1e-12);
            self.measure();
        }
        self.check_played();
    }

    /// The largest angle of the last PEAK_SECONDS (rad), or where the hand holds it.
    fn amplitude(&self) -> f64 {
        let live = &self.live;
        if let Some(h) = live.held {
            return h.abs();
        }
        let from = live.record.window_start(PEAK_SECONDS);
        if live.record.len() <= from {
            return live.theta.abs();
        }
        live.record
            .rows
            .range(from..)
            .map(|r| r[col("theta")].abs())
            .fold(0.0, f64::max)
    }

    /// The moment curve and the phase plane's orbits over the swing's reach, redone only when the pendulum or the
    /// reach (in steps of REACH_STEP) changes.
    fn reaches(&mut self, amplitude: f64) -> (MomentView, PhaseView) {
        let p = self.live.pendulum;
        let stepped = (amplitude / REACH_STEP).ceil() * REACH_STEP;
        let moment_reach = (1.3 * stepped)
            .max(1.3 * p.leaning().abs())
            .clamp(0.2, std::f64::consts::PI);
        let drawn = (key(&p), phase_reach(&p, stepped), moment_reach);
        if self.reach.as_ref().is_none_or(|(k, _, _)| *k != drawn) {
            let m = moment_view(&p, self.live.theta, moment_reach);
            let v = phase_view(&p, &[], &[], drawn.1);
            self.reach = Some((drawn, m, v));
        }
        let (_, m, v) = self.reach.as_ref().expect("just made");
        (m.clone(), v.clone())
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let roles: HashMap<String, Color32> = [
            "force",
            "mass.0",
            "structure",
            "grey",
            "muted",
            "strong",
            "faint",
            "background",
            "energy.potential",
            "energy.dissipated",
            "energy.added",
            "energy.stored",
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
        let name = label.trim_end_matches(':').to_string();
        let r = r.labelled_by(l.id);
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.strong("Pendulum");
        let kind = self.state.kind;
        let mut changed = false;
        let tips: HashMap<&str, String> = ["kind", "mass", "length", "pivot", "spring", "gravity", "zeta"]
            .into_iter()
            .map(|k| (k, self.tip(k).to_string()))
            .collect();
        egui::Grid::new("pendulum").num_columns(2).show(ui, |ui| {
            let l = ui.label("Kind:");
            let before = self.state.kind;
            let r = egui::ComboBox::from_id_salt("kind")
                .selected_text(self.state.kind.name())
                .show_ui(ui, |ui| {
                    for k in KINDS {
                        ui.selectable_value(&mut self.state.kind, k, k.name());
                    }
                })
                .response
                .labelled_by(l.id);
            rich::tip(r, &tips["kind"]);
            changed |= self.state.kind != before;
            ui.end_row();
            let s = &mut self.state;
            changed |= Self::number(ui, "Mass m:", &mut s.mass, (0.01, 1e4), 3, " kg", &tips["mass"]);
            let length = if kind == Kind::Torsion {
                "Radius r:"
            } else {
                "Length L:"
            };
            changed |= Self::number(ui, length, &mut s.length, (0.05, 20.0), 3, " m", &tips["length"]);
            if kind == Kind::Rod {
                changed |= Self::number(
                    ui,
                    "Pivot from center:",
                    &mut s.pivot,
                    (0.001, 10.0),
                    3,
                    " m",
                    &tips["pivot"],
                );
            }
            if matches!(kind, Kind::Torsion | Kind::Inverted) {
                changed |= Self::number(
                    ui,
                    "Torsion spring:",
                    &mut s.spring,
                    (0.0, 1e5),
                    3,
                    " N·m/rad",
                    &tips["spring"],
                );
            }
            if kind != Kind::Torsion {
                changed |= Self::number(
                    ui,
                    "Gravity g:",
                    &mut s.gravity,
                    (0.0, 100.0),
                    2,
                    " m/s²",
                    &tips["gravity"],
                );
            }
            changed |= Self::number(ui, "Damping ζ:", &mut s.zeta, (0.0, 2.0), 3, "", &tips["zeta"]);
        });
        if changed {
            self.handled();
            self.push_pendulum();
        }
        rich::label(ui, &views::info(&self.live.pendulum), true);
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
                Run::StartPlacing(..) => {
                    self.running = false;
                    self.state.tab = TAB_PERIOD; // the plot the line is placed on
                }
                Run::StopPlacing => {}
            }
        }
    }

    // ------------------------------------------------------------- the center

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let live = &self.live;
        let scrubbed = self.scrub.filter(|t| *t < live.t - 1e-9);
        let (theta, omega, ghost, t) = match scrubbed {
            Some(s) => {
                let at = |c: &str| live.record.interp(col(c), s).unwrap_or(0.0);
                (at("theta"), at("omega"), at("ghost"), s)
            }
            None => (live.theta, live.omega, live.ghost, live.t),
        };
        let held = live.held.is_some() && scrubbed.is_none();
        let p = live.pendulum;
        let amplitude = self.amplitude();
        if scrubbed.is_none() {
            self.view.frame(amplitude);
        }
        self.view.theta = theta;
        let shown_ghost = if held { None } else { lp::ghost_angle(ghost) };
        let fb = views::free_body(&p, theta, omega, held, Some(&mut self.arrows), Some(&mut self.pulls), t);
        if !self.running
            || t - self.sizes_at >= TEXT_EVERY
            || self.sizes.len() != plane_body::rows(&fb).len()
            || t < self.sizes_at
        {
            self.sizes = plane_body::sizes(&fb);
            self.sizes_at = t;
        }
        // the Python's center column: the body 3 parts, the swing plot 2, the moment plot 1, the readout below
        let height = (ui.available_height() * 0.46).clamp(200.0, 420.0);
        let body_paint = PendulumPaint {
            structure: paint("structure"),
            mass: paint("mass.0"),
            grey: paint("grey"),
            faint: paint("faint"),
            strong: paint("strong"),
            background: paint("background"),
        };
        let width = ui.available_width();
        let did = ui
            .horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let did = ui
                    .allocate_ui(egui::vec2(0.5 * width, height), |ui| {
                        self.view.ui(ui, height, shown_ghost, &body_paint)
                    })
                    .inner;
                ui.add(egui::Separator::default().vertical().spacing(0.0));
                ui.allocate_ui(egui::vec2(ui.available_width(), height), |ui| {
                    plane_free_body(
                        ui,
                        height,
                        &fb,
                        &self.sizes,
                        "The moments on the pendulum",
                        MOMENTS_TIP,
                        paint,
                    )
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
            let clock = match scrubbed {
                Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(self.live.t, 4)),
                None => format!("t = {} s", number(self.live.t, 4)),
            };
            ui.label(clock);
        });
        let rest = ui.available_height() - 2.0 * ui.spacing().item_spacing.y - READOUT_PX;
        let swing_h = (rest * 2.0 / 3.0).max(110.0);
        self.swing(ui, swing_h, paint, scrubbed);
        let (m, _) = self.reaches(amplitude);
        let h = (rest - swing_h).max(80.0);
        let lin = (false, false);
        let now = Curve::point(theta.to_degrees(), p.moment(theta));
        let response = still(ui, "moment", h, "Angle θ (°)", "Moment (N·m)").show(ui, |pl| {
            pl.set_plot_bounds_x(m.x_span.0..=m.x_span.1);
            pl.line(line("", &m.tangent, paint("grey"), 1.5, lin));
            pl.line(line("", &m.moment, paint("mass.0"), 2.0, lin));
            pl.points(dots("", &now, paint("mass.0"), 5.0, true, lin));
        });
        rich::tip(response.response, MOMENT_TIP);
        rich::label(ui, &self.readout(), false);
    }

    fn hand(&mut self, did: Vec<Did>) {
        for d in did {
            match d {
                Did::Grabbed => {
                    self.scrub = None;
                    self.handled();
                    let theta = self.live.theta;
                    self.live.hold(theta);
                }
                Did::Turned(theta) => self.live.hold(theta),
                Did::LetGo => {
                    self.live.let_go();
                    self.running = true; // a pluck sets it going
                }
                Did::GripTaken(name) => self.grip_start = *Field::named(name).get(&mut self.state),
                Did::GripMoved(name, value) => {
                    let start = self.grip_start;
                    let new = match name {
                        "length" => {
                            let g = grip("length");
                            (start * value).clamp(g.low, g.high)
                        }
                        "pivot" => pivot_dragged(self.state.length, start, value),
                        _ => grip(name).dragged(start, value),
                    };
                    *Field::named(name).get(&mut self.state) = new;
                    self.handled();
                    self.push_pendulum();
                }
                Did::GripReleased => {}
            }
        }
    }

    fn swing(&mut self, ui: &mut egui::Ui, h: f32, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let live = &self.live;
        let end = live.t;
        let from = live.record.window_start(STRIP_SECONDS);
        let t: Vec<f64> = live.record.t.range(from..).copied().collect();
        let theta: Vec<f64> = live
            .record
            .column(col("theta"), from)
            .iter()
            .map(|a| a.to_degrees())
            .collect();
        let ghost: Vec<f64> = live
            .record
            .column(col("ghost"), from)
            .iter()
            .map(|a| {
                let d = a.to_degrees();
                if d.abs() > 720.0 { f64::NAN } else { d } // an unstable linearization runs away
            })
            .collect();
        let (x0, x1) = ((end - STRIP_SECONDS).max(0.0), end.max(STRIP_SECONDS));
        let marks: Vec<f64> = live
            .edits
            .iter()
            .copied()
            .filter(|m| *m > end - STRIP_SECONDS)
            .collect();
        let lin = (false, false);
        let scrub_at = scrubbed.or(self.scrub);
        let ghost = Curve::new(t.clone(), ghost);
        let whole = Curve::new(t, theta);
        let response = still(ui, "swing", h, "Time (s)", "Angle θ (°)").legend().show(ui, |p| {
            p.set_plot_bounds_x(x0..=x1);
            for piece in pieces(&ghost) {
                p.line(line("linearized (θ)", &piece, paint("grey"), 1.5, lin));
            }
            p.line(line("whole (sin θ)", &whole, paint("mass.0"), 2.0, lin));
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
        rich::tip(response.response.clone(), SWING_TIP);
        let (pointer, pressed) = response.inner;
        if pressed
            && !self.running
            && let Some(at) = pointer
            && let Some(first) = live.record.t.front()
        {
            self.scrub = Some(at.x.clamp(first.max(end - STRIP_SECONDS), end));
        }
    }

    /// The readout under the plots (`_show_readout`).
    pub fn readout(&self) -> String {
        let (live, p) = (&self.live, self.live.pendulum);
        if let Some(h) = live.held {
            return format!("Held at θ = {}°: let go to pluck it.", number(h.to_degrees(), 3));
        }
        if !p.stable() {
            let lean = p.leaning();
            return if lean != 0.0 {
                format!(
                    "Unstable upright: it falls, and with damping settles leaning at ±{}° (kₜθ = mgd sin θ). The \
                     linearized ghost just runs away.",
                    number(lean.to_degrees(), 3)
                )
            } else {
                "No restoring moment at θ = 0: nothing to oscillate about.".into()
            };
        }
        let current = self.recorder.current(&key(&p));
        if live.record.len() < 2 {
            return "Pluck it: drag the bob round and let go.".into();
        }
        let Some(last) = current.iter().max_by(|a, b| a.t.total_cmp(&b.t)) else {
            return format!(
                "Small-swing period T₀ = {} s. Timing its first swing…",
                number(p.period0(), 4)
            );
        };
        let exact = period(&key(&p), last.amplitude);
        format!(
            "The last swing, ±{}°, took {} s ({} on T₀ = {} s; undamped, exactly {} s).",
            number(last.amplitude.to_degrees(), 3),
            number(last.period, 4),
            longer(last.period, p.period0()),
            number(p.period0(), 4),
            number(exact, 4)
        )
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
            TAB_PERIOD => self.period_tab(ui, paint),
            TAB_PHASE => self.phase_tab(ui, paint),
            TAB_ENERGY => self.energy_tab(ui, paint),
            _ => {
                rich::label(
                    ui,
                    "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run bar, or F1.</p>",
                    false,
                );
            }
        }
    }

    /// The theory's curves, worked out once a pendulum (180 quadratures).
    fn theory_curves(&mut self, p: &Pendulum) -> (Vec<f64>, Vec<f64>) {
        let k = key(p);
        if self.theory.as_ref().is_none_or(|(at, _)| *at != k) {
            let curves = if p.stable() {
                views::theory(&k)
            } else {
                (Vec::new(), Vec::new())
            };
            self.theory = Some((k, curves));
        }
        self.theory.as_ref().expect("just made").1.clone()
    }

    fn period_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        ui.horizontal_wrapped(|ui| {
            let r = ui.checkbox(&mut self.state.theory, "Show the theory");
            rich::tip(r, self.tips.get("theory").map_or("", String::as_str));
            if ui
                .button("Clear points")
                .on_hover_text("Forget the measured periods.")
                .clicked()
            {
                self.recorder.clear();
            }
        });
        let p = self.live.pendulum;
        let k = key(&p);
        let curves = self.theory_curves(&p);
        let v = period_view(
            &p,
            &self.recorder.current(&k),
            &self.recorder.earlier(&k),
            self.state.theory,
            &curves,
        );
        let placing = self.trial_box.placing.and_then(|_| self.placement_span());
        let guessed = self.trial_box.guessed;
        let lin = (false, false);
        let h = (ui.available_height() - 60.0).max(200.0);
        let response = still(ui, "period", h, "Amplitude (°)", "Period (s)")
            .legend_top_left()
            .show(ui, |pl| {
                pl.set_plot_bounds_x(v.x_span.0..=v.x_span.1);
                if let Some((lo, hi)) = placing {
                    pl.set_plot_bounds_y(lo..=hi); // the points hidden while the reader guesses
                } else {
                    pl.set_plot_bounds_y(v.y_span.0..=v.y_span.1);
                    let dotted = |c: &Curve| {
                        line("small swing T₀", c, paint("grey"), 1.0, lin)
                            .style(egui_plot::LineStyle::Dotted { spacing: 3.0 })
                    };
                    pl.line(dotted(&v.linear));
                    for piece in pieces(&v.duffing) {
                        pl.line(dashed("Duffing: 1st harmonic", &piece, paint("force"), 1.5, lin));
                    }
                    for piece in pieces(&v.exact) {
                        pl.line(line("exact", &piece, paint("strong"), 1.5, lin));
                    }
                    pl.points(dots("", &v.earlier, paint("grey"), 3.0, false, lin));
                    pl.points(dots("measured", &v.points, paint("mass.0"), 4.0, true, lin));
                }
                if let Some(g) = self.trial_box.placing.or(guessed) {
                    pl.hline(
                        HLine::new("your guess", g)
                            .color(paint("strong"))
                            .width(2.0)
                            .style(egui_plot::LineStyle::Dashed { length: 6.0 }),
                    );
                }
                (
                    pl.pointer_coordinate(),
                    pl.response().dragged() || pl.response().clicked(),
                )
            });
        rich::tip(response.response.clone(), PERIOD_TIP);
        let (pointer, pressed) = response.inner;
        if pressed
            && self.trial_box.placing.is_some()
            && let Some(at) = pointer
        {
            let (lo, hi) = placing.unwrap_or((0.0, 1.0));
            self.trial_box.placing = Some(at.y.clamp(lo, hi));
        }
        rich::label(ui, &v.note, true);
    }

    fn placement_span(&self) -> Option<(f64, f64)> {
        let i = self.trial_box.asking?;
        match &self.trial_box.asks[i] {
            Some(Ask::Placement { span, .. }) => Some(*span),
            _ => None,
        }
    }

    fn phase_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let amplitude = self.amplitude();
        let (_, orbits) = self.reaches(amplitude);
        let live = &self.live;
        let p = live.pendulum;
        let period0 = if p.stable() { p.period0() } else { 2.0 };
        let from = live.record.window_start(TRAIL_PERIODS * period0);
        let (th, om): (Vec<f64>, Vec<f64>) = live
            .record
            .t
            .range(from..)
            .zip(live.record.rows.range(from..))
            .filter(|(t, _)| **t >= live.changed_at) // the path since the last change, not across it
            .map(|(_, r)| (r[col("theta")].to_degrees(), r[col("omega")].to_degrees()))
            .unzip();
        let scrubbed = self.scrub.filter(|t| *t < live.t - 1e-9);
        let (theta, omega) = match scrubbed {
            Some(s) => (
                live.record.interp(col("theta"), s).unwrap_or(0.0),
                live.record.interp(col("omega"), s).unwrap_or(0.0),
            ),
            None => (live.theta, live.omega),
        };
        let lin = (false, false);
        let h = (ui.available_height() - 60.0).max(200.0);
        let pad = 0.02 * (orbits.x_span.1 - orbits.x_span.0);
        let path = Curve::new(th, om);
        let now = Curve::point(theta.to_degrees(), omega.to_degrees());
        let response = still(ui, "phase", h, "θ (°)", "θ̇ (°/s)").show(ui, |pl| {
            pl.set_plot_bounds_x((orbits.x_span.0 - pad)..=(orbits.x_span.1 + pad));
            for piece in pieces(&orbits.orbits) {
                pl.line(line("", &piece, paint("faint"), 1.0, lin));
            }
            pl.line(line("", &orbits.separatrix, paint("strong"), 2.0, lin));
            pl.line(line("", &path, paint("mass.0"), 2.0, lin));
            pl.points(dots("", &now, paint("mass.0"), 5.0, true, lin));
        });
        rich::tip(response.response, PHASE_TIP);
        rich::label(ui, &orbits.note, true);
    }

    fn energy_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let r = &self.live.record;
        let from = r.window_start(ENERGY_SECONDS);
        let t: Vec<f64> = r.t.range(from..).copied().collect();
        let rows: Vec<[f64; lp::N_COLUMNS]> = r.rows.range(from..).copied().collect();
        let e = lp::energy_view(&t, &rows);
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
        let h = (ui.available_height() - 140.0).max(200.0);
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
        });
        rich::tip(response.response, ENERGY_TIP);
        let Some(e) = e else {
            ui.label("Pluck the pendulum to see where the energy goes.");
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
}

impl Default for PendulumPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for PendulumPage {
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
        self.apply_trial(&PendulumTrial::default());
        self.trial_box.unpick();
    }

    fn can_pluck(&self) -> bool {
        true
    }

    fn pluck_hold(&mut self) {
        self.hand(vec![Did::Grabbed, Did::Turned(PLUCK_RAD)]);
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
        self.state.tab = i.min(TABS.len() - 1);
    }

    fn practice_state(&self) -> Option<&dyn std::any::Any> {
        Some(&self.state)
    }

    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<PendulumTrial>()
            .expect("Pendulums' setup is its state");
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
        self.measure();
        self.check_played();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        present::left("pendulum controls")
            .resizable(true)
            .default_size(250.0)
            .size_range(220.0..=380.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("pendulum tabs")
            .resizable(true)
            .default_size(430.0)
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
