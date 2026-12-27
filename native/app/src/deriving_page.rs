//! Deriving the equations, ported (#689 item 14, port step 3): two systems derived two ways, each running live, as
//! `gui/deriving.py` is. The disc rolling without slipping on a block that slides on the floor
//! (`vib_models::live_disc_block`: stepped exactly, its floor's friction sticking and slipping) and the double
//! pendulum (`live_double_pendulum`: the whole equations with the linear ghost and a twin beside them), picked by
//! *System*. What each panel shows is `vib_models::deriving_views`' (golden-checked against the Python); this binds
//! the controls to the state (`DerivingTrial`) and draws.
//!
//! Left: the system's boxes, then the Things to try (`native/data/deriving_page.json`, the Python's). Center: the
//! system drawn (`deriving_drawn`: pluck it, or drag its grips) with each body cut free beside it (`plane_body`: the
//! block and the disc, the contact force Fₜ on both; or each bob at its rods), the run's speed and clock, the
//! coordinates against time with each change marked, and a readout. Right: Equations (Lagrange's derivation with the
//! system's numbers, its matrices drawn), Two ways (the free-body diagrams' derivation, and the force of constraint
//! they had to find, from the run), Energy and Theory, which points to the notes.
//!
//! Working on it: `tests/deriving_page.rs` runs it headless (both systems plucked and gripped, a change keeping the
//! momenta, the constraint forces, every control named).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Align2, Color32, FontId, Sense, Stroke, pos2, vec2};
use egui_plot::VLine;
use serde_json::Value;
use vib_models::deriving_trials::{
    DISC, DerivingTrial, PENDULUM, SYSTEMS, TAB_ENERGY, TAB_EQUATIONS, TAB_TWO_WAYS, wrapped_degrees,
};
use vib_models::deriving_views::{
    self as views, CONSTRAINT_SECONDS, ConstraintView, block_body, bob_bodies, contact_view, disc_body, grip, num,
    pulls_view,
};
use vib_models::disc_block::{COORDINATES, Coordinates, M2, SHAPES, Shape};
use vib_models::double_pendulum::{ANGLES, Angles, damping, matrices};
use vib_models::free_body::{ArrowScale, FreeBody};
use vib_models::live_disc_block::{self as ldb, LiveDiscBlock};
use vib_models::live_double_pendulum::{self as ldp, LiveDoublePendulum};
use vib_models::live_run::EnergyView;
use vib_models::plot::Curve;
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, fmt, fmt_with, number};

use crate::data::ThemeData;
use crate::deriving_drawn::{DerivingPaint, Did, DiscBlockView, DoublePendulumView};
use crate::look::{TEXT_PX, color};
use crate::page::Page;
use crate::plane_body::{self, plane_free_body};
use crate::plots::{self, line, still};
use crate::present;
use crate::rich;
use crate::sdof_page::speed_text;
use crate::trials::{Run, TrialBox};

/// How far P slides the block (m), or turns the bobs: 10°.
const PLUCK_M: f64 = 0.02;
const PLUCK_RAD: f64 = 10.0 * std::f64::consts::PI / 180.0;

pub(crate) const DATA: &str = include_str!("../../data/deriving_page.json");
pub const TABS: [&str; 4] = ["Equations", "Two ways", "Energy", "Theory"];
pub use crate::sdof_page::SPEEDS; // the Python's `live_parts.SPEEDS`, shared
pub const STRIP_SECONDS: f64 = 10.0; // the time plot's window
const STEP: f64 = 0.1; // s: a test's step's slice (the page's `STEP`)
const TEXT_EVERY: f64 = 0.2; // s between rewrites of the free-body diagrams' sizes
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const ENERGY_SECONDS: f64 = 60.0; // the Energy tab's window
const T_HEADROOM: f64 = 1.25; // the Energy tab's time axis runs this far past now, as the Python's
const SHRINK: f64 = 0.5; // a span shrunk below this share of the shown one is fitted again (`SteadyRange.SHRINK`)
/// The readout under the plot: three lines at the panel's width.
const READOUT_PX: f32 = 52.0;

const TIME_TIP: &str = "<p>The coordinates as it runs, the last 10 s. The disc on the block: the block's x and the \
disc's travel along it, s. The double pendulum: each rod's angle, θ₁ and θ₂, with the linear model's from the same \
release in gray. A dashed line marks a change: the motion carries on through it. Paused, drag the line at the end \
back to see it then.</p>";
const FORCES_TIP: &str = "<p>Each body's forces now, its symbol and size a row each, cut apart as a free-body diagram \
cuts them: for the disc on the block, the block's (top) and the disc's (bottom), the contact force F<sub>t</sub> on \
both, equal and opposite, which the free-body diagrams must solve for and Lagrange's equations never need; the disc's \
spin, F<sub>t</sub>'s moment Jθ̈, as an arc. For the double pendulum, each bob cut free at its rods, as it is now: its \
weight straight down and each rod's pull along the rod. Each body is drawn as it is, each force from where it acts; \
the dashed arrow is their sum, the mass times its acceleration (a bob's has a part toward the pivot as it swings \
round).</p>";
const CONSTRAINT_TIP: &str = "<p>The force of constraint the free-body diagrams had to find and Lagrange's equations \
never needed, worked out from the run: the contact force rolling takes at the disc's foot, or the rods' pulls.</p>";
const ENERGY_TIP: &str = "<p>Where the energy went: what your hand put in (a pluck), what the dampers and the floor's \
friction took out (friction only while the block slides), what each change did, and what's stored now. Put in, less \
taken out, with the changes, is what's stored, at every instant.</p>";
const TRIALS_TIP: &str = "<p>Setups to come back to, each showing one idea from the notes. Once you've handled \
the system, some ask you to predict what you'll see first.</p>";

/// A trial from the exported JSON (`core/plain.py`'s form of `DerivingTrial`).
pub fn trial(v: &Value) -> DerivingTrial {
    let d = DerivingTrial::default();
    let f = |k: &str, dv: f64| v[k].as_f64().unwrap_or(dv);
    let u = |k: &str, dv: usize| v[k].as_u64().map_or(dv, |n| n as usize);
    DerivingTrial {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        system: u("system", d.system),
        block: f("block", d.block),
        disc: f("disc", d.disc),
        radius: f("radius", d.radius),
        shape: v["shape"].as_str().and_then(Shape::from_name).unwrap_or(d.shape),
        k1: f("k1", d.k1),
        c1: f("c1", d.c1),
        k2: f("k2", d.k2),
        c2: f("c2", d.c2),
        friction: f("friction", d.friction),
        coordinates: v["coordinates"]
            .as_str()
            .and_then(Coordinates::from_name)
            .unwrap_or(d.coordinates),
        upper: f("upper", d.upper),
        lower: f("lower", d.lower),
        upper_length: f("upper_length", d.upper_length),
        lower_length: f("lower_length", d.lower_length),
        damping: f("damping", d.damping),
        gravity: f("gravity", d.gravity),
        angles: v["angles"].as_str().and_then(Angles::from_name).unwrap_or(d.angles),
        pull1: f("pull1", d.pull1),
        pull2: f("pull2", d.pull2),
        tab: u("tab", d.tab),
    }
}

/// A grip's field in the state.
fn field<'a>(t: &'a mut DerivingTrial, name: &str) -> &'a mut f64 {
    match name {
        "block" => &mut t.block,
        "disc" => &mut t.disc,
        "radius" => &mut t.radius,
        "k1" => &mut t.k1,
        "c1" => &mut t.c1,
        "k2" => &mut t.k2,
        "c2" => &mut t.c2,
        "upper" => &mut t.upper,
        "lower" => &mut t.lower,
        "upper_length" => &mut t.upper_length,
        _ => &mut t.lower_length,
    }
}

/// A derivation's text either side of its matrices (the one table in it), which the page draws itself.
fn split(html: &str) -> (&str, &str) {
    match (html.find("<table>"), html.rfind("</table>")) {
        (Some(a), Some(b)) if b > a => (&html[..a], &html[b + "</table>".len()..]),
        _ => (html, ""),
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

/// What the center shows of the run: now, or a moment scrubbed back to.
struct Shown {
    t: f64,
    z: [f64; 4],
    floor: f64,
    stuck: bool,
    ghost: Option<(f64, f64)>,
    twin: Option<(f64, f64)>,
    held: bool,
}

pub struct DerivingPage {
    pub disc_live: LiveDiscBlock,
    pub pendulum_live: LiveDoublePendulum,
    pub state: DerivingTrial, // the controls' values: what Defaults and a practice spec read
    pub trials: Vec<DerivingTrial>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub disc_view: DiscBlockView,
    pub pendulum_view: DoublePendulumView,
    pub speed: usize,
    scales: [ArrowScale; 2],
    aside: ArrowScale,
    sizes: [Vec<String>; 2], // the free-body diagrams' sizes as last written
    sizes_at: f64,
    handled_at: Option<f64>,
    grip_start: f64,
    budget: Budget,
    energy_shown: Option<(f64, f64)>, // the Energy tab's time axis, stepped on only as the run outgrows it
    pub scrub: Option<f64>,
}

impl DerivingPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/deriving_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<DerivingTrial> = list.iter().map(trial).collect();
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
        let state = DerivingTrial::default();
        let mut page = Self {
            disc_live: LiveDiscBlock::new(state.disc_block(), ldb::CAPACITY),
            pendulum_live: LiveDoublePendulum::new(state.double_pendulum(), ldp::CAPACITY),
            state,
            trials,
            trial_box,
            tips,
            running: false,
            disc_view: DiscBlockView::default(),
            pendulum_view: DoublePendulumView::default(),
            speed: 3,
            scales: [ArrowScale::new(1.0), ArrowScale::new(1.0)],
            aside: ArrowScale::new(1.0),
            sizes: [Vec::new(), Vec::new()],
            sizes_at: f64::NEG_INFINITY,
            handled_at: None,
            grip_start: 0.0,
            budget: Budget::default(),
            energy_shown: None,
            scrub: None,
        };
        page.push();
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    pub fn is_disc(&self) -> bool {
        self.state.system == DISC
    }

    /// The run's clock, the system showing's.
    pub fn t(&self) -> f64 {
        if self.is_disc() {
            self.disc_live.t()
        } else {
            self.pendulum_live.t
        }
    }

    fn held(&self) -> bool {
        if self.is_disc() {
            self.disc_live.held.is_some()
        } else {
            self.pendulum_live.held.is_some()
        }
    }

    fn record_len(&self) -> usize {
        if self.is_disc() {
            self.disc_live.record.len()
        } else {
            self.pendulum_live.record.len()
        }
    }

    fn edits(&self) -> &[f64] {
        if self.is_disc() {
            &self.disc_live.edits
        } else {
            &self.pendulum_live.edits
        }
    }

    /// A setup: the system as `t` says, from rest, then pulled to (pull1, pull2) and let go (`apply_trial`).
    pub fn apply_trial(&mut self, t: &DerivingTrial) {
        self.state = DerivingTrial {
            name: String::new(),
            note: String::new(),
            ..t.clone()
        };
        self.apply_system();
        self.reset_run();
        self.handled_at = None;
        if t.plucked() {
            if t.system == DISC {
                self.disc_live.hold(t.pull1 / 1000.0, t.pull2 / 1000.0);
                self.disc_live.let_go();
            } else {
                self.pendulum_live.hold(t.pull1.to_radians(), t.pull2.to_radians());
                self.pendulum_live.let_go();
            }
            self.running = true;
        }
    }

    /// The system picked shown, at rest (`_apply_system`).
    fn apply_system(&mut self) {
        self.push();
        if self.is_disc() {
            self.disc_live.reset();
        } else {
            self.pendulum_live.reset();
        }
        self.reset_scales();
    }

    fn reset_scales(&mut self) {
        for s in &mut self.scales {
            s.reset();
        }
        self.aside.reset();
        self.sizes_at = f64::NEG_INFINITY;
    }

    /// Back to rest at t = 0, waiting for Start.
    fn reset_run(&mut self) {
        if self.is_disc() {
            self.disc_live.reset();
        } else {
            self.pendulum_live.reset();
        }
        self.reset_scales();
        self.scrub = None;
        self.budget.forget();
        self.energy_shown = None;
        self.running = false;
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.t());
        }
    }

    /// The live system to the controls: a live change (its momenta kept).
    fn push(&mut self) {
        if self.is_disc() {
            let p = self.state.disc_block();
            self.disc_live.set_system(p);
            self.disc_view.set_system(p);
        } else {
            let q = self.state.double_pendulum();
            self.pendulum_live.set_pendulum(q);
            self.pendulum_view.set_pendulum(q);
        }
    }

    fn check_played(&mut self) {
        if let Some(at) = self.handled_at
            && self.t() - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    fn advance(&mut self, duration: f64) {
        if self.is_disc() {
            self.disc_live.advance(duration);
        } else {
            self.pendulum_live.advance(duration);
        }
    }

    /// Run on by `duration` s of simulated time at once (tests and the parity check), in the Python's slices.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.t() + duration;
        while self.t() < end - 1e-9 && !self.held() {
            self.advance((end - self.t()).min(STEP) + 1e-12);
        }
        self.check_played();
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let roles: HashMap<String, Color32> = [
            "force",
            "mass.0",
            "mass.1",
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
            "energy.friction",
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

    fn combo<T: Copy + PartialEq>(
        ui: &mut egui::Ui,
        id: &str,
        label: &str,
        value: &mut T,
        choices: &[T],
        text: impl Fn(T) -> &'static str,
        tip: &str,
    ) -> bool {
        let l = ui.label(label);
        let before = *value;
        let r = egui::ComboBox::from_id_salt(id)
            .selected_text(text(*value))
            .show_ui(ui, |ui| {
                for c in choices {
                    ui.selectable_value(value, *c, text(*c));
                }
            })
            .response
            .labelled_by(l.id);
        rich::tip(r, tip);
        ui.end_row();
        *value != before
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let tips: HashMap<&str, String> = [
            "system",
            "block",
            "disc",
            "radius",
            "shape",
            "k1",
            "c1",
            "k2",
            "c2",
            "friction",
            "upper",
            "lower",
            "upper_length",
            "lower_length",
            "damping",
            "gravity",
        ]
        .into_iter()
        .map(|k| (k, self.tip(k)))
        .collect();
        ui.strong("System");
        let mut system = self.state.system;
        let picked = egui::Grid::new("system")
            .num_columns(2)
            .show(ui, |ui| {
                Self::combo(
                    ui,
                    "system",
                    "System:",
                    &mut system,
                    &[DISC, PENDULUM],
                    |s| SYSTEMS[s],
                    &tips["system"],
                )
            })
            .inner;
        if picked {
            self.state.system = system;
            self.handled();
            self.apply_system();
        }
        ui.separator();
        let mut changed = false;
        if self.is_disc() {
            ui.strong("The disc and the block");
            egui::Grid::new("disc").num_columns(2).show(ui, |ui| {
                let s = &mut self.state;
                changed |= Self::number(ui, "Block m₁:", &mut s.block, (0.05, 100.0), 3, " kg", &tips["block"]);
                changed |= Self::number(ui, "Disc m₂:", &mut s.disc, (0.05, 100.0), 3, " kg", &tips["disc"]);
                changed |= Self::combo(
                    ui,
                    "shape",
                    "Rolling:",
                    &mut s.shape,
                    &SHAPES,
                    Shape::label,
                    &tips["shape"],
                );
                changed |= Self::number(ui, "Radius r:", &mut s.radius, (0.02, 0.4), 3, " m", &tips["radius"]);
                changed |= Self::number(ui, "Wall spring k₁:", &mut s.k1, (1.0, 1e5), 4, " N/m", &tips["k1"]);
                changed |= Self::number(
                    ui,
                    "Wall damper c₁:",
                    &mut s.c1,
                    (0.0, 1000.0),
                    3,
                    " N·s/m",
                    &tips["c1"],
                );
                changed |= Self::number(ui, "Axle spring k₂:", &mut s.k2, (1.0, 1e5), 4, " N/m", &tips["k2"]);
                changed |= Self::number(
                    ui,
                    "Axle damper c₂:",
                    &mut s.c2,
                    (0.0, 1000.0),
                    3,
                    " N·s/m",
                    &tips["c2"],
                );
                changed |= Self::number(
                    ui,
                    "Floor friction μ:",
                    &mut s.friction,
                    (0.0, 1.0),
                    3,
                    "",
                    &tips["friction"],
                );
            });
            rich::label(ui, &views::disc_info(&self.disc_live.system), true);
        } else {
            ui.strong("The double pendulum");
            egui::Grid::new("pendulum").num_columns(2).show(ui, |ui| {
                let s = &mut self.state;
                changed |= Self::number(
                    ui,
                    "Upper bob m₁:",
                    &mut s.upper,
                    (0.05, 100.0),
                    3,
                    " kg",
                    &tips["upper"],
                );
                changed |= Self::number(
                    ui,
                    "Lower bob m₂:",
                    &mut s.lower,
                    (0.05, 100.0),
                    3,
                    " kg",
                    &tips["lower"],
                );
                changed |= Self::number(
                    ui,
                    "Upper rod L₁:",
                    &mut s.upper_length,
                    (0.1, 2.0),
                    3,
                    " m",
                    &tips["upper_length"],
                );
                changed |= Self::number(
                    ui,
                    "Lower rod L₂:",
                    &mut s.lower_length,
                    (0.1, 2.0),
                    3,
                    " m",
                    &tips["lower_length"],
                );
                changed |= Self::number(
                    ui,
                    "Joint damping c:",
                    &mut s.damping,
                    (0.0, 10.0),
                    3,
                    " N·m·s/rad",
                    &tips["damping"],
                );
                changed |= Self::number(
                    ui,
                    "Gravity g:",
                    &mut s.gravity,
                    (0.0, 100.0),
                    2,
                    " m/s²",
                    &tips["gravity"],
                );
            });
            rich::label(ui, &views::pendulum_info(&self.pendulum_live.pendulum), true);
        }
        if changed {
            self.handled();
            self.push();
        }
        ui.separator();
        let runs = self.trial_box.ui(ui, TRIALS_TIP);
        self.act(runs);
    }

    /// What picking a trial asks of the page.
    fn act(&mut self, runs: Vec<Run>) {
        for run in runs {
            if let Run::Trial(i) = run {
                let t = self.trials[i].clone();
                self.apply_trial(&t);
            }
        }
    }

    // ------------------------------------------------------------- the center

    /// The run as the center shows it: now, or at the moment scrubbed back to (its nearest sample, `_on_scrubbed`).
    fn shown(&self) -> Shown {
        let scrubbed = self.scrub.filter(|t| *t < self.t() - 1e-9);
        if self.is_disc() {
            let live = &self.disc_live;
            if let Some(s) = scrubbed
                && !live.record.is_empty()
            {
                let i = live.record.t.partition_point(|t| *t < s).min(live.record.len() - 1);
                let r = live.record.rows[i];
                let c = ldb::col;
                return Shown {
                    t: s,
                    z: [r[c("x")], r[c("s")], r[c("v")], r[c("w")]],
                    floor: r[c("floor")],
                    stuck: r[c("stuck")] > 0.0,
                    ghost: None,
                    twin: None,
                    held: false,
                };
            }
            Shown {
                t: live.t(),
                z: live.z(),
                floor: live.floor_force(),
                stuck: live.stuck(),
                ghost: None,
                twin: None,
                held: live.held.is_some(),
            }
        } else {
            let live = &self.pendulum_live;
            if let Some(s) = scrubbed
                && !live.record.is_empty()
            {
                let i = live.record.t.partition_point(|t| *t < s).min(live.record.len() - 1);
                let r = live.record.rows[i];
                let c = ldp::col;
                return Shown {
                    t: s,
                    z: [r[c("th1")], r[c("th2")], r[c("w1")], r[c("w2")]],
                    floor: 0.0,
                    stuck: false,
                    ghost: Some((r[c("ghost1")], r[c("ghost2")])),
                    twin: Some((r[c("twin1")], r[c("twin2")])),
                    held: false,
                };
            }
            let held = live.held.is_some();
            Shown {
                t: live.t,
                z: live.z,
                floor: 0.0,
                stuck: false,
                ghost: (!held).then_some((live.ghost[0], live.ghost[1])),
                twin: (!held).then_some((live.twin[0], live.twin[1])),
                held,
            }
        }
    }

    /// Each body cut free, as it is at `shown`.
    fn bodies(&mut self, shown: &Shown) -> (FreeBody, FreeBody) {
        let disc = self.is_disc();
        let [s0, s1] = &mut self.scales;
        if disc {
            let p = self.disc_live.system;
            (
                block_body(&p, &shown.z, shown.floor, shown.stuck, shown.held, Some(s0), shown.t),
                disc_body(
                    &p,
                    &shown.z,
                    shown.floor,
                    shown.stuck,
                    shown.held,
                    Some(s1),
                    Some(&mut self.aside),
                    shown.t,
                ),
            )
        } else {
            bob_bodies(
                &self.pendulum_live.pendulum,
                &shown.z,
                shown.held,
                Some((s0, s1)),
                shown.t,
            )
        }
    }

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let shown = self.shown();
        let scrubbed = self.scrub.filter(|t| *t < self.t() - 1e-9);
        let (first, second) = self.bodies(&shown);
        let t = shown.t;
        if !self.running
            || t - self.sizes_at >= TEXT_EVERY
            || t < self.sizes_at
            || self.sizes[0].len() != plane_body::rows(&first).len()
            || self.sizes[1].len() != plane_body::rows(&second).len()
        {
            self.sizes = [plane_body::sizes(&first), plane_body::sizes(&second)];
            self.sizes_at = t;
        }
        let height = (ui.available_height() * 0.5).clamp(220.0, 460.0);
        let body_paint = DerivingPaint {
            structure: paint("structure"),
            mass: [paint("mass.0"), paint("mass.1")],
            grey: paint("grey"),
            faint: paint("faint"),
            strong: paint("strong"),
            muted: paint("muted"),
            background: paint("background"),
            friction: paint("energy.friction"),
        };
        let titles = if self.is_disc() {
            ["On the block", "On the disc"]
        } else {
            ["On bob 1", "On bob 2"]
        };
        let disc = self.is_disc();
        if disc {
            self.disc_view.x = shown.z[0];
            self.disc_view.s = shown.z[1];
            self.disc_view.stuck = shown.stuck;
        } else {
            self.pendulum_view.angles = (shown.z[0], shown.z[1]);
            self.pendulum_view.ghost = shown.ghost;
            self.pendulum_view.twin = shown.twin;
        }
        let width = ui.available_width();
        let sizes = self.sizes.clone();
        let did = ui
            .horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let did = ui
                    .allocate_ui(egui::vec2(0.5 * width, height), |ui| {
                        if disc {
                            self.disc_view.ui(ui, height, &body_paint)
                        } else {
                            self.pendulum_view.ui(ui, height, &body_paint)
                        }
                    })
                    .inner;
                ui.add(egui::Separator::default().vertical().spacing(0.0));
                ui.allocate_ui(egui::vec2(ui.available_width(), height), |ui| {
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 2.0;
                        let each = 0.5 * height - TEXT_PX - 6.0;
                        let names = ["The forces on the first body", "The forces on the second body"];
                        for (i, body) in [&first, &second].into_iter().enumerate() {
                            ui.weak(titles[i]);
                            plane_free_body(ui, each, body, &sizes[i], names[i], FORCES_TIP, paint);
                        }
                    });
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
                Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(self.t(), 4)),
                None => format!("t = {} s", number(self.t(), 4)),
            };
            ui.label(clock);
        });
        let h = (ui.available_height() - READOUT_PX - 2.0 * ui.spacing().item_spacing.y).max(110.0);
        self.time_plot(ui, h, paint, scrubbed);
        rich::label(ui, &self.readout(), false);
    }

    fn hand(&mut self, did: Vec<Did>) {
        for d in did {
            match d {
                Did::Grabbed => {
                    self.scrub = None;
                    self.handled();
                    if self.is_disc() {
                        let (x, s) = (self.disc_live.x(), self.disc_live.s());
                        self.disc_live.hold(x, s);
                    } else {
                        let z = self.pendulum_live.z;
                        self.pendulum_live.hold(z[0], z[1]);
                    }
                }
                Did::Pulled(x, s) => self.disc_live.hold(x, s),
                Did::Turned(th1, th2) => self.pendulum_live.hold(th1, th2),
                Did::LetGo => {
                    if self.is_disc() {
                        self.disc_live.let_go();
                    } else {
                        self.pendulum_live.let_go();
                    }
                    self.running = true; // a pluck sets it going
                }
                Did::GripTaken(name) => self.grip_start = *field(&mut self.state, name),
                Did::GripMoved(name, value) => {
                    let start = self.grip_start;
                    let g = grip(name);
                    let new = if matches!(name, "radius" | "upper_length" | "lower_length") {
                        (start * value).clamp(g.low, g.high)
                    } else {
                        g.dragged(start, value)
                    };
                    *field(&mut self.state, name) = new;
                    self.handled();
                    self.push();
                }
                Did::GripReleased => {}
            }
        }
    }

    fn time_plot(&mut self, ui: &mut egui::Ui, h: f32, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let end = self.t();
        let lin = (false, false);
        let (curves, ghosts, unit): ([Curve; 2], Vec<Curve>, &str) = if self.is_disc() {
            let r = &self.disc_live.record;
            let from = r.window_start(STRIP_SECONDS);
            let t: Vec<f64> = r.t.range(from..).copied().collect();
            let mm = |c: &str| r.column(ldb::col(c), from).iter().map(|v| 1000.0 * v).collect();
            (
                [Curve::new(t.clone(), mm("x")), Curve::new(t, mm("s"))],
                Vec::new(),
                "mm",
            )
        } else {
            let r = &self.pendulum_live.record;
            let from = r.window_start(STRIP_SECONDS);
            let t: Vec<f64> = r.t.range(from..).copied().collect();
            let deg = |c: &str| {
                r.column(ldp::col(c), from)
                    .iter()
                    .map(|v| v.to_degrees())
                    .collect::<Vec<_>>()
            };
            let ghost = |c: &str| {
                let g: Vec<f64> = deg(c)
                    .into_iter()
                    .map(|d| if d.abs() > 720.0 { f64::NAN } else { d })
                    .collect();
                Curve::new(t.clone(), g)
            };
            let ghosts = [ghost("ghost1"), ghost("ghost2")].iter().flat_map(pieces).collect();
            (
                [Curve::new(t.clone(), deg("th1")), Curve::new(t, deg("th2"))],
                ghosts,
                "°",
            )
        };
        let names = if self.is_disc() {
            ["x (block)", "s (disc on it)"]
        } else {
            ["θ₁", "θ₂"]
        };
        let (x0, x1) = ((end - STRIP_SECONDS).max(0.0), end.max(STRIP_SECONDS));
        let marks: Vec<f64> = self
            .edits()
            .iter()
            .copied()
            .filter(|m| *m > end - STRIP_SECONDS)
            .collect();
        let scrub_at = scrubbed.or(self.scrub);
        let y = format!("Coordinates ({unit})");
        let response = still(ui, "coordinates", h, "Time (s)", &y).legend().show(ui, |p| {
            p.set_plot_bounds_x(x0..=x1);
            for g in &ghosts {
                p.line(line("", g, paint("grey"), 1.0, lin));
            }
            p.line(line(names[0], &curves[0], paint("mass.0"), 1.5, lin));
            p.line(line(names[1], &curves[1], paint("mass.1"), 1.5, lin));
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
        rich::tip(response.response.clone(), TIME_TIP);
        let (pointer, pressed) = response.inner;
        let first = if self.is_disc() {
            self.disc_live.record.t.front().copied()
        } else {
            self.pendulum_live.record.t.front().copied()
        };
        if pressed
            && !self.running
            && let Some(at) = pointer
            && let Some(first) = first
        {
            self.scrub = Some(at.x.clamp(first.max(end - STRIP_SECONDS), end));
        }
    }

    /// The readout under the plot (`_show_readout`).
    pub fn readout(&self) -> String {
        if self.is_disc() {
            let live = &self.disc_live;
            let p = &live.system;
            if live.held.is_some() {
                return format!(
                    "Held: the block at x = {}, the disc at s = {} on it. Let go to pluck it.",
                    fmt(live.x(), "m"),
                    fmt(live.s(), "m")
                );
            }
            if live.record.len() < 2 {
                return "Pluck it: drag the block or the disc along and let go.".into();
            }
            let floor = live.floor_force();
            let state = if p.sliding() > 0.0 && live.stuck() {
                format!(
                    "The floor holds the block with {} of the {} it can.",
                    fmt(floor.abs(), "N"),
                    fmt(p.sliding(), "N")
                )
            } else if p.sliding() > 0.0 {
                format!(
                    "The block slides: the floor's friction is {} against it.",
                    fmt(p.sliding(), "N")
                )
            } else {
                "No friction: the motion is linear.".into()
            };
            return format!(
                "x = {}, s = {}, the disc turned {}°. {state} Rolling takes Fₜ = {} at the disc's foot.",
                fmt(live.x(), "m"),
                fmt(live.s(), "m"),
                number(live.angle().to_degrees(), 3),
                fmt(live.contact(), "N")
            );
        }
        let pl = &self.pendulum_live;
        let z = pl.z;
        if pl.held.is_some() {
            return format!(
                "Held at θ₁ = {}°, θ₂ = {}°: let go to pluck it.",
                number(wrapped_degrees(z[0]), 3),
                number(wrapped_degrees(z[1]), 3)
            );
        }
        if pl.record.len() < 2 {
            return "Pluck it: drag a bob round and let go.".into();
        }
        format!(
            "θ₁ = {}°, θ₂ = {}°. The twin, let go a millionth of a radian further over, is {} rad away.",
            number(wrapped_degrees(z[0]), 3),
            number(wrapped_degrees(z[1]), 3),
            number(pl.apart(), 3)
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
            TAB_EQUATIONS => self.equations_tab(ui),
            TAB_TWO_WAYS => self.two_ways_tab(ui, paint),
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

    /// The matrices the derivation shows, in its order.
    fn matrices(&self) -> Vec<(&'static str, M2)> {
        if self.is_disc() {
            let (m, c, k) = self.disc_live.system.matrices(self.state.coordinates);
            vec![("M", m), ("K", k), ("C", c)]
        } else {
            let p = &self.pendulum_live.pendulum;
            let lin = matrices(p, self.state.angles);
            let c = damping(p, self.state.angles);
            let mut out = vec![("M", lin.m), ("K", lin.k)];
            if c.iter().flatten().any(|v| *v != 0.0) {
                out.push(("C", c));
            }
            out
        }
    }

    fn equations_tab(&mut self, ui: &mut egui::Ui) {
        let tip_c = self.tip("coordinates");
        let tip_a = self.tip("angles");
        egui::Grid::new("coordinates").num_columns(2).show(ui, |ui| {
            if self.is_disc() {
                Self::combo(
                    ui,
                    "coords",
                    "Coordinates:",
                    &mut self.state.coordinates,
                    &COORDINATES,
                    Coordinates::label,
                    &tip_c,
                );
            } else {
                Self::combo(
                    ui,
                    "angles",
                    "Angles:",
                    &mut self.state.angles,
                    &ANGLES,
                    Angles::label,
                    &tip_a,
                );
            }
        });
        let html = if self.is_disc() {
            views::disc_equations(&self.disc_live.system, self.state.coordinates)
        } else {
            views::pendulum_equations(&self.pendulum_live.pendulum, self.state.angles)
        };
        let named = self.matrices();
        egui::ScrollArea::vertical()
            .id_salt("equations")
            .auto_shrink(false)
            .show(ui, |ui| {
                let (before, after) = split(&html);
                rich::label(ui, before, false);
                matrices_ui(ui, &named);
                rich::label(ui, after, false);
            });
    }

    fn constraint(&self) -> ConstraintView {
        if self.is_disc() {
            let r = &self.disc_live.record;
            let from = r.window_start(CONSTRAINT_SECONDS);
            let t: Vec<f64> = r.t.range(from..).copied().collect();
            let y: Vec<_> = r.rows.range(from..).copied().collect();
            contact_view(&self.disc_live.system, &t, &y)
        } else {
            let r = &self.pendulum_live.record;
            let from = r.window_start(CONSTRAINT_SECONDS);
            let t: Vec<f64> = r.t.range(from..).copied().collect();
            let y: Vec<_> = r.rows.range(from..).copied().collect();
            pulls_view(&self.pendulum_live.pendulum, &t, &y)
        }
    }

    fn two_ways_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let html = if self.is_disc() {
            views::disc_two_ways(&self.disc_live.system)
        } else {
            views::pendulum_two_ways(&self.pendulum_live.pendulum)
        };
        let total = ui.available_height();
        egui::ScrollArea::vertical()
            .id_salt("two ways")
            .auto_shrink(false)
            .max_height((0.55 * total).max(160.0))
            .show(ui, |ui| rich::label(ui, &html, false));
        let v = self.constraint();
        let end = self.t();
        let lin = (false, false);
        let roles = ["force", "mass.1"];
        let h = (ui.available_height() - 70.0).max(130.0);
        let response = still(ui, "constraint", h, "Time (s)", "Force of constraint (N)")
            .legend()
            .show(ui, |p| {
                p.set_plot_bounds_x((end - CONSTRAINT_SECONDS).max(0.0)..=end.max(CONSTRAINT_SECONDS));
                for (i, c) in v.curves.iter().enumerate() {
                    p.line(line(&v.names[i], c, paint(roles[i]), 2.0, lin));
                }
            });
        rich::tip(response.response, CONSTRAINT_TIP);
        rich::label(ui, &v.note, true);
    }

    fn energy_view(&self) -> Option<EnergyView> {
        if self.is_disc() {
            let r = &self.disc_live.record;
            let from = r.window_start(ENERGY_SECONDS);
            let t: Vec<f64> = r.t.range(from..).copied().collect();
            let rows: Vec<_> = r.rows.range(from..).copied().collect();
            ldb::energy_view(&t, &rows)
        } else {
            let r = &self.pendulum_live.record;
            let from = r.window_start(ENERGY_SECONDS);
            let t: Vec<f64> = r.t.range(from..).copied().collect();
            let rows: Vec<_> = r.rows.range(from..).copied().collect();
            ldp::energy_view(&t, &rows)
        }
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
        });
        rich::tip(response.response, ENERGY_TIP);
        let Some(e) = e else {
            ui.label("Pluck it to see where the energy goes.");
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

/// The derivation's matrices, two to a line, each bracketed, its coupling (off-diagonal) entries in bold
/// (`matrices_html`).
fn matrices_ui(ui: &mut egui::Ui, named: &[(&'static str, M2)]) {
    let font = FontId::proportional(TEXT_PX);
    let color = ui.visuals().text_color();
    let strong_color = ui.visuals().strong_text_color();
    let row_h = 1.4 * TEXT_PX;
    for pair in named.chunks(2) {
        ui.horizontal(|ui| {
            for (name, a) in pair {
                let texts: Vec<Vec<String>> = (0..2).map(|i| (0..2).map(|j| num(a[i][j])).collect()).collect();
                let measure = |t: &str| ui.fonts_mut(|f| f.layout_no_wrap(t.to_string(), font.clone(), color).size().x);
                let label = format!("{name} = ");
                let lw = measure(&label);
                let cols: Vec<f32> = (0..2)
                    .map(|j| (0..2).map(|i| measure(&texts[i][j])).fold(0.0, f32::max))
                    .collect();
                let gap = 12.0;
                let w = lw + 8.0 + cols[0] + gap + cols[1] + 16.0;
                let (rect, response) = ui.allocate_exact_size(vec2(w, 2.0 * row_h + 4.0), Sense::hover());
                let words = format!(
                    "{name} = [{}, {}; {}, {}]",
                    texts[0][0], texts[0][1], texts[1][0], texts[1][1]
                );
                response.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Label, true, &words));
                let painter = ui.painter_at(rect);
                let mid = rect.center().y;
                painter.text(pos2(rect.left(), mid), Align2::LEFT_CENTER, &label, font.clone(), color);
                let (left, right) = (rect.left() + lw + 2.0, rect.right() - 4.0);
                let (top, bottom) = (rect.top() + 1.0, rect.bottom() - 1.0);
                let stroke = Stroke::new(1.2, color);
                for (x, tick) in [(left, 4.0), (right, -4.0)] {
                    painter.line_segment([pos2(x, top), pos2(x, bottom)], stroke);
                    painter.line_segment([pos2(x, top), pos2(x + tick, top)], stroke);
                    painter.line_segment([pos2(x, bottom), pos2(x + tick, bottom)], stroke);
                }
                for (i, row) in texts.iter().enumerate() {
                    let y = rect.top() + 2.0 + (i as f32 + 0.5) * row_h;
                    let mut x = left + 6.0;
                    for (j, (t, width)) in row.iter().zip(&cols).enumerate() {
                        x += width;
                        let coupling = i != j && t != "0"; // bold in the Python's: here the strong color
                        let c = if coupling { strong_color } else { color };
                        painter.text(pos2(x, y), Align2::RIGHT_CENTER, t, font.clone(), c);
                        x += gap;
                    }
                }
                ui.add_space(16.0);
            }
        });
    }
}

impl Default for DerivingPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for DerivingPage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, on: bool) {
        self.running = on;
        let t = self.t();
        self.scrub = (!on && self.record_len() > 1).then_some(t);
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
        self.apply_trial(&DerivingTrial::default());
        self.trial_box.unpick();
    }

    fn can_pluck(&self) -> bool {
        true
    }

    /// The block slid 20 mm, its disc rolled with it; or the upper bob turned 10°, the lower hanging from it.
    fn pluck_hold(&mut self) {
        let pull = if self.is_disc() {
            Did::Pulled(PLUCK_M, 0.0)
        } else {
            Did::Turned(PLUCK_RAD, PLUCK_RAD)
        };
        self.hand(vec![Did::Grabbed, pull]);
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
            .downcast_ref::<DerivingTrial>()
            .expect("Deriving the equations' setup is its state");
        self.apply_trial(t);
    }

    fn step(&mut self, seconds: f64) {
        self.run_for(seconds);
    }

    fn sim_clock(&self) -> Option<(f64, f64)> {
        Some((self.t(), SPEEDS[self.speed]))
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
        let (began, before) = (Instant::now(), self.t());
        crate::timing::stepping(|| self.advance(duration));
        let ran = self.t() - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.check_played();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        present::left("deriving controls")
            .resizable(true)
            .default_size(270.0)
            .size_range(230.0..=380.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("deriving tabs")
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
