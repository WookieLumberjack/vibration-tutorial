//! Coordinates & bases, ported (#689 item 14, port step 3): two masses live, their motion a point in a plane,
//! described in any basis the reader drags, as `gui/bases.py` is. The masses are stepped exactly as they run
//! (`vib_models::live_bases`), free or on a rail along one arrow; what each panel shows is
//! `vib_models::bases_views`' (golden-checked against the Python); this binds the controls to the state
//! (`BasesTrial`) and draws.
//!
//! Left: the masses' boxes, the basis's switches, then the Things to try (`native/data/bases_page.json`, the
//! Python's). Center: the two masses between their walls (`bases_drawn`: pluck a mass, or drag its grips), the
//! (x₁, x₂) plane (the point and its path, the arrows v₁ and v₂ to drag, the parallelogram q₁v₁ + q₂v₂), what the
//! matrices say under it, the run's speed and clock, and the coordinates q against time, redescribed whenever the
//! arrows move. Right: Matrices (the steps from M, K and C to VᵀMV, VᵀKV and VᵀCV as labeled tables), Coupling (the
//! energy along each arrow and the cross term, their sum in bars, the energy triangles), One arrow (its frequency
//! against its angle, built by hand), Energy and Theory.
//!
//! Working on it: `tests/bases_page.rs` runs it headless (plucked, gripped, the arrows dragged and snapped, the rail
//! built by hand, every control named).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Align2, Color32, FontId, Rect, Sense, Stroke, pos2, vec2};
use egui_plot::{HLine, PlotBounds, PlotPoint, PlotPoints, Polygon, Text, VLine};
use serde_json::Value;
use vib_models::bases::angle;
use vib_models::bases_trials::{
    self as bt, BasesTrial, MM, PLUCK, TAB_COUPLING, TAB_ENERGY, TAB_MATRICES, TAB_RAIL, arrow_dragged, grip,
    snap_targets, unweighted, weights,
};
use vib_models::bases_views::{
    EnergySum, MatricesView, Matrix, PlaneView, RailRecorder, Triangle, coordinates, energy_sum, energy_triangles,
    matrices_view, plane_view, projection, rail_view, shares,
};
use vib_models::live_bases::{self as lb, LiveBases};
use vib_models::live_run::EnergyView;
use vib_models::plot::Curve;
use vib_models::stepping::Budget;
use vib_models::text::{fmt_with, number};

use crate::bases_drawn::{ChainPaint, ChainView, Did};
use crate::data::ThemeData;
use crate::look::{TEXT_PX, color};
use crate::page::Page;
use crate::plots::{self, dots, line, still};
use crate::rich;
use crate::sdof_page::speed_text;
use crate::trials::{Run, TrialBox};

pub(crate) const DATA: &str = include_str!("../../data/bases_page.json");
pub const TABS: [&str; 5] = ["Matrices", "Coupling", "One arrow", "Energy", "Theory"];
pub use crate::sdof_page::SPEEDS; // the Python's `live_parts.SPEEDS`, shared
pub const STRIP_SECONDS: f64 = 10.0; // the coordinates' and the Coupling tab's window
const TRAIL_SECONDS: f64 = 3.0; // the plane's path
const MEASURE_EVERY: f64 = 0.2; // s of run between the rail's looks (and a test's step's slice)
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const ENERGY_SECONDS: f64 = 60.0; // the Energy tab's window
const T_HEADROOM: f64 = 1.25; // the Energy tab's time axis runs this far past now, as the Python's
const SHRINK: f64 = 0.5; // a span shrunk below this share of the shown one is fitted again (`SteadyRange.SHRINK`)
const HEADROOM: f64 = 1.15; // `SteadyRange.HEADROOM`
const TIP_R: f64 = 2.2; // mm: an arrow's handle
const GRAB: f64 = 5.0; // mm: how near an arrow's tip a press takes it

const COORDS_TIP: &str = "<p>The coordinates q₁ and q₂ in the basis the arrows make, the last 10 s: x = q₁v₁ + q₂v₂. \
With the arrows along the axes they are the masses' own displacements. Move an arrow and the whole trace is \
described again in the new basis: the motion didn't change. Along the modes each is one clean sine. A dashed line \
marks a change of the masses, the springs or the one arrow. Paused, drag the line at the end back to see the masses \
then.</p>";
const PLANE_TIP: &str = "<p>The masses' configuration, (x₁, x₂), as one point, and the path it has traced. The two \
arrows are a basis: the dashed parallelogram writes the point as q₁v₁ + q₂v₂, and the faint grid is the lines of \
constant q₁ and q₂.</p><p><b>Drag an arrow's tip</b> to turn or stretch it as it runs: the motion doesn't change, \
only its description. Near a mode or an axis it snaps on. <b>Drag anywhere else</b> to take the masses there, and \
let go to pluck them.</p>";
const COUPLING_TIP: &str = "<p>The arrows split the motion into two pieces, one along v₁ and one along v₂ (x = q₁v₁ + \
q₂v₂: the dashed parallelogram on the plane). <b>Along v₁</b> is the energy of the first piece alone, <b>along v₂</b> \
the second's. The energy of the two together is those two plus a <b>cross term</b>, as |a + b|² = |a|² + |b|² + 2a·b. \
The cross term can be negative: as it swings, energy passes between the pieces. Along the modes it is zero, and each \
piece keeps its energy.</p>";
const SUM_TIP: &str = "<p>The energy now, added up. Each bar starts where the last ended: along v₁, then along v₂, \
then the cross term, up when it's positive and down when it's negative. Where they end is the stored energy, the last \
bar. As it runs the pieces trade energy through the cross term, but the total stays put (less what the dampers take). \
Along the modes the cross term is zero and the two pieces hold still.</p>";
const TRIANGLE_TIP: &str = "<p>The two pieces of the motion as vectors, scaled (by √M for the speeds, by √K for the \
stretches) so that half a vector's length squared is its energy. <b>a</b>, the piece along v₁, from the middle; \
<b>b</b>, along v₂, from a's tip; the dashed <b>a + b</b> is the whole motion. So, as |a + b|² = |a|² + |b|² + 2a·b, \
the cross term is a·b: zero at a right angle. The angle between a and b is set by the arrows alone, and the motion \
only stretches them. Turn the arrows onto the modes and both triangles are right-angled.</p>";
const RAIL_TIP: &str = "<p>One arrow's frequency, built by hand: each angle you try lands its measured frequency here \
(0° along x₁, 90° along x₂). Points from other masses or springs are faded. <i>Show the theory</i> draws Rayleigh's \
quotient for every angle, the two natural frequencies and the modes' angles.</p>";
const MATRICES_TIP: &str = "<p>The steps from the masses' own matrices, M, K and C, to the matrices in the basis the \
arrows make: VᵀMV, VᵀKV and VᵀCV, V times the matrix times V's columns again. Why Vᵀ: with x = Vq the equations \
MVq̈ + CVq̇ + KVq = 0 stay true multiplied by any invertible matrix, and Vᵀ is the one that keeps them symmetric, the \
energies' own matrices (V⁻¹ would be right too, but lopsided). Their off-diagonal terms are the coupling between the \
coordinates (in color while they aren't zero). The frequencies, the roots of det(VᵀKV − ω²VᵀMV) = 0, are the same in \
every basis. The modes make VᵀMV and VᵀKV diagonal, but VᵀCV only for some dampers.</p>";
const ENERGY_TIP: &str = "<p>Where the energy went: what your hand put in (a pluck), what keeping or turning one arrow \
did, what each change cost or added (a spring changed at a stretch, mass caught or dropped), what the dampers took \
out, and what's stored now. Put in, less taken out, with the changes, is what's stored, at every instant.</p>";
const TRIALS_TIP: &str = "<p>Setups to come back to, each showing one idea from the Theory tab. Once you've handled \
the masses, some ask you to predict what you'll see first.</p>";

/// A trial from the exported JSON (`core/plain.py`'s form of `BasesTrial`).
pub fn trial(v: &Value) -> BasesTrial {
    let d = BasesTrial::default();
    let f = |k: &str, dv: f64| v[k].as_f64().unwrap_or(dv);
    let b = |k: &str, dv: bool| v[k].as_bool().unwrap_or(dv);
    let pair = |k: &str, dv: [f64; 2]| match v[k].as_array() {
        Some(a) if a.len() == 2 => [a[0].as_f64().unwrap_or(dv[0]), a[1].as_f64().unwrap_or(dv[1])],
        _ => dv,
    };
    BasesTrial {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        m1: f("m1", d.m1),
        m2: f("m2", d.m2),
        k1: f("k1", d.k1),
        k2: f("k2", d.k2),
        k3: f("k3", d.k3),
        c: f("c", d.c),
        v1: pair("v1", d.v1),
        v2: pair("v2", d.v2),
        rail: b("rail", d.rail),
        modes: b("modes", d.modes),
        weighted: b("weighted", d.weighted),
        theory: b("theory", d.theory),
        pluck: pair("pluck", d.pluck),
        tab: v["tab"].as_u64().map_or(d.tab, |n| n as usize),
    }
}

/// A grip's field in the state.
fn field<'a>(t: &'a mut BasesTrial, name: &str) -> &'a mut f64 {
    match name {
        "m1" => &mut t.m1,
        "m2" => &mut t.m2,
        "k1" => &mut t.k1,
        "k2" => &mut t.k2,
        "k3" => &mut t.k3,
        _ => &mut t.c,
    }
}

/// A NaN-broken polyline's stretches, each a list of points.
fn pieces(xs: &[f64], ys: &[f64]) -> Vec<Vec<[f64; 2]>> {
    let mut out = Vec::new();
    let mut piece = Vec::new();
    for (x, y) in xs.iter().zip(ys) {
        if x.is_finite() && y.is_finite() {
            piece.push([*x, *y]);
        } else if !piece.is_empty() {
            out.push(std::mem::take(&mut piece));
        }
    }
    if !piece.is_empty() {
        out.push(piece);
    }
    out
}

/// What the hand did on the plane this frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PlaneDid {
    Grabbed,
    Pulled(f64, f64), // m, as drawn
    LetGo,
    ArrowMoved(usize, f64, f64), // the arrow, where its tip is dragged (m, as drawn)
    ArrowReleased(usize),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum PlaneHand {
    Point,
    Arrow(usize),
}

pub struct BasesPage {
    pub live: LiveBases,
    pub state: BasesTrial, // the controls' values and the arrows: what Defaults and a practice spec read
    pub trials: Vec<BasesTrial>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub recorder: RailRecorder,
    pub running: bool,
    pub chain: ChainView,
    pub speed: usize,
    pub rail_hz: Option<f64>, // the rail's frequency, as last measured
    measured_at: f64,
    handled_at: Option<f64>,
    grip_start: f64,
    plane_hand: Option<PlaneHand>,
    budget: Budget,
    sum_shown: Option<(f64, f64)>, // the bars' y range, refitted only when it must be
    tri_span: [f64; 2],            // each triangle's reach as shown
    energy_shown: Option<(f64, f64)>,
    pub scrub: Option<f64>,
}

impl BasesPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/bases_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<BasesTrial> = list.iter().map(trial).collect();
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
        let state = BasesTrial::default();
        let mut page = Self {
            live: LiveBases::new(state.system(), lb::CAPACITY),
            state,
            trials,
            trial_box,
            tips,
            recorder: RailRecorder::default(),
            running: false,
            chain: ChainView::default(),
            speed: 3,
            rail_hz: None,
            measured_at: -1.0,
            handled_at: None,
            grip_start: 0.0,
            plane_hand: None,
            budget: Budget::default(),
            sum_shown: None,
            tri_span: [0.0, 0.0],
            energy_shown: None,
            scrub: None,
        };
        page.push_system();
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    pub fn t(&self) -> f64 {
        self.live.t()
    }

    fn weights(&self) -> [f64; 2] {
        weights(&self.live.system, self.state.weighted)
    }

    /// A setup: the masses, springs and arrows as it says, the run from rest, then plucked from `pluck`.
    pub fn apply_trial(&mut self, t: &BasesTrial) {
        self.state = BasesTrial {
            name: String::new(),
            note: String::new(),
            ..t.clone()
        };
        self.recorder.clear();
        self.live.set_rail(None);
        self.push_system();
        self.reset_run();
        self.handled_at = None;
        if t.pluck != [0.0, 0.0] {
            self.live.hold(t.pluck);
            self.live.let_go();
            self.running = true;
        }
    }

    /// Back to rest at t = 0, waiting for Start; the rails measured kept.
    fn reset_run(&mut self) {
        self.live.reset();
        self.measured_at = -1.0;
        self.scrub = None;
        self.running = false;
        self.budget.forget();
        self.energy_shown = None;
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.t());
        }
    }

    /// The live run to the controls: the masses and springs (a live change), and the rail.
    fn push_system(&mut self) {
        let s = self.state.system();
        self.live.set_system(s);
        self.live.set_rail(self.state.rail.then_some(self.state.v1));
        self.chain.set_values(s.m1, s.m2, s.k1, s.k2, s.k3, s.c);
    }

    fn check_played(&mut self) {
        if let Some(at) = self.handled_at
            && self.t() - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    /// The rail's frequency looked at, every `MEASURE_EVERY` of run, and landed on the One arrow tab.
    fn measure(&mut self) {
        let Some(rail) = self.live.rail else { return };
        if self.live.held.is_some() || self.t() - self.measured_at < MEASURE_EVERY {
            return;
        }
        self.measured_at = self.t();
        self.rail_hz = self.live.rail_hz();
        if let Some(hz) = self.rail_hz {
            let key = bt::key(&self.live.system);
            self.recorder.update(angle(&rail), hz, key, self.t());
        }
    }

    /// Run on by `duration` s of simulated time at once (tests and the parity check), in the Python's slices.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.t() + duration;
        while self.t() < end - 1e-9 && self.live.held.is_none() {
            self.live.advance((end - self.t()).min(MEASURE_EVERY) + 1e-12);
            self.measure();
        }
        self.check_played();
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let mut names: Vec<String> = [
            "force",
            "mass.0",
            "mass.1",
            "structure",
            "grey",
            "muted",
            "strong",
            "faint",
            "background",
            "cell_border",
            "dim_tint",
            "energy.potential",
            "energy.dissipated",
            "energy.added",
            "energy.stored",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        for g in ["i|i", "b|b", "b|i", "q|q"] {
            names.push(format!("block_tints.{g}"));
        }
        let roles: HashMap<String, Color32> = names
            .into_iter()
            .filter_map(|r| {
                let c = color(theme.role(&r)?)?;
                Some((r, c))
            })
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
                .custom_formatter(move |v, _| vib_models::text::box_text(v, digits))
                .custom_parser(vib_models::text::box_number)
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

    fn check(ui: &mut egui::Ui, value: &mut bool, text: &str, tip: &str) -> bool {
        let r = ui.checkbox(value, text);
        let changed = r.changed();
        rich::tip(r, tip);
        changed
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let tips: HashMap<&str, String> = ["m1", "m2", "k1", "k2", "k3", "c", "rail", "modes", "weighted"]
            .into_iter()
            .map(|k| (k, self.tip(k)))
            .collect();
        ui.strong("Two masses");
        let mut changed = false;
        egui::Grid::new("masses").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            changed |= Self::number(ui, "Mass m₁:", &mut s.m1, (0.05, 100.0), 3, " kg", &tips["m1"]);
            changed |= Self::number(ui, "Mass m₂:", &mut s.m2, (0.05, 100.0), 3, " kg", &tips["m2"]);
            changed |= Self::number(ui, "Spring k₁:", &mut s.k1, (1.0, 1e5), 1, " N/m", &tips["k1"]);
            changed |= Self::number(ui, "Coupling k₂:", &mut s.k2, (0.0, 1e5), 1, " N/m", &tips["k2"]);
            changed |= Self::number(ui, "Spring k₃:", &mut s.k3, (1.0, 1e5), 1, " N/m", &tips["k3"]);
            changed |= Self::number(ui, "Each damper c:", &mut s.c, (0.0, 100.0), 3, " N·s/m", &tips["c"]);
        });
        ui.separator();
        ui.strong("Basis");
        let s = &mut self.state;
        let rail = Self::check(ui, &mut s.rail, "One arrow: v₁ alone, a reduced basis", &tips["rail"]);
        Self::check(ui, &mut s.modes, "Draw the modes", &tips["modes"]);
        Self::check(ui, &mut s.weighted, "Mass-weighted plane: √(m/m̄)·x", &tips["weighted"]);
        if changed || rail {
            self.handled();
            self.push_system();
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

    /// The masses' x shown: now, or at the moment scrubbed back to (`_on_scrubbed`, linear between samples).
    fn shown_x(&self, scrubbed: Option<f64>) -> [f64; 2] {
        match scrubbed {
            Some(t) if !self.live.record.is_empty() => [0, 1].map(|c| self.live.record.interp(c, t).unwrap_or(0.0)),
            _ => self.live.x(),
        }
    }

    /// The plane's path: the last `TRAIL_SECONDS` up to `end` (now, or the moment scrubbed to), since the last
    /// change while it runs; in mm as drawn.
    fn trail(&self, end: Option<f64>) -> (Vec<f64>, Vec<f64>) {
        let r = &self.live.record;
        if r.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let stop = match end {
            None => r.len(),
            Some(e) => r.t.partition_point(|t| *t <= e),
        };
        let last = r.t[stop.max(1) - 1];
        let mut start = r.t.partition_point(|t| *t < last - TRAIL_SECONDS);
        let since = if end.is_none() { self.live.changed_at } else { 0.0 };
        start = start.max(r.t.partition_point(|t| *t < since));
        let w = self.weights();
        let rows = r.rows.range(start..stop.max(start));
        let (xs, ys): (Vec<f64>, Vec<f64>) = rows.map(|y| (y[0] * w[0] * MM, y[1] * w[1] * MM)).unzip();
        (xs, ys)
    }

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let scrubbed = self.scrub.filter(|t| *t < self.t() - 1e-9);
        let x = self.shown_x(scrubbed);
        let chain_paint = ChainPaint {
            structure: paint("structure"),
            mass: [paint("mass.0"), paint("mass.1")],
            on_mass: [
                crate::controls::text_on(paint("mass.0")),
                crate::controls::text_on(paint("mass.1")),
            ],
            grey: paint("grey"),
            muted: paint("muted"),
            strong: paint("strong"),
            background: paint("background"),
        };
        if !self.chain.held() {
            self.chain.x = x;
        }
        // the Python's stretches, 1 : 4 : 2, past the note, the speed's row and the readout
        let share = ((ui.available_height() - 120.0) / 7.0).max(30.0);
        let chain_h = share.max(90.0);
        let did = self.chain.ui(ui, chain_h, &chain_paint);
        self.chain_hand(did);
        let s = self.live.system;
        let v = self.state.basis();
        let plane = plane_view(&s, &v, self.state.rail, self.state.modes, self.state.weighted);
        let m = matrices_view(&s, &v, self.state.rail);
        let plane_h = (4.0 * share).max(220.0);
        let did = self.plane_ui(ui, plane_h, &plane, x, scrubbed, paint);
        self.plane_hand_did(did);
        rich::label(ui, &format!("{} {}", m.note, plane.note), true);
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
        let h = (ui.available_height() - 24.0).clamp(110.0, (2.0 * share).max(110.0));
        self.time_plot(ui, h, paint, scrubbed);
        rich::label(ui, &self.readout(), false);
    }

    fn chain_hand(&mut self, did: Vec<Did>) {
        for d in did {
            match d {
                Did::Grabbed(_) => {
                    self.scrub = None;
                    self.handled();
                }
                Did::Pulled(i, x) => {
                    let mut now = self.live.x();
                    now[i] = x;
                    self.live
                        .hold([now[0].clamp(-PLUCK, PLUCK), now[1].clamp(-PLUCK, PLUCK)]);
                }
                Did::LetGo => self.let_go(),
                Did::GripTaken(name) => self.grip_start = *field(&mut self.state, name),
                Did::GripMoved(name, distance) => {
                    *field(&mut self.state, name) = grip(name).dragged(self.grip_start, distance);
                    self.handled();
                    self.push_system();
                }
                Did::GripReleased => {}
            }
        }
    }

    fn let_go(&mut self) {
        self.live.let_go();
        self.running = true; // a pluck sets it going
    }

    fn plane_hand_did(&mut self, did: Vec<PlaneDid>) {
        for d in did {
            match d {
                PlaneDid::Grabbed => {
                    self.scrub = None;
                    self.handled();
                }
                PlaneDid::Pulled(y1, y2) => {
                    let x = unweighted(&self.weights(), [y1, y2]);
                    self.live.hold([x[0].clamp(-PLUCK, PLUCK), x[1].clamp(-PLUCK, PLUCK)]);
                }
                PlaneDid::LetGo => self.let_go(),
                PlaneDid::ArrowMoved(i, y1, y2) => self.arrow_moved(i, y1, y2),
                PlaneDid::ArrowReleased(_) => {}
            }
        }
    }

    /// An arrow dragged to (y₁, y₂) as drawn (m): snapped, kept off the other arrow's line, and on a rail turning it.
    pub fn arrow_moved(&mut self, i: usize, y1: f64, y2: f64) {
        let tip = unweighted(&self.weights(), [y1, y2]);
        let (v, _) = arrow_dragged(tip, &snap_targets(&self.live.system));
        let other = if i == 0 { self.state.v2 } else { self.state.v1 };
        if !self.state.rail && (v[0] * other[1] - v[1] * other[0]).abs() < 1e-9 {
            return; // onto the other arrow: no basis, so it stays where it was
        }
        if i == 0 {
            self.state.v1 = v;
        } else {
            self.state.v2 = v;
        }
        self.handled();
        if i == 0 && self.state.rail {
            self.live.set_rail(Some(v)); // the rail turned, as it runs
        }
    }

    /// The plane: the grid, the mode lines, the rail, the path, the parallelogram, the arrows and the point.
    fn plane_ui(
        &mut self,
        ui: &mut egui::Ui,
        h: f32,
        p: &PlaneView,
        x: [f64; 2],
        scrubbed: Option<f64>,
        paint: &dyn Fn(&str) -> Color32,
    ) -> Vec<PlaneDid> {
        let w = self.weights();
        let trail = self.trail(scrubbed);
        let box_ = projection(&self.state.basis(), self.state.rail, &x, Some(&w));
        let point = [x[0] * w[0] * MM, x[1] * w[1] * MM];
        let span = p.span * 1.02;
        let (ax, ay) = (format!("{} (mm)", p.axes[0]), format!("{} (mm)", p.axes[1]));
        let tips = p.arrows.clone();
        let grid = pieces(&p.grid.0, &p.grid.1);
        let parallelogram = pieces(&box_.0, &box_.1);
        let (faint, grey, muted, strong, structure, background) = (
            paint("faint"),
            paint("grey"),
            paint("muted"),
            paint("strong"),
            paint("structure"),
            paint("background"),
        );
        let mass = [paint("mass.0"), paint("mass.1")];
        let modes: Vec<(Vec<[f64; 2]>, [f64; 2])> = p
            .modes
            .iter()
            .zip(&p.mode_tips)
            .map(|(l, t)| (vec![[l.0[0], l.1[0]], [l.0[1], l.1[1]]], *t))
            .collect();
        let rail: Vec<[f64; 2]> = p.rail.0.iter().zip(&p.rail.1).map(|(a, b)| [*a, *b]).collect();
        let labels: Vec<&'static str> = p.labels.clone();
        let s = p.span;
        let pressed = ui.input(|i| i.pointer.press_origin());
        let response = still(ui, "plane", h, &ax, &ay)
            .with(|plot| plot.data_aspect(1.0).show_grid(false))
            .show(ui, move |pu| {
                pu.set_plot_bounds(PlotBounds::from_min_max([-span, -span], [span, span]));
                let seg = |pts: Vec<[f64; 2]>| PlotPoints::from(pts);
                pu.line(
                    egui_plot::Line::new("", seg(vec![[-s, 0.0], [s, 0.0]]))
                        .color(grey)
                        .width(1.0),
                );
                pu.line(
                    egui_plot::Line::new("", seg(vec![[0.0, -s], [0.0, s]]))
                        .color(grey)
                        .width(1.0),
                );
                for g in grid {
                    pu.line(egui_plot::Line::new("", seg(g)).color(faint).width(1.0));
                }
                for (k, (l, at)) in modes.into_iter().enumerate() {
                    pu.line(
                        egui_plot::Line::new("", seg(l))
                            .color(grey)
                            .width(1.5)
                            .style(egui_plot::LineStyle::Dashed { length: 6.0 }),
                    );
                    let name = format!("mode {}", k + 1);
                    crate::shown::record("label", &name);
                    pu.text(Text::new("", PlotPoint::new(at[0], at[1]), name).color(muted));
                }
                if rail.len() == 2 {
                    pu.line(egui_plot::Line::new("", seg(rail)).color(structure).width(5.0));
                }
                let path: Vec<[f64; 2]> = trail.0.iter().zip(&trail.1).map(|(a, b)| [*a, *b]).collect();
                if path.len() > 1 {
                    pu.line(egui_plot::Line::new("", seg(path)).color(strong).width(1.2));
                }
                for piece in parallelogram {
                    pu.line(
                        egui_plot::Line::new("", seg(piece))
                            .color(muted)
                            .width(1.0)
                            .style(egui_plot::LineStyle::Dashed { length: 4.0 }),
                    );
                }
                for (i, tip) in tips.iter().enumerate() {
                    let (tx, ty) = (tip[0], tip[1]);
                    let n = tx.hypot(ty).max(1e-9);
                    let (ux, uy) = (tx / n, ty / n);
                    let head = (tx - TIP_R * ux, ty - TIP_R * uy); // its point at the handle's edge
                    let (len, half) = (5.0, 2.2); // mm: the head's length and half-width
                    let base = (head.0 - len * ux, head.1 - len * uy);
                    pu.line(
                        egui_plot::Line::new("", seg(vec![[0.0, 0.0], [base.0, base.1]]))
                            .color(mass[i])
                            .width(3.0),
                    );
                    pu.polygon(
                        Polygon::new(
                            "",
                            seg(vec![
                                [head.0, head.1],
                                [base.0 - half * uy, base.1 + half * ux],
                                [base.0 + half * uy, base.1 - half * ux],
                            ]),
                        )
                        .fill_color(mass[i])
                        .stroke(Stroke::new(1.0, mass[i])),
                    );
                    pu.points(
                        egui_plot::Points::new("", seg(vec![[tx, ty]]))
                            .radius(5.0)
                            .filled(true)
                            .color(background),
                    );
                    pu.points(
                        egui_plot::Points::new("", seg(vec![[tx, ty]]))
                            .radius(5.0)
                            .filled(false)
                            .color(mass[i]),
                    );
                    crate::shown::record("label", labels[i]);
                    pu.text(
                        Text::new("", PlotPoint::new(tx * 1.08 + 1.5, ty * 1.08 + 1.5), labels[i])
                            .color(mass[i])
                            .anchor(Align2::LEFT_BOTTOM),
                    );
                }
                pu.points(
                    egui_plot::Points::new("", seg(vec![point]))
                        .radius(7.0)
                        .filled(true)
                        .color(background),
                );
                pu.points(
                    egui_plot::Points::new("", seg(vec![point]))
                        .radius(5.5)
                        .filled(true)
                        .color(strong),
                );
                let r = pu.response();
                let started = r
                    .drag_started()
                    .then(|| pressed.map(|p| pu.plot_from_screen(p)))
                    .flatten();
                let now = (r.dragged() || r.drag_started())
                    .then(|| pu.pointer_coordinate())
                    .flatten();
                (started, now, r.drag_stopped())
            });
        rich::tip(response.response.clone(), PLANE_TIP);
        crate::plots::named(
            &response.response,
            "The plane of the two masses' displacements, with the basis's arrows",
        );
        let (started, now, stopped) = response.inner;
        let mut did = Vec::new();
        if let Some(at) = started {
            let hand = p
                .arrows
                .iter()
                .position(|t| (at.x - t[0]).hypot(at.y - t[1]) <= GRAB)
                .map(PlaneHand::Arrow)
                .or_else(|| (at.x.abs() <= s * 1.1 && at.y.abs() <= s * 1.1).then_some(PlaneHand::Point));
            self.plane_hand = hand;
            if hand == Some(PlaneHand::Point) {
                did.push(PlaneDid::Grabbed);
            }
        }
        if let (Some(hand), Some(at)) = (self.plane_hand, now) {
            let (y1, y2) = (at.x / MM, at.y / MM);
            did.push(match hand {
                PlaneHand::Arrow(i) => PlaneDid::ArrowMoved(i, y1, y2),
                PlaneHand::Point => PlaneDid::Pulled(y1.clamp(-PLUCK, PLUCK), y2.clamp(-PLUCK, PLUCK)),
            });
        }
        if stopped {
            match self.plane_hand.take() {
                Some(PlaneHand::Arrow(i)) => did.push(PlaneDid::ArrowReleased(i)),
                Some(PlaneHand::Point) => did.push(PlaneDid::LetGo),
                None => {}
            }
        }
        did
    }

    fn time_plot(&mut self, ui: &mut egui::Ui, h: f32, paint: &dyn Fn(&str) -> Color32, scrubbed: Option<f64>) {
        let end = self.t();
        let r = &self.live.record;
        let from = r.window_start(STRIP_SECONDS);
        let t: Vec<f64> = r.t.range(from..).copied().collect();
        let x: Vec<[f64; 2]> = r.rows.range(from..).map(|y| [y[0], y[1]]).collect();
        let q = coordinates(&self.state.basis(), self.state.rail, &x);
        let names = ["q₁, along v₁", "q₂, along v₂"];
        let curves: Vec<Curve> = (0..q.first().map_or(if self.state.rail { 1 } else { 2 }, Vec::len))
            .map(|i| Curve::new(t.clone(), q.iter().map(|row| row[i]).collect()))
            .collect();
        let (x0, x1) = ((end - STRIP_SECONDS).max(0.0), end.max(STRIP_SECONDS));
        let marks: Vec<f64> = self
            .live
            .edits
            .iter()
            .copied()
            .filter(|m| *m > end - STRIP_SECONDS)
            .collect();
        let scrub_at = scrubbed.or(self.scrub);
        let lin = (false, false);
        let mass = [paint("mass.0"), paint("mass.1")];
        let (faint, strong) = (paint("faint"), paint("strong"));
        let response = still(ui, "coordinates", h, "Time (s)", "Coordinate q (m)")
            .legend()
            .show(ui, move |p| {
                p.set_plot_bounds_x(x0..=x1);
                for (i, c) in curves.iter().enumerate() {
                    p.line(line(names[i], c, mass[i], 2.0, lin));
                }
                for m in &marks {
                    p.vline(
                        VLine::new("change", *m)
                            .color(faint)
                            .style(egui_plot::LineStyle::Dashed { length: 5.0 }),
                    );
                }
                if let Some(s) = scrub_at {
                    p.vline(VLine::new("", s).color(strong).width(1.5));
                }
                (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
            });
        if let Some(s) = scrub_at {
            plots::scrub_diamond(ui, &response.transform, s, strong);
        }
        rich::tip(response.response.clone(), COORDS_TIP);
        let (pointer, pressed) = response.inner;
        let first = self.live.record.t.front().copied();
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
        let live = &self.live;
        let hz = if live.rail.is_some() && live.t() - live.changed_at > MEASURE_EVERY {
            self.rail_hz
        } else {
            None
        };
        bt::readout(
            &live.x(),
            &self.state.basis(),
            live.held.is_some(),
            live.record.len() >= 2,
            live.rail.as_ref(),
            hz,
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
            TAB_MATRICES => {
                let m = matrices_view(&self.live.system, &self.state.basis(), self.state.rail);
                egui::ScrollArea::vertical()
                    .id_salt("matrices")
                    .auto_shrink(false)
                    .show(ui, |ui| matrices_ui(ui, &m, paint));
            }
            TAB_COUPLING => self.coupling_tab(ui, paint),
            TAB_RAIL => self.rail_tab(ui, paint),
            TAB_ENERGY => self.energy_tab(ui, paint),
            _ => {
                rich::label(
                    ui,
                    "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run bar, or F1.</p><p>They are the Python app's, exported as HTML (<i>scripts/export_notes.py</i>).</p>",
                    false,
                );
            }
        }
    }

    fn window(&self) -> (Vec<f64>, Vec<[f64; 2]>, Vec<[f64; 2]>) {
        let r = &self.live.record;
        let from = r.window_start(STRIP_SECONDS);
        let t = r.t.range(from..).copied().collect();
        let x = r.rows.range(from..).map(|y| [y[0], y[1]]).collect();
        let v = r.rows.range(from..).map(|y| [y[2], y[3]]).collect();
        (t, x, v)
    }

    fn coupling_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let (t, x, v) = self.window();
        let (s, basis, rail) = (self.live.system, self.state.basis(), self.state.rail);
        let sh = shares(&s, &basis, rail, &x, &v);
        let end = self.t();
        let lin = (false, false);
        let names = ["along v₁", "along v₂"];
        let mut lines: Vec<(String, Curve, Color32, f32)> = sh
            .own
            .iter()
            .enumerate()
            .map(|(i, e)| {
                (
                    names[i].to_string(),
                    Curve::new(t.clone(), e.clone()),
                    paint(&format!("mass.{i}")),
                    2.0,
                )
            })
            .collect();
        lines.push((
            "cross term".into(),
            Curve::new(t.clone(), sh.coupling.clone()),
            paint("grey"),
            1.5,
        ));
        let total = ui.available_height();
        let (x0, x1) = ((end - STRIP_SECONDS).max(0.0), end.max(STRIP_SECONDS));
        let response = still(ui, "shares", (0.3 * total).max(130.0), "Time (s)", "Energy (J)")
            .legend()
            .show(ui, move |p| {
                p.set_plot_bounds_x(x0..=x1);
                for (name, c, col, w) in &lines {
                    p.line(line(name, c, *col, *w, lin));
                }
            });
        rich::tip(response.response, COUPLING_TIP);
        let sum = energy_sum(&sh);
        self.sum_plot(ui, &sum, (0.2 * total).max(110.0), paint);
        let triangles = energy_triangles(&s, &basis, rail, &x, &v);
        ui.horizontal(|ui| {
            let w = (ui.available_width() - 8.0) / 2.0;
            for (k, tri) in triangles.iter().enumerate() {
                ui.allocate_ui(vec2(w, (0.82 * w).max(80.0) + 3.0 * TEXT_PX), |ui| {
                    ui.vertical(|ui| self.triangle_ui(ui, k, tri, w, paint));
                });
            }
        });
        let note = if t.is_empty() {
            "Pluck the masses to see the energy along each arrow."
        } else {
            &sh.note
        };
        rich::label(ui, note, true);
    }

    /// The Coupling tab's bars (`energy_sum`): a stack of the pieces, and the stored energy beside it.
    fn sum_plot(&mut self, ui: &mut egui::Ui, es: &EnergySum, h: f32, paint: &dyn Fn(&str) -> Color32) {
        let (lo, hi) = (0.0, es.y_top);
        if hi.is_finite() && hi - lo > 0.0 {
            let keep = self
                .sum_shown
                .is_some_and(|(a, b)| a <= lo && hi <= b && hi - lo >= SHRINK * (b - a));
            if !keep {
                let (mid, half) = ((lo + hi) / 2.0, (hi - lo) / 2.0 * HEADROOM);
                self.sum_shown = Some((mid - half, mid + half));
            }
        }
        let names: Vec<String> = es.bars.iter().map(|b| b.name.clone()).collect();
        let n = names.len();
        let rects: Vec<(Vec<[f64; 2]>, Color32)> = es
            .bars
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let (x, y0, y1) = (i as f64, b.bottom.min(b.top), b.bottom.max(b.top));
                (
                    vec![[x - 0.3, y0], [x + 0.3, y0], [x + 0.3, y1], [x - 0.3, y1]],
                    paint(&b.role),
                )
            })
            .collect();
        let shown = self.sum_shown;
        let background = paint("background");
        let response = still(ui, "sum", h, "", "Energy now (J)")
            .x_names(&names)
            .show(ui, move |p| {
                p.set_plot_bounds_x(-0.5..=(n.max(2) as f64 - 0.5));
                if let Some((a, b)) = shown {
                    p.set_plot_bounds_y(a..=b);
                }
                for (pts, c) in rects {
                    if pts.iter().all(|q| q[1].is_finite()) {
                        p.polygon(
                            Polygon::new("", PlotPoints::from(pts))
                                .fill_color(c)
                                .stroke(Stroke::new(1.0, background)),
                        );
                    }
                }
            });
        crate::plots::named(
            &response.response,
            "The energy now, added up: along each arrow, the cross term, stored",
        );
        rich::tip(response.response, SUM_TIP);
    }

    /// An energy triangle (`energy_triangles`): a, then b from its tip, and a + b closing it; its note under it.
    fn triangle_ui(&mut self, ui: &mut egui::Ui, k: usize, tri: &Triangle, w: f32, paint: &dyn Fn(&str) -> Color32) {
        let (outer, response) = ui.allocate_exact_size(vec2(w, (0.82 * w).max(80.0)), Sense::hover());
        let title = tri.title.to_lowercase();
        response.widget_info(move || {
            egui::WidgetInfo::labeled(egui::Role::Image, true, format!("The energy triangle: {title}"))
        });
        rich::tip(response, TRIANGLE_TIP);
        let shown = self.tri_span[k];
        if tri.span.is_finite() && (shown == 0.0 || tri.span > shown || tri.span < 0.5 * shown) {
            self.tri_span[k] = 1.05 * tri.span; // steady: re-ranged only when it must be
        }
        let frame = ui.painter_at(outer);
        frame.rect(
            outer.shrink(1.0),
            0.0,
            paint("background"),
            Stroke::new(1.0, paint("cell_border")),
            egui::StrokeKind::Inside,
        );
        frame.text(
            pos2(outer.center().x, outer.top() + 6.0),
            Align2::CENTER_TOP,
            tri.title,
            FontId::proportional(TEXT_PX + 2.0),
            paint("strong"),
        );
        let rect = Rect::from_min_max(pos2(outer.left(), outer.top() + 2.0 * TEXT_PX + 8.0), outer.max).shrink(4.0);
        let r = self.tri_span[k].max(1e-9);
        let scale = f64::from(rect.width().min(rect.height())) / (2.0 * r);
        let mid = rect.center();
        let to = |p: [f64; 2]| pos2(mid.x + (p[0] * scale) as f32, mid.y - (p[1] * scale) as f32);
        let painter = ui.painter_at(rect);
        let (a, b) = (tri.a, tri.b);
        let mass = [paint("mass.0"), paint("mass.1")];
        let far = 10.0 * tri.span.max(r);
        for (i, d) in tri.lines.iter().enumerate() {
            let ends = [to([-far * d[0], -far * d[1]]), to([far * d[0], far * d[1]])];
            dotted(&painter, ends, Stroke::new(1.0, mass[i]));
        }
        if [a[0], a[1], b[0], b[1]].iter().all(|v| v.is_finite()) {
            painter.line_segment([to([0.0, 0.0]), to(a)], Stroke::new(3.0, mass[0]));
            painter.line_segment([to(a), to([a[0] + b[0], a[1] + b[1]])], Stroke::new(3.0, mass[1]));
            dashed(
                &painter,
                [to([0.0, 0.0]), to([a[0] + b[0], a[1] + b[1]])],
                Stroke::new(1.5, paint("strong")),
            );
        }
        let text = match tri.apart {
            None => "One arrow: one piece, no cross term.".to_string(),
            Some(apart) if (apart - 90.0).abs() < 0.05 => "a and b at 90°: no cross term.".to_string(),
            Some(apart) => format!("a and b {}° apart: a cross term.", number(apart, 3)),
        };
        rich::label(ui, &text, true);
    }

    fn rail_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let theory_tip = self.tip("theory");
        ui.horizontal_wrapped(|ui| {
            Self::check(ui, &mut self.state.theory, "Show the theory", &theory_tip);
            let clear = ui.button("Clear points");
            if clear.clicked() {
                self.recorder.clear();
            }
            rich::tip(clear, "<p>Forget the angles measured.</p>");
        });
        let s = self.live.system;
        let key = bt::key(&s);
        let now = self.live.rail.map(|r| angle(&r));
        let v = rail_view(
            &s,
            &self.recorder.current(key),
            &self.recorder.earlier(key),
            self.state.theory,
            now,
        );
        let lin = (false, false);
        let (strong, grey, m0) = (paint("strong"), paint("grey"), paint("mass.0"));
        let h = (ui.available_height() - 90.0).max(200.0);
        let vv = v.clone();
        let response = still(ui, "rail", h, "The arrow's angle (°)", "Frequency (Hz)")
            .legend_bottom_left()
            .show(ui, move |p| {
                p.set_plot_bounds(PlotBounds::from_min_max(
                    [vv.x_span.0, vv.y_span.0],
                    [vv.x_span.1, vv.y_span.1],
                ));
                // both in the legend always, as the Python's are, drawn or not
                let c = Curve::new(vv.quotient.0.clone(), vv.quotient.1.clone());
                p.line(line("Rayleigh's quotient", &c, strong, 1.5, lin));
                if !vv.earlier.0.is_empty() {
                    let c = Curve::new(vv.earlier.0.clone(), vv.earlier.1.clone());
                    p.points(dots("", &c, grey, 3.0, false, lin));
                }
                let c = Curve::new(vv.points.0.clone(), vv.points.1.clone());
                p.points(dots("measured", &c, m0, 4.0, true, lin));
                for level in &vv.levels {
                    p.hline(
                        HLine::new("", *level)
                            .color(grey)
                            .width(1.0)
                            .style(egui_plot::LineStyle::Dotted { spacing: 4.0 }),
                    );
                }
                for a in &vv.mode_angles {
                    p.vline(
                        VLine::new("", *a)
                            .color(grey)
                            .width(1.0)
                            .style(egui_plot::LineStyle::Dashed { length: 6.0 }),
                    );
                }
                if let Some(a) = vv.now {
                    p.vline(VLine::new("", a).color(m0).width(1.0));
                }
            });
        rich::tip(response.response, RAIL_TIP);
        rich::label(ui, &v.note, true);
    }

    fn energy_view(&self) -> Option<EnergyView> {
        let r = &self.live.record;
        let from = r.window_start(ENERGY_SECONDS);
        let t: Vec<f64> = r.t.range(from..).copied().collect();
        let rows: Vec<_> = r.rows.range(from..).copied().collect();
        lb::energy_view(&t, &rows)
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
        let lines: Vec<(&str, Curve, Color32)> = curves
            .iter()
            .map(|(name, y, role)| (*name, Curve::new(times.clone(), (*y).clone()), paint(role)))
            .collect();
        let h = (ui.available_height() - 160.0).max(200.0);
        let response = still(ui, "energy", h, "Time (s)", "Energy (J)")
            .legend()
            .show(ui, move |p| {
                if let Some((lo, hi)) = shown {
                    p.set_plot_bounds_x(lo..=hi);
                }
                for (name, c, col) in &lines {
                    p.line(line(name, c, *col, 2.0, (false, false)));
                }
            });
        rich::tip(response.response, ENERGY_TIP);
        let Some(e) = e else {
            ui.label("Pluck the masses to see where the energy goes.");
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

/// A line drawn dotted (a scaled arrow's direction, faint and still).
fn dotted(painter: &egui::Painter, ends: [egui::Pos2; 2], stroke: Stroke) {
    painter.extend(egui::Shape::dotted_line(&ends, stroke.color, 4.0, stroke.width));
}

/// A line drawn dashed (a + b).
fn dashed(painter: &egui::Painter, ends: [egui::Pos2; 2], stroke: Stroke) {
    painter.extend(egui::Shape::dashed_line(&ends, stroke, 6.0, 4.0));
}

/// The Matrices tab (`_matrices_html`): M, K and C, then V and Vᵀ, then VᵀMV, VᵀKV and VᵀCV, then the frequencies;
/// each matrix a table, its rows and columns named, its cells tinted by block, a coupling term bold in color.
fn matrices_ui(ui: &mut egui::Ui, m: &MatricesView, paint: &dyn Fn(&str) -> Color32) {
    let muted = paint("muted");
    let step = |ui: &mut egui::Ui, text: &str| {
        ui.add_space(6.0);
        ui.label(egui::RichText::new(text).color(muted));
    };
    let rail = m.basis[0].entries[0].len() == 1;
    let v = if rail { "v₁" } else { "V" };
    let row = |ui: &mut egui::Ui, mats: &[Matrix]| {
        ui.horizontal_wrapped(|ui| {
            for mat in mats {
                matrix_table(ui, mat, paint);
                ui.add_space(10.0);
            }
        });
    };
    step(ui, "1. The system, in x₁ and x₂");
    row(ui, &m.given);
    step(ui, &format!("2. The arrows as columns: x = {v}q"));
    row(ui, &m.basis);
    if !m.matrices.is_empty() {
        step(
            ui,
            &format!("3. Multiply by {v}, then by {v}ᵀ (which keeps them symmetric): the matrices in q"),
        );
        row(ui, &m.matrices);
    }
    if !m.sums.is_empty() {
        ui.add_space(6.0);
        let lines = m.sums.iter().map(|l| format!("<br>{l}")).collect::<String>();
        rich::label(ui, &format!("<p>4. The frequencies{lines}</p>"), false);
    }
    rich::label(ui, &m.note, true);
}

/// One matrix as a table (`matrix_table.table_html`): its title (symbol and unit) in the corner, its columns' and
/// rows' names, each cell tinted by its pair of groups, a 0 gray, a coupling term bold in the force's color.
fn matrix_table(ui: &mut egui::Ui, mat: &Matrix, paint: &dyn Fn(&str) -> Color32) {
    let font = FontId::proportional(TEXT_PX);
    let text = ui.visuals().text_color();
    let strong = ui.visuals().strong_text_color();
    let (grey, force, border) = (paint("grey"), paint("force"), paint("cell_border"));
    let measure = |t: &str| ui.fonts_mut(|f| f.layout_no_wrap(t.to_string(), font.clone(), text).size().x);
    let pad = 6.0;
    let row_h = TEXT_PX + 2.0 * pad;
    let title_w = measure(&mat.symbol).max(measure(&mat.unit));
    let first_w = mat.rows.iter().map(|r| measure(r)).fold(title_w, f32::max) + 2.0 * pad;
    let col_w: Vec<f32> = (0..mat.cols.len())
        .map(|j| {
            mat.entries
                .iter()
                .map(|r| measure(&r[j]))
                .fold(measure(mat.cols[j]), f32::max)
                + 2.0 * pad
        })
        .collect();
    let head_h = if mat.unit.is_empty() {
        row_h
    } else {
        2.0 * TEXT_PX + 2.0 * pad
    };
    let w = first_w + col_w.iter().sum::<f32>();
    let h = head_h + row_h * mat.rows.len() as f32;
    let (rect, response) = ui.allocate_exact_size(vec2(w, h), Sense::hover());
    let words = {
        let rows: Vec<String> = mat.entries.iter().map(|r| r.join(", ")).collect();
        let unit = if mat.unit.is_empty() {
            String::new()
        } else {
            format!(" ({})", mat.unit)
        };
        format!("{}{unit} = [{}]", mat.symbol, rows.join("; "))
    };
    response.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Label, true, &words));
    rich::tip(response, MATRICES_TIP);
    let painter = ui.painter_at(rect.expand(1.0));
    let stroke = Stroke::new(1.0, border);
    let cell = |x: f32, y: f32, cw: f32, ch: f32| Rect::from_min_size(pos2(x, y), vec2(cw, ch));
    // the corner: the symbol, its unit under it
    let corner = cell(rect.left(), rect.top(), first_w, head_h);
    painter.rect_stroke(corner, 0.0, stroke, egui::StrokeKind::Inside);
    let title_y = if mat.unit.is_empty() {
        corner.center().y
    } else {
        corner.top() + pad + 0.5 * TEXT_PX
    };
    painter.text(
        pos2(corner.center().x, title_y),
        Align2::CENTER_CENTER,
        &mat.symbol,
        font.clone(),
        strong,
    );
    if !mat.unit.is_empty() {
        painter.text(
            pos2(corner.center().x, corner.bottom() - pad - 0.5 * TEXT_PX),
            Align2::CENTER_CENTER,
            &mat.unit,
            font.clone(),
            text,
        );
    }
    let mut x = rect.left() + first_w;
    for (j, name) in mat.cols.iter().enumerate() {
        let c = cell(x, rect.top(), col_w[j], head_h);
        painter.rect_stroke(c, 0.0, stroke, egui::StrokeKind::Inside);
        painter.text(c.center(), Align2::CENTER_CENTER, *name, font.clone(), strong);
        x += col_w[j];
    }
    let marked = mat.marked();
    for (i, name) in mat.rows.iter().enumerate() {
        let y = rect.top() + head_h + row_h * i as f32;
        let c = cell(rect.left(), y, first_w, row_h);
        painter.rect_stroke(c, 0.0, stroke, egui::StrokeKind::Inside);
        painter.text(c.center(), Align2::CENTER_CENTER, *name, font.clone(), strong);
        let mut x = rect.left() + first_w;
        for (j, entry) in mat.entries[i].iter().enumerate() {
            let c = cell(x, y, col_w[j], row_h);
            let mut pair = [mat.row_groups[i], mat.col_groups[j]];
            pair.sort_unstable();
            painter.rect_filled(c, 0.0, paint(&format!("block_tints.{}|{}", pair[0], pair[1])));
            painter.rect_stroke(c, 0.0, stroke, egui::StrokeKind::Inside);
            let ink = if marked[i][j] {
                force
            } else if entry == "0" {
                grey
            } else {
                text
            };
            painter.text(
                pos2(c.right() - pad, c.center().y),
                Align2::RIGHT_CENTER,
                entry,
                font.clone(),
                ink,
            );
            x += col_w[j];
        }
    }
}

impl Default for BasesPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for BasesPage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, on: bool) {
        self.running = on;
        let t = self.t();
        self.scrub = (!on && self.live.record.len() > 1).then_some(t);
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
        self.apply_trial(&BasesTrial::default());
        self.trial_box.unpick();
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
            .downcast_ref::<BasesTrial>()
            .expect("Coordinates & bases' setup is its state");
        self.apply_trial(t);
    }

    fn step(&mut self, seconds: f64) {
        self.run_for(seconds);
    }

    fn frame(&mut self, dt: f64) {
        if !self.running {
            return;
        }
        let wanted = dt * SPEEDS[self.speed];
        let duration = wanted.min(self.budget.allows(wanted));
        let (began, before) = (Instant::now(), self.t());
        self.live.advance(duration);
        let ran = self.t() - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.measure();
        self.check_played();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = self.paint(theme);
        egui::Panel::left("bases controls")
            .resizable(true)
            .default_size(270.0)
            .size_range(230.0..=380.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        egui::Panel::right("bases tabs")
            .resizable(true)
            .default_size(460.0)
            .size_range(320.0..=640.0)
            .show(ui, |ui| self.tabs(ui, &paint));
        egui::CentralPanel::default().show(ui, |ui| self.center(ui, &paint));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_break_at_nans() {
        let n = f64::NAN;
        assert_eq!(pieces(&[0.0, 1.0, n, 2.0, 3.0], &[0.0, 1.0, n, 2.0, 3.0]).len(), 2);
    }
}
