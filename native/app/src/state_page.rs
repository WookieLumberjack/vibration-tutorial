//! State-space modes, ported (#689 item 14, port step 3): the last page's two masses, their state (x, ẋ) four
//! numbers shown two at a time on two planes in the basis the reader picks, as `gui/state_space.py` is. The masses
//! are stepped exactly as they run (`vib_models::live_bases`, the last page's run); what each panel shows is
//! `vib_models::state_space_views`' (golden-checked against the Python); this binds the controls to the state
//! (`StateTrial`) and draws.
//!
//! Left: the masses' boxes, the planes' basis, where to start the masses, then the Things to try
//! (`native/data/state_page.json`, the Python's). Center: the two masses between their walls (`bases_drawn`: pluck
//! a mass, or drag its grips), the (x₁, x₂) plane with the state-space modes' shapes, the two planes of the state's
//! coordinate pairs (drag to set a pair), the run's speed and clock, and the four coordinates against time. Right:
//! Matrices (the basis's pairs as shapes, dragged in your own basis, then the steps from M, C, K to T⁻¹AT or Y⁻¹AY as
//! labeled tables), Sizes (each pair's size on a log axis in both modal bases) and Theory.
//!
//! Working on it: `tests/state_page.rs` runs it headless (started, plucked, gripped, a pair set on its plane, your
//! own shapes dragged and snapped, every control named).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Align2, Color32, Stroke};
use egui_plot::{PlotBounds, PlotPoint, PlotPoints, Polygon, Text, VLine};
use serde_json::Value;
use vib_models::bases::TwoMass;
use vib_models::bases_trials::{MM, grip};
use vib_models::live_bases::{self as lb, LiveBases};
use vib_models::plot::Curve;
use vib_models::state_modes::M4;
use vib_models::state_space_trials::{
    BASIS_NAMES, BUTTONS, FLOOR, OWN, REACH, STARTS, StateTrial, TAB_MATRICES, TAB_SIZES, WRITTEN,
};
use vib_models::state_space_views::{
    self as sv, Grid, MatricesView, PairShape, SHAPE_KEYS, SHAPE_TITLES, XPlane, basis_of, labels, matrices_view,
    pair_shapes, pairs, place, sizes, sizes_note, snap, start_conditions, start_note, start_state, x_plane,
};
use vib_models::stepping::Budget;
use vib_models::text::number;

use crate::bases_drawn::{ChainPaint, ChainView, Did};
use crate::bases_page::theme_paint;
use crate::controls;
use crate::data::ThemeData;
use crate::page::Page;
use crate::plots::{self, line, still};
use crate::present;
use crate::rich;
use crate::sdof_page::{SPEEDS, speed_text};
use crate::trials::{Run, TrialBox};

pub(crate) const DATA: &str = include_str!("../../data/state_page.json");

pub const TABS: [&str; 3] = ["Matrices", "Sizes", "Theory"];
pub const STRIP_SECONDS: f64 = 8.0; // the coordinates' and the Sizes tab's window
const TRAIL_SECONDS: f64 = 2.0; // the planes' paths
const STEP: f64 = 0.2; // s: a test's step's slice
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const OWN_HEIGHT: f32 = 200.0; // px: your own basis's drag plots
const SMALLEST: f64 = 1.0; // mm: a pair's plane zooms in no further than ±this
const GAP: f32 = 6.0; // px between the planes
const RING: f64 = 0.09; // of a shape plot's half-width: the ring round m₂'s arrowhead a press takes
const SYSTEM_FIELDS: [&str; 6] = ["m1", "m2", "k1", "k2", "k3", "c"];

const COORDS_TIP: &str = "<p>The state's four coordinates in the basis picked, the last 8 s (mm): each pair a thick \
line and a thin one, in its plane's color. Switch the basis and the whole trace is described again: the motion didn't \
change. A dashed line marks a change of the masses, springs or dampers. Paused, drag the line at the end back to see \
the masses then.</p>";
const MATRICES_TIP: &str = "<p>The steps from the masses' matrices to the state's: M, C and K make A, the state \
matrix of ż = Az. The basis T has the basis's state vectors as its columns, two to a plane (the last page's V, for \
the state): z = Tw, so Tẇ = ATw, and ẇ alone takes T⁻¹: T⁻¹AT. The last page's Vᵀ was a choice (any matrix on the \
left keeps MVq̈ + CVq̇ + KVq = 0 true, and Vᵀ keeps it symmetric); here there's none. Its 2×2 blocks off the diagonal \
are the coupling between the pairs, in red where it isn't zero. The modes' λ, frequencies and damping ratios \
underneath are the same in every basis.</p>";
const SIZES_TIP: &str = "<p>Each pair's size, √(a² + b²), on a log axis, in two bases at once whatever the planes \
show: the modes of M and K (thin) and A's own modes (thick). A state-space mode's size falls as e^(σt), a straight \
line here; a mode of M and K started at zero climbs when the dampers couple it to the other.</p>";
const OWN_TIP: &str = "<p>Your guess at this mode's shape: m₁'s part is the unit arrow along Re, and m₂'s the arrow \
you drag, its length m₂'s swing over m₁'s and its angle the phase between them. The dashed arrow is where it started, \
the mode of M and K's. The basis's pair for this mode is made from your shape as A's own are, Re and Im of [ψ; λψ], \
with the λ your shape asks for. Watch the red in T⁻¹AT under this mode's columns: it goes only at A's own shape.</p>";
const GAUGE_TIP: &str = "<p>How near your shape is to A's own mode, by the coupling it leaves: empty where you \
started (the mode of M and K's) or at 1 % of A's largest term if that's more (with no dampers the modes of M and K \
are A's own), full when the red in its columns is gone, each tenth of the coupling left a third of the way.</p>";
const PAIR_TIP: &str = "<p>Two of the state's four coordinates, a pair, in the basis picked on the left (mm), and \
the path they've traced. In the state-space modes each pair is one mode, and its point spirals in on its own. In the \
other bases the pairs are coupled, and a pair started at zero doesn't stay there.</p><p><b>Drag</b> to set this \
pair, the other kept, and let go to run on from there.</p>";
const SHAPE_TIP: &str = "<p>The masses' displacements, (x₁, x₂), as one point, and its path. The arrows are each \
state-space mode's shape, the real part of ψ thick and the imaginary part thin, and the dashed curve is the path the \
mode alone would trace: a line when the shape is real, an ellipse when it's complex.</p><p><b>Drag</b> to take the \
masses there from rest, and let go to pluck them.</p>";
const TRIALS_TIP: &str = "<p>Setups to come back to, each showing one idea from the notes. Once you've handled \
the masses, some ask you to predict what you'll see first.</p>";
const THEORY: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run \
bar, or F1.</p>";

/// A trial from the exported JSON (`core/plain.py`'s form of `StateTrial`).
pub fn trial(v: &Value) -> StateTrial {
    let d = StateTrial::default();
    let f = |k: &str, dv: f64| v[k].as_f64().unwrap_or(dv);
    let n = |k: &str| v[k].as_u64().map(|n| n as usize);
    let pair = |k: &str| match v[k].as_array() {
        Some(a) if a.len() == 2 => Some([a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0)]),
        _ => None,
    };
    StateTrial {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        m1: f("m1", d.m1),
        m2: f("m2", d.m2),
        k1: f("k1", d.k1),
        k2: f("k2", d.k2),
        k3: f("k3", d.k3),
        c: f("c", d.c),
        basis: n("basis").unwrap_or(d.basis),
        start: n("start"),
        tab: n("tab").unwrap_or(d.tab),
        written: n("written").unwrap_or(d.written),
        own1: pair("own1"),
        own2: pair("own2"),
    }
}

/// A grip's field in the state.
fn field<'a>(t: &'a mut StateTrial, name: &str) -> &'a mut f64 {
    match name {
        "m1" => &mut t.m1,
        "m2" => &mut t.m2,
        "k1" => &mut t.k1,
        "k2" => &mut t.k2,
        "k3" => &mut t.k3,
        _ => &mut t.c,
    }
}

/// An arrow from the origin to `tip` with a head `len` long (plot units), as pyqtgraph's ArrowItem draws one.
fn arrow(pu: &mut egui_plot::PlotUi, tip: [f64; 2], len: f64, color: Color32, width: f32, head: bool) {
    let n = tip[0].hypot(tip[1]);
    if n <= 0.0 {
        return;
    }
    let (ux, uy) = (tip[0] / n, tip[1] / n);
    let len = len.min(0.9 * n);
    let base = [tip[0] - len * ux, tip[1] - len * uy];
    let half = 0.32 * len; // tipAngle 36°: half-width tan 18° of its length
    let end = if head { base } else { tip };
    pu.line(
        egui_plot::Line::new("", PlotPoints::from(vec![[0.0, 0.0], end]))
            .color(color)
            .width(width),
    );
    if head {
        pu.polygon(
            Polygon::new(
                "",
                PlotPoints::from(vec![
                    tip,
                    [base[0] - half * uy, base[1] + half * ux],
                    [base[0] + half * uy, base[1] - half * ux],
                ]),
            )
            .fill_color(color)
            .stroke(Stroke::new(1.0, color)),
        );
    }
}

/// The planes' axes through the origin, ±`s`.
fn axes(pu: &mut egui_plot::PlotUi, s: f64, grey: Color32) {
    for pts in [
        vec![[-10.0 * s, 0.0], [10.0 * s, 0.0]],
        vec![[0.0, -10.0 * s], [0.0, 10.0 * s]],
    ] {
        pu.line(egui_plot::Line::new("", PlotPoints::from(pts)).color(grey).width(1.0));
    }
}

/// The point now, ringed in the background's color (`lesson.Dot`).
fn dot(pu: &mut egui_plot::PlotUi, at: [f64; 2], color: Color32, background: Color32) {
    pu.points(
        egui_plot::Points::new("", PlotPoints::from(vec![at]))
            .radius(6.5)
            .filled(true)
            .color(background),
    );
    pu.points(
        egui_plot::Points::new("", PlotPoints::from(vec![at]))
            .radius(5.0)
            .filled(true)
            .color(color),
    );
}

/// A pair plane's half-width (mm) for a path reaching `reach`: at least ±`SMALLEST`, grown at once, shrunk only
/// past half its size (`PairPlane.fit`).
pub fn fit(span: f64, reach: f64) -> f64 {
    let want = (reach * 1.15).max(SMALLEST);
    if want > span || want < 0.45 * span { want } else { span }
}

/// What the hand did on one of the planes this frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PlaneDid {
    Grabbed(usize),          // 0: the masses' plane; 1, 2: a pair's
    Pulled(usize, f64, f64), // where to (mm), within reach
    LetGo,
}

pub struct StatePage {
    pub live: LiveBases,
    pub state: StateTrial, // the controls' values and your own shapes: what Defaults and a practice spec read
    pub trials: Vec<StateTrial>,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    pub running: bool,
    pub chain: ChainView,
    pub speed: usize,
    handled_at: Option<f64>,
    grip_start: f64,
    pub lit: Option<usize>, // the pair whose shape was dragged last: its columns lit in T and T⁻¹AT
    w_held: [f64; 4],       // the coordinates when a pair was taken (mm): the other pair stays there
    started: Option<(usize, TwoMass)>, // the last start and the system it started on
    pub spans: [f64; 2],    // each pair plane's half-width (mm)
    plane_hand: Option<usize>,
    own_hand: Option<usize>,
    budget: Budget,
    pub scrub: Option<f64>,
}

impl StatePage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/state_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<StateTrial> = list.iter().map(trial).collect();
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
        let state = StateTrial::default();
        let mut page = Self {
            live: LiveBases::new(state.system(), lb::CAPACITY),
            state,
            trials,
            trial_box,
            tips,
            running: false,
            chain: ChainView::default(),
            speed: 3,
            handled_at: None,
            grip_start: 0.0,
            lit: None,
            w_held: [0.0; 4],
            started: None,
            spans: [REACH * MM; 2],
            plane_hand: None,
            own_hand: None,
            budget: Budget::default(),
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

    /// T: the planes' basis, as picked (your own from your shapes).
    pub fn basis(&self) -> M4 {
        basis_of(&self.live.system, self.state.basis, self.state.own())
    }

    /// A setup: the masses, springs, dampers and basis as it says, the run from rest, then started from `start`.
    pub fn apply_trial(&mut self, t: &StateTrial) {
        self.state = StateTrial {
            name: String::new(),
            note: String::new(),
            ..t.clone()
        };
        self.lit = None;
        self.push_system();
        self.reset_run();
        self.handled_at = None;
        if let Some(start) = t.start {
            self.start(start);
        }
    }

    /// Start the masses from `STARTS[which]` and let them go.
    pub fn start(&mut self, which: usize) {
        let (x, v) = start_state(&self.live.system, which);
        self.started = Some((which, self.live.system));
        self.scrub = None;
        self.live.hold_state(x, v);
        self.let_go();
    }

    /// Back to rest at t = 0, waiting for Start.
    fn reset_run(&mut self) {
        self.live.reset();
        self.scrub = None;
        self.started = None;
        self.running = false;
        self.budget.forget();
        self.spans = [REACH * MM; 2];
    }

    fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.t());
        }
    }

    /// The live run to the controls: the masses, springs and dampers (a live change).
    fn push_system(&mut self) {
        let s = self.state.system();
        self.live.set_system(s);
        self.chain.set_values(s.m1, s.m2, s.k1, s.k2, s.k3, s.c);
    }

    fn check_played(&mut self) {
        if let Some(at) = self.handled_at
            && self.t() - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    fn let_go(&mut self) {
        self.live.let_go();
        self.running = true; // a pluck sets it going
    }

    /// Run on by `duration` s of simulated time at once (tests and the parity check).
    pub fn run_for(&mut self, duration: f64) {
        let end = self.t() + duration;
        while self.t() < end - 1e-9 && self.live.held.is_none() {
            self.live.advance((end - self.t()).min(STEP) + 1e-12);
            self.fit_planes(None);
        }
        self.check_played();
    }

    /// Your shape for mode `r` dragged to m₂'s phasor at (x, y): snapped onto A's own when near it.
    pub fn own_dragged(&mut self, r: usize, x: f64, y: f64) {
        let s = self.live.system;
        let mut ratios = sv::own_ratios(&s, self.state.own());
        ratios[r] = snap(&s, r, faer::c64::new(x, y));
        self.state = std::mem::take(&mut self.state).with_own(Some(ratios));
        self.lit = Some(r);
        self.handled();
    }

    fn own_reset(&mut self) {
        self.state = std::mem::take(&mut self.state).with_own(None);
        self.lit = None;
    }

    /// A pair's plane dragged to (a, b) (mm): that pair set there, the other kept, held as it was.
    pub fn pair_pulled(&mut self, pair: usize, a: f64, b: f64) {
        let (x, v) = place(&self.basis(), &self.w_held, pair, a, b);
        self.live.hold_state(x, v);
    }

    /// A pair's plane taken: the coordinates as they are, the other pair to keep.
    pub fn pair_grabbed(&mut self) {
        self.grabbed();
        self.w_held = pairs(&self.basis(), &[self.live.x()], &[self.live.v()])[0];
    }

    fn grabbed(&mut self) {
        self.scrub = None;
        self.handled();
        self.started = None; // a hand's start, not a button's
    }

    // ------------------------------------------------------------- the left: the controls

    fn controls(&mut self, ui: &mut egui::Ui) {
        let tips: HashMap<&str, String> = SYSTEM_FIELDS
            .into_iter()
            .chain(["basis", "start"])
            .map(|k| (k, self.tip(k)))
            .collect();
        ui.strong("Two masses");
        let mut changed = false;
        egui::Grid::new("masses").num_columns(2).show(ui, |ui| {
            let s = &mut self.state;
            changed |= controls::number(ui, "Mass m₁:", &mut s.m1, (0.05, 100.0), 3, " kg", &tips["m1"]);
            changed |= controls::number(ui, "Mass m₂:", &mut s.m2, (0.05, 100.0), 3, " kg", &tips["m2"]);
            changed |= controls::number(ui, "Spring k₁:", &mut s.k1, (1.0, 1e5), 1, " N/m", &tips["k1"]);
            changed |= controls::number(ui, "Coupling k₂:", &mut s.k2, (0.0, 1e5), 1, " N/m", &tips["k2"]);
            changed |= controls::number(ui, "Spring k₃:", &mut s.k3, (1.0, 1e5), 1, " N/m", &tips["k3"]);
            changed |= controls::number(ui, "Each damper c:", &mut s.c, (0.0, 100.0), 3, " N·s/m", &tips["c"]);
        });
        if changed {
            self.handled();
            self.push_system();
        }
        ui.separator();
        ui.strong("The planes' coordinates");
        let before = self.state.basis;
        let combo = egui::ComboBox::from_id_salt("basis")
            .selected_text(BASIS_NAMES[self.state.basis])
            .width(ui.available_width() - 8.0)
            .show_ui(ui, |ui| {
                for (i, name) in BASIS_NAMES.iter().enumerate() {
                    ui.selectable_value(&mut self.state.basis, i, *name);
                }
            })
            .response;
        combo.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "The planes' coordinates"));
        rich::tip(combo, &tips["basis"]);
        if self.state.basis != before {
            self.handled();
            self.lit = None;
        }
        ui.separator();
        ui.strong("Start from");
        let s = self.live.system;
        ui.horizontal_wrapped(|ui| {
            for (i, name) in STARTS[..BUTTONS].iter().enumerate() {
                let tip = format!("{}<p>{name} now: {}</p>", tips["start"], start_conditions(&s, i));
                let b = ui.button(*name);
                let clicked = b.clicked();
                rich::tip(b, &tip);
                if clicked {
                    self.handled();
                    self.start(i);
                }
            }
        });
        if let Some((which, at)) = self.started {
            // as it was when it started: the masses or springs changed since don't rewrite it
            rich::label(ui, &start_note(&at, which, self.state.basis, self.state.own()), true);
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

    /// The state shown: now, or at the moment scrubbed back to (`_on_scrubbed`, linear between samples).
    fn shown(&self, scrubbed: Option<f64>) -> ([f64; 2], [f64; 2]) {
        match scrubbed {
            Some(t) if !self.live.record.is_empty() => {
                let z = [0, 1, 2, 3].map(|c| self.live.record.interp(c, t).unwrap_or(0.0));
                ([z[0], z[1]], [z[2], z[3]])
            }
            _ => (self.live.x(), self.live.v()),
        }
    }

    /// The window's samples: t, x and v.
    fn window(&self) -> (Vec<f64>, Vec<[f64; 2]>, Vec<[f64; 2]>) {
        let r = &self.live.record;
        let from = r.window_start(STRIP_SECONDS);
        let t = r.t.range(from..).copied().collect();
        let x = r.rows.range(from..).map(|y| [y[0], y[1]]).collect();
        let v = r.rows.range(from..).map(|y| [y[2], y[3]]).collect();
        (t, x, v)
    }

    /// Where the planes' paths run in the window `t`: `TRAIL_SECONDS` back from `end` (now), not past the last
    /// change while it runs (`_since`).
    fn trail_range(&self, t: &[f64], end: Option<f64>) -> (usize, usize) {
        if t.is_empty() {
            return (0, 0);
        }
        let stop = match end {
            None => t.len(),
            Some(e) => t.partition_point(|s| *s <= e),
        };
        let stop_t = end.unwrap_or(t[t.len() - 1]);
        let since = if end.is_none() { self.live.changed_at } else { 0.0 };
        let start = t
            .partition_point(|s| *s < stop_t - TRAIL_SECONDS)
            .max(t.partition_point(|s| *s < since));
        (start.min(stop), stop)
    }

    /// Each pair plane zoomed to its path and point (`PairPlane.show_motion`).
    fn fit_planes(&mut self, scrubbed: Option<f64>) {
        let (t, x, v) = self.window();
        let (x_now, v_now) = self.shown(scrubbed);
        let b = self.basis();
        let (i0, stop) = self.trail_range(&t, scrubbed);
        let w = pairs(&b, &x[i0..stop], &v[i0..stop]);
        let now = pairs(&b, &[x_now], &[v_now])[0];
        for r in 0..2 {
            let reach = w
                .iter()
                .chain(std::iter::once(&now))
                .map(|w| w[2 * r].abs().max(w[2 * r + 1].abs()))
                .fold(0.0, f64::max);
            self.spans[r] = fit(self.spans[r], reach);
        }
    }

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let scrubbed = self.scrub.filter(|t| *t < self.t() - 1e-9);
        let (x, v) = self.shown(scrubbed);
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
        let side = ((ui.available_width() - 2.0 * GAP) / 3.0).max(120.0);
        // the planes are square: the height they leave goes 2 : 2 to the masses (at most 240 px) and the plot
        let rest = (ui.available_height() - side - 110.0).max(200.0);
        let chain_h = (rest / 2.0).clamp(90.0, 240.0);
        let did = self.chain.ui(ui, chain_h, &chain_paint);
        self.chain_hand(did);
        self.fit_planes(scrubbed);
        let s = self.live.system;
        let xp = x_plane(&s);
        let (t, xs, vs) = self.window();
        let b = self.basis();
        let w = pairs(&b, &xs, &vs);
        let (i0, stop) = self.trail_range(&t, scrubbed);
        let now = pairs(&b, &[x], &[v])[0];
        let names = labels(&s, self.state.basis);
        let mut did = Vec::new();
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = GAP;
            let trail: Vec<[f64; 2]> = xs[i0..stop].iter().map(|x| [x[0] * MM, x[1] * MM]).collect();
            did.extend(self.shape_plane(ui, side, &xp, trail, [x[0] * MM, x[1] * MM], paint));
            for r in 0..2 {
                let trail: Vec<[f64; 2]> = w[i0..stop].iter().map(|w| [w[2 * r], w[2 * r + 1]]).collect();
                let at = [now[2 * r], now[2 * r + 1]];
                did.extend(self.pair_plane(ui, side, r, &names[r], trail, at, paint));
            }
        });
        self.plane_hand_did(did);
        rich::label(ui, &xp.note, true);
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
        let h = (ui.available_height() - 24.0).max(110.0);
        let series: Vec<String> = names
            .iter()
            .flat_map(|l| [l.x.clone(), l.y.split("  ").next().unwrap_or_default().to_string()])
            .collect();
        self.time_plot(ui, h, paint, scrubbed, &t, &w, &series);
        rich::label(ui, &self.readout(), false);
    }

    fn chain_hand(&mut self, did: Vec<Did>) {
        for d in did {
            match d {
                Did::Grabbed(_) => self.grabbed(),
                Did::Pulled(i, x) => {
                    let mut now = self.live.x();
                    now[i] = x;
                    self.live.hold(now);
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

    fn plane_hand_did(&mut self, did: Vec<PlaneDid>) {
        for d in did {
            match d {
                PlaneDid::Grabbed(0) => self.grabbed(),
                PlaneDid::Grabbed(_) => self.pair_grabbed(),
                PlaneDid::Pulled(0, x1, x2) => self.live.hold([x1 / MM, x2 / MM]),
                PlaneDid::Pulled(p, a, b) => self.pair_pulled(p - 1, a, b),
                PlaneDid::LetGo => self.let_go(),
            }
        }
    }

    /// A square plane `side` px, its title painted over it (pyqtgraph's title; no text a screen reader reads but
    /// its name), the hand's press, drag and release in plot units.
    #[allow(clippy::type_complexity)]
    fn square<'a>(
        ui: &mut egui::Ui,
        id: &str,
        side: f32,
        title: &str,
        axes: (&str, &str),
        span: f64,
        build: impl FnOnce(&mut egui_plot::PlotUi<'a>) + 'a,
    ) -> (egui::Response, Option<PlotPoint>, Option<PlotPoint>, bool) {
        let title_h = 20.0;
        let pressed = ui.input(|i| i.pointer.press_origin());
        let out = ui
            .allocate_ui(egui::vec2(side, side), |ui| {
                ui.set_width(side);
                ui.vertical_centered(|ui| {
                    let (rect, _) = ui.allocate_exact_size(egui::vec2(side, title_h), egui::Sense::hover());
                    // shrunk to its plane's width and kept on it (#950 A11: side by side, the titles ran together)
                    let painter = ui.painter_at(rect);
                    let full = egui::FontId::proportional(crate::look::TEXT_PX + 2.0);
                    let color = ui.visuals().text_color();
                    let w = painter.layout_no_wrap(title.to_string(), full.clone(), color).size().x;
                    let font = egui::FontId::proportional(full.size * ((side - 4.0) / w).clamp(0.6, 1.0));
                    painter.text(rect.center(), Align2::CENTER_CENTER, title, font, color);
                    let s = span * 1.02;
                    still(ui, id, side - title_h, axes.0, axes.1)
                        .x_unprefixed()
                        .y_unprefixed()
                        .with(|plot| plot.data_aspect(1.0).show_grid(false).width(side))
                        .show(ui, move |pu| {
                            pu.set_plot_bounds(PlotBounds::from_min_max([-s, -s], [s, s]));
                            build(pu);
                            let r = pu.response();
                            let started = r
                                .drag_started()
                                .then(|| pressed.map(|p| pu.plot_from_screen(p)))
                                .flatten();
                            let now = (r.dragged() || r.drag_started())
                                .then(|| pu.pointer_coordinate())
                                .flatten();
                            (started, now, r.drag_stopped())
                        })
                })
                .inner
            })
            .inner;
        let (started, now, stopped) = out.inner;
        (out.response, started, now, stopped)
    }

    /// The (x₁, x₂) plane: the modes' shapes and ellipses, the path and the point (`ShapePlane`).
    fn shape_plane(
        &mut self,
        ui: &mut egui::Ui,
        side: f32,
        xp: &XPlane,
        trail: Vec<[f64; 2]>,
        at: [f64; 2],
        paint: &dyn Fn(&str) -> Color32,
    ) -> Vec<PlaneDid> {
        let span = REACH * MM;
        let (grey, strong, background) = (paint("grey"), paint("strong"), paint("background"));
        let mass = [paint("mass.0"), paint("mass.1")];
        let shapes = xp.shapes.clone();
        let (response, started, now, stopped) = Self::square(
            ui,
            "masses plane",
            side,
            "The masses",
            ("x₁ (mm)", "x₂ (mm)"),
            span,
            move |pu| {
                axes(pu, span, grey);
                for (i, sh) in shapes.iter().enumerate() {
                    let ellipse: Vec<[f64; 2]> =
                        sh.ellipse.0.iter().zip(&sh.ellipse.1).map(|(a, b)| [*a, *b]).collect();
                    pu.line(
                        egui_plot::Line::new("", PlotPoints::from(ellipse))
                            .color(mass[i])
                            .width(1.2)
                            .style(egui_plot::LineStyle::Dashed { length: 5.0 }),
                    );
                    arrow(pu, sh.re, 0.0, mass[i], 3.0, false);
                    arrow(pu, sh.im, 0.0, mass[i], 1.5, false);
                    let name = format!("mode {}", i + 1);
                    crate::shown::record("label", &name);
                    pu.text(
                        Text::new("", PlotPoint::new(sh.re[0] * 0.6 + 1.0, sh.re[1] * 0.6 + 1.0), name)
                            .color(mass[i])
                            .anchor(Align2::LEFT_BOTTOM),
                    );
                }
                if trail.len() > 1 {
                    pu.line(
                        egui_plot::Line::new("", PlotPoints::from(trail))
                            .color(strong)
                            .width(1.2),
                    );
                }
                dot(pu, at, strong, background);
            },
        );
        rich::tip(response.clone(), SHAPE_TIP);
        plots::named(
            &response,
            "The plane of the two masses' displacements, with the state-space modes' shapes",
        );
        let mut did = Vec::new();
        if let Some(p) = started
            && p.x.abs() <= span * 1.1
            && p.y.abs() <= span * 1.1
        {
            self.plane_hand = Some(0);
            did.push(PlaneDid::Grabbed(0));
        }
        if self.plane_hand == Some(0) {
            if let Some(p) = now {
                did.push(PlaneDid::Pulled(0, p.x.clamp(-span, span), p.y.clamp(-span, span)));
            }
            if stopped {
                self.plane_hand = None;
                did.push(PlaneDid::LetGo);
            }
        }
        did
    }

    /// One pair of the coordinates: its path and point, zoomed to them (`PairPlane`).
    #[allow(clippy::too_many_arguments)]
    fn pair_plane(
        &mut self,
        ui: &mut egui::Ui,
        side: f32,
        r: usize,
        l: &sv::PlaneLabels,
        trail: Vec<[f64; 2]>,
        at: [f64; 2],
        paint: &dyn Fn(&str) -> Color32,
    ) -> Vec<PlaneDid> {
        let span = self.spans[r];
        let (grey, background) = (paint("grey"), paint("background"));
        let color = paint(&format!("mass.{r}"));
        let (ax, ay) = (format!("{} (mm)", l.x), format!("{} (mm)", l.y));
        let (response, started, now, stopped) = Self::square(
            ui,
            &format!("pair plane {r}"),
            side,
            &l.title,
            (&ax, &ay),
            span,
            move |pu| {
                axes(pu, span, grey);
                if trail.len() > 1 {
                    pu.line(
                        egui_plot::Line::new("", PlotPoints::from(trail))
                            .color(color)
                            .width(1.5),
                    );
                }
                dot(pu, at, color, background);
            },
        );
        rich::tip(response.clone(), PAIR_TIP);
        plots::named(&response, &format!("The state's coordinate pair {}", r + 1));
        let mut did = Vec::new();
        if started.is_some() {
            self.plane_hand = Some(r + 1); // anywhere on it: a pair can be put anywhere, and the plane follows
            did.push(PlaneDid::Grabbed(r + 1));
        }
        if self.plane_hand == Some(r + 1) {
            let s = REACH * MM;
            if let Some(p) = now {
                did.push(PlaneDid::Pulled(r + 1, p.x.clamp(-s, s), p.y.clamp(-s, s)));
            }
            if stopped {
                self.plane_hand = None;
                did.push(PlaneDid::LetGo);
            }
        }
        did
    }

    #[allow(clippy::too_many_arguments)]
    fn time_plot(
        &mut self,
        ui: &mut egui::Ui,
        h: f32,
        paint: &dyn Fn(&str) -> Color32,
        scrubbed: Option<f64>,
        t: &[f64],
        w: &[[f64; 4]],
        names: &[String],
    ) {
        let end = self.t();
        let curves: Vec<Curve> = (0..4)
            .map(|k| Curve::new(t.to_vec(), w.iter().map(|row| row[k]).collect()))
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
        let names = names.to_vec();
        let response = still(ui, "coordinates", h, "Time (s)", "Coordinates (mm)")
            .y_unprefixed()
            .legend()
            .show(ui, move |p| {
                p.set_plot_bounds_x(x0..=x1);
                for (k, c) in curves.iter().enumerate() {
                    // a pair's second coordinate thin, not dashed (a dashed curve costs a frame's time)
                    p.line(line(&names[k], c, mass[k / 2], if k % 2 == 1 { 1.0 } else { 2.5 }, lin));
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
        let x = live.x().map(|x| x * MM);
        if live.held.is_some() {
            return format!(
                "Held at x = ({}, {}) mm: let go to run on from there.",
                number(x[0], 3),
                number(x[1], 3)
            );
        }
        if live.record.len() < 2 {
            return "Start the masses from the left, drag a point on a plane, or pluck a mass.".into();
        }
        let w = pairs(&self.basis(), &[live.x()], &[live.v()])[0];
        let (a, b) = (w[0].hypot(w[1]), w[2].hypot(w[3]));
        let tiny = 1e-9 * a.max(b).max(1e-300); // a pair started at zero stays at rounding's size: shown as 0
        let shown = |s: f64| number(if s > tiny { s } else { 0.0 }, 3);
        format!(
            "x = ({}, {}) mm; the pairs' sizes {} and {} mm.",
            number(x[0], 3),
            number(x[1], 3),
            shown(a),
            shown(b)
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
                egui::ScrollArea::vertical()
                    .id_salt("matrices")
                    .auto_shrink(false)
                    .show(ui, |ui| self.matrices_tab(ui, paint));
            }
            TAB_SIZES => self.sizes_tab(ui, paint),
            _ => {
                rich::label(ui, THEORY, false);
            }
        }
    }

    fn matrices_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let s = self.live.system;
        let which = self.state.basis;
        let mine = which == OWN;
        let shapes = pair_shapes(&s, which, self.state.own(), self.state.written);
        ui.strong(SHAPE_TITLES[which]);
        rich::label(ui, SHAPE_KEYS[which], true);
        let mut dragged = None;
        ui.columns(2, |cols| {
            for (r, (ui, o)) in cols.iter_mut().zip(&shapes).enumerate() {
                // not justified: a column's layout is, and a wrapped label in one is spread to its width
                ui.vertical(|ui| self.shape_column(ui, r, o, paint, &mut dragged));
            }
        });
        if let Some((r, at)) = dragged {
            self.own_dragged(r, at.x, at.y);
        }
        if mine {
            let b = ui.button("Back to the modes of M and K");
            let clicked = b.clicked();
            rich::tip(
                b,
                "<p>Your shapes back where they started: the modes of M and K's real shapes.</p>",
            );
            if clicked {
                self.own_reset();
            }
        }
        ui.separator();
        ui.horizontal_wrapped(|ui| {
            ui.strong("The basis written");
            let combo = egui::ComboBox::from_id_salt("written")
                .selected_text(WRITTEN[self.state.written])
                .show_ui(ui, |ui| {
                    for (i, name) in WRITTEN.iter().enumerate() {
                        ui.selectable_value(&mut self.state.written, i, *name);
                    }
                })
                .response;
            combo.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "The basis written"));
            rich::tip(combo, &self.tip("written"));
        });
        let lit = if mine { self.lit } else { None };
        let m = matrices_view(&s, which, self.state.own(), lit, self.state.written);
        matrices_ui(ui, &m, paint);
    }

    /// One pair's column above the matrices: its shape, how near A's own (yours), what it passes on, its columns.
    fn shape_column(
        &mut self,
        ui: &mut egui::Ui,
        r: usize,
        o: &PairShape,
        paint: &dyn Fn(&str) -> Color32,
        dragged: &mut Option<(usize, PlotPoint)>,
    ) {
        if let Some(at) = self.shape_ui(ui, r, o, paint) {
            *dragged = Some((r, at));
        }
        if let Some(near) = o.closeness {
            let pct = (100.0 * near).round();
            let bar =
                ui.add(egui::ProgressBar::new(near as f32).text(format!("How near A's own: {} %", number(pct, 3))));
            let name = format!("How near your mode {} is to A's own", r + 1);
            bar.widget_info(move || egui::WidgetInfo::labeled(egui::Role::ProgressIndicator, true, &name));
            rich::tip(bar, GAUGE_TIP);
        }
        rich::label(ui, &o.note, true);
        rich::label(ui, &o.columns, true);
    }

    /// A pair as a shape (`_draw_own`): m₁'s unit arrow along Re, m₂'s beside it, where it started dashed; in your
    /// own basis m₂'s ringed to drag. Returns where it was dragged to.
    fn shape_ui(
        &mut self,
        ui: &mut egui::Ui,
        r: usize,
        o: &PairShape,
        paint: &dyn Fn(&str) -> Color32,
    ) -> Option<PlotPoint> {
        let (grey, strong) = (paint("grey"), paint("strong"));
        let mass = [paint("mass.0"), paint("mass.1")];
        let span = o.span;
        let o2 = o.clone();
        let side = ui.available_width().clamp(60.0, OWN_HEIGHT + 40.0);
        let (response, started, now, stopped) = Self::square(
            ui,
            &format!("shape {r}"),
            side.min(OWN_HEIGHT),
            &o.title,
            ("Re", "Im"),
            span / 1.02,
            move |pu| {
                let o = o2;
                let head = 0.15 * span;
                if let Some(start) = o.start {
                    pu.line(
                        egui_plot::Line::new("", PlotPoints::from(vec![[0.0, 0.0], [start, 0.0]]))
                            .color(grey)
                            .width(1.5)
                            .style(egui_plot::LineStyle::Dashed { length: 5.0 }),
                    );
                }
                let (a, b) = (o.m2[0], o.m2[1]);
                if a != 0.0 || b != 0.0 {
                    arrow(pu, [a, b], head, mass[1], 3.0, true);
                    let n = a.hypot(b);
                    let (px, py) = if a >= 0.0 { (-b / n, a / n) } else { (b / n, -a / n) };
                    crate::shown::record("label", "m₂");
                    pu.text(
                        Text::new(
                            "",
                            PlotPoint::new(a / 2.0 + 0.12 * span * px, b / 2.0 + 0.12 * span * py),
                            "m₂",
                        )
                        .color(mass[1]),
                    );
                }
                let m1 = o.m1[0];
                if m1 > 0.0 {
                    arrow(pu, [m1, 0.0], head, mass[0], 3.0, !o.m1_cut);
                    let (text, at, anchor) = if o.m1_cut {
                        ("m₁ (to 1) →", m1, Align2::RIGHT_TOP)
                    } else {
                        ("m₁", m1 / 2.0, Align2::CENTER_TOP)
                    };
                    crate::shown::record("label", text);
                    pu.text(
                        Text::new("", PlotPoint::new(at, -0.04 * span), text)
                            .color(mass[0])
                            .anchor(anchor),
                    );
                }
                if o.movable {
                    pu.points(
                        egui_plot::Points::new("", PlotPoints::from(vec![[a, b]]))
                            .radius(9.0)
                            .filled(false)
                            .color(strong),
                    );
                }
            },
        );
        rich::tip(response.clone(), OWN_TIP);
        plots::named(&response, &format!("Pair {}'s shape: m₂'s phasor beside m₁'s", r + 1));
        if let Some(p) = started
            && o.movable
            && (p.x - o.m2[0]).hypot(p.y - o.m2[1]) <= RING * span * 2.0
        {
            self.own_hand = Some(r);
        }
        let mut out = None;
        if self.own_hand == Some(r) {
            out = now;
            if stopped {
                self.own_hand = None;
            }
        }
        out
    }

    fn sizes_tab(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let (t, x, v) = self.window();
        let s = self.live.system;
        let sz = sizes(&s, &x, &v);
        let end = self.t();
        let (x0, x1) = ((end - STRIP_SECONDS).max(0.0), end.max(STRIP_SECONDS));
        let names = [
            "mode 1 of M and K",
            "mode 2 of M and K",
            "state-space mode 1",
            "state-space mode 2",
        ];
        let curves: Vec<Curve> = sz
            .undamped
            .iter()
            .chain(&sz.state)
            .map(|y| Curve::new(t.clone(), y.clone()))
            .collect();
        let mass = [paint("mass.0"), paint("mass.1")];
        let (lo, hi) = ((FLOOR * MM).log10(), (2.0 * REACH * MM).log10());
        let h = (ui.available_height() - 90.0).max(200.0);
        let response = still(ui, "sizes", h, "Time (s)", "Size (mm)")
            .logs(false, true)
            .legend()
            .show(ui, move |p| {
                p.set_plot_bounds_x(x0..=x1);
                p.set_plot_bounds_y(lo..=hi);
                for (k, c) in curves.iter().enumerate() {
                    p.line(line(
                        names[k],
                        c,
                        mass[k % 2],
                        if k < 2 { 1.0 } else { 2.5 },
                        (false, true),
                    ));
                }
            });
        rich::tip(response.response, SIZES_TIP);
        rich::label(ui, &sizes_note(&s), true);
    }
}

/// The Matrices tab's steps (`_matrices_html`): T and T⁻¹AT (or Y and Y⁻¹AY), the modes, then M, C and K, then A;
/// each matrix a table, its blocks tinted, a coupling term in color, the dragged pair's columns lit.
fn matrices_ui(ui: &mut egui::Ui, m: &MatricesView, paint: &dyn Fn(&str) -> Color32) {
    let muted = paint("muted");
    let step = |ui: &mut egui::Ui, text: &str| {
        ui.add_space(6.0);
        ui.label(egui::RichText::new(text).color(muted));
    };
    let row = |ui: &mut egui::Ui, grids: &[&Grid]| {
        ui.horizontal_wrapped(|ui| {
            for g in grids {
                grid_table(ui, g, paint);
                ui.add_space(10.0);
            }
        });
    };
    let first = if m.basis.symbol == "T" {
        "1. Each pair's two state vectors, Re and Im of [ψ; λψ] (above), as T's columns: z = Tw (the last page's x = \
         Vq, for the state). Then Tẇ = ATw, and ẇ alone takes T⁻¹: T⁻¹AT"
    } else {
        "1. The same basis written complex, as an eigensolver gives A's modes: each pair's y = [ψ; λψ] (above) and \
         its conjugate ȳ as Y's columns, z = Yp. Its coordinates come in conjugates, p = (w₁ − iw₂)/2, so z stays \
         real. Then Y⁻¹AY: diagonal, λ and λ̄, where the pair is A's own"
    };
    step(ui, first);
    row(ui, &[&m.basis, &m.product]);
    let lines = m.modes.iter().map(|l| format!("<br>{l}")).collect::<String>();
    rich::label(
        ui,
        &format!("<p>2. The modes, the same in every basis{lines}</p>"),
        false,
    );
    step(ui, "3. Where A comes from: the system, in x₁ and x₂");
    row(ui, &m.given.iter().collect::<Vec<_>>());
    step(ui, "4. The state z = (x₁, x₂, ẋ₁, ẋ₂): ż = Az");
    row(ui, &[&m.state]);
    rich::label(ui, &m.note, true);
}

/// One grid as a table (`tables::table`).
fn grid_table(ui: &mut egui::Ui, g: &Grid, paint: &dyn Fn(&str) -> Color32) {
    let lit = g.lit.map(|p| (2 * p, 2 * p + 1, paint(&format!("mass.{p}"))));
    let table = crate::tables::Table {
        symbol: &g.symbol,
        unit: &g.unit,
        entries: &g.entries,
        rows: g.rows.iter().map(String::as_str).collect(),
        cols: g.cols.iter().map(String::as_str).collect(),
        row_groups: &g.row_groups,
        col_groups: &g.col_groups,
        marked: &g.marked,
        lit,
        dim_from: None,
        tip: MATRICES_TIP,
    };
    crate::tables::table(ui, &table, paint);
}

impl Default for StatePage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for StatePage {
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
        self.apply_trial(&StateTrial::default());
        self.trial_box.unpick();
    }

    fn can_pluck(&self) -> bool {
        true
    }

    /// m₁ pulled out the most a pluck pulls, m₂ held at rest, as Coordinates & bases.
    fn pluck_hold(&mut self) {
        self.chain_hand(vec![Did::Grabbed(0)]);
        self.live.hold([vib_models::bases_trials::PLUCK, 0.0]);
    }

    fn pluck_release(&mut self) {
        self.chain_hand(vec![Did::LetGo]);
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
            .downcast_ref::<StateTrial>()
            .expect("State-space modes' setup is its state");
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
        crate::timing::stepping(|| self.live.advance(duration));
        let ran = self.t() - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.check_played();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = theme_paint(theme);
        present::left("state controls")
            .resizable(true)
            .default_size(270.0)
            .size_range(230.0..=380.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("state tabs")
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plane_grows_at_once_and_shrinks_past_half() {
        assert_eq!(fit(10.0, 20.0), 23.0);
        assert_eq!(fit(10.0, 6.0), 10.0);
        assert!((fit(10.0, 3.0) - 3.45).abs() < 1e-12);
        assert_eq!(fit(10.0, 0.0), SMALLEST);
    }
}
