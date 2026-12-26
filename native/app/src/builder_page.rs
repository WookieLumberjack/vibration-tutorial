//! Rotor builder, ported (#689 item 14, port step 3): build a rotor from shaft sections, disks, bearings and seals,
//! and run it live, as `gui/rotor_builder.py` does: spin it up through its criticals, push and tap it, change it as
//! it runs. The run is `vib_models::live_builder`'s; what each panel shows is `vib_models::builder_views`'
//! (golden-checked against the Python); this binds the controls to the state (`BuilderState`) and draws.
//!
//! Left: the picked part's boxes (a section's, a disk's, a bearing's and its pedestal's, a seal's), the model and
//! the run's, then Things to try (`native/data/rotor_builder_page.json`, the Python's) and a Challenge
//! (`challenge::ChallengeBox`, the page's specs). Center: the tools (the Hand
//! pushes and taps; the others build), the side view bending as it runs (`builder_drawn.rs`), the run's speed and
//! clock, the run in 3D beside the picked part cut free, and the modes at the speed now (a click starts one).
//! Right: Campbell (the sweep's branches, 1X and the criticals, each branch's ζ), Response (the steady unbalance
//! response at a node, the run's own points built on it), Assembly (the global matrix, the picked part's share
//! tinted) and Theory, which points to the notes.
//!
//! A change of values carries the motion on; a part added, moved or removed, a section split or the element count
//! stops it at rest. The sweeps (0.2 to 0.4 s) run on a worker thread after a control's change, at most one of
//! each kind at a time, the newest change's asked for once it's done and an older change's result dropped (the
//! Python's `Recompute`); a trial or a practice setup works its tab's out at once, as the Python's does.
//!
//! Working on it: `tests/builder_page.rs` runs it headless (a trial, a part built and moved, a push and a tap, a
//! box changed as it runs, Undo and Redo, the sweeps' tabs, a practice setup, every control named).

use std::collections::HashMap;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

use eframe::egui::{self, Color32, Key, Modifiers, vec2};
use egui_plot::{LineStyle, MarkerShape, PlotBounds, PlotPoints, VLine};
use faer::c64;
use serde_json::Value;
use vib_models::builder_views::{self as vb, Display};
use vib_models::fluid_bearing::JournalBearing;
use vib_models::frame::{MATERIALS, Material};
use vib_models::free_body::{FreeBody, force};
use vib_models::live_builder::LiveBuilder;
use vib_models::magnetic_bearing::MagneticBearing;
use vib_models::plot::Curve;
use vib_models::rotor_builder::{
    AnyPart, BEARING_KINDS, Bearing, BearingKind, DISC_LIBRARY, Disc, GAP, GRAVITY, MAX_ELEMENTS, Pedestal, RPM, Rotor,
    Seal, Section, Selection, THEORIES, Theory, film_state,
};
use vib_models::rotor_builder_sweep::Sweep;
use vib_models::rotor_builder_trials::{
    BuilderState, MATRICES, STARTS, Start, TAB_ASSEMBLY, TAB_CAMPBELL, TAB_RESPONSE,
};
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, fmt, number};

use crate::builder_drawn::{self as drawn, pieces};
use crate::challenge::ChallengeBox;
use crate::data::ThemeData;
use crate::look::color;
use crate::page::Page;
use crate::plane_body::{self, plane_free_body};
use crate::plots::{self, dashed, dots, line, still};
use crate::rich;
use crate::trials::{Ask, Run, TrialBox};

pub(crate) const DATA: &str = include_str!("../../data/rotor_builder_page.json");
pub const TABS: [&str; 4] = ["Campbell", "Response", "Assembly", "Theory"];
/// m: the spacings parts and cuts snap to.
pub const GRIDS: [f64; 5] = [0.005, 0.01, 0.025, 0.05, 0.1];
/// The run's speeds, × real time (`live_parts.SPEEDS`).
pub const SPEEDS: [f64; 6] = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0];
const REAL_TIME: usize = 3;
const WORKING: &str = "Sweeping to the top speed…";
/// The modes' table is worked out again once the speed has moved this share since, and at most every
/// `TABLE_EVERY` s.
const MODES_AGAIN: f64 = 0.03;
const TABLE_EVERY: f64 = 0.2;
const STEP: f64 = 0.05; // s: a test's step's slice
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const TEXT_EVERY: f64 = 0.1; // s between rewrites of the free body's sizes
const THEORY_TEXT: &str = "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the \
run bar, or F1.</p><p>They are the Python app's, exported as HTML (<i>scripts/export_notes.py</i>).</p>";
const EMPTY_NOTE: &str = "Nothing picked: pick the Select tool and click a section or a part.";
const DELETE_TIP: &str = "<p>Remove the picked section or part. Del does it too.</p>";

/// The side view's tools (`rotor_builder_views.Tool`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    Hand,
    Select,
    Split,
    Disc,
    Bearing,
    Seal,
}

pub const TOOLS: [Tool; 6] = [
    Tool::Hand,
    Tool::Select,
    Tool::Split,
    Tool::Disc,
    Tool::Bearing,
    Tool::Seal,
];

impl Tool {
    pub fn name(self) -> &'static str {
        match self {
            Tool::Hand => "Hand",
            Tool::Select => "Select",
            Tool::Split => "Split",
            Tool::Disc => "Disk",
            Tool::Bearing => "Bearing",
            Tool::Seal => "Seal",
        }
    }

    /// The kind of part it puts on the shaft.
    fn part(self) -> Option<&'static str> {
        match self {
            Tool::Disc => Some("disc"),
            Tool::Bearing => Some("bearing"),
            Tool::Seal => Some("seal"),
            _ => None,
        }
    }
}

// ------------------------------------------------------------------ the exported data

fn number_of(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.0)
}

fn material(v: &Value) -> Material {
    let name = v["name"].as_str().unwrap_or("Steel");
    MATERIALS
        .iter()
        .copied()
        .find(|m| m.name == name)
        .unwrap_or(MATERIALS[0])
}

/// A rotor from its plain form (`core/plain.py`'s, as the export writes it).
pub fn rotor_of(v: &Value) -> Rotor {
    let list = |k: &str| v[k].as_array().cloned().unwrap_or_default();
    let f = |o: &Value, k: &str| number_of(&o[k]);
    Rotor {
        sections: list("sections")
            .iter()
            .map(|s| {
                Section::new(
                    f(s, "length"),
                    f(s, "outer"),
                    f(s, "inner"),
                    material(&s["material"]),
                    f(s, "elements") as usize,
                )
            })
            .collect(),
        discs: list("discs")
            .iter()
            .map(|d| Disc {
                z: f(d, "z"),
                mass: f(d, "mass"),
                ip: f(d, "ip"),
                id: f(d, "id"),
                diameter: f(d, "diameter"),
                thickness: f(d, "thickness"),
                name: d["name"].as_str().unwrap_or("Custom").into(),
                unbalance: f(d, "unbalance"),
                unbalance_angle: f(d, "unbalance_angle"),
            })
            .collect(),
        bearings: list("bearings")
            .iter()
            .map(|b| {
                let (j, m) = (&b["film"], &b["magnet"]);
                Bearing {
                    z: f(b, "z"),
                    kind: match b["kind"].as_str() {
                        Some("FILM") => BearingKind::Film,
                        Some("MAGNET") => BearingKind::Magnet,
                        _ => BearingKind::Springs,
                    },
                    kxx: f(b, "kxx"),
                    kyy: f(b, "kyy"),
                    kxy: f(b, "kxy"),
                    kyx: f(b, "kyx"),
                    cxx: f(b, "cxx"),
                    cyy: f(b, "cyy"),
                    film: JournalBearing {
                        length: f(j, "length"),
                        diameter: f(j, "diameter"),
                        clearance: f(j, "clearance"),
                        viscosity: f(j, "viscosity"),
                        load: f(j, "load"),
                    },
                    magnet: MagneticBearing {
                        gap: f(m, "gap"),
                        bias: f(m, "bias"),
                        area: f(m, "area"),
                        turns: f(m, "turns") as u32,
                        kp: f(m, "kp"),
                        ki: f(m, "ki"),
                        kd: f(m, "kd"),
                        filter_hz: f(m, "filter_hz"),
                        amplifier_hz: f(m, "amplifier_hz"),
                    },
                    pedestal: (!b["pedestal"].is_null()).then(|| {
                        let p = &b["pedestal"];
                        Pedestal {
                            mx: f(p, "mx"),
                            my: f(p, "my"),
                            kx: f(p, "kx"),
                            ky: f(p, "ky"),
                            cx: f(p, "cx"),
                            cy: f(p, "cy"),
                        }
                    }),
                }
            })
            .collect(),
        seals: list("seals")
            .iter()
            .map(|s| Seal {
                z: f(s, "z"),
                k: f(s, "k"),
                c: f(s, "c"),
                swirl: f(s, "swirl"),
                mass: f(s, "mass"),
            })
            .collect(),
        theory: match v["theory"].as_str() {
            Some("RAYLEIGH") => Theory::Rayleigh,
            _ => Theory::Timoshenko,
        },
        gravity: number_of(&v["gravity"]),
        internal: number_of(&v["internal"]),
    }
}

fn kind_of(name: &str) -> &'static str {
    ["section", "disc", "bearing", "seal", "pedestal"]
        .into_iter()
        .find(|k| *k == name)
        .unwrap_or("section")
}

/// A trial from the exported JSON (`core/plain.py`'s form of `BuilderState`).
pub fn trial(v: &Value) -> BuilderState {
    let d = BuilderState::default();
    BuilderState {
        name: v["name"].as_str().unwrap_or_default().into(),
        note: v["note"].as_str().unwrap_or_default().into(),
        rotor: rotor_of(&v["rotor"]),
        rpm: v["rpm"].as_f64().unwrap_or(d.rpm),
        ramp: v["ramp"].as_f64().unwrap_or(d.ramp),
        start: v["start"]
            .as_str()
            .and_then(|s| STARTS.iter().copied().find(|x| x.name() == s))
            .unwrap_or(d.start),
        mode: v["mode"].as_u64().map_or(d.mode, |m| m as usize),
        tab: v["tab"].as_u64().map_or(d.tab, |t| t as usize),
        picked: v["picked"].as_array().map(|a| {
            (
                kind_of(a[0].as_str().unwrap_or("section")),
                a[1].as_u64().unwrap_or(0) as usize,
            )
        }),
        matrix: v["matrix"]
            .as_str()
            .and_then(|s| MATRICES.iter().copied().find(|m| m.name() == s))
            .unwrap_or(d.matrix),
        grid: v["grid"].as_f64().unwrap_or(d.grid),
        top_rpm: v["top_rpm"].as_f64().unwrap_or(d.top_rpm),
        probe: v["probe"].as_u64().map(|p| p as usize),
    }
}

fn speed_text(s: f64) -> String {
    format!("{}×", number(s, 3))
}

fn mm(g: f64) -> String {
    format!("{} mm", number(1000.0 * g, 6))
}

/// `round(rpm, 1)`: the speed the modes' table and summary are worked out at.
fn tenth(rpm: f64) -> f64 {
    (rpm * 10.0).round() / 10.0
}

// ------------------------------------------------------------------ the sweeps' worker

type Steady = (Vec<f64>, Vec<Vec<c64>>);

enum Done {
    Sweep(u64, Result<Sweep, String>),
    Steady(u64, Result<Steady, String>),
}

/// The sweeps worked out off the frame: one of each kind at a time, the newest change's asked for once it's done.
struct Worker {
    tx: Sender<Done>,
    rx: Receiver<Done>,
    busy: [Option<u64>; 2],  // the change each kind's job in flight is for
    asked: [Option<u64>; 2], // and the change each was last asked for
}

impl Worker {
    fn new() -> Self {
        let (tx, rx) = channel();
        Self {
            tx,
            rx,
            busy: [None, None],
            asked: [None, None],
        }
    }

    fn spawn(&mut self, which: usize, change: u64, rotor: Rotor, top: f64) {
        self.busy[which] = Some(change);
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let done = if which == 0 {
                Done::Sweep(change, vb::swept(&rotor, top))
            } else {
                Done::Steady(change, vb::steady(&rotor, top))
            };
            let _ = tx.send(done); // the page may be gone
        });
    }
}

// ------------------------------------------------------------------ the page

pub struct BuilderPage {
    pub state: BuilderState,
    pub live: Option<LiveBuilder>,
    display: Display,
    opening: BuilderState,
    pub trials: Vec<BuilderState>,
    pub trial_box: TrialBox,
    pub challenge: ChallengeBox<BuilderState>,
    tips: HashMap<String, String>,
    hints: HashMap<String, String>,
    pub running: bool,
    /// Paused, the instant the rotor is drawn at, pressed on the Response tab's time strip (`Scrub`); None: now.
    pub scrub: Option<f64>,
    handled_at: Option<f64>,
    run_time: f64,
    pub playback: usize,
    budget: Budget,
    // the modes' table and summary, as last worked out
    rows: Vec<[String; 5]>,
    growing: Vec<bool>,
    summary: String,
    table_rpm: f64,
    table_at: Option<Instant>,
    // Undo and Redo: the rotors before and after
    back: Vec<Rotor>,
    forward: Vec<Rotor>,
    // the side view
    pub tool: Tool,
    pub selection: Option<Selection>, // the canvas's (the boxes show it); the free body's is `state.picked`
    disc_kind: usize,                 // the disk tool's library entry (0: Custom)
    bearing_kind: usize,              // the bearing tool's kind
    template_disc: Disc,
    template_bearing: Bearing,
    template_seal: Seal,
    height_m: f64, // the view's half height (m): symbols are sized from it
    view_box: [f64; 4],
    pixel: (f64, f64), // m a pixel, along z and r
    hand: Option<usize>,
    hand_from: [f64; 2],
    pulled: bool,
    grab_gain: f64,
    drag: Option<Selection>,
    dragged: Option<Rotor>,
    // the free body's sizes as last written
    sizes: Vec<String>,
    sizes_at: f64,
    // the sweeps: None until worked out since the last change
    change: u64,
    sweep: Option<Result<Sweep, String>>,
    steady: Option<Result<Steady, String>>,
    worker: Worker,
    pub error: String,
}

impl BuilderPage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/rotor_builder_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let trials: Vec<BuilderState> = list.iter().map(trial).collect();
        let asks = list.iter().map(|t| Ask::from_json(&t["predict"])).collect();
        let trial_box = TrialBox::new(
            trials.iter().map(|t| t.name.clone()).collect(),
            trials.iter().map(|t| t.note.clone()).collect(),
            asks,
        );
        let strings = |v: &Value| -> HashMap<String, String> {
            v.as_object()
                .map(|o| {
                    o.iter()
                        .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
                        .collect()
                })
                .unwrap_or_default()
        };
        let opening = trial(&data["opening"]);
        let mut page = Self {
            state: opening.clone(),
            live: None,
            display: Display::default(),
            opening: opening.clone(),
            trials,
            trial_box,
            challenge: ChallengeBox::new(&vib_models::rotor_builder_problems::PROBLEMS, DATA),
            tips: strings(&data["tips"]),
            hints: strings(&data["tools"]),
            running: false,
            scrub: None,
            handled_at: None,
            run_time: 0.0,
            playback: REAL_TIME,
            budget: Budget::default(),
            rows: Vec::new(),
            growing: Vec::new(),
            summary: String::new(),
            table_rpm: -1.0,
            table_at: None,
            back: Vec::new(),
            forward: Vec::new(),
            tool: Tool::Hand,
            selection: None,
            disc_kind: 1,
            bearing_kind: 0,
            template_disc: DISC_LIBRARY[0].at(0.0),
            template_bearing: Bearing::default(),
            template_seal: Seal::default(),
            height_m: 0.2,
            view_box: [0.0, 1.0, -0.1, 0.1],
            pixel: (1e-3, 1e-3),
            hand: None,
            hand_from: [0.0, 0.0],
            pulled: false,
            grab_gain: 1.0,
            drag: None,
            dragged: None,
            sizes: Vec::new(),
            sizes_at: f64::NEG_INFINITY,
            change: 0,
            sweep: None,
            steady: None,
            worker: Worker::new(),
            error: String::new(),
        };
        page.apply_trial(&opening, false); // at rest until handled: Start runs it up
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    pub fn hint(&self) -> String {
        self.hints.get(self.tool.name()).cloned().unwrap_or_default()
    }

    pub fn rotor(&self) -> &Rotor {
        &self.state.rotor
    }

    /// The speed now (rad/s): the run's, or the one it heads for if it can't run.
    fn omega(&self) -> f64 {
        self.live.as_ref().map_or(self.state.rpm * RPM, |l| l.omega)
    }

    pub fn rpm_now(&self) -> f64 {
        self.omega() / RPM
    }

    pub fn can_undo(&self) -> bool {
        !self.back.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.forward.is_empty()
    }

    fn record(&mut self) {
        self.back.push(self.state.rotor.clone());
        self.forward.clear();
    }

    // ------------------------------------------------------------- setups

    /// A setup: its rotor, set going as it says (at rest, run up, at speed or in its mode), from t = 0; the tab
    /// showing worked out at once.
    pub fn apply_trial(&mut self, t: &BuilderState, keep_history: bool) {
        if keep_history && t.rotor != self.state.rotor {
            self.record();
        }
        self.state = BuilderState {
            name: String::new(),
            note: String::new(),
            ..t.clone()
        };
        self.live = vb::live(&self.state);
        self.display.reset();
        self.stale();
        self.show_rotor(t.picked, true);
        self.running = t.start != Start::Rest && self.live.is_some();
        self.work_now();
    }

    /// The sweeps the tab showing needs, worked out now (a trial or a setup: the reader waits for the whole of it).
    fn work_now(&mut self) {
        if vb::solved(&self.state.rotor).is_err() {
            return;
        }
        let (rotor, top) = (self.state.rotor.clone(), self.state.top_rpm);
        if matches!(self.state.tab, TAB_CAMPBELL | TAB_RESPONSE) && self.sweep.is_none() {
            self.sweep = Some(vb::swept(&rotor, top));
            self.worker.asked[0] = Some(self.change);
        }
        if self.state.tab == TAB_RESPONSE && self.steady.is_none() {
            self.steady = Some(vb::steady(&rotor, top));
            self.worker.asked[1] = Some(self.change);
        }
    }

    // ------------------------------------------------------------- editing

    /// The rotor edited: its run carries on, or stops at rest if its mesh or its parts' places changed.
    pub fn set_rotor(&mut self, rotor: Rotor, record: bool, selection: Option<Selection>, fit: bool) {
        self.scrub = None;
        if record && rotor != self.state.rotor {
            self.record();
        }
        let mut picked = selection.or(self.state.picked);
        if picked.is_some_and(|p| !rotor.holds(p)) {
            picked = None;
        }
        self.state.rotor = rotor.clone();
        self.state.picked = picked;
        self.stale();
        if vb::solved(&rotor).is_err() {
            self.live = None;
            self.running = false;
        } else if self.live.is_none() {
            self.live = vb::live(&BuilderState {
                start: Start::Rest,
                ..self.state.clone()
            });
        } else if let Some(live) = self.live.as_mut() {
            let carried = live.set_rotor(rotor).unwrap_or(false);
            self.display.reset();
            if !carried {
                self.running = false;
            }
        }
        self.show_rotor(selection, fit);
    }

    /// The sweeps no longer the rotor's.
    fn stale(&mut self) {
        self.sweep = None;
        self.steady = None;
        self.change += 1;
    }

    /// Everything the rotor shows, after it changed.
    fn show_rotor(&mut self, selection: Option<Selection>, fit: bool) {
        let selection = selection.filter(|s| self.state.rotor.holds(*s));
        self.selection = selection;
        if fit {
            self.fit();
        }
        self.fill_table(true);
    }

    fn fit(&mut self) {
        let r = &self.state.rotor;
        let length = r.length().max(4.0 * self.state.grid).max(1e-3);
        let tall = r
            .sections
            .iter()
            .map(|s| s.outer / 2.0)
            .chain(r.discs.iter().map(|d| d.diameter / 2.0))
            .fold(0.02, f64::max);
        self.height_m = 1.6 * tall;
        let pad = 0.08 * length;
        self.view_box = [-pad, length + pad, -1.5 * tall, 1.3 * tall];
    }

    pub fn undo(&mut self) {
        if let Some(back) = self.back.pop() {
            self.forward.push(self.state.rotor.clone());
            self.set_rotor(back, false, None, true);
        }
    }

    pub fn redo(&mut self) {
        if let Some(forward) = self.forward.pop() {
            self.back.push(self.state.rotor.clone());
            self.set_rotor(forward, false, None, true);
        }
    }

    pub fn clear(&mut self) {
        let r = &self.state.rotor;
        let bare = Rotor {
            theory: r.theory,
            gravity: r.gravity,
            ..Rotor::default()
        };
        self.set_rotor(bare, true, None, true);
    }

    /// The canvas's edit committed (`_on_edit`).
    fn commit(&mut self, rotor: Rotor, selection: Option<Selection>) {
        let fit = rotor.length() != self.state.rotor.length();
        self.selection = selection;
        self.set_rotor(rotor, true, selection, fit);
    }

    pub fn select(&mut self, selection: Option<Selection>) {
        self.selection = selection;
        if selection.is_some() {
            self.state.picked = selection;
        }
    }

    pub fn set_tool(&mut self, tool: Tool) {
        self.tool = tool;
    }

    fn snap(&self, z: f64) -> f64 {
        let g = self.state.grid;
        ((z / g).round() * g).clamp(0.0, self.state.rotor.length())
    }

    /// A new part of `kind` at z, from its template (a bearing's film fitted to the shaft there).
    fn new_part(&self, kind: &str, z: f64) -> AnyPart {
        match kind {
            "disc" => AnyPart::Disc(Disc {
                z,
                ..self.template_disc.clone()
            }),
            "bearing" => {
                let mut b = Bearing {
                    z,
                    ..self.template_bearing
                };
                b.film.diameter = self.state.rotor.outer_at(z);
                AnyPart::Bearing(b)
            }
            _ => AnyPart::Seal(Seal {
                z,
                ..self.template_seal
            }),
        }
    }

    fn with_z(part: AnyPart, z: f64) -> AnyPart {
        match part {
            AnyPart::Disc(d) => AnyPart::Disc(Disc { z, ..d }),
            AnyPart::Bearing(b) => AnyPart::Bearing(Bearing { z, ..b }),
            AnyPart::Seal(s) => AnyPart::Seal(Seal { z, ..s }),
        }
    }

    fn part(r: &Rotor, kind: &str, i: usize) -> AnyPart {
        match kind {
            "disc" => AnyPart::Disc(r.discs[i].clone()),
            "bearing" => AnyPart::Bearing(r.bearings[i]),
            _ => AnyPart::Seal(r.seals[i]),
        }
    }

    /// A press at p (meters on the side view): what the tool does (`RotorCanvas.press`).
    pub fn press(&mut self, p: [f64; 2]) {
        let (sx, sy) = self.pixel;
        let h = self.height_m;
        if self.tool == Tool::Hand {
            if let Some(node) = drawn::node_near(&self.state.rotor, p, sx, sy, h) {
                self.hand = Some(node);
                self.hand_from = p;
                self.pulled = false;
                self.touched();
                self.grab_gain = self.canvas_gain();
            }
            return;
        }
        let r = self.state.rotor.clone();
        let hit = drawn::part_near(&r, p, sx, h);
        if self.tool == Tool::Select {
            match hit {
                Some(hit) => {
                    self.drag = (hit.0 != "pedestal").then_some(hit); // a pedestal goes with its bearing
                    self.dragged = None;
                    self.select(Some(hit));
                }
                None => {
                    let k = drawn::section_near(&r, p, sy);
                    self.select(k.map(|k| ("section", k)));
                }
            }
            return;
        }
        if r.section_at(p[0]).is_none() {
            return;
        }
        let z = self.snap(p[0]);
        if self.tool == Tool::Split {
            if let Some(k) = r.section_at(z) {
                let split = r.split(k, z);
                if split != r {
                    self.commit(split, Some(("section", k + 1)));
                }
            }
            return;
        }
        let Some(kind) = self.tool.part() else {
            return;
        };
        if let Some(there) = r.part_at(kind, z, 0.5 * self.state.grid) {
            self.select(Some((kind, there)));
            return;
        }
        let added = r.with_part(self.new_part(kind, z));
        self.commit(added, Some((kind, r.count(kind))));
    }

    pub fn drag_to(&mut self, p: [f64; 2]) {
        if let Some(node) = self.hand {
            let dy = p[1] - self.hand_from[1];
            if dy.abs() > 2.0 * self.pixel.1 {
                self.pulled = true;
            }
            if self.pulled {
                self.pull(node, dy);
            }
            return;
        }
        let Some((kind, i)) = self.drag else {
            return;
        };
        let r = &self.state.rotor;
        let z = self.snap(p[0]);
        let other = r.part_at(kind, z, GAP);
        if other.is_none() || other == Some(i) {
            self.dragged = Some(r.replace_part(i, Self::with_z(Self::part(r, kind, i), z)));
        }
    }

    pub fn release(&mut self) {
        if let Some(node) = self.hand.take() {
            if std::mem::take(&mut self.pulled) {
                self.let_go();
            } else {
                self.tap(node);
            }
            return;
        }
        if let (Some(sel), Some(dragged)) = (self.drag, self.dragged.take()) {
            self.commit(dragged, Some(sel));
        }
        self.drag = None;
    }

    pub fn delete_selected(&mut self) {
        let Some((kind, i)) = self.selection else {
            return;
        };
        let r = &self.state.rotor;
        let rotor = match kind {
            "section" => {
                if r.sections.len() <= 1 {
                    return;
                }
                r.without_section(i)
            }
            "pedestal" => {
                // the bearing stays, on the ground
                let b = Bearing {
                    pedestal: None,
                    ..r.bearings[i]
                };
                let rotor = r.replace_part(i, AnyPart::Bearing(b));
                self.commit(rotor, Some(("bearing", i)));
                return;
            }
            _ => r.without_part(kind, i),
        };
        self.commit(rotor, None);
    }

    // ------------------------------------------------------------- the hand

    fn touched(&mut self) {
        self.scrub = None; // a hand on it: back to now
        if self.handled_at.is_none() {
            self.handled_at = Some(self.run_time);
        }
    }

    /// How many times larger the side view draws the motion now.
    fn canvas_gain(&self) -> f64 {
        self.live
            .as_ref()
            .map_or(1.0, |l| vb::SWING * self.height_m / vb::recent_reach(l))
    }

    /// The Hand pulling `node` by dy (m in the drawing).
    pub fn pull(&mut self, node: usize, dy: f64) {
        let Some(live) = self.live.as_mut() else {
            return;
        };
        let force = vb::hand_force(live, node, dy / self.grab_gain);
        live.push(node, force);
        if !self.running {
            self.running = true; // a push sets it going
        }
    }

    pub fn let_go(&mut self) {
        if let Some(live) = self.live.as_mut() {
            live.push(0, c64::new(0.0, 0.0));
            self.display.reset();
        }
    }

    pub fn tap(&mut self, node: usize) {
        self.touched();
        let Some(live) = self.live.as_mut() else {
            return;
        };
        let impulse = vb::tap_impulse(live, node);
        if impulse == c64::new(0.0, 0.0) {
            return;
        }
        live.tap(node, impulse);
        self.display.reset();
        self.running = true;
    }

    /// The rotor set whirling in a mode at the speed now, from its full swing.
    pub fn start_mode(&mut self, mode: usize) {
        self.touched();
        self.state.mode = mode;
        if let Some(live) = self.live.as_mut()
            && live.swing(mode, vb::TAP_REACH).unwrap_or(false)
        {
            self.display.reset();
            self.running = true;
        }
    }

    // ------------------------------------------------------------- the run

    fn advance(&mut self, seconds: f64) {
        if let Some(live) = self.live.as_mut() {
            live.advance(seconds);
            if live.tripped {
                self.running = false;
            }
        }
        self.run_time += seconds;
    }

    fn check_played(&mut self) {
        if let Some(at) = self.handled_at
            && self.run_time - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    /// The modes at the speed now (again only once the speed has moved `MODES_AGAIN` since, at most every
    /// `TABLE_EVERY` s; or `force`).
    fn fill_table(&mut self, force: bool) {
        let rpm = self.rpm_now();
        if !force
            && ((rpm - self.table_rpm).abs() <= MODES_AGAIN * self.table_rpm.max(100.0)
                || self.table_at.is_some_and(|t| t.elapsed().as_secs_f64() < TABLE_EVERY))
        {
            return;
        }
        self.table_rpm = rpm;
        self.table_at = Some(Instant::now());
        let at = tenth(rpm);
        self.rows = vb::mode_rows(&self.state.rotor, at);
        self.growing = match vb::modes_at(&self.state.rotor, at) {
            Ok(m) => m.zeta.iter().map(|z| *z < 0.0).collect(),
            Err(_) => Vec::new(),
        };
        self.summary = vb::summary(&self.state.rotor, at);
    }

    /// The worker's results in, an older change's dropped; the newest change's asked for where one's done.
    fn collect(&mut self) {
        while let Ok(done) = self.worker.rx.try_recv() {
            let (which, change) = match &done {
                Done::Sweep(c, _) => (0, *c),
                Done::Steady(c, _) => (1, *c),
            };
            self.worker.busy[which] = None;
            if change == self.change {
                match done {
                    Done::Sweep(_, r) => self.sweep = Some(r),
                    Done::Steady(_, r) => self.steady = Some(r),
                }
            }
        }
        for which in 0..2 {
            let wanted = self.worker.asked[which] == Some(self.change)
                && self.worker.busy[which].is_none()
                && if which == 0 {
                    self.sweep.is_none()
                } else {
                    self.steady.is_none()
                };
            if wanted {
                let (rotor, top) = (self.state.rotor.clone(), self.state.top_rpm);
                self.worker.spawn(which, self.change, rotor, top);
            }
        }
    }

    /// Ask for a sweep (0) or the steady response (1), worked out on the worker; whether it's being worked out.
    fn ask(&mut self, which: usize) -> bool {
        if vb::solved(&self.state.rotor).is_err() {
            return false;
        }
        let have = if which == 0 {
            self.sweep.is_some()
        } else {
            self.steady.is_some()
        };
        if have {
            return false;
        }
        if self.worker.asked[which] != Some(self.change) {
            self.worker.asked[which] = Some(self.change);
            if self.worker.busy[which].is_none() {
                let (rotor, top) = (self.state.rotor.clone(), self.state.top_rpm);
                self.worker.spawn(which, self.change, rotor, top);
            }
        }
        true
    }

    /// Wait for the worker (a test, the parity check): its results in.
    pub fn settle(&mut self) {
        loop {
            self.collect();
            if self.worker.busy.iter().all(Option::is_none) {
                break;
            }
            if let Ok(done) = self.worker.rx.recv() {
                let _ = self.worker.tx.send(done); // back on the queue for `collect`
            }
        }
    }

    /// Back to t = 0, still and at rest, waiting; the run's points go with it.
    fn back_to_rest(&mut self) {
        self.scrub = None;
        self.live = vb::live(&BuilderState {
            start: Start::Rest,
            ..self.state.clone()
        });
        self.display.reset();
        self.running = false;
        self.fill_table(true);
    }

    fn paint(&self, theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let roles: HashMap<String, Color32> = [
            "force",
            "mass.0",
            "mass.1",
            "mass.2",
            "mass.3",
            "mode.0",
            "mode.1",
            "structure",
            "grey",
            "muted",
            "strong",
            "faint",
            "fit",
            "background",
            "cell_border",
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

    // ------------------------------------------------------------- the left: the boxes

    #[allow(clippy::too_many_arguments)]
    fn number_box(
        ui: &mut egui::Ui,
        label: &str,
        value: &mut f64,
        range: (f64, f64),
        digits: usize,
        suffix: &str,
        tip: &str,
    ) -> bool {
        let l = Self::grid_label(ui, label);
        let speed = value.abs().max(range.0.abs().max(1e-3)) * 0.005;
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
        let name = rich::plain(label).trim_end_matches(':').to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    /// A box's label, rich text on one line (a grid's column fits it).
    fn grid_label(ui: &mut egui::Ui, text: &str) -> egui::Response {
        let v = ui.visuals();
        let job = rich::job(text, v.text_color(), v.strong_text_color(), f32::INFINITY);
        ui.add(egui::Label::new(job).extend())
    }

    fn whole_box(ui: &mut egui::Ui, label: &str, value: &mut usize, range: (usize, usize), tip: &str) -> bool {
        let l = ui.label(label);
        let r = ui
            .add(egui::DragValue::new(value).range(range.0..=range.1).speed(0.05))
            .labelled_by(l.id);
        let name = label.trim_end_matches(':').to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    fn combo(ui: &mut egui::Ui, label: &str, value: &mut usize, items: &[String], tip: &str) -> bool {
        let l = ui.label(label);
        let before = *value;
        let shown = items.get(*value).cloned().unwrap_or_default();
        let r = egui::ComboBox::from_id_salt(label)
            .selected_text(shown)
            .width(170.0)
            .truncate()
            .show_ui(ui, |ui| {
                for (i, name) in items.iter().enumerate() {
                    ui.selectable_value(value, i, name);
                }
            })
            .response
            .labelled_by(l.id);
        rich::tip(r, tip);
        ui.end_row();
        *value != before
    }

    fn clamp_z(&self, z: f64) -> f64 {
        z.clamp(0.0, self.state.rotor.length())
    }

    fn properties(&mut self, ui: &mut egui::Ui) {
        ui.strong("Selected");
        let Some((kind, i)) = self.selection.filter(|s| self.state.rotor.holds(*s)) else {
            rich::label(ui, EMPTY_NOTE, true);
            return;
        };
        match kind {
            "section" => self.section_form(ui, i),
            "disc" => self.disc_form(ui, i),
            "bearing" | "pedestal" => self.bearing_form(ui, i),
            _ => self.seal_form(ui, i),
        }
        let can = kind != "section" || self.state.rotor.sections.len() > 1;
        let r = ui.add_enabled(can, egui::Button::new("Delete"));
        if rich::tip(r, DELETE_TIP).clicked() {
            self.delete_selected();
        }
    }

    fn section_form(&mut self, ui: &mut egui::Ui, k: usize) {
        ui.strong(format!("Section {}", k + 1));
        let s = self.state.rotor.sections[k];
        let mut new = s;
        let materials: Vec<String> = MATERIALS.iter().map(|m| m.name.to_string()).collect();
        let tips = self.tips.clone();
        let tip = |k: &str| tips.get(k).cloned().unwrap_or_default();
        egui::Grid::new("section").num_columns(2).show(ui, |ui| {
            let mut v = s.length * 1000.0;
            if Self::number_box(ui, "Length:", &mut v, (1.0, 10000.0), 1, " mm", &tip("length")) {
                new.length = v / 1000.0;
            }
            let mut v = s.outer * 1000.0;
            if Self::number_box(ui, "Diameter D:", &mut v, (1.0, 2000.0), 1, " mm", &tip("outer")) {
                new.outer = v / 1000.0;
            }
            let mut v = s.inner * 1000.0;
            if Self::number_box(ui, "Bore d:", &mut v, (0.0, 1999.0), 1, " mm", &tip("inner")) {
                new.inner = v / 1000.0;
            }
            let mut m = MATERIALS.iter().position(|m| m.name == s.material.name).unwrap_or(0);
            if Self::combo(ui, "Material:", &mut m, &materials, &tip("material")) {
                new.material = MATERIALS[m];
            }
            let mut e = s.elements;
            if Self::whole_box(ui, "Elements:", &mut e, (1, MAX_ELEMENTS), &tip("elements")) {
                new.elements = e;
            }
        });
        let a = self.state.rotor.ends()[k];
        rich::label(
            ui,
            &format!(
                "From z = {} to {} m: A = {} mm², I = {} mm⁴, {} kg, L/D = {}.",
                number(a, 4),
                number(a + s.length, 4),
                vib_models::practice::number(s.area() * 1e6, 4),
                vib_models::practice::number(s.inertia() * 1e12, 4),
                number(s.mass(), 4),
                number(s.length / s.outer, 3)
            ),
            true,
        );
        let r = ui.button("Add a section after the shaft's end");
        if rich::tip(r, "<p>A copy of the last section, added at the right-hand end.</p>").clicked() {
            let n = self.state.rotor.sections.len();
            let rotor = self.state.rotor.with_section(None);
            self.set_rotor(rotor, true, Some(("section", n)), true);
            return;
        }
        if new != s {
            let s = Section::new(
                new.length,
                new.outer,
                new.inner.min(0.95 * new.outer),
                new.material,
                new.elements,
            );
            let r = self.state.rotor.replace_section(k, s);
            let fit = r.length() != self.state.rotor.length();
            self.set_rotor(r, true, Some(("section", k)), fit);
        }
    }

    fn disc_form(&mut self, ui: &mut egui::Ui, i: usize) {
        ui.strong(format!("Disk {}", i + 1));
        let d = self.state.rotor.discs[i].clone();
        let mut new = d.clone();
        let top = self.state.rotor.length();
        let mut library: Option<usize> = None;
        let names: Vec<String> = std::iter::once("Custom".to_string())
            .chain(DISC_LIBRARY.iter().map(|t| t.name.to_string()))
            .collect();
        let tips = self.tips.clone();
        let tip = |k: &str| tips.get(k).cloned().unwrap_or_default();
        egui::Grid::new("disc").num_columns(2).show(ui, |ui| {
            let mut v = d.z;
            if Self::number_box(ui, "At z:", &mut v, (0.0, top), 3, " m", &tip("z")) {
                new.z = v;
            }
            let mut l = names.iter().position(|n| *n == d.name).unwrap_or(0);
            if Self::combo(ui, "Library:", &mut l, &names, &tip("library")) && l > 0 {
                library = Some(l - 1);
            }
            let mut v = d.mass;
            if Self::number_box(ui, "Mass m:", &mut v, (0.0, 1e5), 3, " kg", &tip("disc_mass")) {
                new.mass = v;
            }
            let mut v = d.ip;
            if Self::number_box(ui, "Polar Ip:", &mut v, (0.0, 1e5), 5, " kg·m²", &tip("ip")) {
                new.ip = v;
            }
            let mut v = d.id;
            if Self::number_box(ui, "Diametral Id:", &mut v, (0.0, 1e5), 5, " kg·m²", &tip("id")) {
                new.id = v;
            }
            let mut v = d.diameter * 1000.0;
            if Self::number_box(ui, "Diameter:", &mut v, (1.0, 5000.0), 1, " mm", &tip("diameter")) {
                new.diameter = v / 1000.0;
            }
            let mut v = d.thickness * 1000.0;
            if Self::number_box(ui, "Thickness:", &mut v, (1.0, 2000.0), 1, " mm", &tip("thickness")) {
                new.thickness = v / 1000.0;
            }
            let mut v = d.unbalance * 1e6;
            if Self::number_box(ui, "Unbalance:", &mut v, (0.0, 1e6), 1, " g·mm", &tip("unbalance")) {
                new.unbalance = v * 1e-6;
            }
            let mut v = d.unbalance_angle.to_degrees();
            if Self::number_box(ui, "Heavy spot at:", &mut v, (-360.0, 360.0), 0, "°", &tip("heavy")) {
                new.unbalance_angle = v.to_radians();
            }
        });
        if let Some(l) = library {
            let disc = DISC_LIBRARY[l].at(d.z);
            self.template_disc = disc.clone();
            let r = self.state.rotor.replace_part(i, AnyPart::Disc(disc));
            self.set_rotor(r, true, Some(("disc", i)), false);
            return;
        }
        if new != d {
            new.z = self.clamp_z(new.z);
            let same = (new.mass, new.ip, new.id, new.diameter, new.thickness)
                == (d.mass, d.ip, d.id, d.diameter, d.thickness);
            if !same {
                new.name = "Custom".into();
            }
            self.template_disc = new.clone();
            let r = self.state.rotor.replace_part(i, AnyPart::Disc(new));
            self.set_rotor(r, true, Some(("disc", i)), false);
        }
    }

    fn bearing_form(&mut self, ui: &mut egui::Ui, i: usize) {
        let b = self.state.rotor.bearings[i];
        let on = b.pedestal.is_some();
        ui.strong(format!(
            "Bearing {}{}",
            i + 1,
            if on { " and its pedestal" } else { "" }
        ));
        let mut new = b;
        let mut magnet = b.magnet;
        let top = self.state.rotor.length();
        let kinds: Vec<String> = BEARING_KINDS.iter().map(|k| k.name().to_string()).collect();
        let tips = self.tips.clone();
        let tip = |k: &str| tips.get(k).cloned().unwrap_or_default();
        let mut pedestal = on;
        egui::Grid::new("bearing").num_columns(2).show(ui, |ui| {
            let mut v = b.z;
            if Self::number_box(ui, "At z:", &mut v, (0.0, top), 3, " m", &tip("z")) {
                new.z = v;
            }
            let mut k = BEARING_KINDS.iter().position(|k| *k == b.kind).unwrap_or(0);
            if Self::combo(ui, "Kind:", &mut k, &kinds, &tip("bearing_kind")) {
                new.kind = BEARING_KINDS[k];
            }
            let field = |ui: &mut egui::Ui, label: &str, value: f64, range, digits, unit: &str, key: &str| {
                let mut v = value;
                Self::number_box(ui, label, &mut v, range, digits, unit, &tip(key)).then_some(v)
            };
            match b.kind {
                BearingKind::Springs => {
                    let big = (-1e6, 1e6);
                    if let Some(v) = field(ui, "kxx:", b.kxx / 1e6, big, 3, " MN/m", "kxx") {
                        new.kxx = v * 1e6;
                    }
                    if let Some(v) = field(ui, "kyy:", b.kyy / 1e6, big, 3, " MN/m", "kyy") {
                        new.kyy = v * 1e6;
                    }
                    if let Some(v) = field(ui, "kxy:", b.kxy / 1e6, big, 3, " MN/m", "kxy") {
                        new.kxy = v * 1e6;
                    }
                    if let Some(v) = field(ui, "kyx:", b.kyx / 1e6, big, 3, " MN/m", "kyx") {
                        new.kyx = v * 1e6;
                    }
                    if let Some(v) = field(ui, "cxx:", b.cxx / 1e3, (0.0, 1e6), 3, " kN·s/m", "cxx") {
                        new.cxx = v * 1e3;
                    }
                    if let Some(v) = field(ui, "cyy:", b.cyy / 1e3, (0.0, 1e6), 3, " kN·s/m", "cyy") {
                        new.cyy = v * 1e3;
                    }
                }
                BearingKind::Film => {
                    let f = b.film;
                    let film_length = field(
                        ui,
                        "Film length L:",
                        f.length * 1000.0,
                        (1.0, 1000.0),
                        1,
                        " mm",
                        "film_length",
                    );
                    if let Some(v) = film_length {
                        new.film.length = v / 1000.0;
                    }
                    if let Some(v) = field(
                        ui,
                        "Journal D:",
                        f.diameter * 1000.0,
                        (1.0, 2000.0),
                        1,
                        " mm",
                        "film_diameter",
                    ) {
                        new.film.diameter = v / 1000.0;
                    }
                    if let Some(v) = field(
                        ui,
                        "Clearance c:",
                        f.clearance * 1e6,
                        (1.0, 5000.0),
                        1,
                        " µm",
                        "clearance",
                    ) {
                        new.film.clearance = v * 1e-6;
                    }
                    let viscosity = field(
                        ui,
                        "Viscosity μ<sub>oil</sub>:",
                        f.viscosity * 1000.0,
                        (0.1, 10000.0),
                        1,
                        " mPa·s",
                        "viscosity",
                    );
                    if let Some(v) = viscosity {
                        new.film.viscosity = v / 1000.0;
                    }
                }
                BearingKind::Magnet => {
                    let m = b.magnet;
                    if let Some(v) = field(ui, "Air gap:", m.gap * 1000.0, (0.05, 20.0), 2, " mm", "gap") {
                        magnet.gap = v / 1000.0;
                    }
                    if let Some(v) = field(ui, "Bias current:", m.bias, (0.01, 100.0), 2, " A", "bias") {
                        magnet.bias = v;
                    }
                    if let Some(v) = field(ui, "kp:", m.kp, (0.0, 1e7), 0, " A/m", "kp") {
                        magnet.kp = v;
                    }
                    if let Some(v) = field(ui, "ki:", m.ki, (0.0, 1e9), 0, " A/(m·s)", "ki") {
                        magnet.ki = v;
                    }
                    if let Some(v) = field(ui, "kd:", m.kd, (0.0, 1e5), 2, " A·s/m", "kd") {
                        magnet.kd = v;
                    }
                    if let Some(v) = field(ui, "Amplifier:", m.amplifier_hz, (1.0, 1e5), 0, " Hz", "amplifier") {
                        magnet.amplifier_hz = v;
                    }
                }
            }
            let r = ui.checkbox(&mut pedestal, "On a pedestal");
            rich::tip(r, &tip("pedestal"));
            ui.end_row();
            if let Some(p) = b.pedestal {
                let mut q = p;
                if let Some(v) = field(ui, "Pedestal mx:", p.mx, (0.001, 1e5), 1, " kg", "ped_mx") {
                    q.mx = v;
                }
                if let Some(v) = field(ui, "Pedestal my:", p.my, (0.001, 1e5), 1, " kg", "ped_my") {
                    q.my = v;
                }
                if let Some(v) = field(ui, "Support kx:", p.kx / 1e6, (0.001, 1e6), 3, " MN/m", "ped_kx") {
                    q.kx = v * 1e6;
                }
                if let Some(v) = field(ui, "Support ky:", p.ky / 1e6, (0.001, 1e6), 3, " MN/m", "ped_ky") {
                    q.ky = v * 1e6;
                }
                if let Some(v) = field(ui, "Support cx:", p.cx / 1e3, (0.0, 1e6), 3, " kN·s/m", "ped_cx") {
                    q.cx = v * 1e3;
                }
                if let Some(v) = field(ui, "Support cy:", p.cy / 1e3, (0.0, 1e6), 3, " kN·s/m", "ped_cy") {
                    q.cy = v * 1e3;
                }
                new.pedestal = Some(q);
            }
        });
        if pedestal != on {
            new.pedestal = pedestal.then(Pedestal::default);
        }
        if magnet != b.magnet && magnet.check().is_ok() {
            new.magnet = magnet;
        }
        rich::label(ui, &self.bearing_info(i), true);
        if new != b {
            new.z = self.clamp_z(new.z);
            if new.kind == BearingKind::Film && b.kind != BearingKind::Film {
                new.film.diameter = self.state.rotor.outer_at(new.z);
            }
            if let Some(other) = self.state.rotor.part_at("bearing", new.z, GAP)
                && other != i
            {
                new.z = b.z; // two bearings can't share a place
            }
            self.template_bearing = Bearing { pedestal: None, ..new }; // a new one goes on the ground
            let picked = if new.pedestal.is_some() {
                self.selection
            } else {
                Some(("bearing", i))
            };
            let r = self.state.rotor.replace_part(i, AnyPart::Bearing(new));
            self.set_rotor(r, true, picked, false);
        }
    }

    fn bearing_info(&self, i: usize) -> String {
        let b = &self.state.rotor.bearings[i];
        match b.kind {
            BearingKind::Film => {
                let Ok(a) = vb::solved(&self.state.rotor) else {
                    return String::new();
                };
                let w = a.loads[i];
                let st = film_state(&b.film, w, self.omega());
                format!("Load {} N; at the speed, ε = {:.3}.", number(w, 4), st.eccentricity)
            }
            BearingKind::Magnet => {
                let m = &b.magnet;
                let margin = m.current_gain() * m.kp - m.negative_stiffness();
                format!(
                    "k<sub>m</sub> = {}, k<sub>i</sub>k<sub>p</sub> − k<sub>m</sub> = {}{}",
                    fmt(m.negative_stiffness(), "N/m"),
                    fmt(margin, "N/m"),
                    if margin <= 0.0 {
                        " (too weak: it can't hold the journal)."
                    } else {
                        "."
                    }
                )
            }
            BearingKind::Springs => String::new(),
        }
    }

    fn seal_form(&mut self, ui: &mut egui::Ui, i: usize) {
        ui.strong(format!("Seal {}", i + 1));
        let s = self.state.rotor.seals[i];
        let mut new = s;
        let top = self.state.rotor.length();
        let tips = self.tips.clone();
        let tip = |k: &str| tips.get(k).cloned().unwrap_or_default();
        egui::Grid::new("seal").num_columns(2).show(ui, |ui| {
            let mut v = s.z;
            if Self::number_box(ui, "At z:", &mut v, (0.0, top), 3, " m", &tip("z")) {
                new.z = v;
            }
            let mut v = s.k / 1e6;
            if Self::number_box(ui, "Stiffness k:", &mut v, (0.0, 1e6), 3, " MN/m", &tip("seal_k")) {
                new.k = v * 1e6;
            }
            let mut v = s.c / 1e3;
            if Self::number_box(ui, "Damping c:", &mut v, (0.0, 1e6), 3, " kN·s/m", &tip("seal_c")) {
                new.c = v * 1e3;
            }
            let mut v = s.swirl;
            if Self::number_box(ui, "Swirl λ:", &mut v, (0.0, 1.0), 2, "", &tip("swirl")) {
                new.swirl = v;
            }
            let mut v = s.mass;
            if Self::number_box(ui, "Added mass:", &mut v, (0.0, 1e4), 3, " kg", &tip("seal_mass")) {
                new.mass = v;
            }
        });
        if new != s {
            new.z = self.clamp_z(new.z);
            self.template_seal = new;
            let r = self.state.rotor.replace_part(i, AnyPart::Seal(new));
            self.set_rotor(r, true, Some(("seal", i)), false);
        }
    }

    fn model_form(&mut self, ui: &mut egui::Ui) {
        ui.strong("Model");
        let r = self.state.rotor.clone();
        let theories: Vec<String> = THEORIES.iter().map(|t| t.name().to_string()).collect();
        let grids: Vec<String> = GRIDS.iter().map(|g| mm(*g)).collect();
        let mut new = r.clone();
        let tips = self.tips.clone();
        let tip = |k: &str| tips.get(k).cloned().unwrap_or_default();
        egui::Grid::new("model").num_columns(2).show(ui, |ui| {
            let mut t = THEORIES.iter().position(|t| *t == r.theory).unwrap_or(0);
            if Self::combo(ui, "Beams:", &mut t, &theories, &tip("theory")) {
                new.theory = THEORIES[t];
            }
            let mut g = usize::from(r.gravity == 0.0);
            if Self::combo(
                ui,
                "Rotor:",
                &mut g,
                &["Horizontal".into(), "Vertical".into()],
                &tip("gravity"),
            ) {
                new.gravity = if g == 0 { GRAVITY } else { 0.0 };
            }
            let mut v = r.internal * 1e6;
            if Self::number_box(
                ui,
                "Internal damping τ<sub>i</sub>:",
                &mut v,
                (0.0, 1e4),
                2,
                " µs",
                &tip("internal"),
            ) {
                new.internal = v * 1e-6;
            }
            let mut g = GRIDS
                .iter()
                .enumerate()
                .min_by(|a, b| (a.1 - self.state.grid).abs().total_cmp(&(b.1 - self.state.grid).abs()))
                .map_or(3, |(i, _)| i);
            if Self::combo(ui, "Grid:", &mut g, &grids, &tip("grid")) {
                self.state.grid = GRIDS[g];
            }
        });
        if new != r {
            let selection = self.selection;
            self.set_rotor(new, true, selection, false);
        }
    }

    fn run_form(&mut self, ui: &mut egui::Ui) {
        ui.strong("Run");
        let matrices: Vec<String> = MATRICES.iter().map(|m| m.value().to_string()).collect();
        let tips = self.tips.clone();
        let tip = |k: &str| tips.get(k).cloned().unwrap_or_default();
        let nodes = self.state.rotor.nodes().len().max(1);
        let (mut speed, mut ramp, mut top, mut probe) = (false, false, false, false);
        egui::Grid::new("run").num_columns(2).show(ui, |ui| {
            speed = Self::number_box(
                ui,
                "Speed:",
                &mut self.state.rpm,
                (0.0, 100000.0),
                0,
                " rpm",
                &tip("rpm"),
            );
            ramp = Self::number_box(
                ui,
                "Ramp:",
                &mut self.state.ramp,
                (1.0, 20000.0),
                0,
                " rpm/s",
                &tip("ramp"),
            );
            top = Self::number_box(
                ui,
                "Sweep to:",
                &mut self.state.top_rpm,
                (100.0, 100000.0),
                0,
                " rpm",
                &tip("top_rpm"),
            );
            let mut node = vb::probe_at(&self.state) + 1;
            if Self::whole_box(ui, "Response at node:", &mut node, (1, nodes), &tip("probe")) {
                self.state.probe = Some(node - 1);
                probe = true;
            }
            let mut m = MATRICES.iter().position(|m| *m == self.state.matrix).unwrap_or(0);
            if Self::combo(ui, "Matrix:", &mut m, &matrices, &tip("matrix")) {
                self.state.matrix = MATRICES[m];
            }
        });
        for v in [&mut self.state.rpm, &mut self.state.ramp, &mut self.state.top_rpm] {
            *v = v.round();
        }
        if let Some(live) = self.live.as_mut() {
            if speed {
                live.set_speed(self.state.rpm);
            }
            if ramp {
                live.set_ramp(self.state.ramp);
            }
        }
        if top {
            self.stale();
        }
        let _ = probe;
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        self.properties(ui);
        ui.separator();
        self.model_form(ui);
        ui.separator();
        self.run_form(ui);
        if !self.error.is_empty() {
            ui.colored_label(Color32::RED, &self.error);
        }
        ui.separator();
        let runs = self.trial_box.ui(ui, &self.tip("trials"));
        self.act(runs);
        ui.separator();
        let state = self.practice();
        if let Some(setup) = self.challenge.ui(ui, &state) {
            self.apply_trial(&setup, true);
        }
    }

    /// What picking a trial asks of the page.
    fn act(&mut self, runs: Vec<Run>) {
        for run in runs {
            match run {
                Run::Trial(i) => {
                    let t = self.trials[i].clone();
                    self.apply_trial(&t, true);
                }
                Run::StartPlacing(..) => self.running = false,
                Run::StopPlacing => {}
            }
        }
    }

    // ------------------------------------------------------------- the center

    fn tools(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            for tool in TOOLS {
                let r = ui.selectable_label(self.tool == tool, tool.name());
                let hint = self.hints.get(tool.name()).cloned().unwrap_or_default();
                if rich::tip(r, &format!("<p>{hint}</p>")).clicked() {
                    self.set_tool(tool);
                }
            }
            let library = self.tip("library");
            if self.tool == Tool::Disc {
                let names: Vec<String> = std::iter::once("Custom".to_string())
                    .chain(DISC_LIBRARY.iter().map(|t| t.name.to_string()))
                    .collect();
                let before = self.disc_kind;
                let r = egui::ComboBox::from_id_salt("disc tool")
                    .selected_text(names[self.disc_kind].clone())
                    .width(190.0)
                    .truncate()
                    .show_ui(ui, |ui| {
                        for (i, n) in names.iter().enumerate() {
                            ui.selectable_value(&mut self.disc_kind, i, n);
                        }
                    })
                    .response;
                r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Disk to put"));
                rich::tip(r, &library);
                if self.disc_kind != before && self.disc_kind > 0 {
                    self.template_disc = DISC_LIBRARY[self.disc_kind - 1].at(0.0);
                }
            }
            if self.tool == Tool::Bearing {
                let before = self.bearing_kind;
                let r = egui::ComboBox::from_id_salt("bearing tool")
                    .selected_text(BEARING_KINDS[self.bearing_kind].name())
                    .show_ui(ui, |ui| {
                        for (i, k) in BEARING_KINDS.iter().enumerate() {
                            ui.selectable_value(&mut self.bearing_kind, i, k.name());
                        }
                    })
                    .response;
                r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Bearing to put"));
                rich::tip(r, &self.tip("bearing_kind"));
                if self.bearing_kind != before {
                    self.template_bearing.kind = BEARING_KINDS[self.bearing_kind];
                }
            }
            let undo = ui.add_enabled(self.can_undo(), egui::Button::new("Undo"));
            if rich::tip(undo, "<p>Undo the last change (Ctrl+Z).</p>").clicked() {
                self.undo();
            }
            let redo = ui.add_enabled(self.can_redo(), egui::Button::new("Redo"));
            if rich::tip(redo, "<p>Redo it (Ctrl+Shift+Z).</p>").clicked() {
                self.redo();
            }
            let clear = ui.button("Clear");
            if rich::tip(clear, "<p>Start again from a bare shaft (Undo brings it back).</p>").clicked() {
                self.clear();
            }
        });
        rich::label(ui, &self.hint(), true);
    }

    /// The side view: drawn, and pressed and dragged with the tool picked (`RotorCanvas`).
    /// The instant scrubbed to, if it's before now and its shape is kept.
    pub fn scrubbed(&self) -> Option<f64> {
        let live = self.live.as_ref()?;
        let first = *live.shapes.t.first()?;
        self.scrub.filter(|s| *s < live.t() - 1e-9 && *s >= first)
    }

    /// The run's clock, and the instant scrubbed to if any.
    pub fn clock(&self) -> String {
        let t = self.live.as_ref().map_or(0.0, |l| l.t());
        match self.scrubbed() {
            Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(t, 4)),
            None => format!("t = {} s", number(t, 4)),
        }
    }

    /// The side view as drawn: now, or paused and scrubbed, as it was then.
    pub fn side_view(&mut self) -> vb::SideView {
        if let (Some(s), Some(live)) = (self.scrubbed(), self.live.as_ref())
            && let Some(then) = vb::side_view_at(live, &self.display, self.height_m, s)
        {
            return then;
        }
        vb::side_view(&self.state, self.live.as_ref(), &mut self.display, self.height_m)
    }

    fn canvas(&mut self, ui: &mut egui::Ui, height: f32, paint: &dyn Fn(&str) -> Color32) -> String {
        let sv = self.side_view();
        let rotor = self.dragged.as_ref().unwrap_or(&self.state.rotor);
        let q = if self.dragged.is_none() { sv.q.as_deref() } else { None };
        let pushes = if self.dragged.is_none() {
            sv.pushes.as_slice()
        } else {
            &[]
        };
        let side = drawn::side(rotor, q, self.height_m, self.selection, pushes);
        let strokes = if self.dragged.is_none() {
            sv.strokes.clone()
        } else {
            Vec::new()
        };
        let shade = paint("mass.1");
        let lines: Vec<(drawn::Pts, Color32, f32, Option<LineStyle>)> = vec![
            (side.axis, paint("grey"), 1.0, Some(LineStyle::Dashed { length: 8.0 })),
            (side.ghost, paint("grey"), 1.0, Some(LineStyle::Dotted { spacing: 4.0 })),
            (side.supports, paint("structure"), 1.5, None),
            (side.pedestals, paint("mass.2"), 2.5, None),
            (side.seals, paint("mass.1"), 1.5, None),
            (
                side.bore,
                paint("structure"),
                1.0,
                Some(LineStyle::Dashed { length: 6.0 }),
            ),
        ];
        let after: Vec<(drawn::Pts, Color32, f32, Option<LineStyle>)> = vec![
            (side.shaft, paint("structure"), 2.0, None),
            (side.discs, paint("mass.0"), 2.5, None),
            (side.arrows, paint("fit"), 2.0, None),
            (side.highlight, paint("force"), 2.5, None),
        ];
        let nodes = side.nodes;
        let node_color = paint("structure");
        let levels = vb::LEVELS as f32;
        let [x0, x1, y0, y1] = self.view_box;
        let pressed = ui.input(|i| i.pointer.press_origin());
        let response = still(ui, "builder canvas", height, "z (m)", "r (m)")
            .x_unprefixed()
            .y_unprefixed()
            .show(ui, move |pu| {
                pu.set_plot_bounds(PlotBounds::from_min_max([x0, y0], [x1, y1]));
                let draw =
                    |pu: &mut egui_plot::PlotUi, pts: &drawn::Pts, c: Color32, w: f32, style: Option<LineStyle>| {
                        for piece in pieces(pts) {
                            let l = egui_plot::Line::new("", PlotPoints::from(piece))
                                .color(c)
                                .width(w)
                                .allow_band(false);
                            pu.line(match style {
                                Some(s) => l.style(s),
                                None => l,
                            });
                        }
                    };
                for (pts, c, w, s) in &lines {
                    draw(pu, pts, *c, *w, *s);
                }
                for s in &strokes {
                    let pts: drawn::Pts = s.z.iter().zip(&s.y).map(|(z, y)| [*z, *y]).collect();
                    draw(pu, &pts, shade.gamma_multiply(s.level as f32 / levels), 7.0, None);
                }
                for (pts, c, w, s) in &after {
                    draw(pu, pts, *c, *w, *s);
                }
                if !nodes.is_empty() {
                    pu.points(
                        egui_plot::Points::new("", PlotPoints::from(nodes))
                            .radius(2.0)
                            .shape(MarkerShape::Circle)
                            .filled(true)
                            .color(node_color),
                    );
                }
                let r = pu.response();
                let to = |p: egui::Pos2| {
                    let v = pu.plot_from_screen(p);
                    [v.x, v.y]
                };
                let origin = r.drag_started().then(|| pressed.map(to)).flatten();
                let clicked = r.clicked().then(|| pressed.map(to)).flatten();
                let now = pu.pointer_coordinate().map(|p| [p.x, p.y]);
                let d = pu.transform().dvalue_dpos();
                (
                    origin,
                    now,
                    r.dragged(),
                    r.drag_stopped(),
                    clicked,
                    (d[0].abs(), d[1].abs()),
                )
            });
        rich::tip(response.response.clone(), &self.tip("canvas"));
        plots::named(&response.response, "r against z");
        let (origin, now, dragging, stopped, clicked, pixel) = response.inner;
        self.pixel = pixel;
        if let Some(o) = origin {
            self.press(o);
        }
        if let Some(p) = now
            && (dragging || origin.is_some())
        {
            self.drag_to(p);
        }
        if stopped {
            self.release();
        }
        if let Some(c) = clicked {
            self.press(c);
            self.release();
        }
        sv.text
    }

    fn modes_table(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let mut clicked = None;
        let selected = self.state.mode;
        let force = paint("force");
        let tip = self.tip("table");
        egui::ScrollArea::vertical()
            .id_salt("modes table")
            .max_height(5.0 * 24.5)
            .show(ui, |ui| {
                egui::Grid::new("modes").striped(true).num_columns(5).show(ui, |ui| {
                    for head in ["Mode", "f (Hz)", "ζ", "Log dec δ", "Whirl"] {
                        rich::tip(ui.strong(head), &tip);
                    }
                    ui.end_row();
                    for (r, row) in self.rows.iter().enumerate() {
                        for (c, cell) in row.iter().enumerate() {
                            let text = if (c == 2 || c == 3) && self.growing.get(r).copied().unwrap_or(false) {
                                egui::RichText::new(cell).color(force)
                            } else {
                                egui::RichText::new(cell)
                            };
                            if ui
                                .selectable_label(r == selected.min(self.rows.len().saturating_sub(1)), text)
                                .clicked()
                            {
                                clicked = Some(r);
                            }
                        }
                        ui.end_row();
                    }
                });
            });
        if let Some(r) = clicked {
            self.start_mode(r);
        }
    }

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        self.tools(ui);
        let height = (ui.available_height() * 0.32).clamp(150.0, 320.0);
        let text = self.canvas(ui, height, paint);
        ui.horizontal_wrapped(|ui| {
            let l = ui.label("Speed:");
            let r = egui::ComboBox::from_id_salt("playback")
                .selected_text(speed_text(SPEEDS[self.playback]))
                .show_ui(ui, |ui| {
                    for (i, s) in SPEEDS.iter().enumerate() {
                        ui.selectable_value(&mut self.playback, i, speed_text(*s));
                    }
                })
                .response
                .labelled_by(l.id)
                .on_hover_text("Simulated seconds per second.");
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Playback speed"));
            ui.label(self.clock());
        });
        rich::label(ui, &text, false);
        let (fb, mut what) = vb::free_body(&self.state, self.live.as_ref(), &mut self.display);
        if fb.is_some() && self.scrubbed().is_some() {
            what = format!("{what} (Its forces at the pause.)");
        }
        let body = fb.unwrap_or_else(|| FreeBody {
            net: force("net", "ma", (0.0, 0.0), (0.0, 0.0), "strong"),
            ..FreeBody::default()
        });
        let t = self.live.as_ref().map_or(0.0, |l| l.t());
        if !self.running
            || t - self.sizes_at >= TEXT_EVERY
            || self.sizes.len() != plane_body::rows(&body).len()
            || t < self.sizes_at
        {
            self.sizes = plane_body::sizes(&body);
            self.sizes_at = t;
        }
        let body_h = (ui.available_height() * 0.35).clamp(170.0, 260.0);
        let width = ui.available_width();
        let frame = match (self.scrubbed(), self.live.as_ref()) {
            (Some(s), Some(live)) => vb::whirl_view_at(live, s).or_else(|| vb::whirl_view(Some(live))),
            _ => vb::whirl_view(self.live.as_ref()),
        };
        let forces_tip = self.tip("forces");
        let whirl_tip = self.tip("whirl");
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.allocate_ui(vec2(0.6 * width, body_h), |ui| {
                let r = drawn::whirl_view(ui, body_h, &self.state.rotor, frame.as_ref(), paint);
                rich::tip(r, &whirl_tip);
            });
            ui.add(egui::Separator::default().vertical().spacing(0.0));
            ui.allocate_ui(vec2(ui.available_width(), body_h), |ui| {
                ui.vertical(|ui| {
                    rich::label(ui, &what, true);
                    let h = (body_h - 24.0).max(120.0);
                    plane_free_body(
                        ui,
                        h,
                        &body,
                        &self.sizes,
                        "The forces on the picked part",
                        &forces_tip,
                        paint,
                    );
                });
            });
        });
        self.modes_table(ui, paint);
        rich::painted(ui, &self.summary.clone(), false, paint);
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
            TAB_CAMPBELL => self.campbell(ui, paint),
            TAB_RESPONSE => self.response(ui, paint),
            TAB_ASSEMBLY => self.assembly(ui, paint),
            _ => {
                rich::label(ui, THEORY_TEXT, false);
            }
        }
    }

    fn speed_line(&self, paint: &dyn Fn(&str) -> Color32) -> VLine {
        VLine::new("", self.rpm_now())
            .color(paint("grey"))
            .width(1.5)
            .style(LineStyle::Dashed { length: 6.0 })
    }

    fn campbell(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let working = self.ask(0);
        let lin = (false, false);
        let s = match &self.sweep {
            None if working => {
                rich::label(ui, WORKING, true);
                return;
            }
            None => {
                let note = vb::solved(&self.state.rotor).err().unwrap_or_default();
                rich::label(ui, &note, true);
                return;
            }
            Some(Err(e)) => {
                rich::label(ui, &e.clone(), true);
                return;
            }
            Some(Ok(s)) => s,
        };
        let cv = vb::campbell_view(&self.state, s, self.rpm_now());
        rich::label(ui, &cv.note, true);
        let curve = |p: &(Vec<f64>, Vec<f64>)| Curve::new(p.0.clone(), p.1.clone());
        let (forward, backward, one_x) = (curve(&cv.forward), curve(&cv.backward), curve(&cv.one_x));
        let (sharp, soft) = (curve(&cv.sharp), curve(&cv.soft));
        let (zf, zb) = (curve(&cv.zeta_forward), curve(&cv.zeta_backward));
        let (m0, m1, force) = (paint("mode.0"), paint("mode.1"), paint("force"));
        let speed = self.speed_line(paint);
        let (top, hz_top) = (cv.top, cv.hz_top);
        let h = ((ui.available_height() - 60.0) * 0.58).clamp(180.0, 360.0);
        let r = still(ui, "campbell", h, "Speed (rpm)", "Frequency (Hz)")
            .x_unprefixed()
            .legend_top_left()
            .show(ui, move |p| {
                p.set_plot_bounds(PlotBounds::from_min_max([0.0, 0.0], [top, hz_top]));
                p.line(line("Forward whirl", &forward, m0, 2.0, lin));
                p.line(dashed("Backward whirl", &backward, m1, 2.0, lin));
                p.line(line("1X: the shaft's speed", &one_x, force, 1.5, lin));
                p.points(dots("", &sharp, force, 5.0, true, lin));
                p.points(dots("", &soft, force, 5.0, false, lin));
                p.vline(speed);
            });
        plots::named(&r.response, "Frequency against Speed (rpm)");
        rich::label(ui, &cv.zeta_note, true);
        let (z0, z1) = cv.zeta_range;
        let (muted, onset) = (paint("muted"), cv.onset);
        let speed = self.speed_line(paint);
        let h = (ui.available_height() - 10.0).clamp(130.0, 260.0);
        let r = still(ui, "campbell zeta", h, "Speed (rpm)", "Damping ζ (%)")
            .x_unprefixed()
            .y_unprefixed()
            .show(ui, move |p| {
                p.set_plot_bounds(PlotBounds::from_min_max([0.0, z0], [top, z1]));
                p.line(line("", &zf, m0, 2.0, lin));
                p.line(dashed("", &zb, m1, 2.0, lin));
                p.hline(egui_plot::HLine::new("", 0.0).color(muted).width(1.0));
                if let Some(at) = onset {
                    p.vline(VLine::new("", at).color(force).width(1.5));
                }
                p.vline(speed);
            });
        plots::named(&r.response, "Damping ζ against Speed (rpm)");
    }

    fn response(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let working = self.ask(1) | self.ask(0);
        if self.steady.is_none() && working {
            rich::label(ui, WORKING, true);
            return;
        }
        let curve = self.steady.as_ref().and_then(|r| r.as_ref().ok());
        let sweep = self.sweep.as_ref().and_then(|r| r.as_ref().ok());
        let rv = vb::response_view(&self.state, self.live.as_ref(), curve, sweep);
        rich::label(ui, &rv.note, true);
        let (strong, fit, grey, force) = (paint("strong"), paint("fit"), paint("grey"), paint("force"));
        let logs = (false, true);
        let lin = (false, false);
        let orbit = Curve::new(rv.rpm.clone(), rv.orbit.iter().map(|o| o.max(1e-6)).collect());
        let lag = Curve::new(rv.rpm.clone(), rv.lag.clone());
        let split = |stale: bool, which: usize| {
            let these: Vec<&vb::Points> = rv.points.iter().filter(|p| p.stale == stale).collect();
            let x: Vec<f64> = these.iter().flat_map(|p| p.rpm.clone()).collect();
            let y: Vec<f64> = these
                .iter()
                .flat_map(|p| {
                    if which == 0 {
                        p.orbit.iter().map(|o| o.max(1e-6)).collect::<Vec<_>>()
                    } else {
                        p.lag.clone()
                    }
                })
                .collect();
            Curve::new(x, y)
        };
        let (now_orbit, old_orbit, now_lag, old_lag) =
            (split(false, 0), split(true, 0), split(false, 1), split(true, 1));
        let peak = rv.orbit.iter().copied().fold(0.0, f64::max);
        let top = rv.top;
        let criticals = rv.criticals.clone();
        let critical_lines = move |p: &mut egui_plot::PlotUi| {
            for (rpm, forward) in &criticals {
                p.vline(
                    VLine::new("", *rpm)
                        .color(if *forward { force } else { grey })
                        .width(1.0)
                        .style(LineStyle::Dotted { spacing: 4.0 }),
                );
            }
        };
        let lines2 = critical_lines.clone();
        let speed = self.speed_line(paint);
        let speed2 = self.speed_line(paint);
        // three plots: the orbit, the lag, the time strip
        let h = ((ui.available_height() - 60.0) / 3.0).clamp(120.0, 260.0);
        let r = still(ui, "bode", h, "Speed (rpm)", "Orbit (µm)")
            .logs(false, true)
            .x_unprefixed()
            .y_unprefixed()
            .legend()
            .show(ui, move |p| {
                if peak > 0.0 {
                    p.set_plot_bounds(PlotBounds::from_min_max(
                        [0.0, peak.log10() - 3.0],
                        [top, peak.log10() + 0.3],
                    ));
                } else {
                    p.set_plot_bounds_x(0.0..=top);
                }
                if !orbit.x.is_empty() {
                    p.line(line("Steady", &orbit, strong, 2.0, logs));
                }
                p.points(dots("The run, a revolution a dot", &now_orbit, fit, 2.0, true, logs));
                p.points(dots("", &old_orbit, grey, 2.0, true, logs));
                critical_lines(p);
                p.vline(speed);
            });
        plots::named(&r.response, "Orbit against Speed (rpm)");
        let r = still(ui, "lag", h, "Speed (rpm)", "Lag (°)")
            .x_unprefixed()
            .y_unprefixed()
            .show(ui, move |p| {
                p.set_plot_bounds(PlotBounds::from_min_max([0.0, 0.0], [top, 360.0]));
                if !lag.x.is_empty() {
                    p.line(line("", &lag, strong, 2.0, lin));
                }
                p.points(dots("", &now_lag, fit, 2.0, true, lin));
                p.points(dots("", &old_lag, grey, 2.0, true, lin));
                lines2(p);
                p.vline(speed2);
            });
        plots::named(&r.response, "Lag against Speed (rpm)");
        self.strip(ui, (ui.available_height() - 10.0).clamp(110.0, 260.0), paint);
    }

    /// The probe's x against time, the scrub on it: paused, a press or a drag draws the rotor as it was then.
    fn strip(&mut self, ui: &mut egui::Ui, h: f32, paint: &dyn Fn(&str) -> Color32) {
        let sv = vb::strip_view(&self.state, self.live.as_ref());
        let (x0, x1) = sv.span;
        let trace = Curve::new(sv.t.clone(), sv.x.clone());
        let top = sv.x.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let top = if top > 0.0 { 1.1 * top } else { 1.0 };
        let (strong, faint, color) = (paint("strong"), paint("faint"), paint("mass.0"));
        let edits = sv.edits.clone();
        let scrub_at = self.scrub;
        let r = still(ui, "builder strip", h, "Time (s)", &sv.label)
            .x_unprefixed()
            .y_unprefixed()
            .show(ui, move |p| {
                p.set_plot_bounds(PlotBounds::from_min_max([x0, -top], [x1, top]));
                p.line(line("", &trace, color, 1.0, (false, false)));
                for e in &edits {
                    p.vline(
                        VLine::new("change", *e)
                            .color(faint)
                            .style(LineStyle::Dashed { length: 5.0 }),
                    );
                }
                if let Some(s) = scrub_at {
                    p.vline(VLine::new("", s).color(strong).width(1.5));
                }
                (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
            });
        if let Some(s) = scrub_at {
            plots::scrub_diamond(ui, &r.transform, s, strong);
        }
        plots::named(&r.response, "The probe's x against time");
        rich::tip(
            r.response.clone(),
            "<p>The probe's x as the rotor runs, over the last two seconds; dashed, a change. Paused, press or drag \
             across it to see the rotor then.</p>",
        );
        let (pointer, pressed) = r.inner;
        if pressed
            && !self.running
            && let Some(at) = pointer
            && let Some(live) = &self.live
            && let Some(first) = live.shapes.t.first()
        {
            self.scrub = Some(at.x.clamp(first.max(x0), live.t()));
        }
    }

    fn assembly(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let av = vb::assembly_view(&self.state, self.rpm_now());
        rich::label(ui, &av.note, true);
        let tip = self.tip("assembly");
        egui::ScrollArea::both()
            .id_salt("assembly")
            .auto_shrink(false)
            .show(ui, |ui| {
                for b in &av.blocks {
                    match &b.matrix {
                        None => {
                            rich::label(ui, &b.text, false);
                        }
                        Some(_) => {
                            let r = crate::frame_page::matrix_table(ui, b, paint);
                            rich::tip(r, &tip);
                        }
                    }
                }
            });
    }

    fn keys(&mut self, ui: &egui::Ui) {
        if ui.ctx().egui_wants_keyboard_input() {
            return;
        }
        let (undo, redo, redo_y, delete) = ui.input_mut(|i| {
            (
                i.consume_shortcut(&egui::KeyboardShortcut::new(Modifiers::COMMAND, Key::Z)),
                i.consume_shortcut(&egui::KeyboardShortcut::new(
                    Modifiers::COMMAND | Modifiers::SHIFT,
                    Key::Z,
                )),
                i.consume_shortcut(&egui::KeyboardShortcut::new(Modifiers::COMMAND, Key::Y)),
                i.key_pressed(Key::Delete) || i.key_pressed(Key::Backspace),
            )
        });
        if redo || redo_y {
            self.redo();
        } else if undo {
            self.undo();
        }
        if delete {
            self.delete_selected();
        }
    }

    /// The page's state as a practice spec reads it (and Defaults puts back).
    pub fn practice(&self) -> BuilderState {
        BuilderState {
            name: String::new(),
            note: String::new(),
            ..self.state.clone()
        }
    }

    /// The sweep, once worked out since the last change (an Err: why it can't be).
    pub fn sweep(&self) -> Option<&Result<Sweep, String>> {
        self.sweep.as_ref()
    }

    /// Whether the steady response is worked out since the last change.
    pub fn has_steady(&self) -> bool {
        self.steady.is_some()
    }

    /// Whether a sweep is being worked out on the worker.
    pub fn working(&self) -> bool {
        self.worker.busy.iter().any(Option::is_some)
    }

    /// The modes' table, as last worked out.
    pub fn rows(&self) -> &[[String; 5]] {
        &self.rows
    }

    /// The side view's box, (z0, z1, r0, r1) in meters.
    pub fn view_box(&self) -> [f64; 4] {
        self.view_box
    }
}

impl Default for BuilderPage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for BuilderPage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, on: bool) {
        self.running = on && self.live.as_ref().is_some_and(|l| !l.tripped);
        self.scrub = match &self.live {
            Some(l) if !self.running && l.shapes.len() > 1 => Some(l.t()),
            _ => None,
        };
    }

    fn rotor(&self) -> Option<(&Rotor, f64)> {
        Some((&self.state.rotor, self.state.top_rpm))
    }

    /// Another page's rotor (a Rotor measurements trial's), loaded at rest, as the Python's `_load_rotor`.
    fn follow_rotor(&mut self, rotor: &Rotor, top_rpm: f64) {
        if (&self.state.rotor, self.state.top_rpm) != (rotor, top_rpm) {
            let t = BuilderState {
                rotor: rotor.clone(),
                top_rpm,
                start: Start::Rest,
                ..self.state.clone()
            };
            self.apply_trial(&t, true);
        }
    }

    fn reset(&mut self) {
        self.back_to_rest();
    }

    fn started(&self) -> bool {
        self.live.as_ref().is_some_and(|l| l.t() > 0.0)
    }

    fn has_defaults(&self) -> bool {
        true
    }

    fn defaults(&mut self) {
        let setup = self.opening.clone(); // the tab too, as the Python's load_setup sets it
        self.error.clear();
        self.apply_trial(&setup, true);
        self.running = false;
        self.trial_box.unpick();
        self.challenge.clear();
    }

    fn take_solved(&mut self) -> Option<String> {
        self.challenge.take_solved()
    }

    fn no_pluck(&self) -> String {
        "Nothing to pluck: pull a node with the Hand tool. Space starts the run.".into()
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
        self.apply_trial(&t, true);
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
        self.work_now(); // a test or the parity check reads it at once
    }

    fn practice_state(&self) -> Option<&dyn std::any::Any> {
        Some(&self.state)
    }

    fn load_setup(&mut self, setup: &dyn std::any::Any) {
        let t = setup
            .downcast_ref::<BuilderState>()
            .expect("the Rotor builder's setup is its state");
        self.apply_trial(t, true);
    }

    /// On by `seconds` of simulated time in the Python's slices, the table and the sweeps brought up to date.
    fn step(&mut self, seconds: f64) {
        let end = self.run_time + seconds;
        while self.run_time < end - 1e-9 {
            let slice = (end - self.run_time).min(STEP) + 1e-12;
            self.advance(slice);
            self.fill_table(false);
        }
        self.check_played();
        self.fill_table(true);
        self.settle();
    }

    fn sim_clock(&self) -> Option<(f64, f64)> {
        Some((self.run_time, SPEEDS[self.playback]))
    }

    fn set_speed(&mut self, speed: f64) -> bool {
        let Some(i) = crate::timing::speed_index(&SPEEDS, speed) else {
            return false;
        };
        self.playback = i;
        true
    }

    fn frame(&mut self, dt: f64) {
        if !self.running || self.drag.is_some() {
            return; // not while a part is dragged to a new place
        }
        let wanted = dt * SPEEDS[self.playback];
        let duration = wanted.min(self.budget.allows(wanted));
        let (began, before) = (Instant::now(), self.run_time);
        crate::timing::stepping(|| self.advance(duration));
        let ran = self.run_time - before;
        if ran > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
        }
        self.fill_table(false);
        self.check_played();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        self.collect();
        if self.worker.busy.iter().any(Option::is_some) {
            ui.ctx().request_repaint(); // its result shows when it comes
        }
        self.keys(ui);
        let paint = self.paint(theme);
        egui::Panel::left("builder controls")
            .resizable(true)
            .default_size(270.0)
            .size_range(230.0..=400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        egui::Panel::right("builder tabs")
            .resizable(true)
            .default_size(420.0)
            .size_range(320.0..=640.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.tabs(ui, &paint));
            });
        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink(false)
                .show(ui, |ui| self.center(ui, &paint));
        });
    }
}
