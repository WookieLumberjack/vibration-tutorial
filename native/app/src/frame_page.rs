//! Frame builder, ported from `gui/frame_builder.py` and `gui/frame_builder_canvas.py`: build a plane frame or truss on
//! a grid, watch its matrices assemble, and handle it as it runs: pluck a node, tap it, shake it, change it.
//!
//! Left: the selected item's properties (a node's position, support, point mass and torsion spring and damper; a
//! member's kind, material and section, and Divide; a spring's or damper's value), the model (consistent or lumped
//! mass, Euler–Bernoulli or Timoshenko beams, Rayleigh damping, the grid), the shaker, what to show, then the Things
//! to try. Center: the tools, the canvas (the Hand plucks and taps; the others build: click to place nodes, click two
//! nodes to join them, drag a node to move it), Undo, Redo and Clear, the run's speed and clock, the live readout, and
//! the modes' table (a click sets the frame swinging in that mode). Right: the Assembly tab (the global matrix, the
//! picked element's share tinted, its own matrices under it), the Response tab (the receptance by both models, the
//! shaker's frequency dragged on it, the plotted DOF's trace), the Formulations tab (the undamped modes beside the state
//! space's; a click starts a damped mode), and the Theory.
//!
//! The frame runs live (`vib_models::live_frame::LiveFrame`): a change of values carries the motion on; a node, member
//! or support added or removed stops it at rest. What each panel shows is `vib_models::frame_views`'s; its trials,
//! tips and problems' names are the export's (`native/data/frame_page.json`).
//!
//! Working on it: `tests/frame_page.rs` (every control named, the trials and tabs, building with the tools, Undo and
//! Redo, a pluck and a tap, a mode started from either table, the frequency dragged, Defaults, a practice design).

use std::collections::HashMap;
use std::time::Instant;

use eframe::egui::{self, Align2, Color32, FontId, Key, Modifiers, Sense, Stroke, pos2, vec2};
use egui_plot::{LineStyle, MarkerShape, PlotBounds, PlotPoint, PlotPoints, Text, VLine};
use serde_json::Value;
use vib_models::frame::{
    Element, Frame, Kind, MATERIALS, MAX_NODES, Material, Node, SHAPES, STEEL, SUPPORTS, Section, Shape, Support,
    THEORIES, Theory, member_curve,
};
use vib_models::frame_views::{
    self as view, Block, COLORS, Color, Display, FrameState, LEVELS, MATRICES, Matrix, Start, TAB_ASSEMBLY,
    TAB_FORMULATIONS, TAB_RESPONSE, Worked,
};
use vib_models::live_frame::{LiveFrame, pace};
use vib_models::practice;
use vib_models::stepping::Budget;
use vib_models::text::{box_number, box_text, number};

use crate::data::ThemeData;
use crate::look::{TEXT_PX, color};
use crate::page::Page;
use crate::plots::{self, still};
use crate::present;
use crate::rich;
use crate::sdof_page::{SPEEDS, speed_text};
use crate::trials::{Ask, Run, TrialBox};

pub const DATA: &str = include_str!("../../data/frame_page.json");
pub const TABS: [&str; 4] = ["Assembly", "Response", "Formulations", "Theory"];
const STEP: f64 = 1.0 / 60.0; // s of the page's run: a test's step's slice
const PLAYED_AFTER: f64 = 2.0; // s of run after the reader's first change: predictions on
const SPEED: usize = 3; // 1×
pub const GRIDS: [f64; 6] = [0.05, 0.1, 0.125, 0.25, 0.5, 1.0]; // m
const DOF_CHOICES: [&str; 3] = ["u, along x", "v, along y", "θ, a turn"];
const FREQ_BOUNDS: (f64, f64) = (0.01, 1e5); // Hz
const NODE_PX: f64 = 10.0; // how near a click has to be to pick a node
const ELEMENT_PX: f64 = 7.0; // ... or an element
const LINE_REACH_PX: f32 = 8.0; // how near the shaker's line a press takes it
const TRIALS_TIP: &str = "<p>Frames to come back to, each showing one idea from the notes; then they're yours to \
change. Once you've handled the frame, some ask you to predict what you'll see first.</p>";
const CANVAS_NAME: &str = "The frame on its grid";
const EMPTY_NOTE: &str = "Nothing picked: pick the Select tool and click a node or an element.";
const DELETE_TIP: &str = "<p>Remove the picked item (a node takes its elements with it). Del does it too.</p>";

/// What a tool on the canvas does (`Tool`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    Hand,
    Select,
    Node,
    Beam,
    Bar,
    Spring,
    Damper,
    Torsion,
    Mass,
    Support,
}

pub const TOOLS: [Tool; 10] = [
    Tool::Hand,
    Tool::Select,
    Tool::Node,
    Tool::Beam,
    Tool::Bar,
    Tool::Spring,
    Tool::Damper,
    Tool::Torsion,
    Tool::Mass,
    Tool::Support,
];

impl Tool {
    pub fn name(self) -> &'static str {
        match self {
            Tool::Hand => "Hand",
            Tool::Select => "Select",
            Tool::Node => "Node",
            Tool::Beam => "Beam",
            Tool::Bar => "Bar",
            Tool::Spring => "Spring",
            Tool::Damper => "Damper",
            Tool::Torsion => "Torsion spring",
            Tool::Mass => "Mass",
            Tool::Support => "Support",
        }
    }

    /// The kind of element a two-click tool joins.
    fn joins(self) -> Option<Kind> {
        match self {
            Tool::Beam => Some(Kind::Beam),
            Tool::Bar => Some(Kind::Bar),
            Tool::Spring => Some(Kind::Spring),
            Tool::Damper => Some(Kind::Damper),
            _ => None,
        }
    }
}

/// What's picked on the canvas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sel {
    Node(usize),
    Element(usize),
}

/// A material by its name (the export writes it whole; the port's are constants).
fn material(name: &str) -> Material {
    MATERIALS.into_iter().find(|m| m.name == name).unwrap_or(STEEL)
}

/// A frame from the export's plain form (`core/plain.py`).
pub fn frame_of(v: &Value) -> Frame {
    let f = |v: &Value| v.as_f64().unwrap_or_default();
    let nodes = v["nodes"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|n| {
                    let support = Support::from_key(n["support"].as_str().unwrap_or("FREE")).unwrap_or(Support::Free);
                    Node::new(f(&n["x"]), f(&n["y"]), support)
                })
                .collect()
        })
        .unwrap_or_default();
    let elements = v["elements"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|e| {
                    let s = &e["section"];
                    let shape = if s["shape"].as_str() == Some("TUBE") {
                        Shape::Tube
                    } else {
                        Shape::Rectangle
                    };
                    Element {
                        kind: Kind::from_key(e["kind"].as_str().unwrap_or("BEAM")).unwrap_or(Kind::Beam),
                        i: e["i"].as_u64().unwrap_or_default() as usize,
                        j: e["j"].as_u64().map(|j| j as usize),
                        material: material(e["material"]["name"].as_str().unwrap_or("Steel")),
                        section: Section {
                            shape,
                            depth: f(&s["depth"]),
                            width: f(&s["width"]),
                            wall: f(&s["wall"]),
                        },
                        value: f(&e["value"]),
                        inertia: f(&e["inertia"]),
                        anchor: e["anchor"].as_array().map(|p| (f(&p[0]), f(&p[1]))),
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    Frame {
        nodes,
        elements,
        lumped: v["lumped"].as_bool().unwrap_or(false),
        theory: if v["theory"].as_str() == Some("TIMOSHENKO") {
            Theory::Timoshenko
        } else {
            Theory::Euler
        },
        zeta: f(&v["zeta"]),
    }
}

/// A trial from the exported JSON (`core/plain.py`'s form of `FrameState`): its state, name and note.
pub fn trial(v: &Value) -> (FrameState, String, String) {
    let d = FrameState::default();
    let index = |k: &str| v[k].as_u64().map(|n| n as usize);
    let t = FrameState {
        frame: frame_of(&v["frame"]),
        mode: index("mode").unwrap_or(d.mode),
        start: v["start"].as_str().and_then(Start::from_key).unwrap_or(d.start),
        tab: index("tab").unwrap_or(d.tab),
        picked: index("picked"),
        matrix: v["matrix"].as_str().and_then(Matrix::from_key).unwrap_or(d.matrix),
        free_only: v["free_only"].as_bool().unwrap_or(d.free_only),
        grid: v["grid"].as_f64().unwrap_or(d.grid),
        color: v["color"].as_str().and_then(Color::from_key).unwrap_or(d.color),
        shake: v["shake"].as_bool().unwrap_or(d.shake),
        drive_node: index("drive_node"),
        drive_dof: index("drive_dof").unwrap_or(d.drive_dof),
        force: v["force"].as_f64().unwrap_or(d.force),
        freq_hz: v["freq_hz"].as_f64().unwrap_or(d.freq_hz),
        out: index("out"),
    };
    let s = |k: &str| v[k].as_str().unwrap_or_default().to_string();
    (t, s("name"), s("note"))
}

fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn segment_distance(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let d = [b[0] - a[0], b[1] - a[1]];
    let dd = (d[0] * d[0] + d[1] * d[1]).max(1e-30);
    let t = (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / dd).clamp(0.0, 1.0);
    (p[0] - a[0] - t * d[0]).hypot(p[1] - a[1] - t * d[1])
}

// ------------------------------------------------------------------ drawing helpers: polylines, NaN between pieces

const BREAK: [f64; 2] = [f64::NAN, f64::NAN];

fn add(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

fn scaled(a: [f64; 2], s: f64) -> [f64; 2] {
    [a[0] * s, a[1] * s]
}

fn zigzag(a: [f64; 2], b: [f64; 2], width: f64) -> Vec<[f64; 2]> {
    let turns = 5;
    let d = [b[0] - a[0], b[1] - a[1]];
    let length = d[0].hypot(d[1]);
    if length == 0.0 {
        return vec![a, b];
    }
    let n = [-d[1] / length, d[0] / length];
    let count = 2 * turns + 1;
    let mut out = vec![a];
    for k in 0..count {
        let s = 0.2 + 0.6 * k as f64 / (count - 1) as f64;
        let wiggle = if k == 0 || k == count - 1 {
            0.0
        } else if k % 2 == 1 {
            -1.0
        } else {
            1.0
        };
        out.push(add(add(a, scaled(d, s)), scaled(n, wiggle * width)));
    }
    out.push(b);
    out
}

fn dashpot(a: [f64; 2], b: [f64; 2], width: f64) -> Vec<[f64; 2]> {
    let d = [b[0] - a[0], b[1] - a[1]];
    let length = d[0].hypot(d[1]);
    if length == 0.0 {
        return vec![a, b];
    }
    let n = [-d[1] / length, d[0] / length];
    let (bottom, mouth, plate) = (add(a, scaled(d, 0.35)), add(a, scaled(d, 0.65)), add(a, scaled(d, 0.5)));
    vec![
        a,
        bottom,
        BREAK,
        add(mouth, scaled(n, width)),
        add(bottom, scaled(n, width)),
        add(bottom, scaled(n, -width)),
        add(mouth, scaled(n, -width)),
        BREAK,
        add(plate, scaled(n, 0.75 * width)),
        add(plate, scaled(n, -0.75 * width)),
        BREAK,
        plate,
        b,
    ]
}

/// A hatched ground line through `at`, across `toward` (a unit vector pointing into the ground).
fn ground(at: [f64; 2], toward: [f64; 2], size: f64) -> Vec<[f64; 2]> {
    let n = [-toward[1], toward[0]];
    let mut out = vec![add(at, scaled(n, -0.8 * size)), add(at, scaled(n, 0.8 * size)), BREAK];
    for k in 0..5 {
        let s = -0.8 + 0.4 * k as f64;
        let p = add(at, scaled(n, s * size));
        out.extend([
            p,
            add(p, scaled([toward[0] - n[0], toward[1] - n[1]], 0.35 * size)),
            BREAK,
        ]);
    }
    out
}

fn circle(c: [f64; 2], r: f64) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = (0..13)
        .map(|k| {
            let t = std::f64::consts::TAU * k as f64 / 12.0;
            [c[0] + r * t.cos(), c[1] + r * t.sin()]
        })
        .collect();
    out.push(BREAK);
    out
}

/// The axis direction pointing away from the elements on node i (down if there are none).
fn away(frame: &Frame, i: usize) -> [f64; 2] {
    let p = frame.point(i);
    let mut total = [0.0, 0.0];
    for e in &frame.elements {
        if (e.kind.member() || e.kind.link()) && (e.i == i || e.j == Some(i)) {
            let other = match e.j {
                Some(j) => frame.point(if e.i == i { j } else { e.i }),
                None => {
                    let (x, y) = e.anchor.unwrap_or((p[0], p[1]));
                    [x, y]
                }
            };
            let d = [other[0] - p[0], other[1] - p[1]];
            let norm = d[0].hypot(d[1]);
            if norm > 0.0 {
                total = add(total, scaled(d, 1.0 / norm));
            }
        }
    }
    if total[0].hypot(total[1]) < 1e-9 {
        return [0.0, -1.0];
    }
    let axis = usize::from(total[1].abs() > total[0].abs());
    let mut out = [0.0, 0.0];
    out[axis] = -total[axis].signum();
    out
}

/// The node's support symbol at `at`, size h, pointing into the ground.
fn support_symbol(frame: &Frame, i: usize, at: [f64; 2], h: f64) -> Vec<[f64; 2]> {
    let s = frame.nodes[i].support;
    match s {
        Support::Free => return vec![],
        Support::NoTurn => {
            let r = 0.45 * h;
            return vec![
                add(at, [-r, -r]),
                add(at, [r, -r]),
                add(at, [r, r]),
                add(at, [-r, r]),
                add(at, [-r, -r]),
                BREAK,
            ];
        }
        _ => {}
    }
    let down = match s {
        Support::Pinned | Support::RollerX | Support::GuidedX => [0.0, -1.0],
        Support::RollerY | Support::GuidedY => {
            let side = away(frame, i);
            if side[0] != 0.0 { side } else { [-1.0, 0.0] }
        }
        _ => away(frame, i),
    };
    let right = [-down[1], down[0]];
    let p = |x: f64, y: f64| add(add(at, scaled(right, x * h)), scaled(down, -y * h));
    match s {
        Support::Clamped => {
            let mut out = vec![p(-0.9, 0.0), p(0.9, 0.0), BREAK];
            out.extend(ground(p(0.0, 0.0), down, h).into_iter().skip(3));
            out
        }
        Support::GuidedX | Support::GuidedY => {
            let mut out = vec![p(-0.7, 0.0), p(0.7, 0.0), BREAK];
            out.extend(circle(p(-0.4, -0.22), 0.2 * h));
            out.extend(circle(p(0.4, -0.22), 0.2 * h));
            out.extend(ground(p(0.0, -0.44), down, h));
            out
        }
        _ => {
            let mut out = vec![p(0.0, 0.0), p(-0.55, -0.9), p(0.55, -0.9), p(0.0, 0.0), BREAK];
            if s == Support::Pinned {
                out.extend(ground(p(0.0, -0.9), down, h));
            } else {
                out.extend(circle(p(-0.3, -1.08), 0.17 * h));
                out.extend(circle(p(0.3, -1.08), 0.17 * h));
                out.extend(ground(p(0.0, -1.26), down, h));
            }
            out
        }
    }
}

fn spiral(at: [f64; 2], h: f64) -> Vec<[f64; 2]> {
    let end_t = 2.5 * std::f64::consts::TAU;
    let mut out: Vec<[f64; 2]> = (0..60)
        .map(|k| {
            let t = end_t * k as f64 / 59.0;
            let r = h * (0.25 + 0.55 * t / end_t);
            [at[0] + r * t.cos(), at[1] + r * t.sin()]
        })
        .collect();
    let end = *out.last().unwrap();
    let foot = add(end, [0.0, -0.4 * h]);
    out.extend([foot, BREAK]);
    out.extend(ground(foot, [0.0, -1.0], 0.6 * h));
    out
}

/// A load's arrow ending at `at`: along x or y, or round it for a moment (counterclockwise if sign > 0).
fn arrow(at: [f64; 2], dof: usize, sign: f64, h: f64) -> Vec<[f64; 2]> {
    if dof == 2 {
        let r = 1.2 * h;
        let angles: Vec<f64> = (0..16)
            .map(|k| (-0.6 + 1.5 * k as f64 / 15.0) * std::f64::consts::PI * sign)
            .collect();
        let mut out: Vec<[f64; 2]> = angles.iter().map(|t| add(at, [r * t.cos(), r * t.sin()])).collect();
        let a = *angles.last().unwrap();
        let end = *out.last().unwrap();
        let tangent = [-a.sin() * sign, a.cos() * sign];
        let normal = [-tangent[1], tangent[0]];
        let tip = |k: f64| add(end, scaled(add(tangent, scaled(normal, 0.6 * k)), -0.5 * h));
        out.extend([BREAK, tip(1.0), end, tip(-1.0), BREAK]);
        return out;
    }
    let mut d = [0.0, 0.0];
    d[dof] = if sign >= 0.0 { 1.0 } else { -1.0 };
    let side = [-d[1], d[0]];
    let tail = add(at, scaled(d, -2.5 * h));
    vec![
        tail,
        at,
        BREAK,
        add(add(at, scaled(d, -0.6 * h)), scaled(side, 0.35 * h)),
        at,
        add(add(at, scaled(d, -0.6 * h)), scaled(side, -0.35 * h)),
        BREAK,
    ]
}

/// A force's arrow pushing on `at`: its tail back along it, 3h long at full size (`force` a fraction of it).
fn push(at: [f64; 2], force: [f64; 2], h: f64) -> Vec<[f64; 2]> {
    let size = force[0].hypot(force[1]);
    if size < 0.05 {
        return vec![];
    }
    let d = scaled(force, 1.0 / size);
    let side = [-d[1], d[0]];
    let tail = add(at, scaled(d, -3.0 * h * size));
    let head = 0.5 * h;
    vec![
        tail,
        at,
        BREAK,
        add(add(at, scaled(d, -head)), scaled(side, 0.35 * head * 2.0)),
        at,
        add(add(at, scaled(d, -head)), scaled(side, -0.35 * head * 2.0)),
        BREAK,
    ]
}

/// A polyline's pieces, split at its NaNs.
fn pieces(points: &[[f64; 2]]) -> Vec<Vec<[f64; 2]>> {
    points
        .split(|p| p[0].is_nan() || p[1].is_nan())
        .filter(|s| s.len() >= 2)
        .map(|s| s.to_vec())
        .collect()
}

fn xy(x: &[f64], y: &[f64]) -> Vec<[f64; 2]> {
    x.iter().zip(y).map(|(a, b)| [*a, *b]).collect()
}

/// A color mixed with `t` of another.
fn blend(a: Color32, b: Color32, t: f32) -> Color32 {
    let mix = |x: u8, y: u8| ((1.0 - t) * f32::from(x) + t * f32::from(y)).round() as u8;
    Color32::from_rgb(mix(a.r(), b.r()), mix(a.g(), b.g()), mix(a.b(), b.b()))
}

/// What the canvas draws: its lines by role and width, its points, its labels.
type Stroked = (Vec<[f64; 2]>, Color32, f32, Option<LineStyle>); // points, color, width, dashes
type Marked = (Vec<[f64; 2]>, Color32, f32, MarkerShape, bool); // points, color, radius, shape, filled

struct Drawing {
    lines: Vec<Stroked>,
    points: Vec<Marked>,
    labels: Vec<([f64; 2], String)>,
}

pub struct FramePage {
    pub state: FrameState,
    pub worked: Worked,
    pub live: LiveFrame,
    pub display: Display,
    pub trials: Vec<FrameState>,
    first: FrameState,
    pub trial_box: TrialBox,
    tips: HashMap<String, String>,
    hints: HashMap<String, String>,
    pub running: bool,
    /// Paused, the instant the canvas shows, pressed on the trace (`Scrub`); None: now.
    pub scrub: Option<f64>,
    pub speed: usize,
    pub run_time: f64, // s of the page's run (each `pace` s of the frame's)
    handled_at: Option<f64>,
    grab_gain: f64,
    back: Vec<Frame>, // the frames before, for Undo
    forward: Vec<Frame>,
    pub tool: Tool,
    pub support: Support, // what the Support tool gives
    pub selection: Option<Sel>,
    pub pending: Option<usize>, // the first node of a two-click tool
    pointer: Option<[f64; 2]>,
    hand: Option<(usize, [f64; 2])>, // the node the Hand holds, and where it took it
    pulled: bool,
    drag: Option<usize>, // the node the Select tool drags to a new place
    dragged: Option<Frame>,
    template: Vec<Element>, // what a new element of each kind is made as: the last one edited
    pub parts: usize,       // Divide's
    pub view_box: [f64; 4], // the canvas's x0, x1, y0, y1
    unit: f64,              // m: symbols' size
    pixel: f64,             // m a screen pixel on the canvas, as last drawn
    dragging_freq: bool,
    budget: Budget,
}

impl FramePage {
    pub fn new() -> Self {
        let data: Value = serde_json::from_str(DATA).expect("native/data/frame_page.json is the export's");
        let list = data["trials"].as_array().expect("trials");
        let parsed: Vec<(FrameState, String, String)> = list.iter().map(trial).collect();
        let asks = list.iter().map(|t| Ask::from_json(&t["predict"])).collect();
        let trial_box = TrialBox::new(
            parsed.iter().map(|t| t.1.clone()).collect(),
            parsed.iter().map(|t| t.2.clone()).collect(),
            asks,
        );
        let strings = |k: &str| -> HashMap<String, String> {
            data[k]
                .as_object()
                .map(|o| {
                    o.iter()
                        .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
                        .collect()
                })
                .unwrap_or_default()
        };
        let trials: Vec<FrameState> = parsed.into_iter().map(|t| t.0).collect();
        let first = FrameState {
            start: Start::Rest,
            ..trials[0].clone()
        }; // at rest until handled
        let state = FrameState::default();
        let worked = Worked::new(&state.frame);
        let template = vec![
            Element::new(Kind::Beam, 0, Some(1)),
            Element::new(Kind::Bar, 0, Some(1)),
            Element {
                value: 100e3,
                ..Element::new(Kind::Spring, 0, Some(1))
            },
            Element {
                value: 200.0,
                ..Element::new(Kind::Damper, 0, Some(1))
            },
            Element {
                value: 10e3,
                ..Element::new(Kind::TorsionSpring, 0, None)
            },
            Element::mass(0, 10.0),
        ];
        let mut page = Self {
            live: view::live(&state, &worked),
            worked,
            state,
            display: Display::default(),
            trials,
            first: first.clone(),
            trial_box,
            tips: strings("tips"),
            hints: strings("tools"),
            running: false,
            scrub: None,
            speed: SPEED,
            run_time: 0.0,
            handled_at: None,
            grab_gain: 1.0,
            back: vec![],
            forward: vec![],
            tool: Tool::Hand,
            support: Support::Pinned,
            selection: None,
            pending: None,
            pointer: None,
            hand: None,
            pulled: false,
            drag: None,
            dragged: None,
            template,
            parts: 2,
            view_box: [0.0, 3.0, 0.0, 2.0],
            unit: 0.1,
            pixel: 0.01,
            dragging_freq: false,
            budget: Budget::default(),
        };
        page.apply_trial(&first, false);
        page
    }

    fn tip(&self, key: &str) -> String {
        self.tips.get(key).cloned().unwrap_or_default()
    }

    pub fn hint(&self) -> String {
        self.hints.get(self.tool.name()).cloned().unwrap_or_default()
    }

    pub fn built(&self) -> &Frame {
        &self.state.frame
    }

    pub fn can_undo(&self) -> bool {
        !self.back.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.forward.is_empty()
    }

    fn template_of(&self, kind: Kind) -> Element {
        self.template
            .iter()
            .find(|e| e.kind == kind)
            .copied()
            .unwrap_or_else(|| Element::new(kind, 0, None))
    }

    fn keep_template(&mut self, e: Element) {
        if let Some(t) = self.template.iter_mut().find(|t| t.kind == e.kind) {
            *t = e;
        }
    }

    // ------------------------------------------------------------- the state

    /// A setup: its frame, set going as it says (in its mode, or shaken), from t = 0 (`apply_trial`).
    pub fn apply_trial(&mut self, t: &FrameState, keep_history: bool) {
        if keep_history && t.frame != self.state.frame {
            self.record();
        }
        self.state = t.clone();
        self.worked = Worked::new(&self.state.frame);
        self.live = view::live(&self.state, &self.worked);
        self.display.reset();
        self.budget.forget();
        self.show_frame(t.picked.map(Sel::Element), true);
        self.running = t.start != Start::Rest || t.shake;
    }

    fn record(&mut self) {
        self.back.push(self.state.frame.clone());
        self.forward.clear();
    }

    /// The frame edited: its run carries on, or stops at rest if its layout changed (`_set_frame`).
    pub fn set_frame(&mut self, frame: Frame, record: bool, selection: Option<Sel>, fit: bool) {
        self.scrub = None;
        if record && frame != self.state.frame {
            self.record();
        }
        let mut picked = self.state.picked;
        if let Some(Sel::Element(k)) = selection {
            picked = Some(k);
        } else if picked.is_some_and(|p| p >= frame.elements.len()) {
            picked = None;
        }
        self.state.frame = frame.clone();
        self.state.picked = picked;
        self.worked = Worked::new(&frame);
        let carried = self.live.set_frame(frame);
        self.live.set_drive(view::drive(&self.state, &self.worked));
        self.display.reset();
        if !carried {
            self.running = false;
        }
        self.show_frame(selection, fit);
    }

    /// Everything the frame shows, after it changed (`_show_frame`).
    fn show_frame(&mut self, selection: Option<Sel>, fit: bool) {
        let count = self.worked.result.as_ref().map_or(0, |r| r.hz.len());
        if self.state.mode >= count.max(1) {
            self.state.mode = count.saturating_sub(1);
        }
        self.selection = selection;
        if self.pending.is_some_and(|p| p >= self.state.frame.nodes.len()) {
            self.pending = None;
        }
        if fit {
            self.fit();
        }
    }

    /// The canvas's view fitted to the frame (`fit`).
    pub fn fit(&mut self) {
        let f = &self.state.frame;
        let (mut x0, mut x1, mut y0, mut y1) = f.extent();
        if f.nodes.is_empty() {
            (x0, x1, y0, y1) = (0.0, 3.0, 0.0, 2.0);
        }
        let grid = self.state.grid;
        let size = (x1 - x0).max(y1 - y0).max(4.0 * grid);
        let pad = (0.25 * size).max(2.0 * grid);
        self.view_box = [x0 - pad, x1 + pad, y0 - pad, y1 + pad];
        self.unit = 0.035 * (size + 2.0 * pad);
    }

    pub fn undo(&mut self) {
        if let Some(back) = self.back.pop() {
            self.forward.push(self.state.frame.clone());
            self.set_frame(back, false, None, true);
        }
    }

    pub fn redo(&mut self) {
        if let Some(forward) = self.forward.pop() {
            self.back.push(self.state.frame.clone());
            self.set_frame(forward, false, None, true);
        }
    }

    pub fn clear(&mut self) {
        let f = &self.state.frame;
        let empty = Frame {
            lumped: f.lumped,
            theory: f.theory,
            zeta: f.zeta,
            ..Frame::default()
        };
        self.set_frame(empty, true, None, true);
    }

    fn touched(&mut self) {
        self.scrub = None; // a hand on it: back to now
        if self.handled_at.is_none() {
            self.handled_at = Some(self.run_time);
        }
    }

    /// Whether the reader has handled the frame (a pluck, a tap, a mode started).
    pub fn handled(&self) -> bool {
        self.handled_at.is_some()
    }

    /// The shaker, the plotted DOF, the color or the tab changed (`_on_field`).
    pub fn changed(&mut self, new: FrameState) {
        let was_shaking = self.state.shake;
        let drive_changed = new.shake != self.state.shake
            || new.force != self.state.force
            || new.freq_hz != self.state.freq_hz
            || new.drive_node != self.state.drive_node
            || new.drive_dof != self.state.drive_dof;
        self.state = new;
        if drive_changed {
            self.live.set_drive(view::drive(&self.state, &self.worked));
            if self.state.shake && !was_shaking && !self.running {
                self.running = true; // switched on, it sets the frame going
            }
        }
    }

    /// The shaker's frequency dragged on the Response tab, to `f` Hz.
    pub fn drag_freq(&mut self, f: f64) {
        let new = FrameState {
            freq_hz: f.clamp(FREQ_BOUNDS.0, FREQ_BOUNDS.1),
            ..self.state.clone()
        };
        self.changed(new);
    }

    /// The model's settings changed: lumped mass, the beams' theory, Rayleigh damping (`_on_model`).
    pub fn set_model(&mut self, lumped: bool, theory: Theory, zeta: f64) {
        let frame = Frame {
            lumped,
            theory,
            zeta,
            ..self.state.frame.clone()
        };
        self.set_frame(frame, true, self.selection, false);
    }

    /// The grid new nodes snap to (`_on_grid`).
    pub fn set_grid(&mut self, grid: f64) {
        self.state.grid = grid;
        self.fit();
    }

    // ------------------------------------------------------------- the modes: a click starts one

    /// The frame set swinging in a mode (undamped, or the state space's), from its full swing (`_start_mode`).
    pub fn start_mode(&mut self, mode: usize, start: Start) {
        self.touched();
        self.state.mode = mode;
        self.state.start = start;
        if let Some((q, v)) = view::mode_start(&self.state, &self.worked) {
            self.live.start(&q, Some(&v));
            self.display.reset();
            self.running = true;
        }
    }

    // ------------------------------------------------------------- the hand

    fn grabbed(&mut self) {
        self.touched();
        self.grab_gain = self.display.gain(&self.state.frame);
    }

    fn pulled_by(&mut self, node: usize, dx: f64, dy: f64) {
        self.live.hold(node, (dx / self.grab_gain, dy / self.grab_gain));
    }

    fn released(&mut self) {
        self.live.let_go();
        self.display.reset();
        self.running = true; // a pluck sets it going
    }

    /// A tap on `node` (`_on_tapped`).
    pub fn tap(&mut self, node: usize) {
        self.touched();
        let impulse = view::tap_impulse(&self.live, node);
        if impulse == (0.0, 0.0) {
            return;
        }
        self.live.tap(node, impulse);
        self.display.reset();
        self.running = true;
    }

    /// A pluck: node held `(dx, dy)` m off in the drawing, then let go (tests).
    pub fn pluck(&mut self, node: usize, dx: f64, dy: f64) {
        self.grabbed();
        self.pulled_by(node, dx, dy);
        self.released();
    }

    // ------------------------------------------------------------- the canvas's tools

    fn snap(&self, p: [f64; 2]) -> [f64; 2] {
        let g = self.state.grid;
        [(p[0] / g).round() * g, (p[1] / g).round() * g]
    }

    fn node_near(&self, p: [f64; 2]) -> Option<usize> {
        let f = &self.state.frame;
        let mut best = None;
        let mut reach = NODE_PX * self.pixel;
        for i in 0..f.nodes.len() {
            let d = distance(f.point(i), p);
            if d <= reach {
                best = Some(i);
                reach = d;
            }
        }
        best
    }

    fn element_near(&self, p: [f64; 2]) -> Option<usize> {
        let f = &self.state.frame;
        let mut best = None;
        let mut reach = ELEMENT_PX * self.pixel;
        for (k, e) in f.elements.iter().enumerate() {
            if !(e.kind.member() || e.kind.link()) {
                continue;
            }
            let b = match e.j {
                Some(j) => f.point(j),
                None => {
                    let (x, y) = e.anchor.unwrap_or_default();
                    [x, y]
                }
            };
            let d = segment_distance(p, f.point(e.i), b);
            if d <= reach {
                best = Some(k);
                reach = d;
            }
        }
        best
    }

    /// Pick an item (`select`).
    pub fn select(&mut self, selection: Option<Sel>) {
        self.selection = selection;
        if let Some(Sel::Element(k)) = selection {
            self.state.picked = Some(k);
        }
    }

    fn commit(&mut self, frame: Frame, selection: Option<Sel>) {
        self.selection = selection;
        self.set_frame(frame, true, selection, true);
    }

    /// The node at p (snapped), made if there isn't one; None if the frame is full.
    fn node_for(&self, frame: &Frame, p: [f64; 2]) -> (Frame, Option<usize>) {
        let found = self.node_near(p).or_else(|| frame.node_at(p[0], p[1], 1e-9));
        if let Some(i) = found {
            return (frame.clone(), Some(i));
        }
        if frame.nodes.len() >= MAX_NODES {
            return (frame.clone(), None);
        }
        (frame.with_node(p[0], p[1], Support::Free), Some(frame.nodes.len()))
    }

    /// A press at p (the canvas's meters): what the tool does (`press`).
    pub fn press(&mut self, p: [f64; 2], right: bool) {
        if right {
            self.pending = None;
            return;
        }
        let f = self.state.frame.clone();
        let hit = self.node_near(p);
        let s = self.snap(p);
        match self.tool {
            Tool::Hand => {
                if let Some(h) = hit {
                    self.hand = Some((h, p));
                    self.pulled = false;
                    self.grabbed();
                }
            }
            Tool::Select => match hit {
                Some(h) => {
                    self.drag = Some(h);
                    self.dragged = None;
                    self.select(Some(Sel::Node(h)));
                }
                None => {
                    let k = self.element_near(p);
                    self.select(k.map(Sel::Element));
                }
            },
            Tool::Node => match hit {
                Some(h) => self.select(Some(Sel::Node(h))),
                None if f.nodes.len() < MAX_NODES => {
                    let n = f.nodes.len();
                    self.commit(f.with_node(s[0], s[1], Support::Free), Some(Sel::Node(n)));
                }
                None => {}
            },
            Tool::Beam | Tool::Bar | Tool::Spring | Tool::Damper => {
                let kind = self.tool.joins().expect("a two-click tool");
                let at = hit.map_or(s, |h| f.point(h));
                let Some(a) = self.pending else {
                    let (g, i) = self.node_for(&f, at);
                    let Some(i) = i else {
                        return;
                    };
                    self.pending = Some(i);
                    if g != f {
                        self.commit(g, Some(Sel::Node(i)));
                    }
                    return;
                };
                if kind.link() && hit.is_none() {
                    // to the ground at s
                    if distance(s, f.point(a)) > 0.0 {
                        let e = Element {
                            i: a,
                            j: None,
                            anchor: Some((s[0], s[1])),
                            ..self.template_of(kind)
                        };
                        self.pending = None;
                        let k = f.elements.len();
                        self.commit(f.with_element(e), Some(Sel::Element(k)));
                    }
                    return;
                }
                let (g, b) = self.node_for(&f, at);
                let Some(b) = b.filter(|b| *b != a) else {
                    return;
                };
                let joined = g
                    .elements
                    .iter()
                    .any(|e| e.kind == kind && ((e.i == a && e.j == Some(b)) || (e.i == b && e.j == Some(a))));
                self.pending = if kind.member() { Some(b) } else { None };
                if joined {
                    return;
                }
                let e = Element {
                    i: a,
                    j: Some(b),
                    anchor: None,
                    ..self.template_of(kind)
                };
                let k = g.elements.len();
                self.commit(g.with_element(e), Some(Sel::Element(k)));
            }
            Tool::Torsion | Tool::Mass => {
                let Some(h) = hit else {
                    return;
                };
                let kind = if self.tool == Tool::Mass {
                    Kind::Mass
                } else {
                    Kind::TorsionSpring
                };
                if f.elements.iter().any(|e| e.kind == kind && e.i == h && e.j.is_none()) {
                    self.select(Some(Sel::Node(h)));
                } else {
                    let e = Element {
                        i: h,
                        j: None,
                        ..self.template_of(kind)
                    };
                    self.commit(f.with_element(e), Some(Sel::Node(h)));
                }
            }
            Tool::Support => {
                let Some(h) = hit else {
                    return;
                };
                let node = f.nodes[h];
                let support = if node.support == self.support {
                    Support::Free
                } else {
                    self.support
                };
                self.commit(f.replace_node(h, Node { support, ..node }), Some(Sel::Node(h)));
            }
        }
    }

    /// The pointer dragged to p (`drag_to`).
    pub fn drag_to(&mut self, p: [f64; 2]) {
        self.pointer = Some(p);
        if let Some((node, from)) = self.hand {
            let d = [p[0] - from[0], p[1] - from[1]];
            if d[0].hypot(d[1]) > 2.0 * self.pixel {
                self.pulled = true;
            }
            if self.pulled {
                self.pulled_by(node, d[0], d[1]);
            }
        } else if let Some(i) = self.drag {
            let s = self.snap(p);
            let f = &self.state.frame;
            let other = f.node_at(s[0], s[1], 1e-9);
            if other.is_none() || other == Some(i) {
                let node = f.nodes[i];
                self.dragged = Some(f.replace_node(
                    i,
                    Node {
                        x: s[0],
                        y: s[1],
                        ..node
                    },
                ));
            }
        }
    }

    /// The press let go (`release`).
    pub fn release(&mut self) {
        if let Some((node, _)) = self.hand.take() {
            let pulled = std::mem::take(&mut self.pulled);
            if pulled {
                self.released();
            } else {
                self.tap(node);
            }
            return;
        }
        if let (Some(i), Some(f)) = (self.drag, self.dragged.take()) {
            self.commit(f, Some(Sel::Node(i)));
        }
        self.drag = None;
    }

    /// A click at p: a press let go at once.
    pub fn click(&mut self, p: [f64; 2]) {
        self.press(p, false);
        self.release();
    }

    pub fn delete_selected(&mut self) {
        let Some(sel) = self.selection else {
            return;
        };
        let f = match sel {
            Sel::Node(i) => self.state.frame.without_node(i),
            Sel::Element(k) => self.state.frame.without_element(k),
        };
        self.pending = None;
        self.commit(f, None);
    }

    /// Esc: drop the element half drawn.
    pub fn cancel(&mut self) {
        self.pending = None;
    }

    pub fn set_tool(&mut self, tool: Tool) {
        self.tool = tool;
        self.pending = None;
    }

    // ------------------------------------------------------------- the selected item's boxes

    /// Node i's point mass, torsion spring and torsion damper to the ground (their indices).
    fn node_extras(&self, i: usize) -> [Option<usize>; 3] {
        let mut found = [None; 3];
        for (k, e) in self.state.frame.elements.iter().enumerate() {
            if e.i != i || e.j.is_some() {
                continue;
            }
            let slot = match e.kind {
                Kind::Mass => 0,
                Kind::TorsionSpring => 1,
                Kind::TorsionDamper => 2,
                _ => continue,
            };
            if found[slot].is_none() {
                found[slot] = Some(k);
            }
        }
        found
    }

    /// A node's boxes changed: its place, support, point mass and torsion spring and damper (`_on_node_box`).
    #[allow(clippy::too_many_arguments)]
    pub fn set_node(
        &mut self,
        i: usize,
        x: f64,
        y: f64,
        support: Support,
        mass: f64,
        inertia: f64,
        torsion: f64,
        torsion_c: f64,
    ) {
        let mut f = self.state.frame.clone();
        let mut node = Node::new(x, y, support);
        if f.node_at(x, y, 1e-9).is_some_and(|o| o != i) {
            // two nodes can't share a point
            node.x = f.nodes[i].x;
            node.y = f.nodes[i].y;
        }
        f = f.replace_node(i, node);
        let extras = self.node_extras(i);
        let wanted = [
            (Kind::Mass, mass, inertia),
            (Kind::TorsionSpring, torsion * 1e3, 0.0),
            (Kind::TorsionDamper, torsion_c, 0.0),
        ];
        let mut drop = vec![];
        for ((kind, value, inertia), at) in wanted.into_iter().zip(extras) {
            if value > 0.0 || (kind == Kind::Mass && inertia > 0.0) {
                let e = Element {
                    value,
                    inertia,
                    ..Element::new(kind, i, None)
                };
                match at {
                    None => f = f.with_element(e),
                    Some(k) if f.elements[k] != e => f = f.replace_element(k, e),
                    Some(_) => {}
                }
                if kind != Kind::TorsionDamper {
                    self.keep_template(e);
                }
            } else if let Some(k) = at {
                drop.push(k);
            }
        }
        drop.sort_unstable_by(|a, b| b.cmp(a));
        for k in drop {
            f = f.without_element(k);
        }
        if f != self.state.frame {
            self.set_frame(f, true, Some(Sel::Node(i)), false);
        }
    }

    /// A member's boxes changed: its kind, material and section (`_on_member_box`).
    pub fn set_member(&mut self, k: usize, kind: Kind, material: Material, section: Section) {
        let e = self.state.frame.elements[k];
        let section = Section {
            wall: section.wall.min(section.depth / 2.0),
            ..section
        };
        let new = Element {
            kind,
            material,
            section,
            ..e
        };
        self.keep_template(new);
        if new != e {
            let f = self.state.frame.replace_element(k, new);
            self.set_frame(f, true, Some(Sel::Element(k)), false);
        }
    }

    /// A spring's or damper's value changed (`_on_link_box`): kN/m for a spring, N·s/m for a damper.
    pub fn set_link(&mut self, k: usize, shown: f64) {
        let e = self.state.frame.elements[k];
        let value = shown * if e.kind == Kind::Spring { 1e3 } else { 1.0 };
        let new = Element { value, ..e };
        self.keep_template(new);
        if new != e {
            let f = self.state.frame.replace_element(k, new);
            self.set_frame(f, true, Some(Sel::Element(k)), false);
        }
    }

    /// Cut the picked member into `parts` (`_on_divide`).
    pub fn divide(&mut self, k: usize, parts: usize) {
        if self.state.frame.nodes.len() + parts - 1 > MAX_NODES {
            return;
        }
        let f = self.state.frame.divide(k, parts);
        self.set_frame(f, true, None, true);
    }

    // ------------------------------------------------------------- the run

    /// Run on by `duration` s of the page's run at once (tests and the parity check), in slices.
    pub fn run_for(&mut self, duration: f64) {
        let end = self.run_time + duration;
        while self.run_time < end - 1e-9 && self.live.held.is_none() && self.live.model.is_some() {
            let wall = (end - self.run_time).min(STEP) + 1e-12;
            let p = self.live.pace();
            self.live.run(wall * p);
            self.run_time += wall;
        }
        self.after_step();
    }

    fn after_step(&mut self) {
        if let Some(at) = self.handled_at
            && self.run_time - at >= PLAYED_AFTER
        {
            self.trial_box.played = true;
        }
    }

    pub fn clock(&self) -> String {
        match self.scrubbed() {
            Some(s) => format!("t = {} s (paused at {} s)", number(s, 4), number(self.live.t, 4)),
            None => format!("t = {} s", number(self.live.t, 4)),
        }
    }

    /// The instant scrubbed to, if it's before now.
    pub fn scrubbed(&self) -> Option<f64> {
        self.scrub.filter(|s| *s < self.live.t - 1e-9)
    }

    /// The canvas as drawn now, the display carried on (`_draw_live`); paused and scrubbed, as it was then.
    pub fn canvas_view(&mut self) -> view::CanvasView {
        if let Some(s) = self.scrubbed()
            && let Some(then) = view::canvas_at(&self.state, &self.live, &self.display, s)
        {
            return then;
        }
        view::canvas_view(&self.state, &self.live, &mut self.display)
    }

    fn paint(theme: &ThemeData) -> impl Fn(&str) -> Color32 + use<> {
        let dark = theme.dark;
        let roles: HashMap<String, Color32> = [
            "mass.0",
            "mass.1",
            "mode.0",
            "structure",
            "grey",
            "muted",
            "strong",
            "faint",
            "force",
            "fit",
            "background",
            "cell_border",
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
    fn number_box(
        ui: &mut egui::Ui,
        label: &str,
        value: &mut f64,
        range: (f64, f64),
        digits: usize,
        suffix: &str,
        tip: &str,
    ) -> bool {
        let l = ui.label(label);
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
        let name = label.trim_end_matches(':').to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
        let changed = r.changed();
        rich::tip(r, tip);
        ui.end_row();
        changed
    }

    fn combo<T: Copy + PartialEq>(
        ui: &mut egui::Ui,
        name: &str,
        value: &mut T,
        items: &[(T, String)],
        width: f32,
        tip: &str,
    ) -> bool {
        let before = *value;
        let shown = items.iter().find(|(v, _)| *v == before).map_or("", |(_, n)| n.as_str());
        let r = egui::ComboBox::from_id_salt(name)
            .selected_text(shown)
            .width(width)
            .show_ui(ui, |ui| {
                for (v, n) in items {
                    ui.selectable_value(value, *v, n.as_str());
                }
            })
            .response;
        let name = name.to_string();
        r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::ComboBox, true, &name));
        rich::tip(r, tip);
        *value != before
    }

    /// A node box and a DOF combo on one row (`_dof_boxes`).
    #[allow(clippy::too_many_arguments)]
    fn dof_boxes(
        ui: &mut egui::Ui,
        label: &str,
        named: &str,
        node: &mut usize,
        dof: &mut usize,
        top: usize,
        tip: &str,
    ) -> bool {
        let l = ui.label(label);
        let mut changed = false;
        ui.horizontal(|ui| {
            let mut shown = *node + 1;
            let name = format!("{named} node");
            let r = ui
                .add(egui::DragValue::new(&mut shown).range(1..=top.max(1)).speed(0.1))
                .labelled_by(l.id);
            r.widget_info(move || egui::WidgetInfo::labeled(egui::Role::SpinButton, true, &name));
            if rich::tip(r, tip).changed() {
                *node = shown - 1;
                changed = true;
            }
            let items: Vec<(usize, String)> = DOF_CHOICES
                .iter()
                .enumerate()
                .map(|(i, c)| (i, c.to_string()))
                .collect();
            let name = format!("{named} DOF");
            changed |= Self::combo(ui, &name, dof, &items, 110.0, tip);
        });
        ui.end_row();
        changed
    }

    fn properties(&mut self, ui: &mut egui::Ui) {
        ui.strong("Selected");
        let sel = self.selection;
        let f = self.state.frame.clone();
        match sel {
            Some(Sel::Node(i)) if i < f.nodes.len() => {
                let node = f.nodes[i];
                let extras = self.node_extras(i);
                let el = |k: Option<usize>| k.map(|k| f.elements[k]);
                let (mut x, mut y, mut support) = (node.x, node.y, node.support);
                let mass = el(extras[0]);
                let (mut m, mut j) = (mass.map_or(0.0, |e| e.value), mass.map_or(0.0, |e| e.inertia));
                let mut torsion = el(extras[1]).map_or(0.0, |e| e.value / 1e3);
                let mut torsion_c = el(extras[2]).map_or(0.0, |e| e.value);
                ui.label(format!("Node {}", i + 1));
                let mut changed = false;
                egui::Grid::new("node").num_columns(2).show(ui, |ui| {
                    changed |= Self::number_box(ui, "x:", &mut x, (-100.0, 100.0), 3, " m", &self.tip("x"));
                    changed |= Self::number_box(ui, "y:", &mut y, (-100.0, 100.0), 3, " m", &self.tip("y"));
                    ui.label("Support:");
                    let items: Vec<(Support, String)> = SUPPORTS.iter().map(|s| (*s, s.name().to_string())).collect();
                    changed |= Self::combo(ui, "Support", &mut support, &items, 170.0, &self.tip("support"));
                    ui.end_row();
                    changed |= Self::number_box(
                        ui,
                        "Point mass m:",
                        &mut m,
                        (0.0, 1e6),
                        3,
                        " kg",
                        &self.tip("point_mass"),
                    );
                    changed |= Self::number_box(
                        ui,
                        "…its J:",
                        &mut j,
                        (0.0, 1e5),
                        4,
                        " kg·m²",
                        &self.tip("point_inertia"),
                    );
                    changed |= Self::number_box(
                        ui,
                        "Torsion spring:",
                        &mut torsion,
                        (0.0, 1e9),
                        3,
                        " kN·m/rad",
                        &self.tip("torsion"),
                    );
                    changed |= Self::number_box(
                        ui,
                        "Torsion damper:",
                        &mut torsion_c,
                        (0.0, 1e9),
                        3,
                        " N·m·s/rad",
                        &self.tip("torsion_c"),
                    );
                });
                if changed {
                    self.set_node(i, x, y, support, m, j, torsion, torsion_c);
                }
            }
            Some(Sel::Element(k)) if k < f.elements.len() && f.elements[k].kind.member() => {
                let e = f.elements[k];
                let sec = e.section;
                ui.label(format!(
                    "{} {}: nodes {}–{}",
                    e.kind.name(),
                    k + 1,
                    e.i + 1,
                    e.j.map_or(0, |j| j + 1)
                ));
                let (mut kind, mut mat, mut shape) = (e.kind, e.material.name, sec.shape);
                let (mut depth, mut width, mut wall) = (sec.depth * 1e3, sec.width * 1e3, sec.wall * 1e3);
                let mut changed = false;
                egui::Grid::new("member").num_columns(2).show(ui, |ui| {
                    ui.label("Kind:");
                    let kinds: Vec<(Kind, String)> = [Kind::Beam, Kind::Bar]
                        .iter()
                        .map(|k| (*k, k.name().to_string()))
                        .collect();
                    changed |= Self::combo(ui, "Kind", &mut kind, &kinds, 120.0, &self.tip("kind"));
                    ui.end_row();
                    ui.label("Material:");
                    let mats: Vec<(&str, String)> = MATERIALS.iter().map(|m| (m.name, m.name.to_string())).collect();
                    changed |= Self::combo(ui, "Material", &mut mat, &mats, 120.0, &self.tip("material"));
                    ui.end_row();
                    ui.label("Section:");
                    let shapes: Vec<(Shape, String)> = SHAPES.iter().map(|s| (*s, s.name().to_string())).collect();
                    changed |= Self::combo(ui, "Section", &mut shape, &shapes, 120.0, &self.tip("shape"));
                    ui.end_row();
                    changed |= Self::number_box(
                        ui,
                        "Depth (in plane):",
                        &mut depth,
                        (0.1, 5000.0),
                        1,
                        " mm",
                        &self.tip("depth"),
                    );
                    if shape == Shape::Tube {
                        changed |= Self::number_box(ui, "Wall:", &mut wall, (0.1, 2500.0), 1, " mm", &self.tip("wall"));
                    } else {
                        changed |=
                            Self::number_box(ui, "Width:", &mut width, (0.1, 5000.0), 1, " mm", &self.tip("width"));
                    }
                });
                let length = f.length(&e);
                let r = (sec.inertia() / sec.area()).sqrt();
                rich::label(
                    ui,
                    &format!(
                        "L = {} m, A = {} mm², I = {} mm⁴, L/r = {} (slenderness).",
                        number(length, 4),
                        practice::number(sec.area() * 1e6, 4),
                        practice::number(sec.inertia() * 1e12, 4),
                        number(length / r, 3)
                    ),
                    true,
                );
                if changed {
                    let section = Section {
                        shape,
                        depth: depth / 1e3,
                        width: width / 1e3,
                        wall: wall / 1e3,
                    };
                    self.set_member(k, kind, material(mat), section);
                }
                let mut divide = false;
                ui.horizontal(|ui| {
                    let l = ui.label("Into:");
                    let r = ui
                        .add(egui::DragValue::new(&mut self.parts).range(2..=16).speed(0.1))
                        .labelled_by(l.id);
                    r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::SpinButton, true, "Divide into parts"));
                    let b = ui.button("Divide");
                    divide = rich::tip(b, &self.tip("divide")).clicked();
                });
                if divide {
                    let parts = self.parts;
                    self.divide(k, parts);
                }
            }
            Some(Sel::Element(k)) if k < f.elements.len() && f.elements[k].kind.link() => {
                let e = f.elements[k];
                let spring = e.kind == Kind::Spring;
                ui.label(format!("{} {}", e.kind.name(), k + 1));
                let mut shown = if spring { e.value / 1e3 } else { e.value };
                let mut changed = false;
                egui::Grid::new("link").num_columns(2).show(ui, |ui| {
                    let (label, suffix) = if spring {
                        ("Stiffness k:", " kN/m")
                    } else {
                        ("Damping c:", " N·s/m")
                    };
                    changed |= Self::number_box(ui, label, &mut shown, (0.0, 1e12), 3, suffix, &self.tip("value"));
                });
                let end = e.j.map_or("the ground".to_string(), |j| format!("node {}", j + 1));
                rich::label(
                    ui,
                    &format!("From node {} to {end}, {} m long.", e.i + 1, number(f.length(&e), 4)),
                    true,
                );
                if changed {
                    self.set_link(k, shown);
                }
            }
            _ => {
                rich::label(ui, EMPTY_NOTE, true);
            }
        }
        let b = ui.add_enabled(self.selection.is_some(), egui::Button::new("Delete"));
        if rich::tip(b, DELETE_TIP).clicked() {
            self.delete_selected();
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        self.properties(ui);

        ui.add_space(6.0);
        ui.strong("Model");
        let f = self.state.frame.clone();
        let (mut lumped, mut theory, mut zeta) = (f.lumped, f.theory, 100.0 * f.zeta);
        let mut grid = self.state.grid;
        let mut model = false;
        egui::Grid::new("model").num_columns(2).show(ui, |ui| {
            ui.label("Mass:");
            let masses = vec![(false, "Consistent".to_string()), (true, "Lumped".to_string())];
            model |= Self::combo(ui, "Mass", &mut lumped, &masses, 120.0, &self.tip("lumped"));
            ui.end_row();
            ui.label("Beams:");
            let theories: Vec<(Theory, String)> = THEORIES.iter().map(|t| (*t, t.name().to_string())).collect();
            model |= Self::combo(ui, "Beams", &mut theory, &theories, 150.0, &self.tip("theory"));
            ui.end_row();
            model |= Self::number_box(ui, "Damping ζ:", &mut zeta, (0.0, 50.0), 2, " %", &self.tip("zeta"));
            ui.label("Grid:");
            let grids: Vec<(u64, String)> = GRIDS
                .iter()
                .map(|g| (g.to_bits(), format!("{} m", number(*g, 6))))
                .collect();
            let mut bits = GRIDS
                .iter()
                .min_by(|a, b| (*a - grid).abs().total_cmp(&(*b - grid).abs()))
                .unwrap()
                .to_bits();
            if Self::combo(ui, "Grid", &mut bits, &grids, 100.0, &self.tip("grid")) {
                grid = f64::from_bits(bits);
            }
            ui.end_row();
        });
        if model {
            self.set_model(lumped, theory, zeta / 100.0);
        }
        if grid != self.state.grid {
            self.set_grid(grid);
        }

        ui.add_space(6.0);
        ui.strong("Shaker");
        let mut s = self.state.clone();
        let (node, dof) = view::drive_at(&s, &self.worked);
        let out = view::out_at(&s, &self.worked);
        let top = s.frame.nodes.len();
        let r = ui.checkbox(&mut s.shake, "Shake the frame");
        let mut changed = rich::tip(r, &self.tip("shake")).changed();
        egui::Grid::new("shaker").num_columns(2).show(ui, |ui| {
            let (mut n, mut d) = (node, dof);
            if Self::dof_boxes(ui, "At node:", "Shaker", &mut n, &mut d, top, &self.tip("drive_at")) {
                s.drive_node = Some(n);
                s.drive_dof = d;
                changed = true;
            }
            let unit = if dof == 2 { " N·m" } else { " N" };
            changed |= Self::number_box(ui, "Force F:", &mut s.force, (-1e7, 1e7), 3, unit, &self.tip("force"));
            changed |= Self::number_box(
                ui,
                "Frequency f:",
                &mut s.freq_hz,
                FREQ_BOUNDS,
                3,
                " Hz",
                &self.tip("freq"),
            );
            let (mut on, mut od) = (out / 3, out % 3);
            if Self::dof_boxes(ui, "Plot at:", "Plotted", &mut on, &mut od, top, &self.tip("out_at")) {
                if s.drive_node.is_none() {
                    s.drive_node = Some(node);
                    s.drive_dof = dof;
                }
                s.out = Some(3 * on + od);
                changed = true;
            }
        });

        ui.add_space(6.0);
        ui.strong("Show");
        egui::Grid::new("show").num_columns(2).show(ui, |ui| {
            ui.label("Matrix:");
            let matrices: Vec<(Matrix, String)> = MATRICES.iter().map(|m| (*m, m.name().to_string())).collect();
            changed |= Self::combo(ui, "Matrix", &mut s.matrix, &matrices, 130.0, &self.tip("matrix"));
            ui.end_row();
        });
        let r = ui.checkbox(&mut s.free_only, "Free DOFs only");
        changed |= rich::tip(r, &self.tip("free_only")).changed();
        egui::Grid::new("shade").num_columns(2).show(ui, |ui| {
            ui.label("Shade by:");
            let colors: Vec<(Color, String)> = COLORS.iter().map(|c| (*c, c.name().to_string())).collect();
            changed |= Self::combo(ui, "Shade by", &mut s.color, &colors, 140.0, &self.tip("color"));
            ui.end_row();
        });
        if changed {
            self.changed(s);
        }

        ui.separator();
        let runs = self.trial_box.ui(ui, TRIALS_TIP);
        for run in runs {
            if let Run::Trial(i) = run {
                let t = self.trials[i].clone();
                self.apply_trial(&t, true);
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
            if self.tool == Tool::Support {
                let items: Vec<(Support, String)> = SUPPORTS[1..].iter().map(|s| (*s, s.name().to_string())).collect();
                let mut support = self.support;
                if Self::combo(ui, "Support kind", &mut support, &items, 170.0, &self.tip("support")) {
                    self.support = support;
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
            if rich::tip(clear, "<p>Start again from an empty grid (Undo brings it back).</p>").clicked() {
                self.clear();
            }
        });
        rich::label(ui, &self.hint(), true);
    }

    /// What the canvas draws now (`FrameCanvas.draw`).
    fn drawing(&self, cv: &view::CanvasView, paint: &dyn Fn(&str) -> Color32) -> Drawing {
        let dragged = self.dragged.as_ref();
        let f = dragged.unwrap_or(&self.state.frame);
        let q = (dragged.is_none() && cv.q.len() == f.n_dof()).then_some(&cv.q);
        let h = self.unit;
        let at = |i: usize| {
            let p = f.point(i);
            q.map_or(p, |q| [p[0] + q[3 * i], p[1] + q[3 * i + 1]])
        };
        let (mut bars, mut beams, mut links, mut ghost, mut supports) = (vec![], vec![], vec![], vec![], vec![]);
        for (k, e) in f.elements.iter().enumerate() {
            if e.kind.member()
                && let Some(j) = e.j
            {
                let line = match q {
                    Some(q) => {
                        let (x, y) = member_curve(f, k, q, 16);
                        ghost.extend([f.point(e.i), f.point(j), BREAK]);
                        let mut l = xy(&x, &y);
                        l.push(BREAK);
                        l
                    }
                    None => vec![f.point(e.i), f.point(j), BREAK],
                };
                if e.kind == Kind::Beam {
                    beams.extend(line);
                } else {
                    bars.extend(line);
                }
            } else if e.kind.link() {
                let a = at(e.i);
                let b = match e.j {
                    Some(j) => at(j),
                    None => {
                        let (x, y) = e.anchor.unwrap_or_default();
                        [x, y]
                    }
                };
                let shape = if e.kind == Kind::Spring {
                    zigzag(a, b, 0.3 * h)
                } else {
                    dashpot(a, b, 0.3 * h)
                };
                links.extend(shape);
                links.push(BREAK);
                if e.j.is_none() {
                    let d = [b[0] - a[0], b[1] - a[1]];
                    let n = d[0].hypot(d[1]).max(1e-300);
                    links.extend(ground(b, [d[0] / n, d[1] / n], 0.7 * h));
                }
            } else if e.kind == Kind::TorsionSpring && e.j.is_none() {
                links.extend(spiral(at(e.i), 0.8 * h));
            } else if e.kind == Kind::TorsionDamper && e.j.is_none() {
                links.extend(circle(at(e.i), 0.6 * h));
                links.extend(ground(add(at(e.i), [0.0, -0.6 * h]), [0.0, -1.0], 0.6 * h));
            }
        }
        for i in 0..f.nodes.len() {
            supports.extend(support_symbol(f, i, at(i), h));
        }
        let mut lines = vec![
            (ghost, paint("grey"), 1.0, Some(LineStyle::Dotted { spacing: 3.0 })),
            (supports, paint("structure"), 1.5, None),
            (links, paint("structure"), 1.5, None),
            (bars, paint("mass.1"), 2.0, None),
            (beams, paint("mass.0"), 4.0, None),
        ];
        if dragged.is_none() {
            for s in &cv.strokes {
                let c = paint(s.role);
                let shade = c.gamma_multiply(s.level as f32 / LEVELS as f32);
                lines.push((xy(&s.x, &s.y), shade, 6.0, None));
            }
        }
        // the selection
        let mut ring = vec![];
        match self.selection {
            Some(Sel::Node(i)) if i < f.nodes.len() => ring.push(at(i)),
            Some(Sel::Element(k)) if k < f.elements.len() => {
                let e = f.elements[k];
                if e.kind.member()
                    && let Some(j) = e.j
                {
                    let lit = match q {
                        Some(q) => {
                            let (x, y) = member_curve(f, k, q, 16);
                            xy(&x, &y)
                        }
                        None => vec![at(e.i), at(j)],
                    };
                    lines.push((lit, paint("force"), 3.0, None));
                } else if e.kind.link() {
                    let b = match e.j {
                        Some(j) => at(j),
                        None => {
                            let (x, y) = e.anchor.unwrap_or_default();
                            [x, y]
                        }
                    };
                    lines.push((vec![at(e.i), b], paint("force"), 3.0, None));
                }
            }
            _ => {}
        }
        if self.state.shake {
            let (node, dof) = view::drive_at(&self.state, &self.worked);
            if node < f.nodes.len() {
                lines.push((arrow(at(node), dof, 1.0, h), paint("force"), 2.5, None));
            }
        }
        if dragged.is_none() {
            let mut arrows = vec![];
            for r in &cv.reactions {
                if r.node >= f.nodes.len() {
                    continue;
                }
                let p = at(r.node);
                arrows.extend(push(p, [r.fx, r.fy], h));
                if r.moment.abs() >= 0.05 {
                    arrows.extend(arrow(p, 2, r.moment, h * (0.4 + 0.6 * r.moment.abs())));
                }
            }
            lines.push((arrows, paint("fit"), 2.0, None));
        }
        if let (Some(a), Some(pointer)) = (self.pending, self.pointer)
            && a < f.nodes.len()
        {
            let end = self.node_near(pointer).map_or(self.snap(pointer), |n| f.point(n));
            lines.push((
                vec![f.point(a), end],
                paint("grey"),
                1.5,
                Some(LineStyle::Dashed { length: 6.0 }),
            ));
        }
        let nodes: Vec<[f64; 2]> = (0..f.nodes.len()).map(at).collect();
        let mut heavy: Vec<usize> = f
            .elements
            .iter()
            .filter(|e| e.kind == Kind::Mass && e.value > 0.0)
            .map(|e| e.i)
            .collect();
        heavy.sort_unstable();
        heavy.dedup();
        let mut points = vec![
            (
                heavy.iter().map(|i| nodes[*i]).collect(),
                paint("structure"),
                7.5,
                MarkerShape::Square,
                true,
            ),
            (nodes.clone(), paint("background"), 4.0, MarkerShape::Circle, true),
            (nodes.clone(), paint("structure"), 4.0, MarkerShape::Circle, false),
            (ring, paint("force"), 8.0, MarkerShape::Circle, false),
        ];
        let probe = view::out_at(&self.state, &self.worked);
        if probe / 3 < f.nodes.len() {
            points.push((vec![at(probe / 3)], paint("strong"), 9.0, MarkerShape::Square, false));
        }
        let offset = 0.25 * self.unit;
        let labels = nodes
            .iter()
            .enumerate()
            .map(|(i, p)| ([p[0] + offset, p[1] + offset], (i + 1).to_string()))
            .collect();
        Drawing { lines, points, labels }
    }

    /// The canvas drawn and handled; its live readout's text back.
    fn canvas(&mut self, ui: &mut egui::Ui, height: f32, paint: &dyn Fn(&str) -> Color32) -> String {
        let cv = self.canvas_view();
        let drawing = self.drawing(&cv, paint);
        let muted = paint("muted");
        let [x0, x1, y0, y1] = self.view_box;
        crate::shown::record("label", CANVAS_NAME);
        let pressed = ui.input(|i| i.pointer.press_origin());
        let response = still(ui, "frame canvas", height, "x (m)", "y (m)")
            .editing()
            .x_unprefixed()
            .y_unprefixed()
            .with(|p| p.data_aspect(1.0))
            .show(ui, move |pu| {
                pu.set_plot_bounds(PlotBounds::from_min_max([x0, y0], [x1, y1]));
                for (pts, c, w, style) in drawing.lines {
                    for piece in pieces(&pts) {
                        let line = egui_plot::Line::new("", PlotPoints::from(piece))
                            .color(c)
                            .width(w)
                            .allow_band(false);
                        pu.line(match style {
                            Some(s) => line.style(s),
                            None => line,
                        });
                    }
                }
                for (pts, c, r, shape, filled) in drawing.points {
                    if pts.is_empty() {
                        continue;
                    }
                    pu.points(
                        egui_plot::Points::new("", PlotPoints::from(pts))
                            .radius(r)
                            .shape(shape)
                            .filled(filled)
                            .color(c),
                    );
                }
                for (p, text) in drawing.labels {
                    pu.text(
                        Text::new("", PlotPoint::new(p[0], p[1]), text)
                            .color(muted)
                            .anchor(Align2::LEFT_BOTTOM),
                    );
                }
                let r = pu.response();
                let to = |p: egui::Pos2| {
                    let v = pu.plot_from_screen(p);
                    [v.x, v.y]
                };
                let origin = r.drag_started().then(|| pressed.map(to)).flatten();
                let clicked = r.clicked().then(|| pressed.map(to)).flatten();
                let right = r.secondary_clicked();
                let now = pu.pointer_coordinate().map(|p| [p.x, p.y]);
                let pixel = pu.transform().dvalue_dpos()[0].abs();
                (origin, now, r.dragged(), r.drag_stopped(), clicked, right, pixel)
            });
        rich::tip(response.response.clone(), &self.tip("canvas"));
        plots::named(&response.response, CANVAS_NAME);
        let (origin, now, dragged, stopped, clicked, right, pixel) = response.inner;
        self.pixel = pixel;
        if right {
            self.press([0.0, 0.0], true);
        }
        if let Some(o) = origin {
            self.press(o, false);
        }
        if let Some(p) = now {
            if dragged || origin.is_some() {
                self.drag_to(p);
            } else {
                self.pointer = Some(p);
            }
        }
        if stopped {
            self.release();
        }
        if let Some(c) = clicked {
            self.click(c);
        }
        cv.text
    }

    fn modes_table(&mut self, ui: &mut egui::Ui) {
        let rows = view::mode_rows(&self.worked);
        let mut clicked = None;
        let selected = self.state.mode;
        egui::ScrollArea::vertical()
            .id_salt("modes table")
            .max_height(6.0 * (TEXT_PX + 8.0))
            .show(ui, |ui| {
                egui::Grid::new("modes").striped(true).num_columns(5).show(ui, |ui| {
                    for head in ["Mode", "f (Hz)", "Axial", "Bending", "Springs"] {
                        rich::tip(ui.strong(head), &self.tip("table"));
                    }
                    ui.end_row();
                    for (r, row) in rows.iter().enumerate() {
                        for cell in row {
                            if ui.selectable_label(r == selected, cell).clicked() {
                                clicked = Some(r);
                            }
                        }
                        ui.end_row();
                    }
                });
            });
        if let Some(r) = clicked {
            self.start_mode(r, Start::Mode);
        }
    }

    fn center(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        self.tools(ui);
        let height = (ui.available_height() - 250.0).clamp(220.0, 620.0);
        let text = self.canvas(ui, height, paint);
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
                .on_hover_text("The page's seconds per second.");
            speed.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, "Speed"));
            ui.label(self.clock());
        });
        rich::label(ui, &text, false);
        self.modes_table(ui);
        rich::painted(ui, &view::summary(&self.worked), false, paint);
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
            TAB_ASSEMBLY => self.assembly(ui, paint),
            TAB_RESPONSE => self.response(ui, paint),
            TAB_FORMULATIONS => self.formulations(ui, paint),
            _ => {
                rich::label(
                    ui,
                    "<p>The notes, with their equations and figures, open in the browser: <b>Notes</b> in the run bar, or F1.</p>",
                    false,
                );
            }
        }
    }

    /// The Assembly tab's view: the picked element's, or the picked node's (`_draw_assembly`).
    pub fn assembly_view(&self) -> view::AssemblyView {
        match self.selection {
            Some(Sel::Node(i)) => {
                let state = FrameState {
                    picked: None,
                    ..self.state.clone()
                };
                view::assembly_view(&state, &self.worked, Some(i))
            }
            _ => view::assembly_view(&self.state, &self.worked, None),
        }
    }

    fn assembly(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let av = self.assembly_view();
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
                            let r = matrix_table(ui, b, paint);
                            rich::tip(r, &tip);
                        }
                    }
                }
            });
    }

    fn response(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let rv = view::response_view(&self.state, &self.worked, &self.live);
        rich::label(ui, &rv.note, true);
        let (strong, fit, force) = (paint("strong"), paint("fit"), paint("force"));
        let h = ((ui.available_height() - 40.0) / 3.0).max(150.0);
        let logs = |f: &[f64], y: &[f64]| -> Vec<[f64; 2]> {
            f.iter()
                .zip(y)
                .filter(|(a, b)| **a > 0.0 && **b > 0.0)
                .map(|(a, b)| [a.log10(), b.log10()])
                .collect()
        };
        let mag = |z: &[faer::c64]| -> Vec<f64> { z.iter().map(|z| z.norm().max(1e-300)).collect() };
        let degrees = |z: &[faer::c64]| -> Vec<f64> { z.iter().map(|z| z.im.atan2(z.re).to_degrees()).collect() };
        let has = !rv.freqs.is_empty();
        let (fx0, fx1) = if has {
            (rv.freqs[0].log10(), rv.freqs[rv.freqs.len() - 1].log10())
        } else {
            (0.0, 3.0)
        };
        let peak = rv.exact.iter().map(|z| z.norm()).fold(0.0f64, f64::max);
        let (exact_m, conv_m) = (
            logs(&rv.freqs, &mag(&rv.exact)),
            logs(&rv.freqs, &mag(&rv.conventional)),
        );
        let drive = rv.drive_hz.clamp(FREQ_BOUNDS.0, FREQ_BOUNDS.1).log10();
        let response = still(ui, "frame receptance", h, "Frequency (Hz)", &rv.magnitude_label)
            .logs(true, true)
            .legend()
            .show(ui, move |p| {
                p.set_plot_bounds_x(fx0..=fx1);
                if peak > 0.0 {
                    p.set_plot_bounds_y(peak.log10() - 5.0..=peak.log10() + 0.5);
                }
                if has {
                    p.line(
                        egui_plot::Line::new("State space (exact)", PlotPoints::from(exact_m))
                            .color(strong)
                            .width(2.0),
                    );
                    p.line(
                        egui_plot::Line::new("Conventional (real modes)", PlotPoints::from(conv_m))
                            .color(fit)
                            .width(2.0)
                            .style(LineStyle::Dashed { length: 6.0 }),
                    );
                }
                p.vline(VLine::new("", drive).color(force).width(2.0));
                let r = p.response();
                let bounds = p.plot_bounds();
                let line_x = p.screen_from_plot(PlotPoint::new(drive, bounds.max()[1])).x;
                let near = r
                    .interact_pointer_pos()
                    .is_some_and(|at| (at.x - line_x).abs() <= LINE_REACH_PX);
                let top = p.screen_from_plot(PlotPoint::new(
                    drive,
                    bounds.min()[1] + 0.92 * (bounds.max()[1] - bounds.min()[1]),
                ));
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
        ui.painter()
            .text(top, Align2::CENTER_CENTER, "◀▶", FontId::proportional(10.0), force);
        rich::tip(response.response.clone(), "<p>The shaker's frequency: drag it.</p>");
        plots::named(&response.response, "The receptance from the shaker, by both models");
        if started && near {
            self.dragging_freq = true;
        }
        if self.dragging_freq
            && dragged
            && let Some(at) = pointer
        {
            self.drag_freq(10f64.powf(at.x));
        }
        if stopped {
            self.dragging_freq = false;
        }
        let phase_x: Vec<f64> = rv.freqs.iter().map(|f| f.log10()).collect();
        let (pe, pc) = (
            xy(&phase_x, &degrees(&rv.exact)),
            xy(&phase_x, &degrees(&rv.conventional)),
        );
        let response = still(ui, "frame phase", h, "Frequency (Hz)", "Phase (°)")
            .logs(true, false)
            .show(ui, move |p| {
                p.set_plot_bounds_x(fx0..=fx1);
                p.set_plot_bounds_y(-185.0..=185.0);
                if has {
                    p.line(egui_plot::Line::new("", PlotPoints::from(pe)).color(strong).width(2.0));
                    p.line(
                        egui_plot::Line::new("", PlotPoints::from(pc))
                            .color(fit)
                            .width(2.0)
                            .style(LineStyle::Dashed { length: 6.0 }),
                    );
                }
            });
        plots::named(&response.response, "The receptance's phase");
        let end = rv.t.last().copied().unwrap_or(0.0);
        let (tx0, tx1) = ((end - rv.span).max(0.0), end.max(rv.span));
        let trace = xy(&rv.t, &rv.y);
        let top_y = rv.y.iter().fold(0.0f64, |m, y| m.max(y.abs()));
        let top_y = if top_y > 0.0 { top_y } else { 1.0 }; // at rest: in m, as the Python's
        let label = format!("{} ({})", rv.trace_label, rv.trace_unit);
        let scrub_at = self.scrub;
        let response = still(ui, "frame trace", h, "Time (s)", &label).show(ui, move |p| {
            p.set_plot_bounds_x(tx0..=tx1);
            p.set_plot_bounds_y(-1.1 * top_y..=1.1 * top_y);
            p.line(
                egui_plot::Line::new("", PlotPoints::from(trace))
                    .color(strong)
                    .width(1.5),
            );
            if let Some(s) = scrub_at {
                p.vline(egui_plot::VLine::new("", s).color(strong).width(1.5));
            }
            (p.pointer_coordinate(), p.response().dragged() || p.response().clicked())
        });
        if let Some(s) = scrub_at {
            plots::scrub_diamond(ui, &response.transform, s, strong);
        }
        plots::named(&response.response, "The plotted DOF as it moves");
        rich::tip(
            response.response.clone(),
            "<p>The plotted DOF as it moves. Paused, press or drag across it to see the frame then.</p>",
        );
        let (pointer, pressed) = response.inner;
        if pressed
            && !self.running
            && let Some(at) = pointer
            && let (Some(first), Some(last)) = (self.live.records.t.first(), self.live.records.t.last())
        {
            self.scrub = Some(at.x.clamp(first.max(tx0), *last));
        }
    }

    fn formulations(&mut self, ui: &mut egui::Ui, paint: &dyn Fn(&str) -> Color32) {
        let fv = view::formulations_view(&self.state, &self.worked);
        rich::label(ui, &fv.note, true);
        let mut clicked = None;
        let selected = self.state.mode;
        egui::ScrollArea::vertical()
            .id_salt("formulations table")
            .max_height(8.0 * (TEXT_PX + 8.0))
            .show(ui, |ui| {
                egui::Grid::new("formulations")
                    .striped(true)
                    .num_columns(6)
                    .show(ui, |ui| {
                        for head in ["Mode", "f (Hz)", "ζ", "f exact", "ζ exact", "MPC"] {
                            rich::tip(ui.strong(head), &self.tip("forms"));
                        }
                        ui.end_row();
                        for (r, row) in fv.rows.iter().enumerate() {
                            for cell in row {
                                if ui.selectable_label(r == selected, cell).clicked() {
                                    clicked = Some(r);
                                }
                            }
                            ui.end_row();
                        }
                    });
            });
        if let Some(r) = clicked {
            self.start_mode(r, Start::Damped);
        }
        rich::label(ui, &fv.shape_note, true);
        let c = paint("mode.0");
        let lines = pieces(&xy(&fv.x, &fv.y));
        let dots = xy(&fv.dots_x, &fv.dots_y);
        let h = (ui.available_height() - 10.0).max(200.0);
        let response = still(ui, "argand", h, "Re ψ", "Im ψ")
            .with(|p| p.data_aspect(1.0))
            .show(ui, move |p| {
                p.set_plot_bounds(PlotBounds::from_min_max([-1.05, -1.05], [1.05, 1.05]));
                for l in lines {
                    p.line(egui_plot::Line::new("", PlotPoints::from(l)).color(c).width(1.5));
                }
                if !dots.is_empty() {
                    p.points(
                        egui_plot::Points::new("", PlotPoints::from(dots))
                            .radius(3.5)
                            .filled(true)
                            .color(c),
                    );
                }
            });
        plots::named(&response.response, "The picked mode's shape in the complex plane");
    }

    fn keys(&mut self, ui: &egui::Ui) {
        if ui.ctx().egui_wants_keyboard_input() {
            return;
        }
        let (undo, redo, redo_y, escape, delete) = ui.input_mut(|i| {
            (
                i.consume_shortcut(&egui::KeyboardShortcut::new(Modifiers::COMMAND, Key::Z)),
                i.consume_shortcut(&egui::KeyboardShortcut::new(
                    Modifiers::COMMAND | Modifiers::SHIFT,
                    Key::Z,
                )),
                i.consume_shortcut(&egui::KeyboardShortcut::new(Modifiers::COMMAND, Key::Y)),
                i.key_pressed(Key::Escape),
                i.key_pressed(Key::Delete),
            )
        });
        if redo || redo_y {
            self.redo();
        } else if undo {
            self.undo();
        }
        if escape {
            self.cancel();
        }
        if delete {
            self.delete_selected();
        }
    }
}

/// " ×10ⁿ" in superscript digits (none for n = 0): a matrix's common power of ten, as a screen reader reads it.
fn superscript(n: i32) -> String {
    if n == 0 {
        return String::new();
    }
    let digits: String = n
        .to_string()
        .chars()
        .map(|c| match c {
            '-' => '⁻',
            d => ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'][d.to_digit(10).unwrap_or(0) as usize],
        })
        .collect();
    format!(" ×10{digits}")
}

/// A matrix block typeset as a table (`matrix_html`): its common power of ten in the corner, a dot for an exact zero,
/// the picked element's share tinted, the held and unused DOFs grayed and struck out.
pub(crate) fn matrix_table(ui: &mut egui::Ui, b: &Block, paint: &dyn Fn(&str) -> Color32) -> egui::Response {
    let a = b.matrix.as_ref().expect("a matrix block");
    let top = a.data.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let scale = if top > 0.0 { top.log10().floor() as i32 } else { 0 };
    let entry = |v: f64| {
        if v == 0.0 || v.abs() < 1e-12 * top {
            "·".to_string()
        } else {
            number(v / 10f64.powi(scale), 3).replace('-', "−")
        }
    };
    let power = if scale == 0 {
        String::new()
    } else {
        format!(" ×10<sup>{}</sup>", scale.to_string().replace('-', "−"))
    };
    let title = format!("{}{power}", b.title);
    let (text, grey, border) = (ui.visuals().text_color(), paint("grey"), paint("cell_border"));
    let (lit, dim) = (
        blend(paint("background"), paint("force"), 0.22),
        blend(paint("background"), paint("grey"), 0.18),
    );
    let job = |t: &str, c: Color32| rich::job(t, c, c, f32::INFINITY);
    let width = |t: &str| ui.fonts_mut(|f| f.layout_job(job(t, text)).size().x);
    let pad = 4.0;
    let row_h = TEXT_PX + 2.0 * pad;
    let cells: Vec<Vec<String>> = (0..a.rows)
        .map(|r| (0..a.cols).map(|c| entry(a.at(r, c))).collect())
        .collect();
    let first_w = b.rows.iter().map(|r| width(r)).fold(width(&title), f32::max) + 2.0 * pad;
    let col_w: Vec<f32> = (0..a.cols)
        .map(|c| {
            (0..a.rows)
                .map(|r| width(&cells[r][c]))
                .fold(width(&b.cols[c]), f32::max)
                + 2.0 * pad
        })
        .collect();
    let total = vec2(first_w + col_w.iter().sum::<f32>(), row_h * (a.rows + 1) as f32);
    let (rect, response) = ui.allocate_exact_size(total, Sense::hover());
    let p = ui.painter_at(rect.expand(1.0));
    let struck_r = |r: usize| b.struck_rows.as_ref().is_some_and(|s| s[r]);
    let struck_c = |c: usize| b.struck_cols.as_ref().is_some_and(|s| s[c]);
    let xs: Vec<f32> = std::iter::once(rect.left())
        .chain(col_w.iter().scan(rect.left() + first_w, |x, w| {
            let at = *x;
            *x += w;
            Some(at)
        }))
        .collect();
    let cell = |r: usize, c: usize| {
        // r, c: 0 the headers
        let x = xs[c];
        let w = if c == 0 { first_w } else { col_w[c - 1] };
        egui::Rect::from_min_size(pos2(x, rect.top() + r as f32 * row_h), vec2(w, row_h))
    };
    let write = |r: egui::Rect, t: &str, c: Color32, right: bool, strike: bool| {
        let galley = ui.fonts_mut(|f| f.layout_job(job(t, c)));
        let at = if right {
            pos2(r.right() - pad - galley.size().x, r.center().y - galley.size().y / 2.0)
        } else {
            pos2(r.left() + pad, r.center().y - galley.size().y / 2.0)
        };
        let size = galley.size();
        p.galley(at, galley, c);
        if strike {
            let y = at.y + size.y / 2.0;
            p.line_segment([pos2(at.x, y), pos2(at.x + size.x, y)], Stroke::new(1.0, c));
        }
    };
    write(cell(0, 0), &title, text, false, false);
    for (c, name) in b.cols.iter().enumerate() {
        let s = struck_c(c);
        write(cell(0, c + 1), name, if s { grey } else { text }, false, s);
    }
    for r in 0..a.rows {
        let sr = struck_r(r);
        write(cell(r + 1, 0), &b.rows[r], if sr { grey } else { text }, false, sr);
        for c in 0..a.cols {
            let rc = cell(r + 1, c + 1);
            let struck = sr || struck_c(c);
            let tinted = b.tint.as_ref().is_some_and(|t| t[r][c]);
            if tinted {
                p.rect_filled(rc, 0.0, lit);
            } else if struck {
                p.rect_filled(rc, 0.0, dim);
            }
            let t = &cells[r][c];
            let dot = t == "·";
            write(rc, t, if struck || dot { grey } else { text }, true, struck && !dot);
        }
    }
    for r in 0..=a.rows + 1 {
        let y = rect.top() + r as f32 * row_h;
        p.line_segment([pos2(rect.left(), y), pos2(rect.right(), y)], Stroke::new(1.0, border));
    }
    for &x in xs.iter().chain(std::iter::once(&rect.right())) {
        p.line_segment([pos2(x, rect.top()), pos2(x, rect.bottom())], Stroke::new(1.0, border));
    }
    let name = format!("{}{} matrix, {} by {}", b.title, superscript(scale), a.rows, a.cols);
    response.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Label, true, &name));
    response
}

impl Default for FramePage {
    fn default() -> Self {
        Self::new()
    }
}

impl Page for FramePage {
    fn has_motion(&self) -> bool {
        true
    }

    fn running(&self) -> bool {
        self.running
    }

    fn set_running(&mut self, on: bool) {
        self.running = on;
        self.scrub = (!on && self.live.records.len() > 1).then_some(self.live.t);
    }

    fn reset(&mut self) {
        self.scrub = None;
        self.live.reset();
        self.display.reset();
        self.running = false;
        self.budget.forget();
    }

    fn started(&self) -> bool {
        self.live.t > 0.0
    }

    fn has_defaults(&self) -> bool {
        true
    }

    fn defaults(&mut self) {
        let first = FrameState {
            tab: self.state.tab,
            ..self.first.clone()
        };
        self.apply_trial(&first, true);
        self.running = false;
        self.trial_box.unpick();
    }

    fn can_pluck(&self) -> bool {
        true
    }

    /// The picked node (the last if none is) pulled 0.05 m in the drawing, up.
    fn pluck_hold(&mut self) {
        let n = self.state.frame.nodes.len();
        let node = match self.selection {
            Some(Sel::Node(i)) if i < n => i,
            _ => n.saturating_sub(1),
        };
        self.grabbed();
        self.pulled_by(node, 0.0, 0.05);
    }

    fn pluck_release(&mut self) {
        self.released();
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
        self.apply_trial(&t, true);
        self.trial_box.show_note(i);
    }

    fn step_trial(&mut self, by: i32) {
        if let Some(Run::Trial(i)) = self.trial_box.step(by) {
            let t = self.trials[i].clone();
            self.apply_trial(&t, true);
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
            .downcast_ref::<FrameState>()
            .expect("Frame builder's setup is its state");
        self.apply_trial(t, true);
    }

    fn step(&mut self, seconds: f64) {
        self.run_for(seconds);
    }

    fn sim_clock(&self) -> Option<(f64, f64)> {
        Some((self.run_time, SPEEDS[self.speed]))
    }

    fn set_speed(&mut self, speed: f64) -> bool {
        let Some(i) = crate::timing::speed_index(&SPEEDS, speed) else {
            return false;
        };
        self.speed = i;
        true
    }

    fn frame(&mut self, dt: f64) {
        if !self.running || self.live.model.is_none() || self.drag.is_some() {
            return;
        }
        let pace = self.live.result.as_ref().map_or(0.0, pace);
        let wanted = dt * SPEEDS[self.speed] * pace;
        let duration = wanted.min(self.budget.allows(wanted));
        let (began, before) = (Instant::now(), self.live.t);
        crate::timing::stepping(|| self.live.run(duration));
        let ran = self.live.t - before;
        if ran > 0.0 && pace > 0.0 {
            self.budget.spent(began.elapsed().as_secs_f64(), ran);
            self.run_time += ran / pace;
        } else if self.live.held.is_some() {
            self.run_time += dt * SPEEDS[self.speed];
        }
        self.after_step();
    }

    fn ui(&mut self, ui: &mut egui::Ui, theme: &ThemeData) {
        let paint = Self::paint(theme);
        self.keys(ui);
        present::left("frame controls")
            .resizable(true)
            .default_size(300.0)
            .size_range(230.0..=400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| self.controls(ui));
            });
        present::right("frame tabs")
            .resizable(true)
            .default_size(460.0)
            .size_range(320.0..=700.0)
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
