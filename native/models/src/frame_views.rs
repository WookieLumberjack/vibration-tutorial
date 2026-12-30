//! The Frame builder page's view model: its state, and what each panel shows of the frame and its live run
//! (`view_models/frame_builder.py`).
//!
//! `FrameState` is the page's state (its trials, problems and Defaults); `Worked` the frame worked out once (its
//! assembly, modes and both models), which the Python caches by the frame. Each panel is one function of them and
//! the run: `canvas_view` (the frame drawn now, exaggerated by `Display`, its members shaded by force, the supports'
//! reactions), `assembly_view` (the global matrix and the picked element's own), `response_view` (the receptance by
//! both models and the plotted DOF's trace), `formulations_view` (the modes beside the state space's), `mode_rows`
//! and `summary`.
//!
//! Working on it: each function mirrors its Python, texts included; `tests/frame_views.rs` holds them to
//! `tests/golden/frame_views.json`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::OnceLock;

use faer::c64;
use vib_kernels::linalg::Mat;

use crate::frame::{Assembly, Frame, Kind, Modes, Theory, assemble, dof_label, member_curve, member_forces, modes};
use crate::frame_response::{FRF_POINTS, Formulations, formulations, frf, frf_grid, transpose_times};
use crate::live_frame::{Drive, LiveFrame, first_hz};
use crate::text::{fmt, number, tint};

pub const TAB_ASSEMBLY: usize = 0;
pub const TAB_RESPONSE: usize = 1;
pub const TAB_FORMULATIONS: usize = 2;
pub const TABS: [&str; 3] = ["Assembly", "Response", "Formulations"];
pub const SWING: f64 = 0.08; // the largest move drawn, as a fraction of the frame's size
pub const START_REACH: f64 = 1e-3; // m a meter of the frame's size: a start's, a tap's and a held node's largest move
pub const LEVELS: usize = 4; // a member's force drawn in this many shades
pub const POINTS: usize = 16; // along a member, drawn
pub const MODE_ROWS: usize = 20; // modes listed at most
pub const MATRIX_LIMIT: usize = 90; // DOFs: beyond this the Assembly tab lists the free ones only
pub const TRACE_PERIODS: f64 = 12.0; // of the first mode (or the drive's, if longer) on the Response tab's trace
pub const DOF_NAMES: [&str; 3] = ["u", "v", "θ"];
pub const MPD_FLOOR: f64 = 1e-6; // degrees: an MPD under this is shown as 0
pub const TENSION: &str = "force";
pub const COMPRESSION: &str = "mass.0";
pub const BENDING: &str = "mass.1";

/// The global matrix the Assembly tab shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Matrix {
    K,
    M,
    C,
}

crate::plain_by_name!(Matrix, Matrix::from_key);

pub const MATRICES: [Matrix; 3] = [Matrix::K, Matrix::M, Matrix::C];

impl Matrix {
    pub fn name(self) -> &'static str {
        match self {
            Matrix::K => "Stiffness K",
            Matrix::M => "Mass M",
            Matrix::C => "Damping C",
        }
    }

    /// Its Python enum member's name (`core/plain.py`), its symbol too.
    pub fn key(self) -> &'static str {
        match self {
            Matrix::K => "K",
            Matrix::M => "M",
            Matrix::C => "C",
        }
    }

    pub fn from_key(key: &str) -> Option<Self> {
        MATRICES.into_iter().find(|m| m.key() == key)
    }

    fn of(self, a: &Assembly) -> &Mat {
        match self {
            Matrix::K => &a.k,
            Matrix::M => &a.m,
            Matrix::C => &a.c,
        }
    }
}

/// What the members are shaded by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Color {
    Plain,
    Axial,
    Bending,
}

crate::plain_by_name!(Color, Color::from_key);

pub const COLORS: [Color; 3] = [Color::Plain, Color::Axial, Color::Bending];

impl Color {
    pub fn name(self) -> &'static str {
        match self {
            Color::Plain => "Plain",
            Color::Axial => "Axial force",
            Color::Bending => "Bending moment",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Color::Plain => "PLAIN",
            Color::Axial => "AXIAL",
            Color::Bending => "BENDING",
        }
    }

    pub fn from_key(key: &str) -> Option<Self> {
        COLORS.into_iter().find(|c| c.key() == key)
    }
}

/// How a trial (or Defaults) sets the frame going.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    Rest,
    Mode,
    Damped,
}

crate::plain_by_name!(Start, Start::from_key);

pub const STARTS: [Start; 3] = [Start::Rest, Start::Mode, Start::Damped];

impl Start {
    pub fn name(self) -> &'static str {
        match self {
            Start::Rest => "At rest",
            Start::Mode => "In the mode picked",
            Start::Damped => "In its damped (complex) mode",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Start::Rest => "REST",
            Start::Mode => "MODE",
            Start::Damped => "DAMPED",
        }
    }

    pub fn from_key(key: &str) -> Option<Self> {
        STARTS.into_iter().find(|s| s.key() == key)
    }
}

/// The page's state (`FrameState`), less its name, note and prediction (the export's).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct FrameState {
    #[cfg_attr(feature = "serde", serde(deserialize_with = "crate::plain::ignored"))] // read by the page (`trial`)
    pub frame: Frame,
    pub mode: usize, // the mode picked (from 0)
    pub start: Start,
    pub tab: usize,
    pub picked: Option<usize>, // the element shown under the Assembly tab's matrix (and tinted in it)
    pub matrix: Matrix,
    pub free_only: bool, // the Assembly tab lists only the free DOFs
    pub grid: f64,       // m: new nodes snap to it
    pub color: Color,
    pub shake: bool,               // the shaker on
    pub drive_node: Option<usize>, // None: the last node free to move along y (`default_drive`)
    pub drive_dof: usize,          // 0 u, 1 v, 2 θ (a moment then)
    pub force: f64,                // N (N·m on a turn)
    pub freq_hz: f64,
    pub out: Option<usize>, // the DOF the Response tab plots (None: the shaker's)
}

impl Default for FrameState {
    fn default() -> Self {
        Self {
            frame: Frame::default(),
            mode: 0,
            start: Start::Mode,
            tab: TAB_ASSEMBLY,
            picked: None,
            matrix: Matrix::K,
            free_only: false,
            grid: 0.25,
            color: Color::Bending,
            shake: false,
            drive_node: None,
            drive_dof: 1,
            force: 100.0,
            freq_hz: 10.0,
            out: None,
        }
    }
}

// ------------------------------------------------------------- the frame worked out once

/// The frame worked out once (`solved`, `formulated`): its assembly, its modes or why there are none, and both
/// models, worked when first asked for.
pub struct Worked {
    pub frame: Frame,
    pub assembly: Assembly,
    pub result: Option<Modes>,
    pub error: String,
    forms: OnceLock<Result<Formulations, String>>,
    receptances: RefCell<Vec<((usize, usize), Receptances)>>,
}

/// The FRF grid and the receptance on it by the state space and by the conventional modes.
pub type Receptances = (Vec<f64>, Vec<c64>, Vec<c64>);

impl Worked {
    pub fn new(frame: &Frame) -> Self {
        let assembly = assemble(frame);
        let (result, error) = match modes(frame, Some(&assembly)) {
            Ok(r) => (Some(r), String::new()),
            Err(e) => (None, e),
        };
        Self {
            frame: frame.clone(),
            assembly,
            result,
            error,
            forms: OnceLock::new(),
            receptances: RefCell::new(vec![]),
        }
    }

    /// Both models (`frame_response::formulations`), or why there are none.
    pub fn formulated(&self) -> &Result<Formulations, String> {
        self.forms.get_or_init(|| match &self.result {
            None => Err(if self.error.is_empty() {
                "Nothing built yet.".into()
            } else {
                self.error.clone()
            }),
            Some(r) => formulations(&self.frame, Some(&self.assembly), Some(r)),
        })
    }

    /// The receptance from DOF `inp` to `out` by both models, on the FRF grid (only for a frame with its models).
    pub fn receptances(&self, inp: usize, out: usize) -> Receptances {
        if let Some((_, r)) = self.receptances.borrow().iter().find(|(k, _)| *k == (inp, out)) {
            return r.clone();
        }
        let forms = self.formulated().as_ref().expect("only a frame with its models");
        let freqs = frf_grid(&forms.result.hz, FRF_POINTS);
        let exact = frf(&forms.exact, &freqs, inp, out).unwrap_or_default();
        let conventional = frf(&forms.conventional, &freqs, inp, out).unwrap_or_default();
        let r = (freqs, exact, conventional);
        self.receptances.borrow_mut().push(((inp, out), r.clone()));
        r
    }
}

/// The frame's size: its extent's larger side (m).
pub fn size(frame: &Frame) -> f64 {
    let (x0, x1, y0, y1) = frame.extent();
    (x1 - x0).max(y1 - y0).max(1e-3)
}

// ------------------------------------------------------------- the shaker and the run

/// (node, DOF): v at the last node free to move so, else the first free DOF, else (0, 1).
pub fn default_drive(worked: &Worked) -> (usize, usize) {
    default_in(&worked.assembly)
}

fn default_in(assembly: &Assembly) -> (usize, usize) {
    let free = assembly.free();
    if let Some(i) = (0..free.len() / 3).rev().find(|i| free[3 * i + 1]) {
        return (i, 1);
    }
    free.iter().position(|f| *f).map_or((0, 1), |d| (d / 3, d % 3))
}

/// The shaker's (node, DOF): the state's, or the default if its node is gone.
pub fn drive_at(state: &FrameState, worked: &Worked) -> (usize, usize) {
    drive_in(state, &worked.assembly)
}

fn drive_in(state: &FrameState, assembly: &Assembly) -> (usize, usize) {
    match state.drive_node {
        Some(n) if n < state.frame.nodes.len() => (n, state.drive_dof),
        _ => default_in(assembly),
    }
}

/// The DOF the Response tab plots: the state's, or the shaker's if its node is gone.
pub fn out_at(state: &FrameState, worked: &Worked) -> usize {
    match state.out {
        Some(o) if o / 3 < state.frame.nodes.len() => o,
        _ => {
            let (node, dof) = drive_at(state, worked);
            3 * node + dof
        }
    }
}

pub fn drive(state: &FrameState, worked: &Worked) -> Drive {
    let (node, dof) = drive_at(state, worked);
    Drive {
        node,
        dof,
        force: if state.shake { state.force } else { 0.0 },
        hz: state.freq_hz,
    }
}

/// The largest node translation in q (every DOF).
pub fn reach(q: &[f64]) -> f64 {
    q.chunks(3).map(|n| n[0].hypot(n[1])).fold(0.0, f64::max)
}

fn reach_c(q: &[c64]) -> f64 {
    q.chunks(3).map(|n| n[0].norm().hypot(n[1].norm())).fold(0.0, f64::max)
}

/// The frame's displacement and velocity to start in the mode picked (its largest move `START_REACH` a meter of
/// the frame's size): the undamped mode, at rest; or the state space's, each node at its own phase. None if the
/// frame has no such mode.
pub fn mode_start(state: &FrameState, worked: &Worked) -> Option<(Vec<f64>, Vec<f64>)> {
    let r = worked.result.as_ref()?;
    if state.mode >= r.hz.len() {
        return None;
    }
    let reach_to = START_REACH * size(&state.frame);
    let n = state.frame.n_dof();
    if state.start == Start::Damped
        && let Ok(forms) = worked.formulated()
        && let Some(m) = forms.modes.get(state.mode)
        && let (Some(shape), Some(pole)) = (&m.shape, m.pole)
    {
        let top = reach_c(shape);
        if top > 0.0 {
            let psi: Vec<c64> = shape.iter().map(|s| s * (reach_to / top)).collect();
            return Some((
                psi.iter().map(|p| p.re).collect(),
                psi.iter().map(|p| (pole * p).re).collect(),
            ));
        }
    }
    let phi: Vec<f64> = (0..n).map(|i| r.shapes.at(i, state.mode)).collect();
    let mut top = reach(&phi);
    if top <= 0.0 {
        // a mode that only turns nodes
        top = phi.iter().skip(2).step_by(3).fold(0.0f64, |m, x| m.max(x.abs())) * size(&state.frame);
    }
    if top <= 0.0 {
        return None;
    }
    Some((phi.iter().map(|p| p * (reach_to / top)).collect(), vec![0.0; n]))
}

/// The run the state sets going: at rest, or in its mode.
pub fn live(state: &FrameState, worked: &Worked) -> LiveFrame {
    let mut run = LiveFrame::new(state.frame.clone(), Some(drive(state, worked)));
    if state.start != Start::Rest
        && let Some((q, v)) = mode_start(state, worked)
    {
        run.start(&q, Some(&v));
    }
    run
}

/// A tap down (along x if the node can't move along y): an impulse that gives the frame the energy a pull of
/// `START_REACH` a meter of its size would store there. (0, 0) if the node can't move.
pub fn tap_impulse(run: &LiveFrame, node: usize) -> (f64, f64) {
    let Some(model) = &run.model else {
        return (0.0, 0.0);
    };
    let free = run.assembly.free();
    let along = if free[3 * node + 1] {
        1
    } else if free[3 * node] {
        0
    } else {
        return (0.0, 0.0);
    };
    let reach_to = START_REACH * size(&run.frame);
    let pulled = run
        .held_shape(node, if along == 1 { (0.0, -reach_to) } else { (-reach_to, 0.0) })
        .expect("the node moves along that DOF");
    let mut kq = vec![0.0; pulled.len()];
    run.assembly.k.mul_add(&pulled, &mut kq);
    let stored = 0.5 * pulled.iter().zip(&kq).map(|(a, b)| a * b).sum::<f64>();
    let x: Vec<f64> = (0..model.size()).map(|i| model.b.at(i, 3 * node + along)).collect();
    let per = run.energies_of(&x).0; // the kinetic energy of a unit impulse
    if stored <= 0.0 || per <= 0.0 {
        return (0.0, 0.0);
    }
    let j = -(stored / per).sqrt();
    if along == 1 { (0.0, j) } else { (j, 0.0) }
}

// ------------------------------------------------------------- how big it's drawn

/// The largest member forces and reactions seen since the last event.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tops {
    pub axial: f64,
    pub bending: f64,
    pub reaction: f64,
    pub moment: f64,
}

/// The canvas's exaggeration and its forces' scale: the largest of each since the last event (a pluck, a tap, a
/// start, an edit, a reset).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Display {
    pub reach: f64, // m, the largest node move seen
    pub top: Tops,
}

impl Display {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// How many times the motion is drawn larger.
    pub fn gain(&self, frame: &Frame) -> f64 {
        let biggest = SWING * size(frame);
        if self.reach > 0.0 {
            (SWING / START_REACH).min(biggest / self.reach)
        } else {
            SWING / START_REACH
        }
    }

    pub fn see(&mut self, q: &[f64], forces: &[[f64; 3]], reactions: &[f64]) {
        self.reach = self.reach.max(reach(q));
        for f in forces.iter().filter(|f| !f[0].is_nan()) {
            self.top.axial = self.top.axial.max(f[0].abs());
            self.top.bending = self.top.bending.max(f[1].abs()).max(f[2].abs());
        }
        for r in reactions.chunks(3) {
            self.top.reaction = self.top.reaction.max(r[0].hypot(r[1]));
            self.top.moment = self.top.moment.max(r[2].abs());
        }
    }
}

// ------------------------------------------------------------- the canvas

/// A polyline's x and y, NaN between its pieces.
type Points = (Vec<f64>, Vec<f64>);

/// Members (or stretches of them) drawn in one shade: a theme role at `level` of `LEVELS`; NaN between.
#[derive(Clone, Debug, PartialEq)]
pub struct Stroke {
    pub role: &'static str,
    pub level: usize,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
}

/// A support's reaction on the frame at a node: its force (as a fraction of the largest since the last event, each
/// way) and its moment (counterclockwise positive, a fraction too).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reaction {
    pub node: usize,
    pub fx: f64,
    pub fy: f64,
    pub moment: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CanvasView {
    pub q: Vec<f64>, // every DOF's displacement, as drawn (exaggerated)
    pub gain: f64,
    pub strokes: Vec<Stroke>,
    pub reactions: Vec<Reaction>,
    pub text: String, // the live readout under the canvas
}

pub fn canvas_view(state: &FrameState, run: &LiveFrame, display: &mut Display) -> CanvasView {
    let frame = &run.frame;
    let q = run.displacements();
    let forces = run.member_forces();
    let reactions = run.reactions();
    display.see(&q, &forces, &reactions);
    let gain = display.gain(frame);
    let drawn: Vec<f64> = q.iter().map(|x| x * gain).collect();
    let strokes = if run.model.is_some() {
        strokes(frame, &drawn, &forces, state.color, display)
    } else {
        vec![]
    };
    let fixed = &run.assembly.fixed;
    let (top, turn) = (display.top.reaction, display.top.moment);
    let rs = (0..frame.nodes.len())
        .filter(|i| fixed[3 * i..3 * i + 3].iter().any(|f| *f))
        .map(|i| {
            let r = &reactions[3 * i..3 * i + 3];
            Reaction {
                node: i,
                fx: if top > 0.0 { r[0] / top } else { 0.0 },
                fy: if top > 0.0 { r[1] / top } else { 0.0 },
                moment: if turn > 0.0 && fixed[3 * i + 2] {
                    r[2] / turn
                } else {
                    0.0
                },
            }
        })
        .collect();
    let text = live_text(state, run, &forces, gain);
    CanvasView {
        q: drawn,
        gain,
        strokes,
        reactions: rs,
        text,
    }
}

/// The canvas as it was at time `s`, from the record (paused, scrubbed): the frame's shape and its members' forces,
/// which follow from the displacements alone, drawn at the gain shown now. The supports' reactions need the
/// velocities and accelerations the record doesn't keep, so none are drawn. None if `s` is outside the record.
pub fn canvas_at(state: &FrameState, run: &LiveFrame, display: &Display, s: f64) -> Option<CanvasView> {
    let frame = &run.frame;
    let q = run.records.at(s, frame.n_dof())?;
    let forces = member_forces(&run.assembly, &q);
    let gain = display.gain(frame);
    let drawn: Vec<f64> = q.iter().map(|x| x * gain).collect();
    let strokes = if run.model.is_some() {
        strokes(frame, &drawn, &forces, state.color, display)
    } else {
        vec![]
    };
    let text = live_text(state, run, &forces, gain).replace(" now ", " then ");
    Some(CanvasView {
        q: drawn,
        gain,
        strokes,
        reactions: vec![],
        text,
    })
}

fn strokes(frame: &Frame, drawn: &[f64], forces: &[[f64; 3]], color: Color, display: &Display) -> Vec<Stroke> {
    if color == Color::Plain {
        return vec![];
    }
    let axial = color == Color::Axial;
    let top = if axial { display.top.axial } else { display.top.bending };
    if top <= 0.0 {
        return vec![];
    }
    let mut bins: BTreeMap<(&'static str, usize), Points> = BTreeMap::new();
    let s: Vec<f64> = (0..POINTS).map(|i| i as f64 / (POINTS - 1) as f64).collect();
    let middle: Vec<f64> = s.windows(2).map(|w| 0.5 * (w[1] + w[0])).collect();
    for (k, e) in frame.elements.iter().enumerate() {
        if !e.kind.member() || e.j.is_none() || (!axial && e.kind != Kind::Beam) {
            continue;
        }
        let (x, y) = member_curve(frame, k, drawn, POINTS);
        let [n, m1, m2] = forces[k];
        for (p, mid) in middle.iter().enumerate() {
            let (value, role) = if axial {
                (n, if n >= 0.0 { TENSION } else { COMPRESSION })
            } else {
                (m1 + (m2 - m1) * mid, BENDING)
            };
            let level = ((value.abs() / top * LEVELS as f64 - 1e-9).ceil().max(0.0) as usize).min(LEVELS);
            if level == 0 {
                continue;
            }
            let bin = bins.entry((role, level)).or_default();
            bin.0.extend([x[p], x[p + 1], f64::NAN]);
            bin.1.extend([y[p], y[p + 1], f64::NAN]);
        }
    }
    bins.into_iter()
        .map(|((role, level), (x, y))| Stroke { role, level, x, y })
        .collect()
}

fn live_text(state: &FrameState, run: &LiveFrame, forces: &[[f64; 3]], gain: f64) -> String {
    if let Some(e) = &run.error {
        return e.clone();
    }
    let mut parts = vec![format!("Drawn {} times larger.", number(gain, 2))];
    let members: Vec<&[f64; 3]> = forces.iter().filter(|f| !f[0].is_nan()).collect();
    if !members.is_empty() && state.color != Color::Plain {
        if state.color == Color::Axial {
            // the first of the largest, as `np.argmax`
            let mut k = 0;
            for (i, f) in members.iter().enumerate() {
                if f[0].abs() > members[k][0].abs() {
                    k = i;
                }
            }
            let n = members[k][0];
            parts.push(format!(
                "Largest axial force now {} ({}).",
                fmt(n.abs(), "N"),
                if n >= 0.0 { "tension" } else { "compression" }
            ));
        } else {
            let top = members.iter().fold(0.0f64, |m, f| m.max(f[1].abs()).max(f[2].abs()));
            parts.push(format!("Largest bending moment now {}.", fmt(top, "N·m")));
        }
    }
    if run.held.is_some() {
        parts.push("Held: let go to pluck it.".into());
    } else if state.shake {
        let (node, dof) = drive_in(state, &run.assembly); // the run's frame is the state's
        parts.push(format!(
            "Shaken at {}, {} Hz.",
            dof_label(3 * node + dof),
            number(state.freq_hz, 4)
        ));
    }
    parts.join(" ")
}

// ------------------------------------------------------------- the readout and the modes

/// The frame's count of nodes, elements, DOFs and modes (rich text; the error in the force's role).
pub fn summary(worked: &Worked) -> String {
    let f = &worked.frame;
    let a = &worked.assembly;
    let count = |v: &[bool]| v.iter().filter(|x| **x).count();
    let mut text = format!(
        "{} nodes, {} elements: {} DOFs, {} held by supports, {} unused, {} free",
        f.nodes.len(),
        f.elements.len(),
        f.n_dof(),
        count(&a.fixed),
        count(&a.unused),
        count(&a.free())
    );
    match &worked.result {
        Some(r) => {
            if r.condensed > 0 {
                text += &format!(", {} of them massless (condensed out)", r.condensed);
            }
            text += &format!(": {} modes.", r.hz.len());
            if r.mechanisms > 0 {
                text += &format!(
                    " <b>{} at 0 Hz</b>: a mechanism, or the frame isn't held.",
                    r.mechanisms
                );
            }
        }
        None => {
            text += ".";
            if !worked.error.is_empty() {
                text += &format!(" {}", tint("force", &worked.error, false));
            }
        }
    }
    text
}

/// The modes' table: each mode's number, f, and its strain energy's shares (axial, bending, springs).
pub fn mode_rows(worked: &Worked) -> Vec<Vec<String>> {
    let Some(r) = &worked.result else {
        return vec![];
    };
    (0..r.hz.len().min(MODE_ROWS))
        .map(|i| {
            if r.hz[i] > 0.0 {
                let mut row = vec![(i + 1).to_string(), number(r.hz[i], 4)];
                row.extend((0..3).map(|j| format!("{:.0} %", 100.0 * r.energy[j][i])));
                row
            } else {
                vec![
                    (i + 1).to_string(),
                    "0 (mechanism)".into(),
                    String::new(),
                    String::new(),
                    String::new(),
                ]
            }
        })
        .collect()
}

// ------------------------------------------------------------- the Assembly tab

/// A paragraph (`text`, rich text) or a matrix to typeset (its rows', columns' names, cells to tint, rows and
/// columns struck out).
#[derive(Clone, Default)]
pub struct Block {
    pub text: String,
    pub matrix: Option<Mat>,
    pub rows: Vec<String>,
    pub cols: Vec<String>,
    pub title: String,
    pub tint: Option<Vec<Vec<bool>>>,
    pub struck_rows: Option<Vec<bool>>,
    pub struck_cols: Option<Vec<bool>>,
}

impl Block {
    fn text(text: String) -> Self {
        Self {
            text,
            ..Self::default()
        }
    }

    fn matrix(matrix: Mat, rows: Vec<String>, cols: Vec<String>, title: String) -> Self {
        Self {
            matrix: Some(matrix),
            rows,
            cols,
            title,
            ..Self::default()
        }
    }
}

#[derive(Clone)]
pub struct AssemblyView {
    pub note: String,
    pub blocks: Vec<Block>,
}

fn names(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

/// The global matrix, then the picked element's own (or, with no element picked, node `node`'s DOFs).
pub fn assembly_view(state: &FrameState, worked: &Worked, node: Option<usize>) -> AssemblyView {
    let f = &worked.frame;
    let a = &worked.assembly;
    let matrix = state.matrix;
    let big = matrix.of(a);
    let n = big.rows;
    if n == 0 {
        return AssemblyView {
            note: String::new(),
            blocks: vec![Block::text("<p>Nothing built yet.</p>".into())],
        };
    }
    let picked = state.picked.filter(|p| *p < f.elements.len());
    let mut tint = vec![vec![false; n]; n];
    if let Some(p) = picked {
        let part = &a.locals[p];
        let own = match matrix {
            Matrix::K => part.stiffness(),
            Matrix::M => part.mass(),
            Matrix::C => part.damping(),
        };
        for (r, &dr) in part.dofs.iter().enumerate() {
            for (c, &dc) in part.dofs.iter().enumerate() {
                if own.at(r, c) != 0.0 {
                    tint[dr][dc] = true;
                }
            }
        }
    }
    let free = a.free();
    let keep: Vec<usize> = if state.free_only || n > MATRIX_LIMIT {
        a.free_dofs()
    } else {
        (0..n).collect()
    };
    let labels: Vec<String> = keep.iter().map(|d| dof_label(*d)).collect();
    let struck: Vec<bool> = keep.iter().map(|d| !free[*d]).collect();
    let whole = Block {
        matrix: Some(big.select(&keep, &keep)),
        rows: labels.clone(),
        cols: labels,
        title: matrix.key().into(),
        tint: Some(
            keep.iter()
                .map(|r| keep.iter().map(|c| tint[*r][*c]).collect())
                .collect(),
        ),
        struck_rows: Some(struck.clone()),
        struck_cols: Some(struck),
        ..Block::default()
    };
    let lit = match picked {
        Some(p) => format!(
            " Tinted: {} {}'s share.",
            f.elements[p].kind.name().to_lowercase(),
            p + 1
        ),
        None => " Pick an element to tint its share and see its own matrices below.".into(),
    };
    let unit = match matrix {
        Matrix::K => "N/m, N/rad and N·m/rad",
        Matrix::M => "kg and kg·m²",
        Matrix::C => "N·s/m and N·m·s/rad",
    };
    let over = if keep.len() < n {
        "the free".to_string()
    } else {
        format!("all {n}")
    };
    let note = format!(
        "{} over {over} DOFs ({unit}).{lit} Grayed and struck: held by a support, or unused.",
        matrix.name()
    );
    let mut blocks = vec![whole];
    if let Some(p) = picked {
        blocks.extend(element_blocks(f, a, p, matrix));
    } else if let Some(i) = node.filter(|i| *i < f.nodes.len()) {
        blocks.push(Block::text(node_text(f, a, i)));
    }
    AssemblyView { note, blocks }
}

fn is_identity(t: &Mat) -> bool {
    (0..t.rows).all(|i| {
        (0..t.cols).all(|j| {
            let eye = if i == j { 1.0 } else { 0.0 };
            (t.at(i, j) - eye).abs() <= 1e-8 + 1e-5 * eye
        })
    })
}

/// Element k: what it is, its own matrix, its T, and Tᵀ(matrix)T on the global DOFs it lands on.
pub fn element_blocks(frame: &Frame, assembly: &Assembly, k: usize, matrix: Matrix) -> Vec<Block> {
    let e = &frame.elements[k];
    let part = &assembly.locals[k];
    let ends = format!(
        "node {}{}",
        e.i + 1,
        e.j.map_or(" to the ground".to_string(), |j| format!(" to node {}", j + 1))
    );
    let mut lines = vec![format!("<p><b>{} {}</b>: {ends}.", e.kind.name(), k + 1)];
    if e.kind.member() || e.kind.link() {
        let (c, s) = (part.angle.cos(), part.angle.sin());
        lines.push(format!(
            " L = {}, γ = {}° (cos γ = {c:.3}, sin γ = {s:.3}).",
            fmt(part.length, "m"),
            number(part.angle.to_degrees(), 4)
        ));
    }
    if e.kind.member() {
        let (sec, mat) = (&e.section, &e.material);
        lines.push(format!(
            " {}, A = {} mm², I = {} mm⁴: EA/L = {}",
            mat.name,
            number(sec.area() * 1e6, 4),
            number(sec.inertia() * 1e12, 4),
            fmt(mat.e * sec.area() / part.length, "N/m")
        ));
        if e.kind == Kind::Beam {
            lines.push(format!(
                ", EI/L³ = {}",
                fmt(mat.e * sec.inertia() / part.length.powi(3), "N/m")
            ));
            if frame.theory == Theory::Timoshenko {
                lines.push(format!(", χ = 12EI/κ<sub>s</sub>GAL² = {}", number(part.phi, 3)));
            }
        }
        lines.push(".".into());
    } else if e.kind == Kind::Mass {
        lines.push(format!(
            " m = {}, J = {} kg·m².",
            fmt(e.value, "kg"),
            number(e.inertia, 4)
        ));
    } else {
        let unit = match e.kind {
            Kind::Spring => "N/m",
            Kind::Damper => "N·s/m",
            Kind::TorsionSpring => "N·m/rad",
            _ => "N·m·s/rad",
        };
        lines.push(format!(
            " {} = {}.",
            if e.kind.damper() { "c" } else { "k" },
            fmt(e.value, unit)
        ));
    }
    lines.push("</p>".into());
    let own = match matrix {
        Matrix::K => &part.k,
        Matrix::M => &part.m,
        Matrix::C => &part.c,
    };
    let whole = transpose_times(&part.t, &own.matmul(&part.t));
    let sym = match matrix {
        Matrix::K => "k'",
        Matrix::M => "m'",
        Matrix::C => "c'",
    };
    let glob: Vec<String> = part.dofs.iter().map(|d| dof_label(*d)).collect();
    let local = names(&part.local);
    let mut out = vec![
        Block::text(lines.concat()),
        Block::text(format!("<p>In its own axes ({}):</p>", part.local.join(", "))),
        Block::matrix(own.clone(), local.clone(), local.clone(), sym.into()),
    ];
    if !is_identity(&part.t) {
        out.push(Block::text(
            "<p>d = T q<sub>e</sub>, from the global DOFs to its own:</p>".into(),
        ));
        out.push(Block::matrix(part.t.clone(), local, glob.clone(), "T".into()));
    }
    out.push(Block::text(format!(
        "<p>Tᵀ{sym}T, added to {} at rows and columns {} (tinted above):</p>",
        matrix.key(),
        glob.join(", ")
    )));
    out.push(Block::matrix(whole, glob.clone(), glob, format!("Tᵀ{sym}T")));
    out
}

pub fn node_text(frame: &Frame, assembly: &Assembly, i: usize) -> String {
    let node = &frame.nodes[i];
    let dofs = [3 * i, 3 * i + 1, 3 * i + 2];
    let all: Vec<String> = dofs.iter().map(|d| dof_label(*d)).collect();
    let held: Vec<String> = dofs
        .iter()
        .filter(|d| assembly.fixed[**d])
        .map(|d| dof_label(*d))
        .collect();
    let unused: Vec<String> = dofs
        .iter()
        .filter(|d| assembly.unused[**d])
        .map(|d| dof_label(*d))
        .collect();
    let mut out = vec![format!(
        "<p><b>Node {}</b> at ({}, {}) m: DOFs {}, rows {}–{}.",
        i + 1,
        number(node.x, 4),
        number(node.y, 4),
        all.join(", "),
        dofs[0] + 1,
        dofs[2] + 1
    )];
    if !held.is_empty() {
        out.push(format!(
            " {}: {} held, struck out.",
            node.support.name(),
            held.join(", ")
        ));
    }
    if !unused.is_empty() {
        out.push(format!(" No element touches {}: struck out.", unused.join(", ")));
    }
    let on: Vec<String> = frame
        .elements
        .iter()
        .enumerate()
        .filter(|(_, e)| e.i == i || e.j == Some(i))
        .map(|(k, e)| format!("{} {}", e.kind.name().to_lowercase(), k + 1))
        .collect();
    if !on.is_empty() {
        out.push(format!(" On it: {}.", on.join(", ")));
    }
    out.push("</p><p>Pick an element (the Select tool) to see its own matrices here.</p>".into());
    out.concat()
}

// ------------------------------------------------------------- the Response tab

#[derive(Clone, Debug, PartialEq)]
pub struct ResponseView {
    pub freqs: Vec<f64>, // Hz (empty: nothing to plot)
    pub exact: Vec<c64>, // the receptance
    pub conventional: Vec<c64>,
    pub drive_hz: f64,
    pub magnitude_label: String,
    pub note: String,
    pub t: Vec<f64>, // the plotted DOF's recent trace
    pub y: Vec<f64>,
    pub trace_label: String,
    pub trace_unit: &'static str,
    pub span: f64, // s the trace shows
}

/// The span (s) of the Response tab's trace: `TRACE_PERIODS` of the first mode, or of the shaker's if longer.
pub fn trace_span(state: &FrameState, result: Option<&Modes>) -> f64 {
    let mut period = result.map_or(1.0, |r| 1.0 / first_hz(r));
    if state.shake && state.freq_hz > 0.0 {
        period = period.max(1.0 / state.freq_hz);
    }
    TRACE_PERIODS * period
}

pub fn response_view(state: &FrameState, worked: &Worked, run: &LiveFrame) -> ResponseView {
    let frame = &state.frame;
    let (node, dof) = drive_at(state, worked);
    let (inp, out) = (3 * node + dof, out_at(state, worked));
    let turn = out % 3 == 2;
    let units = format!(
        "{}/{}",
        if turn { "rad" } else { "m" },
        if dof == 2 { "N·m" } else { "N" }
    );
    let label = format!("|{} / F on {}| ({units})", dof_label(out), dof_label(inp));
    let span = trace_span(state, worked.result.as_ref());
    let (mut t, mut y) = (vec![], vec![]);
    if !run.records.is_empty() {
        let i0 = run.records.window_start(span);
        t = run.records.t[i0..].to_vec();
        if out < frame.n_dof() {
            y = (i0..run.records.len()).map(|i| run.records.row(i)[out]).collect();
        }
    }
    let trace_label = if out < frame.n_dof() {
        dof_label(out)
    } else {
        String::new()
    };
    let view = |freqs, exact, conventional, note| ResponseView {
        freqs,
        exact,
        conventional,
        drive_hz: state.freq_hz,
        magnitude_label: label.clone(),
        note,
        t: t.clone(),
        y: y.clone(),
        trace_label: trace_label.clone(),
        trace_unit: if turn { "rad" } else { "m" },
        span,
    };
    if let Err(e) = worked.formulated() {
        return view(vec![], vec![], vec![], e.clone());
    }
    if !worked.assembly.free()[inp] {
        let note = format!(
            "The shaker's DOF, {}, is held by a support or unused: the frame doesn't feel it. Move the shaker (on \
             the left).",
            dof_label(inp)
        );
        return view(vec![], vec![], vec![], note);
    }
    let (freqs, exact, conventional) = worked.receptances(inp, out);
    let top = exact.iter().map(|z| z.norm()).fold(0.0f64, f64::max);
    let top = if top > 0.0 { top } else { 1e-300 };
    let gap = exact
        .iter()
        .zip(&conventional)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0f64, f64::max)
        / top;
    let same = if gap < 1e-6 {
        "The two models agree (the damping is proportional).".to_string()
    } else {
        format!(
            "They part: the conventional FRF is off by up to <b>{} %</b> of the exact peak.",
            number(100.0 * gap, 3)
        )
    };
    let undamped = if frame.zeta == 0.0 && worked.assembly.c.data.iter().all(|c| *c == 0.0) {
        " No damping: each peak is infinite (the grid steps round them)."
    } else {
        ""
    };
    let shaker = if state.shake {
        format!(" The line is the shaker's {} Hz: drag it.", number(state.freq_hz, 4))
    } else {
        " The line is the shaker's frequency: drag it, and switch the shaker on to drive the frame there.".into()
    };
    let note = format!(
        "From {} (the arrow) to {} (the square): the receptance. Solid: the state space, exact; dashed: the \
         conventional real modes. {same}{undamped}{shaker} Below: {} as it moves.",
        dof_label(inp),
        dof_label(out),
        dof_label(out)
    );
    view(freqs, exact, conventional, note)
}

// ------------------------------------------------------------- the Formulations tab

#[derive(Clone, Debug, PartialEq)]
pub struct FormulationsView {
    pub rows: Vec<Vec<String>>,
    pub note: String,
    pub x: Vec<f64>, // the picked mode's u and v in the complex plane: lines from 0 (NaN between) ...
    pub y: Vec<f64>,
    pub dots_x: Vec<f64>, // ... and their ends
    pub dots_y: Vec<f64>,
    pub shape_note: String,
}

/// ζ in %, an axial mode's next to nothing said so rather than in full.
fn percent(zeta: f64) -> String {
    if zeta >= 1e-4 {
        format!("{} %", number(100.0 * zeta, 3))
    } else {
        "< 0.01 %".into()
    }
}

pub fn formulations_view(state: &FrameState, worked: &Worked) -> FormulationsView {
    let empty = |rows, note, shape_note| FormulationsView {
        rows,
        note,
        x: vec![],
        y: vec![],
        dots_x: vec![],
        dots_y: vec![],
        shape_note,
    };
    let forms = match worked.formulated() {
        Ok(f) => f,
        Err(e) => return empty(vec![], e.clone(), String::new()),
    };
    let rows: Vec<Vec<String>> = forms
        .modes
        .iter()
        .take(MODE_ROWS)
        .enumerate()
        .map(|(i, m)| {
            let n = (i + 1).to_string();
            if m.hz == 0.0 {
                vec![
                    n,
                    "0 (mechanism)".into(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                ]
            } else if let (Some(_), Some(measures)) = (m.pole, &m.measures) {
                vec![
                    n,
                    number(m.hz, 4),
                    percent(m.zeta_conventional),
                    number(m.hz_exact(), 4),
                    percent(m.zeta_exact()),
                    format!("{:.3}", measures.mpc),
                ]
            } else {
                vec![
                    n,
                    number(m.hz, 4),
                    percent(m.zeta_conventional),
                    "overdamped".into(),
                    String::new(),
                    String::new(),
                ]
            }
        })
        .collect();
    let (n_conv, n_exact) = (forms.conventional.size(), forms.exact.size());
    let first = n_exact - n_conv;
    let mut note = if forms.proportional {
        "Proportional: ΦᵀCΦ is diagonal, so the state space's modes are the undamped ones, real, and its poles are \
         the conventional model's."
    } else {
        "Not proportional: the dampers' ΦᵀCΦ has terms off its diagonal, which the conventional model drops. The \
         state space keeps them: its modes are complex, and its f and ζ move."
    }
    .to_string();
    note += &format!(
        " The conventional model has {} oscillators; the state space {n_exact} states",
        n_conv / 2
    );
    note += &if first > 0 {
        format!(" ({first} first-order: a damper on a massless DOF).")
    } else {
        ".".into()
    };
    if let Some(root) = forms.roots.first() {
        let tau = -1.0 / root;
        note += &format!(
            " {} of its roots are real (overdamped modes, or relaxations), the slowest dying away as \
             e<sup>−t/τ</sup>, τ = {}.",
            forms.roots.len(),
            fmt(tau, "s")
        );
    }
    note += " Click a row to set the frame swinging in that damped mode.";
    let chosen = forms.modes.get(state.mode);
    let (Some(shape), Some(measures)) = (
        chosen.and_then(|c| c.shape.as_ref()),
        chosen.and_then(|c| c.measures.as_ref()),
    ) else {
        let shape_note = if chosen.is_some() {
            format!(
                "Mode {} has no oscillating counterpart in the state space.",
                state.mode + 1
            )
        } else {
            String::new()
        };
        return empty(rows, note, shape_note);
    };
    let moves: Vec<c64> = shape
        .iter()
        .step_by(3)
        .chain(shape.iter().skip(1).step_by(3))
        .copied()
        .filter(|z| z.norm() > 1e-9)
        .collect();
    let line = |part: fn(&c64) -> f64| -> Vec<f64> { moves.iter().flat_map(|z| [0.0, part(z), f64::NAN]).collect() };
    let shape_note = format!(
        "Mode {}'s shape ψ in the state space: each node's u and v as a point in the complex plane. A real mode's \
         lie on one line through 0. MPC = {:.3}, MPD = {}°.",
        state.mode + 1,
        measures.mpc,
        number(if measures.mpd >= MPD_FLOOR { measures.mpd } else { 0.0 }, 3) // a real mode's is round-off
    );
    FormulationsView {
        rows,
        note,
        x: line(|z| z.re),
        y: line(|z| z.im),
        dots_x: moves.iter().map(|z| z.re).collect(),
        dots_y: moves.iter().map(|z| z.im).collect(),
        shape_note,
    }
}
