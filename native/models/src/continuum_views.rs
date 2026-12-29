//! Continuous systems' state and views, `view_models/continuum.py`: the state (`ContinuumState`) and the run it
//! makes, its texts, the bodies (`body_view`, `plate_view`), the dispersion plot the drive builds, the mesh's errors
//! and the modes per hertz. The trials themselves, their notes and predictions are the export's
//! (`native/data/continuum_page.json`).
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/continuum_views.rs` holds them to
//! `tests/golden/continuum_views.json`.

use std::collections::VecDeque;
use std::f64::consts::PI;

use crate::beams_plates::{Beam, Material, Plate, Theory, beam_omega};
use crate::continuum::{
    Continuum, End, FeModel, Kind, SCHEMES, Scheme, TWO_PI, convergence, dispersion, ends, errors, order,
    string_dispersion,
};
use crate::continuum_bodies::{self as cb, MeshBody, MeshSpec};
use crate::live_continuum::{self as lc, At, DispersionPoint, Drive, LiveContinuum, Setup, TAP_WIDTH, Which};
use crate::periodic::interp;
use crate::text::{fmt_with, number};

pub const TAB_DISPERSION: usize = 0;
pub const TAB_ERRORS: usize = 1;
pub const TAB_DENSITY: usize = 2;
pub const TABS: [&str; 3] = ["Dispersion", "Mesh error", "Modes per hertz"];
pub const KAPPA_POINTS: usize = 241;
pub const PAST_CUTOFF: f64 = 1.25; // the dispersion plot runs this far past the mesh's cut-off, π/h
pub const SECTIONS: usize = 41; // a bar's sections drawn
pub const CONTINUUM_ROLE: &str = "strong";
pub const MESH_ROLE: &str = "mode.0";

/// Each mass scheme's color.
pub fn scheme_role(scheme: Scheme) -> &'static str {
    match scheme {
        Scheme::Lumped => "mode.0",
        Scheme::Consistent => "mode.1",
        Scheme::Mixed => "mode.3",
    }
}

fn fmt(value: f64, unit: &str, digits: usize) -> String {
    fmt_with(value, unit, digits, "k", "n", false)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Medium {
    String,
    Bar,
    Beam,
    Rect,
    Circle,
}

crate::plain_by_name!(
    Medium,
    [Medium::String, Medium::Bar, Medium::Beam, Medium::Rect, Medium::Circle]
);

pub const MEDIA: [Medium; 5] = [Medium::String, Medium::Bar, Medium::Beam, Medium::Rect, Medium::Circle];

impl Medium {
    pub fn name(self) -> &'static str {
        match self {
            Medium::String => "String",
            Medium::Bar => "Bar",
            Medium::Beam => "Beam",
            Medium::Rect => "Rectangular plate",
            Medium::Circle => "Circular plate",
        }
    }

    pub fn from_name(name: &str) -> Option<Medium> {
        MEDIA.into_iter().find(|m| m.name() == name)
    }

    pub fn kind(self) -> Option<Kind> {
        match self {
            Medium::String => Some(Kind::String),
            Medium::Bar => Some(Kind::Bar),
            Medium::Beam => Some(Kind::Beam),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Masses {
    Lumped,
    Consistent,
    Mixed,
    Two,
}

crate::plain_by_name!(Masses, [Masses::Lumped, Masses::Consistent, Masses::Mixed, Masses::Two]);

pub const MASSES: [Masses; 4] = [Masses::Lumped, Masses::Consistent, Masses::Mixed, Masses::Two];

impl Masses {
    pub fn name(self) -> &'static str {
        match self {
            Masses::Lumped => "Lumped",
            Masses::Consistent => "Consistent",
            Masses::Mixed => "Mixed",
            Masses::Two => "Two a cell",
        }
    }

    pub fn from_name(name: &str) -> Option<Masses> {
        MASSES.into_iter().find(|m| m.name() == name)
    }

    fn scheme(self) -> Scheme {
        match self {
            Masses::Consistent => Scheme::Consistent,
            Masses::Mixed => Scheme::Mixed,
            _ => Scheme::Lumped,
        }
    }
}

/// How a setup sets off: at rest (for the drive, or the hand), plucked or tapped at `start_at`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    Rest,
    Pluck,
    Tap,
}

crate::plain_by_name!(Start, [Start::Rest, Start::Pluck, Start::Tap]);

pub const STARTS: [Start; 3] = [Start::Rest, Start::Pluck, Start::Tap];

impl Start {
    pub fn name(self) -> &'static str {
        match self {
            Start::Rest => "At rest",
            Start::Pluck => "Plucked",
            Start::Tap => "Tapped",
        }
    }

    pub fn from_name(name: &str) -> Option<Start> {
        STARTS.into_iter().find(|s| s.name() == name)
    }
}

/// The boxes' items, a kind's own shown.
pub const LEFT_ENDS: [End; 4] = [End::Fixed, End::Clamped, End::Pinned, End::Free];
pub const RIGHT_ENDS: [End; 4] = LEFT_ENDS;

/// The page's state (`ContinuumState`). Lengths in m, the material in SI; `length` is a plate's side a, or a
/// circular plate's radius.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct ContinuumState {
    pub medium: Medium,
    pub length: f64,
    pub left: End,
    pub right: End,
    pub matched: bool, // the right end a matched dashpot (a string or bar, its end free)
    pub tension: f64,
    pub line_density: f64,
    pub modulus: f64,
    pub density: f64,
    pub width: f64,
    pub depth: f64,
    pub side: f64,      // a rectangular plate's side b
    pub thickness: f64, // a plate's
    pub thick: bool,    // a beam by Timoshenko's theory
    pub elements: usize,
    pub masses: Masses,
    pub cell_ratio: f64, // two masses a cell: the heavier over the lighter
    pub joint: bool,     // a joint to a stretch `joint_ratio` times the impedance, at `joint_at` of the length
    pub joint_at: f64,
    pub joint_ratio: f64,
    pub damping: f64,
    pub start: Start,
    pub start_at: f64, // where it's plucked or tapped (s; a plate at the drive's point)
    pub shake: bool,   // the drive on
    pub amplitude: f64,
    pub freq_hz: f64,
    pub drive_x: f64, // where a plate is pushed (fractions of a and b; of the radius)
    pub drive_y: f64,
    pub mode: usize, // the Mesh error tab's mode
    pub tab: usize,
    pub theory: bool, // the theory's curves shown over the measured points
}

impl Default for ContinuumState {
    fn default() -> Self {
        Self {
            medium: Medium::String,
            length: 0.648,
            left: End::Fixed,
            right: End::Fixed,
            matched: false,
            tension: 73.0,
            line_density: 6.4e-3,
            modulus: 210e9,
            density: 7850.0,
            width: 0.02,
            depth: 0.01,
            side: 0.4,
            thickness: 0.003,
            thick: false,
            elements: 12,
            masses: Masses::Lumped,
            cell_ratio: 3.0,
            joint: false,
            joint_at: 0.5,
            joint_ratio: 2.0,
            damping: 0.03,
            start: Start::Rest,
            start_at: 0.3,
            shake: false,
            amplitude: 1e-3,
            freq_hz: 200.0,
            drive_x: 0.37,
            drive_y: 0.29,
            mode: 1,
            tab: TAB_DISPERSION,
            theory: false,
        }
    }
}

impl ContinuumState {
    pub fn plate(&self) -> bool {
        matches!(self.medium, Medium::Rect | Medium::Circle)
    }

    pub fn kind(&self) -> Option<Kind> {
        self.medium.kind()
    }
}

/// `end` as `kind` has it: a string's or bar's fixed end a beam's clamped one, and back.
pub fn end_for(kind: Kind, end: End) -> End {
    if ends(kind).contains(&end) {
        return end;
    }
    if kind == Kind::Beam { End::Clamped } else { End::Fixed }
}

/// The state as the run can take it (see the Python).
pub fn coerced(state: &ContinuumState) -> ContinuumState {
    let Some(kind) = state.kind() else {
        return state.clone();
    };
    let mut s = ContinuumState {
        left: end_for(kind, state.left),
        right: end_for(kind, state.right),
        ..state.clone()
    };
    if kind == Kind::Beam {
        s.matched = false;
        s.joint = false;
        if s.masses == Masses::Two {
            s.masses = Masses::Lumped;
        }
    } else {
        s.thick = false;
    }
    if s.masses == Masses::Two {
        s.matched = false;
        s.joint = false;
    }
    if s.matched {
        s.right = End::Free;
    }
    s
}

pub fn medium(state: &ContinuumState) -> lc::Medium {
    if state.plate() {
        return lc::Medium::Plate(Plate {
            a: state.length,
            b: state.side,
            thickness: state.thickness,
            material: Material {
                e: state.modulus,
                nu: cb::POISSON,
                rho: state.density,
            },
            circular: state.medium == Medium::Circle,
        });
    }
    let s = coerced(state);
    lc::Medium::Continuum(Continuum {
        kind: s.kind().expect("a string, bar or beam"),
        length: s.length,
        left: s.left,
        right: s.right,
        tension: s.tension,
        line_density: s.line_density,
        modulus: s.modulus,
        density: s.density,
        width: s.width,
        depth: s.depth,
    })
}

fn medium_1d(state: &ContinuumState) -> Continuum {
    match medium(state) {
        lc::Medium::Continuum(c) => c,
        lc::Medium::Plate(_) => panic!("a 1D medium"),
    }
}

pub fn theory(state: &ContinuumState) -> Theory {
    if state.thick && state.medium == Medium::Beam {
        Theory::Timoshenko
    } else {
        Theory::Euler
    }
}

pub fn mesh_spec(state: &ContinuumState) -> MeshSpec {
    let s = coerced(state);
    let two = s.masses == Masses::Two;
    MeshSpec {
        elements: s.elements,
        scheme: s.masses.scheme(),
        cell_ratio: if two { s.cell_ratio } else { 1.0 },
        joint_at: s.joint.then_some(s.joint_at),
        joint_ratio: s.joint_ratio,
        matched: s.matched,
    }
}

pub fn setup(state: &ContinuumState) -> Setup {
    Setup {
        medium: medium(state),
        mesh: mesh_spec(state),
        theory: theory(state),
        damping: state.damping,
        poisson: cb::POISSON,
    }
}

pub fn drive(state: &ContinuumState) -> Drive {
    Drive {
        amplitude: if state.shake { state.amplitude } else { 0.0 },
        freq_hz: state.freq_hz,
        at: (state.drive_x, state.drive_y),
    }
}

/// A run set up as the state says, at t = 0: at rest, or plucked or tapped (`start`).
pub fn live(state: &ContinuumState) -> LiveContinuum {
    let mut run = LiveContinuum::new(setup(state), drive(state));
    if state.start == Start::Rest {
        return run;
    }
    let at = if state.plate() {
        let (x, y) = run.drive_point();
        At::Point(x, y)
    } else {
        At::Along(state.start_at)
    };
    if state.start == Start::Pluck {
        run.hold(at, start_size(state));
        run.let_go();
    } else {
        run.tap(at, tap_speed(state));
    }
    run
}

/// Where P plucks it, and where the time strip follows it: 0.4 of the way along; on a plate, 0.4 of each side.
pub fn pluck_at(state: &ContinuumState) -> At {
    if state.plate() {
        At::Point(0.4 * state.length, 0.4 * state.side)
    } else {
        At::Along(0.4)
    }
}

/// How far a pluck pulls (m): a fiftieth of a string's or beam's length, a five-hundredth of a bar's, a hundredth
/// of a plate's side.
pub fn start_size(state: &ContinuumState) -> f64 {
    if state.plate() {
        return 0.01 * state.length;
    }
    (if state.medium == Medium::Bar { 0.002 } else { 0.02 }) * state.length
}

/// A tap's speed (m/s): on a string or bar what leaves it lifted by `start_size` between the fronts; on a beam or
/// plate, the pluck's size times a few times the first mode's ω.
pub fn tap_speed(state: &ContinuumState) -> f64 {
    let h = start_size(state);
    if let lc::Medium::Continuum(m) = medium(state)
        && m.kind != Kind::Beam
    {
        return 4.0 * m.speed() * h / (TAP_WIDTH * m.length);
    }
    10.0 * h * TWO_PI * first_hz(state)
}

// ------------------------------------------------------------------ texts

pub fn first_hz(state: &ContinuumState) -> f64 {
    lc::first_omega(&setup(state)) / TWO_PI
}

/// The medium's wave speed (a plate's and a beam's √(D/ρh) or a), its fundamental and its mass.
pub fn info(state: &ContinuumState) -> String {
    let f1 = fmt(first_hz(state), "Hz", 4);
    let m = match medium(state) {
        lc::Medium::Plate(p) => {
            let mass = p.surface_mass() * p.area();
            return format!(
                "√(D/ρh) = {} m²/s; the first mode at {f1}; mass {}.",
                number(p.scale(), 4),
                fmt(mass, "kg", 3)
            );
        }
        lc::Medium::Continuum(m) => m,
    };
    let speed = if m.kind == Kind::Beam {
        let mut speed = format!("√(EI/ρA) = {} m²/s (ω = κ²√(EI/ρA))", number(m.speed(), 4));
        if state.thick {
            speed += &format!("; L/h = {}", number(m.length / m.depth, 3));
        }
        speed
    } else {
        format!(
            "c = {} m/s, Z = {} N·s/m",
            number(m.speed(), 4),
            number(m.mass_per_length() * m.speed(), 3)
        )
    };
    if state.matched {
        return format!("{speed}; the matched end takes every wave away, so it has no modes.");
    }
    let rigid = match m.rigid_modes() {
        0 => "",
        1 => "; one rigid-body mode",
        _ => "; two rigid-body modes",
    };
    format!("{speed}; the first mode at {f1}{rigid}.")
}

/// The highest frequency a wave on the mesh can have (its top branch's top, past which nothing travels).
pub fn mesh_top_hz(state: &ContinuumState) -> f64 {
    let m = medium_1d(state);
    let spec = mesh_spec(state);
    let h = m.length / spec.elements as f64;
    if spec.cell_ratio != 1.0 {
        return cb::diatomic_dispersion(&m, h, spec.cell_ratio, 0.0)[1] / TWO_PI;
    }
    if m.kind == Kind::Beam {
        let kappa = linspace(0.0, PI / h, KAPPA_POINTS);
        let top = dispersion(&m, h, spec.scheme, &kappa)
            .iter()
            .flatten()
            .fold(f64::NEG_INFINITY, |a, b| a.max(*b));
        return top / TWO_PI;
    }
    string_dispersion(&m, h, spec.scheme, PI / h) / TWO_PI
}

/// The element's length, the mesh's cut-off and its two-mass gap.
pub fn mesh_text(state: &ContinuumState) -> String {
    let lc::Medium::Continuum(m) = medium(state) else {
        return "A plate has no mesh here: its modes are its own.".into();
    };
    let spec = mesh_spec(state);
    let h = m.length / spec.elements as f64;
    let text = format!(
        "Δx = {}; waves stop at κ = π/Δx = {} rad/m",
        fmt(h, "m", 3),
        number(PI / h, 3)
    );
    if spec.cell_ratio != 1.0 {
        let (lo, hi) = gap_hz(&m, h, spec.cell_ratio);
        return format!(
            "{text}. The two masses leave a gap from {} to {}.",
            fmt(lo, "Hz", 4),
            fmt(hi, "Hz", 4)
        );
    }
    format!("{text}, {} on the mesh.", fmt(mesh_top_hz(state), "Hz", 4))
}

/// A two-mass chain's stop band: its lower branch's top and its upper's bottom (Hz).
pub fn gap_hz(c: &Continuum, h: f64, ratio: f64) -> (f64, f64) {
    let top = cb::diatomic_dispersion(c, h, ratio, PI / (2.0 * h));
    (top[0] / TWO_PI, top[1] / TWO_PI)
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..n).map(|i| a + (b - a) * i as f64 / (n - 1) as f64).collect()
}

fn largest_abs(x: &[f64]) -> f64 {
    x.iter().fold(0.0f64, |m, v| m.max(v.abs()))
}

// ------------------------------------------------------------------ the bodies

/// The 1D continuum and its mesh now (m): the continuum along x, the mesh's nodes and the curve its elements make
/// between them, a two-mass mesh's heavier nodes; a bar's motion is along it (`axial`).
#[derive(Clone, Debug, PartialEq)]
pub struct BodyView {
    pub axial: bool,
    pub length: f64,
    pub x: Vec<f64>,
    pub u: Vec<f64>,
    pub nodes: Vec<f64>,
    pub w: Vec<f64>,
    pub curve_x: Vec<f64>,
    pub curve: Vec<f64>,
    pub heavy: Vec<bool>,
    pub joint: Option<f64>,
    pub matched: bool,
    pub left: End,
    pub right: End,
    pub peak: f64,
    pub held: Option<f64>,
}

pub fn body_view(run: &LiveContinuum) -> BodyView {
    let lc::Medium::Continuum(c) = run.setup.medium else {
        panic!("a 1D medium");
    };
    let (x, u) = run.continuum_shape();
    let (nodes, w) = run.mesh_shape();
    let s = cb::s_grid(cb::S_POINTS);
    let curve = run.mesh_curve(&s);
    let spec = run.setup.mesh;
    let heavy = if spec.cell_ratio != 1.0 {
        cb::node_masses(&spec).iter().map(|m| *m > 1.0 + 1e-9).collect()
    } else {
        vec![false; nodes.len()]
    };
    let joint = spec
        .joint_at
        .map(|_| cb::joint_node(&spec).expect("a joint has its node") as f64 * c.length / spec.elements as f64);
    let peak = largest_abs(&u).max(largest_abs(&w));
    let held = run.held.map(|(at, _)| at_s(at) * c.length);
    BodyView {
        axial: c.kind == Kind::Bar,
        length: c.length,
        x,
        u,
        nodes,
        w,
        curve_x: s.iter().map(|s| s * c.length).collect(),
        curve,
        heavy,
        joint,
        matched: spec.matched,
        left: c.left,
        right: c.right,
        peak,
        held,
    }
}

fn at_s(at: At) -> f64 {
    match at {
        At::Along(s) => s,
        At::Point(x, _) => x,
    }
}

/// A bar's sections: where each rests and where it is now, its displacement times `gain`.
pub fn sections(view: &BodyView, gain: f64) -> (Vec<f64>, Vec<f64>) {
    let rest = linspace(0.0, view.length, SECTIONS);
    let now = rest.iter().map(|r| r + gain * interp(*r, &view.x, &view.u)).collect();
    (rest, now)
}

#[derive(Clone, Debug, PartialEq)]
pub struct PlateView {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub u: Vec<f64>, // flattened, a row a y; NaN off a circular plate
    pub peak: f64,
    pub circular: bool,
    pub a: f64,
    pub b: f64,
    pub drive: Option<(f64, f64)>, // where it's pushed (m), when shaken
    pub held: Option<(f64, f64)>,
}

pub fn plate_view(run: &LiveContinuum) -> PlateView {
    let (lc::Medium::Plate(p), Some(grid)) = (&run.setup.medium, &run.grid) else {
        panic!("a plate");
    };
    let u = run.plate_shape();
    let peak = u.iter().filter(|v| v.is_finite()).fold(0.0f64, |m, v| m.max(v.abs()));
    let held = run.held.map(|(at, _)| match at {
        At::Point(x, y) => (x, y),
        At::Along(s) => (s, 0.0),
    });
    PlateView {
        x: grid.x.clone(),
        y: grid.y.clone(),
        u,
        peak,
        circular: p.circular,
        a: p.a,
        b: p.b,
        drive: run.drive.on().then(|| run.drive_point()),
        held,
    }
}

// ------------------------------------------------------------------ the scrub

/// Seconds of the page's run kept for the scrub to go back over.
pub const HISTORY_SECONDS: f64 = 2.0;
/// The shortest gap between kept drawings (s of the page's run): a frame's.
pub const HISTORY_GAP: f64 = 1.0 / 60.0;

/// What the bodies drew at an instant.
#[derive(Clone, Debug, PartialEq)]
pub enum Drawn {
    Body(BodyView),
    Plate(PlateView),
}

/// A drawing kept: when (the page's run and the medium's clock), what was drawn, and the displacement at the probe
/// (the continuum's, and the mesh's: None on a plate).
#[derive(Clone, Debug, PartialEq)]
pub struct Kept {
    pub run_time: f64,
    pub t: f64,
    pub drawn: Drawn,
    pub probe: (f64, Option<f64>),
}

/// The drawings of the last `HISTORY_SECONDS`, a frame's apart, for the scrub (the bodies keep no record of their
/// own: the modal ones are evaluated at a time, the waveguide steps). A change of kind, or the clock going back,
/// starts it again.
#[derive(Clone, Debug, Default)]
pub struct History {
    pub kept: VecDeque<Kept>,
}

impl History {
    pub fn clear(&mut self) {
        self.kept.clear();
    }

    /// Keep what's drawn now, at the page's `run_time`, if a gap has passed since the last.
    pub fn keep(&mut self, run_time: f64, run: &LiveContinuum, at: At) {
        if let Some(last) = self.kept.back() {
            if run.t < last.t || run_time < last.run_time {
                self.clear();
            } else if run_time - last.run_time < HISTORY_GAP - 1e-12 {
                return;
            }
        }
        let (drawn, probe) = if run.setup.plate() {
            let pv = plate_view(run);
            let p = plate_probe(&pv, at);
            (Drawn::Plate(pv), (p, None))
        } else {
            let bv = body_view(run);
            let x = probe_s(at) * bv.length;
            let probe = (interp(x, &bv.x, &bv.u), Some(interp(x, &bv.curve_x, &bv.curve)));
            (Drawn::Body(bv), probe)
        };
        if self
            .kept
            .back()
            .is_some_and(|k| matches!(k.drawn, Drawn::Plate(_)) != matches!(drawn, Drawn::Plate(_)))
        {
            self.clear();
        }
        self.kept.push_back(Kept {
            run_time,
            t: run.t,
            drawn,
            probe,
        });
        while self
            .kept
            .front()
            .is_some_and(|k| k.run_time < run_time - HISTORY_SECONDS)
        {
            self.kept.pop_front();
        }
    }

    /// The drawing kept nearest the medium's time `t` (what was on screen then); None if `t` is outside.
    pub fn at(&self, t: f64) -> Option<&Kept> {
        let (first, last) = (self.kept.front()?, self.kept.back()?);
        if t < first.t - 1e-12 || t > last.t + 1e-12 {
            return None;
        }
        let j = self.kept.partition_point(|k| k.t < t).min(self.kept.len() - 1);
        if j > 0 && (t - self.kept[j - 1].t) < (self.kept[j].t - t) {
            return Some(&self.kept[j - 1]);
        }
        Some(&self.kept[j])
    }

    /// The first time kept (the medium's), if any.
    pub fn first(&self) -> Option<f64> {
        self.kept.front().map(|k| k.t)
    }
}

fn probe_s(at: At) -> f64 {
    match at {
        At::Along(s) => s,
        At::Point(x, _) => x,
    }
}

/// The plate's displacement at the grid point nearest `at` (0 off a circular plate).
fn plate_probe(pv: &PlateView, at: At) -> f64 {
    let At::Point(x, y) = at else {
        return 0.0;
    };
    let nearest = |v: &[f64], a: f64| {
        (0..v.len())
            .min_by(|i, j| (v[*i] - a).abs().total_cmp(&(v[*j] - a).abs()))
            .unwrap_or(0)
    };
    let (i, j) = (nearest(&pv.x, x), nearest(&pv.y, y));
    pv.u.get(j * pv.x.len() + i)
        .copied()
        .filter(|u| u.is_finite())
        .unwrap_or(0.0)
}

/// The time strip: the probe's displacement against the medium's time over what's kept (m), the continuum's and the
/// mesh's, and the changes made in it.
#[derive(Clone, Debug, PartialEq)]
pub struct StripView {
    pub t: Vec<f64>,
    pub continuum: Vec<f64>,
    pub mesh: Option<Vec<f64>>,
    /// (first, last) of the span shown (s).
    pub span: (f64, f64),
    pub edits: Vec<f64>,
    pub label: String,
}

pub fn strip_view(history: &History, run: &LiveContinuum) -> StripView {
    let span_t = HISTORY_SECONDS * lc::pace(&run.setup);
    let span = ((run.t - span_t).max(0.0), run.t.max(span_t));
    let k = &history.kept;
    let plate = run.setup.plate();
    StripView {
        t: k.iter().map(|k| k.t).collect(),
        continuum: k.iter().map(|k| k.probe.0).collect(),
        mesh: (!plate).then(|| k.iter().map(|k| k.probe.1.unwrap_or(0.0)).collect()),
        span,
        edits: run.edits.iter().copied().filter(|e| *e >= span.0).collect(),
        label: if plate {
            "w at the dot (m)".into()
        } else {
            "u at 0.4 L (m)".into()
        },
    }
}

// ------------------------------------------------------------------ the dispersion plot

#[derive(Clone, Debug, PartialEq)]
pub struct Curve {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub role: &'static str,
    pub name: String,
    pub dashed: bool,
}

fn curve(x: Vec<f64>, y: Vec<f64>, role: &'static str, name: &str, dashed: bool) -> Curve {
    Curve {
        x,
        y,
        role,
        name: name.into(),
        dashed,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Marks {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub role: &'static str,
    pub hollow: bool, // a wave that doesn't travel
    pub faded: bool,  // measured on an earlier setup
}

#[derive(Clone, Debug, PartialEq)]
pub struct DispersionView {
    pub curves: Vec<Curve>,
    pub points: Vec<Marks>,
    pub freq_hz: f64,
    pub shaking: bool,
    pub x_range: (f64, f64),
    pub y_range: (f64, f64),
    pub cut_off: Option<f64>, // κ = π/h (or π/2h for two masses a cell)
    pub note: String,
}

/// The continuum's ω(κ) (rad/s): Timoshenko's lower branch for a thick beam.
fn continuum_curve(m: &Continuum, th: Theory, kappa: &[f64]) -> Vec<f64> {
    if m.kind == Kind::Beam && th != Theory::Euler {
        let beam = Beam::new(
            m.length,
            m.depth,
            m.width,
            Material {
                e: m.modulus,
                nu: cb::POISSON,
                rho: m.density,
            },
        );
        return kappa.iter().map(|k| beam_omega(&beam, *k, th, false)).collect();
    }
    kappa.iter().map(|k| m.omega(*k)).collect()
}

fn marks(points: &[DispersionPoint], faded: bool) -> Vec<Marks> {
    let mut out = Vec::new();
    for (body, role) in [(Which::Continuum, CONTINUUM_ROLE), (Which::Mesh, MESH_ROLE)] {
        for travels in [true, false] {
            let chosen: Vec<&DispersionPoint> = points
                .iter()
                .filter(|p| p.body == body && p.travels == travels)
                .collect();
            if !chosen.is_empty() {
                out.push(Marks {
                    x: chosen.iter().map(|p| p.kappa).collect(),
                    y: chosen.iter().map(|p| p.freq_hz).collect(),
                    role: if faded { "faint" } else { role },
                    hollow: !travels,
                    faded,
                });
            }
        }
    }
    out
}

/// The landed points, the drive's frequency, and (asked for) the theory's curves.
pub fn dispersion_view(state: &ContinuumState, run: &LiveContinuum, theory_on: bool) -> DispersionView {
    let s = &run.setup;
    let key = s.key();
    let mut points = marks(&run.recorder.earlier(&key), true);
    points.extend(marks(&run.recorder.current(&key, None), false));
    let m = match &s.medium {
        lc::Medium::Plate(p) => {
            let top = (4.0 * first_hz(state)).max(1.2 * state.freq_hz);
            let kappa_top = (TWO_PI * top / p.scale()).sqrt();
            let kappa = linspace(0.0, kappa_top, KAPPA_POINTS);
            let plate = if theory_on {
                let y = kappa.iter().map(|k| p.scale() * k * k / TWO_PI).collect();
                vec![curve(kappa, y, CONTINUUM_ROLE, "Plate", false)]
            } else {
                vec![]
            };
            return DispersionView {
                curves: plate,
                points,
                freq_hz: state.freq_hz,
                shaking: state.shake,
                x_range: (0.0, kappa_top),
                y_range: (0.0, top),
                cut_off: None,
                note: "A plate's waves run every way at once, so the page measures no wavenumber on it: ω = √(D/ρh) \
                       κ², a beam's law, shown with the theory."
                    .into(),
            };
        }
        lc::Medium::Continuum(m) => *m,
    };
    let spec = s.mesh;
    let h = m.length / spec.elements as f64;
    let two = spec.cell_ratio != 1.0;
    let cut = if two { PI / (2.0 * h) } else { PI / h };
    let beam_second = m.kind == Kind::Beam && spec.scheme != Scheme::Lumped;
    let right = if beam_second {
        2.0 * PI / h
    } else {
        PAST_CUTOFF * PI / h
    };
    let top_hz = mesh_top_hz(state);
    let far = linspace(0.0, right, KAPPA_POINTS);
    let cont: Vec<f64> = continuum_curve(&m, s.theory, &far).iter().map(|w| w / TWO_PI).collect();
    let y_top = 1.15 * top_hz.max(interp(PI / h, &far, &cont)).max(state.freq_hz);
    let mut curves = Vec::new();
    if theory_on {
        let name = if s.theory == Theory::Euler {
            "Continuum"
        } else {
            "Continuum (Timoshenko)"
        };
        curves.push(curve(far.clone(), cont, CONTINUUM_ROLE, name, false));
        let near = linspace(0.0, cut, KAPPA_POINTS);
        let column = |rows: &[Vec<f64>], j: usize| -> Vec<f64> { rows.iter().map(|r| r[j] / TWO_PI).collect() };
        if two {
            let rows: Vec<Vec<f64>> = near
                .iter()
                .map(|q| cb::diatomic_dispersion(&m, h, spec.cell_ratio, *q).to_vec())
                .collect();
            curves.push(curve(near.clone(), column(&rows, 0), MESH_ROLE, "Mesh", false));
            curves.push(curve(near, column(&rows, 1), MESH_ROLE, "Mesh, upper branch", true));
        } else if m.kind == Kind::Beam {
            let rows = dispersion(&m, h, spec.scheme, &near);
            curves.push(curve(near.clone(), column(&rows, 0), MESH_ROLE, "Mesh", false));
            if rows[0].len() > 1 {
                // the second branch drawn on from π/h to 2π/h, where the plot places its points
                let x = near.iter().map(|q| 2.0 * PI / h - q).collect();
                curves.push(curve(x, column(&rows, 1), MESH_ROLE, "Mesh, second branch", true));
            }
        } else {
            let y = near
                .iter()
                .map(|q| string_dispersion(&m, h, spec.scheme, *q) / TWO_PI)
                .collect();
            curves.push(curve(near, y, MESH_ROLE, "Mesh", false));
        }
    }
    DispersionView {
        curves,
        points,
        freq_hz: state.freq_hz,
        shaking: state.shake,
        x_range: (0.0, right),
        y_range: (0.0, y_top),
        cut_off: Some(cut),
        note: dispersion_note(state, run),
    }
}

fn dispersion_note(state: &ContinuumState, run: &LiveContinuum) -> String {
    if !state.shake {
        return "Shake the left end (Drive) and a point lands for each body once its swing has settled.".into();
    }
    let waiting: Vec<&str> = [Which::Continuum, Which::Mesh]
        .into_iter()
        .filter(|w| !run.window(*w).landed)
        .map(|w| {
            if w == Which::Continuum {
                "the continuum"
            } else {
                "the mesh"
            }
        })
        .collect();
    if waiting.is_empty() {
        return "Both landed: drag the frequency line to another, or change the medium or the mesh.".into();
    }
    format!(
        "Shaking at {}: waiting for {} to settle.",
        fmt(state.freq_hz, "Hz", 4),
        waiting.join(" and ")
    )
}

// ------------------------------------------------------------------ the mesh's error

#[derive(Clone, Debug, PartialEq)]
pub struct ErrorView {
    pub curves: Vec<Curve>,      // each scheme's error (%) against the mode number
    pub chosen: usize,           // the mode chosen
    pub modes: usize,            // how many the plot spans
    pub convergence: Vec<Curve>, // the chosen mode's |error| against N, each scheme's
    pub elements: usize,
    pub note: String,
}

pub fn error_view(state: &ContinuumState) -> ErrorView {
    let lc::Medium::Continuum(m) = medium(state) else {
        return ErrorView {
            curves: vec![],
            chosen: 1,
            modes: 1,
            convergence: vec![],
            elements: 1,
            note: "A plate has no mesh here: pick a string, a bar or a beam.".into(),
        };
    };
    let s = coerced(state);
    if s.masses == Masses::Two {
        return ErrorView {
            curves: vec![],
            chosen: 1,
            modes: 1,
            convergence: vec![],
            elements: s.elements,
            note: "Two masses a cell aren't a model of this string, so they have no error to measure: they're another \
                   medium, with a gap in its frequencies (the Dispersion tab)."
                .into(),
        };
    }
    let (mut curves, mut conv) = (Vec::new(), Vec::new());
    let mut count = 0;
    for scheme in SCHEMES {
        let (_, err) = errors(&FeModel::new(m, s.elements, scheme));
        count = count.max(err.len());
        let n = (1..=err.len()).map(|i| i as f64).collect();
        curves.push(curve(
            n,
            err.iter().map(|e| 100.0 * e).collect(),
            scheme_role(scheme),
            scheme.name(),
            false,
        ));
    }
    let chosen = s.mode.max(1).min(count.max(1));
    let mut notes = Vec::new();
    for scheme in SCHEMES {
        let (counts, errs) = convergence(&m, scheme, chosen);
        if !counts.is_empty() {
            conv.push(curve(
                counts.iter().map(|c| *c as f64).collect(),
                errs.iter().map(|e| e.abs()).collect(),
                scheme_role(scheme),
                scheme.name(),
                false,
            ));
            if let Some(p) = order(&counts, &errs) {
                notes.push(format!(
                    "{} N<sup>−{}</sup>",
                    scheme.name().to_lowercase(),
                    number(p, 2)
                ));
            }
        }
    }
    let note = if notes.is_empty() {
        String::new()
    } else {
        format!("Mode {chosen}'s error falls as {}.", notes.join(", "))
    };
    ErrorView {
        curves,
        chosen,
        modes: count.max(1),
        convergence: conv,
        elements: s.elements,
        note,
    }
}

// ------------------------------------------------------------------ modes per hertz

#[derive(Clone, Debug, PartialEq)]
pub struct DensityView {
    pub continuum: Curve, // N(f), a step at each mode
    pub mesh: Option<Curve>,
    pub asymptote: Curve,
    pub top: f64, // Hz the plot spans
    pub note: String,
}

fn staircase(freqs: &[f64], top: f64) -> (Vec<f64>, Vec<f64>) {
    let mut f: Vec<f64> = freqs.iter().copied().filter(|f| *f > 0.0 && *f <= top).collect();
    f.sort_by(f64::total_cmp);
    let mut x = vec![0.0];
    let mut y = vec![0.0, 0.0];
    for (i, v) in f.iter().enumerate() {
        x.extend([*v, *v]);
        y.extend([(i + 1) as f64, (i + 1) as f64]);
    }
    x.push(top);
    y.truncate(x.len());
    (x, y)
}

fn sorted(v: &[f64]) -> Vec<f64> {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v
}

/// The modes below f, the continuum's and the mesh's, against the asymptote.
pub fn density_view(state: &ContinuumState) -> DensityView {
    let s = setup(state);
    let m = match &s.medium {
        lc::Medium::Plate(p) => {
            let omega = cb::plate_body(p, 0.0, cb::PLATE_POINTS, cb::PLATE_MODES).omega;
            let freqs: Vec<f64> = omega.iter().map(|w| w / TWO_PI).collect();
            let top = sorted(&freqs)[40.min(freqs.len() - 1)];
            let f = linspace(0.0, top, 101);
            let slope = p.area() / 2.0 / p.scale(); // modes per Hz
            let (x, y) = staircase(&freqs, top);
            let asym = f.iter().map(|f| slope * f).collect();
            return DensityView {
                continuum: curve(x, y, CONTINUUM_ROLE, "Plate", false),
                mesh: None,
                asymptote: curve(f, asym, "muted", "(S/2)√(ρh/D) f", true),
                top,
                note: format!(
                    "(S/2)√(ρh/D) = {} modes per hertz, one every {}, whatever the frequency.",
                    number(slope, 3),
                    fmt(1.0 / slope, "Hz", 3)
                ),
            };
        }
        lc::Medium::Continuum(m) => *m,
    };
    let mesh = cb::Mesh::new(&m, &s.mesh);
    let mesh_f: Vec<f64> = if s.mesh.matched {
        vec![] // a matched end leaves the mesh no modes; else they're real
    } else {
        match cb::mesh_body(&mesh, 0.0) {
            MeshBody::Modal(b) => b.omega.iter().map(|w| w / TWO_PI).collect(),
            MeshBody::Complex(_) => panic!("undamped, no dashpot"),
        }
    };
    let cont_f: Vec<f64> = cb::continuum_omega(&m, s.theory, s.poisson, cb::MODES_1D)
        .iter()
        .map(|w| w / TWO_PI)
        .collect();
    let top = if mesh_f.is_empty() {
        sorted(&cont_f)[30.min(cont_f.len() - 1)]
    } else {
        1.3 * mesh_f.iter().fold(f64::NEG_INFINITY, |a, b| a.max(*b))
    };
    let f = linspace(0.0, top, 201);
    let l = m.length;
    let (asym, label, mut note): (Vec<f64>, &str, String) = if m.kind == Kind::Beam {
        (
            f.iter().map(|f| (l / PI) * (TWO_PI * f / m.speed()).sqrt()).collect(),
            "(L/π)√(ω/a)",
            "A beam's modes spread apart, ever fewer to each hertz: N grows as √f.".into(),
        )
    } else {
        (
            f.iter().map(|f| 2.0 * l * f / m.speed()).collect(),
            "2Lf/c",
            format!(
                "A string's or bar's modes are evenly spaced, 2L/c = {} to each hertz.",
                number(2.0 * l / m.speed(), 3)
            ),
        )
    };
    if !mesh_f.is_empty() {
        let flexible = mesh_f.iter().filter(|f| **f > 0.0).count();
        note += &format!(" The mesh has only {flexible} flexible modes, and none above its cut-off.");
    }
    let (cx, cy) = staircase(&cont_f, top);
    let mesh_curve = (!mesh_f.is_empty()).then(|| {
        let (mx, my) = staircase(&mesh_f, top);
        curve(mx, my, MESH_ROLE, "Mesh", false)
    });
    DensityView {
        continuum: curve(cx, cy, CONTINUUM_ROLE, "Continuum", false),
        mesh: mesh_curve,
        asymptote: curve(f, asym, "muted", label, true),
        top,
        note,
    }
}
