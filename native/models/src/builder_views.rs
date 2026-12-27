//! The Rotor builder page's view model, `view_models/rotor_builder.py`: what each panel shows of the rotor and its
//! live run (`live_builder`), one function a panel. Its state is `rotor_builder_trials::BuilderState`.
//!
//! - `side_view`: the rotor from the side, bending as it runs (`SWING` of the view's height), each shaft element
//!   shaded by its bending moment, each bearing's push an arrow, the readout under it.
//! - `whirl_view`: the 3D view's shaft now and each point's orbit over the last revolutions.
//! - `free_body`: the picked disk, bearing, seal or pedestal cut free, seen end on.
//! - `campbell_view`, `response_view`, `assembly_view`, `mode_rows`, `summary`: the tabs and the readouts.
//!
//! The hand (`hand_force`): a node pulled by d is pushed with the force that would hold it d from where it is,
//! statically; a click is a tap (`tap_impulse`), the blow giving the energy a pull of `TAP_REACH` would store.
//!
//! Working on it: each function mirrors its Python, texts included; `tests/builder_views.rs` holds them to
//! `tests/golden/builder_views.json` (every trial run live, a push and a tap, an edit, the Assembly tab on every
//! kind of part).

use std::collections::BTreeMap;

use faer::{Mat, c64};
use vib_kernels::linalg::Mat as KMat;

use crate::frame_views::Block;
use crate::free_body::{Arrow, ArrowScale, FreeBody, Outline, force};
use crate::live_builder::{LiveBuilder, SHAPE_SECONDS, TRIP};
use crate::rotor_builder::{
    Assembly, BearingKind, Part, RPM, Rotor, Selection, TWO_PI, Theory, WhirlModes, assemble, deflection, dof_label,
    film_state, modes,
};
use crate::rotor_builder_sweep::{N_BRANCHES, N_SPEEDS, Sweep, lag, orbit, sweep, unbalance_response};
use crate::rotor_builder_trials::{BuilderState, Matrix, Start};
use crate::text::{fmt, number, number_with};

/// The largest lateral motion drawn, as a fraction of the side view's height.
pub const SWING: f64 = 0.15;
/// Display units: the 3D view's largest whirl.
pub const WHIRL: f64 = 0.45;
/// s of record the drawing's scale looks back over.
pub const REACH_TIME: f64 = 1.0;
/// m: the least motion drawn full size.
pub const REACH_FLOOR: f64 = 1e-6;
/// m: a tap's blow is the one a pull this far would match.
pub const TAP_REACH: f64 = 20e-6;
/// N·m: a free body's moment under this is drawn as 0.
pub const NEGLIGIBLE_MOMENT: f64 = 1e-9;
/// Revolutions of orbit drawn in 3D.
pub const ORBIT_TURNS: f64 = 2.0;
/// s: but at least, and at most, this long.
pub const ORBIT_TIME: (f64, f64) = (0.05, 0.5);
/// Each orbit's points at most.
pub const ORBIT_POINTS: usize = 400;
/// A shaft element's bending moment in this many shades.
pub const LEVELS: usize = 4;
pub const MODE_ROWS: usize = 20;
/// DOFs: beyond this the Assembly tab shows the nodes round the picked part.
pub const MATRIX_LIMIT: usize = 40;
pub const RESPONSE_SPEEDS: usize = 241;
pub const PEAK_SPAN: f64 = 0.02;
pub const PEAK_SPEEDS: usize = 81;
/// API 684's least log decrement at the running speed.
pub const API_LOG_DEC: f64 = 0.1;
/// The free-body diagram's disk, in its units.
pub const DISK_R: f64 = 0.45;
/// A whirl ratio this close to 0 is a straight line's (`branches`).
pub const STRAIGHT: f64 = 1e-6;

fn n3(x: f64) -> String {
    number(x, 3)
}

/// `np.linspace(a, b, n)`.
fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    crate::rotor_builder::linspace(a, b, n - 1)
}

// ------------------------------------------------------------- the rotor worked out

/// The rotor's matrices, or why it can't be worked out.
pub fn solved(rotor: &Rotor) -> Result<Assembly, String> {
    assemble(rotor)
}

/// Its whirl modes at `rpm`, or why there are none.
pub fn modes_at(rotor: &Rotor, rpm: f64) -> Result<WhirlModes, String> {
    modes(&solved(rotor)?, rpm * RPM, None)
}

/// The Campbell diagram and the stability map to `top_rpm`.
pub fn swept(rotor: &Rotor, top_rpm: f64) -> Result<Sweep, String> {
    sweep(&solved(rotor)?, top_rpm, N_SPEEDS, N_BRANCHES)
}

/// The steady unbalance response (rpm, Q) at `RESPONSE_SPEEDS` speeds to `top_rpm`, and closely around each
/// critical.
pub fn steady(rotor: &Rotor, top_rpm: f64) -> Result<(Vec<f64>, Vec<Vec<c64>>), String> {
    let a = solved(rotor)?;
    let mut rpm = linspace(0.0, top_rpm, RESPONSE_SPEEDS);
    for c in sweep(&a, top_rpm, N_SPEEDS, N_BRANCHES)?.criticals {
        rpm.extend(
            linspace(-1.0, 1.0, PEAK_SPEEDS)
                .iter()
                .map(|s| c.rpm * (1.0 + PEAK_SPAN * s)),
        );
    }
    rpm.sort_by(f64::total_cmp);
    rpm.dedup();
    rpm.retain(|r| *r <= top_rpm);
    let q = unbalance_response(&a, &rpm);
    Ok((rpm, q))
}

/// The node the Response tab plots: the state's, else the first disk's, else midspan's.
pub fn probe_at(state: &BuilderState) -> usize {
    let r = &state.rotor;
    let nodes = r.nodes().len().max(1);
    if let Some(p) = state.probe
        && p < nodes
    {
        return p;
    }
    r.discs.first().map_or(nodes / 2, |d| r.node_at(d.z))
}

/// The largest translation in q: a node's or a pedestal's.
fn reach(q: &[f64], rotor: &Rotor) -> f64 {
    let (xs, ys) = rotor.translations();
    xs.iter().zip(&ys).map(|(x, y)| q[*x].hypot(q[*y])).fold(0.0, f64::max)
}

/// The run the state sets going (None: the rotor can't be worked out).
pub fn live(state: &BuilderState) -> Option<LiveBuilder> {
    solved(&state.rotor).ok()?;
    let turning = matches!(state.start, Start::Speed | Start::Mode);
    let mut run = LiveBuilder::new(state.rotor.clone(), state.rpm, turning).ok()?;
    run.set_ramp(state.ramp);
    if state.start == Start::Mode {
        run.swing(state.mode, TAP_REACH).ok()?;
    }
    Some(run)
}

// ------------------------------------------------------------- the hand

/// m/N: how far a static push on `node` moves it (the stiffness's symmetric part at the speed now, in the run's
/// basis); 0 if the rotor isn't held there.
pub fn flexibility(run: &LiveBuilder, node: usize) -> f64 {
    let t = run.basis_t();
    let k = run.assembly.stiffness(run.omega);
    let ks = Mat::from_fn(k.nrows(), k.ncols(), |i, j| 0.5 * (k[(i, j)] + k[(j, i)]));
    let kr = t.transpose() * &ks * t;
    let r = kr.nrows();
    let e: Vec<f64> = (0..r).map(|j| t[(4 * node + 2, j)]).collect();
    let Ok(eig) = crate::numeric::self_adjoint_eigen(kr.as_ref()) else {
        return 0.0;
    };
    let w: Vec<f64> = (0..r).map(|i| eig.S()[i]).collect();
    let top = w.iter().copied().fold(0.0, f64::max);
    let floor = 1e-9 * top.max(1.0);
    let v = eig.U();
    let mut sum = 0.0;
    let mut held = false;
    for (i, wi) in w.iter().enumerate() {
        if *wi > floor {
            held = true;
            let c: f64 = (0..r).map(|j| v[(j, i)] * e[j]).sum();
            sum += c * c / wi;
        }
    }
    if held { sum } else { 0.0 }
}

/// The push (N, up) that would hold `node` `pull` m (up) from where it is.
pub fn hand_force(run: &LiveBuilder, node: usize, pull: f64) -> c64 {
    let f = flexibility(run, node);
    if f > 0.0 {
        c64::new(0.0, pull / f)
    } else {
        c64::new(0.0, 0.0)
    }
}

/// A blow down on `node` (N·s): the one that gives the rotor the energy a pull of `TAP_REACH` would store.
pub fn tap_impulse(run: &LiveBuilder, node: usize) -> c64 {
    let f = flexibility(run, node);
    if f <= 0.0 {
        return c64::new(0.0, 0.0);
    }
    let stored = 0.5 * TAP_REACH * TAP_REACH / f;
    let t = run.basis_t();
    let minv = run.reduced_mass_inverse();
    let r = minv.nrows();
    let e: Vec<f64> = (0..r).map(|j| t[(4 * node + 2, j)]).collect();
    let per = 0.5
        * (0..r)
            .map(|i| e[i] * (0..r).map(|j| minv[(i, j)] * e[j]).sum::<f64>())
            .sum::<f64>();
    if per > 0.0 {
        c64::new(0.0, -(stored / per).sqrt())
    } else {
        c64::new(0.0, 0.0)
    }
}

// ------------------------------------------------------------- how big it's drawn

/// The drawing's scales: the moments', the bearings' pushes' and the free body's.
#[derive(Clone, Debug)]
pub struct Display {
    pub moments: ArrowScale,
    pub bearings: ArrowScale,
    pub body: ArrowScale,
}

impl Default for Display {
    fn default() -> Self {
        Self {
            moments: ArrowScale::new(1.0),
            bearings: ArrowScale::new(1.0),
            body: ArrowScale::new(1.0),
        }
    }
}

impl Display {
    pub fn reset(&mut self) {
        self.moments.reset();
        self.bearings.reset();
        self.body.reset();
    }
}

/// The largest node translation over the last `REACH_TIME` s (m), `REACH_FLOOR` at least.
pub fn recent_reach(run: &LiveBuilder) -> f64 {
    run.largest_swing(REACH_TIME)
        .max(reach(&run.q(), &run.rotor))
        .max(REACH_FLOOR)
}

// ------------------------------------------------------------- the side view

/// Shaft elements drawn in one shade (`level` of `LEVELS`): their center line's z and y, NaN between.
#[derive(Clone, Debug, PartialEq)]
pub struct Stroke {
    pub level: usize,
    pub z: Vec<f64>,
    pub y: Vec<f64>,
}

/// A bearing's push on the shaft, up (as a fraction of the largest of the last seconds), at z.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Push {
    pub z: f64,
    pub size: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SideView {
    /// Every DOF, as drawn (m in the view), or None: still.
    pub q: Option<Vec<f64>>,
    pub gain: f64,
    pub strokes: Vec<Stroke>,
    pub pushes: Vec<Push>,
    pub text: String,
}

/// The rotor bending as it runs: its motion `gain` times larger, its largest `SWING` of the view's `height` (m).
pub fn side_view(state: &BuilderState, run: Option<&LiveBuilder>, display: &mut Display, height: f64) -> SideView {
    let Some(run) = run else {
        let text = solved(&state.rotor).err().unwrap_or_default();
        return SideView {
            q: None,
            gain: 0.0,
            strokes: vec![],
            pushes: vec![],
            text,
        };
    };
    let rotor = &run.rotor;
    let reach = recent_reach(run);
    let gain = SWING * height / reach;
    let q: Vec<f64> = run.q().iter().map(|x| x * gain).collect();
    let moments: Vec<f64> = run.moments().iter().map(|m| m[0].max(m[1])).collect();
    let largest = moments.iter().copied().fold(0.0, f64::max);
    display.moments.update(run.t(), largest);
    let strokes = strokes(rotor, &q, &moments, display.moments.largest);
    let pushes = run.bearing_forces();
    display
        .bearings
        .update(run.t(), pushes.iter().map(|f| f.im.abs()).fold(0.0, f64::max));
    let big = display.bearings.largest;
    let bearing_pushes = rotor
        .bearings
        .iter()
        .zip(&pushes)
        .map(|(b, f)| Push {
            z: b.z,
            size: if big > 0.0 { f.im / big } else { 0.0 },
        })
        .collect();
    let text = live_text(run, reach, &moments, gain);
    SideView {
        q: Some(q),
        gain,
        strokes,
        pushes: bearing_pushes,
        text,
    }
}

/// The rotor as it was at time `s` (paused, scrubbed), from the run's shapes, drawn at the gain shown now: its
/// sections shaded by the bending moment then, which follows from the shape alone. The bearings' pushes need the
/// velocities and the magnets' currents the shapes don't keep, so none are drawn. None if `s` isn't kept.
pub fn side_view_at(run: &LiveBuilder, display: &Display, height: f64, s: f64) -> Option<SideView> {
    let q_then = run.shapes.at(s)?;
    let reach = recent_reach(run);
    let gain = SWING * height / reach;
    let q: Vec<f64> = q_then.iter().map(|x| x * gain).collect();
    let moments: Vec<f64> = run.moments_of(&q_then).iter().map(|m| m[0].max(m[1])).collect();
    let strokes = strokes(&run.rotor, &q, &moments, display.moments.largest);
    let rpm = rpm_at(run, s).unwrap_or(run.rpm());
    let text = format!(
        "{} rpm then. Drawn {} times larger; largest bending moment then {}.",
        number(rpm, 4),
        number(gain, 2),
        fmt(moments.iter().copied().fold(0.0, f64::max), "N·m")
    );
    Some(SideView {
        q: Some(q),
        gain,
        strokes,
        pushes: vec![],
        text,
    })
}

/// The speed at time `s`, from the record (rpm).
fn rpm_at(run: &LiveBuilder, s: f64) -> Option<f64> {
    let t = &run.record.t;
    let j = t.partition_point(|x| *x < s);
    (j < t.len()).then(|| run.record.row(j)[0])
}

/// The time strip: the probe's x against time over the last `SHAPE_SECONDS` (µm), and the changes made in it.
#[derive(Clone, Debug, PartialEq)]
pub struct StripView {
    pub t: Vec<f64>,
    pub x: Vec<f64>,
    /// (first, last) of the span shown (s).
    pub span: (f64, f64),
    pub edits: Vec<f64>,
    pub label: String,
}

/// The most points the strip draws.
pub const STRIP_POINTS: usize = 2000;

pub fn strip_view(state: &BuilderState, run: Option<&LiveBuilder>) -> StripView {
    let node = probe_at(state);
    let label = format!("x at node {} (µm)", node + 1);
    let Some(run) = run else {
        return StripView {
            t: vec![],
            x: vec![],
            span: (0.0, SHAPE_SECONDS),
            edits: vec![],
            label,
        };
    };
    let end = run.t();
    let span = ((end - SHAPE_SECONDS).max(0.0), end.max(SHAPE_SECONDS));
    let from = run.record.window_start(SHAPE_SECONDS);
    let len = run.record.len() - from;
    let k = len.div_ceil(STRIP_POINTS).max(1);
    let rows: Vec<usize> = (from..run.record.len()).step_by(k).collect();
    StripView {
        t: rows.iter().map(|i| run.record.t[*i]).collect(),
        x: rows.iter().map(|i| run.record.row(*i)[2 + node] * 1e6).collect(),
        span,
        edits: run.edits.iter().copied().filter(|e| *e >= span.0).collect(),
        label,
    }
}

fn strokes(rotor: &Rotor, q: &[f64], moments: &[f64], top: f64) -> Vec<Stroke> {
    if top <= 0.0 {
        return vec![];
    }
    let (z, _, y) = deflection(rotor, q, 8);
    let nodes = rotor.nodes();
    let mut by: BTreeMap<usize, Vec<Vec<(f64, f64)>>> = BTreeMap::new();
    for (e, m) in moments.iter().enumerate() {
        let level = (LEVELS as f64 * m / top - 1e-9).ceil().min(LEVELS as f64);
        if level <= 0.0 {
            continue;
        }
        let inside: Vec<(f64, f64)> = z
            .iter()
            .zip(&y)
            .filter(|(zi, _)| **zi >= nodes[e] - 1e-12 && **zi <= nodes[e + 1] + 1e-12)
            .map(|(a, b)| (*a, *b))
            .collect();
        by.entry(level as usize).or_default().push(inside);
    }
    by.into_iter()
        .map(|(level, parts)| {
            let (mut zs, mut ys) = (vec![], vec![]);
            for p in parts {
                for (a, b) in p {
                    zs.push(a);
                    ys.push(b);
                }
                zs.push(f64::NAN);
                ys.push(f64::NAN);
            }
            Stroke { level, z: zs, y: ys }
        })
        .collect()
}

/// The readout under the side view: the speed, the largest whirl and how much it's magnified, the largest bending
/// moment, the hand, the trip.
fn live_text(run: &LiveBuilder, reach: f64, moments: &[f64], gain: f64) -> String {
    if run.tripped {
        return format!(
            "<b>Tripped</b> at {} rpm: a node whirled past {}, as a machine's protection would stop it. Reset, or \
             change the rotor.",
            number(run.rpm(), 4),
            fmt(TRIP, "m")
        );
    }
    let heading = if (run.target - run.omega).abs() > 1e-6 {
        format!(", heading for {} rpm", number(run.target / RPM, 4))
    } else {
        String::new()
    };
    if reach <= REACH_FLOOR && !run.held() && run.state().iter().all(|x| *x == 0.0) {
        return format!(
            "Still, at {} rpm{heading}. Start runs it; or take the Hand and pluck the shaft, or pick a mode below to \
             set it whirling.",
            number(run.rpm(), 4)
        );
    }
    let held = if run.held() { " The hand holds it." } else { "" };
    format!(
        "{} rpm{heading}. Largest whirl over the last second {}, drawn {} times larger; largest bending moment now \
         {}.{held}",
        number(run.rpm(), 4),
        fmt(reach, "m"),
        number(gain, 2),
        fmt(moments.iter().copied().fold(0.0, f64::max), "N·m")
    )
}

// ------------------------------------------------------------- the 3D view

#[derive(Clone, Debug, PartialEq)]
pub struct WhirlFrame {
    /// Every DOF now, in display units.
    pub q: Vec<f64>,
    /// Each point's (x, y) over the last revolutions, display units: every node's, then every pedestal's.
    pub orbits: Vec<Vec<[f64; 2]>>,
}

pub fn whirl_view(run: Option<&LiveBuilder>) -> Option<WhirlFrame> {
    let run = run?;
    whirl_until(run, run.record.len(), run.q())
}

/// The whirl as it was at time `s` (paused, scrubbed): the orbits ending then, the shape then. None if `s` isn't
/// kept.
pub fn whirl_view_at(run: &LiveBuilder, s: f64) -> Option<WhirlFrame> {
    let q = run.shapes.at(s)?;
    let end = run.record.t.partition_point(|t| *t <= s);
    whirl_until(run, end, q)
}

/// The orbits over the record's rows before `end`, and `q`, scaled for the whirl view.
fn whirl_until(run: &LiveBuilder, end: usize, q: Vec<f64>) -> Option<WhirlFrame> {
    let scale = WHIRL / recent_reach(run);
    let turn = if run.omega > 0.0 {
        TWO_PI / run.omega
    } else {
        ORBIT_TIME.1
    };
    let span = (ORBIT_TURNS * turn).clamp(ORBIT_TIME.0, ORBIT_TIME.1);
    let t = &run.record.t;
    let from = match end.checked_sub(1) {
        Some(last) => t[..end].partition_point(|x| *x < t[last] - span),
        None => 0,
    };
    let len = end - from;
    // every k-th, ending on the sample now
    let k = len.div_ceil(ORBIT_POINTS).max(1);
    let mut rows: Vec<usize> = (0..len).rev().step_by(k).map(|i| from + i).collect();
    rows.reverse();
    let n = run.rotor.points();
    let orbits = if len > 0 {
        (0..n)
            .map(|p| {
                rows.iter()
                    .map(|i| {
                        let row = run.record.row(*i);
                        [row[2 + p] * scale, row[2 + n + p] * scale]
                    })
                    .collect()
            })
            .collect()
    } else {
        vec![]
    };
    Some(WhirlFrame {
        q: q.iter().map(|x| x * scale).collect(),
        orbits,
    })
}

// ------------------------------------------------------------- the free-body diagram

/// Each force's symbol and color (a theme role).
pub fn symbol(name: &str) -> (&'static str, &'static str) {
    match name {
        "unbalance" => ("UΩ²", "force"),
        "shaft" => ("shaft", "structure"),
        "hand" => ("hand", "muted"),
        "spring" => ("k", "energy.potential"),
        "damper" => ("c", "energy.dissipated"),
        "control" => ("magnet", "energy.added"),
        "bearing" => ("bearing", "structure"),
        _ => panic!("no force {name}"),
    }
}

/// The part whose free body is drawn: the picked disk, bearing, seal or pedestal, else the first disk, else
/// bearing 1.
pub fn body_part(state: &BuilderState) -> Option<Selection> {
    let r = &state.rotor;
    if let Some(p) = state.picked
        && p.0 != "section"
        && r.holds(p)
    {
        return Some(p);
    }
    if !r.discs.is_empty() {
        return Some(("disc", 0));
    }
    (!r.bearings.is_empty()).then_some(("bearing", 0))
}

/// The part cut free, seen end on along the spin axis, and what it is.
pub fn free_body(state: &BuilderState, run: Option<&LiveBuilder>, display: &mut Display) -> (Option<FreeBody>, String) {
    let part = body_part(state);
    let (Some(run), Some(part)) = (run, part) else {
        return (
            None,
            "Pick a disk, a bearing, a seal or a pedestal to see its forces.".into(),
        );
    };
    let (kind, i) = part;
    let mut forces = run.part_forces(part);
    if run.t() == 0.0 && run.rpm() == 0.0 && !run.held() {
        // still, not yet started: nothing acts on it (#950 A11: the ramp's U Ω̇, which the run puts on from its
        // first step, read as forces on a disk at rest)
        for f in forces.values_mut() {
            *f = c64::new(0.0, 0.0);
        }
    }
    let names: [&str; 3] = match kind {
        "disc" => ["unbalance", "shaft", "hand"],
        "pedestal" => ["bearing", "spring", "damper"],
        _ => ["spring", "damper", "control"],
    };
    let mut arrows: Vec<Arrow> = vec![];
    for name in names {
        if name == "hand" && !run.held() {
            continue;
        }
        if name == "control" && !(kind == "bearing" && run.rotor.bearings[i].kind == BearingKind::Magnet) {
            continue;
        }
        let f = forces[name];
        let (sym, role) = symbol(name);
        arrows.push(force(name, sym, (f.re, f.im), (0.0, 0.0), role));
    }
    let net_f = forces["net"];
    let net_symbol = if kind == "disc" || kind == "pedestal" {
        "ma"
    } else {
        "F"
    };
    let net = force("net", net_symbol, (net_f.re, net_f.im), (0.0, 0.0), "strong");
    let largest = arrows.iter().chain([&net]).map(|a| a.value).fold(0.0, f64::max);
    let k = display.body.update(run.t(), largest);
    let mut aside = vec![];
    let mut circles = vec![[0.0, 0.0, if kind == "disc" { DISK_R } else { 0.15 }]];
    let mut lines = vec![];
    let what;
    if kind == "disc" {
        let g = forces["gyroscopic"];
        let g = if g.norm() < NEGLIGIBLE_MOMENT { 0.0 } else { g.norm() };
        aside.push(Arrow {
            name: "gyroscopic".into(),
            label: format!("IpΩ × tilt rate = {}", fmt(g, "N·m")),
            value: g,
            role: "mass.1".into(),
            symbol: "IpΩθ̇".into(),
            unit: "N·m".into(),
            ..Arrow::default()
        });
        let disc = &run.rotor.discs[i];
        let heavy = run.phase + disc.unbalance_angle;
        if disc.unbalance != 0.0 {
            circles.push([0.8 * DISK_R * heavy.cos(), 0.8 * DISK_R * heavy.sin(), 0.05]);
        }
        lines.push([0.0, 0.0, DISK_R * run.phase.cos(), DISK_R * run.phase.sin()]);
        what = format!(
            "Disk {} cut free, seen along the shaft: its forces add up to its m a.",
            i + 1
        );
    } else if kind == "pedestal" {
        let s = 0.15;
        circles.clear();
        lines = vec![[-s, -s, s, -s], [s, -s, s, s], [s, s, -s, s], [-s, s, -s, -s]];
        what = format!(
            "Pedestal {} cut free, seen along the shaft: the bearing's push from above and its support's from the \
             ground add up to its m a.",
            i + 1
        );
    } else {
        let word = if kind == "bearing" { "bearing" } else { "seal" };
        what = format!(
            "The shaft at {word} {}, seen along it: what the {word} pushes it with.",
            i + 1
        );
    }
    let outline = Outline {
        lines,
        circles,
        ..Outline::default()
    };
    let body = FreeBody {
        arrows,
        net,
        scale: k,
        aside,
        aside_scale: 0.0,
        outline: Some(outline),
        turn: 0.0,
    };
    (Some(body), what)
}

// ------------------------------------------------------------- the modes' table and the readout

fn whirl_word(w: f64) -> &'static str {
    if w > 0.5 {
        "forward"
    } else if w < -0.5 {
        "backward"
    } else if w.abs() > 0.05 {
        "mixed"
    } else {
        "straight"
    }
}

fn percent(zeta: f64) -> String {
    format!("{} %", n3(100.0 * zeta))
}

/// The modes at `rpm`: each one's damped frequency, ζ, log decrement and whirl.
pub fn mode_rows(rotor: &Rotor, rpm: f64) -> Vec<[String; 5]> {
    let Ok(m) = modes_at(rotor, rpm) else {
        return vec![];
    };
    let log_dec = m.log_dec();
    (0..m.hz.len().min(MODE_ROWS))
        .map(|i| {
            [
                (i + 1).to_string(),
                number_with(m.hz[i], 4, true, false),
                percent(m.zeta[i]),
                n3(log_dec[i]),
                whirl_word(m.whirl[i]).into(),
            ]
        })
        .collect()
}

fn count(n: usize, thing: &str) -> String {
    format!("{n} {thing}{}", if n == 1 { "" } else { "s" })
}

/// The rotor counted, and its modes at `rpm` (rich text, `{force}` for the warning's color).
pub fn summary(rotor: &Rotor, rpm: f64) -> String {
    let pedestals = rotor.pedestals();
    let mut text = format!(
        "{}, {}, {}, {}{}: {} nodes, {} DOFs, {} kg",
        count(rotor.sections.len(), "section"),
        count(rotor.discs.len(), "disk"),
        count(rotor.bearings.len(), "bearing"),
        if pedestals.is_empty() {
            String::new()
        } else {
            format!("{}, ", count(pedestals.len(), "pedestal"))
        },
        count(rotor.seals.len(), "seal"),
        rotor.nodes().len(),
        rotor.n_dof(),
        number(rotor.mass(), 4)
    );
    let a = match solved(rotor) {
        Ok(a) => a,
        Err(e) => return text + &format!(". <span style='color:{{force}}'>{e}</span>"),
    };
    if a.n_control() > 0 {
        text += &format!(" and {} controller states", a.n_control());
    }
    let m = match modes(&a, rpm * RPM, None) {
        Ok(m) => m,
        Err(e) => return text + &format!(". <span style='color:{{force}}'>{e}</span>"),
    };
    text += &format!(". At {} rpm: {} whirl modes", number(rpm, 5), m.hz.len());
    if m.rigid > 0 {
        text += &format!(", <b>{} roots at 0</b> (it isn't held: a rigid body)", m.rigid);
    }
    if !m.roots.is_empty() {
        text += &format!(", {} real roots", m.roots.len());
    }
    let unstable = m.zeta.iter().filter(|z| **z < 0.0).count();
    if unstable > 0 {
        text + &format!(". <span style='color:{{force}}'><b>{unstable} growing: unstable.</b></span>")
    } else {
        text + "."
    }
}

// ------------------------------------------------------------- the Campbell tab

#[derive(Clone, Debug, PartialEq)]
pub struct CampbellView {
    /// Every forward branch's (rpm, Hz), NaN between.
    pub forward: (Vec<f64>, Vec<f64>),
    pub backward: (Vec<f64>, Vec<f64>),
    pub one_x: (Vec<f64>, Vec<f64>),
    /// The critical speeds (rpm, Hz).
    pub sharp: (Vec<f64>, Vec<f64>),
    /// And the critically damped crossings.
    pub soft: (Vec<f64>, Vec<f64>),
    /// Each branch's ζ (%) against the speed.
    pub zeta_forward: (Vec<f64>, Vec<f64>),
    pub zeta_backward: (Vec<f64>, Vec<f64>),
    pub onset: Option<f64>,
    pub top: f64,
    pub hz_top: f64,
    pub zeta_range: (f64, f64),
    pub note: String,
    pub zeta_note: String,
}

/// Every branch's line, NaN where it whirls the other way and between branches; a straight-line whirl goes with
/// the forward ones.
fn branches(s: &Sweep, values: &[Vec<f64>], forward: bool) -> (Vec<f64>, Vec<f64>) {
    let n = values.first().map_or(0, Vec::len);
    let (mut x, mut y) = (vec![], vec![]);
    for b in 0..n {
        for (k, rpm) in s.rpm.iter().enumerate() {
            x.push(*rpm);
            let keep = (s.whirl[k][b] > -STRAIGHT) == forward;
            y.push(if keep { values[k][b] } else { f64::NAN });
        }
        x.push(f64::NAN);
        y.push(f64::NAN);
    }
    (x, y)
}

/// Python's `f"{x:.0f}"`.
fn whole(x: f64) -> String {
    format!("{x:.0}")
}

/// The Campbell diagram and each branch's damping from the sweep `s`, the speed now `rpm`.
pub fn campbell_view(state: &BuilderState, s: &Sweep, rpm: f64) -> CampbellView {
    let top = *s.rpm.last().expect("a sweep has speeds");
    let sharp: Vec<_> = s.criticals.iter().filter(|c| !c.damped()).collect();
    let soft: Vec<_> = s.criticals.iter().filter(|c| c.damped()).collect();
    let low =
        s.hz.iter()
            .flat_map(|row| row.iter().take(4))
            .map(|h| if h.is_nan() { 0.0 } else { *h })
            .fold(0.0, f64::max);
    let mut note = if sharp.is_empty() {
        format!(
            "No branch meets 1X below {} rpm: no critical speed in the range.",
            whole(top)
        )
    } else {
        let listed: Vec<String> = sharp
            .iter()
            .map(|c| {
                format!(
                    "{} rpm {} (AF {})",
                    whole(c.rpm),
                    if c.forward() { "forward" } else { "backward" },
                    n3(c.amplification())
                )
            })
            .collect();
        format!(
            "Critical speeds, where a branch meets 1X (circles): {}.",
            listed.join(", ")
        )
    };
    if !soft.is_empty() {
        note += &format!(
            " Hollow: {} crossings critically damped (ζ ≥ 20 %: an amplification factor 1/2ζ under 2.5, which API \
             684 doesn't count).",
            soft.len()
        );
    }
    if !sharp.is_empty() && rpm > 0.0 {
        // Python's min by key: the first nearest
        let near = sharp
            .iter()
            .copied()
            .reduce(|a, b| {
                if (b.rpm - rpm).abs() < (a.rpm - rpm).abs() {
                    b
                } else {
                    a
                }
            })
            .expect("not empty");
        note += &format!(
            " The speed now, {} rpm, is {} % from the nearest, {} rpm (its separation margin).",
            whole(rpm),
            n3(100.0 * (near.rpm - rpm).abs() / rpm),
            whole(near.rpm)
        );
    }
    let zeta: Vec<Vec<f64>> = s
        .zeta
        .iter()
        .map(|row| row.iter().map(|z| 100.0 * z).collect())
        .collect();
    let finite: Vec<f64> = zeta.iter().flatten().copied().filter(|z| z.is_finite()).collect();
    let lo = finite.iter().copied().fold(0.0, f64::min).min(-1.0);
    let hi = finite.iter().copied().fold(5.0, f64::max).clamp(5.0, 30.0);
    let mut zeta_note = match s.onset {
        Some(o) => format!(
            "Unstable from <b>{} rpm</b> (the red line): there the least damped mode's ζ crosses 0 and it grows by \
             itself.",
            whole(o)
        ),
        None => format!("Stable to {} rpm: every mode's ζ stays above 0.", whole(top)),
    };
    if let Ok(m) = modes_at(&state.rotor, rpm)
        && !m.zeta.is_empty()
    {
        // of the low modes the map shows, not the mesh's highest; NumPy's argmin: the first least
        let k = m.zeta.len().min(N_BRANCHES);
        let i = (0..k).fold(0, |b, i| if m.zeta[i] < m.zeta[b] { i } else { b });
        let log_dec = m.log_dec();
        let ok = if log_dec[i] >= API_LOG_DEC {
            "meets"
        } else {
            "<b>misses</b>"
        };
        zeta_note += &format!(
            " At {} rpm the least damped mode, {} Hz {}, has ζ = {}, δ = {}: it {ok} API 684's δ ≥ {}.",
            whole(rpm),
            number(m.hz[i], 4),
            whirl_word(m.whirl[i]),
            percent(m.zeta[i]),
            n3(log_dec[i]),
            number(API_LOG_DEC, 6)
        );
    }
    CampbellView {
        forward: branches(s, &s.hz, true),
        backward: branches(s, &s.hz, false),
        one_x: (vec![0.0, top], vec![0.0, top / 60.0]),
        sharp: (
            sharp.iter().map(|c| c.rpm).collect(),
            sharp.iter().map(|c| c.hz()).collect(),
        ),
        soft: (
            soft.iter().map(|c| c.rpm).collect(),
            soft.iter().map(|c| c.hz()).collect(),
        ),
        zeta_forward: branches(s, &zeta, true),
        zeta_backward: branches(s, &zeta, false),
        onset: s.onset,
        top,
        hz_top: 1.05 * (1.4 * top / 60.0).max(low),
        zeta_range: (lo.max(-20.0) * 1.1, hi),
        note,
        zeta_note,
    }
}

// ------------------------------------------------------------- the Response tab

/// One rotor's run's 1X points at the node plotted: rpm, its orbit (µm) and its lag (°); stale once changed.
#[derive(Clone, Debug, PartialEq)]
pub struct Points {
    pub rpm: Vec<f64>,
    pub orbit: Vec<f64>,
    pub lag: Vec<f64>,
    pub stale: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResponseView {
    pub rpm: Vec<f64>,
    /// µm.
    pub orbit: Vec<f64>,
    /// °.
    pub lag: Vec<f64>,
    pub points: Vec<Points>,
    /// (rpm, forward).
    pub criticals: Vec<(f64, bool)>,
    pub top: f64,
    pub note: String,
}

/// The run's 1X points at `node`, a revolution a point, each rotor's apart.
pub fn run_points(run: Option<&LiveBuilder>, node: usize) -> Vec<Points> {
    let Some(run) = run else {
        return vec![];
    };
    let heavy = run
        .rotor
        .discs
        .iter()
        .find(|d| d.unbalance != 0.0)
        .map_or(0.0, |d| d.unbalance_angle);
    let mut out = vec![];
    for sw in &run.sweeps {
        let t = &sw.tracked;
        if t.speed.is_empty() || node >= t.vectors[0].len() {
            continue;
        }
        let i = c64::new(0.0, 1.0);
        let (mut size, mut lags) = (vec![], vec![]);
        for v in &t.vectors {
            let (x, y) = (v[node][0], v[node][1]);
            size.push(0.5 * ((x + i * y).norm() + (x - i * y).norm()) * 1e6);
            lags.push((heavy - x.arg()).to_degrees().rem_euclid(360.0));
        }
        out.push(Points {
            rpm: t.speed.iter().map(|w| w / RPM).collect(),
            orbit: size,
            lag: lags,
            stale: sw.stale,
        });
    }
    out
}

/// The steady unbalance response at the node plotted (`curve`: `steady`'s), the run's points on it, and the
/// criticals (from the sweep `s`, if it's in).
pub fn response_view(
    state: &BuilderState,
    run: Option<&LiveBuilder>,
    curve: Option<&(Vec<f64>, Vec<Vec<c64>>)>,
    s: Option<&Sweep>,
) -> ResponseView {
    let rotor = &state.rotor;
    let node = probe_at(state);
    let points = run_points(run, node);
    let criticals = s.map_or(vec![], |s| {
        s.criticals
            .iter()
            .filter(|c| !c.damped())
            .map(|c| (c.rpm, c.forward()))
            .collect()
    });
    let unbalanced: Vec<usize> = (0..rotor.discs.len())
        .filter(|k| rotor.discs[*k].unbalance != 0.0)
        .collect();
    let Some((rpm, q)) = curve.filter(|_| !unbalanced.is_empty()) else {
        let note = if curve.is_some() {
            "No disk has an unbalance: pick one and give it some (on the left).".into()
        } else {
            String::new()
        };
        return ResponseView {
            rpm: vec![],
            orbit: vec![],
            lag: vec![],
            points,
            criticals,
            top: state.top_rpm,
            note,
        };
    };
    let size: Vec<f64> = orbit(&q[1..], node).iter().map(|x| x * 1e6).collect();
    let lags = lag(&q[1..], node, rotor);
    // NumPy's argmax: the first largest
    let k = (0..size.len()).fold(0, |b, i| if size[i] > size[b] { i } else { b });
    let listed: Vec<String> = unbalanced
        .iter()
        .map(|j| {
            let d = &rotor.discs[*j];
            format!(
                "disk {} {} g·mm at {}°",
                j + 1,
                number(d.unbalance * 1e6, 4),
                whole(d.unbalance_angle.to_degrees())
            )
        })
        .collect();
    let note = format!(
        "The steady orbit at node {} (z = {} m; its major semi-axis) against the speed, from the disks' unbalance \
         ({}), and how far its x lags the heavy spot. It peaks at <b>{} µm at {} rpm</b>. The dots are the run's \
         own, a revolution each (muted, before a change): run it up through a critical to build the curve by hand.",
        node + 1,
        n3(rotor.nodes()[node]),
        listed.join(", "),
        number(size[k], 4),
        whole(rpm[1 + k])
    );
    ResponseView {
        rpm: rpm[1..].to_vec(),
        orbit: size,
        lag: lags,
        points,
        criticals,
        top: *rpm.last().expect("speeds"),
        note,
    }
}

// ------------------------------------------------------------- the Assembly tab

#[derive(Clone)]
pub struct AssemblyView {
    pub note: String,
    pub blocks: Vec<Block>,
}

fn part_matrix(part: &Part, which: Matrix, omega: f64) -> Mat<f64> {
    match which {
        Matrix::K => part.stiffness(omega),
        Matrix::C => part.damping(omega),
        Matrix::M => part.m.clone(),
        Matrix::G => part.g.clone(),
    }
}

fn global(a: &Assembly, which: Matrix, omega: f64) -> Mat<f64> {
    match which {
        Matrix::K => a.stiffness(omega),
        Matrix::C => a.damping(omega),
        Matrix::M => a.m.clone(),
        Matrix::G => a.g.clone(),
    }
}

fn kmat(m: &Mat<f64>, keep: &[usize]) -> KMat {
    let mut k = KMat::zeros(keep.len(), keep.len());
    for (i, a) in keep.iter().enumerate() {
        for (j, b) in keep.iter().enumerate() {
            k.set(i, j, m[(*a, *b)]);
        }
    }
    k
}

fn text_block(text: String) -> Block {
    Block {
        text,
        ..Block::default()
    }
}

/// The global matrix at `rpm` (round the picked part, if it's big), its share tinted, and the part's own.
pub fn assembly_view(state: &BuilderState, rpm: f64) -> AssemblyView {
    let a = match solved(&state.rotor) {
        Ok(a) => a,
        Err(e) => {
            return AssemblyView {
                note: String::new(),
                blocks: vec![text_block(format!("<p>{e}</p>"))],
            };
        }
    };
    let (which, omega) = (state.matrix, rpm * RPM);
    let big = global(&a, which, omega);
    let n = big.nrows();
    let n_shaft = a.rotor.n_shaft();
    let mut tint = vec![vec![false; n]; n];
    let mut nodes: Vec<usize> = vec![];
    let picked = state.picked;
    let owned: Vec<&Part> = picked.map_or(vec![], |p| a.parts.iter().filter(|q| q.owner == p).collect());
    for part in &owned {
        let own = part_matrix(part, which, omega);
        for (i, di) in part.dofs.iter().enumerate() {
            for (j, dj) in part.dofs.iter().enumerate() {
                tint[*di][*dj] |= own[(i, j)] != 0.0;
            }
        }
        nodes.extend(part.dofs.iter().filter(|d| **d < n_shaft).map(|d| d / 4));
    }
    nodes.sort_unstable();
    nodes.dedup();
    let mut keep: Vec<usize> = (0..n).collect();
    if n > MATRIX_LIMIT {
        let shaft = a.rotor.nodes().len();
        let around = if nodes.is_empty() { vec![0] } else { nodes.clone() };
        let lo = around[0].saturating_sub(1);
        let mut hi = (around[around.len() - 1] + 1).min(shaft - 1);
        if hi - lo < 2 {
            hi = hi.max((lo + MATRIX_LIMIT / 4 - 1).min(shaft - 1));
        }
        let mut pedestals: Vec<usize> = owned
            .iter()
            .flat_map(|p| p.dofs.iter().copied())
            .filter(|d| *d >= n_shaft)
            .collect();
        pedestals.sort_unstable();
        pedestals.dedup();
        keep = (4 * lo..4 * hi + 4).chain(pedestals).collect();
    }
    let labels: Vec<String> = keep.iter().map(|d| dof_label(&a.rotor, *d)).collect();
    let whole_block = Block {
        matrix: Some(kmat(&big, &keep)),
        rows: labels.clone(),
        cols: labels,
        title: which.name().into(),
        tint: Some(
            keep.iter()
                .map(|i| keep.iter().map(|j| tint[*i][*j]).collect())
                .collect(),
        ),
        ..Block::default()
    };
    let lit = match picked {
        Some(p) if !owned.is_empty() => format!(" Tinted: {} {}'s share.", p.0, p.1 + 1),
        _ => " Pick a section or a part to tint its share.".into(),
    };
    let unit = match which {
        Matrix::K => "N/m and N/rad",
        Matrix::M => "kg and kg·m²",
        Matrix::C => "N·s/m",
        Matrix::G => "kg·m² (Ω G in the equations)",
    };
    let shaft_kept: Vec<usize> = keep.iter().copied().filter(|d| *d < n_shaft).collect();
    let span = if keep.len() < n {
        format!(
            "nodes {}–{} of {}{}",
            shaft_kept[0] / 4 + 1,
            shaft_kept[shaft_kept.len() - 1] / 4 + 1,
            a.rotor.nodes().len(),
            if shaft_kept.len() < keep.len() {
                " and its pedestal"
            } else {
                ""
            }
        )
    } else {
        format!("all {n} DOFs")
    };
    let speed = if matches!(which, Matrix::K | Matrix::C) {
        format!(" at {} rpm", number(rpm, 5))
    } else {
        String::new()
    };
    let note = format!("{}{speed} over {span} ({unit}).{lit}", which.value());
    let mut blocks = vec![whole_block];
    if let Some(p) = picked
        && !owned.is_empty()
    {
        blocks.extend(part_blocks(&state.rotor, &a, p, which, omega));
    }
    AssemblyView { note, blocks }
}

/// The picked part: what it is, and its own share of the matrix, with the global DOFs it lands on.
pub fn part_blocks(rotor: &Rotor, a: &Assembly, selection: Selection, which: Matrix, omega: f64) -> Vec<Block> {
    let (kind, i) = selection;
    let owned: Vec<&Part> = a.parts.iter().filter(|p| p.owner == selection).collect();
    let part = owned[0];
    let text = match kind {
        "section" => {
            let s = &rotor.sections[i];
            let mut text = format!(
                "<p><b>Section {}</b>: {} of {}, D = {}{}: A<sub>s</sub> = {} mm², I = {} mm⁴, EI = {}, {}. In {} \
                 elements; the first, {} long, is shown",
                i + 1,
                fmt(s.length, "m"),
                s.material.name.to_lowercase(),
                fmt(s.outer, "m"),
                if s.inner != 0.0 {
                    format!(", bore d = {}", fmt(s.inner, "m"))
                } else {
                    ", solid".into()
                },
                number(s.area() * 1e6, 4),
                number(s.inertia() * 1e12, 4),
                fmt(s.ei(), "N·m²"),
                fmt(s.mass(), "kg"),
                owned.len(),
                fmt(part.length, "m")
            );
            if rotor.theory == Theory::Timoshenko {
                text += &format!(
                    " (φ<sub>s</sub> = 12EI/κ<sub>s</sub>G<sub>m</sub>A<sub>s</sub>L<sub>e</sub>² = {}, κ<sub>s</sub> \
                     = {}).",
                    n3(part.phi),
                    number_with(s.kappa(), 3, true, false)
                );
            } else {
                text += ".";
            }
            if which == Matrix::G {
                text += " Its G is twice its rotary inertia, coupling the x plane's slopes to the y plane's.";
            }
            text + "</p>"
        }
        "disc" => {
            let d = &rotor.discs[i];
            let ratio = if d.id != 0.0 { n3(d.ip / d.id) } else { "∞".into() };
            format!(
                "<p><b>Disk {}</b> ({}) at z = {}: m = {}, I<sub>p</sub> = {} kg·m², I<sub>d</sub> = {} kg·m² \
                 (I<sub>p</sub>/I<sub>d</sub> = {ratio}). Rigid: it adds to M on its node, and I<sub>p</sub> to G \
                 between the slopes.</p>",
                i + 1,
                d.name,
                fmt(d.z, "m"),
                fmt(d.mass, "kg"),
                number(d.ip, 4),
                number(d.id, 4)
            )
        }
        "bearing" => {
            let b = &rotor.bearings[i];
            let mut text = format!(
                "<p><b>Bearing {}</b> at z = {}: {}",
                i + 1,
                fmt(b.z, "m"),
                b.kind.name().to_lowercase()
            );
            match b.kind {
                BearingKind::Film => {
                    let w = a.loads[i];
                    let st = film_state(&b.film, w, omega);
                    text += &format!(
                        ", L<sub>b</sub> = {}, D<sub>b</sub> = {}, c<sub>r</sub> = {}, μ<sub>oil</sub> = {}, under {} of \
                         the rotor's weight. At {} rpm its journal sits at ε = {}, {}° from the load: its K and C are \
                         full, and change with the speed (Bearings, earlier, works them out).</p>",
                        fmt(b.film.length, "m"),
                        fmt(b.film.diameter, "m"),
                        fmt(b.film.clearance, "m"),
                        fmt(b.film.viscosity, "Pa·s"),
                        fmt(w, "N"),
                        number(omega / RPM, 4),
                        number_with(st.eccentricity, 3, true, false),
                        n3(st.attitude.to_degrees())
                    );
                }
                BearingKind::Magnet => {
                    let m = &b.magnet;
                    text += &format!(
                        ": k<sub>m</sub> = {} (on K's diagonal, negative), k<sub>i</sub> = {}; its PID's {} states a \
                         side follow q and q̇ in the state: k<sub>i</sub>k<sub>p</sub> = {} holds it.</p>",
                        fmt(m.negative_stiffness(), "N/m"),
                        fmt(m.current_gain(), "N/A"),
                        m.n_states(),
                        fmt(m.current_gain() * m.kp, "N/m")
                    );
                }
                BearingKind::Springs => text += ".</p>",
            }
            if b.pedestal.is_some() {
                text = text.strip_suffix("</p>").unwrap_or(&text).to_string()
                    + " It sits in a pedestal, so it works across the gap: its 2 × 2 goes in as [[K, −K], [−K, K]] \
                       on the journal's x, y and the pedestal's.</p>";
            }
            text
        }
        "pedestal" => {
            let ped = rotor.bearings[i]
                .pedestal
                .expect("a pedestal's part is made only for a bearing on one");
            format!(
                "<p><b>Pedestal {}</b>, under bearing {}: m<sub>x</sub> = {}, m<sub>y</sub> = {}, on k<sub>x</sub> = {} \
                 and k<sub>y</sub> = {}, c<sub>x</sub> = {} and c<sub>y</sub> = {} to the ground: two DOFs of its own \
                 after the shaft's.</p>",
                i + 1,
                i + 1,
                fmt(ped.mx, "kg"),
                fmt(ped.my, "kg"),
                fmt(ped.kx, "N/m"),
                fmt(ped.ky, "N/m"),
                fmt(ped.cx, "N·s/m"),
                fmt(ped.cy, "N·s/m")
            )
        }
        _ => {
            let seal = &rotor.seals[i];
            format!(
                "<p><b>Seal {}</b> at z = {}: k = {}, c = {}, swirl λ = {}: at {} rpm, k<sub>xy</sub> = λΩc = {} (and \
                 k<sub>yx</sub> = −k<sub>xy</sub>), in K(Ω).</p>",
                i + 1,
                fmt(seal.z, "m"),
                fmt(seal.k, "N/m"),
                fmt(seal.c, "N·s/m"),
                n3(seal.swirl),
                number(omega / RPM, 4),
                fmt(seal.swirl * omega * seal.c, "N/m")
            )
        }
    };
    let labels: Vec<String> = part.dofs.iter().map(|d| dof_label(rotor, *d)).collect();
    let sym = which.name();
    let all: Vec<usize> = (0..part.dofs.len()).collect();
    vec![
        text_block(text),
        text_block(format!(
            "<p>Its share of {sym}, added at {} (tinted above):</p>",
            labels.join(", ")
        )),
        Block {
            matrix: Some(kmat(&part_matrix(part, which, omega), &all)),
            rows: labels.clone(),
            cols: labels,
            title: sym.into(),
            ..Block::default()
        },
    ]
}
