//! What the Jeffcott rotor page shows, `view_models/jeffcott.py`, worked out from the live rotor: one function per
//! panel. Rotor stability shares the body the 3D view draws (`body`), a drag on the disk as a push (`in_plane`,
//! `hand_force`), the disk cut free (`free_body`) and the strip (`strip`). The page's own: the picked part's boxes
//! (`element_boxes`, `edited`), the Bode and polar plots built from the run (`response`), the Campbell diagram
//! built by tapping (`campbell`), balancing by hand (`BalanceLog`, `balancing`, `corrected`) and the readout.
//!
//! Working on it: each mirrors its Python; `tests/rotor.rs` holds them to `tests/golden/jeffcott_views.json`.

use std::f64::consts::PI;

use faer::linalg::solvers::{DenseSolveCore, SolveLstsq};
use faer::{Mat, c64};

use crate::Result;
use crate::free_body::{Arrow, ArrowScale, FreeBody, Outline, force};
use crate::jeffcott_trials::TWO_PLANES;
use crate::live_rotor::{LiveRotor, STATION_NAMES, col};
use crate::rotor_balance::corrections;
use crate::rotor_modes::{campbell as whirl_branches, whirl_modes};
use crate::rotor_simulator::RPM;
use crate::rotor_sweep::{STATIONS, phase_degrees, probe, steady_vectors};
use crate::rotor_system::{PlaneWeight, RotorSystem, XD};
use crate::text::{fmt, number};

pub const SWING: f64 = 0.5; // the 3D view's units: the largest whirl is magnified to this
pub const DISK_R: f64 = 0.5; // the free-body diagram's disk's radius
pub const AXIS_ROOM: f64 = 0.35; // the free-body diagram's units: the largest whirl puts the bearings' axis this far off
pub const ORBIT_REVS: f64 = 3.0; // revolutions of orbit drawn
/// m: a drag of SWING display units pushes as hard as holds the disk this far off.
pub const HAND_REACH: f64 = 0.5e-3;

/// One of the picked part's boxes: its label, unit, value as shown, the field's scale (SI = shown × scale), range,
/// decimals and tooltip.
#[derive(Clone, Debug, PartialEq)]
pub struct Box {
    pub label: &'static str,
    pub unit: &'static str,
    pub value: f64,
    pub scale: f64,
    pub low: f64,
    pub high: f64,
    pub decimals: usize,
    pub tip: &'static str,
}

/// What the 3D view draws: the displacements q, the mark's angle, each station's orbit over the last revolutions
/// (m, (x, y) each) and the largest whirl in them (m) (`Body`).
#[derive(Clone, Debug, PartialEq)]
pub struct Body {
    /// n_dof; scrubbed back, the stations' whirl and the disk's slopes (a shaft's modes drawn at rest).
    pub q: Vec<f64>,
    pub phase: f64,
    pub trails: [Vec<(f64, f64)>; 4],
    pub peak: f64,
    pub rpm: f64,
}

/// The record's row at time `at` (the last at or before it), or the latest.
fn row_at(live: &LiveRotor, at: Option<f64>) -> (crate::live_rotor::Row, usize) {
    let r = &live.record;
    match at {
        None => (live.last(), r.t.len()),
        Some(at) => {
            let end = r.t.partition_point(|t| *t <= at).min(r.t.len());
            let row = r
                .rows
                .get(end.saturating_sub(1))
                .copied()
                .unwrap_or([0.0; crate::live_rotor::N_COLUMNS]);
            (row, end)
        }
    }
}

/// The rotor as it is now, or as recorded at time `at` (scrubbing back): there q is the stations' whirl and the
/// disk's slopes (`body`).
pub fn body(live: &LiveRotor, at: Option<f64>) -> Body {
    let (row, end) = row_at(live, at);
    let n = live.system().n_dof();
    let q: Vec<f64> = match at {
        // about where gravity holds it, as the record's orbits and peak are: its sag, which may be thousands of
        // times its whirl, can't be drawn at the whirl's scale (#910)
        None => {
            let sim = &live.sim;
            let sag = live.sag_at(sim.omega, sim.omega == sim.target);
            sim.state[..n].iter().zip(&sag).map(|(q, s)| q - s).collect()
        }
        Some(_) => {
            let mut q = vec![0.0; n];
            for (i, c) in ["xA", "xD", "tx", "xB", "yA", "yD", "ty", "yB"].iter().enumerate() {
                q[i] = row[col(c)];
            }
            q
        }
    };
    let t = &live.record.t;
    let w = row[col("rpm")].abs() / RPM;
    let span = if w > 0.0 {
        (ORBIT_REVS * 2.0 * PI / w).min(2.0)
    } else {
        2.0
    };
    let begin = if end > 0 {
        t.partition_point(|s| *s < t[end - 1] - span)
    } else {
        0
    };
    let rows = &live.record.rows[begin..end];
    let trails = STATION_NAMES.map(|n| {
        let (x, y) = (col(&format!("x{n}")), col(&format!("y{n}")));
        rows.iter().map(|r| (r[x], r[y])).collect::<Vec<_>>()
    });
    let peak = trails.iter().flatten().map(|(x, y)| x.hypot(*y)).fold(0.0, f64::max);
    Body {
        q,
        phase: row[col("phase")],
        trails,
        peak,
        rpm: row[col("rpm")],
    }
}

/// A drag on the screen as a displacement in the disk's plane (x + iy): `ex` and `ey` are where the view draws
/// the plane's x and y axes (screen units each); seen edge on, no push (`in_plane`).
pub fn in_plane(drag: (f64, f64), ex: (f64, f64), ey: (f64, f64)) -> c64 {
    let det = ex.0 * ey.1 - ey.0 * ex.1;
    if det.abs() < 1e-6 {
        return c64::new(0.0, 0.0);
    }
    c64::new(
        (drag.0 * ey.1 - ey.0 * drag.1) / det,
        (ex.0 * drag.1 - drag.0 * ex.1) / det,
    )
}

/// The push (N, x + iy) of a drag on the disk (display units, x + iy in its plane): the force that would hold it
/// HAND_REACH off for each SWING of drag, against the shaft and bearings' stiffness at the disk (`hand_force`).
pub fn hand_force(system: &RotorSystem, drag: c64) -> c64 {
    let k = system.stiffness(0.0);
    let compliance = k.partial_piv_lu().inverse()[(XD, XD)];
    let k = if compliance > 0.0 && compliance.is_finite() {
        1.0 / compliance
    } else {
        0.0
    };
    drag * (k * HAND_REACH / SWING)
}

/// Each force on the disk: its name, symbol and color (`SYMBOLS`).
pub const SYMBOLS: [(&str, &str, &str); 7] = [
    ("unbalance", "UΩ²", "force"),
    ("shaft", "shaft", "structure"),
    ("cross", "cross", "energy.added"), // cross-coupled: at right angles to the whirl, feeding it
    ("damping", "damping", "energy.dissipated"),
    ("rub", "ring", "energy.friction"),
    ("gravity", "mg", "energy.potential"),
    ("hand", "hand", "muted"),
];

/// True if anything pushes the disk at right angles to its whirl: internal damping or a seal's cross-coupling.
pub fn cross_coupled(system: &RotorSystem) -> bool {
    system.internal_damping != 0.0 || system.seal.is_some_and(|s| s.kxy != 0.0 || s.swirl * s.c != 0.0)
}

/// The largest disk whirl in the record's last `seconds` (m).
pub fn recent_whirl(live: &LiveRotor, seconds: f64) -> f64 {
    let (x, y) = (col("xD"), col("yD"));
    live.record.rows[live.record.window_start(seconds)..]
        .iter()
        .map(|r| r[x].hypot(r[y]))
        .fold(0.0, f64::max)
}

/// The disk cut free, seen end on along the spin axis (x right, y up, turning counterclockwise): its forces at
/// its center, a dot at the heavy spot (unless `hidden`, for balancing blind), its mark turning, and the bearings' axis where it is from the disk's
/// center (the whirl magnified so the largest of the last second is `AXIS_ROOM` off) (`free_body`). Now, or as
/// recorded at time `at`.
pub fn free_body(live: &LiveRotor, scale: Option<&mut ArrowScale>, at: Option<f64>, hidden: bool) -> FreeBody {
    let s = live.system();
    let (row, _) = row_at(live, at);
    let vec = |f: &str| (row[col(&format!("{f}_x"))], row[col(&format!("{f}_y"))]);
    let c = s.damping(0.0);
    let damps = (0..c.ncols()).any(|j| c[(XD, j)] != 0.0) || s.internal_damping != 0.0;
    let arrows: Vec<Arrow> = SYMBOLS
        .iter()
        .filter(|(name, _, _)| match *name {
            "damping" => damps,
            "cross" => cross_coupled(s),
            "rub" => s.stator.is_some(),
            "gravity" => s.gravity != 0.0,
            "hand" => live.held() || vec("hand") != (0.0, 0.0),
            _ => true,
        })
        .map(|(name, symbol, role)| force(name, symbol, vec(name), (0.0, 0.0), role))
        .collect();
    let net = force("net", "ma", vec("net"), (0.0, 0.0), "strong");
    let largest = arrows.iter().map(|a| a.value).fold(0.0, f64::max);
    let k = match scale {
        Some(sc) => sc.update(live.t(), largest),
        None if largest > 0.0 => 0.8 / largest,
        None => 0.0,
    };
    let mark = row[col("phase")];
    let u = s.mass_unbalance();
    let heavy = mark + u.im.atan2(u.re);
    let d = (row[col("xD")], row[col("yD")]);
    let whirl = recent_whirl(live, 1.0);
    let off = if whirl > 0.0 {
        (-d.0 * AXIS_ROOM / whirl, -d.1 * AXIS_ROOM / whirl)
    } else {
        (0.0, 0.0)
    };
    let mut circles = vec![[0.0, 0.0, DISK_R]];
    if u != c64::new(0.0, 0.0) && !hidden {
        circles.push([0.8 * DISK_R * heavy.cos(), 0.8 * DISK_R * heavy.sin(), 0.05]);
    }
    let outline = Outline {
        lines: vec![[0.0, 0.0, DISK_R * mark.cos(), DISK_R * mark.sin()]],
        circles,
        pins: vec![off],
        ..Outline::default()
    };
    FreeBody {
        arrows,
        net,
        scale: k,
        outline: Some(outline),
        ..FreeBody::default()
    }
}

/// The disk's whirl (µm) and the speed against time, and the changes' marks (`StripView`).
#[derive(Clone, Debug, PartialEq)]
pub struct StripView {
    pub t: Vec<f64>,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub rpm: Vec<f64>,
    pub edits: Vec<f64>,
}

pub fn strip(live: &LiveRotor, seconds: f64) -> StripView {
    let start = live.record.window_start(seconds);
    let rows = &live.record.rows[start..];
    let pick = |c: usize, k: f64| rows.iter().map(|r| r[c] * k).collect();
    StripView {
        t: live.record.t[start..].to_vec(),
        x: pick(col("xD"), 1e6),
        y: pick(col("yD"), 1e6),
        rpm: pick(col("rpm"), 1.0),
        edits: live.edits.clone(),
    }
}

// ----------------------------------------------------------------- the page's own
/// Revolutions a balancing run's reading is the mean of.
pub const MEASURE_REVS: usize = 10;
/// A reading's speed must hold within this share.
pub const STEADY: f64 = 0.005;
pub const ELEMENTS: [&str; 4] = ["Disk", "Shaft", "Bearing A", "Bearing B"];
/// The whirl modes the Campbell diagram follows: an off-center disk's tilting pair is its 7th and 8th.
pub const BRANCHES: usize = 10;
/// A crossing more damped than this isn't a critical: the unbalance raises no peak there.
pub const CRITICAL_ZETA: f64 = 0.25;

pub const TIP_MASS: &str =
    "<p>The disk's mass m. Changed as it runs, its momentum is kept: heavier, its whirl slows at once.</p>";
pub const TIP_POSITION: &str = "<p>Where the disk sits, as a share of the span a/L: 0.5 is midspan, where it \
     whirls without tilting; off center it tilts as it whirls, and the spin's gyroscopic moment shows; past 1 it \
     overhangs bearing B.</p>";
pub const TIP_UNBALANCE: &str = "<p>The disk's mass unbalance U = m e: its mass times how far its center of mass \
     sits off the shaft's axis (g·mm). It pulls the disk round with the shaft, a force UΩ² turning with it.</p>";
pub const TIP_DIAMETER: &str = "<p>The shaft's diameter d. Its bending stiffness goes as d⁴: twice as thick is \
     sixteen times as stiff.</p>";
pub const TIP_LENGTH: &str = "<p>The span L between the bearings. The shaft's stiffness at midspan goes as 1/L³.</p>";
pub const TIP_KX: &str = "<p>The support's stiffness sideways (x). Unequal to its stiffness up and down, the \
     critical speed splits in two.</p>";
pub const TIP_KY: &str = "<p>The support's stiffness up and down (y).</p>";
pub const TIP_C: &str =
    "<p>The support's damping, both ways: it damps the journal, and through the shaft the disk.</p>";

/// What the rotor rings at, at rest (Hz): its first `count` lightly damped natural frequencies, the forward and
/// backward whirls' one (`rest_hz`).
pub fn rest_hz(system: &RotorSystem, count: usize) -> Result<Vec<f64>> {
    let m = whirl_modes(system, 0.0)?;
    let mut out: Vec<f64> = Vec::new();
    for (&f, &z) in m.freq_hz.iter().zip(&m.zeta) {
        if z < CRITICAL_ZETA && out.iter().all(|g| (f - g).abs() > 1e-3 * f) {
            out.push(f);
        }
    }
    out.truncate(count);
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn b(
    label: &'static str,
    unit: &'static str,
    value: f64,
    scale: f64,
    low: f64,
    high: f64,
    decimals: usize,
    tip: &'static str,
) -> Box {
    Box {
        label,
        unit,
        value,
        scale,
        low,
        high,
        decimals,
        tip,
    }
}

/// The picked part's boxes: the disk's m, a/L and U (not when `hidden`: balancing blind); the shaft's d and L; a
/// bearing's k_x, k_y and c (`element_boxes`).
pub fn element_boxes(system: &RotorSystem, element: usize, hidden: bool) -> Vec<Box> {
    match element {
        0 => {
            let mut disk = vec![
                b("Mass m:", " kg", system.disc_mass, 1.0, 0.05, 100.0, 2, TIP_MASS),
                b("Position a/L:", "", system.position, 1.0, -0.6, 1.6, 2, TIP_POSITION),
                b(
                    "Unbalance U:",
                    " g·mm",
                    system.unbalance * 1e6,
                    1e-6,
                    0.0,
                    1e4,
                    1,
                    TIP_UNBALANCE,
                ),
            ];
            if hidden {
                disk.truncate(2);
            }
            disk
        }
        1 => vec![
            b(
                "Diameter d:",
                " mm",
                system.diameter * 1e3,
                1e-3,
                2.0,
                200.0,
                1,
                TIP_DIAMETER,
            ),
            b("Span L:", " m", system.length, 1.0, 0.1, 5.0, 2, TIP_LENGTH),
        ],
        _ => {
            let br = if element == 2 {
                system.bearing_a
            } else {
                system.bearing_b
            };
            vec![
                b("Stiffness kₓ:", " kN/m", br.kx / 1e3, 1e3, 0.1, 1e6, 1, TIP_KX),
                b("Stiffness k_y:", " kN/m", br.ky / 1e3, 1e3, 0.1, 1e6, 1, TIP_KY),
                b("Damping c:", " N·s/m", br.cx, 1.0, 0.0, 1e5, 1, TIP_C),
            ]
        }
    }
}

/// `system` with the picked part's box `which` set to `shown` (in the box's units) (`edited`).
pub fn edited(system: &RotorSystem, element: usize, which: usize, shown: f64) -> RotorSystem {
    let value = shown * element_boxes(system, element, false)[which].scale;
    let mut s = system.clone();
    match (element, which) {
        (0, 0) => s.disc_mass = value,
        (0, 1) => s.position = value,
        (0, _) => s.unbalance = value,
        (1, 0) => s.diameter = value,
        (1, _) => s.length = value,
        _ => {
            let br = if element == 2 {
                &mut s.bearing_a
            } else {
                &mut s.bearing_b
            };
            match which {
                0 => br.kx = value,
                1 => br.ky = value,
                _ => {
                    br.cx = value;
                    br.cy = value;
                }
            }
        }
    }
    s
}

/// NumPy's `linspace(a, b, n)`.
fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let step = (b - a) / (n - 1) as f64;
    (0..n)
        .map(|i| if i == n - 1 { b } else { i as f64 * step + a })
        .collect()
}

/// One sweep's 1X at the picked station and probe: the speeds (rpm), the vectors (m: the probe reads Re(V e^{iφ}))
/// and whether its rotor has since been changed (`Trace`).
#[derive(Clone, Debug, PartialEq)]
pub struct Trace {
    pub rpm: Vec<f64>,
    pub vector: Vec<c64>,
    pub stale: bool,
}

/// The Bode and polar plots (`ResponseView`): the run's traces and, asked for, the steady 1X and the criticals.
#[derive(Clone, Debug, PartialEq)]
pub struct ResponseView {
    pub traces: Vec<Trace>,
    /// Empty unless asked for.
    pub theory_rpm: Vec<f64>,
    pub theory: Vec<c64>,
    /// rpm, forward whirl's (asked for).
    pub criticals: Vec<f64>,
    pub station: &'static str,
    pub direction: String,
}

impl ResponseView {
    /// µm.
    pub fn amplitude(v: &[c64]) -> Vec<f64> {
        v.iter().map(|c| c.norm() * 1e6).collect()
    }

    /// Degrees, a lead (the solvers' convention: a lag is negative).
    pub fn phase(v: &[c64]) -> Vec<f64> {
        phase_degrees(v, None)
    }
}

/// The 1X at `station` (0..3: A, the disk, midspan, B) read by the probe in `direction` (`response`).
pub fn response(
    live: &LiveRotor,
    station: usize,
    direction: &str,
    top_rpm: f64,
    show_theory: bool,
) -> Result<ResponseView> {
    let traces = live
        .sweeps
        .iter()
        .filter(|s| !s.sweep.is_empty())
        .map(|s| {
            let (w, v, _) = s.sweep.trace(station, direction, 1);
            Trace {
                rpm: w.iter().map(|w| w * RPM).collect(),
                vector: v,
                stale: s.stale,
            }
        })
        .collect();
    let (mut rpm, mut theory, mut crit) = (Vec::new(), Vec::new(), Vec::new());
    if show_theory {
        rpm = linspace(top_rpm / 200.0, top_rpm, 200);
        let omegas: Vec<f64> = rpm.iter().map(|r| r / RPM).collect();
        let at: Vec<(c64, c64)> = steady_vectors(live.system(), &omegas)?
            .iter()
            .map(|v| v[station])
            .collect();
        theory = probe(&at, direction);
        crit = criticals(live.system(), top_rpm)?;
    }
    Ok(ResponseView {
        traces,
        theory_rpm: rpm,
        theory,
        criticals: crit,
        station: STATIONS[station],
        direction: direction.into(),
    })
}

/// The critical speeds (rpm) where the unbalance, turning forward, drives a lightly damped mode: a forward whirl
/// or a straight-line one, never a backward one (`criticals`).
pub fn criticals(system: &RotorSystem, top_rpm: f64) -> Result<Vec<f64>> {
    let found = whirl_branches(system, top_rpm / RPM, 81, BRANCHES)?.criticals;
    Ok(forward_criticals(&found))
}

fn forward_criticals(found: &[(f64, f64, f64)]) -> Vec<f64> {
    found
        .iter()
        .filter(|(_, whirl, zeta)| *whirl > -0.5 && *zeta < CRITICAL_ZETA)
        .map(|(w, _, _)| w * RPM)
        .collect()
}

/// The Campbell diagram built by tapping (`CampbellView`): the rings' points; asked for, the branches (each
/// speed's, NaN where a mode is damped past `CRITICAL_ZETA`, which a tap rings at nothing) and the criticals.
#[derive(Clone, Debug, PartialEq)]
pub struct CampbellView {
    pub rpm: Vec<f64>,
    /// Hz, ≥ 0.
    pub hz: Vec<f64>,
    pub forward: Vec<bool>,
    /// Their share of their ring's largest (0..1].
    pub size: Vec<f64>,
    pub top_rpm: f64,
    pub branches_rpm: Vec<f64>,
    /// [speed][mode].
    pub branches_hz: Vec<Vec<f64>>,
    pub branches_forward: Vec<Vec<bool>>,
    pub criticals: Vec<f64>,
}

/// The rings' points and the 1X line; asked for, the branches and the criticals (`campbell`).
pub fn campbell(live: &LiveRotor, top_rpm: f64, show_theory: bool) -> Result<CampbellView> {
    let pts = &live.rings;
    let mut view = CampbellView {
        rpm: pts.iter().map(|p| p.rpm).collect(),
        hz: pts.iter().map(|p| p.hz.abs()).collect(),
        forward: pts.iter().map(|p| p.hz > 0.0).collect(),
        size: pts.iter().map(|p| p.size).collect(),
        top_rpm,
        branches_rpm: Vec::new(),
        branches_hz: Vec::new(),
        branches_forward: Vec::new(),
        criticals: Vec::new(),
    };
    if show_theory {
        let c = whirl_branches(live.system(), top_rpm / RPM, 81, BRANCHES)?;
        view.criticals = forward_criticals(&c.criticals);
        view.branches_hz = c
            .freq_hz
            .iter()
            .zip(&c.zeta)
            .map(|(f, z)| {
                f.iter()
                    .zip(z)
                    .map(|(f, z)| if *z < CRITICAL_ZETA { *f } else { f64::NAN })
                    .collect()
            })
            .collect();
        view.branches_forward = c.whirl.iter().map(|w| w.iter().map(|w| *w >= 0.0).collect()).collect();
        view.branches_rpm = c.omega.iter().map(|w| w * RPM).collect();
    }
    Ok(view)
}

/// A reading (`BalanceRun`): the weights in each plane then (kg·m from the mark), the speed, and the 1X at each
/// probe.
#[derive(Clone, Debug, PartialEq)]
pub struct BalanceRun {
    pub weights: Vec<c64>,
    pub rpm: f64,
    pub readings: Vec<c64>,
}

/// The balancing runs on one rotor (`BalanceLog`): `planes` (None, the disk's own; or planes along the shaft at z,
/// m) and the probes read (station, direction). Each `measure` reads the probes as the mean of the last
/// `MEASURE_REVS` revolutions, the weights as they are then.
#[derive(Clone, Debug, PartialEq)]
pub struct BalanceLog {
    pub planes: Vec<Option<f64>>,
    pub probes: Vec<(usize, String)>,
    pub runs: Vec<BalanceRun>,
}

impl Default for BalanceLog {
    fn default() -> Self {
        Self {
            planes: vec![None],
            probes: vec![(1, "x".into())],
            runs: Vec::new(),
        }
    }
}

impl BalanceLog {
    /// What's in each plane now: on the disk, its weights; elsewhere, the plane weights at that z.
    pub fn weights(&self, system: &RotorSystem) -> Vec<c64> {
        self.planes
            .iter()
            .map(|z| match z {
                None => system.weights.iter().sum(),
                Some(z) => system
                    .plane_weights
                    .iter()
                    .filter(|p| (p.z - z).abs() < 1e-9)
                    .map(|p| p.weight)
                    .sum(),
            })
            .collect()
    }

    /// A reading now, if the last `MEASURE_REVS` revolutions held the speed (None if not).
    pub fn measure(&mut self, live: &LiveRotor) -> Option<BalanceRun> {
        let sweep = &live.sweeps.last()?.sweep;
        let n = sweep.len();
        if n < MEASURE_REVS {
            return None;
        }
        let w = &sweep.speed[n - MEASURE_REVS..];
        let mean = w.iter().sum::<f64>() / MEASURE_REVS as f64;
        let ptp = w.iter().copied().fold(f64::NEG_INFINITY, f64::max) - w.iter().copied().fold(f64::INFINITY, f64::min);
        if ptp > STEADY * mean || mean <= 0.0 {
            return None;
        }
        let revs = &sweep.vectors[n - MEASURE_REVS..];
        let readings = self
            .probes
            .iter()
            .map(|(st, d)| {
                let at: Vec<(c64, c64)> = revs.iter().map(|v| (v[*st][0], v[*st][1])).collect();
                probe(&at, d).iter().sum::<c64>() / MEASURE_REVS as f64
            })
            .collect();
        let run = BalanceRun {
            weights: self.weights(live.system()),
            rpm: mean * RPM,
            readings,
        };
        self.runs.push(run.clone());
        Some(run)
    }

    /// α (probes × planes), by least squares from every run's change in reading against its change in weight
    /// from the first; None until the runs tell the planes apart.
    pub fn influence(&self) -> Option<Mat<c64>> {
        let planes = self.planes.len();
        if self.runs.len() < planes + 1 {
            return None;
        }
        let first = &self.runs[0];
        let rest = &self.runs[1..];
        let dw = Mat::<c64>::from_fn(rest.len(), planes, |i, j| rest[i].weights[j] - first.weights[j]);
        let probes = first.readings.len();
        let dv = Mat::<c64>::from_fn(rest.len(), probes, |i, j| rest[i].readings[j] - first.readings[j]);
        // NumPy's matrix_rank: singular values above the largest times max(m, n) times ε.
        let s = dw.singular_values().ok()?;
        let top = s.iter().copied().fold(0.0, f64::max);
        let rank = s
            .iter()
            .filter(|&&v| v > top * rest.len().max(planes) as f64 * f64::EPSILON)
            .count();
        if rank < planes {
            return None;
        }
        let alpha_t = dw.qr().solve_lstsq(&dv); // dv = dw αᵀ
        Some(alpha_t.transpose().to_owned())
    }

    /// The weights (kg·m) each plane needs beyond what it had as found to cancel the as-found readings: the trial
    /// weights come off, these go on.
    pub fn correction(&self) -> Option<Vec<c64>> {
        let alpha = self.influence()?;
        corrections(&self.runs[0].readings, &alpha, c64::new(0.0, 0.0)).ok()
    }
}

/// A row of the balancing log as it reads (`BalanceRow`).
#[derive(Clone, Debug, PartialEq)]
pub struct BalanceRow {
    pub label: String,
    pub weights: String,
    pub rpm: String,
    pub readings: String,
}

/// The Balancing tab (`BalancingView`): the log's rows, the influence (or what to do next), the correction and its
/// weights, to stick on.
#[derive(Clone, Debug, PartialEq)]
pub struct BalancingView {
    pub rows: Vec<BalanceRow>,
    pub influence: String,
    pub correction: String,
    pub add: Option<Vec<c64>>,
}

fn weight_text(w: c64) -> String {
    if w == c64::new(0.0, 0.0) {
        return "none".into();
    }
    format!(
        "{} g·mm at {}°",
        number(w.norm() * 1e6, 3),
        number(w.im.atan2(w.re).to_degrees().rem_euclid(360.0), 3)
    )
}

fn reading_text(v: c64) -> String {
    format!(
        "{} µm at {}°",
        number(v.norm() * 1e6, 3),
        number(v.im.atan2(v.re).to_degrees(), 3)
    )
}

fn joined(items: impl Iterator<Item = String>) -> String {
    items.collect::<Vec<_>>().join("; ")
}

pub fn balancing(log: &BalanceLog) -> BalancingView {
    let rows = log
        .runs
        .iter()
        .enumerate()
        .map(|(i, r)| BalanceRow {
            label: if i == 0 {
                "As found".into()
            } else {
                format!("Run {}", i + 1)
            },
            weights: joined(r.weights.iter().map(|w| weight_text(*w))),
            rpm: format!("{} rpm", number(r.rpm, 3)),
            readings: joined(r.readings.iter().map(|v| reading_text(*v))),
        })
        .collect();
    let Some(alpha) = log.influence() else {
        let need = log.planes.len() + 1 - log.runs.len();
        let hint = if log.runs.is_empty() {
            "Read it as found, at a steady speed.".to_string()
        } else {
            format!(
                "Stick on a trial weight and read it again ({need} more run{}).",
                if need > 1 { "s" } else { "" }
            )
        };
        return BalancingView {
            rows,
            influence: hint,
            correction: String::new(),
            add: None,
        };
    };
    let add = log.correction().expect("an influence gives a correction");
    let infl = joined(
        (0..alpha.nrows())
            .flat_map(|i| (0..alpha.ncols()).map(move |j| (i, j)))
            .map(|(i, j)| {
                let a = alpha[(i, j)];
                format!(
                    "{} µm per g·mm at {}°",
                    number(a.norm(), 3),
                    number(a.im.atan2(a.re).to_degrees(), 3)
                )
            }),
    );
    let corr = format!(
        "Take the trial weights off and put on {}.",
        joined(add.iter().map(|w| weight_text(*w)))
    );
    BalancingView {
        rows,
        influence: format!("Influence: {infl}."),
        correction: corr,
        add: Some(add),
    }
}

/// `system` balanced: each of the log's planes with what it had as found and the correction `add`, the trial
/// weights taken off (`corrected`).
pub fn corrected(system: &RotorSystem, log: &BalanceLog, add: &[c64]) -> RotorSystem {
    let found = &log.runs[0].weights;
    let mut weights: Vec<c64> = if log.planes.contains(&None) {
        Vec::new()
    } else {
        system.weights.clone()
    };
    let mut planes: Vec<PlaneWeight> = system
        .plane_weights
        .iter()
        .filter(|p| log.planes.iter().all(|z| z.is_none_or(|z| (p.z - z).abs() > 1e-9)))
        .copied()
        .collect();
    for ((z, w0), w) in log.planes.iter().zip(found).zip(add) {
        match z {
            None => weights.push(w0 + w),
            Some(z) => planes.push(PlaneWeight {
                z: *z,
                weight: w0 + w,
                disc: false,
            }),
        }
    }
    RotorSystem {
        weights: weights.into_iter().filter(|w| *w != c64::new(0.0, 0.0)).collect(),
        plane_weights: planes,
        ..system.clone()
    }
}

/// A balancing log for `planes` planes: one, the disk's, read at the disk; two, planes along the shaft at
/// `TWO_PLANES` of the span, read at the bearings (the page's `_new_log`).
pub fn new_log(planes: usize, system: &RotorSystem) -> BalanceLog {
    if planes == 1 {
        return BalanceLog::default();
    }
    BalanceLog {
        planes: TWO_PLANES.iter().map(|z| Some(z * system.length)).collect(),
        probes: vec![(0, "x".into()), (3, "x".into())],
        runs: Vec::new(),
    }
}

/// What each of the log's planes held as found: the first run's weights, or what's there now.
pub fn found(log: &BalanceLog, system: &RotorSystem) -> Vec<c64> {
    log.runs
        .first()
        .map_or_else(|| log.weights(system), |r| r.weights.clone())
}

/// The trial weight `w` (kg·m) in plane `plane`, every other plane's trial weight off (the page's
/// `stick_weight`).
pub fn stuck(system: &RotorSystem, log: &BalanceLog, plane: usize, w: c64) -> RotorSystem {
    let add: Vec<c64> = (0..log.planes.len())
        .map(|i| if i == plane { w } else { c64::new(0.0, 0.0) })
        .collect();
    with_planes(system, log, &found(log, system), &add)
}

/// The rotor with each of the log's planes holding what it held as found and `add`, an empty plane left out (the
/// page's `_with_planes`).
pub fn with_planes(system: &RotorSystem, log: &BalanceLog, found: &[c64], add: &[c64]) -> RotorSystem {
    let zero = c64::new(0.0, 0.0);
    let mut weights: Vec<c64> = if log.planes.contains(&None) {
        Vec::new()
    } else {
        system.weights.clone()
    };
    let mut planes: Vec<PlaneWeight> = system
        .plane_weights
        .iter()
        .filter(|p| log.planes.iter().all(|z| z.is_none_or(|z| (p.z - z).abs() > 1e-9)))
        .copied()
        .collect();
    for ((z, w0), w) in log.planes.iter().zip(found).zip(add) {
        if w0 + w == zero {
            continue;
        }
        match z {
            None => weights.push(w0 + w),
            Some(z) => planes.push(PlaneWeight {
                z: *z,
                weight: w0 + w,
                disc: false,
            }),
        }
    }
    RotorSystem {
        weights,
        plane_weights: planes,
        ..system.clone()
    }
}

/// The speed (and where it's heading), and the disk's whirl: its size and how far the high spot lags the heavy
/// spot (not when the heavy spot is `hidden`, balancing blind) (`readout`).
pub fn readout(live: &LiveRotor, hidden: bool) -> String {
    let mut first = format!("The rotor turns at {} rpm", number(live.rpm(), 4));
    if (live.set_rpm() - live.rpm()).abs() > 0.5 {
        first += &format!(", heading for {}", number(live.set_rpm(), 4));
    }
    first += ".";
    let mut parts = vec![first];
    let sweep = &live.sweeps.last().expect("a sweep from the start").sweep;
    let u = live.system().mass_unbalance();
    if !sweep.is_empty() && live.rpm() > 0.0 {
        let v = sweep.vectors[sweep.len() - 1][1]; // the disk's (x, y)
        let forward = (v[0] + c64::new(0.0, 1.0) * v[1]) * 0.5;
        let size = fmt(probe(&[(v[0], v[1])], "orbit")[0].norm(), "m");
        let mut text = format!("The disk whirls {size}");
        let zero = c64::new(0.0, 0.0);
        if u != zero && forward != zero && !hidden {
            let lag = (u.im.atan2(u.re) - forward.im.atan2(forward.re))
                .to_degrees()
                .rem_euclid(360.0);
            text += &format!(", its high spot {}° behind the heavy spot", number(lag, 3));
        }
        parts.push(text + ".");
    }
    parts.join(" ")
}
