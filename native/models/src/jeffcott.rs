//! What Rotor stability shares with the Jeffcott rotor page, `view_models/jeffcott.py`'s: the picked part's `Box`,
//! the body the 3D view draws (`body`), a drag on the disk as a push (`in_plane`, `hand_force`), the disk cut free
//! (`free_body`) and the strip (`strip`). The Jeffcott page's own panels (the Bode and polar plots, the Campbell
//! diagram, balancing) come with its port.

use std::f64::consts::PI;

use faer::c64;

use crate::free_body::{Arrow, ArrowScale, FreeBody, Outline, force};
use crate::live_rotor::{LiveRotor, STATION_NAMES, col};
use crate::rotor_simulator::RPM;
use crate::rotor_system::{N_DOF, RotorSystem, XD, solve_real};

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
    pub q: [f64; N_DOF],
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
    let q: [f64; N_DOF] = match at {
        None => std::array::from_fn(|i| live.sim.state[i]),
        Some(_) => ["xA", "xD", "tx", "xB", "yA", "yD", "ty", "yB"].map(|c| row[col(c)]),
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
    let mut unit = vec![0.0; N_DOF];
    unit[XD] = 1.0;
    let compliance = solve_real(&k, &unit)[XD];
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
/// its center, a dot at the heavy spot, its mark turning, and the bearings' axis where it is from the disk's
/// center (the whirl magnified so the largest of the last second is `AXIS_ROOM` off) (`free_body`). Now, or as
/// recorded at time `at`.
pub fn free_body(live: &LiveRotor, scale: Option<&mut ArrowScale>, at: Option<f64>) -> FreeBody {
    let s = live.system();
    let (row, _) = row_at(live, at);
    let vec = |f: &str| (row[col(&format!("{f}_x"))], row[col(&format!("{f}_y"))]);
    let damps = (0..N_DOF).any(|j| s.damping(0.0)[(XD, j)] != 0.0) || s.internal_damping != 0.0;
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
    if u != c64::new(0.0, 0.0) {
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
