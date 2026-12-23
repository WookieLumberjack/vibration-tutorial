//! Rigid body on mounts' views: `view_models/mounts.py`'s panels, which this mirrors (its docstring has them). The
//! modes table (`modes_view`), the Frequencies tab built from landed points (`Point`, `frequencies_view`), the
//! Elastic center tab (`centre_view`), the Floor force tab built from each turn's peaks (`force_view`), the drawing's
//! magnification, the forces on the box in 3D (`free_body`) and the texts (`readout`, `focus_note`).
//!
//! Working on it: each mirrors its Python, texts included; `tests/mounts_views.rs` holds them to
//! `tests/golden/mounts_views.json`.

use faer::c64;

use crate::Result;
use crate::free_body::ArrowScale;
use crate::live_mounts::LiveMounts;
use crate::mounts_trials::{Against, MountsTrial, ORDER};
use crate::plot::Curve;
use crate::rigid_mounts::{Excitation, TWO_PI, plane_centres, spectrum, spinning_modes, sweep};
use crate::text::{fmt, number};
use crate::transient::linspace;

pub const CURVE_POINTS: usize = 61;
pub const PEAK_SECONDS: f64 = 2.0; // the drawing's magnification fits the largest motion this recent
pub const SWING: f64 = 0.05; // m: the largest recent motion of a corner, as drawn
pub const MAX_MAGNIFICATION: f64 = 1e5;
pub const ROUND_OFF: f64 = 1e-9; // a sum of forces or moments this small beside its terms is 0

fn empty() -> Curve {
    Curve::new(Vec::new(), Vec::new())
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Under the mounts' boxes: the tilt that would decouple sway and roll.
pub fn focus_note(t: &MountsTrial) -> String {
    if t.drop <= 0.0 {
        return "Level with the center of mass (or above): no tilt is needed to decouple sway and roll.".into();
    }
    let beta = t.focus_tilt();
    if !beta.is_finite() {
        return "No tilt decouples sway and roll: the mounts are too far below, or too stiff across.".into();
    }
    format!("Tilting them {}° would decouple sway and roll.", number(beta, 4))
}

// ------------------------------------------------------------------ the modes table

/// The six modes at a speed: frequencies (Hz, ascending), each one's kinetic energy's shares (rows the coordinates,
/// columns the modes), each one's modal force over the largest, their names, and a note on the spin.
#[derive(Clone)]
pub struct ModesView {
    pub frequencies: Vec<f64>,
    pub energy: vib_kernels::linalg::Mat,
    pub driven: [f64; 6],
    pub names: Vec<String>,
    pub note: String,
}

/// The six modes at the disc's speed `rpm` (`modes_view`).
pub fn modes_view(t: &MountsTrial, rpm: f64) -> Result<ModesView> {
    let d = t.drive();
    let m = spinning_modes(&t.layout(), &d, rpm)?;
    let load = d.load(Some(rpm.max(1e-9)));
    let force: [f64; 6] = std::array::from_fn(|j| {
        let st = &m.states[j];
        (0..6).map(|i| st[i].conj() * load[i]).sum::<c64>().norm()
    });
    let top = force.iter().fold(0.0f64, |a, b| a.max(*b));
    let driven = if top > 0.0 { force.map(|f| f / top) } else { force };
    let names = (0..6).map(|i| m.name(i)).collect();
    let note = if t.spin_inertia > 0.0 && rpm > 0.0 {
        format!(
            "At {} rpm the disc's spin couples pitch and yaw: those modes whirl, and their frequencies move apart as \
             it speeds up.",
            number(rpm, 6)
        )
    } else if t.spin_inertia > 0.0 {
        "The disc stands still: its spin couples nothing.".into()
    } else {
        String::new()
    };
    Ok(ModesView {
        frequencies: m.frequencies,
        energy: m.energy,
        driven,
        names,
        note,
    })
}

// ------------------------------------------------------------------ the Frequencies tab

/// A landed set of frequencies: at `x` (the quantity's display value), each mode's frequency and main coordinate,
/// on the system `key` (the state but for that quantity).
#[derive(Clone, Debug, PartialEq)]
pub struct Point {
    pub x: f64,
    pub frequencies: [f64; 6],
    pub dominant: [usize; 6],
    pub key: (Against, Vec<u64>),
}

/// The six frequencies now, as a point to land (`point`).
pub fn point(t: &MountsTrial) -> Result<Point> {
    let m = spinning_modes(&t.layout(), &t.drive(), t.rpm)?;
    let dominant = std::array::from_fn(|i| {
        let mut best = 0;
        for c in 0..6 {
            if m.energy.at(c, i) > m.energy.at(best, i) {
                best = c;
            }
        }
        best
    });
    Ok(Point {
        x: t.value(),
        frequencies: std::array::from_fn(|i| m.frequencies[i]),
        dominant,
        key: t.key(),
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrequenciesView {
    pub by_coordinate: Vec<Curve>, // the points now, a marker per main coordinate (x, y, z, roll, pitch, yaw)
    pub earlier: Curve,            // points from before another change, faded
    pub curves: Curve,             // the six frequencies swept (NaN between them), or empty
    pub load_line: Curve,          // against the speed: where the load turns at the frequency, or empty
    pub now: f64,
    pub focus: f64, // the focal tilt, against the tilt (NaN: none to show)
    pub x_range: (f64, f64),
    pub y_top: f64,
    pub label: String,
    pub note: String,
}

/// The Frequencies tab (`frequencies_view`).
pub fn frequencies_view(t: &MountsTrial, points: &[Point], curves: bool) -> Result<FrequenciesView> {
    let (scale, unit, (lo0, hi0)) = t.against.axis();
    let now = t.value();
    let k = t.key();
    let mine: Vec<&Point> = points.iter().filter(|p| p.key == k).collect();
    let rest: Vec<&Point> = points.iter().filter(|p| p.key != k && p.key.0 == t.against).collect();
    let by = (0..6)
        .map(|c| {
            let (mut at, mut fs) = (Vec::new(), Vec::new());
            for p in &mine {
                for (f, d) in p.frequencies.iter().zip(p.dominant) {
                    if d == c {
                        at.push(p.x);
                        fs.push(*f);
                    }
                }
            }
            Curve::new(at, fs)
        })
        .collect();
    let earlier = Curve::new(
        rest.iter().flat_map(|p| [p.x; 6]).collect(),
        rest.iter().flat_map(|p| p.frequencies).collect(),
    );
    let (lo, hi) = (lo0.min(now), hi0.max(now));
    let (lay, drive) = (t.layout(), t.drive());
    let mut top = spinning_modes(&lay, &drive, t.rpm)?.frequencies[5];
    for p in mine.iter().chain(&rest) {
        top = top.max(p.frequencies.iter().fold(f64::NEG_INFINITY, |a, b| a.max(*b)));
    }
    let mut swept = empty();
    let mut load = empty();
    let xs = linspace(lo, hi, CURVE_POINTS);
    if curves {
        let freqs: Vec<[f64; 6]> = match t.against.sweep() {
            None => xs
                .iter()
                .map(|x| spinning_modes(&lay, &drive, *x).map(|m| std::array::from_fn(|i| m.frequencies[i])))
                .collect::<Result<_>>()?,
            Some(sw) => {
                let values: Vec<f64> = xs
                    .iter()
                    .map(|x| {
                        if t.against == Against::Tilt {
                            x.to_radians()
                        } else {
                            x * scale
                        }
                    })
                    .collect();
                sweep(&lay, sw, &values)?.0
            }
        };
        for f in freqs.iter().flatten() {
            if !f.is_nan() {
                top = top.max(*f);
            }
        }
        let mut x = Vec::new();
        let mut y = Vec::new();
        for j in 0..6 {
            x.extend(&xs);
            x.push(f64::NAN);
            y.extend(freqs.iter().map(|f| f[j]));
            y.push(f64::NAN);
        }
        swept = Curve::new(x, y);
    }
    if t.against == Against::Speed {
        let per = if t.excitation == Excitation::Unbalance {
            1.0
        } else {
            f64::from(ORDER)
        };
        load = Curve::new(vec![lo, hi], vec![lo * per / 60.0, hi * per / 60.0]);
    }
    let focus = if t.against == Against::Tilt && t.drop > 0.0 {
        t.focus_tilt()
    } else {
        f64::NAN
    };
    let label = if unit.is_empty() {
        t.against.label().to_string()
    } else {
        format!("{} ({unit})", t.against.label())
    };
    let mut note = format!(
        "A point lands for each mode whenever {} changes: change it (the box, a grip) and watch where the frequencies \
         go. Each is colored by the coordinate with most of its mode's energy; where two come close, coupled modes \
         veer apart and trade characters, decoupled ones cross.",
        t.against.label().to_lowercase()
    );
    if t.against == Against::Speed {
        note += if t.excitation == Excitation::Unbalance {
            " The line is the load's own frequency: where it crosses a mode, the speed is a critical speed."
        } else {
            " The line is the torque's frequency, twice the speed's: where it crosses a mode, that mode is hit."
        };
    }
    if focus.is_finite() {
        note += &format!(" Dashed: the focal tilt, {}°.", number(focus, 4));
    }
    Ok(FrequenciesView {
        by_coordinate: by,
        earlier,
        curves: swept,
        load_line: load,
        now,
        focus,
        x_range: (lo, hi),
        y_top: 1.3 * top,
        label,
        note,
    })
}

// ------------------------------------------------------------------ the Elastic center tab

#[derive(Clone, Debug, PartialEq)]
pub struct Plane {
    pub box_: Curve,  // mm
    pub lines: Curve, // the mounts' lines of action
    pub mounts: Curve,
    pub centre: Curve, // the plane's elastic center (empty: none)
    pub reach: f64,    // mm, half the view
}

#[derive(Clone, Debug, PartialEq)]
pub struct CentreView {
    pub front: Plane, // the roll plane, y across, z up
    pub side: Plane,  // the pitch plane, x across
    pub note: String,
}

/// The Elastic center tab: the box from the front and from the side (`centre_view`).
pub fn centre_view(t: &MountsTrial) -> CentreView {
    let lay = t.layout();
    let b = lay.body;
    let mounts = lay.mounts();
    let (roll, (px, pz)) = plane_centres(&mounts);
    let mut planes = Vec::new();
    for (size, across, (cx, cz)) in [(b.width, 1, (0.0, roll)), (b.length, 0, (px, pz))] {
        let (half, top) = (500.0 * size, 500.0 * b.height);
        let box_ = Curve::new(vec![-half, half, half, -half, -half], vec![-top, -top, top, top, -top]);
        let (mut lx, mut lz, mut xs, mut zs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for m in &mounts {
            let (x0, z0) = (1000.0 * m.position[across], 1000.0 * m.position[2]);
            xs.push(x0);
            zs.push(z0);
            let (a, c) = (m.axis[across], m.axis[2]);
            lx.extend([x0 - 600.0 * a, x0 + 1200.0 * a, f64::NAN]);
            lz.extend([z0 - 600.0 * c, z0 + 1200.0 * c, f64::NAN]);
        }
        let centre = if cx.is_finite() && cz.is_finite() {
            Curve::point(1000.0 * cx, 1000.0 * cz)
        } else {
            empty()
        };
        let reach = half.max(top).max((1000.0 * lay.drop).abs() + 50.0) * 1.25;
        planes.push(Plane {
            box_,
            lines: Curve::new(lx, lz),
            mounts: Curve::new(xs, zs),
            centre,
            reach,
        });
    }
    let note = format!(
        "Front (above) and side (below). The roll plane's elastic center is at z = {} mm; the pitch plane's at x = \
         {}, z = {} mm, from the center of mass. Where a plane's is at the center of mass (the dot), its modes are \
         pure.",
        mm(roll),
        mm(px),
        mm(pz)
    );
    let side = planes.pop().expect("two planes");
    let front = planes.pop().expect("two planes");
    CentreView { front, side, note }
}

/// A length in mm to a tenth, as the Python's `number(round(1000 x, 1) + 0.0, 6)` (Python's `round` and Rust's
/// formatting both round the exact binary value, half to even).
fn mm(x: f64) -> String {
    if !x.is_finite() {
        return "none".into();
    }
    let tenth: f64 = format!("{:.1}", 1000.0 * x).parse().expect("a number");
    number(tenth + 0.0, 6)
}

// ------------------------------------------------------------------ the Floor force tab

#[derive(Clone, Debug, PartialEq)]
pub struct ForceView {
    pub mounts: Vec<Curve>, // each mount's turn peaks against the speed
    pub total: Curve,
    pub rigid: Curve,       // the unbalance's own force (a bolted-down machine's), or empty
    pub theory: Vec<Curve>, // the steady total and each mount's (empty unless asked for)
    pub modes: Curve,       // vertical lines where the load turns at a mode's frequency
    pub rpm_range: (f64, f64),
    pub y_range: (f64, f64), // log10
    pub note: String,
}

/// The Floor force tab (`force_view`): `peaks` a row a turn, the four mounts' largest force and the floor's total.
pub fn force_view(t: &MountsTrial, rpm: &[f64], peaks: &[[f64; 5]], theory: bool) -> Result<ForceView> {
    let d = t.drive();
    let rpm_max = rpm.iter().fold(f64::NEG_INFINITY, |a, b| a.max(*b));
    let top_rpm = (if rpm.is_empty() { 0.0 } else { rpm_max }).max(t.rpm).max(600.0) * 1.1;
    let xs = linspace(1.0, top_rpm, 300);
    let unbalance = t.excitation == Excitation::Unbalance;
    let pull = |r: f64| t.unbalance * (TWO_PI * r / 60.0).powi(2);
    let rigid = if unbalance {
        Curve::new(xs.clone(), xs.iter().map(|x| pull(*x)).collect())
    } else {
        empty()
    };
    let mut theories = Vec::new();
    let peak_max = peaks.iter().flatten().fold(f64::NEG_INFINITY, |a, b| a.max(*b));
    let mut largest = vec![if peaks.is_empty() { 0.0 } else { peak_max }];
    if theory {
        let sp = spectrum(&t.layout(), 0.0, &d, &xs);
        theories.push(Curve::new(xs.clone(), sp.total.clone()));
        for i in 0..4 {
            theories.push(Curve::new(xs.clone(), sp.mounts.iter().map(|m| m[i]).collect()));
        }
        largest.push(sp.mounts.iter().flatten().fold(f64::NEG_INFINITY, |a, b| a.max(*b)));
    }
    if unbalance && !peaks.is_empty() {
        let at = rpm_max.min(xs[xs.len() - 1]);
        let i = xs.partition_point(|x| *x < at); // np.searchsorted, side left
        largest.push(rigid.y[i]);
    }
    if unbalance && peaks.is_empty() {
        largest.push(pull(t.rpm));
    }
    if !unbalance {
        largest.push(t.torque / t.track.max(t.span));
    }
    let hi = largest.iter().fold(f64::NEG_INFINITY, |a, b| a.max(*b)).max(1e-3) * 3.0;
    let per = 60.0 / if unbalance { 1.0 } else { f64::from(ORDER) };
    let still = t.layout().modes()?.frequencies;
    let (mut mx, mut my) = (Vec::new(), Vec::new());
    for f in still {
        mx.extend([f * per, f * per, f64::NAN]);
        my.extend([hi * 1e-4, hi, f64::NAN]);
    }
    let mounts = (0..4)
        .map(|i| Curve::new(rpm.to_vec(), peaks.iter().map(|p| p[i].max(1e-12)).collect()))
        .collect();
    let total = Curve::new(rpm.to_vec(), peaks.iter().map(|p| p[4].max(1e-12)).collect());
    let what = if unbalance {
        "the unbalance's own force, which a bolted-down machine would pass straight on (dashed)"
    } else {
        "the torque, a couple: each mount carries its share though the four nearly cancel"
    };
    let note = format!(
        "Each whole turn's largest force on the floor, the four mounts' together (thick) and each one's, against the \
         speed, beside {what}. Run up or down to build it. Dotted: where the load turns at a mode's frequency (the \
         disc standing still)."
    );
    Ok(ForceView {
        mounts,
        total,
        rigid,
        theory: theories,
        modes: Curve::new(mx, my),
        rpm_range: (0.0, top_rpm),
        y_range: ((hi * 1e-4).log10(), hi.log10()),
        note,
    })
}

// ------------------------------------------------------------------ the free-body diagram

/// How much the drawing magnifies the motion: the largest swing of a corner in the last PEAK_SECONDS of the record
/// or now, drawn at SWING; at least 1, at most MAX_MAGNIFICATION (`magnification`).
pub fn magnification(live: &LiveMounts) -> f64 {
    let body = live.layout.body;
    let reach = 0.5 * norm(&[body.length, body.width, body.height]);
    let swing = |q: &[f64]| norm(&q[..3]) + reach * norm(&q[3..6]);
    let from = live.t - PEAK_SECONDS;
    let peak = live
        .record
        .t
        .iter()
        .zip(&live.record.rows)
        .filter(|(t, _)| **t >= from)
        .map(|(_, r)| swing(&r[..6]))
        .fold(swing(live.q()), f64::max);
    if peak > 0.0 {
        (SWING / peak).clamp(1.0, MAX_MAGNIFICATION)
    } else {
        1.0
    }
}

/// A force on the box: where it acts (m, from the center of mass, the box at rest), its vector (N), its label and
/// its color (a theme role's name).
#[derive(Clone, Debug, PartialEq)]
pub struct Force3 {
    pub name: String,
    pub label: String,
    pub at: [f64; 3],
    pub vector: [f64; 3],
    pub role: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FreeBody3 {
    pub forces: Vec<Force3>,
    pub net: Force3,    // their sum, m times the center of mass's acceleration, at the center of mass
    pub moment: String, // their moment about the center of mass, as text
    pub scale: f64,     // display meters a newton
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The forces on the box now: the mounts' (the floor's push back), the load, and their sum (`free_body`).
pub fn free_body(live: &LiveMounts, scale: Option<&mut ArrowScale>) -> FreeBody3 {
    let mut rows = Vec::new();
    for (i, (m, f)) in live.layout.mounts().iter().zip(live.mount_forces()).enumerate() {
        let on_box = f.map(|x| -x);
        rows.push(Force3 {
            name: format!("mount{}", i + 1),
            label: format!("mount {} = {}", i + 1, fmt(norm(&on_box), "N")),
            at: m.position,
            vector: on_box,
            role: format!("mass.{i}"),
        });
    }
    let q = live.load();
    let d = &live.drive;
    if d.kind == Excitation::Unbalance {
        let f = [q[0], q[1], q[2]];
        rows.push(Force3 {
            name: "load".into(),
            label: format!("unbalance = {}", fmt(norm(&f), "N")),
            at: d.at,
            vector: f,
            role: "force".into(),
        });
    } else {
        let n = d.axis();
        let torque: f64 = (0..3).map(|i| q[3 + i] * n[i]).sum();
        rows.push(Force3 {
            name: "load".into(),
            label: format!("torque = {}", fmt(torque.abs(), "N·m")),
            at: [0.0; 3],
            vector: [0.0; 3],
            role: "force".into(),
        });
    }
    let mut total = [0.0; 3];
    for r in &rows {
        for k in 0..3 {
            total[k] += r.vector[k];
        }
    }
    let mut moment = [q[3], q[4], q[5]];
    for r in &rows[..rows.len() - 1] {
        let c = cross(r.at, r.vector);
        for k in 0..3 {
            moment[k] += c[k];
        }
    }
    // a sum that cancels is round-off (pitch let go, the disc spinning: 2×10⁻¹⁵ N of N), shown as the 0 it is
    if norm(&total) <= ROUND_OFF * rows.iter().map(|r| norm(&r.vector)).sum::<f64>() {
        total = [0.0; 3];
    }
    let moments: f64 = rows[..rows.len() - 1]
        .iter()
        .map(|r| norm(&cross(r.at, r.vector)))
        .sum::<f64>()
        + norm(&q[3..6]);
    if norm(&moment) <= ROUND_OFF * moments {
        moment = [0.0; 3];
    }
    let net = Force3 {
        name: "net".into(),
        label: format!("m a = {}", fmt(norm(&total), "N")),
        at: [0.0; 3],
        vector: total,
        role: "strong".into(),
    };
    let largest = rows
        .iter()
        .chain([&net])
        .map(|r| norm(&r.vector))
        .fold(f64::NEG_INFINITY, f64::max);
    let s = match scale {
        Some(sc) => sc.update(live.t, largest),
        None if largest > 0.0 => 1.0 / largest,
        None => 0.0,
    };
    FreeBody3 {
        forces: rows,
        net,
        moment: format!("I α = {}", fmt(norm(&moment), "N·m")),
        scale: s,
    }
}

// ------------------------------------------------------------------ the readout

pub fn readout(live: &LiveMounts) -> String {
    if live.held {
        return "Held by the hand: let go and it swings in its modes.".into();
    }
    let rpm = live.rpm();
    if live.ramping() {
        let way = if live.target > live.omega { "up" } else { "down" };
        return format!("Running {way}: {rpm:.0} rpm.");
    }
    if rpm <= 0.0 {
        return "The disc stands still. Pull the box and let go, click a mode in the table, or Run up.".into();
    }
    let d = &live.drive;
    if d.kind == Excitation::Unbalance {
        let pull = d.unbalance * (TWO_PI * rpm / 60.0).powi(2);
        return format!(
            "At {rpm:.0} rpm the unbalance pulls {} (mₑeΩ²), turning about the disc's axis.",
            fmt(pull, "N")
        );
    }
    format!(
        "At {rpm:.0} rpm the torque, {}, rocks the box twice a turn.",
        fmt(d.torque, "N·m")
    )
}
