//! What the Bearings page shows, `view_models/bearings.py`, worked out from the live rotor: one function per panel.
//! The page runs the Jeffcott rotor in its bearings (`live_bearing::LiveBearing`) and watches journal A.
//!
//! - `body`: the journal in its bearing, magnified: its clearance (an oil film's) or its gap (a magnet's), where its
//!   center is and its recent path; the film's pressure round it at the bearing's middle (the short bearing's
//!   parabola, cavitated where it would pull), or the four magnets' coil currents.
//! - `free_body`: journal A cut free, end on: the bearing's push, the shaft's, its weight, the shaker's and the
//!   hand's, adding to its mass times its acceleration.
//! - `fluid_film`: the Fluid film tab: the journal's place, a point per held speed, against the short bearing's
//!   locus asked for; the film's eight coefficients, its eccentricity, attitude angle and Sommerfeld number.
//! - `magnetic`: the Magnetic tab: the bearing's dynamic stiffness, a point per shaking frequency, against
//!   `MagneticBearing::equivalent` asked for, and the band where it damps.
//! - `readout`: what the run is doing, in words.
//! - `element_boxes`, `edited`: the picked part's boxes, the rotor's or both bearings' alike.

use std::f64::consts::PI;

use faer::c64;

use crate::damping_models::linspace;
use crate::fluid_bearing::{JournalBearing, attitude};
use crate::free_body::{ArrowScale, FreeBody, Outline, force};
use crate::jeffcott::Box;
use crate::live_bearing::{LiveBearing, col, journal_size};
use crate::live_rotor::{RECORD_DT, Row, col as rotor_col};
use crate::oscillator::geomspace;
use crate::rotor_simulator::RPM;
use crate::rotor_system::RotorSystem;
use crate::text::{fixed, fmt, number};

pub const ELEMENTS: [&str; 2] = ["Rotor", "Bearings"];
/// s of the journal's path drawn behind it.
pub const TRAIL: f64 = 0.1;
/// Angles round the bearing the pressure is drawn at.
pub const PRESSURE_POINTS: usize = 72;
/// Points along the theory's locus.
pub const LOCUS_POINTS: usize = 60;
/// The Magnetic tab's frequencies (Hz).
pub const SHAKE_HZ: (f64, f64) = (1.0, 2000.0);
pub const THEORY_POINTS: usize = 200;
/// A drag of a whole clearance pushes with this many times the journal's load.
pub const HAND: f64 = 3.0;
/// The journal's radius in the free-body diagram's units.
pub const JOURNAL_R: f64 = 0.5;

pub const TIP_MASS: &str = "<p>The disk's mass m. The bearings carry the rotor's weight, so a heavier disk loads \
them more. Changed as it runs, its momentum is kept.</p>";
pub const TIP_UNBALANCE: &str = "<p>The disk's mass unbalance U = m e (g·mm): it whirls the journals at 1X.</p>";
pub const TIP_LENGTH: &str =
    "<p>The bearing's length L along the shaft. A short bearing's film carries load as L³.</p>";
pub const TIP_DIAMETER: &str = "<p>The journal's diameter D.</p>";
pub const TIP_CLEARANCE: &str = "<p>The radial clearance c: the gap between journal and bearing with the journal \
centered. The film's stiffness goes as 1/c³ for the same place in it.</p>";
pub const TIP_VISCOSITY: &str =
    "<p>The oil's viscosity μ<sub>oil</sub>. Hotter oil is thinner: the journal sinks lower.</p>";
pub const TIP_KP: &str = "<p>The controller's proportional gain k<sub>p</sub>: the current per meter the journal \
is off center. It must beat the magnets' pull, k<sub>i</sub>k<sub>p</sub> &gt; k<sub>m</sub>.</p>";
pub const TIP_KI: &str = "<p>The integral gain k<sub>I</sub>: it pulls the journal back to the center under a \
steady load. 0 leaves it off center.</p>";
pub const TIP_KD: &str = "<p>The derivative gain k<sub>d</sub>: the damping.</p>";
pub const TIP_BIAS: &str = "<p>The bias current i<sub>0</sub> in every coil. More bias, more current gain and more \
negative stiffness.</p>";
pub const TIP_AMPLIFIER: &str = "<p>The amplifier's bandwidth. Its lag eats the damping at high frequencies: past \
where it turns negative, a mode there is driven.</p>";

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

/// The picked part's boxes: the rotor's m and U; an oil film's L, D, c and μ_oil, or a magnet's k_p, k_I, k_d,
/// i_0 and bandwidth (none for plain supports).
pub fn element_boxes(system: &RotorSystem, element: usize) -> Vec<Box> {
    if element == 0 {
        return vec![
            b("Mass m:", " kg", system.disc_mass, 1.0, 0.05, 100.0, 2, TIP_MASS),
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
    }
    let bearing = system.bearing_a;
    if let Some(f) = bearing.film {
        return vec![
            b("Length L:", " mm", f.length * 1e3, 1e-3, 1.0, 100.0, 1, TIP_LENGTH),
            b(
                "Diameter D:",
                " mm",
                f.diameter * 1e3,
                1e-3,
                2.0,
                200.0,
                1,
                TIP_DIAMETER,
            ),
            b(
                "Clearance c:",
                " µm",
                f.clearance * 1e6,
                1e-6,
                2.0,
                500.0,
                1,
                TIP_CLEARANCE,
            ),
            b(
                "Viscosity:",
                " mPa·s",
                f.viscosity * 1e3,
                1e-3,
                1.0,
                500.0,
                1,
                TIP_VISCOSITY,
            ),
        ];
    }
    if let Some(m) = bearing.magnet {
        return vec![
            b("Gain kₚ:", " A/mm", m.kp / 1e3, 1e3, 0.0, 100.0, 2, TIP_KP),
            b("Integral gain:", " A/(mm·s)", m.ki / 1e3, 1e3, 0.0, 1000.0, 1, TIP_KI),
            b("Derivative gain:", " A·s/m", m.kd, 1.0, 0.0, 100.0, 2, TIP_KD),
            b("Bias i₀:", " A", m.bias, 1.0, 0.05, 10.0, 2, TIP_BIAS),
            b("Amplifier:", " Hz", m.amplifier_hz, 1.0, 10.0, 1e4, 0, TIP_AMPLIFIER),
        ];
    }
    Vec::new()
}

/// `system` with the picked part's box `which` set to `shown` (in the box's units), both bearings alike.
pub fn edited(system: &RotorSystem, element: usize, which: usize, shown: f64) -> RotorSystem {
    let value = shown * element_boxes(system, element)[which].scale;
    let mut s = system.clone();
    if element == 0 {
        if which == 0 {
            s.disc_mass = value;
        } else {
            s.unbalance = value;
        }
        return s;
    }
    for bearing in [&mut s.bearing_a, &mut s.bearing_b] {
        if let Some(f) = bearing.film.as_mut() {
            *[&mut f.length, &mut f.diameter, &mut f.clearance, &mut f.viscosity][which] = value;
        } else if let Some(m) = bearing.magnet.as_mut() {
            *[&mut m.kp, &mut m.ki, &mut m.kd, &mut m.bias, &mut m.amplifier_hz][which] = value;
        }
    }
    s
}

/// Journal A's film, carrying its share of the rotor's weight (None if it isn't an oil film).
pub fn film_at(system: &RotorSystem) -> Option<JournalBearing> {
    system
        .bearing_a
        .film
        .map(|f| f.with_load(system.bearing_loads().0.abs()))
}

/// The classical Sommerfeld number S = (μ N L D / W)(R / c)², N = Ω / 2π in rev/s (`JournalBearing.sommerfeld`).
pub fn sommerfeld(film: &JournalBearing, omega: f64) -> f64 {
    film.modified_sommerfeld(omega) / (PI * (film.length / film.diameter).powi(2))
}

// ----------------------------------------------------------------- the body
#[derive(Clone, Debug, PartialEq)]
pub struct BodyView {
    /// m: the clearance (a film's) or half the gap (a magnet's), the drawing's unit.
    pub size: f64,
    /// The journal's center, as fractions of `size`.
    pub x: f64,
    pub y: f64,
    /// Its path over the last TRAIL s, the same.
    pub trail_x: Vec<f64>,
    pub trail_y: Vec<f64>,
    pub film: bool,
    /// A film's: the angles round the bearing (rad, from +x toward +y) and the pressure there (Pa) at its middle,
    /// 0 where the oil cavitates.
    pub theta: Vec<f64>,
    pub pressure: Vec<f64>,
    /// The largest pressure (Pa).
    pub peak: f64,
    /// A magnet's coils (A): +x, -x, +y, -y.
    pub currents: [f64; 4],
}

/// (θ, p): the short bearing's pressure at its middle (Pa) round the journal at (x, y) moving at (vx, vy), turning
/// at Ω: p = -(3 μ L² / 4)(Ω ∂h/∂θ + 2 ∂h/∂t) / h³, cavitated (0) where that is negative.
pub fn pressure(film: &JournalBearing, x: f64, y: f64, vx: f64, vy: f64, omega: f64, n: usize) -> (Vec<f64>, Vec<f64>) {
    let theta: Vec<f64> = (0..n).map(|k| k as f64 * (2.0 * PI / n as f64)).collect();
    let p = theta
        .iter()
        .map(|&t| {
            let (cos, sin) = (t.cos(), t.sin());
            let h = (film.clearance - x * cos - y * sin).max(1e-3 * film.clearance);
            let g = omega * (x * sin - y * cos) - 2.0 * (vx * cos + vy * sin);
            (-0.75 * film.viscosity * film.length.powi(2) * g / h.powi(3)).max(0.0)
        })
        .collect();
    (theta, p)
}

/// Journal A's record over the `seconds` up to now, or up to time `at` (a scrub's): (t, rows).
fn rows(live: &LiveBearing, seconds: f64, at: Option<f64>) -> (Vec<f64>, Vec<[f64; 8]>) {
    let j = &live.watch.journal;
    let end = at.map_or(j.t.len(), |a| j.t.partition_point(|t| *t <= a));
    if end == 0 {
        return (Vec::new(), Vec::new());
    }
    let t = &j.t[..end];
    let i0 = t.partition_point(|v| *v < t[end - 1] - seconds);
    (t[i0..].to_vec(), j.rows[i0..end].to_vec())
}

/// The rotor's record's latest row, or the one at time `at`.
fn rotor_row(live: &LiveBearing, at: Option<f64>) -> Row {
    let Some(at) = at else { return live.live.last() };
    let r = &live.live.record;
    if r.t.is_empty() {
        return live.live.last();
    }
    let i = r.t.partition_point(|t| *t <= at).min(r.t.len());
    r.rows[i.max(1) - 1]
}

/// Journal A now, or as recorded at time `at`.
pub fn body(live: &LiveBearing, at: Option<f64>) -> BodyView {
    let s = live.system();
    let size = journal_size(s);
    let (_, rows) = rows(live, TRAIL, at);
    let last = rows.last().copied().unwrap_or([0.0; 8]);
    let (x, y) = (last[col("x")], last[col("y")]);
    let film = film_at(s);
    let (mut theta, mut p) = (Vec::new(), Vec::new());
    if let Some(f) = &film {
        let omega = match at {
            None => live.live.sim.omega,
            Some(_) => rotor_row(live, at)[rotor_col("rpm")] / RPM,
        };
        let w = omega.abs().max(f.slowest());
        (theta, p) = pressure(f, x, y, last[col("vx")], last[col("vy")], w, PRESSURE_POINTS);
    }
    let currents = s.bearing_a.magnet.map_or([0.0; 4], |m| {
        let (ix, iy, i0) = (last[col("ix")], last[col("iy")], m.bias);
        [i0 + ix, i0 - ix, i0 + iy, i0 - iy]
    });
    BodyView {
        size,
        x: x / size,
        y: y / size,
        trail_x: rows.iter().map(|r| r[col("x")] / size).collect(),
        trail_y: rows.iter().map(|r| r[col("y")] / size).collect(),
        film: film.is_some(),
        peak: if p.is_empty() {
            0.0
        } else {
            p.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        },
        theta,
        pressure: p,
        currents,
    }
}

/// The push (N, x + iy) of a drag on the journal (`drag` in clearances): HAND times the load it carries for a whole
/// clearance's drag.
pub fn hand_force(system: &RotorSystem, drag: c64) -> c64 {
    HAND * system.bearing_loads().0.abs().max(1.0) * drag
}

/// The shaft's angle (rad), now or at time `at`: the journal's tick.
pub fn phase(live: &LiveBearing, at: Option<f64>) -> f64 {
    rotor_row(live, at)[rotor_col("phase")]
}

#[derive(Clone, Debug, PartialEq)]
pub struct StripView {
    pub t: Vec<f64>,
    /// µm: journal A's place in its bearing.
    pub x: Vec<f64>,
    pub y: Vec<f64>,
}

pub fn strip(live: &LiveBearing, seconds: f64) -> StripView {
    let j = &live.watch.journal;
    let i0 = j.window_start(seconds);
    StripView {
        t: j.t[i0..].to_vec(),
        x: j.rows[i0..].iter().map(|r| r[col("x")] * 1e6).collect(),
        y: j.rows[i0..].iter().map(|r| r[col("y")] * 1e6).collect(),
    }
}

// ----------------------------------------------------------------- the journal cut free
/// name, symbol, role, in the diagram's order.
const FORCES: [(&str, &str, &str); 5] = [
    ("bearing", "bearing", "structure"),
    ("shaft", "shaft", "mass.0"),
    ("gravity", "journal weight", "energy.potential"),
    ("shaker", "shaker", "force"),
    ("hand", "hand", "energy.added"),
];

/// Journal A cut free, seen end on: the bearing's push, the shaft's (what's left of m a), its weight, the shaker's
/// and your own, adding up to its mass times its acceleration, the recorded velocity's slope over the last few
/// samples.
pub fn free_body(live: &LiveBearing, scale: Option<&mut ArrowScale>, at: Option<f64>) -> FreeBody {
    let s = live.system();
    let (t, rows) = rows(live, 4.0 * RECORD_DT, at);
    let m = s.bearing_a.mass;
    let (last, a) = if rows.len() >= 2 {
        let (first, last) = (rows[0], rows[rows.len() - 1]);
        let dt = (t[t.len() - 1] - t[0]).max(1e-12);
        (
            last,
            [
                (last[col("vx")] - first[col("vx")]) / dt,
                (last[col("vy")] - first[col("vy")]) / dt,
            ],
        )
    } else {
        ([0.0; 8], [0.0; 2])
    };
    let sim = &live.live.sim;
    let now = match at {
        None => live.t(),
        Some(_) => t.last().copied().unwrap_or(0.0),
    };
    let shaking = sim.shake != c64::new(0.0, 0.0);
    let shake = if shaking {
        sim.shake * (2.0 * PI * sim.shake_hz * now).cos()
    } else {
        c64::new(0.0, 0.0)
    };
    let bearing = (last[col("fx")], last[col("fy")]);
    let gravity = (0.0, -m * s.gravity);
    let shaker = (shake.re, shake.im);
    let hand = (sim.hand.re, sim.hand.im);
    let net = (m * a[0], m * a[1]);
    let summed = [bearing, gravity, shaker, hand]
        .iter()
        .fold((0.0, 0.0), |acc, v| (acc.0 + v.0, acc.1 + v.1));
    let shaft = (net.0 - summed.0, net.1 - summed.1);
    let mut arrows = Vec::new();
    for (name, symbol, role) in FORCES {
        let v = match name {
            "bearing" => bearing,
            "shaft" => shaft,
            "gravity" if s.gravity != 0.0 => gravity,
            "shaker" if shaking => shaker,
            "hand" if live.live.held() => hand,
            _ => continue,
        };
        arrows.push(force(name, symbol, v, (0.0, 0.0), role));
    }
    let largest = arrows.iter().map(|a| a.value).fold(0.0, f64::max);
    let k = match scale {
        Some(sc) => sc.update(live.t(), largest),
        None if largest > 0.0 => 0.8 / largest,
        None => 0.0,
    };
    let mark = phase(live, at);
    let outline = Outline {
        lines: vec![[0.0, 0.0, JOURNAL_R * mark.cos(), JOURNAL_R * mark.sin()]],
        circles: vec![[0.0, 0.0, JOURNAL_R]],
        ..Default::default()
    };
    FreeBody {
        arrows,
        net: force("net", "ma", net, (0.0, 0.0), "strong"),
        scale: k,
        outline: Some(outline),
        ..Default::default()
    }
}

// ----------------------------------------------------------------- the Fluid film tab, built by hand
#[derive(Clone, Debug, PartialEq)]
pub struct FilmView {
    /// The locus's points: the speed each was held at.
    pub rpm: Vec<f64>,
    /// The journal's mean place there, as fractions of the clearance.
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// Taken on a rotor since changed.
    pub stale: Vec<bool>,
    /// Where the journal is now, the same.
    pub now: (f64, f64),
    /// Asked for: the short bearing's locus, ε from 0 to 1 (empty if not asked).
    pub theory_x: Vec<f64>,
    pub theory_y: Vec<f64>,
    /// N/m: the film's stiffness at the speed now (zeros without a film).
    pub k: [[f64; 2]; 2],
    /// N·s/m: and its damping.
    pub c: [[f64; 2]; 2],
    /// ε, χ (rad), S at the speed now (NaN without a film or at rest).
    pub eccentricity: f64,
    pub attitude: f64,
    pub sommerfeld: f64,
    pub note: String,
}

/// The short bearing's locus (x, y as fractions of the clearance): ε from 0 to 1, at χ(ε) from the load line,
/// turned with the spin.
pub fn theory_locus(points: usize) -> (Vec<f64>, Vec<f64>) {
    let eps = linspace(0.0, 0.999, points);
    let chi: Vec<f64> = eps
        .iter()
        .map(|&e| if e > 0.0 { attitude(e) } else { PI / 2.0 })
        .collect();
    (
        eps.iter().zip(&chi).map(|(e, c)| e * c.sin()).collect(),
        eps.iter().zip(&chi).map(|(e, c)| -e * c.cos()).collect(),
    )
}

pub fn fluid_film(live: &LiveBearing, show_theory: bool) -> FilmView {
    let s = live.system();
    let pts = &live.watch.loci;
    let film = film_at(s);
    let size = journal_size(s);
    let now = (live.journal_value("x") / size, live.journal_value("y") / size);
    let (mut k, mut c) = ([[0.0; 2]; 2], [[0.0; 2]; 2]);
    let (mut eps, mut chi, mut som) = (f64::NAN, f64::NAN, f64::NAN);
    let mut note = if film.is_none() {
        "Plain journal bearings only: pick the journal-bearing rotor.".to_string()
    } else {
        String::new()
    };
    let omega = live.live.sim.omega;
    if let Some(f) = film.filter(|_| omega > 0.0) {
        let st = f.on_rotor(omega);
        (k, c) = (st.k, st.c);
        (eps, chi, som) = (st.eccentricity, st.attitude, sommerfeld(&f, omega.abs()));
        note = format!(
            "At {} rpm the film holds the journal at ε = {}, {}° from the load line (S = {}).",
            number(live.live.rpm(), 4),
            number(eps, 3),
            fixed(chi.to_degrees(), 0),
            number(som, 3)
        );
        if omega.abs() < f.slowest() {
            note += " Slower than this the film is taken as it is at ε = 0.9: nearly on its bottom.";
        }
    }
    let (tx, ty) = if show_theory && film.is_some() {
        theory_locus(LOCUS_POINTS)
    } else {
        (Vec::new(), Vec::new())
    };
    FilmView {
        rpm: pts.iter().map(|p| p.rpm).collect(),
        x: pts.iter().map(|p| p.x).collect(),
        y: pts.iter().map(|p| p.y).collect(),
        stale: pts.iter().map(|p| p.stale).collect(),
        now,
        theory_x: tx,
        theory_y: ty,
        k,
        c,
        eccentricity: eps,
        attitude: chi,
        sommerfeld: som,
        note,
    }
}

/// The film's eight coefficients where the journal is now, as a small table (rich text); empty without them.
pub fn coefficients(v: &FilmView) -> String {
    if v.k.iter().flatten().all(|x| *x == 0.0) {
        return String::new();
    }
    let mut rows = String::new();
    for (name, m, unit, scale) in [("k", v.k, "kN/m", 1e-3), ("c", v.c, "N·s/m", 1.0)] {
        for (i, a) in ["x", "y"].iter().enumerate() {
            let values: String = (0..2)
                .map(|j| format!("<td align='right'>&nbsp;{}&nbsp;</td>", number(scale * m[i][j], 3)))
                .collect();
            rows +=
                &format!("<tr><td>{name}<sub>{a}x</sub>, {name}<sub>{a}y</sub></td>{values}<td>&nbsp;{unit}</td></tr>");
        }
    }
    format!("<table cellspacing='0'>{rows}</table>")
}

// ----------------------------------------------------------------- the Magnetic tab, built by hand
#[derive(Clone, Debug, PartialEq)]
pub struct MagnetView {
    /// The shaker's frequencies, a point each.
    pub hz: Vec<f64>,
    /// The bearing's equivalent spring there (N/m).
    pub k: Vec<f64>,
    /// And damper (N·s/m).
    pub c: Vec<f64>,
    pub stale: Vec<bool>,
    /// Asked for: the dynamic stiffness's spring and damper (empty if not asked).
    pub theory_hz: Vec<f64>,
    pub theory_k: Vec<f64>,
    pub theory_c: Vec<f64>,
    /// Hz: where it damps (NaN without a magnet).
    pub band: (f64, f64),
    pub note: String,
}

pub fn magnetic(live: &LiveBearing, show_theory: bool) -> MagnetView {
    let pts = &live.watch.stiffness;
    let (mut th, mut tk, mut tc) = (Vec::new(), Vec::new(), Vec::new());
    let mut band = (f64::NAN, f64::NAN);
    let mut note = "Magnetic bearings only: pick the magnetic-bearing rotor.".to_string();
    if let Some(m) = live.system().bearing_a.magnet {
        band = m.damped_band(1e6);
        let (lo, hi) = band;
        let kp_min = m.negative_stiffness() / m.current_gain();
        note = format!(
            "The magnets pull with k<sub>m</sub> = {} kN/m; k<sub>p</sub> must beat {} A/mm. ",
            number(m.negative_stiffness() / 1e3, 3),
            number(kp_min / 1e3, 3)
        );
        if lo.is_nan() {
            note += "It damps nowhere.";
        } else if hi.is_finite() {
            note += &format!("It damps from {} to {} Hz.", number(lo, 3), number(hi, 4));
        } else {
            note += "It damps throughout.";
        }
        if show_theory {
            th = geomspace(SHAKE_HZ.0, SHAKE_HZ.1, THEORY_POINTS);
            (tk, tc) = th.iter().map(|&f| m.equivalent(f)).unzip();
        }
    }
    MagnetView {
        hz: pts.iter().map(|p| p.hz).collect(),
        k: pts.iter().map(|p| p.k).collect(),
        c: pts.iter().map(|p| p.c).collect(),
        stale: pts.iter().map(|p| p.stale).collect(),
        theory_hz: th,
        theory_k: tk,
        theory_c: tc,
        band,
        note,
    }
}

/// The speed, the journal's place in its bearing, and a trip.
pub fn readout(live: &LiveBearing) -> String {
    let rpm = live.live.rpm();
    if live.watch.landed {
        return format!(
            "Landed at {} rpm: journal A reached its backup bearing, and the run stopped. Start runs it again from \
             rest.",
            number(rpm, 4)
        );
    }
    if live.live.tripped {
        return format!(
            "Tripped at {} rpm: the whirl grew past {}. Start runs it again from rest.",
            number(rpm, 4),
            fmt(live.live.trip.unwrap_or(0.0), "m")
        );
    }
    let s = live.system();
    let e = live.journal_value("x").hypot(live.journal_value("y")) / journal_size(s);
    let place = if s.bearing_a.film.is_some() {
        "its clearance"
    } else {
        "its gap to the backup bearing"
    };
    let mut speed = format!("{} rpm", number(rpm, 4));
    if (live.live.set_rpm() - rpm).abs() > 0.5 {
        speed += &format!(", heading for {}", number(live.live.set_rpm(), 4));
    }
    format!("{speed}; journal A is {}% of {place} off center.", fixed(100.0 * e, 0))
}
