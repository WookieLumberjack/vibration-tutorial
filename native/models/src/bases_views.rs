//! Coordinates & bases' views: what each panel shows, `view_models/bases.py`'s functions, which these mirror line
//! for line, texts included:
//!
//! - `plane_view`: the (x₁, x₂) plane's still parts (the arrows, the grid of the coordinates they make, the mode
//!   lines, the rail), and `projection` the point's parallelogram as it moves; all in mm.
//! - `matrices_view`: M, K and C, then V and Vᵀ, then VᵀMV, VᵀKV and VᵀCV with their coupling marked, each arrow's
//!   frequency alone, and what they say.
//! - `coordinates`: q against time; `shares`, `energy_sum` and `energy_triangles`: the Coupling tab.
//! - `RailRecorder` and `rail_view`: the One arrow tab, built by hand.

use crate::bases::{M2, TwoMass, angle, direction, frequencies, rayleigh_hz, transformed};
use crate::bases_trials::{ARROW, COUPLED, GRID, MM, REACH, singular, solve, weights};
use crate::text::{fmt_with, number as sig};

/// The plane's still parts (see the module).
#[derive(Clone, Debug, PartialEq)]
pub struct PlaneView {
    pub arrows: Vec<[f64; 2]>, // the arrows' tips (mm), one on a rail
    pub labels: Vec<&'static str>,
    pub grid: (Vec<f64>, Vec<f64>),       // the coordinates' lines (mm, NaN-broken)
    pub modes: Vec<(Vec<f64>, Vec<f64>)>, // each mode's line through the origin (mm), if shown
    pub mode_tips: Vec<[f64; 2]>,         // where each mode's label goes (mm)
    pub rail: (Vec<f64>, Vec<f64>),       // the rail (mm), or empty
    pub span: f64,                        // the plane's half-width (mm)
    pub note: String,
    pub axes: [&'static str; 2],
}

fn column(v: &M2, i: usize) -> [f64; 2] {
    [v[0][i], v[1][i]]
}

fn scaled_basis(w: &[f64; 2], v: &M2) -> M2 {
    [[w[0] * v[0][0], w[0] * v[0][1]], [w[1] * v[1][0], w[1] * v[1][1]]]
}

fn line(d: [f64; 2], reach: f64) -> (Vec<f64>, Vec<f64>) {
    let n = d[0].hypot(d[1]);
    let u = [d[0] / n, d[1] / n];
    (
        vec![-u[0] * reach * MM, u[0] * reach * MM],
        vec![-u[1] * reach * MM, u[1] * reach * MM],
    )
}

/// The most lines each side of zero in a family: a nearly flat basis would need thousands.
pub const GRID_LINES: i64 = 150;

/// Lines of constant q₁ and q₂, GRID apart, across the plane: every line that comes within `far` of the origin (at
/// most GRID_LINES each side), each drawn `far` either way of its nearest point to it. A family's lines are
/// GRID |a| sin θ apart across, θ the angle between the arrows: skewed, they crowd together and more of them fill
/// the plane (#910).
fn grid(v: &M2) -> (Vec<f64>, Vec<f64>) {
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    let far = 4.0 * REACH;
    for i in 0..2 {
        let (a, b) = (column(v, i), column(v, 1 - i));
        let bl = b[0].hypot(b[1]);
        let bn = [b[0] / bl, b[1] / bl];
        let across = (a[0] * bn[1] - a[1] * bn[0]).abs(); // the lines' spacing across, per unit of q
        let span = ((far / (GRID * across.max(1e-9)) + 1e-9).floor() as i64).min(GRID_LINES);
        for k in -span..=span {
            if k == 0 {
                continue;
            }
            let p = [k as f64 * GRID * a[0], k as f64 * GRID * a[1]];
            let along = p[0] * bn[0] + p[1] * bn[1];
            let p = [p[0] - along * bn[0], p[1] - along * bn[1]]; // the line's nearest point to the origin
            for sign in [-1.0, 1.0] {
                xs.push((p[0] + sign * far * bn[0]) * MM);
                ys.push((p[1] + sign * far * bn[1]) * MM);
            }
            xs.push(f64::NAN);
            ys.push(f64::NAN);
        }
    }
    (xs, ys)
}

/// The modes' shapes (columns) as drawn: weighted, then of unit length.
fn drawn_shapes(s: &TwoMass, w: &[f64; 2]) -> [[f64; 2]; 2] {
    let (_, p) = s.modes();
    [0, 1].map(|i| {
        let d = [w[0] * p[0][i], w[1] * p[1][i]];
        let n = d[0].hypot(d[1]);
        [d[0] / n, d[1] / n]
    })
}

/// The plane's still parts (see the module): weighted, every part drawn in √(m/m̄)·x.
pub fn plane_view(s: &TwoMass, v: &M2, rail: bool, show_modes: bool, weighted: bool) -> PlaneView {
    let w = weights(s, weighted);
    let flat = rail || singular(v);
    let vw = scaled_basis(&w, v);
    let count = if rail { 1 } else { 2 };
    let arrows = (0..count)
        .map(|i| [vw[0][i] * ARROW * MM, vw[1][i] * ARROW * MM])
        .collect();
    let labels = if rail { vec!["v₁"] } else { vec!["v₁", "v₂"] };
    let grid = if flat { (Vec::new(), Vec::new()) } else { grid(&vw) };
    let shapes = drawn_shapes(s, &w);
    let (modes, mode_tips) = if show_modes {
        (
            shapes.iter().map(|d| line(*d, REACH * 1.2)).collect(),
            shapes
                .iter()
                .map(|d| [-d[0] * 0.85 * REACH * MM, -d[1] * 0.85 * REACH * MM])
                .collect(),
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let rail_line = if rail {
        line(column(&vw, 0), REACH * 1.2)
    } else {
        (Vec::new(), Vec::new())
    };
    let mut note = if rail {
        "One arrow, v₁ alone: the masses move along its line. Drag it to turn it as it runs.".to_string()
    } else if singular(&vw) {
        "The arrows lie along one line: they don't make a basis, and most motions can't be written in them.".into()
    } else {
        "Drag the arrows' tips to change the basis as it runs; drag anywhere else to pluck the masses.".into()
    };
    if weighted {
        note += &format!(
            " Mass-weighted: each axis scaled by √(m/m̄), m̄ = √(m₁m₂), so the modes are at {}° (in x, {}°).",
            sig(crate::bases_trials::mode_angle(s, true), 3),
            sig(crate::bases_trials::mode_angle(s, false), 3)
        );
    }
    PlaneView {
        arrows,
        labels,
        grid,
        modes,
        mode_tips,
        rail: rail_line,
        span: REACH * MM,
        note,
        axes: crate::bases_trials::axis_labels(weighted),
    }
}

/// The point's parallelogram in the plane (mm, NaN-broken): from x along v₂ to q₁v₁ and along v₁ to q₂v₂, drawn
/// scaled by `w`; on a rail, nothing.
pub fn projection(v: &M2, rail: bool, x: &[f64; 2], w: Option<&[f64; 2]>) -> (Vec<f64>, Vec<f64>) {
    if rail || singular(v) {
        return (Vec::new(), Vec::new());
    }
    let q = solve(v, x);
    let (vv, xx) = match w {
        Some(w) => (scaled_basis(w, v), [w[0] * x[0], w[1] * x[1]]),
        None => (*v, *x),
    };
    let a = [q[0] * vv[0][0], q[0] * vv[1][0]];
    let b = [q[1] * vv[0][1], q[1] * vv[1][1]];
    let n = f64::NAN;
    (
        [a[0], xx[0], b[0], n, 0.0, a[0], n, 0.0, b[0]].map(|z| z * MM).to_vec(),
        [a[1], xx[1], b[1], n, 0.0, a[1], n, 0.0, b[1]].map(|z| z * MM).to_vec(),
    )
}

/// A matrix as shown: its entries printed, whether it couples, and its rows' and columns' names and tints.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    pub symbol: String,
    pub unit: String,
    pub entries: Vec<Vec<String>>,
    pub coupled: bool,
    pub rows: Vec<&'static str>,
    pub cols: Vec<&'static str>,
    pub row_groups: Vec<&'static str>,
    pub col_groups: Vec<&'static str>,
}

impl Matrix {
    /// The coupling terms: off the diagonal, not zero, in a matrix that couples.
    pub fn marked(&self) -> Vec<Vec<bool>> {
        self.entries
            .iter()
            .enumerate()
            .map(|(i, row)| {
                row.iter()
                    .enumerate()
                    .map(|(j, e)| self.coupled && i != j && e != "0")
                    .collect()
            })
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MatricesView {
    pub given: Vec<Matrix>,
    pub basis: Vec<Matrix>,
    pub matrices: Vec<Matrix>,
    pub hz: Vec<f64>,
    pub alone: Vec<f64>,
    pub sums: Vec<String>,
    pub note: String,
}

/// A matrix (rows of rows).
type Rows = Vec<Vec<f64>>;

fn coupled(a: &Rows) -> bool {
    if a.len() < 2 {
        return false;
    }
    let scale = (a[0][0] * a[1][1]).abs().sqrt();
    let scale = if scale == 0.0 { 1.0 } else { scale };
    a[0][1].abs() > COUPLED * scale
}

const X_NAMES: [&str; 2] = ["x₁", "x₂"];
const BY_ONE: [&str; 2] = ["i", "b"];
const PLAIN: [&str; 2] = ["q", "q"];

fn matrix(symbol: &str, unit: &str, a: &Rows, rows: &[&'static str], cols: &[&'static str], coupling: bool) -> Matrix {
    let scale = a.iter().flatten().fold(0.0f64, |m, x| m.max(x.abs()));
    let scale = if scale == 0.0 { 1.0 } else { scale };
    let entries = a
        .iter()
        .map(|row| {
            row.iter()
                .map(|x| {
                    if x.abs() < COUPLED * scale {
                        "0".to_string()
                    } else {
                        sig(*x, 3)
                    }
                })
                .collect()
        })
        .collect();
    let groups = if coupling { BY_ONE } else { PLAIN };
    Matrix {
        symbol: symbol.into(),
        unit: unit.into(),
        entries,
        coupled: coupling && coupled(a),
        rows: rows.to_vec(),
        cols: cols.to_vec(),
        row_groups: groups[..rows.len()].to_vec(),
        col_groups: groups[..cols.len()].to_vec(),
    }
}

fn rows2(a: &M2) -> Rows {
    a.iter().map(|r| r.to_vec()).collect()
}

fn rows_of(m: &vib_kernels::linalg::Mat) -> Rows {
    (0..m.rows).map(|i| m.row(i).to_vec()).collect()
}

/// The basis's arrows as a list: v₁ alone on a rail.
fn arrows_of(v: &M2, rail: bool) -> Vec<[f64; 2]> {
    if rail {
        vec![column(v, 0)]
    } else {
        vec![column(v, 0), column(v, 1)]
    }
}

/// The matrices in the basis (see the module), and what they say.
pub fn matrices_view(s: &TwoMass, v: &M2, rail: bool) -> MatricesView {
    let (m, c, k) = s.matrices();
    let x = &X_NAMES[..];
    let given = vec![
        matrix("M", "kg", &rows2(&m), x, x, true),
        matrix("K", "N/m", &rows2(&k), x, x, true),
        matrix("C", "N·s/m", &rows2(&c), x, x, true),
    ];
    let arrows = arrows_of(v, rail);
    let b: Rows = (0..2).map(|i| arrows.iter().map(|u| u[i]).collect()).collect();
    let bt: Rows = arrows.iter().map(|u| u.to_vec()).collect();
    let (names_v, names_a, q): ([&str; 2], &[&'static str], &[&'static str]) = if rail {
        (["v₁", "v₁ᵀ"], &["v₁"], &["q₁"])
    } else {
        (["V", "Vᵀ"], &["v₁", "v₂"], &["q₁", "q₂"])
    };
    let basis = vec![
        matrix(names_v[0], "", &b, x, names_a, false),
        matrix(names_v[1], "", &bt, names_a, x, false),
    ];
    if !rail && singular(v) {
        return MatricesView {
            given,
            basis,
            matrices: Vec::new(),
            hz: Vec::new(),
            alone: Vec::new(),
            sums: Vec::new(),
            note: "The arrows lie along one line: they don't make a basis.".into(),
        };
    }
    let (mt, ct, kt) = (
        transformed(&arrows, &m),
        transformed(&arrows, &c),
        transformed(&arrows, &k),
    );
    let names = if rail {
        ["v₁ᵀMv₁", "v₁ᵀKv₁", "v₁ᵀCv₁"]
    } else {
        ["VᵀMV", "VᵀKV", "VᵀCV"]
    };
    let (mr, cr, kr) = (rows_of(&mt), rows_of(&ct), rows_of(&kt));
    let shown = vec![
        matrix(names[0], "kg", &mr, q, q, true),
        matrix(names[1], "N/m", &kr, q, q, true),
        matrix(names[2], "N·s/m", &cr, q, q, true),
    ];
    let alone: Vec<f64> = (0..arrows.len())
        .map(|i| (kr[i][i] / mr[i][i]).sqrt() / (2.0 * std::f64::consts::PI))
        .collect();
    if rail {
        let f = alone[0];
        let low = s.modes().0[0];
        let (mm, kk) = (mr[0][0], kr[0][0]);
        let sums = vec![
            format!(
                "ω² = v₁ᵀKv₁ / v₁ᵀMv₁ = {} / {} = {} (rad/s)²",
                sig(kk, 4),
                sig(mm, 4),
                sig(kk / mm, 4)
            ),
            format!("f = √{} / 2π = {} Hz", sig(kk / mm, 4), sig(f, 4)),
        ];
        let note = format!(
            "One coordinate, one oscillator, one sine{}: {} the system's lowest, {} Hz. One arrow never comes in \
             below it.",
            if s.c > 0.0 { " dying away" } else { "" },
            above(f, low),
            sig(low, 4)
        );
        return MatricesView {
            given,
            basis,
            matrices: shown,
            hz: vec![f],
            alone,
            sums,
            note,
        };
    }
    let hz = frequencies(&mt, &kt);
    let both = hz.iter().map(|f| sig(*f, 4)).collect::<Vec<_>>().join(" and ");
    let mut sums = vec![format!("Both arrows: det(VᵀKV − ω²VᵀMV) = 0 gives {both} Hz")];
    for (i, sub) in ["₁", "₂"].iter().enumerate() {
        sums.push(format!(
            "v{sub} kept alone: {} / {} → {} Hz",
            sig(kr[i][i], 4),
            sig(mr[i][i], 4),
            sig(alone[i], 4)
        ));
    }
    let (m_c, k_c) = (coupled(&mr), coupled(&kr));
    let what = match (m_c, k_c) {
        (false, false) => "VᵀMV and VᵀKV diagonal: these arrows lie along the modes.",
        (false, true) => "Only VᵀKV couples: through the springs (static coupling).",
        (true, false) => "Only VᵀMV couples: through the masses (dynamic coupling).",
        (true, true) => "Both couple: through the springs and the masses.",
    };
    let kept = if !(m_c || k_c) {
        "Each arrow alone gives the same: nothing is left out."
    } else {
        "An arrow alone leaves the coupling out, and misses."
    };
    let note = format!("{what} {kept} {}", damping_note(s.c, m_c || k_c, coupled(&cr)));
    MatricesView {
        given,
        basis,
        matrices: shown,
        hz,
        alone,
        sums,
        note,
    }
}

/// What C adds to the note: a hint while there's none; whether the arrows uncouple it too.
fn damping_note(c: f64, mk_coupled: bool, c_coupled: bool) -> &'static str {
    if c == 0.0 {
        return "No dampers yet, so C is zero: add some (Each damper c) and see whether VᵀCV uncouples too.";
    }
    if !c_coupled {
        return if !mk_coupled {
            "VᵀCV is diagonal too."
        } else {
            "VᵀCV happens to be diagonal."
        };
    }
    if !mk_coupled {
        return "But VᵀCV isn't diagonal: the dampers still couple the coordinates. The damping isn't proportional \
                (the dampers' forces in one mode push on the other), and no choice of arrows uncouples all three.";
    }
    "VᵀCV couples too."
}

/// How far a one-arrow frequency is above the system's lowest, in words.
fn above(f: f64, low: f64) -> String {
    let gap = f / low - 1.0;
    if gap < 5e-5 {
        "exactly".into()
    } else {
        format!("{} % above", sig(100.0 * gap, 2))
    }
}

/// q (a row a sample) for the displacements `x` (a row a sample): x = Vq; on a rail, q₁ along v₁ alone.
pub fn coordinates(v: &M2, rail: bool, x: &[[f64; 2]]) -> Vec<Vec<f64>> {
    if rail {
        let u = column(v, 0);
        let uu = u[0] * u[0] + u[1] * u[1];
        return x.iter().map(|p| vec![(p[0] * u[0] + p[1] * u[1]) / uu]).collect();
    }
    if singular(v) {
        return x.iter().map(|_| vec![f64::NAN, f64::NAN]).collect();
    }
    x.iter().map(|p| solve(v, p).to_vec()).collect()
}

/// The energy along each arrow and the cross term.
#[derive(Clone, Debug, PartialEq)]
pub struct Shares {
    pub own: Vec<Vec<f64>>, // J: the motion along each arrow's, ½m̃ᵢᵢq̇ᵢ² + ½k̃ᵢᵢqᵢ²
    pub coupling: Vec<f64>, // J: the cross term m̃₁₂q̇₁q̇₂ + k̃₁₂q₁q₂
    pub note: String,
}

/// The energy of the motion along each arrow and the cross term, for the samples' x and v.
pub fn shares(s: &TwoMass, v: &M2, rail: bool, x: &[[f64; 2]], vel: &[[f64; 2]]) -> Shares {
    let (m, c, k) = s.matrices();
    let arrows = arrows_of(v, rail);
    let (q, qd) = (coordinates(v, rail, x), coordinates(v, rail, vel));
    let (mt, kt) = (rows_of(&transformed(&arrows, &m)), rows_of(&transformed(&arrows, &k)));
    let own: Vec<Vec<f64>> = (0..arrows.len())
        .map(|i| {
            q.iter()
                .zip(&qd)
                .map(|(a, b)| 0.5 * mt[i][i] * b[i] * b[i] + 0.5 * kt[i][i] * a[i] * a[i])
                .collect()
        })
        .collect();
    if arrows.len() == 1 {
        return Shares {
            own,
            coupling: vec![0.0; x.len()],
            note: "With one arrow the masses move along one line, and all the energy is in that motion.".into(),
        };
    }
    let coupling = q
        .iter()
        .zip(&qd)
        .map(|(a, b)| mt[0][1] * b[0] * b[1] + kt[0][1] * a[0] * a[1])
        .collect();
    let mk = coupled(&mt) || coupled(&kt);
    let note = if !mk && s.c > 0.0 && coupled(&rows_of(&transformed(&arrows, &c))) {
        "No cross term in the stored energy, but VᵀCV couples: the dampers' forces still pass energy between the \
         motion along v₁ and along v₂ as it dies away."
    } else if !mk {
        "Uncoupled: the energy in the motion along each arrow stays there, and none passes across."
    } else {
        "Coupled: the cross term swings above and below zero, and with it energy passes back and forth between the \
         motion along v₁ and along v₂."
    };
    Shares {
        own,
        coupling,
        note: note.into(),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Bar {
    pub name: String,
    pub bottom: f64, // J
    pub top: f64,    // J: below `bottom` for a negative cross term
    pub role: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EnergySum {
    pub bars: Vec<Bar>,
    pub y_top: f64, // J: the window's largest sum
}

/// The Coupling tab's bars now (the window's last sample): each piece stacked on the last, and the stored energy.
pub fn energy_sum(sh: &Shares) -> EnergySum {
    if sh.own.is_empty() || sh.own[0].is_empty() {
        return EnergySum {
            bars: Vec::new(),
            y_top: 1e-3,
        };
    }
    let own: Vec<f64> = sh.own.iter().map(|e| e[e.len() - 1]).collect();
    let (mut bars, mut level) = (Vec::new(), 0.0);
    for (i, e) in own.iter().enumerate() {
        bars.push(Bar {
            name: format!("along v{}", ["₁", "₂"][i]),
            bottom: level,
            top: level + e,
            role: format!("mass.{i}"),
        });
        level += e;
    }
    if own.len() > 1 {
        let cross = sh.coupling[sh.coupling.len() - 1];
        bars.push(Bar {
            name: "cross term".into(),
            bottom: level,
            top: level + cross,
            role: "grey".into(),
        });
        level += cross;
    }
    bars.push(Bar {
        name: "stored".into(),
        bottom: 0.0,
        top: level,
        role: "strong".into(),
    });
    let n = sh.own[0].len();
    let pieces: Vec<f64> = (0..n).map(|j| sh.own.iter().map(|e| e[j]).sum()).collect();
    // NumPy's max lets a NaN through (arrows that make no basis), and so does Python's max(nan, 1e-6)
    let values = pieces.iter().chain(&sh.coupling);
    let y_top = if values.clone().any(|v| v.is_nan()) {
        f64::NAN
    } else {
        let peak = pieces
            .iter()
            .zip(&sh.coupling)
            .fold(f64::NEG_INFINITY, |m, (p, c)| m.max(*p).max(p + c));
        1.08 * peak.max(1e-6)
    };
    EnergySum { bars, y_top }
}

/// One of the Coupling tab's energy triangles: the two pieces of the motion as vectors scaled so that ½|a|² is a
/// piece's energy, the second from the first's tip.
#[derive(Clone, Debug, PartialEq)]
pub struct Triangle {
    pub title: &'static str,
    pub a: [f64; 2],
    pub b: [f64; 2],
    pub apart: Option<f64>,
    pub cross: f64,
    pub span: f64,
    pub lines: Vec<[f64; 2]>,
}

/// A symmetric positive 2 × 2 matrix's square root: (A + √det I) / √(tr + 2√det).
fn sqrtm(a: &M2) -> M2 {
    let d = (a[0][0] * a[1][1] - a[0][1] * a[1][0]).max(0.0).sqrt();
    let t = (a[0][0] + a[1][1] + 2.0 * d).sqrt();
    if t == 0.0 {
        return [[0.0; 2]; 2];
    }
    [[(a[0][0] + d) / t, a[0][1] / t], [a[1][0] / t, (a[1][1] + d) / t]]
}

/// The kinetic and the potential energy's triangles for the samples' x and v, now being the last.
pub fn energy_triangles(s: &TwoMass, v: &M2, rail: bool, x: &[[f64; 2]], vel: &[[f64; 2]]) -> [Triangle; 2] {
    let (m, _, k) = s.matrices();
    let arrows = arrows_of(v, rail);
    let (q, qd) = (coordinates(v, rail, x), coordinates(v, rail, vel));
    let make = |title: &'static str, root: M2, c: &[Vec<f64>]| -> Triangle {
        let scaled: Vec<[f64; 2]> = arrows
            .iter()
            .map(|u| {
                [
                    root[0][0] * u[0] + root[0][1] * u[1],
                    root[1][0] * u[0] + root[1][1] * u[1],
                ]
            })
            .collect();
        let pa: Vec<[f64; 2]> = c.iter().map(|r| [r[0] * scaled[0][0], r[0] * scaled[0][1]]).collect();
        let pb: Vec<[f64; 2]> = if arrows.len() > 1 {
            c.iter().map(|r| [r[1] * scaled[1][0], r[1] * scaled[1][1]]).collect()
        } else {
            vec![[0.0; 2]; c.len()]
        };
        // NaN-propagating, as NumPy's max and Python's max(nan, 1e-6) are (arrows that make no basis)
        let reach = pa.iter().zip(&pb).fold(0.0f64, |r, (a, b)| {
            let (one, sum) = (a[0].hypot(a[1]), (a[0] + b[0]).hypot(a[1] + b[1]));
            if r.is_nan() || one.is_nan() || sum.is_nan() {
                f64::NAN
            } else {
                r.max(one).max(sum)
            }
        });
        let lines = scaled
            .iter()
            .filter(|u| u[0].hypot(u[1]) > 0.0)
            .map(|u| [u[0] / u[0].hypot(u[1]), u[1] / u[0].hypot(u[1])])
            .collect();
        let apart = (arrows.len() > 1).then(|| {
            let (u, w) = (scaled[0], scaled[1]);
            let cos = (u[0] * w[0] + u[1] * w[1]) / (u[0].hypot(u[1]) * w[0].hypot(w[1]));
            cos.clamp(-1.0, 1.0).acos().to_degrees()
        });
        let a = pa.last().copied().unwrap_or([0.0; 2]);
        let b = pb.last().copied().unwrap_or([0.0; 2]);
        Triangle {
            title,
            a,
            b,
            apart,
            cross: a[0] * b[0] + a[1] * b[1],
            span: if reach.is_nan() { reach } else { reach.max(1e-6) },
            lines,
        }
    };
    [
        make("Kinetic, through M", sqrtm(&m), &qd),
        make("Potential, through K", sqrtm(&k), &q),
    ]
}

/// A rail tried: its angle (°), its measured frequency (Hz), the system it belongs to, and when.
#[derive(Clone, Debug, PartialEq)]
pub struct RailPoint {
    pub angle: f64,
    pub hz: f64,
    pub key: [u64; 5],
    pub t: f64,
}

/// Each rail tried, its measured frequency at its angle: the One arrow tab's points. A rail within half a degree
/// of one already landed replaces it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RailRecorder {
    pub points: Vec<RailPoint>,
}

impl RailRecorder {
    pub fn clear(&mut self) {
        self.points.clear();
    }

    /// Land `hz` at `rail_angle`; true if the points changed.
    pub fn update(&mut self, rail_angle: f64, hz: f64, key: [u64; 5], t: f64) -> bool {
        let point = RailPoint {
            angle: rail_angle,
            hz,
            key,
            t,
        };
        for p in self.points.iter_mut() {
            if p.key == key && ((p.angle - rail_angle + 90.0).rem_euclid(180.0) - 90.0).abs() < 0.5 {
                if (p.hz - hz).abs() <= 1e-6 * hz {
                    return false;
                }
                *p = point;
                return true;
            }
        }
        self.points.push(point);
        true
    }

    pub fn current(&self, key: [u64; 5]) -> Vec<RailPoint> {
        self.points.iter().filter(|p| p.key == key).cloned().collect()
    }

    pub fn earlier(&self, key: [u64; 5]) -> Vec<RailPoint> {
        self.points.iter().filter(|p| p.key != key).cloned().collect()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RailView {
    pub points: (Vec<f64>, Vec<f64>), // (°, Hz)
    pub earlier: (Vec<f64>, Vec<f64>),
    pub quotient: (Vec<f64>, Vec<f64>),
    pub levels: Vec<f64>,
    pub mode_angles: Vec<f64>,
    pub now: Option<f64>,
    pub x_span: (f64, f64),
    pub y_span: (f64, f64),
    pub note: String,
}

/// The One arrow tab: its axes the same with the theory shown or not.
pub fn rail_view(
    s: &TwoMass,
    current: &[RailPoint],
    earlier: &[RailPoint],
    theory: bool,
    now: Option<f64>,
) -> RailView {
    let (m, _, k) = s.matrices();
    let (hz, shapes) = s.modes();
    let pts = (
        current.iter().map(|p| p.angle).collect(),
        current.iter().map(|p| p.hz).collect(),
    );
    let old = (
        earlier.iter().map(|p| p.angle).collect(),
        earlier.iter().map(|p| p.hz).collect(),
    );
    let y_top = 1.15 * hz[1].max(earlier.iter().map(|p| p.hz).fold(0.0, f64::max));
    let (mut levels, mut modes, mut quotient) = (Vec::new(), Vec::new(), (Vec::new(), Vec::new()));
    if theory {
        let a: Vec<f64> = (0..361).map(|i| 180.0 * i as f64 / 360.0).collect();
        let f = a.iter().map(|d| rayleigh_hz(&direction(*d), &m, &k)).collect();
        quotient = (a, f);
        levels = vec![hz[0], hz[1]];
        modes = vec![
            angle(&[shapes[0][0], shapes[1][0]]),
            angle(&[shapes[0][1], shapes[1][1]]),
        ];
    }
    let note = if current.is_empty() {
        "Keep one arrow (One arrow, under Basis), pluck the masses along it and turn it: each angle lands its \
         frequency here."
            .to_string()
    } else {
        // the first of the lowest and of the highest, as Python's min and max
        let low = current.iter().fold(&current[0], |a, p| if p.hz < a.hz { p } else { a });
        let high = current.iter().fold(&current[0], |a, p| if p.hz > a.hz { p } else { a });
        let fmt4 = |f: f64| fmt_with(f, "Hz", 4, "k", "n", false);
        let mut note = format!(
            "{} angle{} so far: the slowest at {}°, {}; the fastest at {}°, {}.",
            current.len(),
            if current.len() > 1 { "s" } else { "" },
            sig(low.angle, 3),
            fmt4(low.hz),
            sig(high.angle, 3),
            fmt4(high.hz)
        );
        let f1 = hz[0];
        if current.len() >= 3 && s.c == 0.0 {
            let gap = low.hz / f1 - 1.0;
            let where_ = if gap < 1e-3 {
                "right on it".to_string()
            } else {
                format!("{} % above it", sig(100.0 * gap, 2))
            };
            note += &format!(
                " The system's lowest frequency is {} Hz: no angle comes in below it, and the slowest is {where_}.",
                sig(f1, 4)
            );
        }
        if theory {
            note += &format!(
                " Rayleigh's quotient is never below f₁ = {} Hz nor above f₂ = {} Hz, and touches each along its mode.",
                sig(hz[0], 4),
                sig(hz[1], 4)
            );
        }
        note
    };
    RailView {
        points: pts,
        earlier: old,
        quotient,
        levels,
        mode_angles: modes,
        now,
        x_span: (-4.0, 184.0),
        y_span: (0.0, y_top),
        note,
    }
}
