//! State-space modes' views (`view_models/state_space.py`): what each panel shows, from the page's state and run, as
//! plain data. The planes' labels and coordinates (`labels`, `pairs`, `place`), the (x₁, x₂) plane's modes
//! (`x_plane`), the Matrices tab's steps (`matrices_view`) and pairs as shapes (`pair_shapes`, `snap`), the Sizes tab
//! (`sizes`), and the starts (`start_state`, `start_conditions`, `start_note`).
//!
//! Working on it: `tests/state_space_views.rs` holds each to `tests/golden/state_space_views.json`, texts exactly.

use std::f64::consts::PI;

use faer::c64;

use crate::bases::TwoMass;
use crate::bases_trials::MM;
use crate::state_modes::{
    self as sm, M4, StateMode, coordinates, coupling, guessed_mode, in_basis, own_frequency, passed, ratio,
    shape_columns, undamped_basis, undamped_modes,
};
use crate::state_space_trials::{
    ARROW, COMPLEX, EDGE, EMPTY, FLOOR, MASS, OWN, Own, REACH, REAL, SNAP, START_REACH, STARTS, STATE, UNDAMPED, ZERO,
};
use crate::text::number as sig;

const SUB: [&str; 4] = ["₁", "₂", "₃", "₄"];

pub fn modes(s: &TwoMass) -> Vec<StateMode> {
    let (m, c, k) = s.matrices();
    sm::state_modes(&m, &c, &k)
}

fn a_of(s: &TwoMass) -> M4 {
    let (m, c, k) = s.matrices();
    sm::a_matrix(&m, &c, &k)
}

/// Each mode of M and K's φ₂/φ₁: where your own shapes start.
pub fn undamped_ratios(s: &TwoMass) -> [c64; 2] {
    let (m, _, k) = s.matrices();
    let (_, v) = undamped_modes(&m, &k);
    [c64::new(v[1][0] / v[0][0], 0.0), c64::new(v[1][1] / v[0][1], 0.0)]
}

pub fn own_ratios(s: &TwoMass, own: Own) -> [c64; 2] {
    own.unwrap_or_else(|| undamped_ratios(s))
}

/// The basis `which` (MASS, UNDAMPED, STATE or OWN): your own keeps A's pair for a mode that doesn't swing.
pub fn basis_of(s: &TwoMass, which: usize, own: Own) -> M4 {
    let (m, c, k) = s.matrices();
    if which != OWN {
        return sm::basis(sm::BASES[which], &m, &c, &k);
    }
    let ratios = own_ratios(s, own);
    let ms = modes(s);
    let pairs = [0, 1].map(|r| {
        if ms[r].swings() {
            shape_columns(&m, &c, &k, ratios[r])
        } else {
            ms[r].columns
        }
    });
    sm::from_pairs(&pairs)
}

// ------------------------------------------------------------------ the planes

#[derive(Clone, Debug, PartialEq)]
pub struct PlaneLabels {
    pub title: String,
    pub x: String,
    pub y: String,
}

/// The two coordinate planes' titles and axes in the basis `which`.
pub fn labels(s: &TwoMass, which: usize) -> [PlaneLabels; 2] {
    let pl = |title: String, x: String, y: String| PlaneLabels { title, x, y };
    match which {
        MASS => {
            let (m, _, k) = s.matrices();
            [0, 1].map(|i| {
                let w = own_frequency(&m, &k, i);
                pl(
                    format!("Mass {}", i + 1),
                    format!("x{}", SUB[i]),
                    format!("ẋ{0}/ω̂{0}  (ω̂ = {1} rad/s)", SUB[i], sig(w, 3)),
                )
            })
        }
        UNDAMPED => [0, 1].map(|r| {
            pl(
                format!("Mode {} of M and K", r + 1),
                format!("q{}", SUB[r]),
                format!("q̇{0}/ω{0}", SUB[r]),
            )
        }),
        OWN => [0, 1].map(|r| {
            pl(
                format!("Your mode {}", r + 1),
                format!("w{}", SUB[2 * r]),
                format!("w{}", SUB[2 * r + 1]),
            )
        }),
        _ => {
            let ms = modes(s);
            [0, 1].map(|r| {
                let over = if ms[r].swings() { "" } else { ": overdamped" };
                pl(
                    format!("State-space mode {}{over}", r + 1),
                    format!("w{}", SUB[2 * r]),
                    format!("w{}", SUB[2 * r + 1]),
                )
            })
        }
    }
}

/// The coordinates w = B⁻¹z (mm) of each sample (x and v, m and m/s, a row each): pairs adjacent.
pub fn pairs(b: &M4, x: &[[f64; 2]], v: &[[f64; 2]]) -> Vec<[f64; 4]> {
    let z: Vec<[f64; 4]> = x.iter().zip(v).map(|(x, v)| [x[0], x[1], v[0], v[1]]).collect();
    coordinates(b, &z).into_iter().map(|w| w.map(|u| u * MM)).collect()
}

/// The state (x, v) with pair `pair`'s coordinates set to (a, b) (mm), the other pair's kept as in `w` (mm).
pub fn place(b: &M4, w: &[f64; 4], pair: usize, a: f64, bb: f64) -> ([f64; 2], [f64; 2]) {
    let mut w = *w;
    w[2 * pair] = a;
    w[2 * pair + 1] = bb;
    let z: [f64; 4] = std::array::from_fn(|i| (0..4).map(|j| b[i][j] * w[j] / MM).sum());
    ([z[0], z[1]], [z[2], z[3]])
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModeShape {
    pub re: [f64; 2],                  // Re ψ's tip (mm, drawn ARROW long a unit)
    pub im: [f64; 2],                  // Im ψ's tip (mm)
    pub ellipse: (Vec<f64>, Vec<f64>), // the path a mode alone traces (mm)
    pub swings: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct XPlane {
    pub shapes: Vec<ModeShape>,
    pub span: f64, // mm
    pub note: String,
}

/// How far (°) a phase between the masses is from in step (0) or opposed (180).
fn off_line(phase: f64) -> f64 {
    (phase + 90.0).rem_euclid(180.0) - 90.0
}

/// The (x₁, x₂) plane's still parts: each mode's Re ψ and Im ψ, and its ellipse.
pub fn x_plane(s: &TwoMass) -> XPlane {
    let ms = modes(s);
    let theta: Vec<f64> = (0..121).map(|i| 2.0 * PI * f64::from(i) / 120.0).collect();
    let shapes = ms
        .iter()
        .map(|m| {
            let p = m.shape.map(|v| v * (ARROW * MM));
            let ellipse = if m.swings() {
                let path = |q: c64| theta.iter().map(|t| q.re * t.cos() - q.im * t.sin()).collect();
                (path(p[0]), path(p[1]))
            } else {
                (vec![-p[0].re, p[0].re], vec![-p[1].re, p[1].re])
            };
            ModeShape {
                re: [p[0].re, p[1].re],
                im: [p[0].im, p[1].im],
                ellipse,
                swings: m.swings(),
            }
        })
        .collect();
    let phases: Vec<f64> = ms
        .iter()
        .filter(|m| m.swings())
        .map(|m| off_line(m.phase()).abs())
        .collect();
    let most = phases.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let note = if phases.is_empty() {
        "Both modes overdamped: no swing, each a pair of decays along its two real shapes.".to_string()
    } else if most < 0.05 {
        "Each mode's shape is real: alone, a mode swings back and forth along a line, the masses in step.".to_string()
    } else {
        format!(
            "The shapes are complex: Re ψ and Im ψ point apart, and a mode alone traces an ellipse, the masses {}° \
             out of step at most.",
            sig(most, 2)
        )
    };
    XPlane {
        shapes,
        span: REACH * MM,
        note,
    }
}

// ------------------------------------------------------------------ the matrices

#[derive(Clone, Debug, PartialEq)]
pub struct Grid {
    pub symbol: String,
    pub unit: String,
    pub entries: Vec<Vec<String>>,
    pub marked: Vec<Vec<bool>>, // a coupling term (off the diagonal blocks, not zero)
    pub blocks: bool,           // drawn as 2 × 2 blocks (a matrix in a paired basis)
    pub rows: Vec<String>,
    pub cols: Vec<String>,
    pub row_groups: Vec<&'static str>, // the block each row and column is in, for its tint
    pub col_groups: Vec<&'static str>,
    pub lit: Option<usize>, // the pair whose columns are lit (the shape being dragged)
}

#[derive(Clone, Debug, PartialEq)]
pub struct MatricesView {
    pub given: [Grid; 3], // M, C, K
    pub state: Grid,      // A
    pub basis: Grid,      // T (or Y)
    pub product: Grid,    // T⁻¹AT (or Y⁻¹AY)
    pub modes: Vec<String>,
    pub coupled: bool,
    pub note: String,
}

/// A complex number to 3 figures: 0.937 - 0.073i, 15.2i, 0.349.
pub fn complex_text(z: c64) -> String {
    let cut = 1e-9 * z.norm().max(1e-300);
    let re = if z.re.abs() > cut { z.re } else { 0.0 };
    let im = if z.im.abs() > cut { z.im } else { 0.0 };
    if im == 0.0 {
        return sig(re, 3);
    }
    if re == 0.0 {
        return format!("{}i", sig(im, 3));
    }
    format!(
        "{} {} {}i",
        sig(re, 3),
        if im > 0.0 { "+" } else { "-" },
        sig(im.abs(), 3)
    )
}

/// A matrix's entry to 3 figures, a part under ZERO of the matrix's largest dropped (0 if both are).
fn entry(a: c64, scale: f64) -> String {
    let re = if a.re.abs() >= ZERO * scale { a.re } else { 0.0 };
    let im = if a.im.abs() >= ZERO * scale { a.im } else { 0.0 };
    if re != 0.0 || im != 0.0 {
        complex_text(c64::new(re, im))
    } else {
        "0".to_string()
    }
}

#[allow(clippy::too_many_arguments)]
fn grid(
    symbol: &str,
    unit: &str,
    a: &[Vec<c64>],
    rows: &[String],
    cols: &[String],
    groups: (&[&'static str], &[&'static str]),
    blocks: bool,
    coupling: bool,
) -> Grid {
    let largest = a.iter().flatten().fold(0.0f64, |m, v| m.max(v.norm()));
    let scale = if largest > 0.0 { largest } else { 1.0 };
    Grid {
        symbol: symbol.into(),
        unit: unit.into(),
        entries: a
            .iter()
            .map(|row| row.iter().map(|v| entry(*v, scale)).collect())
            .collect(),
        marked: a
            .iter()
            .enumerate()
            .map(|(i, row)| {
                row.iter()
                    .enumerate()
                    .map(|(j, v)| coupling && blocks && i / 2 != j / 2 && v.norm() >= ZERO * scale)
                    .collect()
            })
            .collect(),
        blocks,
        rows: rows.to_vec(),
        cols: cols.to_vec(),
        row_groups: groups.0.to_vec(),
        col_groups: groups.1.to_vec(),
        lit: None,
    }
}

fn real2(a: &[[f64; 2]; 2]) -> Vec<Vec<c64>> {
    a.iter()
        .map(|r| r.iter().map(|v| c64::new(*v, 0.0)).collect())
        .collect()
}

fn real4(a: &M4) -> Vec<Vec<c64>> {
    a.iter()
        .map(|r| r.iter().map(|v| c64::new(*v, 0.0)).collect())
        .collect()
}

fn strings(names: &[&str]) -> Vec<String> {
    names.iter().map(|s| s.to_string()).collect()
}

const BY_MASS: [&str; 2] = ["i", "b"]; // M, C, K: a block a mass
const BY_HALF: [&str; 4] = ["i", "i", "b", "b"]; // A: displacements, then velocities; T⁻¹AT: a block a pair
const PLAIN: [&str; 4] = ["q", "q", "q", "q"]; // T: one tint, it's a basis, not a map

/// The four coordinates' short names in the basis `which`, pairs adjacent (the planes' axes).
pub fn names(s: &TwoMass, which: usize) -> Vec<String> {
    labels(s, which)
        .into_iter()
        .flat_map(|p| [p.x, p.y.split("  ").next().unwrap_or_default().to_string()])
        .collect()
}

pub fn mode_line(r: usize, m: &StateMode) -> String {
    if m.swings() {
        return format!(
            "Mode {}: λ = {} ± {}i /s: f = {} Hz, ζ = {} %",
            r + 1,
            sig(m.sigma(), 3),
            sig(m.omega(), 4),
            sig(m.omega() / (2.0 * PI), 4),
            sig(100.0 * m.zeta(), 3)
        );
    }
    let [a, b] = m.eigenvalues;
    format!(
        "Mode {}: λ = {} and {} /s: overdamped, two decays, no swing",
        r + 1,
        sig(a.re, 3),
        sig(b.re, 3)
    )
}

/// Each pair of the basis `which` is Re and Im of a complex [ψ; λψ]: all but an overdamped mode's.
pub fn pairs_swing(s: &TwoMass, which: usize) -> [bool; 2] {
    let ms = modes(s);
    [0, 1].map(|r| !(which == STATE || which == OWN) || ms[r].swings())
}

/// The coordinates p = Y⁻¹z written complex: p and p̄ a swinging pair, an overdamped mode's two real ones kept.
pub fn complex_names(s: &TwoMass, which: usize) -> Vec<String> {
    let real = names(s, which);
    pairs_swing(s, which)
        .into_iter()
        .enumerate()
        .flat_map(|(r, swings)| {
            if swings {
                vec![format!("p{}", SUB[r]), format!("p̄{}", SUB[r])]
            } else {
                real[2 * r..2 * r + 2].to_vec()
            }
        })
        .collect()
}

/// Y⁻¹AY for a complex Y (4 × 4), by Gaussian elimination with partial pivoting.
fn complex_in_basis(y: &[[c64; 4]; 4], a: &M4) -> [[c64; 4]; 4] {
    let mut l: [[c64; 4]; 4] = *y;
    let mut r: [[c64; 4]; 4] =
        std::array::from_fn(|i| std::array::from_fn(|j| (0..4).map(|k| y[k][j] * a[i][k]).sum()));
    for col in 0..4 {
        let p = (col..4)
            .max_by(|&i, &j| l[i][col].norm().total_cmp(&l[j][col].norm()))
            .unwrap_or(col);
        l.swap(col, p);
        r.swap(col, p);
        for i in col + 1..4 {
            let f = l[i][col] / l[col][col];
            for j in 0..4 {
                let (lc, rc) = (l[col][j], r[col][j]);
                l[i][j] -= f * lc;
                r[i][j] -= f * rc;
            }
        }
    }
    let mut x = [[c64::new(0.0, 0.0); 4]; 4];
    for i in (0..4).rev() {
        for j in 0..4 {
            let s: c64 = (i + 1..4).map(|k| l[i][k] * x[k][j]).sum();
            x[i][j] = (r[i][j] - s) / l[i][i];
        }
    }
    x
}

/// The steps from M, C, K to A in the basis `which`, written real (T) or complex (Y), and what they say.
pub fn matrices_view(s: &TwoMass, which: usize, own: Own, lit: Option<usize>, written: usize) -> MatricesView {
    let (m, c, k) = s.matrices();
    let a = a_of(s);
    let b = basis_of(s, which, own);
    let ab = in_basis(&b, &a);
    let x = strings(&["x₁", "x₂"]);
    let state_names = strings(&["x₁", "x₂", "ẋ₁", "ẋ₂"]);
    let mass_groups = (&BY_MASS[..], &BY_MASS[..]);
    let given = [
        grid("M", "kg", &real2(&m), &x, &x, mass_groups, false, true),
        grid("C", "N·s/m", &real2(&c), &x, &x, mass_groups, false, true),
        grid("K", "N/m", &real2(&k), &x, &x, mass_groups, false, true),
    ];
    let mut w = names(s, which);
    let coupled = coupling(&ab) >= ZERO;
    let ms = modes(s);
    let mut note = match which {
        MASS if coupled => "Each mass's own coordinates: the springs and dampers both couple them (in red).",
        MASS => "Each mass's own coordinates, and nothing couples them: no coupling spring, no dampers between.",
        UNDAMPED if coupled => {
            "The modes of M and K: the springs no longer couple them, but the dampers still do (in red): the damping \
             isn't proportional: the dampers' forces in one mode push on the other."
        }
        UNDAMPED if s.c > 0.0 => {
            "The modes of M and K, and uncoupled: the damping is proportional, so the dampers' forces in one mode \
             don't push on the other."
        }
        UNDAMPED => "The modes of M and K, and uncoupled: no dampers to couple them.",
        OWN if coupled => {
            "Your own shapes: each mode's pair is A's own (no red under its columns) only where its shape is."
        }
        OWN => "Your own shapes are A's own modes: T⁻¹AT is two blocks, nothing red.",
        _ if ms.iter().all(StateMode::swings) => {
            "A's own modes: uncoupled whatever the dampers, one 2×2 block a mode, σ on its diagonal and ω off it."
        }
        _ => "A's own modes: uncoupled whatever the dampers; an overdamped mode's block is its two decay rates.",
    }
    .to_string();
    let (mut t, mut tb, mut symbol) = (real4(&b), real4(&ab), "T");
    if written == COMPLEX {
        let y = sm::complex_columns(&b, pairs_swing(s, which));
        tb = complex_in_basis(&y, &a).iter().map(|r| r.to_vec()).collect();
        t = y.iter().map(|r| r.to_vec()).collect();
        symbol = "Y";
        w = complex_names(s, which);
        note = note.replace("T⁻¹AT", "Y⁻¹AY");
        if which == STATE {
            note = "A's own modes, written complex: Y⁻¹AY is diagonal whatever the dampers, each mode's λ and λ̄ (an \
                    overdamped mode's two decay rates)."
                .to_string();
        }
    }
    let half = (&BY_HALF[..], &BY_HALF[..]);
    let mut basis = grid(symbol, "", &t, &state_names, &w, (&PLAIN[..], &PLAIN[..]), true, false);
    basis.lit = lit;
    let mut product = grid(&format!("{symbol}⁻¹A{symbol}"), "", &tb, &w, &w, half, true, true);
    product.lit = lit;
    MatricesView {
        given,
        state: grid("A", "", &real4(&a), &state_names, &state_names, half, false, true),
        basis,
        product,
        modes: ms.iter().enumerate().map(|(r, m)| mode_line(r, m)).collect(),
        coupled,
        note,
    }
}

// ------------------------------------------------------------------ the Sizes tab

#[derive(Clone, Debug, PartialEq)]
pub struct Sizes {
    pub undamped: [Vec<f64>; 2], // each undamped mode's pair's size (mm) a sample
    pub state: [Vec<f64>; 2],    // each state-space mode's
    pub note: String,
}

/// Each pair's size, √(a² + b²) (mm, at least FLOOR), in both modal bases.
pub fn sizes(s: &TwoMass, x: &[[f64; 2]], v: &[[f64; 2]]) -> Sizes {
    let (m, _, k) = s.matrices();
    let floor = FLOOR * MM;
    let each = |b: &M4| -> [Vec<f64>; 2] {
        let w = pairs(b, x, v);
        [0, 1].map(|r| w.iter().map(|u| u[2 * r].hypot(u[2 * r + 1]).max(floor)).collect())
    };
    Sizes {
        undamped: each(&undamped_basis(&m, &k)),
        state: each(&basis_of(s, STATE, None)),
        note: sizes_note(s),
    }
}

/// What the Sizes tab shows for this system.
pub fn sizes_note(s: &TwoMass) -> String {
    let (m, _, k) = s.matrices();
    let ms = modes(s);
    let rates: Vec<String> = ms
        .iter()
        .enumerate()
        .filter(|(_, m)| m.swings())
        .map(|(r, m)| format!("mode {} at σ = {} /s", r + 1, sig(m.sigma(), 3)))
        .collect();
    let coupled = coupling(&in_basis(&undamped_basis(&m, &k), &a_of(s))) >= ZERO;
    let first = if coupled {
        "In the modes of M and K the dampers pass motion between the pairs: start one alone and the other's size \
         climbs from nothing."
    } else {
        "In the modes of M and K nothing passes between the pairs here: the damping is proportional."
    };
    let second = if rates.is_empty() {
        " In the state-space modes each pair decays on its own.".to_string()
    } else {
        format!(
            " In the state-space modes each pair shrinks on its own as e^(σt), a straight line on this log axis: {}.",
            rates.join(", ")
        )
    };
    format!("{first}{second}")
}

// ------------------------------------------------------------------ a mode's phase

/// How a swinging mode's masses move together: exactly in step or opposed (ψ real), or m₂ lagging or leading m₁.
pub fn phase_note(m: &StateMode) -> String {
    let phase = m.phase();
    let (ideal, kind) = if phase.abs() < 90.0 {
        ("0°", "in step")
    } else {
        ("180°", "opposed")
    };
    if off_line(phase).abs() < 0.05 {
        return format!("Real: the masses move exactly {kind}, as the mode of M and K.");
    }
    let way = if phase < 0.0 { "lags" } else { "leads" };
    format!(
        "Complex: m₂ {way} m₁ by {}°, not the {ideal} of moving {kind}, so the masses don't reach their peaks \
         together.",
        sig(phase.abs(), 3)
    )
}

// ------------------------------------------------------------------ the starts

/// Where a start (`STARTS`) puts the masses: (x m, v m/s), the farther mass START_REACH out.
pub fn start_state(s: &TwoMass, start: usize) -> ([f64; 2], [f64; 2]) {
    let (m, c, k) = s.matrices();
    if start == 4 {
        return ([START_REACH, 0.0], [0.0, 0.0]);
    }
    if start < 2 {
        let (_, v) = undamped_modes(&m, &k);
        let x = [v[0][start], v[1][start]];
        let f = START_REACH / x[0].abs().max(x[1].abs());
        return ([x[0] * f, x[1] * f], [0.0, 0.0]);
    }
    let mode = &sm::state_modes(&m, &c, &k)[start - 2];
    let z: [f64; 4] = std::array::from_fn(|i| mode.columns[i][0]);
    let f = START_REACH / z[0].abs().max(z[1].abs());
    ([z[0] * f, z[1] * f], [z[2] * f, z[3] * f])
}

/// Two numbers to 3 figures, a rounding error's (under a nanometer) printed as 0.
fn pair_text(values: &[f64], scale: f64) -> String {
    let [a, b] = [values[0] * scale, values[1] * scale].map(|u| if u.abs() > 1e-6 { u } else { 0.0 });
    format!("({}, {})", sig(a, 3), sig(b, 3))
}

/// A start's initial conditions, x (mm) and ẋ (mm/s), and how it sets the masses going (the buttons' tips).
pub fn start_conditions(s: &TwoMass, start: usize) -> String {
    let (x, v) = start_state(s, start);
    let how = if start == 4 {
        "from rest"
    } else if start < 2 {
        "displaced along the mode's shape, from rest"
    } else if v[0].abs().max(v[1].abs()) > 1e-9 {
        "displaced along Re ψ and already moving, as the damped mode moves"
    } else {
        "displaced along the mode's shape, from rest: with no damping, the mode of M and K itself"
    };
    format!("x = {} mm, ẋ = {} mm/s: {how}.", pair_text(&x, MM), pair_text(&v, MM))
}

/// The last start: its name, its initial conditions, and where it puts each pair in the planes' basis (mm).
pub fn start_note(s: &TwoMass, start: usize, which: usize, own: Own) -> String {
    let (x, v) = start_state(s, start);
    let w = pairs(&basis_of(s, which, own), &[x], &[v])[0];
    format!(
        "{}: {} On the planes: {} and {} mm.",
        STARTS[start],
        start_conditions(s, start),
        pair_text(&w[..2], 1.0),
        pair_text(&w[2..], 1.0)
    )
}

// ------------------------------------------------------------------ the pairs as shapes

#[derive(Clone, Debug, PartialEq)]
pub struct PairShape {
    pub title: String,
    pub span: f64,              // the plot's half-width (m₁'s part's units)
    pub m1: [f64; 2],           // m₁'s arrow's tip as drawn
    pub m1_cut: bool,           // m₁'s arrow runs on off the plot (to 1)
    pub m2: [f64; 2],           // m₂'s: ψ₂/ψ₁ (or the unit along Re, where m₁ doesn't move)
    pub start: Option<f64>,     // dashed: the mode of M and K's ψ₂/ψ₁
    pub movable: bool,          // yours, and A's mode swings: m₂'s arrow is dragged
    pub closeness: Option<f64>, // yours: how near A's own, 0 to 1
    pub columns: String,
    pub note: String,
}

pub const SHAPE_TITLES: [&str; 4] = [
    "Each mass's pair as a shape",
    "The modes of M and K as shapes",
    "The state-space modes' shapes",
    "Your own shapes",
];
pub const SHAPE_KEYS: [&str; 4] = [
    "m₁'s part along Re, m₂'s beside it.",
    "m₁'s part along Re, m₂'s beside it.",
    "m₁'s part along Re, m₂'s beside it. Dashed: the mode of M and K's.",
    "Drag m₂'s arrow. Dashed: where it started.",
];

/// Mode r's plot's half-width: room round the mode of M and K's ψ₂/ψ₁.
pub fn own_span(s: &TwoMass, r: usize) -> f64 {
    (1.5 * undamped_ratios(s)[r].norm()).max(0.1)
}

/// Where a drag to `at` puts mode r's ratio: kept within its plot, and onto A's own if within SNAP of it.
pub fn snap(s: &TwoMass, r: usize, at: c64) -> c64 {
    let span = own_span(s, r);
    let at = c64::new(at.re.clamp(-span, span), at.im.clamp(-span, span));
    let truth = ratio(&modes(s)[r]);
    if (at - truth).norm() <= SNAP * span { truth } else { at }
}

/// Each pair of the basis `which` as a shape, the ψ and λ that make its columns, and what it passes on.
pub fn pair_shapes(s: &TwoMass, which: usize, own: Own, written: usize) -> [PairShape; 2] {
    let (m, c, k) = s.matrices();
    let a = a_of(s);
    let ab = in_basis(&basis_of(s, which, own), &a);
    let names_ = if written == REAL {
        names(s, which)
    } else {
        complex_names(s, which)
    };
    let phi = undamped_ratios(s);
    let (omega, v) = undamped_modes(&m, &k);
    let ms = modes(s);
    let first = (which == OWN).then(|| in_basis(&basis_of(s, OWN, None), &a));
    let tz = ["T", "Y"][written];
    [0, 1].map(|r| {
        let other = 2 - r;
        let cols = format!("{} and {}", names_[2 * r], names_[2 * r + 1]);
        let share = passed(&ab, r);
        let found = share < ZERO;
        let mut span = own_span(s, r);
        let mut start = None;
        let mut closeness = None;
        let mut movable = false;
        let (psi, lam, title, note): ([c64; 2], c64, String, String);
        if which == MASS {
            let mut p = [c64::new(0.0, 0.0); 2];
            p[r] = c64::new(1.0, 0.0);
            psi = p;
            lam = c64::new(0.0, own_frequency(&m, &k, r));
            span = 1.2;
            title = format!("Mass {}", r + 1);
            note = format!(
                "m{} alone: the other mass doesn't move in this pair, so it isn't a mode. The springs and dampers \
                 pass its motion to the other pair, up to {} % of A's largest term.",
                SUB[r],
                sig(100.0 * share, 2)
            );
        } else if which == UNDAMPED {
            psi = [c64::new(v[0][r], 0.0), c64::new(v[1][r], 0.0)];
            lam = c64::new(0.0, omega[r]);
            title = format!("Mode {}", r + 1);
            let kind = if phi[r].re > 0.0 { "in step" } else { "opposed" };
            let rest = if found {
                format!("Its pair passes nothing to mode {other}'s: the damping is proportional, or there is none.")
            } else {
                format!(
                    "Through the dampers it passes motion to mode {other}'s pair, up to {} % of A's largest term \
                     (the red in its columns).",
                    sig(100.0 * share, 2)
                )
            };
            note = format!("Real: the masses exactly {kind}, as the last page's mode. {rest}");
        } else {
            let md = &ms[r];
            if which == STATE || !md.swings() {
                psi = md.shape;
                lam = md.eigenvalues[0];
                start = Some(phi[r].re);
                title = if which == STATE {
                    format!("Mode {}", r + 1)
                } else {
                    format!("Your mode {}", r + 1)
                };
                note = if md.swings() {
                    format!(
                        "{} A's own mode {}: its pair passes nothing to mode {other}'s.",
                        phase_note(md),
                        r + 1
                    )
                } else {
                    format!(
                        "Mode {} is overdamped: its pair is A's own, two real decays, and passes nothing on.",
                        r + 1
                    )
                };
            } else {
                (psi, lam) = guessed_mode(&m, &c, &k, own_ratios(s, own)[r]);
                start = Some(phi[r].re);
                movable = true;
                title = format!("Your mode {}", r + 1);
                let first = first.as_ref().expect("worked out for your own basis");
                let share0 = passed(first, r);
                let empty = share0.max(EMPTY);
                closeness = Some(if found {
                    1.0
                } else {
                    ((empty / share).log10() / 3.0).clamp(0.0, 1.0)
                });
                note = if found {
                    format!(
                        "A's own mode {}: its pair passes nothing to mode {other}'s, and the red in its columns is \
                         gone.",
                        r + 1
                    )
                } else {
                    format!(
                        "Its pair passes motion to mode {other}'s, up to {} % of A's largest term (the red in its \
                         columns).",
                        sig(100.0 * share, 2)
                    )
                };
            }
        }
        let (mut m1, mut m2, mut where_) = (0.0, [(EDGE * span).min(1.0), 0.0], String::new());
        if psi[0].norm() > 1e-12 && psi[1].norm() > 1e-12 {
            let rho = psi[1] / psi[0];
            m1 = (EDGE * span).min(1.0);
            m2 = [rho.re, rho.im];
            let im = if rho.im.abs() > 1e-9 * rho.norm() { rho.im } else { 0.0 }; // a real shape's round-off
            let angle = im.atan2(rho.re).to_degrees();
            where_ = format!("m₂/m₁ = {} at {}°. ", sig(rho.norm(), 3), sig(angle, 3));
        }
        if psi[1].norm() <= 1e-12 {
            m1 = (EDGE * span).min(1.0);
            m2 = [0.0, 0.0];
        }
        let columns = if (which == STATE || which == OWN) && !ms[r].swings() {
            let [ea, eb] = ms[r].eigenvalues;
            format!(
                "{tz}'s {cols}: its two real eigenvectors [ψ; λψ], one for each decay rate, λ = {} and {} /s: rows \
                 x₁, x₂ are ψ, rows ẋ₁, ẋ₂ are λψ.",
                complex_text(ea),
                complex_text(eb)
            )
        } else {
            let vel = [lam * psi[0], lam * psi[1]];
            let are = if written == REAL {
                "are Re and Im of [ψ; λψ]"
            } else {
                "are y = [ψ; λψ] and its conjugate ȳ"
            };
            format!(
                "{tz}'s {cols} {are}, with λ = {} /s. Rows x₁, x₂: ψ = ({}, {}). Rows ẋ₁, ẋ₂: λψ = ({}, {}).",
                complex_text(lam),
                complex_text(psi[0]),
                complex_text(psi[1]),
                complex_text(vel[0]),
                complex_text(vel[1])
            )
        };
        PairShape {
            title,
            span,
            m1: [m1, 0.0],
            m1_cut: 0.0 < m1 && m1 < 1.0,
            m2,
            start,
            movable,
            closeness,
            columns,
            note: format!("{where_}{note}"),
        }
    })
}
