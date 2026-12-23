//! A string, a bar or a beam, and the meshes of masses and springs that approximate it: `core/continuum.py`.
//!
//! The string and the bar are one wave equation, c = √(T/μ) or √(E/ρ), non-dispersive; the Euler–Bernoulli beam's
//! waves go as ω = aκ², a = √(EI/ρA). Each is cut into N equal elements, linear (a spring a step) or, the beam,
//! Hermite cubics (a deflection and a slope a node), its mass lumped, consistent or their average (`Scheme`). A
//! lumped beam's slopes carry no mass and are condensed out exactly (`condense`). The exact modes are in closed
//! form, the beam's from its end conditions' 4 × 4 determinant (`beam_roots`); each mesh's dispersion comes from
//! one node's Bloch wave (`dispersion`, `string_dispersion` in closed form).
//!
//! Working on it: `tests/continuum.rs` checks it against `tests/golden/continuum.json` (`tests/golden.py`'s
//! `continuum`). The old page's presets are the Python's alone.

use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::PI;

use faer::c64;
use vib_kernels::linalg::{Mat, solve};

use crate::numeric::brent;

pub const TWO_PI: f64 = 2.0 * PI;
pub const MAX_ELEMENTS: usize = 200;
pub const CONVERGENCE_COUNTS: [usize; 15] = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192];
pub const NOISE: f64 = 1e-14; // the eigensolver's relative round-off in the largest eigenvalue

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    String,
    Bar,
    Beam,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::String => "String",
            Kind::Bar => "Bar",
            Kind::Beam => "Beam",
        }
    }

    pub fn from_name(name: &str) -> Option<Kind> {
        [Kind::String, Kind::Bar, Kind::Beam]
            .into_iter()
            .find(|k| k.name() == name)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum End {
    Fixed,   // string and bar: no displacement
    Free,    // every kind: no force (and, a beam's, no moment)
    Pinned,  // beam: no deflection, free to turn
    Clamped, // beam: no deflection, no slope
}

impl End {
    pub fn name(self) -> &'static str {
        match self {
            End::Fixed => "Fixed",
            End::Free => "Free",
            End::Pinned => "Pinned",
            End::Clamped => "Clamped",
        }
    }

    pub fn from_name(name: &str) -> Option<End> {
        [End::Fixed, End::Free, End::Pinned, End::Clamped]
            .into_iter()
            .find(|e| e.name() == name)
    }
}

/// The ends each kind can have (`ENDS`).
pub fn ends(kind: Kind) -> &'static [End] {
    match kind {
        Kind::String | Kind::Bar => &[End::Fixed, End::Free],
        Kind::Beam => &[End::Clamped, End::Pinned, End::Free],
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scheme {
    Lumped,
    Consistent,
    Mixed,
}

pub const SCHEMES: [Scheme; 3] = [Scheme::Lumped, Scheme::Consistent, Scheme::Mixed];

impl Scheme {
    pub fn name(self) -> &'static str {
        match self {
            Scheme::Lumped => "Lumped",
            Scheme::Consistent => "Consistent",
            Scheme::Mixed => "Mixed",
        }
    }

    pub fn from_name(name: &str) -> Option<Scheme> {
        SCHEMES.into_iter().find(|s| s.name() == name)
    }

    /// β, the string's and bar's mass stencil (β, 1 − 2β, β) (`STENCIL`).
    pub fn stencil(self) -> f64 {
        match self {
            Scheme::Lumped => 0.0,
            Scheme::Consistent => 1.0 / 6.0,
            Scheme::Mixed => 1.0 / 12.0,
        }
    }
}

/// The medium, its length (m) and its ends. A string uses `tension` (N) and `line_density` (kg/m); a bar or beam
/// `modulus` (Pa), `density` (kg/m³) and its section, `width` × `depth` (m; a beam bends across its depth).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Continuum {
    pub kind: Kind,
    pub length: f64,
    pub left: End,
    pub right: End,
    pub tension: f64,
    pub line_density: f64,
    pub modulus: f64,
    pub density: f64,
    pub width: f64,
    pub depth: f64,
}

impl Continuum {
    /// The medium with the Python's defaults for what it doesn't name (100 N, 0.01 kg/m, steel 20 × 10 mm).
    pub fn new(kind: Kind, length: f64, left: End, right: End) -> Self {
        Self {
            kind,
            length,
            left,
            right,
            tension: 100.0,
            line_density: 0.01,
            modulus: 210e9,
            density: 7850.0,
            width: 0.02,
            depth: 0.01,
        }
    }

    /// Why the Python would refuse it (`__post_init__`), if it would.
    pub fn check(&self) -> Result<(), String> {
        if self.length <= 0.0 || self.length.is_nan() {
            return Err("length must be positive".into());
        }
        for end in [self.left, self.right] {
            if !ends(self.kind).contains(&end) {
                return Err(format!(
                    "a {} can't have a {} end",
                    self.kind.name().to_lowercase(),
                    end.name().to_lowercase()
                ));
            }
        }
        for (name, v) in [
            ("tension", self.tension),
            ("line_density", self.line_density),
            ("modulus", self.modulus),
            ("density", self.density),
            ("width", self.width),
            ("depth", self.depth),
        ] {
            if v <= 0.0 || v.is_nan() {
                return Err(format!("{name} must be positive"));
            }
        }
        Ok(())
    }

    pub fn area(&self) -> f64 {
        self.width * self.depth
    }

    /// T (N), EA (N) or EI (N·m²): what resists the deformation.
    pub fn rigidity(&self) -> f64 {
        match self.kind {
            Kind::String => self.tension,
            Kind::Bar => self.modulus * self.area(),
            Kind::Beam => self.modulus * self.width * self.depth.powi(3) / 12.0,
        }
    }

    pub fn mass_per_length(&self) -> f64 {
        match self.kind {
            Kind::String => self.line_density,
            _ => self.density * self.area(),
        }
    }

    /// The string's or bar's wave speed c (m/s), or the beam's a = √(EI/ρA) (m²/s), with ω = aκ².
    pub fn speed(&self) -> f64 {
        (self.rigidity() / self.mass_per_length()).sqrt()
    }

    pub fn dofs_per_node(&self) -> usize {
        if self.kind == Kind::Beam { 2 } else { 1 }
    }

    /// The continuum's dispersion: ω (rad/s) at wavenumber κ (rad/m).
    pub fn omega(&self, kappa: f64) -> f64 {
        self.speed() * if self.kind == Kind::Beam { kappa * kappa } else { kappa }
    }

    /// How many rigid-body modes the ends allow: a free–free bar slides, a free–free beam slides and tips, a
    /// pinned–free one swings.
    pub fn rigid_modes(&self) -> usize {
        let (l, r) = (self.left, self.right);
        if self.kind != Kind::Beam {
            return usize::from(l == End::Free && r == End::Free);
        }
        match (l, r) {
            (End::Free, End::Free) => 2,
            (End::Free, End::Pinned) | (End::Pinned, End::Free) => 1,
            _ => 0,
        }
    }

    /// The first `count` flexible modes' wavenumbers κ_n (rad/m), ascending.
    pub fn exact_wavenumbers(&self, count: usize) -> Vec<f64> {
        if self.kind != Kind::Beam {
            let same = (self.left == End::Fixed) == (self.right == End::Fixed);
            return (1..=count)
                .map(|n| (if same { n as f64 } else { n as f64 - 0.5 }) * PI / self.length)
                .collect();
        }
        beam_roots(self.left, self.right, count)
            .iter()
            .map(|r| r / self.length)
            .collect()
    }

    pub fn exact_hz(&self, count: usize) -> Vec<f64> {
        self.exact_wavenumbers(count)
            .iter()
            .map(|k| self.omega(*k) / TWO_PI)
            .collect()
    }
}

// ------------------------------------------------------------- the beam's exact modes

/// The beam's free solutions cos βx, sin βx, e^{−βx}, e^{−β(L−x)} (scaled so none overflows), their `order`th
/// derivatives over β^order (`_beam_basis`).
pub fn beam_basis(bx: f64, beta_l: f64, order: usize) -> [f64; 4] {
    let (c, s, d, g) = (bx.cos(), bx.sin(), (-bx).exp(), (bx - beta_l).exp());
    match order {
        0 => [c, s, d, g],
        1 => [-s, c, -d, g],
        2 => [-c, -s, d, g],
        _ => [s, -c, -d, g],
    }
}

/// The derivatives that vanish at an end (`_CONDITIONS`).
pub fn conditions(end: End) -> [usize; 2] {
    match end {
        End::Clamped | End::Fixed => [0, 1],
        End::Pinned => [0, 2],
        End::Free => [2, 3],
    }
}

/// The end conditions on the four coefficients (`_beam_matrix`).
pub fn beam_matrix(left: End, right: End, beta_l: f64) -> [[f64; 4]; 4] {
    let mut rows = [[0.0; 4]; 4];
    let mut i = 0;
    for (end, at) in [(left, 0.0), (right, beta_l)] {
        for order in conditions(end) {
            rows[i] = beam_basis(at, beta_l, order);
            i += 1;
        }
    }
    rows
}

/// A 4 × 4 determinant by elimination with partial pivoting (`np.linalg.det`'s LU).
pub fn det4(mut a: [[f64; 4]; 4]) -> f64 {
    let mut det = 1.0;
    for col in 0..4 {
        let p = (col..4)
            .max_by(|x, y| a[*x][col].abs().total_cmp(&a[*y][col].abs()))
            .unwrap_or(col);
        if a[p][col] == 0.0 {
            return 0.0;
        }
        if p != col {
            a.swap(p, col);
            det = -det;
        }
        det *= a[col][col];
        for r in col + 1..4 {
            let f = a[r][col] / a[col][col];
            for c in col..4 {
                a[r][c] -= f * a[col][c];
            }
        }
    }
    det
}

type ConvergenceKey = (Kind, End, End, Scheme, usize);
type Convergence = (Vec<usize>, Vec<f64>);

thread_local! {
    static ROOTS: RefCell<HashMap<(End, End, usize), Vec<f64>>> = RefCell::new(HashMap::new());
    static CONVERGENCE: RefCell<HashMap<ConvergenceKey, Convergence>> = RefCell::new(HashMap::new());
}

/// The first `count` roots βL > 0 of the beam's frequency equation (`_beam_roots`): its determinant's sign
/// changes on a grid 0.05 apart, each closed in on by Brent's method to 1e-14.
pub fn beam_roots(left: End, right: End, count: usize) -> Vec<f64> {
    if count == 0 {
        return Vec::new();
    }
    if let Some(r) = ROOTS.with(|c| c.borrow().get(&(left, right, count)).cloned()) {
        return r;
    }
    let step = 0.05;
    let top = (count as f64 + 2.0) * PI + 1.0;
    let n = ((top - step) / step).ceil() as usize;
    let grid: Vec<f64> = (0..n).map(|i| step + i as f64 * step).collect();
    let f = |b: f64| det4(beam_matrix(left, right, b));
    let det: Vec<f64> = grid.iter().map(|b| f(*b)).collect();
    let mut found = Vec::new();
    for i in 0..grid.len() - 1 {
        if sign(det[i]) * sign(det[i + 1]) < 0.0 {
            found.push(brent(f, grid[i], grid[i + 1], 1e-14, 4.0 * f64::EPSILON));
            if found.len() == count {
                break;
            }
        }
    }
    assert!(
        found.len() == count,
        "missed a root of the beam's frequency equation ({left:?}, {right:?}, {count}: {})",
        found.len()
    );
    ROOTS.with(|c| c.borrow_mut().insert((left, right, count), found.clone()));
    found
}

fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

// ------------------------------------------------------------- the elements

/// One element's stiffness and mass on its end nodes' DOFs (the beam's: w₁, θ₁, w₂, θ₂).
pub fn element_matrices(c: &Continuum, h: f64, scheme: Scheme) -> (Mat, Mat) {
    let (r, mu) = (c.rigidity(), c.mass_per_length());
    if c.kind != Kind::Beam {
        let k = Mat::from_rows(2, 2, vec![r / h, -r / h, -r / h, r / h]);
        let b = scheme.stencil();
        let m = Mat::from_rows(2, 2, [0.5 - b, b, b, 0.5 - b].iter().map(|v| mu * h * v).collect());
        return (k, m);
    }
    let hh = h * h;
    let k = [
        12.0,
        6.0 * h,
        -12.0,
        6.0 * h,
        6.0 * h,
        4.0 * hh,
        -6.0 * h,
        2.0 * hh,
        -12.0,
        -6.0 * h,
        12.0,
        -6.0 * h,
        6.0 * h,
        2.0 * hh,
        -6.0 * h,
        4.0 * hh,
    ];
    let k = Mat::from_rows(4, 4, k.iter().map(|v| r / h.powi(3) * v).collect());
    let consistent = [
        156.0,
        22.0 * h,
        54.0,
        -13.0 * h,
        22.0 * h,
        4.0 * hh,
        13.0 * h,
        -3.0 * hh,
        54.0,
        13.0 * h,
        156.0,
        -22.0 * h,
        -13.0 * h,
        -3.0 * hh,
        -22.0 * h,
        4.0 * hh,
    ]
    .map(|v| mu * h / 420.0 * v);
    let lumped: [f64; 16] = std::array::from_fn(|i| if i == 0 || i == 10 { mu * h / 2.0 } else { 0.0 });
    let m: Vec<f64> = match scheme {
        Scheme::Lumped => lumped.to_vec(),
        Scheme::Consistent => consistent.to_vec(),
        Scheme::Mixed => (0..16).map(|i| 0.5 * (lumped[i] + consistent[i])).collect(),
    };
    (k, Mat::from_rows(4, 4, m))
}

/// The DOFs without mass (every entry of their column zero), and the rest.
fn massless(m: &Mat) -> (Vec<usize>, Vec<usize>) {
    (0..m.cols).partition(|j| (0..m.rows).all(|i| m.at(i, *j) == 0.0))
}

/// Condense out the DOFs without mass (the lumped beam's slopes) exactly: K on the rest, and the map from the rest
/// to every DOF (None when nothing was massless) (`_condense`).
pub fn condense(k: &Mat, m: &Mat) -> (Mat, Option<Mat>) {
    let (gone, keep) = massless(m);
    if gone.is_empty() {
        return (k.clone(), None);
    }
    let n = k.rows;
    if keep.is_empty() {
        return (Mat::zeros(0, 0), Some(Mat::zeros(n, 0))); // nothing with mass: nothing moves
    }
    let x = solve(k.select(&gone, &gone), k.select(&gone, &keep)); // K_mm⁻¹ K_mk
    let mut t = Mat::zeros(n, keep.len());
    for (j, i) in keep.iter().enumerate() {
        t.set(*i, j, 1.0);
    }
    for (r, i) in gone.iter().enumerate() {
        for j in 0..keep.len() {
            t.set(*i, j, -x.at(r, j));
        }
    }
    (transposed(&t).matmul(k).matmul(&t), Some(t))
}

pub fn transposed(a: &Mat) -> Mat {
    let mut t = Mat::zeros(a.cols, a.rows);
    for i in 0..a.rows {
        for j in 0..a.cols {
            t.set(j, i, a.at(i, j));
        }
    }
    t
}

/// The endless mesh's frequencies (rad/s) at each wavenumber κ (rad/m), a row per κ, a branch a column, lowest
/// first (the beam's consistent and mixed masses give a second, the slopes', branch). From one node's equation
/// with its neighbors a phase e^{±iκh} away (Bloch).
pub fn dispersion(c: &Continuum, h: f64, scheme: Scheme, kappa: &[f64]) -> Vec<Vec<f64>> {
    let (ke, me) = element_matrices(c, h, scheme);
    let d = c.dofs_per_node();
    let bloch = |e: &Mat, z: c64, i: usize, j: usize| -> c64 {
        c64::new(e.at(i, j) + e.at(d + i, d + j), 0.0) + z * e.at(i, d + j) + e.at(d + i, j) / z
    };
    kappa
        .iter()
        .map(|q| {
            let z = c64::new((q * h).cos(), (q * h).sin());
            if d == 1 {
                let lam = (bloch(&ke, z, 0, 0) / bloch(&me, z, 0, 0)).re;
                return vec![lam.max(0.0).sqrt()];
            }
            let k = [
                [bloch(&ke, z, 0, 0), bloch(&ke, z, 0, 1)],
                [bloch(&ke, z, 1, 0), bloch(&ke, z, 1, 1)],
            ];
            let m = [
                [bloch(&me, z, 0, 0), bloch(&me, z, 0, 1)],
                [bloch(&me, z, 1, 0), bloch(&me, z, 1, 1)],
            ];
            if m[0][1] == c64::new(0.0, 0.0) && m[1][1] == c64::new(0.0, 0.0) {
                // the lumped beam: its slope massless, condensed out
                let kc = k[0][0] - k[0][1] * k[1][0] / k[1][1];
                return vec![(kc / m[0][0]).re.max(0.0).sqrt()];
            }
            // det(K − λM) = 0, Hermitian: a λ² − b λ + c with a, b, c real
            let a = (m[0][0] * m[1][1] - m[0][1] * m[1][0]).re;
            let b = (k[0][0] * m[1][1] + k[1][1] * m[0][0] - k[0][1] * m[1][0] - k[1][0] * m[0][1]).re;
            let cc = (k[0][0] * k[1][1] - k[0][1] * k[1][0]).re;
            let disc = (b * b - 4.0 * a * cc).max(0.0).sqrt();
            let upper = (b + disc) / (2.0 * a);
            let lower = if b + disc != 0.0 { 2.0 * cc / (b + disc) } else { 0.0 };
            vec![lower.max(0.0).sqrt(), upper.max(0.0).sqrt()]
        })
        .collect()
}

/// The string's or bar's mesh dispersion in closed form, ω (rad/s): ω² = (c/h)² 2(1 − cos κh) / (1 − 2β(1 − cos κh)).
pub fn string_dispersion(c: &Continuum, h: f64, scheme: Scheme, kappa: f64) -> f64 {
    let s = 1.0 - (kappa * h).cos();
    c.speed() / h * (2.0 * s / (1.0 - 2.0 * scheme.stencil() * s)).sqrt()
}

// ------------------------------------------------------------- the mesh

/// N equal elements: the constrained DOFs dropped, the massless ones condensed out (`FEModel`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeModel {
    pub continuum: Continuum,
    pub elements: usize,
    pub scheme: Scheme,
}

/// A mesh's modes: each one's frequency (Hz, ascending, the rigid ones 0) and its shape on every DOF (ends
/// included, largest deflection +1).
#[derive(Clone, Debug, PartialEq)]
pub struct Modes {
    pub hz: Vec<f64>,
    pub shapes: Vec<Vec<f64>>, // a shape a mode
}

impl FeModel {
    pub fn new(continuum: Continuum, elements: usize, scheme: Scheme) -> Self {
        assert!(
            (1..=MAX_ELEMENTS).contains(&elements),
            "between 1 and {MAX_ELEMENTS} elements"
        );
        Self {
            continuum,
            elements,
            scheme,
        }
    }

    pub fn h(&self) -> f64 {
        self.continuum.length / self.elements as f64
    }

    pub fn nodes(&self) -> Vec<f64> {
        (0..=self.elements)
            .map(|i| self.continuum.length * i as f64 / self.elements as f64)
            .collect()
    }

    /// The DOFs (node × dofs_per_node + which) the ends leave free.
    pub fn free_dofs(&self) -> Vec<usize> {
        let (c, d) = (&self.continuum, self.continuum.dofs_per_node());
        let n = (self.elements + 1) * d;
        let mut held = Vec::new();
        for (node, end) in [(0, c.left), (self.elements, c.right)] {
            if end != End::Free {
                held.push(node * d);
            }
            if end == End::Clamped {
                held.push(node * d + 1);
            }
        }
        (0..n).filter(|i| !held.contains(i)).collect()
    }

    /// K and M on every DOF, ends included.
    pub fn matrices(&self) -> (Mat, Mat) {
        let d = self.continuum.dofs_per_node();
        let n = (self.elements + 1) * d;
        let (ke, me) = element_matrices(&self.continuum, self.h(), self.scheme);
        let (mut k, mut m) = (Mat::zeros(n, n), Mat::zeros(n, n));
        for e in 0..self.elements {
            for i in 0..2 * d {
                for j in 0..2 * d {
                    let (a, b) = (e * d + i, e * d + j);
                    k.set(a, b, k.at(a, b) + ke.at(i, j));
                    m.set(a, b, m.at(a, b) + me.at(i, j));
                }
            }
        }
        (k, m)
    }

    /// Every mode's frequency and shape (`_modes`). Where modes share a frequency (a free–free beam's two rigid
    /// ones) any basis of them is as good, so the shapes there are the eigensolver's.
    pub fn modes(&self) -> Modes {
        let (k, m) = self.matrices();
        let free = self.free_dofs();
        let n = k.rows;
        if free.is_empty() {
            return Modes {
                hz: Vec::new(),
                shapes: Vec::new(),
            };
        }
        let (kf, mf) = (k.select(&free, &free), m.select(&free, &free));
        let (kc, t) = condense(&kf, &mf);
        if kc.rows == 0 {
            return Modes {
                hz: Vec::new(),
                shapes: Vec::new(),
            };
        }
        let mc = match &t {
            Some(t) => transposed(t).matmul(&mf).matmul(t),
            None => mf,
        };
        let (lam, phi) = generalized_eigen(&kc, &mc);
        let v = match &t {
            Some(t) => t.matmul(&phi),
            None => phi,
        };
        let d = self.continuum.dofs_per_node();
        let shapes: Vec<Vec<f64>> = (0..v.cols)
            .map(|j| {
                let mut s = vec![0.0; n];
                for (r, i) in free.iter().enumerate() {
                    s[*i] = v.at(r, j);
                }
                let all = s.iter().fold(0.0f64, |a, x| a.max(x.abs()));
                let w: Vec<f64> = s.iter().step_by(d).copied().collect();
                let wmax = w.iter().fold(0.0f64, |a, x| a.max(x.abs()));
                let big = if wmax > 1e-9 * all { &w } else { &s };
                let at = argmax_abs(big);
                let scale = big[at];
                s.iter().map(|x| x / scale).collect()
            })
            .collect();
        let rigid = self.continuum.rigid_modes();
        let hz = lam
            .iter()
            .enumerate()
            .map(|(i, l)| if i < rigid { 0.0 } else { l.max(0.0).sqrt() / TWO_PI })
            .collect();
        Modes { hz, shapes }
    }

    /// A shape (on every DOF) between the nodes, as the elements' own shape functions interpolate it.
    pub fn field(&self, shape: &[f64], x: &[f64]) -> Vec<f64> {
        let h = self.h();
        x.iter()
            .map(|x| {
                let x = x.clamp(0.0, self.continuum.length);
                let e = ((x / h) as usize).min(self.elements - 1);
                let s = x / h - e as f64;
                if self.continuum.dofs_per_node() == 1 {
                    return shape[e] * (1.0 - s) + shape[e + 1] * s;
                }
                let (w1, t1, w2, t2) = (shape[2 * e], shape[2 * e + 1], shape[2 * e + 2], shape[2 * e + 3]);
                w1 * (1.0 - 3.0 * s * s + 2.0 * s.powi(3))
                    + t1 * h * (s - 2.0 * s * s + s.powi(3))
                    + w2 * (3.0 * s * s - 2.0 * s.powi(3))
                    + t2 * h * (-(s * s) + s.powi(3))
            })
            .collect()
    }

    /// A shape's deflection at the nodes (the beam's slopes left out).
    pub fn deflections(&self, shape: &[f64]) -> Vec<f64> {
        shape.iter().step_by(self.continuum.dofs_per_node()).copied().collect()
    }
}

/// A symmetric matrix's eigenvalues, ascending, and eigenvectors (a column each), by faer's tridiagonal QR
/// algorithm. Its default for n ≥ 128, divide and conquer, gets a stiff mesh's low modes wrong by far more than
/// round-off (a 192-element mixed beam's second mode 2 × 10⁻³ low where LAPACK's `eigh` is within 10⁻⁶).
pub fn symmetric_eigen(a: &Mat) -> (Vec<f64>, Mat) {
    use faer::diag::Diag;
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::evd::{ComputeEigenvectors, SelfAdjointEvdParams, self_adjoint_evd, self_adjoint_evd_scratch};
    use faer::{Auto, Mat as FMat, Par, Spec};
    let n = a.rows;
    let fa = FMat::from_fn(n, n, |i, j| 0.5 * (a.at(i, j) + a.at(j, i)));
    let params: Spec<SelfAdjointEvdParams, f64> = SelfAdjointEvdParams {
        recursion_threshold: usize::MAX, // always the QR algorithm
        ..<SelfAdjointEvdParams as Auto<f64>>::auto()
    }
    .into();
    let mut s = Diag::<f64>::zeros(n);
    let mut u = FMat::<f64>::zeros(n, n);
    let mut buffer = MemBuffer::new(self_adjoint_evd_scratch::<f64>(
        n,
        ComputeEigenvectors::Yes,
        Par::Seq,
        params,
    ));
    self_adjoint_evd(
        fa.as_ref(),
        s.as_mut(),
        Some(u.as_mut()),
        Par::Seq,
        MemStack::new(&mut buffer),
        params,
    )
    .expect("a symmetric matrix's eigenvalues");
    let values = (0..n).map(|i| s[i]).collect();
    let vectors = Mat::from_rows(n, n, (0..n * n).map(|k| u[(k / n, k % n)]).collect());
    (values, vectors)
}

/// K φ = λ M φ (M positive definite), ascending, M-orthonormal: λ from L⁻¹ K L⁻ᵀ, M = L Lᵀ (`scipy.linalg.eigh`'s
/// route), its vectors y giving φ = L⁻ᵀ y.
pub fn generalized_eigen(k: &Mat, m: &Mat) -> (Vec<f64>, Mat) {
    let n = k.rows;
    let mut l = Mat::zeros(n, n);
    for j in 0..n {
        let d = m.at(j, j) - (0..j).map(|q| l.at(j, q) * l.at(j, q)).sum::<f64>();
        assert!(d > 0.0, "M must be positive definite");
        let d = d.sqrt();
        l.set(j, j, d);
        for i in j + 1..n {
            let s = m.at(i, j) - (0..j).map(|q| l.at(i, q) * l.at(j, q)).sum::<f64>();
            l.set(i, j, s / d);
        }
    }
    // L⁻¹ B, column by column
    let forward = |b: &Mat| {
        let mut x = b.clone();
        for c in 0..b.cols {
            for i in 0..n {
                let s = x.at(i, c) - (0..i).map(|q| l.at(i, q) * x.at(q, c)).sum::<f64>();
                x.set(i, c, s / l.at(i, i));
            }
        }
        x
    };
    let a = forward(&transposed(&forward(k)));
    let (lam, y) = symmetric_eigen(&a);
    // φ = L⁻ᵀ y
    let mut phi = y;
    for c in 0..phi.cols {
        for i in (0..n).rev() {
            let s = phi.at(i, c) - (i + 1..n).map(|q| l.at(q, i) * phi.at(q, c)).sum::<f64>();
            phi.set(i, c, s / l.at(i, i));
        }
    }
    (lam, phi)
}

/// The index of the largest |x|, the first of a tie (`np.argmax`).
pub fn argmax_abs(x: &[f64]) -> usize {
    let mut best = 0;
    for (i, v) in x.iter().enumerate() {
        if v.abs() > x[best].abs() {
            best = i;
        }
    }
    best
}

/// The mesh's flexible modes' frequencies (Hz), the rigid ones left out.
pub fn flexible_hz(model: &FeModel) -> Vec<f64> {
    model.modes().hz[model.continuum.rigid_modes()..].to_vec()
}

/// Each flexible mode's exact frequency (Hz) and the mesh's relative error, (f_mesh − f) / f.
pub fn errors(model: &FeModel) -> (Vec<f64>, Vec<f64>) {
    let f = flexible_hz(model);
    let exact = model.continuum.exact_hz(f.len());
    let err = f.iter().zip(&exact).map(|(f, e)| f / e - 1.0).collect();
    (exact, err)
}

/// Flexible mode `mode`'s (1 the first) relative error against the number of elements: the counts that have the
/// mode, and their errors. It depends only on the kind, the ends and the scheme, so it's worked out on a unit
/// length, once; it stops where the error falls to the eigensolver's round-off (`NOISE`).
pub fn convergence(c: &Continuum, scheme: Scheme, mode: usize) -> (Vec<usize>, Vec<f64>) {
    let key = (c.kind, c.left, c.right, scheme, mode);
    if let Some(r) = CONVERGENCE.with(|m| m.borrow().get(&key).cloned()) {
        return r;
    }
    let unit = Continuum::new(c.kind, 1.0, c.left, c.right);
    let exact = *unit.exact_hz(mode).last().expect("a mode");
    let (mut ns, mut errs) = (Vec::new(), Vec::new());
    for n in CONVERGENCE_COUNTS {
        let f = flexible_hz(&FeModel::new(unit, n, scheme));
        if f.len() < mode {
            continue;
        }
        let err = f[mode - 1] / exact - 1.0;
        let top = *f.last().expect("a mode");
        if err.abs() < NOISE * (top / f[mode - 1]).powi(2) {
            break;
        }
        ns.push(n);
        errs.push(err);
    }
    CONVERGENCE.with(|m| m.borrow_mut().insert(key, (ns.clone(), errs.clone())));
    (ns, errs)
}

/// The error's rate of convergence p (error ∝ N^−p), from the three finest meshes: a line's slope fitted to
/// log |error| against log N.
pub fn order(counts: &[usize], errs: &[f64]) -> Option<f64> {
    if counts.len() < 3 {
        return None;
    }
    let n = counts.len();
    let x: Vec<f64> = counts[n - 3..].iter().map(|c| (*c as f64).ln()).collect();
    let y: Vec<f64> = errs[n - 3..].iter().map(|e| e.abs().ln()).collect();
    let (mx, my) = (x.iter().sum::<f64>() / 3.0, y.iter().sum::<f64>() / 3.0);
    let sxy: f64 = x.iter().zip(&y).map(|(a, b)| (a - mx) * (b - my)).sum();
    let sxx: f64 = x.iter().map(|a| (a - mx) * (a - mx)).sum();
    Some(-sxy / sxx)
}
