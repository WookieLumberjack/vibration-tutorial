//! The Continuous systems page's live bodies: a string, bar, beam or plate, and the mesh of masses that copies
//! it, each moving exactly from wherever it was (`core/continuum_bodies.py`).
//!
//! Every body is linear, so each is stepped in closed form, exact at any instant:
//!
//! * `ModalBody`: undamped modes with a damping ratio each (the continuum's, the plate's, and the mesh's when
//!   nothing else damps it), each mode's steady response to the drive plus the free motion that makes up its start.
//! * `ComplexBody`: the mesh with a dashpot on its end, whose damping isn't modal: its state matrix's eigenvectors,
//!   each a first-order mode, in closed form the same way.
//! * `Waveguide`: a string's or bar's continuum with a matched end or a joint, as d'Alembert's two waves, each moved
//!   a cell a step; an end or the joint scatters them.
//!
//! The drive shakes the left end, Y sin θ, where it's held; a free end is pushed with ZΩY cos θ; the plate is pushed
//! at a point (`drive_force`). `start` takes each body's own coordinates; `continuum_coords`, `mesh_coords` and
//! `plate_coords` turn a shape and a velocity into them. `wavenumber` reads a driven pattern's wavenumber off its
//! complex amplitudes.
//!
//! Working on it: `tests/continuum_bodies.rs` checks it against `tests/golden/continuum_bodies.json`. Shapes and
//! eigenvectors take whatever sign and scale the eigensolver gives; what's compared is what they move (outputs).

use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::PI;

use faer::linalg::solvers::Solve;
use faer::{Mat as FMat, c64};
use vib_kernels::linalg::{Mat, solve};

use crate::beams_plates::{Beam, Material, Plate, Theory, beam_omega, circular_modes, rect_modes};
use crate::continuum::{Continuum, End, Kind, Scheme, beam_basis, beam_matrix, element_matrices, generalized_eigen};
use crate::numeric::{bessel_i, bessel_j, gradient};
use crate::periodic::interp;

pub const TWO_PI: f64 = 2.0 * PI;
pub const S_POINTS: usize = 801; // along s = x/L: where the continuum is drawn and its shapes are integrated
pub const MODES_1D: usize = 240; // the continuum's modes
pub const PLATE_MODES: usize = 120; // the plate's
pub const PLATE_POINTS: usize = 61; // across the plate's longer side (a circular plate's diameter)
pub const RESONANCE: f64 = 1e-9; // an undamped mode driven exactly at its frequency answers as if this damped it
pub const CELLS: usize = 2000; // the waveguide's cells along the length
pub const POISSON: f64 = 0.3;

const ZERO: c64 = c64 { re: 0.0, im: 0.0 };
const I: c64 = c64 { re: 0.0, im: 1.0 };

pub fn s_grid(points: usize) -> Vec<f64> {
    (0..points).map(|i| i as f64 / (points - 1) as f64).collect()
}

pub fn trapezoid_weights(points: usize) -> Vec<f64> {
    let mut w = vec![1.0 / (points - 1) as f64; points];
    w[0] *= 0.5;
    w[points - 1] *= 0.5;
    w
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Σ_i c_i row_i: coordinates through a map with a row a coordinate.
fn combine(c: &[f64], rows: &[Vec<f64>]) -> Vec<f64> {
    let mut out = vec![0.0; rows.first().map_or(0, |r| r.len())];
    for (ci, row) in c.iter().zip(rows) {
        if *ci != 0.0 {
            for (o, r) in out.iter_mut().zip(row) {
                *o += ci * r;
            }
        }
    }
    out
}

// ------------------------------------------------------------- the drive

/// A body's drive now: amplitude Y (m), speed Ω (rad/s), each mode's (or state's) forcing per unit Y as a complex
/// p (forcing Im(p Y e^{iθ})), and whether the support is shaken (Y sin θ).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Forcing {
    pub amplitude: f64,
    pub omega: f64,
    pub p: Option<Vec<c64>>,
    pub support: bool,
}

impl Forcing {
    pub fn on(&self) -> bool {
        self.amplitude != 0.0 && self.omega > 0.0 && self.p.is_some()
    }
}

/// What every body shares: its drive's phase and its shaken support, its map to the outputs.
pub trait Body {
    fn forcing(&self) -> &Forcing;
    fn theta0(&self) -> f64;
    fn t0(&self) -> f64;
    /// A row a coordinate, each the outputs it moves.
    fn phi(&self) -> &[Vec<f64>];
    /// The shaken support's displacement on the outputs (None: no support shaken).
    fn static_shape(&self) -> Option<&[f64]>;
    /// The coordinates and their rates at each t (a row a time).
    fn coords_many(&self, t: &[f64]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>);
    fn start(&mut self, t: f64, q: &[f64], v: &[f64]);
    fn set_drive(&mut self, t: f64, forcing: Forcing, theta: f64);

    fn theta(&self, t: f64) -> f64 {
        self.theta0() + self.forcing().omega * (t - self.t0())
    }

    /// The shaken support's displacement and velocity at t (0, 0 when it isn't).
    fn support(&self, t: f64) -> (f64, f64) {
        let f = self.forcing();
        if !(f.on() && f.support) {
            return (0.0, 0.0);
        }
        let th = self.theta(t);
        (f.amplitude * th.sin(), f.amplitude * f.omega * th.cos())
    }

    fn coords(&self, t: f64) -> (Vec<f64>, Vec<f64>) {
        let (q, v) = self.coords_many(&[t]);
        (q[0].clone(), v[0].clone())
    }

    /// The outputs' displacements and velocities at t.
    fn outputs(&self, t: f64) -> (Vec<f64>, Vec<f64>) {
        let (q, v) = self.coords(t);
        let (mut u, mut w) = (combine(&q, self.phi()), combine(&v, self.phi()));
        let (y, yd) = self.support(t);
        if let Some(s) = self.static_shape()
            && (y != 0.0 || yd != 0.0)
        {
            for i in 0..u.len() {
                u[i] += y * s[i];
                w[i] += yd * s[i];
            }
        }
        (u, w)
    }

    /// The outputs' displacements at each t (a row a time), or only those in `columns`.
    fn outputs_many(&self, t: &[f64], columns: Option<&[usize]>) -> Vec<Vec<f64>> {
        let (q, _) = self.coords_many(t);
        let f = self.forcing();
        let shaken = f.on() && f.support;
        q.iter()
            .zip(t)
            .map(|(q, t)| {
                let full = combine(q, self.phi());
                let mut out: Vec<f64> = match columns {
                    Some(c) => c.iter().map(|j| full[*j]).collect(),
                    None => full,
                };
                if shaken && let Some(s) = self.static_shape() {
                    let y = f.amplitude * self.theta(*t).sin();
                    for (k, o) in out.iter_mut().enumerate() {
                        let j = columns.map_or(k, |c| c[k]);
                        *o += y * s[j];
                    }
                }
                out
            })
            .collect()
    }
}

/// Modes with a damping ratio each, in closed form (`ModalBody`). `gamma`: the support's static shape on each mode
/// (None: the coordinates are absolute, as the mesh's).
#[derive(Clone, Debug)]
pub struct ModalBody {
    pub omega: Vec<f64>,
    pub zeta: Vec<f64>,
    pub phi: Vec<Vec<f64>>,
    pub static_: Option<Vec<f64>>,
    pub gamma: Option<Vec<f64>>,
    pub t0: f64,
    pub theta0: f64,
    pub q0: Vec<f64>,
    pub v0: Vec<f64>,
    pub forcing: Forcing,
    pub steady: Vec<c64>, // each mode's steady response g: q = Im(g e^{iθ})
}

impl ModalBody {
    pub fn new(
        omega: Vec<f64>,
        zeta: Vec<f64>,
        phi: Vec<Vec<f64>>,
        static_: Option<Vec<f64>>,
        gamma: Option<Vec<f64>>,
    ) -> Self {
        let n = omega.len();
        let zeta = omega
            .iter()
            .zip(&zeta)
            .map(|(w, z)| if *w > 0.0 { *z } else { 0.0 })
            .collect();
        Self {
            omega,
            zeta,
            phi,
            static_,
            gamma,
            t0: 0.0,
            theta0: 0.0,
            q0: vec![0.0; n],
            v0: vec![0.0; n],
            forcing: Forcing::default(),
            steady: vec![ZERO; n],
        }
    }

    pub fn size(&self) -> usize {
        self.omega.len()
    }

    fn gain(&self, forcing: &Forcing) -> Vec<c64> {
        let Some(p) = forcing.p.as_ref().filter(|_| forcing.on()) else {
            return vec![ZERO; self.size()];
        };
        let big = forcing.omega;
        (0..self.size())
            .map(|i| {
                let (w, z) = (self.omega[i], self.zeta[i]);
                let mut den = c64::new(w * w - big * big, 2.0 * z * w * big);
                if den.norm() < RESONANCE * big * big {
                    den = c64::new(0.0, RESONANCE * big * big); // undamped, on a mode
                }
                p[i] * forcing.amplitude / den
            })
            .collect()
    }
}

/// Each mode's free motion τ after (h₀, ḣ₀): damped where ω > 0, a drift where it's rigid (`_free`).
fn free(omega: f64, zeta: f64, h0: f64, hd0: f64, tau: f64) -> (f64, f64) {
    if omega <= 0.0 {
        return (h0 + hd0 * tau, hd0);
    }
    let wd = omega * (1.0 - zeta * zeta).sqrt();
    let zw = zeta * omega;
    let e = (-zw * tau).exp();
    let (c, s) = ((wd * tau).cos(), (wd * tau).sin());
    (
        e * (h0 * c + (hd0 + zw * h0) / wd * s),
        e * (hd0 * c - (omega * omega * h0 + zw * hd0) / wd * s),
    )
}

impl Body for ModalBody {
    fn forcing(&self) -> &Forcing {
        &self.forcing
    }
    fn theta0(&self) -> f64 {
        self.theta0
    }
    fn t0(&self) -> f64 {
        self.t0
    }
    fn phi(&self) -> &[Vec<f64>] {
        &self.phi
    }
    fn static_shape(&self) -> Option<&[f64]> {
        self.static_.as_deref()
    }

    fn coords_many(&self, t: &[f64]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let e0 = c64::cis(self.theta0);
        let big = self.forcing.omega;
        let on = self.forcing.on();
        let n = self.size();
        let h0: Vec<f64> = (0..n).map(|i| self.q0[i] - (self.steady[i] * e0).im).collect();
        let hd0: Vec<f64> = (0..n)
            .map(|i| self.v0[i] - (I * big * self.steady[i] * e0).im)
            .collect();
        let (mut qs, mut vs) = (Vec::with_capacity(t.len()), Vec::with_capacity(t.len()));
        for t in t {
            let tau = t - self.t0;
            let e = c64::cis(self.theta0 + big * tau);
            let (mut q, mut v) = (vec![0.0; n], vec![0.0; n]);
            for i in 0..n {
                let (h, hd) = free(self.omega[i], self.zeta[i], h0[i], hd0[i], tau);
                q[i] = h;
                v[i] = hd;
                if on {
                    q[i] += (self.steady[i] * e).im;
                    v[i] += (I * big * self.steady[i] * e).im;
                }
            }
            qs.push(q);
            vs.push(v);
        }
        (qs, vs)
    }

    /// Carry on from modal coordinates q, q̇ at t, the drive's phase running on.
    fn start(&mut self, t: f64, q: &[f64], v: &[f64]) {
        self.theta0 = self.theta(t);
        self.t0 = t;
        self.q0 = q.to_vec();
        self.v0 = v.to_vec();
    }

    /// A new drive from t, its phase θ there. The medium's displacement and velocity carry on: where the support
    /// is shaken, the modes take up its change of speed (and of place, if the amplitude changed).
    fn set_drive(&mut self, t: f64, forcing: Forcing, theta: f64) {
        let (mut q, mut v) = self.coords(t);
        let (y0, yd0) = self.support(t);
        self.steady = self.gain(&forcing);
        self.forcing = forcing;
        self.theta0 = theta;
        self.t0 = t;
        let (y1, yd1) = self.support(t);
        if let Some(g) = &self.gamma {
            for i in 0..q.len() {
                q[i] += g[i] * (y0 - y1);
                v[i] += g[i] * (yd0 - yd1);
            }
        }
        self.q0 = q;
        self.v0 = v;
    }
}

/// A damped mesh whose damping isn't modal (a dashpot on its end): the state z = [x; ẋ] on its free DOFs, by its
/// state matrix's eigenvectors (`ComplexBody`). `phi` maps x to the outputs (a row a DOF).
#[derive(Clone)]
pub struct ComplexBody {
    pub n: usize,
    m: Mat,
    pub lam: Vec<c64>,
    v: FMat<c64>,
    w: FMat<c64>,
    pub phi: Vec<Vec<f64>>,
    pub static_: Option<Vec<f64>>,
    pub t0: f64,
    pub theta0: f64,
    eta0: Vec<c64>,
    pub forcing: Forcing,
    up: Vec<c64>,
    down: Vec<c64>,
}

impl ComplexBody {
    pub fn new(k: &Mat, m: &Mat, c: &Mat, phi: Vec<Vec<f64>>, static_: Option<Vec<f64>>) -> Self {
        let n = k.rows;
        let mk = solve(m.clone(), k.clone());
        let mc = solve(m.clone(), c.clone());
        let a = FMat::<f64>::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
            (true, true) => 0.0,
            (true, false) => f64::from(j - n == i),
            (false, true) => -mk.at(i - n, j),
            (false, false) => -mc.at(i - n, j - n),
        });
        let e = a.eigen().expect("the state matrix's eigenvalues");
        let lam: Vec<c64> = (0..2 * n).map(|i| e.S()[i]).collect();
        let v = FMat::<c64>::from_fn(2 * n, 2 * n, |i, j| e.U()[(i, j)]);
        let eye = FMat::<c64>::from_fn(2 * n, 2 * n, |i, j| if i == j { c64::new(1.0, 0.0) } else { ZERO });
        let w = v.partial_piv_lu().solve(&eye);
        Self {
            n,
            m: m.clone(),
            lam,
            v,
            w,
            phi,
            static_,
            t0: 0.0,
            theta0: 0.0,
            eta0: vec![ZERO; 2 * n],
            forcing: Forcing::default(),
            up: vec![ZERO; 2 * n],
            down: vec![ZERO; 2 * n],
        }
    }

    pub fn size(&self) -> usize {
        2 * self.n
    }

    fn times_w(&self, z: &[c64]) -> Vec<c64> {
        let s = self.size();
        (0..s).map(|i| (0..s).map(|j| self.w[(i, j)] * z[j]).sum()).collect()
    }

    /// η_p τ after the anchor.
    fn particular(&self, tau: f64) -> Vec<c64> {
        if !self.forcing.on() {
            return vec![ZERO; self.size()];
        }
        let th = self.theta0 + self.forcing.omega * tau;
        let (ep, em) = (c64::cis(th), c64::cis(-th));
        (0..self.size())
            .map(|i| (self.up[i] * ep - self.down[i] * em) / (2.0 * I))
            .collect()
    }

    fn state(x: &[f64], v: &[f64]) -> Vec<c64> {
        x.iter().chain(v).map(|r| c64::new(*r, 0.0)).collect()
    }
}

impl Body for ComplexBody {
    fn forcing(&self) -> &Forcing {
        &self.forcing
    }
    fn theta0(&self) -> f64 {
        self.theta0
    }
    fn t0(&self) -> f64 {
        self.t0
    }
    fn phi(&self) -> &[Vec<f64>] {
        &self.phi
    }
    fn static_shape(&self) -> Option<&[f64]> {
        self.static_.as_deref()
    }

    fn coords_many(&self, t: &[f64]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let s = self.size();
        let p0 = self.particular(0.0);
        let (mut xs, mut vs) = (Vec::new(), Vec::new());
        for t in t {
            let tau = t - self.t0;
            let p = self.particular(tau);
            let eta: Vec<c64> = (0..s)
                .map(|i| (self.lam[i] * tau).exp() * (self.eta0[i] - p0[i]) + p[i])
                .collect();
            let z: Vec<f64> = (0..s)
                .map(|r| (0..s).map(|j| self.v[(r, j)] * eta[j]).sum::<c64>().re)
                .collect();
            xs.push(z[..self.n].to_vec());
            vs.push(z[self.n..].to_vec());
        }
        (xs, vs)
    }

    fn start(&mut self, t: f64, x: &[f64], v: &[f64]) {
        self.theta0 = self.theta(t);
        self.t0 = t;
        self.eta0 = self.times_w(&Self::state(x, v));
    }

    fn set_drive(&mut self, t: f64, forcing: Forcing, theta: f64) {
        let (x, v) = self.coords(t);
        if forcing.on() {
            let p = forcing.p.as_ref().expect("on: it has its forcing");
            let n = self.n;
            let pr = Mat::from_rows(n, 1, p.iter().map(|z| z.re).collect());
            let pi = Mat::from_rows(n, 1, p.iter().map(|z| z.im).collect());
            let (sr, si) = (solve(self.m.clone(), pr), solve(self.m.clone(), pi));
            let mut b = vec![ZERO; 2 * n];
            for i in 0..n {
                b[n + i] = c64::new(sr.at(i, 0), si.at(i, 0)) * forcing.amplitude;
            }
            let conj: Vec<c64> = b.iter().map(|z| z.conj()).collect();
            let (wb, wc) = (self.times_w(&b), self.times_w(&conj));
            let big = forcing.omega;
            self.up = (0..2 * n).map(|i| wb[i] / (I * big - self.lam[i])).collect();
            self.down = (0..2 * n).map(|i| wc[i] / (-I * big - self.lam[i])).collect();
        }
        self.forcing = forcing;
        self.theta0 = theta;
        self.t0 = t;
        self.eta0 = self.times_w(&Self::state(&x, &v));
    }
}

// ------------------------------------------------------------- the continuum's modes

/// The flexible modes' κL, the modes' shapes along `s_grid` (rigid first, a row each, ∫φ² ds = 1) and how many
/// are rigid, on a unit length (`unit_shapes`).
#[derive(Clone, Debug)]
pub struct UnitShapes {
    pub roots: Vec<f64>,
    pub shapes: Vec<Vec<f64>>,
    pub rigid: usize,
}

type ShapesKey = (Kind, End, End, usize);
/// A plate's modes' ω and shapes on its grid.
type PlateShapes = std::rc::Rc<(Vec<f64>, Vec<Vec<f64>>)>;
/// A plate, its grid's points and its modes' count, and their shapes.
type PlateEntry = (Plate, usize, usize, PlateShapes);

thread_local! {
    static UNIT: RefCell<HashMap<ShapesKey, std::rc::Rc<UnitShapes>>> = RefCell::new(HashMap::new());
    static PLATES: RefCell<Vec<PlateEntry>> = const { RefCell::new(Vec::new()) };
}

/// The end conditions' null vector: the right singular vector of the smallest singular value.
fn null_vector(mat: [[f64; 4]; 4]) -> [f64; 4] {
    let a = FMat::<f64>::from_fn(4, 4, |i, j| mat[i][j]);
    let svd = a.svd().expect("a 4 × 4 SVD");
    let v = svd.V();
    std::array::from_fn(|i| v[(i, 3)])
}

pub fn unit_shapes(kind: Kind, left: End, right: End, count: usize) -> std::rc::Rc<UnitShapes> {
    let key = (kind, left, right, count);
    if let Some(u) = UNIT.with(|c| c.borrow().get(&key).cloned()) {
        return u;
    }
    let s = s_grid(S_POINTS);
    let unit = Continuum::new(kind, 1.0, left, right);
    let roots = unit.exact_wavenumbers(count);
    let flexible: Vec<Vec<f64>> = roots
        .iter()
        .map(|beta| {
            if kind != Kind::Beam {
                return s
                    .iter()
                    .map(|x| {
                        if left == End::Fixed {
                            (beta * x).sin()
                        } else {
                            (beta * x).cos()
                        }
                    })
                    .collect();
            }
            let a = null_vector(beam_matrix(left, right, *beta));
            s.iter().map(|x| dot(&beam_basis(beta * x, *beta, 0), &a)).collect()
        })
        .collect();
    let rigid_shapes: Vec<Vec<f64>> = match unit.rigid_modes() {
        0 => vec![],
        1 => vec![
            s.iter()
                .map(|x| {
                    if left == End::Pinned {
                        *x
                    } else if right == End::Pinned {
                        1.0 - x
                    } else {
                        1.0
                    }
                })
                .collect(),
        ],
        _ => vec![vec![1.0; s.len()], s.iter().map(|x| x - 0.5).collect()],
    };
    let rigid = rigid_shapes.len();
    let w = trapezoid_weights(s.len());
    let shapes = rigid_shapes
        .into_iter()
        .chain(flexible)
        .map(|row| {
            let norm = row.iter().zip(&w).map(|(r, w)| r * r * w).sum::<f64>().sqrt();
            row.iter().map(|r| r / norm).collect()
        })
        .collect();
    let out = std::rc::Rc::new(UnitShapes { roots, shapes, rigid });
    UNIT.with(|c| c.borrow_mut().insert(key, out.clone()));
    out
}

/// The continuum's modes' ω (rad/s), the rigid ones 0, in `unit_shapes`' order: a beam's by its theory, on
/// Euler–Bernoulli's wavenumbers.
pub fn continuum_omega(c: &Continuum, theory: Theory, poisson: f64, count: usize) -> Vec<f64> {
    let u = unit_shapes(c.kind, c.left, c.right, count);
    let mut out = vec![0.0; u.rigid];
    for root in &u.roots {
        let kappa = root / c.length;
        out.push(if c.kind == Kind::Beam && theory != Theory::Euler {
            let beam = Beam::new(
                c.length,
                c.depth,
                c.width,
                Material {
                    e: c.modulus,
                    nu: poisson,
                    rho: c.density,
                },
            );
            beam_omega(&beam, kappa, theory, false)
        } else {
            c.omega(kappa)
        });
    }
    out
}

/// A 4 × 4 system solved by elimination with partial pivoting.
fn solve4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> [f64; 4] {
    for col in 0..4 {
        let p = (col..4)
            .max_by(|x, y| a[*x][col].abs().total_cmp(&a[*y][col].abs()))
            .unwrap_or(col);
        a.swap(p, col);
        b.swap(p, col);
        for r in col + 1..4 {
            let f = a[r][col] / a[col][col];
            for c in col..4 {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0; 4];
    for r in (0..4).rev() {
        x[r] = (b[r] - (r + 1..4).map(|c| a[r][c] * x[c]).sum::<f64>()) / a[r][r];
    }
    x
}

/// The static shape along s when the left end, held, is moved by 1 (the others held as they are), or None when
/// the left end is free (it's pushed, not shaken).
pub fn support_shape(c: &Continuum) -> Option<Vec<f64>> {
    let s = s_grid(S_POINTS);
    if c.left == End::Free {
        return None;
    }
    if c.kind != Kind::Beam {
        return Some(if c.right == End::Fixed {
            s.iter().map(|x| 1.0 - x).collect()
        } else {
            vec![1.0; s.len()]
        });
    }
    let row = |at: f64, order: usize| -> [f64; 4] {
        match order {
            0 => [1.0, at, at * at, at.powi(3)],
            1 => [0.0, 1.0, 2.0 * at, 3.0 * at * at],
            2 => [0.0, 0.0, 2.0, 6.0 * at],
            _ => [0.0, 0.0, 0.0, 6.0],
        }
    };
    let cond = |e: End| match e {
        End::Clamped | End::Fixed => [0, 1],
        End::Pinned => [0, 2],
        End::Free => [2, 3],
    };
    let (l, r) = (cond(c.left), cond(c.right));
    let mat = [row(0.0, l[0]), row(0.0, l[1]), row(1.0, r[0]), row(1.0, r[1])];
    let k = solve4(mat, [1.0, 0.0, 0.0, 0.0]);
    Some(
        s.iter()
            .map(|x| k[0] + k[1] * x + k[2] * x * x + k[3] * x.powi(3))
            .collect(),
    )
}

/// μ times the wave's phase speed at Ω: what a free end pushed by the drive works against.
pub fn impedance(c: &Continuum, omega: f64) -> f64 {
    let mu = c.mass_per_length();
    if c.kind != Kind::Beam {
        return mu * c.speed();
    }
    mu * (c.speed() * omega.max(1e-12)).sqrt() // ω/κ with ω = aκ²
}

/// The continuum by its modes, drawn along `s_grid`.
pub fn continuum_body(c: &Continuum, zeta: f64, theory: Theory, poisson: f64, count: usize) -> ModalBody {
    let u = unit_shapes(c.kind, c.left, c.right, count);
    let m = c.mass_per_length() * c.length;
    let phi: Vec<Vec<f64>> = u
        .shapes
        .iter()
        .map(|row| row.iter().map(|x| x / m.sqrt()).collect())
        .collect();
    let omega = continuum_omega(c, theory, poisson, count);
    let static_ = support_shape(c);
    let gamma = static_.as_ref().map(|st| {
        let w = trapezoid_weights(st.len());
        phi.iter()
            .map(|row| row.iter().zip(st).zip(&w).map(|((p, s), w)| p * s * w).sum::<f64>() * m)
            .collect()
    });
    let n = omega.len();
    ModalBody::new(omega, vec![zeta; n], phi, static_, gamma)
}

/// The drive on the continuum's modes: the support's inertia where the left end is held, a push ZΩY cos θ on the
/// free end where it isn't.
pub fn continuum_forcing(body: &ModalBody, c: &Continuum, amplitude: f64, omega: f64) -> Forcing {
    if amplitude == 0.0 || omega <= 0.0 {
        return Forcing::default();
    }
    if let Some(g) = &body.gamma {
        return Forcing {
            amplitude,
            omega,
            p: Some(g.iter().map(|g| c64::new(omega * omega * g, 0.0)).collect()),
            support: true,
        };
    }
    let z = impedance(c, omega);
    Forcing {
        amplitude,
        omega,
        p: Some(body.phi.iter().map(|row| I * z * omega * row[0]).collect()),
        support: false,
    }
}

/// Modal coordinates for a displacement u and velocity v along `s_grid`, the shaken support's static part at t
/// taken out.
pub fn continuum_coords(body: &ModalBody, c: &Continuum, u: &[f64], v: &[f64], t: f64) -> (Vec<f64>, Vec<f64>) {
    let m = c.mass_per_length() * c.length;
    let w: Vec<f64> = trapezoid_weights(u.len()).iter().map(|w| w * m).collect();
    let (y, yd) = body.support(t);
    let (mut u, mut v) = (u.to_vec(), v.to_vec());
    if let Some(st) = &body.static_ {
        for i in 0..u.len() {
            u[i] -= y * st[i];
            v[i] -= yd * st[i];
        }
    }
    let project = |x: &[f64]| -> Vec<f64> {
        body.phi
            .iter()
            .map(|row| row.iter().zip(x).zip(&w).map(|((p, x), w)| p * x * w).sum())
            .collect()
    };
    (project(&u), project(&v))
}

/// The continuum's shape along s with a hand holding s = `at` at 1, or zeros where that point can't move: a
/// string's or bar's in closed form, a beam's from its modes.
pub fn static_shape(c: &Continuum, at: f64, theory: Theory) -> Vec<f64> {
    let s = s_grid(S_POINTS);
    if c.kind != Kind::Beam {
        let ones = vec![1.0; s.len()];
        return string_static(&s, at, c.left, c.right, &ones, &ones);
    }
    let body = continuum_body(c, 0.0, theory, POISSON, MODES_1D);
    let mut shape = vec![0.0; s.len()];
    for (row, w) in body.phi.iter().zip(&body.omega) {
        if *w > 0.0 {
            let p = interp(at, &s, row);
            for (o, r) in shape.iter_mut().zip(row) {
                *o += p / (w * w) * r;
            }
        }
    }
    let peak = interp(at, &s, &shape);
    let top = shape.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if peak.abs() > 1e-12 * top.max(1e-300) {
        shape.iter().map(|x| x / peak).collect()
    } else {
        vec![0.0; s.len()]
    }
}

fn cumulative(f: &[f64], s: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; s.len()];
    for i in 1..s.len() {
        out[i] = out[i - 1] + 0.5 * (f[i] + f[i - 1]) * (s[i] - s[i - 1]);
    }
    out
}

/// A string's or bar's static shape along s with a point force at `at`, scaled so it's 1 there (`string_static`).
/// `compliance` and `mass` are per length, relative (a joint's sides).
pub fn string_static(s: &[f64], at: f64, left: End, right: End, compliance: &[f64], mass: &[f64]) -> Vec<f64> {
    let (held_left, held_right) = (left != End::Free, right != End::Free);
    let n = s.len();
    let ds: Vec<f64> = (0..n - 1).map(|i| s[i + 1] - s[i]).collect();
    let g: Vec<f64> = (0..n - 1).map(|i| 0.5 * (compliance[i] + compliance[i + 1])).collect();
    let past: Vec<f64> = (0..n - 1).map(|i| (s[i + 1] - s[i].max(at)).max(0.0)).collect();
    let integrate = |smooth: &[f64]| -> Vec<f64> {
        let mut u = vec![0.0; n];
        for i in 0..n - 1 {
            u[i + 1] = u[i] + g[i] * (0.5 * (smooth[i] + smooth[i + 1]) * ds[i] - past[i]);
        }
        u
    };
    let smooth: Vec<f64> = if held_left && held_right {
        let k = dot(&g, &past) / dot(&g, &ds);
        vec![k; n]
    } else if held_left {
        vec![1.0; n]
    } else if held_right {
        vec![0.0; n]
    } else {
        let m = cumulative(mass, s);
        let last = m[n - 1];
        m.iter().map(|x| x / last).collect()
    };
    let mut u = integrate(&smooth);
    if held_right && !held_left {
        let last = u[n - 1];
        u.iter_mut().for_each(|x| *x -= last);
    }
    if !(held_left || held_right) {
        let w: Vec<f64> = trapezoid_weights(n).iter().zip(mass).map(|(w, m)| w * m).collect();
        let mean = dot(&u, &w) / w.iter().sum::<f64>();
        u.iter_mut().for_each(|x| *x -= mean);
    }
    let i = (s.partition_point(|x| *x <= at) as i64 - 1).clamp(0, ds.len() as i64 - 1) as usize;
    let peak = u[i] + g[i] * 0.5 * (smooth[i] + smooth[i + 1]) * (at - s[i]);
    let top = u.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if peak.abs() > 1e-12 * top.max(1e-300) {
        u.iter().map(|x| x / peak).collect()
    } else {
        vec![0.0; n]
    }
}

// ------------------------------------------------------------- the mesh

/// The mesh: N elements, its mass shared out by `scheme`; `cell_ratio` m₂/m₁ alternates the nodes' masses (two
/// masses a cell; 1: uniform); a joint at `joint_at` (s) with the far side's impedance `joint_ratio` times; the
/// right end a matched dashpot when `matched`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshSpec {
    pub elements: usize,
    pub scheme: Scheme,
    pub cell_ratio: f64,
    pub joint_at: Option<f64>,
    pub joint_ratio: f64,
    pub matched: bool,
}

impl MeshSpec {
    pub fn new(elements: usize) -> Self {
        Self {
            elements,
            scheme: Scheme::Lumped,
            cell_ratio: 1.0,
            joint_at: None,
            joint_ratio: 2.0,
            matched: false,
        }
    }
}

/// The medium past a joint with `ratio` times its impedance: a string's mass per length × ratio² (same tension),
/// a bar's section × ratio (its width).
pub fn far_side(c: &Continuum, ratio: f64) -> Continuum {
    if c.kind == Kind::String {
        Continuum {
            line_density: c.line_density * ratio * ratio,
            ..*c
        }
    } else {
        Continuum {
            width: c.width * ratio,
            ..*c
        }
    }
}

pub fn joint_node(spec: &MeshSpec) -> Option<usize> {
    spec.joint_at.map(|at| {
        let n = (at * spec.elements as f64).round_ties_even() as i64;
        n.clamp(1, spec.elements as i64 - 1) as usize
    })
}

/// Each node's mass factor in a two-masses-a-cell chain: alternating 2/(1 + r), 2r/(1 + r).
pub fn node_masses(spec: &MeshSpec) -> Vec<f64> {
    let r = spec.cell_ratio;
    (0..=spec.elements)
        .map(|i| {
            if i % 2 == 0 {
                2.0 / (1.0 + r)
            } else {
                2.0 * r / (1.0 + r)
            }
        })
        .collect()
}

/// The mesh's matrices, condensed (the lumped beam's slopes) and split into the moving DOFs a, the shaken node
/// and the held ones (`Mesh`).
#[derive(Clone)]
pub struct Mesh {
    pub continuum: Continuum,
    pub spec: MeshSpec,
    pub d: usize,
    pub h: f64,
    pub nodes: Vec<f64>,
    pub shaken: Option<usize>,
    pub a: Vec<usize>,
    pub o: Vec<usize>,
    pub size: usize,
    pub ta: Vec<Vec<f64>>, // x_a → every DOF: a row a DOF, a column a moving DOF
    pub ty: Vec<f64>,      // the shaken support's y → every DOF
    pub k: Mat,
    pub m: Mat,
    pub c: Mat,
    pub kcb: Vec<f64>,
    pub mab: Vec<f64>,
    pub far: Continuum,
}

impl Mesh {
    pub fn new(c: &Continuum, spec: &MeshSpec) -> Self {
        let n_el = spec.elements;
        let d = c.dofs_per_node();
        let size = (n_el + 1) * d;
        let h = c.length / n_el as f64;
        let nodes = (0..=n_el).map(|i| c.length * i as f64 / n_el as f64).collect();
        let (mut k, mut m) = (Mat::zeros(size, size), Mat::zeros(size, size));
        let jn = joint_node(spec);
        let far = if jn.is_some() {
            far_side(c, spec.joint_ratio)
        } else {
            *c
        };
        for e in 0..n_el {
            let medium = if jn.is_some_and(|j| e >= j) { &far } else { c };
            let (ke, me) = element_matrices(medium, h, spec.scheme);
            for i in 0..2 * d {
                for j in 0..2 * d {
                    let (r, q) = (e * d + i, e * d + j);
                    k.set(r, q, k.at(r, q) + ke.at(i, j));
                    m.set(r, q, m.at(r, q) + me.at(i, j));
                }
            }
        }
        if spec.cell_ratio != 1.0 {
            let w: Vec<f64> = node_masses(spec).iter().flat_map(|x| vec![*x; d]).collect();
            for i in 0..size {
                for j in 0..size {
                    m.set(i, j, m.at(i, j) * (w[i] * w[j]).sqrt());
                }
            }
        }
        let mut cmat = Mat::zeros(size, size);
        let mut right = c.right;
        if spec.matched {
            right = End::Free;
            cmat.set(size - d, size - d, (far.rigidity() * far.mass_per_length()).sqrt());
        }
        let mut held = Vec::new();
        for (node, end) in [(0, c.left), (n_el, right)] {
            if end != End::Free {
                held.push(node * d);
            }
            if end == End::Clamped {
                held.push(node * d + 1);
            }
        }
        let shaken = (c.left != End::Free).then_some(0);
        let free: Vec<usize> = (0..size).filter(|i| !held.contains(i)).collect();
        let o: Vec<usize> = free
            .iter()
            .copied()
            .filter(|j| free.iter().all(|i| m.at(*i, *j) == 0.0))
            .collect();
        let a: Vec<usize> = free.iter().copied().filter(|i| !o.contains(i)).collect();
        let mut ta = vec![vec![0.0; a.len()]; size];
        for (col, i) in a.iter().enumerate() {
            ta[*i][col] = 1.0;
        }
        let mut ty = vec![0.0; size];
        let (mut kcb, mut mab) = (vec![0.0; a.len()], vec![0.0; a.len()]);
        if let Some(b) = shaken {
            ty[b] = 1.0;
            kcb = a.iter().map(|i| k.at(*i, b)).collect();
            mab = a.iter().map(|i| m.at(*i, b)).collect();
        }
        let kaa = k.select(&a, &a);
        let kc = if o.is_empty() {
            kaa
        } else {
            let koo = k.select(&o, &o);
            let solve_oa = solve(koo.clone(), k.select(&o, &a));
            for (r, i) in o.iter().enumerate() {
                for (col, x) in ta[*i].iter_mut().enumerate() {
                    *x = -solve_oa.at(r, col);
                }
            }
            let kao = k.select(&a, &o);
            let kc = kaa.combine(1.0, &kao.matmul(&solve_oa), -1.0);
            if let Some(b) = shaken {
                let kob = Mat::from_rows(o.len(), 1, o.iter().map(|i| k.at(*i, b)).collect());
                let solve_ob = solve(koo, kob);
                for (r, i) in o.iter().enumerate() {
                    ty[*i] = -solve_ob.at(r, 0);
                }
                let corr = kao.matmul(&solve_ob);
                for (r, x) in kcb.iter_mut().enumerate() {
                    *x -= corr.at(r, 0);
                }
            }
            kc
        };
        Self {
            continuum: *c,
            spec: *spec,
            d,
            h,
            nodes,
            shaken,
            m: m.select(&a, &a),
            c: cmat.select(&a, &a),
            k: kc,
            a,
            o,
            size,
            ta,
            ty,
            kcb,
            mab,
            far,
        }
    }

    /// The moving DOFs' force per unit support displacement, at Ω: −(K_ab − Ω²M_ab).
    pub fn support_force(&self, omega: f64) -> Vec<f64> {
        self.kcb
            .iter()
            .zip(&self.mab)
            .map(|(k, m)| -(k - omega * omega * m))
            .collect()
    }

    /// The free left end pushed, ZΩ cos θ a unit Y, as a complex force.
    pub fn push_force(&self, omega: f64) -> Vec<c64> {
        let mut f = vec![ZERO; self.a.len()];
        let at = self.a.iter().position(|i| *i == 0).expect("the left end moves");
        f[at] = I * impedance(&self.continuum, omega) * omega;
        f
    }

    /// Every DOF from the moving ones (the held and the shaken at 0).
    pub fn dofs(&self, values: &[f64]) -> Vec<f64> {
        self.ta.iter().map(|row| dot(row, values)).collect()
    }

    pub fn deflections(&self, full: &[f64]) -> Vec<f64> {
        full.iter().step_by(self.d).copied().collect()
    }
}

/// The mesh's body: by its modes, or with a dashpot by its state's.
#[derive(Clone)]
pub enum MeshBody {
    Modal(ModalBody),
    Complex(ComplexBody),
}

impl MeshBody {
    pub fn body(&self) -> &dyn Body {
        match self {
            MeshBody::Modal(b) => b,
            MeshBody::Complex(b) => b,
        }
    }

    pub fn body_mut(&mut self) -> &mut dyn Body {
        match self {
            MeshBody::Modal(b) => b,
            MeshBody::Complex(b) => b,
        }
    }
}

/// The mesh by its modes (or, with a dashpot, its state's), its outputs every DOF.
pub fn mesh_body(mesh: &Mesh, zeta: f64) -> MeshBody {
    let out_static = mesh.shaken.map(|_| mesh.ty.clone());
    let n = mesh.a.len();
    if mesh.spec.matched {
        let phi: Vec<Vec<f64>> = (0..n).map(|j| mesh.ta.iter().map(|row| row[j]).collect()).collect();
        return MeshBody::Complex(ComplexBody::new(&mesh.k, &mesh.m, &mesh.c, phi, out_static));
    }
    let (lam, vecs) = generalized_eigen(&mesh.k, &mesh.m);
    let mut omega: Vec<f64> = lam.iter().map(|l| l.max(0.0).sqrt()).collect();
    let top = omega.last().copied().unwrap_or(0.0).max(1e-300);
    omega.iter_mut().for_each(|w| {
        if *w < 1e-6 * top {
            *w = 0.0;
        }
    });
    let phi: Vec<Vec<f64>> = (0..vecs.cols)
        .map(|j| {
            let col: Vec<f64> = (0..n).map(|i| vecs.at(i, j)).collect();
            mesh.dofs(&col)
        })
        .collect();
    MeshBody::Modal(ModalBody::new(omega, vec![zeta; n], phi, out_static, None))
}

/// The modes on the moving DOFs (a column each, as rows here: a mode a row), from the outputs they map to.
fn mass_normalized(body: &ModalBody, mesh: &Mesh) -> Vec<Vec<f64>> {
    body.phi
        .iter()
        .map(|row| mesh.a.iter().map(|i| row[*i]).collect())
        .collect()
}

/// The drive on the mesh: its left node shaken where it's held, pushed where it's free.
pub fn mesh_forcing(body: &MeshBody, mesh: &Mesh, amplitude: f64, omega: f64) -> Forcing {
    if amplitude == 0.0 || omega <= 0.0 {
        return Forcing::default();
    }
    let support = mesh.shaken.is_some();
    let f: Vec<c64> = if support {
        mesh.support_force(omega).iter().map(|x| c64::new(*x, 0.0)).collect()
    } else {
        mesh.push_force(omega)
    };
    let p = match body {
        MeshBody::Complex(_) => f,
        MeshBody::Modal(b) => mass_normalized(b, mesh)
            .iter()
            .map(|row| row.iter().zip(&f).map(|(r, f)| f * *r).sum())
            .collect(),
    };
    Forcing {
        amplitude,
        omega,
        p: Some(p),
        support,
    }
}

/// The body's coordinates for every DOF's displacement and velocity (only the moving ones count).
pub fn mesh_coords(body: &MeshBody, mesh: &Mesh, x_full: &[f64], v_full: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = mesh.a.iter().map(|i| x_full[*i]).collect();
    let v: Vec<f64> = mesh.a.iter().map(|i| v_full[*i]).collect();
    let MeshBody::Modal(b) = body else {
        return (x, v);
    };
    let n = mesh.a.len();
    let times_m = |y: &[f64]| -> Vec<f64> { (0..n).map(|i| (0..n).map(|j| mesh.m.at(i, j) * y[j]).sum()).collect() };
    let (mx, mv) = (times_m(&x), times_m(&v));
    let vecs = mass_normalized(b, mesh);
    (
        vecs.iter().map(|r| dot(r, &mx)).collect(),
        vecs.iter().map(|r| dot(r, &mv)).collect(),
    )
}

/// Every DOF's value for a shape u along s: the deflections at the nodes, a beam's slopes from u's slope.
pub fn mesh_field_from(c: &Continuum, mesh: &Mesh, s: &[f64], u: &[f64]) -> Vec<f64> {
    let mut full = vec![0.0; mesh.size];
    let nodes: Vec<f64> = mesh.nodes.iter().map(|x| x / c.length).collect();
    for (i, x) in nodes.iter().enumerate() {
        full[i * mesh.d] = interp(*x, s, u);
    }
    if mesh.d == 2 {
        let slope: Vec<f64> = gradient(u, s).iter().map(|g| g / c.length).collect();
        for (i, x) in nodes.iter().enumerate() {
            full[2 * i + 1] = interp(*x, s, &slope);
        }
    }
    full
}

/// A shape on every DOF between the nodes, along s, as the elements interpolate it.
pub fn dof_curve(mesh: &Mesh, full: &[f64], s: &[f64]) -> Vec<f64> {
    let n_el = mesh.spec.elements;
    s.iter()
        .map(|s| {
            let x = s.clamp(0.0, 1.0) * n_el as f64;
            let e = (x as usize).min(n_el - 1);
            let r = x - e as f64;
            if mesh.d == 1 {
                return full[e] * (1.0 - r) + full[e + 1] * r;
            }
            let h = mesh.h;
            let (w1, t1, w2, t2) = (full[2 * e], full[2 * e + 1], full[2 * e + 2], full[2 * e + 3]);
            w1 * (1.0 - 3.0 * r * r + 2.0 * r.powi(3))
                + t1 * h * (r - 2.0 * r * r + r.powi(3))
                + w2 * (3.0 * r * r - 2.0 * r.powi(3))
                + t2 * h * (-(r * r) + r.powi(3))
        })
        .collect()
}

// ------------------------------------------------------------- the waveguide

/// A string's or bar's continuum as d'Alembert's two waves (`Waveguide`): `x` its cells' places, a joint's far
/// side's at its own speed; stepped `tau` at a time.
#[derive(Clone, Debug)]
pub struct Waveguide {
    pub continuum: Continuum,
    pub far: Continuum,
    pub joint_x: Option<f64>,
    pub tau: f64,
    pub x: Vec<f64>,
    pub speed: Vec<f64>,
    pub junction: Option<usize>,
    pub left_free: bool,
    pub rho_right: f64,
    pub scatter: (f64, f64),
    pub r: Vec<f64>,
    pub l: Vec<f64>,
    r_in: f64,
    pub t: f64,
    pub forcing: Forcing,
    pub theta0: f64,
    pub t0: f64,
    base: f64,
}

impl Waveguide {
    pub fn new(c: &Continuum, spec: &MeshSpec) -> Self {
        assert!(c.kind != Kind::Beam, "a beam's waves aren't a waveguide's");
        let far = if spec.joint_at.is_some() {
            far_side(c, spec.joint_ratio)
        } else {
            *c
        };
        let joint_x = joint_node(spec).map(|n| n as f64 * c.length / spec.elements as f64);
        let mut sides = vec![(0.0, joint_x.unwrap_or(c.length), c.speed())];
        if let Some(j) = joint_x {
            sides.push((j, c.length, far.speed()));
        }
        let transit: f64 = sides.iter().map(|(a, b, v)| (b - a) / v).sum();
        let tau = transit / CELLS as f64;
        let (mut x, mut speed, mut first_len) = (Vec::new(), Vec::new(), 0);
        for (i, (a, b, v)) in sides.iter().enumerate() {
            let cells = (((b - a) / (v * tau)).round_ties_even() as usize).max(1);
            let pts: Vec<f64> = (0..=cells).map(|k| a + (b - a) * k as f64 / cells as f64).collect();
            let pts = if i > 0 { pts[1..].to_vec() } else { pts };
            if i == 0 {
                first_len = pts.len();
            }
            speed.extend(vec![*v; pts.len()]);
            x.extend(pts);
        }
        let n = x.len();
        let q = spec.joint_ratio;
        Self {
            continuum: *c,
            far,
            joint_x,
            tau,
            junction: joint_x.map(|_| first_len - 1),
            x,
            speed,
            left_free: c.left == End::Free,
            rho_right: if spec.matched {
                0.0
            } else if c.right == End::Free {
                1.0
            } else {
                -1.0
            },
            scatter: ((1.0 - q) / (1.0 + q), 2.0 / (1.0 + q)),
            r: vec![0.0; n],
            l: vec![0.0; n],
            r_in: 0.0,
            t: 0.0,
            forcing: Forcing::default(),
            theta0: 0.0,
            t0: 0.0,
            base: 0.0,
        }
    }

    pub fn theta(&self, t: f64) -> f64 {
        self.theta0 + self.forcing.omega * (t - self.t0)
    }

    /// The shaken support's displacement and velocity at t (0, 0 when it isn't).
    pub fn support(&self, t: f64) -> (f64, f64) {
        let f = &self.forcing;
        if !(f.on() && f.support) {
            return (0.0, 0.0);
        }
        let th = self.theta(t);
        (f.amplitude * th.sin(), f.amplitude * f.omega * th.cos())
    }

    pub fn drive_value(&self, t: f64) -> f64 {
        if self.forcing.on() {
            self.forcing.amplitude * self.theta(t).sin()
        } else {
            0.0
        }
    }

    pub fn set_drive(&mut self, t: f64, forcing: Forcing, theta: f64) {
        let old = if self.left_free {
            self.drive_value(t) - self.base
        } else {
            0.0
        };
        self.forcing = forcing;
        self.theta0 = theta;
        self.t0 = t;
        self.base = self.drive_value(t) - old; // the pushed end's integral runs on
    }

    /// From a displacement and velocity at the cells: r = (u − D)/2, l = (u + D)/2, D = P/Z (`Waveguide.start`).
    pub fn start(&mut self, t: f64, u: &[f64], v: &[f64]) {
        self.t = t;
        let n = self.x.len();
        let mut mu = vec![self.continuum.mass_per_length(); n];
        if let Some(j) = self.junction {
            for m in mu.iter_mut().skip(j + 1) {
                *m = self.far.mass_per_length();
            }
        }
        let z: Vec<f64> = mu.iter().zip(&self.speed).map(|(m, c)| m * c).collect();
        let muv: Vec<f64> = mu.iter().zip(v).map(|(m, v)| m * v).collect();
        let mut p = cumulative(&muv, &self.x);
        let last = p[n - 1];
        if self.rho_right == 0.0 {
            p.iter_mut().for_each(|x| *x = *x - last - z[n - 1] * u[n - 1]);
        } else if self.rho_right > 0.0 && !self.left_free {
            p.iter_mut().for_each(|x| *x -= last);
        }
        for i in 0..n {
            let d = p[i] / z[i];
            self.r[i] = 0.5 * (u[i] - d);
            self.l[i] = 0.5 * (u[i] + d);
        }
        self.r_in = 0.0;
        if let Some(j) = self.junction {
            self.r_in = self.r[j];
            self.r[j] = 0.5 * (u[j] - p[j] / (self.far.mass_per_length() * self.far.speed()));
        }
    }

    /// Step on to `until` (whole steps); the times stepped to.
    pub fn steps(&mut self, until: f64) -> Vec<f64> {
        let mut times = Vec::new();
        while self.t + self.tau <= until + 1e-12 * self.tau {
            self.t += self.tau;
            self.step();
            times.push(self.t);
        }
        times
    }

    fn step(&mut self) {
        let n = self.x.len();
        let j = self.junction;
        let (r_in, l_in) = j.map_or((0.0, 0.0), |j| (self.r[j - 1], self.l[j + 1]));
        self.r.copy_within(0..n - 1, 1);
        self.l.copy_within(1..n, 0);
        let drive = self.drive_value(self.t);
        self.r[0] = if self.left_free {
            self.l[0] + drive - self.base
        } else {
            drive - self.l[0]
        };
        self.l[n - 1] = self.rho_right * self.r[n - 1];
        if let Some(j) = j {
            let (refl, trans) = self.scatter;
            self.l[j] = refl * r_in + (2.0 - trans) * l_in;
            self.r[j] = trans * r_in - refl * l_in;
            self.r_in = r_in;
        }
    }

    pub fn displacement(&self) -> Vec<f64> {
        let mut u: Vec<f64> = self.r.iter().zip(&self.l).map(|(r, l)| r + l).collect();
        if let Some(j) = self.junction {
            u[j] = self.r_in + self.l[j];
        }
        u
    }

    /// The displacement and velocity at the cells: v = c(l′ − r′).
    pub fn fields(&self) -> (Vec<f64>, Vec<f64>) {
        let diff: Vec<f64> = self.l.iter().zip(&self.r).map(|(l, r)| l - r).collect();
        let g = gradient(&diff, &self.x);
        (
            self.displacement(),
            g.iter().zip(&self.speed).map(|(g, c)| g * c).collect(),
        )
    }
}

// ------------------------------------------------------------- the plate

/// Where the plate is drawn: x along a, y along b (m; a circular plate's from its center), and which points are on
/// it (a row a y).
#[derive(Clone, Debug, PartialEq)]
pub struct PlateGrid {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub inside: Vec<bool>, // flattened, a row a y
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..n).map(|i| a + (b - a) * i as f64 / (n - 1) as f64).collect()
}

pub fn plate_grid(plate: &Plate, points: usize) -> PlateGrid {
    if plate.circular {
        let x = linspace(-plate.a, plate.a, points);
        let inside = x
            .iter()
            .flat_map(|y| x.iter().map(move |x| x.hypot(*y) <= plate.a * (1.0 + 1e-9)))
            .collect();
        return PlateGrid {
            x: x.clone(),
            y: x,
            inside,
        };
    }
    let longer = plate.a.max(plate.b);
    let nx = ((points as f64 * plate.a / longer).round_ties_even() as usize).max(11);
    let ny = ((points as f64 * plate.b / longer).round_ties_even() as usize).max(11);
    PlateGrid {
        x: linspace(0.0, plate.a, nx),
        y: linspace(0.0, plate.b, ny),
        inside: vec![true; nx * ny],
    }
}

/// The plate's modes' ω and shapes on its grid (flattened, a row each, ∫ρhφ² dA = 1).
fn plate_shapes(plate: &Plate, points: usize, count: usize) -> PlateShapes {
    if let Some(found) = PLATES.with(|c| {
        c.borrow()
            .iter()
            .find(|(p, n, k, _)| p == plate && *n == points && *k == count)
            .map(|e| e.3.clone())
    }) {
        return found;
    }
    let grid = plate_grid(plate, points);
    let out = if !plate.circular {
        let modes = rect_modes(plate, count);
        let norm = (plate.surface_mass() * plate.a * plate.b / 4.0).sqrt();
        let shapes = modes
            .iter()
            .map(|md| {
                grid.y
                    .iter()
                    .flat_map(|y| {
                        grid.x.iter().map(move |x| {
                            (md.m as f64 * PI * x / plate.a).sin() * (md.n as f64 * PI * y / plate.b).sin() / norm
                        })
                    })
                    .collect()
            })
            .collect();
        (modes.iter().map(|m| TWO_PI * m.freq_hz).collect(), shapes)
    } else {
        let (lams, shapes) = unit_circle(points, count);
        let scale = 1.0 / (plate.surface_mass() * plate.a * plate.a).sqrt();
        (
            lams.iter()
                .map(|l| l * l * plate.scale() / (plate.a * plate.a))
                .collect(),
            shapes.iter().map(|r| r.iter().map(|x| x * scale).collect()).collect(),
        )
    };
    let out = std::rc::Rc::new(out);
    PLATES.with(|c| {
        let mut c = c.borrow_mut();
        if c.len() >= 16 {
            c.remove(0);
        }
        c.push((*plate, points, count, out.clone()));
    });
    out
}

/// The clamped circular plate's modes on a unit radius with ρh = 1: each's λ and its shape on the grid
/// (flattened, ∫φ² dA = 1); a mode with nodal diameters a pair, cos nθ and sin nθ (`_unit_circle`).
fn unit_circle(points: usize, count: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let unit = Plate {
        a: 1.0,
        b: 1.0,
        thickness: 0.003,
        material: Material::default(),
        circular: true,
    };
    let grid = plate_grid(&unit, points);
    let modes = circular_modes(&unit, count);
    let rr = linspace(0.0, 1.0, 2001);
    let mut found: Vec<(f64, Vec<f64>)> = Vec::new();
    for md in &modes {
        let (n, lam) = (md.m as u32, md.root);
        let ratio = bessel_j(n, lam) / bessel_i(n, lam);
        let radial = |r: f64| bessel_j(n, lam * r) - ratio * bessel_i(n, lam * r);
        let fine: Vec<f64> = rr.iter().map(|r| radial(*r).powi(2) * r).collect();
        let norm = crate::numeric::trapezoid(&fine, &rr);
        let points_rt: Vec<(f64, f64, bool)> = grid
            .y
            .iter()
            .enumerate()
            .flat_map(|(i, y)| {
                let inside = &grid.inside;
                let nx = grid.x.len();
                grid.x
                    .iter()
                    .enumerate()
                    .map(move |(j, x)| (x.hypot(*y).min(1.0), y.atan2(*x), inside[i * nx + j]))
            })
            .collect();
        let radial_vals: Vec<f64> = points_rt.iter().map(|(r, _, _)| radial(*r)).collect();
        let turns: &[fn(f64) -> f64] = if n > 0 { &[f64::cos, f64::sin] } else { &[f64::cos] };
        let area = if n > 0 { PI } else { TWO_PI };
        for turn in turns {
            let shape = points_rt
                .iter()
                .zip(&radial_vals)
                .map(|((_, th, inside), rad)| {
                    if *inside {
                        rad * turn(n as f64 * th) / (norm * area).sqrt()
                    } else {
                        0.0
                    }
                })
                .collect();
            found.push((lam, shape));
        }
    }
    found.sort_by(|a, b| a.0.total_cmp(&b.0)); // stable, as `np.argsort(kind="stable")`
    found.into_iter().unzip()
}

pub fn plate_body(plate: &Plate, zeta: f64, points: usize, count: usize) -> ModalBody {
    let shapes = plate_shapes(plate, points, count);
    let n = shapes.0.len();
    ModalBody::new(shapes.0.clone(), vec![zeta; n], shapes.1.clone(), None, None)
}

pub fn plate_cell(grid: &PlateGrid) -> f64 {
    (grid.x[1] - grid.x[0]) * (grid.y[1] - grid.y[0])
}

fn nearest(v: &[f64], at: f64) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if (x - at).abs() < (v[best] - at).abs() {
            best = i;
        }
    }
    best
}

/// Each mode's value at (x, y) (the nearest grid point).
pub fn plate_at(body: &ModalBody, grid: &PlateGrid, x: f64, y: f64) -> Vec<f64> {
    let (i, j) = (nearest(&grid.y, y), nearest(&grid.x, x));
    body.phi.iter().map(|row| row[i * grid.x.len() + j]).collect()
}

fn flexibility(body: &ModalBody, p: &[f64]) -> f64 {
    p.iter().zip(&body.omega).map(|(p, w)| p * p / (w * w)).sum()
}

/// The plate held at (x, y) at 1, from its modes' flexibility (zeros where it can't move there).
pub fn plate_static(body: &ModalBody, grid: &PlateGrid, x: f64, y: f64) -> Vec<f64> {
    let p = plate_at(body, grid, x, y);
    let c: Vec<f64> = p.iter().zip(&body.omega).map(|(p, w)| p / (w * w)).collect();
    let shape = combine(&c, &body.phi);
    let peak = flexibility(body, &p);
    if peak > 0.0 {
        shape.iter().map(|s| s / peak).collect()
    } else {
        vec![0.0; shape.len()]
    }
}

/// The force that would hold (x, y) 1 m out if pushed slowly: its static stiffness there.
pub fn drive_force(body: &ModalBody, grid: &PlateGrid, x: f64, y: f64) -> f64 {
    let flex = flexibility(body, &plate_at(body, grid, x, y));
    if flex > 0.0 { 1.0 / flex } else { 0.0 }
}

pub fn plate_forcing(body: &ModalBody, grid: &PlateGrid, at: (f64, f64), amplitude: f64, omega: f64) -> Forcing {
    if amplitude == 0.0 || omega <= 0.0 {
        return Forcing::default();
    }
    let p = plate_at(body, grid, at.0, at.1);
    let k = drive_force(body, grid, at.0, at.1);
    Forcing {
        amplitude,
        omega,
        p: Some(p.iter().map(|p| c64::new(k * p, 0.0)).collect()),
        support: false,
    }
}

/// Values over one plate's grid (flattened) on another's, the same points relative to the plate's sides (or
/// radius); 0 off the plate.
pub fn plate_resample(values: &[f64], old: &PlateGrid, old_plate: &Plate, new: &PlateGrid, plate: &Plate) -> Vec<f64> {
    let scaled = |g: &PlateGrid, p: &Plate| -> (Vec<f64>, Vec<f64>) {
        let by = if p.circular { p.a } else { p.b };
        (
            g.x.iter().map(|x| x / p.a).collect(),
            g.y.iter().map(|y| y / by).collect(),
        )
    };
    let (ox, oy) = scaled(old, old_plate);
    let (nx, ny) = scaled(new, plate);
    let onx = ox.len();
    let field: Vec<Vec<f64>> = (0..oy.len())
        .map(|i| {
            (0..onx)
                .map(|j| {
                    if old.inside[i * onx + j] {
                        values[i * onx + j]
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect();
    let across: Vec<Vec<f64>> = field
        .iter()
        .map(|row| nx.iter().map(|x| interp(*x, &ox, row)).collect())
        .collect();
    let mut out = vec![0.0; ny.len() * nx.len()];
    for j in 0..nx.len() {
        let col: Vec<f64> = across.iter().map(|r| r[j]).collect();
        for (i, y) in ny.iter().enumerate() {
            let k = i * nx.len() + j;
            out[k] = if new.inside[k] { interp(*y, &oy, &col) } else { 0.0 };
        }
    }
    out
}

/// Modal coordinates for a displacement and velocity over the grid (flattened), by ∫ρh φ u dA.
pub fn plate_coords(body: &ModalBody, plate: &Plate, grid: &PlateGrid, u: &[f64], v: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let cell = plate.surface_mass() * plate_cell(grid);
    let w: Vec<f64> = grid.inside.iter().map(|i| if *i { cell } else { 0.0 }).collect();
    let project = |x: &[f64]| -> Vec<f64> {
        body.phi
            .iter()
            .map(|row| row.iter().zip(x).zip(&w).map(|((p, x), w)| p * x * w).sum())
            .collect()
    };
    (project(u), project(v))
}

// ------------------------------------------------------------- the wavenumber, measured

/// What a driven pattern says: its wavenumber (rad/m) and whether it travels; one that doesn't is reported at the
/// band's edge it's past (π/d, or 0).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wavenumber {
    pub kappa: f64,
    pub travels: bool,
}

/// The wavenumber of complex amplitudes at equally spaced points of a uniform stretch, from the recurrence between
/// points `stride` apart, or None when there are too few points or nothing moves (`wavenumber`).
pub fn wavenumber(a: &[c64], spacing: f64, terms: usize, stride: usize) -> Option<Wavenumber> {
    let m = stride.max(1);
    let d = spacing * m as f64;
    let n = a.len();
    if terms == 3 {
        if n < 2 * m + 2 {
            return None;
        }
        let mid = &a[m..n - m];
        let sides: Vec<c64> = (0..n - 2 * m).map(|i| a[i] + a[i + 2 * m]).collect();
        let power: f64 = mid.iter().map(|z| z.norm_sqr()).sum();
        if power <= 0.0 {
            return None;
        }
        let num: c64 = mid.iter().zip(&sides).map(|(x, y)| x.conj() * y).sum();
        return Some(from_cosine(&[num.re / power], d));
    }
    if n < 4 * m + 3 {
        return None;
    }
    let rows = n - 4 * m;
    let c0: Vec<c64> = (0..rows).map(|i| a[m + i] + a[3 * m + i]).collect();
    let c1: Vec<c64> = (0..rows).map(|i| -a[2 * m + i]).collect();
    let rhs: Vec<c64> = (0..rows).map(|i| a[i] + a[4 * m + i]).collect();
    if c0.iter().chain(&c1).all(|z| z.norm() == 0.0) {
        return None;
    }
    let (p, q) = lstsq2(&c0, &c1, &rhs);
    let (p, q) = (p.re, q.re);
    let disc = p * p - 4.0 * (q - 2.0);
    if disc < 0.0 {
        return Some(from_cosine(&[p / 2.0], d));
    }
    let root = disc.sqrt();
    Some(from_cosine(&[(p - root) / 2.0, (p + root) / 2.0], d))
}

/// The least-squares (x, y) of x c0 + y c1 ≈ rhs, by Householder-like Gram–Schmidt on two columns (the minimum-norm
/// one where c1 adds nothing, as `np.linalg.lstsq`).
fn lstsq2(c0: &[c64], c1: &[c64], rhs: &[c64]) -> (c64, c64) {
    let inner = |a: &[c64], b: &[c64]| -> c64 { a.iter().zip(b).map(|(x, y)| x.conj() * y).sum() };
    let n0 = inner(c0, c0).re;
    if n0 == 0.0 {
        let n1 = inner(c1, c1).re;
        return (ZERO, inner(c1, rhs) / n1);
    }
    let r01 = inner(c0, c1) / n0;
    let e1: Vec<c64> = c1.iter().zip(c0).map(|(b, a)| b - r01 * a).collect();
    let n1 = inner(&e1, &e1).re;
    let scale = inner(c1, c1).re.max(n0);
    if n1 <= 1e-28 * scale {
        // the columns are parallel: the minimum-norm solution along c0 + r01 c1
        let t = inner(c0, rhs) / n0; // the fit along c0: x + r01 y = t
        let k = 1.0 + r01.norm_sqr();
        return (t / k, r01.conj() * t / k);
    }
    let y = inner(&e1, rhs) / n1;
    let x = (inner(c0, rhs) - inner(c0, c1) * y) / n0;
    (x, y)
}

fn from_cosine(ys: &[f64], spacing: f64) -> Wavenumber {
    let inside: Vec<f64> = ys.iter().copied().filter(|y| (-2.0..=2.0).contains(y)).collect();
    if !inside.is_empty() {
        let mut y = inside[0];
        for v in &inside {
            if -v.abs() > -y.abs() {
                y = *v; // the one well inside, if both are
            }
        }
        return Wavenumber {
            kappa: (y / 2.0).acos() / spacing,
            travels: true,
        };
    }
    let mut y = ys[0];
    for v in ys {
        if v.abs() < y.abs() {
            y = *v;
        }
    }
    Wavenumber {
        kappa: if y < 0.0 { PI / spacing } else { 0.0 },
        travels: false,
    }
}

/// A two-masses-a-cell lumped chain's two branches, ω (rad/s), at wavenumber q up to π/2h.
pub fn diatomic_dispersion(c: &Continuum, h: f64, ratio: f64, q: f64) -> [f64; 2] {
    let k = c.rigidity() / h;
    let mu = c.mass_per_length() * h;
    let (m1, m2) = (mu * 2.0 / (1.0 + ratio), mu * 2.0 * ratio / (1.0 + ratio));
    let s = (1.0 / m1 + 1.0 / m2) * k;
    let root = (s * s - 4.0 * k * k * (q * h).sin().powi(2) / (m1 * m2))
        .max(0.0)
        .sqrt();
    [(s - root).max(0.0).sqrt(), (s + root).max(0.0).sqrt()]
}
