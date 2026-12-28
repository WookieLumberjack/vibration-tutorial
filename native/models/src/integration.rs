//! Numerical integration of Mẍ + Cẋ + Kx = f: what the usual time-stepping schemes do to a vibration
//! (`core/integration.py`).
//!
//! A `Model` is one mass on a spring and a damper, perhaps with a second, light mass on a stiff spring (a mode far
//! above the first, as a fine mesh has). Each `Scheme` steps it with a fixed Δt: central difference, Newmark's
//! average and linear acceleration, HHT-α, classical Runge–Kutta, explicit Euler, and the exact first-order-hold
//! update the rest of the app uses. `closed_form` is the exact state from any state, the force at any phase. For one
//! oscillator, `amplification` is each scheme's one-step map of the free motion, and `spectral` reads from it the
//! spectral radius (stable when ≤ 1), the period's error and the damping the scheme adds, against Ω = ωΔt.
//!
//! `Run` steps one scheme from a state, a step at a time, the step free to change between steps: `simulate` runs one
//! from the load's start, and the live run (`live_integration`) one for each scheme it shows.

use faer::linalg::solvers::Solve;
use faer::{Mat as FMat, c64};
use vib_kernels::linalg::{Mat, expm, solve};

use crate::modal::solve_or_nan;
use crate::oscillator::TWO_PI;
use crate::simulator::foh_input_step;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scheme {
    Foh,
    Central,
    Average,
    Linear,
    Hht,
    Rk4,
    Euler,
}

crate::plain_by_name!(Scheme, Scheme::from_key);

pub const SCHEMES: [Scheme; 7] = [
    Scheme::Foh,
    Scheme::Central,
    Scheme::Average,
    Scheme::Linear,
    Scheme::Hht,
    Scheme::Rk4,
    Scheme::Euler,
];

impl Scheme {
    /// Its name, as the page writes it (`Scheme.value`).
    pub fn name(self) -> &'static str {
        match self {
            Scheme::Foh => "Exact update (FOH)",
            Scheme::Central => "Central difference",
            Scheme::Average => "Newmark, average acceleration",
            Scheme::Linear => "Newmark, linear acceleration",
            Scheme::Hht => "HHT-α",
            Scheme::Rk4 => "Runge–Kutta 4",
            Scheme::Euler => "Explicit Euler",
        }
    }

    /// Its Python name (`Scheme.name`), as a plain state writes it.
    pub fn key(self) -> &'static str {
        match self {
            Scheme::Foh => "FOH",
            Scheme::Central => "CENTRAL",
            Scheme::Average => "AVERAGE",
            Scheme::Linear => "LINEAR",
            Scheme::Hht => "HHT",
            Scheme::Rk4 => "RK4",
            Scheme::Euler => "EULER",
        }
    }

    pub fn from_key(key: &str) -> Option<Self> {
        SCHEMES.iter().copied().find(|s| s.key() == key)
    }

    /// The largest stable Ω = ωΔt of an undamped oscillator (inf: unconditionally stable; 0: never)
    /// (`STABLE_LIMIT`).
    pub fn stable_limit(self) -> f64 {
        match self {
            Scheme::Foh | Scheme::Average | Scheme::Hht => f64::INFINITY,
            Scheme::Central => 2.0,
            Scheme::Linear => 2.0 * 3f64.sqrt(),
            Scheme::Rk4 => 2.0 * 2f64.sqrt(),
            Scheme::Euler => 0.0,
        }
    }

    fn newmark(self) -> bool {
        matches!(self, Scheme::Average | Scheme::Linear | Scheme::Hht)
    }
}

/// (α, γ, β): HHT-α's (α ≤ 0, γ = ½ − α, β = (1 − α)²/4), or plain Newmark's (α = 0) (`newmark_parameters`).
pub fn newmark_parameters(scheme: Scheme, alpha: f64) -> (f64, f64, f64) {
    match scheme {
        Scheme::Hht => (alpha, 0.5 - alpha, 0.25 * (1.0 - alpha).powi(2)),
        Scheme::Linear => (0.0, 0.5, 1.0 / 6.0),
        _ => (0.0, 0.5, 0.25),
    }
}

/// A mass on a spring and a damper; with `stiff_hz` > 0 a second mass, a tenth of the first, hangs from it on a
/// spring stiff enough that alone it would vibrate at `stiff_hz` (`Model`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Model {
    pub mass: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub stiff_hz: f64,
}

impl Default for Model {
    fn default() -> Self {
        Self {
            mass: 1.0,
            stiffness: 400.0,
            damping: 0.0,
            stiff_hz: 0.0,
        }
    }
}

impl Model {
    pub fn n(&self) -> usize {
        if self.stiff_hz > 0.0 { 2 } else { 1 }
    }

    /// (M, C, K).
    pub fn matrices(&self) -> (Mat, Mat, Mat) {
        let (m, k, c) = (self.mass, self.stiffness, self.damping);
        if self.n() == 1 {
            return (
                Mat::from_rows(1, 1, vec![m]),
                Mat::from_rows(1, 1, vec![c]),
                Mat::from_rows(1, 1, vec![k]),
            );
        }
        let m2 = 0.1 * m;
        let k2 = m2 * (TWO_PI * self.stiff_hz).powi(2);
        (
            Mat::from_rows(2, 2, vec![m, 0.0, 0.0, m2]),
            Mat::from_rows(2, 2, vec![c, 0.0, 0.0, 0.0]),
            Mat::from_rows(2, 2, vec![k + k2, -k2, -k2, k2]),
        )
    }

    /// (A, B): z' = A z + B f, z = [x; ẋ] (`second_order`).
    pub fn state_space(&self) -> (Mat, Mat) {
        let (m, c, k) = self.matrices();
        let n = self.n();
        let mut a = Mat::zeros(2 * n, 2 * n);
        let mut b = Mat::zeros(2 * n, n);
        for i in 0..n {
            a.set(i, n + i, 1.0);
            let mi = 1.0 / m.at(i, i); // M is diagonal
            for j in 0..n {
                a.set(n + i, j, -mi * k.at(i, j));
                a.set(n + i, n + j, -mi * c.at(i, j));
            }
            b.set(n + i, i, mi);
        }
        (a, b)
    }

    /// The natural frequencies (Hz), lowest first (`frequencies_hz`).
    pub fn frequencies_hz(&self) -> Vec<f64> {
        let (m, _, k) = self.matrices();
        if self.n() == 1 {
            return vec![(k.at(0, 0) / m.at(0, 0)).max(0.0).sqrt() / TWO_PI];
        }
        // the eigenvalues of M⁻¹K (M diagonal): a quadratic
        let (a, b, c, d) = (
            k.at(0, 0) / m.at(0, 0),
            k.at(0, 1) / m.at(0, 0),
            k.at(1, 0) / m.at(1, 1),
            k.at(1, 1) / m.at(1, 1),
        );
        let (tr, det) = (a + d, a * d - b * c);
        let disc = (0.25 * tr * tr - det).max(0.0).sqrt();
        [0.5 * tr - disc, 0.5 * tr + disc]
            .iter()
            .map(|w2| w2.max(0.0).sqrt() / TWO_PI)
            .collect()
    }
}

/// The first mass let go from `x0` at rest, and a force F sin 2πf t on it (`Load`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Load {
    pub x0: f64,
    pub force: f64,
    pub freq_hz: f64,
}

impl Default for Load {
    fn default() -> Self {
        Self {
            x0: 0.01,
            force: 0.0,
            freq_hz: 1.0,
        }
    }
}

/// e^{Aτ} worked out for many τ: by A's eigen-decomposition, or `expm` at each τ if A is defective.
#[derive(Clone)]
pub struct Exponential {
    a: Mat,
    eig: Option<(Vec<c64>, FMat<c64>, FMat<c64>)>, // λ, V, V⁻¹
}

impl Exponential {
    pub fn new(a: &Mat) -> Self {
        let n = a.rows;
        let f = FMat::<f64>::from_fn(n, n, |i, j| a.at(i, j));
        let eig = f.eigen().ok().and_then(|e| {
            let lam: Vec<c64> = (0..n).map(|i| e.S()[i]).collect();
            let v = FMat::<c64>::from_fn(n, n, |i, j| e.U()[(i, j)]);
            let s = v.singular_values().ok()?;
            let (top, low) = (
                s.iter().copied().fold(0.0, f64::max),
                s.iter().copied().fold(f64::INFINITY, f64::min),
            );
            if !(low > 0.0 && top / low < 1e10) {
                return None;
            }
            let vi = v.partial_piv_lu().solve(FMat::<c64>::identity(n, n).as_ref());
            Some((lam, v, vi))
        });
        Self { a: a.clone(), eig }
    }

    /// e^{Aτ} z.
    pub fn apply(&self, tau: f64, z: &[f64]) -> Vec<f64> {
        let n = z.len();
        match &self.eig {
            Some((lam, v, vi)) => {
                let c: Vec<c64> = (0..n)
                    .map(|i| (0..n).map(|j| vi[(i, j)] * c64::new(z[j], 0.0)).sum::<c64>() * (lam[i] * tau).exp())
                    .collect();
                (0..n)
                    .map(|i| (0..n).map(|j| v[(i, j)] * c[j]).sum::<c64>().re)
                    .collect()
            }
            None => {
                let e = expm(&self.a.combine(tau, &self.a, 0.0));
                (0..n).map(|i| (0..n).map(|j| e.at(i, j) * z[j]).sum()).collect()
            }
        }
    }
}

/// The steady state under F sin(2πf τ + φ) on the first mass: z_p = Im(Z e^{i(2πfτ + φ)}), (iω − A) Z = B F.
pub fn steady(model: &Model, force: f64, freq_hz: f64) -> Vec<c64> {
    let n = model.n();
    if force == 0.0 {
        return vec![c64::new(0.0, 0.0); 2 * n];
    }
    let (a, b) = model.state_space();
    let w = TWO_PI * freq_hz;
    let z = FMat::<c64>::from_fn(2 * n, 2 * n, |i, j| c64::new(-a.at(i, j), if i == j { w } else { 0.0 }));
    let rhs: Vec<c64> = (0..2 * n).map(|i| c64::new(b.at(i, 0) * force, 0.0)).collect();
    solve_or_nan(&z, &rhs)
}

/// The state z = [x; ẋ] τ after it was `z0`, the force F sin(2πf τ + phase) on the first mass, in closed form: the
/// steady state under the sine plus the free motion that makes up the start, z = e^{Aτ}(z₀ − z_p(0)) + z_p(τ)
/// (`closed_form`); `exp` is A's exponential and `zp` the steady state's phasor (`steady`).
pub fn closed_form_with(exp: &Exponential, zp: &[c64], z0: &[f64], freq_hz: f64, phase: f64, tau: f64) -> Vec<f64> {
    let w = TWO_PI * freq_hz;
    let at = |t: f64| -> Vec<f64> {
        let e = c64::new(0.0, w * t + phase).exp();
        zp.iter().map(|z| (z * e).im).collect()
    };
    let p0 = at(0.0);
    let start: Vec<f64> = z0.iter().zip(&p0).map(|(z, p)| z - p).collect();
    let free = exp.apply(tau, &start);
    free.iter().zip(at(tau)).map(|(f, p)| f + p).collect()
}

/// `closed_form_with` worked out from the model.
pub fn closed_form(model: &Model, z0: &[f64], force: f64, freq_hz: f64, phase: f64, tau: &[f64]) -> Vec<Vec<f64>> {
    let exp = Exponential::new(&model.state_space().0);
    let zp = steady(model, force, freq_hz);
    tau.iter()
        .map(|&t| closed_form_with(&exp, &zp, z0, freq_hz, phase, t))
        .collect()
}

/// The first mass's displacement in closed form, from the load's start at rest (`exact`).
pub fn exact(model: &Model, load: &Load, t: &[f64]) -> Vec<f64> {
    let n = model.n();
    let mut z0 = vec![0.0; 2 * n];
    z0[0] = load.x0;
    closed_form(model, &z0, load.force, load.freq_hz, 0.0, t)
        .into_iter()
        .map(|z| z[0])
        .collect()
}

fn mul(a: &Mat, x: &[f64]) -> Vec<f64> {
    (0..a.rows)
        .map(|i| (0..a.cols).map(|j| a.at(i, j) * x[j]).sum())
        .collect()
}

fn axpy(x: &[f64], a: f64, y: &[f64]) -> Vec<f64> {
    x.iter().zip(y).map(|(p, q)| p + a * q).collect()
}

fn solve_vec(a: &Mat, b: &[f64]) -> Vec<f64> {
    let x = solve(a.clone(), Mat::from_rows(b.len(), 1, b.to_vec()));
    (0..b.len()).map(|i| x.at(i, 0)).collect()
}

/// What a run worked out for its step h.
#[derive(Clone)]
enum Prepared {
    None,
    Central { lhs: Mat, right_prev: Mat, mid: Mat },
    Newmark { lhs: Mat },
    Foh { phi: Mat, g0: Vec<f64>, g1: Vec<f64> },
    Rate { a: Mat, b: Vec<f64> },
}

/// The force on the first mass at time t (the runs step with it): F sin(φ + 2πf (t − t₀)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sine {
    pub force: f64,
    pub freq_hz: f64,
    pub phase: f64, // at t0
    pub t0: f64,
}

impl Sine {
    pub fn at(&self, t: f64) -> f64 {
        self.force * (self.phase + TWO_PI * self.freq_hz * (t - self.t0)).sin()
    }
}

/// One scheme stepping the model from a state at a time `t`, a step at a time (`Run`). The step may change from one
/// `step(h)` to the next, and `restart` carries on from a state on a new model: Newmark's and HHT-α's acceleration
/// is worked out again from the equation; central difference, a two-step scheme, starts again from x and its
/// velocity estimate, x_{n−1} = x − hẋ + ½h²ẍ, as at the start.
#[derive(Clone)]
pub struct Run {
    pub scheme: Scheme,
    pub model: Model,
    pub force: Sine,
    pub alpha: f64,
    pub t: f64,
    m: Mat,
    c: Mat,
    k: Mat,
    x: Vec<f64>,
    v: Vec<f64>,
    a: Vec<f64>,
    prev: Option<Vec<f64>>, // central difference's x_{n−1}, seeded at the next step
    h: f64,                 // the step `prepared` is for
    prepared: Prepared,
}

impl Run {
    pub fn new(scheme: Scheme, model: Model, x: &[f64], v: &[f64], t: f64, force: Sine, alpha: f64) -> Self {
        let (m, c, k) = model.matrices();
        let mut run = Self {
            scheme,
            model,
            force,
            alpha,
            t,
            m,
            c,
            k,
            x: Vec::new(),
            v: Vec::new(),
            a: Vec::new(),
            prev: None,
            h: f64::NAN,
            prepared: Prepared::None,
        };
        run.restart(model, x, v);
        run
    }

    fn f(&self, t: f64) -> Vec<f64> {
        let mut f = vec![0.0; self.model.n()];
        f[0] = self.force.at(t);
        f
    }

    /// M⁻¹(f(t) − C v − K x).
    fn accel(&self, t: f64, x: &[f64], v: &[f64]) -> Vec<f64> {
        let (cv, kx) = (mul(&self.c, v), mul(&self.k, x));
        let rhs: Vec<f64> = self
            .f(t)
            .iter()
            .zip(cv.iter().zip(&kx))
            .map(|(f, (a, b))| f - a - b)
            .collect();
        (0..rhs.len()).map(|i| rhs[i] / self.m.at(i, i)).collect()
    }

    pub fn restart(&mut self, model: Model, x: &[f64], v: &[f64]) {
        self.model = model;
        (self.m, self.c, self.k) = model.matrices();
        self.x = x.to_vec();
        self.v = v.to_vec();
        self.a = self.accel(self.t, x, v);
        self.prev = None;
        self.h = f64::NAN;
        self.prepared = Prepared::None;
    }

    pub fn x(&self) -> &[f64] {
        &self.x
    }

    /// The velocity now: central difference's estimated from its last two positions, the others' their own.
    pub fn v(&self) -> Vec<f64> {
        if let (Scheme::Central, Some(prev)) = (self.scheme, &self.prev) {
            let h = self.h;
            let v_half: Vec<f64> = self.x.iter().zip(prev).map(|(x, p)| (x - p) / h).collect();
            let a = self.accel(self.t, &self.x, &v_half);
            return axpy(&v_half, 0.5 * h, &a);
        }
        self.v.clone()
    }

    fn prepare(&mut self, h: f64) {
        if h == self.h {
            return;
        }
        let (m, c, k) = (&self.m, &self.c, &self.k);
        self.prepared = match self.scheme {
            Scheme::Central => {
                if self.prev.is_some() {
                    // a new step: start again from x and ẋ
                    self.v = self.v();
                    self.a = self.accel(self.t, &self.x, &self.v);
                }
                self.prev = Some(
                    self.x
                        .iter()
                        .zip(self.v.iter().zip(&self.a))
                        .map(|(x, (v, a))| x - h * v + 0.5 * h * h * a)
                        .collect(),
                );
                Prepared::Central {
                    lhs: m.combine(1.0 / (h * h), c, 1.0 / (2.0 * h)),
                    right_prev: m.combine(1.0 / (h * h), c, -1.0 / (2.0 * h)),
                    mid: k.combine(1.0, m, -2.0 / (h * h)),
                }
            }
            s if s.newmark() => {
                let (al, g, b) = newmark_parameters(s, self.alpha);
                let ck = c.combine(g * h, k, b * h * h);
                Prepared::Newmark {
                    lhs: m.combine(1.0, &ck, 1.0 + al),
                }
            }
            s => {
                let (a, bm) = self.model.state_space();
                let b: Vec<f64> = (0..bm.rows).map(|i| bm.at(i, 0)).collect();
                if s == Scheme::Foh {
                    let (phi, g0, g1) = foh_input_step(&a, &b, None, h);
                    Prepared::Foh { phi, g0, g1 }
                } else {
                    Prepared::Rate { a, b }
                }
            }
        };
        self.h = h;
    }

    /// One step of h, from t to t + h.
    pub fn step(&mut self, h: f64) {
        self.prepare(h);
        let (t0, t1) = (self.t, self.t + h);
        let n = self.model.n();
        match &self.prepared {
            Prepared::Central { lhs, right_prev, mid } => {
                let prev = self.prev.as_ref().expect("seeded by prepare");
                let (mx, rp) = (mul(mid, &self.x), mul(right_prev, prev));
                let rhs: Vec<f64> = self
                    .f(t0)
                    .iter()
                    .zip(mx.iter().zip(&rp))
                    .map(|(f, (a, b))| f - a - b)
                    .collect();
                let next = solve_vec(lhs, &rhs);
                self.prev = Some(std::mem::replace(&mut self.x, next));
            }
            Prepared::Newmark { lhs } => {
                let (al, g, b) = newmark_parameters(self.scheme, self.alpha);
                let (x, v, a) = (&self.x, &self.v, &self.a);
                let xt: Vec<f64> = (0..n).map(|i| x[i] + h * v[i] + h * h * (0.5 - b) * a[i]).collect();
                let vt: Vec<f64> = (0..n).map(|i| v[i] + h * (1.0 - g) * a[i]).collect();
                let tf = (1.0 + al) * t1 - al * t0;
                let (cvt, kxt, cv, kx) = (mul(&self.c, &vt), mul(&self.k, &xt), mul(&self.c, v), mul(&self.k, x));
                let f = self.f(tf);
                let rhs: Vec<f64> = (0..n)
                    .map(|i| f[i] - (1.0 + al) * (cvt[i] + kxt[i]) + al * (cv[i] + kx[i]))
                    .collect();
                let a1 = solve_vec(lhs, &rhs);
                self.x = (0..n).map(|i| xt[i] + b * h * h * a1[i]).collect();
                self.v = (0..n).map(|i| vt[i] + g * h * a1[i]).collect();
                self.a = a1;
            }
            Prepared::Foh { phi, g0, g1 } => {
                let z: Vec<f64> = self.x.iter().chain(&self.v).copied().collect();
                let (u0, u1) = (self.force.at(t0), self.force.at(t1));
                let pz = mul(phi, &z);
                let z: Vec<f64> = (0..2 * n).map(|i| pz[i] + g0[i] * u0 + g1[i] * u1).collect();
                self.x = z[..n].to_vec();
                self.v = z[n..].to_vec();
            }
            Prepared::Rate { a, b } => {
                let force = self.force;
                let rate = |t: f64, z: &[f64]| -> Vec<f64> {
                    let az = mul(a, z);
                    let u = force.at(t);
                    az.iter().zip(b).map(|(p, q)| p + q * u).collect()
                };
                let z: Vec<f64> = self.x.iter().chain(&self.v).copied().collect();
                let z = if self.scheme == Scheme::Euler {
                    axpy(&z, h, &rate(t0, &z))
                } else {
                    let k1 = rate(t0, &z);
                    let k2 = rate(t0 + h / 2.0, &axpy(&z, h / 2.0, &k1));
                    let k3 = rate(t0 + h / 2.0, &axpy(&z, h / 2.0, &k2));
                    let k4 = rate(t1, &axpy(&z, h, &k3));
                    (0..2 * n)
                        .map(|i| z[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]))
                        .collect()
                };
                self.x = z[..n].to_vec();
                self.v = z[n..].to_vec();
            }
            Prepared::None => unreachable!("prepared above"),
        }
        self.t = t1;
    }
}

/// The first mass's displacement at t = 0, h, …, steps·h; NaN once it passes `limit` times the start (the scheme
/// has blown up) (`simulate`).
pub fn simulate(scheme: Scheme, model: &Model, load: &Load, h: f64, steps: usize, alpha: f64, limit: f64) -> Vec<f64> {
    let n = model.n();
    let mut x0 = vec![0.0; n];
    x0[0] = load.x0;
    let sine = Sine {
        force: load.force,
        freq_hz: load.freq_hz,
        phase: 0.0,
        t0: 0.0,
    };
    let mut run = Run::new(scheme, *model, &x0, &vec![0.0; n], 0.0, sine, alpha);
    let mut out = vec![f64::NAN; steps + 1];
    out[0] = run.x()[0];
    let bound = limit * (load.x0.abs() + load.force.abs() / model.stiffness + 1e-12);
    for o in out.iter_mut().skip(1) {
        run.step(h);
        if run.x()[0].abs() >= bound || run.x()[0].is_nan() {
            break;
        }
        *o = run.x()[0];
    }
    out
}

/// The free motion's one-step map for an oscillator with ω = 1 and Δt = Ω (so Ω = ωΔt) (`amplification`): on
/// [x, v] (FOH, Euler, RK4), [x_n, x_{n−1}] (central difference) or [x, v, a] (Newmark, HHT-α).
pub fn amplification(scheme: Scheme, omega: f64, zeta: f64, alpha: f64) -> Mat {
    let h = omega;
    let a = Mat::from_rows(2, 2, vec![0.0, 1.0, -1.0, -2.0 * zeta]);
    let eye = Mat::eye(2);
    match scheme {
        Scheme::Foh => expm(&a.combine(h, &a, 0.0)),
        Scheme::Euler => eye.combine(1.0, &a, h),
        Scheme::Rk4 => {
            let ha = a.combine(h, &a, 0.0);
            let h2 = ha.matmul(&ha);
            let h3 = h2.matmul(&ha);
            let h4 = h3.matmul(&ha);
            eye.combine(1.0, &ha, 1.0)
                .combine(1.0, &h2, 0.5)
                .combine(1.0, &h3, 1.0 / 6.0)
                .combine(1.0, &h4, 1.0 / 24.0)
        }
        Scheme::Central => {
            let d = 1.0 + zeta * h;
            Mat::from_rows(2, 2, vec![(2.0 - h * h) / d, -(1.0 - zeta * h) / d, 1.0, 0.0])
        }
        s => {
            let (al, g, b) = newmark_parameters(s, alpha);
            let (c, k) = (2.0 * zeta, 1.0);
            let lhs = 1.0 + (1.0 + al) * (g * h * c + b * h * h * k);
            let mut out = Mat::zeros(3, 3);
            for col in 0..3 {
                let (x, v, acc) = (
                    (col == 0) as u8 as f64,
                    (col == 1) as u8 as f64,
                    (col == 2) as u8 as f64,
                );
                let xt = x + h * v + h * h * (0.5 - b) * acc;
                let vt = v + h * (1.0 - g) * acc;
                let a1 = (-(1.0 + al) * (c * vt + k * xt) + al * (c * v + k * x)) / lhs;
                out.set(0, col, xt + b * h * h * a1);
                out.set(1, col, vt + g * h * a1);
                out.set(2, col, a1);
            }
            out
        }
    }
}

/// What a scheme does to a free vibration per step (`Spectral`): the spectral radius ρ (stable if ≤ 1), the
/// period's relative error (T̄ − T)/T, and the damping ratio of the motion it computes (NaN once it no longer
/// oscillates).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spectral {
    pub radius: f64,
    pub period_error: f64,
    pub damping: f64,
}

pub fn spectral(scheme: Scheme, omega: f64, zeta: f64, alpha: f64) -> Spectral {
    let m = amplification(scheme, omega, zeta, alpha);
    let f = FMat::<f64>::from_fn(m.rows, m.cols, |i, j| m.at(i, j));
    let lam = f.eigenvalues().unwrap_or_default();
    let radius = lam.iter().map(|l| l.norm()).fold(0.0, f64::max);
    // the first of the largest oscillating eigenvalues (`np.argmax`)
    let principal = lam
        .iter()
        .filter(|l| l.im > 1e-12)
        .fold(None::<c64>, |best, l| match best {
            Some(b) if l.norm() <= b.norm() => Some(b),
            _ => Some(*l),
        });
    let Some(p) = principal else {
        return Spectral {
            radius,
            period_error: f64::NAN,
            damping: f64::NAN,
        };
    };
    let log = p.ln(); // σ + iθ per step
    let exact_period = TWO_PI / (1.0 - zeta * zeta).max(1e-300).sqrt();
    let period = TWO_PI * omega / log.im;
    Spectral {
        radius,
        period_error: period / exact_period - 1.0,
        damping: -log.re / log.norm(),
    }
}

/// (ρ, period error, damping) at each Ω (`spectral_curves`).
pub fn spectral_curves(scheme: Scheme, omegas: &[f64], zeta: f64, alpha: f64) -> [Vec<f64>; 3] {
    let rows: Vec<Spectral> = omegas.iter().map(|&o| spectral(scheme, o, zeta, alpha)).collect();
    [
        rows.iter().map(|r| r.radius).collect(),
        rows.iter().map(|r| r.period_error).collect(),
        rows.iter().map(|r| r.damping).collect(),
    ]
}

/// The largest stable Ω (inf if none is found up to 100), by bisection on ρ ≤ 1 (`stable_limit`).
pub fn stable_limit(scheme: Scheme, zeta: f64, alpha: f64) -> f64 {
    if scheme == Scheme::Euler && zeta == 0.0 {
        return 0.0;
    }
    let stable = |o: f64| spectral(scheme, o, zeta, alpha).radius <= 1.0 + 1e-12;
    if stable(100.0) && scheme != Scheme::Euler {
        return f64::INFINITY;
    }
    let (mut lo, mut hi) = (1e-6, 100.0);
    if !stable(lo) {
        return 0.0;
    }
    let mut o = lo;
    while o < hi && stable(o) {
        o *= 1.05;
    }
    (lo, hi) = (o / 1.05, o);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if stable(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}
