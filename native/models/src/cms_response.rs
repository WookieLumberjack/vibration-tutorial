//! A reduced (CMS) model's time response beside the full chain's, under one force (`core/cms_response.py`).
//!
//! Both are stepped with the simulator's exact first-order-hold update, sample for sample, so any difference is the
//! reduction's error, not a numerical one; the reduced model's motion is recovered as x = T r. MacNeal's boundary
//! coordinates have no mass: they're condensed statically, r = S m + d F with S = [I; −K_zz⁻¹K_zm] and
//! d = [0; K_zz⁻¹g_z], which leaves Sᵀ M̂ S m'' + Sᵀ Ĉ S m' + Sᵀ K̂ S m = Sᵀ g F − Sᵀ Ĉ d F'.

use faer::Mat as FMat;
use vib_kernels::linalg::{Mat, solve};

use crate::Result;
use crate::forcing::{ForceController, ForceKind};
use crate::simulator::{MAX_STEP, STEPS_PER_PERIOD, foh_input_step};
use crate::stepping::{MAX_STEPS, StepClock};
use crate::substructure::{CmsModel, transpose};

/// (S, d, g): the reduced coordinates are r = S m + d F, g = Tᵀ e_dof the force's (`condensation`).
pub fn condensation(model: &CmsModel, dof: usize) -> (Mat, Vec<f64>, Vec<f64>) {
    let n_red = model.m.rows;
    let g: Vec<f64> = (0..n_red).map(|j| model.t.at(dof, j)).collect();
    let z: Vec<usize> = (0..n_red)
        .filter(|&i| (0..n_red).all(|j| model.m.at(i, j) == 0.0))
        .collect();
    let m: Vec<usize> = (0..n_red).filter(|i| !z.contains(i)).collect();
    let mut s = Mat::zeros(n_red, m.len());
    for (c, &i) in m.iter().enumerate() {
        s.set(i, c, 1.0);
    }
    let mut d = vec![0.0; n_red];
    if !z.is_empty() {
        let kzz = model.k.select(&z, &z);
        let back = solve(kzz.clone(), model.k.select(&z, &m));
        let gz = Mat::from_rows(z.len(), 1, z.iter().map(|&i| g[i]).collect());
        let dz = solve(kzz, gz);
        for (r, &i) in z.iter().enumerate() {
            for c in 0..m.len() {
                s.set(i, c, -back.at(r, c));
            }
            d[i] = dz.at(r, 0);
        }
    }
    (s, d, g)
}

/// The reduced model with its massless coordinates condensed out (`condensed`): M m'' + C m' + K m = g F + g_du F',
/// and x = X m + x_f F.
pub struct Condensed {
    pub m: Mat,
    pub c: Mat,
    pub k: Mat,
    pub g: Vec<f64>,
    pub g_du: Vec<f64>,
    pub x: Mat,
    pub x_f: Vec<f64>,
}

fn times(a: &Mat, v: &[f64]) -> Vec<f64> {
    (0..a.rows)
        .map(|i| (0..a.cols).map(|j| a.at(i, j) * v[j]).sum())
        .collect()
}

pub fn condensed(model: &CmsModel, dof: usize) -> Condensed {
    let (s, d, g) = condensation(model, dof);
    let st = transpose(&s);
    let at = |a: &Mat| st.matmul(&a.matmul(&s));
    let cd = times(&model.c, &d);
    Condensed {
        m: at(&model.m),
        c: at(&model.c),
        k: at(&model.k),
        g: times(&st, &g),
        g_du: times(&st, &cd).iter().map(|v| -v).collect(),
        x: model.t.matmul(&s),
        x_f: times(&model.t, &d),
    }
}

/// (A, B): M q'' + C q' + K q = E u as z' = A z + B u, z = [q, q'] (`model.second_order`), E's columns `inputs`.
pub fn second_order(m: &Mat, c: &Mat, k: &Mat, inputs: &[&[f64]]) -> (Mat, Mat) {
    let n = m.rows;
    let mut rhs = Mat::zeros(n, 2 * n + inputs.len());
    for i in 0..n {
        for j in 0..n {
            rhs.set(i, j, k.at(i, j));
            rhs.set(i, n + j, c.at(i, j));
        }
        for (e, col) in inputs.iter().enumerate() {
            rhs.set(i, 2 * n + e, col[i]);
        }
    }
    let rates = solve(m.clone(), rhs);
    let mut a = Mat::zeros(2 * n, 2 * n);
    let mut b = Mat::zeros(2 * n, inputs.len());
    for i in 0..n {
        a.set(i, n + i, 1.0);
        for j in 0..n {
            a.set(n + i, j, -rates.at(i, j));
            a.set(n + i, n + j, -rates.at(i, n + j));
        }
        for e in 0..inputs.len() {
            b.set(n + i, e, rates.at(i, 2 * n + e));
        }
    }
    (a, b)
}

/// The fastest |eigenvalue| of A, in Hz.
fn fastest_hz(a: &Mat) -> f64 {
    if a.rows == 0 {
        return 0.0;
    }
    let lam = FMat::<f64>::from_fn(a.rows, a.cols, |i, j| a.at(i, j))
        .eigenvalues()
        .unwrap_or_default();
    lam.iter().map(|l| l.norm()).fold(0.0, f64::max) / std::f64::consts::TAU
}

/// (Φ, g₀, g₁) for a step of size h: z₁ = Φ z₀ + g₀ u₀ + g₁ u₁.
type Discrete = (Mat, Vec<f64>, Vec<f64>);

/// One linear model z' = A z + b F + b_du F', stepped exactly for F linear across each step (`_Stepper`).
#[derive(Clone)]
pub struct LinearStepper {
    pub a: Mat,
    pub b: Vec<f64>,
    pub b_du: Option<Vec<f64>>,
    pub z: Vec<f64>,
    pub fmax: f64,
    cache: Vec<(f64, Discrete)>,
}

impl LinearStepper {
    pub fn new(a: Mat, b: Vec<f64>, b_du: Option<Vec<f64>>) -> Self {
        let fmax = fastest_hz(&a);
        let z = vec![0.0; a.rows];
        Self {
            a,
            b,
            b_du,
            z,
            fmax,
            cache: Vec::new(),
        }
    }

    fn discrete(&mut self, h: f64) -> Discrete {
        if let Some((_, d)) = self.cache.iter().find(|(k, _)| *k == h) {
            return d.clone();
        }
        let d = foh_input_step(&self.a, &self.b, self.b_du.as_deref(), h);
        self.cache.push((h, d.clone()));
        d
    }
}

/// An advance's samples, a row a step: the time, the full chain's motion, the reduced model's (x = T r) and the
/// force.
#[derive(Clone, Debug, Default)]
pub struct CmsSamples {
    pub t: Vec<f64>,
    pub x_full: Vec<Vec<f64>>,
    pub x_reduced: Vec<Vec<f64>>,
    pub force: Vec<f64>,
}

/// What `run` records: the times, the forces, and both states each step.
pub(crate) struct Run {
    pub t: Vec<f64>,
    pub force: Vec<f64>,
    pub full: Vec<Vec<f64>>,
    pub reduced: Vec<Vec<f64>>,
}

/// The full chain and a reduced model stepped side by side under one force at mass `dof` (`CMSResponse`).
#[derive(Clone)]
pub struct CmsResponse {
    pub model: CmsModel,
    pub force: ForceController,
    pub dof: usize,
    pub t: f64,
    pub(crate) full: LinearStepper,
    pub(crate) red: LinearStepper,
    pub(crate) x: Mat,
    pub(crate) x_f: Vec<f64>,
    pub(crate) u: f64, // the force where the last step ended
    clock: StepClock,
}

impl CmsResponse {
    /// The force at the chain's last mass unless `dof` says otherwise.
    pub fn new(model: CmsModel, force: ForceController, dof: Option<usize>) -> Result<Self> {
        let n = model.system.n();
        let dof = dof.unwrap_or(n - 1);
        if dof >= n {
            return Err(format!("the force's mass must be one of the chain's {n}"));
        }
        let (a, b) = model.system.state_space();
        let full = LinearStepper::new(a, (0..2 * n).map(|i| b.at(i, dof)).collect(), None);
        let c = condensed(&model, dof);
        let (ar, br) = second_order(&c.m, &c.c, &c.k, &[&c.g, &c.g_du]);
        let rows = ar.rows;
        let b_du = c
            .g_du
            .iter()
            .any(|v| *v != 0.0)
            .then(|| (0..rows).map(|i| br.at(i, 1)).collect());
        let red = LinearStepper::new(ar, (0..rows).map(|i| br.at(i, 0)).collect(), b_du);
        Ok(Self {
            model,
            force,
            dof,
            t: 0.0,
            full,
            red,
            x: c.x,
            x_f: c.x_f,
            u: 0.0,
            clock: StepClock::default(),
        })
    }

    pub fn reset(&mut self) {
        self.t = 0.0;
        self.u = 0.0;
        self.clock.reset();
        self.force.reset();
        self.full.z.iter_mut().for_each(|v| *v = 0.0);
        self.red.z.iter_mut().for_each(|v| *v = 0.0);
    }

    pub fn x_full(&self) -> Vec<f64> {
        self.full.z[..self.model.system.n()].to_vec()
    }

    /// The reduced model's motion now, x = T r.
    pub fn x_reduced(&self) -> Vec<f64> {
        self.physical(&self.red.z, self.u)
    }

    pub(crate) fn physical(&self, z: &[f64], u: f64) -> Vec<f64> {
        let nm = self.x.cols;
        (0..self.x.rows)
            .map(|i| (0..nm).map(|j| self.x.at(i, j) * z[j]).sum::<f64>() + self.x_f[i] * u)
            .collect()
    }

    /// As the simulator's: resolve the fastest mode of either model, the forcing and a pulse, a power of 2.
    pub fn step_size(&self) -> f64 {
        let s = &self.force.settings;
        let fmax = self.full.fmax.max(self.red.fmax).max(s.max_freq_hz());
        let mut h = if fmax <= 0.0 {
            MAX_STEP
        } else {
            MAX_STEP.min(1.0 / (STEPS_PER_PERIOD * fmax))
        };
        if s.kind == ForceKind::Pulse {
            h = h.min(s.pulse_duration / 10.0);
        }
        2f64.powf(h.log2().floor())
    }

    /// Advance by about `duration` s (whole steps, the part of one left over carried), every step's samples.
    pub fn advance(&mut self, duration: f64) -> CmsSamples {
        let run = self.run(duration);
        let n = self.model.system.n();
        CmsSamples {
            x_full: run.full.iter().map(|z| z[..n].to_vec()).collect(),
            x_reduced: run
                .reduced
                .iter()
                .zip(&run.force)
                .map(|(z, &u)| self.physical(z, u))
                .collect(),
            t: run.t,
            force: run.force,
        }
    }

    pub(crate) fn run(&mut self, duration: f64) -> Run {
        let h = self.step_size();
        let steps = self.clock.steps(duration, h, MAX_STEPS);
        let mut out = Run {
            t: Vec::with_capacity(steps),
            force: Vec::with_capacity(steps),
            full: Vec::with_capacity(steps),
            reduced: Vec::with_capacity(steps),
        };
        if steps == 0 {
            return out;
        }
        let (pf, f0f, f1f) = self.full.discrete(h);
        let (pr, f0r, f1r) = self.red.discrete(h);
        let forces = self.force.samples(h, steps);
        let mut u0 = self.u;
        for u1 in forces {
            self.full.z = step(&pf, &self.full.z, &f0f, &f1f, u0, u1);
            self.red.z = step(&pr, &self.red.z, &f0r, &f1r, u0, u1);
            self.t += h;
            out.t.push(self.t);
            out.force.push(u1);
            out.full.push(self.full.z.clone());
            out.reduced.push(self.red.z.clone());
            u0 = u1;
        }
        self.u = u0;
        out
    }
}

fn step(p: &Mat, z: &[f64], f0: &[f64], f1: &[f64], u0: f64, u1: f64) -> Vec<f64> {
    (0..p.rows)
        .map(|i| (0..p.cols).map(|j| p.at(i, j) * z[j]).sum::<f64>() + f0[i] * u0 + f1[i] * u1)
        .collect()
}
