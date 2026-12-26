//! The rotor's time response, `core/rotor_simulator.py`'s `RotorSimulator` for the port's rotors: the exact
//! first-order-hold update of z = [q, q', the magnets' controllers' states], held over chunks at a speed while it
//! ramps, pushed by the hand (at the disk or a journal) and a shaker on journal A, with
//!
//! - an asymmetric or cracked shaft's turning stiffness as a kick to the velocities at mid-step, between two
//!   exact half steps of the rest (`split_steps`, Strang splitting), its harmonics `RotorSystem::harmonics`;
//! - a ring round the disk, its push and drag solved by Newton each step (the kernels' `RubSteps`);
//! - the oil films' whole force (`nonlinear_films`), the update carrying their damping bound and Newton the rest
//!   (the kernels' `FilmSteps`).
//!
//! The FOH exponential is the kernels' (`expm_foh`, balanced), as the Python's kernels take it for the films;
//! SciPy's, which the Python takes elsewhere, agrees to round-off.
//!
//! With a ring's `thermal_gain` the rub's heat bows the shaft (Newkirk): `thermal_bow`, complex from the mark, held
//! over chunks of at most τ/`THERMAL_STEPS` and moved on by `warm` (an exact first-order lag), loads the shaft as a
//! residual bow would (`bow_load`, in `force`). With `RotorSystem::morton` the film at journal A bows it too:
//! `film_bow`, moved on over the same chunks by `warm_film` (the journal's high spot seen on the shaft). Each
//! `RotorSamples::bow` is their sum.

use std::collections::HashMap;
use std::f64::consts::PI;

use faer::c64;
use vib_kernels::film::FilmSteps;
use vib_kernels::linalg::{Mat as KMat, RowsMut, expm_foh};
use vib_kernels::rub::RubSteps;

use crate::Result;
use crate::rotor_system::{N_DOF, RotorSystem, StateParts, XA, XB, XD, YA, YD};
use crate::simulator::{MAX_STEP, STEPS_PER_PERIOD};
use crate::stepping::MAX_STEPS;

/// s; while the speed ramps, A(Ω) is held over chunks this long.
pub const CHUNK_TIME: f64 = 2e-3;
/// rpm per rad/s.
pub const RPM: f64 = 60.0 / (2.0 * PI);
const FILM_MODE_STEPS: f64 = 10.0;
const FILM_DRIFT: f64 = 0.3;
const FILM_TOL: f64 = 1e-7;
const FILM_ITERATIONS: usize = 12;
const FILM_CORRECTION: f64 = 1e-4;
const RUB_TOL: f64 = 1e-9;
const RUB_ITERATIONS: usize = 30;
/// m/s: the rim's friction reaches 0.71 μ N at this slip (`rotor.SLIP`).
pub const SLIP: f64 = 0.01;
/// A thermal bow is moved on at least this often per time constant.
pub const THERMAL_STEPS: f64 = 200.0;

/// What one advance returns, a row per step (`RotorSamples`).
#[derive(Debug, Clone, Default)]
pub struct RotorSamples {
    pub t: Vec<f64>,
    /// Each step's q (n_dof).
    pub q: Vec<Vec<f64>>,
    pub omega: Vec<f64>,
    /// The keyphasor mark's angle (rad, unwrapped).
    pub phase: Vec<f64>,
    /// With a ring: its force on the disk (f_x, f_y), the normal force and the friction's heat.
    pub rub: Option<Vec<[f64; 4]>>,
    /// With a thermal bow: the bow at the disk (m), from the mark.
    pub bow: Option<Vec<c64>>,
    /// With magnets: each step's controllers' states (n_control; NaN where a ring is stepped).
    pub control: Option<Vec<Vec<f64>>>,
}

/// The FOH update over one step: z₁ = Φ z₀ + Γ0 u₀ + Γ1 u₁ (u on q's DOFs).
struct Foh {
    phi: KMat,
    g0: KMat,
    g1: KMat,
}

/// A cached update's key: the step, the speed and, standing still, the shaft's angle (their bits).
type FohKey = (u64, u64, Option<u64>);

/// x ↦ M x for a row-major kernels matrix.
fn mul(m: &KMat, x: &[f64], out: &mut [f64]) {
    out.fill(0.0);
    m.mul_add(x, out);
}

fn kmat(a: &faer::Mat<f64>) -> KMat {
    KMat::from_rows(
        a.nrows(),
        a.ncols(),
        (0..a.nrows())
            .flat_map(|i| (0..a.ncols()).map(move |j| a[(i, j)]))
            .collect(),
    )
}

/// The oil films' whole force on the journals at one held speed and step (`_Films`, on the kernels' steps).
struct Films {
    dofs: Vec<usize>,
    /// (k, c, the speed below which the film is held), per film.
    films: Vec<(f64, f64, f64)>,
    scale: f64,
    kernel: Option<((f64, f64), FilmSteps)>,
}

impl Films {
    fn new(system: &RotorSystem) -> Self {
        let (wa, wb) = system.bearing_loads();
        let mut dofs = Vec::new();
        let mut films = Vec::new();
        for (j, b, w) in [(XA, system.bearing_a, wa), (XB, system.bearing_b, wb)] {
            if let Some(f) = b.film {
                dofs.extend([j, j + 4]);
                films.push((f.film_scale(), f.clearance, f.with_load(w.abs()).slowest()));
            }
        }
        Self {
            dofs,
            films,
            scale: 1.0 + wa.abs().max(wb.abs()),
            kernel: None,
        }
    }

    /// The kernel's steps over h at the held speed Ω.
    fn stepper(&mut self, system: &RotorSystem, h: f64, omega: f64) -> Result<&mut FilmSteps> {
        if self.kernel.as_ref().is_none_or(|(key, _)| *key != (h, omega)) {
            let terms = system.film_terms(omega);
            let d = &self.dofs;
            let m = d.len();
            let pick = |a: &faer::Mat<f64>| {
                KMat::from_rows(
                    m,
                    m,
                    d.iter().flat_map(|&i| d.iter().map(move |&j| a[(i, j)])).collect(),
                )
            };
            let p = if system.gravity != 0.0 {
                d.iter().map(|&i| terms.p[i]).collect()
            } else {
                vec![0.0; m]
            };
            let minv = system.mass_inverse();
            let n = minv.nrows();
            let minv_d = KMat::from_rows(
                n,
                m,
                (0..n)
                    .flat_map(|i| d.iter().map(|&j| minv[(i, j)]).collect::<Vec<_>>())
                    .collect(),
            );
            let idx: Vec<usize> = d.iter().copied().chain(d.iter().map(|&i| i + n)).collect();
            let steps = FilmSteps::new(
                kmat(&system.state_matrix(omega)),
                input_matrix(system),
                minv_d,
                pick(&terms.c),
                pick(&terms.k),
                p,
                h,
                idx,
                self.films.clone(),
                FILM_DRIFT,
                FILM_TOL * self.scale,
                FILM_CORRECTION * self.scale,
                FILM_ITERATIONS,
            )?;
            self.kernel = Some(((h, omega), steps));
        }
        Ok(&mut self.kernel.as_mut().expect("just built").1)
    }
}

/// B (n_states × n): a force on each DOF, M⁻¹ on the rates.
fn input_matrix(system: &RotorSystem) -> KMat {
    kmat(&system.input_matrix())
}

/// Steps the rotor exactly while its speed follows a target (`RotorSimulator`).
pub struct RotorSimulator {
    pub system: RotorSystem,
    pub t: f64,
    /// φ: the keyphasor mark's angle (rad, unwrapped).
    pub phase: f64,
    pub state: Vec<f64>,
    /// rad/s now.
    pub omega: f64,
    /// rad/s it ramps toward.
    pub target: f64,
    /// rad/s².
    pub accel: f64,
    alpha: f64,
    cache: Vec<(FohKey, std::rc::Rc<Foh>)>,
    gravity_at: (f64, Vec<f64>),
    f_at: HashMap<u64, f64>,
    f_still: f64,
    films: Option<Films>,
    /// The reader's push (N, f_x + i f_y) at `hand_at`, held over each advance.
    pub hand: c64,
    /// Where the hand pushes: the disk (`XD`) or a journal (`XA`, `XB`), its x; its y is 4 on.
    pub hand_at: usize,
    /// A shaker's amplitude at journal A (N, f_x + i f_y): it pushes shake cos(ω_s t).
    pub shake: c64,
    /// Its frequency ω_s/2π (Hz).
    pub shake_hz: f64,
    /// The rub's thermal bow at the disk (m), turning with the shaft, from the mark.
    pub thermal_bow: c64,
    /// The oil film's at journal A (the Morton effect), the same way.
    pub film_bow: c64,
    /// n_dof, the length of q.
    n: usize,
    /// The turning stiffness's pull on the accelerations, (k, 2 M⁻¹ Re E_k, -2 M⁻¹ Im E_k) per harmonic.
    kick: Vec<(f64, faer::Mat<f64>, faer::Mat<f64>)>,
    /// M⁻¹, kept with the system.
    minv: faer::Mat<f64>,
    /// A(Ω)'s parts and B, kept with the system: a run-up builds A at a new speed every chunk (#911).
    parts: StateParts,
    b: KMat,
}

impl RotorSimulator {
    pub fn new(system: RotorSystem) -> Result<Self> {
        system.check()?;
        let n = system.n_dof();
        let minv = system.mass_inverse();
        let parts = system.state_parts();
        let b = kmat(&parts.input_matrix());
        let mut s = Self {
            system,
            t: 0.0,
            phase: 0.0,
            state: Vec::new(),
            omega: 0.0,
            target: 0.0,
            accel: 500.0 / RPM,
            alpha: 0.0,
            cache: Vec::new(),
            gravity_at: (f64::NAN, Vec::new()),
            f_at: HashMap::new(),
            f_still: 0.0,
            films: None,
            hand: c64::new(0.0, 0.0),
            hand_at: XD,
            shake: c64::new(0.0, 0.0),
            shake_hz: 0.0,
            thermal_bow: c64::new(0.0, 0.0),
            film_bow: c64::new(0.0, 0.0),
            n,
            minv,
            parts,
            b,
            kick: Vec::new(),
        };
        s.kick = s.kicks();
        s.f_still = s.highest_freq(0.0)?;
        s.films = s.system.whole_films().then(|| Films::new(&s.system));
        s.state = s.rest()?;
        Ok(s)
    }

    /// New parameters, keeping the motion (live editing). If the shaft's modal coordinates change in number, the
    /// stations keep their motion and the shaft starts again from its static shape between them. If the magnets'
    /// controllers change their states, those start where they hold the rotor's weight.
    pub fn set_system(&mut self, system: RotorSystem) -> Result<()> {
        system.check()?;
        let (n0, n1) = (self.n, system.n_dof());
        let (c0, c1) = (self.system.n_control(), system.n_control());
        if n1 != n0 || c1 != c0 {
            let mut state = vec![0.0; system.n_states()];
            if n1 == n0 {
                state[..2 * n1].copy_from_slice(&self.state[..2 * n0]);
            } else {
                state[..N_DOF].copy_from_slice(&self.state[..N_DOF]);
                state[n1..n1 + N_DOF].copy_from_slice(&self.state[n0..n0 + N_DOF]);
            }
            if c1 == c0 {
                state[2 * n1..].copy_from_slice(&self.state[2 * n0..]);
            } else {
                state[2 * n1..].copy_from_slice(&system.static_state(self.omega, None)[2 * n1..]);
            }
            self.state = state;
        }
        self.n = n1;
        self.minv = system.mass_inverse();
        self.parts = system.state_parts();
        self.b = kmat(&self.parts.input_matrix());
        self.system = system;
        self.cache.clear();
        self.gravity_at = (f64::NAN, Vec::new());
        self.f_at.clear();
        self.f_still = self.highest_freq(0.0)?;
        self.films = self.system.whole_films().then(|| Films::new(&self.system));
        self.kick = self.kicks();
        if !self.thermal() {
            self.thermal_bow = c64::new(0.0, 0.0);
        }
        if self.system.morton.is_none() {
            self.film_bow = c64::new(0.0, 0.0);
        }
        Ok(())
    }

    /// (k, S_c, S_s): the turning stiffness's pull on the accelerations is M⁻¹ ΔK(φ) q = Σ (cos kφ S_c + sin kφ
    /// S_s) q (`_kick`).
    fn kicks(&self) -> Vec<(f64, faer::Mat<f64>, faer::Mat<f64>)> {
        self.system
            .harmonics()
            .into_iter()
            .map(|(k, e)| {
                let re = faer::Mat::from_fn(e.nrows(), e.ncols(), |i, j| 2.0 * e[(i, j)].re);
                let im = faer::Mat::from_fn(e.nrows(), e.ncols(), |i, j| -2.0 * e[(i, j)].im);
                (k as f64, &self.minv * re, &self.minv * im)
            })
            .collect()
    }

    /// True if the rub bows the shaft (a ring with a thermal gain).
    pub fn thermal(&self) -> bool {
        self.system.stator.is_some_and(|s| s.thermal_gain > 0.0)
    }

    /// True if anything bows the shaft as it runs: a rub (`thermal`) or the film at journal A (Morton).
    pub fn bowing(&self) -> bool {
        self.thermal() || self.system.morton.is_some()
    }

    /// The state at rest, sagging under gravity, the magnets' controllers already holding the weight.
    fn rest(&self) -> Result<Vec<f64>> {
        let s = &self.system;
        let mut z = s.rest_deflection(self.phase)?;
        z.extend(vec![0.0; self.n]);
        if s.magnets() {
            let held = s.static_state(0.0, s.periodic().then_some(self.phase));
            z.extend_from_slice(&held[2 * self.n..]);
        }
        Ok(z)
    }

    /// Back to rest, not spinning (the target kept).
    pub fn reset(&mut self) -> Result<()> {
        (self.t, self.phase, self.omega, self.alpha) = (0.0, 0.0, 0.0, 0.0);
        self.thermal_bow = c64::new(0.0, 0.0);
        self.film_bow = c64::new(0.0, 0.0);
        self.hand = c64::new(0.0, 0.0);
        self.state = self.rest()?;
        Ok(())
    }

    /// Hit the disk: impulses (N·s) in x and y and angular ones (N·m·s) on its slopes change the velocities at
    /// once, by M⁻¹ times them.
    pub fn tap(&mut self, impulse_x: f64, impulse_y: f64, tilt_x: f64, tilt_y: f64) {
        let n = self.n;
        for (d, v) in [(XD, impulse_x), (YD, impulse_y), (XD + 1, tilt_x), (YD + 1, tilt_y)] {
            for i in 0..n {
                self.state[n + i] += self.minv[(i, d)] * v;
            }
        }
    }

    pub fn q(&self) -> &[f64] {
        &self.state[..self.n]
    }

    pub fn qdot(&self) -> &[f64] {
        &self.state[self.n..2 * self.n]
    }

    /// The magnets' controllers' states (`RotorSystem::control`); empty without magnets.
    pub fn control(&self) -> &[f64] {
        &self.state[2 * self.n..]
    }

    /// n_dof, the length of q.
    pub fn n_dof(&self) -> usize {
        self.n
    }

    /// The fastest root at speed Ω (Hz), |λ|/2π; with oil films or magnets' controllers (fast real roots) the
    /// fastest oscillation, |Im λ|/2π.
    fn highest_freq(&self, omega: f64) -> Result<f64> {
        let lam = self
            .system
            .state_matrix(omega)
            .eigenvalues()
            .map_err(|e| format!("the rotor's roots: {e:?}"))?;
        let films = self.system.films() || self.system.magnets();
        Ok(lam
            .iter()
            .map(|l| if films { l.im.abs() } else { l.norm() })
            .fold(0.0, f64::max)
            / (2.0 * PI))
    }

    /// h resolving the fastest mode at any speed up to the target, and the spin, rounded down to a power of two.
    pub fn step_size(&mut self) -> Result<f64> {
        let top = self.omega.abs().max(self.target.abs());
        let spin = top / (2.0 * PI);
        // A forward mode rises with the speed by at most (Ip/Id) Ω (the shaft's own sections: 2Ω).
        let shaft = if self.system.density != 0.0 { 2.0 } else { 0.0 };
        let gyro = (self.system.ip / self.system.id).max(shaft);
        let mut fmax = (self.f_still + spin * gyro).max(spin);
        if self.system.films() {
            let key = top.to_bits();
            if !self.f_at.contains_key(&key) {
                if self.f_at.len() > 64 {
                    self.f_at.clear();
                }
                let f = self.highest_freq(top)?;
                self.f_at.insert(key, f);
            }
            fmax = fmax.max(self.f_at[&key]);
        }
        if self.films.is_some() {
            fmax = spin.max(fmax * FILM_MODE_STEPS / STEPS_PER_PERIOD);
        }
        if let Some(st) = self.system.stator {
            fmax = fmax.hypot((st.stiffness / self.system.disc_mass).sqrt() / (2.0 * PI));
        }
        let h = if fmax <= 0.0 {
            MAX_STEP
        } else {
            MAX_STEP.min(1.0 / (STEPS_PER_PERIOD * fmax))
        };
        Ok(2f64.powf(h.log2().floor()))
    }

    /// The FOH update over h at speed Ω; with `phase`, an asymmetric shaft standing still at that angle.
    fn discrete(&mut self, h: f64, omega: f64, cache: bool, phase: Option<f64>) -> std::rc::Rc<Foh> {
        let key = (h.to_bits(), omega.to_bits(), phase.map(f64::to_bits));
        if let Some((_, f)) = self.cache.iter().find(|(k, _)| *k == key) {
            return f.clone();
        }
        let mut a = self.parts.at(&self.system, omega);
        if let Some(phi) = phase {
            let n = self.n;
            let mk = &self.minv * self.system.stiffness_at(omega, phi);
            for i in 0..n {
                for j in 0..n {
                    a[(n + i, j)] = -mk[(i, j)];
                }
            }
        }
        let (phi, g1, g2) = expm_foh(&kmat(&a), &self.b, h);
        let out = std::rc::Rc::new(Foh {
            phi,
            g0: g1.combine(1.0, &g2, -1.0),
            g1: g2,
        });
        if cache {
            if self.cache.len() > 8 {
                self.cache.clear();
            }
            self.cache.push((key, out.clone()));
        }
        out
    }

    /// Gravity's load (with films, at the held speed).
    fn gravity(&mut self, omega: f64) -> Vec<f64> {
        let omega = if self.system.films() { omega } else { 0.0 };
        if self.gravity_at.0 != omega {
            self.gravity_at = (omega, self.system.gravity_load(omega));
        }
        self.gravity_at.1.clone()
    }

    /// The load on q at one instant: what turns with the shaft (the unbalance, the weights, the disk's skew,
    /// `rotating_load`), gravity, the hand's push at `hand_at` and, at a time `t`, the shaker's on journal A.
    pub fn force(&mut self, phase: f64, omega: f64, alpha: f64, held: f64, t: Option<f64>) -> Vec<f64> {
        let turn = c64::from_polar(1.0, phase);
        let mut p = self.system.rotating_load(omega, alpha);
        let bow = self.thermal_bow + self.film_bow;
        if bow != c64::new(0.0, 0.0) {
            // the thermal bow loads the shaft as a residual bow does
            for (v, b) in p.iter_mut().zip(self.system.bow_load()) {
                *v += bow * b;
            }
        }
        let p: Vec<c64> = p.iter().map(|v| v * turn).collect();
        let mut f = RotorSystem::plane_load(&p);
        for (a, g) in f.iter_mut().zip(self.gravity(held)) {
            *a += g;
        }
        f[self.hand_at] += self.hand.re;
        f[self.hand_at + 4] += self.hand.im;
        if let Some(t) = t
            && self.shake != c64::new(0.0, 0.0)
        {
            let push = (2.0 * PI * self.shake_hz * t).cos();
            f[XA] += self.shake.re * push;
            f[XA + 4] += self.shake.im * push;
        }
        f
    }

    /// Ω at the end of each of the next n steps, ramping toward the target.
    fn speeds(&self, h: f64, n: usize) -> Vec<f64> {
        let gap = self.target - self.omega;
        if gap == 0.0 {
            return vec![self.target; n];
        }
        (1..=n)
            .map(|k| {
                let w = self.omega + (self.accel * h).copysign(gap) * k as f64;
                if gap > 0.0 {
                    w.min(self.target)
                } else {
                    w.max(self.target)
                }
            })
            .collect()
    }

    /// On by about `duration` s (at most `MAX_STEPS` steps).
    pub fn advance(&mut self, duration: f64) -> Result<RotorSamples> {
        let h = self.step_size()?;
        let steps = ((duration / h).round().max(0.0) as usize).min(MAX_STEPS);
        let mut out = RotorSamples {
            t: Vec::with_capacity(steps),
            q: vec![Vec::new(); steps],
            omega: Vec::with_capacity(steps),
            phase: Vec::with_capacity(steps),
            rub: self.system.stator.map(|_| vec![[0.0; 4]; steps]),
            bow: self.bowing().then(|| Vec::with_capacity(steps)),
            control: None,
        };
        let nc = self.system.n_control();
        let mut ctrl = (nc > 0).then(|| vec![vec![f64::NAN; nc]; steps]);
        let chunk = ((CHUNK_TIME / h) as usize).max(1);
        // A thermal bow is held over each chunk, then moved on by the chunk's heat.
        let thermal = self.thermal();
        let morton = self.system.morton;
        let lags: Vec<f64> = (thermal.then(|| self.system.stator.expect("thermal").thermal_lag))
            .into_iter()
            .chain(morton.map(|m| m.time_constant))
            .collect();
        let warm = if lags.is_empty() {
            steps.max(1)
        } else {
            ((lags.iter().copied().fold(f64::INFINITY, f64::min) / (THERMAL_STEPS * h)) as usize).max(1)
        };
        let mut k = 0;
        while k < steps {
            let steady = self.omega == self.target;
            let n = if steady {
                (steps - k).min(warm)
            } else {
                (steps - k).min(chunk).min(warm)
            };
            let w1 = self.speeds(h, n);
            let w0: Vec<f64> = std::iter::once(self.omega).chain(w1[..n - 1].iter().copied()).collect();
            let alpha: Vec<f64> = w1.iter().zip(&w0).map(|(a, b)| (a - b) / h).collect();
            // phase + cumsum(½ h (Ω₀ + Ω₁)), summed as NumPy does: a sample on a mark falls in the same revolution.
            let mut phi1 = Vec::with_capacity(n);
            let mut cum = 0.0;
            for (a, b) in w0.iter().zip(&w1) {
                cum += 0.5 * h * (a + b);
                phi1.push(self.phase + cum);
            }
            let held = if steady {
                self.omega
            } else {
                w1.iter().sum::<f64>() / n as f64
            };
            let t0 = self.t;
            let u0 = self.force(self.phase, self.omega, self.alpha, held, Some(t0));
            let u: Vec<Vec<f64>> = (0..n)
                .map(|j| self.force(phi1[j], w1[j], alpha[j], held, Some(t0 + h * (j + 1) as f64)))
                .collect();
            let still = self.system.periodic() && steady && self.omega == 0.0;
            let qs = &mut out.q[k..k + n];
            let z = if self.films.is_some() {
                self.film_steps(h, held, &w1, &u0, &u, qs)?
            } else if self.system.periodic() && !still {
                self.split_steps(h, held, steady, &w0, &w1, &alpha, &u0, &u, qs)
            } else {
                let foh = self.discrete(h, held, steady, still.then_some(self.phase));
                // The loads' part of each step: Γ0 u₀ + Γ1 u₁.
                let ns = self.state.len();
                let mut drive = KMat::zeros(ns, n);
                let mut a = vec![0.0; ns];
                let mut b = vec![0.0; ns];
                for j in 0..n {
                    mul(&foh.g0, if j == 0 { &u0 } else { &u[j - 1] }, &mut a);
                    mul(&foh.g1, &u[j], &mut b);
                    for i in 0..ns {
                        drive.set(i, j, a[i] + b[i]);
                    }
                }
                if let (Some(rubs), Some(st)) = (out.rub.as_mut(), self.system.stator) {
                    let (cx, cy) = st.centre();
                    let kernel = RubSteps::new(
                        foh.phi.clone(),
                        foh.g0.clone(),
                        foh.g1.clone(),
                        self.n,
                        XD,
                        YD,
                        (st.clearance, st.stiffness, st.damping, st.friction, cx, cy),
                        SLIP,
                        self.system.disc_radius(),
                        RUB_TOL * (1.0 + st.stiffness * st.clearance),
                        RUB_ITERATIONS,
                    )?;
                    let nd = self.n;
                    let mut flat_q = vec![0.0; n * nd];
                    let mut flat_r = vec![0.0; n * 4];
                    let z = kernel.steps(
                        &self.state,
                        &drive,
                        &w1,
                        self.omega,
                        RowsMut {
                            data: &mut flat_q,
                            rows: n,
                            cols: nd,
                        },
                        RowsMut {
                            data: &mut flat_r,
                            rows: n,
                            cols: 4,
                        },
                    )?;
                    for (j, q) in qs.iter_mut().enumerate() {
                        *q = flat_q[j * nd..(j + 1) * nd].to_vec();
                        rubs[k + j].copy_from_slice(&flat_r[j * 4..(j + 1) * 4]);
                    }
                    z
                } else {
                    let mut z = self.state.clone();
                    let mut next = vec![0.0; ns];
                    for (j, q) in qs.iter_mut().enumerate() {
                        for (i, v) in next.iter_mut().enumerate() {
                            *v = drive.at(i, j);
                        }
                        foh.phi.mul_add(&z, &mut next);
                        std::mem::swap(&mut z, &mut next);
                        *q = z[..self.n].to_vec();
                        if let Some(c) = ctrl.as_mut() {
                            c[k + j] = z[2 * self.n..].to_vec();
                        }
                    }
                    z
                }
            };
            self.state = z;
            if let Some(bows) = out.bow.as_mut() {
                bows.extend(std::iter::repeat_n(self.thermal_bow + self.film_bow, n));
                if thermal {
                    let heat: Vec<f64> = out.rub.as_ref().expect("the heat comes from a rub")[k..k + n]
                        .iter()
                        .map(|r| r[3])
                        .collect();
                    self.warm(n as f64 * h, &heat, &out.q[k..k + n], &phi1);
                }
                if morton.is_some() {
                    self.warm_film(n as f64 * h, &out.q[k..k + n], &phi1, &w1)?;
                }
            }
            out.t.extend((1..=n).map(|j| self.t + h * j as f64));
            out.omega.extend(&w1);
            out.phase.extend(&phi1);
            self.t = *out.t.last().expect("n ≥ 1");
            (self.omega, self.phase, self.alpha) = (w1[n - 1], phi1[n - 1], alpha[n - 1]);
            k += n;
        }
        out.control = ctrl;
        Ok(out)
    }

    /// Move the thermal bow on over `span` s of the rub's `heat` (W) at each step, the disk at q (`_warm`): the
    /// heat goes into the shaft where it touches the ring, seen on the shaft (from the mark); its mean over the
    /// span drives τ b' = β H - b, exact for it held.
    fn warm(&mut self, span: f64, heat: &[f64], q: &[Vec<f64>], phase: &[f64]) {
        let st = self.system.stator.expect("only rubbing heats");
        let (cx, cy) = st.centre();
        let hot: c64 = heat
            .iter()
            .zip(q)
            .zip(phase)
            .map(|((h, q), p)| c64::from_polar(*h, (q[YD] - cy).atan2(q[XD] - cx) - p))
            .sum::<c64>()
            / heat.len() as f64;
        let decay = (-span / st.thermal_lag).exp();
        self.thermal_bow = self.thermal_bow * decay + hot * (st.thermal_gain * (1.0 - decay));
    }

    /// Move the film's bow on over `span` s, journal A at q, turning at Ω (`_warm_film`): seen on the shaft, the
    /// journal's whirl is z e^{-iφ}, its mean over the span the 1X orbit's forward part, the high spot; the hot
    /// spot lags it by ψ, and the bow it settles to grows with the speed: τ b' = g (Ω/Ω_ref) e^{-iψ} F_A - b.
    fn warm_film(&mut self, span: f64, q: &[Vec<f64>], phase: &[f64], omega: &[f64]) -> Result<()> {
        let morton = self.system.morton.expect("only a film with the Morton effect heats it");
        let mean = omega.iter().sum::<f64>() / omega.len() as f64;
        let sag = self.system.static_deflection(mean)?;
        let hot: c64 = q
            .iter()
            .zip(phase)
            .zip(omega)
            .map(|((q, p), w)| c64::new(q[XA] - sag[XA], q[YA] - sag[YA]) * c64::from_polar(*w, -p))
            .sum::<c64>()
            / q.len() as f64
            * (RPM / morton.reference_rpm);
        let decay = (-span / morton.time_constant).exp();
        self.film_bow = self.film_bow * decay + hot * c64::from_polar(morton.gain * (1.0 - decay), -morton.lag);
        Ok(())
    }

    /// Steps with the oil films' whole force (`_film_steps`), by the kernels' `FilmSteps`.
    fn film_steps(
        &mut self,
        h: f64,
        held: f64,
        w1: &[f64],
        u0: &[f64],
        u: &[Vec<f64>],
        qs: &mut [Vec<f64>],
    ) -> Result<Vec<f64>> {
        let system = self.system.clone();
        let n = w1.len();
        let state = self.state.clone();
        let omega0 = self.omega;
        let films = self.films.as_mut().expect("called with whole films");
        let kernel = films.stepper(&system, h, held)?;
        let nd = self.n;
        let um = KMat::from_rows(n, nd, u.iter().flatten().copied().collect());
        let mut flat = vec![0.0; n * nd];
        let z = kernel.steps(
            &state,
            u0,
            &um,
            w1,
            omega0,
            RowsMut {
                data: &mut flat,
                rows: n,
                cols: nd,
            },
        )?;
        for (j, q) in qs.iter_mut().enumerate() {
            *q = flat[j * nd..(j + 1) * nd].to_vec();
        }
        Ok(z)
    }

    /// Steps with an asymmetric or cracked shaft (`_split_steps`): half a step of the rest, the turning
    /// stiffness's kick at mid-step (v -= h M⁻¹ ΔK(φ) q), the other half step.
    #[allow(clippy::too_many_arguments)]
    fn split_steps(
        &mut self,
        h: f64,
        held: f64,
        steady: bool,
        w0: &[f64],
        w1: &[f64],
        alpha: &[f64],
        u0: &[f64],
        u: &[Vec<f64>],
        qs: &mut [Vec<f64>],
    ) -> Vec<f64> {
        let n = w1.len();
        let foh = self.discrete(0.5 * h, held, steady, None);
        let kick = std::mem::take(&mut self.kick);
        let nd = self.n;
        let ns = 2 * nd;
        let mut z = self.state.clone();
        let (mut phi0, mut cum, mut a, mut b) = (self.phase, 0.0, vec![0.0; ns], vec![0.0; ns]);
        let mut next = vec![0.0; ns];
        let mut dk = vec![0.0; nd];
        for j in 0..n {
            let wm = 0.5 * (w0[j] + w1[j]);
            let phim = phi0 + 0.25 * h * (w0[j] + wm);
            let um = self.force(phim, wm, alpha[j], held, Some(self.t + h * (j as f64 + 0.5)));
            let before = if j == 0 { u0 } else { &u[j - 1] };
            // first half
            mul(&foh.g0, before, &mut a);
            mul(&foh.g1, &um, &mut b);
            next.iter_mut().zip(a.iter().zip(&b)).for_each(|(v, (x, y))| *v = x + y);
            foh.phi.mul_add(&z, &mut next);
            std::mem::swap(&mut z, &mut next);
            // the kick: M⁻¹ ΔK(φ) q = Σ_k (cos kφ S_c + sin kφ S_s) q
            dk.fill(0.0);
            for (k, sc, ss) in &kick {
                let (c, s) = ((k * phim).cos(), (k * phim).sin());
                for (i, d) in dk.iter_mut().enumerate() {
                    *d += (0..nd).map(|m| (c * sc[(i, m)] + s * ss[(i, m)]) * z[m]).sum::<f64>();
                }
            }
            for i in 0..nd {
                z[nd + i] -= h * dk[i];
            }
            // second half
            mul(&foh.g0, &um, &mut a);
            mul(&foh.g1, &u[j], &mut b);
            next.iter_mut().zip(a.iter().zip(&b)).for_each(|(v, (x, y))| *v = x + y);
            foh.phi.mul_add(&z, &mut next);
            std::mem::swap(&mut z, &mut next);
            qs[j] = z[..nd].to_vec();
            cum += 0.5 * h * (w0[j] + w1[j]);
            phi0 = self.phase + cum;
        }
        self.kick = kick;
        z
    }
}
