//! The rotor's time response, `core/rotor_simulator.py`'s `RotorSimulator` for the port's rotors: the exact
//! first-order-hold update of z = [q, q'], held over chunks at a speed while it ramps, with
//!
//! - an asymmetric shaft's turning stiffness as a kick to the velocities at mid-step, between two exact half
//!   steps of the rest (`split_steps`, Strang splitting);
//! - a ring round the disk, its push and drag solved by Newton each step (the kernels' `RubSteps`);
//! - the oil films' whole force (`nonlinear_films`), the update carrying their damping bound and Newton the rest
//!   (the kernels' `FilmSteps`).
//!
//! The FOH exponential is the kernels' (`expm_foh`, balanced), as the Python's kernels take it for the films;
//! SciPy's, which the Python takes elsewhere, agrees to round-off. Not ported: the thermal bows (Newkirk,
//! Morton), the shaker and a magnet's controller states, which no rotor here has.

use std::collections::HashMap;
use std::f64::consts::PI;

use faer::c64;
use vib_kernels::film::FilmSteps;
use vib_kernels::linalg::{Mat as KMat, RowsMut, expm_foh};
use vib_kernels::rub::RubSteps;

use crate::Result;
use crate::rotor_system::{N_DOF, RotorSystem, XA, XB, XD, YD};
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
const NS: usize = 2 * N_DOF;

/// What one advance returns, a row per step (`RotorSamples`).
#[derive(Debug, Clone, Default)]
pub struct RotorSamples {
    pub t: Vec<f64>,
    pub q: Vec<[f64; N_DOF]>,
    pub omega: Vec<f64>,
    /// The keyphasor mark's angle (rad, unwrapped).
    pub phase: Vec<f64>,
    /// With a ring: its force on the disk (f_x, f_y), the normal force and the friction's heat.
    pub rub: Option<Vec<[f64; 4]>>,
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
            let minv_d = KMat::from_rows(
                N_DOF,
                m,
                (0..N_DOF)
                    .flat_map(|i| {
                        d.iter()
                            .map(|&j| if i == j { minv[(i, i)] } else { 0.0 })
                            .collect::<Vec<_>>()
                    })
                    .collect(),
            );
            let idx: Vec<usize> = d.iter().copied().chain(d.iter().map(|&i| i + N_DOF)).collect();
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

/// The rotor's checks, and the one the port's time response makes: its shaft massless (8 DOFs, M diagonal).
fn massless(system: &RotorSystem) -> Result<()> {
    system.check()?;
    if system.n_dof() != N_DOF {
        return Err("the port's time response is the massless shaft's".into());
    }
    Ok(())
}

/// B (16 × 8): a force on each DOF, M⁻¹ on the rates.
fn input_matrix(system: &RotorSystem) -> KMat {
    let minv = system.mass_inverse();
    let mut b = KMat::zeros(NS, N_DOF);
    for i in 0..N_DOF {
        b.set(N_DOF + i, i, minv[(i, i)]);
    }
    b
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
    /// The reader's push on the disk (N, f_x + i f_y), held over each advance.
    pub hand: c64,
}

impl RotorSimulator {
    pub fn new(system: RotorSystem) -> Result<Self> {
        massless(&system)?;
        let mut s = Self {
            system,
            t: 0.0,
            phase: 0.0,
            state: vec![0.0; NS],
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
        };
        s.f_still = s.highest_freq(0.0)?;
        s.films = s.system.whole_films().then(|| Films::new(&s.system));
        s.state = s.rest()?;
        Ok(s)
    }

    /// New parameters, keeping the motion (live editing).
    pub fn set_system(&mut self, system: RotorSystem) -> Result<()> {
        massless(&system)?;
        self.system = system;
        self.cache.clear();
        self.gravity_at = (f64::NAN, Vec::new());
        self.f_at.clear();
        self.f_still = self.highest_freq(0.0)?;
        self.films = self.system.whole_films().then(|| Films::new(&self.system));
        Ok(())
    }

    /// The state at rest, sagging under gravity.
    fn rest(&self) -> Result<Vec<f64>> {
        let mut z = self.system.rest_deflection(self.phase)?;
        z.extend([0.0; N_DOF]);
        Ok(z)
    }

    /// Back to rest, not spinning (the target kept).
    pub fn reset(&mut self) -> Result<()> {
        (self.t, self.phase, self.omega, self.alpha) = (0.0, 0.0, 0.0, 0.0);
        self.hand = c64::new(0.0, 0.0);
        self.state = self.rest()?;
        Ok(())
    }

    /// Hit the disk: impulses (N·s) in x and y and angular ones (N·m·s) on its slopes change the velocities at
    /// once, by M⁻¹ times them.
    pub fn tap(&mut self, impulse_x: f64, impulse_y: f64, tilt_x: f64, tilt_y: f64) {
        let minv = self.system.mass_inverse();
        for (d, v) in [(XD, impulse_x), (YD, impulse_y), (XD + 1, tilt_x), (YD + 1, tilt_y)] {
            self.state[N_DOF + d] += minv[(d, d)] * v;
        }
    }

    pub fn q(&self) -> &[f64] {
        &self.state[..N_DOF]
    }

    pub fn qdot(&self) -> &[f64] {
        &self.state[N_DOF..]
    }

    /// The fastest root at speed Ω (Hz), |λ|/2π; with oil films the fastest oscillation, |Im λ|/2π.
    fn highest_freq(&self, omega: f64) -> Result<f64> {
        let lam = self
            .system
            .state_matrix(omega)
            .eigenvalues()
            .map_err(|e| format!("the rotor's roots: {e:?}"))?;
        let films = self.system.films();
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
        let gyro = self.system.ip / self.system.id;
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
        let mut a = self.system.state_matrix(omega);
        if let Some(phi) = phase {
            let k = self.system.stiffness_at(omega, phi);
            let minv = self.system.mass_inverse();
            for i in 0..N_DOF {
                for j in 0..N_DOF {
                    a[(N_DOF + i, j)] = -minv[(i, i)] * k[(i, j)];
                }
            }
        }
        let (phi, g1, g2) = expm_foh(&kmat(&a), &input_matrix(&self.system), h);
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

    /// The load on q at one instant: the unbalance (1X), gravity and the hand's push on the disk.
    pub fn force(&mut self, phase: f64, omega: f64, alpha: f64, held: f64) -> [f64; N_DOF] {
        let mut f = [0.0; N_DOF];
        let p = self.system.mass_unbalance() * c64::new(omega * omega, -alpha) * c64::from_polar(1.0, phase);
        f[XD] = p.re;
        f[YD] = p.im;
        for (a, g) in f.iter_mut().zip(self.gravity(held)) {
            *a += g;
        }
        f[XD] += self.hand.re;
        f[YD] += self.hand.im;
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
            q: vec![[0.0; N_DOF]; steps],
            omega: Vec::with_capacity(steps),
            phase: Vec::with_capacity(steps),
            rub: self.system.stator.map(|_| vec![[0.0; 4]; steps]),
        };
        let chunk = ((CHUNK_TIME / h) as usize).max(1);
        let mut k = 0;
        while k < steps {
            let steady = self.omega == self.target;
            let n = if steady { steps - k } else { (steps - k).min(chunk) };
            let w1 = self.speeds(h, n);
            let w0: Vec<f64> = std::iter::once(self.omega).chain(w1[..n - 1].iter().copied()).collect();
            let alpha: Vec<f64> = w1.iter().zip(&w0).map(|(a, b)| (a - b) / h).collect();
            let mut phi1 = Vec::with_capacity(n);
            let mut acc = self.phase;
            for (a, b) in w0.iter().zip(&w1) {
                acc += 0.5 * h * (a + b);
                phi1.push(acc);
            }
            let held = if steady {
                self.omega
            } else {
                w1.iter().sum::<f64>() / n as f64
            };
            let u0 = self.force(self.phase, self.omega, self.alpha, held);
            let u: Vec<[f64; N_DOF]> = (0..n).map(|j| self.force(phi1[j], w1[j], alpha[j], held)).collect();
            let still = self.system.periodic() && steady && self.omega == 0.0;
            let qs = &mut out.q[k..k + n];
            let z = if self.films.is_some() {
                self.film_steps(h, held, &w1, &u0, &u, qs)?
            } else if self.system.periodic() && !still {
                self.split_steps(h, held, steady, &w0, &w1, &alpha, &u0, &u, qs)
            } else {
                let foh = self.discrete(h, held, steady, still.then_some(self.phase));
                // The loads' part of each step: Γ0 u₀ + Γ1 u₁.
                let mut drive = KMat::zeros(NS, n);
                let mut a = vec![0.0; NS];
                let mut b = vec![0.0; NS];
                for j in 0..n {
                    mul(&foh.g0, if j == 0 { &u0 } else { &u[j - 1] }, &mut a);
                    mul(&foh.g1, &u[j], &mut b);
                    for i in 0..NS {
                        drive.set(i, j, a[i] + b[i]);
                    }
                }
                if let (Some(rubs), Some(st)) = (out.rub.as_mut(), self.system.stator) {
                    let (cx, cy) = st.centre();
                    let kernel = RubSteps::new(
                        foh.phi.clone(),
                        foh.g0.clone(),
                        foh.g1.clone(),
                        N_DOF,
                        XD,
                        YD,
                        (st.clearance, st.stiffness, st.damping, st.friction, cx, cy),
                        SLIP,
                        self.system.disc_radius(),
                        RUB_TOL * (1.0 + st.stiffness * st.clearance),
                        RUB_ITERATIONS,
                    )?;
                    let mut flat_q = vec![0.0; n * N_DOF];
                    let mut flat_r = vec![0.0; n * 4];
                    let z = kernel.steps(
                        &self.state,
                        &drive,
                        &w1,
                        self.omega,
                        RowsMut {
                            data: &mut flat_q,
                            rows: n,
                            cols: N_DOF,
                        },
                        RowsMut {
                            data: &mut flat_r,
                            rows: n,
                            cols: 4,
                        },
                    )?;
                    for (j, q) in qs.iter_mut().enumerate() {
                        q.copy_from_slice(&flat_q[j * N_DOF..(j + 1) * N_DOF]);
                        rubs[k + j].copy_from_slice(&flat_r[j * 4..(j + 1) * 4]);
                    }
                    z
                } else {
                    let mut z = self.state.clone();
                    let mut next = vec![0.0; NS];
                    for (j, q) in qs.iter_mut().enumerate() {
                        for (i, v) in next.iter_mut().enumerate() {
                            *v = drive.at(i, j);
                        }
                        foh.phi.mul_add(&z, &mut next);
                        std::mem::swap(&mut z, &mut next);
                        q.copy_from_slice(&z[..N_DOF]);
                    }
                    z
                }
            };
            self.state = z;
            out.t.extend((1..=n).map(|j| self.t + h * j as f64));
            out.omega.extend(&w1);
            out.phase.extend(&phi1);
            self.t = *out.t.last().expect("n ≥ 1");
            (self.omega, self.phase, self.alpha) = (w1[n - 1], phi1[n - 1], alpha[n - 1]);
            k += n;
        }
        Ok(out)
    }

    /// Steps with the oil films' whole force (`_film_steps`), by the kernels' `FilmSteps`.
    fn film_steps(
        &mut self,
        h: f64,
        held: f64,
        w1: &[f64],
        u0: &[f64; N_DOF],
        u: &[[f64; N_DOF]],
        qs: &mut [[f64; N_DOF]],
    ) -> Result<Vec<f64>> {
        let system = self.system.clone();
        let n = w1.len();
        let state = self.state.clone();
        let omega0 = self.omega;
        let films = self.films.as_mut().expect("called with whole films");
        let kernel = films.stepper(&system, h, held)?;
        let um = KMat::from_rows(n, N_DOF, u.iter().flatten().copied().collect());
        let mut flat = vec![0.0; n * N_DOF];
        let z = kernel.steps(
            &state,
            u0,
            &um,
            w1,
            omega0,
            RowsMut {
                data: &mut flat,
                rows: n,
                cols: N_DOF,
            },
        )?;
        for (j, q) in qs.iter_mut().enumerate() {
            q.copy_from_slice(&flat[j * N_DOF..(j + 1) * N_DOF]);
        }
        Ok(z)
    }

    /// Steps with an asymmetric shaft (`_split_steps`): half a step of the rest, the turning stiffness's kick at
    /// mid-step (v -= h M⁻¹ ΔK(φ) q), the other half step.
    #[allow(clippy::too_many_arguments)]
    fn split_steps(
        &mut self,
        h: f64,
        held: f64,
        steady: bool,
        w0: &[f64],
        w1: &[f64],
        alpha: &[f64],
        u0: &[f64; N_DOF],
        u: &[[f64; N_DOF]],
        qs: &mut [[f64; N_DOF]],
    ) -> Vec<f64> {
        let n = w1.len();
        let foh = self.discrete(0.5 * h, held, steady, None);
        let (kc, ks) = self.system.deviatoric();
        let minv = self.system.mass_inverse();
        let alpha_s = 2.0 * self.system.asymmetry_angle;
        let mut z = self.state.clone();
        let (mut phi0, mut a, mut b) = (self.phase, vec![0.0; NS], vec![0.0; NS]);
        let mut next = vec![0.0; NS];
        for j in 0..n {
            let wm = 0.5 * (w0[j] + w1[j]);
            let phim = phi0 + 0.25 * h * (w0[j] + wm);
            let um = self.force(phim, wm, alpha[j], held);
            let before = if j == 0 { u0 } else { &u[j - 1] };
            // first half
            mul(&foh.g0, before, &mut a);
            mul(&foh.g1, &um, &mut b);
            next.iter_mut().zip(a.iter().zip(&b)).for_each(|(v, (x, y))| *v = x + y);
            foh.phi.mul_add(&z, &mut next);
            std::mem::swap(&mut z, &mut next);
            // the kick: ΔK(φ) = cos 2(φ+α) K_c + sin 2(φ+α) K_s
            let th = 2.0 * phim + alpha_s;
            let (c, s) = (th.cos(), th.sin());
            for i in 0..N_DOF {
                let dk: f64 = (0..N_DOF).map(|m| (c * kc[(i, m)] + s * ks[(i, m)]) * z[m]).sum();
                z[N_DOF + i] -= h * minv[(i, i)] * dk;
            }
            // second half
            mul(&foh.g0, &um, &mut a);
            mul(&foh.g1, &u[j], &mut b);
            next.iter_mut().zip(a.iter().zip(&b)).for_each(|(v, (x, y))| *v = x + y);
            foh.phi.mul_add(&z, &mut next);
            std::mem::swap(&mut z, &mut next);
            qs[j].copy_from_slice(&z[..N_DOF]);
            phi0 += 0.5 * h * (w0[j] + w1[j]);
        }
        z
    }
}
