//! The chain stepped by the exact first-order hold, with its energy ledger and live changes: `core/simulator.py`'s
//! `Simulator`, which this mirrors (its module docstring has the physics).
//!
//! - The steps: z₁ = Φ z₀ + g₀ u₀ + g₁ u₁ for the scalar input u (a force on one mass, or the ground's motion)
//!   linear across each step, exact whatever the stiffness, so it never goes unstable. Without friction they're
//!   the kernels' `LinearSteps`; with it the kernels' `FrictionSteps`, which find each stick or slip within a step.
//! - The ledger: each step's damper loss and input work are quadratic forms in w₀ = [z₀, u₀, (u₁ − u₀)/h] (Van
//!   Loan's integrals, `quadratic_integrals`), so energy_added + work − dissipated − friction = T + V to rounding.
//! - A live change (`set_system`) is a physical event at the step boundary: a heavier mass captures its extra at
//!   rest (momentum kept), a lighter one drops a piece at its speed, a spring change books ½Δk·stretch²; each
//!   jump its own term, `edits` the times.
//!
//! The Python runs friction's steps on a worker thread while Qt paints; here `advance` steps in the caller's
//! thread, and a front end that wants them aside runs the whole simulator there.

use std::collections::HashMap;
use std::f64::consts::PI;

use faer::Mat as FaerMat;
use vib_kernels::friction::FrictionSteps;
use vib_kernels::linalg::{Mat, RowsMut, expm};
use vib_kernels::linear::LinearSteps;

use crate::Result;
use crate::chain::{ChainSystem, change_masses, held};
use crate::forcing::{ForceController, ForceKind};
use crate::stepping::MAX_STEPS;

pub const MAX_STEP: f64 = 1e-3; // s
pub const STEPS_PER_PERIOD: f64 = 40.0;
/// Stick–slip events handled within one step, per mass (then the rest is stepped as is).
pub const EVENTS_PER_MASS: usize = 4;

/// How the scalar input enters: a force on a mass, or the ground's motion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Input {
    Force(usize),
    Base,
}

/// An advance's samples: the time, the state z = [x, v] (a row of 2n each) and the input at the end of each step,
/// and the ledger there: (energy_added, work, dissipated, friction_loss).
#[derive(Clone, Debug, Default)]
pub struct Samples {
    pub t: Vec<f64>,
    pub z: Vec<f64>,
    pub input: Vec<f64>,
    pub ledger: Vec<[f64; 4]>,
    /// x_g' (m/s) over each step, with the ground moving (else zeros).
    pub ground_velocity: Vec<f64>,
}

impl Samples {
    pub fn len(&self) -> usize {
        self.t.len()
    }

    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }
}

/// `Simulator::drive`'s states z = [x, v] after each step, and the accelerations there.
pub type Driven = (Vec<Vec<f64>>, Vec<Vec<f64>>);

pub struct Simulator {
    pub force: ForceController,
    system: ChainSystem,
    pub t: f64,
    state: Vec<f64>,
    a: Mat,
    b: Mat,
    fmax_natural: f64,
    linear: HashMap<(u64, Input), LinearSteps>,
    energy: HashMap<(u64, Input), (Mat, Mat)>,
    friction: HashMap<Input, FrictionSteps>,
    // The input where the last step ended, and whether it was the ground's: the next advance starts from it.
    u: f64,
    u_base: bool,
    pub work: f64,          // J, done by the input since the reset
    pub dissipated: f64,    // J, by the dampers
    pub friction_loss: f64, // J, by friction
    pub energy_added: f64,  // J: released + spring_work − capture_loss − carried_off
    pub released: f64,      // J, from setting the state
    pub spring_work: f64,   // J, from changing the springs at their stretch
    pub capture_loss: f64,  // J, capturing added mass at rest
    pub carried_off: f64,   // J, the kinetic energy of mass removed
    pub edits: Vec<f64>,    // s, the times of the live changes since the reset
}

impl Simulator {
    pub fn new(system: ChainSystem, force: ForceController) -> Result<Self> {
        let (a, b) = system.state_space();
        let n = system.n();
        let u_base = force.settings.base;
        let mut sim = Self {
            force,
            system,
            t: 0.0,
            state: vec![0.0; 2 * n],
            a,
            b,
            fmax_natural: 0.0,
            linear: HashMap::new(),
            energy: HashMap::new(),
            friction: HashMap::new(),
            u: 0.0,
            u_base,
            work: 0.0,
            dissipated: 0.0,
            friction_loss: 0.0,
            energy_added: 0.0,
            released: 0.0,
            spring_work: 0.0,
            capture_loss: 0.0,
            carried_off: 0.0,
            edits: Vec::new(),
        };
        sim.fmax_natural = sim.highest_natural_freq()?;
        Ok(sim)
    }

    pub fn system(&self) -> &ChainSystem {
        &self.system
    }

    /// z = [x, v] now.
    pub fn state(&self) -> &[f64] {
        &self.state
    }

    pub fn displacement(&self) -> &[f64] {
        &self.state[..self.system.n()]
    }

    pub fn velocity(&self) -> &[f64] {
        &self.state[self.system.n()..]
    }

    /// The ground's displacement x_g (m) now: 0 unless the input is the ground's motion.
    pub fn ground(&self) -> f64 {
        if self.u_base { self.u } else { 0.0 }
    }

    /// Kinetic plus potential energy now (J); spring 0 stretches by x₀ − x_g.
    pub fn stored_energy(&self) -> f64 {
        let g = self.ground();
        let x: Vec<f64> = self.displacement().iter().map(|x| x - g).collect();
        self.system.stored_energy(&x, self.velocity())
    }

    /// New parameters at this step boundary, the state carried on by the live-change rules (see the module).
    pub fn set_system(&mut self, system: ChainSystem) -> Result<()> {
        let (n_old, n) = (self.system.n(), system.n());
        let k = n_old.min(n);
        let (x_old, v_old) = (self.displacement().to_vec(), self.velocity().to_vec());
        let xg = self.ground();
        let change = change_masses(&self.system.masses()[..k], &system.masses()[..k], &v_old[..k]);
        let mut v_new = vec![0.0; n];
        v_new[..k].copy_from_slice(&change.rates);
        let dropped: f64 = self.system.masses()[k..]
            .iter()
            .zip(&v_old[k..])
            .map(|(m, v)| 0.5 * m * v * v)
            .sum();
        let carried = change.carried_off + dropped; // and the masses a smaller chain drops
        let mut x_new = vec![0.0; n];
        x_new[..k].copy_from_slice(&x_old[..k]); // a mass the chain gains starts at x = 0, at rest
        let stretch = |x: &[f64]| x.iter().map(|x| x - xg).collect::<Vec<_>>();
        let spring = system.potential_energy(&stretch(&x_new)) - self.system.potential_energy(&stretch(&x_old));
        if n != n_old {
            self.force.settings.target = self.force.settings.target.min(n - 1);
        }
        let (a, b) = system.state_space();
        self.state = [x_new, v_new].concat();
        self.system = system;
        self.a = a;
        self.b = b;
        self.fmax_natural = self.highest_natural_freq()?;
        self.linear.clear();
        self.energy.clear();
        self.friction.clear();
        self.spring_work += spring;
        self.capture_loss += change.capture_loss;
        self.carried_off += carried;
        self.energy_added += spring - change.capture_loss - carried;
        self.edits.push(self.t);
        Ok(())
    }

    /// Back to t = 0 at rest, the books cleared and the input off; the chain and the input's settings kept.
    pub fn reset(&mut self) {
        self.t = 0.0;
        self.state = vec![0.0; 2 * self.system.n()];
        self.force.reset();
        self.u = 0.0;
        self.work = 0.0;
        self.dissipated = 0.0;
        self.friction_loss = 0.0;
        self.energy_added = 0.0;
        self.released = 0.0;
        self.spring_work = 0.0;
        self.capture_loss = 0.0;
        self.carried_off = 0.0;
        self.edits.clear();
    }

    /// The displacements (m), the velocities zeroed: a mode released.
    pub fn set_displacement(&mut self, x: &[f64]) {
        self.set_state(x, &vec![0.0; self.system.n()]);
    }

    /// The displacements (m) and velocities (m/s), the jump in stored energy booked as `released`.
    pub fn set_state(&mut self, x: &[f64], v: &[f64]) {
        let n = self.system.n();
        let before = self.stored_energy();
        self.state[..n].copy_from_slice(x);
        self.state[n..].copy_from_slice(v);
        let jump = self.stored_energy() - before;
        self.released += jump;
        self.energy_added += jump;
    }

    /// Carry another stepper's run on: its clock, input and state (a swap between a plain mass and one with an
    /// arm, `live_mass`); the books are public.
    /// The input where the last step ended.
    pub(crate) fn input_end(&self) -> f64 {
        self.u
    }

    pub(crate) fn resume(&mut self, t: f64, u: f64, state: Vec<f64>) {
        assert_eq!(state.len(), self.state.len(), "the state's size");
        self.t = t;
        self.u = u;
        self.state = state;
    }

    /// The largest |λ| of A over 2π: the fastest the motion goes (Hz).
    fn highest_natural_freq(&self) -> Result<f64> {
        let n = self.a.rows;
        let a = FaerMat::from_fn(n, n, |i, j| self.a.at(i, j));
        let lam = a.eigenvalues().map_err(|e| format!("the chain's eigenvalues: {e:?}"))?;
        Ok(lam.iter().map(|l| l.norm()).fold(0.0, f64::max) / (2.0 * PI))
    }

    /// The fastest frequency the steps resolve (Hz): the fastest mode's or the input's.
    pub fn fastest_hz(&self) -> f64 {
        self.fmax_natural.max(self.force.settings.max_freq_hz())
    }

    /// h, resolving the fastest mode, the input and any pulse, rounded down to a power of two so the steps' cache
    /// is reused while a frequency is dragged.
    pub fn step_size(&self) -> f64 {
        let s = &self.force.settings;
        let fmax = self.fastest_hz();
        let mut h = if fmax <= 0.0 {
            MAX_STEP
        } else {
            MAX_STEP.min(1.0 / (STEPS_PER_PERIOD * fmax))
        };
        if s.kind == ForceKind::Pulse {
            h = h.min(s.pulse_duration / 10.0);
        }
        2f64.powi(h.log2().floor() as i32)
    }

    /// (input, b, b_du): how u and its slope enter z' = A z + b u + b_du u'.
    fn input(&self) -> (Input, Vec<f64>, Option<Vec<f64>>) {
        let n = self.system.n();
        if self.force.settings.base {
            // The ground pulls mass 0 through k₀ and c₀: −A[n:, :n] 1 and −A[n:, n:] 1.
            let mut b = vec![0.0; 2 * n];
            let mut b_du = vec![0.0; 2 * n];
            for i in 0..n {
                b[n + i] = -(0..n).map(|j| self.a.at(n + i, j)).sum::<f64>();
                b_du[n + i] = -(0..n).map(|j| self.a.at(n + i, n + j)).sum::<f64>();
            }
            return (Input::Base, b, Some(b_du));
        }
        let j = self.force.settings.target;
        (Input::Force(j), (0..2 * n).map(|i| self.b.at(i, j)).collect(), None)
    }

    fn linear_steps(&mut self, h: f64) -> Result<&LinearSteps> {
        let (key, b, b_du) = self.input();
        let ck = (h.to_bits(), key);
        if !self.linear.contains_key(&ck) {
            let (phi, g0, g1) = foh_input_step(&self.a, &b, b_du.as_deref(), h);
            self.linear.insert(ck, LinearSteps::new(phi, g0, g1)?);
        }
        Ok(&self.linear[&ck])
    }

    /// (W_dissipated, W_work) for steps of h with the current input.
    fn energy_forms(&mut self, h: f64) -> &(Mat, Mat) {
        let (key, b, b_du) = self.input();
        let ck = (h.to_bits(), key);
        if !self.energy.contains_key(&ck) {
            let (qd, qw) = self.energy_quadratics(key);
            let aw = input_system(&self.a, &b, b_du.as_deref());
            let mut w = quadratic_integrals(&aw, h, &[qd, qw]);
            let ww = w.pop().expect("two forms");
            let wd = w.pop().expect("two forms");
            self.energy.insert(ck, (wd, ww));
        }
        &self.energy[&ck]
    }

    /// (Q_dissipated, Q_work): the dampers' power and the input's, as quadratic forms in w = [x, v, u, du].
    fn energy_quadratics(&self, key: Input) -> (Mat, Mat) {
        let n = self.system.n();
        let m = 2 * n + 2;
        let (u, du) = (2 * n, 2 * n + 1);
        let (_, c, _) = self.system.matrices();
        let mut qd = Mat::zeros(m, m);
        let mut qw = Mat::zeros(m, m);
        match key {
            Input::Base => {
                // The dampers see v − x_g' 1: Sᵀ C S with S = [0, I, 0, −1].
                let col = |i: usize| -> Vec<f64> {
                    let mut s = vec![0.0; n];
                    if (n..2 * n).contains(&i) {
                        s[i - n] = 1.0;
                    } else if i == du {
                        s.fill(-1.0);
                    }
                    s
                };
                let cols: Vec<Vec<f64>> = (0..m).map(col).collect();
                for i in 0..m {
                    for j in 0..m {
                        let mut v = 0.0;
                        for (p, sp) in cols[i].iter().enumerate() {
                            for (q, sq) in cols[j].iter().enumerate() {
                                v += sp * c.at(p, q) * sq;
                            }
                        }
                        qd.set(i, j, v);
                    }
                }
                // The ground's work: −(k₀ (x₀ − u) + c₀ (v₀ − du)) du.
                let (k1, c1) = (self.system.stiffness()[0], self.system.damping()[0]);
                for (i, coef) in [(0, -k1), (u, k1), (n, -c1)] {
                    qw.set(i, du, qw.at(i, du) + 0.5 * coef);
                    qw.set(du, i, qw.at(du, i) + 0.5 * coef);
                }
                qw.set(du, du, qw.at(du, du) + c1);
            }
            Input::Force(j) => {
                for p in 0..n {
                    for q in 0..n {
                        qd.set(n + p, n + q, c.at(p, q));
                    }
                }
                qw.set(u, n + j, 0.5);
                qw.set(n + j, u, 0.5);
            }
        }
        (qd, qw)
    }

    fn friction_steps(&mut self) -> Result<&mut FrictionSteps> {
        let (key, b, b_du) = self.input();
        if !self.friction.contains_key(&key) {
            let n = self.system.n();
            let aw = input_system(&self.a, &b, b_du.as_deref());
            // P: the springs', dampers' and input's pull on each mass, masses × Aw's rows of v'.
            let mut p = Mat::zeros(n, 2 * n + 2);
            for i in 0..n {
                for j in 0..2 * n + 2 {
                    p.set(i, j, self.system.masses()[i] * aw.at(n + i, j));
                }
            }
            let s = &self.system;
            let steps = FrictionSteps::new(
                aw,
                p,
                s.masses().to_vec(),
                s.stiffness().to_vec(),
                s.damping().to_vec(),
                s.friction().to_vec(),
                s.static_friction(),
                key == Input::Base,
                match key {
                    Input::Force(j) => j,
                    Input::Base => 0,
                },
                EVENTS_PER_MASS,
            )?;
            self.friction.insert(key, steps);
        }
        Ok(self.friction.get_mut(&key).expect("made above"))
    }

    /// Step h at a time through given force samples, with friction, for the Virtual modal test (`Simulator.drive`):
    /// `f[k]` (N, on the force's target mass) is the force at the end of step k, the first step starting from the
    /// force where the last call ended (`set_knot`). The force controller, the clock and the ledger are left alone.
    /// The state z = [x, v] after each step, and the accelerations there: none on a mass held stuck, else
    /// (pull − friction) / m.
    pub fn drive(&mut self, f: &[f64], h: f64) -> Result<Driven> {
        let n = self.system.n();
        let (z0, u0) = (self.state.clone(), self.u);
        let mut zs = vec![0.0; f.len() * 2 * n];
        {
            let steps = self.friction_steps()?;
            steps.drive(
                &z0,
                u0,
                f,
                h,
                RowsMut {
                    data: &mut zs,
                    rows: f.len(),
                    cols: 2 * n,
                },
            )?;
        }
        let (_, b, b_du) = self.input();
        let aw = input_system(&self.a, &b, b_du.as_deref());
        let (masses, friction, stat) = (
            self.system.masses().to_vec(),
            self.system.friction().to_vec(),
            self.system.static_friction(),
        );
        let mut states = Vec::with_capacity(f.len());
        let mut accels = Vec::with_capacity(f.len());
        for (k, z) in zs.chunks(2 * n).enumerate() {
            let a: Vec<f64> = (0..n)
                .map(|i| {
                    // the springs', dampers' and force's pull on mass i: m_i Aw[n + i] · [z, f, 0]
                    let pull = masses[i]
                        * ((0..2 * n).map(|j| aw.at(n + i, j) * z[j]).sum::<f64>() + aw.at(n + i, 2 * n) * f[k]);
                    let v = z[n + i];
                    let way = if v != 0.0 { v.signum() } else { sign(pull) };
                    if v == 0.0 && friction[i] > 0.0 && held(pull, stat[i]) {
                        0.0
                    } else {
                        (pull - friction[i] * way) / masses[i]
                    }
                })
                .collect();
            states.push(z.to_vec());
            accels.push(a);
        }
        if let (Some(z), Some(&u)) = (states.last(), f.last()) {
            self.state = z.clone();
            self.u = u;
        }
        Ok((states, accels))
    }

    /// The force the next `drive` starts from (`Simulator._u`).
    pub fn set_knot(&mut self, u: f64) {
        self.u = u;
    }

    /// Step on by about `duration` s (at most `MAX_STEPS` steps): each step's samples and the ledger there.
    pub fn advance(&mut self, duration: f64) -> Result<Samples> {
        let h = self.step_size();
        let steps = ((duration / h).round().max(0.0) as usize).min(MAX_STEPS);
        let n = self.system.n();
        let base = self.force.settings.base;
        if base != self.u_base {
            // The new kind of input starts from 0: a displaced ground snaps back, booked like a set_state.
            let before = self.stored_energy();
            self.u = 0.0;
            self.u_base = base;
            let jump = self.stored_energy() - before;
            self.released += jump;
            self.energy_added += jump;
        }
        if steps == 0 {
            return Ok(Samples::default());
        }
        let (z_start, f_start) = (self.state.clone(), self.u);
        // The input doesn't depend on the motion: all of it first, and the clock (summed in order, as `t += h`).
        let fs = self.force.samples(h, steps);
        let mut ts = Vec::with_capacity(steps);
        let mut t = self.t;
        for _ in 0..steps {
            t += h;
            ts.push(t);
        }
        self.t = t;
        let mut zs = vec![0.0; steps * 2 * n];
        let rows = |data| RowsMut {
            data,
            rows: steps,
            cols: 2 * n,
        };
        let losses = if self.system.has_friction() {
            let mut losses = vec![0.0; steps * 3];
            let lrows = RowsMut {
                data: &mut losses,
                rows: steps,
                cols: 3,
            };
            self.friction_steps()?
                .advance(&z_start, f_start, &fs, h, rows(&mut zs), lrows)?;
            Some(losses)
        } else {
            self.linear_steps(h)?.advance(&z_start, f_start, &fs, rows(&mut zs))?;
            None
        };
        self.u = fs[steps - 1];
        self.state.copy_from_slice(&zs[(steps - 1) * 2 * n..]);

        // The ledger: each step's integrals are quadratic in w₀ = [z₀, f₀, (f₁ − f₀)/h].
        let w_at = |k: usize| -> Vec<f64> {
            let z0 = if k == 0 {
                &z_start[..]
            } else {
                &zs[(k - 1) * 2 * n..k * 2 * n]
            };
            let f0 = if k == 0 { f_start } else { fs[k - 1] };
            let mut w = z0.to_vec();
            w.push(f0);
            w.push((fs[k] - f0) / h);
            w
        };
        let per_step: Vec<[f64; 3]> = match losses {
            Some(l) => l.as_chunks::<3>().0.to_vec(),
            None => {
                let (wd, ww) = self.energy_forms(h).clone();
                (0..steps)
                    .map(|k| {
                        let w = w_at(k);
                        [form(&wd, &w), form(&ww, &w), 0.0]
                    })
                    .collect()
            }
        };
        let mut sums = [0.0; 3];
        let mut ledger = Vec::with_capacity(steps);
        for l in &per_step {
            for (s, v) in sums.iter_mut().zip(l) {
                *s += v;
            }
            ledger.push([
                self.energy_added,
                self.work + sums[1],
                self.dissipated + sums[0],
                self.friction_loss + sums[2],
            ]);
        }
        let last = ledger[steps - 1];
        (self.work, self.dissipated, self.friction_loss) = (last[1], last[2], last[3]);
        let ground_velocity = if base {
            (0..steps).map(|k| *w_at(k).last().expect("w")).collect()
        } else {
            vec![0.0; steps]
        };
        Ok(Samples {
            t: ts,
            z: zs,
            input: fs,
            ledger,
            ground_velocity,
        })
    }
}

/// numpy's `sign`: 0 at 0.
fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Aw for w = [z, u, du] over a step with u(s) = u₀ + du s: z' = A z + b u + b_du du (`input_system`).
pub fn input_system(a: &Mat, b: &[f64], b_du: Option<&[f64]>) -> Mat {
    let ns = a.rows;
    let mut aw = Mat::zeros(ns + 2, ns + 2);
    for i in 0..ns {
        for j in 0..ns {
            aw.set(i, j, a.at(i, j));
        }
        aw.set(i, ns, b[i]);
        if let Some(b_du) = b_du {
            aw.set(i, ns + 1, b_du[i]);
        }
    }
    aw.set(ns, ns + 1, 1.0);
    aw
}

/// (Φ, g₀, g₁): z₁ = Φ z₀ + g₀ u₀ + g₁ u₁ for a scalar input linear over the step (`foh_input_step`).
pub fn foh_input_step(a: &Mat, b: &[f64], b_du: Option<&[f64]>, h: f64) -> (Mat, Vec<f64>, Vec<f64>) {
    let ns = a.rows;
    let aw = input_system(a, b, b_du);
    let e = expm(&aw.combine(h, &aw, 0.0));
    let g_du: Vec<f64> = (0..ns).map(|i| e.at(i, ns + 1) / h).collect();
    let phi = e.select(&(0..ns).collect::<Vec<_>>(), &(0..ns).collect::<Vec<_>>());
    let g0 = (0..ns).map(|i| e.at(i, ns) - g_du[i]).collect();
    (phi, g0, g_du)
}

/// W with ∫₀ʰ wᵀ Q w ds = w₀ᵀ W w₀ along w' = Aw w, for each Q (Van Loan; `quadratic_integrals`).
pub fn quadratic_integrals(aw: &Mat, h: f64, qs: &[Mat]) -> Vec<Mat> {
    let m = aw.rows;
    qs.iter()
        .map(|q| {
            let mut big = Mat::zeros(2 * m, 2 * m);
            for i in 0..m {
                for j in 0..m {
                    big.set(i, j, -aw.at(j, i) * h);
                    big.set(i, m + j, q.at(i, j) * h);
                    big.set(m + i, m + j, aw.at(i, j) * h);
                }
            }
            let e = expm(&big);
            let mut w = Mat::zeros(m, m);
            for i in 0..m {
                for j in 0..m {
                    // (F₂₂ᵀ F₁₂)ᵢⱼ = Σₖ F₂₂ₖᵢ F₁₂ₖⱼ
                    let s: f64 = (0..m).map(|k| e.at(m + k, m + i) * e.at(k, m + j)).sum();
                    w.set(i, j, s);
                }
            }
            let mut sym = Mat::zeros(m, m);
            for i in 0..m {
                for j in 0..m {
                    sym.set(i, j, 0.5 * (w.at(i, j) + w.at(j, i)));
                }
            }
            sym
        })
        .collect()
}

/// wᵀ W w.
fn form(w: &Mat, v: &[f64]) -> f64 {
    v.iter()
        .enumerate()
        .map(|(i, vi)| vi * v.iter().enumerate().map(|(j, vj)| w.at(i, j) * vj).sum::<f64>())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forcing::ForceSettings;

    fn chain(n: usize, friction: f64) -> ChainSystem {
        ChainSystem::new(vec![1.0; n], vec![400.0; n], vec![2.0; n], vec![friction; n], 1.2).unwrap()
    }

    fn balance(s: &Simulator) -> f64 {
        s.energy_added + s.work - s.dissipated - s.friction_loss - s.stored_energy()
    }

    #[test]
    fn the_books_close_through_a_drive_and_live_changes() {
        for (friction, base) in [(0.0, false), (0.0, true), (0.3, false), (0.3, true)] {
            let settings = ForceSettings {
                freq_hz: 3.0,
                amplitude: 5.0,
                target: 1,
                base,
                ..Default::default()
            };
            let mut s = Simulator::new(chain(3, friction), ForceController::new(settings)).unwrap();
            s.set_displacement(&[0.01, 0.02, 0.0]);
            s.force.switch_on();
            s.advance(0.5).unwrap();
            let mut heavier = chain(3, friction);
            heavier = ChainSystem::new(
                vec![2.0, 1.0, 1.0],
                vec![800.0, 400.0, 400.0],
                heavier.damping().to_vec(),
                heavier.friction().to_vec(),
                1.2,
            )
            .unwrap();
            s.set_system(heavier).unwrap();
            s.advance(0.5).unwrap();
            s.set_system(chain(2, friction)).unwrap();
            let out = s.advance(0.5).unwrap();
            let scale = s.work.abs() + s.dissipated + s.energy_added.abs();
            assert!(
                balance(&s).abs() < 1e-9 * scale.max(1e-6),
                "{friction} {base}: {}",
                balance(&s)
            );
            assert_eq!(s.edits.len(), 2);
            assert_eq!(out.z.len(), out.len() * 4);
            assert!((s.t - 1.5).abs() < 1e-9);
        }
    }

    #[test]
    fn a_free_decay_matches_the_closed_form() {
        let mut s = Simulator::new(chain(1, 0.0), ForceController::default()).unwrap();
        s.set_displacement(&[0.05]);
        let out = s.advance(0.3).unwrap();
        let (wn, zeta): (f64, f64) = (20.0, 2.0 / (2.0 * 20.0));
        let wd = wn * (1.0 - zeta * zeta).sqrt();
        let t = *out.t.last().unwrap();
        let x = 0.05 * (-zeta * wn * t).exp() * ((wd * t).cos() + zeta * wn / wd * (wd * t).sin());
        assert!(
            (s.displacement()[0] - x).abs() < 1e-12,
            "{} against {x}",
            s.displacement()[0]
        );
    }
}
