//! One mass on a spring, a damper and a relaxing arm, stepped live: the Zener element in time. `core/arm_mass.py`,
//! which this mirrors (its docstring has the physics).
//!
//! The arm is a spring k₁ in series with a dashpot c₁, beside the spring k₀ and the damper c; its inner end is
//! at y, a state with no mass: m ẍ = −k₀x − cẋ − k₁(x − y) + f, c₁ẏ = k₁(x − y). So z = [x, ẋ, y] steps by the
//! exact first-order hold, and the books are exact the same way (Van Loan's integrals): the drive's work ∫fẋ and
//! the dampers' ∫(cẋ² + c₁ẏ²). A live change keeps by the simulator's rules, and the arm keeps its stretch (y
//! carries on), so a change of k₀ or k₁ books ½Δk times its stretch squared. Set to a place by a hand
//! (`set_state`), the arm is relaxed there (y = x).

use std::collections::HashMap;
use std::f64::consts::PI;

use faer::Mat as FaerMat;
use vib_kernels::linalg::{Mat, RowsMut};
use vib_kernels::linear::LinearSteps;

use crate::Result;
use crate::chain::change_masses;
use crate::forcing::ForceController;
use crate::simulator::{MAX_STEP, STEPS_PER_PERIOD, foh_input_step, input_system, quadratic_integrals};

/// m, k₀, c and the arm's k₁ and c₁ (SI units).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArmSystem {
    mass: f64,
    stiffness: f64,
    damping: f64,
    arm_stiffness: f64,
    arm_damping: f64,
}

impl ArmSystem {
    pub fn new(mass: f64, stiffness: f64, damping: f64, arm_stiffness: f64, arm_damping: f64) -> Result<Self> {
        if !(mass > 0.0 && stiffness >= 0.0 && damping >= 0.0) {
            return Err("the mass must be positive, the spring and the damper not negative".into());
        }
        if !(arm_stiffness > 0.0 && arm_damping > 0.0) {
            return Err("the arm's spring and dashpot must be positive".into());
        }
        Ok(Self {
            mass,
            stiffness,
            damping,
            arm_stiffness,
            arm_damping,
        })
    }

    pub fn mass(&self) -> f64 {
        self.mass
    }

    pub fn stiffness(&self) -> f64 {
        self.stiffness
    }

    pub fn damping(&self) -> f64 {
        self.damping
    }

    pub fn arm_stiffness(&self) -> f64 {
        self.arm_stiffness
    }

    pub fn arm_damping(&self) -> f64 {
        self.arm_damping
    }

    /// (A, b) of z' = A z + b f, z = [x, ẋ, y].
    pub fn matrices(&self) -> (Mat, Vec<f64>) {
        let (m, k0, c, k1, c1) = (
            self.mass,
            self.stiffness,
            self.damping,
            self.arm_stiffness,
            self.arm_damping,
        );
        let a = Mat::from_rows(
            3,
            3,
            vec![0.0, 1.0, 0.0, -(k0 + k1) / m, -c / m, k1 / m, k1 / c1, 0.0, -k1 / c1],
        );
        (a, vec![0.0, 1.0 / m, 0.0])
    }

    /// The springs' energy at x, the arm's inner end at y.
    pub fn potential(&self, x: f64, y: f64) -> f64 {
        0.5 * self.stiffness * x * x + 0.5 * self.arm_stiffness * (x - y).powi(2)
    }

    /// The largest |λ| of A over 2π (Hz).
    pub fn fastest_hz(&self) -> Result<f64> {
        let (a, _) = self.matrices();
        let a = FaerMat::from_fn(3, 3, |i, j| a.at(i, j));
        let lam = a.eigenvalues().map_err(|e| format!("the arm's eigenvalues: {e:?}"))?;
        Ok(lam.iter().map(|l| l.norm()).fold(0.0, f64::max) / (2.0 * PI))
    }
}

/// One step's samples (`ArmMass::advance`): times, x, ẋ, the force, the ledger [added, work, dissipated,
/// friction] and y at each.
#[derive(Clone, Debug, Default)]
pub struct ArmSamples {
    pub t: Vec<f64>,
    pub x: Vec<f64>,
    pub v: Vec<f64>,
    pub input: Vec<f64>,
    pub ledger: Vec<[f64; 4]>,
    pub arm: Vec<f64>,
}

impl ArmSamples {
    pub fn len(&self) -> usize {
        self.t.len()
    }

    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }
}

struct Maps {
    steps: LinearSteps,
    dissipated: Mat,
    work: Mat,
}

/// One mass with a Zener arm, stepped live (see the module); shaped as `Simulator` is.
pub struct ArmMass {
    pub force: ForceController,
    system: ArmSystem,
    pub t: f64,
    state: [f64; 3], // x, ẋ, y
    u: f64,          // the input where the last step ended
    fmax_natural: f64,
    maps: HashMap<u64, Maps>,
    pub work: f64,
    pub dissipated: f64,
    pub friction_loss: f64, // carried over from a stepper before it: it has none of its own
    pub energy_added: f64,
    pub released: f64,
    pub spring_work: f64,
    pub capture_loss: f64,
    pub carried_off: f64,
    pub edits: Vec<f64>,
}

impl ArmMass {
    pub fn new(system: ArmSystem, force: ForceController) -> Result<Self> {
        Ok(Self {
            force,
            system,
            t: 0.0,
            state: [0.0; 3],
            u: 0.0,
            fmax_natural: system.fastest_hz()?,
            maps: HashMap::new(),
            work: 0.0,
            dissipated: 0.0,
            friction_loss: 0.0,
            energy_added: 0.0,
            released: 0.0,
            spring_work: 0.0,
            capture_loss: 0.0,
            carried_off: 0.0,
            edits: Vec::new(),
        })
    }

    pub fn system(&self) -> &ArmSystem {
        &self.system
    }

    pub fn x(&self) -> f64 {
        self.state[0]
    }

    pub fn v(&self) -> f64 {
        self.state[1]
    }

    /// y: where the arm's spring meets its dashpot.
    pub fn arm(&self) -> f64 {
        self.state[2]
    }

    /// The arm's pull on the mass, −k₁(x − y) (N).
    pub fn arm_force(&self) -> f64 {
        -self.system.arm_stiffness * (self.state[0] - self.state[2])
    }

    pub fn stored_energy(&self) -> f64 {
        let [x, v, y] = self.state;
        0.5 * self.system.mass * v * v + self.system.potential(x, y)
    }

    pub fn step_size(&self) -> f64 {
        let fmax = self.fmax_natural.max(self.force.settings.max_freq_hz());
        let h = if fmax <= 0.0 {
            MAX_STEP
        } else {
            MAX_STEP.min(1.0 / (STEPS_PER_PERIOD * fmax))
        };
        2f64.powi(h.log2().floor() as i32)
    }

    pub fn reset(&mut self) {
        self.t = 0.0;
        self.state = [0.0; 3];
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

    /// x and ẋ set by a hand, the arm relaxed there: the jump in stored energy is `released`.
    pub fn set_state(&mut self, x: f64, v: f64) {
        let before = self.stored_energy();
        self.state = [x, v, x];
        let jump = self.stored_energy() - before;
        self.released += jump;
        self.energy_added += jump;
    }

    /// A live change (see the module).
    pub fn set_system(&mut self, system: ArmSystem) -> Result<()> {
        let old = self.system;
        let [x, v, y] = self.state;
        let change = change_masses(&[old.mass], &[system.mass], &[v]);
        let spring = system.potential(x, y) - old.potential(x, y);
        self.fmax_natural = system.fastest_hz()?;
        self.state = [x, change.rates[0], y];
        self.system = system;
        self.maps.clear();
        self.spring_work += spring;
        self.capture_loss += change.capture_loss;
        self.carried_off += change.carried_off;
        self.energy_added += spring - change.capture_loss - change.carried_off;
        self.edits.push(self.t);
        Ok(())
    }

    /// Carry another stepper's run on: its clock, input, state and books (a swap between a plain mass and one
    /// with an arm, `live_mass`).
    /// The input where the last step ended.
    pub(crate) fn input_end(&self) -> f64 {
        self.u
    }

    pub(crate) fn resume(&mut self, t: f64, u: f64, state: [f64; 3]) {
        self.t = t;
        self.u = u;
        self.state = state;
    }

    fn maps(&mut self, h: f64) -> Result<&Maps> {
        let key = h.to_bits();
        if !self.maps.contains_key(&key) {
            let (a, b) = self.system.matrices();
            let (phi, g0, g1) = foh_input_step(&a, &b, None, h);
            let s = &self.system;
            // w = [x, ẋ, y, u, du]: c ẋ² + c₁ ẏ², ẏ = (k₁/c₁)(x − y); and the drive's u ẋ.
            let mut qd = Mat::zeros(5, 5);
            qd.set(1, 1, s.damping);
            let g = s.arm_stiffness.powi(2) / s.arm_damping;
            for (i, j, sign) in [(0, 0, 1.0), (0, 2, -1.0), (2, 0, -1.0), (2, 2, 1.0)] {
                qd.set(i, j, qd.at(i, j) + sign * g);
            }
            let mut qw = Mat::zeros(5, 5);
            qw.set(3, 1, 0.5);
            qw.set(1, 3, 0.5);
            let mut w = quadratic_integrals(&input_system(&a, &b, None), h, &[qd, qw]);
            let work = w.pop().expect("two forms");
            let dissipated = w.pop().expect("two forms");
            self.maps.insert(
                key,
                Maps {
                    steps: LinearSteps::new(phi, g0, g1)?,
                    dissipated,
                    work,
                },
            );
        }
        Ok(&self.maps[&key])
    }

    /// Step on by about `duration` s: the samples, shaped as `Simulator::advance`'s.
    pub fn advance(&mut self, duration: f64) -> Result<ArmSamples> {
        let h = self.step_size();
        let steps = (duration / h).round().max(0.0) as usize;
        if steps == 0 {
            return Ok(ArmSamples::default());
        }
        let fs = self.force.samples(h, steps);
        let (z_start, f_start) = (self.state, self.u);
        let (added, friction) = (self.energy_added, self.friction_loss);
        let (mut t, mut work, mut dissipated) = (self.t, self.work, self.dissipated);
        let mut zs = vec![0.0; steps * 3];
        let maps = self.maps(h)?;
        maps.steps.advance(
            &z_start,
            f_start,
            &fs,
            RowsMut {
                data: &mut zs,
                rows: steps,
                cols: 3,
            },
        )?;
        let (wd, ww) = (&maps.dissipated, &maps.work);
        let mut out = ArmSamples {
            t: Vec::with_capacity(steps),
            x: Vec::with_capacity(steps),
            v: Vec::with_capacity(steps),
            input: fs.clone(),
            ledger: Vec::with_capacity(steps),
            arm: Vec::with_capacity(steps),
        };
        for k in 0..steps {
            let z0 = if k == 0 { &z_start[..] } else { &zs[(k - 1) * 3..k * 3] };
            let f0 = if k == 0 { f_start } else { fs[k - 1] };
            let w = [z0[0], z0[1], z0[2], f0, (fs[k] - f0) / h];
            dissipated += form(wd, &w);
            work += form(ww, &w);
            t += h;
            out.t.push(t);
            out.x.push(zs[3 * k]);
            out.v.push(zs[3 * k + 1]);
            out.arm.push(zs[3 * k + 2]);
            out.ledger.push([added, work, dissipated, friction]);
        }
        self.work = work;
        self.dissipated = dissipated;
        self.state.copy_from_slice(&zs[(steps - 1) * 3..]);
        self.u = fs[steps - 1];
        self.t = t;
        Ok(out)
    }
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
    use crate::damping_models::{Matched, Model};
    use crate::forcing::{ForceKind, ForceSettings};

    fn balance(a: &ArmMass) -> f64 {
        a.energy_added + a.work - a.dissipated - a.friction_loss - a.stored_energy()
    }

    #[test]
    fn a_pluck_decays_as_the_matched_zener_element_does() {
        let m = Matched::default();
        let (k0, k1, tau) = m.zener().unwrap();
        let mut arm = ArmMass::new(
            ArmSystem::new(1.0, k0, 0.0, k1, k1 * tau).unwrap(),
            ForceController::default(),
        )
        .unwrap();
        arm.set_state(0.01, 0.0);
        let h = arm.step_size();
        let out = arm.advance(2000.0 * h).unwrap();
        let t: Vec<f64> = (0..=2000).map(|i| i as f64 * h).collect();
        let want = m.free_decay(Model::Zener, 0.01, &t).unwrap();
        for (x, w) in out.x.iter().zip(&want[1..]) {
            assert!((x - w).abs() < 1e-9, "{x} against {w}");
        }
    }

    #[test]
    fn the_books_close_through_a_drive_and_live_changes() {
        let force = ForceController::new(ForceSettings {
            kind: ForceKind::Harmonic,
            amplitude: 2.0,
            freq_hz: 4.0,
            ..Default::default()
        });
        let mut arm = ArmMass::new(ArmSystem::new(1.0, 300.0, 0.5, 150.0, 4.0).unwrap(), force).unwrap();
        arm.set_state(0.02, 0.0);
        arm.force.switch_on();
        arm.advance(0.5).unwrap();
        arm.set_system(ArmSystem::new(1.5, 500.0, 0.5, 80.0, 4.0).unwrap())
            .unwrap();
        arm.advance(0.5).unwrap();
        arm.set_system(ArmSystem::new(0.7, 500.0, 1.0, 80.0, 2.0).unwrap())
            .unwrap();
        arm.advance(0.5).unwrap();
        assert!(balance(&arm).abs() < 1e-10, "{}", balance(&arm));
        assert!(arm.spring_work != 0.0 && arm.capture_loss > 0.0 && arm.carried_off > 0.0);
        assert_eq!(arm.edits.len(), 2);
    }
}
