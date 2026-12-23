//! A drive train running live (`core/torsional_run.py`): started, run up, held at a speed, handled and changed as it
//! runs.
//!
//! The disks' angles are the whole turn; every disk has its own torque input (B = diag(1/J)), and what acts on the
//! train is a force law on those inputs, stepped by the exact FOH update with Newton on the laws at each step's end
//! (`vib_kernels::newton::NewtonSteps`): the motor on the first disk (a drive's synchronous speed ramped to what runs
//! it at the speed set, `steady_slip`), the load on the last rising as its speed squared, the excitation's orders and
//! each mesh's transmission error as pulses at orders of their disks' angles, and the hand's torque on a held disk.
//! A live change keeps the angles and each disk's J θ', its energy jump booked (`changes`); a change of shape
//! returns false. The books integrate each power by the trapezoidal rule over every step.

use vib_kernels::linalg::{Mat, RowsMut, expm_foh};
use vib_kernels::newton::{self, Law, NewtonSteps};

use crate::stepping::StepClock;
use crate::torsional::{DriveTrain, Link, TWO_PI, modes};
use crate::torsional_startup::{MODE_CAP, Motor, MotorKind, NEWTON_ITERATIONS, drag};

pub const STEPS_PER_PERIOD: f64 = 40.0; // steps to the fastest mode and the motor's pulsation
pub const STEPS_PER_PULSE: f64 = 20.0; // steps to a pulse's period
pub const MAX_STEP: f64 = 1e-3; // s
pub const PULSE_CAP: f64 = 4000.0; // Hz: a pulse up to this (at the top speed) is resolved by the step
pub const MAX_STEPS_PER_ADVANCE: usize = 20_000;
pub const RAMP_RPM_PER_S: f64 = 200.0; // how fast the drive moves to a new speed
pub const TOP_SPEED: f64 = 1.15; // the step resolves the pulses up to this times the fastest the motor is set to
pub const START_HZ: f64 = 1.0; // the drive's line frequency at the start: its ramp starts here

/// A drive's line frequency (ω_e, rad/s) from `start` at time `t0`, moving at `rate` (rad/s², signed) until it
/// reaches `to`, and held there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ramp {
    pub t0: f64,
    pub start: f64,
    pub rate: f64,
    pub to: f64,
}

impl Ramp {
    pub fn line(&self, t: f64) -> f64 {
        if self.rate == 0.0 {
            return self.start;
        }
        let w = self.start + self.rate * (t - self.t0).max(0.0);
        if self.rate > 0.0 {
            w.min(self.to)
        } else {
            w.max(self.to)
        }
    }
}

/// A torque at an order of a disk's angle θ: sine·sin(nθ) + rate·n·θ'·cos(nθ), times each weight into its disk.
#[derive(Clone, Debug, PartialEq)]
pub struct Pulse {
    pub disc: usize, // whose angle
    pub order: f64,  // of that disk's angle
    pub sine: f64,   // N·m (a mesh's: N, times the weights' radii)
    pub rate: f64,   // N·m·s (a mesh's damping times its error)
    pub weights: Vec<(usize, f64)>,
    pub name: String,
    pub tooth_pass: bool, // a mesh's transmission error (its link's torque includes it)
}

impl Pulse {
    pub fn torque(&self, angle: f64, speed: f64) -> f64 {
        let n = self.order;
        let x = n * angle;
        self.sine * x.sin() + self.rate * n * speed * x.cos()
    }
}

/// The excitation's orders (each on its disk) and each mesh's transmission error.
pub fn pulses(train: &DriveTrain) -> Vec<Pulse> {
    let mut out = Vec::new();
    if let Some(exc) = &train.excitation {
        for &(order, amplitude) in &exc.harmonics {
            if order > 0.0 && amplitude > 0.0 {
                out.push(Pulse {
                    disc: exc.disc,
                    order,
                    sine: amplitude,
                    rate: 0.0,
                    weights: vec![(exc.disc, 1.0)],
                    name: format!("{} {}×", exc.name, crate::text::number(order, 6)),
                    tooth_pass: false,
                });
            }
        }
    }
    for i in train.meshes() {
        let m = train.links[i].mesh().expect("a mesh");
        if m.error > 0.0 {
            // the error's stretch −e on the spring: +r_in (k e + c ė) on the near gear, −r_out on the far one
            out.push(Pulse {
                disc: i,
                order: m.teeth_in as f64,
                sine: m.stiffness * m.error,
                rate: m.damping * m.error,
                weights: vec![(i, m.base_radius), (i + 1, -m.radius_out())],
                name: format!("Tooth pass ({})", m.name),
                tooth_pass: true,
            });
        }
    }
    out
}

/// Whether a running train can change from `a` to `b`: the same disks in the same order, joined the same way, a
/// mesh's teeth the same.
pub fn same_shape(a: &DriveTrain, b: &DriveTrain) -> bool {
    a.n() == b.n()
        && a.links.iter().zip(&b.links).all(|(x, y)| match (x, y) {
            (Link::Shaft(_), Link::Shaft(_)) => true,
            (Link::Mesh(p), Link::Mesh(q)) => (p.teeth_in, p.teeth_out) == (q.teeth_in, q.teeth_out),
            _ => false,
        })
}

/// Every step of an advance: time; each disk's angle and speed; each link's torque (N·m, at its near disk); the
/// motor's and the load's torques; the books (J, running totals).
#[derive(Clone, Debug, Default)]
pub struct TrainSamples {
    pub t: Vec<f64>,
    pub angles: Vec<Vec<f64>>, // [step][disk], rad
    pub speeds: Vec<Vec<f64>>, // [step][disk], rad/s
    pub links: Vec<Vec<f64>>,  // [step][link], N·m
    pub motor: Vec<f64>,
    pub load: Vec<f64>, // against the turning
    pub stored: Vec<f64>,
    pub motor_work: Vec<f64>,
    pub load_work: Vec<f64>, // taken out by the load (positive)
    pub pulse_work: Vec<f64>,
    pub hand_work: Vec<f64>,
    pub lost: Vec<f64>, // by the dampers
    pub changes: Vec<f64>,
}

impl TrainSamples {
    /// The motor's speed (rpm).
    pub fn rpm(&self) -> Vec<f64> {
        self.speeds.iter().map(|s| s[0] * 60.0 / TWO_PI).collect()
    }
}

/// The slip at which an induction motor's curve carries the train's steady drag at the motor speed `speed` (rad/s):
/// on a drive, a share of its rated synchronous speed. At most the breakdown slip.
pub fn steady_slip(train: &DriveTrain, motor: &Motor, load: f64, speed: f64) -> f64 {
    let need = drag(train, motor, load, speed);
    let sb = motor.breakdown_slip;
    if need <= 0.0 {
        return 0.0;
    }
    if need >= motor.breakdown {
        return sb;
    }
    let r = motor.breakdown / need;
    sb * (r - (r * r - 1.0).sqrt())
}

/// Steps the train live (see the module).
#[derive(Clone)]
pub struct TrainSimulator {
    pub motor: Motor,
    pub load: f64,
    pub t: f64,
    clock: StepClock,
    pub field_on: bool,
    pub hand_disc: usize,
    pub hand_torque: f64,
    pub train: DriveTrain,
    target: f64,
    pub ramp: Ramp,
    pub h: f64,
    m: Mat,
    c: Mat,
    k: Mat,
    phi: Mat,
    g0: Mat,
    g1: Mat,
    pulses: Vec<Pulse>,
    link_rows: Mat,
    load_speed: f64,
    pub z: Vec<f64>,
    u: Vec<f64>,
    totals: [f64; 6], // motor, load, pulses, hand, lost, changes
    power: [f64; 5],  // the step's start's powers
}

impl TrainSimulator {
    /// At rest at time 0. A drive runs up to `rpm` (the motor's speed; its synchronous speed by default).
    pub fn new(train: DriveTrain, motor: Motor, load: f64, rpm: Option<f64>) -> crate::Result<Self> {
        if load < 0.0 {
            return Err("the load can't be negative".into());
        }
        let n = train.n();
        let target_rpm = rpm.unwrap_or(motor.sync_speed() * 60.0 / TWO_PI);
        let mut sim = TrainSimulator {
            motor: motor.clone(),
            load,
            t: 0.0,
            clock: StepClock::default(),
            field_on: false,
            hand_disc: 0,
            hand_torque: 0.0,
            train: train.clone(),
            target: target_rpm,
            ramp: Ramp {
                t0: 0.0,
                start: 0.0,
                rate: 0.0,
                to: 0.0,
            },
            h: 0.0,
            m: Mat::zeros(0, 0),
            c: Mat::zeros(0, 0),
            k: Mat::zeros(0, 0),
            phi: Mat::zeros(0, 0),
            g0: Mat::zeros(0, 0),
            g1: Mat::zeros(0, 0),
            pulses: vec![],
            link_rows: Mat::zeros(0, 0),
            load_speed: 1.0,
            z: vec![0.0; 2 * n],
            u: vec![0.0; n],
            totals: [0.0; 6],
            power: [0.0; 5],
        };
        let target = if rpm.is_some() {
            sim.sync_for(target_rpm)
        } else {
            motor.sync_speed()
        };
        let p = motor.pole_pairs as f64;
        let start = (TWO_PI * START_HZ).min(target * p);
        sim.ramp = Ramp {
            t0: 0.0,
            start,
            rate: RAMP_RPM_PER_S * TWO_PI / 60.0 * p,
            to: target * p,
        };
        sim.set(train);
        sim.u = sim.inputs_now();
        Ok(sim)
    }

    // ------------------------------------------------------------- the system
    /// The update for `train` (its step from `step_size`).
    fn set(&mut self, train: DriveTrain) {
        self.train = train;
        let n = self.train.n();
        let (m, c, k) = self.train.matrices();
        let mut a = Mat::zeros(2 * n, 2 * n);
        let mut b = Mat::zeros(2 * n, n);
        for i in 0..n {
            a.set(i, n + i, 1.0);
            let minv = 1.0 / m.at(i, i);
            for j in 0..n {
                a.set(n + i, j, -minv * k.at(i, j));
                a.set(n + i, n + j, -minv * c.at(i, j));
            }
            b.set(n + i, i, minv);
        }
        self.m = m;
        self.c = c;
        self.k = k;
        self.h = self.step_size();
        let (phi, gamma1, gamma2) = expm_foh(&a, &b, self.h);
        self.g0 = gamma1.combine(1.0, &gamma2, -1.0);
        self.g1 = gamma2;
        self.phi = phi;
        self.pulses = pulses(&self.train);
        let mut rows = Mat::zeros(n - 1, 2 * n);
        for i in 0..n - 1 {
            let (w, ki, ci) = self.train.link_terms(i);
            for q in 0..2 {
                rows.set(i, i + q, ki * w[q] * w[0]);
                rows.set(i, n + i + q, ci * w[q] * w[0]);
            }
        }
        self.link_rows = rows;
        self.load_speed = self.motor.sync_speed() * self.train.speeds()[n - 1];
    }

    /// STEPS_PER_PERIOD to the motor's line frequency twice and the modes up to MODE_CAP, and STEPS_PER_PULSE to the
    /// pulses up to PULSE_CAP at TOP_SPEED times the fastest the motor is set to; at most MAX_STEP; a power of two.
    pub fn step_size(&self) -> f64 {
        let motor = &self.motor;
        let top = TOP_SPEED * motor.sync_speed().max(self.ramp.to / motor.pole_pairs as f64) / TWO_PI;
        let mut f = 2.0 * motor.line_hz;
        for md in modes(&self.train) {
            if md.freq_hz <= MODE_CAP {
                f = f.max(md.freq_hz);
            }
        }
        let s = self.train.speeds();
        let pulsed = pulses(&self.train)
            .iter()
            .map(|p| (p.order * s[p.disc] * top).min(PULSE_CAP))
            .fold(None, |best: Option<f64>, v| Some(best.map_or(v, |b| b.max(v))))
            .unwrap_or(1.0);
        let h = MAX_STEP
            .min(1.0 / (STEPS_PER_PERIOD * f))
            .min(1.0 / (STEPS_PER_PULSE * pulsed));
        2f64.powi(h.log2().floor() as i32)
    }

    pub fn n(&self) -> usize {
        self.train.n()
    }

    fn stored_at(&self, z: &[f64]) -> f64 {
        let n = self.n();
        let (q, v) = z.split_at(n);
        let quad = |x: &[f64], a: &Mat| -> f64 {
            (0..n)
                .map(|i| x[i] * (0..n).map(|j| a.at(i, j) * x[j]).sum::<f64>())
                .sum()
        };
        0.5 * quad(v, &self.m) + 0.5 * quad(q, &self.k)
    }

    /// ½θ'ᵀMθ' + ½θᵀKθ (J).
    pub fn stored(&self) -> f64 {
        self.stored_at(&self.z)
    }

    pub fn rpm(&self) -> f64 {
        self.z[self.n()] * 60.0 / TWO_PI
    }

    /// The live changes' energy so far (J).
    pub fn changes(&self) -> f64 {
        self.totals[5]
    }

    /// The speed the drive is set to (rpm).
    pub fn set_rpm(&self) -> f64 {
        self.target
    }

    fn slip_base(&self) -> Option<f64> {
        (self.motor.kind == MotorKind::Drive).then(|| self.motor.sync_speed())
    }

    /// The synchronous speed (rad/s) that runs the motor at `rpm` on a drive.
    fn sync_for(&self, rpm: f64) -> f64 {
        let speed = rpm * TWO_PI / 60.0;
        if self.motor.kind != MotorKind::Drive || speed <= 0.0 {
            return speed;
        }
        speed + steady_slip(&self.train, &self.motor, self.load, speed) * self.motor.sync_speed()
    }

    /// The drive's synchronous speed now (the motor's own, for the others), rpm.
    pub fn sync_rpm(&self) -> f64 {
        self.sync(self.t) * 60.0 / TWO_PI
    }

    fn sync(&self, t: f64) -> f64 {
        if self.motor.kind == MotorKind::Drive {
            self.ramp.line(t) / self.motor.pole_pairs as f64
        } else {
            self.motor.sync_speed()
        }
    }

    /// The train with what the motor and the load do to a small swing at the motor's speed `rpm` (now's by default)
    /// as dampers on their disks: the induction cage's slope −dT/dΩ, and the load's 2 T Ω/Ω_ref².
    pub fn damped(&self, rpm: Option<f64>) -> DriveTrain {
        let om = rpm.unwrap_or_else(|| self.rpm()) * TWO_PI / 60.0;
        let mut train = self.train.clone();
        let m = &self.motor;
        let slope = match m.kind {
            MotorKind::Drive => m.cage(steady_slip(&self.train, m, self.load, om.abs())).1 / m.sync_speed(),
            MotorKind::Induction => {
                let ws = m.sync_speed();
                (m.cage((ws - om) / ws).1 / ws).max(0.0)
            }
            MotorKind::Synchronous => 0.0,
        };
        train.discs[0].damping += slope;
        let last = train.n() - 1;
        let load = 2.0 * self.load * om.abs() * self.train.speeds()[last] / (self.load_speed * self.load_speed);
        train.discs[last].damping += load;
        train
    }

    // ------------------------------------------------------------- what the reader does
    /// A live change: true if it carries on, false if the train's shape changed.
    pub fn set_train(&mut self, train: DriveTrain) -> bool {
        if !same_shape(&self.train, &train) {
            return false;
        }
        if train == self.train {
            return true;
        }
        let n = self.n();
        let before = self.stored();
        let j0: Vec<f64> = (0..n).map(|i| self.m.at(i, i)).collect();
        let top = self.ramp.to;
        self.set(train);
        assert_eq!(self.ramp.to, top);
        for i in 0..n {
            self.z[n + i] *= j0[i] / self.m.at(i, i); // each disk's J θ' kept
        }
        self.totals[5] += self.stored() - before;
        self.retarget();
        self.u = self.inputs_now();
        self.power = self.powers(&self.z, &self.u);
        true
    }

    /// The drive's new speed (the motor's, rpm), ramped at RAMP_RPM_PER_S to a slip above it.
    pub fn set_speed(&mut self, rpm: f64) {
        if self.motor.kind != MotorKind::Drive {
            return;
        }
        self.target = rpm;
        self.retarget();
    }

    fn retarget(&mut self) {
        if self.motor.kind != MotorKind::Drive {
            return;
        }
        let p = self.motor.pole_pairs as f64;
        let now = self.ramp.line(self.t);
        let to = self.sync_for(self.target) * p;
        let old = self.ramp.to;
        if to == old || (to - old).abs() <= 1e-12 * to.abs().max(old.abs()) {
            return;
        }
        let rate = if to != now {
            (RAMP_RPM_PER_S * TWO_PI / 60.0 * p).copysign(to - now)
        } else {
            0.0
        };
        self.ramp = Ramp {
            t0: self.t,
            start: now,
            rate,
            to,
        };
        if self.step_size() != self.h {
            self.set(self.train.clone());
            self.u = self.inputs_now();
        }
    }

    /// The motor's torques and the load changed as it runs (the same kind of motor).
    pub fn set_motor(&mut self, motor: Motor, load: f64) -> crate::Result<()> {
        if motor.kind != self.motor.kind || motor.pole_pairs != self.motor.pole_pairs {
            return Err("another kind of motor starts again".into());
        }
        self.motor = motor;
        self.load = load;
        self.load_speed = self.motor.sync_speed() * self.train.speeds()[self.n() - 1];
        self.retarget();
        Ok(())
    }

    /// The reader's torque on a disk while held (N·m, + with the turning); 0 lets go.
    pub fn hand(&mut self, disc: usize, torque: f64) -> crate::Result<()> {
        if disc >= self.n() {
            return Err("no such disk".into());
        }
        self.hand_disc = disc;
        self.hand_torque = torque;
        Ok(())
    }

    pub fn held(&self) -> bool {
        self.hand_torque != 0.0
    }

    // ------------------------------------------------------------- stepping
    /// Step on by `duration` s (whole steps, the part left over carried; at most MAX_STEPS_PER_ADVANCE).
    pub fn advance(&mut self, duration: f64) -> TrainSamples {
        let n = self.n();
        let h = self.h;
        let steps = self.clock.steps(duration, h, MAX_STEPS_PER_ADVANCE);
        let mut ts = Vec::with_capacity(steps);
        let mut t = self.t;
        for _ in 0..steps {
            t += h;
            ts.push(t);
        }
        let mut applied = Mat::zeros(steps, n);
        for k in 0..steps {
            applied.set(k, self.hand_disc, self.hand_torque);
        }
        let (zs, us) = self.steps(&applied, &ts);
        if steps > 0 {
            self.z = zs[steps - 1].clone();
            self.u = us[steps - 1].clone();
            self.t = ts[steps - 1];
        }
        self.samples(&ts, &zs, &us)
    }

    fn samples(&mut self, ts: &[f64], zs: &[Vec<f64>], us: &[Vec<f64>]) -> TrainSamples {
        let powers: Vec<[f64; 5]> = zs.iter().zip(us).map(|(z, u)| self.powers(z, u)).collect();
        let mut work = Vec::with_capacity(ts.len());
        let mut run = [0.0; 5];
        for k in 0..ts.len() {
            let start = if k == 0 { self.power } else { powers[k - 1] };
            let mut row = [0.0; 5];
            for q in 0..5 {
                run[q] += 0.5 * (start[q] + powers[k][q]) * self.h;
                row[q] = run[q] + self.totals[q];
            }
            work.push(row);
        }
        if let (Some(last), Some(p)) = (work.last(), powers.last()) {
            self.totals[..5].copy_from_slice(last);
            self.power = *p;
        }
        self.sample(ts, zs, us, &work)
    }

    fn sample(&self, ts: &[f64], zs: &[Vec<f64>], us: &[Vec<f64>], work: &[[f64; 5]]) -> TrainSamples {
        let n = self.n();
        let mut out = TrainSamples {
            t: ts.to_vec(),
            ..Default::default()
        };
        for (k, z) in zs.iter().enumerate() {
            out.angles.push(z[..n].to_vec());
            out.speeds.push(z[n..].to_vec());
            out.stored.push(self.stored_at(z));
            let mut links: Vec<f64> = (0..n - 1)
                .map(|i| (0..2 * n).map(|j| z[j] * self.link_rows.at(i, j)).sum())
                .collect();
            for p in self.pulses.iter().filter(|p| p.tooth_pass) {
                let r = self.train.links[p.disc]
                    .mesh()
                    .expect("a tooth-pass is a mesh's")
                    .base_radius;
                links[p.disc] -= r * p.torque(z[p.disc], z[n + p.disc]);
            }
            out.links.push(links);
            let (motor, load) = self.sources(z, &us[k]);
            out.motor.push(motor);
            out.load.push(-load);
            out.motor_work.push(work[k][0]);
            out.load_work.push(-work[k][1]);
            out.pulse_work.push(work[k][2]);
            out.hand_work.push(work[k][3]);
            out.lost.push(work[k][4]);
            out.changes.push(self.totals[5]);
        }
        out
    }

    /// The state now as one sample (the books' totals so far).
    pub fn now(&self) -> TrainSamples {
        let mut work = [0.0; 5];
        work.copy_from_slice(&self.totals[..5]);
        self.sample(
            &[self.t],
            std::slice::from_ref(&self.z),
            std::slice::from_ref(&self.u),
            &[work],
        )
    }

    /// s of the time last asked for that the step budget left out.
    pub fn dropped(&self) -> f64 {
        self.clock.dropped
    }

    /// Each disk's torque from the pulses at the state z.
    pub fn pulse_torques(&self, z: &[f64]) -> Vec<f64> {
        let n = self.n();
        let mut out = vec![0.0; n];
        for p in &self.pulses {
            let t = p.torque(z[p.disc], z[n + p.disc]);
            for &(d, w) in &p.weights {
                out[d] += w * t;
            }
        }
        out
    }

    /// The motor's torque and the load's (signed, on the last disk).
    fn sources(&self, z: &[f64], u: &[f64]) -> (f64, f64) {
        let n = self.n();
        let r = z[2 * n - 1] / self.load_speed;
        let load = -self.load * r * r.abs();
        let pulse = self.pulse_torques(z);
        let hand = if self.hand_disc == 0 { self.hand_torque } else { 0.0 };
        (u[0] - pulse[0] - hand, load)
    }

    /// The motor's, the load's, the pulses', the hand's power and the dampers' loss.
    fn powers(&self, z: &[f64], u: &[f64]) -> [f64; 5] {
        let n = self.n();
        let v = &z[n..];
        let (motor, load) = self.sources(z, u);
        let pulse = self.pulse_torques(z);
        let lost = (0..n)
            .map(|i| v[i] * (0..n).map(|j| self.c.at(i, j) * v[j]).sum::<f64>())
            .sum();
        [
            motor * v[0],
            load * v[n - 1],
            pulse.iter().zip(v).map(|(a, b)| a * b).sum(),
            self.hand_torque * v[self.hand_disc],
            lost,
        ]
    }

    fn inputs_now(&self) -> Vec<f64> {
        let mut u = self.laws(&self.z, self.t);
        u[self.hand_disc] += self.hand_torque;
        u
    }

    /// The laws' inputs at z and time t (`_laws`, without the derivatives the kernel works out).
    fn laws(&self, z: &[f64], t: f64) -> Vec<f64> {
        let n = self.n();
        let mut u = vec![0.0; n];
        let m = &self.motor;
        let drive = m.kind == MotorKind::Drive;
        let motor = Motor {
            transient: if drive { 0.0 } else { m.transient },
            ..m.clone()
        };
        u[0] += motor
            .torque(t, z[0], z[n], self.field_on, Some(self.sync(t)), self.slip_base())
            .0;
        let r = z[2 * n - 1] / self.load_speed;
        u[n - 1] -= self.load * r * r.abs();
        for p in &self.pulses {
            let val = p.torque(z[p.disc], z[n + p.disc]);
            for &(d, w) in &p.weights {
                u[d] += w * val;
            }
        }
        u
    }

    fn motor_law(&self) -> newton::Motor {
        let m = &self.motor;
        let drive = m.kind == MotorKind::Drive;
        let n = self.n();
        newton::Motor {
            col: 0,
            angle: 0,
            speed: n,
            sync_speed: self.sync(self.t),
            line: TWO_PI * m.line_hz,
            breakdown: m.breakdown,
            breakdown_slip: m.breakdown_slip,
            transient: if drive { 0.0 } else { m.transient },
            time_constant: m.time_constant,
            synchronous: m.kind == MotorKind::Synchronous,
            pole_pairs: m.pole_pairs as f64,
            pulsating: m.pulsating,
            field: m.field,
            field_slip: m.field_slip,
            field_on: self.field_on,
            ramp_t0: if drive { self.ramp.t0 } else { 0.0 },
            ramp_from: if drive { self.ramp.start } else { 0.0 },
            ramp_rate: if drive { self.ramp.rate } else { 0.0 },
            ramp_to: if drive { self.ramp.to } else { 0.0 },
            slip_base: self.slip_base().unwrap_or(0.0),
        }
    }

    /// The states and inputs at the step ends ts, by the kernel.
    fn steps(&mut self, applied: &Mat, ts: &[f64]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        if ts.is_empty() {
            return (vec![], vec![]);
        }
        let n = self.n();
        let mut laws = vec![Law::Quadratic {
            col: n - 1,
            i: 2 * n - 1,
            k: -self.load,
            reference: self.load_speed,
        }];
        laws.push(Law::Motor(self.motor_law()));
        laws.extend(self.pulses.iter().map(|p| {
            Law::Pulse(newton::Pulse {
                cols: p.weights.clone(),
                angle: p.disc,
                speed: n + p.disc,
                order: p.order,
                phase: 0.0,
                sine: p.sine,
                rate: p.rate,
            })
        }));
        let mut kernel = NewtonSteps::new(
            self.phi.clone(),
            self.g0.clone(),
            self.g1.clone(),
            laws,
            1e-12,
            NEWTON_ITERATIONS,
            None,
        )
        .expect("the train's laws fit its update");
        let steps = ts.len();
        let (mut zs, mut us) = (vec![0.0; steps * 2 * n], vec![0.0; steps * n]);
        kernel
            .run(
                &self.z,
                &self.u,
                applied,
                ts,
                RowsMut {
                    data: &mut zs,
                    rows: steps,
                    cols: 2 * n,
                },
                RowsMut {
                    data: &mut us,
                    rows: steps,
                    cols: n,
                },
            )
            .expect("the steps run");
        self.field_on = kernel.field_on().expect("the kernel has a motor");
        (
            zs.chunks(2 * n).map(<[f64]>::to_vec).collect(),
            us.chunks(n).map(<[f64]>::to_vec).collect(),
        )
    }
}
