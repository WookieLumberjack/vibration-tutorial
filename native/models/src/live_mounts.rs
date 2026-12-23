//! The box on its mounts live: `view_models/live_mounts.py`, which this mirrors (its docstring has the rules).
//! Rigid body on mounts' body, stepped as it runs and changed as it runs.
//!
//! The run steps `rigid_mounts::live_system` exactly by first-order hold (the load linear between samples: 40
//! steps a period of the fastest mode and 100 a turn of the load), z = (q, q'), driven by the disc the box
//! carries (`Drive`). The disc's spin couples pitch and yaw, so the system depends on the speed: steady, it is
//! discretized once a speed; while the speed ramps, again every `RAMP_STEP` of the speed. What the reader does:
//! `set_layout` (a live change by `rigid_mounts::carry`'s rules), `set_drive`, `set_speed` (at once or a ramp),
//! `hold` then `let_go`, `release` (from a mode's shape), and `advance`. `edits` keeps the changes' marks.

use std::collections::HashMap;

use vib_kernels::linalg::{Mat, expm_foh};

use crate::Result;
use crate::live_mass::Record;
use crate::rigid_mounts::{
    DOF, Drive, Excitation, Layout, LiveSystem, TWO_PI, carry, corner_motion, live_system, load_in_time, spinning_modes,
};
use crate::stepping::{StepClock, Stepper};

pub use crate::live_isolation::by_speed;

pub const STEPS_PER_PERIOD: f64 = 40.0; // a period of the fastest mode
pub const STEPS_PER_TURN: f64 = 100.0; // a turn of the load
pub const MAX_STEP: f64 = 1.0 / 256.0; // s: the longest step, with nothing fast
pub const MAX_STEPS: usize = 50_000; // in one advance
pub const RAMP_STEP: f64 = 0.01; // a ramp's system is held for at most this fraction of the speed's change (or 1 rad/s)
pub const MOUNTS: usize = 4;
pub const CAPACITY: usize = 200_000;
pub const MARK_GAP: f64 = 0.25; // s: changes closer than this share one mark
pub const N_COLUMNS: usize = 13;

/// The record's columns: x, y, z, roll, pitch, yaw, mount1–4, floor, speed, phase.
pub const COLUMNS: [&str; N_COLUMNS] = [
    "x", "y", "z", "roll", "pitch", "yaw", "mount1", "mount2", "mount3", "mount4", "floor", "speed", "phase",
];

/// The index of the record's column `name`.
pub fn col(name: &str) -> usize {
    COLUMNS
        .iter()
        .position(|c| *c == name)
        .unwrap_or_else(|| panic!("no column {name}"))
}

const _: () = assert!(DOF.len() == 6);

/// The FOH update over one step: z₁ = Φ z₀ + Γ₀ u₀ + Γ₁ u₁.
#[derive(Clone)]
struct Foh {
    phi: Mat,
    g0: Mat,
    g1: Mat,
}

/// A speed's key in the caches: the speed's bits, or 0 when the spin doesn't matter.
type Key = u64;

#[derive(Clone)]
pub struct LiveMounts {
    pub layout: Layout,
    pub drive: Drive,
    pub edits: Vec<f64>,
    pub changed_at: f64,
    pub record: Record<N_COLUMNS>,
    pub clock: StepClock,
    pub t: f64,
    pub z: Vec<f64>,
    pub phase: f64,
    pub omega: f64,
    pub target: f64,
    pub rate: f64, // rad/s² toward the target (0: there)
    pub held: bool,
    systems: HashMap<Key, (LiveSystem, f64)>, // each speed's system and its fastest mode (Hz)
    steps: HashMap<(u64, Key), Foh>,
}

/// The largest |λ| of A over 2π (Hz).
fn fastest_hz(a: &Mat) -> f64 {
    let n = a.rows;
    let m = faer::Mat::<f64>::from_fn(n, n, |i, j| a.at(i, j));
    let lam = m.eigenvalues().expect("the mounts' eigenvalues");
    lam.iter().map(|l| l.norm()).fold(0.0, f64::max) / TWO_PI
}

impl LiveMounts {
    pub fn new(layout: Layout, drive: Drive, capacity: usize) -> Self {
        let mut live = Self {
            layout,
            drive,
            edits: Vec::new(),
            changed_at: 0.0,
            record: Record::new(capacity),
            clock: StepClock::default(),
            t: 0.0,
            z: vec![0.0; 12],
            phase: 0.0,
            omega: 0.0,
            target: 0.0,
            rate: 0.0,
            held: false,
            systems: HashMap::new(),
            steps: HashMap::new(),
        };
        live.reset();
        live
    }

    // ------------------------------------------------------------- the state

    /// Back to t = 0, at rest, the disc's angle at zero and its speed the drive's own.
    pub fn reset(&mut self) {
        self.t = 0.0;
        self.z = vec![0.0; 12];
        self.phase = 0.0;
        self.omega = TWO_PI * self.drive.rpm / 60.0;
        self.target = self.omega;
        self.rate = 0.0;
        self.held = false;
        self.record.t.clear();
        self.record.rows.clear();
        self.changed_at = 0.0;
        self.edits.clear();
        self.clock.reset();
        self.forget();
    }

    fn forget(&mut self) {
        self.systems.clear();
        self.steps.clear();
    }

    pub fn q(&self) -> &[f64] {
        &self.z[..6]
    }

    pub fn rpm(&self) -> f64 {
        60.0 * self.omega / TWO_PI
    }

    pub fn ramping(&self) -> bool {
        self.rate > 0.0 && self.omega != self.target
    }

    /// Whether the disc's spin enters the motion (its inertia isn't zero).
    pub fn spins(&self) -> bool {
        self.drive.spin_inertia != 0.0
    }

    fn key(&self, omega: f64) -> Key {
        if self.spins() { omega.to_bits() } else { 0 }
    }

    fn system_entry(&mut self, omega: f64) -> &(LiveSystem, f64) {
        let key = self.key(omega);
        if !self.systems.contains_key(&key) {
            if self.systems.len() > 64 {
                self.systems.clear();
            }
            let s = live_system(&self.layout, &self.drive, 60.0 * omega / TWO_PI);
            let fastest = fastest_hz(&s.a);
            self.systems.insert(key, (s, fastest));
        }
        &self.systems[&key]
    }

    /// The state space at the speed `omega` (rad/s), kept for each speed met.
    pub fn system(&mut self, omega: Option<f64>) -> LiveSystem {
        let w = omega.unwrap_or(self.omega);
        self.system_entry(w).0.clone()
    }

    fn accel(&self) -> f64 {
        if self.ramping() {
            self.rate.copysign(self.target - self.omega)
        } else {
            0.0
        }
    }

    /// Q now (6).
    pub fn load(&self) -> [f64; 6] {
        load_in_time(&self.drive, self.omega, self.phase, self.accel())
    }

    /// Each mount's force on the floor now (N).
    pub fn mount_forces(&self) -> [[f64; 3]; MOUNTS] {
        let s = live_system(&self.layout, &self.drive, self.rpm());
        let mut f = vec![0.0; 3 * MOUNTS];
        s.d.mul_add(&self.z, &mut f);
        std::array::from_fn(|m| [f[3 * m], f[3 * m + 1], f[3 * m + 2]])
    }

    /// A change's mark now: a drag's run of changes, each within MARK_GAP of the last, is one mark.
    fn mark(&mut self) {
        match self.edits.last_mut() {
            Some(last) if self.t - *last < MARK_GAP => *last = self.t,
            _ => self.edits.push(self.t),
        }
    }

    // ------------------------------------------------------------- what the reader does

    /// A live change of the box or its mounts.
    pub fn set_layout(&mut self, layout: Layout) {
        if layout == self.layout {
            return;
        }
        if !self.held {
            self.z = carry(&self.layout, &layout, &self.z);
        }
        self.layout = layout;
        self.forget();
        self.mark();
    }

    /// A change of the load or the disc; the speed stays `set_speed`'s.
    pub fn set_drive(&mut self, drive: Drive) {
        let drive = Drive {
            rpm: self.drive.rpm,
            ..drive
        };
        if drive == self.drive {
            return;
        }
        self.drive = drive;
        self.forget();
        self.mark();
    }

    /// To `rpm` at once (`seconds` 0) or at a steady rate over `seconds`.
    pub fn set_speed(&mut self, rpm: f64, seconds: f64) {
        let target = TWO_PI * rpm.max(0.0) / 60.0;
        self.target = target;
        self.drive.rpm = rpm.max(0.0);
        if seconds <= 0.0 || target == self.omega {
            (self.omega, self.rate) = (target, 0.0);
        } else {
            self.rate = (target - self.omega).abs() / seconds;
        }
        self.mark();
    }

    /// A hand holds the box still at q (6); the clock stops.
    pub fn hold(&mut self, q: &[f64]) {
        self.held = true;
        self.z = q.iter().copied().chain([0.0; 6]).collect();
    }

    pub fn let_go(&mut self) {
        if !self.held {
            return;
        }
        self.held = false;
        self.mark();
    }

    /// Let go from mode `mode`'s shape at the present speed, its farthest corner `size` (m) from rest.
    pub fn release(&mut self, mode: usize, size: f64) -> Result<()> {
        let state: Vec<f64> = spinning_modes(&self.layout, &self.drive, self.rpm())?.states[mode]
            .iter()
            .map(|x| x.re)
            .collect();
        let reach = corner_motion(&self.layout.body, &state[..6]);
        let scale = if reach > 0.0 { size / reach } else { 0.0 };
        self.z = state.iter().map(|x| x * scale).collect();
        self.held = false;
        self.mark();
        Ok(())
    }

    // ------------------------------------------------------------- stepping

    /// STEPS_PER_PERIOD a period of the fastest mode and STEPS_PER_TURN a turn of the load (the faster of the speed
    /// now and where it's going), at most MAX_STEP, rounded down to a power of two.
    pub fn step_size(&mut self) -> f64 {
        let fastest = self.system_entry(self.omega).1;
        let order = match self.drive.kind {
            Excitation::Torque => f64::from(self.drive.order),
            Excitation::Unbalance => 1.0,
        };
        let turns = order * self.omega.max(self.target) / TWO_PI;
        let h = MAX_STEP.min(1.0 / (STEPS_PER_PERIOD * fastest).max(STEPS_PER_TURN * turns).max(1e-9));
        2f64.powf(h.log2().floor())
    }

    fn stepper(&mut self, h: f64, omega: f64) -> Foh {
        let key = (h.to_bits(), self.key(omega));
        if let Some(f) = self.steps.get(&key) {
            return f.clone();
        }
        let s = self.system(Some(omega));
        let (phi, g1, g2) = expm_foh(&s.a, &s.b, h);
        let foh = Foh {
            phi,
            g0: g1.combine(1.0, &g2, -1.0),
            g1: g2,
        };
        if self.steps.len() > 8 {
            self.steps.clear();
        }
        self.steps.insert(key, foh.clone());
        foh
    }

    /// The speed, the disc's angle and the speed's rate of change at `tau` s from now.
    fn run_at(&self, tau: f64) -> (f64, f64, f64) {
        let (w0, phi0) = (self.omega, self.phase);
        if !self.ramping() {
            return (w0, phi0 + w0 * tau, 0.0);
        }
        let a = self.accel();
        let until = (self.target - w0).abs() / self.rate;
        let ramp = tau.min(until);
        let omega = if tau >= until { self.target } else { w0 + a * ramp };
        let phase = phi0 + w0 * tau + a * (0.5 * ramp * ramp + ramp * (tau - ramp));
        (omega, phase, if tau < until { a } else { 0.0 })
    }

    /// The stretches of the samples stepped with one system: all of them unless the spin matters and the speed
    /// changes, then pieces over which it changes at most RAMP_STEP of itself (or 1 rad/s).
    fn pieces(&self, omega: &[f64]) -> Vec<(usize, usize)> {
        let n = omega.len();
        if !self.spins() || (omega[0] == omega[n - 1] && omega[n - 1] == self.omega) {
            return vec![(0, n)];
        }
        let mut out = Vec::new();
        let mut lo = 0;
        while lo < n {
            let width = (RAMP_STEP * omega[lo].abs()).max(1.0);
            // numpy's searchsorted over |ω − ω_lo| (not sorted in general: its bisection, mirrored)
            let rest: Vec<f64> = omega[lo + 1..].iter().map(|w| (w - omega[lo]).abs()).collect();
            let hi = lo + 1 + search_right(&rest, width);
            out.push((lo, hi));
            lo = hi;
        }
        out
    }

    /// Step on by about `duration` s (nothing while held): the number of samples recorded.
    pub fn advance(&mut self, duration: f64) -> usize {
        if self.held {
            return 0;
        }
        let h = self.step_size();
        let n = self.clock.steps(duration, h, MAX_STEPS);
        if n == 0 {
            return 0;
        }
        let runs: Vec<(f64, f64, f64)> = (1..=n).map(|i| self.run_at(h * i as f64)).collect();
        let omega: Vec<f64> = runs.iter().map(|r| r.0).collect();
        let loads: Vec<[f64; 6]> = runs
            .iter()
            .map(|(w, p, a)| load_in_time(&self.drive, *w, *p, *a))
            .collect();
        let mut before = self.load();
        let pieces = self.pieces(&omega);
        let single = pieces.len() == 1;
        let mut zs: Vec<[f64; 12]> = Vec::with_capacity(n);
        let mut z = self.z.clone();
        let mut next = vec![0.0; 12];
        for (lo, hi) in pieces {
            let at = if single { self.omega } else { omega[(lo + hi - 1) / 2] };
            let foh = self.stepper(h, at);
            for u in &loads[lo..hi] {
                next.fill(0.0);
                foh.phi.mul_add(&z, &mut next);
                foh.g0.mul_add(&before, &mut next);
                foh.g1.mul_add(u, &mut next);
                std::mem::swap(&mut z, &mut next);
                before = *u;
                zs.push(std::array::from_fn(|i| z[i]));
            }
        }
        self.z = z;
        let (w, p, _) = runs[n - 1];
        (self.omega, self.phase) = (w, p);
        let t0 = self.t;
        self.t = t0 + h * n as f64;
        if !self.ramping() {
            self.rate = 0.0;
        }
        let d = self.system(None).d; // the mounts' D doesn't depend on the speed
        let mut f = vec![0.0; 3 * MOUNTS];
        for (i, zi) in zs.iter().enumerate() {
            f.fill(0.0);
            d.mul_add(zi, &mut f);
            let mut row = [0.0; N_COLUMNS];
            row[..6].copy_from_slice(&zi[..6]);
            let mut sum = [0.0; 3];
            for m in 0..MOUNTS {
                let fm = &f[3 * m..3 * m + 3];
                row[6 + m] = fm.iter().map(|x| x * x).sum::<f64>().sqrt();
                for k in 0..3 {
                    sum[k] += fm[k];
                }
            }
            row[10] = sum.iter().map(|x| x * x).sum::<f64>().sqrt();
            row[11] = runs[i].0 / TWO_PI;
            row[12] = runs[i].1;
            self.record.push(t0 + h * (i + 1) as f64, row);
        }
        n
    }
}

/// numpy's `searchsorted(a, v, side="right")`: its bisection, for any `a`.
fn search_right(a: &[f64], v: f64) -> usize {
    let (mut lo, mut hi) = (0, a.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        if v < a[mid] {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

impl Stepper for LiveMounts {
    fn t(&self) -> f64 {
        self.t
    }

    fn advance(&mut self, duration: f64) -> usize {
        LiveMounts::advance(self, duration)
    }
}
