//! Variability's live run: a bladed ring (`variability::Ring`) stepped live under an engine-order force, dwelling at
//! one frequency or sweeping through its band, its blades' stiffnesses changed as it runs. The Python's
//! `view_models/live_ring.py`, checked against it by `tests/golden/live_ring.json`.
//!
//! **The ring and the drive.** The force on blade j is `Drive::force` cos(φ + 2πEj/N) N, E the engine order: the same
//! on every blade, a wave traveling round the ring. It enters as two inputs, F cos φ and F sin φ, so the update is
//! the exact FOH one, its knots the force at each step. The phase φ is carried from step to step, so neither a change
//! of frequency nor a sweep ever jumps. The step is a power of two, at least `STEPS_PER_PERIOD` a period of the
//! fastest mode or the drive.
//!
//! **Dwelling and sweeping.** `Drive::sweep` (Hz/s) > 0 carries the frequency up to `Drive::to` and holds it there:
//! the drive's own change as it runs, not marked. `amplitudes()` is each blade's complex amplitude at the drive,
//! fitted over the last whole periods since the last change (`PERIODS` at most), by least squares against the
//! drive's recorded phase: it settles onto `variability::forced` as the start's free vibration dies away. `peaks`
//! is each blade's largest |x| since the last change.
//!
//! What the reader does, and what each does to the run:
//!
//! - `set_ring` / `set_blade`: a blade's stiffness (a grip), the coupling, a pattern rolled: the masses don't change,
//!   so every blade keeps its place and its speed. Marked.
//! - `set_drive`: another frequency (the phase carried on), engine order, force or sweep: marked.
//! - `reset()`: back to t = 0 at rest, the ring as it is.

use faer::{Mat as FMat, Side, c64};
use vib_kernels::linalg::Mat;

use crate::Result;
use crate::identification::lstsq_real;
use crate::live_signals::SampleBuffer;
use crate::oscillator::TWO_PI;
use crate::simulator::foh_input_step;
use crate::stepping::StepClock;
use crate::variability::Ring;

pub const STEPS_PER_PERIOD: f64 = 40.0; // of the fastest mode or the drive
pub const LONGEST_STEP: f64 = 1.0 / 64.0; // s
pub const MAX_STEPS: usize = 100_000; // in one `advance`
pub const PERIODS: usize = 4; // the drive's periods `amplitudes` fits over
const MARK_GAP: f64 = 0.25; // s: changes closer than this share one mark (`live_run.MARK_GAP`)
const RECORD: usize = 200_000; // the record's rows (`SampleBuffer`'s capacity)

/// The engine-order force: `force` N on every blade at `freq` Hz, its phase stepping 2π`engine_order`/N blade to
/// blade; `sweep` Hz/s carries `freq` up to `to` Hz (0: it dwells).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drive {
    pub engine_order: i64,
    pub freq: f64,
    pub force: f64,
    pub sweep: f64,
    pub to: f64,
}

impl Default for Drive {
    fn default() -> Self {
        Drive {
            engine_order: 3,
            freq: 16.0,
            force: 1.0,
            sweep: 0.0,
            to: 0.0,
        }
    }
}

pub struct LiveRing {
    pub ring: Ring,
    pub deltas: Vec<f64>,
    pub drive: Drive,
    pub clock: StepClock,
    pub t: f64,
    pub dropped: f64,
    pub changed_at: f64,
    pub edits: Vec<f64>,
    pub h: f64,
    pub z: Vec<f64>,
    pub peaks: Vec<f64>,
    pub record: SampleBuffer, // every blade's x, the drive's phase
    phase: f64,
    knot: [f64; 2],                                        // the inputs at the last step
    update: (Mat, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), // Φ, the cos input's G0, G1, the sin input's
}

impl LiveRing {
    pub fn new(ring: Ring, drive: Drive, deltas: Option<&[f64]>) -> Result<LiveRing> {
        let deltas = pattern(&ring, deltas)?;
        let n = ring.blades;
        let mut run = LiveRing {
            ring,
            deltas,
            drive: fit(drive),
            clock: StepClock::default(),
            t: 0.0,
            dropped: 0.0,
            changed_at: 0.0,
            edits: Vec::new(),
            h: LONGEST_STEP,
            z: vec![0.0; 2 * n],
            peaks: vec![0.0; n],
            record: SampleBuffer::new(n + 1, RECORD),
            phase: 0.0,
            knot: [0.0; 2],
            update: (Mat::zeros(0, 0), Vec::new(), Vec::new(), Vec::new(), Vec::new()),
        };
        run.reset();
        Ok(run)
    }

    pub fn n(&self) -> usize {
        self.ring.blades
    }

    /// Each blade's spring to the disk, N/m.
    pub fn stiffnesses(&self) -> Vec<f64> {
        self.deltas.iter().map(|d| self.ring.stiffness * (1.0 + d)).collect()
    }

    fn theta(&self, j: usize) -> f64 {
        TWO_PI * self.drive.engine_order as f64 * j as f64 / self.n() as f64
    }

    /// The ring's update, the two inputs (F cos φ, F sin φ), and the step.
    fn build(&mut self) {
        let n = self.n();
        let (m, c, k) = self.ring.matrices(&self.deltas);
        let mass = m.at(0, 0); // M = mI
        let mut a = Mat::zeros(2 * n, 2 * n);
        for i in 0..n {
            a.set(i, n + i, 1.0);
            for j in 0..n {
                a.set(n + i, j, -k.at(i, j) / mass);
                a.set(n + i, n + j, -c.at(i, j) / mass);
            }
        }
        // cos(φ + θ_j) = cos φ cos θ_j − sin φ sin θ_j
        let mut cos_in = vec![0.0; 2 * n];
        let mut sin_in = vec![0.0; 2 * n];
        for j in 0..n {
            cos_in[n + j] = self.theta(j).cos() / mass;
            sin_in[n + j] = -self.theta(j).sin() / mass;
        }
        // |λ| of a lightly damped mode is its ω_n: the largest is √(λ_max(K)/m)
        let sym = FMat::<f64>::from_fn(n, n, |i, j| k.at(i, j));
        let top = sym
            .self_adjoint_eigen(Side::Lower)
            .map(|e| (0..n).fold(0.0f64, |a, i| a.max(e.S()[i])))
            .unwrap_or(0.0);
        let fastest = ((top / mass).max(0.0).sqrt() / TWO_PI)
            .max(self.drive.to)
            .max(self.drive.freq);
        let h = LONGEST_STEP.min(1.0 / (STEPS_PER_PERIOD * fastest));
        self.h = 2f64.powf(h.log2().floor());
        let (phi, g0c, g1c) = foh_input_step(&a, &cos_in, None, self.h);
        let (_, g0s, g1s) = foh_input_step(&a, &sin_in, None, self.h);
        self.update = (phi, g0c, g1c, g0s, g1s);
    }

    /// A change's mark now (a drag's run of changes, each within MARK_GAP of the last, is one mark); the peaks start
    /// again.
    fn mark_change(&mut self) {
        self.changed_at = self.t.max(self.changed_at);
        match self.edits.last_mut() {
            Some(last) if self.t - *last < MARK_GAP => *last = self.t,
            _ => self.edits.push(self.t),
        }
        self.peaks = vec![0.0; self.n()];
    }

    /// Back to t = 0 at rest, the ring as it is.
    pub fn reset(&mut self) {
        let n = self.n();
        self.t = 0.0;
        self.dropped = 0.0;
        self.clock = StepClock::default();
        self.changed_at = 0.0;
        self.edits.clear();
        self.build();
        self.z = vec![0.0; 2 * n];
        self.phase = 0.0;
        self.knot = [0.0; 2];
        self.peaks = vec![0.0; n];
        self.record = SampleBuffer::new(n + 1, RECORD);
    }

    /// Another coupling or pattern as it runs (the blades' masses the same: each keeps its place and speed).
    pub fn set_ring(&mut self, ring: Ring, deltas: Option<&[f64]>) -> Result<()> {
        if ring.blades != self.n() || ring.mass != self.ring.mass {
            return Err("another number of blades, or another blade, is a new run".into());
        }
        let d = pattern(&ring, Some(deltas.unwrap_or(&self.deltas)))?;
        if ring == self.ring && d == self.deltas {
            return Ok(());
        }
        self.ring = ring;
        self.deltas = d;
        self.build();
        self.mark_change();
        Ok(())
    }

    /// Blade j's stiffness factor − 1 (a grip).
    pub fn set_blade(&mut self, j: usize, delta: f64) -> Result<()> {
        let mut d = self.deltas.clone();
        let n = self.n();
        d[j % n] = delta;
        self.set_ring(self.ring, Some(&d))
    }

    pub fn set_drive(&mut self, drive: Drive) {
        let drive = fit(drive);
        if drive != self.drive {
            self.drive = drive;
            self.build();
            self.mark_change();
        }
    }

    pub fn step_size(&self) -> f64 {
        self.h
    }

    /// Run on by `duration` (s), in at most `most` steps (past them the rest is dropped, `dropped` s): the steps
    /// taken.
    pub fn advance(&mut self, duration: f64, most: usize) -> usize {
        let steps = self.clock.steps(duration, self.h, most.min(MAX_STEPS));
        self.dropped = self.clock.dropped;
        if steps == 0 {
            return 0;
        }
        let n = self.n();
        let ns = 2 * n;
        let (phi, g0c, g1c, g0s, g1s) = &self.update;
        let (mut ts, mut rows) = (Vec::with_capacity(steps), Vec::with_capacity(steps * (n + 1)));
        // φ₀ + 2πh·Σf, as the Python's `SineDrive.run` sums it
        let (base, mut cum) = (self.phase, 0.0);
        let mut freq = self.drive.freq;
        for k in 1..=steps {
            freq = if self.drive.sweep <= 0.0 {
                self.drive.freq
            } else {
                (self.drive.freq + self.drive.sweep * self.h * k as f64).min(self.drive.to)
            };
            cum += freq;
            self.phase = base + TWO_PI * self.h * cum;
            let u = [self.drive.force * self.phase.cos(), self.drive.force * self.phase.sin()];
            let next: Vec<f64> = (0..ns)
                .map(|i| {
                    (0..ns).map(|j| phi.at(i, j) * self.z[j]).sum::<f64>()
                        + g0c[i] * self.knot[0]
                        + g0s[i] * self.knot[1]
                        + g1c[i] * u[0]
                        + g1s[i] * u[1]
                })
                .collect();
            self.z = next;
            self.knot = u;
            for (p, x) in self.peaks.iter_mut().zip(&self.z[..n]) {
                *p = p.max(x.abs());
            }
            ts.push(self.t + self.h * k as f64);
            rows.extend_from_slice(&self.z[..n]);
            rows.push(self.phase);
        }
        self.record.extend(&ts, &rows);
        self.t = *ts.last().expect("a step");
        if self.drive.sweep > 0.0 {
            self.drive.freq = freq; // the sweep's own change: not marked
        }
        steps
    }

    pub fn x(&self) -> &[f64] {
        &self.z[..self.n()]
    }

    /// Each blade's force now, N.
    pub fn forces(&self) -> Vec<f64> {
        if self.t <= 0.0 {
            return vec![0.0; self.n()];
        }
        (0..self.n())
            .map(|j| self.drive.force * (self.phase + self.theta(j)).cos())
            .collect()
    }

    /// The drive's phase now (rad, unwrapped).
    pub fn phase(&self) -> f64 {
        self.phase
    }

    /// The record's rows after the last change (not at it).
    pub fn since_change(&self) -> usize {
        self.record.t.partition_point(|t| *t <= self.changed_at)
    }

    /// The drive's whole periods since the last change (its phase the record's last column).
    pub fn drive_periods(&self) -> usize {
        let from = self.since_change();
        let len = self.record.len();
        if len < from + 2 {
            return 0;
        }
        let last = self.record.columns - 1;
        ((self.record.row(len - 1)[last] - self.record.row(from)[last]) / TWO_PI) as usize
    }

    /// Every blade's complex amplitude at the drive, x_j = Re(X_j e^{iφ}), fitted over the last whole `periods`
    /// (fewer if that's all there is since the last change; None under one), m.
    pub fn amplitudes(&self, periods: usize) -> Option<Vec<c64>> {
        let whole = periods.min(self.drive_periods());
        if whole < 1 {
            return None;
        }
        let n = self.n();
        let from = self.since_change();
        let len = self.record.len();
        let last = self.record.columns - 1;
        let end = self.record.row(len - 1)[last];
        let keep: Vec<usize> = (from..len)
            .filter(|&i| self.record.row(i)[last] > end - whole as f64 * TWO_PI)
            .collect();
        let basis = FMat::<f64>::from_fn(keep.len(), 3, |r, c| {
            let p = self.record.row(keep[r])[last];
            [p.cos(), p.sin(), 1.0][c]
        });
        let y = FMat::<f64>::from_fn(keep.len(), n, |r, c| self.record.row(keep[r])[c]);
        let coef = lstsq_real(&basis, &y);
        Some((0..n).map(|c| c64::new(coef[(0, c)], -coef[(1, c)])).collect())
    }
}

fn pattern(ring: &Ring, deltas: Option<&[f64]>) -> Result<Vec<f64>> {
    let d = deltas.map_or_else(|| ring.deltas(), <[f64]>::to_vec);
    if d.len() != ring.blades {
        return Err("a pattern has a factor a blade".into());
    }
    if d.iter().any(|x| *x <= -1.0) {
        return Err("a blade's spring must stay stiffer than nothing".into());
    }
    Ok(d)
}

fn fit(drive: Drive) -> Drive {
    Drive {
        freq: drive.freq.max(1e-3),
        sweep: drive.sweep.max(0.0),
        to: drive.to.max(drive.freq),
        ..drive
    }
}
