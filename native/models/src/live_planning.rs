//! Test planning's live run: the chain stepped live under a sine on one mass, its operational deflection shape (ODS)
//! built from the response as it runs, period by period, at the sensors placed on it. The Python's
//! `view_models/live_planning.py`, checked against it by `tests/golden/live_planning.json`.
//!
//! **The chain and the drive.** The course's chain, stepped exactly by the FOH update, a sine of `Drive::force` N at
//! `Drive::freq` Hz on mass `Drive::mass` (0-based), its knots the sine at each step, its phase carried from step to
//! step, so a change of frequency never jumps. The step is a power of two, at least `STEPS_PER_PERIOD` a period of
//! the fastest mode or the drive.
//!
//! **The ODS, built live.** `ods()` gives each mass's complex amplitude at the drive, x = Re(X e^{iφ}), fitted by
//! least squares over the last whole periods since the last change (`PERIODS` at most): straight after a change it
//! holds the transient too, and it settles onto H(Ω)F (`test_planning::ods`) as the transient dies away.
//! `measured()` is what a test records of it: each sensor's amplitude over the reference sensor's, T_j = X_j / X_ref.
//!
//! What the reader does, and what each does to the run:
//!
//! - `set_system`: m, k, c changed as it runs, the masses by `change_masses`' rule (momentum kept), the stretch kept.
//!   Marked: the ODS starts again from it.
//! - `set_drive`: another frequency (the phase carried on), another mass driven or another force: marked.
//! - `set_sensors` / `set_reference`: where the test reads; the chain runs on, unmarked, and `measured()` reads the
//!   new places straight away.
//! - `reset()`: back to t = 0 at rest, the chain as it is.

use faer::{Mat as FMat, c64};
use vib_kernels::linalg::Mat;

use crate::Result;
use crate::chain::{ChainSystem, change_masses};
use crate::identification::lstsq_real;
use crate::live_signals::SampleBuffer;
use crate::modal::modal_analysis;
use crate::oscillator::TWO_PI;
use crate::simulator::foh_input_step;
use crate::stepping::StepClock;

pub const STEPS_PER_PERIOD: f64 = 40.0; // of the fastest mode or the drive
pub const LONGEST_STEP: f64 = 1.0 / 64.0; // s
pub const MAX_STEPS: usize = 100_000; // in one `advance`
pub const PERIODS: usize = 4; // the drive's periods `ods` fits over
const MARK_GAP: f64 = 0.25; // s: changes closer than this share one mark (`live_run.MARK_GAP`)
const RECORD: usize = 200_000; // the record's rows (`SampleBuffer`'s capacity)

/// The sine the chain feels: `force` N at `freq` Hz on mass `mass` (0-based).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drive {
    pub mass: usize,
    pub freq: f64,
    pub force: f64,
}

impl Default for Drive {
    fn default() -> Self {
        Drive {
            mass: 0,
            freq: 1.0,
            force: 1.0,
        }
    }
}

pub struct LivePlanning {
    pub system: ChainSystem,
    pub drive: Drive,
    pub sensors: Vec<bool>,
    pub reference: usize,
    pub clock: StepClock,
    pub t: f64,
    pub dropped: f64,
    pub changed_at: f64,
    pub edits: Vec<f64>,
    pub h: f64,
    pub z: Vec<f64>,
    pub record: SampleBuffer, // every mass's x, the force, the drive's phase
    phase: f64,
    knot: f64,
    update: (Mat, Vec<f64>, Vec<f64>),
}

impl LivePlanning {
    pub fn new(system: &ChainSystem, drive: Drive, sensors: Option<&[bool]>, reference: usize) -> Result<LivePlanning> {
        let n = system.n();
        let mut run = LivePlanning {
            system: system.linear(),
            drive,
            sensors: vec![true; n],
            reference: 0,
            clock: StepClock::default(),
            t: 0.0,
            dropped: 0.0,
            changed_at: 0.0,
            edits: Vec::new(),
            h: LONGEST_STEP,
            z: vec![0.0; 2 * n],
            record: SampleBuffer::new(n + 2, RECORD),
            phase: 0.0,
            knot: 0.0,
            update: (Mat::zeros(0, 0), Vec::new(), Vec::new()),
        };
        run.drive = run.fit(drive);
        run.sensors = run.mask(sensors);
        run.reference = run.clamp(reference);
        run.reset()?;
        Ok(run)
    }

    pub fn n(&self) -> usize {
        self.system.n()
    }

    fn clamp(&self, i: usize) -> usize {
        i.min(self.n() - 1)
    }

    fn fit(&self, drive: Drive) -> Drive {
        Drive {
            mass: drive.mass.min(self.n() - 1),
            freq: drive.freq.max(1e-3),
            ..drive
        }
    }

    fn mask(&self, sensors: Option<&[bool]>) -> Vec<bool> {
        let n = self.n();
        match sensors {
            None => vec![true; n],
            Some(s) => (0..n).map(|i| s.get(i).copied().unwrap_or(false)).collect(),
        }
    }

    /// The chain's update, one input (the sine on the driven mass), and the step.
    fn build(&mut self) -> Result<()> {
        let (a, b) = self.system.state_space();
        let col: Vec<f64> = (0..a.rows).map(|i| b.at(i, self.drive.mass)).collect();
        let biggest = modal_analysis(&self.system)?
            .complex_modes
            .iter()
            .map(|m| m.eigenvalue.norm())
            .fold(0.0, f64::max);
        let fastest = (biggest / TWO_PI).max(self.drive.freq);
        let h = LONGEST_STEP.min(1.0 / (STEPS_PER_PERIOD * fastest));
        self.h = 2f64.powf(h.log2().floor());
        self.update = foh_input_step(&a, &col, None, self.h);
        Ok(())
    }

    /// A change's mark now: a drag's run of changes, each within MARK_GAP of the last, is one mark.
    fn mark_change(&mut self) {
        self.changed_at = self.t.max(self.changed_at);
        match self.edits.last_mut() {
            Some(last) if self.t - *last < MARK_GAP => *last = self.t,
            _ => self.edits.push(self.t),
        }
    }

    /// Back to t = 0 at rest, the chain as it is.
    pub fn reset(&mut self) -> Result<()> {
        self.t = 0.0;
        self.dropped = 0.0;
        self.clock = StepClock::default();
        self.changed_at = 0.0;
        self.edits.clear();
        self.build()?;
        self.z = vec![0.0; 2 * self.n()];
        self.phase = 0.0;
        self.knot = 0.0;
        self.record = SampleBuffer::new(self.n() + 2, RECORD);
        Ok(())
    }

    /// The chain changed as it runs: its masses by `change_masses`' rule (momentum kept), the stretch kept.
    pub fn set_system(&mut self, system: &ChainSystem) -> Result<()> {
        if system.n() != self.n() {
            return Err("another size of chain is a new run".into());
        }
        let s = &self.system;
        if system.masses() == s.masses() && system.stiffness() == s.stiffness() && system.damping() == s.damping() {
            return Ok(());
        }
        let n = self.n();
        let mut z = self.z.clone();
        let rates = change_masses(s.masses(), system.masses(), &z[n..]).rates;
        z[n..].copy_from_slice(&rates);
        self.system = system.linear();
        self.build()?;
        self.z = z;
        self.mark_change();
        Ok(())
    }

    pub fn set_drive(&mut self, drive: Drive) -> Result<()> {
        let drive = self.fit(drive);
        if drive != self.drive {
            self.drive = drive;
            self.build()?;
            self.mark_change();
        }
        Ok(())
    }

    pub fn set_sensors(&mut self, sensors: &[bool]) {
        self.sensors = self.mask(Some(sensors));
    }

    pub fn set_reference(&mut self, i: usize) {
        self.reference = self.clamp(i);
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
        let (phi, g0, g1) = &self.update;
        let (mut ts, mut rows) = (Vec::with_capacity(steps), Vec::with_capacity(steps * (n + 2)));
        // φ₀ + 2πh·Σf, as the Python's `SineDrive.run` sums it: a fit's window cut on the phase (`ods`) falls on the
        // same sample when a whole number of periods is a whole number of steps
        let (base, mut cum) = (self.phase, 0.0);
        for k in 1..=steps {
            cum += self.drive.freq;
            self.phase = base + TWO_PI * self.h * cum;
            let f = self.drive.force * self.phase.sin();
            let next: Vec<f64> = (0..ns)
                .map(|i| (0..ns).map(|j| phi.at(i, j) * self.z[j]).sum::<f64>() + g0[i] * self.knot + g1[i] * f)
                .collect();
            self.z = next;
            self.knot = f;
            ts.push(self.t + self.h * k as f64);
            rows.extend_from_slice(&self.z[..n]);
            rows.push(f);
            rows.push(self.phase);
        }
        self.record.extend(&ts, &rows);
        self.t = *ts.last().expect("a step");
        steps
    }

    pub fn x(&self) -> &[f64] {
        &self.z[..self.n()]
    }

    pub fn force(&self) -> f64 {
        self.knot
    }

    /// The record's rows after the last change (not at it).
    fn since_change(&self) -> usize {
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

    /// Every mass's complex amplitude at the drive, x = Re(X e^{iφ}) for the force F sin φ, fitted over the last whole
    /// `periods` (fewer if that's all there is since the last change; None under one), m.
    pub fn ods(&self, periods: usize) -> Option<Vec<c64>> {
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

    /// The ODS as a test records it: each sensor's amplitude over the reference's, T_j = X_j / X_ref (NaN where no
    /// sensor is; None before a whole period or with the reference at rest).
    pub fn measured(&self, periods: usize) -> Option<Vec<c64>> {
        let x = self.ods(periods)?;
        let r = x[self.reference];
        if r.norm() == 0.0 {
            return None;
        }
        Some(
            x.iter()
                .zip(&self.sensors)
                .map(|(v, on)| if *on { v / r } else { c64::new(f64::NAN, 0.0) }) // NumPy's nan + 0j
                .collect(),
        )
    }
}
