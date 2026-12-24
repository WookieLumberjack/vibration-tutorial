//! Model updating's live run: the tested chain and its model side by side, both driven by one sine at a measured
//! mode's frequency, the model handled as it runs and updated a Gauss–Newton step at a time. The Python's
//! `view_models/live_updating.py`, checked against it by `tests/golden/live_updating.json`.
//!
//! **The two chains.** The structure is the chain tested; the model is the structure with errors in it
//! (`model_updating::Errors`). Both are stepped together, exactly, as one state [z_structure, z_model] by the FOH
//! update, a sine of `Drive::force` N on each one's m1, its knots the sine at each step, its phase carried from step
//! to step (`SineDrive`), so a change of frequency never jumps.
//!
//! **The drive.** At the frequency of the test mode `Drive::mode`: the structure sits on its resonance and swings a
//! quarter period behind the force; a model whose paired mode is off it swings less, and leads or lags further.
//! `phasors()` gives each mass's response at the drive, fitted by least squares over the last whole periods since the
//! last change (`at_drive`), both chains.
//!
//! What the reader does, and what each does to the run:
//!
//! - `set_model` / `set_errors`: the model changed as it runs, its masses by `change_masses`' rule; the structure
//!   runs on. Marked, and the updating starts again from the model as it is.
//! - `set_drive`: another mode driven (the phase carried on) or another force: marked.
//! - `set_test`: measured again or read at other sensors: the drive moves to the new frequency; the updating starts
//!   again.
//! - `set_updating`: other parameters or regularization: the updating starts again.
//! - `update_step()`: one Gauss–Newton step from where the updating started, applied to the model as a live change.
//! - `reset()`: back to t = 0 at rest, the model as it is.

use faer::{Mat as FMat, c64};
use vib_kernels::linalg::Mat;

use crate::Result;
use crate::chain::{ChainSystem, change_masses};
use crate::identification::lstsq_real;
use crate::live_signals::SampleBuffer;
use crate::modal::modal_analysis;
use crate::model_updating::{
    Correlation, Errors, Iteration, Kind, MIN_MAC, Parameter, Residuals, Test, correlate, gauss_newton_step,
    parameters, residual,
};
use crate::oscillator::TWO_PI;
use crate::simulator::foh_input_step;
use crate::stepping::StepClock;

pub const STEPS_PER_PERIOD: f64 = 40.0; // of the fastest mode or the drive
pub const LONGEST_STEP: f64 = 1.0 / 64.0; // s
pub const MAX_STEPS: usize = 100_000; // in one `advance`
pub const PERIODS: usize = 4; // the drive's periods `phasors` averages over
const MARK_GAP: f64 = 0.25; // s: changes closer than this share one mark (`live_run.MARK_GAP`)
const RECORD: usize = 200_000; // the record's rows (`SampleBuffer`'s capacity)

/// The sine both chains feel on m1: at the frequency of the test's mode `mode` (by frequency).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drive {
    pub mode: usize,
    pub force: f64, // N, its amplitude
}

impl Default for Drive {
    fn default() -> Self {
        Drive { mode: 0, force: 1.0 }
    }
}

/// What an *Update* press fits: the parameters' kinds, the residuals, the regularization λ.
#[derive(Clone, Debug, PartialEq)]
pub struct Updating {
    pub kinds: Vec<Kind>,
    pub residuals: Residuals,
    pub regularization: f64,
}

impl Default for Updating {
    fn default() -> Self {
        Updating {
            kinds: vec![Kind::Spring],
            residuals: Residuals::default(),
            regularization: 0.0,
        }
    }
}

/// Each mass's steady response at the drive, x = Re(X e^{iφ}), the force F sin φ: the structure's and the model's.
#[derive(Clone, Debug, PartialEq)]
pub struct Phasors {
    pub structure: Vec<c64>,
    pub model: Vec<c64>,
    pub periods: usize,
}

pub struct LiveUpdating {
    pub structure: ChainSystem,
    pub errors: Errors,
    pub test: Test,
    pub drive: Drive,
    pub updating: Updating,
    pub clock: StepClock,
    pub t: f64,
    pub dropped: f64,
    pub changed_at: f64,
    pub edits: Vec<f64>,
    pub h: f64,
    pub z: Vec<f64>,
    pub record: SampleBuffer, // the structure's x, the model's x, the force, the drive's phase
    pub start: Errors,
    pub history: Vec<Iteration>,
    phase: f64,
    knot: f64,
    pairs: Vec<(usize, usize)>,
    params: Vec<Parameter>,
    correlation: Option<Correlation>,
    update: (Mat, Vec<f64>, Vec<f64>),
}

impl LiveUpdating {
    pub fn new(
        structure: &ChainSystem,
        errors: &Errors,
        test: Test,
        drive: Drive,
        updating: Updating,
    ) -> Result<LiveUpdating> {
        let n = structure.n();
        let mut run = LiveUpdating {
            structure: structure.linear(),
            errors: errors.resized(n),
            test,
            drive,
            updating,
            clock: StepClock::default(),
            t: 0.0,
            dropped: 0.0,
            changed_at: 0.0,
            edits: Vec::new(),
            h: LONGEST_STEP,
            z: vec![0.0; 4 * n],
            record: SampleBuffer::new(2 * n + 2, RECORD),
            start: errors.resized(n),
            history: Vec::new(),
            phase: 0.0,
            knot: 0.0,
            pairs: Vec::new(),
            params: Vec::new(),
            correlation: None,
            update: (Mat::zeros(0, 0), Vec::new(), Vec::new()),
        };
        run.drive = run.fit(drive);
        run.reset()?;
        Ok(run)
    }

    fn fit(&self, drive: Drive) -> Drive {
        Drive {
            mode: drive.mode.min(self.test.modes.len().saturating_sub(1)),
            ..drive
        }
    }

    pub fn n(&self) -> usize {
        self.structure.n()
    }

    pub fn model(&self) -> Result<ChainSystem> {
        self.errors.model(&self.structure)
    }

    /// The drive's frequency (Hz): the test mode's, or the structure's slowest if the test found none.
    pub fn freq(&self) -> Result<f64> {
        match self.test.modes.get(self.drive.mode) {
            Some(m) => Ok(m.fn_hz),
            None => Ok(modal_analysis(&self.structure)?.modes[0].fn_hz()),
        }
    }

    /// The model against the test now.
    pub fn correlation(&mut self) -> Result<&Correlation> {
        if self.correlation.is_none() {
            self.correlation = Some(correlate(&self.structure, &self.errors, &self.test, MIN_MAC)?);
        }
        Ok(self.correlation.as_ref().expect("set above"))
    }

    /// The two chains' update, block diagonal, one input (the sine on each one's m1), and the step.
    fn build(&mut self) -> Result<()> {
        let n = self.n();
        let model = self.model()?;
        let (a_s, b_s) = self.structure.state_space();
        let (a_m, b_m) = model.state_space();
        let mut a = Mat::zeros(4 * n, 4 * n);
        for i in 0..2 * n {
            for j in 0..2 * n {
                a.set(i, j, a_s.at(i, j));
                a.set(2 * n + i, 2 * n + j, a_m.at(i, j));
            }
        }
        let b: Vec<f64> = (0..2 * n)
            .map(|i| b_s.at(i, 0))
            .chain((0..2 * n).map(|i| b_m.at(i, 0)))
            .collect();
        // the eigenvalues of the block diagonal are each chain's
        let biggest = [&self.structure, &model]
            .iter()
            .map(|c| modal_analysis(c).map(|r| r.complex_modes.iter().map(|m| m.eigenvalue.norm()).fold(0.0, f64::max)))
            .collect::<Result<Vec<f64>>>()?
            .into_iter()
            .fold(0.0, f64::max);
        let fastest = (biggest / TWO_PI).max(self.freq()?);
        let h = LONGEST_STEP.min(1.0 / (STEPS_PER_PERIOD * fastest));
        self.h = 2f64.powf(h.log2().floor());
        self.update = foh_input_step(&a, &b, None, self.h);
        self.correlation = None;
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

    /// Back to t = 0 at rest, the model as it is.
    pub fn reset(&mut self) -> Result<()> {
        self.t = 0.0;
        self.dropped = 0.0;
        self.clock = StepClock::default();
        self.changed_at = 0.0;
        self.edits.clear();
        self.build()?;
        self.z = vec![0.0; 4 * self.n()];
        self.phase = 0.0;
        self.knot = 0.0;
        self.record = SampleBuffer::new(2 * self.n() + 2, RECORD);
        self.restart_updating();
        Ok(())
    }

    fn restart_updating(&mut self) {
        self.start = self.errors.clone();
        self.history.clear();
        self.pairs.clear();
        self.params.clear();
    }

    /// The model's live change: its masses by `change_masses`' rule, the structure running on.
    fn change_model(&mut self, errors: &Errors) -> Result<()> {
        let n = self.n();
        let old = self.model()?;
        self.errors = errors.resized(n);
        let new = self.model()?;
        let mut z = self.z.clone();
        let rates = change_masses(old.masses(), new.masses(), &z[3 * n..]).rates;
        z[3 * n..].copy_from_slice(&rates);
        self.build()?;
        self.z = z;
        self.mark_change();
        Ok(())
    }

    pub fn set_errors(&mut self, errors: &Errors) -> Result<()> {
        if errors.resized(self.n()) != self.errors {
            self.change_model(errors)?;
            self.restart_updating();
        }
        Ok(())
    }

    /// The model as the reader holds it: its errors are its values over the structure's.
    pub fn set_model(&mut self, system: &ChainSystem) -> Result<()> {
        let s = &self.structure;
        let over = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x / y).collect::<Vec<_>>();
        let errors = Errors {
            mass: over(system.masses(), s.masses()),
            stiffness: over(system.stiffness(), s.stiffness()),
            damping: over(system.damping(), s.damping()),
        };
        self.set_errors(&errors)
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

    pub fn set_test(&mut self, test: Test) -> Result<()> {
        self.test = test;
        self.drive = self.fit(self.drive);
        self.build()?;
        self.mark_change();
        self.restart_updating();
        Ok(())
    }

    pub fn set_updating(&mut self, updating: Updating) {
        if updating != self.updating {
            self.updating = updating;
            self.restart_updating();
        }
    }

    /// One Gauss–Newton step from where the updating started, applied to the model live (None: no pairs or no
    /// parameters to fit).
    pub fn update_step(&mut self) -> Result<Option<Iteration>> {
        let u = self.updating.clone();
        if self.history.is_empty() {
            self.pairs = self.correlation()?.pairs.iter().map(|p| (p.test, p.model)).collect();
            self.params = parameters(self.n(), &u.kinds);
            if self.pairs.is_empty() || self.params.is_empty() {
                return Ok(None);
            }
            let r = residual(&self.structure, &self.start, &self.test, &self.pairs, &u.residuals)?;
            self.history.push(Iteration {
                theta: vec![0.0; self.params.len()],
                errors: self.start.clone(),
                cost: r.iter().map(|v| v * v).sum::<f64>().sqrt(),
                singular: Vec::new(),
            });
        }
        let theta = self.history.last().expect("the start").theta.clone();
        let (step, _) = gauss_newton_step(
            &self.structure,
            &self.start,
            &self.test,
            &self.params,
            &self.pairs,
            &theta,
            &u.residuals,
            u.regularization,
        )?;
        self.history.push(step.clone());
        self.change_model(&step.errors)?;
        Ok(Some(step))
    }

    /// The parameters the updating fits (empty before its first step).
    pub fn params(&self) -> &[Parameter] {
        &self.params
    }

    pub fn step_size(&self) -> f64 {
        self.h
    }

    /// Run on by `duration` (s), in at most `most` steps (past them the rest is dropped, `dropped` s): the steps
    /// taken.
    pub fn advance(&mut self, duration: f64, most: usize) -> Result<usize> {
        let steps = self.clock.steps(duration, self.h, most.min(MAX_STEPS));
        self.dropped = self.clock.dropped;
        if steps == 0 {
            return Ok(0);
        }
        let n = self.n();
        let freq = self.freq()?;
        let (phi, g0, g1) = &self.update;
        let ns = 4 * n;
        let (mut ts, mut rows) = (Vec::with_capacity(steps), Vec::with_capacity(steps * (2 * n + 2)));
        for k in 1..=steps {
            self.phase += TWO_PI * self.h * freq;
            let f = self.drive.force * self.phase.sin();
            let next: Vec<f64> = (0..ns)
                .map(|i| (0..ns).map(|j| phi.at(i, j) * self.z[j]).sum::<f64>() + g0[i] * self.knot + g1[i] * f)
                .collect();
            self.z = next;
            self.knot = f;
            ts.push(self.t + self.h * k as f64);
            rows.extend_from_slice(&self.z[..n]);
            rows.extend_from_slice(&self.z[2 * n..3 * n]);
            rows.push(f);
            rows.push(self.phase);
        }
        self.record.extend(&ts, &rows);
        self.t = *ts.last().expect("a step");
        Ok(steps)
    }

    pub fn x_structure(&self) -> &[f64] {
        &self.z[..self.n()]
    }

    pub fn x_model(&self) -> &[f64] {
        let n = self.n();
        &self.z[2 * n..3 * n]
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

    /// Each mass's response at the drive over the last whole `periods` (fewer if that's all there is since the last
    /// change, None under one), both chains.
    pub fn phasors(&self, periods: usize) -> Option<Phasors> {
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
        let y = FMat::<f64>::from_fn(keep.len(), 2 * n, |r, c| self.record.row(keep[r])[c]);
        let coef = lstsq_real(&basis, &y);
        let x: Vec<c64> = (0..2 * n).map(|c| c64::new(coef[(0, c)], -coef[(1, c)])).collect();
        Some(Phasors {
            structure: x[..n].to_vec(),
            model: x[n..].to_vec(),
            periods: whole,
        })
    }
}
