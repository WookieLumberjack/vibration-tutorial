//! The Numerical integration page's live run (`view_models/live_integration.py`): the oscillator's true motion, and
//! two schemes stepping it beside it, a step at a time, changed as they run.
//!
//! - **The true motion**, in closed form (`closed_form_with`) from the last change: exact at any instant, whatever
//!   the step, sampled finely for the trace (`sample_step`).
//! - **Two schemes' runs** (`integration::Run`), each in a slot: each steps when the clock passes its next step, so
//!   its mass jumps from one step's position to the next and holds there between. A run past `BLOWN` times the true
//!   swing has *blown up*: it stops, its time kept (`blew_at`), until a pluck, a reset or a new scheme in its slot.
//!
//! What the reader does: `set_step` (each run carries on, its next step h after its last), `set_model` (by
//! `Simulator.set_system`'s rules: x kept, a heavier mass keeps the momentum, a lighter one the speed; a stiff mode
//! added starts at the first mass's place and speed), `set_schemes` (a new scheme starts from the true motion now),
//! `set_alpha`, `set_drive` (its phase runs on), `hold` then `let_go` (a pluck), `advance`.
//!
//! `changed_at` is each slot's last change; `record` the true motion's samples (`COLUMNS`), `steps[i]` slot i's
//! steps (`STEP_COLUMNS`: x₁, x₂, and the error in x₁ against the true motion at that step).

use faer::c64;

use crate::chain::change_masses;
use crate::integration::{Exponential, Model, Run, Scheme, Sine, closed_form_with, steady};
use crate::live_mass::Record;
use crate::oscillator::TWO_PI;
use crate::stepping::MAX_STEPS;

pub const COLUMNS: [&str; 2] = ["x", "x2"];
pub const STEP_COLUMNS: [&str; 3] = ["x", "x2", "error"];
pub const ERROR: usize = 2;
pub const BLOWN: f64 = 50.0;
pub const SAMPLES_A_PERIOD: f64 = 200.0;
pub const FASTEST: f64 = 1e-4;
pub const PAIR: [Scheme; 2] = [Scheme::Central, Scheme::Average];

/// The force F sin 2πft on the first mass (N, Hz) (`Drive`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drive {
    pub force: f64,
    pub freq_hz: f64,
}

impl Default for Drive {
    fn default() -> Self {
        Self {
            force: 0.0,
            freq_hz: 2.0,
        }
    }
}

/// The first mode's period T₁ (s).
pub fn period(model: &Model) -> f64 {
    let f = model.frequencies_hz()[0];
    if f > 0.0 { 1.0 / f } else { 1.0 }
}

/// How often the true motion is sampled for the trace.
pub fn sample_step(model: &Model, drive: &Drive) -> f64 {
    let mut shortest = period(model);
    if drive.force != 0.0 && drive.freq_hz > 0.0 {
        shortest = shortest.min(1.0 / drive.freq_hz);
    }
    (shortest / SAMPLES_A_PERIOD).max(FASTEST)
}

/// The state with every mass at x, at rest.
pub fn at_rest(model: &Model, x: f64) -> Vec<f64> {
    let n = model.n();
    let mut z = vec![x; n];
    z.extend(std::iter::repeat_n(0.0, n));
    z
}

/// The true motion and two schemes' runs, live (`LiveIntegration`).
#[derive(Clone)]
pub struct LiveIntegration {
    pub model: Model,
    pub h: f64,
    pub schemes: [Scheme; 2],
    pub alpha: f64,
    pub drive: Drive,
    pub x0: f64,
    pub record: Record<2>,
    pub steps: [Record<3>; 2],
    pub runs: [Option<Run>; 2],
    pub blew_at: [Option<f64>; 2],
    pub changed_at: [f64; 2],
    pub t: f64,
    pub held: Option<f64>,
    pub edits: Vec<f64>,
    pub swing: f64,
    anchor_t: f64,
    anchor_z: Vec<f64>,
    phase: f64,
    exp: Exponential,
    zp: Vec<c64>,
}

impl Default for LiveIntegration {
    fn default() -> Self {
        Self::new(Model::default(), None, PAIR, -0.1, Drive::default(), 0.01, 200_000)
    }
}

impl LiveIntegration {
    pub fn new(
        model: Model,
        h: Option<f64>,
        schemes: [Scheme; 2],
        alpha: f64,
        drive: Drive,
        x0: f64,
        capacity: usize,
    ) -> Self {
        let mut live = Self {
            model,
            h: h.unwrap_or_else(|| period(&model) / 10.0),
            schemes,
            alpha,
            drive,
            x0,
            record: Record::new(capacity),
            steps: [Record::new(capacity), Record::new(capacity)],
            runs: [None, None],
            blew_at: [None, None],
            changed_at: [0.0, 0.0],
            t: 0.0,
            held: None,
            edits: Vec::new(),
            swing: 0.0,
            anchor_t: 0.0,
            anchor_z: Vec::new(),
            phase: 0.0,
            exp: Exponential::new(&model.state_space().0),
            zp: Vec::new(),
        };
        live.reset();
        live
    }

    /// Back to t = 0, the first mass at x₀ at rest, the records cleared; the model, step and schemes as they are.
    pub fn reset(&mut self) {
        self.t = 0.0;
        self.held = None;
        self.edits.clear();
        self.record.clear();
        for b in &mut self.steps {
            b.clear();
        }
        self.anchor(at_rest(&self.model, self.x0), 0.0);
        self.swing = self.x0.abs() + self.drive.force.abs() / self.model.stiffness.max(1e-12);
        self.start_runs(&[0, 1]);
    }

    /// The true motion carries on from state z now, the drive at `phase`; the runs' force follows.
    fn anchor(&mut self, z: Vec<f64>, phase: f64) {
        (self.anchor_t, self.anchor_z, self.phase) = (self.t, z, phase);
        self.exp = Exponential::new(&self.model.state_space().0);
        self.zp = steady(&self.model, self.drive.force, self.drive.freq_hz);
        let sine = self.sine();
        for run in self.runs.iter_mut().flatten() {
            run.force = sine;
        }
    }

    fn sine(&self) -> Sine {
        Sine {
            force: self.drive.force,
            freq_hz: self.drive.freq_hz,
            phase: self.phase,
            t0: self.anchor_t,
        }
    }

    fn phase_at(&self, t: f64) -> f64 {
        self.phase + TWO_PI * self.drive.freq_hz * (t - self.anchor_t)
    }

    /// The force on the first mass at t.
    pub fn force(&self, t: f64) -> f64 {
        self.drive.force * self.phase_at(t).sin()
    }

    /// The true motion's state [x; ẋ] at t, from the last change.
    pub fn true_state(&self, t: f64) -> Vec<f64> {
        closed_form_with(
            &self.exp,
            &self.zp,
            &self.anchor_z,
            self.drive.freq_hz,
            self.phase,
            t - self.anchor_t,
        )
    }

    /// Start the slots' runs from the true motion now.
    fn start_runs(&mut self, slots: &[usize]) {
        let z = self.true_state(self.t);
        let n = self.model.n();
        for &i in slots {
            self.runs[i] = Some(Run::new(
                self.schemes[i],
                self.model,
                &z[..n],
                &z[n..],
                self.t,
                self.sine(),
                self.alpha,
            ));
            self.blew_at[i] = None;
            self.changed_at[i] = self.t;
        }
    }

    fn changed(&mut self) {
        self.edits.push(self.t);
        self.changed_at = [self.t, self.t];
    }

    pub fn set_step(&mut self, h: f64) {
        if h == self.h || h <= 0.0 {
            return;
        }
        self.h = h;
        self.changed();
    }

    /// A live change of m, k, c or the stiff mode.
    pub fn set_model(&mut self, model: Model) {
        let old = self.model;
        if model == old {
            return;
        }
        let carried = |z: &[f64], n_old: usize| -> Vec<f64> {
            let (mut x, v) = (z[..n_old].to_vec(), &z[n_old..]);
            // both masses scale with m (the stiff one is 0.1 m): a capture keeps the momentum, a drop the speed
            let mut v = change_masses(&vec![old.mass; v.len()], &vec![model.mass; v.len()], v).rates;
            if model.n() > n_old {
                x.push(x[0]);
                v.push(v[0]);
            }
            let n = model.n();
            x.truncate(n);
            v.truncate(n);
            x.extend(v);
            x
        };
        self.catch_up();
        let states: Vec<Option<Vec<f64>>> = self
            .runs
            .iter()
            .map(|r| {
                r.as_ref().map(|run| {
                    let z: Vec<f64> = run.x().iter().copied().chain(run.v()).collect();
                    carried(&z, old.n())
                })
            })
            .collect();
        let z = carried(&self.true_state(self.t), old.n());
        let phase = self.phase_at(self.t);
        self.model = model;
        self.anchor(z, phase);
        let n = model.n();
        for (run, state) in self.runs.iter_mut().zip(states) {
            if let (Some(run), Some(state)) = (run, state) {
                run.restart(model, &state[..n], &state[n..]);
            }
        }
        self.changed();
    }

    pub fn set_schemes(&mut self, schemes: [Scheme; 2]) {
        let new: Vec<usize> = (0..2).filter(|&i| schemes[i] != self.schemes[i]).collect();
        if new.is_empty() {
            return;
        }
        self.schemes = schemes;
        for &i in &new {
            self.steps[i].clear();
        }
        self.start_runs(&new);
    }

    pub fn set_alpha(&mut self, alpha: f64) {
        if alpha == self.alpha {
            return;
        }
        self.alpha = alpha;
        for i in 0..2 {
            if let Some(run) = &mut self.runs[i]
                && run.scheme == Scheme::Hht
            {
                run.alpha = alpha;
                let (x, v, model) = (run.x().to_vec(), run.v(), run.model);
                run.restart(model, &x, &v);
                self.changed_at[i] = self.t;
            }
        }
    }

    pub fn set_drive(&mut self, drive: Drive) {
        if drive == self.drive {
            return;
        }
        self.catch_up();
        let (z, phase) = (self.true_state(self.t), self.phase_at(self.t));
        self.drive = drive;
        self.anchor(z, phase);
        self.swing = self.swing.max(drive.force.abs() / self.model.stiffness.max(1e-12));
        self.changed();
    }

    /// A hand holds the first mass still at x.
    pub fn hold(&mut self, x: f64) {
        self.held = Some(x);
        let phase = self.phase_at(self.t);
        self.anchor(at_rest(&self.model, x), phase);
        self.swing = self.swing.max(x.abs());
    }

    pub fn let_go(&mut self) {
        if self.held.is_none() {
            return;
        }
        self.held = None;
        self.start_runs(&[0, 1]);
        self.edits.push(self.t);
    }

    /// The true motion's x₁ now.
    pub fn x(&self) -> f64 {
        self.true_state(self.t)[0]
    }

    /// Slot i's masses where its last step left them (None once it has blown up).
    pub fn run_x(&self, i: usize) -> Option<&[f64]> {
        self.runs[i].as_ref().map(|r| r.x())
    }

    /// Run on by `duration` s: the true motion's samples taken, each run's steps; past `MAX_STEPS` steps of a run
    /// it runs on less far. The samples taken.
    pub fn advance(&mut self, duration: f64) -> usize {
        if self.held.is_some() || duration <= 0.0 {
            return 0;
        }
        let (t0, t1) = (self.t, self.t + duration.min(MAX_STEPS as f64 * self.h));
        let dt = sample_step(&self.model, &self.drive);
        let (first, last) = ((t0 / dt).floor() as i64 + 1, (t1 / dt + 1e-9).floor() as i64);
        let mut count = 0;
        for k in first..=last {
            let t = k as f64 * dt;
            let z = self.true_state(t);
            let x2 = if self.model.n() > 1 { z[1] } else { f64::NAN };
            self.record.push(t, [z[0], x2]);
            self.swing = self.swing.max(z[0].abs());
            count += 1;
        }
        for i in 0..2 {
            if let Some(run) = &self.runs[i] {
                let steps = ((t1 - run.t) / self.h + 1e-9).max(0.0) as usize;
                if steps > 0 {
                    self.take(i, &vec![self.h; steps]);
                }
            }
        }
        self.t = t1;
        count
    }

    /// Step each run up to now, a part of a step, so a change reaches the runs at the instant it reaches the true
    /// motion.
    fn catch_up(&mut self) {
        for i in 0..2 {
            if let Some(run) = &self.runs[i]
                && self.t - run.t > 1e-9 * self.h
            {
                let part = self.t - run.t;
                self.take(i, &[part]);
            }
        }
    }

    /// Slot i's run takes steps of these sizes, into its record; past `BLOWN` it stops.
    fn take(&mut self, i: usize, sizes: &[f64]) {
        let bound = BLOWN * self.swing.max(1e-12);
        let mut run = self.runs[i].take().expect("a run to step");
        let mut taken: Vec<(f64, [f64; 3])> = Vec::with_capacity(sizes.len());
        let mut blown = false;
        for &h in sizes {
            run.step(h);
            let x = run.x();
            let x2 = if x.len() > 1 { x[1] } else { f64::NAN };
            taken.push((run.t, [x[0], x2, f64::NAN]));
            if x[0].abs() >= bound || x[0].is_nan() {
                blown = true;
                break;
            }
        }
        if blown {
            self.blew_at[i] = Some(run.t);
        } else {
            self.runs[i] = Some(run);
        }
        for (t, mut row) in taken {
            row[ERROR] = row[0] - self.true_state(t)[0];
            self.steps[i].push(t, row);
        }
    }

    /// The index of slot i's first step after its last change.
    pub fn since_change(&self, i: usize) -> usize {
        let t0 = self.changed_at[i];
        self.steps[i].t.partition_point(|t| *t <= t0)
    }
}
