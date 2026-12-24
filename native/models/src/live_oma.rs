//! Operational modal analysis's live run, mirroring `view_models/live_oma.py`: the chain shaken by forces nobody
//! measures, accelerometers on the masses the reader picks, the responses' cross-spectral matrix averaged block by
//! block as it runs.
//!
//! It builds on the Virtual modal test's run: the same sample rate (`live_modal_test::sample_rate`), the same
//! accelerometers and their anti-alias filters, a filter a channel; but no force channel.
//!
//! The ambient forces: independent random forces on every mass, or on one (`Ambient::at`), each a white signal at the
//! sample rate, linear between its samples (`noise::Knots`, `Ambient::level` N RMS), so the FOH update is exact;
//! low-passed (`Colour::LowPass`), each through a second-order Butterworth carried as two states beside the chain's
//! (`noise::driven_chain`). A machine running (`Ambient::machine_hz` > 0) adds a sine of `machine_force` N on m1.
//!
//! What's measured: each accelerometer reads its mass's acceleration, through its own 8-pole anti-alias filter,
//! sampled at f_s. The record starts once the chain has settled from rest (`measurement::settle_time`) and runs for
//! `Ambient::duration` s. Each sample is kept noise-free with its own unit noise, so the sensor noise and the block can
//! change without recording again (`set_processing`). Every half-overlapping Hann block the record holds is added to
//! the cross-spectral matrix as it comes in (`spectra`, `oma::WelchSums`).
//!
//! The live changes (`set_system`, `set_ambient`, `set_processing`, `restart`, `reset`) keep the Python's rules (its
//! module docstring). The draws (the forces' knots and the sensors' noise) come through `OmaDraws`: the app's own
//! generator (`OwnDraws`), or in the tests a replay of the Python's.
//!
//! Working on it: `tests/live_oma.rs` (golden-checked against `tests/golden/live_oma.json`, the Python's run with its
//! draws replayed: the record, the spectra, the clock and the books through live changes).

use std::collections::HashMap;

use vib_kernels::linalg::{Mat, expm_foh};

use crate::Result;
use crate::chain::{ChainSystem, change_masses};
use crate::live_modal_test::{MIN_STEPS, sample_rate};
use crate::live_signals::SampleBuffer;
use crate::measurement::settle_time;
use crate::modal::{ModalResult, modal_analysis};
use crate::noise::{Knots, Normal, Shaping, butterworth, driven_chain, knot_psd};
use crate::oma::{Colour, Spectra, TWO_PI, WelchSums};
use crate::practice::Rng;
use crate::signals::{FILTER_POLES, FILTER_RATIO, anti_alias};
use crate::simulator::foh_input_step;
use crate::stepping::StepClock;

use faer::linalg::solvers::Solve;
use faer::{Mat as FMat, c64};

pub const MAX_STEPS: usize = 200_000; // in one `advance`
pub const OVERLAP: f64 = 0.5; // Welch's blocks
pub const BLOCKS: [usize; 5] = [512, 1024, 2048, 4096, 8192];
pub const MAX_RECORD: f64 = 20_000.0; // s
const RECORD: usize = 200_000; // the record's rows (`SampleBuffer`'s capacity)
const MARK_GAP: f64 = 0.25; // s: changes closer than this (a grip's drag) share one mark (`live_run.MARK_GAP`)

/// What shakes the chain and what's measured: a change records again.
#[derive(Clone, Debug, PartialEq)]
pub struct Ambient {
    pub at: Option<usize>, // the mass the random forces act on; None: every mass
    pub colour: Colour,
    pub corner_hz: f64,      // a low-pass's corner
    pub level: f64,          // N RMS, each random force's
    pub machine_hz: f64,     // a machine running: a sine on m1 (0: none)
    pub machine_force: f64,  // N, its amplitude
    pub sensors: Vec<usize>, // the masses with an accelerometer; empty: every mass
    pub duration: f64,       // s, the record's length
}

impl Default for Ambient {
    fn default() -> Self {
        Self {
            at: None,
            colour: Colour::White,
            corner_hz: 5.0,
            level: 1.0,
            machine_hz: 0.0,
            machine_force: 1.0,
            sensors: vec![],
            duration: 3600.0,
        }
    }
}

/// How the record is read: a change only reprocesses it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OmaProcessing {
    pub block: usize, // samples, Welch's
    pub noise: f64,   // each sensor's noise, a share of its channel's RMS
}

impl Default for OmaProcessing {
    fn default() -> Self {
        Self {
            block: 4096,
            noise: 0.02,
        }
    }
}

/// Where the run's draws come from: the forces' knots (one stream from a reset, seeded by the seed) and each
/// record's sensor noise (keyed by the seed and the marks so far), as the Python's `default_rng(seed)` and
/// `default_rng([seed, marks])`.
pub trait OmaDraws: Send {
    fn knots(&mut self, seed: u64) -> Box<dyn Normal>;
    fn noise(&mut self, seed: u64, marks: usize) -> Box<dyn Normal>;
}

/// The app's own draws (`practice::Rng`).
pub struct OwnDraws;

impl OmaDraws for OwnDraws {
    fn knots(&mut self, seed: u64) -> Box<dyn Normal> {
        Box::new(Rng::new(seed))
    }

    fn noise(&mut self, seed: u64, marks: usize) -> Box<dyn Normal> {
        Box::new(Rng::new(seed ^ (marks as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)))
    }
}

type Update = (Mat, Mat, Mat); // (Φ, G₀, G₁): z₁ = Φ z₀ + G₀ u₀ + G₁ u₁

/// The run (see the module).
pub struct LiveOma {
    pub system: ChainSystem,
    pub ambient: Ambient,
    pub processing: OmaProcessing,
    pub seed: u64,
    draws: Box<dyn OmaDraws>,
    clock: StepClock,
    pub edits: Vec<f64>,
    pub records: usize, // the records begun: what's worked out from one is stale once this moves on
    pub t: f64,
    pub dropped: f64,
    pub changed_at: f64,
    step: i64,
    pub result: ModalResult,
    pub fs: f64,
    pub per: usize,
    pub h: f64,
    a: Mat,
    b: Mat,
    force_rows: Mat, // each mass's ambient force from [state, inputs]
    acc_rows: Mat,   // each mass's acceleration from [state, inputs]
    filter: (Mat, Vec<f64>, Vec<f64>),
    filter_key: (u64, u64),
    c_f: Vec<f64>,
    cache: HashMap<(Vec<u64>, u64), Update>,
    pub z: Vec<f64>,
    pub accel: Vec<f64>,
    pub forces: Vec<f64>,     // each mass's ambient force now (N)
    pub record: SampleBuffer, // each mass's ambient force, x, then a
    noise: Knots,
    knots: Vec<f64>, // the inputs at the step now
    zf: Vec<Vec<f64>>,
    last: Vec<f64>,
    start: i64,           // the record's first sample index
    pub y: Vec<Vec<f64>>, // the record, noise-free: (samples, sensors)
    pub unit_noise: Vec<Vec<f64>>,
    noise_rng: Box<dyn Normal>,
    running: Option<(OmaProcessing, WelchSums)>,
}

impl LiveOma {
    pub fn new(system: &ChainSystem, ambient: Ambient, processing: OmaProcessing, seed: u64) -> Result<Self> {
        Self::with_draws(system, ambient, processing, seed, Box::new(OwnDraws))
    }

    pub fn with_draws(
        system: &ChainSystem,
        ambient: Ambient,
        processing: OmaProcessing,
        seed: u64,
        mut draws: Box<dyn OmaDraws>,
    ) -> Result<Self> {
        let system = linear(system)?;
        let ambient = fit(&ambient, system.n());
        let knots = draws.knots(seed);
        let noise_rng = draws.noise(seed, 0);
        let mut run = Self {
            result: modal_analysis(&system)?,
            system,
            ambient,
            processing,
            seed,
            draws,
            clock: StepClock::default(),
            edits: vec![],
            records: 0,
            t: 0.0,
            dropped: 0.0,
            changed_at: 0.0,
            step: 0,
            fs: 1.0,
            per: MIN_STEPS,
            h: 1.0,
            a: Mat::zeros(0, 0),
            b: Mat::zeros(0, 0),
            force_rows: Mat::zeros(0, 0),
            acc_rows: Mat::zeros(0, 0),
            filter: (Mat::zeros(0, 0), vec![], vec![]),
            filter_key: (0, 0),
            c_f: vec![],
            cache: HashMap::new(),
            z: vec![],
            accel: vec![],
            forces: vec![],
            record: SampleBuffer::new(1, RECORD),
            noise: Knots::new(0, 0.0, knots, 1),
            knots: vec![],
            zf: vec![],
            last: vec![],
            start: 0,
            y: vec![],
            unit_noise: vec![],
            noise_rng,
            running: None,
        };
        run.reset()?;
        Ok(run)
    }

    // ------------------------------------------------------------- the model
    pub fn n(&self) -> usize {
        self.system.n()
    }

    /// The masses with an accelerometer.
    pub fn sensors(&self) -> Vec<usize> {
        if self.ambient.sensors.is_empty() {
            (0..self.n()).collect()
        } else {
            self.ambient.sensors.clone()
        }
    }

    /// The masses the random forces act on.
    pub fn forced(&self) -> Vec<usize> {
        match self.ambient.at {
            None => (0..self.n()).collect(),
            Some(at) => vec![at],
        }
    }

    /// The random forces' streams.
    pub fn streams(&self) -> usize {
        self.forced().len()
    }

    /// The forces' filter: a second-order Butterworth low-pass at the corner, or none (white).
    pub fn shaping(&self) -> Option<Shaping> {
        (self.ambient.colour == Colour::LowPass)
            .then(|| butterworth(2, self.ambient.corner_hz, 0.0).expect("a corner above 0"))
    }

    /// The sample rate, the step, the chain's update with the forces' filters, and the accelerometers' rows. The
    /// state is the chain's x and v, then each low-passed force's two filter states; the inputs are the random
    /// streams, then the machine's sine on m1.
    fn build(&mut self) -> Result<()> {
        self.result = modal_analysis(&self.system)?;
        self.fs = sample_rate(&self.result);
        self.per = MIN_STEPS; // no blow to resolve
        self.h = 1.0 / (self.per as f64 * self.fs);
        let n = self.n();
        let forced = self.forced();
        let k = forced.len();
        let targets: Vec<i64> = forced.iter().map(|&m| m as i64).collect();
        let shaping = self.shaping();
        let chain = driven_chain(&self.system, &targets, shaping.as_ref(), &[0], false);
        let size = chain.a.rows;
        let mut force = Mat::zeros(n, size + k + 1);
        for (j, &mass) in forced.iter().enumerate() {
            for c in 0..size + k + 1 {
                force.set(mass, c, force.at(mass, c) + chain.stream_rows.at(j, c));
            }
        }
        force.set(0, size + k, force.at(0, size + k) + 1.0);
        let mut acc = Mat::zeros(n, size + k + 1);
        for i in 0..n {
            for c in 0..size {
                acc.set(i, c, chain.a.at(n + i, c));
            }
            for c in 0..k + 1 {
                acc.set(i, size + c, chain.b.at(n + i, c));
            }
        }
        self.a = chain.a;
        self.b = chain.b;
        self.force_rows = force;
        self.acc_rows = acc;
        let key = (self.fs.to_bits(), self.h.to_bits());
        if self.filter_key != key || self.c_f.is_empty() {
            let (fa, fb, fc) = anti_alias(self.fs, FILTER_POLES, FILTER_RATIO);
            self.filter = foh_input_step(&fa, &fb, None, self.h);
            self.c_f = fc;
            self.filter_key = key;
        }
        Ok(())
    }

    fn chain_update(&mut self) -> Update {
        let key = (
            self.a.data.iter().chain(&self.b.data).map(|v| v.to_bits()).collect(),
            self.h.to_bits(),
        );
        if !self.cache.contains_key(&key) {
            if self.cache.len() > 8 {
                self.cache.clear();
            }
            let (phi, g1, g2) = expm_foh(&self.a, &self.b, self.h);
            let g0 = g1.combine(1.0, &g2, -1.0);
            self.cache.insert(key.clone(), (phi, g0, g2));
        }
        self.cache[&key].clone()
    }

    // ------------------------------------------------------------- the reader's
    fn mark(&mut self) {
        match self.edits.last_mut() {
            Some(last) if self.t - *last < MARK_GAP => *last = self.t,
            _ => self.edits.push(self.t),
        }
    }

    fn mark_change(&mut self) {
        self.changed_at = self.changed_at.max(self.t);
        self.mark();
    }

    fn filters_reset(&mut self) {
        let channels = self.sensors().len();
        self.zf = vec![vec![0.0; FILTER_POLES]; channels];
        self.last = vec![0.0; channels];
    }

    /// Back to t = 0 at rest, nothing recorded.
    pub fn reset(&mut self) -> Result<()> {
        self.t = 0.0;
        self.dropped = 0.0;
        self.clock.reset();
        self.changed_at = 0.0;
        self.edits.clear();
        let rng = self.draws.knots(self.seed);
        self.step = 0;
        self.build()?;
        let n = self.n();
        self.z = vec![0.0; self.a.rows];
        self.accel = vec![0.0; n];
        self.forces = vec![0.0; n];
        self.record = SampleBuffer::new(3 * n, RECORD);
        self.noise = Knots::new(self.streams(), self.ambient.level, rng, self.per);
        self.knots = vec![0.0; self.b.cols];
        self.filters_reset();
        self.restart_from(settle_time(&self.result));
        Ok(())
    }

    /// Record from `wait` s on (from the next sample): nothing kept yet; the chain and the filters run on.
    fn restart_from(&mut self, wait: f64) {
        self.records += 1;
        self.start = self.step.div_euclid(self.per as i64) + 1 + (wait * self.fs).ceil() as i64;
        self.y.clear();
        self.unit_noise.clear();
        self.noise_rng = self.draws.noise(self.seed, self.edits.len());
        self.running = None;
    }

    /// Record again from now, the chain as it is.
    pub fn restart(&mut self) {
        self.mark_change();
        self.restart_from(0.0);
    }

    /// The random streams drawn afresh from the step now (another number of them, or another sample rate).
    fn renoise(&mut self) {
        let rng = std::mem::replace(&mut self.noise.rng, Box::new(Rng::new(0)));
        self.noise = Knots::new(self.streams(), self.ambient.level, rng, self.per);
        self.noise.step = self.step;
    }

    /// m, k, c changed as it runs (a heavier mass keeps its momentum); the record starts again, marked. Another
    /// number of masses is another chain: `reset`. Friction is left out: OMA needs the chain linear.
    pub fn set_system(&mut self, system: &ChainSystem) -> Result<()> {
        let system = linear(system)?;
        if system.same_as(&self.system) {
            return Ok(());
        }
        if system.n() != self.n() {
            self.ambient = fit(&self.ambient, system.n());
            self.system = system;
            return self.reset();
        }
        let n = self.n();
        let mut z = self.z.clone();
        let rates = change_masses(self.system.masses(), system.masses(), &z[n..2 * n]).rates;
        z[n..2 * n].copy_from_slice(&rates);
        let fs = self.fs;
        self.system = system;
        self.build()?;
        self.z = z;
        if self.fs != fs {
            self.filters_reset();
            self.renoise();
        }
        self.mark_change();
        self.restart_from(0.0);
        Ok(())
    }

    /// Other forces, sensors or record length: the record starts again, marked (a longer record only goes on).
    pub fn set_ambient(&mut self, ambient: &Ambient) -> Result<()> {
        let ambient = fit(ambient, self.n());
        if ambient == self.ambient {
            return Ok(());
        }
        let longer = Ambient {
            duration: self.ambient.duration,
            ..ambient.clone()
        } == self.ambient;
        let old = (self.forced(), self.ambient.colour, self.sensors());
        self.ambient = ambient;
        if longer {
            let wanted = self.wanted();
            if self.y.len() > wanted {
                self.y.truncate(wanted);
                self.unit_noise.truncate(wanted);
                self.running = None;
            }
            return Ok(());
        }
        let z = self.z.clone();
        self.build()?;
        if (self.forced(), self.ambient.colour, self.sensors()) != old {
            // the state's filters or the channels changed
            let n = self.n();
            let mut fresh = vec![0.0; self.a.rows];
            fresh[..2 * n].copy_from_slice(&z[..2 * n]);
            self.z = fresh;
            self.renoise();
            self.knots = vec![0.0; self.b.cols];
            self.filters_reset();
        }
        self.mark_change();
        self.restart_from(0.0);
        Ok(())
    }

    /// The noise or the block: the blocks are added again; nothing restarts.
    pub fn set_processing(&mut self, processing: OmaProcessing) {
        if processing != self.processing {
            self.processing = processing;
            self.running = None;
        }
    }

    // ------------------------------------------------------------- running
    pub fn step_size(&self) -> f64 {
        self.h
    }

    /// The record's samples, all told.
    pub fn wanted(&self) -> usize {
        (self.ambient.duration * self.fs).round_ties_even() as usize
    }

    pub fn done(&self) -> bool {
        self.y.len() >= self.wanted()
    }

    /// How much of the record is in (0 … 1).
    pub fn filled(&self) -> f64 {
        (self.y.len() as f64 / self.wanted() as f64).min(1.0)
    }

    /// Seconds still to wait before the record starts (0 once it has).
    pub fn settling(&self) -> f64 {
        ((self.start as f64 - self.step as f64 / self.per as f64) / self.fs).max(0.0)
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
        let streams = self.streams();
        let inputs = self.b.cols;
        let size = self.a.rows;
        self.noise.rms = self.ambient.level;
        let knots = self.noise.next(steps);
        let (machine_hz, machine_force) = (self.ambient.machine_hz, self.ambient.machine_force);
        let k0 = self.step;
        let times: Vec<f64> = (1..=steps).map(|i| self.t + i as f64 * self.h).collect();
        let u: Vec<Vec<f64>> = (0..steps)
            .map(|i| {
                let mut row = vec![0.0; inputs];
                row[..streams].copy_from_slice(&knots[i]);
                if machine_hz > 0.0 {
                    row[inputs - 1] = machine_force * (TWO_PI * machine_hz * times[i]).sin();
                }
                row
            })
            .collect();
        let (phi, g0, g1) = self.chain_update();
        let mut z = self.z.clone();
        let mut zs = Vec::with_capacity(steps);
        let mut u0 = self.knots.clone();
        for u1 in &u {
            let mut next = vec![0.0; size];
            g0.mul_add(&u0, &mut next);
            g1.mul_add(u1, &mut next);
            phi.mul_add(&z, &mut next);
            z = next;
            zs.push(z.clone());
            u0 = u1.clone();
        }
        let rows_of = |m: &Mat, z: &[f64], u: &[f64]| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    let row = m.row(i);
                    row[..size].iter().zip(z).map(|(a, b)| a * b).sum::<f64>()
                        + row[size..].iter().zip(u).map(|(a, b)| a * b).sum::<f64>()
                })
                .collect()
        };
        let accel: Vec<Vec<f64>> = zs.iter().zip(&u).map(|(z, u)| rows_of(&self.acc_rows, z, u)).collect();
        let forces: Vec<Vec<f64>> = zs
            .iter()
            .zip(&u)
            .map(|(z, u)| rows_of(&self.force_rows, z, u))
            .collect();
        let sensors = self.sensors();
        // each channel through its filter
        let (fphi, fg0, fg1) = &self.filter;
        let mut measured = vec![vec![0.0; sensors.len()]; steps];
        let mut next = vec![0.0; FILTER_POLES];
        for (c, &s) in sensors.iter().enumerate() {
            let mut zf = self.zf[c].clone();
            let mut v0 = self.last[c];
            for k in 0..steps {
                let v1 = accel[k][s];
                for (r, v) in next.iter_mut().enumerate() {
                    *v = fg0[r] * v0 + fg1[r] * v1;
                }
                fphi.mul_add(&zf, &mut next);
                std::mem::swap(&mut zf, &mut next);
                measured[k][c] = self.c_f.iter().zip(&zf).map(|(a, b)| a * b).sum();
                v0 = v1;
            }
            self.zf[c] = zf;
        }
        let mut rows = Vec::with_capacity(steps * 3 * n);
        let mut index = vec![];
        let mut taken = vec![];
        for k in 0..steps {
            rows.extend_from_slice(&forces[k]);
            rows.extend_from_slice(&zs[k][..n]);
            rows.extend_from_slice(&accel[k]);
            let kk = k0 + 1 + k as i64;
            if kk.rem_euclid(self.per as i64) == 0 {
                index.push(kk.div_euclid(self.per as i64));
                taken.push(measured[k].clone());
            }
        }
        self.record.extend(&times, &rows);
        if !index.is_empty() {
            self.take(&index, taken);
        }
        self.z = zs.last().expect("a step").clone();
        self.knots = u.last().expect("a step").clone();
        self.last = sensors.iter().map(|&s| accel[steps - 1][s]).collect();
        self.accel = accel.last().expect("a step").clone();
        self.forces = forces.last().expect("a step").clone();
        self.step += steps as i64;
        self.t = times[steps - 1];
        steps
    }

    /// New samples: those from the record's start, up to its length, kept with their unit noise.
    fn take(&mut self, index: &[i64], samples: Vec<Vec<f64>>) {
        let room = self.wanted().saturating_sub(self.y.len());
        let keep: Vec<Vec<f64>> = index
            .iter()
            .zip(samples)
            .filter(|(i, _)| **i >= self.start)
            .map(|(_, s)| s)
            .take(room)
            .collect();
        for row in keep {
            let noise = (0..row.len()).map(|_| self.noise_rng.normal()).collect();
            self.y.push(row);
            self.unit_noise.push(noise);
        }
    }

    // ------------------------------------------------------------- what's drawn
    /// The record so far with its sensor noise, `OmaProcessing::noise` × each channel's RMS: (samples, sensors).
    pub fn measured(&self) -> Vec<Vec<f64>> {
        if self.y.is_empty() {
            return vec![];
        }
        let channels = self.y[0].len();
        let rms: Vec<f64> = (0..channels)
            .map(|c| (self.y.iter().map(|r| r[c] * r[c]).sum::<f64>() / self.y.len() as f64).sqrt())
            .collect();
        let level = self.processing.noise;
        self.y
            .iter()
            .zip(&self.unit_noise)
            .map(|(row, unit)| {
                row.iter()
                    .zip(unit)
                    .zip(&rms)
                    .map(|((y, e), r)| y + level * r * e)
                    .collect()
            })
            .collect()
    }

    /// The responses' cross-spectral matrix from the blocks in so far (Welch's, live); None before the first.
    pub fn spectra(&mut self) -> Option<Spectra> {
        let p = self.processing;
        if self.running.as_ref().is_none_or(|(q, _)| *q != p) {
            self.running = Some((p, WelchSums::new(p.block, self.sensors().len(), OVERLAP)));
        }
        let due = {
            let sums = &self.running.as_ref().expect("made above").1;
            sums.next_start + sums.block <= self.y.len()
        };
        if due {
            let measured = self.measured();
            self.running.as_mut().expect("made above").1.add(&measured);
        }
        self.running.as_ref().expect("made above").1.spectra(self.fs)
    }

    /// The blocks the whole record will hold.
    pub fn blocks_wanted(&self) -> usize {
        let block = self.processing.block;
        let hop = ((block as f64 * (1.0 - OVERLAP)).round_ties_even() as usize).max(1);
        match self.wanted().checked_sub(block) {
            Some(rest) => rest / hop + 1,
            None => 0,
        }
    }

    /// Each mode's lines across its half-power width, 2ζf_n/Δf (the Virtual modal test's rule: four or more).
    pub fn lines_across(&self) -> Vec<f64> {
        let df = self.fs / self.processing.block as f64;
        self.result
            .modes
            .iter()
            .map(|m| 2.0 * m.zeta_modal * m.fn_hz() / df)
            .collect()
    }

    /// The exact cross-spectral matrix of the accelerations at the sensors (noise and filters left out), H S Hᴴ with
    /// S each force's one-sided PSD (white knots linear between samples; low-passed, times the filter's |L|²): per
    /// frequency, sensors × sensors row-major.
    pub fn truth(&self, freqs: &[f64]) -> Vec<Vec<c64>> {
        let n = self.n();
        let hs = 1.0 / self.fs;
        let (a, b) = self.system.state_space();
        let shaping = self.shaping();
        let rows = self.sensors();
        let forced = self.forced();
        freqs
            .iter()
            .map(|&f| {
                let mut s = knot_psd(f, self.ambient.level, hs);
                if let Some(sh) = &shaping {
                    s *= sh.gain(f);
                }
                let w = TWO_PI * f;
                let m = FMat::<c64>::from_fn(2 * n, 2 * n, |i, j| {
                    let d = if i == j { c64::new(0.0, w) } else { c64::new(0.0, 0.0) };
                    d - c64::new(a.at(i, j), 0.0)
                });
                let rhs = FMat::<c64>::from_fn(2 * n, forced.len(), |i, j| c64::new(b.at(i, forced[j]), 0.0));
                let x = m.partial_piv_lu().solve(&rhs);
                let h: Vec<Vec<c64>> = rows
                    .iter()
                    .map(|&r| {
                        (0..forced.len())
                            .map(|j| {
                                (0..2 * n).map(|q| x[(q, j)] * a.at(n + r, q)).sum::<c64>()
                                    + c64::new(b.at(n + r, forced[j]), 0.0)
                            })
                            .collect()
                    })
                    .collect();
                let mut out = vec![c64::new(0.0, 0.0); rows.len() * rows.len()];
                for p in 0..rows.len() {
                    for q in 0..rows.len() {
                        let v: c64 = (0..forced.len()).map(|j| h[p][j] * h[q][j].conj()).sum();
                        out[p * rows.len() + q] = v * s;
                    }
                }
                out
            })
            .collect()
    }
}

/// The chain without its friction: OMA needs it linear.
fn linear(system: &ChainSystem) -> Result<ChainSystem> {
    ChainSystem::new(
        system.masses().to_vec(),
        system.stiffness().to_vec(),
        system.damping().to_vec(),
        vec![0.0; system.n()],
        1.0,
    )
}

/// The forces and sensors on a chain of n masses.
pub fn fit(ambient: &Ambient, n: usize) -> Ambient {
    let mut sensors: Vec<usize> = ambient.sensors.iter().copied().filter(|&s| s < n).collect();
    sensors.sort();
    sensors.dedup();
    Ambient {
        at: ambient.at.map(|a| a.min(n - 1)),
        sensors,
        duration: ambient.duration.clamp(1.0, MAX_RECORD),
        ..ambient.clone()
    }
}
