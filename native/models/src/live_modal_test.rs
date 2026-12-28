//! The Virtual modal test's live run: the chain struck by a hammer or driven by a shaker at one mass, accelerometers
//! on the masses the reader picks, the FRF averaged block by block as it runs. The Python's
//! `view_models/live_modal_test.py`, checked against it by `tests/golden/live_modal_test.json` (its draws replayed).
//!
//! **The chain.** Stepped by the exact first-order-hold update with the force as its input, linear between steps;
//! with friction on any mass by `Simulator::drive`, stick–slip and all. The step is a whole fraction of the sampling
//! interval (`steps_a_sample`), so the samples fall on steps. An accelerometer reads a = (f − C v − K x)/m on its
//! mass's row, exact at every step.
//!
//! **The force.** A hammer's blow is a half-sine of `Measurement::blow` N over `Measurement::tip` s; with
//! `Measurement::auto` the hammer strikes again once the block is full and the last blow's ring has died away. A
//! shaker's force is a random signal at the sample rate, linear between its samples (RMS `Measurement::shaker`): on
//! all the time (`Exciter::Random`), or for the first `Measurement::burst` of each block (`Exciter::Burst`).
//!
//! **What's measured.** Every channel (the force, and each accelerometer) goes through its own 8-pole Butterworth at
//! f_s/2.56 (`signals::anti_alias`), stepped by the FOH update on the channel as stepped, and is sampled at f_s
//! (`sample_rate`). The Python steps the channels' filters as one block-diagonal system; this steps each channel's
//! the same way on its own, which is the same update to rounding. The blocks are cut from the samples: a hammer's
//! from `PRETRIGGER` samples before each blow (a second blow inside a block rejects it, `rejected`); continuous
//! random's half overlapping, once the chain has settled; burst random's back to back. Each block is kept
//! noise-free with its own unit noise, so `processing` can change without measuring again: `estimate()` averages
//! the kept blocks' spectra under it (H1 or H2, and the coherence).
//!
//! **The draws.** The shaker's signal and each block's unit noise come from `Draws`: by default the app's generator
//! (`practice::Rng`), the shaker's from the seed and each block's from the seed, the block and the blocks rejected
//! before it, as the Python's NumPy streams are keyed. The golden test replays the Python's (`set_draws`).

use std::collections::BTreeMap;

use faer::c64;
use vib_kernels::linalg::Mat;

use crate::Result;
use crate::chain::{ChainSystem, change_masses};
use crate::forcing::{ForceController, ForceSettings};
use crate::live_signals::SampleBuffer;
use crate::measurement::{
    Estimate, Estimator, MeasurementSettings, PRETRIGGER, Processing, Response, add_noise, block_windows, settle_time,
    transfer,
};
use crate::memo::Memo;
use crate::modal::{ModalResult, modal_analysis};
use crate::oscillator::TWO_PI;
use crate::practice::Rng;
use crate::rotor_waterfall::fft;
use crate::signals::{FILTER_POLES, FILTER_RATIO, anti_alias};
use crate::simulator::{Simulator, foh_input_step};
use crate::stepping::StepClock;

pub const MIN_STEPS: usize = 7; // steps a sample: 16 a period of the filters' corner, f_s/2.56
pub const STEPS_A_BLOW: f64 = 8.0; // steps across a hammer's blow, at least
pub const CLEARANCE: f64 = 1.25; // the band f_s/2.56 over the chain's highest mode
pub const MAX_STEPS: usize = 200_000; // in one `advance`
pub const OVERLAP: f64 = 0.5; // continuous random's blocks
pub const BLOCKS: [usize; 6] = [256, 512, 1024, 2048, 4096, 8192];
const MARK_GAP: f64 = 0.25; // s: changes closer than this share one mark (`live_run.MARK_GAP`)
const RECORD: usize = 200_000; // the record's rows (`SampleBuffer`'s capacity)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exciter {
    Hammer,
    Random,
    Burst,
}

impl Exciter {
    pub const ALL: [Exciter; 3] = [Exciter::Hammer, Exciter::Random, Exciter::Burst];

    pub fn name(self) -> &'static str {
        match self {
            Exciter::Hammer => "Impact hammer",
            Exciter::Random => "Shaker, random",
            Exciter::Burst => "Shaker, burst random",
        }
    }

    /// By the Python's enum name ("HAMMER", "RANDOM", "BURST").
    pub fn from_name(name: &str) -> Option<Exciter> {
        match name {
            "HAMMER" => Some(Exciter::Hammer),
            "RANDOM" => Some(Exciter::Random),
            "BURST" => Some(Exciter::Burst),
            _ => None,
        }
    }
}

/// What's measured, and how: a change starts the blocks again.
#[derive(Clone, Debug, PartialEq)]
pub struct Measurement {
    pub exciter: Exciter,
    pub at: usize,           // the mass struck or shaken
    pub sensors: Vec<usize>, // the masses with an accelerometer; empty: every mass
    pub tip: f64,            // s: a blow's length
    pub blow: f64,           // N: a blow's peak
    pub shaker: f64,         // N RMS
    pub burst: f64,          // of a block, the shaker on
    pub auto: bool,          // the hammer strikes again once the block is full and the ring has died away
    pub block: usize,        // samples
    pub averages: usize,
}

impl Default for Measurement {
    fn default() -> Self {
        Self {
            exciter: Exciter::Hammer,
            at: 0,
            sensors: vec![],
            tip: 0.05,
            blow: 100.0,
            shaker: 10.0,
            burst: 0.5,
            auto: true,
            block: 2048,
            averages: 5,
        }
    }
}

/// f_s (Hz): the band f_s/2.56 clears the highest mode by `CLEARANCE`, rounded up to two figures.
pub fn sample_rate(result: &ModalResult) -> f64 {
    let top = result
        .complex_modes
        .iter()
        .filter(|m| m.is_oscillatory())
        .map(|m| m.fn_hz())
        .fold(f64::NEG_INFINITY, f64::max);
    let top = if top.is_finite() { top } else { 1.0 };
    let need = CLEARANCE * top * FILTER_RATIO;
    let scale = 10f64.powf(need.log10().floor() - 1.0);
    (need / scale - 1e-9).ceil() * scale
}

/// Steps a sampling interval: `MIN_STEPS`, and `STEPS_A_BLOW` across a blow.
pub fn steps_a_sample(fs: f64, test: &Measurement) -> usize {
    MIN_STEPS.max((STEPS_A_BLOW / (test.tip * fs) - 1e-9).ceil() as usize)
}

/// The run's random draws: the shaker's signal, and each block's unit noise.
pub trait Draws: Send {
    /// The stream the shaker draws from, begun at a reset (seeded by `seed`).
    fn start(&mut self, seed: u64);
    /// The shaker's next normal draw.
    fn shaker(&mut self) -> f64;
    /// A block's unit noise: `len` for the force, then `len` rows of `cols` for the sensors, from the stream keyed
    /// by the seed, the block's number and the blocks rejected so far.
    fn noise(&mut self, seed: u64, block: usize, rejected: usize, len: usize, cols: usize)
    -> (Vec<f64>, Vec<Vec<f64>>);
}

/// The app's own draws (`practice::Rng`).
pub struct OwnDraws {
    rng: Rng,
}

impl Draws for OwnDraws {
    fn start(&mut self, seed: u64) {
        self.rng = Rng::new(seed);
    }

    fn shaker(&mut self) -> f64 {
        self.rng.normal()
    }

    fn noise(
        &mut self,
        seed: u64,
        block: usize,
        rejected: usize,
        len: usize,
        cols: usize,
    ) -> (Vec<f64>, Vec<Vec<f64>>) {
        let key = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add((block as u64) << 20)
            .wrapping_add(rejected as u64);
        let mut rng = Rng::new(key);
        let nf = (0..len).map(|_| rng.normal()).collect();
        let nx = (0..len).map(|_| (0..cols).map(|_| rng.normal()).collect()).collect();
        (nf, nx)
    }
}

/// A block as measured, noise-free: the force, the sensors (a row a sample), and their unit noise.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub f: Vec<f64>,
    pub x: Vec<Vec<f64>>,
    pub nf: Vec<f64>,
    pub nx: Vec<Vec<f64>>,
}

type Update = (Mat, Vec<f64>, Vec<f64>);

/// The estimate's running sums under one processing.
struct Sums {
    processing: Processing,
    count: usize,
    sff: Vec<f64>,
    sxf: Vec<Vec<c64>>,
    sxx: Vec<Vec<f64>>,
}

pub struct LiveModalTest {
    pub system: ChainSystem,
    pub test: Measurement,
    pub processing: Processing,
    pub seed: u64,
    clock: StepClock,
    pub edits: Vec<f64>,
    pub t: f64,
    pub dropped: f64,
    pub changed_at: f64,
    step: i64, // steps since the reset: a sample at every `per`-th
    pub result: ModalResult,
    pub fs: f64,
    pub per: usize,
    pub h: f64,
    a: Mat,
    b: Vec<f64>,
    acc_rows: Vec<Vec<f64>>, // a = row · z + b · f, a sensor a row
    acc_b: Vec<f64>,
    chain: Option<Update>,
    chain_key: Option<(Vec<u64>, u64)>,
    filter: Update, // one channel's
    filter_key: (u64, u64),
    c_f: Vec<f64>,
    sim: Option<Simulator>,
    pub z: Vec<f64>,
    pub accel: Vec<f64>, // each mass's acceleration now (m/s²)
    /// t; f, the filtered force, each mass's x, then its a (0 where there's no sensor)
    pub record: SampleBuffer,
    zf: Vec<Vec<f64>>, // a channel's filter states
    last_channels: Vec<f64>,
    knot: f64,
    pub blocks: Vec<Block>,
    pub rejected: usize,
    pub hits: Vec<i64>,     // the blows' first steps still acting
    blows_due: Vec<i64>,    // the samples of blows placed whose samples haven't come yet
    samples: Vec<Vec<f64>>, // a row a sample: the force, then each sensor
    first: i64,             // the sample index of `samples`' first row
    capture: Option<i64>,   // the sample a block starts at, being filled
    started: usize,
    next_hit: Option<i64>,
    source: BTreeMap<i64, f64>, // the shaker's samples, by sample index
    origin: i64,
    sums: Option<Sums>,
    draws: Box<dyn Draws>,
    /// The exact accelerance, kept while the chain, the force's mass, the sensors and the frequencies stay (#950 B6:
    /// the FRF tab asks for it each frame, a solve a frequency).
    truth_memo: Memo<TruthKey, Vec<Vec<c64>>>,
}

/// What the exact accelerance is worked out from: the chain, the force's mass, the sensors and the frequencies.
type TruthKey = (ChainSystem, usize, Vec<usize>, Vec<f64>);

impl LiveModalTest {
    pub fn new(system: ChainSystem, test: Measurement, processing: Processing, seed: u64) -> Result<Self> {
        let test = fit(test, system.n());
        let result = modal_analysis(&system)?;
        let n = system.n();
        let mut live = Self {
            system,
            test,
            processing,
            seed,
            clock: StepClock::default(),
            edits: vec![],
            t: 0.0,
            dropped: 0.0,
            changed_at: 0.0,
            step: 0,
            result,
            fs: 0.0,
            per: 1,
            h: 0.0,
            a: Mat::zeros(2 * n, 2 * n),
            b: vec![],
            acc_rows: vec![],
            acc_b: vec![],
            chain: None,
            chain_key: None,
            filter: (Mat::zeros(1, 1), vec![], vec![]),
            filter_key: (0, 0),
            c_f: vec![],
            sim: None,
            z: vec![0.0; 2 * n],
            accel: vec![0.0; n],
            record: SampleBuffer::new(2 + 2 * n, RECORD),
            zf: vec![],
            last_channels: vec![],
            knot: 0.0,
            blocks: vec![],
            rejected: 0,
            hits: vec![],
            blows_due: vec![],
            samples: vec![],
            first: 0,
            capture: None,
            started: 0,
            next_hit: None,
            source: BTreeMap::new(),
            origin: 0,
            sums: None,
            draws: Box::new(OwnDraws { rng: Rng::new(seed) }),
            truth_memo: Memo::new(),
        };
        live.reset()?;
        Ok(live)
    }

    /// The draws to take from now (the golden test replays the Python's); a reset restarts the shaker's.
    pub fn set_draws(&mut self, draws: Box<dyn Draws>) {
        self.draws = draws;
        self.draws.start(self.seed);
    }

    pub fn n(&self) -> usize {
        self.system.n()
    }

    pub fn sensors(&self) -> Vec<usize> {
        if self.test.sensors.is_empty() {
            (0..self.n()).collect()
        } else {
            self.test.sensors.clone()
        }
    }

    pub fn nonlinear(&self) -> bool {
        self.system.has_friction()
    }

    /// The sample rate, the step, the chain's update, the accelerometers' rows and the filter.
    fn build(&mut self) -> Result<()> {
        self.result = modal_analysis(&self.system)?;
        self.fs = sample_rate(&self.result);
        self.per = steps_a_sample(self.fs, &self.test);
        self.h = 1.0 / (self.per as f64 * self.fs);
        let (a, b) = self.system.state_space();
        let n = self.n();
        let at = self.test.at;
        self.b = (0..2 * n).map(|i| b.at(i, at)).collect();
        self.acc_rows = self
            .sensors()
            .iter()
            .map(|&s| (0..2 * n).map(|j| a.at(n + s, j)).collect())
            .collect();
        self.acc_b = self.sensors().iter().map(|&s| self.b[n + s]).collect();
        self.a = a;
        let key = (self.fs.to_bits(), self.h.to_bits());
        if self.filter_key != key || self.c_f.is_empty() {
            let (fa, fb, fc) = anti_alias(self.fs, FILTER_POLES, FILTER_RATIO);
            self.filter = foh_input_step(&fa, &fb, None, self.h);
            self.c_f = fc;
            self.filter_key = key;
        }
        self.sim = if self.nonlinear() {
            Some(Simulator::new(
                self.system.clone(),
                ForceController::new(ForceSettings {
                    target: at,
                    ..ForceSettings::default()
                }),
            )?)
        } else {
            None
        };
        Ok(())
    }

    fn chain_update(&mut self) -> &Update {
        let key = (
            self.a
                .data
                .iter()
                .chain(&self.b)
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            self.h.to_bits(),
        );
        if self.chain_key.as_ref() != Some(&key) || self.chain.is_none() {
            self.chain = Some(foh_input_step(&self.a, &self.b, None, self.h));
            self.chain_key = Some(key);
        }
        self.chain.as_ref().expect("made above")
    }

    // ------------------------------------------------------------- the reader's

    /// Back to t = 0 at rest, nothing measured.
    pub fn reset(&mut self) -> Result<()> {
        self.t = 0.0;
        self.dropped = 0.0;
        self.clock.reset();
        self.changed_at = 0.0;
        self.edits.clear();
        self.draws.start(self.seed);
        self.step = 0;
        self.build()?;
        let n = self.n();
        self.z = vec![0.0; 2 * n];
        self.accel = vec![0.0; n];
        self.record = SampleBuffer::new(2 + 2 * n, RECORD);
        self.filters_reset();
        self.knot = 0.0;
        self.restart_blocks();
        Ok(())
    }

    fn filters_reset(&mut self) {
        let channels = 1 + self.sensors().len();
        self.zf = vec![vec![0.0; FILTER_POLES]; channels];
        self.last_channels = vec![0.0; channels];
    }

    fn sample_of(&self, step: i64) -> i64 {
        step.div_euclid(self.per as i64)
    }

    /// Measure from now: no blocks; the chain and the filters ring on.
    fn restart_blocks(&mut self) {
        self.blocks.clear();
        self.rejected = 0;
        self.hits.clear();
        self.blows_due.clear();
        self.samples.clear();
        self.first = self.sample_of(self.step) + 1;
        self.capture = None;
        self.started = 0;
        self.next_hit = None;
        self.source.clear();
        self.sums = None;
        match self.test.exciter {
            Exciter::Hammer => {
                if self.test.auto {
                    self.next_hit = Some(self.step + 1);
                }
            }
            Exciter::Random => {
                self.capture = Some(self.first + (settle_time(&self.result) * self.fs).ceil() as i64);
            }
            Exciter::Burst => self.capture = Some(self.first),
        }
        self.origin = self.first;
    }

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

    /// Measure again, the chain ringing on.
    pub fn restart(&mut self) {
        self.mark_change();
        self.restart_blocks();
    }

    /// A live change: m, k, c (or friction) as it runs, by `Simulator::set_system`'s rules (a heavier mass keeps
    /// its momentum); the blocks start again, marked. Another number of masses is another chain: a reset.
    pub fn set_system(&mut self, system: ChainSystem) -> Result<()> {
        if system.same_as(&self.system) {
            return Ok(());
        }
        if system.n() != self.n() {
            self.test = fit(self.test.clone(), system.n());
            self.system = system;
            return self.reset();
        }
        let n = self.n();
        let mut z = self.z.clone();
        let rates = change_masses(self.system.masses(), system.masses(), &z[n..]).rates;
        z[n..].copy_from_slice(&rates);
        let fs = self.fs;
        self.system = system;
        self.build()?;
        self.z = z;
        if let Some(sim) = self.sim.as_mut() {
            sim.set_state(&self.z[..n], &self.z[n..]);
            sim.set_knot(self.knot);
        }
        if self.fs != fs {
            self.filters_reset();
        }
        self.mark_change();
        self.restart_blocks();
        Ok(())
    }

    /// Another exciter, mass, sensors, tip, block or number of averages: the blocks start again, marked.
    pub fn set_measurement(&mut self, test: Measurement) -> Result<()> {
        let test = fit(test, self.n());
        if test == self.test {
            return Ok(());
        }
        let old = (self.test.at, self.sensors(), self.fs.to_bits(), self.per);
        self.test = test;
        self.build()?;
        if let Some(sim) = self.sim.as_mut() {
            let n = self.system.n();
            sim.set_state(&self.z[..n], &self.z[n..]);
            sim.set_knot(self.knot);
        }
        if (self.test.at, self.sensors(), self.fs.to_bits(), self.per) != old {
            self.filters_reset();
        }
        self.mark_change();
        self.restart_blocks();
        Ok(())
    }

    /// Reprocesses the blocks kept; nothing restarts.
    pub fn set_processing(&mut self, processing: Processing) {
        self.processing = processing;
    }

    /// A blow at the next step (a hammer test only).
    pub fn hit(&mut self) {
        if self.test.exciter == Exciter::Hammer {
            self.next_hit = Some(self.step + 1);
        }
    }

    // ------------------------------------------------------------- running

    pub fn step_size(&self) -> f64 {
        self.h
    }

    pub fn done(&self) -> bool {
        self.blocks.len() >= self.test.averages
    }

    /// The hammer's knots for the next `steps` steps, the blows scheduled among them placed (and the next after
    /// each, with `Measurement::auto`).
    fn blows(&mut self, steps: usize) -> Vec<f64> {
        let (first, last) = (self.step + 1, self.step + steps as i64);
        let tip = self.test.tip;
        let span = (tip / self.h).ceil() as i64;
        let settle = (settle_time(&self.result) / self.h).ceil() as i64;
        while let Some(s) = self.next_hit.filter(|s| *s <= last) {
            self.hits.push(s);
            self.blows_due.push((s as f64 / self.per as f64).ceil() as i64);
            self.next_hit = None;
            self.started += 1;
            if self.test.auto && self.started < self.test.averages {
                self.next_hit = Some(s + ((self.test.block * self.per) as i64).max(settle));
            }
        }
        self.hits.retain(|s| s + span >= first);
        (first..=last)
            .map(|k| {
                self.hits
                    .iter()
                    .map(|&s| {
                        let tau = (k - s) as f64 * self.h;
                        if tau > 0.0 && tau < tip {
                            self.test.blow * (std::f64::consts::PI * tau / tip).sin()
                        } else {
                            0.0
                        }
                    })
                    .sum()
            })
            .collect()
    }

    /// The shaker's knots: its signal at each sample, linear between, gated to each block's burst.
    fn shaken(&mut self, steps: usize) -> Vec<f64> {
        let (first, last) = (self.step + 1, self.step + steps as i64);
        let per = self.per as i64;
        let (lo, hi) = (first.div_euclid(per), last.div_euclid(per) + 1);
        for i in lo..=hi {
            if !self.source.contains_key(&i) {
                let v = self.test.shaker * self.draws.shaker();
                self.source.insert(i, v);
            }
        }
        self.source = self.source.split_off(&lo);
        let mut values: Vec<f64> = (lo..=hi).map(|i| self.source[&i]).collect();
        if self.test.exciter == Exciter::Burst {
            let on = (self.test.burst * self.test.block as f64).round() as i64;
            for (k, v) in values.iter_mut().enumerate() {
                if (lo + k as i64 - self.origin).rem_euclid(self.test.block as i64) >= on {
                    *v = 0.0;
                }
            }
        }
        (first..=last)
            .map(|k| {
                let at = (k.div_euclid(per) - lo) as usize;
                let frac = k.rem_euclid(per) as f64 / per as f64;
                let next = (at + 1).min((hi - lo) as usize);
                values[at] * (1.0 - frac) + values[next] * frac
            })
            .collect()
    }

    /// Run on by `duration` (s) in at most `most` steps (past them the rest is dropped, `dropped` s): the steps taken.
    pub fn advance(&mut self, duration: f64, most: usize) -> Result<usize> {
        let steps = self.clock.steps(duration, self.h, most.min(MAX_STEPS));
        self.dropped = self.clock.dropped;
        if steps == 0 {
            return Ok(0);
        }
        let u = if self.test.exciter == Exciter::Hammer {
            self.blows(steps)
        } else {
            self.shaken(steps)
        };
        let n = self.n();
        let sensors = self.sensors();
        let (zs, acc): (Vec<Vec<f64>>, Vec<Vec<f64>>) = if let Some(sim) = self.sim.as_mut() {
            let (z, a) = sim.drive(&u, self.h)?;
            let acc = a.iter().map(|r| sensors.iter().map(|&s| r[s]).collect()).collect();
            self.accel = a.last().expect("a step").clone();
            (z, acc)
        } else {
            let (phi, g0, g1) = self.chain_update().clone();
            let mut z = self.z.clone();
            let mut next = vec![0.0; 2 * n];
            let mut zs = Vec::with_capacity(steps);
            let mut u0 = self.knot;
            for &u1 in &u {
                for (r, v) in next.iter_mut().enumerate() {
                    *v = g0[r] * u0 + g1[r] * u1;
                }
                phi.mul_add(&z, &mut next);
                std::mem::swap(&mut z, &mut next);
                zs.push(z.clone());
                u0 = u1;
            }
            let acc: Vec<Vec<f64>> = zs
                .iter()
                .zip(&u)
                .map(|(z, f)| {
                    self.acc_rows
                        .iter()
                        .zip(&self.acc_b)
                        .map(|(row, b)| row.iter().zip(z).map(|(a, x)| a * x).sum::<f64>() + b * f)
                        .collect()
                })
                .collect();
            let last = zs.last().expect("a step");
            let f = *u.last().expect("a step");
            self.accel = (0..n)
                .map(|i| (0..2 * n).map(|j| self.a.at(n + i, j) * last[j]).sum::<f64>() + self.b[n + i] * f)
                .collect();
            (zs, acc)
        };
        // each channel through its filter
        let (phi, g0, g1) = &self.filter;
        let channels = 1 + sensors.len();
        let mut measured = vec![vec![0.0; channels]; steps];
        let mut next = vec![0.0; FILTER_POLES];
        for c in 0..channels {
            let mut zf = self.zf[c].clone();
            let mut u0 = self.last_channels[c];
            for k in 0..steps {
                let u1 = if c == 0 { u[k] } else { acc[k][c - 1] };
                for (r, v) in next.iter_mut().enumerate() {
                    *v = g0[r] * u0 + g1[r] * u1;
                }
                phi.mul_add(&zf, &mut next);
                std::mem::swap(&mut zf, &mut next);
                measured[k][c] = self.c_f.iter().zip(&zf).map(|(a, b)| a * b).sum();
                u0 = u1;
            }
            self.zf[c] = zf;
        }
        let mut times = Vec::with_capacity(steps);
        let mut rows = Vec::with_capacity(steps * (2 + 2 * n));
        let mut index = vec![];
        let mut taken = vec![];
        for k in 0..steps {
            let kk = self.step + 1 + k as i64;
            let t = self.t + (k + 1) as f64 * self.h; // on from now: a live change can change h
            times.push(t);
            rows.push(u[k]);
            rows.push(measured[k][0]);
            rows.extend_from_slice(&zs[k][..n]);
            let mut every = vec![0.0; n];
            for (j, &s) in sensors.iter().enumerate() {
                every[s] = acc[k][j];
            }
            rows.extend(every);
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
        self.knot = *u.last().expect("a step");
        self.last_channels = std::iter::once(self.knot)
            .chain(acc.last().expect("a step").iter().copied())
            .collect();
        self.step += steps as i64;
        self.t = *times.last().expect("a step");
        Ok(steps)
    }

    /// New samples: blocks cut from them, a blow inside one rejecting it.
    fn take(&mut self, index: &[i64], samples: Vec<Vec<f64>>) {
        self.samples.extend(samples);
        let last = *index.last().expect("samples");
        while self.blows_due.first().is_some_and(|b| *b <= last) {
            let b = self.blows_due.remove(0);
            self.blow_at(b);
        }
        self.cut();
        let mut keep = last + 1 - PRETRIGGER as i64; // a blow's block starts before it
        if let Some(c) = self.capture {
            keep = keep.min(c);
        }
        let drop = (keep - self.first).max(0) as usize;
        let drop = drop.min(self.samples.len());
        self.samples.drain(..drop);
        self.first += drop as i64;
    }

    /// A blow at this sample: a block starts `PRETRIGGER` before it, unless one being filled has it inside.
    fn blow_at(&mut self, sample: i64) {
        let start = sample - PRETRIGGER as i64;
        if let Some(c) = self.capture {
            let end = c + self.test.block as i64;
            if sample >= end {
                self.cut();
            } else if c < start {
                self.rejected += 1; // a second blow inside the block
            }
        }
        if self.done() {
            self.capture = None;
            return;
        }
        self.capture = Some(start.max(self.first));
    }

    /// Cut every block the samples now hold.
    fn cut(&mut self) {
        let nb = self.test.block as i64;
        while let Some(c) = self
            .capture
            .filter(|c| c + nb <= self.first + self.samples.len() as i64)
        {
            if self.done() {
                self.capture = None;
                return;
            }
            let i = (c - self.first) as usize;
            let rows = &self.samples[i..i + self.test.block];
            let cols = rows[0].len() - 1;
            let (nf, nx) = self
                .draws
                .noise(self.seed, self.blocks.len(), self.rejected, self.test.block, cols);
            self.blocks.push(Block {
                f: rows.iter().map(|r| r[0]).collect(),
                x: rows.iter().map(|r| r[1..].to_vec()).collect(),
                nf,
                nx,
            });
            self.capture = match self.test.exciter {
                Exciter::Hammer => None,
                Exciter::Random => Some(c + (self.test.block as f64 * (1.0 - OVERLAP)).round() as i64),
                Exciter::Burst => Some(c + nb),
            };
        }
    }

    // ------------------------------------------------------------- what's drawn

    /// The test as `measurement` describes one (for its windows).
    pub fn settings(&self) -> MeasurementSettings {
        MeasurementSettings {
            fs: self.fs,
            block: self.test.block,
            tip_width: self.test.tip,
        }
    }

    /// The block being filled so far (a row a sample: the force, then each sensor); empty if none is.
    pub fn filling(&self) -> Vec<Vec<f64>> {
        match self.capture {
            Some(c) if !self.done() => {
                let i = ((c - self.first).max(0) as usize).min(self.samples.len());
                let end = (i + self.test.block).min(self.samples.len());
                self.samples[i..end].to_vec()
            }
            _ => vec![],
        }
    }

    /// The force on the struck or shaken mass now (N).
    pub fn force(&self) -> f64 {
        self.knot
    }

    /// How full the block being filled is (0 … 1); 0 between a hammer's blocks, 1 when done.
    pub fn filled(&self) -> f64 {
        if self.done() {
            return 1.0;
        }
        let Some(c) = self.capture else {
            return 0.0;
        };
        let have = self.first + self.samples.len() as i64 - c;
        have.clamp(0, self.test.block as i64) as f64 / self.test.block as f64
    }

    /// The FRF (accelerance at each sensor) from the blocks kept, under `processing`; None before the first.
    pub fn estimate(&mut self) -> Option<Estimate> {
        if self.blocks.is_empty() {
            return None;
        }
        let p = self.processing;
        let (w_f, w_x) = block_windows(&self.settings(), &p);
        let nb = self.test.block;
        let nbins = nb / 2 + 1;
        let s = self.sensors().len();
        let stale = self
            .sums
            .as_ref()
            .is_none_or(|sums| sums.processing != p || sums.count > self.blocks.len());
        if stale {
            self.sums = Some(Sums {
                processing: p,
                count: 0,
                sff: vec![0.0; nbins],
                sxf: vec![vec![c64::new(0.0, 0.0); s]; nbins],
                sxx: vec![vec![0.0; s]; nbins],
            });
        }
        let sums = self.sums.as_mut().expect("made above");
        for b in &self.blocks[sums.count..] {
            let (f, x) = add_noise(&b.f, &b.x, &b.nf, &b.nx, &p);
            let big_f = rfft(&f.iter().zip(&w_f).map(|(a, w)| a * w).collect::<Vec<_>>());
            for (k, ff) in big_f.iter().enumerate() {
                sums.sff[k] += ff.norm_sqr();
            }
            for j in 0..s {
                let col: Vec<f64> = x.iter().zip(&w_x).map(|(r, w)| r[j] * w).collect();
                let big_x = rfft(&col);
                for k in 0..nbins {
                    sums.sxf[k][j] += big_x[k] * big_f[k].conj();
                    sums.sxx[k][j] += big_x[k].norm_sqr();
                }
            }
        }
        sums.count = self.blocks.len();
        let h: Vec<Vec<c64>> = (0..nbins)
            .map(|k| {
                (0..s)
                    .map(|j| match p.estimator {
                        Estimator::H1 => sums.sxf[k][j] / sums.sff[k],
                        Estimator::H2 => c64::new(sums.sxx[k][j], 0.0) / sums.sxf[k][j].conj(),
                    })
                    .collect()
            })
            .collect();
        let coherence: Vec<Vec<f64>> = (0..nbins)
            .map(|k| {
                (0..s)
                    .map(|j| sums.sxf[k][j].norm_sqr() / (sums.sff[k] * sums.sxx[k][j]))
                    .collect()
            })
            .collect();
        let last = self.blocks.last().expect("a block");
        let (f, x) = add_noise(&last.f, &last.x, &last.nf, &last.nx, &p);
        Some(Estimate {
            freqs: (0..nbins).map(|k| k as f64 * self.fs / nb as f64).collect(),
            h,
            coherence,
            count: self.blocks.len(),
            t: (0..nb).map(|k| k as f64 / self.fs).collect(),
            f,
            x,
            response_window: w_x,
            response: Response::Acceleration,
        })
    }

    /// The exact accelerance (m/s² per N) at each sensor, the force at `Measurement::at`, friction left out: a row
    /// a frequency.
    pub fn truth(&mut self, freqs: &[f64]) -> Vec<Vec<c64>> {
        let key = (self.system.clone(), self.test.at, self.sensors(), freqs.to_vec());
        self.truth_memo
            .get(&key, |(system, at, sensors, freqs)| {
                let h = transfer(system, freqs, *at);
                freqs
                    .iter()
                    .zip(&h)
                    .map(|(f, row)| {
                        let w = TWO_PI * f;
                        sensors.iter().map(|&s| -(w * w) * row[s]).collect()
                    })
                    .collect()
            })
            .clone()
    }

    /// Each mode's lines across its half-power width, 2ζ f_n / Δf (C-15: four or more).
    pub fn lines_across(&self) -> Vec<f64> {
        let df = self.fs / self.test.block as f64;
        self.result
            .modes
            .iter()
            .map(|m| 2.0 * m.zeta_modal * m.fn_hz() / df)
            .collect()
    }
}

/// The test on a chain of n masses: its mass and sensors on it.
fn fit(test: Measurement, n: usize) -> Measurement {
    let mut sensors: Vec<usize> = test.sensors.iter().copied().filter(|&s| s < n).collect();
    sensors.sort();
    sensors.dedup();
    Measurement {
        at: test.at.min(n - 1),
        sensors: if test.sensors.is_empty() { vec![] } else { sensors },
        ..test
    }
}

/// NumPy's `rfft` of a power-of-two-long real signal.
fn rfft(x: &[f64]) -> Vec<c64> {
    let mut a: Vec<c64> = x.iter().map(|v| c64::new(*v, 0.0)).collect();
    fft(&mut a);
    a.truncate(x.len() / 2 + 1);
    a
}

// The trials' plain form (`plain`).
crate::plain_by_name!(Exciter, Exciter::from_name);
