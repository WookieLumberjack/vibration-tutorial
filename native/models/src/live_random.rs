//! Random vibration's live run, `view_models/live_random.py`, which this mirrors: the chain shaken at its base or by
//! random forces, stepped exactly, its response's PSD and statistics built up as it runs.
//!
//! The chain is in absolute coordinates on a base that moves: x (the masses), v, then the base's x_g and v_g, then
//! the band's filters. Spring and damper 1 tie mass 1 to the base. The input is white Gaussian knots, a step apart
//! and linear between (the FOH input, so stepping it is exact), each stream through the band's filter (Butterworth
//! edges, `EDGES` poles each) carried as states (`noise::driven_chain`): the base's acceleration, the force on one
//! mass, or one force a mass, independent. So the input's PSD is `RandomInput::psd` with `edges` and `step`, and
//! `prediction` is the truth for what drives the chain. The step is `STEPS_A_PERIOD` a period of f_hi.
//!
//! **What's counted.** The response every step: its running mean square, skewness and kurtosis, a histogram of y/σ
//! (σ the exact RMS), the time beyond ±kσ, its upward zero crossings, its peaks and their heights, and the largest
//! value in each `stretch` s. Every `KEEP` steps it's sampled for the analyzer: Hann blocks of `block` samples, half
//! overlapping, every block since the restart averaged (Welch's method, live).
//!
//! What the reader does, and what each does to the run, is the Python's: `set_system` (a heavier mass keeps its
//! momentum, a spring's change the stretch, the energy booked in `jumps`; another number of masses resets),
//! `set_input` (the filters keep their states where they still fit, the base stops for a force), `set_output`,
//! `set_block`, `set_stretch`, `settle` and `reset`; each restarts what it must.
//!
//! The knots come from the app's generator (`practice::Rng`), not NumPy's: the same seed draws other numbers than the
//! Python's, so a run matches it in its statistics (`tests/live_random.rs`). With the knots silenced (`knots.rms`
//! 0) from a state set by hand, everything matches it step by step (`tests/golden/live_random.json`).

use std::collections::{HashMap, VecDeque};

use vib_kernels::linalg::{Mat, expm_foh};

use crate::chain::{ChainSystem, change_masses};
use crate::modal::{ModalResult, modal_analysis};
use crate::noise::{BASE, Knots, driven_chain};
use crate::practice::Rng;
use crate::random_vibration::{
    BLOCKS, G, Input, LEVELS, Output, Prediction, Quantity, RandomInput, Rice, band_filter, linear, predict, rice,
    settle_time,
};
use crate::signals::{Spectrum, Window, block_power, scaled, window};
use crate::stepping::StepClock;
use crate::transient::linspace;

pub use crate::live_signals::SampleBuffer;

pub const STEPS_A_PERIOD: f64 = 32.0; // steps a period of the band's top: its knots' sinc⁴ is 0.994 there
pub const KEEP: usize = 8; // steps a sample: f_s = 4 f_hi
pub const EDGES: usize = 8; // Butterworth poles at each of the band's edges
pub const MAX_STEPS: usize = 200_000; // in one `advance`
pub const WARM_UP_MAX: f64 = 600.0; // s: `settle` runs at most this long
pub const LINES: f64 = 4.0; // a suggested block's lines across the narrowest half-power width
pub const HISTOGRAM_SPAN: f64 = 5.0; // the amplitude histogram's bins, ±this many σ
pub const HISTOGRAM_BINS: usize = 50;
pub const PEAK_SPAN: (f64, f64) = (-2.0, 5.0); // the peaks' histogram's bins, in σ
pub const PEAK_BINS: usize = 35;
pub const RMS_EVERY: f64 = 0.5; // s of simulated time between the running RMS's points
pub const STRETCH: f64 = 60.0; // s: the largest value's stretch, by default
pub const CAPACITY: usize = 200_000; // the trace's rows
const RMS_KEPT: usize = 20_000;

/// g²/Hz from 0.5 Hz (a base needs a band above 0) to 10 Hz.
pub const OPENING: RandomInput = RandomInput {
    kind: Input::Base,
    level: 0.01,
    f_lo: 0.5,
    f_hi: 10.0,
    mass: 0,
    edges: 0,
    step: 0.0,
};

/// A live change at t: the energy it changed (J) and what changed it.
#[derive(Clone, Debug, PartialEq)]
pub struct Jump {
    pub t: f64,
    pub energy: f64,
    pub cause: &'static str,
}

/// What the response has done since the counting restarted (the Python's `Statistics`).
#[derive(Clone, Debug, PartialEq)]
pub struct Statistics {
    pub duration: f64,
    pub steps: usize,
    pub rms: f64,
    pub skewness: f64,
    pub kurtosis: f64,
    pub exceedance: Vec<f64>,
    pub bins: Vec<f64>, // the amplitude histogram's edges, in σ
    pub density: Vec<f64>,
    pub nu0: f64,
    pub nu_peak: f64,
    pub peak_bins: Vec<f64>,
    pub peak_density: Vec<f64>,
    pub peaks: usize,
    pub maxima: Vec<f64>,
}

/// The step (s): `STEPS_A_PERIOD` a period of the band's top.
pub fn step_for(inp: &RandomInput) -> f64 {
    1.0 / (STEPS_A_PERIOD * inp.f_hi)
}

/// The analyzer's samples a second.
pub fn sample_rate(inp: &RandomInput) -> f64 {
    1.0 / (KEEP as f64 * step_for(inp))
}

/// The input as the run makes it: the band's edges and the knots' step.
pub fn shaped(inp: &RandomInput) -> RandomInput {
    RandomInput {
        edges: EDGES,
        step: step_for(inp),
        ..*inp
    }
}

/// `LINES` lines across the narrowest half-power width of the modes in the band, as a block length.
pub fn suggested_block(inp: &RandomInput, result: &ModalResult) -> usize {
    let narrowest = result
        .modes
        .iter()
        .filter(|m| inp.f_lo <= m.fn_hz() && m.fn_hz() <= inp.f_hi && m.zeta_modal.is_finite() && m.zeta_modal > 0.0)
        .map(|m| 2.0 * m.zeta_modal * m.fn_hz())
        .reduce(f64::min);
    let Some(width) = narrowest else {
        return BLOCKS[0];
    };
    let want = LINES * sample_rate(inp) / width;
    BLOCKS
        .iter()
        .copied()
        .find(|&b| b as f64 >= want)
        .unwrap_or(BLOCKS[BLOCKS.len() - 1])
}

/// `np.histogram(x, edges)[0]` added into `counts`, the edges evenly spaced, as NumPy bins them: an index from the
/// fraction across, then moved to the bin whose edges hold the value; the last bin takes its right edge; values
/// outside dropped.
fn histogram(x: impl Iterator<Item = f64>, edges: &[f64], counts: &mut [f64]) {
    let bins = counts.len();
    let (first, last) = (edges[0], edges[bins]);
    for v in x {
        if !(v >= first && v <= last) {
            continue;
        }
        let mut i = ((v - first) / (last - first) * bins as f64) as usize;
        if i == bins {
            i -= 1;
        }
        if v < edges[i] {
            i -= 1;
        }
        if v >= edges[i + 1] && i != bins - 1 {
            i += 1;
        }
        counts[i] += 1.0;
    }
}

type Update = (Mat, Mat, Mat);

/// The run (see the module).
pub struct LiveRandom {
    pub system: ChainSystem,
    pub input: RandomInput,
    pub output: Output,
    pub result: ModalResult,
    pub block: usize,
    pub stretch: f64,
    pub seed: u64,
    pub clock: StepClock,
    pub t: f64,
    pub dropped: f64, // s of the time last asked for that `advance` left out
    pub x: Vec<f64>,
    pub jumps: Vec<Jump>,
    /// Every step: the response, the base's displacement, then each mass's.
    pub trace: SampleBuffer,
    pub knots: Knots,
    pub prediction: Prediction,
    pub rice: Rice,
    /// (t, the RMS so far) every `RMS_EVERY` s.
    pub rms_history: VecDeque<(f64, f64)>,
    pub blocks: usize,
    pub started: f64, // when the counting began
    pub h: f64,
    pub nf: usize, // filter states a stream
    a: Mat,
    b: Mat,
    stream_rows: Mat,
    row: Vec<f64>,
    cache: HashMap<(Vec<u64>, u64), Update>,
    since: usize,
    pending: Vec<f64>,
    window: Vec<f64>,
    sum: Vec<f64>,
    next_rms: f64,
    count: usize,
    moments: [f64; 4], // Σy, Σy², Σy³, Σy⁴
    beyond: Vec<f64>,
    bins: Vec<f64>,
    hist: Vec<f64>,
    peak_bins: Vec<f64>,
    peak_hist: Vec<f64>,
    peaks: usize,
    ups: usize,
    tail: Vec<f64>, // the last two values: a crossing or a peak may straddle two advances
    maxima: Vec<f64>,
    stretch_max: f64,
    stretch_left: f64,
}

impl LiveRandom {
    /// The run on `system` (friction dropped) under `inp` (OPENING), read at `out` (the last mass's acceleration),
    /// its analyzer's `block` (suggested), its largest values over `stretch` s.
    pub fn new(
        system: &ChainSystem,
        inp: Option<RandomInput>,
        out: Option<Output>,
        block: Option<usize>,
        stretch: f64,
        seed: u64,
    ) -> Self {
        let system = linear(system);
        let input = shaped(&inp.unwrap_or(OPENING));
        let output = out.unwrap_or(Output {
            quantity: Quantity::Acceleration,
            index: system.n() - 1,
        });
        let result = modal_analysis(&system).expect("a chain's modes");
        let block = block.unwrap_or_else(|| suggested_block(&input, &result));
        let prediction = predict(&system, &input, &output, Some(&result)).expect("the chain's response");
        let rice = rice(&prediction);
        let n = system.n();
        let mut live = Self {
            system,
            input,
            output,
            result,
            block,
            stretch,
            seed,
            clock: StepClock::default(),
            t: 0.0,
            dropped: 0.0,
            x: vec![],
            jumps: vec![],
            trace: SampleBuffer::new(2 + n, CAPACITY),
            knots: Knots::new(1, 0.0, Rng::new(seed), 1),
            prediction,
            rice,
            rms_history: VecDeque::new(),
            blocks: 0,
            started: 0.0,
            h: 1.0,
            nf: 0,
            a: Mat::zeros(0, 0),
            b: Mat::zeros(0, 0),
            stream_rows: Mat::zeros(0, 0),
            row: vec![],
            cache: HashMap::new(),
            since: 0,
            pending: vec![],
            window: vec![],
            sum: vec![],
            next_rms: 0.0,
            count: 0,
            moments: [0.0; 4],
            beyond: vec![],
            bins: vec![],
            hist: vec![],
            peak_bins: vec![],
            peak_hist: vec![],
            peaks: 0,
            ups: 0,
            tail: vec![],
            maxima: vec![],
            stretch_max: f64::NEG_INFINITY,
            stretch_left: 0.0,
        };
        live.reset();
        live
    }

    // ------------------------------------------------------------- the model
    pub fn n(&self) -> usize {
        self.system.n()
    }

    /// Independent input streams: one, or a force a mass.
    pub fn streams(&self) -> usize {
        if self.input.kind == Input::ForceAll {
            self.n()
        } else {
            1
        }
    }

    /// The state's size.
    pub fn states(&self) -> usize {
        self.a.rows
    }

    /// A, B (a column a stream), the output's row and the streams' rows, from the chain and the input.
    fn build(&mut self) {
        let (n, inp) = (self.n(), self.input);
        self.h = inp.step;
        let targets: Vec<i64> = match inp.kind {
            Input::Base => vec![BASE],
            Input::ForceAll => (0..n as i64).collect(),
            Input::ForceOne => vec![inp.mass as i64],
        };
        let chain = driven_chain(&self.system, &targets, Some(&band_filter(&inp)), &[], true);
        let size = chain.a.rows;
        self.nf = (size - chain.filters) / self.streams();
        let all: Vec<usize> = (0..chain.stream_rows.rows).collect();
        self.stream_rows = chain.stream_rows.select(&all, &(0..size).collect::<Vec<_>>()); // the knots never pass straight through
        self.a = chain.a;
        self.b = chain.b;
        self.row = self.output_row(&self.output);
    }

    fn output_row(&self, out: &Output) -> Vec<f64> {
        let n = self.n();
        let mut row = vec![0.0; self.a.rows];
        let i = out.index;
        assert!(i < n, "the output isn't on the chain");
        match out.quantity {
            Quantity::Displacement => {
                row[i] = 1.0; // relative to the base
                row[2 * n] = -1.0;
            }
            Quantity::Acceleration => {
                for (r, a) in row.iter_mut().zip(self.a.row(n + i)) {
                    *r = a / G; // absolute, in g
                }
            }
            Quantity::Spring => {
                let k = self.system.stiffness()[i];
                row[i] = k;
                row[if i > 0 { i - 1 } else { 2 * n }] = -k;
            }
        }
        row
    }

    fn update(&mut self) -> Update {
        let key = (self.a.data.iter().map(|v| v.to_bits()).collect(), self.h.to_bits());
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

    fn predict(&mut self) {
        self.prediction =
            predict(&self.system, &self.input, &self.output, Some(&self.result)).expect("the chain's response");
        self.rice = rice(&self.prediction);
    }

    /// The states after each of `u`'s steps (u: the input now, then a row a step): z[0] = `x`, then one a step.
    fn steps(&mut self, u: &[Vec<f64>], from: &[f64]) -> Vec<Vec<f64>> {
        let (phi, g0, g1) = self.update();
        let mut z = vec![from.to_vec()];
        for k in 1..u.len() {
            let mut next = vec![0.0; from.len()];
            g0.mul_add(&u[k - 1], &mut next);
            g1.mul_add(&u[k], &mut next);
            phi.mul_add(&z[k - 1], &mut next);
            z.push(next);
        }
        z
    }

    // ------------------------------------------------------------- the reader's
    /// Back to t = 0 at rest, nothing counted.
    pub fn reset(&mut self) {
        self.t = 0.0;
        self.dropped = 0.0;
        self.clock.reset();
        self.jumps.clear();
        self.trace = SampleBuffer::new(2 + self.n(), CAPACITY);
        self.build();
        self.x = vec![0.0; self.a.rows];
        self.knots = Knots::new(self.streams(), self.knot_rms(), Rng::new(self.seed), 1);
        self.predict();
        self.restart();
    }

    /// Count from now: the statistics, the analyzer and the running RMS.
    fn restart(&mut self) {
        self.since = 0;
        self.pending.clear();
        self.window = window(Window::Hann, self.block);
        self.sum = vec![0.0; self.block / 2 + 1];
        self.blocks = 0;
        self.restart_counts();
        self.rms_history.clear();
        self.next_rms = self.t + RMS_EVERY;
        self.started = self.t;
    }

    fn restart_counts(&mut self) {
        self.count = 0;
        self.moments = [0.0; 4];
        self.beyond = vec![0.0; LEVELS.len()];
        self.bins = linspace(-HISTOGRAM_SPAN, HISTOGRAM_SPAN, HISTOGRAM_BINS + 1);
        self.hist = vec![0.0; HISTOGRAM_BINS];
        self.peak_bins = linspace(PEAK_SPAN.0, PEAK_SPAN.1, PEAK_BINS + 1);
        self.peak_hist = vec![0.0; PEAK_BINS];
        self.peaks = 0;
        self.ups = 0;
        self.tail.clear();
        self.restart_maxima();
    }

    fn restart_maxima(&mut self) {
        self.maxima.clear();
        self.stretch_max = f64::NEG_INFINITY;
        self.stretch_left = self.stretch;
    }

    /// Run on, unrecorded, for the chain's settling time (at most `WARM_UP_MAX`), then count from there: the chain as
    /// a long-shaken one would be, its base back at 0 (a trial starts here).
    pub fn settle(&mut self) {
        let total = (settle_time(&self.result).min(WARM_UP_MAX) / self.h).ceil() as usize;
        // the warm-up has knots of its own: the run's go on as they'd have gone
        let step = (self.t / self.h).round_ties_even() as u64;
        let mut warm = Knots::new(
            self.streams(),
            self.knots.rms,
            Rng::new(self.seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ step),
            1,
        );
        warm.last = self.knots.last.clone();
        let mut start = 0;
        while start < total {
            let m = MAX_STEPS.min(total - start);
            let u = warm.with_last(m);
            let x = self.x.clone();
            self.x = self.steps(&u, &x).pop().expect("a step");
            start += m;
        }
        let n = self.n();
        let xg = self.x[2 * n];
        for v in &mut self.x[..n] {
            *v -= xg; // the chain and its base moved back together: the stretches kept
        }
        self.x[2 * n] = 0.0;
        self.restart();
    }

    /// A live change of m, k or c (see the module); another number of masses is another chain.
    pub fn set_system(&mut self, system: &ChainSystem) {
        let system = linear(system);
        if system.n() != self.n() {
            let n = system.n();
            self.result = modal_analysis(&system).expect("a chain's modes");
            self.system = system;
            self.output.index = self.output.index.min(n - 1);
            if self.input.kind == Input::ForceOne {
                self.input.mass = self.input.mass.min(n - 1);
            }
            self.reset();
            return;
        }
        if system.masses() == self.system.masses()
            && system.stiffness() == self.system.stiffness()
            && system.damping() == self.system.damping()
        {
            return;
        }
        let before = self.energy();
        let n = self.n();
        let rates = change_masses(self.system.masses(), system.masses(), &self.x[n..2 * n]).rates;
        self.x[n..2 * n].copy_from_slice(&rates);
        self.result = modal_analysis(&system).expect("a chain's modes");
        self.system = system;
        self.build();
        self.jumps.push(Jump {
            t: self.t,
            energy: self.energy() - before,
            cause: "chain",
        });
        self.predict();
        self.restart();
    }

    /// A new level, band or kind of input: the filters keep their states where they still fit, the base stops where
    /// it is for a force; the counting restarts.
    pub fn set_input(&mut self, inp: &RandomInput) {
        let inp = shaped(inp);
        if inp == self.input {
            return;
        }
        let (old_streams, old_nf, n) = (self.streams(), self.nf, self.n());
        let old = self.x.clone();
        self.input = inp;
        self.build();
        let mut x = vec![0.0; self.a.rows];
        x[..2 * n + 2].copy_from_slice(&old[..2 * n + 2]);
        if inp.kind != Input::Base {
            x[2 * n + 1] = 0.0; // the base stops where it is
        }
        if self.streams() == old_streams && self.nf == old_nf {
            x[2 * n + 2..].copy_from_slice(&old[2 * n + 2..]); // the filters carry on (the same states, new corners)
            self.knots.rms = self.knot_rms();
        } else {
            let rng = std::mem::replace(&mut self.knots.rng, Box::new(Rng::new(0)));
            self.knots = Knots::new(self.streams(), self.knot_rms(), rng, 1);
        }
        self.x = x;
        self.predict();
        self.restart();
    }

    pub fn set_output(&mut self, out: &Output) {
        if *out == self.output {
            return;
        }
        self.row = self.output_row(out);
        self.output = *out;
        self.predict();
        self.restart();
    }

    pub fn set_block(&mut self, block: usize) {
        if block != self.block {
            self.block = block;
            self.pending.clear();
            self.window = window(Window::Hann, block);
            self.sum = vec![0.0; block / 2 + 1];
            self.blocks = 0;
        }
    }

    pub fn set_stretch(&mut self, seconds: f64) {
        if seconds != self.stretch {
            self.stretch = seconds;
            self.restart_maxima();
        }
    }

    // ------------------------------------------------------------- energy
    /// The chain's kinetic and strain energy (J), the base's motion its own.
    pub fn energy(&self) -> f64 {
        let n = self.n();
        let (x, v, xg) = (&self.x[..n], &self.x[n..2 * n], self.x[2 * n]);
        let m = self.system.masses();
        let k = self.system.stiffness();
        let kinetic: f64 = m.iter().zip(v).map(|(m, v)| m * v * v).sum();
        let strain: f64 = (0..n)
            .map(|i| {
                let s = x[i] - if i > 0 { x[i - 1] } else { xg };
                k[i] * s * s
            })
            .sum();
        0.5 * (kinetic + strain)
    }

    // ------------------------------------------------------------- running
    /// Each knot's RMS: the one-sided level is 2 σ² h across the band (`noise::knot_psd`).
    fn knot_rms(&self) -> f64 {
        (self.input.si_level() / (2.0 * self.h)).sqrt()
    }

    pub fn step_size(&self) -> f64 {
        self.h
    }

    /// Each mass's acceleration now (m/s²), from the state alone: A's mass rows times x (Fatigue's free body).
    pub fn accelerations(&self) -> Vec<f64> {
        let n = self.n();
        (n..2 * n)
            .map(|i| self.a.row(i).iter().zip(&self.x).map(|(a, x)| a * x).sum())
            .collect()
    }

    /// Run on by `duration` (s), in at most `most` steps (past them the rest is dropped, `dropped` s): the steps
    /// taken.
    pub fn advance(&mut self, duration: f64, most: usize) -> usize {
        let steps = self.clock.steps(duration, self.h, most.min(MAX_STEPS));
        self.dropped = self.clock.dropped;
        if steps == 0 {
            return 0;
        }
        let u = self.knots.with_last(steps);
        let x = self.x.clone();
        let z = self.steps(&u, &x);
        let n = self.n();
        let t: Vec<f64> = (1..=steps).map(|i| self.t + self.h * i as f64).collect();
        let dot = |row: &[f64], z: &[f64]| row.iter().zip(z).map(|(a, b)| a * b).sum::<f64>();
        let y: Vec<f64> = z[1..].iter().map(|zi| dot(&self.row, zi)).collect();
        let mut rows = Vec::with_capacity(steps * (2 + n));
        for (yi, zi) in y.iter().zip(&z[1..]) {
            rows.push(*yi);
            rows.push(zi[2 * n]);
            rows.extend_from_slice(&zi[..n]);
        }
        self.trace.extend(&t, &rows);
        self.count_steps(&y);
        let first = KEEP - self.since; // the samples among these steps, 0-based from first − 1
        let samples: Vec<f64> = (first - 1..steps).step_by(KEEP).map(|i| y[i]).collect();
        self.since = (self.since + steps) % KEEP;
        if !samples.is_empty() {
            self.analyze(&samples);
        }
        self.x = z[steps].clone();
        self.t = t[steps - 1];
        while self.t >= self.next_rms {
            self.rms_history.push_back((self.next_rms, self.rms()));
            if self.rms_history.len() > RMS_KEPT {
                self.rms_history.pop_front();
            }
            self.next_rms += RMS_EVERY;
        }
        steps
    }

    fn count_steps(&mut self, y: &[f64]) {
        let sigma = self.prediction.rms();
        self.count += y.len();
        for (p, m) in self.moments.iter_mut().enumerate() {
            *m += y.iter().map(|v| v.powi(p as i32 + 1)).sum::<f64>();
        }
        if sigma > 0.0 {
            for (b, k) in self.beyond.iter_mut().zip(LEVELS) {
                *b += y.iter().filter(|v| (*v / sigma).abs() > k).count() as f64;
            }
            histogram(y.iter().map(|v| v / sigma), &self.bins, &mut self.hist);
        }
        let mut joined = std::mem::take(&mut self.tail);
        joined.extend_from_slice(y);
        self.ups += joined.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count();
        if joined.len() >= 3 {
            let top: Vec<f64> = joined
                .windows(3)
                .filter(|w| w[1] > w[0] && w[1] >= w[2])
                .map(|w| w[1])
                .collect();
            self.peaks += top.len();
            if sigma > 0.0 {
                histogram(top.iter().map(|v| v / sigma), &self.peak_bins, &mut self.peak_hist);
            }
        }
        self.tail = joined[joined.len().saturating_sub(2)..].to_vec();
        self.largest(y);
    }

    /// Each whole stretch's largest value, the stretch ending where its time runs out.
    fn largest(&mut self, y: &[f64]) {
        let per = ((self.stretch / self.h).round_ties_even() as usize).max(1);
        let mut left = ((self.stretch_left / self.h).round_ties_even() as usize).max(1);
        let mut i = 0;
        while i < y.len() {
            let take = left.min(y.len() - i);
            let most = y[i..i + take].iter().copied().fold(f64::NEG_INFINITY, f64::max);
            self.stretch_max = self.stretch_max.max(most);
            i += take;
            left -= take;
            if left == 0 {
                let sigma = self.prediction.rms();
                self.maxima
                    .push(if sigma > 0.0 { self.stretch_max / sigma } else { 0.0 });
                self.stretch_max = f64::NEG_INFINITY;
                left = per;
            }
        }
        self.stretch_left = left as f64 * self.h;
    }

    fn analyze(&mut self, samples: &[f64]) {
        self.pending.extend_from_slice(samples);
        let step = self.block / 2;
        while self.pending.len() >= self.block {
            let power = block_power(&self.pending[..self.block], &self.window);
            for (s, p) in self.sum.iter_mut().zip(power) {
                *s += p;
            }
            self.blocks += 1;
            self.pending.drain(..step);
        }
    }

    // ------------------------------------------------------------- what's drawn
    pub fn fs(&self) -> f64 {
        sample_rate(&self.input)
    }

    /// What the input does now: the force on each mass (N) and the base's acceleration (m/s²).
    pub fn acting(&self) -> (Vec<f64>, f64) {
        let mut forces = vec![0.0; self.n()];
        let mut base = 0.0;
        for j in 0..self.stream_rows.rows {
            let value: f64 = self.stream_rows.row(j).iter().zip(&self.x).map(|(a, b)| a * b).sum();
            match self.input.kind {
                Input::Base => base = value,
                Input::ForceAll => forces[j] = value,
                Input::ForceOne => forces[self.input.mass] = value,
            }
        }
        (forces, base)
    }

    /// The response's RMS so far (about 0: the mean square).
    pub fn rms(&self) -> f64 {
        if self.count > 0 {
            (self.moments[1] / self.count as f64).sqrt()
        } else {
            0.0
        }
    }

    /// Welch's estimate so far: every block since the restart (None before the first is full).
    pub fn spectrum(&self) -> Option<Spectrum> {
        (self.blocks > 0).then(|| {
            let mean: Vec<f64> = self.sum.iter().map(|s| s / self.blocks as f64).collect();
            scaled(&mean, self.fs(), &self.window, self.blocks)
        })
    }

    /// How full the block filling now is (0 … 1).
    pub fn filled(&self) -> f64 {
        self.pending.len().min(self.block) as f64 / self.block as f64
    }

    pub fn statistics(&self) -> Statistics {
        let n = self.count;
        let duration = n as f64 * self.h;
        let mean = self.moments.map(|m| if n > 0 { m / n as f64 } else { 0.0 });
        let ms = mean[1];
        let skewness = if ms > 0.0 { mean[2] / ms.powf(1.5) } else { 0.0 };
        let kurtosis = if ms > 0.0 { mean[3] / (ms * ms) } else { 0.0 };
        let density = |counts: &[f64], edges: &[f64], total: f64| -> Vec<f64> {
            counts
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    if total > 0.0 {
                        c / (total * (edges[i + 1] - edges[i]))
                    } else {
                        0.0
                    }
                })
                .collect()
        };
        let per_second = |k: usize| if duration > 0.0 { k as f64 / duration } else { 0.0 };
        Statistics {
            duration,
            steps: n,
            rms: ms.sqrt(),
            skewness,
            kurtosis,
            exceedance: self
                .beyond
                .iter()
                .map(|b| if n > 0 { b / n as f64 } else { 0.0 })
                .collect(),
            bins: self.bins.clone(),
            density: density(&self.hist, &self.bins, n as f64),
            nu0: per_second(self.ups),
            nu_peak: per_second(self.peaks),
            peak_bins: self.peak_bins.clone(),
            peak_density: density(&self.peak_hist, &self.peak_bins, self.peaks as f64),
            peaks: self.peaks,
            maxima: self.maxima.clone(),
        }
    }
}

impl crate::stepping::Stepper for LiveRandom {
    fn t(&self) -> f64 {
        self.t
    }

    fn advance(&mut self, duration: f64) -> usize {
        LiveRandom::advance(self, duration, MAX_STEPS)
    }
}
