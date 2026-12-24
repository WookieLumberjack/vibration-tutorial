//! The Fatigue page's live run, `view_models/live_fatigue.py`, which this mirrors: a bracket on a randomly shaken
//! base, its root's stress counted by rainflow as it runs, and the damage it does summed by Miner's rule, against the
//! spectral estimates.
//!
//! **The bracket** (`Bracket`) is two masses on the shaken base: the bracket itself (`arm` kg on its root's stiffness
//! `k_arm`) and a payload on its mount (`payload` kg on `k_mount`), each spring with the damping that gives it a ratio
//! ζ. Its stress is at the root: the root spring's force times `stress_per_newton` (MPa/N).
//!
//! **The run** is Random vibration's (`live_random::LiveRandom`): the base shaken by band-limited random
//! acceleration, stepped exactly, the root spring's force its output, so the stress PSD the run is held to is the
//! prediction's times `stress_per_newton`² (`prediction`), and its spectral moments give the narrow-band and Dirlik
//! damage rates. Every step's stress is fed to a `fatigue::Rainflow`; Miner's sum over what's counted is the damage
//! done. Its knots are the app's generator's, as the Python's are (`core/xoshiro.py`), so a seed runs the same in
//! both.
//!
//! What the reader does: `set_bracket` (the counts restart; the chain changes by its live rules), `set_input` (the
//! counts restart), `set_curve` (nothing restarts: it only weighs what's counted), `reset`, `settle`, `advance`.
//!
//! Checked against `tests/golden/live_fatigue.json` (`tests/fatigue.rs`).

use crate::Result;
use crate::chain::ChainSystem;
use crate::fatigue::{Curve, Rainflow, Rates, dirlik_rate, histogram, miner, narrow_band_rate, rates_of};
use crate::live_random::{Jump, LiveRandom, MAX_STEPS, STRETCH, shaped};
use crate::random_vibration::{Input, Output, Quantity, RandomInput, predict, spectral_moments};

/// g²/Hz from 10 to 250 Hz.
pub const OPENING: RandomInput = RandomInput {
    kind: Input::Base,
    level: 0.02,
    f_lo: 10.0,
    f_hi: 250.0,
    mass: 0,
    edges: 0,
    step: 0.0,
};
pub const CHECK_EVERY: f64 = 0.25; // s between the damage history's points
/// The stress is the root spring's force.
pub const ROOT: Output = Output {
    quantity: Quantity::Spring,
    index: 0,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bracket {
    pub arm: f64,               // kg: the bracket, lumped at its middle
    pub payload: f64,           // kg: what it carries
    pub k_arm: f64,             // N/m: the bracket's root
    pub k_mount: f64,           // N/m: the payload's mount
    pub zeta: f64,              // each spring's damping ratio
    pub stress_per_newton: f64, // MPa/N: the root's stress per newton of its spring's force
}

impl Default for Bracket {
    fn default() -> Self {
        Self {
            arm: 2.0,
            payload: 1.0,
            k_arm: 4e5,
            k_mount: 4e4,
            zeta: 0.02,
            stress_per_newton: 0.25,
        }
    }
}

impl Bracket {
    /// The chain: the bracket on its root over the base, the payload on its mount over the bracket; each damper
    /// 2ζ√(k m), m what its spring carries.
    pub fn system(&self) -> Result<ChainSystem> {
        let c_arm = 2.0 * self.zeta * (self.k_arm * (self.arm + self.payload)).sqrt();
        let c_mount = 2.0 * self.zeta * (self.k_mount * self.payload).sqrt();
        ChainSystem::new(
            vec![self.arm, self.payload],
            vec![self.k_arm, self.k_mount],
            vec![c_arm, c_mount],
            vec![0.0; 2],
            1.0,
        )
    }
}

/// The stress the run is held to: its PSD (MPa²/Hz) on f (Hz), its rates, and the damage rates (per second) by the
/// narrow-band formula and by Dirlik's.
#[derive(Clone, Debug, PartialEq)]
pub struct Spectral {
    pub f: Vec<f64>,
    pub psd: Vec<f64>,
    pub rates: Rates,
    pub narrow_band: f64,
    pub dirlik: f64,
}

/// The stress a run of this bracket under this shaking is held to (the input as a run shapes it): the root force's
/// exact PSD scaled to stress, its rates and the two spectral damage rates. No run needed (a problem's).
pub fn spectral(bracket: &Bracket, inp: &RandomInput, curve: &Curve) -> Result<Spectral> {
    let p = predict(&bracket.system()?, &shaped(inp), &ROOT, None)?;
    Ok(spectral_of(bracket, curve, &p.f, &p.psd))
}

fn spectral_of(bracket: &Bracket, curve: &Curve, f: &[f64], force_psd: &[f64]) -> Spectral {
    let s2 = bracket.stress_per_newton * bracket.stress_per_newton;
    let psd: Vec<f64> = force_psd.iter().map(|g| s2 * g).collect();
    let rates = rates_of(spectral_moments(f, &psd));
    Spectral {
        f: f.to_vec(),
        psd,
        rates,
        narrow_band: narrow_band_rate(&rates, curve),
        dirlik: dirlik_rate(&rates, curve),
    }
}

/// The run (see the module).
pub struct LiveFatigue {
    pub bracket: Bracket,
    pub curve: Curve,
    pub random: LiveRandom,
    pub edits: Vec<f64>, // when the reader changed the bracket or the shaking (the trace's marks)
    pub rainflow: Rainflow,
    pub started: f64, // when this count began (a stress factor alone restarts it, not the run's)
    pub checks: Vec<(f64, usize)>, // (t, cycles closed by then): the damage's history
}

impl LiveFatigue {
    pub fn new(bracket: Bracket, inp: RandomInput, curve: Curve, seed: u64) -> Result<Self> {
        let random = LiveRandom::new(&bracket.system()?, Some(inp), Some(ROOT), None, STRETCH, seed);
        let mut live = Self {
            bracket,
            curve,
            random,
            edits: Vec::new(),
            rainflow: Rainflow::new(),
            started: 0.0,
            checks: Vec::new(),
        };
        live.restart();
        Ok(live)
    }

    // ------------------------------------------------------------- the run's
    pub fn t(&self) -> f64 {
        self.random.t
    }

    pub fn input(&self) -> &RandomInput {
        &self.random.input
    }

    pub fn jumps(&self) -> &[Jump] {
        &self.random.jumps
    }

    pub fn step_size(&self) -> f64 {
        self.random.step_size()
    }

    /// Count from now: the rainflow and the damage (the run restarted its own counts).
    fn restart(&mut self) {
        self.rainflow = Rainflow::new();
        self.started = self.random.t;
        self.checks = vec![(self.started, 0)];
    }

    pub fn reset(&mut self) {
        self.random.reset();
        self.edits.clear();
        self.restart();
    }

    pub fn settle(&mut self) {
        self.random.settle();
        self.restart();
    }

    /// Run on by `duration` s, in at most `most` steps: the steps taken.
    pub fn advance(&mut self, duration: f64, most: usize) -> usize {
        let steps = self.random.advance(duration, most.min(MAX_STEPS));
        if steps > 0 {
            let tr = &self.random.trace; // its newest `steps` rows are this advance's (column 0 the root's force)
            let from = tr.len().saturating_sub(steps);
            let s = self.bracket.stress_per_newton;
            let stress: Vec<f64> = tr.column(0, from).iter().map(|f| s * f).collect();
            self.rainflow.add(&stress);
            if self.t() >= self.checks.last().map_or(0.0, |c| c.0) + CHECK_EVERY {
                self.checks.push((self.t(), self.rainflow.ranges.len()));
            }
        }
        steps
    }

    // ------------------------------------------------------------- what the reader changes
    pub fn set_bracket(&mut self, bracket: Bracket) -> Result<()> {
        if bracket == self.bracket {
            return Ok(());
        }
        let system = bracket.system()?;
        self.bracket = bracket;
        self.random.set_system(&system);
        self.edited();
        self.restart(); // the stress factor too: another bracket's stress
        Ok(())
    }

    pub fn set_input(&mut self, inp: &RandomInput) {
        if shaped(inp) == self.random.input {
            return;
        }
        self.random.set_input(inp);
        self.edited();
        self.restart();
    }

    fn edited(&mut self) {
        let t = self.t();
        if self.edits.last().is_none_or(|last| t - last > 0.05) {
            self.edits.push(t); // a drag's run of changes is one mark
        }
    }

    pub fn set_curve(&mut self, curve: Curve) {
        self.curve = curve;
    }

    // ------------------------------------------------------------- what's drawn
    /// Seconds counted since the last change.
    pub fn counted_for(&self) -> f64 {
        self.t() - self.started
    }

    /// The stress ranges (MPa) and their counts (1 a cycle, ½ a half) since the last change.
    pub fn counted(&self, residue: bool) -> (Vec<f64>, Vec<f64>) {
        self.rainflow.counted(residue)
    }

    pub fn cycles(&self) -> f64 {
        self.counted(true).1.iter().sum()
    }

    /// Miner's sum over what's counted, the open half cycles in.
    pub fn damage(&self) -> f64 {
        let (ranges, counts) = self.counted(true);
        miner(&ranges, &counts, &self.curve)
    }

    /// The damage counted per second since the last change (0 before a second).
    pub fn damage_rate(&self) -> f64 {
        let seconds = self.counted_for();
        if seconds >= 1.0 { self.damage() / seconds } else { 0.0 }
    }

    /// The counted cycles in each range bin.
    pub fn histogram(&self, edges: &[f64]) -> Vec<f64> {
        let (ranges, counts) = self.counted(true);
        histogram(&ranges, &counts, edges)
    }

    /// The root's stress (MPa) over the last `seconds`.
    pub fn stress_trace(&self, seconds: f64) -> (Vec<f64>, Vec<f64>) {
        let tr = &self.random.trace;
        let from = tr.window_start(seconds);
        let s = self.bracket.stress_per_newton;
        (
            tr.t[from..].to_vec(),
            tr.column(0, from).iter().map(|f| s * f).collect(),
        )
    }

    /// The stress the run is held to: the root force's exact PSD scaled to stress, its rates and the two spectral
    /// damage rates.
    pub fn prediction(&self) -> Spectral {
        let p = &self.random.prediction;
        spectral_of(&self.bracket, &self.curve, &p.f, &p.psd)
    }

    /// (seconds counted, Miner's sum of the cycles closed by then), every `CHECK_EVERY` s and now (the open half
    /// cycles left out until now's).
    pub fn damage_history(&self) -> (Vec<f64>, Vec<f64>) {
        let rf = &self.rainflow;
        let mut total = vec![0.0];
        for (r, c) in rf.ranges.iter().zip(&rf.counts) {
            let last = *total.last().expect("started at 0");
            total.push(last + c / self.curve.cycles(*r));
        }
        let mut t: Vec<f64> = self.checks.iter().map(|c| c.0 - self.started).collect();
        let mut d: Vec<f64> = self.checks.iter().map(|c| total[c.1]).collect();
        t.push(self.t() - self.started);
        d.push(self.damage());
        (t, d)
    }

    /// The two masses' displacements and velocities, then the base's (m, m/s).
    pub fn state(&self) -> Vec<f64> {
        let n = self.random.n();
        self.random.x[..2 * n + 2].to_vec()
    }

    /// The two masses' accelerations now (m/s²).
    pub fn acceleration(&self) -> Vec<f64> {
        self.random.accelerations()
    }
}
