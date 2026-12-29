//! The Virtual modal test's state, `view_models/modal_test.py`'s `ModalTestState`: Defaults, the trials and the
//! problems share it. The chain (empty: the one the page follows) with friction on every mass, the test (the
//! exciter, the mass it acts on, the accelerometers, the hammer's tip and blow), the analyzer (the block, the
//! averages, the window, the estimator, the noise on each channel), the extraction (its method, LSCF's order, the
//! exponential window's damping taken off, complex or real modes, the mode whose shape is drawn), the response
//! shown, the run's speed and the tab. A trial leaves to the chain what it doesn't set (`at` and `shown` count from
//! the end when negative; `window` None is the exciter's usual one); `resolve` works them out. The trials
//! themselves, their notes and predictions are the export's (`native/data/test_page.json`).

use crate::Result;
use crate::chain::ChainSystem;
use crate::identification::Method;
use crate::live_modal_test::{BLOCKS, Exciter, LiveModalTest, Measurement};
use crate::measurement::{Estimator, Processing, Window};

pub const TAB_MEASUREMENT: usize = 0;
pub const TAB_MODES: usize = 1;
pub const TAB_STABILIZATION: usize = 2;
pub const TAB_THEORY: usize = 3;
pub const WINDOWS: [Window; 3] = [Window::Rectangular, Window::Hann, Window::ForceExponential];
pub const SPEEDS: [f64; 5] = [1.0, 3.0, 10.0, 30.0, 100.0];
/// LSCF's highest order, by default.
pub const ORDER: usize = 30;

/// The window each exciter is measured with unless a state says otherwise.
pub fn usual_window(exciter: Exciter) -> Window {
    match exciter {
        Exciter::Hammer => Window::ForceExponential,
        Exciter::Random => Window::Hann,
        Exciter::Burst => Window::Rectangular,
    }
}

/// The page's state, and a trial (see the module).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct ModalTestState {
    pub name: String,
    pub note: String,
    pub masses: Vec<f64>, // the chain; empty: the one the page follows
    pub springs: Vec<f64>,
    pub dampers: Vec<f64>,
    pub exciter: Exciter,
    /// The mass struck or shaken (from the end when negative).
    pub at: i64,
    /// The masses with an accelerometer (from the end when negative); empty: every mass.
    pub sensors: Vec<i64>,
    /// ms: the hammer's blow.
    pub tip: f64,
    /// N: its peak.
    pub blow: f64,
    pub block: usize,
    pub averages: usize,
    /// None: the exciter's usual one.
    pub window: Option<Window>,
    /// %: the exponential window's value at the block's end (100: the force window alone).
    pub exp_end: f64,
    pub estimator: Estimator,
    /// % of the channel's peak.
    pub force_noise: f64,
    pub response_noise: f64,
    /// The response shown (a sensor's mass; from the end when negative).
    pub shown: i64,
    pub method: Method,
    pub order: usize,
    /// The exponential window's damping taken off the poles.
    pub correct: bool,
    /// The modes fitted as real ones (each mode's constants real), not complex.
    pub real: bool,
    /// The identified mode whose shape is drawn, counted up from the lowest.
    pub shape: usize,
    /// N on every mass.
    pub friction: f64,
    pub speed: f64,
    pub tab: usize,
}

impl Default for ModalTestState {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            masses: vec![],
            springs: vec![],
            dampers: vec![],
            exciter: Exciter::Hammer,
            at: -1,
            sensors: vec![],
            tip: 50.0,
            blow: 100.0,
            block: 4096,
            averages: 5,
            window: None,
            exp_end: 100.0,
            estimator: Estimator::H1,
            force_noise: 0.0,
            response_noise: 0.0,
            shown: -1,
            method: Method::Lscf,
            order: ORDER,
            correct: true,
            real: false,
            shape: 1,
            friction: 0.0,
            speed: 30.0,
            tab: TAB_MEASUREMENT,
        }
    }
}

impl ModalTestState {
    /// The state's chain, friction on every mass, or None if it leaves it to the page.
    pub fn chain(&self) -> Option<ChainSystem> {
        if self.masses.is_empty() {
            return None;
        }
        let n = self.masses.len();
        ChainSystem::new(
            self.masses.clone(),
            self.springs.clone(),
            self.dampers.clone(),
            vec![self.friction; n],
            1.0,
        )
        .ok()
    }

    /// The state's chain, which it holds.
    pub fn system(&self) -> ChainSystem {
        self.chain().expect("a state that holds its chain")
    }

    /// The state with `system`'s masses, springs and dampers.
    pub fn with_system(&self, system: &ChainSystem) -> Self {
        Self {
            masses: system.masses().to_vec(),
            springs: system.stiffness().to_vec(),
            dampers: system.damping().to_vec(),
            ..self.clone()
        }
    }
}

/// The sensors as `resolve` leaves them, counted on n masses (empty: every mass).
fn sensors_on(sensors: &[i64], n: usize) -> Vec<usize> {
    let mut out: Vec<usize> = sensors.iter().map(|i| i.rem_euclid(n as i64) as usize).collect();
    out.sort();
    out.dedup();
    out
}

/// The state with the chain and everything a trial left to it worked out (see the module).
pub fn resolve(s: &ModalTestState, system: &ChainSystem) -> ModalTestState {
    let n = system.n();
    let mut system = system.clone();
    if s.friction > 0.0 && !system.friction().iter().any(|f| *f > 0.0) {
        system = ChainSystem::new(
            system.masses().to_vec(),
            system.stiffness().to_vec(),
            system.damping().to_vec(),
            vec![s.friction; n],
            1.0,
        )
        .expect("the chain with friction");
    }
    let sensors = sensors_on(&s.sensors, n);
    let every: Vec<usize> = if sensors.is_empty() {
        (0..n).collect()
    } else {
        sensors.clone()
    };
    let mut shown = s.shown.rem_euclid(n as i64) as usize;
    if !every.contains(&shown) {
        shown = *every.last().expect("a mass");
    }
    let mut block = BLOCKS[0];
    for b in BLOCKS {
        if (b as f64 - s.block as f64).abs() < (block as f64 - s.block as f64).abs() {
            block = b;
        }
    }
    ModalTestState {
        friction: if n > 0 {
            system.friction().iter().copied().fold(f64::NEG_INFINITY, f64::max)
        } else {
            0.0
        },
        at: s.at.rem_euclid(n as i64),
        sensors: sensors.iter().map(|&i| i as i64).collect(),
        shown: shown as i64,
        window: Some(s.window.unwrap_or(usual_window(s.exciter))),
        block,
        ..s.with_system(&system)
    }
}

/// The test a resolved state measures.
pub fn measurement(s: &ModalTestState) -> Measurement {
    Measurement {
        exciter: s.exciter,
        at: s.at.max(0) as usize,
        sensors: s.sensors.iter().map(|&i| i as usize).collect(),
        tip: s.tip / 1000.0,
        blow: s.blow,
        block: s.block,
        averages: s.averages,
        ..Measurement::default()
    }
}

/// How a resolved state processes the blocks.
pub fn processing(s: &ModalTestState) -> Processing {
    Processing {
        window: s.window.expect("a resolved state"),
        exp_end: s.exp_end / 100.0,
        estimator: s.estimator,
        force_noise: s.force_noise / 100.0,
        response_noise: s.response_noise / 100.0,
    }
}

/// A run of a resolved state, from rest.
pub fn live(s: &ModalTestState, seed: u64) -> Result<LiveModalTest> {
    LiveModalTest::new(s.system(), measurement(s), processing(s), seed)
}

/// The run changed to a resolved state as it runs (`LiveModalTest`'s rules).
pub fn configure(run: &mut LiveModalTest, s: &ModalTestState) -> Result<()> {
    run.set_system(s.system())?;
    run.set_measurement(measurement(s))?;
    run.set_processing(processing(s));
    Ok(())
}
