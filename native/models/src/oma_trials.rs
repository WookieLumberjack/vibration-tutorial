//! Operational modal analysis's state, `view_models/oma.py`'s `OmaState`: Defaults, the trials and the problems
//! share it. The chain (empty: the one the page follows), the ambient forces (every mass or one, white or low-passed
//! at a corner, a machine's sine on m1), the accelerometers, the record's length, Welch's block, the sensors' noise,
//! the mode whose EFDD is drawn, the run's speed and the tab. A trial's `machine` ("between" modes 1 and 2, "near":
//! 2 % above mode 2) is worked out from the chain by `resolve`. The trials themselves, their notes and predictions
//! are the export's (`native/data/oma_page.json`).

use crate::Result;
use crate::chain::ChainSystem;
use crate::live_oma::{Ambient, BLOCKS, LiveOma, OmaProcessing};
use crate::modal::modal_analysis;
use crate::oma::Colour;
use crate::signals::FILTER_RATIO;

pub const TAB_SPECTRUM: usize = 0;
pub const TAB_MODES: usize = 1;
pub const TAB_STABILIZATION: usize = 2;
pub const TAB_THEORY: usize = 3;
pub const SPEEDS: [f64; 6] = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0];
pub const LEVEL: f64 = 1.0; // N RMS: each random force's
pub const SEED: u64 = 3; // the page's first record

/// The page's state, and a trial (see the module).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct OmaState {
    pub name: String,
    pub note: String,
    pub masses: Vec<f64>, // the chain; empty: the one the page follows
    pub springs: Vec<f64>,
    pub dampers: Vec<f64>,
    /// Where the random forces act: 0 every mass, i mass i (1-based).
    pub forces: usize,
    pub colour: Colour,
    /// Hz, a low-pass's corner.
    pub corner: f64,
    /// A machine's sine on m1 (0: none).
    pub machine_hz: f64,
    /// N, its amplitude.
    pub machine_force: f64,
    /// The masses with an accelerometer (counted from the end when negative); empty: every mass.
    pub sensors: Vec<i64>,
    /// s, the record's length.
    pub duration: f64,
    pub block: usize,
    /// % of each channel's RMS.
    pub noise: f64,
    /// The found mode whose EFDD is drawn, counted up from the lowest.
    pub mode: usize,
    pub speed: f64,
    pub tab: usize,
    /// A trial's machine: "between" modes 1 and 2, or "near" (2 % above mode 2); worked out by `resolve`.
    pub machine: String,
}

impl Default for OmaState {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            masses: vec![],
            springs: vec![],
            dampers: vec![],
            forces: 0,
            colour: Colour::White,
            corner: 1.6,
            machine_hz: 0.0,
            machine_force: 1.0,
            sensors: vec![],
            duration: 3600.0,
            block: 4096,
            noise: 2.0,
            mode: 1,
            speed: 100.0,
            tab: TAB_SPECTRUM,
            machine: String::new(),
        }
    }
}

impl OmaState {
    /// The state's chain, or None if it leaves it to the page.
    pub fn chain(&self) -> Option<ChainSystem> {
        if self.masses.is_empty() {
            return None;
        }
        let n = self.masses.len();
        ChainSystem::new(
            self.masses.clone(),
            self.springs.clone(),
            self.dampers.clone(),
            vec![0.0; n],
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

/// The state with the chain and everything a trial left to it worked out.
pub fn resolve(s: &OmaState, system: &ChainSystem) -> OmaState {
    let n = system.n();
    let mut machine_hz = s.machine_hz;
    if !s.machine.is_empty() {
        let f: Vec<f64> = modal_analysis(system)
            .map(|r| r.modes.iter().map(|m| m.fn_hz()).collect())
            .unwrap_or_default();
        let f = if f.is_empty() { vec![1.0] } else { f };
        let second = if f.len() > 1 { f[1] } else { 2.0 * f[0] };
        let hz = if s.machine == "between" {
            (f[0] + second) / 2.0
        } else {
            1.02 * second
        };
        machine_hz = round_to(hz, 3);
    }
    let mut sensors: Vec<i64> = s.sensors.iter().map(|i| i.rem_euclid(n as i64)).collect();
    sensors.sort();
    sensors.dedup();
    // the nearest block, the first on a tie (Python's `min` by distance)
    let block = BLOCKS
        .iter()
        .copied()
        .min_by(|a, b| {
            (*a as f64 - s.block as f64)
                .abs()
                .total_cmp(&(*b as f64 - s.block as f64).abs())
        })
        .expect("blocks");
    OmaState {
        forces: s.forces.min(n),
        sensors,
        block,
        machine_hz,
        machine: String::new(),
        ..s.with_system(system)
    }
}

/// Python's `round(x, digits)` (a frequency, never on a tie).
fn round_to(x: f64, digits: i32) -> f64 {
    let scale = 10f64.powi(digits);
    (x * scale).round_ties_even() / scale
}

pub fn ambient(s: &OmaState) -> Ambient {
    Ambient {
        at: (s.forces > 0).then(|| s.forces - 1),
        colour: s.colour,
        corner_hz: s.corner,
        level: LEVEL,
        machine_hz: s.machine_hz,
        machine_force: s.machine_force,
        sensors: s.sensors.iter().map(|&i| i as usize).collect(),
        duration: s.duration,
    }
}

pub fn processing(s: &OmaState) -> OmaProcessing {
    OmaProcessing {
        block: s.block,
        noise: s.noise / 100.0,
    }
}

/// A run of a resolved state, from rest.
pub fn live(s: &OmaState, seed: u64) -> Result<LiveOma> {
    LiveOma::new(&s.system(), ambient(s), processing(s), seed)
}

/// The run changed to a resolved state as it runs (`LiveOma`'s rules).
pub fn configure(run: &mut LiveOma, s: &OmaState) -> Result<()> {
    run.set_system(&s.system())?;
    run.set_ambient(&ambient(s))?;
    run.set_processing(processing(s));
    Ok(())
}

/// The band the filters pass, where the modes are looked for.
pub fn band(live: &LiveOma) -> (f64, f64) {
    (0.0, live.fs / FILTER_RATIO)
}
