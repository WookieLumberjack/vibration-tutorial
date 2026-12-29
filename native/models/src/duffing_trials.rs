//! The Duffing & Mathieu page's state, `view_models/duffing.py`'s `DuffingTrial`, and what it makes: the oscillator's
//! parameters and excitation (`params`, `excitation`, `oscillator`), the frequencies shown and swept (`span`), the
//! grips. Its trials are the export's (`native/data/duffing_page.json`); a trial's prediction is the trial box's, so
//! the state has no `predict`.

use crate::duffing::{Duffing, Sweep};
use crate::grips::Grip;
use crate::live_duffing::{Excitation, Mode, Params, oscillator};

pub const TAB_RESPONSE: usize = 0;
pub const TAB_PHASE: usize = 1;
pub const TAB_CHART: usize = 2;
pub const MODES: [Mode; 3] = [Mode::Free, Mode::Drive, Mode::Pump];
pub const MODE_NAMES: [&str; 3] = ["Free: pluck it", "Drive the mass", "Pump the spring"];
pub const SWEEPS: [Sweep; 5] = [Sweep::Hold, Sweep::Up, Sweep::Down, Sweep::UpDown, Sweep::DownUp];
pub const SWEEP_NAMES: [&str; 5] = ["Hold", "Up", "Down", "Up, then down", "Down, then up"];
pub const SWEEP_TIME: f64 = 120.0; // s a leg
pub const GROWTH_TOP: f64 = 0.15; // σ / ω_n where the chart's color saturates
pub const JUMP_FLOOR: f64 = 0.05; // of the pumped curve's peak: a swing smaller than this is rest, to the jump detector
pub const SECTION_POINTS: usize = 4000; // Poincaré dots kept
pub const PHASE_CYCLES: usize = 3; // drive cycles of path in the phase plane (a free swing's: its natural periods)

/// The frequencies shown and swept, × f_n.
pub fn spans(mode: Mode) -> (f64, f64) {
    match mode {
        Mode::Pump => (1.5, 2.6),
        _ => (0.6, 1.9),
    }
}

/// The grips on the mass, the spring and the damper (`GRIPS`).
pub fn grips() -> [Grip; 3] {
    [
        Grip::new("mass", 0.05, 50.0, 0.5, 0.0),
        Grip::new("stiffness", 10.0, 1e4, 0.5, 0.0),
        Grip::new("damping", 0.01, 100.0, 0.5, 0.011),
    ]
}

/// The page's settings, as a trial sets them; a trial also starts the run its way: a sweep (`sweep`), a pluck from
/// `pluck_mm`, or a hand putting the mass on harmonic balance's upper branch (`upper`).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct DuffingState {
    pub name: String,
    pub note: String,
    pub mode: Mode,
    pub mass: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub cubic: f64,
    pub force: f64,
    pub pump: f64,
    pub freq_hz: f64,
    pub sweep: Sweep,
    pub pluck_mm: f64,
    pub upper: bool,
    pub theory: bool,
    pub tab: usize,
}

impl Default for DuffingState {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            mode: Mode::Drive,
            mass: 1.0,
            stiffness: 400.0,
            damping: 1.0,
            cubic: 1e5,
            force: 2.0,
            pump: 0.3,
            freq_hz: 3.0,
            sweep: Sweep::Hold,
            pluck_mm: 0.0,
            upper: false,
            theory: false,
            tab: TAB_RESPONSE,
        }
    }
}

impl DuffingState {
    pub fn params(&self) -> Params {
        Params {
            mass: self.mass,
            stiffness: self.stiffness,
            damping: self.damping,
            cubic: self.cubic,
        }
    }

    pub fn excitation(&self) -> Excitation {
        Excitation {
            mode: self.mode,
            force: self.force,
            pump: self.pump,
            freq_hz: self.freq_hz,
        }
    }

    /// The `Duffing` as it runs: the force only when driven, the pump only when pumped.
    pub fn oscillator(&self) -> Duffing {
        oscillator(&self.params(), &self.excitation())
    }
}

/// The small swing's natural frequency (Hz); with no linear spring, the backbone's at 10 mm.
pub fn natural_hz(p: &Params) -> f64 {
    if p.stiffness > 0.0 {
        p.natural_hz()
    } else {
        Duffing {
            mass: p.mass,
            stiffness: 0.0,
            damping: p.damping,
            cubic: p.cubic,
            ..Duffing::default()
        }
        .backbone_hz(0.01)
    }
}

/// The frequencies shown and swept: `spans` × the natural frequency, widened to take in `freq_hz` (the state's if
/// None).
pub fn span(state: &DuffingState, freq_hz: Option<f64>) -> (f64, f64) {
    let fn_ = natural_hz(&state.params());
    let (lo, hi) = spans(state.mode);
    let f = freq_hz.unwrap_or(state.freq_hz);
    ((lo * fn_).min(0.95 * f), (hi * fn_).max(1.05 * f))
}

// The trials' plain form (`plain`).
crate::plain_by_name!(Sweep, all SWEEPS);
