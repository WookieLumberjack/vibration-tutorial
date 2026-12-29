//! The Fatigue page's state (`view_models/fatigue.py`'s `FatigueState`, which its trials, `practice_state()` and
//! `load_setup` all use): the shaking's level, the bracket (its mass, the payload, the root's and the mount's
//! stiffness, the damping), the detail's S–N curve (its slope and its range at two million cycles), the tab and the
//! run's speed. `bracket`, `shaking` and `curve` are what it makes, `live` the run, and `configure` changes the run as
//! it runs, by its rules; `dirlik_hours` (`course/fatigue_trials.py`'s) the life Dirlik gives a setup.
//!
//! Working on it: `tests/fatigue_views.rs` checks it against the Python's golden fixture (`fatigue_views`); the trials
//! themselves are the export's (`native/data/fatigue_page.json`), predictions included.

use crate::Result;
use crate::fatigue::Curve;
use crate::live_fatigue::{Bracket, LiveFatigue, spectral};
use crate::random_vibration::{Input, RandomInput};

pub const TAB_RAINFLOW: usize = 0;
pub const TAB_RANGES: usize = 1;
pub const TAB_DAMAGE: usize = 2;
pub const TAB_THEORY: usize = 3;
pub const SPEEDS: [f64; 10] = [0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]; // the run's, × real time
pub const BAND: (f64, f64) = (10.0, 250.0); // Hz: the shaking's
pub const N_REF: f64 = 2e6; // the cycles the S–N curve's reference range is quoted at
pub const HOUR: f64 = 3600.0;

/// The page's state, and a trial (see the module).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct FatigueState {
    pub name: String,
    pub note: String,
    pub level: f64,   // g²/Hz, from 10 to 250 Hz
    pub arm: f64,     // kg: the bracket
    pub payload: f64, // kg
    pub k_arm: f64,   // kN/m: the bracket's root
    pub k_mount: f64, // kN/m: the payload's mount
    pub zeta: f64,    // %: each spring's damping ratio
    pub b: f64,       // the S–N curve's slope
    pub s_ref: f64,   // MPa: the range the detail survives two million cycles of
    pub tab: usize,
    pub speed: f64, // the run's, × real time
}

impl Default for FatigueState {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            level: 0.02,
            arm: 2.0,
            payload: 1.0,
            k_arm: 400.0,
            k_mount: 40.0,
            zeta: 2.0,
            b: 3.0,
            s_ref: 80.0,
            tab: TAB_DAMAGE,
            speed: 1.0,
        }
    }
}

pub fn bracket(s: &FatigueState) -> Bracket {
    Bracket {
        arm: s.arm,
        payload: s.payload,
        k_arm: 1e3 * s.k_arm,
        k_mount: 1e3 * s.k_mount,
        zeta: s.zeta / 100.0,
        ..Bracket::default()
    }
}

pub fn shaking(s: &FatigueState) -> RandomInput {
    RandomInput {
        kind: Input::Base,
        level: s.level,
        f_lo: BAND.0,
        f_hi: BAND.1,
        mass: 0,
        edges: 0,
        step: 0.0,
    }
}

pub fn curve(s: &FatigueState) -> Curve {
    Curve {
        b: s.b,
        s_ref: s.s_ref,
        n_ref: N_REF,
    }
}

/// The run `s` sets up (seed 1, the Python's).
pub fn live(s: &FatigueState) -> Result<LiveFatigue> {
    LiveFatigue::new(bracket(s), shaking(s), curve(s), 1)
}

/// The run changed to `s` as it runs, by its rules (`LiveFatigue`'s): what differs, and only that.
pub fn configure(run: &mut LiveFatigue, s: &FatigueState) -> Result<()> {
    run.set_bracket(bracket(s))?;
    run.set_input(&shaking(s));
    run.set_curve(curve(s));
    Ok(())
}

/// Dirlik's life (hours) of the bracket `s` sets up.
pub fn dirlik_hours(s: &FatigueState) -> Result<f64> {
    Ok(1.0 / spectral(&bracket(s), &shaking(s), &curve(s))?.dirlik / HOUR)
}
