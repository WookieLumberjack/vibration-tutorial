//! Active control's state, `view_models/active_control.py`'s `ControlState`, `resolve`, `control`, `disturbance`,
//! `live`, `configure` and `Landed`: Defaults, the trials and the problems share the state. The chain (empty: the one
//! the page follows), the loop (the sensor's and the actuator's masses, what's fed back, the gain, the lags, the
//! actuator's limit, on or off), the disturbance (a tap, a sine force on a mass, the floor; the drive's frequency),
//! the absorber, the response watched, the run's speed and the tab. `resolve` turns its relative settings (the last
//! mass, mode 1's frequency) into the chain's. The trials themselves, their notes and predictions are the export's
//! (`native/data/active_control_page.json`).

use crate::Result;
use crate::active_control::{Law, TWO_PI, chain_modes};
use crate::chain::ChainSystem;
use crate::live_control::{CAPACITY, Control, DampingPoint, Disturbance, Kind, LiveControl};
use crate::text::number as sig;

pub const TAB_DAMPING: usize = 0;
pub const TAB_LOCUS: usize = 1;
pub const TAB_RESPONSE: usize = 2;
pub const TAB_THEORY: usize = 3;
pub const SPEEDS: [f64; 5] = [0.1, 0.3, 1.0, 3.0, 10.0];
pub const TRACE_S: f64 = 8.0; // s of the run the traces show
pub const COLORS: usize = 8; // the themes' mode and mass colors
pub const FORCE: f64 = 1.0; // N, a sine's amplitude
pub const FLOOR_MOTION: f64 = 0.001; // m, the floor's
pub const IMPULSE: f64 = 0.05; // N·s, a tap's
pub const POSITION_SCALE: f64 = 20.0; // a position gain's range over a velocity gain's
pub const SWEEP_POINTS: usize = 18;

/// The page's state, and a trial (see the module).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct ControlState {
    pub name: String,
    pub note: String,
    pub masses: Vec<f64>, // the chain; empty: the one the page follows
    pub springs: Vec<f64>,
    pub dampers: Vec<f64>,
    pub sensor: i64,   // the sensor's mass, from 0 (negative: from the last)
    pub actuator: i64, // the actuator's
    pub law: Law,
    pub gain: f64,   // N·s/m (N/m for Position)
    pub lag_ms: f64, // each lag's time constant
    pub limit: f64,  // N, the actuator's most; 0: no limit
    pub on: bool,
    pub kind: Kind,
    pub mass: i64,       // where a tap and the sine land, from 0 (negative: from the last)
    pub hz: Option<f64>, // the drive's frequency; None: mode 1's
    pub absorber: bool,
    pub ratio: f64, // the absorber's mass, of mode 1's modal mass at the actuator's mass
    pub out: i64,   // the response watched, from 0 (negative: from the last)
    pub speed: f64,
    pub tab: usize,
}

impl Default for ControlState {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            masses: vec![],
            springs: vec![],
            dampers: vec![],
            sensor: -1,
            actuator: -1,
            law: Law::Velocity,
            gain: 20.0,
            lag_ms: 0.0,
            limit: 0.0,
            on: true,
            kind: Kind::Tap,
            mass: -1,
            hz: None,
            absorber: false,
            ratio: 0.05,
            out: -1,
            speed: 1.0,
            tab: TAB_DAMPING,
        }
    }
}

impl ControlState {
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

    /// A resolved state's mass (0-based).
    fn at(i: i64) -> usize {
        usize::try_from(i).expect("resolved")
    }

    pub fn sensor_mass(&self) -> usize {
        Self::at(self.sensor)
    }

    pub fn actuator_mass(&self) -> usize {
        Self::at(self.actuator)
    }

    pub fn driven_mass(&self) -> usize {
        Self::at(self.mass)
    }

    pub fn out_mass(&self) -> usize {
        Self::at(self.out)
    }
}

/// Python's `round(x, 3)`: to three places, the decimal that's nearest the binary value.
pub fn round3(x: f64) -> f64 {
    format!("{x:.3}").parse().expect("a number")
}

/// A mass counted from 0, or from the last when negative, on a chain of n (`_index`).
fn index(i: i64, n: usize) -> i64 {
    if i < 0 {
        i.rem_euclid(n as i64)
    } else {
        i.min(n as i64 - 1)
    }
}

/// The chain's undamped frequencies (Hz), ascending (`ChainSystem.modes()[0]`).
pub fn modes_hz(system: &ChainSystem) -> Result<Vec<f64>> {
    Ok(chain_modes(system)?.0.iter().map(|w| w / TWO_PI).collect())
}

/// The state on `system`: the masses counted from 0, the frequency in Hz.
pub fn resolve(s: &ControlState, system: &ChainSystem) -> Result<ControlState> {
    let n = system.n();
    let hz = match s.hz {
        Some(f) => f,
        None => round3(modes_hz(system)?[0]),
    };
    Ok(ControlState {
        sensor: index(s.sensor, n),
        actuator: index(s.actuator, n),
        mass: index(s.mass, n),
        out: index(s.out, n),
        gain: s.gain.max(0.0),
        lag_ms: s.lag_ms.max(0.0),
        limit: s.limit.max(0.0),
        hz: Some(hz),
        ..s.clone()
    })
}

pub fn control(s: &ControlState) -> Control {
    Control {
        sensor: s.sensor_mass(),
        actuator: s.actuator_mass(),
        gain: s.gain,
        lag: s.lag_ms / 1000.0,
        law: s.law,
        limit: if s.limit > 0.0 { s.limit } else { f64::INFINITY },
        on: s.on,
    }
}

pub fn disturbance(s: &ControlState) -> Disturbance {
    Disturbance {
        kind: s.kind,
        mass: s.driven_mass(),
        freq: s.hz.expect("resolved"),
        force: FORCE,
        floor: FLOOR_MOTION,
        impulse: IMPULSE,
    }
}

/// The run for a resolved state, at rest.
pub fn live(s: &ControlState, system: &ChainSystem) -> Result<LiveControl> {
    LiveControl::new(
        system,
        control(s),
        disturbance(s),
        s.absorber.then_some(s.ratio),
        CAPACITY,
    )
}

/// The run set as `s` (resolved) says, as it runs: each part changed (and marked) only if it differs.
pub fn configure(run: &mut LiveControl, s: &ControlState) -> Result<()> {
    run.set_control(control(s));
    run.set_disturbance(disturbance(s));
    run.set_absorber(s.absorber.then_some(s.ratio))
}

pub fn gain_unit(law: Law) -> &'static str {
    match law {
        Law::Position => "N/m",
        Law::Velocity => "N·s/m",
    }
}

/// NumPy's `geomspace(a, b, n)`.
pub fn geomspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let (la, lb) = (a.log10(), b.log10());
    (0..n)
        .map(|i| match i {
            0 => a,
            _ if i == n - 1 => b,
            _ => 10f64.powf(la + (lb - la) * i as f64 / (n - 1) as f64),
        })
        .collect()
}

/// The gains the locus and the exact damping are worked out over (`LOCUS_GAINS`, scaled for `Position`).
pub fn gains(law: Law) -> Vec<f64> {
    let scale = if law == Law::Position { POSITION_SCALE } else { 1.0 };
    std::iter::once(0.0)
        .chain(geomspace(0.05, 2000.0, 160))
        .map(|g| g * scale)
        .collect()
}

/// The chain's modes, and whether the loop is collocated.
pub fn info(live: &LiveControl) -> Result<String> {
    let hz = modes_hz(&live.system)?;
    let c = live.control;
    let place = if c.sensor == c.actuator {
        format!("Collocated at m{}.", c.sensor + 1)
    } else {
        format!(
            "Measured at m{}, pushed at m{}: not collocated.",
            c.sensor + 1,
            c.actuator + 1
        )
    };
    let modes: Vec<String> = hz.iter().map(|f| sig(*f, 4)).collect();
    Ok(format!("Modes at {} Hz. {place}", modes.join(", ")))
}

/// The taps' points so far: a point replacing one on the same system at the same gain.
#[derive(Clone, Debug, Default)]
pub struct Landed {
    pub points: Vec<DampingPoint>,
}

impl Landed {
    pub fn land(&mut self, point: DampingPoint) {
        self.points.retain(|p| !(p.key == point.key && p.gain == point.gain));
        self.points.push(point);
    }

    pub fn clear(&mut self) {
        self.points.clear();
    }
}

/// The opening: the chain the page follows, collocated at its tip, at rest.
pub fn opening() -> ControlState {
    ControlState::default()
}
