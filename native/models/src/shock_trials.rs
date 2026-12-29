//! Shock and earthquakes' state, `view_models/shock.py`'s `ShockState`, `nice`, `duration_for`, `building`, `design`,
//! `resolve`, `shot`, `zeta`, `live`, `configure` and `fire`: Defaults, the trials and the problems share the state.
//! The building (the chain the page follows, or a trial's; on bearings or not), the shot (a classical pulse: its
//! shape, peak and duration, the duration left to the building by default; or an earthquake matched to a design
//! spectrum: its peak ground acceleration, ground type, ζ and record), the row's Q and where it stands (the table, or
//! a floor), the picked oscillator, the rule the Building tab combines the modes by, the run's speed and the tab.
//! The trials themselves, their notes and predictions are the export's (`native/data/shock_page.json`).

use crate::Result;
use crate::chain::ChainSystem;
use crate::live_shock::{LiveShock, Shot, row};
use crate::seismic::{Design, GROUND, Rule, on_bearings};
use crate::shock::{Pulse, SHAPES, Shape};
use crate::variability::chain_modes;

pub const TAB_SPECTRUM: usize = 0;
pub const TAB_BUILDING: usize = 1;
pub const TAB_DESIGN: usize = 2;
pub const TAB_THEORY: usize = 3;
pub const SPEEDS: [f64; 5] = [0.01, 0.03, 0.1, 0.3, 1.0];
pub const BEARINGS: (f64, f64) = (0.06, 0.15); // the bearings' stiffness over the stories' mean, and their ζ
pub const ROW_LAST: usize = 11; // the row's last oscillator, from 0

/// The page's inputs: the classical pulses' names, then "Earthquake" (`INPUTS`).
pub fn inputs() -> Vec<&'static str> {
    SHAPES
        .into_iter()
        .filter(|s| s.classical())
        .map(Shape::name)
        .chain(["Earthquake"])
        .collect()
}

/// The page's state, and a trial (see the module).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct ShockState {
    pub name: String,
    pub note: String,
    pub masses: Vec<f64>, // the building; empty: the chain the page follows
    pub springs: Vec<f64>,
    pub dampers: Vec<f64>,
    pub shape: Shape,
    pub quake: bool,           // an earthquake instead of the pulse
    pub peak: f64,             // the pulse's, g
    pub duration: Option<f64>, // the pulse's, ms; None: from the building (`duration_for`)
    pub q: f64,                // the row's Q = 1/2ζ
    pub pga: f64,              // the earthquake's peak ground acceleration a_g, g
    pub ground: usize,         // its ground type, an index into GROUND
    pub zeta_design: f64,      // its design spectrum's ζ, %
    pub record: u64,           // which of the records matched to it
    pub mount: usize,          // where the row stands: 0 the table, k floor k
    pub bearings: bool,        // the building on a slab on bearings
    pub rule: Rule,            // the Building tab's
    pub picked: usize,         // the oscillator the free body and the trace show, from 0
    pub tab: usize,
    pub speed: f64,
}

impl Default for ShockState {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            masses: vec![],
            springs: vec![],
            dampers: vec![],
            shape: Shape::HalfSine,
            quake: false,
            peak: 10.0,
            duration: None,
            q: 10.0,
            pga: 0.3,
            ground: 2,
            zeta_design: 5.0,
            record: 1,
            mount: 0,
            bearings: false,
            rule: Rule::Srss,
            picked: 4,
            tab: TAB_SPECTRUM,
            speed: 0.03,
        }
    }
}

impl ShockState {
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

    /// The state with `system`'s masses, springs and dampers.
    pub fn with_system(&self, system: &ChainSystem) -> Self {
        Self {
            masses: system.masses().to_vec(),
            springs: system.stiffness().to_vec(),
            dampers: system.damping().to_vec(),
            ..self.clone()
        }
    }

    /// The resolved state's pulse duration (ms).
    pub fn ms(&self) -> f64 {
        self.duration.expect("resolved")
    }
}

/// x rounded to 1, 2 or 5 times a power of ten.
pub fn nice(x: f64) -> f64 {
    let e = 10f64.powf(x.log10().floor());
    let mut best = e;
    for m in [1.0, 2.0, 5.0, 10.0] {
        let v = m * e;
        if (v / x).ln().abs() < (best / x).ln().abs() {
            best = v;
        }
    }
    best
}

/// A pulse (ms) that spreads the building's modes across the spectrum: 0.6 of its fastest mode's period, rounded.
pub fn duration_for(chain: &ChainSystem) -> Result<f64> {
    let (f, _) = chain_modes(&chain.linear())?;
    let top = f.iter().fold(0.0f64, |a, v| a.max(*v));
    Ok(1000.0 * nice(0.6 / top))
}

/// The building the table carries: the chain (the state's, or the page's), on bearings if it says so (a slab as
/// heavy as a floor on bearings BEARINGS' share as stiff as a story, at their ζ).
pub fn building(s: &ShockState, chain: &ChainSystem) -> Result<ChainSystem> {
    let chain = s.chain().unwrap_or_else(|| chain.clone()).linear();
    if !s.bearings {
        return Ok(chain);
    }
    let (ratio, zeta) = BEARINGS;
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    on_bearings(&chain, mean(chain.masses()), ratio * mean(chain.stiffness()), zeta)
}

pub fn design(s: &ShockState) -> Design {
    Design {
        pga_g: s.pga,
        ground: s.ground.min(GROUND.len() - 1),
        zeta: s.zeta_design / 100.0,
    }
}

/// The state with its numbers: the duration from the building if left to it, the counts within range.
pub fn resolve(s: &ShockState, chain: &ChainSystem) -> Result<ShockState> {
    let b = building(s, chain)?;
    let mut s = ShockState {
        mount: s.mount.min(b.n()),
        picked: s.picked.min(ROW_LAST),
        ground: s.ground.min(GROUND.len() - 1),
        q: s.q.max(0.5),
        ..s.clone()
    };
    if s.duration.is_none() {
        s.duration = Some(duration_for(&s.chain().unwrap_or_else(|| chain.clone()))?);
    }
    Ok(s)
}

pub fn shot(s: &ShockState) -> Shot {
    Shot {
        pulse: Pulse {
            shape: s.shape,
            peak: s.peak,
            duration: s.ms() / 1000.0,
            ..Pulse::default()
        },
        quake: s.quake,
        design: design(s),
        seed: s.record,
    }
}

pub fn zeta(s: &ShockState) -> f64 {
    1.0 / (2.0 * s.q)
}

fn mount(s: &ShockState) -> Option<usize> {
    (s.mount > 0).then(|| s.mount - 1)
}

/// A new run for the (resolved) state: at rest, nothing fired.
pub fn live(s: &ShockState, chain: &ChainSystem) -> Result<LiveShock> {
    let freqs = row(&shot(s), crate::live_shock::ROW);
    LiveShock::new(&building(s, chain)?, Some(&freqs), zeta(s), mount(s))
}

/// The settings changed as it runs: the building, the row (its span follows the shot's) and its mount.
pub fn configure(run: &mut LiveShock, s: &ShockState, chain: &ChainSystem) -> Result<()> {
    run.set_building(&building(s, chain)?)?;
    run.set_row(&row(&shot(s), crate::live_shock::ROW), Some(zeta(s)))?;
    run.set_mount(mount(s))
}

pub fn fire(run: &mut LiveShock, s: &ShockState) -> Result<()> {
    run.fire(shot(s))
}
