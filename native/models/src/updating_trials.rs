//! Model updating's state, `view_models/updating.py`'s `UpdatingState`: Defaults, the trials and the problems share
//! it. The structure (empty: the chain the page follows), the test (its source, the masses with a sensor), the
//! model's errors (a factor on each mass, spring and damper; a trial may give them as `changes` and scales, which
//! `resolve` turns into the factors), the test mode both chains are driven at, what an *Update* press fits (the kinds
//! of parameter, shapes and damping, the regularization λ), the run's speed and the tab. The trials themselves, their
//! notes and predictions are the export's (`native/data/updating_page.json`).

use crate::Result;
use crate::chain::ChainSystem;
use crate::live_updating::{Drive, LiveUpdating, Updating};
use crate::model_updating::{Errors, Kind, Residuals, Source, Test, measure};

pub const TAB_CORRELATION: usize = 0;
pub const TAB_SENSORS: usize = 1;
pub const TAB_UPDATING: usize = 2;
pub const TAB_THEORY: usize = 3;
pub const KINDS: [Kind; 3] = [Kind::Spring, Kind::Mass, Kind::Damper];
pub const SPEEDS: [f64; 5] = [0.3, 1.0, 3.0, 10.0, 30.0];
pub const FORCE: f64 = 1.0; // N, the drive's amplitude
pub const SEED: u64 = 1; // the test's first measurement
pub const SHAPE_WEIGHT: f64 = 0.1; // a shape residual against a relative frequency one: the frequencies lead

/// The page's state, and a trial (see the module).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct UpdatingState {
    pub name: String,
    pub note: String,
    pub masses: Vec<f64>, // the chain; empty: the one the page follows
    pub springs: Vec<f64>,
    pub dampers: Vec<f64>,
    pub source: Source,
    /// The masses with a sensor (counted from the end when negative); empty: every mass.
    pub sensors: Vec<i64>,
    /// The model's over the structure's; empty: all 1.
    pub mass_factors: Vec<f64>,
    pub spring_factors: Vec<f64>,
    pub damper_factors: Vec<f64>,
    /// A trial's: (m, k or c, element, factor), over the factors.
    pub changes: Vec<(String, i64, f64)>,
    /// A trial's: every spring's factor times this.
    pub scale_springs: f64,
    pub scale_dampers: f64,
    /// The test mode both chains are driven at (1-based).
    pub mode: usize,
    pub kinds: Vec<Kind>,
    pub shapes: bool,
    pub damping: bool,
    pub regularization: f64,
    pub speed: f64,
    pub tab: usize,
}

impl Default for UpdatingState {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            masses: vec![],
            springs: vec![],
            dampers: vec![],
            source: Source::Exact,
            sensors: vec![],
            mass_factors: vec![],
            spring_factors: vec![],
            damper_factors: vec![],
            changes: vec![],
            scale_springs: 1.0,
            scale_dampers: 1.0,
            mode: 1,
            kinds: vec![Kind::Spring],
            shapes: true,
            damping: false,
            regularization: 0.0,
            speed: 3.0,
            tab: TAB_CORRELATION,
        }
    }
}

impl UpdatingState {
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

    /// The model's errors on a chain of n: the factors, then the changes and the scales.
    pub fn errors(&self, n: usize) -> Errors {
        let factors = |given: &[f64]| (0..n).map(|i| given.get(i).copied().unwrap_or(1.0)).collect::<Vec<_>>();
        let mut e = Errors {
            mass: factors(&self.mass_factors),
            stiffness: factors(&self.spring_factors),
            damping: factors(&self.damper_factors),
        };
        for (kind, i, f) in &self.changes {
            let at = (i.rem_euclid(n as i64) as usize).min(n - 1);
            match kind.as_str() {
                "m" => e.mass[at] = *f,
                "k" => e.stiffness[at] = *f,
                _ => e.damping[at] = *f,
            }
        }
        for v in &mut e.stiffness {
            *v *= self.scale_springs;
        }
        for v in &mut e.damping {
            *v *= self.scale_dampers;
        }
        e
    }
}

fn factors(a: &[f64]) -> Vec<f64> {
    if a.iter().all(|v| *v == 1.0) {
        vec![]
    } else {
        a.to_vec()
    }
}

/// The state with the chain and everything a trial left to it worked out: the errors as factors, the sensors
/// 0-based on this chain.
pub fn resolve(s: &UpdatingState, system: &ChainSystem) -> UpdatingState {
    let n = system.n();
    let e = s.errors(n);
    let mut sensors: Vec<i64> = s.sensors.iter().map(|i| i.rem_euclid(n as i64)).collect();
    sensors.sort();
    sensors.dedup();
    UpdatingState {
        sensors: if sensors.len() == n { vec![] } else { sensors },
        mass_factors: factors(&e.mass),
        spring_factors: factors(&e.stiffness),
        damper_factors: factors(&e.damping),
        changes: vec![],
        scale_springs: 1.0,
        scale_dampers: 1.0,
        mode: s.mode.max(1),
        kinds: KINDS.iter().copied().filter(|k| s.kinds.contains(k)).collect(),
        ..s.with_system(system)
    }
}

/// The masses with a sensor.
pub fn mask(s: &UpdatingState, n: usize) -> Vec<bool> {
    if s.sensors.is_empty() {
        return vec![true; n];
    }
    let mut m = vec![false; n];
    for &i in &s.sensors {
        m[i.rem_euclid(n as i64) as usize] = true;
    }
    m
}

/// The structure measured as the state says.
pub fn measured(s: &UpdatingState, seed: u64) -> Result<Test> {
    let system = s.system();
    measure(&system, s.source, mask(s, system.n()), seed, None)
}

pub fn updating(s: &UpdatingState) -> Updating {
    Updating {
        kinds: s.kinds.clone(),
        residuals: Residuals {
            shapes: s.shapes,
            damping: s.damping,
            shape_weight: SHAPE_WEIGHT,
        },
        regularization: s.regularization,
    }
}

pub fn drive(s: &UpdatingState) -> Drive {
    Drive {
        mode: s.mode.saturating_sub(1),
        force: FORCE,
    }
}

/// A run of a resolved state, from rest (`test`: one measured already, else measured here).
pub fn live(s: &UpdatingState, test: Option<Test>) -> Result<LiveUpdating> {
    let system = s.system();
    let test = match test {
        Some(t) => t,
        None => measured(s, SEED)?,
    };
    LiveUpdating::new(&system, &s.errors(system.n()), test, drive(s), updating(s))
}

/// The run changed to a resolved state as it runs (`LiveUpdating`'s rules): the test stays the page's.
pub fn configure(run: &mut LiveUpdating, s: &UpdatingState) -> Result<()> {
    run.set_errors(&s.errors(run.n()))?;
    run.set_drive(drive(s))?;
    run.set_updating(updating(s));
    Ok(())
}

/// The model's errors as a state's factors: (masses, springs, dampers).
pub fn errors_fields(e: &Errors) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    (factors(&e.mass), factors(&e.stiffness), factors(&e.damping))
}

/// The opening: the model's k3 30 % too stiff, so there is something to see and to update.
pub fn opening() -> UpdatingState {
    UpdatingState {
        changes: vec![("k".into(), 2, 1.3)],
        ..UpdatingState::default()
    }
}
