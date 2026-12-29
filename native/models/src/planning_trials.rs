//! Test planning's state and plan, `view_models/planning.py`'s `PlanningState`, `resolve`, `plan`, `toggled`,
//! `live` and `configure`: Defaults, the trials and the problems share the state. The chain (empty: the one the page
//! follows), the sensors (how many target modes, how many sensors, how they're placed; by hand, the masses), the
//! operating point (the mass the force is on, its frequency, the reference sensor), the run's speed and the tab.
//! `resolve` turns its relative settings (the last mass, mode 1's frequency) into the chain's. The trials themselves,
//! their notes and predictions are the export's (`native/data/planning_page.json`).
//!
//! Where the sensors go is worked out, not run (`plan`: `test_planning`'s placement and its quality); the chain runs
//! live under the operating force (`live_planning::LivePlanning`).

use crate::Result;
use crate::chain::ChainSystem;
use crate::live_planning::{Drive, LivePlanning};
use crate::test_planning::{Method, Placement, Quality, Shapes, modes, place, quality, targets};

pub const TAB_PLACEMENT: usize = 0;
pub const TAB_ODS: usize = 1;
pub const TAB_THEORY: usize = 2;
pub const SPEEDS: [f64; 5] = [0.3, 1.0, 3.0, 10.0, 30.0];
pub const FORCE: f64 = 1.0; // N, the operating force's amplitude

/// The page's state, and a trial (see the module).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct PlanningState {
    pub name: String,
    pub note: String,
    pub masses: Vec<f64>, // the chain; empty: the one the page follows
    pub springs: Vec<f64>,
    pub dampers: Vec<f64>,
    pub targets: usize,
    pub sensors: usize,
    pub method: Method,
    pub hand: Vec<usize>, // masses with a sensor, from 0, for Method::Hand
    pub force: i64,       // the mass the operating force is on, from 0 (negative: from the last)
    pub hz: Option<f64>,  // the operating frequency; None: mode 1's
    pub reference: i64,   // the reference sensor's mass, from 0 (negative: from the last)
    pub speed: f64,
    pub tab: usize,
}

impl Default for PlanningState {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            masses: vec![],
            springs: vec![],
            dampers: vec![],
            targets: 3,
            sensors: 3,
            method: Method::Efi,
            hand: vec![],
            force: -1,
            hz: None,
            reference: -1,
            speed: 3.0,
            tab: TAB_PLACEMENT,
        }
    }
}

impl PlanningState {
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

    /// The resolved state's operating frequency (Hz).
    pub fn freq(&self) -> f64 {
        self.hz.expect("resolved")
    }

    /// The resolved state's mass the force is on (0-based).
    pub fn force_mass(&self) -> usize {
        usize::try_from(self.force).expect("resolved")
    }

    /// The resolved state's reference sensor (0-based).
    pub fn reference_mass(&self) -> usize {
        usize::try_from(self.reference).expect("resolved")
    }
}

/// Python's `round(x, 3)`: to three places, the decimal that's nearest the binary value.
fn round3(x: f64) -> f64 {
    format!("{x:.3}").parse().expect("a number")
}

/// A mass counted from 0, or from the last when negative, on a chain of n.
fn from_end(i: i64, n: usize) -> i64 {
    if i < 0 {
        i.rem_euclid(n as i64)
    } else {
        i.min(n as i64 - 1)
    }
}

/// The state on `system`: its counts within the chain, the masses counted from 0, the frequency in Hz (the chain
/// fields as they were).
pub fn resolve(s: &PlanningState, system: &ChainSystem) -> Result<PlanningState> {
    let n = system.n();
    let hz = match s.hz {
        Some(f) => f,
        None => round3(modes(system)?.0[0]),
    };
    let mut hand: Vec<usize> = s.hand.iter().copied().filter(|i| *i < n).collect();
    hand.sort_unstable();
    hand.dedup();
    Ok(PlanningState {
        targets: s.targets.clamp(1, n),
        sensors: s.sensors.clamp(1, n),
        hand,
        force: from_end(s.force, n),
        reference: from_end(s.reference, n),
        hz: Some(hz),
        ..s.clone()
    })
}

/// Where the sensors go, and what they're worth: every undamped mode (Hz, mass-normalized shapes), the targets, the
/// placement and its quality; `raised`: EfI was asked for fewer sensors than targets, and given one a target.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub hz: Vec<f64>,
    pub phi: Shapes, // a row a mass, a column a mode
    pub targets: usize,
    pub method: Method,
    pub placement: Placement,
    pub quality: Quality,
    pub raised: bool,
    pub keep: usize, // the sensors the methods compare with
}

impl Plan {
    pub fn sensors(&self) -> &[usize] {
        &self.placement.sensors
    }

    pub fn mask(&self) -> Vec<bool> {
        let mut m = vec![false; self.phi.len()];
        for &i in self.sensors() {
            m[i] = true;
        }
        m
    }
}

/// The sensors placed as `s` (resolved) says, on `system`.
pub fn plan(s: &PlanningState, system: &ChainSystem) -> Result<Plan> {
    let n = system.n();
    let (hz, phi) = modes(system)?;
    let m = s.targets.min(n);
    let efi = matches!(s.method, Method::Efi | Method::EfiDpr);
    let keep = s.sensors.min(n).max(m);
    let t = targets(&phi, m);
    let placed = place(
        &t,
        &hz[..m],
        s.method,
        if efi { keep } else { s.sensors.min(n) },
        &s.hand,
    )?;
    let q = quality(&t, &placed.sensors);
    Ok(Plan {
        hz,
        phi,
        targets: m,
        method: s.method,
        placement: placed,
        quality: q,
        raised: efi && keep > s.sensors,
        keep,
    })
}

/// A sensor put on mass i, or taken off it, by hand: the placement as it was, by hand, with that change.
pub fn toggled(s: &PlanningState, p: &Plan, i: usize) -> PlanningState {
    let mut on: Vec<usize> = p.sensors().to_vec();
    match on.iter().position(|&k| k == i) {
        Some(at) => {
            on.remove(at);
        }
        None => on.push(i),
    }
    on.sort_unstable();
    PlanningState {
        method: Method::Hand,
        sensors: on.len().max(1),
        hand: on,
        ..s.clone()
    }
}

pub fn drive(s: &PlanningState) -> Drive {
    Drive {
        mass: s.force_mass(),
        freq: s.freq(),
        force: FORCE,
    }
}

/// The run for a resolved state, at rest.
pub fn live(s: &PlanningState, system: &ChainSystem, p: Option<&Plan>) -> Result<LivePlanning> {
    let mask = match p {
        Some(p) => p.mask(),
        None => plan(s, system)?.mask(),
    };
    LivePlanning::new(system, drive(s), Some(&mask), s.reference_mass())
}

/// The run set as `s` (resolved) and its plan say, as it runs: the drive changed (marked) only if it differs.
pub fn configure(run: &mut LivePlanning, s: &PlanningState, p: &Plan) -> Result<()> {
    run.set_drive(drive(s))?;
    run.set_sensors(&p.mask());
    run.set_reference(s.reference_mass());
    Ok(())
}

/// The opening: the chain the page follows, at rest, driven at mode 1 on its last mass.
pub fn opening() -> PlanningState {
    PlanningState::default()
}
