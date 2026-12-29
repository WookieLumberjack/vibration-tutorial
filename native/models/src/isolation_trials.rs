//! Vibration isolation's state, `view_models/isolation.py`'s `IsolationTrial`: Defaults, the trials and the problems
//! share it. The trials themselves, their notes and predictions are the export's (`native/data/isolation_page.json`);
//! the page keeps a trial's prediction beside its state.

use crate::isolation::{Isolator, Mount};
use crate::live_isolation::Shaking;

pub const TAB_T: usize = 0;
pub const TAB_FORCE: usize = 1;
pub const TAB_CHART: usize = 2;
pub const TAB_THEORY: usize = 3;

/// How a trial sets it going: at speed from rest, or run up from standstill over `ramp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    Run,
    RunUp,
}

crate::plain_by_index!(Start, [Start::Run, Start::RunUp]);

/// The page's state: the machine (its mass, speed and unbalance, an inertia block), its mounts (their kind, sag and
/// damping, the relaxation's spring, the intermediate mass), what shakes, the run-up's time, the isolation wanted,
/// the tab and whether the theory is drawn over what's measured; and how a trial sets it going (None: at rest).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct IsolationTrial {
    pub name: String,
    pub note: String,
    pub deflection_mm: f64,
    pub zeta: f64,
    pub mount: Mount,
    pub stiffness_ratio: f64,
    pub stage_mass: f64,
    pub block: f64,
    pub rpm: f64,
    /// s: a run up's or down's time.
    pub ramp: f64,
    pub tab: usize,
    pub mass: f64,
    pub unbalance: f64,
    pub shaking: Shaking,
    /// %: the isolation wanted (the Design chart's).
    pub target: f64,
    pub theory: bool,
    pub start: Option<Start>,
}

impl Default for IsolationTrial {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            deflection_mm: 5.0,
            zeta: 0.05,
            mount: Mount::Viscous,
            stiffness_ratio: 3.0,
            stage_mass: 0.5,
            block: 0.0,
            rpm: 1500.0,
            ramp: 2.0,
            tab: TAB_T,
            mass: 100.0,
            unbalance: 0.01,
            shaking: Shaking::Machine,
            target: 90.0,
            theory: false,
            start: None,
        }
    }
}

impl IsolationTrial {
    /// The machine on its mounts as it sets them (`isolator`).
    pub fn isolator(&self) -> Isolator {
        Isolator {
            mass: self.mass,
            rpm: self.rpm,
            unbalance: self.unbalance,
            deflection: 1e-3 * self.deflection_mm,
            zeta: self.zeta,
            mount: self.mount,
            stiffness_ratio: self.stiffness_ratio,
            stage_mass: self.stage_mass,
            block: self.block,
        }
    }

    /// What a measured point belongs to: the isolator, its speed and unbalance aside (`key`).
    pub fn key(&self) -> Isolator {
        Isolator {
            rpm: 0.0,
            unbalance: 0.0,
            ..self.isolator()
        }
    }
}
