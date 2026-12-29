//! Pendulums' state, `view_models/pendulum.py`'s `PendulumTrial`: Defaults, the trials and the problems share it.
//! The trials themselves, their notes and predictions are the export's (`native/data/pendulum_page.json`); the page
//! keeps a trial's prediction beside its state.

use crate::pendulum::{G, Kind, Pendulum};

pub const TAB_PERIOD: usize = 0;
pub const TAB_PHASE: usize = 1;
pub const TAB_ENERGY: usize = 2;
pub const TAB_THEORY: usize = 3;
/// The rod's pivot at least this much of its length from its center (at its center it can't swing).
pub const MIN_PIVOT: f64 = 0.02;

/// The page's state: the pendulum, the angle it's plucked from (°; 0: it hangs at rest, as the page opens),
/// whether the Period tab shows its theory, and the tab.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct PendulumTrial {
    pub name: String,
    pub note: String,
    pub kind: Kind,
    pub mass: f64,
    /// The string, the rod, the disk's radius or the inverted arm (m).
    pub length: f64,
    /// The rod's pivot from its center (m).
    pub pivot: f64,
    /// kₜ (N·m/rad): the wire's, or the inverted pendulum's at its foot.
    pub spring: f64,
    pub gravity: f64,
    /// The damper at the pivot, as the linearized oscillator's damping ratio.
    pub zeta: f64,
    pub angle: f64,
    pub theory: bool,
    pub tab: usize,
}

impl Default for PendulumTrial {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            kind: Kind::Simple,
            mass: 1.0,
            length: 1.0,
            pivot: 0.5,
            spring: 15.0,
            gravity: G,
            zeta: 0.0,
            angle: 0.0,
            theory: false,
            tab: TAB_PERIOD,
        }
    }
}

impl PendulumTrial {
    /// The pendulum it sets up, the rod's pivot kept off its center (`pendulum`).
    pub fn pendulum(&self) -> Pendulum {
        Pendulum {
            kind: self.kind,
            mass: self.mass,
            length: self.length,
            pivot: (MIN_PIVOT * self.length).max(self.pivot),
            spring: self.spring,
            zeta: self.zeta,
            gravity: self.gravity,
        }
    }
}
