//! State-space modes' state (`view_models/state_space.py`'s `StateTrial` and constants): the same two masses as
//! Coordinates & bases, which basis of the state the planes describe them in, where a trial starts them, the tab
//! showing, how the Matrices tab writes the basis, and the reader's own shapes. Its trials, problems and Defaults all
//! use it; the trials themselves are the export's (`native/data/state_page.json`).

use faer::c64;

use crate::bases::TwoMass;

pub const TAB_MATRICES: usize = 0;
pub const TAB_SIZES: usize = 1;
pub const TAB_THEORY: usize = 2;
pub const MASS: usize = 0; // the bases, as `state_modes::BASES`, then the reader's own
pub const UNDAMPED: usize = 1;
pub const STATE: usize = 2;
pub const OWN: usize = 3;
pub const BASIS_NAMES: [&str; 4] = [
    "Each mass: x and ẋ",
    "Modes of M and K: q and q̇",
    "State-space modes",
    "Your own: shapes you drag",
];
pub const REAL: usize = 0; // how the Matrices tab writes the basis: T's Re y and Im y, or Y's y and ȳ
pub const COMPLEX: usize = 1;
pub const WRITTEN: [&str; 2] = ["Real: T, each pair Re y and Im y", "Complex: Y, each pair y and ȳ"];
pub const STARTS: [&str; 5] = [
    "Mode 1 of M and K",
    "Mode 2 of M and K",
    "State-space mode 1",
    "State-space mode 2",
    "m₁ pulled",
];
pub const UNDAMPED_ONE: usize = 0; // the starts, as STARTS
pub const UNDAMPED_TWO: usize = 1;
pub const STATE_ONE: usize = 2;
pub const STATE_TWO: usize = 3;
pub const M1_PULLED: usize = 4;
pub const BUTTONS: usize = 4; // the Start from buttons are STARTS' first four; m₁ pulled is a trial's own
pub const START_REACH: f64 = 0.03; // m: a start pulls the farther mass this far
pub const REACH: f64 = 0.045; // m: the planes' half-width
pub const ARROW: f64 = 0.035; // m: a unit displacement drawn this long on the (x₁, x₂) plane
pub const ZERO: f64 = 1e-6; // an entry under this of its matrix's largest is zero
pub const EMPTY: f64 = 0.01; // the gauge is empty at your start's coupling, or this of A's largest if more
pub const FLOOR: f64 = 1e-6; // m: the Sizes tab's log axis stops here
pub const EDGE: f64 = 0.9; // m₁'s arrow, when longer than the plot, is drawn to this of its half-width
pub const SNAP: f64 = 0.05; // a dragged shape within this of its plot's half-width of A's own snaps onto it

/// The page's state.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct StateTrial {
    pub name: String,
    pub note: String,
    pub m1: f64,
    pub m2: f64,
    pub k1: f64,
    pub k2: f64,
    pub k3: f64,
    pub c: f64,
    pub basis: usize,         // the planes' basis: MASS, UNDAMPED, STATE or OWN
    pub start: Option<usize>, // where the trial starts the masses, an index into STARTS (None: at rest)
    pub tab: usize,
    pub written: usize,         // REAL or COMPLEX
    pub own1: Option<[f64; 2]>, // your own basis: mode 1's ψ₂/ψ₁ as (Re, Im); None: the mode of M and K's
    pub own2: Option<[f64; 2]>,
}

impl Default for StateTrial {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            m1: 1.0,
            m2: 2.0,
            k1: 400.0,
            k2: 100.0,
            k3: 400.0,
            c: 1.0,
            basis: UNDAMPED,
            start: None,
            tab: TAB_MATRICES,
            written: REAL,
            own1: None,
            own2: None,
        }
    }
}

impl StateTrial {
    pub fn system(&self) -> TwoMass {
        TwoMass {
            m1: self.m1,
            m2: self.m2,
            k1: self.k1,
            k2: self.k2,
            k3: self.k3,
            c: self.c,
        }
    }

    /// Its own shapes, as the views take them.
    pub fn own(&self) -> Own {
        match (self.own1, self.own2) {
            (Some(a), Some(b)) => Some([c64::new(a[0], a[1]), c64::new(b[0], b[1])]),
            _ => None,
        }
    }

    /// The state with `own` as its own shapes (`own_fields`).
    pub fn with_own(mut self, own: Own) -> Self {
        (self.own1, self.own2) = match own {
            None => (None, None),
            Some([a, b]) => (Some([a.re, a.im]), Some([b.re, b.im])),
        };
        self
    }
}

/// Your own basis's ψ₂/ψ₁ for each mode, or None: the modes of M and K's.
pub type Own = Option<[c64; 2]>;
