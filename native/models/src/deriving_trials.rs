//! Deriving the equations' state, `view_models/deriving.py`'s `DerivingTrial`: Defaults, the trials and the
//! problems share it. It holds both systems, picked by `system`: the disc rolling on a sliding block and the double
//! pendulum. The trials themselves, their notes and predictions are the export's (`native/data/deriving_page.json`);
//! the page keeps a trial's prediction beside its state.

use crate::disc_block::{Coordinates, DiscBlock, Shape};
use crate::double_pendulum::{Angles, DoublePendulum};

pub const DISC: usize = 0;
pub const PENDULUM: usize = 1;
pub const SYSTEMS: [&str; 2] = ["A disc rolling on a sliding block", "A double pendulum"];
pub const TAB_EQUATIONS: usize = 0;
pub const TAB_TWO_WAYS: usize = 1;
pub const TAB_ENERGY: usize = 2;
pub const TAB_THEORY: usize = 3;

/// The page's state: which system, the disc on the block's (its masses, radius, shape, springs, dampers, the
/// floor's friction, the coordinates its equations are written in), the double pendulum's (its bobs, rods, the
/// joints' damping, gravity, its angles), how a trial starts it (`pull1`, `pull2`: the block's x and the disc's s in
/// mm, or θ₁ and θ₂ in degrees, let go from rest; both 0 at rest) and the tab.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct DerivingTrial {
    pub name: String,
    pub note: String,
    pub system: usize,
    pub block: f64,
    pub disc: f64,
    pub radius: f64,
    pub shape: Shape,
    pub k1: f64,
    pub c1: f64,
    pub k2: f64,
    pub c2: f64,
    pub friction: f64,
    pub coordinates: Coordinates,
    pub upper: f64,
    pub lower: f64,
    pub upper_length: f64,
    pub lower_length: f64,
    pub damping: f64,
    pub gravity: f64,
    pub angles: Angles,
    pub pull1: f64,
    pub pull2: f64,
    pub tab: usize,
}

impl Default for DerivingTrial {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            system: DISC,
            block: 2.0,
            disc: 1.0,
            radius: 0.1,
            shape: Shape::Disc,
            k1: 400.0,
            c1: 1.0,
            k2: 200.0,
            c2: 0.5,
            friction: 0.02,
            coordinates: Coordinates::Relative,
            upper: 1.0,
            lower: 1.0,
            upper_length: 0.5,
            lower_length: 0.5,
            damping: 0.0,
            gravity: 9.81,
            angles: Angles::Absolute,
            pull1: 0.0,
            pull2: 0.0,
            tab: TAB_EQUATIONS,
        }
    }
}

impl DerivingTrial {
    pub fn disc_block(&self) -> DiscBlock {
        DiscBlock {
            block: self.block,
            disc: self.disc,
            radius: self.radius,
            shape: self.shape,
            k1: self.k1,
            c1: self.c1,
            k2: self.k2,
            c2: self.c2,
            friction: self.friction,
            ..DiscBlock::default()
        }
    }

    pub fn double_pendulum(&self) -> DoublePendulum {
        DoublePendulum {
            upper: self.upper,
            lower: self.lower,
            upper_length: self.upper_length,
            lower_length: self.lower_length,
            gravity: self.gravity,
            pivot_damping: self.damping,
            elbow_damping: self.damping,
        }
    }

    /// Whether a trial lets it go from a pull (not at rest).
    pub fn plucked(&self) -> bool {
        self.pull1 != 0.0 || self.pull2 != 0.0
    }
}

/// An angle (rad) as the drawing shows it, in degrees within ±180 (a rod gone over the top comes round).
pub fn wrapped_degrees(angle: f64) -> f64 {
    angle.sin().atan2(angle.cos()).to_degrees()
}
