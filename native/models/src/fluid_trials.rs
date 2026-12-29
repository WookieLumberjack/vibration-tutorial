//! The Fluid–structure page's state, `view_models/fluid.py`'s `FluidTrial`, and what it makes: the live run's
//! parameters and excitation (`params`, `excitation`), the points a run has landed (`Landed`). Its trials are the
//! export's (`native/data/fluid_page.json`); a trial's prediction is the trial box's, so the state has no `predict`.

use std::f64::consts::PI;

use crate::added_mass::WATER;
use crate::live_fluid::{
    AddedPoint, DwellPoint, Excitation, Kind, LiveFluid, Mode, Params, SloshPoint, added_point, dwell, slosh_point,
};

pub const TAB_ADDED: usize = 0;
pub const TAB_SLOSH: usize = 1;
pub const TAB_DAMPER: usize = 2;
pub const BODIES: [Kind; 3] = Kind::ALL;
pub const BODY_NAMES: [&str; 3] = ["A cylinder on a spring", "A tank, held still", "A tank on a structure"];
pub const FLUID_NAMES: [&str; 2] = ["Water", "Air"];
pub const MODES: [Mode; 2] = [Mode::Free, Mode::Drive];
pub const MODE_NAMES: [&str; 2] = ["Free: pluck it", "Drive the structure"];
pub const RADIUS: f64 = 0.05; // m: the cylinder's
pub const BREADTH: f64 = 2.0; // m: the tank's, across the motion
pub const STRUCTURE_ZETA: f64 = 0.01;
pub const FORCE: f64 = 2000.0; // N: the drive on the structure
pub const CA_SPAN: (f64, f64) = (0.5, 100.0);
pub const RATIO_SPAN: (f64, f64) = (0.0, 1.05);
pub const DAMPER_SPAN: (f64, f64) = (0.6, 1.4); // × the structure's frequency
pub const DAMPER_Y: (f64, f64) = (0.3, 100.0);
pub const TONNE: f64 = 1000.0;

/// The tab a body opens on.
pub fn body_tab(body: Kind) -> usize {
    match body {
        Kind::Cylinder => TAB_ADDED,
        Kind::TankHeld => TAB_SLOSH,
        Kind::TankOn => TAB_DAMPER,
    }
}

/// The page's settings, as a trial sets them; a trial also starts the run its way: the body (the cylinder or the
/// structure) let go from `pluck_mm`, the surface at the far wall from `tap_mm`, or the drive from rest.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct FluidState {
    pub name: String,
    pub note: String,
    pub body: Kind,
    pub density: f64,   // kg/m³: the cylinder's
    pub stiffness: f64, // N/m a meter
    pub damping: f64,   // N·s/m a meter
    pub fluid: f64,
    pub walled: bool, // in a pipe
    pub ratio: f64,   // the pipe's radius over the cylinder's
    pub length: f64,  // m: the tank
    pub depth: f64,
    pub screens: f64,        // %: the sloshing's damping
    pub structure_mass: f64, // t
    pub structure_hz: f64,
    pub mode: Mode, // the structure's
    pub freq_hz: f64,
    pub pluck_mm: f64,
    pub tap_mm: f64,
    pub theory: bool,
    pub tab: usize,
}

impl Default for FluidState {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            body: Kind::Cylinder,
            density: 7850.0,
            stiffness: 1e4,
            damping: 5.0,
            fluid: WATER,
            walled: false,
            ratio: 1.2,
            length: 2.0,
            depth: 0.4,
            screens: 13.0,
            structure_mass: 20.0,
            structure_hz: 0.5,
            mode: Mode::Free,
            freq_hz: 0.5,
            pluck_mm: 0.0,
            tap_mm: 0.0,
            theory: false,
            tab: TAB_ADDED,
        }
    }
}

impl FluidState {
    pub fn params(&self) -> Params {
        Params {
            body: self.body,
            radius: RADIUS,
            density: self.density,
            stiffness: self.stiffness,
            damping: self.damping,
            fluid: self.fluid,
            gap_ratio: if self.walled { self.ratio } else { f64::INFINITY },
            length: self.length,
            depth: self.depth,
            breadth: BREADTH,
            screens: self.screens / 100.0,
            structure_mass: self.structure_mass * TONNE,
            structure_hz: self.structure_hz,
            structure_zeta: STRUCTURE_ZETA,
        }
    }

    /// Driven only when the structure is.
    pub fn excitation(&self) -> Excitation {
        Excitation {
            mode: if self.body == Kind::TankOn {
                self.mode
            } else {
                Mode::Free
            },
            force: FORCE,
            freq_hz: self.freq_hz,
        }
    }

    /// The cylinder's own mass a meter.
    pub fn cylinder_mass(&self) -> f64 {
        self.density * PI * RADIUS * RADIUS
    }
}

/// A point the run has landed, of any kind.
#[derive(Clone, Debug, PartialEq)]
pub enum Point {
    Added(AddedPoint),
    Slosh(SloshPoint),
    Dwell(DwellPoint),
}

/// The points the run has landed, a list a tab.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Landed {
    last: Option<Point>,
    pub added: Vec<AddedPoint>,
    pub slosh: Vec<SloshPoint>,
    pub dwell: Vec<DwellPoint>,
}

impl Landed {
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// The latest landed point of any kind.
    pub fn last(&self) -> Option<&Point> {
        self.last.as_ref()
    }

    pub fn land(&mut self, point: Point) {
        match &point {
            Point::Added(p) => self.added.push(p.clone()),
            Point::Slosh(p) => self.slosh.push(p.clone()),
            Point::Dwell(p) => {
                self.dwell.retain(|d| !(d.key == p.key && d.freq_hz == p.freq_hz));
                self.dwell.push(p.clone());
            }
        }
        self.last = Some(point);
    }
}

/// What the page lands as it runs (`gui/fluid_structure.py`'s `_measure` and `_fresh`): every `every` s of run it
/// looks for a point, a ring's once a change, a dwell's kept up to date as it settles further.
#[derive(Clone, Debug, PartialEq)]
pub struct Lander {
    pub landed: Landed,
    pub landed_from: Option<f64>, // the change the last point was landed after
    pub measured_at: f64,
    pub every: f64,
}

pub const MEASURE_EVERY: f64 = 0.2; // s of run between looks for a landed point

impl Default for Lander {
    fn default() -> Self {
        Self::new(MEASURE_EVERY)
    }
}

impl Lander {
    pub fn new(every: f64) -> Self {
        Self {
            landed: Landed::default(),
            landed_from: None,
            measured_at: -1.0,
            every,
        }
    }

    /// All points gone (`clear_points`).
    pub fn clear(&mut self) {
        self.landed.clear();
        self.landed_from = None;
    }

    /// A new run: the looks start again; the points stay.
    pub fn restart(&mut self) {
        self.measured_at = -1.0;
        self.landed_from = None;
    }

    /// Look for a point now: true if one landed.
    pub fn measure(&mut self, live: &LiveFluid) -> bool {
        if live.held.is_some() || live.t - self.measured_at < self.every {
            return false;
        }
        self.measured_at = live.t;
        let body = live.params.body;
        let fresh = self.landed_from == Some(live.changed_at);
        if fresh && body != Kind::TankOn {
            return false; // a ring lands once; a dwell's point is kept up to date as it settles further
        }
        let point = match body {
            Kind::Cylinder => added_point(live).map(Point::Added),
            Kind::TankHeld => slosh_point(live).map(Point::Slosh),
            Kind::TankOn => dwell(live).map(Point::Dwell),
        };
        if let (Some(Point::Dwell(p)), Some(Point::Dwell(last)), true) = (&point, self.landed.last(), fresh)
            && (p.ratio - last.ratio).abs() <= 1e-5 * last.ratio
        {
            return false; // settled: nothing new to draw
        }
        match point {
            Some(p) => {
                self.landed.land(p);
                self.landed_from = Some(live.changed_at);
                true
            }
            None => false,
        }
    }

    /// The point landed since the last change, if one has.
    pub fn fresh(&self, live: &LiveFluid) -> Option<&Point> {
        if self.landed_from == Some(live.changed_at) {
            self.landed.last()
        } else {
            None
        }
    }
}
