//! Self-excited vibration's state, `view_models/self_excited.py`'s `SelfTrial`, which this mirrors: the body, the
//! speed that feeds it, its mass, spring and damper (each the body's own until set: `None` is the body's default),
//! the belt's friction, the section's and the cylinder's size, the wing's center of mass, how a trial lets it go,
//! the theory shown or not, and the tab. Its trials, its problems' setups and Defaults share it.
//!
//! `Lander` is what the page lands as it runs: the Python's `gui/self_excited.py` `_measure`, every
//! `MEASURE_EVERY` s of run a tap's onset once it has rung and the swing once it's steady, once a change each, kept
//! here so the rule has one home.
//!
//! Checked against `tests/golden/self_views.json` (`tests/self_views.rs`).

use crate::grips::Grip;
use crate::live_self::onset_point;
use crate::live_self::{
    AmplitudePoint, Body, Landed as Points, LiveSelf, OnsetPoint, Params, amplitude_point, defaults,
};

pub const TAB_ONSET: usize = 0;
pub const TAB_AMPLITUDE: usize = 1;
pub const TAB_PHASE: usize = 2;
pub const BODIES: [Body; 4] = Body::ALL;
pub const BODY_NAMES: [&str; 4] = [
    "A block on a moving belt",
    "A square section in wind",
    "A cylinder in a current",
    "A wing section",
];
pub const MEASURE_EVERY: f64 = 0.2; // s of run between looks for a landed point

/// The tab a body opens on.
pub fn body_tab(body: Body) -> usize {
    if body == Body::Viv { TAB_AMPLITUDE } else { TAB_ONSET }
}

/// The plots' speeds (the cylinder's U_r) at least.
pub fn speed_top(body: Body) -> f64 {
    match body {
        Body::Belt => 0.3,
        Body::Gallop => 12.0,
        Body::Viv => 10.0,
        Body::Wing => 30.0,
    }
}

/// The grips on the body: its mass, spring, damper, and the source's speed.
pub fn grips() -> [Grip; 4] {
    [
        Grip::new("mass", 0.1, 1000.0, 0.5, 0.0),
        Grip::new("stiffness", 1.0, 1e5, 0.5, 0.0),
        Grip::new("damping", 0.001, 1000.0, 0.5, 0.0011),
        Grip::new("speed", 0.001, 50.0, 0.5, 0.0011),
    ]
}

/// The page's settings, as a trial sets them; a trial also lets the body go from `start_mm` off rest and runs.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct SelfState {
    pub name: String,
    pub note: String,
    pub body: Body,
    pub speed: Option<f64>,     // m/s; None: the body's default
    pub mass: Option<f64>,      // kg (a section's per meter)
    pub stiffness: Option<f64>, // N/m (the wing's plunge spring)
    pub damping: Option<f64>,   // N·s/m
    #[cfg_attr(feature = "serde", serde(rename = "static"))] // the Python's name, a Rust keyword
    pub static_mu: f64, // the belt's μ_s
    pub kinetic: f64,           // μ_k
    pub side: f64,              // m: the square section's D
    pub diameter: f64,          // m: the cylinder's D
    pub x_cg: f64,              // the wing's center of mass behind its elastic axis, semichords
    pub start_mm: f64,
    pub theory: bool,
    pub tab: usize,
}

impl Default for SelfState {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            body: Body::Belt,
            speed: None,
            mass: None,
            stiffness: None,
            damping: None,
            static_mu: 0.4,
            kinetic: 0.25,
            side: 0.1,
            diameter: 0.05,
            x_cg: 0.2,
            start_mm: 0.0,
            theory: false,
            tab: TAB_ONSET,
        }
    }
}

impl SelfState {
    /// Each `None` as the body's default.
    pub fn resolved(&self) -> SelfState {
        let d = defaults(self.body);
        SelfState {
            speed: Some(self.speed.unwrap_or(d.speed)),
            mass: Some(self.mass.unwrap_or(d.mass)),
            stiffness: Some(self.stiffness.unwrap_or(d.stiffness)),
            damping: Some(self.damping.unwrap_or(d.damping)),
            ..self.clone()
        }
    }

    pub fn params(&self) -> Params {
        let r = self.resolved();
        Params {
            mass: r.mass.expect("resolved"),
            stiffness: r.stiffness.expect("resolved"),
            damping: r.damping.expect("resolved"),
            speed: r.speed.expect("resolved"),
            static_mu: self.static_mu,
            kinetic: self.kinetic,
            side: self.side,
            diameter: self.diameter,
            x_cg: self.x_cg,
            ..defaults(self.body)
        }
    }
}

/// A landed point of either kind.
#[derive(Clone, Debug, PartialEq)]
pub enum Point {
    Onset(OnsetPoint),
    Amplitude(AmplitudePoint),
}

/// The run's points (`live_self::Landed`), and the last landed of either kind.
#[derive(Clone, Debug, Default)]
pub struct Landed {
    pub points: Points,
    pub last: Option<Point>,
}

impl Landed {
    pub fn land_onset(&mut self, point: OnsetPoint) {
        self.points.land_onset(point.clone());
        self.last = Some(Point::Onset(point));
    }

    pub fn land_amplitude(&mut self, point: AmplitudePoint) {
        self.points.land_amplitude(point);
        self.last = Some(Point::Amplitude(point));
    }

    pub fn clear(&mut self) {
        self.points.clear();
        self.last = None;
    }
}

/// What the page lands as it runs (the Python's `_measure`, and the marks it keeps).
#[derive(Clone, Debug)]
pub struct Lander {
    pub landed: Landed,
    measured_at: f64,
    tapped_at: Option<f64>,      // the change a tap from rest began (its let-go)
    onset_from: Option<f64>,     // the change the last onset point was measured since
    amplitude_from: Option<f64>, // and the last swing
    landed_from: Option<f64>,    // and the last point of either
}

impl Default for Lander {
    fn default() -> Self {
        Self {
            landed: Landed::default(),
            measured_at: -1.0,
            tapped_at: None,
            onset_from: None,
            amplitude_from: None,
            landed_from: None,
        }
    }
}

impl Lander {
    /// A reset: the marks forgotten, the points kept.
    pub fn restart(&mut self) {
        let landed = std::mem::take(&mut self.landed);
        *self = Self {
            landed,
            ..Self::default()
        };
    }

    /// A let-go: a tap from rest began here.
    pub fn tapped(&mut self, live: &LiveSelf) {
        self.tapped_at = Some(live.changed_at);
    }

    /// Forget the points.
    pub fn clear(&mut self) {
        self.landed.clear();
        self.landed_from = None;
    }

    /// Every MEASURE_EVERY s of run: land a tap's onset once it has rung, and the swing once it's steady, once a
    /// change each. Whether a point landed.
    pub fn measure(&mut self, live: &LiveSelf) -> bool {
        if live.held.is_some() || live.t - self.measured_at < MEASURE_EVERY {
            return false;
        }
        self.measured_at = live.t;
        let changed = Some(live.changed_at);
        let mut landed = false;
        if self.tapped_at == changed
            && self.onset_from != changed
            && let Some(onset) = onset_point(live)
        {
            self.landed.land_onset(onset);
            self.onset_from = changed;
            landed = true;
        }
        if self.amplitude_from != changed
            && let Some(swing) = amplitude_point(live)
        {
            self.landed.land_amplitude(swing);
            self.amplitude_from = changed;
            landed = true;
        }
        if landed {
            self.landed_from = changed;
        }
        landed
    }

    /// The point landed since the last change, if one has.
    pub fn fresh(&self, live: &LiveSelf) -> Option<&Point> {
        if self.landed_from == Some(live.changed_at) {
            self.landed.last.as_ref()
        } else {
            None
        }
    }
}
