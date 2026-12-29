//! The Jeffcott rotor page's state, `course/jeffcott_trials.py`'s `JeffcottTrial` (a `rotor_practice.RotorSetup`,
//! a preset and what's changed on it, with the page's own fields): Defaults, the trials and the problems share it.
//! The trials themselves, their notes and predictions are the export's (`native/data/rotor_page.json`); the page
//! keeps a trial's prediction beside its state.

use crate::rotor_modes::{CLASSIC, RotorPreset, preset};
use crate::rotor_system::RotorSystem;

pub const TAB_RESPONSE: usize = 0;
pub const TAB_CAMPBELL: usize = 1;
pub const TAB_BALANCING: usize = 2;
pub const TAB_THEORY: usize = 3;
pub const PLAYBACK: [f64; 7] = [0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0];
pub const REAL_TIME: usize = 6;
/// The two-plane trial's planes, as shares of the span.
pub const TWO_PLANES: [f64; 2] = [0.1, 0.9];

/// The page's state (see the module); None: the preset's own.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct JeffcottTrial {
    pub name: String,
    pub note: String,
    pub preset: String,
    pub length: Option<f64>,
    pub diameter: Option<f64>,
    pub position: Option<f64>,
    pub disc_mass: Option<f64>,
    pub internal_damping: Option<f64>,
    pub kx: Option<f64>,
    pub ky: Option<f64>,
    pub cx: Option<f64>,
    pub target_rpm: Option<f64>,
    pub top_rpm: Option<f64>,
    /// The whole rotor, as it was changed.
    #[cfg_attr(feature = "serde", serde(deserialize_with = "crate::plain::ignored"))] // read by the page (`trial`)
    pub rotor: Option<RotorSystem>,
    /// g·mm.
    pub unbalance: Option<f64>,
    /// Degrees from the mark.
    pub unbalance_angle: Option<f64>,
    /// Degrees, the disk's tilt on the shaft.
    pub skew: Option<f64>,
    /// The part picked (`jeffcott::ELEMENTS`).
    pub element: usize,
    /// The station the Response tab reads (0..3: A, the disk, midspan, B).
    pub station: usize,
    /// Its probe: "x" or "y".
    pub direction: String,
    pub tab: usize,
    pub theory: bool,
    pub polar: bool,
    pub playback: usize,
    /// Balancing's planes: one, the disk's; two, planes along the shaft, read at the bearings.
    pub planes: usize,
    /// rpm/s.
    pub ramp: f64,
}

impl Default for JeffcottTrial {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            preset: CLASSIC.into(),
            length: None,
            diameter: None,
            position: None,
            disc_mass: None,
            internal_damping: None,
            kx: None,
            ky: None,
            cx: None,
            target_rpm: None,
            top_rpm: None,
            rotor: None,
            unbalance: None,
            unbalance_angle: None,
            skew: None,
            element: 0,
            station: 1,
            direction: "x".into(),
            tab: TAB_RESPONSE,
            theory: false,
            polar: false,
            playback: REAL_TIME,
            planes: 1,
            ramp: 200.0,
        }
    }
}

impl JeffcottTrial {
    /// Its preset (an unknown name: the classic rotor).
    pub fn base(&self) -> RotorPreset {
        preset(&self.preset)
    }

    /// The rotor it sets up: the whole rotor if given, else the preset with what's changed (`RotorSetup.system`),
    /// then the unbalance, its angle and the skew.
    pub fn system(&self) -> RotorSystem {
        if let Some(r) = &self.rotor {
            return r.clone();
        }
        let mut s = self.base().system;
        let set = |field: &mut f64, v: Option<f64>| {
            if let Some(v) = v {
                *field = v;
            }
        };
        set(&mut s.length, self.length);
        set(&mut s.diameter, self.diameter);
        set(&mut s.position, self.position);
        set(&mut s.disc_mass, self.disc_mass);
        set(&mut s.internal_damping, self.internal_damping);
        if self.kx.is_some() || self.cx.is_some() {
            for b in [&mut s.bearing_a, &mut s.bearing_b] {
                let kx = self.kx.unwrap_or(b.kx);
                let ky = self.ky.unwrap_or(if self.kx.is_none() { b.ky } else { kx });
                b.kx = kx;
                b.ky = ky;
                if let Some(c) = self.cx {
                    b.cx = c;
                    b.cy = c;
                }
            }
        }
        set(&mut s.unbalance, self.unbalance.map(|u| u * 1e-6));
        set(&mut s.unbalance_angle, self.unbalance_angle.map(f64::to_radians));
        set(&mut s.skew, self.skew.map(f64::to_radians));
        s
    }

    /// The unbalance hidden, for balancing blind: a trial set where it is (the page's `hidden`, of the setup the
    /// rotor came from).
    pub fn hidden(&self) -> bool {
        self.unbalance_angle.is_some()
    }

    /// The speed it heads for (rpm).
    pub fn running_rpm(&self) -> f64 {
        self.target_rpm.unwrap_or(self.base().target_rpm)
    }

    /// The speeds the plots show.
    pub fn top(&self) -> f64 {
        self.top_rpm
            .unwrap_or_else(|| (self.base().top_rpm / 2.0).max(1.25 * self.running_rpm()))
    }
}
