//! Rotor stability's state, `course/stability_trials.py`'s `StabilityTrial` (a `rotor_practice.RotorSetup`, a
//! preset and what's changed on it, with the page's own fields): Defaults, the trials and the problems share it.
//! The trials themselves, their notes and predictions are the export's (`native/data/stability_page.json`); the
//! page keeps a trial's prediction beside its state.

use crate::rotor_modes::{CLASSIC, RotorPreset, preset};
use crate::rotor_system::{RotorSystem, Seal};

pub const TAB_STABILITY: usize = 0;
pub const TAB_WATERFALL: usize = 1;
pub const TAB_THEORY: usize = 2;
pub const PLAYBACK: [f64; 7] = [0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0];
pub const REAL_TIME: usize = 6;
/// m: the disk's whirl past which the run trips, as a machine's protection would stop it.
pub const TRIP: f64 = 10e-3;

/// The page's state (see the module); None: the preset's own.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct StabilityTrial {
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
    pub seal_c: Option<f64>,
    pub seal_swirl: Option<f64>,
    pub seal_kxy: Option<f64>,
    /// The bearings' λ.
    pub swirl: Option<f64>,
    pub element: usize,
    pub tab: usize,
    pub theory: bool,
    /// The waterfall's scale.
    pub log: bool,
    pub playback: usize,
    /// rpm/s.
    pub ramp: f64,
}

impl Default for StabilityTrial {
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
            seal_c: None,
            seal_swirl: None,
            seal_kxy: None,
            swirl: None,
            element: 0,
            tab: TAB_STABILITY,
            theory: false,
            log: true,
            playback: REAL_TIME,
            ramp: 200.0,
        }
    }
}

impl StabilityTrial {
    /// Its preset (an unknown name: the classic rotor).
    pub fn base(&self) -> RotorPreset {
        preset(&self.preset)
    }

    /// The rotor it sets up: the preset with what's changed (`RotorSetup.system`), then the seal and the
    /// bearings' swirl.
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
        if (self.seal_c, self.seal_swirl, self.seal_kxy) != (None, None, None) {
            let seal = s.seal.unwrap_or_default();
            s.seal = Some(Seal {
                k: seal.k,
                c: self.seal_c.unwrap_or(seal.c),
                kxy: self.seal_kxy.unwrap_or(seal.kxy),
                swirl: self.seal_swirl.unwrap_or(seal.swirl),
            });
        }
        if let Some(l) = self.swirl {
            s.bearing_a.swirl = l;
            s.bearing_b.swirl = l;
        }
        s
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
