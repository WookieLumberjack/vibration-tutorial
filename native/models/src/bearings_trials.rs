//! The Bearings page's state, `course/bearings_trials.py`'s `BearingsTrial` (a `rotor_practice.RotorSetup`, a
//! preset and what's changed on it, with the page's own fields): Defaults, the trials and the problems share it.
//! Its rotors are the Jeffcott rotor in plain journal bearings (`JOURNAL`) and in active magnetic bearings
//! (`MAGNETIC`); the bearings' film or magnet fields apply to both bearings alike. The trials themselves, their
//! notes and predictions are the export's (`native/data/bearings_page.json`).

use crate::rotor_modes::{JOURNAL, RotorPreset, preset};
use crate::rotor_system::RotorSystem;

pub const TAB_FILM: usize = 0;
pub const TAB_MAGNET: usize = 1;
pub const TAB_THEORY: usize = 2;
pub const PLAYBACK: [f64; 7] = [0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0];
pub const REAL_TIME: usize = 6;
/// m: the disk's whirl past which the run trips.
pub const TRIP: f64 = 10e-3;
/// N: the shaker's amplitude, along x.
pub const SHAKE: f64 = 2.0;

/// The page's state (see the module); None: the preset's (or its bearings') own.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct BearingsTrial {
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
    /// m, the film's L.
    pub bearing_length: Option<f64>,
    /// m, D.
    pub bearing_diameter: Option<f64>,
    /// m, c.
    pub clearance: Option<f64>,
    /// Pa·s, μ_oil.
    pub viscosity: Option<f64>,
    /// A/m.
    pub kp: Option<f64>,
    /// A/(m·s).
    pub ki: Option<f64>,
    /// A·s/m.
    pub kd: Option<f64>,
    /// A.
    pub bias: Option<f64>,
    /// Hz.
    pub amplifier_hz: Option<f64>,
    /// The part picked (`bearings::ELEMENTS`).
    pub element: usize,
    pub tab: usize,
    pub theory: bool,
    /// The shaker on journal A, `SHAKE` N along x.
    pub shaking: bool,
    /// Hz, its frequency.
    pub shake_hz: f64,
    pub playback: usize,
    /// rpm/s.
    pub ramp: f64,
}

impl Default for BearingsTrial {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            preset: JOURNAL.into(),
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
            bearing_length: None,
            bearing_diameter: None,
            clearance: None,
            viscosity: None,
            kp: None,
            ki: None,
            kd: None,
            bias: None,
            amplifier_hz: None,
            element: 0,
            tab: TAB_FILM,
            theory: false,
            shaking: false,
            shake_hz: 100.0,
            playback: REAL_TIME,
            ramp: 500.0,
        }
    }
}

impl BearingsTrial {
    /// Its preset (an unknown name: the classic rotor).
    pub fn base(&self) -> RotorPreset {
        preset(&self.preset)
    }

    /// The rotor it sets up: the whole rotor if given, else the preset with what's changed (`RotorSetup.system`)
    /// and the bearings' film or magnet fields on both bearings.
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
        for b in [&mut s.bearing_a, &mut s.bearing_b] {
            if self.kx.is_some() || self.cx.is_some() {
                let kx = self.kx.unwrap_or(b.kx);
                let ky = self.ky.unwrap_or(if self.kx.is_none() { b.ky } else { kx });
                b.kx = kx;
                b.ky = ky;
                if let Some(c) = self.cx {
                    b.cx = c;
                    b.cy = c;
                }
            }
            if let Some(f) = b.film.as_mut() {
                set(&mut f.length, self.bearing_length);
                set(&mut f.diameter, self.bearing_diameter);
                set(&mut f.clearance, self.clearance);
                set(&mut f.viscosity, self.viscosity);
            } else if let Some(m) = b.magnet.as_mut() {
                set(&mut m.kp, self.kp);
                set(&mut m.ki, self.ki);
                set(&mut m.kd, self.kd);
                set(&mut m.bias, self.bias);
                set(&mut m.amplifier_hz, self.amplifier_hz);
            }
        }
        s
    }

    /// The speed it heads for (rpm).
    pub fn running_rpm(&self) -> f64 {
        self.target_rpm.unwrap_or(self.base().target_rpm)
    }

    /// The top of the speeds it offers (rpm).
    pub fn top(&self) -> f64 {
        self.top_rpm.unwrap_or(self.base().top_rpm)
    }
}
