//! The Single oscillator's state and what it makes of it: the first part of `view_models/sdof.py`, which this
//! mirrors (its docstring has the laws' matching). The page's panels (`info`, `frf_view`, `poles_view`, ...) come
//! with the page's port.
//!
//! The state is an `SdofTrial`: the oscillator's m, k and its viscous damper c, the damper's law matched to c at
//! f_n (`matched`), the drive, the sweep and what the page shows. The live mass is built from it (`params`,
//! `drive`): under the hysteretic law, c = ηk/Ω at the frequency it runs at (`hysteretic_c`); friction
//! F_f = πcω_nX/4; the Zener element k₀ and its arm. Under another law than viscous, a viscous ghost runs beside
//! it (`viscous`, `ghosted`).

use crate::Result;
use crate::damping_models::{Matched, Model};
use crate::live_mass::{Drive, DriveKind, Params};
use crate::oscillator::{Oscillator, TWO_PI};

pub const TAB_ENERGY: usize = 0;
pub const TAB_FRF: usize = 1;
pub const TAB_LOOP: usize = 2;
pub const TAB_POLES: usize = 3;

/// The page's state (`SdofTrial`), its prediction kept by the page beside it.
#[derive(Clone, Debug, PartialEq)]
pub struct SdofTrial {
    pub name: String,
    pub note: String,
    pub mass: f64,
    pub stiffness: f64,
    pub damping: f64, // the viscous damper c, which the other laws are matched to
    pub model: Model,
    pub friction_mm: f64, // friction is matched at this amplitude X
    pub relax: f64,       // the Zener element's loss peak, × f_n
    pub ghost: bool,      // under another law, the viscous mass beside it
    pub x0_mm: f64,       // plucked from here and let go (0: starts at rest)
    pub drive: bool,
    pub kind: DriveKind,
    pub amplitude: f64, // N, or the unbalance mₑe in kg·m
    pub freq_hz: f64,
    pub tune: bool, // drive at f_n
    pub sweep: bool,
    pub sweep_from: f64, // its range, × f_n
    pub sweep_to: f64,
    pub sweep_points: usize,
    pub damping_only: bool, // the loop's force: the damping alone, or with the spring
    pub tab: usize,
}

impl Default for SdofTrial {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            mass: 1.0,
            stiffness: 400.0,
            damping: 2.0,
            model: Model::Viscous,
            friction_mm: 10.0,
            relax: 1.0,
            ghost: true,
            x0_mm: 0.0,
            drive: false,
            kind: DriveKind::Force,
            amplitude: 1.0,
            freq_hz: 3.0,
            tune: false,
            sweep: false,
            sweep_from: 0.33,
            sweep_to: 3.0,
            sweep_points: 15,
            damping_only: true,
            tab: TAB_ENERGY,
        }
    }
}

/// The system the recorder's points belong to: the law and what it's matched with (not the hysteretic stand-in's
/// c, which follows the drive's frequency).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Key {
    pub model: Model,
    pub mass: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub friction_mm: f64,
    pub relax: f64,
}

impl SdofTrial {
    /// The oscillator with its viscous damper c: the page's under that law, the ghost's under the others.
    pub fn viscous(&self) -> Params {
        Params {
            mass: self.mass,
            stiffness: self.stiffness,
            damping: self.damping,
            ..Params::default()
        }
    }

    /// The viscous oscillator: its f_n, ζ and poles are the page's, whatever the law.
    pub fn oscillator(&self) -> Result<Oscillator> {
        Oscillator::new(self.mass, self.stiffness, self.damping)
    }

    pub fn zeta(&self) -> f64 {
        self.damping / (2.0 * (self.stiffness * self.mass).sqrt())
    }

    /// The four laws matched to c at f_n (no damper: matched to a vanishing one).
    pub fn matched(&self) -> Result<Matched> {
        Matched::new(
            self.mass,
            self.stiffness,
            self.zeta().max(1e-9),
            1e-3 * self.friction_mm,
            self.relax,
        )
    }

    /// The drive's frequency: f_n (to 6 decimals) for a tuned trial.
    pub fn drive_freq(&self) -> f64 {
        if self.tune {
            let f = (self.stiffness / self.mass).sqrt() / TWO_PI;
            round_half_even(f * 1e6) / 1e6
        } else {
            self.freq_hz
        }
    }

    /// The live mass under law `model` (the state's own if None), matched as the module says.
    pub fn params(&self, model: Option<Model>) -> Result<Params> {
        let model = model.unwrap_or(self.model);
        if model == Model::Viscous || self.damping <= 0.0 {
            return Ok(self.viscous());
        }
        let m = self.matched()?;
        let p = Params {
            mass: self.mass,
            stiffness: self.stiffness,
            damping: 0.0,
            ..Params::default()
        };
        Ok(match model {
            Model::Hysteretic => Params {
                damping: hysteretic_c(&m, self.drive.then(|| self.drive_freq())),
                ..p
            },
            Model::Coulomb => Params {
                friction: m.friction(),
                ..p
            },
            Model::Zener | Model::Viscous => {
                let (k0, k1, tau) = m.zener()?;
                Params {
                    stiffness: k0,
                    arm_stiffness: k1,
                    arm_damping: k1 * tau,
                    ..p
                }
            }
        })
    }

    /// Whether the viscous ghost runs beside it: asked for, under another law.
    pub fn ghosted(&self) -> bool {
        self.ghost && self.model != Model::Viscous
    }

    pub fn key(&self) -> Key {
        Key {
            model: self.model,
            mass: self.mass,
            stiffness: self.stiffness,
            damping: self.damping,
            friction_mm: self.friction_mm,
            relax: self.relax,
        }
    }

    pub fn drive(&self) -> Drive {
        Drive {
            on: self.drive,
            kind: self.kind,
            amplitude: self.amplitude,
            freq_hz: self.drive_freq(),
        }
    }

    /// The drive's force amplitude at its frequency: F, or mₑeΩ² for the unbalance.
    pub fn force_amplitude(&self) -> f64 {
        self.drive().force()
    }
}

/// The hysteretic loss's stand-in in time: c = ηk/Ω at the frequency it runs at (f_n free).
pub fn hysteretic_c(m: &Matched, freq_hz: Option<f64>) -> f64 {
    let omega = match freq_hz {
        Some(f) if f != 0.0 => TWO_PI * f,
        _ => m.omega_n(),
    };
    m.eta() * m.stiffness() / omega
}

/// Python's round(): to the nearest whole number, a half to the even one.
fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 {
        2.0 * (x / 2.0).round()
    } else {
        r
    }
}
