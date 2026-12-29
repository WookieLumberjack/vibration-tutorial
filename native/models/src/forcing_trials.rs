//! Forcing an oscillator's state, `view_models/forcing.py`'s `ForcingTrial`: Defaults, the trials and the problems
//! share it. The trials themselves, their notes and predictions are the export's (`native/data/forcing_page.json`);
//! the page keeps a trial's prediction beside its state.

use crate::oscillator::Oscillator;
use crate::periodic::{Forcing, Wave};
use crate::transient::{Pulse, PulseKind};

pub const TAB_CONV: usize = 0;
pub const TAB_PULSE: usize = 1;
pub const TAB_HARM: usize = 2;
pub const TAB_THEORY: usize = 3;

/// How a trial sets it going: fire the one-off force from rest, or switch the wave on from rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    Apply,
    Wave,
}

crate::plain_by_index!(Start, [Start::Apply, Start::Wave]);

/// The page's state: the oscillator (m, k, c), the one-off force *Apply* fires (its kind, size and length), the
/// periodic force *Wave* switches on (its shape, size, frequency or a tune to f<sub>n</sub>/n, and duty), how many
/// harmonics the Harmonics tab shows, the tab, whether the theory is drawn, and how a trial sets it going (None: at
/// rest).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct ForcingTrial {
    pub name: String,
    pub note: String,
    pub mass: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub kind: PulseKind,
    /// N, or for a hit its impulse, N·s.
    pub amplitude: f64,
    /// s: a pulse's length, a ramp's rise time.
    pub duration: f64,
    pub wave: Wave,
    /// N, or for hammer blows each blow's impulse, N·s.
    pub wave_amplitude: f64,
    pub freq_hz: f64,
    /// The rectangular pulses' fraction of the period.
    pub duty: f64,
    pub harmonics: usize,
    /// Set the wave's frequency to f_n / tune (0: freq_hz as it is).
    pub tune: usize,
    pub tab: usize,
    pub theory: bool,
    pub start: Option<Start>,
}

impl Default for ForcingTrial {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            mass: 1.0,
            stiffness: 400.0,
            damping: 2.0,
            kind: PulseKind::Step,
            amplitude: 1.0,
            duration: 0.1,
            wave: Wave::Square,
            wave_amplitude: 1.0,
            freq_hz: 1.0,
            duty: 0.25,
            harmonics: 5,
            tune: 0,
            tab: TAB_CONV,
            theory: false,
            start: None,
        }
    }
}

impl ForcingTrial {
    /// The oscillator, or None if a box holds what no oscillator has (a mass or a spring not positive).
    pub fn try_oscillator(&self) -> Option<Oscillator> {
        Oscillator::new(self.mass, self.stiffness, self.damping).ok()
    }

    pub fn oscillator(&self) -> Oscillator {
        self.try_oscillator().expect("a valid oscillator")
    }

    pub fn pulse(&self) -> Pulse {
        Pulse::new(self.kind, self.amplitude, self.duration)
    }

    /// The wave's frequency: the box's, or f<sub>n</sub>/tune (rounded to 4 places, as the box shows it).
    pub fn wave_hz(&self) -> f64 {
        if self.tune == 0 {
            return self.freq_hz;
        }
        let f = self.oscillator().natural_hz() / self.tune as f64;
        format!("{f:.4}").parse().expect("a number formatted")
    }

    pub fn forcing(&self) -> Forcing {
        Forcing {
            wave: self.wave,
            amplitude: self.wave_amplitude,
            freq_hz: self.wave_hz(),
            duty: self.duty,
        }
    }
}
