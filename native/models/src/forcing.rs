//! The chain's excitation, switched on and off by the reader: `core/forcing.py`'s `ForceController`, which this
//! mirrors. A force on one mass, or the ground's motion x_g(t) behind element 0, as a step, a harmonic, a
//! rectangular pulse or a chirp (linear or logarithmic in frequency).
//!
//! The phase is integrated (+= 2π f dt), so a frequency changed mid-run joins on without a jump; a chirp's at the
//! frequency of each step's middle (exact for a linear sweep), and it switches off at the sweep's end.

use std::f64::consts::PI;

const TWO_PI: f64 = 2.0 * PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForceKind {
    Step,
    Harmonic,
    Pulse,
    Chirp,
}

crate::plain_by_name!(ForceKind, crate::sim_trials::kind_from_key);

#[derive(Clone, Debug, PartialEq)]
pub struct ForceSettings {
    pub target: usize, // the mass a force pushes (0-based)
    pub kind: ForceKind,
    pub amplitude: f64,      // N
    pub freq_hz: f64,        // harmonic only
    pub pulse_duration: f64, // s, pulse only
    pub sweep_start_hz: f64, // chirp only
    pub sweep_end_hz: f64,
    pub sweep_time: f64,     // s
    pub sweep_log: bool,     // equal time per octave instead of per Hz
    pub base: bool,          // move the ground instead of pushing a mass
    pub base_amplitude: f64, // m, ground motion only
}

impl Default for ForceSettings {
    fn default() -> Self {
        Self {
            target: 0,
            kind: ForceKind::Harmonic,
            amplitude: 10.0,
            freq_hz: 1.0,
            pulse_duration: 0.05,
            sweep_start_hz: 0.5,
            sweep_end_hz: 8.0,
            sweep_time: 60.0,
            sweep_log: false,
            base: false,
            base_amplitude: 0.01,
        }
    }
}

impl ForceSettings {
    /// The highest frequency the waveform reaches (0 for a step or a pulse).
    pub fn max_freq_hz(&self) -> f64 {
        match self.kind {
            ForceKind::Harmonic => self.freq_hz,
            ForceKind::Chirp => self.sweep_start_hz.max(self.sweep_end_hz),
            _ => 0.0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ForceController {
    pub settings: ForceSettings,
    pub on: bool,
    pub phase: f64,
    pub pulse_remaining: f64,
    pub sweep_elapsed: f64, // s since the chirp started
}

impl ForceController {
    pub fn new(settings: ForceSettings) -> Self {
        Self {
            settings,
            ..Self::default()
        }
    }

    pub fn switch_on(&mut self) {
        if self.settings.kind == ForceKind::Pulse {
            self.fire_pulse();
            return;
        }
        if !self.on {
            self.phase = 0.0;
            self.sweep_elapsed = 0.0;
        }
        self.on = true;
    }

    pub fn switch_off(&mut self) {
        self.on = false;
        self.pulse_remaining = 0.0;
    }

    pub fn fire_pulse(&mut self) {
        self.pulse_remaining = self.settings.pulse_duration;
    }

    pub fn reset(&mut self) {
        self.switch_off();
        self.phase = 0.0;
    }

    pub fn active(&self) -> bool {
        self.on || self.pulse_remaining > 0.0
    }

    /// The waveform's peak: N for a force, m for the ground's motion.
    pub fn amplitude(&self) -> f64 {
        if self.settings.base {
            self.settings.base_amplitude
        } else {
            self.settings.amplitude
        }
    }

    /// A harmonic's or a chirp's frequency now, or `elapsed` s into the sweep (Hz).
    pub fn frequency(&self, elapsed: Option<f64>) -> Option<f64> {
        let s = &self.settings;
        match s.kind {
            ForceKind::Harmonic => Some(s.freq_hz),
            ForceKind::Chirp => {
                let frac = (elapsed.unwrap_or(self.sweep_elapsed) / s.sweep_time).min(1.0);
                Some(sweep(s, frac))
            }
            _ => None,
        }
    }

    /// The force (N), or the ground's displacement (m), now.
    pub fn value(&self) -> f64 {
        if self.pulse_remaining > 0.0 {
            return self.amplitude();
        }
        if !self.on {
            return 0.0;
        }
        match self.settings.kind {
            ForceKind::Step => self.amplitude(),
            ForceKind::Harmonic | ForceKind::Chirp => self.amplitude() * self.phase.sin(),
            ForceKind::Pulse => 0.0,
        }
    }

    /// The input `value` gives after each of the next `steps` advances by dt, moving on as they do
    /// (`ForceController.samples`): the phase the running sum of the same increments, a chirp off at the step its
    /// sweep ends, a pulse ending where its remainder does.
    pub fn samples(&mut self, dt: f64, steps: usize) -> Vec<f64> {
        let mut out = vec![0.0; steps];
        if steps == 0 {
            return out;
        }
        let s = self.settings.clone();
        let mut on = if self.on { steps } else { 0 };
        let phase: Option<Vec<f64>> = if self.on && s.kind == ForceKind::Chirp {
            let mut elapsed = Vec::with_capacity(steps + 1);
            elapsed.push(self.sweep_elapsed);
            for k in 0..steps {
                elapsed.push(elapsed[k] + dt);
            }
            on = (1..=steps)
                .find(|&k| elapsed[k] >= s.sweep_time - 1e-12)
                .map_or(steps, |k| k - 1);
            let moved = (on + 1).min(steps);
            let mut acc = 0.0;
            let phase = elapsed[..moved]
                .iter()
                .map(|e| {
                    acc += TWO_PI * dt * sweep(&s, ((e + 0.5 * dt) / s.sweep_time).min(1.0));
                    self.phase + acc
                })
                .collect();
            self.sweep_elapsed = elapsed[moved];
            Some(phase)
        } else if self.on && s.kind == ForceKind::Harmonic {
            let inc = TWO_PI * s.freq_hz * dt;
            let mut acc = 0.0;
            Some(
                (0..steps)
                    .map(|_| {
                        acc += inc;
                        self.phase + acc
                    })
                    .collect(),
            )
        } else {
            None
        };
        let amplitude = self.amplitude();
        if let Some(mut phase) = phase {
            for p in phase.iter_mut() {
                *p = p.rem_euclid(TWO_PI);
            }
            for (o, p) in out.iter_mut().zip(&phase).take(on) {
                *o = amplitude * p.sin();
            }
            self.phase = *phase.last().expect("steps > 0");
        } else if s.kind == ForceKind::Step {
            out[..on].fill(amplitude);
        }
        if self.pulse_remaining > 0.0 {
            let mut left = self.pulse_remaining;
            let mut lasts = steps;
            for k in 0..steps {
                left -= dt;
                if lasts == steps && left < 1e-12 {
                    lasts = k;
                }
            }
            if self.on && on < steps {
                lasts = lasts.min(on); // a chirp that ends cuts a pulse short as it switches off
            }
            out[..lasts].fill(amplitude);
            self.pulse_remaining = if lasts < steps { 0.0 } else { left };
        }
        if self.on && on < steps {
            self.switch_off();
        }
        out
    }
}

/// A chirp's frequency `frac` of the way through its sweep (Hz).
fn sweep(s: &ForceSettings, frac: f64) -> f64 {
    let (f0, f1) = (s.sweep_start_hz, s.sweep_end_hz);
    if s.sweep_log {
        f0 * (f1 / f0).powf(frac)
    } else {
        f0 + (f1 - f0) * frac
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_harmonic_runs_on_from_its_phase() {
        let mut f = ForceController::new(ForceSettings {
            amplitude: 2.0,
            freq_hz: 5.0,
            ..Default::default()
        });
        assert_eq!(f.samples(1e-3, 3), vec![0.0; 3]);
        f.switch_on();
        let a = f.samples(1e-3, 100);
        let b = f.samples(1e-3, 100);
        assert!((a[99] - 2.0 * (TWO_PI * 5.0 * 0.1).sin()).abs() < 1e-12);
        assert!((b[99] - 2.0 * (TWO_PI * 5.0 * 0.2).sin()).abs() < 1e-12);
        assert!((f.value() - b[99]).abs() < 1e-15);
    }

    #[test]
    fn a_pulse_lasts_its_duration_and_a_chirp_ends() {
        let mut f = ForceController::new(ForceSettings {
            kind: ForceKind::Pulse,
            pulse_duration: 0.01,
            ..Default::default()
        });
        f.switch_on();
        let out = f.samples(1e-3, 20);
        assert_eq!(out.iter().filter(|&&v| v != 0.0).count(), 9);
        assert!(!f.active());
        let mut f = ForceController::new(ForceSettings {
            kind: ForceKind::Chirp,
            sweep_time: 0.01,
            ..Default::default()
        });
        f.switch_on();
        let out = f.samples(1e-3, 20);
        assert!(out[..9].iter().all(|&v| v != 0.0) && out[9..].iter().all(|&v| v == 0.0));
        assert!(!f.on);
    }
}
