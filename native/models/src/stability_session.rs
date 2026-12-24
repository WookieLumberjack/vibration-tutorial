//! Rotor stability's session, `view_models/stability_session.py`'s `StabilitySession`: what the page does with its
//! run, so the egui page runs the same session the PySide6 widget does. It holds the rotor (`system`, as changed),
//! the setup it came from (`loaded`) and the live run (its waterfall fed, its trip set at `TRIP`), and keeps to the
//! Python's rules (its docstring):
//!
//! - **A setup** (`load`): the rotor as it says, from rest, heading for its speed.
//! - **A preset changed** (`preset`): a fresh rotor of that preset, from rest, the settings that aren't the rotor's
//!   kept (the tab, the theory, the waterfall's scale, the playback).
//! - **A box changed** (`edit`) and **the speed** (`set_speed`): live changes; the run carries on. The first change
//!   since the setup is kept (`handled_at`), as the time the reader played.
//! - **The whole-step rule** (`advance`): a slice under half the simulator's step rounds to none, so then it takes
//!   one whole step; a tripped run takes none.
//! - **The restart** (`restart`): from rest again, the points kept; Start after a trip restarts (`resume`).

use faer::c64;

use crate::Result;
use crate::jeffcott::hand_force;
use crate::live_rotor::LiveRotor;
use crate::rotor_system::RotorSystem;
use crate::stability::edited;
use crate::stability_trials::{StabilityTrial, TRIP};
use crate::text::number;

/// The note in place of the part's boxes when it has none.
pub const NO_BOXES: &str = "Plain journal bearings: their oil film's stiffness and damping come from the speed and \
     the load, not from boxes (the Bearings page, later, opens them up).";

pub struct StabilitySession {
    /// The setup the rotor came from (its fields the boxes don't show).
    pub loaded: StabilityTrial,
    pub system: RotorSystem,
    pub live: LiveRotor,
    pub handled_at: Option<f64>,
}

impl StabilitySession {
    pub fn new(first: StabilityTrial) -> Result<Self> {
        let system = first.system();
        let mut live = LiveRotor::new(system.clone(), 0.0)?;
        live.trip = Some(TRIP);
        live.watch_spectra();
        Ok(Self {
            loaded: first,
            system,
            live,
            handled_at: None,
        })
    }

    /// A setup: the state the controls show (the speed filled in where the trial leaves it to the preset).
    pub fn load(&mut self, trial: StabilityTrial) -> Result<StabilityTrial> {
        self.system = trial.system();
        self.handled_at = None;
        let shown = StabilityTrial {
            target_rpm: Some(trial.running_rpm()),
            ..trial.clone()
        };
        self.loaded = trial;
        self.start(&shown)?;
        Ok(shown)
    }

    /// A new preset: the state the controls show.
    pub fn preset(&mut self, state: &StabilityTrial) -> Result<StabilityTrial> {
        self.handled();
        let fresh = StabilityTrial {
            preset: state.preset.clone(),
            ..StabilityTrial::default()
        };
        self.system = fresh.system();
        self.loaded = StabilityTrial {
            tab: state.tab,
            theory: state.theory,
            log: state.log,
            playback: state.playback,
            ..fresh.clone()
        };
        let shown = StabilityTrial {
            target_rpm: Some(fresh.running_rpm()),
            ..self.loaded.clone()
        };
        self.start(&shown)?;
        Ok(shown)
    }

    /// The page's state: `read`, the controls' settings over the loaded setup, with the rotor as changed (None
    /// while it is still the setup's own).
    pub fn state(&self, read: &StabilityTrial) -> StabilityTrial {
        let rotor = (self.system != read.system()).then(|| self.system.clone());
        StabilityTrial { rotor, ..read.clone() }
    }

    /// The loaded setup without what isn't a setting (its name, note, the rotor), for the controls to be read
    /// over.
    pub fn blank(&self) -> StabilityTrial {
        StabilityTrial {
            name: String::new(),
            note: String::new(),
            rotor: None,
            ..self.loaded.clone()
        }
    }

    pub fn handled(&mut self) {
        if self.handled_at.is_none() {
            self.handled_at = Some(self.live.t());
        }
    }

    pub fn set_speed(&mut self, state: &StabilityTrial) {
        self.handled();
        self.live.set_speed(state.running_rpm());
    }

    /// Box `which` of part `element` set to `value`: a live change. True if the rotor changed.
    pub fn edit(&mut self, element: usize, which: usize, value: f64) -> Result<bool> {
        self.handled();
        self.set_system(edited(&self.system, element, which, value))
    }

    pub fn set_system(&mut self, system: RotorSystem) -> Result<bool> {
        if system == self.system {
            return Ok(false);
        }
        self.system = system.clone();
        self.live.set_system(system)?;
        Ok(true)
    }

    /// The reader's push on the disk, dragged (dx, dy) on the view.
    pub fn push(&mut self, dx: f64, dy: f64) {
        self.handled();
        self.live.hand(hand_force(&self.system, c64::new(dx, dy)));
    }

    pub fn let_go(&mut self) {
        self.live.hand(c64::new(0.0, 0.0));
    }

    pub fn tap(&mut self) {
        self.handled();
        self.live.tap();
    }

    /// From rest, heading for the state's speed at its ramp.
    pub fn start(&mut self, state: &StabilityTrial) -> Result<()> {
        self.live.set_ramp(state.ramp);
        self.live.start(self.system.clone(), 0.0)?;
        self.live.set_speed(state.running_rpm());
        Ok(())
    }

    /// From rest again, the taps' decays and the sweeps kept.
    pub fn restart(&mut self, state: &StabilityTrial) -> Result<()> {
        let (sweeps, decays) = (self.live.sweeps.clone(), self.live.decays.clone());
        self.start(state)?;
        self.live.sweeps.splice(0..0, sweeps);
        self.live.decays.splice(0..0, decays);
        Ok(())
    }

    /// Start pressed: a tripped run restarts (true).
    pub fn resume(&mut self, state: &StabilityTrial) -> Result<bool> {
        if !self.live.tripped {
            return Ok(false);
        }
        self.restart(state)?;
        Ok(true)
    }

    /// On by `duration` s, by the whole-step rule.
    pub fn advance(&mut self, duration: f64) -> Result<()> {
        if self.live.advance(duration)? == 0 && !self.live.tripped {
            let h = self.live.sim.step_size()?;
            self.live.advance(h)?;
        }
        Ok(())
    }

    /// The clock while scrubbing.
    pub fn clock(&self, t: f64) -> String {
        format!("t = {} s (paused at {} s)", number(t, 4), number(self.live.t(), 4))
    }

    /// The frame stats' context.
    pub fn context(&self, preset_name: &str) -> String {
        format!("{preset_name}, {} rpm", number(self.live.rpm(), 4))
    }
}

/// The note in place of the part's boxes: none when it has some.
pub fn boxes_note(has_boxes: bool) -> &'static str {
    if has_boxes { "" } else { NO_BOXES }
}
