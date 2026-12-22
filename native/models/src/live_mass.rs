//! One live mass, the Single oscillator's body: `view_models/live_mass.py`'s `LiveMass`, which this mirrors. A
//! mass on a spring and a damper (and friction), the chain's `Simulator` with one mass, stepped as it runs and
//! changed as it runs by the simulator's live-change rules.
//!
//! What the reader does: `set_params` (a box or a grip changed m, k, c or friction), `set_drive` (on or off, its
//! kind, size or frequency; the phase runs on), `hold(x)` then `let_go()` (a pluck: the clock stops while it's
//! held, and the hand's energy is `released`), and `advance(duration)` (a frame's stretch, the part of a step
//! left over carried by a `StepClock`). `changed_at` is the time of the last change that starts a new steady
//! state. The record keeps each sample's `COLUMNS`: x, v, the force, the energies and the ledger.
//!
//! Not here yet: the Zener arm (`core/arm_mass.py`), which the page's port brings (#689's port step 2).

use std::collections::VecDeque;
use std::f64::consts::PI;

use crate::Result;
use crate::chain::ChainSystem;
use crate::forcing::{ForceController, ForceKind, ForceSettings};
use crate::simulator::Simulator;
use crate::stepping::{MAX_STEPS, StepClock, Stepper};

/// The record's columns (`live_mass.COLUMNS`).
pub const COLUMNS: [&str; 13] = [
    "x",
    "v",
    "f",
    "kinetic",
    "potential",
    "added",
    "work",
    "dissipated",
    "friction",
    "spring_work",
    "capture_loss",
    "carried_off",
    "released",
];
pub const X: usize = 0;
pub const V: usize = 1;
pub const F: usize = 2;
pub const KINETIC: usize = 3;
pub const POTENTIAL: usize = 4;
pub const ADDED: usize = 5;
pub const WORK: usize = 6;
pub const DISSIPATED: usize = 7;
pub const FRICTION: usize = 8;
pub const SPRING_WORK: usize = 9;
pub const CAPTURE_LOSS: usize = 10;
pub const CARRIED_OFF: usize = 11;
pub const RELEASED: usize = 12;

pub type Row = [f64; 13];

/// The mass on its spring and damper: kg, N/m, N·s/m, N of sliding friction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub mass: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub friction: f64,
    pub static_ratio: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            mass: 1.0,
            stiffness: 400.0,
            damping: 2.0,
            friction: 0.0,
            static_ratio: 1.0,
        }
    }
}

impl Params {
    pub fn system(&self) -> Result<ChainSystem> {
        ChainSystem::new(
            vec![self.mass],
            vec![self.stiffness],
            vec![self.damping],
            vec![self.friction],
            self.static_ratio,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriveKind {
    /// F sin Ωt.
    Force,
    /// A rotating unbalance mₑe, whose force is mₑe Ω².
    Unbalance,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drive {
    pub on: bool,
    pub kind: DriveKind,
    pub amplitude: f64, // N, or the unbalance mₑe in kg·m
    pub freq_hz: f64,
}

impl Default for Drive {
    fn default() -> Self {
        Self {
            on: false,
            kind: DriveKind::Force,
            amplitude: 1.0,
            freq_hz: 3.0,
        }
    }
}

impl Drive {
    /// The force's amplitude at its frequency (N).
    pub fn force(&self) -> f64 {
        match self.kind {
            DriveKind::Unbalance => self.amplitude * (2.0 * PI * self.freq_hz).powi(2),
            DriveKind::Force => self.amplitude,
        }
    }
}

/// The samples, oldest first, the oldest dropped past `capacity` (`SampleBuffer`).
#[derive(Clone, Debug)]
pub struct Record {
    pub t: VecDeque<f64>,
    pub rows: VecDeque<Row>,
    pub capacity: usize,
}

impl Record {
    pub fn new(capacity: usize) -> Self {
        Self {
            t: VecDeque::new(),
            rows: VecDeque::new(),
            capacity,
        }
    }

    fn push(&mut self, t: f64, row: Row) {
        if self.t.len() == self.capacity {
            self.t.pop_front();
            self.rows.pop_front();
        }
        self.t.push_back(t);
        self.rows.push_back(row);
    }

    pub fn len(&self) -> usize {
        self.t.len()
    }

    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }

    pub fn clear(&mut self) {
        self.t.clear();
        self.rows.clear();
    }
}

pub struct LiveMass {
    pub params: Params,
    pub drive: Drive,
    pub sim: Simulator,
    pub record: Record,
    pub held: Option<f64>,
    pub changed_at: f64,
    pub clock: StepClock,
}

impl LiveMass {
    pub fn new(params: Params, drive: Drive, capacity: usize) -> Result<Self> {
        let force = ForceController::new(ForceSettings {
            kind: ForceKind::Harmonic,
            ..Default::default()
        });
        let mut live = Self {
            params,
            drive,
            sim: Simulator::new(params.system()?, force)?,
            record: Record::new(capacity),
            held: None,
            changed_at: 0.0,
            clock: StepClock::default(),
        };
        live.apply_drive(drive);
        Ok(live)
    }

    pub fn x(&self) -> f64 {
        self.sim.displacement()[0]
    }

    pub fn v(&self) -> f64 {
        self.sim.velocity()[0]
    }

    /// The drive's force now (N).
    pub fn force_now(&self) -> f64 {
        self.sim.force.value()
    }

    pub fn edits(&self) -> &[f64] {
        &self.sim.edits
    }

    /// A box or a grip changed m, k, c or friction: a live change.
    pub fn set_params(&mut self, params: Params) -> Result<()> {
        if params == self.params {
            return Ok(());
        }
        self.sim.set_system(params.system()?)?;
        self.params = params;
        self.changed_at = self.t();
        Ok(())
    }

    /// Friction's force on the mass now (N), as the free-body diagram draws it: against the motion while it
    /// slides; while it sticks, what holds it, up to the static friction.
    pub fn friction_force(&self) -> f64 {
        let p = &self.params;
        if p.friction <= 0.0 {
            return 0.0;
        }
        if self.v().abs() > 1e-9 {
            return -p.friction.copysign(self.v());
        }
        let pull = -p.stiffness * self.x() + self.force_now();
        let hold = p.friction * p.static_ratio;
        -pull.clamp(-hold, hold)
    }

    pub fn set_drive(&mut self, drive: Drive) {
        if drive == self.drive {
            return;
        }
        let d = &self.drive;
        let restarts = (drive.on, drive.kind, drive.freq_hz) != (d.on, d.kind, d.freq_hz);
        self.apply_drive(drive);
        if restarts {
            self.changed_at = self.t();
        }
    }

    fn apply_drive(&mut self, drive: Drive) {
        let force = &mut self.sim.force;
        force.settings.amplitude = drive.force();
        force.settings.freq_hz = drive.freq_hz;
        if drive.on && !force.on {
            force.switch_on();
        } else if !drive.on && force.on {
            force.switch_off();
        }
        self.drive = drive;
    }

    /// A hand holds the mass still at x.
    pub fn hold(&mut self, x: f64) {
        self.held = Some(x);
        self.sim.set_state(&[x], &[0.0]);
    }

    pub fn let_go(&mut self) {
        self.held = None;
        self.changed_at = self.t();
    }

    /// Back to t = 0 at rest, the record cleared; the parameters and the drive as they are.
    pub fn reset(&mut self) {
        self.sim.reset();
        self.record.clear();
        self.changed_at = 0.0;
        self.held = None;
        self.clock.reset();
        self.apply_drive(self.drive);
    }

    fn step(&mut self, duration: f64) -> Result<usize> {
        if self.held.is_some() || duration <= 0.0 {
            return Ok(0);
        }
        let h = self.sim.step_size();
        let steps = self.clock.steps(duration, h, MAX_STEPS);
        if steps == 0 {
            return Ok(0);
        }
        let out = self.sim.advance(steps as f64 * h)?;
        let (p, s) = (self.params, &self.sim);
        for k in 0..out.len() {
            let (x, v) = (out.z[2 * k], out.z[2 * k + 1]);
            let l = out.ledger[k];
            self.record.push(
                out.t[k],
                [
                    x,
                    v,
                    out.input[k],
                    0.5 * p.mass * v * v,
                    0.5 * p.stiffness * x * x,
                    l[0],
                    l[1],
                    l[2],
                    l[3],
                    s.spring_work,
                    s.capture_loss,
                    s.carried_off,
                    s.released,
                ],
            );
        }
        Ok(out.len())
    }
}

impl Stepper for LiveMass {
    fn t(&self) -> f64 {
        self.sim.t
    }

    /// Step on by about `duration` s (nothing while held): the samples recorded.
    fn advance(&mut self, duration: f64) -> usize {
        self.step(duration).expect("a valid chain steps")
    }
}
