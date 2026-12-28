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
//! With a Zener arm (`Params::arm_stiffness` > 0) the mass is an `ArmMass` instead (`core/arm_mass.py`); a change
//! between the two is the same live change made across two steppers (`set_params`), the books carried over.

use std::collections::VecDeque;
use std::f64::consts::PI;

use crate::Result;
use crate::arm_mass::{ArmMass, ArmSystem};
use crate::chain::{ChainSystem, change_masses};
use crate::forcing::{ForceController, ForceKind, ForceSettings};
use crate::live_run::{EnergyRow, EnergyView, balance};
use crate::simulator::Simulator;
use crate::stepping::{MAX_STEPS, StepClock, Stepper};
use crate::text::number;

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

/// The mass on its spring and damper: kg, N/m, N·s/m, N of sliding friction; and a Zener arm beside the spring,
/// its spring k₁ (0: none) in series with its dashpot c₁.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub mass: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub friction: f64,
    pub static_ratio: f64,
    pub arm_stiffness: f64,
    pub arm_damping: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            mass: 1.0,
            stiffness: 400.0,
            damping: 2.0,
            friction: 0.0,
            static_ratio: 1.0,
            arm_stiffness: 0.0,
            arm_damping: 0.0,
        }
    }
}

impl Params {
    pub fn has_arm(&self) -> bool {
        self.arm_stiffness > 0.0
    }

    /// The chain of one mass (friction and all), the arm left out.
    pub fn system(&self) -> Result<ChainSystem> {
        ChainSystem::new(
            vec![self.mass],
            vec![self.stiffness],
            vec![self.damping],
            vec![self.friction],
            self.static_ratio,
        )
    }

    /// The mass with its arm.
    pub fn arm_system(&self) -> Result<ArmSystem> {
        if self.friction > 0.0 {
            return Err("a Zener arm and friction together aren't modeled".into());
        }
        ArmSystem::new(
            self.mass,
            self.stiffness,
            self.damping,
            self.arm_stiffness,
            self.arm_damping,
        )
    }

    /// The springs' energy at x, the arm's inner end at y.
    pub fn potential(&self, x: f64, y: f64) -> f64 {
        0.5 * self.stiffness * x * x + 0.5 * self.arm_stiffness * (x - y).powi(2)
    }

    fn body(&self, force: ForceController) -> Result<Body> {
        Ok(if self.has_arm() {
            Body::Arm(Box::new(ArmMass::new(self.arm_system()?, force)?))
        } else {
            Body::Chain(Box::new(Simulator::new(self.system()?, force)?))
        })
    }
}

/// What steps the mass: the chain's simulator, or the mass with a Zener arm.
pub enum Body {
    Chain(Box<Simulator>),
    Arm(Box<ArmMass>),
}

/// The books both steppers keep, carried across a swap.
#[derive(Clone, Debug, Default)]
struct Books {
    work: f64,
    dissipated: f64,
    friction_loss: f64,
    energy_added: f64,
    released: f64,
    spring_work: f64,
    capture_loss: f64,
    carried_off: f64,
    edits: Vec<f64>,
}

macro_rules! either {
    ($body:expr, $s:ident => $e:expr) => {
        match $body {
            Body::Chain($s) => $e,
            Body::Arm($s) => $e,
        }
    };
}

macro_rules! books {
    ($s:ident) => {
        Books {
            work: $s.work,
            dissipated: $s.dissipated,
            friction_loss: $s.friction_loss,
            energy_added: $s.energy_added,
            released: $s.released,
            spring_work: $s.spring_work,
            capture_loss: $s.capture_loss,
            carried_off: $s.carried_off,
            edits: $s.edits.clone(),
        }
    };
}

macro_rules! set_books {
    ($s:ident, $b:expr) => {{
        let b = $b;
        $s.work = b.work;
        $s.dissipated = b.dissipated;
        $s.friction_loss = b.friction_loss;
        $s.energy_added = b.energy_added;
        $s.released = b.released;
        $s.spring_work = b.spring_work;
        $s.capture_loss = b.capture_loss;
        $s.carried_off = b.carried_off;
        $s.edits = b.edits;
    }};
}

impl Body {
    pub fn t(&self) -> f64 {
        either!(self, s => s.t)
    }

    pub fn x(&self) -> f64 {
        match self {
            Body::Chain(s) => s.displacement()[0],
            Body::Arm(s) => s.x(),
        }
    }

    pub fn v(&self) -> f64 {
        match self {
            Body::Chain(s) => s.velocity()[0],
            Body::Arm(s) => s.v(),
        }
    }

    pub fn force(&self) -> &ForceController {
        either!(self, s => &s.force)
    }

    fn force_mut(&mut self) -> &mut ForceController {
        either!(self, s => &mut s.force)
    }

    pub fn edits(&self) -> &[f64] {
        either!(self, s => &s.edits)
    }

    pub fn stored_energy(&self) -> f64 {
        either!(self, s => s.stored_energy())
    }

    /// (spring_work, capture_loss, carried_off, released).
    fn change_terms(&self) -> [f64; 4] {
        either!(self, s => [s.spring_work, s.capture_loss, s.carried_off, s.released])
    }

    fn books(&self) -> Books {
        either!(self, s => books!(s))
    }

    fn set_books(&mut self, b: Books) {
        either!(self, s => set_books!(s, b))
    }

    fn set_state(&mut self, x: f64, v: f64) {
        match self {
            Body::Chain(s) => s.set_state(&[x], &[v]),
            Body::Arm(s) => s.set_state(x, v),
        }
    }

    fn reset(&mut self) {
        either!(self, s => s.reset())
    }

    fn step_size(&self) -> f64 {
        either!(self, s => s.step_size())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriveKind {
    /// F sin Ωt.
    Force,
    /// A rotating unbalance mₑe, whose force is mₑe Ω².
    Unbalance,
}

crate::plain_by_index!(DriveKind, [DriveKind::Force, DriveKind::Unbalance]);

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

/// The samples, oldest first, the oldest dropped past `capacity` (`SampleBuffer`): `N` columns a row (the live
/// mass's 13 by default; the live pendulum's 8).
#[derive(Clone, Debug)]
pub struct Record<const N: usize = 13> {
    pub t: VecDeque<f64>,
    pub rows: VecDeque<[f64; N]>,
    pub capacity: usize,
}

impl<const N: usize> Record<N> {
    pub fn new(capacity: usize) -> Self {
        Self {
            t: VecDeque::new(),
            rows: VecDeque::new(),
            capacity,
        }
    }

    pub(crate) fn push(&mut self, t: f64, row: [f64; N]) {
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

    /// The index of the first sample within the last `seconds` of the record (`SampleBuffer.window`).
    pub fn window_start(&self, seconds: f64) -> usize {
        match self.t.back() {
            Some(end) => self.t.partition_point(|t| *t < end - seconds),
            None => 0,
        }
    }

    /// Column `c` from sample `from` on.
    pub fn column(&self, c: usize, from: usize) -> Vec<f64> {
        self.rows.range(from..).map(|r| r[c]).collect()
    }

    /// Column `c` at time `t`, linear between samples and held past the ends (`np.interp`); None if empty.
    pub fn interp(&self, c: usize, t: f64) -> Option<f64> {
        let n = self.t.len();
        if n == 0 {
            return None;
        }
        if t <= self.t[0] {
            return Some(self.rows[0][c]);
        }
        if t >= self.t[n - 1] {
            return Some(self.rows[n - 1][c]);
        }
        let i = self.t.partition_point(|s| *s <= t); // t[i-1] <= t < t[i]
        let (t0, t1) = (self.t[i - 1], self.t[i]);
        let (y0, y1) = (self.rows[i - 1][c], self.rows[i][c]);
        Some(y0 + (t - t0) * (y1 - y0) / (t1 - t0))
    }

    pub fn clear(&mut self) {
        self.t.clear();
        self.rows.clear();
    }
}

pub struct LiveMass {
    pub params: Params,
    pub drive: Drive,
    pub sim: Body,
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
            sim: params.body(force)?,
            record: Record::new(capacity),
            held: None,
            changed_at: 0.0,
            clock: StepClock::default(),
        };
        live.apply_drive(drive);
        Ok(live)
    }

    pub fn x(&self) -> f64 {
        self.sim.x()
    }

    pub fn v(&self) -> f64 {
        self.sim.v()
    }

    /// The drive's force now (N).
    pub fn force_now(&self) -> f64 {
        self.sim.force().value()
    }

    pub fn edits(&self) -> &[f64] {
        self.sim.edits()
    }

    /// The Zener arm's pull on the mass (N; 0 without one).
    pub fn arm_force(&self) -> f64 {
        match &self.sim {
            Body::Arm(s) => s.arm_force(),
            Body::Chain(_) => 0.0,
        }
    }

    /// A box or a grip changed m, k, c, friction or the arm: a live change.
    pub fn set_params(&mut self, params: Params) -> Result<()> {
        if params == self.params {
            return Ok(());
        }
        match &mut self.sim {
            Body::Chain(s) if !params.has_arm() => s.set_system(params.system()?)?,
            Body::Arm(s) if params.has_arm() => s.set_system(params.arm_system()?)?,
            _ => self.swap(params)?,
        }
        self.params = params;
        self.changed_at = self.t();
        Ok(())
    }

    /// A change between a plain mass and one with a Zener arm: the same live change, made across two steppers. x
    /// carries on, the mass by the capture rules; an arm added starts relaxed (y = x), and one taken away takes
    /// its stretch's energy with it: the springs' change is booked as spring work, and the books carry over.
    fn swap(&mut self, params: Params) -> Result<()> {
        let (x, v, t) = (self.x(), self.v(), self.t());
        let (y_old, u) = match &self.sim {
            Body::Arm(s) => (s.arm(), s.input_end()),
            Body::Chain(s) => (x, s.input_end()),
        };
        let change = change_masses(&[self.params.mass], &[params.mass], &[v]);
        let v_new = change.rates[0];
        let spring = params.potential(x, x) - self.params.potential(x, y_old);
        let mut books = self.sim.books();
        books.spring_work += spring;
        books.capture_loss += change.capture_loss;
        books.carried_off += change.carried_off;
        books.energy_added += spring - change.capture_loss - change.carried_off;
        books.edits.push(t);
        let mut new = params.body(self.sim.force().clone())?;
        match &mut new {
            Body::Chain(s) => s.resume(t, u, vec![x, v_new]),
            Body::Arm(s) => s.resume(t, u, [x, v_new, x]),
        }
        new.set_books(books);
        self.sim = new;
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
        let force = self.sim.force_mut();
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
        self.sim.set_state(x, 0.0);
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
        let p = self.params;
        // (t, x, v, y, f, ledger) for each sample: y the arm's inner end (x without one: no stretch)
        let samples: Vec<(f64, f64, f64, f64, f64, [f64; 4])> = match &mut self.sim {
            Body::Chain(s) => {
                let out = s.advance(steps as f64 * h)?;
                (0..out.len())
                    .map(|k| {
                        let x = out.z[2 * k];
                        (out.t[k], x, out.z[2 * k + 1], x, out.input[k], out.ledger[k])
                    })
                    .collect()
            }
            Body::Arm(s) => {
                let out = s.advance(steps as f64 * h)?;
                (0..out.len())
                    .map(|k| (out.t[k], out.x[k], out.v[k], out.arm[k], out.input[k], out.ledger[k]))
                    .collect()
            }
        };
        let [spring_work, capture_loss, carried_off, released] = self.sim.change_terms();
        for &(t, x, v, y, f, l) in &samples {
            self.record.push(
                t,
                [
                    x,
                    v,
                    f,
                    0.5 * p.mass * v * v,
                    p.potential(x, y),
                    l[0],
                    l[1],
                    l[2],
                    l[3],
                    spring_work,
                    capture_loss,
                    carried_off,
                    released,
                ],
            );
        }
        Ok(samples.len())
    }
}

impl Stepper for LiveMass {
    fn t(&self) -> f64 {
        self.sim.t()
    }

    /// Step on by about `duration` s (nothing while held): the samples recorded.
    fn advance(&mut self, duration: f64) -> usize {
        self.step(duration).expect("a valid chain steps")
    }
}

// ------------------------------------------------------------------ what the page shows from the record

/// A free decay's peaks and what they say (`ring_down`).
#[derive(Clone, Debug, PartialEq)]
pub struct RingDown {
    pub times: Vec<f64>,
    pub heights: Vec<f64>,
    pub ratio: f64,     // each peak over the one after it, on average
    pub decrement: f64, // δ = ln ratio
    pub zeta: f64,      // δ/√(4π² + δ²)
    pub text: String,
}

/// The peaks of a free decay (the samples since its release) and the damping they give, or None with fewer than
/// three peaks, or a swing that isn't dying away.
pub fn ring_down(t: &[f64], x: &[f64]) -> Option<RingDown> {
    if t.len() < 8 {
        return None;
    }
    let (times, heights) = crate::oscillator::peaks(t, x);
    let top = heights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let floor = 1e-9 * if heights.is_empty() { 1.0 } else { top };
    let (times, heights): (Vec<f64>, Vec<f64>) = times.into_iter().zip(heights).filter(|(_, h)| *h > floor).unzip();
    let n = heights.len();
    if n < 3 || heights[n - 1] >= heights[0] {
        return None;
    }
    let decrement = (heights[0] / heights[n - 1]).ln() / (n - 1) as f64;
    let zeta = decrement / ((2.0 * PI).powi(2) + decrement * decrement).sqrt();
    let ratio = decrement.exp();
    let text = format!(
        "Each peak is {} of the one before: δ = ln {} = {}, so ζ = {}.",
        number(1.0 / ratio, 3),
        number(ratio, 3),
        number(decrement, 3),
        number(zeta, 3)
    );
    Some(RingDown {
        times,
        heights,
        ratio,
        decrement,
        zeta,
        text,
    })
}

/// The energy balance over the record `(t, rows)` and the ledger at its end, or None if empty.
pub fn energy_view(t: &[f64], rows: &[Row]) -> Option<EnergyView> {
    let end = rows.last()?;
    let col = |f: &dyn Fn(&Row) -> f64| rows.iter().map(f).collect::<Vec<f64>>();
    let stored = col(&|r| r[KINETIC] + r[POTENTIAL]);
    let ledger = vec![
        EnergyRow::new("Put in by the drive", end[WORK], "force"),
        EnergyRow::new("Put in by your hand", end[RELEASED], "muted"),
        EnergyRow::new("Changing the spring", end[SPRING_WORK], "energy.potential"),
        EnergyRow::new("Lost capturing mass", -end[CAPTURE_LOSS], "energy.added"),
        EnergyRow::new("Carried off by mass", -end[CARRIED_OFF], "energy.added"),
        EnergyRow::new("Taken out by the damper", -end[DISSIPATED], "energy.dissipated"),
        EnergyRow::new("Taken out by friction", -end[FRICTION], "energy.friction"),
        EnergyRow::new("Stored now", stored[stored.len() - 1], "energy.stored"),
    ];
    Some(balance(
        t.to_vec(),
        stored,
        col(&|r| r[WORK] + r[RELEASED]),
        col(&|r| r[DISSIPATED] + r[FRICTION]),
        col(&|r| r[SPRING_WORK] - r[CAPTURE_LOSS] - r[CARRIED_OFF]),
        ledger,
        "what was put in, less what was taken out, with the changes' own terms",
    ))
}
