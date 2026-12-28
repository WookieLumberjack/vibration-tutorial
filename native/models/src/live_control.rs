//! Active control's live run, as `view_models/live_control.py`, which this mirrors: the chain stepped live with a
//! feedback loop on it, tapped, shaken by a sine or by the floor, its loop's gain, sensor, actuator and lag changed as
//! it runs.
//!
//! The loop is opened at the actuator (`active_control::control_loop`). Closed, z' = (A + b kᵀ) z + d w is linear and
//! stepped exactly by the FOH update, w the disturbance. The actuator pushes at most `Control::limit` N: once the force
//! asked for passes it, it pushes its limit, the loop open (z' = A z + d w ± b u_max), until the force asked for comes
//! back inside it; the switch falls on a step. With the loop off the actuator pushes nothing, the lags still
//! following the sensor.
//!
//! The disturbance (`Kind`): `Tap`, a hammer's blow J on a mass (its speed jumps by J/m); `Sine`, F sin φ on a mass,
//! φ carried from step to step; `Floor`, the floor under the first spring moving Y sin φ, pushing the first mass with
//! k₁y + c₁ẏ.
//!
//! What's measured: `damping_point`, a tap's ring, every mass's, split into its damped exponentials by one matrix
//! pencil over them all (`ring_poles`), while the loop was linear (`linear_ring`); `response_measurement`, the steady
//! response over the input at the drive (`recorder::measure`); `free_body`, the forces on the actuator's mass.
//!
//! Working on it: each step is the Python's, its segments between saturation's switches stepped one step at a time;
//! checked against `tests/golden/live_control.json` (`tests/active_control.rs`).

use faer::linalg::solvers::DenseSolveCore;
use faer::{Mat as FMat, c64};
use vib_kernels::linalg::Mat;

use crate::Result;
use crate::active_control::{
    Controller, Law, Loop, TWO_PI, Tmd, chain_modes, closed_loop, control_loop, eigvals, frf, tmd_for,
};
use crate::chain::{ChainSystem, change_masses};
use crate::free_body::{ArrowScale, FreeBody, arrow, fsum};
use crate::identification::lstsq_complex;
use crate::live_signals::SampleBuffer;
use crate::recorder::{Measurement, measure};
use crate::simulator::foh_input_step;
use crate::stepping::StepClock;

pub const STEPS_PER_PERIOD: f64 = 40.0; // of the fastest mode or the drive
pub const LONGEST_STEP: f64 = 1.0 / 128.0; // s
pub const MAX_STEPS: usize = 100_000; // in one `advance`
pub const RING_PERIODS: f64 = 6.0; // of mode 1: how long a ring `damping_point` waits for
pub const RING_FLOOR: f64 = 1e-3; // of its start: a ring that has died away to this is long enough
pub const RING_POINTS: usize = 400; // the ring resampled to at most this many points for the pencil
pub const RING_LEAST: usize = 48; // samples: a shorter ring isn't measured
pub const RING_ORDER: usize = 24; // the most exponentials the ring is split into
pub const RING_RANK: f64 = 1e-8; // singular values below this share of the largest are rounding
pub const RING_TRACE: f64 = 1e-4; // a pole carrying less of the ring than this share of the largest is dropped
pub const SPLIT: f64 = 1e-6; // of |λ|: a pole with less imaginary part is real (a double pole splits by ~√ε)
pub const CAPACITY: usize = 200_000;
const MARK_GAP: f64 = 0.25; // s: changes closer than this share one mark (`live_run.MARK_GAP`)

/// What disturbs the chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Tap,
    Sine,
    Floor,
}

impl Kind {
    pub const ALL: [Kind; 3] = [Kind::Tap, Kind::Sine, Kind::Floor];

    pub fn text(self) -> &'static str {
        match self {
            Kind::Tap => "tap",
            Kind::Sine => "sine",
            Kind::Floor => "floor",
        }
    }

    pub fn from_text(text: &str) -> Option<Kind> {
        Kind::ALL.into_iter().find(|k| k.text() == text)
    }
}

/// The loop as the reader sets it: 0-based masses, the gain (N·s/m, or N/m for `Position`), each lag's time constant
/// (s), the actuator's limit (N; inf: none), and whether the loop is on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Control {
    pub sensor: usize,
    pub actuator: usize,
    pub gain: f64,
    pub lag: f64,
    pub law: Law,
    pub limit: f64,
    pub on: bool,
}

impl Default for Control {
    fn default() -> Self {
        Control {
            sensor: 3,
            actuator: 3,
            gain: 20.0,
            lag: 0.0,
            law: Law::Velocity,
            limit: f64::INFINITY,
            on: true,
        }
    }
}

impl Control {
    pub fn controller(&self) -> Controller {
        Controller {
            sensor: self.sensor,
            actuator: self.actuator,
            gain: self.gain,
            lag: self.lag,
            law: self.law,
        }
    }
}

/// What disturbs the chain: a tap's impulse (N·s), a sine's force (N) on `mass` (0-based), or the floor's motion (m),
/// at `freq` Hz.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Disturbance {
    pub kind: Kind,
    pub mass: usize,
    pub freq: f64,
    pub force: f64,
    pub floor: f64,
    pub impulse: f64,
}

impl Default for Disturbance {
    fn default() -> Self {
        Disturbance {
            kind: Kind::Tap,
            mass: 3,
            freq: 1.0,
            force: 1.0,
            floor: 0.001,
            impulse: 0.05,
        }
    }
}

/// The system a point is measured on: the chain, the loop but its gain (`with_gain` puts it back), the absorber and
/// the disturbance's kind.
#[derive(Clone, Debug, PartialEq)]
pub struct Key {
    pub system: [Vec<f64>; 3],
    pub control: Control,
    pub absorber: Option<f64>,
    pub kind: Kind,
}

/// A state split into what carries over between layouts.
struct Parts {
    x: Vec<f64>,
    v: Vec<f64>,
    absorber: Option<(f64, f64)>, // its x, v
    lags: Option<Vec<f64>>,       // u₁, u₂
}

/// (Φ, g₀, g₁) for each input: the disturbance's and the actuator's (Φ shared).
struct Update {
    phi: Mat,
    w: (Vec<f64>, Vec<f64>),
    u: (Vec<f64>, Vec<f64>),
}

pub struct LiveControl {
    pub system: ChainSystem,
    pub control: Control,
    pub disturbance: Disturbance,
    pub ratio: Option<f64>,
    pub tmd: Option<Tmd>,
    pub clock: StepClock,
    pub t: f64,
    pub dropped: f64,
    pub changed_at: f64,
    pub edits: Vec<f64>,
    pub h: f64,
    pub z: Vec<f64>,
    pub record: SampleBuffer, // every mass's x, the absorber's, the actuator's force, the disturbance, the phase
    pub lp: Loop,
    pub d: Vec<f64>, // the disturbance's column
    pub phase: f64,  // the drive's (`SineDrive`)
    pub tapped: bool,
    capacity: usize,
    w: f64,         // the disturbance's input at the last step
    u: f64,         // the actuator's force at the last step
    saturated: f64, // 0: linear; ±1: pushing its limit that way
    closed: Option<Update>,
    open: Option<Update>,
}

impl LiveControl {
    pub fn new(
        system: &ChainSystem,
        control: Control,
        disturbance: Disturbance,
        absorber: Option<f64>,
        capacity: usize,
    ) -> Result<LiveControl> {
        let n = system.n();
        let mut run = LiveControl {
            system: system.linear(),
            control,
            disturbance,
            ratio: absorber,
            tmd: None,
            clock: StepClock::default(),
            t: 0.0,
            dropped: 0.0,
            changed_at: 0.0,
            edits: Vec::new(),
            h: LONGEST_STEP,
            z: Vec::new(),
            record: SampleBuffer::new(n + 4, capacity),
            lp: control_loop(system, None, None),
            d: Vec::new(),
            phase: 0.0,
            tapped: false,
            capacity,
            w: 0.0,
            u: 0.0,
            saturated: 0.0,
            closed: None,
            open: None,
        };
        run.control = run.fit_control(control);
        run.disturbance = run.fit_disturbance(disturbance);
        run.reset()?;
        Ok(run)
    }

    pub fn n(&self) -> usize {
        self.system.n()
    }

    fn clamp(&self, i: usize) -> usize {
        i.min(self.n() - 1)
    }

    fn fit_control(&self, c: Control) -> Control {
        Control {
            sensor: self.clamp(c.sensor),
            actuator: self.clamp(c.actuator),
            gain: c.gain.max(0.0),
            lag: c.lag.max(0.0),
            limit: c.limit.max(0.0),
            ..c
        }
    }

    fn fit_disturbance(&self, d: Disturbance) -> Disturbance {
        Disturbance {
            mass: self.clamp(d.mass),
            freq: d.freq.max(1e-3),
            ..d
        }
    }

    fn hang(&mut self) -> Result<()> {
        self.tmd = match self.ratio {
            None => None,
            Some(r) => Some(tmd_for(&self.system, self.control.actuator, r)?),
        };
        Ok(())
    }

    /// The loop's matrices, the disturbance's column, and the step (`_build`).
    fn build(&mut self) {
        let lp = control_loop(&self.system, Some(&self.control.controller()), self.tmd.as_ref());
        let d = self.disturbance;
        let col = if d.kind == Kind::Floor { 0 } else { d.mass };
        self.d = (0..lp.b.rows).map(|i| lp.b.at(i, col)).collect();
        let mut fastest = if d.kind != Kind::Tap { d.freq } else { 0.0 };
        let closed = lp.closed();
        for a in [&lp.a, &closed] {
            let big = eigvals(a)
                .iter()
                .filter(|l| l.im > SPLIT * l.norm())
                .map(|l| l.norm())
                .fold(f64::NEG_INFINITY, f64::max);
            if big.is_finite() {
                fastest = fastest.max(big / TWO_PI);
            }
        }
        let h = LONGEST_STEP.min(1.0 / (STEPS_PER_PERIOD * fastest.max(1e-3)));
        self.h = 2f64.powf(h.log2().floor());
        let update = |a: &Mat| {
            let (phi, g0w, g1w) = foh_input_step(a, &self.d, None, self.h);
            let (_, g0u, g1u) = foh_input_step(a, &lp.bu, None, self.h);
            Update {
                phi,
                w: (g0w, g1w),
                u: (g0u, g1u),
            }
        };
        self.closed = Some(update(&closed));
        self.open = Some(update(&lp.a));
        self.lp = lp;
    }

    fn layout(&self) -> usize {
        self.n() + usize::from(self.tmd.is_some())
    }

    fn split(&self) -> Parts {
        let (n, z) = (self.n(), &self.z);
        let m = self.layout();
        Parts {
            x: z[..n].to_vec(),
            v: z[m..m + n].to_vec(),
            absorber: self.tmd.map(|_| (z[n], z[m + n])),
            lags: (z.len() > 2 * m).then(|| z[2 * m..].to_vec()),
        }
    }

    /// `p` in the layout `build` made, an absorber hung moving with its mass, lags added at zero.
    fn join(&self, p: Parts) -> Vec<f64> {
        let n = self.n();
        let m = self.layout();
        let mut z = vec![0.0; self.lp.a.rows];
        z[..n].copy_from_slice(&p.x);
        z[m..m + n].copy_from_slice(&p.v);
        if let Some(t) = self.tmd {
            let (x, v) = p.absorber.unwrap_or((p.x[t.mass], p.v[t.mass]));
            z[n] = x;
            z[m + n] = v;
        }
        if z.len() > 2 * m
            && let Some(lags) = p.lags
        {
            z[2 * m..].copy_from_slice(&lags);
        }
        z
    }

    fn mark_change(&mut self) {
        self.changed_at = self.t.max(self.changed_at);
        match self.edits.last_mut() {
            Some(last) if self.t - *last < MARK_GAP => *last = self.t,
            _ => self.edits.push(self.t),
        }
    }

    fn changed(&mut self, parts: Parts) {
        self.build();
        self.z = self.join(parts);
        self.saturated = 0.0;
        self.mark_change();
    }

    /// Back to t = 0 at rest, the chain and the loop as they are.
    pub fn reset(&mut self) -> Result<()> {
        self.t = 0.0;
        self.dropped = 0.0;
        self.clock = StepClock::default();
        self.changed_at = 0.0;
        self.edits.clear();
        self.hang()?;
        self.build();
        self.z = vec![0.0; self.lp.a.rows];
        self.phase = 0.0;
        self.w = 0.0;
        self.u = 0.0;
        self.saturated = 0.0;
        self.tapped = false;
        self.record = SampleBuffer::new(self.n() + 4, self.capacity);
        Ok(())
    }

    /// The chain changed as it runs: its masses by `change_masses`' rule (momentum kept), the stretch kept.
    pub fn set_system(&mut self, system: &ChainSystem) -> Result<()> {
        if system.n() != self.n() {
            return Err("another size of chain is a new run".into());
        }
        let s = &self.system;
        if system.masses() == s.masses() && system.stiffness() == s.stiffness() && system.damping() == s.damping() {
            return Ok(());
        }
        let mut parts = self.split();
        parts.v = change_masses(s.masses(), system.masses(), &parts.v).rates;
        self.system = system.linear();
        self.changed(parts);
        Ok(())
    }

    pub fn set_control(&mut self, control: Control) {
        let control = self.fit_control(control);
        if control == self.control {
            return;
        }
        let parts = self.split();
        self.control = control;
        self.changed(parts);
    }

    pub fn set_disturbance(&mut self, disturbance: Disturbance) {
        let d = self.fit_disturbance(disturbance);
        if d == self.disturbance {
            return;
        }
        let parts = self.split();
        self.disturbance = d;
        if d.kind == Kind::Tap {
            self.w = 0.0;
        }
        self.changed(parts);
    }

    /// Hang an absorber of mass ratio `ratio` on the actuator's mass (moving with it), or take it off (None).
    pub fn set_absorber(&mut self, ratio: Option<f64>) -> Result<()> {
        if ratio == self.ratio {
            return Ok(());
        }
        let mut parts = self.split();
        parts.absorber = None;
        self.ratio = ratio;
        self.hang()?;
        self.changed(parts);
        Ok(())
    }

    /// A hammer's blow on `mass` (the disturbance's, by default): its speed jumps by J/m.
    pub fn tap(&mut self, mass: Option<usize>) {
        let j = mass.map_or(self.disturbance.mass, |m| self.clamp(m));
        let mut parts = self.split();
        parts.v[j] += self.disturbance.impulse / self.system.masses()[j];
        self.z = self.join(parts);
        self.mark_change();
        self.tapped = true;
    }

    pub fn step_size(&self) -> f64 {
        self.h
    }

    /// Run on by `duration` (s), in at most `most` steps (past them the rest is dropped, `dropped` s): the steps
    /// taken.
    pub fn advance(&mut self, duration: f64, most: usize) -> usize {
        let steps = self.clock.steps(duration, self.h, most.min(MAX_STEPS));
        self.dropped = self.clock.dropped;
        if steps == 0 {
            return 0;
        }
        let n = self.n();
        let d = self.disturbance;
        let c = self.control;
        let k = self.lp.k.clone();
        let limited = c.on && c.limit.is_finite();
        let (k1, c1) = (self.system.stiffness()[0], self.system.damping()[0]);
        let size = self.z.len();
        let (mut ts, mut rows) = (Vec::with_capacity(steps), Vec::with_capacity(steps * (n + 4)));
        let (base, mut cum) = (self.phase, 0.0);
        let mut z = std::mem::take(&mut self.z);
        for step in 1..=steps {
            // the disturbance's input, what's recorded of it, and the phase (`_inputs`)
            let (w, shown) = match d.kind {
                Kind::Tap => (0.0, 0.0),
                _ => {
                    cum += d.freq;
                    self.phase = base + TWO_PI * self.h * cum;
                    if d.kind == Kind::Sine {
                        let w = d.force * self.phase.sin();
                        (w, w)
                    } else {
                        let y = d.floor * self.phase.sin();
                        (k1 * y + c1 * d.floor * TWO_PI * d.freq * self.phase.cos(), y)
                    }
                }
            };
            let side = self.saturated;
            let push = if side != 0.0 { side * c.limit } else { 0.0 };
            let closed = c.on && side == 0.0;
            let up = if closed { &self.closed } else { &self.open }.as_ref().expect("built");
            let next: Vec<f64> = (0..size)
                .map(|i| {
                    let mut s = (0..size).map(|j| up.phi.at(i, j) * z[j]).sum::<f64>();
                    s += up.w.0[i] * self.w + up.w.1[i] * w;
                    if !closed {
                        s += up.u.0[i] * push + up.u.1[i] * push;
                    }
                    s
                })
                .collect();
            let asked: f64 = next.iter().zip(&k).map(|(a, b)| a * b).sum();
            let applied = if !c.on {
                0.0
            } else if side == 0.0 {
                if limited && asked.abs() > c.limit {
                    self.saturated = asked.signum();
                    asked.clamp(-c.limit, c.limit)
                } else {
                    asked
                }
            } else if side * asked <= c.limit {
                self.saturated = 0.0;
                asked
            } else {
                push
            };
            z = next;
            self.w = w;
            self.u = applied;
            ts.push(self.t + self.h * step as f64);
            rows.extend_from_slice(&z[..n]);
            rows.push(if self.tmd.is_some() { z[n] } else { 0.0 });
            rows.push(applied);
            rows.push(shown);
            rows.push(self.phase);
        }
        self.z = z;
        self.record.extend(&ts, &rows);
        self.t = *ts.last().expect("a step");
        steps
    }

    // ------------------------------------------------------------- what it shows

    pub fn col_absorber(&self) -> usize {
        self.n()
    }

    pub fn col_force(&self) -> usize {
        self.n() + 1
    }

    pub fn col_disturbance(&self) -> usize {
        self.n() + 2
    }

    pub fn col_phase(&self) -> usize {
        self.n() + 3
    }

    pub fn x(&self) -> &[f64] {
        &self.z[..self.n()]
    }

    pub fn v(&self) -> &[f64] {
        let m = self.layout();
        &self.z[m..m + self.n()]
    }

    pub fn absorber_x(&self) -> Option<f64> {
        self.tmd.map(|_| self.z[self.n()])
    }

    /// The actuator's push now (N).
    pub fn force(&self) -> f64 {
        self.u
    }

    /// The floor's y and ẏ now (zero but with `Floor`).
    pub fn floor(&self) -> (f64, f64) {
        let d = self.disturbance;
        if d.kind != Kind::Floor {
            return (0.0, 0.0);
        }
        (d.floor * self.phase.sin(), d.floor * TWO_PI * d.freq * self.phase.cos())
    }

    pub fn saturated(&self) -> bool {
        self.saturated != 0.0
    }

    pub fn key(&self, with_gain: bool) -> Key {
        let control = if with_gain {
            self.control
        } else {
            Control {
                gain: 0.0,
                ..self.control
            }
        };
        let s = &self.system;
        Key {
            system: [s.masses().to_vec(), s.stiffness().to_vec(), s.damping().to_vec()],
            control,
            absorber: self.ratio,
            kind: self.disturbance.kind,
        }
    }

    /// Whether the closed loop (linear: no limit) is stable.
    pub fn stable(&self) -> bool {
        let a = if self.control.on {
            self.lp.closed()
        } else {
            self.lp.a.clone()
        };
        eigvals(&a).iter().map(|l| l.re).fold(f64::NEG_INFINITY, f64::max) < 0.0
    }

    /// The record's first row after the last change (not at it).
    pub fn since_change(&self) -> usize {
        self.record.t.partition_point(|t| *t <= self.changed_at)
    }
}

// ------------------------------------------------------------------ what's measured

/// A tap's ring at this gain: each oscillating pole's frequency (Hz) and ζ (negative: growing), by frequency.
#[derive(Clone, Debug, PartialEq)]
pub struct DampingPoint {
    pub gain: f64,
    pub freq_hz: Vec<f64>,
    pub zeta: Vec<f64>,
    pub key: Key,
}

/// How the ring stands (`_linear_ring`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ring {
    Free,   // the actuator never reached its limit
    Grown,  // it rang until the actuator reached its limit: the stretch before
    Pinned, // it pushes its limit now
    LetGo,  // pinned at first, by a hard tap: the stretch since it last let go
}

/// The tap's ring while the loop was linear: its rows (from, to) in the record, and how it stands.
pub fn linear_ring(live: &LiveControl) -> (usize, usize, Ring) {
    let from = live.since_change();
    let len = live.record.len();
    let c = live.control;
    if !(c.on && c.limit.is_finite()) || from == len {
        return (from, len, Ring::Free);
    }
    let force = live.col_force();
    let pinned: Vec<usize> = (from..len)
        .filter(|&i| live.record.row(i)[force].abs() >= c.limit * (1.0 - 1e-12))
        .map(|i| i - from)
        .collect();
    let (Some(first), Some(last)) = (pinned.first(), pinned.last()) else {
        return (from, len, Ring::Free);
    };
    if *first >= RING_LEAST {
        return (from, from + first, Ring::Grown);
    }
    let state = if live.saturated() { Ring::Pinned } else { Ring::LetGo };
    (from + last + 1, len, state)
}

/// Whether the ring since the tap is long enough to measure: RING_PERIODS of mode 1 or died away while the loop was
/// linear, or (a loop that's unstable) grown to the actuator's limit.
pub fn ring_ready(live: &LiveControl) -> Result<bool> {
    if !live.tapped || live.disturbance.kind != Kind::Tap {
        return Ok(false);
    }
    let (a, b, state) = linear_ring(live);
    if state == Ring::Grown {
        return Ok(true);
    }
    let count = b - a;
    if state == Ring::Pinned || count < 2 {
        return Ok(false);
    }
    let f1 = chain_modes(&live.system)?.0[0] / TWO_PI;
    let r = &live.record;
    if r.t[b - 1] - r.t[a] >= RING_PERIODS / f1.max(1e-3) {
        return Ok(true);
    }
    if count < 64 {
        return Ok(false);
    }
    let n = live.n();
    let biggest = |i0: usize, i1: usize| {
        (i0..i1)
            .flat_map(|i| r.row(i)[..n].iter().map(|x| x.abs()).collect::<Vec<_>>())
            .fold(0.0f64, f64::max)
    };
    let start = biggest(a, a + count / 8);
    // NumPy's x[-count // 8:]: floor division of a negative count
    let tail = count.div_ceil(8);
    Ok(start > 0.0 && biggest(b - tail, b) < RING_FLOOR * start)
}

/// The poles s (1/s) in the upper half plane of the damped exponentials that make up every column of y (a free
/// ring, evenly sampled at t; a row a sample): the matrix pencil on the columns' Hankel matrices stacked; those
/// carrying under RING_TRACE of the largest amplitude dropped. By size.
pub fn ring_poles(t: &[f64], y: &[Vec<f64>]) -> Vec<c64> {
    let every = (t.len() / RING_POINTS).max(1);
    let ys: Vec<&Vec<f64>> = y.iter().step_by(every).collect();
    let dt = t[every] - t[0];
    let count = ys.len();
    let cols = ys[0].len();
    let window = count / 2;
    let per = count - window;
    let h = FMat::<f64>::from_fn(cols * per, window + 1, |r, c| ys[r % per + c][r / per]);
    let svd = h.thin_svd().expect("the ring's SVD");
    let sv: Vec<f64> = (0..svd.S().dim()).map(|i| svd.S()[i]).collect();
    let rank = RING_ORDER.min(sv.iter().filter(|s| **s > RING_RANK * sv[0]).count());
    if rank == 0 {
        return Vec::new();
    }
    // Vh's first `rank` rows
    let v = FMat::<f64>::from_fn(rank, window + 1, |i, j| svd.V()[(j, i)]);
    let a = FMat::<f64>::from_fn(rank, window, |i, j| v[(i, j + 1)]);
    let b = FMat::<f64>::from_fn(rank, window, |i, j| v[(i, j)]);
    // pinv(B) = Bᵀ (B Bᵀ)⁻¹, B of full row rank
    let bbt = &b * b.transpose();
    let pinv = b.transpose() * bbt.partial_piv_lu().inverse();
    let pencil = &a * &pinv;
    let lam: Vec<c64> = pencil
        .eigenvalues()
        .unwrap_or_default()
        .into_iter()
        .filter(|l| l.norm() > 1e-12)
        .collect();
    if lam.is_empty() {
        return Vec::new();
    }
    let vand = FMat::<c64>::from_fn(count, lam.len(), |i, j| lam[j].powi(i as i32));
    let rhs = FMat::<c64>::from_fn(count, cols, |i, j| c64::new(ys[i][j], 0.0));
    let amps = lstsq_complex(&vand, &rhs);
    let size: Vec<f64> = (0..lam.len())
        .map(|i| (0..cols).map(|j| amps[(i, j)].norm_sqr()).sum::<f64>().sqrt())
        .collect();
    let top = size.iter().copied().fold(0.0f64, f64::max);
    let mut s: Vec<c64> = lam
        .iter()
        .zip(&size)
        .filter(|(_, sz)| **sz > RING_TRACE * top)
        .map(|(l, _)| l.ln() / dt)
        .filter(|s| s.im > 1e-6)
        .collect();
    s.sort_by(|p, q| p.norm().total_cmp(&q.norm()));
    s
}

/// The tap's ring as its poles, or None: no tap since the last change, not `Tap`, or too short a ring.
pub fn damping_point(live: &LiveControl) -> Option<DampingPoint> {
    if !live.tapped || live.disturbance.kind != Kind::Tap {
        return None;
    }
    let (a, b, state) = linear_ring(live);
    if state == Ring::Pinned || b - a < RING_LEAST {
        return None;
    }
    let n = live.n();
    let t = &live.record.t[a..b];
    let y: Vec<Vec<f64>> = (a..b).map(|i| live.record.row(i)[..n].to_vec()).collect();
    let s = ring_poles(t, &y);
    Some(DampingPoint {
        gain: live.control.gain,
        freq_hz: s.iter().map(|p| p.norm() / TWO_PI).collect(),
        zeta: s.iter().map(|p| -p.re / p.norm()).collect(),
        key: live.key(false),
    })
}

/// The response at mass `out` (0-based) over the input at the drive: X/F (m/N) with `Sine`, X/Y with `Floor`; None
/// with `Tap` or too little run since the last change.
pub fn response_measurement(live: &LiveControl, out: usize) -> Option<Measurement> {
    let d = live.disturbance;
    if d.kind == Kind::Tap {
        return None;
    }
    let r = &live.record;
    let o = out.min(live.n() - 1);
    measure(
        &r.t,
        &r.column(o, 0),
        &r.column(live.col_disturbance(), 0),
        d.freq,
        live.changed_at,
    )
}

/// The exact steady response at mass `out` over the input at frequencies f (Hz), the loop linear (no limit; None: no
/// loop): the receptance with `Sine` (or `Tap`), the transmissibility with `Floor`.
pub fn steady_response(
    system: &ChainSystem,
    ctrl: Option<&Controller>,
    tmd: Option<&Tmd>,
    disturbance: &Disturbance,
    out: usize,
    f: &[f64],
) -> Vec<c64> {
    let (a, b, cx) = closed_loop(system, ctrl, tmd);
    let out = out.min(system.n() - 1);
    if disturbance.kind == Kind::Floor {
        let (k1, c1) = (system.stiffness()[0], system.damping()[0]);
        return frf(&a, &b, &cx, out, 0, f)
            .into_iter()
            .zip(f)
            .map(|(x, f)| x * c64::new(k1, TWO_PI * f * c1))
            .collect();
    }
    frf(&a, &b, &cx, out, disturbance.mass, f)
}

/// The forces on the actuator's mass now: the springs and dampers either side, the absorber's, the disturbance's
/// where it acts, and the actuator's push; the net is m ẍ.
pub fn free_body(live: &LiveControl, scale: Option<&mut ArrowScale>) -> FreeBody {
    let (s, j, n) = (&live.system, live.control.actuator, live.n());
    let (x, v) = (live.x(), live.v());
    let (k, c) = (s.stiffness(), s.damping());
    let (below_x, below_v) = if j > 0 { (x[j - 1], v[j - 1]) } else { live.floor() };
    let mut spring = -k[j] * (x[j] - below_x);
    let mut damper = -c[j] * (v[j] - below_v);
    if j + 1 < n {
        spring += k[j + 1] * (x[j + 1] - x[j]);
        damper += c[j + 1] * (v[j + 1] - v[j]);
    }
    let mut arrows = vec![
        arrow("springs", "k", spring, "energy.potential", None),
        arrow("dampers", "c", damper, "energy.dissipated", None),
    ];
    if let Some(t) = live.tmd
        && t.mass == j
    {
        let m = n + 1;
        let (xa, va) = (live.z[n], live.z[m + n]);
        arrows.push(arrow(
            "absorber",
            "TMD",
            t.k * (xa - x[j]) + t.c * (va - v[j]),
            "energy.stored",
            None,
        ));
    }
    let d = live.disturbance;
    if d.kind == Kind::Sine && d.mass == j {
        arrows.push(arrow(
            "disturbance",
            "F",
            d.force * live.phase.sin(),
            "energy.added",
            None,
        ));
    }
    arrows.push(arrow("actuator", "u", live.force(), "force", None));
    let total = fsum(arrows.iter().map(|a| a.value));
    let net = arrow("net", "mẍ", total, "strong", None);
    let largest = arrows
        .iter()
        .chain([&net])
        .map(|a| a.value.abs())
        .fold(0.0f64, f64::max);
    let sc = match scale {
        Some(sc) => sc.update(live.t, largest),
        None if largest > 0.0 => 1.0 / largest,
        None => 0.0,
    };
    FreeBody {
        arrows,
        net,
        scale: sc,
        ..FreeBody::default()
    }
}

// The trials' plain form (`plain`).
crate::plain_by_name!(Kind, Kind::from_text);
