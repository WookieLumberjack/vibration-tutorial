//! One live Duffing oscillator, `view_models/live_duffing.py`, which this mirrors: a mass on a spring that stiffens or
//! softens as it stretches, left free, driven, or with its spring pumped, stepped as it runs and changed as it runs.
//!
//! The body is `duffing::DuffingSimulator`'s. The reader's three ways to excite it are one switch (`Mode`): free,
//! a force F cos φ (drive), or the stiffness pulsing k (1 + μ cos φ) with a small random force (`PUMP_NOISE`) for an
//! unstable rest to grow from (pump).
//!
//! What the reader does: `set_params` (a live change by the chain's rules: a heavier mass captures its extra at rest, a
//! lighter one drops a piece at its speed, a spring change books V_new(x) − V_old(x)), `set_excitation` (the phase
//! runs on; a frequency set by hand ends a sweep), `sweep`, `hold` then `let_go`, `start_on`, `advance`.
//!
//! What is measured from the run: `steady` (a held frequency's settled point, kept by `Dwell`), `pump_point` (the
//! Ince–Strutt chart's point, pumped from rest), `backbone` (a free swing's frequency against its amplitude),
//! `harmonics` (½X … 5X against the drive's phase), `free_body`, `energy_view` (the books, closed to the stepper's
//! truncation).
//!
//! Checked against `tests/golden/live_duffing.json` (`tests/duffing.rs`).

use faer::Mat as FMat;

use crate::chain::change_masses;
use crate::duffing::{Cycle, Drive, Duffing, DuffingSimulator, Sweep, TWO_PI};
use crate::free_body::{ArrowScale, FreeBody, arrow, fsum};
use crate::identification::lstsq_real;
use crate::live_mass::Record;
use crate::live_run::{EnergyRow, EnergyView, balance};
use crate::stepping::{MAX_STEPS, StepClock};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    Free,
    Drive,
    Pump,
}

impl Mode {
    pub fn text(self) -> &'static str {
        match self {
            Mode::Free => "free",
            Mode::Drive => "drive",
            Mode::Pump => "pump",
        }
    }

    pub fn from_text(text: &str) -> Option<Mode> {
        [Mode::Free, Mode::Drive, Mode::Pump]
            .into_iter()
            .find(|m| m.text() == text)
    }
}

pub const PUMP_NOISE: f64 = 1e-3; // N rms a step: what an unstable rest grows from
pub const N_COLUMNS: usize = 16;
pub const COLUMNS: [&str; N_COLUMNS] = [
    "x",
    "v",
    "f",
    "noise",
    "pump",
    "kinetic",
    "potential",
    "work",
    "pumped",
    "noise_work",
    "dissipated",
    "spring_work",
    "capture_loss",
    "carried_off",
    "released",
    "phase", // last: the drive's
];

pub fn col(name: &str) -> usize {
    COLUMNS.iter().position(|c| *c == name).expect("a column")
}

pub const MAX_CYCLES: usize = 20_000; // drive cycles kept for the sweep's plot
pub const WINDOW: usize = 3; // drive cycles in each of the two estimates a steady point compares
pub const TOLERANCE: f64 = 0.002; // their relative difference that counts as steady
pub const SECTION_TOLERANCE: f64 = 0.02; // how far the section's dot may move between like cycles, over the amplitude
pub const REST: f64 = 1e-4; // m: a pumped swing smaller than this is rest (the noise's jitter)
pub const SAME_BRANCH: f64 = 0.15; // a landed point replaces one at its frequency within this of its amplitude
pub const GROWN: f64 = 1e4; // pumped from rest, a half harmonic this many times its start has grown
pub const FIT_FLOOR: f64 = 100.0; // times its start: the growth is fitted above it ...
pub const FIT_TOP: f64 = 0.3; // ... and below this share of the largest
pub const STAYED: f64 = 10.0; // decay times 2m/c from rest with no growth past `LATE_GROWN`: rest is stable
pub const LATE_GROWN: f64 = 300.0; // times its start by then: its growth is fitted as a fast one's; short of it ...
pub const SETTLED: f64 = 3.0; // ... it's fitted from this many decay times on ...
pub const SLOW_GROWN: f64 = 5.0; // ... and it grows if it grew this many times over the fit
pub const HARMONIC_PERIODS: usize = 4; // whole drive periods the harmonics are fitted over
pub const ORDERS: [f64; 6] = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0];
pub const CAPACITY: usize = 200_000;

/// The mass on its spring and damper: SI units (kg, N/m, N·s/m, N/m³; k₃ > 0 hardens, < 0 softens).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub mass: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub cubic: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            mass: 1.0,
            stiffness: 400.0,
            damping: 1.0,
            cubic: 1e5,
        }
    }
}

impl Params {
    /// The spring's energy ½kx² + ¼k₃x⁴ (J).
    pub fn potential(&self, x: f64) -> f64 {
        0.5 * self.stiffness * x * x + 0.25 * self.cubic * x.powi(4)
    }

    pub fn natural_hz(&self) -> f64 {
        (self.stiffness / self.mass).sqrt() / TWO_PI
    }

    /// 2m/c (s): the time a small swing takes to fall by e (inf with no damper).
    pub fn decay_time(&self) -> f64 {
        if self.damping > 0.0 {
            2.0 * self.mass / self.damping
        } else {
            f64::INFINITY
        }
    }
}

/// What acts on it: nothing, a force F cos φ, or the pump μ, at f (Hz).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Excitation {
    pub mode: Mode,
    pub force: f64, // N
    pub pump: f64,  // μ: the stiffness's swing, as a share of k
    pub freq_hz: f64,
}

impl Default for Excitation {
    fn default() -> Self {
        Self {
            mode: Mode::Drive,
            force: 2.0,
            pump: 0.3,
            freq_hz: 3.0,
        }
    }
}

/// The `Duffing` for these: the force only when driven, the pump (and its noise) only when pumped.
pub fn oscillator(params: &Params, excitation: &Excitation) -> Duffing {
    let mode = excitation.mode;
    Duffing {
        mass: params.mass,
        stiffness: params.stiffness,
        damping: params.damping,
        cubic: params.cubic,
        force: if mode == Mode::Drive { excitation.force } else { 0.0 },
        pump: if mode == Mode::Pump { excitation.pump } else { 0.0 },
        noise: if mode == Mode::Pump { PUMP_NOISE } else { 0.0 },
    }
}

/// One Duffing oscillator, stepped live and changed as it runs (see the module).
#[derive(Clone, Debug)]
pub struct LiveDuffing {
    pub params: Params,
    pub excitation: Excitation,
    pub sim: DuffingSimulator,
    pub record: Record<N_COLUMNS>,
    pub edits: Vec<f64>,
    pub changed_at: f64,
    pub clock: StepClock,
    pub held: Option<f64>,
    pub cycles: Vec<Cycle>,
    pub work: f64,
    pub pumped: f64,
    pub noise_work: f64,
    pub dissipated: f64,
    pub spring_work: f64,
    pub capture_loss: f64,
    pub carried_off: f64,
    pub released: f64,
    force: f64,
}

const MARK_GAP: f64 = 0.25;

impl Default for LiveDuffing {
    fn default() -> Self {
        Self::new(Params::default(), Excitation::default(), CAPACITY)
    }
}

impl LiveDuffing {
    pub fn new(params: Params, excitation: Excitation, capacity: usize) -> Self {
        let sim = DuffingSimulator::new(oscillator(&params, &excitation), Drive::held(excitation.freq_hz));
        let mut live = Self {
            params,
            excitation,
            sim,
            record: Record::new(capacity),
            edits: vec![],
            changed_at: 0.0,
            clock: StepClock::default(),
            held: None,
            cycles: vec![],
            work: 0.0,
            pumped: 0.0,
            noise_work: 0.0,
            dissipated: 0.0,
            spring_work: 0.0,
            capture_loss: 0.0,
            carried_off: 0.0,
            released: 0.0,
            force: 0.0,
        };
        live.reset();
        live
    }

    // ------------------------------------------------------------- the state

    pub fn t(&self) -> f64 {
        self.sim.t
    }

    pub fn x(&self) -> f64 {
        self.sim.x
    }

    pub fn v(&self) -> f64 {
        self.sim.v
    }

    /// The drive's (or the pump's) phase φ now, unwrapped (rad).
    pub fn phase(&self) -> f64 {
        self.sim.turned
    }

    /// The drive's frequency now (a sweep's where it is).
    pub fn freq_hz(&self) -> f64 {
        self.sim.drive.freq_hz
    }

    pub fn sweeping(&self) -> bool {
        !self.sim.drive.legs.is_empty()
    }

    /// Run away: over a softening spring's hilltop, or grown without bound (the run stops).
    pub fn escaped(&self) -> bool {
        self.sim.escaped
    }

    /// The force on the mass now (N): the drive's, with the noise's.
    pub fn force_now(&self) -> f64 {
        self.force
    }

    /// The pump's force on the mass now, −μk cos φ x (N).
    pub fn pump_force(&self) -> f64 {
        -self.sim.osc.pump * self.params.stiffness * self.phase().cos() * self.x()
    }

    pub fn stored(&self) -> f64 {
        0.5 * self.params.mass * self.v().powi(2) + self.params.potential(self.x())
    }

    fn mark(&mut self) {
        let t = self.t();
        match self.edits.last_mut() {
            Some(last) if t - *last < MARK_GAP => *last = t,
            _ => self.edits.push(t),
        }
    }

    fn mark_change(&mut self) {
        self.changed_at = self.changed_at.max(self.t());
        self.mark();
    }

    /// The first row after the last change.
    pub fn since_change(&self) -> usize {
        self.record.t.partition_point(|t| *t <= self.changed_at)
    }

    /// The drive's whole periods since the last change (its phase the record's last column).
    pub fn drive_periods(&self) -> usize {
        let from = self.since_change();
        let len = self.record.len();
        if len < from + 2 {
            return 0;
        }
        let p = N_COLUMNS - 1;
        ((self.record.rows[len - 1][p] - self.record.rows[from][p]) / TWO_PI) as usize
    }

    // ------------------------------------------------------------- what the reader does

    /// Back to t = 0 at rest, the record and the cycles cleared, the parameters and the excitation as they are.
    pub fn reset(&mut self) {
        self.sim.reset();
        self.sim.drive.start(Sweep::Hold);
        self.sim.drive.freq_hz = self.excitation.freq_hz;
        self.record.t.clear();
        self.record.rows.clear();
        self.changed_at = 0.0;
        self.edits.clear();
        self.clock.reset();
        self.held = None;
        self.cycles.clear();
        self.work = 0.0;
        self.pumped = 0.0;
        self.noise_work = 0.0;
        self.dissipated = 0.0;
        self.spring_work = 0.0;
        self.capture_loss = 0.0;
        self.carried_off = 0.0;
        self.released = 0.0;
        self.force = self.sim.osc.force; // F cos 0, no noise yet
    }

    /// The state set (the drive cycles' sums started again), keeping whether it has run away.
    fn restate(&mut self, x: f64, v: f64) {
        let escaped = self.sim.escaped;
        self.sim.set_state(x, v);
        self.sim.escaped = escaped;
    }

    /// A live change of m, k, k₃ or c (see the module).
    pub fn set_params(&mut self, params: Params) {
        if params == self.params {
            return;
        }
        let (old, x) = (self.params, self.x());
        let change = change_masses(&[old.mass], &[params.mass], &[self.v()]);
        self.capture_loss += change.capture_loss;
        self.carried_off += change.carried_off;
        self.spring_work += params.potential(x) - old.potential(x);
        self.params = params;
        self.sim.set_system(oscillator(&params, &self.excitation));
        self.restate(x, change.rates[0]);
        self.mark_change();
    }

    /// The switch, F, μ or f changed (see the module).
    pub fn set_excitation(&mut self, excitation: Excitation) {
        if excitation == self.excitation {
            return;
        }
        if excitation.freq_hz != self.excitation.freq_hz || excitation.mode != self.excitation.mode {
            self.sim.drive.start(Sweep::Hold);
            self.sim.drive.freq_hz = excitation.freq_hz;
        }
        self.excitation = excitation;
        self.sim.set_system(oscillator(&self.params, &excitation));
        self.force = self.sim.osc.force * self.phase().cos();
        self.restate(self.x(), self.v());
        self.mark_change();
    }

    /// Sweep the drive's frequency from `start_hz` to `end_hz` (or back), `seconds` a leg; Hold stops it there.
    pub fn sweep(&mut self, mode: Sweep, start_hz: f64, end_hz: f64, seconds: f64) {
        let drive = &mut self.sim.drive;
        drive.start_hz = start_hz;
        drive.end_hz = end_hz;
        drive.sweep_time = seconds;
        drive.start(mode);
        self.excitation.freq_hz = drive.freq_hz;
        self.force = self.sim.osc.force * self.phase().cos();
        self.mark_change();
    }

    /// A hand holds the mass still at x: what it puts in (or takes out) is booked as `released`.
    pub fn hold(&mut self, x: f64) {
        let before = self.stored();
        self.held = Some(x);
        self.restate(x, 0.0);
        self.sim.escaped = false; // brought back by hand
        self.released += self.stored() - before;
    }

    pub fn let_go(&mut self) {
        self.held = None;
        self.mark_change();
    }

    /// A hand sets the mass going on the steady swing of this amplitude at the drive's frequency and phase (the
    /// pump's ½X swing when pumped). What it puts in is booked as `released`.
    pub fn start_on(&mut self, amplitude: f64) {
        let before = self.stored();
        self.held = None;
        self.sim.start_on(amplitude, self.excitation.mode == Mode::Pump);
        self.released += self.stored() - before;
        self.mark_change();
    }

    // ------------------------------------------------------------- stepping

    /// Step on by about `duration` s (nothing while held, or once run away): the number of samples recorded.
    pub fn advance(&mut self, duration: f64) -> usize {
        if self.held.is_some() || duration <= 0.0 || self.sim.escaped {
            return 0;
        }
        let h = self.sim.step_size();
        let steps = self.clock.steps(duration, h, MAX_STEPS);
        if steps == 0 {
            return 0;
        }
        let was_sweeping = self.sweeping();
        let (x0, v0, f0, phase0) = (self.x(), self.v(), self.force, self.phase());
        let s = self.sim.advance(steps as f64 * h);
        let n = s.t.len();
        if n == 0 {
            return 0;
        }
        let (p, osc) = (self.params, self.sim.osc);
        let x: Vec<f64> = std::iter::once(x0).chain(s.x.iter().copied()).collect();
        let v: Vec<f64> = std::iter::once(v0).chain(s.v.iter().copied()).collect();
        let phase: Vec<f64> = std::iter::once(phase0).chain(s.phase.iter().copied()).collect();
        let f: Vec<f64> = std::iter::once(f0).chain(s.force.iter().copied()).collect();
        let cos: Vec<f64> = phase.iter().map(|p| p.cos()).collect();
        let pump: Vec<f64> = (0..=n).map(|i| -osc.pump * p.stiffness * cos[i] * x[i]).collect();
        let noise: Vec<f64> = (0..=n).map(|i| f[i] - osc.force * cos[i]).collect();
        // each step's trapezoid of the power, summed
        let put_in = |start: f64, power: &dyn Fn(usize) -> f64| -> Vec<f64> {
            let mut total = 0.0; // the Python's cumsum, then the start added
            (0..n)
                .map(|i| {
                    total += 0.5 * h * (power(i) + power(i + 1));
                    start + total
                })
                .collect()
        };
        let work = put_in(self.work, &|i| f[i] * v[i]);
        let pumped = put_in(self.pumped, &|i| pump[i] * v[i]);
        let noise_work = put_in(self.noise_work, &|i| noise[i] * v[i]);
        let dissipated = put_in(self.dissipated, &|i| p.damping * v[i] * v[i]);
        for i in 0..n {
            let (xi, vi) = (s.x[i], s.v[i]);
            self.record.push(
                s.t[i],
                [
                    xi,
                    vi,
                    s.force[i],
                    noise[i + 1],
                    pump[i + 1],
                    0.5 * p.mass * vi * vi,
                    0.5 * p.stiffness * xi * xi + 0.25 * p.cubic * xi.powi(4),
                    work[i] - noise_work[i], // the drive's alone
                    pumped[i],
                    noise_work[i],
                    dissipated[i],
                    self.spring_work,
                    self.capture_loss,
                    self.carried_off,
                    self.released,
                    s.phase[i],
                ],
            );
        }
        self.work = work[n - 1];
        self.pumped = pumped[n - 1];
        self.noise_work = noise_work[n - 1];
        self.dissipated = dissipated[n - 1];
        self.force = s.force[n - 1];
        self.cycles.extend(s.cycles);
        if self.cycles.len() > MAX_CYCLES {
            self.cycles.drain(..self.cycles.len() - MAX_CYCLES);
        }
        if self.sweeping() || was_sweeping {
            self.excitation.freq_hz = self.freq_hz();
            if was_sweeping && !self.sweeping() {
                self.mark_change(); // the sweep ended: a held steady state starts now
            }
        }
        n
    }
}

// ------------------------------------------------------------------ what the page shows from the run

/// The system a point is measured on: the parameters and the excitation but its frequency.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Key {
    pub params: Params,
    pub excitation: Excitation,
}

pub fn key(live: &LiveDuffing) -> Key {
    Key {
        params: live.params,
        excitation: Excitation {
            freq_hz: 0.0,
            ..live.excitation
        },
    }
}

/// A steady swing's point: its amplitude (m: the first harmonic, or pumped the half) at the drive's frequency.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Landed {
    pub freq_hz: f64,
    pub amplitude: f64,
    pub half: bool, // the pump's ½X swing
    pub key: Key,
}

fn since(live: &LiveDuffing) -> Vec<&Cycle> {
    live.cycles.iter().filter(|c| c.t > live.changed_at).collect()
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// The swing's point once it's steady at a held frequency (see the module), or None.
pub fn steady(live: &LiveDuffing) -> Option<Landed> {
    let mode = live.excitation.mode;
    if mode == Mode::Free || live.sweeping() || live.escaped() || live.held.is_some() {
        return None;
    }
    let half = mode == Mode::Pump;
    let all = since(live);
    let cycles = all.get(1..).unwrap_or(&[]); // the first pair straddles the change
    if cycles.len() < 2 * WINDOW {
        return None;
    }
    let ends = &cycles[cycles.len() - 2 * WINDOW..];
    let values: Vec<f64> = ends.iter().map(|c| if half { c.half } else { c.amplitude }).collect();
    if !values.iter().all(|v| v.is_finite()) {
        return None;
    }
    let (before, now) = (mean(&values[..WINDOW]), mean(&values[WINDOW..]));
    if (now - before).abs() > TOLERANCE * now || (half && now < REST) {
        return None;
    }
    // and the Poincaré section repeats (every other cycle, for ½X): a chaotic swing's 1X can hold still a while
    let w = TWO_PI * live.freq_hz();
    let moved = ends[2..]
        .iter()
        .zip(&ends[..ends.len() - 2])
        .map(|(a, b)| (a.x - b.x).hypot((a.v - b.v) / w))
        .fold(f64::NEG_INFINITY, f64::max);
    if moved > SECTION_TOLERANCE * now {
        return None;
    }
    Some(Landed {
        freq_hz: live.freq_hz(),
        amplitude: now,
        half,
        key: key(live),
    })
}

/// The points landed so far, both branches at a frequency kept (see the module).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Dwell {
    pub points: Vec<Landed>,
}

impl Dwell {
    pub fn land(&mut self, point: Landed) -> Landed {
        let f = point.freq_hz;
        self.points.retain(|p| {
            !(p.key == point.key
                && (p.freq_hz - f).abs() <= 1e-6 * f
                && (p.amplitude - point.amplitude).abs() <= SAME_BRANCH * point.amplitude)
        });
        self.points.push(point);
        point
    }

    pub fn current(&self, key: &Key) -> Vec<Landed> {
        self.sorted(|p| p.key == *key)
    }

    pub fn earlier(&self, key: &Key) -> Vec<Landed> {
        self.sorted(|p| p.key != *key)
    }

    fn sorted(&self, keep: impl Fn(&Landed) -> bool) -> Vec<Landed> {
        let mut out: Vec<Landed> = self.points.iter().filter(|p| keep(p)).copied().collect();
        out.sort_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz));
        out
    }

    pub fn clear(&mut self) {
        self.points.clear();
    }
}

/// Pumped from rest at Ω/ω_n = `ratio` and depth μ: whether rest grew, and how fast (σ/ω_n; NaN if it stayed).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PumpPoint {
    pub ratio: f64,
    pub depth: f64,
    pub grows: bool,
    pub rate: f64,
}

/// The slope of the least-squares line through (x, y) (`np.polyfit(x, y, 1)[0]`).
fn slope(x: &[f64], y: &[f64]) -> f64 {
    let (mx, my) = (mean(x), mean(y));
    let sxy: f64 = x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my)).sum();
    let sxx: f64 = x.iter().map(|a| (a - mx) * (a - mx)).sum();
    sxy / sxx
}

/// The Ince–Strutt chart's point for the pump now, once it's known (see the module), or None: not pumped, not from
/// rest, or too soon to tell.
pub fn pump_point(live: &LiveDuffing) -> Option<PumpPoint> {
    let (e, p) = (&live.excitation, &live.params);
    if e.mode != Mode::Pump || live.sweeping() || live.held.is_some() {
        return None;
    }
    let all = since(live);
    let cycles: Vec<&Cycle> = all.iter().skip(1).copied().filter(|c| c.half.is_finite()).collect();
    if cycles.len() < 2 * WINDOW {
        return None;
    }
    let a: Vec<f64> = cycles.iter().map(|c| c.half).collect();
    let t: Vec<f64> = cycles.iter().map(|c| c.t).collect();
    let start = mean(&a[..WINDOW]);
    if start > REST {
        return None; // already swinging: not rest's stability
    }
    let ratio = live.freq_hz() / p.natural_hz();
    let late = t[t.len() - 1] - live.changed_at >= STAYED * p.decay_time();
    let mut peak = 0;
    for (i, v) in a.iter().enumerate() {
        if *v > a[peak] {
            peak = i;
        }
    }
    let top = a[peak];
    if !(live.escaped() || top >= GROWN * start || late) {
        return None;
    }
    let mut grow: Vec<bool> = (0..a.len())
        .map(|i| a[i] > FIT_FLOOR * start && a[i] < FIT_TOP * top && i <= peak)
        .collect();
    let count = |g: &[bool]| g.iter().filter(|b| **b).count();
    let fit = |g: &[bool]| {
        let (tx, ly): (Vec<f64>, Vec<f64>) = (0..a.len()).filter(|&i| g[i]).map(|i| (t[i], a[i].ln())).unzip();
        slope(&tx, &ly)
    };
    let rate;
    if count(&grow) < 3 || top < LATE_GROWN * start {
        // not grown far: a slow growth, or the noise's jitter
        let settled: Vec<bool> = t
            .iter()
            .map(|ti| *ti > live.changed_at + SETTLED * p.decay_time())
            .collect();
        if count(&grow) < 3 && count(&settled) >= 2 * WINDOW {
            grow = settled;
        }
        let picked: Vec<f64> = (0..t.len()).filter(|&i| grow[i]).map(|i| t[i]).collect();
        let span = if picked.is_empty() {
            0.0
        } else {
            picked[picked.len() - 1] - picked[0]
        };
        rate = if count(&grow) >= 3 { fit(&grow) } else { 0.0 };
        if rate * span < SLOW_GROWN.ln() {
            return Some(PumpPoint {
                ratio,
                depth: e.pump,
                grows: false,
                rate: f64::NAN,
            });
        }
    } else {
        rate = fit(&grow);
    }
    Some(PumpPoint {
        ratio,
        depth: e.pump,
        grows: true,
        rate: rate / (TWO_PI * p.natural_hz()),
    })
}

/// A free swing's cycles: each one's amplitude (m) and frequency (Hz).
#[derive(Clone, Debug, PartialEq)]
pub struct Backbone {
    pub amplitude: Vec<f64>,
    pub freq_hz: Vec<f64>,
}

/// The free swing's frequency against its amplitude since it was let go, a cycle (upward zero crossing to the next) at
/// a time: the amplitude the mean of the cycle's largest and smallest x. None if not free, or no cycle.
pub fn backbone(live: &LiveDuffing) -> Option<Backbone> {
    if live.excitation.mode != Mode::Free {
        return None;
    }
    let from = live.since_change();
    let t: Vec<f64> = live.record.t.range(from..).copied().collect();
    let x = live.record.column(col("x"), from);
    if x.len() < 3 {
        return None;
    }
    let up: Vec<usize> = (0..x.len() - 1).filter(|&i| x[i] < 0.0 && x[i + 1] >= 0.0).collect();
    if up.len() < 2 {
        return None;
    }
    let crossing: Vec<f64> = up
        .iter()
        .map(|&i| t[i] - x[i] * (t[i + 1] - t[i]) / (x[i + 1] - x[i]))
        .collect();
    let amplitude = up
        .windows(2)
        .map(|w| {
            let piece = &x[w[0]..w[1]];
            let hi = piece.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let lo = piece.iter().copied().fold(f64::INFINITY, f64::min);
            0.5 * (hi - lo)
        })
        .collect();
    let freq_hz = crossing.windows(2).map(|w| 1.0 / (w[1] - w[0])).collect();
    Some(Backbone { amplitude, freq_hz })
}

/// The steady response's harmonics: each order's amplitude (m), fitted over `periods` drive periods.
#[derive(Clone, Debug, PartialEq)]
pub struct Harmonics {
    pub orders: Vec<f64>,
    pub amplitudes: Vec<f64>,
    pub periods: usize,
}

/// x fitted as a constant and cos, sin of each order times the drive's phase, over the last whole `HARMONIC_PERIODS`
/// (an even number, so ½X is whole) since the last change; None if not driven or pumped, or under two periods.
pub fn harmonics(live: &LiveDuffing, orders: &[f64]) -> Option<Harmonics> {
    if live.excitation.mode == Mode::Free {
        return None;
    }
    let whole = HARMONIC_PERIODS.min(live.drive_periods()) / 2 * 2;
    if whole < 2 {
        return None;
    }
    let from = live.since_change();
    let rows: Vec<&[f64; N_COLUMNS]> = live.record.rows.range(from..).collect();
    let last = rows[rows.len() - 1][N_COLUMNS - 1];
    let kept: Vec<(f64, f64)> = rows
        .iter()
        .filter(|r| r[N_COLUMNS - 1] > last - whole as f64 * TWO_PI)
        .map(|r| (r[N_COLUMNS - 1], r[col("x")]))
        .collect();
    let a = FMat::<f64>::from_fn(kept.len(), 1 + 2 * orders.len(), |i, j| {
        let phase = kept[i].0;
        if j == 0 {
            1.0
        } else {
            let n = orders[(j - 1) / 2];
            if j % 2 == 1 {
                (n * phase).cos()
            } else {
                (n * phase).sin()
            }
        }
    });
    let b = FMat::<f64>::from_fn(kept.len(), 1, |i, _| kept[i].1);
    let coef = lstsq_real(&a, &b);
    Some(Harmonics {
        orders: orders.to_vec(),
        amplitudes: (0..orders.len())
            .map(|k| coef[(1 + 2 * k, 0)].hypot(coef[(2 + 2 * k, 0)]))
            .collect(),
        periods: whole,
    })
}

/// The forces on the mass now (each row kept, at zero when it doesn't act, so the rows hold their places); held, the
/// hand's holds it still.
pub fn free_body(live: &LiveDuffing, scale: Option<&mut ArrowScale>) -> FreeBody {
    let (p, x, v) = (&live.params, live.x(), live.v());
    let drive = if live.excitation.mode != Mode::Free {
        live.force_now()
    } else {
        0.0
    };
    let mut arrows = vec![
        arrow("spring", "kx", -p.stiffness * x, "energy.potential", None),
        arrow("cubic", "k₃x³", -p.cubic * x.powi(3), "energy.stored", None),
        arrow("pump", "μk cos φ x", live.pump_force(), "energy.added", Some("pump")),
        arrow("damper", "cẋ", -p.damping * v, "energy.dissipated", None),
        arrow("drive", "f", drive, "force", None),
    ];
    if live.held.is_some() {
        let hand = -fsum(arrows.iter().map(|a| a.value));
        arrows.push(arrow("hand", "hand", hand, "muted", None));
    }
    let net = arrow("net", "mẍ", fsum(arrows.iter().map(|a| a.value)), "strong", None);
    let largest = arrows.iter().chain([&net]).fold(0.0f64, |m, a| m.max(a.value.abs()));
    let s = match scale {
        Some(sc) => sc.update(live.t(), largest),
        None if largest > 0.0 => 1.0 / largest,
        None => 0.0,
    };
    FreeBody {
        arrows,
        net,
        scale: s,
        ..FreeBody::default()
    }
}

/// The energy balance over the record `(t, rows)` (its `COLUMNS`) and the ledger at its end, or None if empty.
pub fn energy_view(t: &[f64], rows: &[[f64; N_COLUMNS]]) -> Option<EnergyView> {
    let end = rows.last()?;
    let c = col;
    let stored: Vec<f64> = rows.iter().map(|r| r[c("kinetic")] + r[c("potential")]).collect();
    let put_in = rows
        .iter()
        .map(|r| r[c("work")] + r[c("pumped")] + r[c("noise_work")] + r[c("released")])
        .collect();
    let taken_out = rows.iter().map(|r| r[c("dissipated")]).collect();
    let changes = rows
        .iter()
        .map(|r| r[c("spring_work")] - r[c("capture_loss")] - r[c("carried_off")])
        .collect();
    let ledger = vec![
        EnergyRow::new("Put in by the drive", end[c("work")], "force"),
        EnergyRow::new("Put in by the pump", end[c("pumped")], "energy.added"),
        EnergyRow::new("Put in by the noise", end[c("noise_work")], "muted"),
        EnergyRow::new("Put in by your hand", end[c("released")], "muted"),
        EnergyRow::new("Changing the spring", end[c("spring_work")], "energy.potential"),
        EnergyRow::new("Lost capturing mass", -end[c("capture_loss")], "energy.added"),
        EnergyRow::new("Carried off by mass", -end[c("carried_off")], "energy.added"),
        EnergyRow::new("Taken out by the damper", -end[c("dissipated")], "energy.dissipated"),
        EnergyRow::new("Stored now", stored[stored.len() - 1], "energy.stored"),
    ];
    Some(balance(
        t.to_vec(),
        stored,
        put_in,
        taken_out,
        changes,
        ledger,
        "what was put in, less what was taken out, with the changes' own terms",
    ))
}

// The trials' plain form (`plain`).
crate::plain_by_name!(Mode, Mode::from_text);
