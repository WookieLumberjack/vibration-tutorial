//! The machine on its mounts live: `view_models/live_isolation.py`, which this mirrors (its docstring has the
//! rules). Vibration isolation's body, stepped as it runs and changed as it runs.
//!
//! The run steps `isolation::live_system` exactly by first-order hold (the inputs linear between samples, 100 or
//! more steps a turn of the running speed and 40 a period of the mounts' fastest mode), driven by the machine's
//! unbalance, mₑe (Ω² cos φ + Ω' sin φ), or the floor moving g = Y cos φ (`Shaking`). What the reader does:
//! `set_isolator` (a live change by `isolation::carry`'s rules), `set_speed` (at once, or a ramp over some seconds),
//! `set_shaking`, `hold` then `let_go` (a pluck), and `advance`. `changed_at` is when the present steady state could
//! start; `edits` the changes' marks.
//!
//! From the record: `dwell` (the transmissibility measured at a steady speed, landing once the output is one clean
//! sine at the speed), `by_speed` (each whole turn's largest |y| against the speed), `free_body` (the forces on the
//! machine, the force on the floor aside) and `grips` (how a drag sets the mass, the mounts' sag and damping).

use faer::c64;
use vib_kernels::linalg::{Mat, expm_foh};

use crate::free_body::{ArrowScale, FreeBody, arrow, fsum};
use crate::grips::Grip;
use crate::isolation::{Isolator, LiveSystem, Mount, carry, held, live_system};
use crate::live_mass::Record;
use crate::oscillator::TWO_PI;
use crate::recorder::{Measurement, PERIODS, TOLERANCE};
use crate::signals::phasor;
use crate::stepping::{StepClock, Stepper};

/// What shakes the machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shaking {
    Machine,
    Floor,
}

crate::plain_by_index!(Shaking, [Shaking::Machine, Shaking::Floor]);

pub const SHAKING: [&str; 2] = ["The machine (its unbalance)", "The floor"];
pub const FLOOR_AMPLITUDE: f64 = 1e-4; // m: the floor's motion when it shakes
pub const STEPS_PER_PERIOD: f64 = 40.0; // a period of the mounts' fastest mode
pub const STEPS_PER_TURN: f64 = 100.0; // a turn of the speed
pub const MAX_STEP: f64 = 1.0 / 256.0; // s: the longest step, with nothing fast
pub const MAX_STEPS: usize = 50_000; // in one advance
pub const CLEAN: f64 = 0.002; // a dwell's output: what's left after one sine at the speed, at most this of its size
pub const CAPACITY: usize = 200_000;
const MARK_GAP: f64 = 0.25; // s: changes closer than this (a grip's drag) share one mark (`live_run.MARK_GAP`)

pub const N_COLUMNS: usize = 8;
pub const COLUMNS: [&str; N_COLUMNS] = ["x", "v", "stage", "g", "unbalance", "floor", "speed", "phase"];

/// A column's index by name.
pub fn col(name: &str) -> usize {
    COLUMNS
        .iter()
        .position(|c| *c == name)
        .unwrap_or_else(|| panic!("no column {name}"))
}

/// The drawn machine's and mounts' grips: its mass (kg; the mounts keep their sag, so k grows with it), the mounts'
/// sag (mm, so k = Mg/δ) and their damping ratio (zero below 0.005).
pub fn grips() -> [Grip; 3] {
    [
        Grip::new("mass", 1.0, 1e4, 0.5, 0.0),
        Grip::new("deflection_mm", 0.05, 100.0, 0.4, 0.0),
        Grip::new("zeta", 0.003, 1.0, 0.4, 0.005),
    ]
}

/// The FOH update over one step: z₁ = Φ z₀ + Γ₀ u₀ + Γ₁ u₁.
#[derive(Clone)]
struct Foh {
    h: f64,
    phi: Mat,
    g0: Mat,
    g1: Mat,
}

#[derive(Clone)]
pub struct LiveIsolation {
    pub iso: Isolator,
    pub shaking: Shaking,
    pub edits: Vec<f64>,
    pub changed_at: f64,
    pub record: Record<N_COLUMNS>,
    pub clock: StepClock,
    pub t: f64,
    pub system: LiveSystem,
    pub z: Vec<f64>,
    pub phase: f64,
    pub omega: f64,
    pub target: f64,
    pub rate: f64, // rad/s² toward the target (0: there)
    pub held_at: Option<f64>,
    modes_hz: f64, // the mounts' fastest mode, of `system`
    steps: Option<Foh>,
}

/// The largest |λ| of A over 2π (Hz).
fn fastest_hz(a: &Mat) -> f64 {
    let n = a.rows;
    let m = faer::Mat::<f64>::from_fn(n, n, |i, j| a.at(i, j));
    let lam = m.eigenvalues().expect("an isolator's eigenvalues");
    lam.iter().map(|l| l.norm()).fold(0.0, f64::max) / TWO_PI
}

impl LiveIsolation {
    pub fn new(iso: Isolator, shaking: Shaking, capacity: usize) -> Self {
        let system = live_system(&iso);
        let mut live = Self {
            iso,
            shaking,
            edits: Vec::new(),
            changed_at: 0.0,
            record: Record::new(capacity),
            clock: StepClock::default(),
            t: 0.0,
            modes_hz: fastest_hz(&system.a),
            system,
            z: Vec::new(),
            phase: 0.0,
            omega: 0.0,
            target: 0.0,
            rate: 0.0,
            held_at: None,
            steps: None,
        };
        live.reset();
        live
    }

    // ------------------------------------------------------------- the state

    /// Back to t = 0, at rest and stopped, the speed at the isolator's own.
    pub fn reset(&mut self) {
        self.t = 0.0;
        self.set_system();
        self.z = vec![0.0; self.system.a.rows];
        self.phase = if self.shaking == Shaking::Machine {
            0.0
        } else {
            -std::f64::consts::FRAC_PI_2
        };
        self.omega = TWO_PI * self.iso.speed_hz();
        self.target = self.omega;
        self.rate = 0.0;
        self.held_at = None;
        self.record.clear();
        self.changed_at = 0.0;
        self.edits.clear();
        self.clock.reset();
    }

    fn set_system(&mut self) {
        self.system = live_system(&self.iso);
        self.modes_hz = fastest_hz(&self.system.a);
        self.steps = None;
    }

    pub fn x(&self) -> f64 {
        self.z[0]
    }

    pub fn v(&self) -> f64 {
        self.z[self.system.velocity]
    }

    pub fn speed_hz(&self) -> f64 {
        self.omega / TWO_PI
    }

    pub fn ramping(&self) -> bool {
        self.rate > 0.0 && self.omega != self.target
    }

    fn accel(&self) -> f64 {
        if self.ramping() {
            self.rate.copysign(self.target - self.omega)
        } else {
            0.0
        }
    }

    fn input_at(&self, omega: f64, phase: f64, accel: f64) -> [f64; 3] {
        match self.shaking {
            Shaking::Machine => [
                self.iso.unbalance * (omega * omega * phase.cos() + accel * phase.sin()),
                0.0,
                0.0,
            ],
            Shaking::Floor => [
                0.0,
                FLOOR_AMPLITUDE * phase.cos(),
                -FLOOR_AMPLITUDE * omega * phase.sin(),
            ],
        }
    }

    /// u = [f, g, ġ] now.
    pub fn inputs(&self) -> [f64; 3] {
        self.input_at(self.omega, self.phase, self.accel())
    }

    fn floor_of(&self, z: &[f64], u: &[f64; 3]) -> f64 {
        let dz: f64 = self.system.d.iter().zip(z).map(|(d, z)| d * z).sum();
        let eu: f64 = self.system.e.iter().zip(u).map(|(e, u)| e * u).sum();
        dz + eu
    }

    /// The force the mounts put on the floor now (N, + along x).
    pub fn floor_force(&self) -> f64 {
        self.floor_of(&self.z, &self.inputs())
    }

    /// A change's mark now: a drag's run of changes, each within MARK_GAP of the last, is one mark.
    fn mark(&mut self) {
        match self.edits.last_mut() {
            Some(last) if self.t - *last < MARK_GAP => *last = self.t,
            _ => self.edits.push(self.t),
        }
    }

    /// A change now (or something new from `at`, if later): measured from, and marked.
    fn mark_change(&mut self, at: Option<f64>) {
        self.changed_at = self.changed_at.max(at.unwrap_or(self.t));
        self.mark();
    }

    // ------------------------------------------------------------- what the reader does

    /// A live change of the mounts, the machine or the kind; the speed is `set_speed`'s.
    pub fn set_isolator(&mut self, iso: Isolator) {
        let iso = Isolator {
            rpm: self.iso.rpm,
            ..iso
        };
        if iso == self.iso {
            return;
        }
        let g = self.inputs()[1];
        self.z = match self.held_at {
            None => carry(&self.iso, &iso, &self.z, g),
            Some(x) => held(&iso, x, g),
        };
        self.iso = iso;
        self.set_system();
        self.mark_change(None);
    }

    /// To `rpm` at once (`seconds` 0) or at a steady rate over `seconds`.
    pub fn set_speed(&mut self, rpm: f64, seconds: f64) {
        let target = TWO_PI * rpm.max(0.0) / 60.0;
        self.target = target;
        self.iso.rpm = rpm.max(0.0);
        if seconds <= 0.0 || target == self.omega {
            (self.omega, self.rate) = (target, 0.0);
            self.mark_change(None);
        } else {
            self.rate = (target - self.omega).abs() / seconds;
            self.mark_change(Some(self.t + seconds));
        }
        self.steps = None;
    }

    pub fn set_shaking(&mut self, which: Shaking) {
        if which == self.shaking {
            return;
        }
        self.shaking = which;
        if which == Shaking::Floor {
            self.phase = -std::f64::consts::FRAC_PI_2; // the floor starts from its place: g = Y cos φ = 0
        }
        self.mark_change(None);
    }

    /// A hand holds the machine still at x, the rest settled round it; the clock stops.
    pub fn hold(&mut self, x: f64) {
        self.held_at = Some(x);
        self.z = held(&self.iso, x, self.inputs()[1]);
    }

    pub fn let_go(&mut self) {
        if self.held_at.take().is_some() {
            self.mark_change(None);
        }
    }

    // ------------------------------------------------------------- stepping

    /// STEPS_PER_PERIOD a period of the mounts' fastest mode and STEPS_PER_TURN a turn of the speed (the faster
    /// of now and where it's going), at most MAX_STEP, rounded down to a power of two.
    pub fn step_size(&self) -> f64 {
        let turns = self.omega.max(self.target) / TWO_PI;
        let h = MAX_STEP.min(1.0 / (STEPS_PER_PERIOD * self.modes_hz).max(STEPS_PER_TURN * turns).max(1e-9));
        2f64.powf(h.log2().floor())
    }

    fn stepper(&mut self, h: f64) -> &Foh {
        if self.steps.as_ref().is_none_or(|s| s.h != h) {
            let (phi, g1, g2) = expm_foh(&self.system.a, &self.system.b, h);
            self.steps = Some(Foh {
                h,
                phi,
                g0: g1.combine(1.0, &g2, -1.0),
                g1: g2,
            });
        }
        self.steps.as_ref().expect("just made")
    }

    /// The speed, the unbalance's angle and the speed's rate of change at `tau` s from now.
    fn run_at(&self, tau: f64) -> (f64, f64, f64) {
        let (w0, phi0) = (self.omega, self.phase);
        if !self.ramping() {
            return (w0, phi0 + w0 * tau, 0.0);
        }
        let a = self.accel();
        let until = (self.target - w0).abs() / self.rate;
        let ramp = tau.min(until);
        let omega = if tau >= until { self.target } else { w0 + a * ramp };
        let phase = phi0 + w0 * tau + a * (0.5 * ramp * ramp + ramp * (tau - ramp));
        (omega, phase, if tau < until { a } else { 0.0 })
    }

    /// Step on by about `duration` s (nothing while held): the number of samples recorded.
    pub fn advance(&mut self, duration: f64) -> usize {
        if self.held_at.is_some() {
            return 0;
        }
        let h = self.step_size();
        let n = self.clock.steps(duration, h, MAX_STEPS);
        if n == 0 {
            return 0;
        }
        let runs: Vec<(f64, f64, f64)> = (1..=n).map(|i| self.run_at(h * i as f64)).collect();
        let us: Vec<[f64; 3]> = runs.iter().map(|(w, p, a)| self.input_at(*w, *p, *a)).collect();
        let mut u_prev = self.inputs();
        let mut z = self.z.clone();
        let ns = z.len();
        let t0 = self.t;
        let velocity = self.system.velocity;
        let foh = self.stepper(h).clone();
        let mut rows = Vec::with_capacity(n);
        let mut next = vec![0.0; ns];
        for (i, u) in us.iter().enumerate() {
            next.fill(0.0);
            foh.phi.mul_add(&z, &mut next);
            foh.g0.mul_add(&u_prev, &mut next);
            foh.g1.mul_add(u, &mut next);
            std::mem::swap(&mut z, &mut next);
            u_prev = *u;
            let (w, p, _) = runs[i];
            let stage = if velocity == 2 { z[1] } else { 0.0 };
            let row = [
                z[0],
                z[velocity],
                stage,
                u[1],
                u[0],
                self.floor_of(&z, u),
                w / TWO_PI,
                p,
            ];
            rows.push((t0 + h * (i + 1) as f64, row));
        }
        for (t, row) in rows {
            self.record.push(t, row);
        }
        self.t = t0 + h * n as f64;
        self.z = z;
        let (w, p, _) = runs[n - 1];
        (self.omega, self.phase) = (w, p);
        if !self.ramping() {
            self.rate = 0.0;
        }
        n
    }
}

impl Stepper for LiveIsolation {
    fn t(&self) -> f64 {
        self.t
    }

    fn advance(&mut self, duration: f64) -> usize {
        LiveIsolation::advance(self, duration)
    }
}

// ------------------------------------------------------------------ what's measured

/// The record's columns a dwell divides, output over input: the floor's force over the unbalance's, or the
/// machine's motion over the floor's.
pub fn output_input(live: &LiveIsolation) -> (&'static str, &'static str) {
    match live.shaking {
        Shaking::Machine => ("floor", "unbalance"),
        Shaking::Floor => ("x", "g"),
    }
}

/// At a steady speed, T measured from the run since `changed_at`, or None (ramping, held, or too little run yet).
pub fn dwell(live: &LiveIsolation) -> Option<Measurement> {
    if live.ramping() || live.held_at.is_some() || live.speed_hz() <= 0.0 {
        return None;
    }
    let rec = &live.record;
    let n = rec.len();
    if n < 2 {
        return None;
    }
    let f = live.speed_hz();
    let span = PERIODS / f;
    let last = rec.t[n - 1];
    if last - 2.0 * span < live.changed_at.max(rec.t[0]) {
        return None;
    }
    let (o, i) = output_input(live);
    let (co, ci) = (col(o), col(i));
    let mut estimates = [c64::new(0.0, 0.0); 2];
    let mut clean = true;
    for (e, end) in estimates.iter_mut().zip([last, last - span]) {
        let i0 = rec.t.partition_point(|t| *t <= end - span);
        let i1 = rec.t.partition_point(|t| *t <= end);
        if ((i1 - i0) as f64) < 8.0 * PERIODS {
            return None;
        }
        let t: Vec<f64> = rec.t.range(i0..i1).copied().collect();
        let out: Vec<f64> = rec.rows.range(i0..i1).map(|r| r[co]).collect();
        let inp: Vec<f64> = rec.rows.range(i0..i1).map(|r| r[ci]).collect();
        let (a, rest_a) = phasor(&t, &out, f);
        let (b, _) = phasor(&t, &inp, f);
        if b.norm() == 0.0 {
            return None;
        }
        *e = a / b;
        clean = clean && rest_a <= CLEAN * a.norm() / 2f64.sqrt();
    }
    let [now, before] = estimates;
    Some(Measurement {
        freq_hz: f,
        response: now,
        steady: clean && (now - before).norm() <= TOLERANCE * now.norm(),
    })
}

/// Each whole turn's largest |y| against its mean speed (rpm): (rpm, peak), turns in order.
pub fn by_speed(speed_hz: &[f64], phase: &[f64], y: &[f64]) -> (Vec<f64>, Vec<f64>) {
    if phase.len() < 2 {
        return (Vec::new(), Vec::new());
    }
    let turns: Vec<f64> = unwrap(phase).iter().map(|p| (p / TWO_PI).floor()).collect();
    let starts: Vec<usize> = (1..turns.len()).filter(|&i| turns[i] != turns[i - 1]).collect();
    if starts.len() < 2 {
        return (Vec::new(), Vec::new());
    }
    let mut rpm = Vec::with_capacity(starts.len() - 1);
    let mut peak = Vec::with_capacity(starts.len() - 1);
    for w in starts.windows(2) {
        let (a, b) = (w[0], w[1]);
        peak.push(y[a..b].iter().fold(0.0f64, |m, v| m.max(v.abs())));
        rpm.push(60.0 * speed_hz[a..b].iter().sum::<f64>() / (b - a) as f64);
    }
    (rpm, peak)
}

/// `np.unwrap`: each jump over π taken back by whole turns.
fn unwrap(p: &[f64]) -> Vec<f64> {
    let pi = std::f64::consts::PI;
    let mut out = Vec::with_capacity(p.len());
    let mut correction = 0.0;
    for (i, v) in p.iter().enumerate() {
        if i > 0 {
            let d = v - p[i - 1];
            let mut dd = (d + pi).rem_euclid(TWO_PI) - pi;
            if dd == -pi && d > 0.0 {
                dd = pi;
            }
            if d.abs() >= pi {
                correction += dd - d;
            }
        }
        out.push(v + correction);
    }
    out
}

// ------------------------------------------------------------------ the free-body diagram

/// The forces on the machine now, + up, with the force on the floor aside (it's on the floor, not the machine,
/// and is what the page is about).
pub fn free_body(
    live: &LiveIsolation,
    scale: Option<&mut ArrowScale>,
    floor_scale: Option<&mut ArrowScale>,
) -> FreeBody {
    let (iso, z, t) = (&live.iso, &live.z, live.t);
    let [force, g, g_dot] = live.inputs();
    let (x, v) = (live.x(), live.v());
    let (k, c) = (iso.stiffness(), iso.damping());
    let floor = live.shaking == Shaking::Floor; // the floor's motion, g in the code, is y in the notes
    let mut rows = Vec::new();
    if iso.mount == Mount::TwoStage {
        let (x2, v2) = (z[1], z[3]);
        rows.push(arrow(
            "spring",
            "k(x₁ − x₂)",
            -k * (x - x2),
            "energy.potential",
            Some("kx"),
        ));
        rows.push(arrow(
            "damper",
            "c(ẋ₁ − ẋ₂)",
            -c * (v - v2),
            "energy.dissipated",
            Some("cẋ"),
        ));
    } else {
        let spring = if floor { "k(x − y)" } else { "kx" };
        rows.push(arrow("spring", spring, -k * (x - g), "energy.potential", Some("kx")));
        if iso.mount == Mount::Relaxation {
            let k1 = iso.stiffness_ratio * k;
            let arm = if c > 0.0 { -k1 * (x - z[2]) } else { 0.0 };
            rows.push(arrow("arm", "the damper's spring", arm, "energy.added", Some("Nk")));
        } else {
            let damper = if floor { "c(ẋ − ẏ)" } else { "cẋ" };
            rows.push(arrow(
                "damper",
                damper,
                -c * (v - g_dot),
                "energy.dissipated",
                Some("cẋ"),
            ));
        }
    }
    rows.push(arrow("unbalance", "f", force, "force", None));
    if live.held_at.is_some() {
        let hand = -fsum(rows.iter().map(|r| r.value));
        rows.push(arrow("hand", "hand", hand, "muted", None));
    }
    let total = fsum(rows.iter().map(|r| r.value));
    let net = arrow("net", "Mẍ", total, "strong", None);
    let largest = rows.iter().chain([&net]).fold(0.0f64, |m, r| m.max(r.value.abs()));
    let s = match scale {
        Some(sc) => sc.update(t, largest),
        None if largest > 0.0 => 1.0 / largest,
        None => 0.0,
    };
    let on_floor = live.floor_force();
    let aside = arrow("floor", "on the floor", on_floor, "structure", Some("floor"));
    let a = match floor_scale {
        Some(sc) => sc.update(t, on_floor.abs()),
        None if on_floor != 0.0 => 1.0 / on_floor.abs(),
        None => 0.0,
    };
    FreeBody {
        arrows: rows,
        net,
        scale: s,
        aside: vec![aside],
        aside_scale: a,
        ..FreeBody::default()
    }
}
