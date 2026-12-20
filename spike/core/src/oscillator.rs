//! The Single oscillator live: a mass on a spring and a viscous damper, stepped by the exact first-order hold,
//! with the app's live-change rules and energy books. It mirrors `view_models/live_mass.py`'s `LiveMass` over
//! `core/simulator.py`'s `Simulator`, without friction or the Zener arm (the spike keeps to one law), and is
//! checked against the golden "live run" (`tests/golden.rs`).

use crate::expm::{expm, Mat};
use std::f64::consts::PI;

const MAX_STEP: f64 = 1e-3; // s, `simulator.MAX_STEP`
const STEPS_PER_PERIOD: f64 = 40.0; // of the fastest mode or the drive
pub const MAX_STEPS: usize = 20_000; // an advance's most steps (`stepping.MAX_STEPS`)

/// The record's columns, as `live_mass.COLUMNS`.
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

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub mass: f64,      // kg
    pub stiffness: f64, // N/m
    pub damping: f64,   // N·s/m
}

impl Default for Params {
    fn default() -> Self {
        Self {
            mass: 1.0,
            stiffness: 400.0,
            damping: 2.0,
        }
    }
}

impl Params {
    pub fn natural_hz(&self) -> f64 {
        (self.stiffness / self.mass).sqrt() / (2.0 * PI)
    }

    pub fn zeta(&self) -> f64 {
        self.damping / (2.0 * (self.stiffness * self.mass).sqrt())
    }

    /// The largest |λ| of [[0, 1], [−k/m, −c/m]] over 2π: the fastest the motion goes (Hz).
    fn fastest_hz(&self) -> f64 {
        let (a, b) = (self.damping / self.mass, self.stiffness / self.mass);
        let disc = a * a - 4.0 * b;
        let lam = if disc < 0.0 {
            b.sqrt()
        } else {
            0.5 * (a + disc.sqrt())
        };
        lam / (2.0 * PI)
    }
}

/// A harmonic force on the mass (`live_mass.Drive`, its force kind).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drive {
    pub on: bool,
    pub amplitude: f64, // N
    pub freq_hz: f64,
}

impl Default for Drive {
    fn default() -> Self {
        Self {
            on: false,
            amplitude: 1.0,
            freq_hz: 3.0,
        }
    }
}

/// The record: a row of `COLUMNS` a sample, the oldest dropped past `capacity`.
pub struct Record {
    pub t: std::collections::VecDeque<f64>,
    pub rows: std::collections::VecDeque<[f64; 13]>,
    pub capacity: usize,
}

impl Record {
    fn new(capacity: usize) -> Self {
        Self {
            t: Default::default(),
            rows: Default::default(),
            capacity,
        }
    }

    fn push(&mut self, t: f64, row: [f64; 13]) {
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

/// One step's update for a step h: z₁ = Φ z₀ + g₀ u₀ + g₁ u₁, and the energy forms W (w₀ᵀ W w₀ over the step,
/// w₀ = [x, v, u₀, (u₁ − u₀)/h]).
struct Steps {
    h: f64,
    phi: [[f64; 2]; 2],
    g0: [f64; 2],
    g1: [f64; 2],
    w_dissipated: Mat,
    w_work: Mat,
}

impl Steps {
    fn new(p: &Params, h: f64) -> Self {
        // w' = Aw w for w = [x, v, u, du] (`simulator.input_system`).
        let mut aw = Mat::zeros(4);
        aw.set(0, 1, 1.0);
        aw.set(1, 0, -p.stiffness / p.mass);
        aw.set(1, 1, -p.damping / p.mass);
        aw.set(1, 2, 1.0 / p.mass);
        aw.set(2, 3, 1.0);
        let e = expm(&scaled(&aw, h));
        let g_du = [e.at(0, 3) / h, e.at(1, 3) / h];
        let mut qd = Mat::zeros(4);
        qd.set(1, 1, p.damping); // c v²
        let mut qw = Mat::zeros(4);
        qw.set(1, 2, 0.5); // u v
        qw.set(2, 1, 0.5);
        Self {
            h,
            phi: [[e.at(0, 0), e.at(0, 1)], [e.at(1, 0), e.at(1, 1)]],
            g0: [e.at(0, 2) - g_du[0], e.at(1, 2) - g_du[1]],
            g1: g_du,
            w_dissipated: quadratic_integral(&aw, h, &qd),
            w_work: quadratic_integral(&aw, h, &qw),
        }
    }
}

fn scaled(a: &Mat, s: f64) -> Mat {
    Mat {
        n: a.n,
        a: a.a.iter().map(|v| v * s).collect(),
    }
}

/// W with ∫₀ʰ wᵀ Q w ds = w₀ᵀ W w₀ along w' = Aw w (Van Loan; `simulator.quadratic_integrals`).
fn quadratic_integral(aw: &Mat, h: f64, q: &Mat) -> Mat {
    let m = aw.n;
    let mut big = Mat::zeros(2 * m);
    for i in 0..m {
        for j in 0..m {
            big.set(i, j, -aw.at(j, i));
            big.set(i, m + j, q.at(i, j));
            big.set(m + i, m + j, aw.at(i, j));
        }
    }
    let e = expm(&scaled(&big, h));
    let mut w = Mat::zeros(m);
    for i in 0..m {
        for j in 0..m {
            // (F22ᵀ F12)ᵢⱼ = Σₖ F22ₖᵢ F12ₖⱼ
            let s: f64 = (0..m).map(|k| e.at(m + k, m + i) * e.at(k, m + j)).sum();
            w.set(i, j, s);
        }
    }
    let wt = w.transpose();
    Mat {
        n: m,
        a: w.a.iter().zip(&wt.a).map(|(a, b)| 0.5 * (a + b)).collect(),
    }
}

fn form(w: &Mat, v: &[f64; 4]) -> f64 {
    (0..4)
        .map(|i| v[i] * (0..4).map(|j| w.at(i, j) * v[j]).sum::<f64>())
        .sum()
}

/// The books, as `Simulator` keeps them (J).
#[derive(Clone, Copy, Debug, Default)]
pub struct Books {
    pub added: f64,
    pub work: f64,
    pub dissipated: f64,
    pub spring_work: f64,
    pub capture_loss: f64,
    pub carried_off: f64,
    pub released: f64,
}

pub struct Oscillator {
    pub params: Params,
    pub drive: Drive,
    pub t: f64,
    pub x: f64,
    pub v: f64,
    pub books: Books,
    pub held: Option<f64>,
    pub edits: Vec<f64>,
    pub record: Record,
    u: f64,     // the input at the last sample (N)
    phase: f64, // the drive's, integrated so a frequency change doesn't jump
    owed: f64,  // s asked for and not yet stepped (`StepClock`)
    steps: Option<Steps>,
}

impl Oscillator {
    pub fn new(params: Params, capacity: usize) -> Self {
        Self {
            params,
            drive: Drive::default(),
            t: 0.0,
            x: 0.0,
            v: 0.0,
            books: Books::default(),
            held: None,
            edits: Vec::new(),
            record: Record::new(capacity),
            u: 0.0,
            phase: 0.0,
            owed: 0.0,
            steps: None,
        }
    }

    pub fn kinetic(&self) -> f64 {
        0.5 * self.params.mass * self.v * self.v
    }

    pub fn potential(&self) -> f64 {
        0.5 * self.params.stiffness * self.x * self.x
    }

    /// The force on the mass now (N).
    pub fn force_now(&self) -> f64 {
        if self.drive.on {
            self.drive.amplitude * self.phase.sin()
        } else {
            0.0
        }
    }

    /// The step: the fastest of the mode and the drive resolved, rounded down to a power of two.
    pub fn step_size(&self) -> f64 {
        let fmax = self.params.fastest_hz().max(self.drive.freq_hz);
        let h = if fmax <= 0.0 {
            MAX_STEP
        } else {
            MAX_STEP.min(1.0 / (STEPS_PER_PERIOD * fmax))
        };
        2f64.powi(h.log2().floor() as i32)
    }

    /// A hand holds the mass still at x: the jump in stored energy is released (`Simulator.set_state`).
    pub fn hold(&mut self, x: f64) {
        let before = self.kinetic() + self.potential();
        self.held = Some(x);
        self.x = x;
        self.v = 0.0;
        let jump = self.kinetic() + self.potential() - before;
        self.books.released += jump;
        self.books.added += jump;
    }

    pub fn let_go(&mut self) {
        self.held = None;
    }

    /// New m, k, c mid-run (`Simulator.set_system`): a heavier mass keeps the momentum (its extra captured at
    /// rest), a lighter one keeps the speed (the piece carried off), x carries on; each jump booked as its kind.
    pub fn set_params(&mut self, p: Params) {
        if p == self.params {
            return;
        }
        let (m_old, m_new) = (self.params.mass, p.mass);
        let (mut capture, mut carried) = (0.0, 0.0);
        if m_new > m_old {
            let v_new = m_old * self.v / m_new;
            capture = 0.5 * m_old * self.v * self.v - 0.5 * m_new * v_new * v_new;
            self.v = v_new;
        } else {
            carried = 0.5 * (m_old - m_new) * self.v * self.v;
        }
        let spring = 0.5 * (p.stiffness - self.params.stiffness) * self.x * self.x;
        self.params = p;
        self.steps = None;
        let b = &mut self.books;
        b.spring_work += spring;
        b.capture_loss += capture;
        b.carried_off += carried;
        b.added += spring - capture - carried;
        self.edits.push(self.t);
    }

    /// The drive changed: switching it on starts its phase at 0.
    pub fn set_drive(&mut self, d: Drive) {
        if d.on && !self.drive.on {
            self.phase = 0.0;
        }
        if d.freq_hz != self.drive.freq_hz {
            self.steps = None; // the step may change
        }
        self.drive = d;
    }

    /// Back to t = 0 at rest, the books and the record cleared, the parameters and the drive kept.
    pub fn reset(&mut self) {
        let (p, d, cap) = (self.params, self.drive, self.record.capacity);
        *self = Self::new(p, cap);
        self.set_drive(Drive { on: false, ..d });
        self.set_drive(d);
    }

    /// Step on by about `duration` s (nothing while held): the samples recorded.
    pub fn advance(&mut self, duration: f64) -> usize {
        if self.held.is_some() || duration <= 0.0 {
            return 0;
        }
        let h = self.step_size();
        let owed = self.owed + duration;
        let want = (owed / h + 1e-9) as usize;
        let n = want.min(MAX_STEPS);
        self.owed = if n == want { owed - n as f64 * h } else { 0.0 };
        if self.steps.as_ref().is_none_or(|s| s.h != h) {
            self.steps = Some(Steps::new(&self.params, h));
        }
        let s = self.steps.take().expect("made above");
        let inc = 2.0 * PI * self.drive.freq_hz * h;
        let (m, k) = (self.params.mass, self.params.stiffness);
        let mut phase = self.phase;
        for _ in 0..n {
            let u1 = if self.drive.on {
                phase += inc;
                self.drive.amplitude * (phase % (2.0 * PI)).sin()
            } else {
                0.0
            };
            let w0 = [self.x, self.v, self.u, (u1 - self.u) / h];
            self.books.dissipated += form(&s.w_dissipated, &w0);
            self.books.work += form(&s.w_work, &w0);
            let (x, v) = (self.x, self.v);
            self.x = s.phi[0][0] * x + s.phi[0][1] * v + s.g0[0] * self.u + s.g1[0] * u1;
            self.v = s.phi[1][0] * x + s.phi[1][1] * v + s.g0[1] * self.u + s.g1[1] * u1;
            self.u = u1;
            self.t += h;
            let b = &self.books;
            self.record.push(
                self.t,
                [
                    self.x,
                    self.v,
                    u1,
                    0.5 * m * self.v * self.v,
                    0.5 * k * self.x * self.x,
                    b.added,
                    b.work,
                    b.dissipated,
                    0.0,
                    b.spring_work,
                    b.capture_loss,
                    b.carried_off,
                    b.released,
                ],
            );
        }
        if self.drive.on && n > 0 {
            self.phase = phase % (2.0 * PI);
        }
        self.steps = Some(s);
        n
    }
}
