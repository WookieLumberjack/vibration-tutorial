//! Self-excited vibration live, `view_models/live_self.py`, which this mirrors: a block on a moving belt, a square
//! section in wind, a cylinder in a current and a wing section, each running from a steady source of energy,
//! stepped as it runs and changed as it runs.
//!
//! One switch, `Body`, picks what runs. Each is stepped by RK4 (`ode::rk4_step`), 80 steps a period of its fastest
//! motion (at most 1/256 s), its books (the source's work, the damper's) as extra components of the state. The belt's
//! friction jumps where the block sticks: a step that crosses zero slip is split there, and the block sticks if the
//! static friction can hold it.
//!
//! What the reader does: `set_params` (a live change: positions kept, a heavier body captures its extra at rest, a
//! lighter one drops a piece at its speed, a stiffer spring books ½Δk x²; a speed change keeps the state; another
//! body starts at rest), `hold` then `let_go` (a tap, or a pluck), `advance`.
//!
//! What is measured: `onset_point` (a tap's ring as its modes, by the matrix pencil), `amplitude_point` (a steady
//! swing, or rest), kept by `Landed`; `free_body`; `energy_view`.
//!
//! Checked against `tests/golden/live_self.json` (`tests/self_excited.rs`).

use faer::c64;

use crate::chain::change_masses;
use crate::free_body::{ArrowScale, FreeBody, arrow, fsum};
use crate::live_mass::Record;
use crate::live_rotor::pencil_poles;
use crate::live_run::{EnergyRow, EnergyView, balance};
use crate::ode::rk4_step;
use crate::self_excited::{Belt, Flutter, TWO_PI, force_coefficient};
use crate::stepping::StepClock;

pub use crate::added_mass::{AIR, WATER};

/// What runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Body {
    Belt,
    Gallop,
    Viv,
    Wing,
}

impl Body {
    pub const ALL: [Body; 4] = [Body::Belt, Body::Gallop, Body::Viv, Body::Wing];

    pub fn text(self) -> &'static str {
        match self {
            Body::Belt => "belt",
            Body::Gallop => "gallop",
            Body::Viv => "viv",
            Body::Wing => "wing",
        }
    }

    pub fn from_text(text: &str) -> Option<Body> {
        Body::ALL.into_iter().find(|b| b.text() == text)
    }
}

pub const FLUIDS: [f64; 2] = [WATER, AIR];
pub const AIR_DENSITY: f64 = 1.225; // kg/m³: the wind's and the airspeed's
pub const STEPS_PER_PERIOD: f64 = 80.0;
pub const MAX_STEP: f64 = 1.0 / 256.0; // s
pub const MAX_STEPS: usize = 20_000; // in one advance
pub const RING_CROSSINGS: usize = 9; // zero crossings of a tap's ring before it lands: four periods
pub const RING_POINTS: usize = 400; // the ring resampled to at most this many points for the pencil
pub const LINEAR: f64 = 20.0; // a tap's ring is fitted until it has grown this many times its start
pub const TAP_LIMIT: f64 = 0.05; // a tap's start, as a share of the body's scale, is small enough to be linear
pub const OSCILLATES: f64 = 1e-9; // a pole oscillates past this share of its size in its imaginary part
pub const WINDOW: usize = 3; // cycles in each of the two estimates a steady swing compares
pub const TOLERANCE: f64 = 0.002; // their relative difference that counts as steady
pub const REST: f64 = 1e-3; // a swing this share of its scale has died: at rest
pub const WAKE_START: f64 = 2.0; // the wake oscillator's q at rest
pub const STROUHAL: f64 = 0.2;
pub const WAKE_EPS: f64 = 0.3; // Facchinetti's ε
pub const WAKE_A: f64 = 12.0; // A
pub const WAKE_GAMMA: f64 = 0.8; // γ
pub const WAKE_LIFT: f64 = 0.3; // C_L0
pub const CAPACITY: usize = 200_000;

/// What runs and its numbers, SI (per meter of span for the sections).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub body: Body,
    pub mass: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub speed: f64,     // the belt's, the wind's, the current's or the airspeed (m/s)
    pub static_mu: f64, // the belt's μ_s
    pub kinetic: f64,   // μ_k
    pub stribeck: f64,  // v_s (m/s)
    pub side: f64,      // the square section's D (m)
    pub diameter: f64,  // the cylinder's D (m)
    pub fluid: f64,     // what the cylinder is in (kg/m³)
    pub semichord: f64, // the wing's b (m)
    pub x_cg: f64,      // the wing's center of mass behind its elastic axis (semichords)
    pub radius: f64,    // its radius of gyration (semichords)
    pub e: f64,         // its elastic axis behind the quarter chord (semichords)
    pub pitch_stiffness: f64,
    pub pitch_damping: f64,
    pub hardening: f64, // κ (1/rad²)
}

impl Default for Params {
    fn default() -> Self {
        Self {
            body: Body::Belt,
            mass: 1.0,
            stiffness: 400.0,
            damping: 0.5,
            speed: 0.1,
            static_mu: 0.4,
            kinetic: 0.25,
            stribeck: 0.05,
            side: 0.1,
            diameter: 0.05,
            fluid: WATER,
            semichord: 0.15,
            x_cg: 0.2,
            radius: 0.5,
            e: 0.3,
            pitch_stiffness: 79.94,
            pitch_damping: 0.0424,
            hardening: 10.0,
        }
    }
}

impl Params {
    pub fn belt(&self) -> Belt {
        Belt {
            mass: self.mass,
            stiffness: self.stiffness,
            damping: self.damping,
            speed: self.speed,
            static_mu: self.static_mu,
            kinetic: self.kinetic,
            stribeck: self.stribeck,
        }
    }

    /// The cylinder's, ρπD²/4; none for the others.
    pub fn added_mass(&self) -> f64 {
        if self.body == Body::Viv {
            self.fluid * std::f64::consts::PI * self.diameter.powi(2) / 4.0
        } else {
            0.0
        }
    }

    pub fn moving_mass(&self) -> f64 {
        self.mass + self.added_mass()
    }

    /// The wing's moment of inertia about its elastic axis (kg·m²/m).
    pub fn inertia(&self) -> f64 {
        self.mass * (self.radius * self.semichord).powi(2)
    }

    /// The wing's static moment S = m x_cg b.
    pub fn unbalance(&self) -> f64 {
        self.mass * self.x_cg * self.semichord
    }

    pub fn natural_hz(&self) -> f64 {
        (self.stiffness / self.moving_mass()).sqrt() / TWO_PI
    }

    pub fn pitch_hz(&self) -> f64 {
        (self.pitch_stiffness / self.inertia()).sqrt() / TWO_PI
    }

    pub fn zeta(&self) -> f64 {
        self.damping / (2.0 * (self.stiffness * self.moving_mass()).sqrt())
    }

    /// The wing's linear part as `self_excited::Flutter`.
    pub fn flutter(&self) -> Flutter {
        Flutter {
            semichord: self.semichord,
            mass: self.mass,
            x_cg: self.x_cg,
            radius: self.radius,
            e: self.e,
            plunge_hz: self.natural_hz(),
            pitch_hz: self.pitch_hz(),
            zeta: self.zeta(),
            rho: AIR_DENSITY,
            quasi_steady: false,
            pitch_zeta: Some(self.pitch_damping / (2.0 * (self.pitch_stiffness * self.inertia()).sqrt())),
        }
    }

    /// The cylinder's wake's own frequency, St U/D.
    pub fn shedding_hz(&self) -> f64 {
        STROUHAL * self.speed / self.diameter
    }

    /// U / f_n D.
    pub fn reduced(&self) -> f64 {
        self.speed / (self.natural_hz() * self.diameter)
    }

    /// A swing's size to judge a tap and rest by (m).
    pub fn scale(&self) -> f64 {
        match self.body {
            Body::Belt => 1e-3,
            Body::Gallop => self.side,
            Body::Viv => self.diameter,
            Body::Wing => self.semichord,
        }
    }

    pub fn fastest_hz(&self) -> f64 {
        let mut f = self.natural_hz();
        if self.body == Body::Wing {
            f = f.max(self.pitch_hz()) * 2.0;
        }
        if self.body == Body::Viv {
            f = f.max(self.shedding_hz());
        }
        f
    }

    /// Where the body rests: the block in steady sliding, the others at 0.
    pub fn rest(&self) -> f64 {
        if self.body == Body::Belt {
            self.belt().rest()
        } else {
            0.0
        }
    }
}

/// A body's numbers as the page first shows them.
pub fn defaults(body: Body) -> Params {
    let d = Params::default();
    match body {
        Body::Belt => d,
        Body::Gallop => Params {
            body,
            mass: 5.0,
            stiffness: 5.0 * (TWO_PI * 2.0).powi(2),
            damping: 2.0 * 0.005 * 5.0 * TWO_PI * 2.0,
            speed: 6.0,
            ..d
        },
        Body::Viv => {
            let mt = 20.0 + WATER * std::f64::consts::PI * 0.05f64.powi(2) / 4.0;
            Params {
                body,
                mass: 20.0,
                stiffness: mt * TWO_PI.powi(2),
                damping: 2.0 * 0.005 * mt * TWO_PI,
                speed: 0.25,
                ..d
            }
        }
        Body::Wing => Params {
            body,
            mass: 10.0,
            stiffness: 10.0 * (TWO_PI * 3.0).powi(2),
            damping: 2.0 * 0.01 * (10.0 * (TWO_PI * 3.0).powi(2) * 10.0).sqrt(),
            speed: 15.0,
            ..d
        },
    }
}

// ------------------------------------------------------------------ the equations

/// The wind's force on the square section moving at v (N/m).
pub fn wind_force(p: &Params, v: f64) -> f64 {
    let u = p.speed.max(1e-9);
    -0.5 * AIR_DENSITY * u * u * p.side * force_coefficient(-v / u)
}

/// The wake's numbers now: the lift per unit q (N/m), its fluid damping (N·s/m) and Ω_f (rad/s).
pub fn wake(p: &Params) -> (f64, f64, f64) {
    let (u, d) = (p.speed, p.diameter);
    let wf = TWO_PI * STROUHAL * u / d;
    let lift = 0.25 * p.fluid * u * u * d * WAKE_LIFT;
    (lift, WAKE_GAMMA * wf * p.fluid * d * d, wf)
}

/// The steady lift ½ρU²(2b)2πθ (N/m), up.
pub fn wing_lift(p: &Params, theta: f64) -> f64 {
    0.5 * AIR_DENSITY * p.speed.powi(2) * 2.0 * p.semichord * TWO_PI * theta
}

/// The springs' energy (J/m).
pub fn potential(p: &Params, x: f64, a: f64) -> f64 {
    let mut out = 0.5 * p.stiffness * x * x;
    if p.body == Body::Wing {
        out += p.pitch_stiffness * (0.5 * a * a + 0.25 * p.hardening * a.powi(4));
    }
    out
}

/// The moving masses' energy (J/m).
pub fn kinetic(p: &Params, v: f64, w: f64) -> f64 {
    if p.body == Body::Wing {
        return 0.5 * (p.mass * v * v + 2.0 * p.unbalance() * v * w + p.inertia() * w * w);
    }
    0.5 * p.moving_mass() * v * v
}

fn belt_rhs(p: &Params, sign: f64) -> impl Fn(&[f64; 4]) -> [f64; 4] + '_ {
    let belt = p.belt();
    let (m, k, c, v_belt, n) = (p.mass, p.stiffness, p.damping, p.speed, belt.normal());
    move |z| {
        let (x, v) = (z[0], z[1]);
        let f = sign * n * belt.mu(v_belt - v);
        [v, (f - k * x - c * v) / m, f * v, c * v * v]
    }
}

fn gallop_rhs(p: &Params) -> impl Fn(&[f64; 4]) -> [f64; 4] + '_ {
    let (m, k, c) = (p.mass, p.stiffness, p.damping);
    move |z| {
        let (y, v) = (z[0], z[1]);
        let f = wind_force(p, v);
        [v, (f - k * y - c * v) / m, f * v, c * v * v]
    }
}

fn viv_rhs(p: &Params) -> impl Fn(&[f64; 6]) -> [f64; 6] {
    let (mt, k, c, d) = (p.moving_mass(), p.stiffness, p.damping, p.diameter);
    let (lift, fluid_damping, wf) = wake(p);
    let r = c + fluid_damping;
    move |z| {
        let (y, v, q, w) = (z[0], z[1], z[2], z[3]);
        let l = lift * q;
        let acc = (l - r * v - k * y) / mt;
        let dw = WAKE_A / d * acc - WAKE_EPS * wf * (q * q - 1.0) * w - wf * wf * q;
        [v, acc, w, dw, l * v, r * v * v]
    }
}

fn wing_rhs(p: &Params) -> impl Fn(&[f64; 6]) -> [f64; 6] + '_ {
    let (m, s, i) = (p.mass, p.unbalance(), p.inertia());
    let (kh, ch, kt, ct, kappa) = (p.stiffness, p.damping, p.pitch_stiffness, p.pitch_damping, p.hardening);
    let arm = p.e * p.semichord;
    let det = m * i - s * s;
    move |z| {
        let (h, hd, th, thd) = (z[0], z[1], z[2], z[3]);
        let l = wing_lift(p, th);
        let fh = -kh * h - ch * hd - l;
        let ft = -kt * (th + kappa * th.powi(3)) - ct * thd + l * arm;
        let hdd = (i * fh - s * ft) / det;
        let tdd = (m * ft - s * fh) / det;
        [
            hd,
            hdd,
            thd,
            tdd,
            -l * hd + l * arm * thd,
            ch * hd * hd + ct * thd * thd,
        ]
    }
}

pub const N_COLUMNS: usize = 15;
pub const COLUMNS: [&str; N_COLUMNS] = [
    "x",
    "v",
    "a", // the wake's q, the wing's θ
    "w", // their rates
    "source",
    "stuck",
    "kinetic",
    "potential",
    "fed",
    "dissipated",
    "spring_work",
    "capture_loss",
    "carried_off",
    "released",
    "start",
];

pub fn col(name: &str) -> usize {
    COLUMNS.iter().position(|c| *c == name).expect("a column")
}

const MARK_GAP: f64 = 0.25; // s: changes closer than this share one mark

/// One self-excited body, stepped live and changed as it runs.
pub struct LiveSelf {
    pub params: Params,
    pub record: Record<N_COLUMNS>,
    pub edits: Vec<f64>,
    pub changed_at: f64,
    pub clock: StepClock,
    pub t: f64,
    pub z: [f64; 4],
    pub stuck: bool,
    pub held: Option<f64>,
    pub fed: f64,
    pub dissipated: f64,
    pub spring_work: f64,
    pub capture_loss: f64,
    pub carried_off: f64,
    pub released: f64,
    pub start: f64,
    pub tapped_from: f64, // how far from rest the last let-go was (m)
}

impl Default for LiveSelf {
    fn default() -> Self {
        Self::new(Params::default(), CAPACITY)
    }
}

impl LiveSelf {
    pub fn new(params: Params, capacity: usize) -> Self {
        let mut live = Self {
            params,
            record: Record::new(capacity),
            edits: Vec::new(),
            changed_at: 0.0,
            clock: StepClock::default(),
            t: 0.0,
            z: [0.0; 4],
            stuck: false,
            held: None,
            fed: 0.0,
            dissipated: 0.0,
            spring_work: 0.0,
            capture_loss: 0.0,
            carried_off: 0.0,
            released: 0.0,
            start: 0.0,
            tapped_from: 0.0,
        };
        live.reset();
        live
    }

    pub fn x(&self) -> f64 {
        self.z[0]
    }

    pub fn v(&self) -> f64 {
        self.z[1]
    }

    pub fn a(&self) -> f64 {
        self.z[2]
    }

    pub fn w(&self) -> f64 {
        self.z[3]
    }

    pub fn stored(&self) -> f64 {
        kinetic(&self.params, self.v(), self.w()) + potential(&self.params, self.x(), self.a())
    }

    pub fn step_size(&self) -> f64 {
        MAX_STEP.min(1.0 / (STEPS_PER_PERIOD * self.params.fastest_hz()))
    }

    /// The source's force on the body now (N/m).
    pub fn source_force(&self) -> f64 {
        let (p, v) = (&self.params, self.v());
        match p.body {
            Body::Belt if self.stuck => p.stiffness * self.x() + p.damping * v,
            Body::Belt => p.belt().friction(p.speed - v),
            Body::Gallop => wind_force(p, v),
            Body::Viv => wake(p).0 * self.a(),
            Body::Wing => -wing_lift(p, self.a()),
        }
    }

    fn mark(&mut self) {
        let t = self.t;
        match self.edits.last_mut() {
            Some(last) if t - *last < MARK_GAP => *last = t,
            _ => self.edits.push(t),
        }
    }

    fn mark_change(&mut self) {
        self.changed_at = self.changed_at.max(self.t);
        self.mark();
    }

    /// The first row after the last change.
    pub fn since_change(&self) -> usize {
        self.record.t.partition_point(|t| *t <= self.changed_at)
    }

    // ------------------------------------------------------------- what the reader does

    /// Back to t = 0 at rest (the block sliding steadily, the wake shedding), the record cleared.
    pub fn reset(&mut self) {
        let p = self.params;
        self.t = 0.0;
        self.z = [p.rest(), 0.0, if p.body == Body::Viv { WAKE_START } else { 0.0 }, 0.0];
        self.stuck = false;
        self.record.clear();
        self.changed_at = 0.0;
        self.edits.clear();
        self.clock.reset();
        self.held = None;
        self.fed = 0.0;
        self.dissipated = 0.0;
        self.spring_work = 0.0;
        self.capture_loss = 0.0;
        self.carried_off = 0.0;
        self.released = 0.0;
        self.start = self.stored();
        self.tapped_from = 0.0;
    }

    /// A live change (see the module); a new body starts again at rest.
    pub fn set_params(&mut self, params: Params) {
        if params == self.params {
            return;
        }
        let old = self.params;
        self.params = params;
        if params.body != old.body {
            self.reset();
            return;
        }
        let (x, a) = (self.x(), self.a());
        if params.body == Body::Wing {
            let m0 = [[old.mass, old.unbalance()], [old.unbalance(), old.inertia()]];
            let m1 = [
                [params.mass, params.unbalance()],
                [params.unbalance(), params.inertia()],
            ];
            let mut rates = [self.z[1], self.z[3]];
            let before = kinetic(&old, rates[0], rates[1]);
            if params.mass >= old.mass {
                let momenta = [
                    m0[0][0] * rates[0] + m0[0][1] * rates[1],
                    m0[1][0] * rates[0] + m0[1][1] * rates[1],
                ];
                rates = solve2(m1, momenta);
                self.capture_loss += before - kinetic(&params, rates[0], rates[1]);
            } else {
                self.carried_off += before - kinetic(&params, rates[0], rates[1]);
            }
            self.z[1] = rates[0];
            self.z[3] = rates[1];
        } else {
            let change = change_masses(&[old.moving_mass()], &[params.moving_mass()], &[self.z[1]]);
            self.capture_loss += change.capture_loss;
            self.carried_off += change.carried_off;
            self.z[1] = change.rates[0];
        }
        self.spring_work += potential(&params, x, a) - potential(&old, x, a);
        if self.stuck
            && (params.stiffness * x + params.damping * self.z[1]).abs() > params.belt().normal() * params.static_mu
        {
            self.stuck = false;
        }
        if self.stuck {
            let before = kinetic(&params, self.z[1], 0.0);
            self.z[1] = params.speed;
            self.fed += kinetic(&params, self.z[1], 0.0) - before;
        }
        self.mark_change();
    }

    /// A hand holds the body still at x (the wing's pitch let back to 0): what it puts in is `released`.
    pub fn hold(&mut self, x: f64) {
        let before = self.stored();
        self.held = Some(x);
        self.z[0] = x;
        self.z[1] = 0.0;
        if self.params.body == Body::Wing {
            self.z[2] = 0.0;
            self.z[3] = 0.0;
        }
        self.stuck = false;
        self.released += self.stored() - before;
    }

    pub fn let_go(&mut self) {
        let Some(x) = self.held else {
            return;
        };
        self.tapped_from = (x - self.params.rest()).abs();
        self.held = None;
        self.mark_change();
    }

    // ------------------------------------------------------------- stepping

    /// Step on by about `duration` s (nothing while held): the number of samples recorded.
    pub fn advance(&mut self, duration: f64) -> usize {
        if self.held.is_some() || duration <= 0.0 {
            return 0;
        }
        let h = self.step_size();
        let steps = self.clock.steps(duration, h, MAX_STEPS);
        if steps == 0 {
            return 0;
        }
        let p = self.params;
        let t0 = self.t;
        let mut rows: Vec<[f64; N_COLUMNS]> = Vec::with_capacity(steps);
        for _ in 0..steps {
            match p.body {
                Body::Belt => self.belt_step(h),
                Body::Gallop => {
                    let y = rk4_step(gallop_rhs(&p), &[self.z[0], self.z[1], self.fed, self.dissipated], h);
                    (self.z[0], self.z[1], self.fed, self.dissipated) = (y[0], y[1], y[2], y[3]);
                }
                Body::Viv | Body::Wing => {
                    let s = [self.z[0], self.z[1], self.z[2], self.z[3], self.fed, self.dissipated];
                    let y = if p.body == Body::Viv {
                        rk4_step(viv_rhs(&p), &s, h)
                    } else {
                        rk4_step(wing_rhs(&p), &s, h)
                    };
                    self.z = [y[0], y[1], y[2], y[3]];
                    (self.fed, self.dissipated) = (y[4], y[5]);
                }
            }
            let z = self.z;
            let mut row = [0.0; N_COLUMNS];
            row[0..4].copy_from_slice(&z);
            row[4] = self.source_force();
            row[5] = if self.stuck { 1.0 } else { 0.0 };
            row[6] = kinetic(&p, z[1], z[3]);
            row[7] = potential(&p, z[0], z[2]);
            row[8] = self.fed;
            row[9] = self.dissipated;
            row[10] = self.spring_work;
            row[11] = self.capture_loss;
            row[12] = self.carried_off;
            row[13] = self.released;
            row[14] = self.start;
            rows.push(row);
        }
        for (i, row) in rows.into_iter().enumerate() {
            self.record.push(t0 + h * (i + 1) as f64, row);
        }
        self.t = t0 + h * steps as f64;
        steps
    }

    /// One step of the block: stuck, it rides the belt while the static friction can hold it; sliding, an RK4
    /// step, split where the slip crosses zero (and stuck from there if it can hold).
    fn belt_step(&mut self, h: f64) {
        let p = self.params;
        let (v_belt, k, c) = (p.speed, p.stiffness, p.damping);
        let hold = p.belt().normal() * p.static_mu;
        let mut left = h;
        for _ in 0..8 {
            if left <= 0.0 {
                return;
            }
            if self.stuck {
                let x0 = self.z[0];
                let need0 = k * x0 + c * v_belt;
                if need0.abs() > hold {
                    self.stuck = false;
                    continue;
                }
                let mut x1 = x0 + v_belt * left;
                let need1 = k * x1 + c * v_belt;
                if need1.abs() > hold {
                    let reach = (hold.copysign(need1) - c * v_belt) / k;
                    let dt = if v_belt != 0.0 { (reach - x0) / v_belt } else { left };
                    let dt = dt.max(0.0).min(left);
                    x1 = x0 + v_belt * dt;
                    self.ride(x0, x1, dt);
                    left -= dt;
                    self.stuck = false;
                    continue;
                }
                self.ride(x0, x1, left);
                return;
            }
            let slip0 = v_belt - self.z[1];
            let sign = if slip0 == 0.0 {
                if k * self.z[0] + c * v_belt > 0.0 { 1.0 } else { -1.0 }
            } else {
                1.0f64.copysign(slip0)
            };
            let f = belt_rhs(&p, sign);
            let start = [self.z[0], self.z[1], self.fed, self.dissipated];
            let mut y = rk4_step(&f, &start, left);
            let slip1 = v_belt - y[1];
            if slip1 * sign > 0.0 {
                (self.z[0], self.z[1], self.fed, self.dissipated) = (y[0], y[1], y[2], y[3]);
                return;
            }
            // crossed zero slip: step to where it does (secant on the step's length), and stick if it can hold
            let (mut lo, mut s_lo, mut hi, mut s_hi) = (0.0, slip0, left, slip1);
            let mut dt = left;
            for _ in 0..4 {
                dt = if s_lo != s_hi {
                    lo + (hi - lo) * s_lo / (s_lo - s_hi)
                } else {
                    hi
                };
                y = rk4_step(&f, &start, dt);
                let s_mid = v_belt - y[1];
                if s_mid * sign > 0.0 {
                    (lo, s_lo) = (dt, s_mid);
                } else {
                    (hi, s_hi) = (dt, s_mid);
                }
            }
            (self.z[0], self.fed, self.dissipated) = (y[0], y[2], y[3]);
            self.z[1] = v_belt;
            left -= dt;
            if (k * self.z[0] + c * v_belt).abs() <= hold {
                self.stuck = true;
            }
        }
    }

    /// Stuck to the belt from x0 to x1 over dt: the friction does what the spring and damper need.
    fn ride(&mut self, x0: f64, x1: f64, dt: f64) {
        let p = self.params;
        let (v_belt, k, c) = (p.speed, p.stiffness, p.damping);
        self.z[0] = x1;
        self.z[1] = v_belt;
        self.fed += (0.5 * k * (x0 + x1) + c * v_belt) * v_belt * dt;
        self.dissipated += c * v_belt * v_belt * dt;
    }
}

/// A 2 × 2 solve by Gaussian elimination with partial pivoting (LAPACK's `gesv`, as `np.linalg.solve`).
fn solve2(a: [[f64; 2]; 2], b: [f64; 2]) -> [f64; 2] {
    let (r0, r1) = if a[1][0].abs() > a[0][0].abs() { (1, 0) } else { (0, 1) };
    let l = a[r1][0] / a[r0][0];
    let u11 = a[r1][1] - l * a[r0][1];
    let y1 = b[r1] - l * b[r0];
    let x1 = y1 / u11;
    let x0 = (b[r0] - a[r0][1] * x1) / a[r0][0];
    [x0, x1]
}

// ------------------------------------------------------------------ what the page shows from the run

/// The system a point is measured on: its numbers but the speed.
pub fn key(p: &Params) -> Params {
    Params { speed: 0.0, ..*p }
}

/// A tap's ring at this speed: each mode's frequency (Hz) and ζ (negative: growing).
#[derive(Clone, Debug, PartialEq)]
pub struct OnsetPoint {
    pub speed: f64,
    pub freq_hz: Vec<f64>,
    pub zeta: Vec<f64>,
    pub key: Params,
}

/// The tap's ring as its modes, or None: held, not tapped from rest, a cylinder in a current, or too short.
pub fn onset_point(live: &LiveSelf) -> Option<OnsetPoint> {
    let p = &live.params;
    if live.held.is_some() || p.body == Body::Viv || live.tapped_from > TAP_LIMIT * p.scale() {
        return None;
    }
    let i0 = live.since_change();
    let r = &live.record;
    let n = r.len() - i0;
    if n < 16 {
        return None;
    }
    let (cx, ca, cs) = (col("x"), col("a"), col("stuck"));
    let rest = p.rest();
    let mut t: Vec<f64> = r.t.range(i0..).copied().collect();
    let mut d: Vec<f64> = r
        .rows
        .range(i0..)
        .map(|row| {
            let d = row[cx] - rest;
            if p.body == Body::Wing {
                d / p.semichord + row[ca]
            } else {
                d
            }
        })
        .collect();
    let stuck: Vec<bool> = r.rows.range(i0..).map(|row| row[cs] > 0.0).collect();
    let start = d[..(d.len() / 50).max(1)].iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if start == 0.0 {
        return None;
    }
    let big = (0..d.len()).find(|&i| d[i].abs() > LINEAR * start || stuck[i]);
    if let Some(b) = big {
        d.truncate(b);
        t.truncate(b);
    }
    let crossings = d
        .windows(2)
        .filter(|w| w[0].is_sign_negative() != w[1].is_sign_negative())
        .count();
    if crossings < RING_CROSSINGS && (big.is_none() || crossings < 4) {
        return None;
    }
    let every = (d.len() / RING_POINTS).max(1);
    let ds: Vec<c64> = d.iter().step_by(every).map(|x| c64::new(*x, 0.0)).collect();
    if ds.len() < 16 {
        return None;
    }
    let (poles, amps) = pencil_poles(&ds, t[every] - t[0]).ok()?;
    let mut up: Vec<(c64, f64)> = poles
        .into_iter()
        .zip(amps)
        .filter(|(s, _)| s.im > OSCILLATES * s.norm())
        .collect();
    if up.is_empty() {
        return None;
    }
    let keep = if p.body == Body::Wing { 2 } else { 1 };
    up.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut chosen: Vec<c64> = up.into_iter().take(keep).map(|(s, _)| s).collect();
    chosen.sort_by(|a, b| a.norm().total_cmp(&b.norm()));
    Some(OnsetPoint {
        speed: p.speed,
        freq_hz: chosen.iter().map(|s| s.norm() / TWO_PI).collect(),
        zeta: chosen.iter().map(|s| -s.re / s.norm()).collect(),
        key: key(p),
    })
}

/// A swing's cycle, from one upward crossing of the velocity to the next.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cycle {
    pub t: f64,
    pub period: f64,
    pub amplitude: f64, // half its peak to peak (m)
}

/// The cycles since the last change.
pub fn cycles(live: &LiveSelf) -> Vec<Cycle> {
    let i0 = live.since_change();
    let r = &live.record;
    if r.len() - i0 < 3 {
        return Vec::new();
    }
    let t: Vec<f64> = r.t.range(i0..).copied().collect();
    let v: Vec<f64> = r.rows.range(i0..).map(|row| row[1]).collect();
    let x: Vec<f64> = r.rows.range(i0..).map(|row| row[0]).collect();
    let up: Vec<usize> = (0..v.len() - 1).filter(|&i| v[i] < 0.0 && v[i + 1] >= 0.0).collect();
    if up.len() < 2 {
        return Vec::new();
    }
    let at: Vec<f64> = up
        .iter()
        .map(|&i| t[i] - v[i] * (t[i + 1] - t[i]) / (v[i + 1] - v[i]))
        .collect();
    up.windows(2)
        .enumerate()
        .map(|(j, w)| {
            let span = &x[w[0]..w[1]];
            let (lo, hi) = span
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &y| (a.min(y), b.max(y)));
            Cycle {
                t: at[j + 1],
                period: at[j + 1] - at[j],
                amplitude: 0.5 * (hi - lo),
            }
        })
        .collect()
}

/// A steady swing at this speed: its amplitude (m; 0 at rest) and frequency (Hz; NaN at rest).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmplitudePoint {
    pub speed: f64,
    pub amplitude: f64,
    pub freq_hz: f64,
    pub key: Params,
}

impl AmplitudePoint {
    /// The frequency over the body's own (the lock-in plot's).
    pub fn ratio(&self, p: &Params) -> f64 {
        self.freq_hz / p.natural_hz()
    }
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// The swing's point once it's steady, or at rest, or None.
pub fn amplitude_point(live: &LiveSelf) -> Option<AmplitudePoint> {
    let p = &live.params;
    if live.held.is_some() {
        return None;
    }
    let i0 = live.since_change();
    let r = &live.record;
    if let Some(&last) = r.t.back()
        && i0 < r.len()
        && p.body != Body::Viv
        && last - live.changed_at > 2.0 / p.natural_hz()
    {
        let from = last - 2.0 / p.natural_hz();
        let rest = p.rest();
        let (mut largest, mut stuck) = (0.0f64, false);
        for (t, row) in r.t.range(i0..).zip(r.rows.range(i0..)) {
            if *t > from {
                largest = largest.max((row[0] - rest).abs());
                stuck |= row[5] > 0.0;
            }
        }
        if largest < REST * p.scale() && !stuck {
            return Some(AmplitudePoint {
                speed: p.speed,
                amplitude: 0.0,
                freq_hz: f64::NAN,
                key: key(p),
            });
        }
    }
    let all = cycles(live);
    let found = if all.is_empty() { &all[..] } else { &all[1..] };
    if found.len() < 2 * WINDOW {
        return None;
    }
    let last = &found[found.len() - 2 * WINDOW..];
    let amps: Vec<f64> = last.iter().map(|c| c.amplitude).collect();
    let periods: Vec<f64> = last.iter().map(|c| c.period).collect();
    let (before, now) = (mean(&amps[..WINDOW]), mean(&amps[WINDOW..]));
    if (now - before).abs() > TOLERANCE * now {
        return None;
    }
    let (pb, pn) = (mean(&periods[..WINDOW]), mean(&periods[WINDOW..]));
    if (pb - pn).abs() > TOLERANCE * pn {
        return None;
    }
    Some(AmplitudePoint {
        speed: p.speed,
        amplitude: now,
        freq_hz: 1.0 / pn,
        key: key(p),
    })
}

/// The points landed so far, a point replacing one on the same system at the same speed within `SAME` of its
/// amplitude (so both of galloping's swings at a speed are kept).
#[derive(Clone, Debug, Default)]
pub struct Landed {
    pub onsets: Vec<OnsetPoint>,
    pub amplitudes: Vec<AmplitudePoint>,
}

impl Landed {
    pub const SAME: f64 = 0.15;

    pub fn land_onset(&mut self, point: OnsetPoint) {
        self.onsets.retain(|o| !(o.key == point.key && o.speed == point.speed));
        self.onsets.push(point);
    }

    pub fn land_amplitude(&mut self, point: AmplitudePoint) {
        let a = point.amplitude;
        self.amplitudes.retain(|q| {
            !(q.key == point.key && q.speed == point.speed && (q.amplitude - a).abs() <= Self::SAME * a.max(1e-12))
        });
        self.amplitudes.push(point);
    }

    pub fn clear(&mut self) {
        self.onsets.clear();
        self.amplitudes.clear();
    }
}

// ------------------------------------------------------------------ the forces and the books

/// The forces on the body now (each row kept, zero where it doesn't act); held, the hand's holds it still.
pub fn free_body(live: &LiveSelf, scale: Option<&mut ArrowScale>) -> FreeBody {
    let (p, x, v) = (&live.params, live.x(), live.v());
    let source = live.source_force();
    let (name, symbol) = match p.body {
        Body::Belt => ("friction", "μN"),
        Body::Gallop => ("wind", "F"),
        Body::Viv => ("wake", "lift"),
        Body::Wing => ("lift", "L"),
    };
    let (x_, v_, a_) = match p.body {
        Body::Belt => ("x", "ẋ", "ẍ"),
        Body::Gallop | Body::Viv => ("y", "ẏ", "ÿ"),
        Body::Wing => ("h", "ḣ", "ḧ"),
    };
    let mut arrows = vec![
        arrow("spring", &format!("k{x_}"), -p.stiffness * x, "energy.potential", None),
        arrow("damper", &format!("c{v_}"), -p.damping * v, "energy.dissipated", None),
        arrow(name, symbol, source, "energy.added", None),
    ];
    if p.body == Body::Viv {
        let fluid_damping = wake(p).1;
        arrows.insert(
            2,
            arrow("fluid", "fluid", -fluid_damping * v, "energy.dissipated", None),
        );
    }
    if live.held.is_some() {
        let hand = -fsum(arrows.iter().map(|a| a.value));
        arrows.push(arrow("hand", "hand", hand, "muted", None));
    }
    let total = fsum(arrows.iter().map(|a| a.value));
    let mass = if p.body == Body::Viv { "(m + mₐ)" } else { "m" };
    let net = arrow("net", &format!("{mass}{a_}"), total, "strong", None);
    let largest = arrows.iter().chain([&net]).fold(0.0f64, |m, a| m.max(a.value.abs()));
    let s = match scale {
        Some(sc) => sc.update(live.t, largest),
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
        .map(|r| r[c("fed")] + r[c("released")] + r[c("start")])
        .collect();
    let taken_out = rows.iter().map(|r| r[c("dissipated")]).collect();
    let changes = rows
        .iter()
        .map(|r| r[c("spring_work")] - r[c("capture_loss")] - r[c("carried_off")])
        .collect();
    let ledger = vec![
        EnergyRow::new("Fed by the source", end[c("fed")], "energy.added"),
        EnergyRow::new("Stored at the start", end[c("start")], "energy.stored"),
        EnergyRow::new("Put in by your hand", end[c("released")], "muted"),
        EnergyRow::new("Changing the spring", end[c("spring_work")], "energy.potential"),
        EnergyRow::new("Lost capturing mass", -end[c("capture_loss")], "energy.added"),
        EnergyRow::new("Carried off by mass", -end[c("carried_off")], "energy.added"),
        EnergyRow::new("Taken out by the dampers", -end[c("dissipated")], "energy.dissipated"),
        EnergyRow::new("Stored now", stored[stored.len() - 1], "energy.stored"),
    ];
    Some(balance(
        t.to_vec(),
        stored,
        put_in,
        taken_out,
        changes,
        ledger,
        "what the source and your hand put in, less what the dampers took out, with the changes' own terms",
    ))
}

// The trials' plain form (`plain`).
crate::plain_by_name!(Body, Body::from_text);
