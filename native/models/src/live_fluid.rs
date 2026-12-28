//! Fluid–structure live: `view_models/live_fluid.py`, which this mirrors (its docstring has the rules). A cylinder on
//! a spring in water or air, open or inside a pipe; or a tank of water, held still or on a structure of one mode (a
//! tuned liquid damper), stepped exactly by first-order hold and changed as it runs.
//!
//! One switch, `Kind`, picks what runs: the cylinder carries its added mass (`added_mass::Body`) as m + m_a on its
//! spring; the tank's water is the spring–mass analog's odd modes (`sloshing`), each a mass on a spring and a damper
//! relative to the tank, its surface drawn from them (`surface`); on a structure, the liquid that doesn't slosh moves
//! with it. What the reader does: `set_params` (a live change, the state carried by the Python's rules, each jump
//! booked: a spring's ½Δk x², a mass captured or carried off, a tank refilled), `set_excitation`, `hold` then
//! `let_go` (the body, or the surface at the far wall: a pluck), and `advance`.
//!
//! What's measured: `ring` (a free ring's strongest pole by the matrix pencil), `added_point` (the cylinder's added
//! mass from it), `slosh_point` (the held tank's slosh frequency), `dwell` (the structure driven and steady, its swing
//! over F/k_s); and `free_body`, `energy_view`.

use std::f64::consts::PI;

use faer::c64;
use vib_kernels::linalg::{Mat, expm_foh};

use crate::added_mass::{AIR, Body, WATER};
use crate::duffing::np_sum;
use crate::free_body::{ArrowScale, FreeBody, arrow, fsum};
use crate::grips::Grip;
use crate::live_mass::Record;
use crate::live_rotor::pencil_poles;
use crate::live_run::{EnergyRow, EnergyView, balance};
use crate::signals::phasor_on;
use crate::sloshing::{Damper, Structure, Tank, slosh_mass, slosh_omega, wavenumber};
use crate::stepping::StepClock;

const TWO_PI: f64 = 2.0 * PI;

/// What runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Cylinder,
    TankHeld,
    TankOn,
}

impl Kind {
    pub const ALL: [Kind; 3] = [Kind::Cylinder, Kind::TankHeld, Kind::TankOn];

    /// Its name, the Python's value.
    pub fn text(self) -> &'static str {
        match self {
            Kind::Cylinder => "cylinder",
            Kind::TankHeld => "tank held",
            Kind::TankOn => "tank on",
        }
    }

    pub fn from_text(text: &str) -> Option<Kind> {
        Kind::ALL.into_iter().find(|k| k.text() == text)
    }
}

/// Free, or driven (the cylinder, or the structure).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Free,
    Drive,
}

impl Mode {
    pub fn text(self) -> &'static str {
        match self {
            Mode::Free => "free",
            Mode::Drive => "drive",
        }
    }

    pub fn from_text(text: &str) -> Option<Mode> {
        [Mode::Free, Mode::Drive].into_iter().find(|m| m.text() == text)
    }
}

/// What a hand holds: the body (the cylinder, or the structure), or the water's surface at the far wall.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hold {
    Body,
    Surface,
}

pub const FLUIDS: [f64; 2] = [WATER, AIR];
pub const MODES: usize = 3; // odd sloshing modes kept: 1, 3, 5
pub const STEPS_PER_PERIOD: f64 = 80.0; // a period of the fastest mode or the drive: the books' trapezoid within ~0.1 %
pub const MAX_STEP: f64 = 1.0 / 256.0; // s
pub const MAX_STEPS: usize = 50_000; // in one advance
pub const RING_CROSSINGS: usize = 9; // a ring's zero crossings before it lands: four periods
pub const RING_POINTS: usize = 400; // the ring resampled to at most this many points for the pencil
pub const PERIODS: f64 = 3.0; // a dwell's window, periods
pub const TOLERANCE: f64 = 0.001; // the two windows' relative difference that counts as steady
pub const CLEAN: f64 = 0.001; // what's left after one sine at the drive, over its amplitude, at most this
pub const CAPACITY: usize = 200_000;
pub const N_COLUMNS: usize = 18;
pub const COLUMNS: [&str; N_COLUMNS] = [
    "x",
    "v",
    "f",
    "fluid",
    "wall",
    "a1",
    "a3",
    "a5",
    "kinetic",
    "potential",
    "work",
    "dissipated",
    "spring_work",
    "capture_loss",
    "carried_off",
    "refill",
    "released",
    "phase",
];

pub fn col(name: &str) -> usize {
    COLUMNS.iter().position(|c| *c == name).expect("a column")
}

/// The grips: the cylinder's density, the spring, the damper, the structure's mass (`GRIPS`).
pub fn grips() -> [Grip; 4] {
    [
        Grip::new("density", 100.0, 20000.0, 0.5, 0.0), // kg/m³: the cylinder's
        Grip::new("stiffness", 100.0, 1e6, 0.5, 0.0),   // N/m per meter
        Grip::new("damping", 0.01, 1000.0, 0.5, 0.011), // N·s/m per meter
        Grip::new("structure_mass", 1000.0, 1e5, 0.5, 0.0), // kg
    ]
}

/// What runs: the body and its fluid, or the tank and its structure (SI; the cylinder's per meter of length).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub body: Kind,
    pub radius: f64,    // m: the cylinder
    pub density: f64,   // kg/m³: steel
    pub stiffness: f64, // N/m
    pub damping: f64,   // N·s/m
    pub fluid: f64,     // kg/m³
    pub gap_ratio: f64, // the pipe's radius over the cylinder's (∞: open fluid)
    pub length: f64,    // m: the tank, along the motion
    pub depth: f64,     // m
    pub breadth: f64,   // m
    pub screens: f64,   // the sloshing's damping ratio
    pub structure_mass: f64,
    pub structure_hz: f64,
    pub structure_zeta: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            body: Kind::Cylinder,
            radius: 0.05,
            density: 7850.0,
            stiffness: 1e4,
            damping: 5.0,
            fluid: WATER,
            gap_ratio: f64::INFINITY,
            length: 2.0,
            depth: 0.4,
            breadth: 2.0,
            screens: 0.05,
            structure_mass: 10000.0,
            structure_hz: 0.5,
            structure_zeta: 0.01,
        }
    }
}

impl Params {
    pub fn cylinder(&self) -> Body {
        Body {
            radius: self.radius,
            density: self.density,
            fluid: self.fluid,
            outer: self.gap_ratio * self.radius,
            ..Body::default()
        }
    }

    /// The cylinder's own, per meter.
    pub fn mass(&self) -> f64 {
        self.cylinder().mass()
    }

    /// Its added mass, per meter.
    pub fn added(&self) -> f64 {
        self.cylinder().added_mass()
    }

    /// C_a = m_a/ρπR².
    pub fn coefficient(&self) -> f64 {
        self.cylinder().coefficient()
    }

    pub fn dry_hz(&self) -> f64 {
        (self.stiffness / self.mass()).sqrt() / TWO_PI
    }

    pub fn wet_hz(&self) -> f64 {
        (self.stiffness / (self.mass() + self.added())).sqrt() / TWO_PI
    }

    pub fn tank(&self) -> Tank {
        Tank::new(self.length, self.depth, self.breadth)
    }

    pub fn structure(&self) -> Structure {
        Structure {
            mass: self.structure_mass,
            frequency: self.structure_hz,
            zeta: self.structure_zeta,
        }
    }

    /// The tank as a damper (None: empty).
    pub fn damper(&self) -> Option<Damper> {
        (self.depth > 0.0).then(|| Damper::new(self.tank(), 1, self.screens))
    }

    pub fn structure_stiffness(&self) -> f64 {
        self.structure_mass * (TWO_PI * self.structure_hz).powi(2)
    }

    /// The odd modes' masses, circular frequencies and wavenumbers (empty when the tank is).
    pub fn slosh(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        if self.depth <= 0.0 {
            return (vec![], vec![], vec![]);
        }
        let tank = self.tank();
        let n = || (0..MODES).map(|i| 2 * i + 1);
        (
            n().map(|n| slosh_mass(&tank, n)).collect(),
            n().map(|n| slosh_omega(&tank, n)).collect(),
            n().map(|n| wavenumber(&tank, n)).collect(),
        )
    }

    /// The first sloshing mode's frequency.
    pub fn slosh_hz(&self) -> f64 {
        self.slosh().1.first().map_or(0.0, |w| w / TWO_PI)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Excitation {
    pub mode: Mode,
    pub force: f64, // N (per meter on the cylinder)
    pub freq_hz: f64,
}

impl Default for Excitation {
    fn default() -> Self {
        Self {
            mode: Mode::Free,
            force: 1.0,
            freq_hz: 1.5,
        }
    }
}

/// The body as M q̈ + C q̇ + K q = b f: its matrices, what each coordinate is, and the state space.
#[derive(Clone)]
pub struct System {
    pub m: Vec<f64>, // M's diagonal
    pub k: Mat,
    pub c: Mat,
    pub b: Vec<f64>,
    pub slosh: usize, // the coordinates' first sloshing mass (0 held; 1 on a structure; none for the cylinder)
    pub masses: Vec<f64>,
    pub omegas: Vec<f64>,
    pub waves: Vec<f64>, // their wavenumbers
}

impl System {
    pub fn n(&self) -> usize {
        self.m.len()
    }

    pub fn a(&self) -> Mat {
        let n = self.n();
        let mut a = Mat::zeros(2 * n, 2 * n);
        for i in 0..n {
            a.set(i, n + i, 1.0);
            let inv = 1.0 / self.m[i];
            for j in 0..n {
                a.set(n + i, j, -(inv * self.k.at(i, j)));
                a.set(n + i, n + j, -(inv * self.c.at(i, j)));
            }
        }
        a
    }

    pub fn bmat(&self) -> Mat {
        let n = self.n();
        let mut b = Mat::zeros(2 * n, 1);
        for i in 0..n {
            b.set(n + i, 0, self.b[i] / self.m[i]);
        }
        b
    }

    fn quad(&self, x: &Mat, v: &[f64]) -> f64 {
        let mut out = vec![0.0; v.len()];
        x.mul_add(v, &mut out);
        v.iter().zip(&out).map(|(a, b)| a * b).sum()
    }
}

/// The body's M, C, K (see the module).
pub fn system(p: &Params) -> System {
    if p.body == Kind::Cylinder {
        return System {
            m: vec![p.mass() + p.added()],
            k: Mat::from_rows(1, 1, vec![p.stiffness]),
            c: Mat::from_rows(1, 1, vec![p.damping]),
            b: vec![1.0],
            slosh: 1,
            masses: vec![],
            omegas: vec![],
            waves: vec![],
        };
    }
    let (m, w, k) = p.slosh();
    let springs: Vec<f64> = m.iter().zip(&w).map(|(m, w)| m * w * w).collect();
    let dampers: Vec<f64> = m.iter().zip(&w).map(|(m, w)| 2.0 * p.screens * m * w).collect();
    if p.body == Kind::TankHeld {
        let n = m.len();
        let diag = |v: &[f64]| {
            let mut x = Mat::zeros(n, n);
            v.iter().enumerate().for_each(|(i, v)| x.set(i, i, *v));
            x
        };
        return System {
            k: diag(&springs),
            c: diag(&dampers),
            b: vec![0.0; n],
            slosh: 0,
            m: m.clone(),
            masses: m,
            omegas: w,
            waves: k,
        };
    }
    let n = m.len() + 1;
    let rigid = if m.is_empty() {
        0.0
    } else {
        p.tank().liquid_mass() - np_sum(&m)
    };
    let mut diag = vec![p.structure_mass + rigid];
    diag.extend(&m);
    let (mut kk, mut cc) = (Mat::zeros(n, n), Mat::zeros(n, n));
    let ws = TWO_PI * p.structure_hz;
    kk.set(0, 0, p.structure_stiffness());
    cc.set(0, 0, 2.0 * p.structure_zeta * p.structure_mass * ws);
    for i in 0..m.len() {
        for (x, value) in [(&mut kk, springs[i]), (&mut cc, dampers[i])] {
            x.set(0, 0, x.at(0, 0) + value);
            x.set(0, i + 1, -value);
            x.set(i + 1, 0, -value);
            x.set(i + 1, i + 1, value);
        }
    }
    let mut b = vec![0.0; n];
    b[0] = 1.0;
    System {
        m: diag,
        k: kk,
        c: cc,
        b,
        slosh: 1,
        masses: m,
        omegas: w,
        waves: k,
    }
}

/// Each mode's height at the far wall, a_n = m_n k_n² r_n/2ρB, r_n its mass's displacement relative to the tank (q
/// one state's coordinates, or their rates).
pub fn wave_heights(p: &Params, s: &System, q: &[f64]) -> [f64; MODES] {
    let mut a = [0.0; MODES];
    let base = if s.slosh > 0 { q[0] } else { 0.0 };
    for (i, (m, k)) in s.masses.iter().zip(&s.waves).enumerate() {
        a[i] = (q[s.slosh + i] - base) * (m * (k * k) / (2.0 * WATER * p.breadth));
    }
    a
}

/// The water's surface across the tank, η(x) = −Σ a_n cos k_n x (x from the near wall), from the modes' heights at
/// the far wall.
pub fn surface(p: &Params, heights: &[f64; MODES], points: usize) -> (Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = (0..points).map(|i| p.length * i as f64 / (points - 1) as f64).collect();
    if p.depth <= 0.0 {
        return (x, vec![0.0; points]);
    }
    let tank = p.tank();
    let k: Vec<f64> = (0..MODES).map(|i| wavenumber(&tank, 2 * i + 1)).collect();
    let eta = x
        .iter()
        .map(|xi| -k.iter().zip(heights).map(|(k, a)| (xi * k).cos() * a).sum::<f64>())
        .collect();
    (x, eta)
}

/// A free ring's strongest mode: its natural frequency |s|/2π and damping ratio.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ring {
    pub natural_hz: f64,
    pub zeta: f64,
}

/// What a point depends on: the body's own settings (the drive's for a dwell).
#[derive(Clone, Debug, PartialEq)]
pub struct Key(pub Kind, pub Vec<f64>);

/// The cylinder's ring: its added mass per meter and C_a against R_o/R (∞: open), in its fluid.
#[derive(Clone, Debug, PartialEq)]
pub struct AddedPoint {
    pub gap_ratio: f64,
    pub fluid: f64,
    pub density: f64, // the cylinder's
    pub dry_hz: f64,  // its spring's, in vacuum
    pub natural_hz: f64,
    pub added: f64,
    pub coefficient: f64,
    pub key: Key,
}

impl AddedPoint {
    /// ρ_s/ρ_f.
    pub fn density_ratio(&self) -> f64 {
        self.density / self.fluid
    }

    /// The ring's frequency over the dry one.
    pub fn frequency_ratio(&self) -> f64 {
        self.natural_hz / self.dry_hz
    }
}

/// The held tank's ring: the slosh frequency at its depth over its length.
#[derive(Clone, Debug, PartialEq)]
pub struct SloshPoint {
    pub depth: f64,
    pub length: f64,
    pub natural_hz: f64,
    pub key: Key,
}

impl SloshPoint {
    pub fn ratio(&self) -> f64 {
        self.depth / self.length
    }
}

/// The structure, driven at f, once steady: its swing over F/k_s.
#[derive(Clone, Debug, PartialEq)]
pub struct DwellPoint {
    pub freq_hz: f64,
    pub ratio: f64,
    pub key: Key,
}

/// The energy books (J): the drive's work, the dampers', each live change's own term, and the hand's.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Books {
    pub work: f64,
    pub dissipated: f64,
    pub spring_work: f64,
    pub capture_loss: f64,
    pub carried_off: f64,
    pub refill: f64,
    pub released: f64,
}

/// The FOH update over one step: z₁ = Φ z₀ + Γ₀ u₀ + Γ₁ u₁.
#[derive(Clone)]
struct Foh {
    h: f64,
    phi: Mat,
    g0: Mat,
    g1: Mat,
}

const MARK_GAP: f64 = 0.25;

/// The cylinder, or the tank, stepped as it runs (see the module).
#[derive(Clone)]
pub struct LiveFluid {
    pub params: Params,
    pub excitation: Excitation,
    pub edits: Vec<f64>,
    pub changed_at: f64,
    pub record: Record<N_COLUMNS>,
    pub clock: StepClock,
    pub t: f64,
    pub system: System,
    pub z: Vec<f64>,
    pub phase: f64, // the drive's, unwrapped
    pub held: Option<(Hold, f64)>,
    pub books: Books,
    last_terms: f64, // a live change's named terms, the rest booked as `refill`
    steps: Option<Foh>,
}

impl Default for LiveFluid {
    fn default() -> Self {
        Self::new(Params::default(), Excitation::default(), CAPACITY)
    }
}

impl LiveFluid {
    pub fn new(params: Params, excitation: Excitation, capacity: usize) -> Self {
        let system = system(&params);
        let mut live = Self {
            params,
            excitation,
            edits: Vec::new(),
            changed_at: 0.0,
            record: Record::new(capacity),
            clock: StepClock::default(),
            t: 0.0,
            z: vec![0.0; 2 * system.n()],
            system,
            phase: 0.0,
            held: None,
            books: Books::default(),
            last_terms: 0.0,
            steps: None,
        };
        live.reset();
        live
    }

    // ------------------------------------------------------------- the state

    /// Back to t = 0, at rest, its books cleared.
    pub fn reset(&mut self) {
        self.t = 0.0;
        self.system = system(&self.params);
        self.z = vec![0.0; 2 * self.system.n()];
        self.phase = 0.0;
        self.held = None;
        self.books = Books::default();
        self.last_terms = 0.0;
        self.record.clear();
        self.changed_at = 0.0;
        self.edits.clear();
        self.clock = StepClock::default();
        self.steps = None;
    }

    pub fn q(&self) -> &[f64] {
        &self.z[..self.system.n()]
    }

    pub fn qdot(&self) -> &[f64] {
        &self.z[self.system.n()..]
    }

    /// The body's displacement: the cylinder's or the structure's; the far wall's height for a held tank.
    pub fn x(&self) -> f64 {
        if self.params.body == Kind::TankHeld {
            self.wall()
        } else {
            self.q()[0]
        }
    }

    pub fn v(&self) -> f64 {
        if self.params.body == Kind::TankHeld {
            wave_heights(&self.params, &self.system, self.qdot()).iter().sum()
        } else {
            self.qdot()[0]
        }
    }

    /// Each mode's height at the far wall now.
    pub fn heights(&self) -> [f64; MODES] {
        wave_heights(&self.params, &self.system, self.q())
    }

    pub fn wall(&self) -> f64 {
        self.heights().iter().sum()
    }

    fn driven(&self) -> bool {
        self.excitation.mode == Mode::Drive && self.params.body != Kind::TankHeld
    }

    pub fn force_now(&self) -> f64 {
        if self.driven() {
            self.excitation.force * self.phase.cos()
        } else {
            0.0
        }
    }

    /// Kinetic and potential energy (J) in state z.
    pub fn stored_in(&self, z: &[f64]) -> (f64, f64) {
        let (n, s) = (self.system.n(), &self.system);
        let (q, qd) = (&z[..n], &z[n..]);
        let kinetic = 0.5 * qd.iter().zip(&s.m).map(|(v, m)| v * m * v).sum::<f64>();
        (kinetic, 0.5 * s.quad(&s.k, q))
    }

    pub fn stored(&self) -> (f64, f64) {
        self.stored_in(&self.z)
    }

    fn energy(&self) -> f64 {
        let (k, p) = self.stored();
        k + p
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

    /// A live change (see the module); a new body starts again at rest.
    pub fn set_params(&mut self, p: Params) {
        if p == self.params {
            return;
        }
        if p.body != self.params.body {
            self.params = p;
            self.reset();
            return;
        }
        let (old, before) = (self.params, self.energy());
        let new = system(&p);
        let z = self.carried(&old, &p, &new);
        self.params = p;
        self.system = new;
        self.z = z;
        self.steps = None;
        if self.held.is_some() {
            self.hold_state();
        }
        self.books.refill += self.energy() - before - self.last_terms;
        self.mark_change();
    }

    /// A moving mass M0 → M1 at speed v: captured at rest (momentum kept) or a piece dropped at its speed, booked;
    /// the speed after and the term.
    fn capture(&mut self, m0: f64, m1: f64, v: f64) -> (f64, f64) {
        if m1 > m0 {
            let v1 = v * m0 / m1;
            let loss = 0.5 * m0 * v * v - 0.5 * m1 * v1 * v1;
            self.books.capture_loss += loss;
            (v1, -loss)
        } else if m1 < m0 {
            let off = 0.5 * (m0 - m1) * v * v;
            self.books.carried_off += off;
            (v, -off)
        } else {
            (v, 0.0)
        }
    }

    /// The state on the new system, its terms booked (`last_terms`, their sum).
    fn carried(&mut self, old: &Params, p: &Params, new: &System) -> Vec<f64> {
        let n = self.system.n();
        let (q, qd) = (self.z[..n].to_vec(), self.z[n..].to_vec());
        let mut terms = 0.0;
        if p.body == Kind::Cylinder {
            let (m0, m1) = (self.system.m[0], new.m[0]);
            let spring = 0.5 * (p.stiffness - old.stiffness) * q[0] * q[0];
            self.books.spring_work += spring;
            terms += spring;
            let (v1, term) = self.capture(m0, m1, qd[0]);
            terms += term;
            self.last_terms = terms;
            return vec![q[0], v1];
        }
        // a tank: the structure's coordinate as the cylinder's; the sloshing kept by its wave heights
        let nn = new.n();
        let (mut q1, mut qd1) = (vec![0.0; nn], vec![0.0; nn]);
        if p.body == Kind::TankOn {
            q1[0] = q[0];
            let spring = 0.5 * (p.structure_stiffness() - old.structure_stiffness()) * q[0] * q[0];
            self.books.spring_work += spring;
            terms += spring;
            let (v1, term) = self.capture(self.system.m[0], new.m[0], qd[0]);
            qd1[0] = v1;
            terms += term;
        }
        if !new.masses.is_empty() {
            let a = wave_heights(old, &self.system, &q);
            let ad = wave_heights(old, &self.system, &qd);
            let (base, based) = if new.slosh > 0 { (q1[0], qd1[0]) } else { (0.0, 0.0) };
            for i in 0..new.masses.len() {
                let per = new.masses[i] * (new.waves[i] * new.waves[i]) / (2.0 * WATER * p.breadth);
                q1[new.slosh + i] = base + a[i] / per;
                qd1[new.slosh + i] = based + ad[i] / per;
            }
        }
        self.last_terms = terms;
        q1.extend(qd1);
        q1
    }

    /// Free or driven, its force and frequency: the phase runs on.
    pub fn set_excitation(&mut self, e: Excitation) {
        if e == self.excitation {
            return;
        }
        self.excitation = e;
        self.mark_change();
    }

    /// A hand holds the body at x, or the surface at the far wall at η, all at rest; the clock stops.
    pub fn hold(&mut self, what: Hold, value: f64) {
        let before = self.energy();
        self.held = Some((what, value));
        self.hold_state();
        self.books.released += self.energy() - before;
    }

    fn hold_state(&mut self) {
        let (what, value) = self.held.expect("only while held");
        let (s, n) = (&self.system, self.system.n());
        let mut q = vec![0.0; n];
        if what == Hold::Body && self.params.body != Kind::TankHeld {
            q.fill(value); // the structure at x, its sloshing masses settled with it (the cylinder: q[0])
        } else if what == Hold::Surface && !s.masses.is_empty() {
            let base = if s.slosh > 0 { self.z[0] } else { 0.0 };
            q.fill(base);
            let per = s.masses[0] * (s.waves[0] * s.waves[0]) / (2.0 * WATER * self.params.breadth);
            q[s.slosh] = base + value / per;
        }
        q.extend(vec![0.0; n]);
        self.z = q;
    }

    pub fn let_go(&mut self) {
        if self.held.is_none() {
            return;
        }
        self.held = None;
        self.mark_change();
    }

    // ------------------------------------------------------------- stepping

    /// STEPS_PER_PERIOD a period of the fastest mode or the drive, at most MAX_STEP, rounded down to a power of two.
    pub fn step_size(&self) -> f64 {
        let a = self.system.a();
        let n = a.rows;
        let m = faer::Mat::<f64>::from_fn(n, n, |i, j| a.at(i, j));
        let lam = m.eigenvalues().expect("the body's eigenvalues");
        let fastest = lam.iter().map(|l| l.norm()).fold(0.0, f64::max) / TWO_PI;
        let drive = if self.excitation.mode == Mode::Drive {
            self.excitation.freq_hz
        } else {
            0.0
        };
        let h = MAX_STEP.min(1.0 / (STEPS_PER_PERIOD * fastest.max(drive)).max(1e-9));
        2f64.powf(h.log2().floor())
    }

    fn stepper(&mut self, h: f64) -> Foh {
        if self.steps.as_ref().is_none_or(|s| s.h != h) {
            let (phi, g1, g2) = expm_foh(&self.system.a(), &self.system.bmat(), h);
            self.steps = Some(Foh {
                h,
                phi,
                g0: g1.combine(1.0, &g2, -1.0),
                g1: g2,
            });
        }
        self.steps.clone().expect("just made")
    }

    /// Step on by about `duration` s (nothing while held): the number of samples recorded.
    pub fn advance(&mut self, duration: f64) -> usize {
        if self.held.is_some() {
            return 0;
        }
        let h = self.step_size();
        let steps = self.clock.steps(duration, h, MAX_STEPS);
        if steps == 0 {
            return 0;
        }
        let (f0, z0) = (self.force_now(), self.z.clone());
        let foh = self.stepper(h);
        // the drive's phase at each step (`SineDrive.run`: the start plus 2πh times the running sum of f)
        let (phase0, freq) = (self.phase, self.excitation.freq_hz);
        let mut acc = 0.0;
        let phases: Vec<f64> = (0..steps)
            .map(|_| {
                acc += freq;
                phase0 + TWO_PI * h * acc
            })
            .collect();
        self.phase = phases[steps - 1];
        let (driven, force) = (self.driven(), self.excitation.force);
        let f: Vec<f64> = phases
            .iter()
            .map(|p| if driven { force * p.cos() } else { 0.0 })
            .collect();
        let (s, p) = (self.system.clone(), self.params);
        let nq = s.n();
        let ns = 2 * nq;
        let mut z = z0.clone();
        let mut next = vec![0.0; ns];
        let mut u_prev = [f0];
        let power = |qd: &[f64], f: f64| -> (f64, f64) {
            let into: f64 = qd.iter().zip(&s.b).map(|(v, b)| v * b).sum::<f64>();
            (f * into, s.quad(&s.c, qd))
        };
        let (mut p_in, mut p_out) = power(&z0[nq..], f0);
        let (mut run_in, mut run_out) = (0.0, 0.0);
        let (work0, dissipated0) = (self.books.work, self.books.dissipated);
        for (i, fi) in f.iter().enumerate() {
            next.fill(0.0);
            foh.phi.mul_add(&z, &mut next);
            foh.g0.mul_add(&u_prev, &mut next);
            foh.g1.mul_add(&[*fi], &mut next);
            std::mem::swap(&mut z, &mut next);
            u_prev = [*fi];
            let (q, qd) = (&z[..nq], &z[nq..]);
            // the books, by the trapezoid from the state before
            let (pi, po) = power(qd, *fi);
            run_in += 0.5 * h * (pi + p_in);
            run_out += 0.5 * h * (po + p_out);
            (p_in, p_out) = (pi, po);
            let work = work0 + run_in;
            let dissipated = dissipated0 + run_out;
            let kinetic = 0.5 * qd.iter().zip(&s.m).map(|(v, m)| v * m * v).sum::<f64>();
            let potential = 0.5 * s.quad(&s.k, q);
            let heights = wave_heights(&p, &s, q);
            let wall: f64 = heights.iter().sum();
            let (x, v, fluid) = match p.body {
                Kind::Cylinder => {
                    let accel = (fi - p.stiffness * q[0] - p.damping * qd[0]) / s.m[0];
                    (q[0], qd[0], -p.added() * accel)
                }
                Kind::TankOn => (q[0], qd[0], walls(&p, &s, q, qd)),
                Kind::TankHeld => (wall, wave_heights(&p, &s, qd).iter().sum(), walls(&p, &s, q, qd)),
            };
            let b = &self.books;
            let row = [
                x,
                v,
                *fi,
                fluid,
                wall,
                heights[0],
                heights[1],
                heights[2],
                kinetic,
                potential,
                work,
                dissipated,
                b.spring_work,
                b.capture_loss,
                b.carried_off,
                b.refill,
                b.released,
                phases[i],
            ];
            self.record.push(self.t + h * (i + 1) as f64, row);
        }
        self.books.work = work0 + run_in;
        self.books.dissipated = dissipated0 + run_out;
        self.t += h * steps as f64;
        self.z = z;
        steps
    }

    /// The sloshing masses' pull on the tank now (N, + along x).
    pub fn walls_now(&self) -> f64 {
        walls(&self.params, &self.system, self.q(), self.qdot())
    }
}

/// The sloshing masses' pull on the tank (N, + along x) in a state.
fn walls(p: &Params, s: &System, q: &[f64], qd: &[f64]) -> f64 {
    if s.masses.is_empty() {
        return 0.0;
    }
    let (base, based) = if s.slosh > 0 { (q[0], qd[0]) } else { (0.0, 0.0) };
    let mut r_springs = 0.0;
    let mut rd_dampers = 0.0;
    for (i, (m, w)) in s.masses.iter().zip(&s.omegas).enumerate() {
        r_springs += (q[s.slosh + i] - base) * (m * (w * w));
        rd_dampers += (qd[s.slosh + i] - based) * (2.0 * p.screens * m * w);
    }
    r_springs + rd_dampers
}

// ------------------------------------------------------------------ what's measured

/// What a point depends on: the body's own settings.
pub fn key(live: &LiveFluid) -> Key {
    let p = &live.params;
    let values = match p.body {
        Kind::Cylinder => vec![p.radius, p.density, p.stiffness, p.damping],
        Kind::TankHeld => vec![p.breadth, p.screens],
        Kind::TankOn => vec![
            p.length,
            p.depth,
            p.breadth,
            p.screens,
            p.structure_mass,
            p.structure_hz,
            p.structure_zeta,
        ],
    };
    Key(p.body, values)
}

/// The free ring since the last change: its strongest mode, or None (driven, held, or under four periods).
pub fn ring(live: &LiveFluid) -> Option<Ring> {
    if live.held.is_some() || live.driven() {
        return None;
    }
    let from = live.since_change();
    let r = &live.record;
    let x: Vec<f64> = r.rows.range(from..).map(|row| row[0]).collect();
    if x.len() < 16 || x.iter().all(|v| *v == 0.0) {
        return None;
    }
    let crossings = x
        .windows(2)
        .filter(|w| w[0].is_sign_negative() != w[1].is_sign_negative())
        .count();
    if crossings < RING_CROSSINGS {
        return None;
    }
    let every = (x.len() / RING_POINTS).max(1);
    let xs: Vec<c64> = x.iter().step_by(every).map(|v| c64::new(*v, 0.0)).collect();
    let dt = if x.len() > every {
        r.t[from + every] - r.t[from]
    } else {
        1.0
    };
    let (poles, amps) = pencil_poles(&xs, dt).ok()?;
    let s = poles
        .iter()
        .zip(&amps)
        .filter(|(p, _)| p.im > 0.0)
        .max_by(|a, b| a.1.total_cmp(b.1))?
        .0;
    let wn = s.norm();
    Some(Ring {
        natural_hz: wn / TWO_PI,
        zeta: -s.re / wn,
    })
}

/// The cylinder's ring as its added mass, or None.
pub fn added_point(live: &LiveFluid) -> Option<AddedPoint> {
    let p = &live.params;
    if p.body != Kind::Cylinder {
        return None;
    }
    let r = ring(live)?;
    let added = p.stiffness / (TWO_PI * r.natural_hz).powi(2) - p.mass();
    Some(AddedPoint {
        gap_ratio: p.gap_ratio,
        fluid: p.fluid,
        density: p.density,
        dry_hz: p.dry_hz(),
        natural_hz: r.natural_hz,
        added,
        coefficient: added / (p.fluid * PI * p.radius * p.radius),
        key: key(live),
    })
}

/// The held tank's ring as its slosh frequency, or None.
pub fn slosh_point(live: &LiveFluid) -> Option<SloshPoint> {
    let p = &live.params;
    if p.body != Kind::TankHeld || p.depth <= 0.0 {
        return None;
    }
    let r = ring(live)?;
    Some(SloshPoint {
        depth: p.depth,
        length: p.length,
        natural_hz: r.natural_hz,
        key: key(live),
    })
}

/// The structure, driven and steady, or None.
pub fn dwell(live: &LiveFluid) -> Option<DwellPoint> {
    let (p, e) = (&live.params, &live.excitation);
    if p.body != Kind::TankOn || e.mode != Mode::Drive || e.force == 0.0 || live.held.is_some() {
        return None;
    }
    let from = live.since_change();
    let rows: Vec<&[f64; N_COLUMNS]> = live.record.rows.range(from..).collect();
    if rows.len() < 2 {
        return None;
    }
    let ph = N_COLUMNS - 1;
    let (first, end) = (rows[0][ph], rows[rows.len() - 1][ph]);
    if end - first < 2.0 * PERIODS * TWO_PI {
        return None;
    }
    let (mut now_p, mut now_x, mut before_p, mut before_x) = (vec![], vec![], vec![], vec![]);
    for r in &rows {
        if r[ph] > end - PERIODS * TWO_PI {
            now_p.push(r[ph]);
            now_x.push(r[0]);
        } else if r[ph] > end - 2.0 * PERIODS * TWO_PI {
            before_p.push(r[ph]);
            before_x.push(r[0]);
        }
    }
    let (x_now, rest) = phasor_on(&now_p, &now_x);
    let (x_before, _) = phasor_on(&before_p, &before_x);
    let a_now = x_now.norm();
    if a_now == 0.0 || (x_now - x_before).norm() > TOLERANCE * a_now || rest > CLEAN * a_now {
        return None; // not yet steady, or the structure's own ring not yet died away
    }
    Some(DwellPoint {
        freq_hz: e.freq_hz,
        ratio: a_now * p.structure_stiffness() / e.force,
        key: key(live),
    })
}

// ------------------------------------------------------------------ the free body

/// The forces on the cylinder, or on the structure with its tank, or on the held tank, now (each row kept, at zero
/// when it doesn't act); held, the hand's holds it still.
pub fn free_body(live: &LiveFluid, scale: Option<&mut ArrowScale>) -> FreeBody {
    let (p, x, v) = (&live.params, live.x(), live.v());
    let (mut arrows, symbol) = match p.body {
        Kind::Cylinder => {
            let f = live.force_now();
            let (spring, damper) = (-p.stiffness * x, -p.damping * v);
            let accel = if live.held.is_some() {
                0.0
            } else {
                (f + spring + damper) / (p.mass() + p.added())
            };
            (
                vec![
                    arrow("spring", "kx", spring, "energy.potential", None),
                    arrow("damper", "cẋ", damper, "energy.dissipated", None),
                    arrow(
                        "fluid",
                        "m<sub>a</sub>ẍ",
                        -p.added() * accel,
                        "energy.added",
                        Some("fluid"),
                    ),
                    arrow("drive", "f", f, "force", None),
                ],
                "mẍ",
            )
        }
        Kind::TankOn => {
            let ks = p.structure_stiffness();
            let cs = 2.0 * p.structure_zeta * p.structure_mass * TWO_PI * p.structure_hz;
            (
                vec![
                    arrow("spring", "k<sub>s</sub>x", -ks * x, "energy.potential", Some("spring")),
                    arrow("damper", "c<sub>s</sub>ẋ", -cs * v, "energy.dissipated", Some("damper")),
                    arrow("water", "sloshing", live.walls_now(), "energy.added", None),
                    arrow("drive", "f", live.force_now(), "force", None),
                ],
                "(M + m₀)ẍ",
            )
        }
        Kind::TankHeld => {
            let water = live.walls_now();
            (
                vec![
                    arrow("water", "sloshing", water, "energy.added", None),
                    arrow("hold", "holding it", -water, "muted", None),
                ],
                "net",
            )
        }
    };
    if live.held.is_some() && p.body != Kind::TankHeld {
        let hand = -fsum(arrows.iter().map(|a| a.value));
        arrows.push(arrow("hand", "hand", hand, "muted", None));
    }
    let net = arrow("net", symbol, fsum(arrows.iter().map(|a| a.value)), "strong", None);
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

// ------------------------------------------------------------------ the books

/// The energy balance over the record and the ledger at its end, or None if empty.
pub fn energy_view(t: &[f64], rows: &[[f64; N_COLUMNS]]) -> Option<EnergyView> {
    let end = rows.last()?;
    let c = col;
    let stored: Vec<f64> = rows.iter().map(|r| r[c("kinetic")] + r[c("potential")]).collect();
    let put_in = rows.iter().map(|r| r[c("work")] + r[c("released")]).collect();
    let taken_out = rows.iter().map(|r| r[c("dissipated")]).collect();
    let changes = rows
        .iter()
        .map(|r| r[c("spring_work")] - r[c("capture_loss")] - r[c("carried_off")] + r[c("refill")])
        .collect();
    let ledger = vec![
        EnergyRow::new("Put in by the drive", end[c("work")], "force"),
        EnergyRow::new("Put in by your hand", end[c("released")], "muted"),
        EnergyRow::new("Changing the spring", end[c("spring_work")], "energy.potential"),
        EnergyRow::new("Lost capturing mass", -end[c("capture_loss")], "energy.added"),
        EnergyRow::new("Carried off by mass", -end[c("carried_off")], "energy.added"),
        EnergyRow::new("Refilling the tank", end[c("refill")], "energy.added"),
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
        "what was put in, less what was taken out, with the changes' own terms",
    ))
}

// The trials' plain form (`plain`).
crate::plain_by_name!(Kind, Kind::from_text);
crate::plain_by_name!(Mode, Mode::from_text);
