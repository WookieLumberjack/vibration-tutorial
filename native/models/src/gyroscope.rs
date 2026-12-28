//! A spinning top with its tip held in a cup, mirroring `core/gyroscope.py` (the Gyroscope page's): the `Top` (a
//! disk, a square plate or a rectangular plate on a light stem) and its moments about the tip; Lagrange's closed
//! forms (`steady_precession`, `least_spin`, `effective_potential`, `turning_points`, and a let-go `Motion`'s
//! momenta, cubic, turning points, nutation period, mean precession and path); and `TopSimulator`, the whole body
//! stepped as a unit quaternion and L in space, Strang-split into gravity's (and the hand's) half steps and the free
//! top's exact whole step, so it is symplectic and both momenta are kept to round-off.
//!
//! The test references (`euler_reference`, `body_reference`), the frames' components and `FreeSpin` stay Python:
//! only its tests use them. Checked against `tests/golden/gyroscope.json`.

use std::f64::consts::{FRAC_PI_4, PI};

use crate::numeric::{cubic_roots, ellipk, leggauss};
use crate::stepping::StepClock;

pub const G: f64 = 9.81;
pub const RPM: f64 = 2.0 * PI / 60.0; // rad/s per rpm
pub const PER_PERIOD: usize = 200; // steps per period of the fastest motion the steps sample
pub const MAX_STEP: f64 = 0.01; // s
pub const MAX_STEPS_PER_ADVANCE: usize = 200_000;
pub const STEADY: f64 = 1e-9; // turning points closer than this (in cos θ) are steady precession
const NODES: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Disc,
    Square,
    Rectangle,
}

crate::plain_by_name!(Shape, [Shape::Disc, Shape::Square, Shape::Rectangle]);

pub const SHAPES: [Shape; 3] = [Shape::Disc, Shape::Square, Shape::Rectangle];

impl Shape {
    pub fn name(self) -> &'static str {
        match self {
            Shape::Disc => "Disk",
            Shape::Square => "Square plate",
            Shape::Rectangle => "Rectangular plate",
        }
    }
}

/// A disk (or a square or rectangular plate) on a light stem, its tip held at the origin. A rectangle's side
/// `radius` lies along its mark (the body's x axis) and `breadth` across it (y).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Top {
    pub mass: f64,    // kg
    pub radius: f64,  // m: the disk's radius r, or the square's side s, or the rectangle's a
    pub height: f64,  // m, from the tip to the plate's center (l)
    pub gravity: f64, // m/s²
    pub shape: Shape,
    pub breadth: f64, // m: a rectangle's other side b
}

impl Default for Top {
    fn default() -> Self {
        Self {
            mass: 0.5,
            radius: 0.04,
            height: 0.03,
            gravity: G,
            shape: Shape::Disc,
            breadth: 0.02,
        }
    }
}

impl Top {
    /// I₁ = I₂: everything but a rectangle with unequal sides.
    pub fn symmetric(&self) -> bool {
        self.shape != Shape::Rectangle || self.breadth == self.radius
    }

    /// I₃, about the axis: mr²/2, ms²/6, or m(a² + b²)/12.
    pub fn polar(&self) -> f64 {
        match self.shape {
            Shape::Rectangle => self.mass * (self.radius * self.radius + self.breadth * self.breadth) / 12.0,
            Shape::Disc => self.mass * (self.radius * self.radius) / 2.0,
            Shape::Square => self.mass * (self.radius * self.radius) / 6.0,
        }
    }

    /// The plate's moment about the body's x axis through its center: I₃/2 for a disk or a square, mb²/12 for a
    /// rectangle.
    pub fn plate(&self) -> f64 {
        if self.shape == Shape::Rectangle {
            return self.mass * (self.breadth * self.breadth) / 12.0;
        }
        0.5 * self.polar()
    }

    /// I₁, about the body's x axis through the tip (parallel axes).
    pub fn transverse(&self) -> f64 {
        self.plate() + self.mass * (self.height * self.height)
    }

    /// I₂, about the body's y axis through the tip: I₁ but for a rectangle, m(a²/12 + l²).
    pub fn second(&self) -> f64 {
        if self.shape == Shape::Rectangle {
            return self.mass * (self.radius * self.radius / 12.0 + self.height * self.height);
        }
        self.transverse()
    }

    /// (I₁, I₂, I₃) about the tip, the principal moments.
    pub fn moments(&self) -> [f64; 3] {
        [self.transverse(), self.second(), self.polar()]
    }

    /// How far the plate reaches from its axis: r, a square's corner s/√2, or a rectangle's √(a² + b²)/2.
    pub fn corner(&self) -> f64 {
        match self.shape {
            Shape::Rectangle => 0.5 * self.radius.hypot(self.breadth),
            Shape::Disc => self.radius,
            Shape::Square => self.radius / 2f64.sqrt(),
        }
    }

    /// mgl: gravity's moment on the top lying flat.
    pub fn weight_moment(&self) -> f64 {
        self.mass * self.gravity * self.height
    }

    /// The least spin (rad/s) that keeps the top upright: I₃ω₃ = 2√(I₁ mgl).
    pub fn sleeping_spin(&self) -> f64 {
        2.0 * (self.transverse() * self.weight_moment()).sqrt() / self.polar()
    }
}

/// The slow and the fast steady precession rates (rad/s) at tilt θ: the roots of I₁ cos θ φ'² − I₃ω₃ φ' + mgl = 0,
/// the smaller in size first. NaN where there are none; the fast one is NaN lying flat.
pub fn steady_precession(top: &Top, spin: f64, tilt: f64) -> (f64, f64) {
    let a2 = top.transverse() * tilt.cos();
    let p = top.polar() * spin;
    let w = top.weight_moment();
    if a2.abs() < 1e-12 * top.transverse() {
        return (if p != 0.0 { w / p } else { f64::NAN }, f64::NAN);
    }
    let disc = p * p - 4.0 * a2 * w;
    if disc < -1e-12 * p * p {
        return (f64::NAN, f64::NAN);
    }
    let root = disc.max(0.0).sqrt();
    let (one, two) = ((p - root.copysign(p)) / (2.0 * a2), (p + root.copysign(p)) / (2.0 * a2));
    if one.abs() <= two.abs() { (one, two) } else { (two, one) }
}

/// The least spin (rad/s) at which the top can precess steadily at tilt θ: I₃ω₃ = 2√(I₁ mgl cos θ); below the
/// horizontal any spin will do.
pub fn least_spin(top: &Top, tilt: f64) -> f64 {
    let c = tilt.cos();
    if c > 1e-12 {
        2.0 * (top.transverse() * top.weight_moment() * c).sqrt() / top.polar()
    } else {
        0.0
    }
}

/// U(θ) = (p_φ − p_ψ cos θ)²/2I₁ sin²θ + mgl cos θ (J), with any momenta.
pub fn effective_potential(top: &Top, p_psi: f64, p_phi: f64, theta: &[f64]) -> Vec<f64> {
    theta
        .iter()
        .map(|th| {
            let (s, c) = th.sin_cos();
            (p_phi - p_psi * c).powi(2) / (2.0 * top.transverse() * s * s) + top.weight_moment() * c
        })
        .collect()
}

/// The tilts (rad, uppermost first) the axis nods between with momenta p_ψ, p_φ and energy E′: f(u)'s roots in
/// [−1, 1], taken as `np.roots` gives them. NaN: none.
pub fn turning_points(top: &Top, p_psi: f64, p_phi: f64, energy: f64) -> (f64, f64) {
    let i1 = top.transverse();
    let (a, b, alpha, beta) = (
        p_psi / i1,
        p_phi / i1,
        2.0 * energy / i1,
        2.0 * top.weight_moment() / i1,
    );
    let roots = cubic_roots(beta, -(alpha + a * a), 2.0 * a * b - beta, alpha - b * b);
    let scale = roots.iter().fold(1.0f64, |m, (re, im)| m.max(re.hypot(*im)));
    let mut real: Vec<f64> = roots
        .iter()
        .filter(|(_, im)| im.abs() <= 1e-6 * scale)
        .map(|(re, _)| *re)
        .collect();
    real.sort_by(f64::total_cmp);
    let inside: Vec<f64> = real
        .into_iter()
        .filter(|u| (-1.0 - 1e-9..=1.0 + 1e-9).contains(u))
        .collect();
    if inside.len() < 2 {
        return (f64::NAN, f64::NAN);
    }
    let (u1, u2) = (
        inside[inside.len() - 2].clamp(-1.0, 1.0),
        inside[inside.len() - 1].clamp(-1.0, 1.0),
    );
    (u2.acos(), u1.acos())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Launch {
    Rest,
    Slow,
    Fast,
    Set,
}

crate::plain_by_name!(Launch, [Launch::Rest, Launch::Slow, Launch::Fast, Launch::Set]);

pub const LAUNCHES: [Launch; 4] = [Launch::Rest, Launch::Slow, Launch::Fast, Launch::Set];

impl Launch {
    pub fn name(self) -> &'static str {
        match self {
            Launch::Rest => "At rest (φ' = 0)",
            Launch::Slow => "Slow steady precession",
            Launch::Fast => "Fast steady precession",
            Launch::Set => "Set φ' below",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    Steady,
    Waves,
    Cusps,
    Loops,
}

impl Path {
    pub fn name(self) -> &'static str {
        match self {
            Path::Steady => "a circle: steady precession",
            Path::Waves => "waves: it precesses one way all the time",
            Path::Cusps => "cusps: it stops at the top of each nod",
            Path::Loops => "loops: it runs backward at one turning point",
        }
    }
}

/// The top let go at tilt θ₀ (rad) with spin ω₃ (rad/s) about its axis and precession rate φ'₀ (rad/s), its tilt
/// not changing, so θ₀ is one of the turning points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Motion {
    pub top: Top,
    pub spin: f64,
    pub tilt: f64,
    pub precession: f64,
}

impl Motion {
    pub fn new(top: Top, spin: f64, tilt: f64, precession: f64) -> Self {
        Self {
            top,
            spin,
            tilt,
            precession,
        }
    }

    /// Let go as `launch` says: at rest, at either steady rate (at rest where there's none), or at `rate`.
    pub fn launched(top: Top, spin: f64, tilt: f64, launch: Launch, rate: f64) -> Self {
        match launch {
            Launch::Set => Self::new(top, spin, tilt, rate),
            Launch::Rest => Self::new(top, spin, tilt, 0.0),
            _ => {
                let (slow, fast) = steady_precession(&top, spin, tilt);
                let chosen = if launch == Launch::Slow { slow } else { fast };
                Self::new(top, spin, tilt, if chosen.is_finite() { chosen } else { 0.0 })
            }
        }
    }

    /// p_ψ = I₃ω₃.
    pub fn spin_momentum(&self) -> f64 {
        self.top.polar() * self.spin
    }

    /// p_φ = I₁φ' sin²θ + I₃ω₃ cos θ (I₂ for a rectangle).
    pub fn vertical_momentum(&self) -> f64 {
        let (s, c) = self.tilt.sin_cos();
        self.top.second() * self.precession * s * s + self.spin_momentum() * c
    }

    /// E' (J): the energy less the spin's ½I₃ω₃².
    pub fn energy(&self) -> f64 {
        let s = self.tilt.sin();
        0.5 * self.top.second() * (self.precession * s).powi(2) + self.top.weight_moment() * self.tilt.cos()
    }

    pub fn total_energy(&self) -> f64 {
        self.energy() + 0.5 * self.top.polar() * (self.spin * self.spin)
    }

    /// L (space axes, z up) at the start: I₁φ' ẑ + (I₃ω₃ − I₁φ' cos θ) e₃, the axis leaning toward −y.
    pub fn angular_momentum(&self) -> [f64; 3] {
        let (s, c) = self.tilt.sin_cos();
        let (i1, p) = (self.top.second(), self.precession);
        let along = self.spin_momentum() - i1 * p * c;
        [0.0, -along * s, i1 * p + along * c]
    }

    fn abab(&self) -> (f64, f64, f64, f64) {
        let i1 = self.top.transverse();
        (
            self.spin_momentum() / i1,
            self.vertical_momentum() / i1,
            2.0 * self.energy() / i1,
            2.0 * self.top.weight_moment() / i1,
        )
    }

    /// f(u)'s coefficients, highest first: u'² = f(u) = (α − βu)(1 − u²) − (b − au)².
    pub fn cubic(&self) -> [f64; 4] {
        let (a, b, alpha, beta) = self.abab();
        [beta, -alpha - a * a, -beta + 2.0 * a * b, alpha - b * b]
    }

    pub fn f(&self, u: f64) -> f64 {
        let [c3, c2, c1, c0] = self.cubic();
        ((c3 * u + c2) * u + c1) * u + c0
    }

    /// f's roots, smallest first: the turning points u₁ ≤ u₂ (cos θ) and the third (inf without gravity), cos θ₀
    /// divided out and the quadratic left solved exactly.
    pub fn roots(&self) -> (f64, f64, f64) {
        let [c3, c2, c1, _] = self.cubic();
        let u0 = self.tilt.cos();
        let (q2, q1) = (c3, c2 + u0 * c3);
        let q0 = c1 + u0 * q1;
        if q2 == 0.0 {
            let other = -q0 / q1;
            let (lo, hi) = if u0 <= other { (u0, other) } else { (other, u0) };
            return (lo, hi, f64::INFINITY);
        }
        let disc = q1 * q1 - 4.0 * q2 * q0;
        let root = disc.max(0.0).sqrt();
        let mut r = [u0, (-q1 - root) / (2.0 * q2), (-q1 + root) / (2.0 * q2)];
        r.sort_by(f64::total_cmp);
        (r[0], r[1], r[2])
    }

    /// The tilts (rad) the axis nods between, the uppermost first.
    pub fn turning(&self) -> (f64, f64) {
        let (u1, u2, _) = self.roots();
        (u2.min(1.0).acos(), u1.max(-1.0).acos())
    }

    pub fn steady(&self) -> bool {
        let (u1, u2, _) = self.roots();
        u2 - u1 < STEADY
    }

    /// The time (s) for one nod and back: 4K(m)/√(β(u₃ − u₁)); without gravity 2π/√(α + a²).
    pub fn nutation_period(&self) -> f64 {
        let (u1, u2, u3) = self.roots();
        let [c3, c2, _, _] = self.cubic();
        if !u3.is_finite() {
            return 2.0 * PI / (-c2).sqrt();
        }
        4.0 * ellipk((u2 - u1) / (u3 - u1)) / (c3 * (u3 - u1)).sqrt()
    }

    pub fn nutation_hz(&self) -> f64 {
        1.0 / self.nutation_period()
    }

    /// φ' = (b − a u)/(1 − u²) at cos θ = u.
    pub fn precession_rate(&self, u: f64) -> f64 {
        let (a, b, _, _) = self.abab();
        (b - a * u) / (1.0 - u * u)
    }

    /// The precession's mean rate (rad/s) over a nod: its advance, 2∫φ' du/√f, over the period (Gauss–Legendre).
    pub fn mean_precession(&self) -> f64 {
        let (u1, u2, u3) = self.roots();
        if u2 - u1 < STEADY {
            return self.precession_rate(0.5 * (u1 + u2));
        }
        let [c3, c2, _, _] = self.cubic();
        let (nodes, weights) = leggauss(NODES);
        let advance = 2.0
            * nodes
                .iter()
                .zip(&weights)
                .map(|(x, w)| {
                    let chi = FRAC_PI_4 * (x + 1.0);
                    let u = u1 + (u2 - u1) * chi.sin().powi(2);
                    let speed = if u3.is_finite() {
                        (c3 * (u3 - u)).sqrt()
                    } else {
                        (-c2).sqrt()
                    };
                    w * FRAC_PI_4 * 2.0 * self.precession_rate(u) / speed
                })
                .sum::<f64>();
        advance / self.nutation_period()
    }

    /// What the tip of the axis traces: from φ' at the two turning points.
    pub fn path(&self) -> Path {
        let (u1, u2, _) = self.roots();
        if u2 - u1 < STEADY {
            return Path::Steady;
        }
        let (a, b, _, _) = self.abab();
        let (lo, hi) = (b - a * u1, b - a * u2);
        let scale = a.abs().max(b.abs()).max(1e-300);
        if lo.abs().min(hi.abs()) < 1e-9 * scale {
            return Path::Cusps;
        }
        if (lo > 0.0) != (hi > 0.0) {
            Path::Loops
        } else {
            Path::Waves
        }
    }

    /// U(θ) = ½I₁(b − a cos θ)²/sin²θ + mgl cos θ (J): the tilt moves in it with energy E'.
    pub fn effective_potential(&self, theta: &[f64]) -> Vec<f64> {
        let (a, b, _, _) = self.abab();
        theta
            .iter()
            .map(|th| {
                let (s, c) = th.sin_cos();
                0.5 * self.top.transverse() * (b - a * c).powi(2) / (s * s) + self.top.weight_moment() * c
            })
            .collect()
    }
}

/// Each step's end: time, the axis e₃ and the disk's mark in space, the energy (J), L in space and the hand's work.
#[derive(Clone, Debug, Default)]
pub struct TopSamples {
    pub t: Vec<f64>,
    pub axis: Vec<[f64; 3]>,
    pub mark: Vec<[f64; 3]>,
    pub energy: Vec<f64>,
    pub momentum: Vec<[f64; 3]>,
    pub work: Vec<f64>,
}

impl TopSamples {
    pub fn len(&self) -> usize {
        self.t.len()
    }

    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }
}

/// The whole rigid body, stepped by the split above: orientation q (a unit quaternion, body to space) and L. The
/// hand acts in gravity's half steps: a push, a torque in space for a time, and `axial`, a torque about the top's
/// own axis while it's set; each kick's work at the fixed orientation is summed in `work`. `set_top` changes the top
/// as it turns, q and L kept, the energy's jump returned.
#[derive(Clone, Debug)]
pub struct TopSimulator {
    pub motion: Motion,
    pub per_period: usize,
    pub q: [f64; 4],
    pub l: [f64; 3],
    pub t: f64,
    pub work: f64,
    pub torque: [f64; 3],
    pub push_left: f64,
    pub axial: f64,
    pub h: f64,
    i1: f64,
    i3: f64,
    w: f64,
    second: f64,
    skew: f64,
    clock: StepClock,
}

impl TopSimulator {
    pub fn new(motion: Motion) -> Self {
        Self::with_steps(motion, PER_PERIOD)
    }

    pub fn with_steps(motion: Motion, per_period: usize) -> Self {
        let half = 0.5 * motion.tilt;
        let mut sim = Self {
            motion,
            per_period,
            q: [half.cos(), half.sin(), 0.0, 0.0],
            l: motion.angular_momentum(),
            t: 0.0,
            work: 0.0,
            torque: [0.0; 3],
            push_left: 0.0,
            axial: 0.0,
            h: 0.0,
            i1: 0.0,
            i3: 0.0,
            w: 0.0,
            second: 0.0,
            skew: 0.0,
            clock: StepClock::default(),
        };
        sim.moments(&motion.top);
        sim.h = sim.step_size();
        sim
    }

    fn moments(&mut self, top: &Top) {
        (self.i1, self.i3, self.w) = (top.transverse(), top.polar(), top.weight_moment());
        self.second = top.second();
        self.skew = 1.0 / top.second() - 1.0 / top.transverse();
    }

    /// A step resolving the fastest turning now: the axis about L (|L|/I₁) or the fall (√(mgl/I₁)).
    fn step_size(&self) -> f64 {
        let least = self.i1.min(self.second);
        let size = self.l.iter().map(|v| v * v).sum::<f64>().sqrt();
        let rate = (size / least).max((self.w.abs() / least).sqrt()).max(1e-3);
        (2.0 * PI / rate / self.per_period as f64).min(MAX_STEP)
    }

    /// A live change of the top: q and L kept; the energy's jump (J).
    pub fn set_top(&mut self, top: Top) -> f64 {
        let before = self.energy();
        self.motion.top = top;
        self.moments(&top);
        self.h = self.step_size();
        self.energy() - before
    }

    /// The hand's torque (N·m, in space) for `duration` s from now.
    pub fn push(&mut self, torque: [f64; 3], duration: f64) {
        self.torque = torque;
        self.push_left = duration;
    }

    /// ω in space.
    pub fn omega(&self) -> [f64; 3] {
        omega(&self.q, &self.l, self.i1, self.i3, self.skew)
    }

    pub fn axis(&self) -> [f64; 3] {
        let [w, x, y, z] = self.q;
        [
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
        ]
    }

    pub fn energy(&self) -> f64 {
        let [lx, ly, lz] = self.l;
        let [ex, ey, ez] = self.axis();
        let [w, x, y, z] = self.q;
        let along = lx * ex + ly * ey + lz * ez;
        let across = lx * 2.0 * (x * y - w * z) + ly * (1.0 - 2.0 * (x * x + z * z)) + lz * 2.0 * (y * z + w * x);
        0.5 * (lx * lx + ly * ly + lz * lz) / self.i1
            + 0.5 * (1.0 / self.i3 - 1.0 / self.i1) * (along * along)
            + 0.5 * self.skew * (across * across)
            + self.w * ez
    }

    /// What the last advance dropped past its most steps (s).
    pub fn dropped(&self) -> f64 {
        self.clock.dropped
    }

    /// Step on by `duration` (whole steps, the part of one left over carried; at most MAX_STEPS_PER_ADVANCE).
    pub fn advance(&mut self, duration: f64) -> TopSamples {
        if self.axial != 0.0 || self.push_left > 0.0 {
            self.h = self.step_size();
        }
        let n = self.clock.steps(duration, self.h, MAX_STEPS_PER_ADVANCE);
        let mut out = TopSamples {
            t: Vec::with_capacity(n),
            axis: Vec::with_capacity(n),
            mark: Vec::with_capacity(n),
            energy: Vec::with_capacity(n),
            momentum: Vec::with_capacity(n),
            work: Vec::with_capacity(n),
        };
        let (h, i1, i3, wgt, skew) = (self.h, self.i1, self.i3, self.w, self.skew);
        let half = 0.5 * h;
        let torque = self.torque;
        let (axial, mut left, mut work) = (self.axial, self.push_left, self.work);
        let kick = 0.5 * h * wgt;
        let spin_gain = (1.0 / i3 - 1.0 / i1) * h;
        let skew_gain = 0.5 * skew * h;
        let [mut w, mut x, mut y, mut z] = self.q;
        let [mut lx, mut ly, mut lz] = self.l;
        let mut t = self.t;
        let moments = (i1, i3, skew);
        for _ in 0..n {
            if axial != 0.0 || left > 0.0 {
                ([lx, ly, lz], left, work) = hand([w, x, y, z], [lx, ly, lz], torque, axial, left, half, work, moments);
            }
            // gravity, half a step: τ = mgl(−e₃y, e₃x, 0)
            let (mut ex, mut ey) = (2.0 * (x * z + w * y), 2.0 * (y * z - w * x));
            lx -= kick * ey;
            ly += kick * ex;
            if skew != 0.0 {
                [w, x, y, z] = about_y([w, x, y, z], [lx, ly, lz], skew_gain);
                (ex, ey) = (2.0 * (x * z + w * y), 2.0 * (y * z - w * x));
            }
            // the free top, a whole step: about its own axis by (1/I₃ − 1/I₁)L₃h ...
            let ez = 1.0 - 2.0 * (x * x + y * y);
            let along = lx * ex + ly * ey + lz * ez;
            let (s, c) = (0.5 * spin_gain * along).sin_cos();
            (w, x, y, z) = (w * c - z * s, x * c + y * s, y * c - x * s, z * c + w * s);
            // ... then about L, in space, by |L|h/I₁
            let size = (lx * lx + ly * ly + lz * lz).sqrt();
            if size > 0.0 {
                let (c, s) = ((0.5 * size * h / i1).cos(), (0.5 * size * h / i1).sin() / size);
                let (ax, ay, az) = (lx * s, ly * s, lz * s);
                (w, x, y, z) = (
                    c * w - ax * x - ay * y - az * z,
                    c * x + ax * w + ay * z - az * y,
                    c * y - ax * z + ay * w + az * x,
                    c * z + ax * y - ay * x + az * w,
                );
            }
            if skew != 0.0 {
                [w, x, y, z] = about_y([w, x, y, z], [lx, ly, lz], skew_gain);
            }
            // gravity's other half, then the hand's
            let (ex, ey) = (2.0 * (x * z + w * y), 2.0 * (y * z - w * x));
            lx -= kick * ey;
            ly += kick * ex;
            if axial != 0.0 || left > 0.0 {
                ([lx, ly, lz], left, work) = hand([w, x, y, z], [lx, ly, lz], torque, axial, left, half, work, moments);
            }
            t += h;
            let ez = 1.0 - 2.0 * (x * x + y * y);
            let along = lx * ex + ly * ey + lz * ez;
            let across = lx * 2.0 * (x * y - w * z) + ly * (1.0 - 2.0 * (x * x + z * z)) + lz * 2.0 * (y * z + w * x);
            out.t.push(t);
            out.axis.push([ex, ey, ez]);
            out.mark.push([
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y + w * z),
                2.0 * (x * z - w * y),
            ]);
            out.energy.push(
                0.5 * (lx * lx + ly * ly + lz * lz) / i1
                    + 0.5 * (1.0 / i3 - 1.0 / i1) * (along * along)
                    + 0.5 * skew * (across * across)
                    + wgt * ez,
            );
            out.momentum.push([lx, ly, lz]);
            out.work.push(work);
        }
        if n > 0 {
            let norm = (w * w + x * x + y * y + z * z).sqrt();
            self.q = [w / norm, x / norm, y / norm, z / norm];
        }
        self.l = [lx, ly, lz];
        (self.t, self.push_left, self.work) = (t, left, work);
        out
    }
}

/// ω in space from q and L: L/I₁ + (1/I₃ − 1/I₁)(L·e₃)e₃ + skew (L·e₂)e₂.
pub fn omega(q: &[f64; 4], l: &[f64; 3], i1: f64, i3: f64, skew: f64) -> [f64; 3] {
    let [w, x, y, z] = *q;
    let [lx, ly, lz] = *l;
    let (ex, ey, ez) = (
        2.0 * (x * z + w * y),
        2.0 * (y * z - w * x),
        1.0 - 2.0 * (x * x + y * y),
    );
    let gain = (1.0 / i3 - 1.0 / i1) * (lx * ex + ly * ey + lz * ez);
    let (mut ox, mut oy, mut oz) = (lx / i1 + gain * ex, ly / i1 + gain * ey, lz / i1 + gain * ez);
    if skew != 0.0 {
        let (fx, fy, fz) = (
            2.0 * (x * y - w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + w * x),
        );
        let g2 = skew * (lx * fx + ly * fy + lz * fz);
        (ox, oy, oz) = (ox + g2 * fx, oy + g2 * fy, oz + g2 * fz);
    }
    [ox, oy, oz]
}

/// The hand's half step at a fixed orientation: its push (what's left of it) and its spin about the axis, L moved
/// by them and their work, ΔL·ω(L + ΔL/2), the kinetic energy's exact change, added.
#[allow(clippy::too_many_arguments)]
fn hand(
    q: [f64; 4],
    l: [f64; 3],
    torque: [f64; 3],
    axial: f64,
    left: f64,
    half: f64,
    work: f64,
    (i1, i3, skew): (f64, f64, f64),
) -> ([f64; 3], f64, f64) {
    let [w, x, y, z] = q;
    let dt = if left > 0.0 { half.min(left) } else { 0.0 };
    let (ex, ey, ez) = (
        2.0 * (x * z + w * y),
        2.0 * (y * z - w * x),
        1.0 - 2.0 * (x * x + y * y),
    );
    let d = [
        torque[0] * dt + axial * half * ex,
        torque[1] * dt + axial * half * ey,
        torque[2] * dt + axial * half * ez,
    ];
    let mid = [l[0] + 0.5 * d[0], l[1] + 0.5 * d[1], l[2] + 0.5 * d[2]];
    let o = omega(&q, &mid, i1, i3, skew);
    (
        [l[0] + d[0], l[1] + d[1], l[2] + d[2]],
        left - dt,
        work + d[0] * o[0] + d[1] * o[1] + d[2] * o[2],
    )
}

/// q turned about the body's own y axis by gain × L₂ (L₂ = L·e₂, which the turn keeps): q ⊗ (c, 0, s, 0).
fn about_y(q: [f64; 4], l: [f64; 3], gain: f64) -> [f64; 4] {
    let [w, x, y, z] = q;
    let [lx, ly, lz] = l;
    let along = lx * 2.0 * (x * y - w * z) + ly * (1.0 - 2.0 * (x * x + z * z)) + lz * 2.0 * (y * z + w * x);
    let (s, c) = (0.5 * gain * along).sin_cos();
    [w * c - y * s, x * c - z * s, y * c + w * s, z * c + x * s]
}
