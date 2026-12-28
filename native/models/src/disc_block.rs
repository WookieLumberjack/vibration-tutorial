//! A disc rolling on a sliding block: `core/disc_block.py`, which this mirrors (its docstring has the derivation).
//! Deriving the equations' first system: a block M on the floor, tied to the wall by k₁ and c₁ with Coulomb
//! friction μ under it, and a disc m (spin inertia I = βmr², `Shape`) rolling on its top, tied to a post on the
//! block by k₂ and c₂. Its coordinates are the block's x and the disc's travel along it s.
//!
//! `DiscBlock::matrices` gives Lagrange's M, C and K in either coordinates (`Coordinates`); `accelerations`,
//! `contact` (the block's force on the disc that rolling takes) and `pull` (the floor's force holding a stuck
//! block). `Steps` steps it exactly: each stretch between stick–slip events is linear with a constant force,
//! stepped by e^{Ah} on w = [x, s, ẋ, ṡ, F]; an event within a step (the sliding block coming to rest, or a stuck
//! one's pull growing past μN) is found on a cubic through the step's ends (`friction::first_root`, the kernels'),
//! stepped to exactly, and the rest of the step run in the new state. The dampers' loss over each step is exact
//! (`simulator::quadratic_integrals`), and friction's heat is −F Δx.

use std::collections::HashMap;
use std::f64::consts::PI;

use vib_kernels::friction::first_root;
use vib_kernels::linalg::{Mat, expm};

use crate::chain::held;
use crate::simulator::quadratic_integrals;
use crate::stepping::{MAX_STEPS, StepClock};

pub const G: f64 = 9.81;
pub const STEPS_PER_PERIOD: f64 = 100.0; // of the fastest mode
pub const MAX_STEP: f64 = 0.005; // s
pub const EVENTS_PER_STEP: usize = 6; // stick–slip events handled within one step (then the rest is stepped as is)
const TWO_PI: f64 = 2.0 * PI;

/// How the disc's mass is spread: I = βmr².
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Disc,
    Ring,
    Slider,
}

crate::plain_by_name!(Shape, Shape::from_name);

pub const SHAPES: [Shape; 3] = [Shape::Disc, Shape::Ring, Shape::Slider];

impl Shape {
    /// β (`SPIN`).
    pub fn spin(self) -> f64 {
        match self {
            Shape::Disc => 0.5,
            Shape::Ring => 1.0,
            Shape::Slider => 0.0,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Shape::Disc => "A disc",
            Shape::Ring => "A ring",
            Shape::Slider => "A block (slides, no spin)",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Shape::Disc => "DISC",
            Shape::Ring => "RING",
            Shape::Slider => "SLIDER",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        SHAPES.into_iter().find(|s| s.name() == name)
    }
}

/// The coordinates the equations are written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coordinates {
    Relative,
    Absolute,
}

crate::plain_by_name!(Coordinates, Coordinates::from_name);

pub const COORDINATES: [Coordinates; 2] = [Coordinates::Relative, Coordinates::Absolute];

impl Coordinates {
    pub fn label(self) -> &'static str {
        match self {
            Coordinates::Relative => "The block's x and the disc's travel on it, s",
            Coordinates::Absolute => "Each from its rest: the block's x, the disc's X = x + s",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Coordinates::Relative => "RELATIVE",
            Coordinates::Absolute => "ABSOLUTE",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        COORDINATES.into_iter().find(|c| c.name() == name)
    }
}

/// T: (x, s) = T q, q the coordinates' own (`transform`).
pub fn transform(coordinates: Coordinates) -> [[f64; 2]; 2] {
    match coordinates {
        Coordinates::Relative => [[1.0, 0.0], [0.0, 1.0]],
        Coordinates::Absolute => [[1.0, 0.0], [-1.0, 1.0]],
    }
}

pub type M2 = [[f64; 2]; 2];

/// Tᵀ A T.
pub fn congruent(a: M2, t: M2) -> M2 {
    let mut out = [[0.0; 2]; 2];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, o) in row.iter_mut().enumerate() {
            *o = (0..2)
                .flat_map(|k| (0..2).map(move |l| (k, l)))
                .map(|(k, l)| t[k][i] * a[k][l] * t[l][j])
                .sum();
        }
    }
    out
}

/// The undamped modes of K q = ω² M q (2 × 2, symmetric, M positive): (ω² ascending, shapes as columns), each
/// shape scaled so M-normalized (`scipy.linalg.eigh`'s), up to sign.
pub fn eigh2(k: M2, m: M2) -> ([f64; 2], M2) {
    // det(K − λM) = aλ² + bλ + c
    let a = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let b = -(k[0][0] * m[1][1] + k[1][1] * m[0][0] - k[0][1] * m[1][0] - k[1][0] * m[0][1]);
    let c = k[0][0] * k[1][1] - k[0][1] * k[1][0];
    let disc = (b * b - 4.0 * a * c).max(0.0).sqrt();
    // the stable pair of roots
    let q = -0.5 * (b + b.signum() * disc);
    let (mut l0, mut l1) = if q != 0.0 { (q / a, c / q) } else { (0.0, 0.0) };
    if l0 > l1 {
        std::mem::swap(&mut l0, &mut l1);
    }
    let mut shapes = [[0.0; 2]; 2];
    for (col, l) in [l0, l1].into_iter().enumerate() {
        // (K − λM) v = 0: take the row with the larger entries
        let r0 = [k[0][0] - l * m[0][0], k[0][1] - l * m[0][1]];
        let r1 = [k[1][0] - l * m[1][0], k[1][1] - l * m[1][1]];
        let r = if r0[0].abs() + r0[1].abs() >= r1[0].abs() + r1[1].abs() {
            r0
        } else {
            r1
        };
        let mut v = if r[0] == 0.0 && r[1] == 0.0 {
            if col == 0 { [1.0, 0.0] } else { [0.0, 1.0] }
        } else {
            [-r[1], r[0]]
        };
        let norm = (v[0] * (m[0][0] * v[0] + m[0][1] * v[1]) + v[1] * (m[1][0] * v[0] + m[1][1] * v[1])).sqrt();
        v = [v[0] / norm, v[1] / norm];
        shapes[0][col] = v[0];
        shapes[1][col] = v[1];
    }
    ([l0, l1], shapes)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiscBlock {
    pub block: f64,  // kg, M
    pub disc: f64,   // kg, m
    pub radius: f64, // m, r: drawn and turned through, but the motion doesn't depend on it
    pub shape: Shape,
    pub k1: f64,       // N/m, the wall's spring
    pub c1: f64,       // N·s/m
    pub k2: f64,       // N/m, the axle's spring to the post
    pub c2: f64,       // N·s/m
    pub friction: f64, // μ under the block
    pub gravity: f64,
}

impl Default for DiscBlock {
    fn default() -> Self {
        Self {
            block: 2.0,
            disc: 1.0,
            radius: 0.1,
            shape: Shape::Disc,
            k1: 400.0,
            c1: 1.0,
            k2: 200.0,
            c2: 0.5,
            friction: 0.02,
            gravity: G,
        }
    }
}

impl DiscBlock {
    /// I/r² = βm (kg): the disc's spin, as a mass on s.
    pub fn spin(&self) -> f64 {
        self.shape.spin() * self.disc
    }

    /// I = βmr² (kg·m²).
    pub fn inertia(&self) -> f64 {
        self.spin() * self.radius * self.radius
    }

    /// N = (M + m)g: the floor's push up on the block.
    pub fn normal(&self) -> f64 {
        (self.block + self.disc) * self.gravity
    }

    /// μN: the friction while the block slides, and the most the floor holds it with (N).
    pub fn sliding(&self) -> f64 {
        self.friction * self.normal()
    }

    /// (M, C, K) of the linear equations in the coordinates (friction aside).
    pub fn matrices(&self, coordinates: Coordinates) -> (M2, M2, M2) {
        let (big, m, j) = (self.block, self.disc, self.spin());
        let mq = [[big + m, m], [m, m + j]];
        let cq = [[self.c1, 0.0], [0.0, self.c2]];
        let kq = [[self.k1, 0.0], [0.0, self.k2]];
        let t = transform(coordinates);
        (congruent(mq, t), congruent(cq, t), congruent(kq, t))
    }

    /// (the block's ½Mẋ², the disc's ½m(ẋ + ṡ)², its spin's ½(I/r²)ṡ², the wall spring's ½k₁x², the axle
    /// spring's ½k₂s²) at (x, s, ẋ = v, ṡ = w).
    pub fn energies(&self, x: f64, s: f64, v: f64, w: f64) -> [f64; 5] {
        [
            0.5 * self.block * v * v,
            0.5 * self.disc * (v + w) * (v + w),
            0.5 * self.spin() * w * w,
            0.5 * self.k1 * x * x,
            0.5 * self.k2 * s * s,
        ]
    }

    pub fn stored(&self, z: &[f64]) -> f64 {
        self.energies(z[0], z[1], z[2], z[3]).iter().sum()
    }

    /// The undamped modes' frequencies (Hz), lowest first.
    pub fn frequencies(&self) -> [f64; 2] {
        self.modes().0
    }

    /// (frequencies in Hz, shapes as columns (x, s), each scaled to its largest part 1).
    pub fn modes(&self) -> ([f64; 2], M2) {
        let (m, _, k) = self.matrices(Coordinates::Relative);
        let (w2, mut phi) = eigh2(k, m);
        for col in 0..2 {
            let big = if phi[0][col].abs() >= phi[1][col].abs() {
                phi[0][col]
            } else {
                phi[1][col]
            };
            phi[0][col] /= big;
            phi[1][col] /= big;
        }
        (w2.map(|l| l.max(0.0).sqrt() / TWO_PI), phi)
    }

    /// (the block alone with the disc fixed to it, the disc on a fixed block) in Hz: each coordinate with the
    /// other held.
    pub fn separate_frequencies(&self) -> (f64, f64) {
        (
            (self.k1 / (self.block + self.disc)).sqrt() / TWO_PI,
            (self.k2 / (self.disc + self.spin())).sqrt() / TWO_PI,
        )
    }
}

/// (ẍ, s̈) at z = [x, s, ẋ, ṡ] with the floor's friction `force` (sliding) or the block stuck.
pub fn accelerations(p: &DiscBlock, z: &[f64], force: f64, stuck: bool) -> (f64, f64) {
    let (x, s, v, w) = (z[0], z[1], z[2], z[3]);
    if stuck {
        return (0.0, -(p.c2 * w + p.k2 * s) / (p.disc + p.spin()));
    }
    let (m, c, k) = p.matrices(Coordinates::Relative);
    let r0 = -(c[0][0] * v + c[0][1] * w) - (k[0][0] * x + k[0][1] * s) + force;
    let r1 = -(c[1][0] * v + c[1][1] * w) - (k[1][0] * x + k[1][1] * s);
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    ((m[1][1] * r0 - m[0][1] * r1) / det, (m[0][0] * r1 - m[1][0] * r0) / det)
}

/// F_c: the block's force on the disc along its top, in +x (N), that rolling takes: −(I/r²) s̈.
pub fn contact(p: &DiscBlock, s_ddot: f64) -> f64 {
    -p.spin() * s_ddot
}

/// The floor's force holding a stuck block still (N, in +x): m s̈ + k₁x, s̈ the disc's on the held block.
pub fn pull(p: &DiscBlock, z: &[f64]) -> f64 {
    let (_, s_ddot) = accelerations(p, z, 0.0, true);
    p.disc * s_ddot + p.k1 * z[0]
}

/// (A sliding, A stuck) on w = [x, s, ẋ, ṡ, F], and P: P · w is the pull on a stuck block.
fn systems(p: &DiscBlock) -> (Mat, Mat, [f64; 5]) {
    let (m, c, k) = p.matrices(Coordinates::Relative);
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let inv = [[m[1][1] / det, -m[0][1] / det], [-m[1][0] / det, m[0][0] / det]];
    let mul = |a: M2, b: M2| -> M2 {
        let mut o = [[0.0; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                o[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j];
            }
        }
        o
    };
    let (mk, mc) = (mul(inv, k), mul(inv, c));
    let mut slide = Mat::zeros(5, 5);
    slide.set(0, 2, 1.0);
    slide.set(1, 3, 1.0);
    for i in 0..2 {
        for j in 0..2 {
            slide.set(2 + i, j, -mk[i][j]);
            slide.set(2 + i, 2 + j, -mc[i][j]);
        }
        slide.set(2 + i, 4, inv[i][0]);
    }
    let mut stick = Mat::zeros(5, 5);
    stick.set(1, 3, 1.0);
    let rolling = p.disc + p.spin();
    stick.set(3, 1, -p.k2 / rolling);
    stick.set(3, 3, -p.c2 / rolling);
    let pull = [p.k1, -p.disc * p.k2 / rolling, 0.0, -p.disc * p.c2 / rolling, 0.0];
    (slide, stick, pull)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn apply(a: &Mat, w: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; w.len()];
    a.mul_add(w, &mut out);
    out
}

fn form(w: &Mat, v: &[f64]) -> f64 {
    dot(v, &apply(w, v))
}

fn scaled(a: &Mat, h: f64) -> Mat {
    let mut out = a.clone();
    for i in 0..a.rows {
        for j in 0..a.cols {
            out.set(i, j, a.at(i, j) * h);
        }
    }
    out
}

/// One stretch's samples: times, states, the floor's force, and the dampers' and friction's running losses (J).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Samples {
    pub t: Vec<f64>,
    pub z: Vec<[f64; 4]>,
    pub force: Vec<f64>,
    pub lost: Vec<f64>,
    pub heat: Vec<f64>,
}

/// The disc on the block stepped exactly from a state (`Steps`).
pub struct Steps {
    pub p: DiscBlock,
    pub z: [f64; 4],
    pub t: f64,
    pub dissipated: f64,
    pub heat: f64,
    pub clock: StepClock,
    pub stuck: bool,
    pub way: f64,
    slide: Mat,
    stick: Mat,
    pull: [f64; 5],
    fastest_hz: f64,
    maps: HashMap<(bool, u64), (Mat, Mat)>,
}

impl Steps {
    pub fn new(p: DiscBlock, z: Option<[f64; 4]>, t: f64) -> Self {
        let (slide, stick, pull) = systems(&p);
        let fastest_hz = p.frequencies()[1].max(p.frequencies()[0]);
        let mut s = Self {
            p,
            z: z.unwrap_or([0.0; 4]),
            t,
            dissipated: 0.0,
            heat: 0.0,
            clock: StepClock::default(),
            stuck: false,
            way: 0.0,
            slide,
            stick,
            pull,
            fastest_hz,
            maps: HashMap::new(),
        };
        (s.stuck, s.way) = s.state(0.0);
        s
    }

    /// (stuck, the way it slides ±1) for the state now; `forced` the way a block that just broke free goes.
    fn state(&self, forced: f64) -> (bool, f64) {
        if self.p.sliding() <= 0.0 {
            return (false, 0.0);
        }
        if forced != 0.0 {
            return (false, forced);
        }
        let v = self.z[2];
        if v != 0.0 {
            return (false, 1f64.copysign(v));
        }
        let f = dot(&self.pull[..4], &self.z);
        if held(f, self.p.sliding()) {
            return (true, 0.0);
        }
        (false, -1f64.copysign(f))
    }

    /// The floor's friction on the block now (N, in +x).
    pub fn force(&self) -> f64 {
        if self.stuck {
            return dot(&self.pull[..4], &self.z);
        }
        -self.p.sliding() * self.way
    }

    fn w(&self) -> [f64; 5] {
        let f = if self.stuck { 0.0 } else { -self.p.sliding() * self.way };
        [self.z[0], self.z[1], self.z[2], self.z[3], f]
    }

    fn make(&self, stuck: bool, s: f64) -> (Mat, Mat) {
        let a = if stuck { &self.stick } else { &self.slide };
        let mut q = Mat::zeros(5, 5);
        q.set(2, 2, self.p.c1);
        q.set(3, 3, self.p.c2);
        let phi = expm(&scaled(a, s));
        let w = quadratic_integrals(a, s, &[q]).remove(0);
        (phi, w)
    }

    /// (Φ, W) over s: the state's map and the dampers' loss form; cached for whole steps.
    fn map(&mut self, stuck: bool, s: f64, h: f64) -> (Mat, Mat) {
        if s == h {
            let key = (stuck, h.to_bits());
            if !self.maps.contains_key(&key) {
                let m = self.make(stuck, s);
                self.maps.insert(key, m);
            }
            return self.maps[&key].clone();
        }
        self.make(stuck, s)
    }

    /// STEPS_PER_PERIOD a period of the fastest mode, at most MAX_STEP, rounded down to a power of two.
    pub fn step_size(&self) -> f64 {
        let f = self.fastest_hz;
        let h = if f <= 0.0 {
            MAX_STEP
        } else {
            MAX_STEP.min(1.0 / (STEPS_PER_PERIOD * f))
        };
        2f64.powf(h.log2().floor())
    }

    /// (time, way) of the first stop (way 0) or break-free (way ±1) within a stretch s from w0 to w1.
    fn event(&self, w0: &[f64], w1: &[f64], s: f64) -> Option<(f64, f64)> {
        let f = self.p.sliding();
        if f <= 0.0 {
            return None;
        }
        if self.stuck {
            let p1 = dot(&self.pull, w1);
            if held(p1, f) {
                return None;
            }
            let sg = 1f64.copysign(p1);
            let a = &self.stick;
            let (g0, g1) = (f - sg * dot(&self.pull, w0), f - sg * p1);
            let (d0, d1) = (
                -sg * dot(&self.pull, &apply(a, w0)),
                -sg * dot(&self.pull, &apply(a, w1)),
            );
            return Some((first_root(g0, d0, g1, d1, s), -sg));
        }
        if self.way * w1[2] > 0.0 {
            return None;
        }
        let a = &self.slide;
        let d = self.way;
        let (a0, a1) = (apply(a, w0)[2], apply(a, w1)[2]);
        Some((first_root(d * w0[2], d * a0, d * w1[2], d * a1, s), 0.0))
    }

    /// One step of h, its events within it handled: z, the losses and the floor's state on.
    fn step(&mut self, h: f64) {
        let mut left = h;
        for attempt in 0..=EVENTS_PER_STEP {
            let w = self.w();
            let (mut phi, mut wq) = self.map(self.stuck, left, h);
            let mut w1 = apply(&phi, &w);
            let event = if attempt < EVENTS_PER_STEP {
                self.event(&w, &w1, left)
            } else {
                None
            };
            let mut s = left;
            if let Some((at, _)) = event
                && at < left
            {
                s = at;
                (phi, wq) = self.map(self.stuck, s, h);
                w1 = apply(&phi, &w);
            }
            self.dissipated += form(&wq, &w);
            self.heat += -w[4] * (w1[0] - w[0]);
            let mut forced = 0.0;
            if let Some((_, way)) = event {
                if way == 0.0 {
                    let before = self.p.stored(&w1);
                    w1[2] = 0.0; // came to rest: exactly (the crumb of energy this takes is friction's)
                    self.heat += before - self.p.stored(&w1);
                } else {
                    forced = way;
                }
            }
            self.z = [w1[0], w1[1], w1[2], w1[3]];
            (self.stuck, self.way) = self.state(forced);
            left -= s;
            if event.is_none() || left <= 1e-15 {
                return;
            }
        }
    }

    /// Step on by about `duration` s (whole steps, the rest carried): the samples.
    pub fn advance(&mut self, duration: f64) -> Samples {
        let h = self.step_size();
        let steps = self.clock.steps(duration, h, MAX_STEPS);
        let mut out = Samples::default();
        if steps == 0 {
            return out;
        }
        let plain = self.p.sliding() <= 0.0;
        for k in 1..=steps {
            if plain {
                // no friction: nothing can stick, one map a step (`_plain`)
                let w = self.w();
                let (phi, wq) = self.map(self.stuck, h, h);
                let w1 = apply(&phi, &w);
                self.dissipated += form(&wq, &w);
                self.z = [w1[0], w1[1], w1[2], w1[3]];
            } else {
                self.step(h);
            }
            out.t.push(self.t + h * k as f64);
            out.z.push(self.z);
            out.force.push(if plain { 0.0 } else { self.force() });
            out.lost.push(self.dissipated);
            out.heat.push(self.heat);
        }
        self.t = *out.t.last().expect("a step");
        out
    }
}
