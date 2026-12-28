//! A double pendulum: `core/double_pendulum.py`, which this mirrors (its docstring has the derivation). Deriving
//! the equations' second system: m₁ on a light rod L₁ from a fixed pivot and m₂ on a light rod L₂ from m₁,
//! swinging in a vertical plane, the rods' angles θ₁ and θ₂ from the vertical (`Angles::Absolute`), or θ₁ and the
//! elbow's bend φ = θ₂ − θ₁ (`Angles::Relative`).
//!
//! `matrices` gives Lagrange's small-swing M and K in either angles, `newton` the free-body diagram's rows,
//! `damping` the joints' dampers' C and `modes` the two small-swing modes. Stepped live: `accelerations` from the
//! whole equations, `rk4` (the dampers' work a fifth component), `step_size`, the linear ghost's `linear_system`,
//! and `momenta` and `speeds`, which carry ∂T/∂θ̇ through a live change. The notes' and tests' own (`swing`,
//! `divergence`, `sweep`, `mix`, `slipped`) aren't here: the page doesn't use them.

use std::f64::consts::PI;

use vib_kernels::linalg::Mat;

use crate::disc_block::{M2, congruent, eigh2};
use crate::ode::rk4_step;

pub const G: f64 = 9.81;
pub const TWIN: f64 = 1e-6; // rad: how much further over the twin starts
pub const STEPS_A_PERIOD: f64 = 600.0; // of the faster small-swing mode
pub const MAX_STEP: f64 = 1.0 / 512.0; // s
const TWO_PI: f64 = 2.0 * PI;

/// The angles the equations are written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Angles {
    Absolute,
    Relative,
}

crate::plain_by_name!(Angles, Angles::from_name);

pub const ANGLES: [Angles; 2] = [Angles::Absolute, Angles::Relative];

impl Angles {
    pub fn label(self) -> &'static str {
        match self {
            Angles::Absolute => "From the vertical: θ1, θ2",
            Angles::Relative => "The elbow's bend: θ1, φ = θ2 − θ1",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Angles::Absolute => "ABSOLUTE",
            Angles::Relative => "RELATIVE",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        ANGLES.into_iter().find(|a| a.name() == name)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DoublePendulum {
    pub upper: f64,         // kg, m₁
    pub lower: f64,         // kg, m₂
    pub upper_length: f64,  // m, L₁
    pub lower_length: f64,  // m, L₂
    pub gravity: f64,       // m/s²
    pub pivot_damping: f64, // N·m·s/rad, c₁: at the pivot, on θ̇₁
    pub elbow_damping: f64, // N·m·s/rad, c₂: at the elbow, on the bend's rate θ̇₂ − θ̇₁
}

impl Default for DoublePendulum {
    fn default() -> Self {
        Self {
            upper: 1.0,
            lower: 1.0,
            upper_length: 0.5,
            lower_length: 0.5,
            gravity: G,
            pivot_damping: 0.0,
            elbow_damping: 0.0,
        }
    }
}

impl DoublePendulum {
    /// (x₁, y₁, x₂, y₂) from the pivot, y up.
    pub fn positions(&self, th1: f64, th2: f64) -> [f64; 4] {
        let (x1, y1) = (self.upper_length * th1.sin(), -self.upper_length * th1.cos());
        [
            x1,
            y1,
            x1 + self.lower_length * th2.sin(),
            y1 - self.lower_length * th2.cos(),
        ]
    }

    /// (T, V) of the whole motion, V from the pivot's height.
    pub fn energies(&self, th1: f64, th2: f64, w1: f64, w2: f64) -> (f64, f64) {
        let (m1, m2, l1, l2, g) = (
            self.upper,
            self.lower,
            self.upper_length,
            self.lower_length,
            self.gravity,
        );
        let d = th1 - th2;
        let kinetic =
            0.5 * (m1 + m2) * l1 * l1 * w1 * w1 + m2 * l1 * l2 * d.cos() * w1 * w2 + 0.5 * m2 * l2 * l2 * w2 * w2;
        let potential = -(m1 + m2) * g * l1 * th1.cos() - m2 * g * l2 * th2.cos();
        (kinetic, potential)
    }

    /// Each rod as a simple pendulum, √(g/L)/2π (Hz).
    pub fn separate_frequencies(&self) -> (f64, f64) {
        let g = self.gravity;
        (
            (g / self.upper_length).sqrt() / TWO_PI,
            (g / self.lower_length).sqrt() / TWO_PI,
        )
    }
}

/// T: (θ₁, θ₂) = T q.
pub fn transform(angles: Angles) -> M2 {
    match angles {
        Angles::Absolute => [[1.0, 0.0], [0.0, 1.0]],
        Angles::Relative => [[1.0, 0.0], [1.0, 1.0]],
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Linear {
    pub m: M2,
    pub k: M2,
}

/// Lagrange's M and K for small swings, in the angles.
pub fn matrices(p: &DoublePendulum, angles: Angles) -> Linear {
    let (m1, m2, l1, l2, g) = (p.upper, p.lower, p.upper_length, p.lower_length, p.gravity);
    let m = [[(m1 + m2) * l1 * l1, m2 * l1 * l2], [m2 * l1 * l2, m2 * l2 * l2]];
    let k = [[(m1 + m2) * g * l1, 0.0], [0.0, m2 * g * l2]];
    let t = transform(angles);
    Linear {
        m: congruent(m, t),
        k: congruent(k, t),
    }
}

fn times(a: M2, b: M2) -> M2 {
    let mut o = [[0.0; 2]; 2];
    for (i, row) in o.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = a[i][0] * b[0][j] + a[i][1] * b[1][j];
        }
    }
    o
}

/// The free-body diagram's rows, linearized: bob 1 and bob 2 each along its rod's normal (per meter).
pub fn newton(p: &DoublePendulum, angles: Angles) -> Linear {
    let (m1, m2, l1, l2, g) = (p.upper, p.lower, p.upper_length, p.lower_length, p.gravity);
    let m = [[m1 * l1, 0.0], [m2 * l1, m2 * l2]];
    let k = [[(m1 + m2) * g, -m2 * g], [0.0, m2 * g]];
    let t = transform(angles);
    Linear {
        m: times(m, t),
        k: times(k, t),
    }
}

/// One small-swing mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mode {
    pub frequency: f64,  // Hz
    pub shape: [f64; 2], // in the angles asked for
    pub ratio: f64,      // θ₂/θ₁ (absolute), whatever the angles
}

/// The two small-swing modes, slower first, each scaled to θ₁ = 1.
pub fn modes(p: &DoublePendulum, angles: Angles) -> [Mode; 2] {
    let m = matrices(p, angles);
    let (w2, phi) = eigh2(m.k, m.m);
    let t = transform(angles);
    std::array::from_fn(|i| {
        let v = [phi[0][i], phi[1][i]];
        let th = [t[0][0] * v[0] + t[0][1] * v[1], t[1][0] * v[0] + t[1][1] * v[1]];
        Mode {
            frequency: w2[i].sqrt() / TWO_PI,
            shape: [v[0] / th[0], v[1] / th[0]],
            ratio: th[1] / th[0],
        }
    })
}

/// C: the joints' dampers, D = ½c₁θ̇₁² + ½c₂(θ̇₂ − θ̇₁)², in the angles.
pub fn damping(p: &DoublePendulum, angles: Angles) -> M2 {
    let (c1, c2) = (p.pivot_damping, p.elbow_damping);
    congruent([[c1 + c2, -c2], [-c2, c2]], transform(angles))
}

/// θ̈₁ and θ̈₂ from the whole equations (the joints' dampers' moments −∂D/∂θ̇ included).
pub fn accelerations(p: &DoublePendulum, th1: f64, th2: f64, w1: f64, w2: f64) -> (f64, f64) {
    let (m1, m2, l1, l2, g) = (p.upper, p.lower, p.upper_length, p.lower_length, p.gravity);
    let d = th1 - th2;
    let (c, s) = (d.cos(), d.sin());
    let (a11, a12, a22) = ((m1 + m2) * l1 * l1, m2 * l1 * l2 * c, m2 * l2 * l2);
    let bend = p.elbow_damping * (w2 - w1);
    let b1 = -m2 * l1 * l2 * s * w2 * w2 - (m1 + m2) * g * l1 * th1.sin() - p.pivot_damping * w1 + bend;
    let b2 = m2 * l1 * l2 * s * w1 * w1 - m2 * g * l2 * th2.sin() - bend;
    let det = a11 * a22 - a12 * a12;
    ((a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det)
}

/// `rk4`'s step: STEPS_A_PERIOD a period of the faster small-swing mode, at most MAX_STEP, a power of two.
pub fn step_size(p: &DoublePendulum) -> f64 {
    let fast = modes(p, Angles::Absolute)[1].frequency;
    let h = if fast > 0.0 {
        MAX_STEP.min(1.0 / (STEPS_A_PERIOD * fast))
    } else {
        MAX_STEP
    };
    2f64.powf(h.log2().floor())
}

/// `n` steps of `h` of the whole equations from z = (θ₁, θ₂, θ̇₁, θ̇₂): each step's row is (θ₁, θ₂, θ̇₁, θ̇₂, W),
/// W the joints' dampers' work ∫2D dt over the steps.
pub fn rk4(p: &DoublePendulum, z: [f64; 4], h: f64, n: usize) -> Vec<[f64; 5]> {
    let (c1, c2) = (p.pivot_damping, p.elbow_damping);
    let rates = |y: &[f64; 5]| {
        let (a1, a2) = accelerations(p, y[0], y[1], y[2], y[3]);
        let bend = y[3] - y[2];
        [y[2], y[3], a1, a2, c1 * y[2] * y[2] + c2 * bend * bend]
    };
    let mut y = [z[0], z[1], z[2], z[3], 0.0];
    (0..n)
        .map(|_| {
            y = rk4_step(rates, &y, h);
            y
        })
        .collect()
}

/// A in z' = Az for small swings, z = (θ₁, θ₂, θ̇₁, θ̇₂): M, C and K from Lagrange's T, D and V
/// (`model.second_order`).
pub fn linear_system(p: &DoublePendulum) -> Mat {
    let m = matrices(p, Angles::Absolute);
    let c = damping(p, Angles::Absolute);
    let det = m.m[0][0] * m.m[1][1] - m.m[0][1] * m.m[1][0];
    let inv = [[m.m[1][1] / det, -m.m[0][1] / det], [-m.m[1][0] / det, m.m[0][0] / det]];
    let (mk, mc) = (times(inv, m.k), times(inv, c));
    let mut a = Mat::zeros(4, 4);
    a.set(0, 2, 1.0);
    a.set(1, 3, 1.0);
    for i in 0..2 {
        for j in 0..2 {
            a.set(2 + i, j, -mk[i][j]);
            a.set(2 + i, 2 + j, -mc[i][j]);
        }
    }
    a
}

fn inertia(p: &DoublePendulum, th1: f64, th2: f64) -> M2 {
    let (m1, m2, l1, l2) = (p.upper, p.lower, p.upper_length, p.lower_length);
    let c = (th1 - th2).cos();
    [
        [(m1 + m2) * l1 * l1, m2 * l1 * l2 * c],
        [m2 * l1 * l2 * c, m2 * l2 * l2],
    ]
}

/// The generalized momenta ∂T/∂θ̇ = M(θ) θ̇ (kg·m²/s).
pub fn momenta(p: &DoublePendulum, th1: f64, th2: f64, w1: f64, w2: f64) -> [f64; 2] {
    let m = inertia(p, th1, th2);
    [m[0][0] * w1 + m[0][1] * w2, m[1][0] * w1 + m[1][1] * w2]
}

/// θ̇ from the generalized momenta at (θ₁, θ₂): `momenta` undone.
pub fn speeds(p: &DoublePendulum, th1: f64, th2: f64, p_theta: [f64; 2]) -> (f64, f64) {
    let m = inertia(p, th1, th2);
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    (
        (m[1][1] * p_theta[0] - m[0][1] * p_theta[1]) / det,
        (m[0][0] * p_theta[1] - m[1][0] * p_theta[0]) / det,
    )
}
