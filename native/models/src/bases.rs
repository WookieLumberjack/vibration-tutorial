//! Coordinates and bases: `core/bases.py`, which this mirrors (its docstring has the physics). Two masses between
//! two walls, wall –k₁– m₁ –k₂– m₂ –k₃– wall, a damper c beside each spring, described in any basis V: the matrices
//! VᵀMV, VᵀCV, VᵀKV (`transformed`), the frequencies the same in every basis (`frequencies`), the modes, Rayleigh's
//! quotient along one arrow (`rayleigh`), and `Steps`, which steps any M, C, K system exactly (Φ = e^{Ah}, the
//! dampers' loss by Van Loan's exponential) for the two masses or the one-mass rail.

use std::collections::HashMap;

use vib_kernels::linalg::{Mat, expm, solve};

use crate::oscillator::TWO_PI;
use crate::simulator::quadratic_integrals;
use crate::stepping::{MAX_STEPS, StepClock};

pub const STEPS_PER_PERIOD: f64 = 100.0; // of the fastest mode: the plane's path is drawn smooth from the samples
pub const MAX_STEP: f64 = 0.005; // s

pub type M2 = [[f64; 2]; 2];

/// Two masses between two walls (kg, N/m, N·s/m).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoMass {
    pub m1: f64,
    pub m2: f64,
    pub k1: f64,
    pub k2: f64, // the coupling spring, between the masses
    pub k3: f64,
    pub c: f64, // each of the three dampers
}

impl Default for TwoMass {
    fn default() -> Self {
        Self {
            m1: 1.0,
            m2: 1.0,
            k1: 400.0,
            k2: 100.0,
            k3: 400.0,
            c: 0.0,
        }
    }
}

impl TwoMass {
    /// (M, C, K).
    pub fn matrices(&self) -> (M2, M2, M2) {
        let m = [[self.m1, 0.0], [0.0, self.m2]];
        let k = [[self.k1 + self.k2, -self.k2], [-self.k2, self.k2 + self.k3]];
        let c = [[2.0 * self.c, -self.c], [-self.c, 2.0 * self.c]];
        (m, c, k)
    }

    /// The undamped natural frequencies (Hz, ascending) and mode shapes (columns, each of unit length, its x₁
    /// positive: `unit`).
    pub fn modes(&self) -> ([f64; 2], M2) {
        let (m, _, k) = self.matrices();
        let w2 = eigenvalues(&m, &k);
        let shape = |l: f64| -> [f64; 2] {
            let (a, b) = (k[0][0] - l * m[0][0], k[0][1] - l * m[0][1]);
            let (c, d) = (k[1][0] - l * m[1][0], k[1][1] - l * m[1][1]);
            // the null vector of the row with more in it
            if a.abs() + b.abs() >= c.abs() + d.abs() && a.abs() + b.abs() > 0.0 {
                [-b, a]
            } else if c.abs() + d.abs() > 0.0 {
                [-d, c]
            } else {
                [1.0, 0.0]
            }
        };
        let mut v = [unit(shape(w2[0])), unit(shape(w2[1]))];
        if self.k2 == 0.0 {
            // uncoupled: each mode is one mass alone, the slower first
            let alone = [self.k1 / self.m1, self.k3 / self.m2];
            v = if alone[0] <= alone[1] {
                [[1.0, 0.0], [0.0, 1.0]]
            } else {
                [[0.0, 1.0], [1.0, 0.0]]
            };
        }
        let hz = w2.map(|l| l.max(0.0).sqrt() / TWO_PI);
        (hz, [[v[0][0], v[1][0]], [v[0][1], v[1][1]]])
    }
}

/// The pencil's eigenvalues λ (ascending) of det(K − λM) = 0, M and K symmetric 2 × 2, M positive definite.
fn eigenvalues(m: &M2, k: &M2) -> [f64; 2] {
    let a = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let b = -(k[0][0] * m[1][1] + k[1][1] * m[0][0] - k[0][1] * m[1][0] - k[1][0] * m[0][1]);
    let c = k[0][0] * k[1][1] - k[0][1] * k[1][0];
    let disc = (b * b - 4.0 * a * c).max(0.0).sqrt();
    // the root away from cancellation first, then the other from the product c/a
    let q = -0.5 * (b + b.signum() * disc);
    let (r1, r2) = if q == 0.0 { (0.0, 0.0) } else { (q / a, c / q) };
    if r1 <= r2 { [r1, r2] } else { [r2, r1] }
}

/// `v` scaled to length 1 and signed so its first component is positive (its second, if the first is 0).
pub fn unit(v: [f64; 2]) -> [f64; 2] {
    let n = v[0].hypot(v[1]);
    assert!(n > 0.0, "a zero vector has no direction");
    let lead = if v[0].abs() > 1e-12 * n { v[0] } else { v[1] };
    let s = if lead > 0.0 { 1.0 / n } else { -1.0 / n };
    [v[0] * s, v[1] * s]
}

/// VᵀAV for V's columns `basis` (one or two arrows): a matrix in that basis.
pub fn transformed(basis: &[[f64; 2]], a: &M2) -> Mat {
    let n = basis.len();
    let mut out = Mat::zeros(n, n);
    for (i, u) in basis.iter().enumerate() {
        for (j, v) in basis.iter().enumerate() {
            out.set(i, j, quad(u, a, v));
        }
    }
    out
}

/// uᵀAv.
pub fn quad(u: &[f64; 2], a: &M2, v: &[f64; 2]) -> f64 {
    (0..2).map(|i| (0..2).map(|j| u[i] * a[i][j] * v[j]).sum::<f64>()).sum()
}

/// The undamped natural frequencies (Hz, ascending) of M q̈ + K q = 0, in whatever basis (1 × 1 or 2 × 2).
pub fn frequencies(m: &Mat, k: &Mat) -> Vec<f64> {
    let w2: Vec<f64> = if m.rows == 1 {
        vec![k.at(0, 0) / m.at(0, 0)]
    } else {
        let two = |a: &Mat| [[a.at(0, 0), a.at(0, 1)], [a.at(1, 0), a.at(1, 1)]];
        eigenvalues(&two(m), &two(k)).to_vec()
    };
    w2.iter().map(|l| l.max(0.0).sqrt() / TWO_PI).collect()
}

/// Rayleigh's quotient uᵀKu / uᵀMu: the ω² (rad²/s²) of the motion held to the line along u.
pub fn rayleigh(u: &[f64; 2], m: &M2, k: &M2) -> f64 {
    quad(u, k, u) / quad(u, m, u)
}

pub fn rayleigh_hz(u: &[f64; 2], m: &M2, k: &M2) -> f64 {
    rayleigh(u, m, k).max(0.0).sqrt() / TWO_PI
}

/// The direction of the line along `v` (°, in [0, 180)): a line's, so v and −v are the same.
pub fn angle(v: &[f64; 2]) -> f64 {
    let a = v[1].atan2(v[0]).to_degrees().rem_euclid(180.0);
    if a >= 180.0 - 1e-9 { 0.0 } else { a }
}

/// The unit vector at `degrees` from the x₁ axis.
pub fn direction(degrees: f64) -> [f64; 2] {
    let r = degrees.to_radians();
    [r.cos(), r.sin()]
}

/// A in z' = Az, z = [x, v]: [[0, I], [−M⁻¹K, −M⁻¹C]], M⁻¹ by one solve.
pub fn state_matrix(m: &Mat, c: &Mat, k: &Mat) -> Mat {
    let n = m.rows;
    let mut rhs = Mat::zeros(n, 2 * n);
    for i in 0..n {
        for j in 0..n {
            rhs.set(i, j, k.at(i, j));
            rhs.set(i, n + j, c.at(i, j));
        }
    }
    let rates = solve(m.clone(), rhs);
    let mut a = Mat::zeros(2 * n, 2 * n);
    for i in 0..n {
        a.set(i, n + i, 1.0);
        for j in 0..2 * n {
            a.set(n + i, j, -rates.at(i, j));
        }
    }
    a
}

fn scaled(a: &Mat, h: f64) -> Mat {
    Mat::from_rows(a.rows, a.cols, a.data.iter().map(|x| x * h).collect())
}

fn form(w: &Mat, z: &[f64]) -> f64 {
    let n = z.len();
    (0..n)
        .map(|i| (0..n).map(|j| z[i] * w.at(i, j) * z[j]).sum::<f64>())
        .sum()
}

/// One stretch's samples: times, states (rows) and the dampers' running loss (J) at each.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Samples {
    pub t: Vec<f64>,
    pub z: Vec<Vec<f64>>,
    pub lost: Vec<f64>,
}

/// M ẍ + C ẋ + K x = 0 stepped exactly from a state: `t`, `z` = [x, v], `dissipated` (J, the dampers' since the
/// start), and `advance(duration)` giving that stretch's samples.
pub struct Steps {
    pub n: usize,
    pub a: Mat,
    pub c: Mat,
    pub z: Vec<f64>,
    pub t: f64,
    pub dissipated: f64,
    pub clock: StepClock,
    pub fastest_hz: f64,
    maps: HashMap<u64, (Mat, Option<Mat>)>,
}

impl Steps {
    pub fn new(m: Mat, c: Mat, k: Mat, z: Option<Vec<f64>>, t: f64) -> Self {
        let n = m.rows;
        let a = state_matrix(&m, &c, &k);
        let fastest_hz = frequencies(&m, &k).into_iter().fold(0.0, f64::max);
        Self {
            n,
            a,
            c,
            z: z.unwrap_or_else(|| vec![0.0; 2 * n]),
            t,
            dissipated: 0.0,
            clock: StepClock::default(),
            fastest_hz,
            maps: HashMap::new(),
        }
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

    fn damped(&self) -> bool {
        self.c.data.iter().any(|x| *x != 0.0)
    }

    /// (Φ, W) for a step h, W the dampers' loss form (None undamped); cached.
    fn map(&mut self, h: f64) -> (Mat, Option<Mat>) {
        let key = h.to_bits();
        if !self.maps.contains_key(&key) {
            let phi = expm(&scaled(&self.a, h));
            let w = self.damped().then(|| {
                let n = self.n;
                let mut q = Mat::zeros(2 * n, 2 * n);
                for i in 0..n {
                    for j in 0..n {
                        q.set(n + i, n + j, self.c.at(i, j)); // the dampers' rate of loss, vᵀCv
                    }
                }
                quadratic_integrals(&self.a, h, &[q]).remove(0)
            });
            self.maps.insert(key, (phi, w));
        }
        self.maps[&key].clone()
    }

    /// Step on by about `duration` s (whole steps, the rest carried): the samples.
    pub fn advance(&mut self, duration: f64) -> Samples {
        let h = self.step_size();
        let steps = self.clock.steps(duration, h, MAX_STEPS);
        let mut out = Samples::default();
        if steps == 0 {
            return out;
        }
        let (phi, w) = self.map(h);
        let dim = 2 * self.n;
        let mut z = self.z.clone();
        let mut lost = self.dissipated;
        for k in 1..=steps {
            if let Some(w) = &w {
                lost += form(w, &z);
            }
            let mut next = vec![0.0; dim];
            phi.mul_add(&z, &mut next);
            z = next;
            out.t.push(self.t + h * k as f64);
            out.z.push(z.clone());
            out.lost.push(lost);
        }
        self.z = z;
        self.t = out.t[steps - 1];
        self.dissipated = lost;
        out
    }
}
