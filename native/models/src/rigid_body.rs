//! A rigid body tumbling in space, with no gravity: `core/rigid_body.py`, which this mirrors (its docstring has the
//! rules). A `Body` is a uniform shape (a cuboid, a cylinder along its z, or a sphere) plus a point mass at `offset`
//! from the shape's center; its inertia tensor about G by the parallel-axis theorem, its principal axes
//! (`Body::principal`). `Tumbler` moves it about G: its orientation q and angular momentum L in space, stepped by
//! classical Runge–Kutta on q̇ = ½ q ⊗ (0, ω_body), L̇ = τ, with the torque's work alongside; `advance` thins its
//! torque-free samples and drops what's past its step budget. `compare` steps the same torque-free run three ways
//! (matrix, Euler angles, quaternion) against a fine reference.

use faer::Mat;

use crate::ode::rk4_step;
use crate::rotation::{self as rot, EYE, M3, Q, V3, dot, inv, mat_mul, matrix, mul, transpose};
use crate::stepping::StepClock;

pub const STEPS_PER_TURN: usize = 400;
pub const MAX_STEP: f64 = 5e-3; // s
pub const MAX_STEPS_PER_ADVANCE: usize = 100_000;
pub const STORE_PER_TURN: usize = 50; // samples a turn kept with `thin`

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Cuboid,
    Cylinder,
    Sphere,
}

pub const SHAPES: [Shape; 3] = [Shape::Cuboid, Shape::Cylinder, Shape::Sphere];

impl Shape {
    /// Its name as the page shows it (`Shape.value`).
    pub fn name(self) -> &'static str {
        match self {
            Shape::Cuboid => "Cuboid (a box)",
            Shape::Cylinder => "Cylinder",
            Shape::Sphere => "Sphere",
        }
    }
}

/// A uniform shape plus a point mass; lengths in m, along the shape's axes x, y, z.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    pub shape: Shape,
    pub mass: f64,  // the shape's, kg
    pub a: f64,     // a cuboid's side along x; a cylinder's or a sphere's radius
    pub b: f64,     // a cuboid's side along y
    pub c: f64,     // a cuboid's side along z; a cylinder's length
    pub point: f64, // the point mass, kg
    pub offset: V3, // from the shape's center
}

impl Default for Body {
    fn default() -> Self {
        Self {
            shape: Shape::Cuboid,
            mass: 1.0,
            a: 0.30,
            b: 0.20,
            c: 0.10,
            point: 0.0,
            offset: [0.0; 3],
        }
    }
}

fn diag(d: V3) -> M3 {
    [[d[0], 0.0, 0.0], [0.0, d[1], 0.0], [0.0, 0.0, d[2]]]
}

/// m(|d|²1 − d dᵀ): a point mass's inertia about a point d from it.
fn point_inertia(m: f64, d: &V3) -> M3 {
    let dd = dot(d, d);
    std::array::from_fn(|i| std::array::from_fn(|j| m * (if i == j { dd } else { 0.0 } - d[i] * d[j])))
}

fn add(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + b[i][j]))
}

impl Body {
    pub fn total(&self) -> f64 {
        self.mass + self.point
    }

    /// The shape's inertia tensor about its own center, in its axes: diagonal.
    pub fn shape_inertia(&self) -> M3 {
        let (m, a, b, c) = (self.mass, self.a, self.b, self.c);
        match self.shape {
            Shape::Cuboid => diag([
                m * (b * b + c * c) / 12.0,
                m * (a * a + c * c) / 12.0,
                m * (a * a + b * b) / 12.0,
            ]),
            Shape::Cylinder => {
                let across = m * (3.0 * a * a + c * c) / 12.0;
                diag([across, across, 0.5 * m * a * a])
            }
            Shape::Sphere => diag([0.4 * m * a * a; 3]),
        }
    }

    /// G, the center of mass, from the shape's center.
    pub fn centre(&self) -> V3 {
        self.offset.map(|o| self.point * o / self.total())
    }

    /// The inertia tensor about G in the shape's axes.
    pub fn inertia(&self) -> M3 {
        let g = self.centre();
        let d = g.map(|v| -v);
        let p: V3 = std::array::from_fn(|i| self.offset[i] - g[i]);
        add(
            &add(&self.shape_inertia(), &point_inertia(self.mass, &d)),
            &point_inertia(self.point, &p),
        )
    }

    /// The principal moments, ascending, and their axes as the columns of a rotation matrix P, each pointing the way
    /// of the shape's axis it lies nearest.
    pub fn principal(&self) -> (V3, M3) {
        let (moments, mut p) = eigh(&self.inertia());
        for k in 0..3 {
            let mut j = 0;
            for i in 1..3 {
                if p[i][k].abs() > p[j][k].abs() {
                    j = i;
                }
            }
            if p[j][k] < 0.0 {
                for row in p.iter_mut() {
                    row[k] = -row[k];
                }
            }
        }
        if rot::det(&p) < 0.0 {
            for row in p.iter_mut() {
                row[2] = -row[2];
            }
        }
        (moments, p)
    }

    /// A cuboid's eight corners from G, in the shape's axes.
    pub fn corners(&self) -> [V3; 8] {
        let half = [0.5 * self.a, 0.5 * self.b, 0.5 * self.c];
        let g = self.centre();
        std::array::from_fn(|n| {
            let signs = [(n >> 2) & 1, (n >> 1) & 1, n & 1].map(|s| if s == 1 { 1.0 } else { -1.0 });
            std::array::from_fn(|i| signs[i] * half[i] - g[i])
        })
    }
}

/// A symmetric 3 × 3's eigenvalues, ascending, and its eigenvectors as columns (`np.linalg.eigh`).
pub fn eigh(a: &M3) -> (V3, M3) {
    let m = Mat::<f64>::from_fn(3, 3, |i, j| a[i][j]);
    let e = m
        .self_adjoint_eigen(faer::Side::Lower)
        .expect("a symmetric 3 × 3 has its eigenvectors");
    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| e.S()[i].total_cmp(&e.S()[j]));
    let values = order.map(|k| e.S()[k]);
    let vectors = std::array::from_fn(|i| std::array::from_fn(|c| e.U()[(i, order[c])]));
    (values, vectors)
}

/// The tensor I (in the body's axes) in the frame whose axes are R's columns: RᵀIR.
pub fn in_frame(i: &M3, r: &M3) -> M3 {
    mat_mul(&mat_mul(&transpose(r), i), r)
}

/// ‖off-diagonal‖ / ‖diagonal‖ (0 in principal axes).
pub fn products_share(i: &M3) -> f64 {
    let mut off = 0.0;
    let mut on = 0.0;
    for (r, row) in i.iter().enumerate() {
        for (c, v) in row.iter().enumerate() {
            if r == c {
                on += v * v;
            } else {
                off += v * v;
            }
        }
    }
    off.sqrt() / on.sqrt().max(1e-300)
}

/// The principal axes (P's columns, signed and ordered as R's nearest), if every one of R's axes lies within
/// `within_deg` of one of them; else None.
pub fn snapped(r: &M3, p: &M3, within_deg: f64) -> Option<M3> {
    let cos = mat_mul(&transpose(r), p).map(|row| row.map(f64::abs));
    let order: [usize; 3] = std::array::from_fn(|i| {
        let mut best = 0;
        for j in 1..3 {
            if cos[i][j] > cos[i][best] {
                best = j;
            }
        }
        best
    });
    let distinct = order[0] != order[1] && order[1] != order[2] && order[0] != order[2];
    let least = (0..3).map(|i| cos[i][order[i]]).fold(f64::INFINITY, f64::min);
    if !distinct || least < within_deg.to_radians().cos() {
        return None;
    }
    let mut out: M3 = std::array::from_fn(|i| std::array::from_fn(|j| p[i][order[j]]));
    for j in 0..3 {
        let along: f64 = (0..3).map(|i| r[i][j] * out[i][j]).sum();
        let s = if along > 0.0 {
            1.0
        } else if along < 0.0 {
            -1.0
        } else {
            0.0
        };
        for row in out.iter_mut() {
            row[j] *= s;
        }
    }
    if rot::det(&out) < 0.0 {
        for row in out.iter_mut() {
            row[2] = -row[2];
        }
    }
    Some(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Torque {
    None,
    Body,  // held in the body's axes (turns with it)
    Space, // held in space's axes (a fixed push)
}

impl Torque {
    pub fn name(self) -> &'static str {
        match self {
            Torque::None => "None",
            Torque::Body => "Held in the body's axes (turns with it)",
            Torque::Space => "Held in space's axes (a fixed push)",
        }
    }
}

/// An advance's samples.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Samples {
    pub t: Vec<f64>,
    pub q: Vec<Q>,
    pub momentum: Vec<V3>, // L in space
    pub torque: Vec<V3>,   // τ in space, as it acted over the step ending at each sample
    pub work: Vec<f64>,    // J: the torque's work since the start
}

/// q̇ = ½ q ⊗ (0, w).
pub fn qdot(q: &Q, w: &V3) -> Q {
    let [a, b, c, d] = *q;
    let [x, y, z] = *w;
    [
        0.5 * (-b * x - c * y - d * z),
        0.5 * (a * x + c * z - d * y),
        0.5 * (a * y - b * z + d * x),
        0.5 * (a * z + b * y - c * x),
    ]
}

fn qnorm(q: &Q) -> f64 {
    q.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// The body about G, from ω (in the body's axes), turned by q.
#[derive(Clone, Debug)]
pub struct Tumbler {
    pub body: Body,
    pub torque: V3,
    pub held: Torque,
    pub torque_until: f64, // s: the torque acts while t is below it
    pub t: f64,
    pub q: Q,
    pub l: V3,
    pub work: f64,
    pub last_steps: usize,
    pub dropped: f64,
    pub i: M3,
    pub i_inv: M3,
    clock: StepClock,
    skipped: usize,
    lead: bool,
}

impl Tumbler {
    pub fn new(body: Body, omega: V3, q: Q) -> Self {
        let i = body.inertia();
        let l = mul(&matrix(&q), &mul(&i, &omega));
        Self {
            body,
            torque: [0.0; 3],
            held: Torque::None,
            torque_until: 0.0,
            t: 0.0,
            q,
            l,
            work: 0.0,
            last_steps: 0,
            dropped: 0.0,
            i,
            i_inv: inv(&i),
            clock: StepClock::default(),
            skipped: 0,
            lead: false,
        }
    }

    /// A live change of the body: L and the orientation kept; the energy's jump returned (J).
    pub fn set_body(&mut self, body: Body) -> f64 {
        let before = self.energy();
        self.body = body;
        self.i = body.inertia();
        self.i_inv = inv(&self.i);
        self.energy() - before
    }

    /// Apply the torque from now for `duration` s.
    pub fn kick(&mut self, duration: f64) {
        self.torque_until = self.t + duration;
        self.lead = self.skipped > 0;
    }

    /// ω in the body's axes now.
    pub fn body_rate(&self) -> V3 {
        mul(&self.i_inv, &mul(&transpose(&matrix(&self.q)), &self.l))
    }

    pub fn energy(&self) -> f64 {
        let w = self.body_rate();
        0.5 * dot(&w, &mul(&self.i, &w))
    }

    pub fn step_size(&self) -> f64 {
        let mut rate = rot::norm(&self.body_rate());
        if self.held != Torque::None && self.t < self.torque_until {
            let tau = rot::norm(&self.torque);
            let least = eigh(&self.i).0[0];
            rate = rate.max((tau / least).sqrt());
        }
        if rate == 0.0 {
            MAX_STEP
        } else {
            (2.0 * std::f64::consts::PI / rate / STEPS_PER_TURN as f64).min(MAX_STEP)
        }
    }

    fn torque_at(&self, on: bool, q: &Q) -> V3 {
        if self.held == Torque::None || !on {
            return [0.0; 3];
        }
        match self.held {
            Torque::Body => mul(&matrix(q), &self.torque),
            _ => self.torque,
        }
    }

    /// y = (q, L, W): q̇ = ½q ⊗ (0, ω), L̇ = τ, Ẇ = τ·ω.
    fn rates(&self, on: bool, y: &[f64; 8]) -> [f64; 8] {
        let q = [y[0], y[1], y[2], y[3]];
        let l = [y[4], y[5], y[6]];
        let b = matrix(&q);
        let w = mul(&self.i_inv, &mul(&transpose(&b), &l));
        let tau = self.torque_at(on, &q);
        let qd = qdot(&q, &w);
        let power = dot(&tau, &mul(&b, &w));
        [qd[0], qd[1], qd[2], qd[3], tau[0], tau[1], tau[2], power]
    }

    /// Keep every this many torque-free steps of size h.
    pub fn store_stride(&self, h: f64) -> usize {
        ((MAX_STEP / h + 1e-9) as usize).clamp(1, STEPS_PER_TURN / STORE_PER_TURN)
    }

    /// Step on by `duration` (`Tumbler.advance`): a sample a step (with `thin`, every `store_stride` torque-free).
    pub fn advance(&mut self, duration: f64, max_steps: usize, thin: bool) -> Samples {
        let h = self.step_size();
        let n = self.clock.steps(duration, h, max_steps.min(MAX_STEPS_PER_ADVANCE));
        self.last_steps = n;
        self.dropped = self.clock.dropped;
        let mut out = Samples::default();
        if n == 0 {
            return out;
        }
        let stride = if thin { self.store_stride(h) } else { 1 };
        let lead = thin && self.lead;
        self.lead = false;
        let mut y = [
            self.q[0], self.q[1], self.q[2], self.q[3], self.l[0], self.l[1], self.l[2], self.work,
        ];
        let mut t = self.t;
        let keep = |out: &mut Samples, t: f64, y: &[f64; 8], tau: V3| {
            out.t.push(t);
            out.q.push([y[0], y[1], y[2], y[3]]);
            out.momentum.push([y[4], y[5], y[6]]);
            out.torque.push(tau);
            out.work.push(y[7]);
        };
        if lead {
            keep(&mut out, t, &y, [0.0; 3]); // no torque acted over the step ending here
        }
        for _ in 0..n {
            let mut hh = h;
            if t < self.torque_until && self.torque_until < t + h {
                hh = self.torque_until - t; // the torque stops within this step: end it there
            }
            let on = t < self.torque_until;
            y = rk4_step(|z| self.rates(on, z), &y, hh);
            let qn = qnorm(&[y[0], y[1], y[2], y[3]]);
            for v in &mut y[..4] {
                *v /= qn;
            }
            t += hh;
            self.skipped += 1;
            if on || self.skipped >= stride {
                let tau = self.torque_at(on, &[y[0], y[1], y[2], y[3]]);
                keep(&mut out, t, &y, tau);
                self.skipped = 0;
            }
        }
        self.q = [y[0], y[1], y[2], y[3]];
        self.l = [y[4], y[5], y[6]];
        self.work = y[7];
        self.t = t;
        out
    }
}

/// The same torque-free run stepped three ways (`compare`), each against a fine reference.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Drift {
    pub t: Vec<f64>,
    pub matrix: Vec<f64>,
    pub euler: Vec<f64>,
    pub quaternion: Vec<f64>,
    pub orthogonality: Vec<f64>,
    pub length: Vec<f64>,
    pub lock: Vec<f64>,
}

fn skew(w: &V3) -> M3 {
    [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]]
}

/// The nearest rotation to B (U Vᵀ of its SVD).
fn nearest_rotation(b: &M3) -> M3 {
    let m = Mat::<f64>::from_fn(3, 3, |i, j| b[i][j]);
    let s = m.svd().expect("a 3 × 3 has its SVD");
    let uv = s.U() * s.V().transpose();
    std::array::from_fn(|i| std::array::from_fn(|j| uv[(i, j)]))
}

/// The angle (degrees) of the turn from rotation R to B (B made the nearest rotation first).
fn apart(b: &M3, r: &M3) -> f64 {
    let m = mat_mul(&transpose(&nearest_rotation(b)), r);
    let sine = (m[2][1] - m[1][2]).hypot(m[0][2] - m[2][0]).hypot(m[1][0] - m[0][1]);
    sine.atan2(m[0][0] + m[1][1] + m[2][2] - 1.0).to_degrees()
}

fn flat(m: &M3) -> [f64; 9] {
    std::array::from_fn(|k| m[k / 3][k % 3])
}

fn unflat(f: &[f64; 9]) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| f[3 * i + j]))
}

/// Step the torque-free body from q0 and ω for `duration` with RK4 at step h, three ways (`rigid_body.compare`).
pub fn compare(body: &Body, omega: &V3, q0: &Q, duration: f64, h: f64, fine: usize) -> Drift {
    let inertia = body.inertia();
    let i_inv = inv(&inertia);
    let n0 = qnorm(q0);
    let q0 = q0.map(|v| v / n0);
    let b0 = matrix(&q0);
    let l = mul(&b0, &mul(&inertia, omega));
    let rate = |b: &M3| mul(&i_inv, &mul(&transpose(b), &l));
    let n = ((duration / h).round() as usize).max(1);
    let mut d = Drift {
        t: (0..=n).map(|i| i as f64 * h).collect(),
        ..Drift::default()
    };
    let mut b = b0;
    let e = rot::to_euler(&b0);
    let mut angles = [e.0, e.1, e.2];
    let (mut q, mut raw, mut reference) = (q0, q0, q0);
    let mut euler_ok = true;
    let euler_rates = |y: &[f64; 3]| -> [f64; 3] {
        if !y.iter().all(|v| v.is_finite()) {
            return [f64::NAN; 3];
        }
        let be = rot::from_euler(y[0], y[1], y[2]);
        let r = rot::euler_rates(y[1], y[2], &rate(&be));
        [r.0, r.1, r.2]
    };
    let unit_rate = |p: &Q| {
        let np = qnorm(p);
        qdot(p, &rate(&matrix(&p.map(|v| v / np))))
    };
    for i in 0..=n {
        let r = matrix(&reference);
        d.matrix.push(apart(&b, &r));
        let btb = mat_mul(&transpose(&b), &b);
        d.orthogonality.push(
            (0..9)
                .map(|k| (btb[k / 3][k % 3] - EYE[k / 3][k % 3]).powi(2))
                .sum::<f64>()
                .sqrt(),
        );
        d.quaternion.push(apart(&matrix(&q), &r));
        d.length.push((qnorm(&raw) - 1.0).abs());
        let s = angles[1].sin();
        d.lock.push(if s.abs() > rot::LOCK {
            1.0 / s.abs()
        } else {
            f64::INFINITY
        });
        d.euler.push(if euler_ok {
            apart(&rot::from_euler(angles[0], angles[1], angles[2]), &r)
        } else {
            f64::NAN
        });
        if i == n {
            break;
        }
        b = unflat(&rk4_step(
            |f: &[f64; 9]| {
                let m = unflat(f);
                flat(&mat_mul(&m, &skew(&rate(&m))))
            },
            &flat(&b),
            h,
        ));
        if euler_ok {
            angles = rk4_step(euler_rates, &angles, h);
            euler_ok = angles.iter().all(|v| v.is_finite());
        }
        q = rk4_step(unit_rate, &q, h);
        let nq = qnorm(&q);
        q = q.map(|v| v / nq);
        raw = rk4_step(unit_rate, &raw, h);
        for _ in 0..fine {
            reference = rk4_step(|p: &Q| qdot(p, &rate(&matrix(p))), &reference, h / fine as f64);
            let nr = qnorm(&reference);
            reference = reference.map(|v| v / nr);
        }
    }
    d
}
