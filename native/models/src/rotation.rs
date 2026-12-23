//! A rigid body's orientation and its equations of motion at one instant: `core/rotation.py`, which this mirrors
//! (its docstring has the rules). An orientation is a unit quaternion q = (w, x, y, z), body to space (`matrix`: its
//! columns the body's axes in space); written four ways: the matrix, Euler's z-x-z angles (`to_euler`,
//! `from_euler`, their rates `euler_rates`), the quaternion and its axis and angle (`quaternion`, `axis_angle`;
//! `multiply` composes turns), and a 4 × 4 homogeneous transform (`homogeneous`). `snapshot` writes the transport
//! theorem dL/dt|axes + Ω × L = τ at one sample, in any axes. A frame's axes are given as rows: row i is axis i in
//! space.

pub type V3 = [f64; 3];
pub type M3 = [[f64; 3]; 3];
pub type Q = [f64; 4];

pub const LOCK: f64 = 1e-6; // sin θ below this: the Euler angles' φ and ψ turn about the same axis (gimbal lock)
pub const EYE: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

pub fn dot(a: &V3, b: &V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn norm(a: &V3) -> f64 {
    dot(a, a).sqrt()
}

pub fn cross(a: &V3, b: &V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn mul(a: &M3, v: &V3) -> V3 {
    std::array::from_fn(|i| dot(&a[i], v))
}

pub fn mat_mul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

pub fn transpose(a: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}

pub fn det(a: &M3) -> f64 {
    dot(&a[0], &cross(&a[1], &a[2]))
}

/// a⁻¹ (by its cofactors).
pub fn inv(a: &M3) -> M3 {
    let d = det(a);
    let c = |i: usize, j: usize| {
        let (r0, r1) = ((i + 1) % 3, (i + 2) % 3);
        let (c0, c1) = ((j + 1) % 3, (j + 2) % 3);
        a[r0][c0] * a[r1][c1] - a[r0][c1] * a[r1][c0]
    };
    std::array::from_fn(|i| std::array::from_fn(|j| c(j, i) / d))
}

/// The rotation matrix of the quaternion q (unit, or not: the formula as written), body to space.
pub fn matrix(q: &Q) -> M3 {
    let [w, x, y, z] = *q;
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// The rotation matrix of a turn by `angle` about space's axis `axis` (0, 1, 2: x, y, z).
pub fn about(axis: usize, angle: f64) -> M3 {
    let (s, c) = angle.sin_cos();
    let (i, j) = [(1, 2), (2, 0), (0, 1)][axis];
    let mut r = EYE;
    r[i][i] = c;
    r[j][j] = c;
    r[i][j] = -s;
    r[j][i] = s;
    r
}

/// B from Euler's z-x-z angles: R_z(φ) R_x(θ) R_z(ψ).
pub fn from_euler(phi: f64, theta: f64, psi: f64) -> M3 {
    mat_mul(&mat_mul(&about(2, phi), &about(0, theta)), &about(2, psi))
}

/// φ, θ, ψ (rad; θ in [0, π]) from B, and whether they're locked (sin θ = 0: ψ taken as 0).
pub fn to_euler(b: &M3) -> (f64, f64, f64, bool) {
    let theta = b[2][2].clamp(-1.0, 1.0).acos();
    if theta.sin() < LOCK {
        return (b[1][0].atan2(b[0][0]), theta, 0.0, true);
    }
    (b[0][2].atan2(-b[1][2]), theta, b[2][0].atan2(b[2][1]), false)
}

/// φ̇, θ̇, ψ̇ from ω in the body's axes (φ̇ infinite at the lock).
pub fn euler_rates(theta: f64, psi: f64, w: &V3) -> (f64, f64, f64) {
    let s = theta.sin();
    let across = w[0] * psi.sin() + w[1] * psi.cos();
    let phi_dot = if s.abs() > LOCK {
        across / s
    } else if across != 0.0 {
        f64::INFINITY.copysign(across)
    } else {
        0.0
    };
    (
        phi_dot,
        w[0] * psi.cos() - w[1] * psi.sin(),
        w[2] - phi_dot * theta.cos(),
    )
}

/// The unit quaternion (w ≥ 0) of a rotation matrix (Shepperd's: from its largest term).
pub fn quaternion(b: &M3) -> Q {
    let t = b[0][0] + b[1][1] + b[2][2];
    let terms = [t, b[0][0], b[1][1], b[2][2]];
    let mut k = 0;
    for (i, v) in terms.iter().enumerate() {
        if *v > terms[k] {
            k = i; // np.argmax: the first of the largest
        }
    }
    let mut q = [0.0; 4];
    if k == 0 {
        let w = 0.5 * (1.0 + t).sqrt();
        q = [
            w,
            (b[2][1] - b[1][2]) / (4.0 * w),
            (b[0][2] - b[2][0]) / (4.0 * w),
            (b[1][0] - b[0][1]) / (4.0 * w),
        ];
    } else {
        let i = k - 1;
        let (j, m) = ((i + 1) % 3, (i + 2) % 3);
        let r = 0.5 * (1.0 + 2.0 * b[i][i] - t).max(0.0).sqrt();
        q[0] = (b[m][j] - b[j][m]) / (4.0 * r);
        q[1 + i] = r;
        q[1 + j] = (b[j][i] + b[i][j]) / (4.0 * r);
        q[1 + m] = (b[m][i] + b[i][m]) / (4.0 * r);
    }
    if q[0] < 0.0 { q.map(|v| -v) } else { q }
}

/// Hamilton's product p ⊗ q: the turn q, then p.
pub fn multiply(p: &Q, q: &Q) -> Q {
    let [a, b, c, d] = *p;
    let [e, f, g, h] = *q;
    [
        a * e - b * f - c * g - d * h,
        a * f + b * e + c * h - d * g,
        a * g - b * h + c * e + d * f,
        a * h + b * g - c * f + d * e,
    ]
}

/// The angle χ (0 to π) and unit axis n of the turn q (x for no turn).
pub fn axis_angle(q: &Q) -> (f64, V3) {
    let q = if q[0] < 0.0 { q.map(|v| -v) } else { *q };
    let v = [q[1], q[2], q[3]];
    let half = norm(&v).atan2(q[0]);
    let s = half.sin();
    let axis = if s > 1e-12 { v.map(|c| c / s) } else { [1.0, 0.0, 0.0] };
    (2.0 * half, axis)
}

/// The 4 × 4 transform [[B, t], [0 0 0 1]].
pub fn homogeneous(b: &M3, t: &V3) -> [[f64; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for i in 0..3 {
        out[i][..3].copy_from_slice(&b[i]);
        out[i][3] = t[i];
    }
    out[3][3] = 1.0;
    out
}

/// How a frame's axes turn: fixed in space, fixed in the body (Ω = ω), or some other way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turning {
    Fixed,
    Body,
    Other,
}

/// The equations of motion at one instant, in a frame's axes (`rotation.Snapshot`).
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    pub t: f64,
    pub turning: Turning,
    pub orientation: M3, // B
    pub frame: M3,       // A
    pub body_inertia: M3,
    pub inertia: M3, // in the frame's axes
    pub omega: V3,
    pub momentum: V3,
    pub rate: V3,       // d/dt of L's components in these axes
    pub frame_rate: V3, // Ω
    pub torque: V3,
}

impl Snapshot {
    /// AᵀB: the body's axes in the frame's (columns).
    pub fn turn(&self) -> M3 {
        mat_mul(&transpose(&self.frame), &self.orientation)
    }

    /// Ω × L.
    pub fn carried(&self) -> V3 {
        cross(&self.frame_rate, &self.momentum)
    }

    /// How far rate + Ω × L is from τ, over the larger of the three.
    pub fn mismatch(&self) -> f64 {
        let carried = self.carried();
        let lhs: V3 = std::array::from_fn(|i| self.rate[i] + carried[i]);
        let big = |v: &V3| v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let scale = big(&lhs).max(big(&self.torque)).max(big(&carried)).max(1e-300);
        let off: V3 = std::array::from_fn(|i| lhs[i] - self.torque[i]);
        big(&off) / scale
    }
}

/// The equations at sample `k` of a run's evenly spaced samples (`rotation.snapshot`): `body` and `axes` the body's
/// and the frame's axes as rows, L and τ in space, I_body in the body's axes; a frame turning its own way gives
/// `frame_rate`, Ω in space from ω in space.
#[allow(clippy::too_many_arguments)]
pub fn snapshot(
    t: &[f64],
    body: &[M3],
    axes: &[M3],
    momentum: &[V3],
    torque: &[V3],
    body_inertia: &M3,
    turning: Turning,
    k: usize,
    frame_rate: Option<&dyn Fn(&V3) -> V3>,
) -> Snapshot {
    let n = t.len();
    let reach = 2.min(k).min(n - 1 - k);
    let (lo, hi) = if reach > 0 {
        (k - reach, k + reach)
    } else {
        (k.saturating_sub(1), (k + 1).min(n - 1))
    };
    let parts: Vec<V3> = (lo..=hi).map(|i| mul(&axes[i], &momentum[i])).collect();
    let rate: V3 = if reach == 2 {
        std::array::from_fn(|c| {
            (8.0 * (parts[3][c] - parts[1][c]) - (parts[4][c] - parts[0][c])) / (3.0 * (t[hi] - t[lo]))
        })
    } else if hi > lo {
        let last = parts.len() - 1;
        std::array::from_fn(|c| (parts[last][c] - parts[0][c]) / (t[hi] - t[lo]))
    } else {
        [0.0; 3]
    };
    let (b, a) = (transpose(&body[k]), transpose(&axes[k]));
    let (bt, at) = (body[k], axes[k]);
    let omega = mul(&b, &mul(&inv(body_inertia), &mul(&bt, &momentum[k]))); // in space
    let spin = match turning {
        Turning::Fixed => [0.0; 3],
        Turning::Body => omega,
        Turning::Other => frame_rate.expect("a frame that turns its own way says how")(&omega),
    };
    let turn = mat_mul(&at, &b);
    Snapshot {
        t: t[k],
        turning,
        orientation: b,
        frame: a,
        body_inertia: *body_inertia,
        inertia: mat_mul(&mat_mul(&turn, body_inertia), &transpose(&turn)),
        omega: mul(&at, &omega),
        momentum: mul(&at, &momentum[k]),
        rate,
        frame_rate: mul(&at, &spin),
        torque: mul(&at, &torque[k]),
    }
}

/// Screen (x, y) of a point, z up: turned by `yaw` about z, looked at from `pitch` above.
pub fn project_z_up(p: &V3, yaw: f64, pitch: f64) -> (f64, f64) {
    let (sy, cy) = yaw.sin_cos();
    (
        p[0] * cy - p[1] * sy,
        p[2] * pitch.cos() + (p[0] * sy + p[1] * cy) * pitch.sin(),
    )
}

/// Screen (x, y) of a point (lateral x, vertical y, axial z): turned by `yaw` about the vertical, tipped by `pitch`.
pub fn project_y_up(p: &V3, yaw: f64, pitch: f64) -> (f64, f64) {
    let (sy, cy) = yaw.sin_cos();
    (
        p[0] * cy + p[2] * sy,
        p[1] * pitch.cos() - (-p[0] * sy + p[2] * cy) * pitch.sin(),
    )
}
