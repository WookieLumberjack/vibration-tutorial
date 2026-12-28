//! A rigid body on resilient mounts: `core/rigid_mounts.py`, which this mirrors (its docstring has the physics).
//!
//! A uniform box (`Body`) on `Mount`s, each K_m = k_s I + (k_a − k_s) a aᵀ at r from the center of mass, its end
//! moving T q = u + θ × r: K = Σ Tᵀ K_m T, M = diag(m, m, m, I), the six modes (`modes`) and each mode's kinetic
//! energy split among the coordinates; the elastic center (`elastic_centre`, `plane_centres`); the page's four
//! mounts (`Layout`) with the roll plane's center and the focal tilt in closed form; the disc it carries (`Drive`):
//! an unbalance turning or a torque about the crank, the disc's spin's gyroscopic G(Ω); the steady response over the
//! speed (`spectrum`), and live, the state space (`live_system`), the load at each instant (`loads_in_time`), the
//! modes with the spin (`spinning_modes`) and a live change's state (`carry`).
//!
//! Working on it: each function mirrors its Python; `tests/rigid_mounts.rs` holds them to
//! `tests/golden/rigid_mounts.json`.

use faer::linalg::solvers::{Solve, SolveLstsq};
use faer::{Mat as FMat, c64};
use vib_kernels::linalg::Mat;

use crate::Result;
use crate::chain::change_masses;
use crate::modal::normal_modes;

pub const DOF: [&str; 6] = ["x", "y", "z", "roll", "pitch", "yaw"];
pub const TWO_PI: f64 = 2.0 * std::f64::consts::PI;
pub const SAME_FREQUENCY: f64 = 1e-6; // relative: modes this close share a frequency, and are told apart by the still ones

type V3 = [f64; 3];

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// [r]×: [r]× v = r × v.
pub fn cross_matrix(r: V3) -> [[f64; 3]; 3] {
    let [x, y, z] = r;
    [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]]
}

/// A uniform box, its center of mass at the origin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    pub mass: f64,   // kg
    pub length: f64, // m, along x
    pub width: f64,  // m, along y
    pub height: f64, // m, along z
}

impl Default for Body {
    fn default() -> Self {
        Self {
            mass: 20.0,
            length: 0.6,
            width: 0.5,
            height: 0.6,
        }
    }
}

impl Body {
    /// (I_xx, I_yy, I_zz) about the center of mass (kg·m²).
    pub fn inertia(&self) -> V3 {
        let (m, a, b, c) = (self.mass, self.length, self.width, self.height);
        [
            m * (b * b + c * c) / 12.0,
            m * (a * a + c * c) / 12.0,
            m * (a * a + b * b) / 12.0,
        ]
    }

    /// diag(m, m, m, I_xx, I_yy, I_zz).
    pub fn mass_diagonal(&self) -> [f64; 6] {
        let i = self.inertia();
        [self.mass, self.mass, self.mass, i[0], i[1], i[2]]
    }

    pub fn mass_matrix(&self) -> Mat {
        diag(&self.mass_diagonal())
    }
}

fn diag(d: &[f64]) -> Mat {
    let mut m = Mat::zeros(d.len(), d.len());
    for (i, v) in d.iter().enumerate() {
        m.set(i, i, *v);
    }
    m
}

/// A spring at `position` (m, from the center of mass): `axial` along its unit `axis`, `shear` across it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mount {
    pub position: V3,
    pub axial: f64, // N/m
    pub shear: f64, // N/m
    pub axis: V3,
}

impl Mount {
    /// K_m = k_s I + (k_a − k_s) a aᵀ (3 × 3).
    pub fn stiffness(&self) -> [[f64; 3]; 3] {
        let a = self.axis;
        let mut k = [[0.0; 3]; 3];
        for (i, row) in k.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = (self.axial - self.shear) * a[i] * a[j] + if i == j { self.shear } else { 0.0 };
            }
        }
        k
    }

    /// T (3 × 6): the mount's end moves T q, q = (u, θ) about the point `about`.
    pub fn transform(&self, about: V3) -> [[f64; 6]; 3] {
        let r = [
            self.position[0] - about[0],
            self.position[1] - about[1],
            self.position[2] - about[2],
        ];
        let c = cross_matrix(r);
        let mut t = [[0.0; 6]; 3];
        for i in 0..3 {
            t[i][i] = 1.0;
            for j in 0..3 {
                t[i][3 + j] = -c[i][j];
            }
        }
        t
    }

    /// K_m T (3 × 6), about the center of mass.
    pub fn force_map(&self) -> [[f64; 6]; 3] {
        let (k, t) = (self.stiffness(), self.transform([0.0; 3]));
        let mut out = [[0.0; 6]; 3];
        for i in 0..3 {
            for j in 0..6 {
                out[i][j] = (0..3).map(|l| k[i][l] * t[l][j]).sum();
            }
        }
        out
    }
}

/// K = Σ Tᵀ K_m T (6 × 6), its coordinates about the point `about`.
pub fn stiffness_matrix(mounts: &[Mount], about: V3) -> Mat {
    let mut out = Mat::zeros(6, 6);
    for m in mounts {
        let (t, k) = (m.transform(about), m.stiffness());
        let kt: [[f64; 6]; 3] =
            std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|l| k[i][l] * t[l][j]).sum()));
        for (i, j) in (0..6).flat_map(|i| (0..6).map(move |j| (i, j))) {
            let v: f64 = t.iter().zip(&kt).map(|(tl, kl)| tl[i] * kl[j]).sum();
            out.set(i, j, out.at(i, j) + v);
        }
    }
    out
}

/// The six modes: frequencies (Hz, ascending), shapes (6 × 6, columns, mass-normalized) and the kinetic energy's
/// split among x, y, z, roll, pitch, yaw (rows the coordinates, columns the modes).
#[derive(Clone)]
pub struct Modes {
    pub frequencies: Vec<f64>,
    pub shapes: Mat,
    pub energy: Mat,
}

/// 'roll 97 %, y 3 %': the coordinates with at least 1 % of a mode's kinetic energy, most first.
fn share_name(share: &[f64]) -> String {
    let mut order: Vec<usize> = (0..share.len()).collect();
    // numpy's argsort (a stable sort, ascending) read backwards: ties last index first
    order.sort_by(|a, b| share[*a].total_cmp(&share[*b]));
    order.reverse();
    order
        .into_iter()
        .filter(|i| share[*i] >= 0.01)
        .map(|i| format!("{} {} %", DOF[i], crate::text::fixed(100.0 * share[i], 0)))
        .collect::<Vec<_>>()
        .join(", ")
}

impl Modes {
    /// The coordinate with most of a mode's kinetic energy.
    pub fn dominant(&self, mode: usize) -> usize {
        let mut best = 0;
        for i in 0..6 {
            if self.energy.at(i, mode) > self.energy.at(best, mode) {
                best = i;
            }
        }
        best
    }

    pub fn name(&self, mode: usize) -> String {
        share_name(&(0..6).map(|i| self.energy.at(i, mode)).collect::<Vec<_>>())
    }
}

/// The rigid body's six modes on its mounts.
pub fn modes(body: &Body, mounts: &[Mount]) -> Result<Modes> {
    let m = body.mass_matrix();
    let (lam, phi) = normal_modes(&stiffness_matrix(mounts, [0.0; 3]), &m, None, false)?;
    let d = body.mass_diagonal();
    let mut energy = Mat::zeros(6, 6);
    for c in 0..6 {
        let kinetic: Vec<f64> = d
            .iter()
            .enumerate()
            .map(|(i, di)| di * phi.at(i, c) * phi.at(i, c))
            .collect();
        let total: f64 = kinetic.iter().sum();
        for (i, e) in kinetic.iter().enumerate() {
            energy.set(i, c, e / total);
        }
    }
    Ok(Modes {
        frequencies: lam.iter().map(|l| l.max(0.0).sqrt() / TWO_PI).collect(),
        shapes: phi,
        energy,
    })
}

/// K's translation–rotation block (3 × 3) about the point `about`.
pub fn coupling(mounts: &[Mount], about: V3) -> [[f64; 3]; 3] {
    let k = stiffness_matrix(mounts, about);
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = k.at(i, 3 + j);
        }
    }
    out
}

fn flat(c: &[[f64; 3]; 3]) -> [f64; 9] {
    let mut out = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            out[3 * i + j] = c[i][j];
        }
    }
    out
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// The point about which the coupling block vanishes (least squares, as it is linear in the point), and the
/// coupling left there over the coupling about the origin (0 where there is a true elastic center).
pub fn elastic_centre(mounts: &[Mount]) -> (V3, f64) {
    let base = flat(&coupling(mounts, [0.0; 3]));
    let a = FMat::<f64>::from_fn(9, 3, |r, c| {
        let mut e = [0.0; 3];
        e[c] = 1.0;
        flat(&coupling(mounts, e))[r] - base[r]
    });
    let b = FMat::<f64>::from_fn(9, 1, |r, _| -base[r]);
    let x = lstsq(&a, &b);
    let point = [x[(0, 0)], x[(1, 0)], x[(2, 0)]];
    let left = norm(&flat(&coupling(mounts, point)));
    let whole = norm(&base);
    (point, if whole > 0.0 { left / whole } else { 0.0 })
}

/// The least-squares, least-norm solution of A X = B (numpy's `lstsq`, rcond at its default): through A's SVD,
/// singular values under max(m, n) ε s₀ left out.
fn lstsq(a: &FMat<f64>, b: &FMat<f64>) -> FMat<f64> {
    let svd = a.thin_svd().expect("an SVD");
    let (u, s, v) = (svd.U(), svd.S(), svd.V());
    let k = s.dim();
    let top = (0..k).map(|i| s[i]).fold(0.0f64, f64::max);
    let cut = top * a.nrows().max(a.ncols()) as f64 * f64::EPSILON;
    let mut x = FMat::<f64>::zeros(a.ncols(), b.ncols());
    for i in 0..k {
        if s[i] <= cut {
            continue;
        }
        for c in 0..b.ncols() {
            let beta: f64 = (0..a.nrows()).map(|r| u[(r, i)] * b[(r, c)]).sum::<f64>() / s[i];
            for r in 0..a.ncols() {
                x[(r, c)] += v[(r, i)] * beta;
            }
        }
    }
    x
}

/// Each plane's elastic center: the roll plane's height z (K's y–roll entry vanishes about it) and the pitch
/// plane's (x, z) (its x–pitch and z–pitch entries vanish); NaN where a plane has none.
pub fn plane_centres(mounts: &[Mount]) -> (f64, (f64, f64)) {
    let entry = |p: V3, i: usize, j: usize| stiffness_matrix(mounts, p).at(i, j);
    let (origin, ez, ex) = ([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    let a0 = entry(origin, 1, 3);
    let slope = entry(ez, 1, 3) - a0;
    let roll = if slope != 0.0 { -a0 / slope } else { f64::NAN };
    let mut rows = Vec::new();
    for i in [0, 2] {
        let b0 = entry(origin, i, 4);
        rows.push((entry(ex, i, 4) - b0, entry(ez, i, 4) - b0, -b0));
    }
    let a = [[rows[0].0, rows[0].1], [rows[1].0, rows[1].1]];
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    let big = a.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
    if det.abs() < 1e-12 * big * big {
        return (roll, (f64::NAN, f64::NAN));
    }
    let (b0, b1) = (rows[0].2, rows[1].2);
    let x = (b0 * a[1][1] - a[0][1] * b1) / det;
    let z = (a[0][0] * b1 - a[1][0] * b0) / det;
    (roll, (x, z))
}

/// One quantity swept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sweep {
    Drop,
    Tilt,
    Offset,
    Shear,
}

impl Sweep {
    pub const ALL: [Sweep; 4] = [Sweep::Drop, Sweep::Tilt, Sweep::Offset, Sweep::Shear];

    pub fn label(self) -> &'static str {
        match self {
            Sweep::Drop => "Mounts' drop below the center of mass",
            Sweep::Tilt => "Mounts' tilt",
            Sweep::Offset => "Center of mass's offset",
            Sweep::Shear => "Shear over axial stiffness",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Sweep::Drop => "DROP",
            Sweep::Tilt => "TILT",
            Sweep::Offset => "OFFSET",
            Sweep::Shear => "SHEAR",
        }
    }
}

/// Four mounts under a box: at (±span − offset, ±track, −drop), each tilted toward the middle in y–z.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layout {
    pub body: Body,
    pub span: f64,        // m, half the mounts' spacing along x
    pub track: f64,       // m, half the spacing along y
    pub drop: f64,        // m, how far below the center of mass they sit
    pub offset: f64,      // m, how far the center of mass sits ahead (+x) of the mounts' middle
    pub tilt: f64,        // rad, each mount's axis leaning toward the middle
    pub stiffness: f64,   // N/m, each mount's along its axis
    pub shear_ratio: f64, // k_s/k_a
    pub zeta: f64,        // each mount's damper, C_m = βK_m, set so a pure bounce has this damping ratio
}

impl Default for Layout {
    fn default() -> Self {
        Self {
            body: Body::default(),
            span: 0.25,
            track: 0.12,
            drop: 0.0,
            offset: 0.0,
            tilt: 0.0,
            stiffness: 50e3,
            shear_ratio: 0.25,
            zeta: 0.0,
        }
    }
}

impl Layout {
    pub fn mounts(&self) -> [Mount; 4] {
        let (s, c) = self.tilt.sin_cos();
        let mut out = [Mount {
            position: [0.0; 3],
            axial: 0.0,
            shear: 0.0,
            axis: [0.0, 0.0, 1.0],
        }; 4];
        let mut k = 0;
        for sx in [1.0, -1.0] {
            for sy in [1.0, -1.0] {
                out[k] = Mount {
                    position: [sx * self.span - self.offset, sy * self.track, -self.drop],
                    axial: self.stiffness,
                    shear: self.shear_ratio * self.stiffness,
                    axis: [0.0, -sy * s, c], // up and in: the pair's axes meet above the middle
                };
                k += 1;
            }
        }
        out
    }

    pub fn modes(&self) -> Result<Modes> {
        modes(&self.body, &self.mounts())
    }

    /// β (s), each mount's damper over its spring: 2ζ/ω_b, ω_b = √(4k_a/m) the box's bounce on level mounts.
    pub fn beta(&self) -> f64 {
        2.0 * self.zeta / (4.0 * self.stiffness / self.body.mass).sqrt()
    }

    /// C = βK: the mounts' dampers, each along with its spring.
    pub fn damping(&self) -> Mat {
        let k = stiffness_matrix(&self.mounts(), [0.0; 3]);
        k.combine(self.beta(), &k, 0.0)
    }

    /// The roll plane's elastic center's height (m) above the mounts.
    pub fn roll_centre(&self) -> f64 {
        let (s, c) = self.tilt.sin_cos();
        let (ka, ks) = (self.stiffness, self.shear_ratio * self.stiffness);
        self.track * (ka - ks) * s * c / (ka * s * s + ks * c * c)
    }

    /// The tilt (rad) that puts the roll plane's elastic center at the center of mass: NaN if none, 0 if level.
    pub fn focus_tilt(&self) -> f64 {
        let (h, t, rho) = (self.drop, self.track, self.shear_ratio);
        if h <= 0.0 {
            return 0.0;
        }
        let disc = (t * (1.0 - rho)).powi(2) - 4.0 * h * h * rho;
        if disc < 0.0 {
            return f64::NAN;
        }
        ((t * (1.0 - rho) - disc.sqrt()) / (2.0 * h)).atan()
    }

    /// The layout with one quantity swept (lengths in m, the tilt in rad).
    pub fn with(&self, sweep: Sweep, value: f64) -> Layout {
        let mut out = *self;
        match sweep {
            Sweep::Drop => out.drop = value,
            Sweep::Tilt => out.tilt = value,
            Sweep::Offset => out.offset = value,
            Sweep::Shear => out.shear_ratio = value,
        }
        out
    }
}

/// A sweep's six frequencies and dominant coordinates, a row a value.
pub type Swept = (Vec<[f64; 6]>, Vec<[usize; 6]>);

/// The six frequencies (Hz, a row a value, ascending) and each mode's dominant coordinate as one quantity changes.
pub fn sweep(layout: &Layout, which: Sweep, values: &[f64]) -> Result<Swept> {
    let (mut freqs, mut dominant) = (Vec::new(), Vec::new());
    for v in values {
        let m = layout.with(which, *v).modes()?;
        let mut f = [0.0; 6];
        let mut d = [0; 6];
        for j in 0..6 {
            f[j] = m.frequencies[j];
            d[j] = m.dominant(j);
        }
        freqs.push(f);
        dominant.push(d);
    }
    Ok((freqs, dominant))
}

// ------------------------------------------------------------------ the forced response

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Excitation {
    Unbalance,
    Torque,
}

crate::plain_by_name!(Excitation, |n: &str| Some(if n == "TORQUE" {
    Excitation::Torque
} else {
    Excitation::Unbalance
}));

impl Excitation {
    pub const ALL: [Excitation; 2] = [Excitation::Unbalance, Excitation::Torque];

    pub fn label(self) -> &'static str {
        match self {
            Excitation::Unbalance => "A rotating unbalance",
            Excitation::Torque => "A torque about the crank",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Excitation::Unbalance => "UNBALANCE",
            Excitation::Torque => "TORQUE",
        }
    }
}

/// What the machine does to itself at `rpm`: an unbalance m_e e turning about the crank axis through `at`, or a
/// torque T cos(nΩt) about it; the crank axis in the x–z plane, `crank` (rad) up from x.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drive {
    pub kind: Excitation,
    pub rpm: f64,
    pub unbalance: f64, // kg·m, m_e e
    pub at: V3,         // m, where the unbalance turns, from the center of mass
    pub torque: f64,    // N·m
    pub order: u32,
    pub crank: f64,        // rad
    pub spin_inertia: f64, // kg·m², J_p
}

impl Default for Drive {
    fn default() -> Self {
        Self {
            kind: Excitation::Unbalance,
            rpm: 1500.0,
            unbalance: 0.002,
            at: [0.1, 0.0, 0.1],
            torque: 10.0,
            order: 2,
            crank: 0.0,
            spin_inertia: 0.0,
        }
    }
}

impl Drive {
    /// n, the crank axis.
    pub fn axis(&self) -> V3 {
        [self.crank.cos(), 0.0, self.crank.sin()]
    }

    fn speed(&self, rpm: Option<f64>) -> f64 {
        rpm.unwrap_or(self.rpm) * TWO_PI / 60.0
    }

    /// ω (rad/s) the load turns at: Ω for the unbalance, nΩ for the torque.
    pub fn frequency(&self, rpm: Option<f64>) -> f64 {
        let speed = self.speed(rpm);
        match self.kind {
            Excitation::Unbalance => speed,
            Excitation::Torque => f64::from(self.order) * speed,
        }
    }

    /// The generalized force Q (6, complex; the load is Re(Q e^{iωt})) about the center of mass.
    pub fn load(&self, rpm: Option<f64>) -> [c64; 6] {
        let n = self.axis();
        let mut q = [c64::new(0.0, 0.0); 6];
        if self.kind == Excitation::Torque {
            for i in 0..3 {
                q[3 + i] = c64::new(self.torque * n[i], 0.0);
            }
            return q;
        }
        let speed = self.speed(rpm);
        let u = [0.0, 1.0, 0.0];
        let v = cross(n, u);
        let s = self.unbalance * speed * speed;
        let f: [c64; 3] = std::array::from_fn(|i| c64::new(s * u[i], -s * v[i]));
        let r = self.at;
        let moment = [
            r[1] * f[2] - r[2] * f[1],
            r[2] * f[0] - r[0] * f[2],
            r[0] * f[1] - r[1] * f[0],
        ];
        q[..3].copy_from_slice(&f);
        q[3..].copy_from_slice(&moment);
        q
    }

    /// G (6 × 6, skew): the disc's spin h = J_pΩn puts −[h]×θ' in the rotations' equations.
    pub fn gyroscopic(&self, rpm: Option<f64>) -> Mat {
        let h = self.spin_inertia * self.speed(rpm);
        let n = self.axis();
        let c = cross_matrix([h * n[0], h * n[1], h * n[2]]);
        let mut g = Mat::zeros(6, 6);
        for (i, row) in c.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                g.set(3 + i, 3 + j, -v);
            }
        }
        g
    }
}

/// The largest |Re(f e^{iωt})| over a cycle of a complex vector f = a + ib: the larger principal value of [a b].
pub fn amplitude(f: &[c64; 3]) -> f64 {
    let aa: f64 = f.iter().map(|x| x.re * x.re).sum();
    let bb: f64 = f.iter().map(|x| x.im * x.im).sum();
    let ab: f64 = f.iter().map(|x| x.re * x.im).sum();
    (0.5 * (aa + bb + ((aa - bb).powi(2) + 4.0 * ab * ab).sqrt())).sqrt()
}

/// The forced response over a range of speeds: each mount's force and the floor's total (N, amplitudes), and the
/// load's own force (the floor's if the machine were bolted down).
#[derive(Clone, Debug)]
pub struct Spectrum {
    pub rpm: Vec<f64>,
    pub mounts: Vec<[f64; 4]>,
    pub total: Vec<f64>,
    pub applied: Vec<f64>,
}

/// The forced response at every speed in `rpm`: Z = K(1 + iη + iωβ) + iωG(Ω) − ω²M, each mount's force on the floor
/// K_m(1 + iη + iωβ)T q.
pub fn spectrum(layout: &Layout, loss: f64, drive: &Drive, rpm: &[f64]) -> Spectrum {
    let mounts = layout.mounts();
    let k = stiffness_matrix(&mounts, [0.0; 3]);
    let m = layout.body.mass_diagonal();
    let g1 = drive.gyroscopic(Some(60.0 / TWO_PI));
    let unit = drive.load(Some(60.0 / TWO_PI));
    let beta = layout.beta();
    let maps: Vec<[[f64; 6]; 3]> = mounts.iter().map(Mount::force_map).collect();
    let mut out = Spectrum {
        rpm: rpm.to_vec(),
        mounts: Vec::new(),
        total: Vec::new(),
        applied: Vec::new(),
    };
    for &r in rpm {
        let speed = r * TWO_PI / 60.0;
        let (q_load, omega) = match drive.kind {
            Excitation::Torque => (drive.load(None), f64::from(drive.order) * speed),
            Excitation::Unbalance => (unit.map(|x| x * (speed * speed)), speed),
        };
        let rubber = c64::new(1.0, loss + omega * beta);
        let z = FMat::<c64>::from_fn(6, 6, |i, j| {
            let mut v = rubber * k.at(i, j) + c64::new(0.0, omega * speed * g1.at(i, j));
            if i == j {
                v -= omega * omega * m[i];
            }
            v
        });
        let rhs = FMat::<c64>::from_fn(6, 1, |i, _| q_load[i]);
        let q = z.partial_piv_lu().solve(&rhs);
        let mut per = [0.0; 4];
        let mut sum = [c64::new(0.0, 0.0); 3];
        for (mi, map) in maps.iter().enumerate() {
            let f: [c64; 3] = std::array::from_fn(|i| rubber * (0..6).map(|j| map[i][j] * q[(j, 0)]).sum::<c64>());
            per[mi] = amplitude(&f);
            for i in 0..3 {
                sum[i] += f[i];
            }
        }
        out.mounts.push(per);
        out.total.push(amplitude(&sum));
        out.applied.push(amplitude(&[q_load[0], q_load[1], q_load[2]]));
    }
    out
}

/// How hard the load drives each mode: |φ_jᵀ Q| over the largest.
pub fn participation(modes: &Modes, load: &[c64; 6]) -> [f64; 6] {
    let drive: [f64; 6] = std::array::from_fn(|j| (0..6).map(|i| load[i] * modes.shapes.at(i, j)).sum::<c64>().norm());
    let top = drive.iter().fold(0.0f64, |m, v| m.max(*v));
    if top > 0.0 { drive.map(|d| d / top) } else { drive }
}

/// The torque roll axis: I⁻¹n, a unit vector.
pub fn torque_roll_axis(body: &Body, axis: V3) -> V3 {
    let i = body.inertia();
    let a = [axis[0] / i[0], axis[1] / i[1], axis[2] / i[2]];
    let n = norm(&a);
    a.map(|v| v / n)
}

// ------------------------------------------------------------------ live: stepped in time

/// z' = A z + B Q, z = (q, q'); the mounts' forces on the floor are D z (12: mount i's rows 3i to 3i + 2).
#[derive(Clone)]
pub struct LiveSystem {
    pub a: Mat,
    pub b: Mat,
    pub d: Mat,
}

/// The box on its mounts as a state space, the disc spinning at `rpm`: M q'' + (C + G(Ω))q' + Kq = Q.
pub fn live_system(layout: &Layout, drive: &Drive, rpm: f64) -> LiveSystem {
    let mounts = layout.mounts();
    let k = stiffness_matrix(&mounts, [0.0; 3]);
    let m = layout.body.mass_diagonal();
    let beta = layout.beta();
    let g = drive.gyroscopic(Some(rpm));
    // M is diagonal: M⁻¹ by division
    let mut a = Mat::zeros(12, 12);
    let mut b = Mat::zeros(12, 6);
    for (i, mi) in m.iter().enumerate() {
        a.set(i, 6 + i, 1.0);
        b.set(6 + i, i, 1.0 / mi);
        for j in 0..6 {
            a.set(6 + i, j, -k.at(i, j) / mi);
            a.set(6 + i, 6 + j, -(beta * k.at(i, j) + g.at(i, j)) / mi);
        }
    }
    let mut d = Mat::zeros(12, 12);
    for (mi, mount) in mounts.iter().enumerate() {
        for (i, row) in mount.force_map().iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                d.set(3 * mi + i, j, *v);
                d.set(3 * mi + i, 6 + j, beta * v);
            }
        }
    }
    LiveSystem { a, b, d }
}

/// Q (6) at an instant, the shaft at `speed` (rad/s), turned through `phase` (rad) and speeding up at `accel`
/// (rad/s²): the unbalance m_e e(Ω² r̂ + Ω' t̂) with its moment, or the torque T cos(nφ) about the crank; the
/// disc's motor turns the body back by −J_pΩ'n.
pub fn load_in_time(drive: &Drive, speed: f64, phase: f64, accel: f64) -> [f64; 6] {
    let n = drive.axis();
    let u = [0.0, 1.0, 0.0];
    let v = cross(n, u);
    let mut q = [0.0; 6];
    match drive.kind {
        Excitation::Torque => {
            let t = drive.torque * (f64::from(drive.order) * phase).cos();
            for i in 0..3 {
                q[3 + i] = t * n[i];
            }
        }
        Excitation::Unbalance => {
            let (s, c) = phase.sin_cos();
            let f: V3 = std::array::from_fn(|i| {
                let radial = c * u[i] + s * v[i];
                let along = -s * u[i] + c * v[i];
                drive.unbalance * (speed * speed * radial + accel * along)
            });
            let m = cross(drive.at, f);
            q[..3].copy_from_slice(&f);
            q[3..].copy_from_slice(&m);
        }
    }
    for i in 0..3 {
        q[3 + i] -= drive.spin_inertia * accel * n[i];
    }
    q
}

/// The undamped modes with the disc spinning: frequencies (Hz, ascending), each one's state (12, complex: z =
/// Re(ψ e^{iωt}), its largest displacement real) and its kinetic energy's split among the six coordinates.
#[derive(Clone)]
pub struct SpinningModes {
    pub frequencies: Vec<f64>,
    pub states: Vec<[c64; 12]>, // one a mode
    pub energy: Mat,
}

impl SpinningModes {
    pub fn name(&self, mode: usize) -> String {
        share_name(&(0..6).map(|i| self.energy.at(i, mode)).collect::<Vec<_>>())
    }
}

/// The six modes of M q'' + G(Ω)q' + Kq = 0, worked in the still modes' coordinates (`spinning_modes`).
pub fn spinning_modes(layout: &Layout, drive: &Drive, rpm: f64) -> Result<SpinningModes> {
    let still = modes(&layout.body, &layout.mounts())?;
    let phi = &still.shapes;
    let w: Vec<f64> = still.frequencies.iter().map(|f| TWO_PI * f).collect();
    let gm = drive.gyroscopic(Some(rpm));
    // g = Φᵀ G Φ
    let g = FMat::<f64>::from_fn(6, 6, |i, j| {
        (0..6)
            .map(|a| phi.at(a, i) * (0..6).map(|b| gm.at(a, b) * phi.at(b, j)).sum::<f64>())
            .sum()
    });
    let spins = (0..6).any(|i| (0..6).any(|j| g[(i, j)] != 0.0));
    let (lam, mut psi): (Vec<c64>, Vec<[c64; 12]>) = if !spins {
        let psi = (0..6)
            .map(|r| {
                let mut v = [c64::new(0.0, 0.0); 12];
                v[r] = c64::new(1.0, 0.0);
                v[6 + r] = c64::new(0.0, w[r]);
                v
            })
            .collect();
        (w.iter().map(|x| c64::new(0.0, *x)).collect(), psi)
    } else {
        let s = FMat::<f64>::from_fn(12, 12, |i, j| match (i < 6, j < 6) {
            (true, true) => 0.0,
            (true, false) => f64::from(u8::from(j - 6 == i)),
            (false, true) => {
                if i - 6 == j {
                    -w[j] * w[j]
                } else {
                    0.0
                }
            }
            (false, false) => -g[(i - 6, j - 6)],
        });
        let e = s
            .eigen()
            .map_err(|e| format!("the spinning modes' eigenvalues: {e:?}"))?;
        let all: Vec<c64> = (0..12).map(|i| e.S()[i]).collect();
        let mut order: Vec<usize> = (0..12).collect();
        order.sort_by(|a, b| all[*a].im.total_cmp(&all[*b].im));
        let keep = &order[6..]; // the six with ω > 0, slowest first
        let lam: Vec<c64> = keep.iter().map(|&i| all[i]).collect();
        let psi: Vec<[c64; 12]> = keep.iter().map(|&i| std::array::from_fn(|r| e.U()[(r, i)])).collect();
        let omega: Vec<f64> = lam.iter().map(|l| l.im).collect();
        (lam, aligned(&omega, psi, &w))
    };
    // each mode's largest displacement real and positive, its displacement part at most 1
    for v in psi.iter_mut() {
        let mut i = 0;
        for k in 0..6 {
            if v[k].norm() > v[i].norm() {
                i = k;
            }
        }
        let s = v[i];
        let scale = c64::from_polar(1.0 / s.norm(), -s.arg());
        for x in v.iter_mut() {
            *x *= scale;
        }
    }
    let states: Vec<[c64; 12]> = psi
        .iter()
        .map(|p| {
            std::array::from_fn(|r| {
                let (row, part) = (r % 6, if r < 6 { 0 } else { 6 });
                (0..6).map(|c| p[part + c] * phi.at(row, c)).sum()
            })
        })
        .collect();
    let m = layout.body.mass_diagonal();
    let mut energy = Mat::zeros(6, 6);
    for (c, st) in states.iter().enumerate() {
        let total: f64 = (0..6).map(|i| m[i] * st[i].norm_sqr()).sum();
        for i in 0..6 {
            energy.set(i, c, m[i] * st[i].norm_sqr() / total);
        }
    }
    Ok(SpinningModes {
        frequencies: lam.iter().map(|l| l.im.abs() / TWO_PI).collect(),
        states,
        energy,
    })
}

/// psi with each group of modes at one frequency turned to the still modes it spans (`_aligned`).
fn aligned(omega: &[f64], mut psi: Vec<[c64; 12]>, still: &[f64]) -> Vec<[c64; 12]> {
    let mut used: Vec<usize> = Vec::new();
    let mut r = 0;
    while r < omega.len() {
        let mut group = vec![r];
        while *group.last().expect("one") + 1 < omega.len()
            && (omega[group.last().expect("one") + 1] - omega[r]).abs() <= SAME_FREQUENCY * omega[r]
        {
            group.push(group.last().expect("one") + 1);
        }
        if group.len() > 1 {
            let mut by_gap: Vec<usize> = (0..still.len()).collect();
            by_gap.sort_by(|a, b| (still[*a] - omega[r]).abs().total_cmp(&(still[*b] - omega[r]).abs()));
            let near: Vec<usize> = by_gap
                .into_iter()
                .filter(|i| !used.contains(i))
                .take(group.len())
                .collect();
            used.extend(&near);
            let reference = FMat::<c64>::from_fn(12, group.len(), |row, j| {
                let i = near[j];
                if row == i {
                    c64::new(1.0, 0.0)
                } else if row == 6 + i {
                    c64::new(0.0, still[i])
                } else {
                    c64::new(0.0, 0.0)
                }
            });
            let v = FMat::<c64>::from_fn(12, group.len(), |row, j| psi[group[j]][row]);
            let fit = v.qr().solve_lstsq(&reference);
            for (j, &g) in group.iter().enumerate() {
                for row in 0..12 {
                    psi[g][row] = (0..group.len()).map(|c| v[(row, c)] * fit[(c, j)]).sum();
                }
            }
        }
        r = *group.last().expect("one") + 1;
    }
    psi
}

/// The largest distance a corner of the box moves (m) under the small displacement q.
pub fn corner_motion(body: &Body, q: &[f64]) -> f64 {
    let half = [body.length / 2.0, body.width / 2.0, body.height / 2.0];
    let mut most = 0.0f64;
    for sx in [-1.0, 1.0] {
        for sy in [-1.0, 1.0] {
            for sz in [-1.0, 1.0] {
                let r = [sx * half[0], sy * half[1], sz * half[2]];
                let t = cross([q[3], q[4], q[5]], r);
                most = most.max(norm(&[q[0] + t[0], q[1] + t[1], q[2] + t[2]]));
            }
        }
    }
    most
}

/// The state after a change from `old` to `new` while it runs: the box keeps its place, a mass change keeps the
/// momentum and angular momentum (`change_masses`), a size change at its mass keeps I ω.
pub fn carry(old: &Layout, new: &Layout, z: &[f64]) -> Vec<f64> {
    let massed = Body {
        mass: new.body.mass,
        ..old.body
    };
    let mut v = change_masses(&old.body.mass_diagonal(), &massed.mass_diagonal(), &z[6..12]).rates;
    let (before, after) = (massed.inertia(), new.body.inertia());
    for i in 0..3 {
        v[3 + i] *= before[i] / after[i];
    }
    let mut out = z[..6].to_vec();
    out.extend(v);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_level_box_on_level_mounts_is_decoupled() {
        let m = Layout::default().modes().unwrap();
        for j in 0..6 {
            assert!(m.energy.at(m.dominant(j), j) > 0.999, "{}", m.name(j));
        }
    }

    #[test]
    fn the_focal_tilt_puts_the_roll_centre_at_the_centre_of_mass() {
        let l = Layout {
            drop: 0.05,
            ..Layout::default()
        };
        let tilted = Layout {
            tilt: l.focus_tilt(),
            ..l
        };
        assert!((tilted.roll_centre() - l.drop).abs() < 1e-12);
        let (roll, _) = plane_centres(&tilted.mounts());
        assert!(roll.abs() < 1e-9, "{roll}");
    }
}
