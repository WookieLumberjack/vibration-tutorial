//! The Jeffcott rotor on flexible bearings, `core/rotor.py`'s `RotorSystem`, for a massless shaft: the rotors
//! Rotor stability offers (`core/rotor_presets.py`). Its docstring has the model; in short, a massless shaft
//! through bearings A (z = 0) and B (z = L) carries a rigid disk at z = a, and bends in two planes, each with
//! four degrees of freedom: q = [x_A, x_D, θx, x_B, y_A, y_D, θy, y_B]. The equations of motion are
//!
//!   M q'' + (C + Ω G) q' + (K + Ω H) q = f,
//!
//! G the disk's gyroscopic moment, H the skew stiffness per unit speed of the shaft's internal damping and of
//! the bearings' and the seal's fluid swirl. A bearing is springs and dampers, or a plain journal bearing whose
//! oil film is linearized about where its journal settles (`film_terms`). An asymmetric shaft's stiffness turns
//! with it (`stiffness_at`). A ring round the disk (`Stator`) is rubbed in the time response only
//! (`stator_force`, the kernels' `rub`).
//!
//! What the port leaves out, until a page needs it: the shaft's mass (its Craig–Bampton modes), a crack,
//! magnetic bearings, the bow, the disk's skew, balance weights and the Morton effect. With none of them the
//! Python's model is exactly this one: its reduction of the meshed shaft is the static condensation done here
//! on the stations alone (a test there checks that a massless shaft doesn't depend on its elements).

use faer::linalg::solvers::Solve;
use faer::{Mat, c64};

use crate::Result;
use crate::fluid_bearing::{BearingState, JournalBearing};

/// The DOFs of q, by name.
pub const XA: usize = 0;
pub const XD: usize = 1;
pub const TX: usize = 2;
pub const XB: usize = 3;
pub const YA: usize = 4;
pub const YD: usize = 5;
pub const TY: usize = 6;
pub const YB: usize = 7;
pub const N_DOF: usize = 8;
/// The closest the disk may come to a bearing, as a share of the span.
const MIN_GAP: f64 = 1e-3;

/// A bearing journal on its support: springs and dampers to ground in x and y, or an oil film (`Bearing`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bearing {
    pub kx: f64,
    pub ky: f64,
    pub cx: f64,
    pub cy: f64,
    pub mass: f64,
    pub kxy: f64,
    /// λ: the cross-coupling grows with the speed by λ c Ω.
    pub swirl: f64,
    /// None: -k_xy.
    pub kyx: Option<f64>,
    pub cxy: f64,
    pub cyx: f64,
    pub film: Option<JournalBearing>,
}

impl Default for Bearing {
    fn default() -> Self {
        Self {
            kx: 5e4,
            ky: 5e4,
            cx: 100.0,
            cy: 100.0,
            mass: 0.1,
            kxy: 0.0,
            swirl: 0.0,
            kyx: None,
            cxy: 0.0,
            cyx: 0.0,
            film: None,
        }
    }
}

impl Bearing {
    /// c, the mean of c_x and c_y.
    pub fn damping(&self) -> f64 {
        0.5 * (self.cx + self.cy)
    }

    pub fn k_yx(&self) -> f64 {
        self.kyx.unwrap_or(-self.kxy)
    }

    /// True if the springs' cross-coupling grows with the speed (λ c ≠ 0, no film).
    pub fn swirling(&self) -> bool {
        self.film.is_none() && self.swirl * self.damping() != 0.0
    }

    /// (K, C), each 2 × 2: the springs and dampers (none with a film).
    pub fn springs(&self) -> ([[f64; 2]; 2], [[f64; 2]; 2]) {
        if self.film.is_some() {
            return ([[0.0; 2]; 2], [[0.0; 2]; 2]);
        }
        (
            [[self.kx, self.kxy], [self.k_yx(), self.ky]],
            [[self.cx, self.cxy], [self.cyx, self.cy]],
        )
    }
}

/// An annular seal round the disk, linear: f = -k [x, y] - c [x', y'] - (k_xy + λ c Ω) [y, -x] (`Seal`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Seal {
    pub k: f64,
    pub c: f64,
    pub kxy: f64,
    pub swirl: f64,
}

impl Seal {
    /// Its cross-coupled stiffness at speed Ω (N/m): k_xy + λ c Ω.
    pub fn cross(&self, omega: f64) -> f64 {
        self.kxy + self.swirl * self.c * omega
    }
}

/// A rigid ring round the disk that its rim rubs once it reaches it (`Stator`; its thermal bow isn't ported).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stator {
    pub clearance: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub friction: f64,
    pub offset: f64,
    pub offset_angle: f64,
}

impl Default for Stator {
    fn default() -> Self {
        Self {
            clearance: 2e-4,
            stiffness: 2e6,
            damping: 100.0,
            friction: 0.1,
            offset: 0.0,
            offset_angle: -0.5 * std::f64::consts::PI,
        }
    }
}

impl Stator {
    /// The ring's center (x, y), m.
    pub fn centre(&self) -> (f64, f64) {
        (
            self.offset * self.offset_angle.cos(),
            self.offset * self.offset_angle.sin(),
        )
    }
}

/// A Jeffcott rotor with a massless shaft (SI), `RotorSystem`'s fields that the port keeps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotorSystem {
    pub length: f64,
    pub diameter: f64,
    pub youngs: f64,
    /// a / L (0.5: midspan; > 1 overhung past B, < 0 past A).
    pub position: f64,
    pub disc_mass: f64,
    pub ip: f64,
    pub id: f64,
    pub bearing_a: Bearing,
    pub bearing_b: Bearing,
    /// kg·m.
    pub unbalance: f64,
    pub unbalance_angle: f64,
    pub internal_damping: f64,
    /// m/s², pulling in -y.
    pub gravity: f64,
    /// Δ: EI(1 + Δ) toward the stiff axis, EI(1 - Δ) across it.
    pub asymmetry: f64,
    pub asymmetry_angle: f64,
    /// The time response takes the oil films' whole force, not their linearization.
    pub nonlinear_films: bool,
    pub stator: Option<Stator>,
    pub seal: Option<Seal>,
}

impl Default for RotorSystem {
    fn default() -> Self {
        Self {
            length: 0.5,
            diameter: 0.01,
            youngs: 200e9,
            position: 0.5,
            disc_mass: 1.0,
            ip: 1.25e-3,
            id: 6.25e-4,
            bearing_a: Bearing::default(),
            bearing_b: Bearing::default(),
            unbalance: 20e-6,
            unbalance_angle: 0.0,
            internal_damping: 0.0,
            gravity: 0.0,
            asymmetry: 0.0,
            asymmetry_angle: 0.0,
            nonlinear_films: false,
            stator: None,
            seal: None,
        }
    }
}

/// A 4 × 4 block of one plane, on [w_A, w_D, θ_D, w_B].
pub type Plane = [[f64; 4]; 4];

/// Euler–Bernoulli beam element stiffness on [w1, θ1, w2, θ2], θ = dw/dz.
pub fn beam_stiffness(ei: f64, l: f64) -> Plane {
    let s = ei / l.powi(3);
    [
        [12.0 * s, 6.0 * l * s, -12.0 * s, 6.0 * l * s],
        [6.0 * l * s, 4.0 * l * l * s, -6.0 * l * s, 2.0 * l * l * s],
        [-12.0 * s, -6.0 * l * s, 12.0 * s, -6.0 * l * s],
        [6.0 * l * s, 2.0 * l * l * s, -6.0 * l * s, 4.0 * l * l * s],
    ]
}

/// The film's terms at a speed: (K_f, C_f, p), `_film_terms`.
pub struct FilmTerms {
    pub k: Mat<f64>,
    pub c: Mat<f64>,
    pub p: Vec<f64>,
}

impl RotorSystem {
    /// The checks `RotorSystem.__post_init__` makes on what the port keeps.
    pub fn check(&self) -> Result<()> {
        if (self.position.abs()).min((self.position - 1.0).abs()) < MIN_GAP {
            return Err("the disk cannot sit on a bearing (a/L = 0 or 1)".into());
        }
        let positive = [
            self.length,
            self.diameter,
            self.youngs,
            self.disc_mass,
            self.id,
            self.bearing_a.mass,
            self.bearing_b.mass,
        ];
        if positive.iter().any(|&v| v <= 0.0) {
            return Err("lengths, Young's modulus, masses and Id must be positive".into());
        }
        if self.internal_damping < 0.0 {
            return Err("the internal damping cannot be negative".into());
        }
        if self.bearing_a.swirl.min(self.bearing_b.swirl) < 0.0 {
            return Err("the fluid swirls with the shaft: the swirl ratio cannot be negative".into());
        }
        if let Some(s) = self.seal
            && s.k.min(s.c).min(s.swirl) < 0.0
        {
            return Err("the seal's stiffness, damping and swirl ratio cannot be negative".into());
        }
        if self.gravity < 0.0 {
            return Err("gravity pulls down (-y): give its size".into());
        }
        if !(0.0..1.0).contains(&self.asymmetry) {
            return Err("the asymmetry Δ is in [0, 1): EI(1 - Δ) about the soft axis must stay positive".into());
        }
        if let Some(st) = self.stator {
            if st.clearance <= 0.0 || st.stiffness <= 0.0 {
                return Err("the stator's clearance and contact stiffness must be positive".into());
            }
            if st.damping.min(st.friction).min(st.offset) < 0.0 {
                return Err("the stator's damping, friction, offset and thermal gain cannot be negative".into());
            }
            if self.periodic() || self.whole_films() {
                return Err("a stator rubs only on a round shaft, with its oil films linearized".into());
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------- the shaft
    /// EI (N·m²) of the round shaft.
    pub fn ei(&self) -> f64 {
        self.youngs * std::f64::consts::PI * self.diameter.powi(4) / 64.0
    }

    /// The disk's radius (m), a uniform thin disk's: I_p = m R²/2.
    pub fn disc_radius(&self) -> f64 {
        (2.0 * self.ip / self.disc_mass).sqrt()
    }

    /// The disk's position from bearing A (m).
    pub fn a(&self) -> f64 {
        self.position * self.length
    }

    /// The shaft's ends (m): the bearings, or the disk where it overhangs one.
    pub fn extent(&self) -> (f64, f64) {
        (self.a().min(0.0), self.a().max(self.length))
    }

    /// The disk's net mass unbalance (kg·m), its angle the heavy spot's.
    pub fn mass_unbalance(&self) -> c64 {
        c64::from_polar(self.unbalance, self.unbalance_angle)
    }

    /// The stations in axial order: (z, which: 0 A, 1 the disk, 2 B).
    fn stations(&self) -> [(f64, usize); 3] {
        let mut s = [(0.0, 0), (self.a(), 1), (self.length, 2)];
        s.sort_by(|p, q| p.0.total_cmp(&q.0));
        s
    }

    /// The whole shaft on its three nodes' [w, θ] (6 × 6), and each station's DOFs in it: [w_A, w_D, θ_D, w_B].
    fn assembled(&self) -> ([[f64; 6]; 6], [usize; 4]) {
        let s = self.stations();
        let mut k = [[0.0; 6]; 6];
        for e in 0..2 {
            let ke = beam_stiffness(self.ei(), s[e + 1].0 - s[e].0);
            for i in 0..4 {
                for j in 0..4 {
                    k[2 * e + i][2 * e + j] += ke[i][j];
                }
            }
        }
        let node = |which: usize| s.iter().position(|p| p.1 == which).expect("every station is a node");
        (k, [2 * node(0), 2 * node(1), 2 * node(1) + 1, 2 * node(2)])
    }

    /// T (6 × 4): the shaft's nodes' [w, θ] from the stations, the other slopes their static shape.
    fn shape_from_stations(&self) -> [[f64; 4]; 6] {
        let (k, kept) = self.assembled();
        let inner: Vec<usize> = (0..6).filter(|i| !kept.contains(i)).collect();
        let kii = Mat::from_fn(2, 2, |i, j| k[inner[i]][inner[j]]);
        let kib = Mat::from_fn(2, 4, |i, j| k[inner[i]][kept[j]]);
        let stat = kii.partial_piv_lu().solve(&kib);
        let mut t = [[0.0; 4]; 6];
        for (j, &d) in kept.iter().enumerate() {
            t[d][j] = 1.0;
        }
        for (i, &d) in inner.iter().enumerate() {
            for j in 0..4 {
                t[d][j] = -stat[(i, j)];
            }
        }
        t
    }

    /// One plane's shaft stiffness on [w_A, w_D, θ_D, w_B]: the exact static stiffness of the massless shaft.
    pub fn shaft_stiffness(&self) -> Plane {
        let (k, _) = self.assembled();
        let t = self.shape_from_stations();
        let mut out = [[0.0; 4]; 4];
        for (i, row) in out.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                for a in 0..6 {
                    for b in 0..6 {
                        *v += t[a][i] * k[a][b] * t[b][j];
                    }
                }
            }
        }
        out
    }

    /// One plane's mass on [stations]: the journals', the disk's m and I_d.
    pub fn plane_mass(&self) -> [f64; 4] {
        [self.bearing_a.mass, self.disc_mass, self.id, self.bearing_b.mass]
    }

    /// The shaft's stiffness at the disk with the bearings held (N/m).
    pub fn disc_stiffness(&self) -> f64 {
        let k = self.shaft_stiffness();
        let det = k[1][1] * k[2][2] - k[1][2] * k[2][1];
        det / k[2][2]
    }

    /// η (s): the internal damping is η K_shaft, c_i on the disk's own stiffness.
    pub fn loss_time(&self) -> f64 {
        self.internal_damping / self.disc_stiffness()
    }

    /// S (len(z) × 4): the shaft's deflection at axial positions z is S times one plane's DOFs, a cubic within
    /// each stretch (exact for the massless shaft), the end stretch carried on past the shaft's ends.
    pub fn shape_matrix(&self, z: &[f64]) -> Vec<[f64; 4]> {
        let s = self.stations();
        let t = self.shape_from_stations();
        z.iter()
            .map(|&z| {
                let e = if z < s[1].0 { 0 } else { 1 };
                let l = s[e + 1].0 - s[e].0;
                let u = (z - s[e].0) / l;
                let h = [
                    1.0 - 3.0 * u * u + 2.0 * u.powi(3),
                    l * (u - 2.0 * u * u + u.powi(3)),
                    3.0 * u * u - 2.0 * u.powi(3),
                    l * (u.powi(3) - u * u),
                ];
                let mut row = [0.0; 4];
                for (k, hk) in h.iter().enumerate() {
                    for (j, r) in row.iter_mut().enumerate() {
                        *r += hk * t[2 * e + k][j];
                    }
                }
                row
            })
            .collect()
    }

    /// The shaft's center (x, y) at axial positions z for displacements q.
    pub fn deflection(&self, q: &[f64], z: &[f64]) -> Vec<(f64, f64)> {
        self.shape_matrix(z)
            .iter()
            .map(|s| {
                let dot = |o: usize| (0..4).map(|j| s[j] * q[o + j]).sum::<f64>();
                (dot(0), dot(4))
            })
            .collect()
    }

    // ------------------------------------------------------------- matrices
    /// An 8 × 8 matrix from its plane blocks: x on x, y on y, x's rows on y's columns, and back.
    pub fn blocks(xx: &Plane, yy: &Plane, xy: Option<&Plane>, yx: Option<&Plane>) -> Mat<f64> {
        let mut a = Mat::zeros(N_DOF, N_DOF);
        for i in 0..4 {
            for j in 0..4 {
                a[(i, j)] = xx[i][j];
                a[(i + 4, j + 4)] = yy[i][j];
                if let Some(b) = xy {
                    a[(i, j + 4)] = b[i][j];
                }
                if let Some(b) = yx {
                    a[(i + 4, j)] = b[i][j];
                }
            }
        }
        a
    }

    /// (M, C, G, K), `matrices()`: K with the bearings' and the seal's cross-coupling, C the shaft's internal
    /// damping; the films are left out (`stiffness`, `damping`).
    pub fn matrices(&self) -> (Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>) {
        let ks = self.shaft_stiffness();
        let mp = self.plane_mass();
        let diag: Plane = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { mp[i] } else { 0.0 }));
        let m = Self::blocks(&diag, &diag, None, None);
        let mut k = Self::blocks(&ks, &ks, None, None);
        let eta = self.loss_time();
        let cs = ks.map(|r| r.map(|v| eta * v));
        let mut c = Self::blocks(&cs, &cs, None, None);
        for (j, b) in [(XA, self.bearing_a), (XB, self.bearing_b)] {
            let (kb, cb) = b.springs();
            for (r, dr) in [j, j + 4].into_iter().enumerate() {
                for (s, ds) in [j, j + 4].into_iter().enumerate() {
                    k[(dr, ds)] += kb[r][s];
                    c[(dr, ds)] += cb[r][s];
                }
            }
        }
        if let Some(seal) = self.seal {
            k[(XD, XD)] += seal.k;
            k[(XD, YD)] += seal.kxy;
            k[(YD, XD)] -= seal.kxy;
            k[(YD, YD)] += seal.k;
            c[(XD, XD)] += seal.c;
            c[(YD, YD)] += seal.c;
        }
        let mut g = Mat::zeros(N_DOF, N_DOF);
        g[(TX, TY)] = self.ip;
        g[(TY, TX)] = -self.ip;
        (m, c, g, k)
    }

    /// H (8 × 8): the skew stiffness per unit speed, Ω H (`circulatory`).
    pub fn circulatory(&self) -> Mat<f64> {
        let eta = self.loss_time();
        let eks = self.shaft_stiffness().map(|r| r.map(|v| eta * v));
        let neg = eks.map(|r| r.map(|v| -v));
        let zero = [[0.0; 4]; 4];
        let mut h = Self::blocks(&zero, &zero, Some(&eks), Some(&neg));
        for (j, b) in [(XA, self.bearing_a), (XB, self.bearing_b)] {
            if b.swirling() {
                h[(j, j + 4)] += b.swirl * b.damping();
                h[(j + 4, j)] -= b.swirl * b.damping();
            }
        }
        if let Some(seal) = self.seal {
            h[(XD, YD)] += seal.swirl * seal.c;
            h[(YD, XD)] -= seal.swirl * seal.c;
        }
        h
    }

    /// True if either bearing is an oil film.
    pub fn films(&self) -> bool {
        self.bearing_a.film.is_some() || self.bearing_b.film.is_some()
    }

    /// True if the time response takes the films' whole force (on a round shaft).
    pub fn whole_films(&self) -> bool {
        self.nonlinear_films && self.films() && !self.periodic()
    }

    /// True if the stiffness changes with the speed.
    pub fn speed_dependent(&self) -> bool {
        let swirling_seal = self.seal.is_some_and(|s| s.swirl * s.c != 0.0);
        self.internal_damping != 0.0
            || self.bearing_a.swirling()
            || self.bearing_b.swirling()
            || swirling_seal
            || self.films()
    }

    /// Each bearing's share of the rotor's weight (N), A then B: the support's upward push on its journal.
    pub fn bearing_loads(&self) -> (f64, f64) {
        if self.gravity == 0.0 {
            return (0.0, 0.0);
        }
        let ks = self.shaft_stiffness();
        let mp = self.plane_mass();
        let f: Vec<f64> = [1.0, 1.0, 0.0, 1.0]
            .iter()
            .zip(mp)
            .map(|(s, m)| -self.gravity * m * s)
            .collect();
        // Held: the disk's [w, θ] with the journals pinned.
        let krr = Mat::from_fn(2, 2, |i, j| ks[1 + i][1 + j]);
        let held = krr.partial_piv_lu().solve(Mat::from_fn(2, 1, |i, _| f[1 + i]));
        let push = |j: usize| ks[j][1] * held[(0, 0)] + ks[j][2] * held[(1, 0)] - f[j];
        (push(0), push(3))
    }

    /// Each oil film's state at speed Ω under its share of the weight, A then B (None: springs).
    pub fn bearing_states(&self, omega: f64) -> [Option<BearingState>; 2] {
        let (wa, wb) = self.bearing_loads();
        let key = omega.abs();
        [(self.bearing_a, wa), (self.bearing_b, wb)].map(|(b, w)| b.film.map(|f| f.with_load(w.abs()).on_rotor(key)))
    }

    /// (K_f, C_f, p): the films' stiffness and damping at speed Ω, and the load that holds them there.
    pub fn film_terms(&self, omega: f64) -> FilmTerms {
        let mut out = FilmTerms {
            k: Mat::zeros(N_DOF, N_DOF),
            c: Mat::zeros(N_DOF, N_DOF),
            p: vec![0.0; N_DOF],
        };
        let (wa, wb) = self.bearing_loads();
        let states = self.bearing_states(omega);
        for ((j, b, w), st) in [(XA, self.bearing_a, wa), (XB, self.bearing_b, wb)]
            .into_iter()
            .zip(states)
        {
            let (Some(st), Some(film)) = (st, b.film) else { continue };
            let d = [j, j + 4];
            let (px, py) = st.position();
            let q = [film.clearance.copysign(w) * px, film.clearance.copysign(w) * py];
            for r in 0..2 {
                for s in 0..2 {
                    out.k[(d[r], d[s])] = st.k[r][s];
                    out.c[(d[r], d[s])] = st.c[r][s];
                }
                out.p[d[r]] = [0.0, w][r] + st.k[r][0] * q[0] + st.k[r][1] * q[1];
            }
        }
        out
    }

    /// K + Ω H + the films': the whole stiffness at speed Ω (an asymmetric shaft's mean).
    pub fn stiffness(&self, omega: f64) -> Mat<f64> {
        let k = self.matrices().3;
        if !self.speed_dependent() {
            return k;
        }
        let k = k + faer::Scale(omega) * self.circulatory();
        if self.films() { k + self.film_terms(omega).k } else { k }
    }

    /// C + the films': the damping at speed Ω (without Ω G).
    pub fn damping(&self, omega: f64) -> Mat<f64> {
        let c = self.matrices().1;
        if self.films() { c + self.film_terms(omega).c } else { c }
    }

    /// True if the stiffness turns with the shaft (an asymmetric one).
    pub fn periodic(&self) -> bool {
        self.asymmetry != 0.0
    }

    /// (K_c, K_s): the asymmetric shaft's stiffness less its mean is cos 2θ K_c + sin 2θ K_s, θ = φ + α.
    pub fn deviatoric(&self) -> (Mat<f64>, Mat<f64>) {
        let dk = self.shaft_stiffness().map(|r| r.map(|v| self.asymmetry * v));
        let neg = dk.map(|r| r.map(|v| -v));
        let zero = [[0.0; 4]; 4];
        (
            Self::blocks(&dk, &neg, None, None),
            Self::blocks(&zero, &zero, Some(&dk), Some(&dk)),
        )
    }

    /// E_2, the turning stiffness's harmonic: Σ E_k e^{ikφ} + conj is the stiffness less its mean.
    pub fn turning_harmonic(&self) -> Mat<c64> {
        let (kc, ks) = self.deviatoric();
        let turn = c64::from_polar(0.5, 2.0 * self.asymmetry_angle);
        Mat::from_fn(N_DOF, N_DOF, |i, j| c64::new(kc[(i, j)], -ks[(i, j)]) * turn)
    }

    /// K + Ω H + the deviatoric part at shaft angle φ: the whole stiffness at that instant.
    pub fn stiffness_at(&self, omega: f64, phase: f64) -> Mat<f64> {
        let mut k = self.stiffness(omega);
        if self.periodic() {
            let (kc, ks) = self.deviatoric();
            let th = 2.0 * (phase + self.asymmetry_angle);
            k = k + faer::Scale(th.cos()) * kc + faer::Scale(th.sin()) * ks;
        }
        k
    }

    /// True if both bearings are alike in x and y and turn alike (no film, a pure turn for their cross terms).
    pub fn isotropic_supports(&self) -> bool {
        [self.bearing_a, self.bearing_b].iter().all(|b| {
            b.film.is_none() && b.kx == b.ky && b.cx == b.cy && b.cxy == 0.0 && b.cyx == 0.0 && b.k_yx() == -b.kxy
        })
    }

    /// True if the rotor is time-invariant in axes turning with the shaft.
    pub fn rotating_frame(&self) -> bool {
        self.isotropic_supports()
    }

    /// The same rotor with a round shaft as stiff as this one's stiff (or soft) axis: EI(1 ± Δ).
    pub fn axis_system(&self, stiff: bool) -> Self {
        let f = 1.0 + if stiff { self.asymmetry } else { -self.asymmetry };
        Self {
            youngs: self.youngs * f,
            asymmetry: 0.0,
            ..*self
        }
    }

    /// M⁻¹'s diagonal (M is diagonal for the massless shaft).
    pub fn mass_inverse(&self) -> [f64; N_DOF] {
        let mp = self.plane_mass();
        std::array::from_fn(|i| 1.0 / mp[i % 4])
    }

    /// A(Ω) (16 × 16) for z = [q, q']: z' = A z + B u.
    pub fn state_matrix(&self, omega: f64) -> Mat<f64> {
        let g = self.matrices().2;
        let k = self.stiffness(omega);
        let c = self.damping(omega) + faer::Scale(omega) * g;
        let minv = self.mass_inverse();
        let n = N_DOF;
        Mat::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
            (true, true) => 0.0,
            (true, false) => f64::from(u8::from(j - n == i)),
            (false, true) => -minv[i - n] * k[(i - n, j)],
            (false, false) => -minv[i - n] * c[(i - n, j - n)],
        })
    }

    /// f_g (8): the journals' and the disk's weights in -y, with films also the load p(Ω) that holds them.
    pub fn gravity_load(&self, omega: f64) -> Vec<f64> {
        let mp = self.plane_mass();
        let mut f = vec![0.0; N_DOF];
        for (i, s) in [1.0, 1.0, 0.0, 1.0].iter().enumerate() {
            f[4 + i] = -self.gravity * mp[i] * s;
        }
        if self.films() && self.gravity != 0.0 {
            let p = self.film_terms(omega).p;
            f.iter_mut().zip(p).for_each(|(a, b)| *a += b);
        }
        f
    }

    /// q_s: where gravity holds the rotor at speed Ω; an asymmetric shaft's, the mean of its periodic response.
    pub fn static_deflection(&self, omega: f64) -> Result<Vec<f64>> {
        if self.gravity == 0.0 {
            return Ok(vec![0.0; N_DOF]);
        }
        if self.periodic() {
            return Ok(self.gravity_response(omega)?.0.iter().map(|q| q.re).collect());
        }
        let f = self.gravity_load(omega);
        Ok(solve_real(&self.stiffness(omega), &f))
    }

    /// Where gravity holds the rotor at rest with its mark at angle φ: an asymmetric shaft sags on its
    /// stiffness at that angle.
    pub fn rest_deflection(&self, phase: f64) -> Result<Vec<f64>> {
        if self.gravity == 0.0 || !self.periodic() {
            return self.static_deflection(0.0);
        }
        Ok(solve_real(&self.stiffness_at(0.0, phase), &self.gravity_load(0.0)))
    }

    /// Gravity's steady state on an asymmetric shaft turning at a constant speed: (the mean sag Q_0, the 2X
    /// vector Q_2), by harmonic balance (`gravity_response`, on isotropic supports: harmonics 0 and ±2).
    pub fn gravity_response(&self, omega: f64) -> Result<(Vec<c64>, Vec<c64>)> {
        if !self.periodic() {
            let q = self.static_deflection(omega)?;
            return Ok((
                q.iter().map(|&v| c64::new(v, 0.0)).collect(),
                vec![c64::new(0.0, 0.0); N_DOF],
            ));
        }
        if !self.rotating_frame() {
            return Err("the port's harmonic balance is the asymmetric shaft's on isotropic supports".into());
        }
        let orders = [-2i32, 0, 2];
        let (m, c, g, k) = self.matrices();
        let h = if self.speed_dependent() {
            self.circulatory()
        } else {
            Mat::zeros(N_DOF, N_DOF)
        };
        let e2 = self.turning_harmonic();
        let n = N_DOF;
        let size = orders.len() * n;
        let mut a = Mat::<c64>::zeros(size, size);
        for (i, &ko) in orders.iter().enumerate() {
            let s = f64::from(ko) * omega;
            for r in 0..n {
                for q in 0..n {
                    let re = k[(r, q)] + omega * h[(r, q)] - s * s * m[(r, q)];
                    let im = s * (c[(r, q)] + omega * g[(r, q)]);
                    a[(i * n + r, i * n + q)] = c64::new(re, im);
                }
            }
            for (j, &kj) in orders.iter().enumerate() {
                let gap = ko - kj;
                if gap.abs() == 2 {
                    for r in 0..n {
                        for q in 0..n {
                            let e = e2[(r, q)];
                            a[(i * n + r, j * n + q)] = if gap > 0 { e } else { e.conj() };
                        }
                    }
                }
            }
        }
        let fg = self.gravity_load(omega);
        let rhs = Mat::<c64>::from_fn(size, 1, |i, _| {
            if i / n == 1 {
                c64::new(fg[i % n], 0.0)
            } else {
                c64::new(0.0, 0.0)
            }
        });
        let sol = a.partial_piv_lu().solve(&rhs);
        let q0 = (0..n).map(|i| sol[(n + i, 0)]).collect();
        let q2 = (0..n).map(|i| sol[(2 * n + i, 0)] * 2.0).collect();
        Ok((q0, q2))
    }
}

/// x from K x = f.
pub fn solve_real(k: &Mat<f64>, f: &[f64]) -> Vec<f64> {
    let x = k.partial_piv_lu().solve(Mat::from_fn(f.len(), 1, |i, _| f[i]));
    (0..f.len()).map(|i| x[(i, 0)]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The disk at midspan of a shaft on rigid supports: 48 EI / L³.
    #[test]
    fn the_shaft_at_midspan_is_48_ei_over_l_cubed() {
        let s = RotorSystem::default();
        let want = 48.0 * s.ei() / s.length.powi(3);
        assert!((s.disc_stiffness() / want - 1.0).abs() < 1e-12);
    }

    /// An overhung disk is still a disk on a shaft: its deflection at the disk is the station's.
    #[test]
    fn the_shape_passes_through_the_stations() {
        let s = RotorSystem {
            position: 1.3,
            ..Default::default()
        };
        let q = [1e-4, 3e-4, 2e-3, -1e-4, 0.0, 0.0, 0.0, 0.0];
        let d = s.deflection(&q, &[0.0, s.a(), s.length]);
        for (got, want) in d.iter().zip([q[XA], q[XD], q[XB]]) {
            assert!((got.0 - want).abs() < 1e-15, "{got:?} against {want}");
        }
    }
}
