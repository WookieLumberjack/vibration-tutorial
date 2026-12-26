//! The Jeffcott rotor on flexible bearings, `core/rotor.py`'s `RotorSystem`: the rotors Rotor stability, the
//! Jeffcott rotor page and Bearings offer (`core/rotor_presets.py`). Its docstring has the model; in short, a shaft through
//! bearings A (z = 0) and B (z = L) carries a rigid disk at z = a, and bends in two planes, each with four
//! station DOFs, q = [x_A, x_D, θx, x_B, y_A, y_D, θy, y_B], then, for a shaft with mass, its modal coordinates
//! (`n_dof`). The equations of motion are
//!
//!   M q'' + (C + Ω G) q' + (K + Ω H) q = f,
//!
//! G the disk's (and the shaft's sections') gyroscopic moment, H the skew stiffness per unit speed of the shaft's
//! internal damping and of the bearings' and the seal's fluid swirl. A bearing is springs and dampers, a plain
//! journal bearing whose oil film is linearized about where its journal settles (`film_terms`), or an active
//! magnetic bearing (`magnetic_bearing`): its magnets' negative stiffness in K, its controllers' states after q and
//! q' in the state (`n_states`, `state_matrix`, `static_state`) and their push in the steady responses
//! (`support_stiffness`, `dynamic_solve`). An asymmetric
//! shaft's stiffness turns with it (`stiffness_at`). A ring round the disk (`Stator`) is rubbed in the time
//! response only (`stator_force`, the kernels' `rub`).
//!
//! The shaft may have mass (`density` > 0): it is then `elements` beam elements (Rayleigh beams, consistent or
//! `lumped` mass), reduced Craig–Bampton style to the stations and the shaft's lowest modes with them held, up to
//! `MODE_LIMIT` (`reduced`). Massless, the reduction is the static condensation onto the stations, done on the
//! stations' own nodes (exactly what the Python's meshed shaft gives: a test there checks that a massless shaft
//! doesn't depend on its elements). What turns with the shaft, the unbalance, the disk's skew and balance weights
//! on the disk or along the shaft, is `rotating_load`'s.
//!
//! The shaft may be cracked (`crack`, a `Crack`): a hinge at the crack, its compliance from fracture mechanics
//! (`crack_compliance`, by depth), condensed exactly onto the stations (`hinge_loss`). Breathing, the weight opens
//! it (`crack_sign`, `crack_open`), so its stiffness has 1X, 2X and 3X; held open it turns with the shaft like the
//! asymmetric one. Both are one Fourier series (`periodic_terms`: the crack's mean goes in K, the harmonics E_k
//! turn); `spacing` is 1 for a breathing crack, 2 otherwise. The ring's rub may heat and bow the shaft (Newkirk,
//! `Stator::thermal_gain`) and journal A's film too (`morton`, a `Morton`): the time response's
//! (`rotor_simulator`), each bow loading the shaft as a residual bow would (`bow_load`).
//!
//! What the port leaves out, until a page needs it: the residual bow, which no ported page sets.

use std::f64::consts::PI;

use faer::linalg::solvers::Solve;
use faer::{Mat, Side, c64};

use crate::Result;
use crate::fluid_bearing::{BearingState, JournalBearing};
use crate::magnetic_bearing::MagneticBearing;

/// The station DOFs of q, by name (a shaft with mass adds its modal coordinates after them).
pub const XA: usize = 0;
pub const XD: usize = 1;
pub const TX: usize = 2;
pub const XB: usize = 3;
pub const YA: usize = 4;
pub const YD: usize = 5;
pub const TY: usize = 6;
pub const YB: usize = 7;
pub const N_DOF: usize = 8;
/// kg/m³.
pub const STEEL: f64 = 7850.0;
/// Hz: the shaft's fixed-interface modes are kept up to this frequency.
pub const MODE_LIMIT: f64 = 1000.0;
/// And at most this many in each plane.
pub const MAX_MODES: usize = 12;
/// The closest the disk may come to a bearing, as a share of the span.
const MIN_GAP: f64 = 1e-3;

/// A bearing journal on its support: springs and dampers to ground in x and y, an oil film or a magnet (`Bearing`).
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
    /// Or an active magnetic bearing: K is then its magnets' negative stiffness, its controllers' push their own
    /// states.
    pub magnet: Option<MagneticBearing>,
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
            magnet: None,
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

    /// True if the springs' cross-coupling grows with the speed (λ c ≠ 0, and no film or magnet).
    pub fn swirling(&self) -> bool {
        self.film.is_none() && self.magnet.is_none() && self.swirl * self.damping() != 0.0
    }

    /// (K, C), each 2 × 2: the springs and dampers (none with a film; a magnet's -k_m).
    pub fn springs(&self) -> ([[f64; 2]; 2], [[f64; 2]; 2]) {
        if self.film.is_some() {
            return ([[0.0; 2]; 2], [[0.0; 2]; 2]);
        }
        if let Some(m) = self.magnet {
            let k = -m.negative_stiffness();
            return ([[k, 0.0], [0.0, k]], [[0.0; 2]; 2]);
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

/// A rigid ring round the disk that its rim rubs once it reaches it (`Stator`). The drag heats the shaft where it
/// rubs and bows it toward the hot spot (Newkirk): with a `thermal_gain` β the bow at the disk settles to β times
/// the rub's heat, lagging by `thermal_lag` τ (τ b' = β H - b).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stator {
    pub clearance: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub friction: f64,
    pub offset: f64,
    pub offset_angle: f64,
    /// m/W: the bow at the disk per watt of rub heat (0: no thermal bow).
    pub thermal_gain: f64,
    /// s, the bow's time constant.
    pub thermal_lag: f64,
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
            thermal_gain: 0.0,
            thermal_lag: 10.0,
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

/// The shaft's Poisson's ratio, for a crack's compliance.
pub const POISSON: f64 = 0.3;
/// a / D: the strip model's crack compliance holds to half the shaft's diameter.
pub const CRACK_DEPTH_MAX: f64 = 0.5;

/// A transverse crack in the shaft, at z = position L, its mouth at `angle` from the keyphasor mark (`Crack`).
/// Breathing, the shaft's weight opens and closes it as it turns; not breathing, it's held open (a sawn notch).
/// `compliance` (rad/(N·m), opening and across) overrides the one its depth gives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Crack {
    /// z / L, as the disk's position.
    pub position: f64,
    /// a / D, from the shaft's surface.
    pub depth: f64,
    /// rad, of its mouth from the keyphasor mark, in the direction of spin.
    pub angle: f64,
    pub breathing: bool,
    pub compliance: Option<(f64, f64)>,
}

impl Default for Crack {
    fn default() -> Self {
        Self {
            position: 0.5,
            depth: 0.3,
            angle: 0.0,
            breathing: true,
            compliance: None,
        }
    }
}

/// The Morton effect (`Morton`): journal A's oil film heats it unevenly as it whirls, and the shaft bows. The hot
/// spot is the journal's high spot seen on the shaft, lagging it by `lag` against the spin; the bow at the disk
/// settles to `gain` (Ω / Ω_ref) times it through a first-order lag τ: τ b' = β(Ω) e^{-iψ} F_A - b.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Morton {
    /// The bow at the disk per meter of journal A's high spot, at `reference_rpm`.
    pub gain: f64,
    pub reference_rpm: f64,
    /// rad, ψ: the hot spot behind the high spot.
    pub lag: f64,
    /// s, τ.
    pub time_constant: f64,
}

impl Default for Morton {
    fn default() -> Self {
        Self {
            gain: 2.0,
            reference_rpm: 1000.0,
            lag: 20f64.to_radians(),
            time_constant: 10.0,
        }
    }
}

/// A balance weight in a plane at axial position z (m from bearing A), m r e^{iθ} (kg·m) from the mark
/// (`PlaneWeight`): on the disk (`disc`) it adds w to the disk's unbalance and w (z - a) to its couple; on the
/// shaft it is a point force there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlaneWeight {
    pub z: f64,
    pub weight: c64,
    pub disc: bool,
}

/// A Jeffcott rotor (SI), `RotorSystem`'s fields that the port keeps.
#[derive(Debug, Clone, PartialEq)]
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
    /// rad, the disk's principal axis's tilt from the shaft's, toward `skew_angle` from the mark.
    pub skew: f64,
    pub skew_angle: f64,
    /// Balance weights on the disk, each m r e^{iθ} (kg·m) from the mark.
    pub weights: Vec<c64>,
    /// Weights in planes along the rotor (two-plane balancing).
    pub plane_weights: Vec<PlaneWeight>,
    /// m/s², pulling in -y.
    pub gravity: f64,
    /// kg/m³ of the shaft: 0 for the Jeffcott model's massless shaft.
    pub density: f64,
    /// Beam elements along a shaft with mass, shared between its stretches by length.
    pub elements: usize,
    /// The shaft's mass lumped at the nodes, rather than the consistent mass matrix.
    pub lumped: bool,
    /// Δ: EI(1 + Δ) toward the stiff axis, EI(1 - Δ) across it.
    pub asymmetry: f64,
    pub asymmetry_angle: f64,
    /// The time response takes the oil films' whole force, not their linearization.
    pub nonlinear_films: bool,
    pub stator: Option<Stator>,
    pub seal: Option<Seal>,
    /// A transverse crack in the shaft.
    pub crack: Option<Crack>,
    /// Journal A's film bowing the shaft as it heats it.
    pub morton: Option<Morton>,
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
            skew: 0.0,
            skew_angle: 0.0,
            weights: Vec::new(),
            plane_weights: Vec::new(),
            gravity: 0.0,
            density: 0.0,
            elements: 8,
            lumped: false,
            asymmetry: 0.0,
            asymmetry_angle: 0.0,
            nonlinear_films: false,
            stator: None,
            seal: None,
            crack: None,
            morton: None,
        }
    }
}

/// A 4 × 4 beam element block, on [w1, θ1, w2, θ2].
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

/// A beam element's mass on [w1, θ1, w2, θ2], (translation, rotary inertia), ρA and ρI per length
/// (`beam_mass`): consistent, the cubic shape functions' (a Rayleigh beam), or lumped, half to each node.
pub fn beam_mass(rho_a: f64, rho_i: f64, l: f64, lumped: bool) -> (Plane, Plane) {
    if lumped {
        let (a, i) = (0.5 * rho_a * l, 0.5 * rho_i * l);
        let diag = |d: [f64; 4]| std::array::from_fn(|r| std::array::from_fn(|c| if r == c { d[r] } else { 0.0 }));
        return (diag([a, 0.0, a, 0.0]), diag([0.0, i, 0.0, i]));
    }
    let t = [
        [156.0, 22.0 * l, 54.0, -13.0 * l],
        [22.0 * l, 4.0 * l * l, 13.0 * l, -3.0 * l * l],
        [54.0, 13.0 * l, 156.0, -22.0 * l],
        [-13.0 * l, -3.0 * l * l, -22.0 * l, 4.0 * l * l],
    ];
    let r = [
        [36.0, 3.0 * l, -36.0, 3.0 * l],
        [3.0 * l, 4.0 * l * l, -3.0 * l, -l * l],
        [-36.0, -3.0 * l, 36.0, -3.0 * l],
        [3.0 * l, -l * l, -3.0 * l, 4.0 * l * l],
    ];
    (
        t.map(|row| row.map(|v| rho_a * l / 420.0 * v)),
        r.map(|row| row.map(|v| rho_i / (30.0 * l) * v)),
    )
}

/// One plane's shaft reduced to the stations and its fixed-interface modes (`_reduced`): the nodes' z, T (the
/// nodes' [w, θ] from [stations, ξ]), Tᵀ K T, Tᵀ M T and Tᵀ R T (R the sections' rotary inertia), and the modes
/// kept (Hz).
#[derive(Debug, Clone)]
pub struct Reduced {
    pub nodes: Vec<f64>,
    pub t: Mat<f64>,
    pub k: Mat<f64>,
    pub m: Mat<f64>,
    pub r: Mat<f64>,
    pub freqs: Vec<f64>,
}

impl Reduced {
    /// r, the modal coordinates of each plane.
    pub fn modes(&self) -> usize {
        self.k.nrows() - 4
    }
}

/// The index in q of one plane's DOF i (of 4 + r; plane 0 is x, 1 is y).
pub fn plane_index(i: usize, r: usize, plane: usize) -> usize {
    if i < 4 {
        i + 4 * plane
    } else {
        N_DOF + plane * r + i - 4
    }
}

/// q (n_dof) from the two planes' parts (4 + r each): `merge`.
pub fn merge<T: Copy + Default>(x: &[T], y: &[T]) -> Vec<T> {
    let r = x.len() - 4;
    let mut q = vec![T::default(); N_DOF + 2 * r];
    for i in 0..x.len() {
        q[plane_index(i, r, 0)] = x[i];
        q[plane_index(i, r, 1)] = y[i];
    }
    q
}

/// One plane's part (4 + r) of q.
pub fn plane_part<T: Copy>(q: &[T], plane: usize) -> Vec<T> {
    let r = (q.len() - N_DOF) / 2;
    (0..4 + r).map(|i| q[plane_index(i, r, plane)]).collect()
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
        for b in [self.bearing_a, self.bearing_b] {
            if b.film.is_some() && b.magnet.is_some() {
                return Err("a bearing is an oil film or a magnet, not both".into());
            }
            if let Some(m) = b.magnet {
                m.check()?;
            }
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
        if self.skew < 0.0 {
            return Err("the bow and the skew are sizes; give their direction as an angle".into());
        }
        if self.density < 0.0 {
            return Err("the shaft's density cannot be negative".into());
        }
        if !(0.0..1.0).contains(&self.asymmetry) {
            return Err("the asymmetry Δ is in [0, 1): EI(1 - Δ) about the soft axis must stay positive".into());
        }
        if self.elements < 2 {
            return Err("the shaft needs at least two elements, one each side of the disk".into());
        }
        let (lo, hi) = self.extent();
        if self.plane_weights.iter().any(|p| !p.disc && !(lo..=hi).contains(&p.z)) {
            return Err("balance weights go on the shaft, between its ends".into());
        }
        if let Some(c) = self.crack {
            if !(0.0..=CRACK_DEPTH_MAX).contains(&c.depth) {
                return Err(format!("the crack's depth a/D is in [0, {CRACK_DEPTH_MAX}]"));
            }
            let z = c.position * self.length;
            if !(lo < z && z < hi) {
                return Err("the crack is in the shaft, between its ends".into());
            }
        }
        if let Some(st) = self.stator {
            if st.clearance <= 0.0 || st.stiffness <= 0.0 {
                return Err("the stator's clearance and contact stiffness must be positive".into());
            }
            if st.damping.min(st.friction).min(st.offset).min(st.thermal_gain) < 0.0 {
                return Err("the stator's damping, friction, offset and thermal gain cannot be negative".into());
            }
            if st.thermal_lag <= 0.0 {
                return Err("the thermal bow's time constant must be positive".into());
            }
            if self.periodic() || self.whole_films() {
                return Err("a stator rubs only on a round shaft, with its oil films linearized".into());
            }
        }
        if let Some(m) = self.morton {
            if m.gain < 0.0 || m.reference_rpm <= 0.0 {
                return Err(
                    "the Morton bow's gain cannot be negative, and its reference speed must be positive".into(),
                );
            }
            if m.time_constant <= 0.0 {
                return Err("the Morton bow's time constant must be positive".into());
            }
        }
        Ok(())
    }

    /// True if the plane weight is on the disk: put there, or on the shaft at the disk's center plane.
    pub fn on_disc(&self, p: &PlaneWeight) -> bool {
        p.disc || (p.z - self.a()).abs() <= 1e-9 * self.length
    }

    /// The disk's net mass unbalance (kg·m), the unbalance and the weights on it, its angle the heavy spot's.
    pub fn mass_unbalance(&self) -> c64 {
        let on_disc: c64 = self
            .plane_weights
            .iter()
            .filter(|p| self.on_disc(p))
            .map(|p| p.weight)
            .sum();
        c64::from_polar(self.unbalance, self.unbalance_angle) + self.weights.iter().sum::<c64>() + on_disc
    }

    /// The disk's net couple unbalance (kg·m²), the skew's and the plane weights' on it: its moment on the
    /// disk's slopes is this times (Ω² - iΩ') e^{iφ}.
    pub fn couple_unbalance(&self) -> c64 {
        let on_disc: c64 = self
            .plane_weights
            .iter()
            .filter(|p| self.on_disc(p))
            .map(|p| p.weight * (p.z - self.a()))
            .sum();
        c64::from_polar((self.id - self.ip) * self.skew, self.skew_angle) + on_disc
    }

    // ------------------------------------------------------------- the shaft
    /// EI (N·m²) of the round shaft.
    pub fn ei(&self) -> f64 {
        self.youngs * PI * self.diameter.powi(4) / 64.0
    }

    /// The disk's radius (m), a uniform thin disk's: I_p = m R²/2.
    pub fn disc_radius(&self) -> f64 {
        (2.0 * self.ip / self.disc_mass).sqrt()
    }

    /// The disk's position from bearing A (m).
    pub fn a(&self) -> f64 {
        self.position * self.length
    }

    /// True if the disk sits outside the bearings.
    pub fn overhung(&self) -> bool {
        !(0.0 < self.position && self.position < 1.0)
    }

    /// The shaft's ends (m): the bearings, or the disk where it overhangs one.
    pub fn extent(&self) -> (f64, f64) {
        (self.a().min(0.0), self.a().max(self.length))
    }

    /// The shaft's cross-section (m²).
    pub fn area(&self) -> f64 {
        PI * self.diameter.powi(2) / 4.0
    }

    /// The whole shaft's mass (kg), 0 for the Jeffcott model's massless shaft.
    pub fn shaft_mass(&self) -> f64 {
        let (lo, hi) = self.extent();
        self.density * self.area() * (hi - lo)
    }

    /// The shaft's nodes' z (m) in axial order, and the nodes at bearing A, the disk and bearing B (`_mesh`):
    /// each stretch between the stations gets elements in proportion to its length, at least one. A massless
    /// shaft bends as one cubic between stations, so it needs no more nodes than theirs. A crack has a node of
    /// its own, unless it's next to a station.
    fn mesh(&self) -> (Vec<f64>, [usize; 3]) {
        let mut st = vec![(0.0, 0usize), (self.a(), 1), (self.length, 2)];
        let zc = self.crack_z();
        if self.crack.is_some()
            && st.iter().map(|s| (zc - s.0).abs()).fold(f64::INFINITY, f64::min) > MIN_GAP * self.length
        {
            st.push((zc, 3));
        }
        st.sort_by(|p, q| p.0.total_cmp(&q.0));
        let span = st[st.len() - 1].0 - st[0].0;
        let mut z = vec![st[0].0];
        let mut node = [0usize; 4];
        for w in st.windows(2) {
            let (z0, (z1, n1)) = (w[0].0, w[1]);
            let k = if self.density > 0.0 {
                // Python's round: half to even.
                ((self.elements as f64) * (z1 - z0) / span).round_ties_even().max(1.0) as usize
            } else {
                1
            };
            let step = (z1 - z0) / k as f64;
            z.extend((1..k).map(|i| i as f64 * step + z0));
            z.push(z1);
            node[n1] = z.len() - 1;
        }
        (z, [node[0], node[1], node[2]])
    }

    // ------------------------------------------------------------- the crack
    /// The crack's axial position (m from bearing A); NaN without one.
    pub fn crack_z(&self) -> f64 {
        self.crack.map_or(f64::NAN, |c| c.position * self.length)
    }

    /// The node nearest the crack (NumPy's argmin: the first of a tie).
    fn crack_node(z: &[f64], zc: f64) -> usize {
        (0..z.len()).fold(0, |b, i| if (z[i] - zc).abs() < (z[b] - zc).abs() { i } else { b })
    }

    /// The crack's compliance (rad/(N·m)): to bending that opens it, and across; zeros without one.
    pub fn crack_compliances(&self) -> (f64, f64) {
        let Some(c) = self.crack else {
            return (0.0, 0.0);
        };
        if let Some(given) = c.compliance {
            return given;
        }
        let scale = (1.0 - POISSON * POISSON) / (self.youngs * (0.5 * self.diameter).powi(3));
        let (o, a) = crack_compliance(c.depth);
        (o * scale, a * scale)
    }

    /// (b, s): the crack as a hinge, a jump Δθ in the shaft's slope there, condensed onto the stations
    /// (`_crack_hinge`): the shaft's energy on [stations, Δθ], all else free, is ½ [q; Δθ]ᵀ [[K_ss, b], [bᵀ, s]]
    /// [q; Δθ].
    fn crack_hinge(&self) -> ([f64; 4], f64) {
        let (z, [na, nd, nb]) = self.mesh();
        let (k, _, _) = self.assembled(&z);
        let n = k.nrows();
        let node = Self::crack_node(&z, self.crack_z());
        // The jump turns the element past the crack at its near end (or, at the shaft's end, the one before it).
        let (e, j) = if node < z.len() - 1 { (node, 1) } else { (node - 1, 3) };
        let ke = beam_stiffness(self.ei(), z[e + 1] - z[e]);
        let mut kx = Mat::<f64>::zeros(n + 1, n + 1);
        for r in 0..n {
            for c in 0..n {
                kx[(r, c)] = k[(r, c)];
            }
        }
        for i in 0..4 {
            kx[(n, 2 * e + i)] += ke[j][i];
            kx[(2 * e + i, n)] += ke[i][j];
        }
        kx[(n, n)] += ke[j][j];
        let kept = [2 * na, 2 * nd, 2 * nd + 1, 2 * nb, n];
        let inner: Vec<usize> = (0..=n).filter(|i| !kept.contains(i)).collect();
        let ni = inner.len();
        let kii = Mat::from_fn(ni, ni, |r, c| kx[(inner[r], inner[c])]);
        let kik = Mat::from_fn(ni, 5, |r, c| kx[(inner[r], kept[c])]);
        let x = kii.partial_piv_lu().solve(&kik);
        let kc = Mat::from_fn(5, 5, |r, c| {
            kx[(kept[r], kept[c])] - (0..ni).map(|i| kx[(kept[r], inner[i])] * x[(i, c)]).sum::<f64>()
        });
        ([kc[(0, 4)], kc[(1, 4)], kc[(2, 4)], kc[(3, 4)]], kc[(4, 4)])
    }

    /// One plane's stiffness lost (4 + r square) to a hinge of this compliance at the crack (`_hinge_loss`):
    /// condensing the jump out, the stations' stiffness is K_ss - b bᵀ c/(1 + c s).
    fn hinge_loss(&self, compliance: f64) -> Mat<f64> {
        let p = 4 + self.modes_kept();
        let mut loss = Mat::zeros(p, p);
        if compliance > 0.0 {
            let (b, s) = self.crack_hinge();
            let f = compliance / (1.0 + compliance * s);
            for i in 0..4 {
                for j in 0..4 {
                    loss[(i, j)] = b[i] * b[j] * f;
                }
            }
        }
        loss
    }

    /// Where the weight opens a breathing crack (`crack_sign`): +1 its mouth down (the shaft sags there), -1 up,
    /// 0 never; the sign of the shaft's curvature at the crack under its weight, the journals held.
    pub fn crack_sign(&self) -> i32 {
        if self.crack.is_none() || self.gravity == 0.0 {
            return 0;
        }
        let (z, [na, nd, nb]) = self.mesh();
        let (k, m, _) = self.assembled(&z);
        let n = k.nrows();
        let mut f: Vec<f64> = (0..n)
            .map(|i| -(0..z.len()).map(|j| m[(i, 2 * j)]).sum::<f64>())
            .collect();
        f[2 * nd] -= self.disc_mass;
        let free: Vec<usize> = (0..n).filter(|&i| i != 2 * na && i != 2 * nb).collect();
        let kf = Mat::from_fn(free.len(), free.len(), |r, c| k[(free[r], free[c])]);
        let ff: Vec<f64> = free.iter().map(|&i| f[i]).collect();
        let uf = solve_real(&kf, &ff);
        let mut u = vec![0.0; n];
        for (&i, v) in free.iter().zip(uf) {
            u[i] = v;
        }
        let node = Self::crack_node(&z, self.crack_z());
        let (e, end) = if node < z.len() - 1 {
            (node, 0.0)
        } else {
            (node - 1, 1.0)
        };
        let l = z[e + 1] - z[e];
        // w'' of the element's cubic at its end, from its [w1, θ1, w2, θ2].
        let curve = [
            12.0 * end - 6.0,
            l * (6.0 * end - 4.0),
            6.0 - 12.0 * end,
            l * (6.0 * end - 2.0),
        ]
        .map(|c| c / (l * l));
        let ue = &u[2 * e..2 * e + 4];
        let w2: f64 = curve.iter().zip(ue).map(|(c, v)| c * v).sum();
        let scale: f64 = curve.iter().zip(ue).map(|(c, v)| (c * v).abs()).sum::<f64>() + 1e-300;
        if w2.abs() <= 1e-9 * scale {
            0
        } else if w2 > 0.0 {
            1
        } else {
            -1
        }
    }

    /// How open the crack is on average over a turn: 1 held open, ½ breathing, 0 shut (or none).
    pub fn crack_opening(&self) -> f64 {
        let Some(c) = self.crack else {
            return 0.0;
        };
        if c.depth == 0.0 && c.compliance.is_none() {
            return 0.0;
        }
        if !c.breathing {
            return 1.0;
        }
        if self.crack_sign() != 0 { 0.5 } else { 0.0 }
    }

    /// How open the crack is (0 to 1) with the keyphasor mark at angle φ: (1 - s sin θ)/2, θ its mouth's angle.
    pub fn crack_open(&self, phase: f64) -> f64 {
        let Some(c) = self.crack else {
            return 0.0;
        };
        if self.crack_opening() == 0.0 {
            return 0.0;
        }
        if !c.breathing {
            return 1.0;
        }
        0.5 * (1.0 - f64::from(self.crack_sign()) * (phase + c.angle).sin())
    }

    /// The crack's P and W (n_dof square): an open crack takes P + Re(W e^{2iθ}) off the stiffness, θ = φ + β_c.
    fn crack_parts(&self) -> (Mat<f64>, Mat<c64>) {
        let (c_open, c_across) = self.crack_compliances();
        let (d_open, d_across) = (self.hinge_loss(c_open), self.hinge_loss(c_across));
        let dm = faer::Scale(0.5) * (&d_open + &d_across);
        let dd = faer::Scale(0.5) * (&d_open - &d_across);
        let zero = Mat::zeros(dm.nrows(), dm.ncols());
        let p = Self::blocks(&dm, &dm, None, None);
        let re = Self::blocks(&dd, &(faer::Scale(-1.0) * &dd), None, None);
        let im = Self::blocks(&zero, &zero, Some(&dd), Some(&dd));
        let w = Mat::from_fn(re.nrows(), re.ncols(), |i, j| {
            c64::new(0.5 * re[(i, j)], -0.5 * im[(i, j)])
        });
        (p, w)
    }

    /// The crack's mean loss of stiffness (n_dof square, taken off K): its opening times P.
    fn crack_mean(&self) -> Option<Mat<f64>> {
        let opening = self.crack_opening();
        (opening > 0.0).then(|| faer::Scale(-opening) * self.crack_parts().0)
    }

    /// {k: E_k}, the turning stiffness's harmonics (`_periodic_terms`): the stiffness less its mean is Σ_k E_k
    /// e^{ikφ} + conj, k ≥ 1. The asymmetric shaft's is E_2 alone; a crack held open adds to E_2, and breathing,
    /// open by g = (1 - s sin θ)/2, it takes harmonics 1 to 3 of θ.
    pub fn harmonics(&self) -> Vec<(usize, Mat<c64>)> {
        let n = self.n_dof();
        let mut e: Vec<(usize, Mat<c64>)> = Vec::new();
        if self.asymmetry != 0.0 {
            let (kc, ks) = self.deviatoric();
            let turn = c64::from_polar(0.5, 2.0 * self.asymmetry_angle);
            e.push((2, Mat::from_fn(n, n, |i, j| c64::new(kc[(i, j)], -ks[(i, j)]) * turn)));
        }
        let opening = self.crack_opening();
        if opening > 0.0 {
            let c = self.crack.expect("it opens");
            let (p, w) = self.crack_parts();
            let turn = c64::from_polar(1.0, c.angle);
            let two = Mat::from_fn(n, n, |i, j| -w[(i, j)] * turn * turn * opening);
            match e.iter_mut().find(|(k, _)| *k == 2) {
                Some((_, e2)) => *e2 = &*e2 + &two,
                None => e.push((2, two)),
            }
            if c.breathing {
                // g = ½ + (is/4) e^{iθ} - (is/4) e^{-iθ}
                let quarter = c64::new(0.0, 0.25 * f64::from(self.crack_sign()));
                e.push((
                    1,
                    Mat::from_fn(n, n, |i, j| -quarter * (c64::new(p[(i, j)], 0.0) - w[(i, j)]) * turn),
                ));
                e.push((3, Mat::from_fn(n, n, |i, j| -quarter * w[(i, j)] * turn * turn * turn)));
            }
        }
        e.retain(|(_, m)| (0..n).any(|i| (0..n).any(|j| m[(i, j)] != c64::new(0.0, 0.0))));
        e.sort_by_key(|(k, _)| *k);
        e
    }

    /// The harmonics of φ the stiffness changes by are multiples of this: 2 (turning with the shaft) or 1 (a
    /// breathing crack).
    pub fn spacing(&self) -> usize {
        let h = self.harmonics();
        if h.is_empty() {
            return 2;
        }
        h.iter().fold(0, |g, (k, _)| gcd(g, *k))
    }

    /// One plane's bow (4 + r) on [w_A, w_D, θ_D, w_B, ξ], per meter of bow at the disk (`bow_shape`): the shape a
    /// load at the disk gives with the bearings held.
    pub fn bow_shape(&self) -> Vec<f64> {
        let k = self.shaft_stiffness();
        let (a, b, c, d) = (k[(1, 1)], k[(1, 2)], k[(2, 1)], k[(2, 2)]);
        let det = a * d - b * c;
        let (w, theta) = (d / det, -c / det);
        let mut shape = vec![0.0; 4 + self.modes_kept()];
        shape[1] = 1.0;
        shape[2] = theta / w;
        shape
    }

    /// One plane's load (4 + r) of a unit bow at the disk on a round shaft, K_shaft q_bow per meter.
    pub fn bow_load(&self) -> Vec<f64> {
        let k = self.shaft_stiffness();
        let shape = self.bow_shape();
        (0..k.nrows())
            .map(|i| (0..k.ncols()).map(|j| k[(i, j)] * shape[j]).sum())
            .collect()
    }

    /// One plane's whole shaft on every node's [w, θ]: (K, M, R).
    fn assembled(&self, z: &[f64]) -> (Mat<f64>, Mat<f64>, Mat<f64>) {
        let n = 2 * z.len();
        let (mut k, mut m, mut r) = (Mat::zeros(n, n), Mat::zeros(n, n), Mat::zeros(n, n));
        let rho_a = self.density * self.area();
        let rho_i = self.density * PI * self.diameter.powi(4) / 64.0;
        for (e, pair) in z.windows(2).enumerate() {
            let l = pair[1] - pair[0];
            let ke = beam_stiffness(self.ei(), l);
            let (tr, rot) = beam_mass(rho_a, rho_i, l, self.lumped);
            for i in 0..4 {
                for j in 0..4 {
                    k[(2 * e + i, 2 * e + j)] += ke[i][j];
                    m[(2 * e + i, 2 * e + j)] += tr[i][j] + rot[i][j];
                    r[(2 * e + i, 2 * e + j)] += rot[i][j];
                }
            }
        }
        (k, m, r)
    }

    /// One plane's shaft reduced to the stations [w_A, w_D, θ_D, w_B] and its fixed-interface modes
    /// (`_reduced`): the other DOFs are the static shape the stations give them, -K_ii⁻¹ K_ib, plus the shaft's
    /// modes with the stations held, mass-normalized, up to `MODE_LIMIT` (at most `MAX_MODES`).
    pub fn reduced(&self) -> Reduced {
        let (nodes, [na, nd, nb]) = self.mesh();
        let (k, m, r) = self.assembled(&nodes);
        let n = k.nrows();
        let kept = [2 * na, 2 * nd, 2 * nd + 1, 2 * nb];
        let inner: Vec<usize> = (0..n).filter(|i| !kept.contains(i)).collect();
        let ni = inner.len();
        let kii = Mat::from_fn(ni, ni, |i, j| k[(inner[i], inner[j])]);
        let kib = Mat::from_fn(ni, 4, |i, j| k[(inner[i], kept[j])]);
        let stat = kii.partial_piv_lu().solve(&kib);
        let (w2, shapes) = if self.density > 0.0 {
            let mii = Mat::from_fn(ni, ni, |i, j| m[(inner[i], inner[j])]);
            fixed_interface_modes(&kii, &mii)
        } else {
            (Vec::new(), Mat::zeros(ni, 0))
        };
        let nr = w2.len();
        let mut t = Mat::zeros(n, 4 + nr);
        for (j, &d) in kept.iter().enumerate() {
            t[(d, j)] = 1.0;
        }
        for (i, &d) in inner.iter().enumerate() {
            for j in 0..4 {
                t[(d, j)] = -stat[(i, j)];
            }
            for j in 0..nr {
                t[(d, 4 + j)] = shapes[(i, j)];
            }
        }
        let tt = t.transpose();
        Reduced {
            k: tt * &k * &t,
            m: tt * &m * &t,
            r: tt * &r * &t,
            freqs: w2.iter().map(|w| w.sqrt() / (2.0 * PI)).collect(),
            nodes,
            t,
        }
    }

    /// r, the shaft's fixed-interface modes kept in each plane (0 for a massless shaft).
    pub fn modes_kept(&self) -> usize {
        if self.density > 0.0 { self.reduced().modes() } else { 0 }
    }

    /// The length of q: the 8 stations' DOFs and the shaft's modal coordinates in each plane.
    pub fn n_dof(&self) -> usize {
        N_DOF + 2 * self.modes_kept()
    }

    /// The indices in q of the x plane's DOFs and the y plane's, each [stations, modal coordinates].
    pub fn plane_dofs(&self) -> (Vec<usize>, Vec<usize>) {
        let r = self.modes_kept();
        (
            (0..4 + r).map(|i| plane_index(i, r, 0)).collect(),
            (0..4 + r).map(|i| plane_index(i, r, 1)).collect(),
        )
    }

    /// One plane's shaft stiffness on [w_A, w_D, θ_D, w_B, ξ]: the stations' block is the shaft's exact static
    /// stiffness; each fixed-interface mode adds its ω² on the diagonal.
    pub fn shaft_stiffness(&self) -> Mat<f64> {
        self.reduced().k
    }

    /// One plane's mass matrix on [stations, ξ]: the shaft's, the journals', the disk's m and I_d.
    pub fn plane_mass(&self) -> Mat<f64> {
        self.plane_mass_of(&self.reduced())
    }

    fn plane_mass_of(&self, red: &Reduced) -> Mat<f64> {
        let mut m = red.m.clone();
        for (i, v) in [self.bearing_a.mass, self.disc_mass, self.id, self.bearing_b.mass]
            .into_iter()
            .enumerate()
        {
            m[(i, i)] += v;
        }
        m
    }

    /// The shaft's stiffness at the disk with the bearings held (N/m).
    pub fn disc_stiffness(&self) -> f64 {
        disc_stiffness_of(&self.shaft_stiffness())
    }

    /// η (s): the internal damping is η K_shaft, c_i on the disk's own stiffness.
    pub fn loss_time(&self) -> f64 {
        self.internal_damping / self.disc_stiffness()
    }

    /// The frequencies (Hz) of the shaft's modes kept, with the stations held.
    pub fn fixed_interface_freqs(&self) -> Vec<f64> {
        self.reduced().freqs
    }

    /// S (len(z) × (4 + r)): the shaft's deflection at axial positions z is S times one plane's DOFs, a cubic
    /// within each element through its nodes' displacements and slopes, the end element carried on past the
    /// shaft's ends.
    pub fn shape_matrix(&self, z: &[f64]) -> Vec<Vec<f64>> {
        let red = self.reduced();
        let nodes = &red.nodes;
        let last = nodes.len() - 2;
        z.iter()
            .map(|&z| {
                // NumPy's searchsorted(side="right") - 1, clipped to the elements.
                let e = nodes.partition_point(|&n| n <= z).saturating_sub(1).min(last);
                let l = nodes[e + 1] - nodes[e];
                let u = (z - nodes[e]) / l;
                let h = [
                    1.0 - 3.0 * u * u + 2.0 * u.powi(3),
                    l * (u - 2.0 * u * u + u.powi(3)),
                    3.0 * u * u - 2.0 * u.powi(3),
                    l * (u.powi(3) - u * u),
                ];
                (0..red.t.ncols())
                    .map(|j| (0..4).map(|k| h[k] * red.t[(2 * e + k, j)]).sum())
                    .collect()
            })
            .collect()
    }

    /// The shaft's center (x, y) at axial positions z for displacements q.
    pub fn deflection(&self, q: &[f64], z: &[f64]) -> Vec<(f64, f64)> {
        let (x, y) = (plane_part(q, 0), plane_part(q, 1));
        self.shape_matrix(z)
            .iter()
            .map(|s| {
                let dot = |p: &[f64]| s.iter().zip(p).map(|(a, b)| a * b).sum::<f64>();
                (dot(&x), dot(&y))
            })
            .collect()
    }

    /// The shaft's center (x, y) at axial positions z for complex amplitudes Q.
    pub fn deflection_c(&self, q: &[c64], z: &[f64]) -> Vec<(c64, c64)> {
        let (x, y) = (plane_part(q, 0), plane_part(q, 1));
        self.shape_matrix(z)
            .iter()
            .map(|s| {
                let dot = |p: &[c64]| s.iter().zip(p).map(|(a, b)| *b * *a).sum::<c64>();
                (dot(&x), dot(&y))
            })
            .collect()
    }

    // ------------------------------------------------------------- loads turning with the shaft
    /// The 1X load on one plane's DOFs as f_x + i f_y = P e^{iφ}: P (4 + r) at speed Ω and acceleration Ω'
    /// (`rotating_load`): the unbalance and the weights on the disk, its couple on the slopes, and each weight
    /// on the shaft as a point force there, shared over the DOFs as S(z)ᵀ.
    pub fn rotating_load(&self, omega: f64, alpha: f64) -> Vec<c64> {
        let drive = c64::new(omega * omega, -alpha);
        let mut per = vec![c64::new(0.0, 0.0); 4 + self.modes_kept()];
        per[1] = self.mass_unbalance();
        per[2] = self.couple_unbalance();
        let shaft: Vec<&PlaneWeight> = self.plane_weights.iter().filter(|p| !self.on_disc(p)).collect();
        if !shaft.is_empty() {
            let z: Vec<f64> = shaft.iter().map(|p| p.z).collect();
            for (p, s) in shaft.iter().zip(self.shape_matrix(&z)) {
                for (v, sj) in per.iter_mut().zip(s) {
                    *v += p.weight * sj;
                }
            }
        }
        per.iter().map(|p| drive * p).collect()
    }

    /// The real load f (n_dof) of a turning one f_x + i f_y = P: f_x = Re P, f_y = Im P.
    pub fn plane_load(p: &[c64]) -> Vec<f64> {
        let re: Vec<f64> = p.iter().map(|c| c.re).collect();
        let im: Vec<f64> = p.iter().map(|c| c.im).collect();
        merge(&re, &im)
    }

    // ------------------------------------------------------------- matrices
    /// An n_dof square matrix from its plane blocks (4 + r square): x on x, y on y, x's rows on y's columns,
    /// and back.
    pub fn blocks(xx: &Mat<f64>, yy: &Mat<f64>, xy: Option<&Mat<f64>>, yx: Option<&Mat<f64>>) -> Mat<f64> {
        let p = xx.nrows();
        let r = p - 4;
        let mut a = Mat::zeros(2 * p, 2 * p);
        for i in 0..p {
            for j in 0..p {
                let (xi, yi, xj, yj) = (
                    plane_index(i, r, 0),
                    plane_index(i, r, 1),
                    plane_index(j, r, 0),
                    plane_index(j, r, 1),
                );
                a[(xi, xj)] = xx[(i, j)];
                a[(yi, yj)] = yy[(i, j)];
                if let Some(b) = xy {
                    a[(xi, yj)] = b[(i, j)];
                }
                if let Some(b) = yx {
                    a[(yi, xj)] = b[(i, j)];
                }
            }
        }
        a
    }

    /// (M, C, G, K), `matrices()`: K with the bearings' and the seal's cross-coupling, C the shaft's internal
    /// damping, G the disk's and the shaft's sections' gyroscopic moment; the films are left out (`stiffness`,
    /// `damping`).
    pub fn matrices(&self) -> (Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>) {
        let red = self.reduced();
        let ks = &red.k;
        let mp = self.plane_mass_of(&red);
        let m = Self::blocks(&mp, &mp, None, None);
        let mut k = Self::blocks(ks, ks, None, None);
        let cs = faer::Scale(self.internal_damping / disc_stiffness_of(ks)) * ks;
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
        // Id θx'' + Ω Ip θy' = moment in x-z; Id θy'' - Ω Ip θx' = moment in y-z. The shaft's own sections do
        // the same, with twice their diametral rotary inertia.
        let mut gp = faer::Scale(2.0) * &red.r;
        gp[(2, 2)] += self.ip;
        let zero = Mat::zeros(gp.nrows(), gp.ncols());
        let g = Self::blocks(&zero, &zero, Some(&gp), Some(&(faer::Scale(-1.0) * &gp)));
        if let Some(mean) = self.crack_mean() {
            k += mean;
        }
        (m, c, g, k)
    }

    /// H (n_dof square): the skew stiffness per unit speed, Ω H (`circulatory`).
    pub fn circulatory(&self) -> Mat<f64> {
        let ks = self.shaft_stiffness();
        let eks = faer::Scale(self.internal_damping / disc_stiffness_of(&ks)) * &ks;
        let neg = faer::Scale(-1.0) * &eks;
        let zero = Mat::zeros(ks.nrows(), ks.ncols());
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

    /// True if either bearing is an active magnetic bearing.
    pub fn magnets(&self) -> bool {
        self.bearing_a.magnet.is_some() || self.bearing_b.magnet.is_some()
    }

    /// Each magnet's axes: (the journal's DOF in q, its bearing), x then y, A then B.
    pub fn axes(&self) -> Vec<(usize, MagneticBearing)> {
        let mut out = Vec::new();
        for (j, b) in [(XA, self.bearing_a), (XB, self.bearing_b)] {
            if let Some(m) = b.magnet {
                out.push((j, m));
                out.push((j + 4, m));
            }
        }
        out
    }

    /// The controllers' states, after q and q' in the state: 0 without magnets.
    pub fn n_control(&self) -> usize {
        self.axes().iter().map(|(_, m)| m.n_states()).sum()
    }

    /// The length of the state z = [q, q', the controllers' states].
    pub fn n_states(&self) -> usize {
        2 * self.n_dof() + self.n_control()
    }

    /// (A_c, B_c, F_c): the controllers' x_c' = A_c x_c + B_c q, and their push on q, F_c x_c (`_control`). Each
    /// axis's journal displacement drives its controller; its current pushes the journal back by -k_i c x_c (the
    /// magnets' -k_m x is in K).
    pub fn control(&self) -> (Mat<f64>, Mat<f64>, Mat<f64>) {
        let (n, nc) = (self.n_dof(), self.n_control());
        let (mut ac, mut bc, mut fc) = (Mat::zeros(nc, nc), Mat::zeros(nc, n), Mat::zeros(n, nc));
        let mut k = 0;
        for (d, m) in self.axes() {
            let (a, b, c) = m.state_space();
            for i in 0..b.len() {
                for j in 0..b.len() {
                    ac[(k + i, k + j)] = a[i][j];
                }
                bc[(k + i, d)] = b[i];
                fc[(d, k + i)] = -m.current_gain() * c[i];
            }
            k += b.len();
        }
        (ac, bc, fc)
    }

    /// (D, pinned): the magnets' controlled push at s (on top of K's -k_m), -D(s) q, n_dof square; D(s) = k_i G(s)
    /// on each axis. With integral action it is infinite at s = 0: a steady load cannot move the journal there, so
    /// those DOFs are `pinned`, held at 0.
    pub fn support_stiffness(&self, s: c64) -> (Mat<c64>, Vec<usize>) {
        let n = self.n_dof();
        let mut d = Mat::<c64>::zeros(n, n);
        let mut pinned = Vec::new();
        for (j, m) in self.axes() {
            if s == c64::new(0.0, 0.0) && m.integral() {
                pinned.push(j);
            } else {
                d[(j, j)] = m.current_gain() * m.gain(s);
            }
        }
        (d, pinned)
    }

    /// Q from (Z + D(s)) Q = f: Z the rest of the dynamic stiffness at s, D the magnets' (`support_stiffness`).
    pub fn dynamic_solve(&self, z: &Mat<c64>, f: &[c64], s: c64) -> Vec<c64> {
        let n = z.nrows();
        let mut z = z.clone();
        let mut f = f.to_vec();
        if self.magnets() {
            let (d, pinned) = self.support_stiffness(s);
            z += &d;
            for p in pinned {
                for j in 0..n {
                    z[(p, j)] = c64::new(0.0, 0.0);
                }
                z[(p, p)] = c64::new(1.0, 0.0);
                f[p] = c64::new(0.0, 0.0);
            }
        }
        let q = z.partial_piv_lu().solve(Mat::<c64>::from_fn(n, 1, |i, _| f[i]));
        (0..n).map(|i| q[(i, 0)]).collect()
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
        let red = self.reduced();
        let ks = &red.k;
        let mp = self.plane_mass_of(&red);
        let p = ks.nrows();
        let shift: Vec<f64> = (0..p).map(|i| if [0, 1, 3].contains(&i) { 1.0 } else { 0.0 }).collect();
        let f: Vec<f64> = (0..p)
            .map(|i| -self.gravity * (0..p).map(|j| mp[(i, j)] * shift[j]).sum::<f64>())
            .collect();
        // Held: everything but the journals, with them pinned.
        let rest: Vec<usize> = (0..p).filter(|i| *i != 0 && *i != 3).collect();
        let krr = Mat::from_fn(rest.len(), rest.len(), |i, j| ks[(rest[i], rest[j])]);
        let fr: Vec<f64> = rest.iter().map(|&i| f[i]).collect();
        let held = solve_real(&krr, &fr);
        let push = |j: usize| rest.iter().zip(&held).map(|(&i, h)| ks[(j, i)] * h).sum::<f64>() - f[j];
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
        let n = self.n_dof();
        let mut out = FilmTerms {
            k: Mat::zeros(n, n),
            c: Mat::zeros(n, n),
            p: vec![0.0; n],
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

    /// True if the stiffness changes as the shaft turns: an asymmetric shaft, or an open or breathing crack.
    pub fn periodic(&self) -> bool {
        self.asymmetry != 0.0 || self.crack_opening() > 0.0
    }

    /// (K_c, K_s): the asymmetric shaft's stiffness less its mean is cos 2θ K_c + sin 2θ K_s, θ = φ + α.
    pub fn deviatoric(&self) -> (Mat<f64>, Mat<f64>) {
        let dk = faer::Scale(self.asymmetry) * self.shaft_stiffness();
        let neg = faer::Scale(-1.0) * &dk;
        let zero = Mat::zeros(dk.nrows(), dk.ncols());
        (
            Self::blocks(&dk, &neg, None, None),
            Self::blocks(&zero, &zero, Some(&dk), Some(&dk)),
        )
    }

    /// K + Ω H + the turning part at shaft angle φ: the whole stiffness at that instant.
    pub fn stiffness_at(&self, omega: f64, phase: f64) -> Mat<f64> {
        let mut k = self.stiffness(omega);
        for (h, e) in self.harmonics() {
            let turn = c64::from_polar(2.0, h as f64 * phase);
            k += Mat::from_fn(e.nrows(), e.ncols(), |i, j| (turn * e[(i, j)]).re);
        }
        k
    }

    /// True if both bearings are alike in x and y and turn alike (no film or magnet, a pure turn for their cross terms).
    pub fn isotropic_supports(&self) -> bool {
        [self.bearing_a, self.bearing_b].iter().all(|b| {
            b.film.is_none()
                && b.magnet.is_none()
                && b.kx == b.ky
                && b.cx == b.cy
                && b.cxy == 0.0
                && b.cyx == 0.0
                && b.k_yx() == -b.kxy
        })
    }

    /// True if the rotor is time-invariant in axes turning with the shaft: its stiffness turns rigidly with it
    /// (only 2X: not a breathing crack), on isotropic supports.
    pub fn rotating_frame(&self) -> bool {
        self.spacing() == 2 && self.isotropic_supports()
    }

    /// The same rotor with a round shaft as stiff as this one's stiff (or soft) axis: EI(1 ± Δ). A crack's axes
    /// are along its mouth (soft) and across: it takes ḡ D_o and ḡ D_a off them on average (ḡ = crack_opening),
    /// so each axis's round shaft has a crack held open that takes that off both planes; with an asymmetry too,
    /// the crack's mean loss goes on both axes (approximate).
    pub fn axis_system(&self, stiff: bool) -> Self {
        let f = 1.0 + if stiff { self.asymmetry } else { -self.asymmetry };
        let out = Self {
            youngs: self.youngs * f,
            asymmetry: 0.0,
            ..self.clone()
        };
        let opening = self.crack_opening();
        let Some(crack) = self.crack.filter(|_| opening > 0.0) else {
            return Self { crack: None, ..out };
        };
        let (_, s) = self.crack_hinge();
        let (co, ca) = self.crack_compliances();
        let taus = [co / (1.0 + co * s), ca / (1.0 + ca * s)]; // each loss is b bᵀ τ
        let tau = opening
            * if self.asymmetry != 0.0 {
                0.5 * (taus[0] + taus[1])
            } else if stiff {
                taus[1]
            } else {
                taus[0]
            };
        // Its hinge's b and s scale with EI, by f: f² τ(c') = τ.
        let c = if f > tau * s { tau / (f * (f - tau * s)) } else { 1e12 };
        Self {
            crack: Some(Crack {
                breathing: false,
                compliance: Some((c, c)),
                ..crack
            }),
            ..out
        }
    }

    /// M⁻¹: diagonal for the massless shaft, full once the shaft's mass couples the DOFs (`mass_inverse`).
    pub fn mass_inverse(&self) -> Mat<f64> {
        let m = self.matrices().0;
        let n = m.nrows();
        let diagonal = (0..n).all(|i| (0..n).all(|j| i == j || m[(i, j)] == 0.0));
        if diagonal {
            Mat::from_fn(n, n, |i, j| if i == j { 1.0 / m[(i, i)] } else { 0.0 })
        } else {
            m.partial_piv_lu().solve(Mat::<f64>::identity(n, n))
        }
    }

    /// A(Ω) (n_states square) for z = [q, q', x_c]: z' = A z + B u.
    pub fn state_matrix(&self, omega: f64) -> Mat<f64> {
        self.state_parts().at(self, omega)
    }

    /// A(Ω)'s parts that don't change with the speed, to build A at many speeds (`StateParts::at`).
    pub fn state_parts(&self) -> StateParts {
        let (_, c, g, k) = self.matrices();
        StateParts {
            g,
            k,
            circulatory: self.speed_dependent().then(|| self.circulatory()),
            c,
            minv: self.mass_inverse(),
            control: self.magnets().then(|| self.control()),
            n_states: self.n_states(),
        }
    }

    /// B (n_states × n): the inputs u = f (n), a force or moment on each DOF.
    pub fn input_matrix(&self) -> Mat<f64> {
        let minv = self.mass_inverse();
        let n = minv.nrows();
        Mat::from_fn(self.n_states(), n, |i, j| {
            if (n..2 * n).contains(&i) { minv[(i - n, j)] } else { 0.0 }
        })
    }

    /// The state z (n_states) where gravity alone holds the rotor still at speed Ω: A z + B f_g = 0; its q at shaft
    /// angle `phase` on an asymmetric shaft (`static_state`). Its controllers' states hold the weight on the
    /// magnets.
    pub fn static_state(&self, omega: f64, phase: Option<f64>) -> Vec<f64> {
        let ns = self.n_states();
        if self.gravity == 0.0 {
            return vec![0.0; ns];
        }
        let mut a = self.state_matrix(omega);
        let n = self.n_dof();
        if let Some(phi) = phase {
            let mk = self.mass_inverse() * self.stiffness_at(omega, phi);
            for i in 0..n {
                for j in 0..n {
                    a[(n + i, j)] = -mk[(i, j)];
                }
            }
        }
        let f = self.gravity_load(omega);
        let bf = self.input_matrix() * Mat::from_fn(n, 1, |i, _| f[i]);
        let rhs = Mat::from_fn(ns, 1, |i, _| -bf[(i, 0)]);
        let z = a.partial_piv_lu().solve(rhs);
        (0..ns).map(|i| z[(i, 0)]).collect()
    }

    /// f_g (n_dof): the journals', the disk's and the shaft's weights in -y, with films also the load p(Ω) that
    /// holds them.
    pub fn gravity_load(&self, omega: f64) -> Vec<f64> {
        let mp = self.plane_mass();
        let p = mp.nrows();
        // The stations moving together, the slope at the disk held, is a rigid shift (modal coordinates 0).
        let shift: Vec<f64> = (0..p).map(|i| if [0, 1, 3].contains(&i) { 1.0 } else { 0.0 }).collect();
        let fy: Vec<f64> = (0..p)
            .map(|i| -self.gravity * (0..p).map(|j| mp[(i, j)] * shift[j]).sum::<f64>())
            .collect();
        let mut f = merge(&vec![0.0; p], &fy);
        if self.films() && self.gravity != 0.0 {
            let pf = self.film_terms(omega).p;
            f.iter_mut().zip(pf).for_each(|(a, b)| *a += b);
        }
        f
    }

    /// q_s: where gravity holds the rotor at speed Ω; an asymmetric shaft's, the mean of its periodic response.
    pub fn static_deflection(&self, omega: f64) -> Result<Vec<f64>> {
        if self.gravity == 0.0 {
            return Ok(vec![0.0; self.n_dof()]);
        }
        if self.periodic() {
            return Ok(self.gravity_response(omega)?.0.iter().map(|q| q.re).collect());
        }
        if self.magnets() {
            // the magnets' push has states of their own
            let mut z = self.static_state(omega, None);
            z.truncate(self.n_dof());
            return Ok(z);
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
        if self.magnets() {
            let mut z = self.static_state(0.0, Some(phase));
            z.truncate(self.n_dof());
            return Ok(z);
        }
        Ok(solve_real(&self.stiffness_at(0.0, phase), &self.gravity_load(0.0)))
    }

    /// Gravity's steady state at a constant speed (`rotor_modes.gravity_response`): (the mean sag Q_0, the 2X
    /// vector Q_2). A round shaft just sags; a turning one's weight acts on a stiffness that changes as it turns,
    /// so it vibrates too, by harmonic balance over the even harmonics (all of them with a breathing crack, whose
    /// stiffness changes once a turn).
    pub fn gravity_response(&self, omega: f64) -> Result<(Vec<c64>, Vec<c64>)> {
        let n = self.n_dof();
        if !self.periodic() {
            let q = self.static_deflection(omega)?;
            return Ok((
                q.iter().map(|&v| c64::new(v, 0.0)).collect(),
                vec![c64::new(0.0, 0.0); n],
            ));
        }
        let orders = self.harmonic_orders(Some(false));
        let fg = self.gravity_load(omega);
        let zero = orders.iter().position(|&k| k == 0).expect("the even orders hold 0");
        let mut loads = vec![vec![c64::new(0.0, 0.0); n]; orders.len()];
        loads[zero] = fg.iter().map(|&v| c64::new(v, 0.0)).collect();
        let q = self.harmonic_response(omega, &orders, &loads);
        let two = orders.iter().position(|&k| k == 2);
        let q2 = two.map_or(vec![c64::new(0.0, 0.0); n], |i| q[i].iter().map(|v| v * 2.0).collect());
        Ok((q[zero].clone(), q2))
    }

    /// The harmonics of φ a turning shaft's steady state needs (`harmonic_orders`): odd (to a 1X load), even (to
    /// gravity) or all (`None`). On isotropic supports a turning shaft's chain closes at once (1X stays ±1, the
    /// sag gives only ±2); otherwise `HARMONICS` each side; a breathing crack shifts them by 1, so every load
    /// reaches every harmonic: 2 `HARMONICS` each side, whichever is asked.
    pub fn harmonic_orders(&self, odd: Option<bool>) -> Vec<i32> {
        let h = HARMONICS as i32;
        if self.spacing() == 1 {
            return (-2 * h..=2 * h).collect();
        }
        let top = if self.rotating_frame() { 1 } else { 2 * h - 1 };
        match odd {
            None => (-top - 1..=top + 1).collect(),
            Some(true) => (-top..=top).step_by(2).collect(),
            Some(false) => (-top - 1..=top + 1).step_by(2).collect(),
        }
    }

    /// Harmonic balance at constant speed Ω (`harmonic_response`): the periodic q = Σ Q_k e^{ikφ} under
    /// f = Σ F_k e^{ikφ}, for the `orders` k (in order) and their loads F_k. Row k reads (K(Ω) - k²Ω²M +
    /// ikΩ(C(Ω) + ΩG)) Q_k + Σ_j E_j Q_{k-j} = F_k, harmonics past the ends taken as zero; magnetic bearings add
    /// their push to row k, and at k = 0 with integral action their journals are held at the center.
    pub fn harmonic_response(&self, omega: f64, orders: &[i32], loads: &[Vec<c64>]) -> Vec<Vec<c64>> {
        let (m, _, g, _) = self.matrices();
        let (k, c) = (self.stiffness(omega), self.damping(omega));
        let e = self.harmonics();
        let n = m.nrows();
        let size = orders.len() * n;
        let mut a = Mat::<c64>::zeros(size, size);
        let mut f: Vec<c64> = loads.iter().flatten().copied().collect();
        for (i, &ko) in orders.iter().enumerate() {
            let s = f64::from(ko) * omega;
            for r in 0..n {
                for q in 0..n {
                    let re = k[(r, q)] - s * s * m[(r, q)];
                    let im = s * (c[(r, q)] + omega * g[(r, q)]);
                    a[(i * n + r, i * n + q)] = c64::new(re, im);
                }
            }
            for (j, &kj) in orders.iter().enumerate() {
                let gap = ko - kj;
                if let Some((_, ej)) = e.iter().find(|(h, _)| *h as i32 == gap.abs())
                    && gap != 0
                {
                    for r in 0..n {
                        for q in 0..n {
                            let v = ej[(r, q)];
                            a[(i * n + r, j * n + q)] = if gap > 0 { v } else { v.conj() };
                        }
                    }
                }
            }
            if self.magnets() {
                let (d, pinned) = self.support_stiffness(c64::new(0.0, s));
                for r in 0..n {
                    for q in 0..n {
                        a[(i * n + r, i * n + q)] += d[(r, q)];
                    }
                }
                for &p in &pinned {
                    let row = i * n + p;
                    for col in 0..size {
                        a[(row, col)] = c64::new(0.0, 0.0);
                    }
                    a[(row, row)] = c64::new(1.0, 0.0);
                    f[row] = c64::new(0.0, 0.0);
                }
            }
        }
        let sol = a.partial_piv_lu().solve(Mat::from_fn(size, 1, |i, _| f[i]));
        (0..orders.len())
            .map(|i| (0..n).map(|r| sol[(i * n + r, 0)]).collect())
            .collect()
    }
}

/// Harmonics kept each side of the 1X (or 0X) one for a turning shaft off isotropic supports.
pub const HARMONICS: usize = 3;

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// F(a/h): K = σ √(πa) F for an edge crack of depth a in a strip of height h (Tada's fits, 0.5 %).
fn edge_crack_factor(s: f64, bending: bool) -> f64 {
    let x = 0.5 * PI * s;
    let root = (x.tan() / x).sqrt() / x.cos();
    if bending {
        root * (0.923 + 0.199 * (1.0 - x.sin()).powi(4))
    } else {
        root * (0.752 + 2.02 * s + 0.37 * (1.0 - x.sin()).powi(3))
    }
}

/// A straight-fronted crack's bending compliance in a round shaft, per (1 - ν²)/(E R³): (opening, across), by
/// its depth a/D from the surface (Dimarogonas and Papadopoulos; `crack_compliance`, by `numeric::leggauss`). The crack is cut into
/// strips across its front, each an edge crack in a strip as tall as the shaft there; the energy released as it
/// grows gives the extra rotation across it under a bending moment.
pub fn crack_compliance(depth: f64) -> (f64, f64) {
    if depth <= 0.0 {
        return (0.0, 0.0);
    }
    let (radius, a) = (1.0f64, 2.0 * depth);
    let half = (a * (2.0 * radius - a)).sqrt(); // half the crack front's length
    let inertia = PI * radius.powi(4) / 4.0;
    let (x, w) = crate::numeric::leggauss(96);
    let (mut opening, mut across) = (0.0, 0.0);
    for (xi, wi) in x.iter().zip(&w) {
        let (xi, wx) = (half * xi, half * wi);
        let chord = (radius * radius - xi * xi).sqrt();
        let height = 2.0 * chord; // each strip's height, and its crack's depth
        let deep = chord - (radius - a);
        let (mut o, mut c) = (0.0, 0.0);
        for (xj, wj) in x.iter().zip(&w) {
            let alpha = 0.5 * deep * (xj + 1.0);
            let wa = 0.5 * deep * wj;
            let s = alpha / height;
            o += wa * (0.5 * height / inertia).powi(2) * PI * alpha * edge_crack_factor(s, true).powi(2);
            c += wa * (xi / inertia).powi(2) * PI * alpha * edge_crack_factor(s, false).powi(2);
        }
        opening += wx * o;
        across += wx * c;
    }
    (2.0 * opening, 2.0 * across)
}

/// The shaft's stiffness at the disk with the bearings held, from one plane's shaft stiffness: 1/(k⁻¹)₀₀ of
/// its disk block.
fn disc_stiffness_of(ks: &Mat<f64>) -> f64 {
    let det = ks[(1, 1)] * ks[(2, 2)] - ks[(1, 2)] * ks[(2, 1)];
    det / ks[(2, 2)]
}

/// The shaft's modes with the stations held, up to `MODE_LIMIT` (at most `MAX_MODES`): (ω², shapes), lowest
/// first, mass-normalized, each shape's largest entry positive (`scipy.linalg.eigh`, as `_reduced` takes them).
fn fixed_interface_modes(k: &Mat<f64>, m: &Mat<f64>) -> (Vec<f64>, Mat<f64>) {
    let n = k.nrows();
    let l = m
        .llt(Side::Lower)
        .expect("a shaft with mass has a positive definite mass matrix")
        .L()
        .to_owned();
    let linv = l.partial_piv_lu().solve(Mat::<f64>::identity(n, n));
    let a = &linv * k * linv.transpose();
    let a = Mat::from_fn(n, n, |i, j| 0.5 * (a[(i, j)] + a[(j, i)]));
    let e = crate::numeric::self_adjoint_eigen(a.as_ref()).expect("the shaft's fixed-interface modes");
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&p, &q| e.S()[p].total_cmp(&e.S()[q]));
    let limit = (2.0 * PI * MODE_LIMIT).powi(2);
    let r = order.iter().filter(|&&i| e.S()[i] <= limit).count().min(MAX_MODES);
    let phi = linv.transpose() * e.U();
    let mut shapes = Mat::zeros(n, r);
    for (c, &i) in order.iter().take(r).enumerate() {
        // The first largest entry, as NumPy's argmax.
        let big = (0..n).fold(0, |b, j| if phi[(j, i)].abs() > phi[(b, i)].abs() { j } else { b });
        let sign = phi[(big, i)].signum();
        for j in 0..n {
            shapes[(j, c)] = sign * phi[(j, i)];
        }
    }
    (order.iter().take(r).map(|&i| e.S()[i]).collect(), shapes)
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

/// A(Ω)'s parts that don't change with the speed (`RotorSystem::state_parts`): a run-up needs A at a new speed every
/// chunk, and a cracked shaft's matrices take a millisecond to assemble (#911). `at` builds A as `state_matrix`
/// always has, the same sums in the same order, so its numbers are the same to the bit.
#[derive(Clone, Debug)]
pub struct StateParts {
    g: Mat<f64>,
    /// The stiffness at rest (K, with a crack's mean).
    k: Mat<f64>,
    /// H, where the stiffness turns with the speed (`speed_dependent`): K + Ω H.
    circulatory: Option<Mat<f64>>,
    c: Mat<f64>,
    pub minv: Mat<f64>,
    /// The magnets' controllers (A_c, B_c, F_c).
    control: Option<(Mat<f64>, Mat<f64>, Mat<f64>)>,
    n_states: usize,
}

impl StateParts {
    /// A(Ω) of `system`, the one these parts are of (its films, if any, are worked out at Ω here).
    pub fn at(&self, system: &RotorSystem, omega: f64) -> Mat<f64> {
        let films = system.films().then(|| system.film_terms(omega));
        // `stiffness`: the films' terms join only a speed-dependent rotor's
        let k = match (&self.circulatory, &films) {
            (Some(h), Some(f)) => &self.k + faer::Scale(omega) * h + &f.k,
            (Some(h), None) => &self.k + faer::Scale(omega) * h,
            (None, _) => self.k.clone(),
        };
        let c = match &films {
            Some(f) => &self.c + &f.c,
            None => self.c.clone(),
        };
        let c = c + faer::Scale(omega) * &self.g;
        let minv = &self.minv;
        let (mk, mc) = (minv * &k, minv * &c);
        let n = k.nrows();
        let mut a = Mat::from_fn(self.n_states, self.n_states, |i, j| match (i < n, j < n) {
            (true, true) => 0.0,
            (true, false) => f64::from(u8::from(j - n == i)),
            (false, true) if i < 2 * n => -mk[(i - n, j)],
            (false, false) if i < 2 * n && j < 2 * n => -mc[(i - n, j - n)],
            _ => 0.0,
        });
        if let Some((ac, bc, fc)) = &self.control {
            let mf = minv * fc;
            let nc = ac.nrows();
            for i in 0..n {
                for j in 0..nc {
                    a[(n + i, 2 * n + j)] = mf[(i, j)];
                }
            }
            for i in 0..nc {
                for j in 0..n {
                    a[(2 * n + i, j)] = bc[(i, j)];
                }
                for j in 0..nc {
                    a[(2 * n + i, 2 * n + j)] = ac[(i, j)];
                }
            }
        }
        a
    }

    /// B (n_states × n), as `RotorSystem::input_matrix`.
    pub fn input_matrix(&self) -> Mat<f64> {
        let n = self.minv.nrows();
        Mat::from_fn(self.n_states, n, |i, j| {
            if (n..2 * n).contains(&i) {
                self.minv[(i - n, j)]
            } else {
                0.0
            }
        })
    }
}
