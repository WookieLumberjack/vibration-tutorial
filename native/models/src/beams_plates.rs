//! Thick beams and plates in closed form: Timoshenko's corrections, and two-dimensional modes
//! (`core/beams_plates.py`).
//!
//! A simply supported beam of rectangular section has the modes sin(kx), k = nπ/L, in every theory, so each
//! theory's frequency is a root of a small determinant: Euler–Bernoulli, Rayleigh (rotary inertia), shear only,
//! and Timoshenko (both; its second root the thickness-shear branch). A simply supported rectangular plate's modes
//! are sin(mπx/a) sin(nπy/b), a clamped circular plate's J_n and I_n with cos nθ (its roots λ don't depend on the
//! plate, so the lowest are found once, `lowest`, and every plate scales them).
//!
//! Working on it: `tests/continuum.rs` checks it against `tests/golden/continuum.json`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::PI;

use crate::numeric::{bessel_i, bessel_ie, bessel_j, brent};

pub const TWO_PI: f64 = 2.0 * PI;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    pub e: f64,   // Pa
    pub nu: f64,  // Poisson's ratio
    pub rho: f64, // kg/m³
}

impl Default for Material {
    fn default() -> Self {
        Self {
            e: 210e9,
            nu: 0.3,
            rho: 7850.0,
        }
    }
}

impl Material {
    pub fn g(&self) -> f64 {
        self.e / (2.0 * (1.0 + self.nu))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Theory {
    Euler,
    Rayleigh,
    Shear,
    Timoshenko,
}

pub const THEORIES: [Theory; 4] = [Theory::Euler, Theory::Rayleigh, Theory::Shear, Theory::Timoshenko];

impl Theory {
    pub fn name(self) -> &'static str {
        match self {
            Theory::Euler => "Euler–Bernoulli",
            Theory::Rayleigh => "Rayleigh (rotary inertia)",
            Theory::Shear => "Shear only",
            Theory::Timoshenko => "Timoshenko (both)",
        }
    }

    pub fn from_name(name: &str) -> Option<Theory> {
        THEORIES.into_iter().find(|t| t.name() == name)
    }
}

/// A simply supported beam, length L, rectangular section depth h × width b.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Beam {
    pub length: f64,
    pub depth: f64,
    pub width: f64,
    pub material: Material,
    pub kappa: f64, // shear coefficient of a rectangle
}

impl Default for Beam {
    fn default() -> Self {
        Self {
            length: 1.0,
            depth: 0.1,
            width: 0.05,
            material: Material::default(),
            kappa: 5.0 / 6.0,
        }
    }
}

impl Beam {
    pub fn new(length: f64, depth: f64, width: f64, material: Material) -> Self {
        Self {
            length,
            depth,
            width,
            material,
            ..Self::default()
        }
    }

    pub fn area(&self) -> f64 {
        self.depth * self.width
    }

    pub fn inertia(&self) -> f64 {
        self.width * self.depth.powi(3) / 12.0
    }
}

/// ω for the wave sin(kx): the lower root (bending), or with `upper` Timoshenko's upper one (thickness shear).
/// Timoshenko's det [[κGAk² − ρAω², −κGAk], [−κGAk, EIk² + κGA − ρIω²]] = 0 is a quadratic in ω²; Rayleigh is its
/// κG → ∞ limit, shear-only its ρI → 0 limit.
pub fn beam_omega(beam: &Beam, k: f64, theory: Theory, upper: bool) -> f64 {
    let m = beam.material;
    let (a, i, e, rho) = (beam.area(), beam.inertia(), m.e, m.rho);
    let s = beam.kappa * m.g() * a;
    let ei4 = e * i * k.powi(4);
    match theory {
        Theory::Euler => (ei4 / (rho * a)).sqrt(),
        Theory::Rayleigh => (ei4 / (rho * a + rho * i * k * k)).sqrt(),
        Theory::Shear => (s * k * k * e * i * k * k / (e * i * k * k + s) / (rho * a)).sqrt(),
        Theory::Timoshenko => {
            let qa = rho * a * rho * i;
            let qb = rho * a * (e * i * k * k + s) + rho * i * s * k * k;
            let qc = s * k * k * e * i * k * k;
            let disc = (qb * qb - 4.0 * qa * qc).sqrt();
            if upper {
                ((qb + disc) / (2.0 * qa)).sqrt()
            } else {
                (2.0 * qc / (qb + disc)).sqrt() // the stable form of (b − disc)/2a
            }
        }
    }
}

/// The first `count` bending frequencies (Hz) of the simply supported beam.
pub fn beam_frequencies(beam: &Beam, count: usize, theory: Theory) -> Vec<f64> {
    (1..=count)
        .map(|n| beam_omega(beam, n as f64 * PI / beam.length, theory, false) / TWO_PI)
        .collect()
}

// --------------------------------------------------------------------------------------------- plates

/// A plate a × b (or radius a when circular), thickness h.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plate {
    pub a: f64,
    pub b: f64,
    pub thickness: f64,
    pub material: Material,
    pub circular: bool,
}

impl Default for Plate {
    fn default() -> Self {
        Self {
            a: 0.6,
            b: 0.4,
            thickness: 0.003,
            material: Material::default(),
            circular: false,
        }
    }
}

impl Plate {
    /// D = E h³ / 12(1 − ν²).
    pub fn rigidity(&self) -> f64 {
        let m = self.material;
        m.e * self.thickness.powi(3) / (12.0 * (1.0 - m.nu * m.nu))
    }

    pub fn surface_mass(&self) -> f64 {
        self.material.rho * self.thickness
    }

    pub fn area(&self) -> f64 {
        if self.circular {
            PI * self.a * self.a
        } else {
            self.a * self.b
        }
    }

    /// √(D/ρh).
    pub fn scale(&self) -> f64 {
        (self.rigidity() / self.surface_mass()).sqrt()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlateMode {
    pub m: usize, // rectangular: half waves along a; circular: nodal diameters n
    pub n: usize, // rectangular: half waves along b; circular: the root's index s (s − 1 nodal circles)
    pub freq_hz: f64,
    pub root: f64, // circular: λ
}

/// The simply supported rectangle's lowest `count` modes: ω = π² (m²/a² + n²/b²) √(D/ρh).
pub fn rect_modes(plate: &Plate, count: usize) -> Vec<PlateMode> {
    let top = (2.0 * (count as f64).sqrt()).ceil() as usize + 4;
    let mut modes: Vec<PlateMode> = (1..=top)
        .flat_map(|m| {
            (1..=top).map(move |n| PlateMode {
                m,
                n,
                freq_hz: PI
                    * PI
                    * ((m * m) as f64 / (plate.a * plate.a) + (n * n) as f64 / (plate.b * plate.b))
                    * plate.scale()
                    / TWO_PI,
                root: 0.0,
            })
        })
        .collect();
    modes.sort_by(|p, q| p.freq_hz.total_cmp(&q.freq_hz).then(p.m.cmp(&q.m)).then(p.n.cmp(&q.n)));
    modes.truncate(count);
    modes
}

/// J_n(λ) I_{n+1}(λ) + I_n(λ) J_{n+1}(λ), scaled by e^−λ: zero at the clamped circular plate's roots.
fn clamped(n: u32, lam: f64) -> f64 {
    bessel_j(n, lam) * bessel_ie(n + 1, lam) + bessel_ie(n, lam) * bessel_j(n + 1, lam)
}

/// The first `count` λ (ω = λ² √(D/ρh) / a²) with n nodal diameters (those below `top`, if given): sign changes on
/// the Python's grid, each closed in on by Brent's method.
pub fn circular_roots(n: usize, count: usize, top: Option<f64>) -> Vec<f64> {
    let full = 4.0 * (count + n + 2) as f64;
    let end = top.unwrap_or(full);
    let points = ((4000.0 * end / full) as usize).max(50);
    let grid: Vec<f64> = (0..points)
        .map(|i| 0.5 + (end - 0.5) * i as f64 / (points - 1) as f64)
        .collect();
    let f = |t: f64| clamped(n as u32, t);
    let vals: Vec<f64> = grid.iter().map(|t| f(*t)).collect();
    let mut roots = Vec::new();
    for i in 0..points - 1 {
        if vals[i].signum() * vals[i + 1].signum() < 0.0 && vals[i] != 0.0 && vals[i + 1] != 0.0 {
            roots.push(brent(f, grid[i], grid[i + 1], 1e-14, 4.0 * f64::EPSILON));
            if roots.len() == count {
                break;
            }
        }
    }
    roots
}

/// A clamped circle's root: λ, its nodal diameters n and its index s.
type Root = (f64, usize, usize);

thread_local! {
    static LOWEST: RefCell<HashMap<usize, Vec<Root>>> = RefCell::new(HashMap::new());
}

/// The `count` smallest roots of the clamped circular plate, (λ, n, s), in order, found once (`_lowest`): n goes
/// up until one has no root below `top`, which doubles if that leaves fewer than `count`.
pub fn lowest(count: usize) -> Vec<(f64, usize, usize)> {
    if let Some(r) = LOWEST.with(|c| c.borrow().get(&count).cloned()) {
        return r;
    }
    let mut top = 4.0 * (count as f64).sqrt() + 10.0;
    let found = loop {
        let mut found = Vec::new();
        let mut n = 0;
        loop {
            let roots = circular_roots(n, count, Some(top));
            if roots.is_empty() {
                break;
            }
            found.extend(roots.into_iter().enumerate().map(|(s, lam)| (lam, n, s + 1)));
            n += 1;
        }
        if found.len() >= count {
            found.sort_by(|p: &(f64, usize, usize), q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)));
            found.truncate(count);
            break found;
        }
        top *= 2.0;
    };
    LOWEST.with(|c| c.borrow_mut().insert(count, found.clone()));
    found
}

/// The clamped circular plate's lowest `count` modes (each n ≥ 1 is a pair, cos nθ and sin nθ, listed once).
pub fn circular_modes(plate: &Plate, count: usize) -> Vec<PlateMode> {
    let scale = plate.scale() / (plate.a * plate.a * TWO_PI);
    lowest(count)
        .into_iter()
        .map(|(lam, n, s)| PlateMode {
            m: n,
            n: s,
            freq_hz: lam * lam * scale,
            root: lam,
        })
        .collect()
}

/// A clamped circular mode's radial part at r (in radii): J_n(λr) − J_n(λ)/I_n(λ) I_n(λr).
pub fn circular_radial(mode: &PlateMode, r: f64) -> f64 {
    let (n, lam) = (mode.m as u32, mode.root);
    let ratio = bessel_j(n, lam) / bessel_i(n, lam);
    bessel_j(n, lam * r) - ratio * bessel_i(n, lam * r)
}
