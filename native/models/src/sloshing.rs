//! Sloshing: the free surface of a liquid in a rectangular tank, its modes, the spring–mass analog and a tuned
//! liquid damper (`core/sloshing.py`, which this mirrors; its docstring has the physics).
//!
//! ω_n² = g k_n tanh(k_n h), k_n = nπ/L. A sideways motion excites the odd modes only; each is a mass m_n =
//! m_L 8 tanh(k_n h)/(n³π³ h/L) on a spring m_n ω_n², the rest of the liquid, m₀, moving with the tank. A tuned
//! liquid damper is such a tank on a structure of one mode; `damper_response` eliminates its sloshing masses
//! exactly, and `den_hartog` gives the classical tuning.
//!
//! The Python's `tank_flow` and `peak_against_depth` feed only its notes' figures, so they aren't here.

use std::f64::consts::PI;

use faer::c64;

use crate::added_mass::WATER;
use crate::duffing::np_sum;
use crate::seismic::geomspace;

pub const G: f64 = 9.81; // m/s²
pub const TERMS: usize = 2000; // odd modes summed for the rigid mass (the tail goes as 1/n³)
const TWO_PI: f64 = 2.0 * PI;

/// A rectangular tank of length L (along its motion) and breadth B, filled to depth h.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tank {
    pub length: f64, // m
    pub depth: f64,
    pub breadth: f64,
    pub fluid: f64, // kg/m³
}

impl Default for Tank {
    fn default() -> Self {
        Self {
            length: 1.0,
            depth: 0.5,
            breadth: 1.0,
            fluid: WATER,
        }
    }
}

impl Tank {
    pub fn new(length: f64, depth: f64, breadth: f64) -> Self {
        Self {
            length,
            depth,
            breadth,
            fluid: WATER,
        }
    }

    pub fn liquid_mass(&self) -> f64 {
        self.fluid * self.length * self.breadth * self.depth
    }
}

pub fn wavenumber(tank: &Tank, n: usize) -> f64 {
    n as f64 * PI / tank.length
}

/// ω_n = √(g k_n tanh(k_n h)), rad/s.
pub fn slosh_omega(tank: &Tank, n: usize) -> f64 {
    let k = wavenumber(tank, n);
    (G * k * (k * tank.depth).tanh()).sqrt()
}

pub fn slosh_frequency(tank: &Tank, n: usize) -> f64 {
    slosh_omega(tank, n) / TWO_PI
}

/// The analog's mass for mode n: m_L 8 tanh(k_n h)/(n³π³ h/L) for odd n, 0 for even (not excited sideways).
pub fn slosh_mass(tank: &Tank, n: usize) -> f64 {
    if n.is_multiple_of(2) {
        return 0.0;
    }
    let k = wavenumber(tank, n);
    tank.liquid_mass() * 8.0 * (k * tank.depth).tanh() / ((n as f64).powi(3) * PI.powi(3) * tank.depth / tank.length)
}

/// The odd modes 1, 3, 5, … , `count` of them.
pub fn odd(count: usize) -> impl Iterator<Item = usize> {
    (0..count).map(|i| 2 * i + 1)
}

/// m₀ = m_L − Σ m_n: the liquid that moves with the tank (summed as NumPy does).
pub fn rigid_mass(tank: &Tank) -> f64 {
    let m: Vec<f64> = odd(TERMS).map(|n| slosh_mass(tank, n)).collect();
    tank.liquid_mass() - np_sum(&m)
}

/// The walls' force over the tank's acceleration (complex, kg) at each of `f` (Hz), each mode damped by ζ: m₀ +
/// Σ m_n (ω_n² + 2iζω_nω)/(ω_n² − ω² + 2iζω_nω), over `modes` odd modes.
pub fn effective_mass(tank: &Tank, f: &[f64], zeta: f64, modes: usize) -> Vec<c64> {
    let m0 = rigid_mass(tank);
    f.iter()
        .map(|fi| {
            let w = TWO_PI * fi;
            let terms: Vec<c64> = odd(modes)
                .map(|n| {
                    let wn = slosh_omega(tank, n);
                    let stiff = c64::new(wn * wn, 2.0 * zeta * wn * w);
                    stiff * slosh_mass(tank, n) / (stiff - w * w)
                })
                .collect();
            let re: Vec<f64> = terms.iter().map(|t| t.re).collect();
            let im: Vec<f64> = terms.iter().map(|t| t.im).collect();
            c64::new(m0 + np_sum(&re), np_sum(&im))
        })
        .collect()
}

// ------------------------------------------------------------------ a damper

/// The structure the damper sits on, as one mode: its mass, natural frequency and damping ratio.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Structure {
    pub mass: f64,      // kg
    pub frequency: f64, // Hz
    pub zeta: f64,
}

impl Default for Structure {
    fn default() -> Self {
        Self {
            mass: 10000.0,
            frequency: 0.5,
            zeta: 0.01,
        }
    }
}

/// `count` identical tanks on the structure, their sloshing damped by ζ_d (screens, baffles).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Damper {
    pub tank: Tank,
    pub count: usize,
    pub zeta: f64,
    pub modes: usize, // odd modes kept as springs (the rest are rigid)
}

impl Damper {
    pub fn new(tank: Tank, count: usize, zeta: f64) -> Self {
        Self {
            tank,
            count,
            zeta,
            modes: 3,
        }
    }

    /// The sloshing masses of modes 1, 3, 5, …, all the tanks'.
    pub fn masses(&self) -> Vec<f64> {
        odd(self.modes)
            .map(|n| self.count as f64 * slosh_mass(&self.tank, n))
            .collect()
    }

    pub fn omegas(&self) -> Vec<f64> {
        odd(self.modes).map(|n| slosh_omega(&self.tank, n)).collect()
    }

    /// All the liquid but the sloshing masses kept: it moves with the structure.
    pub fn rigid(&self) -> f64 {
        self.liquid() - np_sum(&self.masses())
    }

    pub fn liquid(&self) -> f64 {
        self.count as f64 * self.tank.liquid_mass()
    }
}

/// μ = m₁ over everything else that moves with the structure.
pub fn mass_ratio(structure: &Structure, damper: &Damper) -> f64 {
    let m1 = damper.masses()[0];
    m1 / (structure.mass + damper.liquid() - m1)
}

/// The structure's frequency carrying all but the first sloshing mass rigidly, Hz.
pub fn loaded_frequency(structure: &Structure, damper: &Damper) -> f64 {
    let m1 = damper.masses()[0];
    structure.frequency * (structure.mass / (structure.mass + damper.liquid() - m1)).sqrt()
}

/// Den Hartog's tuned mass damper for a force on an undamped structure: the damper's frequency over the
/// structure's, its damping ratio and the peak amplification.
pub fn den_hartog(mu: f64) -> (f64, f64, f64) {
    (
        1.0 / (1.0 + mu),
        (3.0 * mu / (8.0 * (1.0 + mu).powi(3))).sqrt(),
        (1.0 + 2.0 / mu).sqrt(),
    )
}

/// The structure's displacement under a force, over its static deflection F/k (complex), at each of `f` (Hz), the
/// damper's sloshing masses eliminated: each adds −ω²m(k + iωc)/(k + iωc − ω²m) to its dynamic stiffness. None:
/// the structure alone.
pub fn damper_response(structure: &Structure, damper: Option<&Damper>, f: &[f64]) -> Vec<c64> {
    let ws = TWO_PI * structure.frequency;
    let k = structure.mass * ws * ws;
    let (masses, omegas) = damper.map_or((vec![], vec![]), |d| (d.masses(), d.omegas()));
    f.iter()
        .map(|fi| {
            let w = TWO_PI * fi;
            let mut z = c64::new(
                k - w * w * structure.mass,
                2.0 * structure.zeta * structure.mass * ws * w,
            );
            if let Some(d) = damper {
                z -= w * w * d.rigid();
                for (m, wn) in masses.iter().zip(&omegas) {
                    let spring = c64::new(wn * wn, 2.0 * d.zeta * wn * w) * *m; // k + iωc
                    z -= spring * (w * w * m) / (spring - w * w * m);
                }
            }
            c64::new(k, 0.0) / z
        })
        .collect()
}

/// Frequencies about the structure's, fine enough for a lightly damped damper's peaks.
pub fn response_band(structure: &Structure, points: usize) -> Vec<f64> {
    geomspace(structure.frequency / 3.0, structure.frequency * 2.0, points)
}

pub fn peak(structure: &Structure, damper: Option<&Damper>, points: usize) -> f64 {
    damper_response(structure, damper, &response_band(structure, points))
        .iter()
        .map(|z| z.norm())
        .fold(0.0, f64::max)
}
