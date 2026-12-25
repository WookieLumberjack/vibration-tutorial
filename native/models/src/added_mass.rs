//! Added mass: the fluid a body has to push about when it accelerates (`core/added_mass.py`, which this mirrors;
//! its docstring has the physics). A sphere or a circular cylinder in an ideal fluid, open or inside a still
//! concentric wall: its added mass in closed form (½ρV and ρπR² open; Fritz's ρπR²(R_o² + R²)/(R_o² − R²) walled),
//! the wet frequency f √(m/(m + m_a)), and the potential flow about it, for drawing.
//!
//! The Python's plate (`plate_added_mass`, `avmi`) feeds only its notes' figures, so it isn't here.

use std::f64::consts::PI;

pub const WATER: f64 = 1000.0; // kg/m³
pub const AIR: f64 = 1.21;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Sphere,
    Cylinder,
}

/// A sphere or a cylinder of radius R and density ρ_s, in fluid of density ρ_f, inside a still concentric wall at
/// `outer` (∞: none).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    pub shape: Shape,
    pub radius: f64,  // m
    pub density: f64, // kg/m³
    pub fluid: f64,   // kg/m³
    pub outer: f64,   // m
}

impl Default for Body {
    fn default() -> Self {
        Self {
            shape: Shape::Cylinder,
            radius: 0.05,
            density: 7850.0,
            fluid: WATER,
            outer: f64::INFINITY,
        }
    }
}

impl Body {
    /// m³ (per meter of length for a cylinder).
    pub fn volume(&self) -> f64 {
        let r = self.radius;
        match self.shape {
            Shape::Sphere => 4.0 / 3.0 * PI * r.powi(3),
            Shape::Cylinder => PI * r.powi(2),
        }
    }

    pub fn mass(&self) -> f64 {
        self.density * self.volume()
    }

    /// C_a = m_a / ρ_f V: ½ for a sphere and 1 for a cylinder in open fluid, more inside a wall.
    pub fn coefficient(&self) -> f64 {
        if self.outer.is_infinite() {
            return if self.shape == Shape::Sphere { 0.5 } else { 1.0 };
        }
        let r = self.outer / self.radius;
        match self.shape {
            Shape::Sphere => 0.5 * (r.powi(3) + 2.0) / (r.powi(3) - 1.0),
            Shape::Cylinder => (r.powi(2) + 1.0) / (r.powi(2) - 1.0),
        }
    }

    pub fn added_mass(&self) -> f64 {
        self.coefficient() * self.fluid * self.volume()
    }
}

/// The same spring under m + m_a: f √(m/(m + m_a)).
pub fn wet_frequency(f_dry: f64, mass: f64, added: f64) -> f64 {
    f_dry * (mass / (mass + added)).sqrt()
}

/// The fluid's motion about the body (moving at U = 1 along x) on a grid, a row a y: velocity (lab frame), the
/// stream function, and NaN inside the body or beyond the wall. For a sphere, the plane through its axis of motion.
#[derive(Clone, Debug, PartialEq)]
pub struct Flow {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub u: Vec<Vec<f64>>,
    pub v: Vec<Vec<f64>>,
    pub stream: Vec<Vec<f64>>,
    pub contours: Vec<Vec<f64>>, // ψ everywhere, for streamlines: the body's own (rigid) inside it, 0 beyond the wall
}

/// φ = cos θ (A r + B/r^p), p = 1 (cylinder) or 2 (sphere), with ∂φ/∂r = cos θ on the body and 0 at the wall.
fn coefficients(body: &Body) -> (f64, f64) {
    let p = if body.shape == Shape::Sphere { 2 } else { 1 };
    let r = body.radius;
    if body.outer.is_infinite() {
        return (0.0, -r.powi(p + 1) / p as f64);
    }
    let ro = body.outer;
    let a = -r.powi(p + 1) / (ro.powi(p + 1) - r.powi(p + 1));
    (a, a * ro.powi(p + 1) / p as f64)
}

/// The velocity ∇φ and the stream function: ψ = sin θ (A r − B/r) for the cylinder, Stokes's ψ = sin²θ (A r²/2 −
/// B/r) for the sphere.
pub fn flow(body: &Body, x: &[f64], y: &[f64]) -> Flow {
    let (a, b) = coefficients(body);
    let rows = |f: &dyn Fn(f64, f64) -> f64| -> Vec<Vec<f64>> {
        y.iter().map(|yy| x.iter().map(|xx| f(*xx, *yy)).collect()).collect()
    };
    let field = |xx: f64, yy: f64| -> (f64, f64, f64, f64) {
        let r = xx.hypot(yy);
        let th = yy.atan2(xx);
        let (ur, ut, psi) = match body.shape {
            Shape::Sphere => (
                th.cos() * (a - 2.0 * b / r.powi(3)),
                -th.sin() * (a + b / r.powi(3)),
                th.sin().powi(2) * (0.5 * a * r * r - b / r),
            ),
            Shape::Cylinder => (
                th.cos() * (a - b / (r * r)),
                -th.sin() * (a + b / (r * r)),
                th.sin() * (a * r - b / r),
            ),
        };
        let u = ur * th.cos() - ut * th.sin();
        let v = ur * th.sin() + ut * th.cos();
        let rigid = match body.shape {
            Shape::Cylinder => r * th.sin(),
            Shape::Sphere => 0.5 * (r * th.sin()).powi(2),
        };
        let (inside, beyond) = (r < body.radius, r > body.outer);
        let contour = if inside {
            rigid
        } else if beyond {
            0.0
        } else {
            psi
        };
        if inside || beyond {
            (f64::NAN, f64::NAN, f64::NAN, contour)
        } else {
            (u, v, psi, contour)
        }
    };
    Flow {
        x: x.to_vec(),
        y: y.to_vec(),
        u: rows(&|xx, yy| field(xx, yy).0),
        v: rows(&|xx, yy| field(xx, yy).1),
        stream: rows(&|xx, yy| field(xx, yy).2),
        contours: rows(&|xx, yy| field(xx, yy).3),
    }
}
