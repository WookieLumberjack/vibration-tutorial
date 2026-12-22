//! A plain journal bearing by short-bearing (Ocvirk) theory: its equilibrium and linearized coefficients, as
//! `core/fluid_bearing.py` works them out for the rotor (`JournalBearing.on_rotor`). The film's whole force, for
//! the time step, is the kernels' (`vib_kernels::film`).

use std::f64::consts::PI;

const PI2: f64 = PI * PI;
/// The least S_s⁻¹ taken: an unloaded bearing is worked out as one this lightly loaded.
const LIGHTEST: f64 = 1e-6;
/// On the rotor, slower than this ε the film is held as it is here (see `on_rotor`).
const ECCENTRICITY_LIMIT: f64 = 0.9;
/// rad/s: and never slower than this.
const SLOWEST: f64 = 1.0;

/// A plain journal bearing: dimensions, oil and load (SI), `JournalBearing`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JournalBearing {
    pub length: f64,
    pub diameter: f64,
    pub clearance: f64,
    pub viscosity: f64,
    pub load: f64,
}

impl Default for JournalBearing {
    fn default() -> Self {
        Self {
            length: 5e-3,
            diameter: 10e-3,
            clearance: 15e-6,
            viscosity: 0.03,
            load: 5.0,
        }
    }
}

/// The bearing at one speed: its journal's equilibrium and its linearized coefficients, `BearingState`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BearingState {
    pub omega: f64,
    pub eccentricity: f64,
    /// rad, χ: from the load line (-y), turned with the spin.
    pub attitude: f64,
    /// N/m, [[k_xx, k_xy], [k_yx, k_yy]].
    pub k: [[f64; 2]; 2],
    /// N·s/m.
    pub c: [[f64; 2]; 2],
}

impl BearingState {
    /// The journal center's (x, y) as fractions of the clearance.
    pub fn position(&self) -> (f64, f64) {
        (
            self.eccentricity * self.attitude.sin(),
            -self.eccentricity * self.attitude.cos(),
        )
    }
}

impl JournalBearing {
    pub fn radius(&self) -> f64 {
        0.5 * self.diameter
    }

    /// Ocvirk's number S_s = D Ω μ L³ / (8 W c²).
    pub fn modified_sommerfeld(&self, omega: f64) -> f64 {
        self.diameter * omega * self.viscosity * self.length.powi(3)
            / (8.0 * self.load * self.clearance * self.clearance)
    }

    pub fn with_load(&self, load: f64) -> Self {
        Self { load, ..*self }
    }

    /// The equilibrium and coefficients at speed Ω (> 0); an unloaded bearing as one with S_s = 1/LIGHTEST.
    pub fn state(&self, omega: f64) -> BearingState {
        let mut s = if self.load > 0.0 {
            self.modified_sommerfeld(omega)
        } else {
            f64::INFINITY
        };
        let mut load = self.load;
        if s.is_nan() || s >= 1.0 / LIGHTEST {
            s = 1.0 / LIGHTEST;
            load = self.with_load(1.0).modified_sommerfeld(omega) * LIGHTEST;
        }
        let eps = eccentricity(s);
        let (a, b) = coefficients(eps);
        let w_c = load / self.clearance;
        let scale = |m: [[f64; 2]; 2], f: f64| m.map(|r| r.map(|v| v * f));
        BearingState {
            omega,
            eccentricity: eps,
            attitude: attitude(eps),
            k: scale(a, w_c),
            c: scale(b, w_c / omega),
        }
    }

    /// The speed (rad/s) below which `on_rotor` holds the film: where ε = ECCENTRICITY_LIMIT.
    pub fn slowest(&self) -> f64 {
        let e = ECCENTRICITY_LIMIT;
        let s = (1.0 - e * e).powi(2) / (e * (PI2 * (1.0 - e * e) + 16.0 * e * e).sqrt());
        if self.load > 0.0 {
            (s / self.modified_sommerfeld(1.0)).max(SLOWEST)
        } else {
            SLOWEST
        }
    }

    /// The state at speed Ω as the rotor uses it: held at `slowest()` below it.
    pub fn on_rotor(&self, omega: f64) -> BearingState {
        self.state(omega.abs().max(self.slowest()))
    }

    /// k = R μ L³ / (2 c³) (N·s/m), the whole film's scale (`film_scale`).
    pub fn film_scale(&self) -> f64 {
        self.radius() * self.viscosity * self.length.powi(3) / (2.0 * self.clearance.powi(3))
    }
}

/// The short bearing's ε for Ocvirk's number S_s (0 unloaded, → 1 at rest), by Brent's method as SciPy's brentq.
pub fn eccentricity(s: f64) -> f64 {
    if s <= 0.0 {
        return 1.0;
    }
    if !s.is_finite() {
        return 0.0;
    }
    let balance = |e: f64| s * e * (PI2 * (1.0 - e * e) + 16.0 * e * e).sqrt() - (1.0 - e * e).powi(2);
    crate::numeric::brent(balance, 0.0, 1.0, 1e-14, 1e-14)
}

/// The attitude angle χ (rad) at eccentricity ε.
pub fn attitude(eps: f64) -> f64 {
    (PI * (1.0 - eps * eps).max(0.0).sqrt()).atan2(4.0 * eps)
}

/// The dimensionless coefficients a = K c / W and b = C c Ω / W at eccentricity ε (strictly between 0 and 1).
pub fn coefficients(eps: f64) -> ([[f64; 2]; 2], [[f64; 2]; 2]) {
    let e2 = eps * eps;
    let s = (1.0 - e2).sqrt();
    let h0 = 1.0 / (PI2 * (1.0 - e2) + 16.0 * e2).powf(1.5);
    let a = [
        [
            h0 * 4.0 * (PI2 * (2.0 - e2) + 16.0 * e2),
            h0 * PI * (PI2 * (1.0 - e2).powi(2) - 16.0 * e2 * e2) / (eps * s),
        ],
        [
            -h0 * PI * (PI2 * (1.0 - e2) * (1.0 + 2.0 * e2) + 32.0 * e2 * (1.0 + e2)) / (eps * s),
            h0 * 4.0 * (PI2 * (1.0 + 2.0 * e2) + 32.0 * e2 * (1.0 + e2) / (1.0 - e2)),
        ],
    ];
    let off = -h0 * 8.0 * (PI2 * (1.0 + 2.0 * e2) - 16.0 * e2);
    let b = [
        [h0 * 2.0 * PI * s * (PI2 * (1.0 + 2.0 * e2) - 16.0 * e2) / eps, off],
        [off, h0 * 2.0 * PI * (PI2 * (1.0 - e2).powi(2) + 48.0 * e2) / (eps * s)],
    ];
    (a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ocvirk's balance holds at the ε found, and a heavier load sinks the journal further.
    #[test]
    fn the_journal_settles_where_the_film_holds_its_load() {
        let b = JournalBearing::default();
        let s = b.modified_sommerfeld(300.0);
        let e = eccentricity(s);
        assert!((s * e * (PI2 * (1.0 - e * e) + 16.0 * e * e).sqrt() - (1.0 - e * e).powi(2)).abs() < 1e-12);
        assert!(b.with_load(20.0).state(300.0).eccentricity > b.state(300.0).eccentricity);
    }
}
