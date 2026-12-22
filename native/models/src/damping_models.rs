//! Four ways a structure loses energy, matched to one oscillator: viscous, hysteretic, Coulomb and Zener.
//! `core/damping_models.py`, which this mirrors (its docstring has the physics).
//!
//! Each law is matched to the oscillator m, k at f_n (`Matched`): the same energy a cycle as a viscous damper of
//! ratio ζ there (friction's at the amplitude X), and the Zener element's storage stiffness k there too, so every
//! law rings at nearly the same frequency. Then: the loop over a harmonic cycle, the dynamic stiffness
//! K*(ω) = K' + iK'' and loss factor, the steady response to a harmonic force (friction's by its describing
//! function) and the free decay. Hysteretic damping has no causal model in time: its decay is the viscous one.

use std::f64::consts::PI;

use faer::c64;
use vib_kernels::linalg::{Mat, expm};

use crate::Result;

const TWO_PI: f64 = 2.0 * PI;
/// ζ this close to 1 is critical (`sdof.CRITICAL_BAND`).
const CRITICAL_BAND: f64 = 1e-6;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Model {
    Viscous,
    Hysteretic,
    Coulomb,
    Zener,
}

impl Model {
    pub const ALL: [Model; 4] = [Model::Viscous, Model::Hysteretic, Model::Coulomb, Model::Zener];

    /// Its name, as the Python's `Model.value`.
    pub fn name(self) -> &'static str {
        match self {
            Model::Viscous => "Viscous",
            Model::Hysteretic => "Hysteretic",
            Model::Coulomb => "Coulomb friction",
            Model::Zener => "Viscoelastic (Zener)",
        }
    }
}

/// The four laws on m and k, matched at f_n to the damping ratio `zeta`: `amplitude` is where friction is
/// matched (it dissipates πcω_nX² a cycle there), and `relax` puts the Zener element's loss peak at relax × f_n.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matched {
    mass: f64,
    stiffness: f64,
    zeta: f64,
    amplitude: f64, // m
    relax: f64,
}

impl Default for Matched {
    fn default() -> Self {
        Self {
            mass: 1.0,
            stiffness: 400.0,
            zeta: 0.05,
            amplitude: 0.01,
            relax: 1.0,
        }
    }
}

impl Matched {
    pub fn new(mass: f64, stiffness: f64, zeta: f64, amplitude: f64, relax: f64) -> Result<Self> {
        if !(mass > 0.0 && stiffness > 0.0 && zeta > 0.0 && amplitude > 0.0 && relax > 0.0) {
            return Err("m, k, ζ, X and the relaxation ratio must be positive".into());
        }
        Ok(Self {
            mass,
            stiffness,
            zeta,
            amplitude,
            relax,
        })
    }

    pub fn mass(&self) -> f64 {
        self.mass
    }

    pub fn stiffness(&self) -> f64 {
        self.stiffness
    }

    pub fn zeta(&self) -> f64 {
        self.zeta
    }

    pub fn amplitude(&self) -> f64 {
        self.amplitude
    }

    pub fn relax(&self) -> f64 {
        self.relax
    }

    pub fn omega_n(&self) -> f64 {
        (self.stiffness / self.mass).sqrt()
    }

    pub fn natural_hz(&self) -> f64 {
        self.omega_n() / TWO_PI
    }

    /// The viscous damper: c = 2ζ√(km).
    pub fn c(&self) -> f64 {
        2.0 * self.zeta * (self.stiffness * self.mass).sqrt()
    }

    /// The hysteretic loss factor: η = 2ζ (the same energy a cycle at f_n).
    pub fn eta(&self) -> f64 {
        2.0 * self.zeta
    }

    /// The friction force F_f: 4F_fX = πcω_nX², so F_f = πcω_nX/4.
    pub fn friction(&self) -> f64 {
        PI * self.c() * self.omega_n() * self.amplitude / 4.0
    }

    /// (k₀, k₁, τ): k₀ beside k₁ in series with a dashpot c₁ = k₁τ. η(ω) = aωτ/(1 + (1 + a)ω²τ²), a = k₁/k₀,
    /// peaks at ωτ = 1/√(1 + a): that's put at relax × ω_n, a chosen so η(ω_n) = 2ζ, and k₀ so the storage
    /// stiffness at ω_n is k.
    pub fn zener(&self) -> Result<(f64, f64, f64)> {
        let target = self.eta();
        let eta_at_wn = |a: f64| {
            let u = 1.0 / (self.relax * (1.0 + a).sqrt()); // ω_n τ
            a * u / (1.0 + (1.0 + a) * u * u) - target
        };
        let mut hi = 1.0;
        while eta_at_wn(hi) < 0.0 {
            hi *= 2.0;
            if hi > 1e12 {
                return Err("no Zener element reaches that loss factor".into());
            }
        }
        let a = root(eta_at_wn, 1e-12, hi);
        let u = 1.0 / (self.relax * (1.0 + a).sqrt());
        let k0 = self.stiffness / (1.0 + a * u * u / (1.0 + u * u));
        Ok((k0, a * k0, u / self.omega_n()))
    }

    /// K*(ω) = K' + iK'' of the spring and the damping element together (friction's at `amplitude`, or X).
    pub fn dynamic_stiffness(&self, model: Model, omega: &[f64], amplitude: Option<f64>) -> Result<Vec<c64>> {
        let k = self.stiffness;
        Ok(match model {
            Model::Viscous => omega.iter().map(|w| c64::new(k, w * self.c())).collect(),
            Model::Hysteretic => vec![c64::new(k, k * self.eta()); omega.len()],
            Model::Coulomb => {
                // The describing function: c_eq = 4F_f/πωX, so K'' = 4F_f/πX.
                let x = amplitude.unwrap_or(self.amplitude);
                vec![c64::new(k, 4.0 * self.friction() / (PI * x)); omega.len()]
            }
            Model::Zener => {
                let (k0, k1, tau) = self.zener()?;
                omega
                    .iter()
                    .map(|w| {
                        let s = c64::new(0.0, w * tau);
                        c64::new(k0, 0.0) + s * k1 / (s + 1.0)
                    })
                    .collect()
            }
        })
    }

    pub fn loss_factor(&self, model: Model, omega: &[f64], amplitude: Option<f64>) -> Result<Vec<f64>> {
        let k = self.dynamic_stiffness(model, omega, amplitude)?;
        Ok(k.iter().map(|k| k.im / k.re).collect())
    }

    /// The energy lost in one cycle of x = X sin ωt: πK''X² (exactly 4F_fX for friction).
    pub fn energy_per_cycle(&self, model: Model, omega: &[f64], amplitude: Option<f64>) -> Result<Vec<f64>> {
        let x = amplitude.unwrap_or(self.amplitude);
        let k = self.dynamic_stiffness(model, omega, Some(x))?;
        Ok(k.iter().map(|k| PI * k.im * x * x).collect())
    }

    /// One steady cycle of x = X sin ωt: (x, the force the element and the spring carry, the damping part).
    /// Friction's is its true force, F_f sign(ẋ), not the describing function's ellipse.
    pub fn hysteresis_loop(&self, model: Model, omega: f64, points: usize, amplitude: Option<f64>) -> Result<Loop> {
        let x_amp = amplitude.unwrap_or(self.amplitude);
        let th = linspace(0.0, TWO_PI, points);
        let x: Vec<f64> = th.iter().map(|t| x_amp * t.sin()).collect();
        let k = self.stiffness;
        let damp: Vec<f64> = if model == Model::Coulomb {
            th.iter()
                .map(|t| {
                    let c = t.cos();
                    if c == 0.0 { 0.0 } else { self.friction() * c.signum() }
                })
                .collect()
        } else {
            let kc = self.dynamic_stiffness(model, &[omega], Some(x_amp))?[0];
            th.iter()
                .zip(&x)
                .map(|(t, x)| {
                    let total = (kc * x_amp * c64::cis(t - PI / 2.0)).re; // Re(K X e^{iωt}), x = Re(X e^{i(ωt − π/2)})
                    total - k * x
                })
                .collect()
        };
        let force = x.iter().zip(&damp).map(|(x, d)| k * x + d).collect();
        Ok(Loop {
            x,
            force,
            damping: damp,
        })
    }

    /// |X|/F under F cos ωt (complex, from K* − ω²m); friction's by its describing function, magnitude only:
    /// X = √(F² − (4F_f/π)²)/|k − ω²m|, none where F ≤ 4F_f/π and infinite at f_n.
    pub fn receptance(&self, model: Model, freqs_hz: &[f64], force: f64) -> Result<Vec<c64>> {
        let w: Vec<f64> = freqs_hz.iter().map(|f| TWO_PI * f).collect();
        if model == Model::Coulomb {
            let push = force * force - (4.0 * self.friction() / PI).powi(2);
            return Ok(w
                .iter()
                .map(|w| {
                    let x = if push > 0.0 {
                        push.sqrt() / (self.stiffness - w * w * self.mass).abs()
                    } else {
                        0.0
                    };
                    c64::new(x / force, 0.0)
                })
                .collect());
        }
        let k = self.dynamic_stiffness(model, &w, None)?;
        Ok(k.iter().zip(&w).map(|(k, w)| (k - w * w * self.mass).inv()).collect())
    }

    /// The free vibration released from rest at x0 (held there long), at the evenly spaced times `t`. Hysteretic
    /// damping's is the viscous one of the same loss at f_n.
    pub fn free_decay(&self, model: Model, x0: f64, t: &[f64]) -> Result<Vec<f64>> {
        match model {
            Model::Viscous | Model::Hysteretic => Ok(viscous_decay(self.mass, self.stiffness, self.c(), x0, t)),
            Model::Coulomb => Ok(coulomb_decay(self.mass, self.stiffness, self.friction(), x0, t)),
            Model::Zener => {
                let (k0, k1, tau) = self.zener()?;
                let (c1, m) = (k1 * tau, self.mass);
                let a = Mat::from_rows(
                    3,
                    3,
                    vec![0.0, 1.0, 0.0, -(k0 + k1) / m, 0.0, k1 / m, k1 / c1, 0.0, -k1 / c1],
                );
                if t.len() < 2 {
                    return Ok(vec![x0; t.len()]);
                }
                let phi = expm(&a.combine(t[1] - t[0], &a, 0.0));
                let mut z = vec![x0, 0.0, x0]; // held long: the arm relaxed
                let mut out = Vec::with_capacity(t.len());
                for _ in t {
                    out.push(z[0]);
                    let mut next = vec![0.0; 3];
                    phi.mul_add(&z, &mut next);
                    z = next;
                }
                Ok(out)
            }
        }
    }
}

/// One steady cycle (`Matched::hysteresis_loop`).
#[derive(Clone, Debug, PartialEq)]
pub struct Loop {
    pub x: Vec<f64>,
    pub force: Vec<f64>,
    pub damping: Vec<f64>,
}

/// A mass on a spring and a viscous damper released from rest at x0 (`sdof.free_response`'s x).
fn viscous_decay(m: f64, k: f64, c: f64, x0: f64, t: &[f64]) -> Vec<f64> {
    let wn = (k / m).sqrt();
    let z = c / (2.0 * (k * m).sqrt());
    t.iter()
        .map(|&t| {
            if (z - 1.0).abs() < CRITICAL_BAND {
                x0 * (1.0 + wn * t) * (-wn * t).exp()
            } else if z < 1.0 {
                let wd = wn * (1.0 - z * z).sqrt();
                (-z * wn * t).exp() * x0 * ((wd * t).cos() + z * wn / wd * (wd * t).sin())
            } else {
                let r = wn * (z * z - 1.0).sqrt();
                let (s1, s2) = (-z * wn + r, -z * wn - r);
                x0 * (s1 * (s2 * t).exp() - s2 * (s1 * t).exp()) / (s1 - s2)
            }
        })
        .collect()
}

/// A mass on a spring sliding on friction F_f, released from rest at x0, in closed form: each half cycle a swing
/// about ±F_f/k, the amplitude falling 2F_f/k a half cycle; it stops at the first turn within F_f/k of rest.
pub fn coulomb_decay(mass: f64, stiffness: f64, friction: f64, x0: f64, t: &[f64]) -> Vec<f64> {
    let wn = (stiffness / mass).sqrt();
    let half = PI / wn;
    let d = friction / stiffness;
    let mut x = vec![0.0; t.len()];
    let mut done = vec![false; t.len()];
    let (mut start, mut pos) = (0.0, x0);
    for _ in 0..100_000 {
        if pos.abs() <= d {
            for (xi, di) in x.iter_mut().zip(&done) {
                if !di {
                    *xi = pos;
                }
            }
            break;
        }
        let e = d.copysign(pos);
        for (i, &ti) in t.iter().enumerate() {
            if !done[i] && ti <= start + half {
                x[i] = (pos - e) * (wn * (ti - start)).cos() + e;
                done[i] = true;
            }
        }
        pos = 2.0 * e - pos;
        start += half;
        if done.iter().all(|d| *d) {
            break;
        }
    }
    x
}

/// (half cycles, where it stops) for a mass released from rest at x0 against friction F_f.
pub fn coulomb_stop(stiffness: f64, friction: f64, x0: f64) -> (usize, f64) {
    let d = friction / stiffness;
    let (mut pos, mut n) = (x0, 0);
    while pos.abs() > d {
        pos = 2.0 * d.copysign(pos) - pos;
        n += 1;
    }
    (n, pos)
}

/// numpy's linspace: n points from a to b, both ends kept.
pub fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    match n {
        0 => vec![],
        1 => vec![a],
        _ => {
            let step = (b - a) / (n - 1) as f64;
            (0..n)
                .map(|i| if i == n - 1 { b } else { a + i as f64 * step })
                .collect()
        }
    }
}

/// A root of f in [lo, hi], where f changes sign, by bisection to brentq's tolerances (xtol 1e-14, rtol 1e-12).
fn root(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    let f_lo = f(lo);
    for _ in 0..400 {
        let mid = 0.5 * (lo + hi);
        if hi - lo <= 1e-14 + 1e-12 * mid.abs() {
            return mid;
        }
        if (f(mid) < 0.0) == (f_lo < 0.0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_law_loses_the_viscous_dampers_energy_at_f_n() {
        let m = Matched::default();
        let wn = [m.omega_n()];
        let want = PI * m.c() * m.omega_n() * m.amplitude().powi(2);
        for model in Model::ALL {
            let e = m.energy_per_cycle(model, &wn, None).unwrap()[0];
            assert!((e - want).abs() < 1e-9 * want, "{model:?}: {e} against {want}");
        }
        // and the Zener element's storage stiffness there is k
        let k = m.dynamic_stiffness(Model::Zener, &wn, None).unwrap()[0];
        assert!((k.re - m.stiffness()).abs() < 1e-9 * m.stiffness());
    }

    #[test]
    fn friction_stops_where_its_closed_form_says() {
        let (k, f, x0) = (400.0, 2.0, 0.03);
        let (n, pos) = coulomb_stop(k, f, x0);
        assert_eq!(n, 3); // 0.03 → −0.02 → 0.01 → 0
        assert!(pos.abs() <= f / k);
        let t = linspace(0.0, 2.0, 2001);
        let x = coulomb_decay(1.0, k, f, x0, &t);
        assert!((x[0] - x0).abs() < 1e-15 && (x[2000] - pos).abs() < 1e-12);
    }
}
