//! `core/radiation.py`: sound radiated by a vibrating plate (Continuous systems' simply supported rectangle, set in an
//! infinite rigid baffle with air on one side): radiation efficiency, coincidence, the radiated power and the mass
//! law.
//!
//! A bending wave radiates freely only once it outruns sound, above the critical frequency f_c = (c²/2π)√(ρh/D)
//! (`critical_frequency`). Each mode's efficiency σ_mn is Wallace's double integral over the far field's directions
//! (`modal_efficiency`, every pair at once over a Gauss–Legendre grid); `maidanik` is the band average in closed
//! form, `wave_efficiency` the infinite plate's, `radiation_loss_factor` the loss factor ρcσ/ωm″ it makes, and
//! `transmission_loss` the infinite plate's between two diffuse fields (incidence up to 78°).
//!
//! **A whole panel's sound** (the live page's, `live_acoustics`): `radiated_power` is the power of any velocity
//! v = Σ U_mn sin sin, the modes' cross terms counted, from the far field over the wavenumbers that reach it;
//! `plane_wave_forces` each mode's share of a sound wave's blocked pressure, `incident_power` what the wave brings,
//! `pressure_slice` the near field across the panel by Rayleigh's integral. Where the Python takes a frequency or an
//! array of them, this takes one (the callers map); the Python's arrays of modes are slices, its matrices rows of
//! `Vec`s. Golden-checked against the Python (`tests/golden/radiation.json`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::rc::Rc;

use faer::c64;

use crate::beams_plates::{Plate, TWO_PI};
use crate::numeric::leggauss;

pub const RHO_AIR: f64 = 1.21; // kg/m³
pub const C_AIR: f64 = 343.0; // m/s
pub const FIELD_LIMIT: f64 = 78.0 * PI / 180.0; // field incidence: a diffuse field's angles up to 78°
pub const P_REF: f64 = 2e-5; // Pa, for levels
pub const SIGNIFICANT: f64 = 1e-4; // a mode under this share of the largest's amplitude is left out of the sound
pub const SLICE_POINTS: f64 = 5.0; // the slice's source points a wavelength

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fluid {
    pub rho: f64,
    pub c: f64,
}

impl Fluid {
    /// ρc, the characteristic impedance (rayl).
    pub fn impedance(&self) -> f64 {
        self.rho * self.c
    }
}

pub const AIR: Fluid = Fluid { rho: RHO_AIR, c: C_AIR };

impl Default for Fluid {
    fn default() -> Self {
        AIR
    }
}

type Rule = Rc<(Vec<f64>, Vec<f64>)>;

thread_local! {
    static RULES: RefCell<HashMap<usize, Rule>> = RefCell::new(HashMap::new());
}

/// Gauss–Legendre nodes and weights on (−1, 1), kept: the same few sets are asked for again and again.
pub fn gauss(n: usize) -> Rule {
    RULES.with(|r| r.borrow_mut().entry(n).or_insert_with(|| Rc::new(leggauss(n))).clone())
}

// --------------------------------------------------------------------------------------------- waves

/// f_c = (c²/2π)√(ρh/D): where the plate's bending wave travels at the speed of sound.
pub fn critical_frequency(plate: &Plate, fluid: &Fluid) -> f64 {
    fluid.c * fluid.c / TWO_PI / plate.scale()
}

/// k_b = √ω (ρh/D)^¼.
pub fn bending_wavenumber(plate: &Plate, f: f64) -> f64 {
    (TWO_PI * f / plate.scale()).sqrt()
}

/// An infinite plate's free bending wave: no sound below f_c, 1/√(1 − f_c/f) above.
pub fn wave_efficiency(f: f64, fc: f64) -> f64 {
    if f > fc {
        1.0 / (1.0 - fc / f).max(1e-300).sqrt()
    } else {
        0.0
    }
}

// --------------------------------------------------------------------------------------------- one mode

/// Gauss–Legendre nodes per angle: six to each of the integrand's ka/2π oscillations, a multiple of 8.
fn nodes(ka: f64) -> usize {
    400.min(8 * ((24.0 + 1.2 * ka) / 8.0).ceil() as usize)
}

/// [cos or sin](α/2) / ((α/mπ)² − 1) for order m at α: cos for odd m, sin for even; its limit at α = mπ.
fn factor(alpha: f64, m: usize) -> f64 {
    let mf = m as f64;
    let odd = m % 2 == 1;
    let den = (alpha / (mf * PI)).powi(2) - 1.0;
    if den.abs() < 1e-9 {
        return if odd {
            -0.25 * mf * PI * (0.5 * mf * PI).sin()
        } else {
            0.25 * mf * PI * (0.5 * mf * PI).cos()
        };
    }
    let top = if odd { (0.5 * alpha).cos() } else { (0.5 * alpha).sin() };
    top / den
}

/// σ_mn at f for every m in `ms` (rows) and n in `ns` (columns): Wallace's (1972) integral
/// σ_mn = (64k²ab / π⁶m²n²) ∫∫ [A_m(α) B_n(β)]² sin θ dθ dφ over θ, φ in (0, π/2).
pub fn modal_efficiency(plate: &Plate, ms: &[usize], ns: &[usize], f: f64, fluid: &Fluid) -> Vec<Vec<f64>> {
    let k = TWO_PI * f / fluid.c;
    let (a, b) = (plate.a, plate.b);
    let rule = gauss(nodes(k * a.hypot(b)));
    let (x, w) = (&rule.0, &rule.1);
    let t: Vec<f64> = x.iter().map(|x| 0.25 * PI * (x + 1.0)).collect();
    let wt: Vec<f64> = w.iter().map(|w| 0.25 * PI * w).collect();
    let mut weights = Vec::with_capacity(t.len() * t.len());
    let mut alpha = Vec::with_capacity(t.len() * t.len());
    let mut beta = Vec::with_capacity(t.len() * t.len());
    for (i, th) in t.iter().enumerate() {
        for (j, ph) in t.iter().enumerate() {
            weights.push(wt[i] * wt[j] * th.sin());
            alpha.push(k * a * th.sin() * ph.cos());
            beta.push(k * b * th.sin() * ph.sin());
        }
    }
    let big_a: Vec<Vec<f64>> = ms
        .iter()
        .map(|m| {
            alpha
                .iter()
                .zip(&weights)
                .map(|(al, w)| factor(*al, *m).powi(2) * w)
                .collect()
        })
        .collect();
    let big_b: Vec<Vec<f64>> = ns
        .iter()
        .map(|n| beta.iter().map(|be| factor(*be, *n).powi(2)).collect())
        .collect();
    ms.iter()
        .zip(&big_a)
        .map(|(m, ra)| {
            ns.iter()
                .zip(&big_b)
                .map(|(n, rb)| {
                    let integral: f64 = ra.iter().zip(rb).map(|(p, q)| p * q).sum();
                    let scale = 64.0 * k * k * a * b / (PI.powi(6) * (*m as f64).powi(2) * (*n as f64).powi(2));
                    scale * integral
                })
                .collect()
        })
        .collect()
}

/// σ_mn ≈ 32k²ab/π⁵m²n² as k → 0, for odd m and n.
pub fn low_frequency_efficiency(plate: &Plate, m: usize, n: usize, f: f64, fluid: &Fluid) -> f64 {
    let k = TWO_PI * f / fluid.c;
    32.0 * k * k * plate.a * plate.b / (PI.powi(5) * (m * m * n * n) as f64)
}

// --------------------------------------------------------------------------------------------- band averages

/// The preferred third-octave centers (1000 · 10^(i/10)) from f_lo to f_hi.
pub fn third_octaves(f_lo: f64, f_hi: f64) -> Vec<f64> {
    let lo = (10.0 * (f_lo / 1000.0).log10() - 1e-9).ceil() as i64;
    let hi = (10.0 * (f_hi / 1000.0).log10() + 1e-9).floor() as i64;
    (lo..=hi).map(|i| 1000.0 * 10f64.powf(i as f64 / 10.0)).collect()
}

/// Each band's edges, a twentieth of a decade either side of its center.
pub fn band_edges(centres: &[f64]) -> (Vec<f64>, Vec<f64>) {
    (
        centres.iter().map(|c| c * 10f64.powf(-0.05)).collect(),
        centres.iter().map(|c| c * 10f64.powf(0.05)).collect(),
    )
}

/// The band-averaged σ of a baffled simply supported plate's resonant modes in closed form (Maidanik, as corrected
/// by Crocker and Price): edge and corner modes below f_c, √(a/λ_c) + √(b/λ_c) at it, 1/√(1 − f_c/f) above, each
/// capped at the peak's value.
pub fn maidanik(plate: &Plate, f: f64, fluid: &Fluid) -> f64 {
    let fc = critical_frequency(plate, fluid);
    let lam = fluid.c / fc;
    let (s, p) = (plate.a * plate.b, 2.0 * (plate.a + plate.b));
    let peak = (plate.a / lam).sqrt() + (plate.b / lam).sqrt();
    let sigma = if f < fc {
        let al = (f / fc).sqrt();
        let g2 =
            ((1.0 - al * al) * ((1.0 + al) / (1.0 - al)).ln() + 2.0 * al) / (4.0 * PI * PI * (1.0 - al * al).powf(1.5));
        let g1 = if f < 0.5 * fc {
            (4.0 / PI.powi(4)) * (1.0 - 2.0 * al * al) / (al * (1.0 - al * al).sqrt())
        } else {
            0.0
        };
        lam * p / s * g2 + 2.0 * lam * lam / s * g1
    } else if f > fc {
        1.0 / (1.0 - fc / f).sqrt()
    } else {
        peak
    };
    sigma.min(peak)
}

// --------------------------------------------------------------------------------------------- the panel's losses

/// η_rad = ρcσ/ωm″ (Maidanik's σ, one side): the share of a panel's energy it radiates in a cycle, over 2π.
pub fn radiation_loss_factor(plate: &Plate, f: f64, fluid: &Fluid) -> f64 {
    fluid.impedance() * maidanik(plate, f, fluid) / (TWO_PI * f * plate.surface_mass())
}

// --------------------------------------------------------------------------------------------- transmission

/// τ(θ) = 1 / |1 + Z cos θ / 2ρc|² for an infinite plate between two half-spaces of the fluid, its wall impedance
/// Z = iωm″ [1 − (f/f_c)² sin⁴θ (1 + iη)].
pub fn oblique_transmission(plate: &Plate, loss: f64, f: f64, theta: f64, fluid: &Fluid) -> f64 {
    let m2 = plate.surface_mass();
    let w = TWO_PI * f;
    let r = f / critical_frequency(plate, fluid);
    let s4 = theta.sin().powi(4);
    let z = c64::new(0.0, w * m2) * (c64::new(1.0, 0.0) - c64::new(r * r * s4, r * r * s4 * loss));
    let d = c64::new(1.0, 0.0) + z * (theta.cos() / (2.0 * fluid.impedance()));
    1.0 / d.norm().powi(2)
}

/// 10 log 1/τ̄, τ̄ the field-incidence average of τ(θ) over 0 to `limit` (78°), the integral split at the
/// coincidence dip, where there is one.
pub fn transmission_loss(plate: &Plate, loss: f64, f: f64, fluid: &Fluid, limit: f64) -> f64 {
    let rule = gauss(64);
    let (x, w) = (&rule.0, &rule.1);
    let fc = critical_frequency(plate, fluid);
    let mut cuts = vec![0.0, limit];
    if f > fc {
        let hit = (fc / f).sqrt().asin(); // sin²θ = f_c/f: the trace of sound matches the bending wave
        if hit < limit {
            let width = (4.0 * loss).max(1e-3) * hit.tan() / 4.0; // the dip's width, about η tan θ / 4
            cuts = vec![
                0.0,
                (hit - 8.0 * width).max(0.0),
                hit,
                (hit + 8.0 * width).min(limit),
                limit,
            ];
            cuts.sort_by(f64::total_cmp);
            cuts.dedup();
        }
    }
    let mut total = 0.0;
    for pair in cuts.windows(2) {
        let (lo, hi) = (pair[0], pair[1]);
        let sum: f64 = x
            .iter()
            .zip(w)
            .map(|(x, w)| {
                let th = 0.5 * (hi - lo) * (x + 1.0) + lo;
                w * oblique_transmission(plate, loss, f, th, fluid) * th.sin() * th.cos()
            })
            .sum();
        total += 0.5 * (hi - lo) * sum;
    }
    let mean = total / (0.5 * limit.sin().powi(2));
    -10.0 * mean.log10()
}

/// Normal incidence: 10 log[1 + (ωm″/2ρc)²] ≈ 20 log(f m″) − 42 dB.
pub fn mass_law(plate: &Plate, f: f64, fluid: &Fluid) -> f64 {
    let x = TWO_PI * f * plate.surface_mass() / (2.0 * fluid.impedance());
    10.0 * (1.0 + x * x).log10()
}

// --------------------------------------------------------------------------------------------- a whole panel's sound

/// X_m(κ) = ∫₀ᴸ sin(mπx/L) e^{iκx} dx = k_m [1 − (−1)^m e^{iκL}] / (k_m² − κ²), k_m = mπ/L; at κ = ±k_m its limit,
/// ±iL/2.
pub fn half_wave(order: usize, length: f64, kappa: f64) -> c64 {
    half_wave_with(
        order,
        length,
        kappa,
        c64::new((kappa * length).cos(), (kappa * length).sin()),
    )
}

/// `half_wave` with e^{iκL} given (shared by every order at one κ).
fn half_wave_with(order: usize, length: f64, kappa: f64, phase: c64) -> c64 {
    let km = order as f64 * PI / length;
    let sign = if order.is_multiple_of(2) { 1.0 } else { -1.0 };
    let den = km * km - kappa * kappa;
    if den.abs() < 1e-9 * km * km {
        let s = if kappa > 0.0 {
            1.0
        } else if kappa < 0.0 {
            -1.0
        } else {
            0.0
        };
        return c64::new(0.0, 0.5 * length * s);
    }
    (c64::new(1.0, 0.0) - phase * sign) * (km / den)
}

/// `half_wave` for each order (rows) and κ (columns), as the Python's `half_wave_transform`.
pub fn half_wave_transform(orders: &[usize], length: f64, kappa: &[f64]) -> Vec<Vec<c64>> {
    orders
        .iter()
        .map(|m| kappa.iter().map(|k| half_wave(*m, length, *k)).collect())
        .collect()
}

/// The modes' complex amplitudes as a matrix V[m − 1][n − 1], those under `SIGNIFICANT` of the largest left out
/// (the matrix as small as the rest allow).
fn amplitudes(ms: &[usize], ns: &[usize], u: &[c64]) -> Vec<Vec<c64>> {
    let top = u.iter().map(|v| v.norm()).fold(0.0, f64::max);
    let keep: Vec<usize> = (0..u.len()).filter(|i| u[*i].norm() >= SIGNIFICANT * top).collect();
    let rows = keep.iter().map(|i| ms[*i]).max().unwrap_or(0);
    let cols = keep.iter().map(|i| ns[*i]).max().unwrap_or(0);
    let mut v = vec![vec![c64::new(0.0, 0.0); cols]; rows];
    for i in keep {
        v[ms[i] - 1][ns[i] - 1] += u[i];
    }
    v
}

/// Nodes across (−k, k) for a transform over `length`: about eight a wavelength of the panel's, a multiple of 8.
fn wave_nodes(k: f64, length: f64) -> usize {
    640.min(8 * ((32.0 + 1.6 * k * length) / 8.0).ceil() as usize)
}

/// The sound power W a baffled panel radiates to one side when its velocity is Re(v e^{iωt}),
/// v = Σ U_mn sin(mπx/a) sin(nπy/b), the modes' cross terms included:
/// W = (ωρ/8π²) ∫∫_{κ < k} |ṽ|² / √(k² − κ²) dκ_x dκ_y, the root taken away by κ_y = β sin ψ.
pub fn radiated_power(plate: &Plate, ms: &[usize], ns: &[usize], u: &[c64], f: f64, fluid: &Fluid) -> f64 {
    if u.is_empty() || u.iter().all(|v| v.norm() == 0.0) {
        return 0.0;
    }
    let k = TWO_PI * f / fluid.c;
    let v = amplitudes(ms, ns, u);
    let (rx, ry) = (gauss(wave_nodes(k, plate.a)), gauss(wave_nodes(k, plate.b)));
    let (x, wx) = (&rx.0, &rx.1);
    let (y, wy) = (&ry.0, &ry.1);
    let psi: Vec<f64> = y.iter().map(|y| 0.5 * PI * y).collect();
    let sin_psi: Vec<f64> = psi.iter().map(|p| p.sin()).collect();
    let cols = v[0].len();
    let mut total = 0.0;
    let mut row = vec![c64::new(0.0, 0.0); cols];
    for (xi, wxi) in x.iter().zip(wx) {
        let kx = k * xi;
        // Σ_m U_mn X_m(κx), for each n
        let phase = c64::new((kx * plate.a).cos(), (kx * plate.a).sin());
        row.iter_mut().for_each(|r| *r = c64::new(0.0, 0.0));
        for (m, vm) in v.iter().enumerate() {
            let xm = half_wave_with(m + 1, plate.a, kx, phase);
            for (r, u) in row.iter_mut().zip(vm) {
                *r += xm * u;
            }
        }
        let beta = (k * k - kx * kx).max(0.0).sqrt();
        let mut inner = 0.0;
        for (s, wyj) in sin_psi.iter().zip(wy) {
            let ky = beta * s;
            let phase = c64::new((ky * plate.b).cos(), (ky * plate.b).sin());
            let mut field = c64::new(0.0, 0.0);
            for (n, r) in row.iter().enumerate() {
                field += r * half_wave_with(n + 1, plate.b, ky, phase);
            }
            inner += field.norm().powi(2) * 0.5 * PI * wyj;
        }
        total += wxi * inner;
    }
    TWO_PI * f * fluid.rho / (8.0 * PI * PI) * k * total
}

/// Each mode's force, per pascal of a plane wave's amplitude, from a sound wave arriving at `angle` (rad, from the
/// normal, in the plane along a): the blocked pressure 2p₀ e^{−iκx}, κ = k sin θ, gives the mode 2 X_m(−κ) Y_n(0).
pub fn plane_wave_forces(plate: &Plate, ms: &[usize], ns: &[usize], angle: f64, f: f64, fluid: &Fluid) -> Vec<c64> {
    let kap = TWO_PI * f / fluid.c * angle.sin();
    ms.iter()
        .zip(ns)
        .map(|(m, n)| half_wave(*m, plate.a, -kap) * half_wave(*n, plate.b, 0.0) * 2.0)
        .collect()
}

/// The power a plane wave of 1 Pa amplitude brings onto the panel at `angle`: S cos θ / 2ρc (W).
pub fn incident_power(plate: &Plate, angle: f64, fluid: &Fluid) -> f64 {
    plate.a * plate.b * angle.cos() / (2.0 * fluid.impedance())
}

/// The complex pressure (Pa) on the side the panel radiates to at (x, y, z), x in `xs` (columns), z in `zs` (rows),
/// by Rayleigh's integral p = (iωρ/2π) ∫ v e^{−ikR}/R dA, the velocity sampled `SLICE_POINTS` to the shortest of
/// sound's wavelength and the modes'.
#[allow(clippy::too_many_arguments)]
pub fn pressure_slice(
    plate: &Plate,
    ms: &[usize],
    ns: &[usize],
    u: &[c64],
    f: f64,
    xs: &[f64],
    zs: &[f64],
    y: f64,
    fluid: &Fluid,
) -> Vec<Vec<c64>> {
    let k = TWO_PI * f / fluid.c;
    let v = amplitudes(ms, ns, u);
    let (rows, cols) = (v.len(), v[0].len());
    let shortest = (TWO_PI / k)
        .min(2.0 * plate.a / rows as f64)
        .min(2.0 * plate.b / cols as f64);
    let nx = 120.min(16.max((SLICE_POINTS * plate.a / shortest).ceil() as usize));
    let ny = 90.min(12.max((SLICE_POINTS * plate.b / shortest).ceil() as usize));
    let sx: Vec<f64> = (0..nx).map(|i| (i as f64 + 0.5) * plate.a / nx as f64).collect();
    let sy: Vec<f64> = (0..ny).map(|i| (i as f64 + 0.5) * plate.b / ny as f64).collect();
    let mut points = Vec::with_capacity(nx * ny); // (x, y, velocity)
    for px in &sx {
        let row: Vec<c64> = (0..cols)
            .map(|n| {
                (0..rows)
                    .map(|m| v[m][n] * ((m + 1) as f64 * PI * px / plate.a).sin())
                    .fold(c64::new(0.0, 0.0), |s, t| s + t)
            })
            .collect();
        for py in &sy {
            let vel = row
                .iter()
                .enumerate()
                .map(|(n, r)| r * ((n + 1) as f64 * PI * py / plate.b).sin())
                .fold(c64::new(0.0, 0.0), |s, t| s + t);
            points.push((*px, *py, vel));
        }
    }
    let cell = plate.a * plate.b / (nx * ny) as f64;
    let scale = c64::new(0.0, TWO_PI * f * fluid.rho / TWO_PI * cell);
    zs.iter()
        .map(|z| {
            xs.iter()
                .map(|x| {
                    let p = points.iter().fold(c64::new(0.0, 0.0), |s, (px, py, vel)| {
                        let r = ((x - px).powi(2) + (y - py).powi(2) + z * z).sqrt();
                        s + c64::new((k * r).cos(), -(k * r).sin()) * (vel / r)
                    });
                    scale * p
                })
                .collect()
        })
        .collect()
}
