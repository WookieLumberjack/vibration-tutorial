//! Scatter in a structure's properties: Monte Carlo on the chain, and mode localization in a mistuned ring. The
//! Python's `core/variability.py`, checked against it by `tests/golden/variability.json`.
//!
//! - The course's chain with every mass, spring and damper scattered (lognormal, so it stays positive, with the given
//!   coefficient of variation): `monte_carlo` draws `count` chains and gives each one's natural frequencies and
//!   receptance, for bands on the FRF. `sensitivity_sigma` is the first-order estimate of each frequency's spread:
//!   with φ mass-normalized, σ_f/f = ½√(V_k² Σs_i² + V_m² Σt_i²), s_i spring i's share of the strain energy and t_i
//!   mass i's of the kinetic.
//! - A `Ring` of identical blades (a bladed disk): each blade a mass on its own spring k to the disk (held still),
//!   neighbors joined by weak springs k_c round the ring. Tuned, its modes are traveling waves in a narrow band;
//!   mistuned (each blade's k scattered), a weak coupling lets them localize on a few blades (`participation`), and
//!   an engine-order force can drive one blade far harder than the tuned ring would (`amplification`; Whitehead's
//!   bound (1 + √N)/2).
//!
//! The draws are the app's own generator's (`practice::Rng`), not NumPy's: the fixture replays them in the Python.

use faer::{Mat as FMat, Side, c64};
use vib_kernels::linalg::Mat;

use crate::Result;
use crate::chain::ChainSystem;
use crate::modal::{fix_signs, normal_modes, receptance as modal_receptance};
use crate::oscillator::TWO_PI;
use crate::practice::Rng;

// ------------------------------------------------------------- scatter on the chain
/// Coefficients of variation of the masses, springs and dampers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scatter {
    pub mass: f64,
    pub stiffness: f64,
    pub damping: f64,
}

impl Default for Scatter {
    fn default() -> Self {
        Scatter {
            mass: 0.0,
            stiffness: 0.05,
            damping: 0.0,
        }
    }
}

/// `size` factors with mean 1 and the given coefficient of variation (lognormal); no draws when it's 0.
pub fn lognormal(rng: &mut Rng, cov: f64, size: usize) -> Vec<f64> {
    if cov <= 0.0 {
        return vec![1.0; size];
    }
    let s2 = (1.0 + cov * cov).ln();
    let (loc, scale) = (-s2 / 2.0, s2.sqrt());
    (0..size).map(|_| (loc + scale * rng.normal()).exp()).collect()
}

/// `count` chains, each property scattered: the masses', then the springs', then the dampers' draws, chain by chain.
pub fn samples(system: &ChainSystem, scatter: Scatter, count: usize, seed: u64) -> Result<Vec<ChainSystem>> {
    let mut rng = Rng::new(seed);
    let lin = system.linear();
    let n = lin.n();
    (0..count)
        .map(|_| {
            let m = lognormal(&mut rng, scatter.mass, n);
            let k = lognormal(&mut rng, scatter.stiffness, n);
            let c = lognormal(&mut rng, scatter.damping, n);
            let times = |a: &[f64], b: Vec<f64>| a.iter().zip(b).map(|(x, y)| x * y).collect::<Vec<f64>>();
            ChainSystem::new(
                times(lin.masses(), m),
                times(lin.stiffness(), k),
                times(lin.damping(), c),
                vec![0.0; n],
                lin.static_ratio(),
            )
        })
        .collect()
}

/// The chain's undamped frequencies (Hz) and mass-normalized shapes (`ChainSystem.modes`).
pub fn chain_modes(system: &ChainSystem) -> Result<(Vec<f64>, Mat)> {
    let (m, _, k) = system.matrices();
    let (w2, phi) = normal_modes(&k, &m, None, false)?;
    Ok((w2.iter().map(|w| w.max(0.0).sqrt() / TWO_PI).collect(), phi))
}

/// Mass `out`'s receptance to a unit force on mass `inp` (0-based) at each frequency (Hz).
pub fn receptance(system: &ChainSystem, f: &[f64], out: usize, inp: usize) -> Vec<c64> {
    let (m, c, k) = system.matrices();
    let mut e = vec![c64::new(0.0, 0.0); system.n()];
    e[inp] = c64::new(1.0, 0.0);
    modal_receptance(&m, &c, &k, f, &e)
        .into_iter()
        .map(|row| row[out])
        .collect()
}

pub struct MonteCarlo {
    pub freqs: Vec<Vec<f64>>, // a row a chain, Hz
    pub f: Vec<f64>,          // the FRF's grid
    pub frf: Vec<Vec<f64>>,   // a row a chain: |receptance|
    pub nominal_freqs: Vec<f64>,
    pub nominal_frf: Vec<f64>,
}

impl MonteCarlo {
    /// The `low` and `high` percentiles of |receptance| at each frequency (NumPy's linear interpolation).
    pub fn band(&self, low: f64, high: f64) -> (Vec<f64>, Vec<f64>) {
        let at = |q: f64| -> Vec<f64> {
            (0..self.f.len())
                .map(|j| percentile(self.frf.iter().map(|row| row[j]).collect(), q))
                .collect()
        };
        (at(low), at(high))
    }
}

/// The `q`th percentile of `values` (0–100), interpolated linearly between the sorted values (`np.percentile`).
pub fn percentile(mut values: Vec<f64>, q: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.sort_by(f64::total_cmp);
    let pos = q / 100.0 * (values.len() - 1) as f64;
    let (lo, frac) = (pos.floor() as usize, pos - pos.floor());
    let hi = (lo + 1).min(values.len() - 1);
    values[lo] + frac * (values[hi] - values[lo])
}

pub fn monte_carlo(
    system: &ChainSystem,
    scatter: Scatter,
    count: usize,
    f: &[f64],
    out: usize,
    inp: usize,
    seed: u64,
) -> Result<MonteCarlo> {
    let lin = system.linear();
    let draws = samples(&lin, scatter, count, seed)?;
    let mut freqs = Vec::with_capacity(count);
    let mut frf = Vec::with_capacity(count);
    for s in &draws {
        freqs.push(chain_modes(s)?.0);
        frf.push(receptance(s, f, out, inp).iter().map(|x| x.norm()).collect());
    }
    Ok(MonteCarlo {
        freqs,
        f: f.to_vec(),
        frf,
        nominal_freqs: chain_modes(&lin)?.0,
        nominal_frf: receptance(&lin, f, out, inp).iter().map(|x| x.norm()).collect(),
    })
}

/// First-order σ_f (Hz) of each mode from the springs' and masses' scatter.
pub fn sensitivity_sigma(system: &ChainSystem, scatter: Scatter) -> Result<Vec<f64>> {
    let lin = system.linear();
    let (f, phi) = chain_modes(&lin)?;
    let n = lin.n();
    Ok((0..f.len())
        .map(|r| {
            let lam = (TWO_PI * f[r]).powi(2);
            let mut var = 0.0;
            for i in 0..n {
                let below = if i == 0 { 0.0 } else { phi.at(i - 1, r) };
                let d = phi.at(i, r) - below; // φ_i − φ_{i−1}, the ground before m1
                var += (d * d * lin.stiffness()[i] * scatter.stiffness).powi(2);
            }
            for i in 0..n {
                var += (lam * phi.at(i, r).powi(2) * lin.masses()[i] * scatter.mass).powi(2);
            }
            f[r] * var.sqrt() / (2.0 * lam)
        })
        .collect())
}

// ------------------------------------------------------------- a mistuned ring
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ring {
    pub blades: usize,
    pub mass: f64,      // kg
    pub stiffness: f64, // N/m, each blade to the disk
    pub coupling: f64,  // k_c / k
    pub zeta: f64,      // every mode's (a mass-proportional damper)
    pub mistuning: f64, // CoV of the blades' k
    pub seed: u64,
}

impl Default for Ring {
    fn default() -> Self {
        Ring {
            blades: 12,
            mass: 1.0,
            stiffness: 1e4,
            coupling: 0.05,
            zeta: 0.003,
            mistuning: 0.0,
            seed: 1,
        }
    }
}

impl Ring {
    pub fn blade_hz(&self) -> f64 {
        (self.stiffness / self.mass).sqrt() / TWO_PI
    }

    /// Each blade's stiffness factor − 1: normal with σ = `mistuning`, mean removed (so the mean blade is the tuned
    /// one).
    pub fn deltas(&self) -> Vec<f64> {
        if self.mistuning <= 0.0 {
            return vec![0.0; self.blades];
        }
        let mut rng = Rng::new(self.seed);
        let d: Vec<f64> = (0..self.blades).map(|_| self.mistuning * rng.normal()).collect();
        let mean = d.iter().sum::<f64>() / d.len() as f64;
        d.iter().map(|x| x - mean).collect()
    }

    /// M, C, K with the pattern `deltas` (each blade's factor − 1).
    pub fn matrices(&self, deltas: &[f64]) -> (Mat, Mat, Mat) {
        let (n, k) = (self.blades, self.stiffness);
        let kc = self.coupling * k;
        let mut kk = Mat::zeros(n, n);
        if n == 2 {
            // the two neighbors are the same blade: one spring, not two
            for (j, d) in deltas.iter().enumerate().take(2) {
                kk.set(j, j, k * (1.0 + d) + kc);
                kk.set(j, 1 - j, -kc);
            }
        } else {
            for (j, d) in deltas.iter().enumerate().take(n) {
                kk.set(j, j, k * (1.0 + d) + 2.0 * kc);
            }
            for j in 0..n {
                let next = (j + 1) % n;
                kk.set(j, next, kk.at(j, next) - kc);
                kk.set(next, j, kk.at(next, j) - kc);
            }
        }
        let m = Mat::from_rows(
            n,
            n,
            (0..n * n)
                .map(|i| if i / n == i % n { self.mass } else { 0.0 })
                .collect(),
        );
        let damper = 2.0 * self.zeta * self.mass * TWO_PI * self.blade_hz();
        let c = Mat::from_rows(
            n,
            n,
            (0..n * n).map(|i| if i / n == i % n { damper } else { 0.0 }).collect(),
        );
        (m, c, kk)
    }
}

pub const PAIRED: f64 = 1e-9; // ω²'s relative gap under which two modes are a tuned ring's pair

/// The ring's frequencies (Hz) and mass-normalized shapes. A tuned ring's modes come in pairs at one frequency, any
/// turn of the pair as good as another: each pair is turned so its first shape is largest on blade 1 (a cosine
/// standing wave) and its second is 0 there (a sine), their signs then fixed (`fix_signs`), as the Python's.
pub fn ring_modes(ring: &Ring, deltas: &[f64]) -> Result<(Vec<f64>, Mat)> {
    let (m, _, k) = ring.matrices(deltas);
    let (w2, mut phi) = normal_modes(&k, &m, None, false)?;
    let n = phi.rows;
    let top = w2.iter().fold(0.0f64, |a, w| a.max(w.abs()));
    let mut i = 0;
    while i + 1 < w2.len() {
        if w2[i + 1] - w2[i] <= PAIRED * top {
            let (a, b) = (phi.at(0, i), phi.at(0, i + 1));
            let r = a.hypot(b);
            if r > 0.0 {
                for j in 0..n {
                    let (u, v) = (phi.at(j, i), phi.at(j, i + 1));
                    phi.set(j, i, (a * u + b * v) / r);
                    phi.set(j, i + 1, (a * v - b * u) / r);
                }
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    Ok((
        w2.iter().map(|w| w.sqrt() / TWO_PI).collect(),
        fix_signs(&phi, None, false),
    ))
}

/// Each mode's participation number (Σφ²)²/Σφ⁴: how many blades move.
pub fn participation(phi: &Mat) -> Vec<f64> {
    (0..phi.cols)
        .map(|c| {
            let (mut p2, mut p4) = (0.0, 0.0);
            for i in 0..phi.rows {
                let s = phi.at(i, c) * phi.at(i, c);
                p2 += s;
                p4 += s * s;
            }
            p2 * p2 / p4
        })
        .collect()
}

/// The tuned ring's band: from the blade's frequency to √(1 + 4k_c/k) times it.
pub fn tuned_band(ring: &Ring) -> (f64, f64) {
    (ring.blade_hz(), ring.blade_hz() * (1.0 + 4.0 * ring.coupling).sqrt())
}

/// Each blade's |x| (m) per newton of an engine-order force, F_j = e^{i2πEj/N}: a row a frequency.
pub fn forced(ring: &Ring, engine_order: i64, f: &[f64], deltas: &[f64]) -> Vec<Vec<f64>> {
    forced_many(ring, engine_order, f, &[deltas.to_vec()])
        .pop()
        .expect("one pattern")
}

/// `forced` for many patterns at once: K's modes diagonalize every frequency (M = mI, C = cI), x(ω) = Φ diag(1/(λ −
/// ω²m + iωc)) Φᵀ F.
pub fn forced_many(ring: &Ring, engine_order: i64, f: &[f64], patterns: &[Vec<f64>]) -> Vec<Vec<Vec<f64>>> {
    let n = ring.blades;
    let force: Vec<c64> = (0..n)
        .map(|j| c64::cis(TWO_PI * engine_order as f64 * j as f64 / n as f64))
        .collect();
    let c = 2.0 * ring.zeta * ring.mass * TWO_PI * ring.blade_hz();
    patterns
        .iter()
        .map(|d| {
            let (_, _, k) = ring.matrices(d);
            let sym = FMat::<f64>::from_fn(n, n, |i, j| k.at(i, j));
            let evd = sym
                .self_adjoint_eigen(Side::Lower)
                .expect("a symmetric stiffness's modes");
            let (lam, phi) = (evd.S(), evd.U());
            let g: Vec<c64> = (0..n).map(|i| (0..n).map(|j| force[j] * phi[(j, i)]).sum()).collect();
            f.iter()
                .map(|hz| {
                    let w = TWO_PI * hz;
                    let q: Vec<c64> = (0..n)
                        .map(|i| g[i] / c64::new(lam[i] - w * w * ring.mass, w * c))
                        .collect();
                    (0..n)
                        .map(|j| (0..n).map(|i| q[i] * phi[(j, i)]).sum::<c64>().norm())
                        .collect()
                })
                .collect()
        })
        .collect()
}

/// `points` frequencies through the tuned band, widened for the mistuning.
pub fn sweep_grid(ring: &Ring, points: usize) -> Vec<f64> {
    let (lo, hi) = tuned_band(ring);
    let spread = 4.0 * ring.mistuning + 0.02;
    linspace(lo * (1.0 - spread), hi * (1.0 + spread), points)
}

/// `np.linspace(a, b, n)`.
pub fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    match n {
        0 => Vec::new(),
        1 => vec![a],
        _ => {
            let step = (b - a) / (n - 1) as f64;
            (0..n)
                .map(|i| if i == n - 1 { b } else { a + step * i as f64 })
                .collect()
        }
    }
}

fn peak(x: &[Vec<f64>]) -> f64 {
    x.iter().flatten().fold(f64::NEG_INFINITY, |a, v| a.max(*v))
}

pub const SWEEP: usize = 1500; // `sweep_grid`'s default points

/// The largest blade's peak over the sweep, over the tuned ring's peak.
pub fn amplification(ring: &Ring, engine_order: i64, deltas: &[f64]) -> f64 {
    let f = sweep_grid(ring, SWEEP);
    let tuned = peak(&forced(ring, engine_order, &f, &vec![0.0; ring.blades]));
    peak(&forced(ring, engine_order, &f, deltas)) / tuned
}

/// Whitehead's upper bound on the amplification (light damping, one engine order): (1 + √N)/2.
pub fn whitehead(blades: usize) -> f64 {
    (1.0 + (blades as f64).sqrt()) / 2.0
}

/// (mean, largest) amplification over `seeds` patterns at each CoV in `levels`.
pub fn amplification_curve(ring: &Ring, engine_order: i64, levels: &[f64], seeds: u64) -> (Vec<f64>, Vec<f64>) {
    let base = Ring {
        mistuning: 0.0,
        seed: 1,
        ..*ring
    };
    let widest = levels.iter().fold(f64::NEG_INFINITY, |a, l| a.max(*l));
    let f = sweep_grid(
        &Ring {
            mistuning: widest,
            ..base
        },
        SWEEP,
    );
    let tuned = peak(&forced(ring, engine_order, &f, &vec![0.0; ring.blades]));
    let patterns: Vec<Vec<f64>> = levels
        .iter()
        .flat_map(|cov| {
            (1..=seeds).map(move |s| {
                Ring {
                    mistuning: *cov,
                    seed: s,
                    ..base
                }
                .deltas()
            })
        })
        .collect();
    let peaks: Vec<f64> = forced_many(ring, engine_order, &f, &patterns)
        .iter()
        .map(|x| peak(x) / tuned)
        .collect();
    let s = seeds as usize;
    let mean = peaks.chunks(s).map(|c| c.iter().sum::<f64>() / s as f64).collect();
    let top = peaks
        .chunks(s)
        .map(|c| c.iter().fold(f64::NEG_INFINITY, |a, v| a.max(*v)))
        .collect();
    (mean, top)
}
