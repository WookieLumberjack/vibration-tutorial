//! Force identification on the chain: the force that made a measured response, found by a regularized inverse
//! (`core/force_id.py`).
//!
//! A force on one mass, sampled every h and linear between samples, drives the chain through the exact FOH update;
//! a sensor reads a displacement or an acceleration (which feels the force at its own mass at once). So the
//! samples are y = G f, G lower triangular and Toeplitz for each sensor, its entries the Markov parameters
//! (`markov`). G's singular values fall over many decades, so G⁻¹y is noise; truncated SVD keeps the first k
//! directions, Tikhonov weights each by s²/(s² + λ²). The L-curve's corner (`l_curve`) and the discrepancy
//! principle (`discrepancy`) each pick a λ.
//!
//! The randomness (the burst's and the noise's) comes in as `draws`: the Python's are NumPy's
//! `default_rng(1).standard_normal`, which the app is given, so both identify from the same measurement.
//!
//! Working on it: `tests/frf_matrix.rs` holds it to the Python's (`tests/golden/frf_matrix.json`). G's singular
//! vectors for its smallest singular values turn on round-off, so the checks are on what doesn't: s, the L-curve,
//! the λ picked and the regularized solutions.

use std::f64::consts::PI;

use faer::Mat as FMat;
use vib_kernels::linalg::{Mat, expm_foh};

use crate::Result;
use crate::chain::ChainSystem;
use crate::oscillator::TWO_PI;
use crate::rotor_waterfall::hanning;

pub const SAMPLES: usize = 300;
pub const LAMBDAS: usize = 120; // points on the L-curve
const MOVES: f64 = 0.01; // log-norm: the L-curve's ends, where neither norm moves this far, aren't searched

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Impact,
    Double,
    Burst,
}

crate::plain_by_name!(Shape, |n: &str| Shape::ALL.into_iter().find(|x| x.name() == n));

impl Shape {
    pub const ALL: [Shape; 3] = [Shape::Impact, Shape::Double, Shape::Burst];

    pub fn label(self) -> &'static str {
        match self {
            Shape::Impact => "An impact (half-sine)",
            Shape::Double => "Two impacts",
            Shape::Burst => "A random burst",
        }
    }

    /// The Python enum member's name.
    pub fn name(self) -> &'static str {
        match self {
            Shape::Impact => "IMPACT",
            Shape::Double => "DOUBLE",
            Shape::Burst => "BURST",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    Displacement,
    Acceleration,
}

crate::plain_by_name!(Output, |n: &str| Output::ALL.into_iter().find(|x| x.name() == n));

impl Output {
    pub const ALL: [Output; 2] = [Output::Displacement, Output::Acceleration];

    pub fn label(self) -> &'static str {
        match self {
            Output::Displacement => "Displacement",
            Output::Acceleration => "Acceleration",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Output::Displacement => "DISPLACEMENT",
            Output::Acceleration => "ACCELERATION",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Inverse,
    Tsvd,
    Tikhonov,
}

crate::plain_by_name!(Method, |n: &str| Method::ALL.into_iter().find(|x| x.name() == n));

impl Method {
    pub const ALL: [Method; 3] = [Method::Inverse, Method::Tsvd, Method::Tikhonov];

    pub fn name(self) -> &'static str {
        match self {
            Method::Inverse => "INVERSE",
            Method::Tsvd => "TSVD",
            Method::Tikhonov => "TIKHONOV",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Method::Inverse => "None: G⁻¹y",
            Method::Tsvd => "Truncated SVD",
            Method::Tikhonov => "Tikhonov",
        }
    }
}

/// h: a record of `samples` spanning `periods` of the chain's first mode (`step_for`; 1 Hz if nothing swings).
pub fn step_for(system: &ChainSystem, samples: usize, periods: f64) -> f64 {
    let (m, _, k) = system.matrices();
    let n = system.n();
    // M is diagonal: M⁻¹K's eigenvalues are those of M^(-1/2) K M^(-1/2), symmetric
    let d: Vec<f64> = (0..n).map(|i| 1.0 / m.at(i, i).sqrt()).collect();
    let sym = FMat::<f64>::from_fn(n, n, |i, j| d[i] * k.at(i, j) * d[j]);
    let w2: Vec<f64> = match crate::numeric::self_adjoint_eigen(sym.as_ref()) {
        Ok(e) => (0..n).map(|i| e.S()[i]).collect(),
        Err(_) => Vec::new(),
    };
    let lowest = w2
        .iter()
        .map(|x| x.max(0.0).sqrt())
        .filter(|w| *w > 0.0)
        .fold(f64::INFINITY, f64::min);
    let f1 = if lowest.is_finite() { lowest / TWO_PI } else { 1.0 };
    periods / (f1 * samples as f64)
}

/// NumPy's `convolve(a, v, mode="same")`: the full convolution's middle, as long as the longer.
pub fn convolve_same(a: &[f64], v: &[f64]) -> Vec<f64> {
    let (long, short) = if a.len() >= v.len() { (a, v) } else { (v, a) };
    let full = long.len() + short.len() - 1;
    let start = (short.len() - 1) / 2;
    (start..start + long.len())
        .take(full)
        .map(|i| {
            let lo = i.saturating_sub(short.len() - 1);
            let hi = i.min(long.len() - 1);
            (lo..=hi).map(|j| long[j] * short[i - j]).sum()
        })
        .collect()
}

/// The true force (N; peak 1 for the impacts, RMS ⅓ for the burst) at each sample (`force_history`): the burst
/// smooths the first `samples / 2` of `draws`.
pub fn force_history(shape: Shape, samples: usize, h: f64, width: f64, draws: &[f64]) -> Result<Vec<f64>> {
    let mut f = vec![0.0; samples];
    if shape == Shape::Burst {
        let (start, end) = ((0.1 * samples as f64) as usize, (0.6 * samples as f64) as usize);
        let raw = draws
            .get(..end - start)
            .ok_or_else(|| format!("the burst takes {} draws, given {}", end - start, draws.len()))?;
        let kernel = hanning(((width / h).round_ties_even() as usize).max(3));
        let total: f64 = kernel.iter().sum();
        let kernel: Vec<f64> = kernel.iter().map(|k| k / total).collect();
        let smooth = convolve_same(raw, &kernel);
        let rms = (smooth.iter().map(|x| x * x).sum::<f64>() / smooth.len() as f64).sqrt();
        let taper = hanning(end - start);
        for (i, (s, w)) in smooth.iter().zip(&taper).enumerate() {
            f[start + i] = s / rms / 3.0 * w;
        }
        return Ok(f);
    }
    let hits: &[f64] = if shape == Shape::Impact { &[0.1] } else { &[0.1, 0.45] };
    for &at in hits {
        let t0 = at * samples as f64 * h;
        for (k, fk) in f.iter_mut().enumerate() {
            let t = k as f64 * h;
            if t >= t0 && t <= t0 + width {
                *fk += (PI * (t - t0) / width).sin();
            }
        }
    }
    Ok(f)
}

/// G (len(sensors)·samples × samples): every sensor's sample k from the force's sample j, stacked by sensor
/// (`markov`).
pub fn markov(system: &ChainSystem, force: usize, sensors: &[usize], output: Output, h: f64, samples: usize) -> Mat {
    let n = system.n();
    let ns = 2 * n;
    let (a, b) = system.state_space();
    let b_col = b.select(&(0..ns).collect::<Vec<_>>(), &[force]);
    let (phi, gamma1, gamma2) = expm_foh(&a, &b_col, h);
    let g1: Vec<f64> = (0..ns).map(|i| gamma2.at(i, 0)).collect();
    let g0: Vec<f64> = (0..ns).map(|i| gamma1.at(i, 0) - gamma2.at(i, 0)).collect();
    let rows: Vec<Vec<f64>> = sensors
        .iter()
        .map(|&s| match output {
            Output::Displacement => (0..ns).map(|j| if j == s { 1.0 } else { 0.0 }).collect(),
            Output::Acceleration => a.row(n + s).to_vec(),
        })
        .collect();
    let direct: Vec<f64> = sensors
        .iter()
        .map(|&s| {
            if output == Output::Acceleration {
                b.at(n + s, force)
            } else {
                0.0
            }
        })
        .collect();
    // the response at sample k to a unit force sample at 0 alone: z₀ = g₁, z₁ = Φg₁ + g₀, then Φ
    let mut pulse = vec![vec![0.0; sensors.len()]; samples];
    let mut z = g1;
    for (k, p) in pulse.iter_mut().enumerate() {
        if k > 0 {
            let mut next = if k == 1 { g0.clone() } else { vec![0.0; ns] };
            phi.mul_add(&z, &mut next);
            z = next;
        }
        for (r, row) in rows.iter().enumerate() {
            p[r] = row.iter().zip(&z).map(|(c, x)| c * x).sum::<f64>();
        }
    }
    for (r, d) in direct.iter().enumerate() {
        pulse[0][r] += d;
    }
    let mut g = Mat::zeros(sensors.len() * samples, samples);
    for j in 0..samples {
        for (lag, p) in pulse.iter().take(samples - j).enumerate() {
            for (r, value) in p.iter().enumerate() {
                g.set(r * samples + j + lag, j, *value);
            }
        }
    }
    g
}

/// A measurement and G's SVD (`Problem`).
#[derive(Clone)]
pub struct Problem {
    pub g: Mat,
    pub u: Mat, // rows of G × k
    pub s: Vec<f64>,
    pub vt: Mat,         // k × samples
    pub clean: Vec<f64>, // G f, the noise-free measurement
    pub y: Vec<f64>,     // with the noise
    pub noise: f64,      // ‖noise‖
}

impl Problem {
    /// Uᵀy: the data's coefficient on each direction.
    pub fn coefficients(&self) -> Vec<f64> {
        (0..self.s.len())
            .map(|i| (0..self.u.rows).map(|r| self.u.at(r, i) * self.y[r]).sum())
            .collect()
    }

    /// Σ w_i v_i over the directions w weights.
    fn combine(&self, weights: &[f64]) -> Vec<f64> {
        (0..self.vt.cols)
            .map(|j| weights.iter().enumerate().map(|(i, w)| w * self.vt.at(i, j)).sum())
            .collect()
    }
}

/// The measurement Gf with white noise of RMS `noise` × each sensor's RMS, its draws `draws` (a sensor's
/// `samples` after the last's), and G's SVD (`set_up`).
pub fn set_up(g: Mat, f: &[f64], noise: f64, draws: &[f64]) -> Result<Problem> {
    let samples = f.len();
    let clean: Vec<f64> = (0..g.rows)
        .map(|i| g.row(i).iter().zip(f).map(|(a, b)| a * b).sum())
        .collect();
    if draws.len() < clean.len() {
        return Err(format!("the noise takes {} draws, given {}", clean.len(), draws.len()));
    }
    let mut y = clean.clone();
    for (part, (out, d)) in clean
        .chunks(samples)
        .zip(y.chunks_mut(samples).zip(draws.chunks(samples)))
    {
        let rms = (part.iter().map(|x| x * x).sum::<f64>() / samples as f64).sqrt();
        for (yi, di) in out.iter_mut().zip(d) {
            *yi += noise * rms * di;
        }
    }
    let fg = FMat::<f64>::from_fn(g.rows, g.cols, |i, j| g.at(i, j));
    let svd = fg.thin_svd().map_err(|e| format!("G's SVD: {e:?}"))?;
    let k = g.rows.min(g.cols);
    let (fu, fs, fv) = (svd.U(), svd.S(), svd.V());
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| fs[b].total_cmp(&fs[a])); // largest first, as LAPACK's
    let s: Vec<f64> = order.iter().map(|&i| fs[i]).collect();
    let mut u = Mat::zeros(g.rows, k);
    let mut vt = Mat::zeros(k, g.cols);
    for (c, &i) in order.iter().enumerate() {
        for r in 0..g.rows {
            u.set(r, c, fu[(r, i)]);
        }
        for j in 0..g.cols {
            vt.set(c, j, fv[(j, i)]);
        }
    }
    let noise_norm = clean.iter().zip(&y).map(|(c, yi)| (yi - c).powi(2)).sum::<f64>().sqrt();
    Ok(Problem {
        g,
        u,
        s,
        vt,
        clean,
        y,
        noise: noise_norm,
    })
}

/// Tikhonov's solution for λ.
pub fn tikhonov(p: &Problem, lam: f64) -> Vec<f64> {
    let beta = p.coefficients();
    let w: Vec<f64> =
        p.s.iter()
            .zip(&beta)
            .map(|(s, b)| s / (s * s + lam * lam) * b)
            .collect();
    p.combine(&w)
}

/// Truncated SVD's, the first `k` directions kept (1 to all).
pub fn tsvd(p: &Problem, k: usize) -> Vec<f64> {
    let k = k.clamp(1, p.s.len());
    let beta = p.coefficients();
    let w: Vec<f64> = (0..p.s.len())
        .map(|i| if i < k { beta[i] / p.s[i] } else { 0.0 })
        .collect();
    p.combine(&w)
}

/// The plain inverse (the directions singular to round-off left out).
pub fn inverse(p: &Problem) -> Vec<f64> {
    let beta = p.coefficients();
    let w: Vec<f64> = (0..p.s.len())
        .map(|i| if p.s[i] > p.s[0] * 1e-15 { beta[i] / p.s[i] } else { 0.0 })
        .collect();
    p.combine(&w)
}

/// The L-curve (`LCurve`): for each λ, the residual ‖Gf − y‖ and the force's size ‖f‖, and the λ at its corner.
#[derive(Clone, Debug, PartialEq)]
pub struct LCurve {
    pub lams: Vec<f64>,
    pub residual: Vec<f64>,
    pub size: Vec<f64>,
    pub corner: f64,
}

/// NumPy's `geomspace(start, stop, n)`.
pub fn geomspace(start: f64, stop: f64, n: usize) -> Vec<f64> {
    let (a, b) = (start.log10(), stop.log10());
    let step = (b - a) / (n - 1) as f64;
    let mut out: Vec<f64> = (0..n).map(|i| 10f64.powf(i as f64 * step + a)).collect();
    out[0] = start;
    out[n - 1] = stop;
    out
}

/// NumPy's `gradient(f, t)` for unevenly spaced t: second order inside, first at the ends.
pub fn gradient(f: &[f64], t: &[f64]) -> Vec<f64> {
    let n = f.len();
    let mut g = vec![0.0; n];
    for i in 1..n - 1 {
        let (hs, hd) = (t[i] - t[i - 1], t[i + 1] - t[i]);
        g[i] =
            -(hd / (hs * (hs + hd))) * f[i - 1] + ((hd - hs) / (hs * hd)) * f[i] + (hs / (hd * (hs + hd))) * f[i + 1];
    }
    g[0] = (f[1] - f[0]) / (t[1] - t[0]);
    g[n - 1] = (f[n - 1] - f[n - 2]) / (t[n - 1] - t[n - 2]);
    g
}

/// ‖y‖² − Σβ²: the part of y no force can reach.
fn outside(p: &Problem, beta: &[f64]) -> f64 {
    p.y.iter().map(|x| x * x).sum::<f64>() - beta.iter().map(|b| b * b).sum::<f64>()
}

/// The L-curve over `points` λ from s₀·10⁻⁸ to s₀, its corner where the curvature is largest (`l_curve`).
pub fn l_curve(p: &Problem, points: usize) -> LCurve {
    let lams = geomspace(p.s[0] * 1e-8, p.s[0], points);
    let beta = p.coefficients();
    let out = outside(p, &beta).max(0.0);
    let (mut residual, mut size) = (Vec::with_capacity(points), Vec::with_capacity(points));
    for &lam in &lams {
        let (mut r2, mut f2) = (0.0, 0.0);
        for (s, b) in p.s.iter().zip(&beta) {
            let filt = s * s / (s * s + lam * lam);
            r2 += ((1.0 - filt) * b).powi(2);
            // filt·β/s written as s·β/(s² + λ²): the same, and 0 where the SVD gives a singular value of exactly 0
            // (macOS's did, #950 A6), not 0/0
            f2 += (s * b / (s * s + lam * lam)).powi(2);
        }
        residual.push((r2 + out).sqrt());
        size.push(f2.sqrt());
    }
    let x: Vec<f64> = residual.iter().map(|r| r.ln()).collect();
    let y: Vec<f64> = size.iter().map(|s| s.ln()).collect();
    let t: Vec<f64> = lams.iter().map(|l| l.ln()).collect();
    let (dx, dy) = (gradient(&x, &t), gradient(&y, &t));
    let (ddx, ddy) = (gradient(&dx, &t), gradient(&dy, &t));
    let kappa: Vec<f64> = (0..points)
        .map(|i| (dx[i] * ddy[i] - dy[i] * ddx[i]) / (dx[i] * dx[i] + dy[i] * dy[i]).powf(1.5).max(1e-300))
        .collect();
    // below the singular values that matter both norms stand still, and round-off there makes false corners
    let (xmin, ymax) = (
        x.iter().copied().fold(f64::INFINITY, f64::min),
        y.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    );
    let moving: Vec<usize> = (2..points - 2)
        .filter(|&i| x[i] > xmin + MOVES && y[i] < ymax - MOVES)
        .collect();
    let inner: Vec<usize> = if moving.is_empty() {
        (2..points - 2).collect()
    } else {
        moving
    };
    let mut best = inner[0];
    for &i in &inner {
        if kappa[i] > kappa[best] {
            best = i;
        }
    }
    LCurve {
        corner: lams[best],
        lams,
        residual,
        size,
    }
}

/// The λ whose residual ‖Gf − y‖ is the noise's own norm (bisection on log λ; `discrepancy`).
pub fn discrepancy(p: &Problem) -> f64 {
    let beta = p.coefficients();
    let out = outside(p, &beta).max(0.0);
    let residual = |lam: f64| -> f64 {
        let r2: f64 =
            p.s.iter()
                .zip(&beta)
                .map(|(s, b)| ((1.0 - s * s / (s * s + lam * lam)) * b).powi(2))
                .sum();
        (r2 + out).sqrt()
    };
    let (mut lo, mut hi) = ((p.s[0] * 1e-12).ln(), (p.s[0] * 10.0).ln());
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if residual(mid.exp()) > p.noise {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    (0.5 * (lo + hi)).exp()
}

/// ‖estimate − truth‖ / ‖truth‖.
pub fn error(estimate: &[f64], truth: &[f64]) -> f64 {
    let d: f64 = estimate.iter().zip(truth).map(|(e, t)| (e - t).powi(2)).sum();
    let n: f64 = truth.iter().map(|t| t * t).sum();
    (d / n).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convolve_same_is_numpys() {
        // np.convolve([1, 2, 3, 4, 5], [1, 1, 1], "same") = [3, 6, 9, 12, 9]
        assert_eq!(
            convolve_same(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1.0, 1.0, 1.0]),
            [3.0, 6.0, 9.0, 12.0, 9.0]
        );
        // an even kernel: np.convolve([1, 2, 3], [1, 1], "same") = [1, 3, 5]
        assert_eq!(convolve_same(&[1.0, 2.0, 3.0], &[1.0, 1.0]), [1.0, 3.0, 5.0]);
    }

    #[test]
    fn gradient_is_numpys_on_a_parabola() {
        let t = [0.0, 1.0, 3.0, 4.0];
        let f: Vec<f64> = t.iter().map(|x| x * x).collect();
        let g = gradient(&f, &t);
        // exact inside for a parabola (2t), one-sided at the ends
        for (got, want) in g.iter().zip([1.0, 2.0, 6.0, 7.0]) {
            assert!((got - want).abs() < 1e-12, "{got} against {want}");
        }
    }
}
