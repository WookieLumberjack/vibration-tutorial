//! The chain's approximate frequency response with Coulomb friction, by the describing function: `core/describing.py`,
//! which this mirrors (its docstring has the method). Each friction force keeps its first harmonic, a phasor Pᵢ held
//! to the disk |Pᵢ| ≤ 4F/π, found with the velocities by semismooth Newton on P = proj(P + ρV) with a line search,
//! retried with other ρ where it stalls. The Python runs every frequency at once; each is independent, so here
//! they run one at a time, in the same steps.

use faer::linalg::solvers::Solve;
use faer::{Mat as FMat, c64};
use vib_kernels::linalg::{Mat, solve};

use crate::chain::ChainSystem;
use crate::oscillator::TWO_PI;

/// Penalties tried in turn, as multiples of 1/|Yᵢᵢ|.
pub const RHO_FACTORS: [f64; 5] = [3.0, 1.0, 0.3, 10.0, 0.1];
pub const MAX_ITERATIONS: usize = 30;
pub const TOLERANCE: f64 = 1e-9; // on |P − proj(…)| relative to 4F/π

/// The response at each frequency: a row a frequency (`describing.FrictionResponse`).
#[derive(Clone, Debug, PartialEq)]
pub struct FrictionResponse {
    pub x: Vec<Vec<c64>>,      // complex amplitudes (m); NaN where not converged
    pub stuck: Vec<Vec<bool>>, // the mass sticks through the whole cycle
    pub converged: Vec<bool>,
}

/// The response to a force `amplitude` cos ωt (N) at `input_dof` (`describing.friction_frf`).
pub fn friction_frf(system: &ChainSystem, freqs_hz: &[f64], input_dof: usize, amplitude: f64) -> FrictionResponse {
    let n = system.n();
    let b: Vec<Vec<c64>> = freqs_hz
        .iter()
        .map(|_| {
            (0..n)
                .map(|i| c64::new(if i == input_dof { amplitude } else { 0.0 }, 0.0))
                .collect()
        })
        .collect();
    friction_response(system, freqs_hz, &b)
}

/// The response to a ground motion `amplitude` cos ωt (m), pulling mass 1 through spring and damper 1
/// (`describing.friction_transmissibility`).
pub fn friction_transmissibility(system: &ChainSystem, freqs_hz: &[f64], amplitude: f64) -> FrictionResponse {
    let n = system.n();
    let (k1, c1) = (system.stiffness()[0], system.damping()[0]);
    let b: Vec<Vec<c64>> = freqs_hz
        .iter()
        .map(|&hz| {
            let mut row = vec![c64::new(0.0, 0.0); n];
            row[0] = c64::new(k1, TWO_PI * hz * c1) * amplitude;
            row
        })
        .collect();
    friction_response(system, freqs_hz, &b)
}

/// The response to the force phasors b, a row a frequency (`describing.friction_response`).
pub fn friction_response(system: &ChainSystem, freqs_hz: &[f64], b: &[Vec<c64>]) -> FrictionResponse {
    let (m, c, k) = system.matrices();
    let n = system.n();
    let fi: Vec<usize> = (0..n).filter(|&i| system.friction()[i] > 0.0).collect();
    let nf = fi.len();
    let r: Vec<f64> = fi
        .iter()
        .map(|&i| 4.0 * system.friction()[i] / std::f64::consts::PI)
        .collect();
    let k_top = (0..n).fold(0.0f64, |a, i| a.max(k.at(i, i).abs()));
    let m_top = (0..n).fold(0.0f64, |a, i| a.max(m.at(i, i)));
    let mut out = FrictionResponse {
        x: Vec::new(),
        stuck: Vec::new(),
        converged: Vec::new(),
    };
    for (f, &hz) in freqs_hz.iter().enumerate() {
        let w = TWO_PI * hz;
        // a whisker of damping keeps Z invertible exactly at an undamped resonance
        let scale = k_top.max(w * w * m_top);
        let z = FMat::<c64>::from_fn(n, n, |i, j| {
            let whisker = if i == j { 1e-12 * scale } else { 0.0 };
            c64::new(k.at(i, j) - w * w * m.at(i, j), w * c.at(i, j) + whisker)
        });
        let rhs = FMat::<c64>::from_fn(n, 1 + nf, |i, j| {
            if j == 0 {
                b[f][i]
            } else {
                c64::new(if i == fi[j - 1] { 1.0 } else { 0.0 }, 0.0)
            }
        });
        let h = z.partial_piv_lu().solve(&rhs);
        let xb: Vec<c64> = (0..n).map(|i| h[(i, 0)]).collect();
        if nf == 0 {
            out.x.push(xb);
            out.stuck.push(vec![false; n]);
            out.converged.push(true);
            continue;
        }
        let iw = c64::new(0.0, w);
        // V_f = Vb − Y P
        let y: Vec<Vec<c64>> = (0..nf)
            .map(|a| (0..nf).map(|j| iw * h[(fi[a], 1 + j)]).collect())
            .collect();
        let vb: Vec<c64> = fi.iter().map(|&i| iw * xb[i]).collect();
        let y_diag: Vec<f64> = (0..nf).map(|a| y[a][a].norm().max(1e-300)).collect();
        let mut found = None;
        for factor in RHO_FACTORS {
            let rho: Vec<f64> = y_diag.iter().map(|d| factor / d).collect();
            if let Some(solution) = newton(&y, &vb, &r, &rho) {
                found = Some(solution);
                break;
            }
        }
        match found {
            None => {
                out.x.push(vec![c64::new(f64::NAN, f64::NAN); n]);
                out.stuck.push(vec![false; n]);
                out.converged.push(false);
            }
            Some((p, zf)) => {
                let mut x: Vec<c64> = (0..n)
                    .map(|i| xb[i] - (0..nf).map(|j| h[(i, 1 + j)] * p[j]).sum::<c64>())
                    .collect();
                let mut stuck = vec![false; n];
                for (a, &i) in fi.iter().enumerate() {
                    if zf[a].norm() <= r[a] {
                        stuck[i] = true;
                        x[i] = c64::new(0.0, 0.0); // its velocity is zero at the solution: clear the round-off
                    }
                }
                out.x.push(x);
                out.stuck.push(stuck);
                out.converged.push(true);
            }
        }
    }
    out
}

/// G(P) = P − proj(P + ρ(Vb − YP)) and z = P + ρV.
fn residual(p: &[c64], y: &[Vec<c64>], vb: &[c64], r: &[f64], rho: &[f64]) -> (Vec<c64>, Vec<c64>) {
    let m = p.len();
    let z: Vec<c64> = (0..m)
        .map(|a| p[a] + rho[a] * (vb[a] - (0..m).map(|j| y[a][j] * p[j]).sum::<c64>()))
        .collect();
    let g = (0..m)
        .map(|a| {
            let az = z[a].norm();
            p[a] - if az > r[a] {
                z[a] * (r[a] / az.max(1e-300))
            } else {
                z[a]
            }
        })
        .collect();
    (g, z)
}

fn done(g: &[c64], r: &[f64]) -> bool {
    g.iter().zip(r).map(|(g, r)| g.norm() / r).fold(0.0f64, f64::max) < TOLERANCE
}

/// Semismooth Newton on G(P) = 0 in real coordinates [Re P, Im P] (`describing._solve`, at one frequency): (P, z) if
/// it converged.
fn newton(y: &[Vec<c64>], vb: &[c64], r: &[f64], rho: &[f64]) -> Option<(Vec<c64>, Vec<c64>)> {
    let m = vb.len();
    let mut p = vec![c64::new(0.0, 0.0); m];
    let (mut g, mut z) = residual(&p, y, vb, r, rho);
    // Yr = [[Re Y, −Im Y], [Im Y, Re Y]]
    let yr = |i: usize, j: usize| -> f64 {
        let (a, b) = (i % m, j % m);
        match (i < m, j < m) {
            (true, true) | (false, false) => y[a][b].re,
            (true, false) => -y[a][b].im,
            (false, true) => y[a][b].im,
        }
    };
    for _ in 0..MAX_ITERATIONS {
        if done(&g, r) {
            return Some((p, z));
        }
        // the projection's derivative: I inside the disk, (r/|z|)(I − ẑẑᵀ) outside
        let mut d = Mat::zeros(2 * m, 2 * m);
        for a in 0..m {
            let az = z[a].norm();
            let out = az > r[a];
            let s = if out { r[a] / az.max(1e-300) } else { 1.0 };
            let zh = if out { z[a] / az.max(1e-300) } else { c64::new(0.0, 0.0) };
            d.set(a, a, s * (1.0 - zh.re * zh.re));
            d.set(a, m + a, -s * zh.re * zh.im);
            d.set(m + a, a, -s * zh.re * zh.im);
            d.set(m + a, m + a, s * (1.0 - zh.im * zh.im));
        }
        // J = I − D (I − ρ Yr)
        let mut inner = Mat::zeros(2 * m, 2 * m);
        for i in 0..2 * m {
            for j in 0..2 * m {
                let eye = if i == j { 1.0 } else { 0.0 };
                inner.set(i, j, eye - rho[i % m] * yr(i, j));
            }
        }
        let dj = d.matmul(&inner);
        let mut jac = Mat::zeros(2 * m, 2 * m);
        for i in 0..2 * m {
            for j in 0..2 * m {
                jac.set(i, j, if i == j { 1.0 } else { 0.0 } - dj.at(i, j));
            }
        }
        let rhs = Mat::from_rows(
            2 * m,
            1,
            (0..2 * m).map(|i| if i < m { g[i].re } else { g[i - m].im }).collect(),
        );
        let step = solve(jac, rhs);
        let dp: Vec<c64> = (0..m).map(|a| -c64::new(step.at(a, 0), step.at(m + a, 0))).collect();
        // backtrack until the residual falls
        let merit: f64 = g.iter().map(|x| x.norm_sqr()).sum();
        let mut t = 1.0;
        let mut trial = (p.clone(), g.clone(), z.clone());
        for _ in 0..12 {
            let pt: Vec<c64> = (0..m).map(|a| p[a] + dp[a] * t).collect();
            let (gt, zt) = residual(&pt, y, vb, r, rho);
            let worse = gt.iter().map(|x| x.norm_sqr()).sum::<f64>() > (1.0 - 1e-4 * t) * merit;
            trial = (pt, gt, zt);
            if !worse {
                break;
            }
            t /= 2.0;
        }
        (p, g, z) = trial;
    }
    done(&g, r).then_some((p, z))
}
