//! Planning a test on the chain (`core/test_planning.py`): where to put the sensors, and what the chain does at one
//! frequency.
//!
//! Sensor placement: a test fits the target modes Φ to its sensors, q̂ = (Φ_sᵀΦ_s)⁻¹Φ_sᵀy, so the Fisher information
//! Φ_sᵀΦ_s says how much the noise spoils the fit. Kammer's effective independence (`effective_independence`) drops,
//! one at a time, the candidate with the least share E_i = [Φ(ΦᵀΦ)⁻¹Φᵀ]_ii (× the driving-point residue for
//! EfI-DPR), every step kept; `evenly_spaced` and by hand (`place`) are the others, and `quality` scores a
//! placement: the information against every mass's, each mode's noise against every mass's, the auto-MAC.
//!
//! Operational deflection shapes: X = H(ω)F for a unit force on one mass (`ods`, `ods_spectrum`), split exactly into
//! each undamped mode's share φ_r η_r with the modal coordinates solved together (`ods_parts`), and shown at the
//! instant its real part is largest (`at_phase`); `spectrum_grid` is the ODS spectrum's frequencies.
//!
//! Working on it: `tests/test_planning.rs` holds each function to `tests/golden/test_planning.json`
//! (`tests/golden.py`'s `test_planning`). Φ is the undamped modes', mass-normalized (`modal::normal_modes`, the
//! Python's `ChainSystem.modes`), a column a target.

use faer::{Mat as FMat, c64};

use crate::Result;
use crate::chain::ChainSystem;
use crate::modal::{complexified, mac, normal_modes, receptance, solve_or_nan};

const TWO_PI: f64 = 2.0 * std::f64::consts::PI;
/// det(Φ_sᵀΦ_s) / det(ΦᵀΦ) below this: the targets can't be told apart.
pub const SINGULAR: f64 = 1e-12;

/// How the sensors are placed (`Method`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Efi,
    EfiDpr,
    Even,
    Hand,
}

pub const METHODS: [Method; 4] = [Method::Efi, Method::EfiDpr, Method::Even, Method::Hand];

impl Method {
    pub fn name(self) -> &'static str {
        match self {
            Method::Efi => "Effective independence",
            Method::EfiDpr => "EfI × driving-point residue",
            Method::Even => "Evenly spaced",
            Method::Hand => "By hand",
        }
    }

    /// The enum's NAME, as `core/plain.py` writes it.
    pub fn key(self) -> &'static str {
        match self {
            Method::Efi => "EFI",
            Method::EfiDpr => "EFI_DPR",
            Method::Even => "EVEN",
            Method::Hand => "HAND",
        }
    }

    pub fn from_key(key: &str) -> Option<Method> {
        METHODS.into_iter().find(|m| m.key() == key)
    }
}

/// Φ (a row a mass, a column a target) as rows.
pub type Shapes = Vec<Vec<f64>>;

fn gram(phi: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let m = phi.first().map_or(0, Vec::len);
    (0..m)
        .map(|a| (0..m).map(|b| phi.iter().map(|r| r[a] * r[b]).sum()).collect())
        .collect()
}

/// A square matrix's LU with partial pivoting, in place: (the factors, the row order, the sign); None if singular.
fn lu(a: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<usize>, f64, bool) {
    let n = a.len();
    let mut u = a.to_vec();
    let mut order: Vec<usize> = (0..n).collect();
    let mut sign = 1.0;
    let mut singular = false;
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| u[i][k].abs().total_cmp(&u[j][k].abs()))
            .unwrap_or(k);
        if u[p][k] == 0.0 {
            singular = true;
            continue;
        }
        if p != k {
            u.swap(p, k);
            order.swap(p, k);
            sign = -sign;
        }
        for i in k + 1..n {
            let f = u[i][k] / u[k][k];
            u[i][k] = f;
            for j in k + 1..n {
                u[i][j] -= f * u[k][j];
            }
        }
    }
    (u, order, sign, singular)
}

/// The determinant (`np.linalg.det`, an LU's).
pub fn det(a: &[Vec<f64>]) -> f64 {
    let (u, _, sign, singular) = lu(a);
    if singular {
        return 0.0;
    }
    sign * (0..a.len()).map(|i| u[i][i]).product::<f64>()
}

/// A⁻¹ B, A square and not singular.
fn solve(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let (u, order, _, _) = lu(a);
    let cols = b.first().map_or(0, Vec::len);
    let mut x = vec![vec![0.0; cols]; n];
    for c in 0..cols {
        let mut y: Vec<f64> = order.iter().map(|&i| b[i][c]).collect();
        for i in 0..n {
            for j in 0..i {
                y[i] -= u[i][j] * y[j];
            }
        }
        for i in (0..n).rev() {
            for j in i + 1..n {
                y[i] -= u[i][j] * y[j];
            }
            y[i] /= u[i][i];
        }
        for i in 0..n {
            x[i][c] = y[i];
        }
    }
    x
}

fn inverse(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let eye: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
        .collect();
    solve(a, &eye)
}

/// E_i, each row's share of Φ's column space: the projector Φ(ΦᵀΦ)⁻¹Φᵀ's diagonal (they sum to its rank).
pub fn shares(phi: &[Vec<f64>]) -> Vec<f64> {
    let g = gram(phi);
    let pt: Vec<Vec<f64>> = (0..g.len()).map(|a| phi.iter().map(|r| r[a]).collect()).collect();
    let x = solve(&g, &pt); // (ΦᵀΦ)⁻¹Φᵀ, targets × rows
    phi.iter()
        .enumerate()
        .map(|(i, r)| r.iter().enumerate().map(|(a, v)| v * x[a][i]).sum())
        .collect()
}

/// DPR_i = Σ_r φ_ir² / ω_r over the targets.
pub fn driving_point_residue(phi: &[Vec<f64>], hz: &[f64]) -> Vec<f64> {
    phi.iter()
        .map(|r| r.iter().zip(hz).map(|(v, f)| v * v / (TWO_PI * f)).sum())
        .collect()
}

/// One of EfI's eliminations.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub candidates: Vec<usize>, // DOF indices still in, from 0
    pub score: Vec<f64>,        // each one's E_i (× DPR_i for EfI-DPR)
    pub dropped: usize,         // the DOF dropped at this step
}

#[derive(Clone, Debug, PartialEq)]
pub struct Placement {
    pub sensors: Vec<usize>,   // sorted DOF indices, from 0
    pub steps: Vec<Step>,      // EfI's eliminations, in order (none for evenly spaced or by hand)
    pub final_score: Vec<f64>, // the score of each sensor kept, at the end
}

fn rows(phi: &[Vec<f64>], at: &[usize]) -> Shapes {
    at.iter().map(|&i| phi[i].clone()).collect()
}

/// The first least (`np.argmin`).
fn argmin(v: &[f64]) -> usize {
    let mut k = 0;
    for (i, x) in v.iter().enumerate() {
        if *x < v[k] {
            k = i;
        }
    }
    k
}

/// Kammer's EfI: from every DOF, drop the one with the least E_i (× DPR_i if `hz` is given) until `keep` are left.
pub fn effective_independence(phi: &[Vec<f64>], keep: usize, hz: Option<&[f64]>) -> Result<Placement> {
    let (n, m) = (phi.len(), phi.first().map_or(0, Vec::len));
    if !(m <= keep && keep <= n) {
        return Err(format!(
            "EfI keeps between {m} (the targets) and {n} (every DOF) sensors"
        ));
    }
    let weight = hz.map_or_else(|| vec![1.0; n], |hz| driving_point_residue(phi, hz));
    let mut candidates: Vec<usize> = (0..n).collect();
    let mut steps = Vec::new();
    let scored = |c: &[usize]| -> Vec<f64> {
        shares(&rows(phi, c))
            .iter()
            .zip(c)
            .map(|(e, &i)| e * weight[i])
            .collect()
    };
    let mut score = scored(&candidates);
    while candidates.len() > keep {
        let k = argmin(&score);
        steps.push(Step {
            candidates: candidates.clone(),
            score: score.clone(),
            dropped: candidates[k],
        });
        candidates.remove(k);
        score = scored(&candidates);
    }
    Ok(Placement {
        sensors: candidates,
        steps,
        final_score: score,
    })
}

/// `keep` DOFs spread along the chain, the last at its free end.
pub fn evenly_spaced(n: usize, keep: usize) -> Vec<usize> {
    let mut out: Vec<usize> = (0..keep)
        .map(|i| {
            let x = if keep == 1 {
                n as f64
            } else {
                n as f64 / keep as f64 + (n as f64 - n as f64 / keep as f64) * i as f64 / (keep - 1) as f64
            };
            (x.round_ties_even() as i64 - 1).max(0) as usize
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// The rank, as NumPy's `matrix_rank` (singular values over the largest × max(m, n) × ε).
fn rank(a: &[Vec<f64>]) -> usize {
    let (r, c) = (a.len(), a.first().map_or(0, Vec::len));
    if r == 0 || c == 0 {
        return 0;
    }
    let m = FMat::<f64>::from_fn(r, c, |i, j| a[i][j]);
    let s = m.singular_values().unwrap_or_default();
    let top = s.iter().fold(0.0f64, |a, b| a.max(*b));
    let tol = top * r.max(c) as f64 * f64::EPSILON;
    s.iter().filter(|v| **v > tol).count()
}

pub fn place(phi: &[Vec<f64>], hz: &[f64], method: Method, keep: usize, hand: &[usize]) -> Result<Placement> {
    let n = phi.len();
    match method {
        Method::Efi => effective_independence(phi, keep, None),
        Method::EfiDpr => effective_independence(phi, keep, Some(hz)),
        _ => {
            let sensors = if method == Method::Even {
                evenly_spaced(n, keep)
            } else {
                let mut s: Vec<usize> = hand.iter().copied().filter(|i| *i < n).collect();
                s.sort_unstable();
                s.dedup();
                s
            };
            let s = rows(phi, &sensors);
            let m = phi.first().map_or(0, Vec::len);
            let final_score = if !sensors.is_empty() && rank(&s) == m {
                shares(&s)
            } else {
                vec![0.0; sensors.len()]
            };
            Ok(Placement {
                sensors,
                steps: vec![],
                final_score,
            })
        }
    }
}

/// MAC between every pair of columns.
pub fn auto_mac(shapes: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let m = shapes.first().map_or(0, Vec::len);
    let cols: Vec<Vec<c64>> = (0..m)
        .map(|a| complexified(&shapes.iter().map(|r| r[a]).collect::<Vec<_>>()))
        .collect();
    cols.iter().map(|a| cols.iter().map(|b| mac(a, b)).collect()).collect()
}

#[derive(Clone, Debug, PartialEq)]
pub struct Quality {
    pub information: f64, // det(Φ_sᵀΦ_s) / det(ΦᵀΦ) over every DOF: 1 with every sensor, 0 when singular
    pub noise: Vec<f64>,  // each target's noise against every DOF's (inf if singular)
    pub auto_mac: Vec<Vec<f64>>, // the targets at the sensors
    pub worst: f64,       // its largest off-diagonal (0 for one target)
}

impl Quality {
    pub fn singular(&self) -> bool {
        self.information < SINGULAR
    }
}

pub fn quality(phi: &[Vec<f64>], sensors: &[usize]) -> Quality {
    let m = phi.first().map_or(0, Vec::len);
    let full = gram(phi);
    let s = rows(phi, sensors);
    let g = gram(&s);
    let info = if s.is_empty() { 0.0 } else { det(&g) / det(&full) };
    let noise = if info < SINGULAR {
        vec![f64::INFINITY; m]
    } else {
        let (gi, fi) = (inverse(&g), inverse(&full));
        (0..m).map(|r| (gi[r][r] / fi[r][r]).sqrt()).collect()
    };
    let am = if s.is_empty() {
        (0..m)
            .map(|i| (0..m).map(|j| f64::from(u8::from(i == j))).collect())
            .collect()
    } else {
        auto_mac(&s)
    };
    let worst = (0..m)
        .flat_map(|i| (0..m).filter(move |j| *j != i).map(move |j| (i, j)))
        .map(|(i, j)| am[i][j])
        .fold(0.0f64, f64::max);
    Quality {
        information: info.max(0.0),
        noise,
        auto_mac: am,
        worst,
    }
}

/// (f in Hz, Φ): the chain's undamped modes, ascending, Φ mass-normalized, a row a mass (`ChainSystem.modes`).
pub fn modes(system: &ChainSystem) -> Result<(Vec<f64>, Shapes)> {
    let (m, _, k) = system.matrices();
    let (w2, phi) = normal_modes(&k, &m, None, false)?;
    let n = system.n();
    let hz = w2.iter().map(|w| w.max(0.0).sqrt() / TWO_PI).collect();
    Ok((hz, (0..n).map(|i| (0..n).map(|r| phi.at(i, r)).collect()).collect()))
}

/// The lowest `targets` modes' shapes, a column a target.
pub fn targets(phi: &[Vec<f64>], count: usize) -> Shapes {
    phi.iter().map(|r| r[..count.min(r.len())].to_vec()).collect()
}

// -------------------------------------------------------------------- operational deflection shapes

/// (len(freqs), n): every mass's response to a unit force on `force`, over frequency.
pub fn ods_spectrum(system: &ChainSystem, force: usize, freqs: &[f64]) -> Vec<Vec<c64>> {
    let (m, c, k) = system.matrices();
    let mut f = vec![c64::new(0.0, 0.0); system.n()];
    f[force] = c64::new(1.0, 0.0);
    receptance(&m, &c, &k, freqs, &f)
}

/// X = H(ω) F for a unit force on mass `force` (from 0): every mass's complex amplitude, m/N.
pub fn ods(system: &ChainSystem, force: usize, hz: f64) -> Vec<c64> {
    ods_spectrum(system, force, &[hz]).remove(0)
}

/// (n, modes): each undamped mode's share φ_r η_r of the ODS, the modal coordinates solved together (they add up to
/// `ods` exactly, with any damping).
pub fn ods_parts(system: &ChainSystem, force: usize, hz: f64) -> Result<Vec<Vec<c64>>> {
    let (_, c, k) = system.matrices();
    let (_, phi) = modes(system)?;
    let n = system.n();
    let w = TWO_PI * hz;
    let project = |a: &vib_kernels::linalg::Mat, r: usize, s: usize| -> f64 {
        (0..n)
            .map(|i| (0..n).map(|j| phi[i][r] * a.at(i, j) * phi[j][s]).sum::<f64>())
            .sum()
    };
    let z = FMat::<c64>::from_fn(n, n, |r, s| {
        let stiff = if r == s { project(&k, r, r) - w * w } else { 0.0 };
        c64::new(stiff, w * project(&c, r, s))
    });
    let rhs: Vec<c64> = (0..n).map(|r| c64::new(phi[force][r], 0.0)).collect();
    let eta = solve_or_nan(&z, &rhs);
    Ok((0..n).map(|i| (0..n).map(|r| eta[r] * phi[i][r]).collect()).collect())
}

/// The complex shape turned to the instant its real part is largest: Re(x e^{−iθ}), θ half the angle of Σ x_i².
pub fn at_phase(x: &[c64]) -> Vec<f64> {
    let theta = 0.5 * x.iter().map(|v| v * v).sum::<c64>().arg();
    let turn = c64::cis(-theta);
    x.iter().map(|v| (v * turn).re).collect()
}

fn geomspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let (la, lb) = (a.log10(), b.log10());
    (0..n)
        .map(|i| {
            if i == 0 {
                a
            } else if i == n - 1 {
                b
            } else {
                10f64.powf(la + (lb - la) * i as f64 / (n - 1) as f64)
            }
        })
        .collect()
}

/// Hz for the ODS spectrum: log-spaced over the modes, denser at each (`np.unique`, sorted).
pub fn spectrum_grid(hz: &[f64], points: usize) -> Vec<f64> {
    let fn_: Vec<f64> = hz.iter().copied().filter(|f| *f > 0.0).collect();
    let lo = fn_.iter().fold(f64::INFINITY, |a, b| a.min(*b));
    let hi = fn_.iter().fold(0.0f64, |a, b| a.max(*b));
    let mut all = geomspace(0.3 * lo, 1.6 * hi, points);
    for f in &fn_ {
        all.extend((0..60).map(|i| f * (1.0 + (-0.05 + 0.1 * i as f64 / 59.0))));
    }
    all.sort_by(f64::total_cmp);
    all.dedup();
    all
}

// The trials' plain form (`plain`).
crate::plain_by_name!(Method, Method::from_key);
