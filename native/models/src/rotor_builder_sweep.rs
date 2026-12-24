//! The Rotor builder's sweeps over the speed, `core/rotor_builder_sweep.py`: the Campbell diagram and its critical
//! speeds, the stability map, and the steady response to the disks' unbalance.
//!
//! The Campbell diagram (`sweep`) works the whirl modes out at `N_SPEEDS` speeds from 0 to the top one, each branch
//! the k-th frequency in order, in a Ritz basis of the rotor's lowest undamped modes (`Assembly::basis`, remade at
//! each speed where an oil film changes the stiffness). Where a branch meets the 1X line, a critical speed, found by
//! regula falsi (Illinois); the speed where the least damped mode of all first grows is the onset (`Sweep::onset`),
//! found the same way. The unbalance response (`unbalance_response`) is the steady state, exactly, in all the DOFs,
//! the magnets' controllers' k_i G(iΩ) on their axes.
//!
//! Working on it: each item mirrors its Python, checked by `tests/rotor_builder.rs` against
//! `tests/golden/rotor_builder_model.json`.

use faer::linalg::solvers::Solve;
use faer::{Mat, c64};

use crate::Result;
use crate::modal::log_decrement;
use crate::rotor_builder::{Assembly, Basis, REDUCED, RPM, Rotor, WhirlModes, gap_row, modes};

pub const N_SPEEDS: usize = 121;
/// The Campbell diagram's and the stability map's.
pub const N_BRANCHES: usize = 8;
/// A critical speed's or an onset's, relative to the speed.
pub const CROSSING_TOL: f64 = 1e-12;
/// At most: regula falsi takes about six.
pub const CROSSING_STEPS: usize = 60;
/// ζ: API 684 doesn't count a crossing whose amplification factor 1/2ζ is under 2.5.
pub const CRITICALLY_DAMPED: f64 = 0.2;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Critical {
    pub rpm: f64,
    /// The branch's whirl ratio there: > 0 forward.
    pub whirl: f64,
    pub zeta: f64,
    pub branch: usize,
}

impl Critical {
    pub fn hz(&self) -> f64 {
        self.rpm / 60.0
    }

    pub fn forward(&self) -> bool {
        self.whirl > 0.0
    }

    /// The amplification factor, 1/2ζ (∞ undamped).
    pub fn amplification(&self) -> f64 {
        if self.zeta > 0.0 {
            1.0 / (2.0 * self.zeta)
        } else {
            f64::INFINITY
        }
    }

    /// Critically damped (API 684): an amplification factor under 2.5.
    pub fn damped(&self) -> bool {
        self.zeta >= CRITICALLY_DAMPED
    }
}

/// The whirl modes from 0 to the top speed: the Campbell diagram and the stability map.
#[derive(Clone, Debug)]
pub struct Sweep {
    pub rpm: Vec<f64>,
    /// [speed][branch], NaN where there are fewer modes.
    pub hz: Vec<Vec<f64>>,
    pub zeta: Vec<Vec<f64>>,
    pub whirl: Vec<Vec<f64>>,
    /// The least damping ratio of every mode found at each speed.
    pub least: Vec<f64>,
    pub criticals: Vec<Critical>,
    /// rpm where the least damped mode first grows (None: stable throughout).
    pub onset: Option<f64>,
}

impl Sweep {
    pub fn log_dec(&self) -> Vec<Vec<f64>> {
        self.zeta
            .iter()
            .map(|row| row.iter().map(|z| log_decrement(*z)).collect())
            .collect()
    }
}

/// The modes at any speed in a Ritz basis: one for every speed, or one at each speed with oil films.
struct Speeds<'a> {
    assembly: &'a Assembly,
    fixed: Option<Basis>,
}

impl<'a> Speeds<'a> {
    fn new(assembly: &'a Assembly, top: f64) -> Self {
        let fixed = if assembly.films.is_empty() {
            assembly.basis(0.5 * top, REDUCED, &[])
        } else {
            None
        };
        Self { assembly, fixed }
    }

    fn at(&self, omega: f64) -> Result<WhirlModes> {
        let a = self.assembly;
        if a.films.is_empty() {
            modes(a, omega, self.fixed.as_ref())
        } else {
            modes(a, omega, a.basis(omega, REDUCED, &[]).as_ref())
        }
    }
}

/// The modes at n_speeds speeds from 0 to top_rpm, the criticals and the onset of instability.
pub fn sweep(assembly: &Assembly, top_rpm: f64, n_speeds: usize, branches: usize) -> Result<Sweep> {
    let step = top_rpm / (n_speeds - 1) as f64;
    let mut rpm: Vec<f64> = (0..n_speeds).map(|i| i as f64 * step).collect();
    rpm[n_speeds - 1] = top_rpm;
    let at = Speeds::new(assembly, top_rpm * RPM);
    let mut hz = vec![vec![f64::NAN; branches]; n_speeds];
    let mut zeta = hz.clone();
    let mut whirl = vec![vec![0.0; branches]; n_speeds];
    let mut least = vec![f64::INFINITY; n_speeds];
    for (i, r) in rpm.iter().enumerate() {
        let m = at.at(r * RPM)?;
        let k = branches.min(m.hz.len());
        hz[i][..k].copy_from_slice(&m.hz[..k]);
        zeta[i][..k].copy_from_slice(&m.zeta[..k]);
        whirl[i][..k].copy_from_slice(&m.whirl[..k]);
        if !m.zeta.is_empty() {
            least[i] = m.zeta.iter().copied().fold(f64::INFINITY, f64::min);
        }
    }
    let mut criticals = Vec::new();
    for j in 0..branches {
        let gap: Vec<f64> = hz.iter().zip(&rpm).map(|(h, r)| h[j] - r / 60.0).collect();
        for i in 0..n_speeds - 1 {
            let crosses = gap[i].is_finite() && gap[i + 1].is_finite() && gap[i] > 0.0 && 0.0 >= gap[i + 1];
            if crosses && let Some(c) = critical(&at, j, rpm[i], rpm[i + 1], gap[i], gap[i + 1])? {
                criticals.push(c);
            }
        }
    }
    criticals.sort_by(|a, b| a.rpm.total_cmp(&b.rpm));
    let mut onset = None;
    if let Some(i) = least.iter().position(|z| *z < 0.0) {
        onset = Some(if i == 0 {
            0.0
        } else {
            let mut err = None;
            let g = |r: f64| match at.at(r * RPM) {
                Ok(m) => least_of(&m),
                Err(e) => {
                    err.get_or_insert(e);
                    f64::NAN
                }
            };
            let r = crossing(g, rpm[i - 1], rpm[i], least[i - 1], least[i], false);
            if let Some(e) = err {
                return Err(e);
            }
            r
        });
    }
    Ok(Sweep {
        rpm,
        hz,
        zeta,
        whirl,
        least,
        criticals,
        onset,
    })
}

fn least_of(m: &WhirlModes) -> f64 {
    m.zeta.iter().copied().fold(f64::INFINITY, f64::min)
}

/// The speed (rpm) between lo and hi where the continuous g turns from ahead (at lo) to past (at hi): past is
/// g ≤ 0, or g < 0 if not `zero_past`. Regula falsi with the Illinois step; NaN counts as past.
fn crossing(
    mut g: impl FnMut(f64) -> f64,
    mut lo: f64,
    mut hi: f64,
    mut g_lo: f64,
    mut g_hi: f64,
    zero_past: bool,
) -> f64 {
    let tol = CROSSING_TOL * lo.abs().max(hi.abs()).max(1.0);
    let mut side = 0;
    for _ in 0..CROSSING_STEPS {
        if hi - lo <= tol {
            break;
        }
        let known = g_hi.is_finite() && g_lo != g_hi;
        let mut mid = if known {
            hi - g_hi * (hi - lo) / (g_hi - g_lo)
        } else {
            0.5 * (lo + hi)
        };
        if !(lo < mid && mid < hi) {
            mid = 0.5 * (lo + hi);
        }
        let g_mid = g(mid);
        if g_mid > 0.0 || (g_mid == 0.0 && !zero_past) {
            lo = mid;
            g_lo = g_mid;
            if side == 1 {
                g_hi *= 0.5;
            }
            side = 1;
        } else {
            hi = mid;
            g_hi = g_mid;
            if side == -1 {
                g_lo *= 0.5;
            }
            side = -1;
        }
    }
    if g_hi.is_finite() && g_lo != g_hi {
        let r = hi - g_hi * (hi - lo) / (g_hi - g_lo);
        if lo < r && r < hi {
            return r;
        }
    }
    0.5 * (lo + hi)
}

/// Where branch `branch` meets 1X between lo and hi (rpm).
fn critical(at: &Speeds, branch: usize, lo: f64, hi: f64, g_lo: f64, g_hi: f64) -> Result<Option<Critical>> {
    let mut err = None;
    let gap = |r: f64| match at.at(r * RPM) {
        Ok(m) => m.hz.get(branch).map_or(f64::NAN, |f| f - r / 60.0),
        Err(e) => {
            err.get_or_insert(e);
            f64::NAN
        }
    };
    let r = crossing(gap, lo, hi, g_lo, g_hi, true);
    if let Some(e) = err {
        return Err(e);
    }
    let m = at.at(r * RPM)?;
    if branch >= m.hz.len() {
        return Ok(None);
    }
    Ok(Some(Critical {
        rpm: r,
        whirl: m.whirl[branch],
        zeta: m.zeta[branch],
        branch,
    }))
}

// ------------------------------------------------------------------ the unbalance response

/// P (n_dof): the disks' unbalance per Ω², F = Ω² P.
pub fn unbalance_load(rotor: &Rotor) -> Vec<c64> {
    let mut p = vec![c64::new(0.0, 0.0); rotor.n_dof()];
    for d in &rotor.discs {
        let j = 4 * rotor.node_at(d.z);
        let u = c64::new(d.unbalance_angle.cos(), d.unbalance_angle.sin()) * d.unbalance;
        p[j] += u;
        p[j + 2] += c64::new(0.0, -1.0) * u;
    }
    p
}

/// Q [speed][dof]: the steady state at each speed, q = Re(Q e^{iΩt}).
pub fn unbalance_response(assembly: &Assembly, rpm: &[f64]) -> Vec<Vec<c64>> {
    steady_response(assembly, rpm, &unbalance_load(&assembly.rotor), None)
}

/// Q [speed][dof]: the steady state under loads turning with the shaft, F = Ω² P + B; 0 at rest.
pub fn steady_response(assembly: &Assembly, rpm: &[f64], p: &[c64], b: Option<&[c64]>) -> Vec<Vec<c64>> {
    let a = assembly;
    let n = a.n();
    let zero = c64::new(0.0, 0.0);
    let mut out = vec![vec![zero; n]; rpm.len()];
    let none = p.iter().all(|v| *v == zero) && b.is_none_or(|b| b.iter().all(|v| *v == zero));
    if none {
        return out;
    }
    for (i, r) in rpm.iter().enumerate() {
        let w = r * RPM;
        if w <= 0.0 {
            continue;
        }
        let (k, c) = (a.stiffness(w), a.damping(w));
        let mut z = Mat::<c64>::from_fn(n, n, |i, j| {
            c64::new(k[(i, j)] - w * w * a.m[(i, j)], w * (c[(i, j)] + w * a.g[(i, j)]))
        });
        for (d, pd, m) in &a.axes {
            let row = gap_row(n, *d, *pd);
            let s = m.gain(c64::new(0.0, w)) * m.current_gain();
            for (i, ri) in row.iter().enumerate() {
                for (j, rj) in row.iter().enumerate() {
                    if *ri != 0.0 && *rj != 0.0 {
                        z[(i, j)] += s * (ri * rj);
                    }
                }
            }
        }
        let f = Mat::<c64>::from_fn(n, 1, |j, _| p[j] * (w * w) + b.map_or(zero, |b| b[j]));
        let q = z.partial_piv_lu().solve(f);
        out[i] = (0..n).map(|j| q[(j, 0)]).collect();
    }
    out
}

/// The major semi-axis of node `node`'s orbit, for each row of Q.
pub fn orbit(q: &[Vec<c64>], node: usize) -> Vec<f64> {
    let i = c64::new(0.0, 1.0);
    q.iter()
        .map(|row| {
            let (x, y) = (row[4 * node], row[4 * node + 2]);
            0.5 * ((x + i * y).norm() + (x - i * y).norm())
        })
        .collect()
}

/// How far (°, 0 to 360) node `node`'s x lags behind the first unbalanced disk's heavy spot.
pub fn lag(q: &[Vec<c64>], node: usize, rotor: &Rotor) -> Vec<f64> {
    let heavy = rotor
        .discs
        .iter()
        .find(|d| d.unbalance != 0.0)
        .map_or(0.0, |d| d.unbalance_angle);
    q.iter()
        .map(|row| (heavy - row[4 * node].arg()).to_degrees().rem_euclid(360.0))
        .collect()
}
