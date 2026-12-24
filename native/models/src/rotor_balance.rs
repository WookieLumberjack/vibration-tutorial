//! Balancing by influence coefficients, `core/rotor_balance.py`: a trial weight's change to the reading gives the
//! influence coefficient α = (V₁ - V₀)/T, and the weight that cancels the reading W = -(V₀ - V_s)/α; with several
//! planes and probes, the influence matrix and the least-squares weights.
//!
//! Not ported yet: the steady measurement (`SteadyMeasurement`), which comes with the Jeffcott page's live run.

use std::f64::consts::PI;

use faer::linalg::solvers::SolveLstsq;
use faer::{Mat, c64};

use crate::Result;

/// A weight of `mass` kg at `radius` m and `angle` rad from the mark, as m r e^{iθ} (kg·m).
pub fn weight(mass: f64, radius: f64, angle: f64) -> c64 {
    c64::from_polar(mass * radius, angle)
}

/// (mass in kg, angle in [0, 2π)) of the weight w (kg·m) placed at `radius` m.
pub fn weight_parts(w: c64, radius: f64) -> (f64, f64) {
    (w.norm() / radius, w.im.atan2(w.re).rem_euclid(2.0 * PI))
}

/// α = (V₁ - V₀)/T: the reading's change per unit of weight (m per kg·m).
pub fn influence(as_found: c64, trial_run: c64, trial: c64) -> Result<c64> {
    if trial == c64::new(0.0, 0.0) {
        return Err("the trial weight must not be zero".into());
    }
    Ok((trial_run - as_found) / trial)
}

/// W = -(V₀ - V_s)/α: the weight (kg·m) that cancels the reading less its slow-roll runout.
pub fn correction(as_found: c64, alpha: c64, slow_roll: c64) -> Result<c64> {
    if alpha == c64::new(0.0, 0.0) {
        return Err("the trial weight changed nothing: no influence coefficient".into());
    }
    Ok(-(as_found - slow_roll) / alpha)
}

/// α (probes × planes): column j is (V_j - V₀)/T_j, from a trial run with the weight T_j in plane j alone.
pub fn influence_matrix(as_found: &[c64], trial_runs: &[Vec<c64>], trials: &[c64]) -> Result<Mat<c64>> {
    if trials.iter().any(|t| *t == c64::new(0.0, 0.0)) {
        return Err("the trial weights must not be zero".into());
    }
    Ok(Mat::from_fn(as_found.len(), trials.len(), |i, j| {
        (trial_runs[j][i] - as_found[i]) / trials[j]
    }))
}

/// W = -α⁻¹ (V₀ - V_s): the weights (kg·m), one per plane, that cancel the readings less their runout; with
/// more probes than planes, the least-squares weights.
pub fn corrections(as_found: &[c64], alpha: &Mat<c64>, slow_roll: c64) -> Result<Vec<c64>> {
    let (m, n) = (alpha.nrows(), alpha.ncols());
    // NumPy's matrix_rank: singular values above the largest times max(m, n) times ε.
    let s = alpha
        .singular_values()
        .map_err(|e| format!("the influence matrix: {e:?}"))?;
    let top = s.iter().copied().fold(0.0, f64::max);
    let rank = s.iter().filter(|&&v| v > top * m.max(n) as f64 * f64::EPSILON).count();
    if rank < n {
        return Err("the trial runs cannot tell the planes apart: no influence matrix".into());
    }
    let v = Mat::<c64>::from_fn(m, 1, |i, _| as_found[i] - slow_roll);
    let w = alpha.qr().solve_lstsq(&v);
    Ok((0..n).map(|j| -w[(j, 0)]).collect())
}
