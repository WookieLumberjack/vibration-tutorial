//! The full receptance matrix H(ω) and its modal decomposition (`core/frf_matrix.py`).
//!
//! H(ω) = (K − ω²M + iωC)⁻¹ is an N × N matrix at every frequency: H_jk is the displacement of mass j per unit
//! force at mass k, symmetric (Maxwell–Betti) because M, C and K are. It is also a sum of one term per mode:
//!
//! - **exact** (state-space): with A = V diag(λ) V⁻¹, each eigenvalue contributes R_r / (iω − λ_r), its residue
//!   the displacement part of v_r times row r of V⁻¹B; an oscillatory pair is one term, each real root its own.
//!   Their sum is H for any damping.
//! - **classical** (real modes): with mass-normalized undamped shapes φ_r, H ≈ Σ φ_r φ_rᵀ / (ω_r² − ω² + iωc_r),
//!   c_r = φ_rᵀCφ_r, exact only for proportional damping.
//!
//! Working on it: `tests/frf_matrix.rs` holds it to the Python's (`tests/golden/frf_matrix.json`).

use faer::linalg::solvers::Solve;
use faer::{Mat as FMat, c64};

use crate::Result;
use crate::chain::ChainSystem;
use crate::modal::{ModalResult, receptance};
use crate::oscillator::TWO_PI;

/// V is effectively singular when an eigenvalue is defective (a free chain's repeated λ = 0, two coincident
/// overdamped roots): past this condition number there's no modal expansion (`MAX_EIGVEC_CONDITION`).
pub const MAX_EIGVEC_CONDITION: f64 = 1e6;

/// H(ω) at each frequency: `[frequency][j][k]`.
pub type Frf = Vec<Vec<Vec<c64>>>;

/// One mode's contribution to H(ω) (`ModalTerm`).
#[derive(Clone, Debug, PartialEq)]
pub struct ModalTerm {
    pub label: String,                // "Mode 2", "λ5, λ6" or "Real root λ = -3.1"
    pub mode: Option<usize>,          // the 1-based undamped mode it belongs to, if any
    pub fn_hz: f64,                   // undamped natural frequency; 0 for a non-oscillatory root
    pub zeta: f64,                    // exact or modal, as the expansion; NaN if none
    pub residues: Vec<Vec<Vec<c64>>>, // one n × n residue a pole, or φφᵀ for a real mode
    pub poles: Vec<c64>,              // the state-space eigenvalues; empty for a classical real mode
    pub stiffness: f64,               // classical only: ω_r²
    pub damping: f64,                 // classical only: c_r
}

impl ModalTerm {
    /// This term's H(ω), `[frequency][j][k]`.
    pub fn evaluate(&self, freqs_hz: &[f64]) -> Frf {
        let n = self.residues[0].len();
        freqs_hz
            .iter()
            .map(|&hz| {
                let w = TWO_PI * hz;
                let weights: Vec<c64> = if self.poles.is_empty() {
                    vec![c64::new(1.0, 0.0) / c64::new(self.stiffness - w * w, w * self.damping)]
                } else {
                    self.poles
                        .iter()
                        .map(|p| c64::new(1.0, 0.0) / (c64::new(0.0, w) - p))
                        .collect()
                };
                (0..n)
                    .map(|j| {
                        (0..n)
                            .map(|k| weights.iter().zip(&self.residues).map(|(wt, r)| wt * r[j][k]).sum())
                            .collect()
                    })
                    .collect()
            })
            .collect()
    }
}

/// H(ω) = (K − ω²M + iωC)⁻¹ at each frequency (`frf_matrix`).
pub fn frf_matrix(system: &ChainSystem, freqs_hz: &[f64]) -> Frf {
    let n = system.n();
    let (m, c, k) = system.matrices();
    let columns: Vec<Vec<Vec<c64>>> = (0..n)
        .map(|col| {
            let f: Vec<c64> = (0..n)
                .map(|i| c64::new(if i == col { 1.0 } else { 0.0 }, 0.0))
                .collect();
            receptance(&m, &c, &k, freqs_hz, &f)
        })
        .collect();
    (0..freqs_hz.len())
        .map(|fi| {
            (0..n)
                .map(|j| (0..n).map(|col| columns[col][fi][j]).collect())
                .collect()
        })
        .collect()
}

/// H(ω) split into one term per mode, lowest first (`modal_frf_terms`): `exact`, the state-space expansion (an
/// error if an eigenvalue is defective, so none exists); else the classical real-mode one.
pub fn modal_frf_terms(system: &ChainSystem, result: &ModalResult, exact: bool) -> Result<Vec<ModalTerm>> {
    if exact {
        exact_terms(system, result)
    } else {
        Ok(classical_terms(system, result))
    }
}

fn classical_terms(system: &ChainSystem, result: &ModalResult) -> Vec<ModalTerm> {
    let (_, c, _) = system.matrices();
    let n = system.n();
    result
        .modes
        .iter()
        .map(|m| {
            let phi = &m.shape_mass_normalized;
            let cr: f64 = (0..n)
                .map(|i| phi[i] * (0..n).map(|j| c.at(i, j) * phi[j]).sum::<f64>())
                .sum();
            let outer = (0..n)
                .map(|i| (0..n).map(|j| c64::new(phi[i] * phi[j], 0.0)).collect())
                .collect();
            ModalTerm {
                label: format!("Mode {}", m.index),
                mode: Some(m.index),
                fn_hz: m.fn_hz(),
                zeta: m.zeta_modal,
                residues: vec![outer],
                poles: Vec::new(),
                stiffness: m.omega_n * m.omega_n,
                damping: cr,
            }
        })
        .collect()
}

fn exact_terms(system: &ChainSystem, result: &ModalResult) -> Result<Vec<ModalTerm>> {
    let n = system.n();
    let cms = &result.complex_modes;
    let size = 2 * n;
    let v = FMat::<c64>::from_fn(size, size, |i, j| cms[j].state_vector[i]);
    let s = v.singular_values().map_err(|e| format!("V's singular values: {e:?}"))?;
    let (big, small) = s
        .iter()
        .fold((0.0f64, f64::INFINITY), |(b, l), x| (b.max(*x), l.min(*x)));
    let cond = big / small;
    if cond.is_nan() || cond > MAX_EIGVEC_CONDITION {
        return Err("a repeated (defective) eigenvalue has no modal expansion".into());
    }
    let vinv = v.partial_piv_lu().solve(FMat::<c64>::identity(size, size));
    let masses = system.masses();
    // the residue of pole r: (the displacement part of v_r) × (row r of V⁻¹B), B = [0; M⁻¹]
    let residue = |r: usize| -> Vec<Vec<c64>> {
        (0..n)
            .map(|j| (0..n).map(|k| v[(j, r)] * vinv[(r, n + k)] / masses[k]).collect())
            .collect()
    };
    let mut terms = Vec::new();
    for (r, cm) in cms.iter().enumerate() {
        if cm.is_oscillatory() && cm.eigenvalue.im < 0.0 {
            continue; // added together with its partner
        }
        let idx: Vec<usize> = match cm.conjugate {
            None => vec![r],
            Some(c) => vec![r, c - 1],
        };
        let mode = result
            .modes
            .iter()
            .find(|m| m.damped.as_ref().is_some_and(|d| d.index == cm.index));
        let (label, number, fn_hz) = if let Some(m) = mode {
            (format!("Mode {}", m.index), Some(m.index), cm.fn_hz())
        } else if let Some(c) = cm.conjugate {
            (format!("λ{}, λ{}", cm.index, c), None, cm.fn_hz())
        } else {
            (format!("Real root λ = {}", g3(cm.eigenvalue.re)), None, 0.0)
        };
        terms.push(ModalTerm {
            label,
            mode: number,
            fn_hz,
            zeta: if cm.is_oscillatory() { cm.zeta() } else { f64::NAN },
            residues: idx.iter().map(|&i| residue(i)).collect(),
            poles: idx.iter().map(|&i| cms[i].eigenvalue).collect(),
            stiffness: 0.0,
            damping: 0.0,
        });
    }
    // the modes in order, then the non-oscillatory roots, slowest first (a stable sort, as Python's)
    let slowest = |t: &ModalTerm| t.poles.iter().map(|p| p.re).fold(f64::NEG_INFINITY, f64::max);
    terms.sort_by(|a, b| {
        (a.mode.is_none(), a.mode.unwrap_or(0))
            .cmp(&(b.mode.is_none(), b.mode.unwrap_or(0)))
            .then((-slowest(a)).total_cmp(&-slowest(b)))
    });
    Ok(terms)
}

/// Python's `f"{x:.3g}"`: 3 significant digits, trailing zeros dropped, e-notation outside [10⁻⁴, 10³).
pub fn g3(x: f64) -> String {
    if x == 0.0 {
        return "0".into();
    }
    if !x.is_finite() {
        return if x.is_nan() {
            "nan".into()
        } else if x > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        };
    }
    let sci = format!("{x:.2e}"); // rounds to 3 significant digits: "-3.10e0"
    let (mantissa, exp) = sci.split_once('e').expect("{:e} has an e");
    let exp: i32 = exp.parse().expect("an exponent");
    let trim = |s: String| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    };
    if !(-4..3).contains(&exp) {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(mantissa.to_string()), exp.abs())
    } else {
        let decimals = (2 - exp).max(0) as usize;
        trim(format!("{x:.decimals$}"))
    }
}

#[cfg(test)]
mod tests {
    use super::g3;

    #[test]
    fn g3_is_pythons() {
        for (x, want) in [
            (-3.1, "-3.1"),
            (-396.97, "-397"),
            (-2470.0, "-2.47e+03"),
            (-0.000123456, "-0.000123"),
            (-0.0000123, "-1.23e-05"),
            (999.6, "1e+03"),
            (12.0, "12"),
            (0.5, "0.5"),
        ] {
            assert_eq!(g3(x), want, "{x}");
        }
    }
}
