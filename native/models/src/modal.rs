//! Modal analysis of the chain: `core/modal.py`, which this mirrors (its docstring has the theory), with
//! `core/energy.py`'s `modal_energies`.
//!
//! - The undamped modes (`normal_modes`): K φ = ω² M φ, Φ mass-normalized, each column's sign fixed (`fix_signs`) so
//!   every machine's eigensolver gives the same shapes; from M's Cholesky factor and faer's symmetric eigensolver.
//! - The exact damped modes (`ModalResult::complex_modes`): all 2N eigenpairs of the state matrix, a conjugate pair
//!   adjacent (Im > 0 first), each scaled so its largest displacement entry is 1 + 0i, ordered by |λ|; each undamped
//!   mode matched to the pole whose shape it most resembles (MAC).
//! - The modal coordinates (`modal_coordinate_map`), friction's decay per cycle and equivalent ζ, and the
//!   receptance, FRF and transmissibility (NaN where Z is singular).
//!
//! A rigid-body mode's ω² is round-off either side of 0: under `RIGID_TOL` of the largest, it is 0 (and its ζ NaN).

use faer::linalg::solvers::Solve;
use faer::{Mat as FMat, Side, c64};
use vib_kernels::linalg::Mat;

use crate::Result;
use crate::chain::ChainSystem;
use crate::oscillator::TWO_PI;

pub const RIGID_TOL: f64 = 1e-12; // an ω² below this times the largest is a rigid-body mode's
pub const COUPLING_TOL: f64 = 1e-12; // entries of ΦᵀCΦ below this times its largest are round-off, not coupling
pub const SIGN_TIE: f64 = 1e-9; // entries within this fraction of a shape's largest count as tied for it
pub const PROPORTIONAL: f64 = 1e-6; // a coupling under this is proportional damping

/// One eigenpair (λ, ψ) of the 2N × 2N state matrix (`modal.ComplexMode`).
#[derive(Clone, Debug, PartialEq)]
pub struct ComplexMode {
    pub index: usize, // 1-based among all 2N
    pub eigenvalue: c64,
    pub shape: Vec<c64>,          // ψ, the displacement part, largest entry 1 + 0i
    pub state_vector: Vec<c64>,   // [ψ, λψ]
    pub conjugate: Option<usize>, // the partner's index; None for a real eigenvalue
}

impl ComplexMode {
    pub fn is_oscillatory(&self) -> bool {
        self.conjugate.is_some()
    }

    /// rad/s, |λ|.
    pub fn omega_n(&self) -> f64 {
        self.eigenvalue.norm()
    }

    /// −Re λ / |λ|.
    pub fn zeta(&self) -> f64 {
        let wn = self.omega_n();
        if wn > 0.0 { -self.eigenvalue.re / wn } else { f64::NAN }
    }

    /// rad/s, |Im λ|.
    pub fn omega_d(&self) -> f64 {
        self.eigenvalue.im.abs()
    }

    pub fn fn_hz(&self) -> f64 {
        self.omega_n() / TWO_PI
    }

    pub fn fd_hz(&self) -> f64 {
        self.omega_d() / TWO_PI
    }
}

/// Undamped normal mode r with its matching damped pole, if one (`modal.Mode`).
#[derive(Clone, Debug, PartialEq)]
pub struct Mode {
    pub index: usize,                    // 1-based
    pub omega_n: f64,                    // rad/s
    pub shape: Vec<f64>,                 // largest |entry| +1
    pub shape_mass_normalized: Vec<f64>, // φᵀMφ = 1
    pub zeta_modal: f64,                 // φᵀCφ / 2ω; NaN for a rigid-body mode
    pub damped: Option<ComplexMode>,     // the matched pole with Im > 0; None if overdamped
}

impl Mode {
    pub fn fn_hz(&self) -> f64 {
        self.omega_n / TWO_PI
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModalResult {
    pub modes: Vec<Mode>,
    pub complex_modes: Vec<ComplexMode>, // all 2N, ordered by |λ|
    pub coupling: f64,                   // the largest normalized off-diagonal of ΦᵀCΦ; 0: proportional
}

impl ModalResult {
    /// The real eigenvalues (1/s) of motion that doesn't swing, slowest first.
    pub fn overdamped_roots(&self) -> Vec<f64> {
        let mut r: Vec<f64> = self
            .complex_modes
            .iter()
            .filter(|m| !m.is_oscillatory())
            .map(|m| m.eigenvalue.re)
            .collect();
        r.sort_by(|a, b| b.total_cmp(a));
        r
    }

    pub fn is_proportional(&self) -> bool {
        self.coupling < PROPORTIONAL
    }

    /// Φ, mass-normalized, a column a mode.
    pub fn phi(&self) -> Mat {
        let n = self.modes.len();
        let mut p = Mat::zeros(n, n);
        for (r, m) in self.modes.iter().enumerate() {
            for (i, &x) in m.shape_mass_normalized.iter().enumerate() {
                p.set(i, r, x);
            }
        }
        p
    }
}

/// Each column of Φ with its sign fixed (`modal.fix_signs`): its largest entry positive (the first of several tied);
/// with `reference` (a value a column), that positive where it isn't ~0; with `first_moving`, its first entry that
/// moves.
pub fn fix_signs(phi: &Mat, reference: Option<&[f64]>, first_moving: bool) -> Mat {
    let (rows, cols) = (phi.rows, phi.cols);
    let mut out = phi.clone();
    for c in 0..cols {
        let size = (0..rows).fold(0.0f64, |m, i| m.max(phi.at(i, c).abs()));
        let pick = (0..rows)
            .position(|i| {
                let a = phi.at(i, c).abs();
                if first_moving {
                    a > SIGN_TIE * size
                } else {
                    a >= (1.0 - SIGN_TIE) * size
                }
            })
            .unwrap_or(0);
        let mut r = phi.at(pick, c);
        if let Some(reference) = reference
            && reference[c].abs() > 1e-12
        {
            r = reference[c];
        }
        if r < 0.0 {
            for i in 0..rows {
                out.set(i, c, -phi.at(i, c));
            }
        }
    }
    out
}

fn to_faer(a: &Mat) -> FMat<f64> {
    FMat::from_fn(a.rows, a.cols, |i, j| a.at(i, j))
}

/// The lower Cholesky factor of a symmetric positive-definite matrix.
fn cholesky(a: &Mat) -> Result<Mat> {
    let n = a.rows;
    let mut l = Mat::zeros(n, n);
    for j in 0..n {
        let mut d = a.at(j, j);
        for k in 0..j {
            d -= l.at(j, k) * l.at(j, k);
        }
        if d <= 0.0 {
            return Err("M must be positive definite".into());
        }
        let d = d.sqrt();
        l.set(j, j, d);
        for i in j + 1..n {
            let mut s = a.at(i, j);
            for k in 0..j {
                s -= l.at(i, k) * l.at(j, k);
            }
            l.set(i, j, s / d);
        }
    }
    Ok(l)
}

/// L⁻¹ B for lower-triangular L.
fn forward(l: &Mat, b: &Mat) -> Mat {
    let mut x = b.clone();
    for c in 0..b.cols {
        for i in 0..l.rows {
            let mut s = x.at(i, c);
            for k in 0..i {
                s -= l.at(i, k) * x.at(k, c);
            }
            x.set(i, c, s / l.at(i, i));
        }
    }
    x
}

/// L⁻ᵀ B for lower-triangular L.
fn backward_t(l: &Mat, b: &Mat) -> Mat {
    let n = l.rows;
    let mut x = b.clone();
    for c in 0..b.cols {
        for i in (0..n).rev() {
            let mut s = x.at(i, c);
            for k in i + 1..n {
                s -= l.at(k, i) * x.at(k, c);
            }
            x.set(i, c, s / l.at(i, i));
        }
    }
    x
}

fn transpose(a: &Mat) -> Mat {
    let mut t = Mat::zeros(a.cols, a.rows);
    for i in 0..a.rows {
        for j in 0..a.cols {
            t.set(j, i, a.at(i, j));
        }
    }
    t
}

/// (ω², Φ): the undamped modes of K and M, ascending, Φ mass-normalized, each column's sign fixed (`fix_signs`;
/// `reference`, a vector, is projected on each shape through M: Φᵀ M r) (`modal.normal_modes`, M positive
/// definite).
pub fn normal_modes(k: &Mat, m: &Mat, reference: Option<&[f64]>, first_moving: bool) -> Result<(Vec<f64>, Mat)> {
    let n = k.rows;
    let l = cholesky(m)?;
    // A = L⁻¹ K L⁻ᵀ, symmetric: its eigenvectors Y give Φ = L⁻ᵀ Y, M-orthonormal
    let a = transpose(&forward(&l, &transpose(&forward(&l, k))));
    let sym = FMat::from_fn(n, n, |i, j| 0.5 * (a.at(i, j) + a.at(j, i)));
    let evd = sym
        .self_adjoint_eigen(Side::Lower)
        .map_err(|e| format!("the modes' eigenvalues: {e:?}"))?;
    let w2: Vec<f64> = (0..n).map(|i| evd.S()[i]).collect();
    let y = Mat::from_rows(n, n, (0..n * n).map(|idx| evd.U()[(idx / n, idx % n)]).collect());
    let phi = backward_t(&l, &y);
    let projected = reference.map(|r| {
        let mr: Vec<f64> = (0..n).map(|i| (0..n).map(|j| m.at(i, j) * r[j]).sum()).collect();
        (0..n)
            .map(|c| (0..n).map(|i| phi.at(i, c) * mr[i]).sum())
            .collect::<Vec<f64>>()
    });
    Ok((w2, fix_signs(&phi, projected.as_deref(), first_moving)))
}

/// δ = 2πζ/√(1 − ζ²), ζ held within ±0.999999 (`modal.log_decrement`).
pub fn log_decrement(zeta: f64) -> f64 {
    let z = zeta.clamp(-0.999999, 0.999999);
    TWO_PI * z / (1.0 - z * z).sqrt()
}

/// The modal assurance criterion of two shapes: |aᴴb|² / (aᴴa bᴴb), 0 if either is 0 (`modal.mac`).
pub fn mac(a: &[c64], b: &[c64]) -> f64 {
    let num = a.iter().zip(b).map(|(x, y)| x.conj() * y).sum::<c64>().norm_sqr();
    let den = a.iter().map(|x| x.norm_sqr()).sum::<f64>() * b.iter().map(|y| y.norm_sqr()).sum::<f64>();
    if den > 0.0 { num / den } else { 0.0 }
}

/// A real shape as complex, for `mac`.
pub fn complexified(a: &[f64]) -> Vec<c64> {
    a.iter().map(|&x| c64::new(x, 0.0)).collect()
}

/// The index of the largest |v|, the first of several within `SIGN_TIE` of it (`modal.largest`).
fn largest(v: &[c64]) -> usize {
    let top = v.iter().fold(0.0f64, |m, x| m.max(x.norm()));
    v.iter().position(|x| x.norm() >= (1.0 - SIGN_TIE) * top).unwrap_or(0)
}

/// All 2N eigenpairs of A, each conjugate pair adjacent (Im > 0 first), ordered by |λ| (`modal._state_space_modes`).
pub fn state_space_modes(system: &ChainSystem) -> Result<Vec<ComplexMode>> {
    let (a, _) = system.state_space();
    let n = system.n();
    let size = 2 * n;
    let e = to_faer(&a)
        .eigen()
        .map_err(|e| format!("the state matrix's eigenvalues: {e:?}"))?;
    let lam: Vec<c64> = (0..size).map(|i| e.S()[i]).collect();
    let vec_of = |i: usize| -> Vec<c64> { (0..size).map(|r| e.U()[(r, i)]).collect() };
    // a defective eigenvalue (a free chain's λ = 0) splits into ± ~√ε i: "real" needs a loose tolerance
    let tol = 1e-6 * lam.iter().fold(1.0f64, |m, l| m.max(l.norm()));
    let mut groups: Vec<(c64, Vec<c64>, bool)> = Vec::new();
    for (i, l) in lam.iter().enumerate() {
        if l.im > tol {
            groups.push((*l, vec_of(i), true));
        }
    }
    for (i, l) in lam.iter().enumerate() {
        if l.im.abs() <= tol {
            // scaled by its largest displacement entry first: an eigensolver may hand back a real vector turned
            let v = vec_of(i);
            let s = v[largest(&v[..n])];
            // a rigid-body root is round-off either side of 0: it is 0
            let root = if l.re.abs() <= tol { 0.0 } else { l.re };
            groups.push((
                c64::new(root, 0.0),
                v.iter().map(|x| c64::new((x / s).re, 0.0)).collect(),
                false,
            ));
        }
    }
    groups.sort_by(|a, b| a.0.norm().total_cmp(&b.0.norm()));
    let mut out = Vec::with_capacity(size);
    for (li, v, oscillatory) in groups {
        let s = v[largest(&v[..n])];
        let v: Vec<c64> = v.iter().map(|x| x / s).collect();
        let k = out.len() + 1;
        if oscillatory {
            out.push(ComplexMode {
                index: k,
                eigenvalue: li,
                shape: v[..n].to_vec(),
                state_vector: v.clone(),
                conjugate: Some(k + 1),
            });
            let vc: Vec<c64> = v.iter().map(|x| x.conj()).collect();
            out.push(ComplexMode {
                index: k + 1,
                eigenvalue: li.conj(),
                shape: vc[..n].to_vec(),
                state_vector: vc,
                conjugate: Some(k),
            });
        } else {
            out.push(ComplexMode {
                index: k,
                eigenvalue: li,
                shape: v[..n].to_vec(),
                state_vector: v,
                conjugate: None,
            });
        }
    }
    Ok(out)
}

/// The index of the largest |v|, the first of several within `SIGN_TIE` of it (`modal.largest`).
pub fn largest_real(v: &[f64]) -> usize {
    let top = v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    v.iter().position(|x| x.abs() >= (1.0 - SIGN_TIE) * top).unwrap_or(0)
}

fn normalize_real(v: &[f64]) -> Vec<f64> {
    let top = v[largest_real(v)];
    v.iter().map(|x| x / top).collect()
}

/// The chain's undamped and exact damped modes, matched, and how far the damping is from proportional
/// (`modal.modal_analysis`).
pub fn modal_analysis(system: &ChainSystem) -> Result<ModalResult> {
    let (m, c, k) = system.matrices();
    let n = system.n();
    let (w2, phi) = normal_modes(&k, &m, None, false)?;
    let top = w2.iter().fold(0.0f64, |a, w| a.max(w.abs()));
    let omegas: Vec<f64> = w2
        .iter()
        .map(|&w| if w <= RIGID_TOL * top { 0.0 } else { w.max(0.0).sqrt() })
        .collect();
    let cm = transpose(&phi).matmul(&c).matmul(&phi);
    let largest_c = (0..n * n).fold(0.0f64, |a, idx| a.max(cm.at(idx / n, idx % n).abs()));
    let tol = COUPLING_TOL * largest_c;
    let diag: Vec<f64> = (0..n)
        .map(|r| if cm.at(r, r) > tol { cm.at(r, r) } else { 0.0 })
        .collect();
    let mut coupling = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let off = cm.at(i, j).abs();
            let d = (diag[i] * diag[j]).sqrt();
            if off > tol && d > 0.0 {
                coupling = coupling.max(off / d);
            }
        }
    }

    let complex_modes = state_space_modes(system)?;
    let col = |r: usize| -> Vec<f64> { (0..n).map(|i| phi.at(i, r)).collect() };
    let mut matched: Vec<Option<ComplexMode>> = vec![None; n];
    let mut unmatched: Vec<usize> = (0..n).collect();
    for pole in complex_modes
        .iter()
        .filter(|p| p.is_oscillatory() && p.eigenvalue.im > 0.0)
    {
        if unmatched.is_empty() {
            break;
        }
        let score = |r: usize| mac(&complexified(&col(r)), &pole.shape) - 1e-3 * r as f64;
        let mut best = unmatched[0];
        for &r in &unmatched[1..] {
            if score(r) > score(best) {
                best = r;
            }
        }
        matched[best] = Some(pole.clone());
        unmatched.retain(|&r| r != best);
    }
    let modes = (0..n)
        .map(|r| {
            let p = col(r);
            let wn = omegas[r];
            Mode {
                index: r + 1,
                omega_n: wn,
                shape: normalize_real(&p),
                shape_mass_normalized: p,
                zeta_modal: if wn > 1e-9 { cm.at(r, r) / (2.0 * wn) } else { f64::NAN },
                damped: matched[r].take(),
            }
        })
        .collect();
    Ok(ModalResult {
        modes,
        complex_modes,
        coupling,
    })
}

/// P (2N × m), mapping a state row z = [x, v] to modal coordinates y = z P, each in meters at the mass its mode
/// moves most (`modal.modal_coordinate_map`): the classical (N columns) or the complex (a column a pair or real
/// root, through V⁺, the pseudo-inverse: a free chain's V is singular).
pub fn modal_coordinate_map(system: &ChainSystem, result: &ModalResult, complex_modes: bool) -> Mat {
    let n = system.n();
    if !complex_modes {
        let masses = system.masses();
        let mut p = Mat::zeros(2 * n, n);
        for (r, mode) in result.modes.iter().enumerate() {
            let phi = &mode.shape_mass_normalized;
            let best = largest_real(phi);
            for i in 0..n {
                p.set(i, r, masses[i] * phi[i] * phi[best]);
            }
        }
        return p;
    }
    let size = 2 * n;
    let v = FMat::<c64>::from_fn(size, size, |i, j| result.complex_modes[j].state_vector[i]);
    let pinv = match v.svd() {
        Ok(svd) => svd.pseudoinverse(),
        Err(_) => FMat::<c64>::zeros(size, size),
    };
    let mut cols: Vec<Vec<f64>> = Vec::new();
    for m in &result.complex_modes {
        let row = |s: f64| -> Vec<f64> { (0..size).map(|j| s * pinv[(m.index - 1, j)].re).collect() };
        match m.conjugate {
            None => cols.push(row(1.0)),
            Some(c) if c > m.index => cols.push(row(2.0)),
            _ => {}
        }
    }
    let mut p = Mat::zeros(size, cols.len());
    for (j, c) in cols.iter().enumerate() {
        for (i, &x) in c.iter().enumerate() {
            p.set(i, j, x);
        }
    }
    p
}

/// The amplitude each undamped mode loses a cycle to Coulomb friction (m): 4 Σ Fᵢ|ψᵢ| / (ω² ψᵀMψ); NaN for a
/// rigid-body mode (`modal.friction_decay`).
pub fn friction_decay(system: &ChainSystem, result: &ModalResult) -> Vec<f64> {
    let (f, masses) = (system.friction(), system.masses());
    result
        .modes
        .iter()
        .map(|mode| {
            if mode.omega_n <= 1e-9 {
                return f64::NAN;
            }
            let psi = &mode.shape;
            let slide: f64 = f.iter().zip(psi).map(|(fi, p)| fi * p.abs()).sum();
            let mass: f64 = masses.iter().zip(psi).map(|(m, p)| m * p * p).sum();
            4.0 * slide / (mode.omega_n * mode.omega_n * mass)
        })
        .collect()
}

/// Friction's equivalent viscous ζ for each mode at `amplitude` (m): its decay a cycle over 2πA
/// (`modal.friction_zeta`).
pub fn friction_zeta(system: &ChainSystem, result: &ModalResult, amplitude: f64) -> Vec<f64> {
    friction_decay(system, result)
        .into_iter()
        .map(|d| d / (TWO_PI * amplitude))
        .collect()
}

/// (K − ω²M + iωC)⁻¹ f at each frequency (Hz): a row a frequency, NaN where Z is singular (`modal.receptance`
/// with a load).
pub fn receptance(m: &Mat, c: &Mat, k: &Mat, freqs_hz: &[f64], f: &[c64]) -> Vec<Vec<c64>> {
    let n = m.rows;
    freqs_hz
        .iter()
        .map(|&hz| {
            let w = TWO_PI * hz;
            let z = FMat::<c64>::from_fn(n, n, |i, j| c64::new(k.at(i, j) - w * w * m.at(i, j), w * c.at(i, j)));
            solve_or_nan(&z, f)
        })
        .collect()
}

/// Z⁻¹ f, all NaN if Z is singular.
pub fn solve_or_nan(z: &FMat<c64>, f: &[c64]) -> Vec<c64> {
    let n = f.len();
    let rhs = FMat::<c64>::from_fn(n, 1, |i, _| f[i]);
    let lu = z.partial_piv_lu();
    let x = lu.solve(&rhs);
    let out: Vec<c64> = (0..n).map(|i| x[(i, 0)]).collect();
    if out.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
        out
    } else {
        vec![c64::new(f64::NAN, f64::NAN); n]
    }
}

/// The receptance X/F for a force at `input_dof` (`modal.frf`).
pub fn frf(system: &ChainSystem, freqs_hz: &[f64], input_dof: usize) -> Vec<Vec<c64>> {
    let (m, c, k) = system.matrices();
    let mut e = vec![c64::new(0.0, 0.0); system.n()];
    e[input_dof] = c64::new(1.0, 0.0);
    receptance(&m, &c, &k, freqs_hz, &e)
}

/// Xᵢ / X_g for a harmonic ground motion: receptance column 1 times spring and damper 1's (k₁ + iωc₁)
/// (`modal.transmissibility`).
pub fn transmissibility(system: &ChainSystem, freqs_hz: &[f64]) -> Vec<Vec<c64>> {
    let (k1, c1) = (system.stiffness()[0], system.damping()[0]);
    frf(system, freqs_hz, 0)
        .into_iter()
        .zip(freqs_hz)
        .map(|(row, &hz)| {
            let s = c64::new(k1, TWO_PI * hz * c1);
            row.into_iter().map(|x| x * s).collect()
        })
        .collect()
}

/// Each undamped mode's energy ½(q̇ᵣ² + ωᵣ²qᵣ²) (J), summing to the stored energy (`energy.modal_energies`).
pub fn modal_energies(system: &ChainSystem, result: &ModalResult, x: &[f64], v: &[f64]) -> Vec<f64> {
    let masses = system.masses();
    result
        .modes
        .iter()
        .map(|mode| {
            let phi = &mode.shape_mass_normalized;
            let q: f64 = (0..x.len()).map(|i| x[i] * masses[i] * phi[i]).sum();
            let qd: f64 = (0..v.len()).map(|i| v[i] * masses[i] * phi[i]).sum();
            0.5 * (qd * qd + (mode.omega_n * q).powi(2))
        })
        .collect()
}
