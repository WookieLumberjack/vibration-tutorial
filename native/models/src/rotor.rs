//! A rotor turning on isotropic supports, in coordinates turning with its shaft: `core/rotor_modes.py`'s
//! `rotating_state_matrix`, `core/rotor_stability.py`'s `growth_rate` (on that path) and its onset.
//!
//! Turning with the shaft, an asymmetric shaft's rotor is time-invariant:
//!
//!   M r'' + (C + ΩG + 2ΩMJ) r' + (K + ΩH - Ω²M + ΩCJ + Ω²GJ) r = 0,
//!
//! K the stiffness at shaft angle 0 (its deviatoric part held there), H the internal damping's (K + ΩH), and J
//! turning each plane pair, J [x; y] = [-y; x]. Its state matrix A_r(Ω) is [0 I; -M⁻¹K_r -M⁻¹C_r]. The growth rate
//! max Re λ doesn't depend on the frame, so no modes need sorting. This holds while C and K don't change with the
//! speed (no oil film): the Python's `RotorSystem` decides that.

use faer::linalg::solvers::Solve;
use faer::{Mat, Scale};

use crate::Result;

/// A damping ratio below this is growing, not round-off (`core/rotor_stability.py`'s `UNSTABLE`).
pub const UNSTABLE: f64 = -1e-9;

/// The rotor's matrices (n × n): M, C, K (at shaft angle 0), H and G, and J.
pub struct RotatingFrame {
    m: Mat<f64>,
    c: Mat<f64>,
    k: Mat<f64>,
    h: Mat<f64>,
    g: Mat<f64>,
    j: Mat<f64>,
}

/// Where a mode's growth first turns positive below a top speed, and where it stops (rad/s; `end` infinite if
/// it's unstable to the top).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Onset {
    pub omega: f64,
    pub end: f64,
}

impl RotatingFrame {
    pub fn new(m: Mat<f64>, c: Mat<f64>, k: Mat<f64>, h: Mat<f64>, g: Mat<f64>, j: Mat<f64>) -> Result<Self> {
        let n = m.nrows();
        for (name, a) in [("M", &m), ("C", &c), ("K", &k), ("H", &h), ("G", &g), ("J", &j)] {
            if a.nrows() != n || a.ncols() != n {
                return Err(format!("{name} is {}×{}, not {n}×{n}", a.nrows(), a.ncols()));
            }
        }
        Ok(Self { m, c, k, h, g, j })
    }

    pub fn n_dof(&self) -> usize {
        self.m.nrows()
    }

    /// A_r(Ω) (2n × 2n), as `rotating_state_matrix`.
    pub fn state_matrix(&self, omega: f64) -> Mat<f64> {
        let n = self.n_dof();
        let w = Scale(omega);
        let w2 = Scale(omega * omega);
        let kr = &self.k + w * &self.h - w2 * &self.m + w * (&self.c * &self.j) + w2 * (&self.g * &self.j);
        let cr = &self.c + w * &self.g + Scale(2.0 * omega) * (&self.m * &self.j);
        let lu = self.m.partial_piv_lu();
        let a21 = lu.solve(&kr);
        let a22 = lu.solve(&cr);
        Mat::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
            (true, true) => 0.0,
            (true, false) => f64::from(u8::from(j - n == i)),
            (false, true) => -a21[(i - n, j)],
            (false, false) => -a22[(i - n, j - n)],
        })
    }

    fn eigenvalues(&self, omega: f64) -> Result<Vec<faer::c64>> {
        self.state_matrix(omega)
            .eigenvalues()
            .map_err(|e| format!("the eigenvalues at Ω = {omega} rad/s: {e:?}"))
    }

    /// The fastest growth (or slowest decay) rate max Re λ of any mode at speed Ω (1/s), as `growth_rate`.
    pub fn growth_rate(&self, omega: f64) -> Result<f64> {
        Ok(self
            .eigenvalues(omega)?
            .iter()
            .map(|l| l.re)
            .fold(f64::NEG_INFINITY, f64::max))
    }

    /// Whether a mode grows at speed Ω: its damping ratio -Re λ / |λ| below `UNSTABLE`, as the Python's onset
    /// asks (round-off on an undamped mode isn't growth).
    pub fn unstable(&self, omega: f64) -> Result<bool> {
        Ok(self.eigenvalues(omega)?.iter().any(|l| -l.re < UNSTABLE * l.norm()))
    }

    /// The lowest speed in 0..omega_max where a mode grows (`unstable`), swept on `n_speeds` speeds and bisected
    /// to 1e-3 rad/s, and where none does again, as `stability_onset`.
    pub fn onset(&self, omega_max: f64, n_speeds: usize) -> Result<Option<Onset>> {
        let unstable = |w: f64| self.unstable(w);
        let speeds: Vec<f64> = (0..n_speeds)
            .map(|i| omega_max * i as f64 / (n_speeds - 1) as f64)
            .collect();
        let start = if unstable(0.0)? {
            0.0
        } else {
            let mut hit = None;
            for (i, &w) in speeds.iter().enumerate().skip(1) {
                if unstable(w)? {
                    hit = Some(i);
                    break;
                }
            }
            let Some(i) = hit else { return Ok(None) };
            bisect(&unstable, speeds[i - 1], speeds[i])?
        };
        let mut end = f64::INFINITY;
        for (i, &w) in speeds.iter().enumerate().skip(1) {
            if w > start && !unstable(w)? {
                end = bisect(&|w| unstable(w).map(|u| !u), speeds[i - 1].max(start), w)?;
                break;
            }
        }
        Ok(Some(Onset { omega: start, end }))
    }
}

/// The speed (to 1e-3 rad/s) in [lo, hi] where `changed` turns true: false at lo, true at hi.
fn bisect(changed: &dyn Fn(f64) -> Result<bool>, mut lo: f64, mut hi: f64) -> Result<f64> {
    while hi - lo > 1e-3 {
        let mid = 0.5 * (lo + hi);
        if changed(mid)? {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One mass on springs k in x and y, no damping: modes at ±√(k/m) turning with the frame, shifted by Ω.
    #[test]
    fn a_round_undamped_rotor_neither_grows_nor_decays() {
        let m = Mat::<f64>::identity(2, 2);
        let k = Scale(4.0) * Mat::<f64>::identity(2, 2);
        let zero = Mat::<f64>::zeros(2, 2);
        let j = faer::mat![[0.0, -1.0], [1.0, 0.0]];
        let r = RotatingFrame::new(m, zero.clone(), k, zero.clone(), zero, j).unwrap();
        for omega in [0.0, 1.0, 3.0] {
            assert!(r.growth_rate(omega).unwrap().abs() < 1e-9, "Ω = {omega}");
        }
        assert_eq!(r.onset(5.0, 11).unwrap(), None);
    }

    #[test]
    fn a_matrix_of_the_wrong_shape_is_an_error() {
        let two = Mat::<f64>::identity(2, 2);
        let three = Mat::<f64>::identity(3, 3);
        let err = RotatingFrame::new(two.clone(), two.clone(), two.clone(), two.clone(), three, two).err();
        assert_eq!(err.as_deref(), Some("G is 3×3, not 2×2"));
    }
}
