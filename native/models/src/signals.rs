//! A sine's phasor fitted by least squares: `core/signals.py`'s `phasor`, which this mirrors. Every stepped sine
//! and dwell is measured so (the recorder's).

use faer::c64;

use crate::oscillator::TWO_PI;

/// The sine in `y` at `freq_hz` as a phasor c (y ≈ Re(c e^(iωt)) + a constant), fitted by least squares, and the
/// rms of what's left: (c, rest). A fit, not a Fourier sum, so the samples needn't make whole turns.
pub fn phasor(t: &[f64], y: &[f64], freq_hz: f64) -> (c64, f64) {
    let w = TWO_PI * freq_hz;
    let basis = |t: f64| [(w * t).cos(), (w * t).sin(), 1.0];
    // The normal equations, BᵀB a = Bᵀy, solved by Gaussian elimination with partial pivoting.
    let mut m = [[0.0; 4]; 3];
    for (&ti, &yi) in t.iter().zip(y) {
        let b = basis(ti);
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += b[i] * b[j];
            }
            m[i][3] += b[i] * yi;
        }
    }
    let coef = solve3(m);
    let rest = if t.is_empty() {
        0.0
    } else {
        let sq: f64 = t
            .iter()
            .zip(y)
            .map(|(&ti, &yi)| {
                let b = basis(ti);
                let r = yi - (coef[0] * b[0] + coef[1] * b[1] + coef[2] * b[2]);
                r * r
            })
            .sum();
        (sq / t.len() as f64).sqrt()
    };
    (c64::new(coef[0], -coef[1]), rest)
}

/// [A | b] → x, for a 3 × 3 system (a singular one gives the least-norm-ish zeros lstsq would for a dead column).
fn solve3(mut m: [[f64; 4]; 3]) -> [f64; 3] {
    let scale = m
        .iter()
        .flat_map(|r| r[..3].iter())
        .fold(0.0_f64, |a, v| a.max(v.abs()));
    for c in 0..3 {
        let p = (c..3)
            .max_by(|&a, &b| m[a][c].abs().total_cmp(&m[b][c].abs()))
            .expect("rows");
        m.swap(c, p);
        if m[c][c].abs() <= 1e-14 * scale {
            continue;
        }
        for r in 0..3 {
            if r != c {
                let f = m[r][c] / m[c][c];
                for k in c..4 {
                    m[r][k] -= f * m[c][k];
                }
            }
        }
    }
    std::array::from_fn(|i| {
        if m[i][i].abs() <= 1e-14 * scale {
            0.0
        } else {
            m[i][3] / m[i][i]
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sine_with_an_offset_is_its_phasor() {
        let t: Vec<f64> = (0..500).map(|i| i as f64 * 1e-3).collect();
        let c = c64::new(0.3, -1.2);
        let y: Vec<f64> = t.iter().map(|t| (c * c64::cis(TWO_PI * 3.7 * t)).re + 0.25).collect();
        let (found, rest) = phasor(&t, &y, 3.7);
        assert!((found - c).norm() < 1e-10 && rest < 1e-10, "{found} {rest}");
    }
}
