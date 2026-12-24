//! An active magnetic bearing, `core/magnetic_bearing.py`: an electromagnet pair per axis (x and y) under a PID
//! with a filtered derivative behind a first-order amplifier, linearized about its bias.
//!
//! Each magnet pulls with k i²/s² (k = μ0 N² A / 4); driven differentially about the bias i0 the pair pushes
//! k_i i + k_m x, with k_i = 4 k i0/s0² and the negative stiffness k_m = 4 k i0²/s0³. The controller sets
//! i = -G(s) x, G(s) = (k_p + k_I/s + k_d s/(1 + s/ω_d)) / (1 + s/ω_a), so the bearing pushes back with
//! -K_b(s) x, K_b(s) = k_i G(s) - k_m: at a frequency its real part the equivalent stiffness and its imaginary part
//! over ω the equivalent damping, negative past the band where the filter and amplifier lag (`damped_band`).
//! Per axis the controller has the states [s, d, i] (`state_space`), the integral's and the filter's left out where
//! their gains are zero. On the rotor (`rotor_system::Bearing::magnet`) its -k_m is in K and the controllers'
//! states follow q and q' in the state.

use std::f64::consts::PI;

use faer::c64;

/// H/m, the permeability of free space.
pub const MU0: f64 = 4e-7 * PI;

/// A radial active magnetic bearing: two magnet pairs (x and y), each under its own PID. SI units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MagneticBearing {
    /// m, s0: each magnet's air gap with the journal centered.
    pub gap: f64,
    /// A, i0: the bias current in every coil.
    pub bias: f64,
    /// m², A: each of a magnet's two pole faces.
    pub area: f64,
    /// N, of each magnet's coil.
    pub turns: u32,
    /// A/m, proportional gain.
    pub kp: f64,
    /// A/(m·s), integral gain.
    pub ki: f64,
    /// A·s/m, derivative gain.
    pub kd: f64,
    /// Hz, ω_d/2π: the derivative's filter.
    pub filter_hz: f64,
    /// Hz, ω_a/2π: the amplifier's bandwidth.
    pub amplifier_hz: f64,
}

impl Default for MagneticBearing {
    fn default() -> Self {
        Self {
            gap: 1e-3,
            bias: 1.0,
            area: 4e-4,
            turns: 200,
            kp: 3500.0,
            ki: 35000.0,
            kd: 5.0,
            filter_hz: 2000.0,
            amplifier_hz: 1000.0,
        }
    }
}

impl MagneticBearing {
    /// Err if a size, the filter or the bandwidth isn't positive or a gain is negative (`__post_init__`).
    pub fn check(&self) -> crate::Result<()> {
        let least = [
            self.gap,
            self.bias,
            self.area,
            f64::from(self.turns),
            self.filter_hz,
            self.amplifier_hz,
        ]
        .into_iter()
        .fold(f64::INFINITY, f64::min);
        if least <= 0.0 {
            return Err("the gap, bias, pole area, turns, filter and bandwidth must be positive".into());
        }
        if self.kp.min(self.ki).min(self.kd) < 0.0 {
            return Err("the gains cannot be negative".into());
        }
        Ok(())
    }

    /// k = μ0 N² A / 4 (N·m²/A²): each magnet pulls with k i² / s².
    pub fn force_constant(&self) -> f64 {
        MU0 * f64::from(self.turns).powi(2) * self.area / 4.0
    }

    /// k_i = 4 k i0 / s0² (N/A): the force per ampere of control current.
    pub fn current_gain(&self) -> f64 {
        4.0 * self.force_constant() * self.bias / self.gap.powi(2)
    }

    /// k_m = 4 k i0² / s0³ (N/m): the magnets' pull, growing as the journal comes nearer to one.
    pub fn negative_stiffness(&self) -> f64 {
        4.0 * self.force_constant() * self.bias.powi(2) / self.gap.powi(3)
    }

    /// k_i i0 (N): the most the linearized pair can push, one magnet's current run out.
    pub fn capacity(&self) -> f64 {
        self.current_gain() * self.bias
    }

    /// The backup bearing's clearance (m), half the air gap: the journal lands on it before a magnet.
    pub fn touchdown(&self) -> f64 {
        0.5 * self.gap
    }

    pub fn omega_d(&self) -> f64 {
        2.0 * PI * self.filter_hz
    }

    pub fn omega_a(&self) -> f64 {
        2.0 * PI * self.amplifier_hz
    }

    pub fn integral(&self) -> bool {
        self.ki > 0.0
    }

    /// G(s) (A/m), the controller and amplifier: i = -G(s) x. Infinite at s = 0 with integral action.
    pub fn gain(&self, s: c64) -> c64 {
        let one = c64::new(1.0, 0.0);
        let mut pid = self.kd * s / (one + s / self.omega_d()) + self.kp;
        if s == c64::new(0.0, 0.0) {
            if self.integral() {
                pid += f64::INFINITY;
            }
        } else {
            pid += self.ki / s;
        }
        pid / (one + s / self.omega_a())
    }

    /// K_b(s) = k_i G(s) - k_m (N/m): the bearing's push back is -K_b(s) x. k_i is taken as complex, as NumPy
    /// takes it: at s = 0 with integral action K_b is then NaN, not infinite.
    pub fn dynamic_stiffness(&self, s: c64) -> c64 {
        c64::new(self.current_gain(), 0.0) * self.gain(s) - self.negative_stiffness()
    }

    /// (k_b, c_b) at a frequency f > 0 (Hz): the spring and damper with the same push at that frequency.
    pub fn equivalent(&self, freq_hz: f64) -> (f64, f64) {
        let w = 2.0 * PI * freq_hz;
        let kb = self.dynamic_stiffness(c64::new(0.0, w));
        (kb.re, kb.im / w)
    }

    /// The controller's states per axis: the integral (if k_I > 0), the filter (if k_d > 0), the current.
    pub fn n_states(&self) -> usize {
        1 + usize::from(self.integral()) + usize::from(self.kd > 0.0)
    }

    /// (a, b, c) for one axis: xc' = a xc + b x, and the amplifier's current i = c xc, i = G(s) x; xc is
    /// [s, d, i], the integral's and the filter's states left out where their gains are zero.
    pub fn state_space(&self) -> (Vec<Vec<f64>>, Vec<f64>, Vec<f64>) {
        let (wd, wa) = (self.omega_d(), self.omega_a());
        let filter = self.kd > 0.0;
        let m = self.n_states();
        let (mut a, mut b, mut c) = (vec![vec![0.0; m]; m], vec![0.0; m], vec![0.0; m]);
        let s = self.integral().then_some(0);
        let d = filter.then_some(usize::from(self.integral()));
        let i = m - 1;
        // u = k_p x + k_I s + k_d ω_d (x - d); i' = ω_a (u - i).
        a[i][i] = -wa;
        b[i] = wa * (self.kp + if filter { self.kd * wd } else { 0.0 });
        if let Some(s) = s {
            b[s] = 1.0;
            a[i][s] = wa * self.ki;
        }
        if let Some(d) = d {
            a[d][d] = -wd;
            b[d] = wd;
            a[i][d] = -wa * self.kd * wd;
        }
        c[i] = 1.0;
        (a, b, c)
    }

    /// (f_lo, f_hi) (Hz): where c_b > 0, the bearing damps; outside it, it feeds a mode. Below f_lo the
    /// integral's lag (0 without it), above f_hi the filter's and the amplifier's. (NaN, NaN) if it never damps.
    pub fn damped_band(&self, f_max: f64) -> (f64, f64) {
        let n = 3000;
        let (lo, hi) = (1e-3_f64.ln(), f_max.ln());
        let f: Vec<f64> = (0..n)
            .map(|k| (lo + (hi - lo) * k as f64 / (n - 1) as f64).exp())
            .collect();
        let pos: Vec<bool> = f.iter().map(|&x| self.equivalent(x).1 > 0.0).collect();
        let Some(j) = pos.iter().position(|&p| p) else {
            return (f64::NAN, f64::NAN);
        };
        let k = pos.iter().rposition(|&p| p).expect("one is positive");
        let lo = if j == 0 { 0.0 } else { self.edge(f[j - 1], f[j]) };
        let hi = if k == n - 1 {
            f64::INFINITY
        } else {
            self.edge(f[k + 1], f[k])
        };
        (lo, hi)
    }

    /// Where c_b changes sign between `out` (c_b ≤ 0) and `inside` (c_b > 0), by bisection in log f.
    fn edge(&self, mut out: f64, mut inside: f64) -> f64 {
        for _ in 0..60 {
            let mid = (out * inside).sqrt();
            if self.equivalent(mid).1 > 0.0 {
                inside = mid;
            } else {
                out = mid;
            }
        }
        (out * inside).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn its_state_space_is_its_gain() {
        for m in [
            MagneticBearing::default(),
            MagneticBearing {
                ki: 0.0,
                ..Default::default()
            },
            MagneticBearing {
                kd: 0.0,
                ..Default::default()
            },
        ] {
            let (a, b, c) = m.state_space();
            let s = c64::new(0.0, 2.0 * PI * 150.0);
            // c (sI - a)⁻¹ b, by Gaussian elimination
            let n = b.len();
            let mut z: Vec<Vec<c64>> = (0..n)
                .map(|i| {
                    let mut row: Vec<c64> = (0..n)
                        .map(|j| if i == j { s } else { c64::new(0.0, 0.0) } - a[i][j])
                        .collect();
                    row.push(c64::new(b[i], 0.0));
                    row
                })
                .collect();
            for p in 0..n {
                let pivot = z[p][p];
                for r in 0..n {
                    if r != p {
                        let f = z[r][p] / pivot;
                        for col in p..=n {
                            let v = z[p][col];
                            z[r][col] -= f * v;
                        }
                    }
                }
            }
            let g: c64 = (0..n).map(|i| c[i] * z[i][n] / z[i][i]).sum();
            assert!((g - m.gain(s)).norm() < 1e-9 * g.norm(), "{g} against {}", m.gain(s));
        }
    }
}
