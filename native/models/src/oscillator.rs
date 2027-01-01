//! One mass on a spring and a viscous damper in closed form: `core/sdof.py`'s `Oscillator`, `receptance`,
//! `frequency_grid`, `free_response`, `impulse_response`, `step_response` and `step_overshoot`, which this mirrors.
//! m x'' + c x' + k x = f, SI units.

use std::f64::consts::PI;

use faer::c64;

use crate::Result;

pub const TWO_PI: f64 = 2.0 * PI;
/// ζ this close to 1 is critical damping (the two roots' formula loses precision there).
pub const CRITICAL_BAND: f64 = 1e-6;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Oscillator {
    mass: f64,
    stiffness: f64,
    damping: f64,
}

impl Default for Oscillator {
    fn default() -> Self {
        Self {
            mass: 1.0,
            stiffness: 400.0,
            damping: 2.0,
        }
    }
}

impl Oscillator {
    pub fn new(mass: f64, stiffness: f64, damping: f64) -> Result<Self> {
        if !(mass > 0.0 && stiffness > 0.0 && damping >= 0.0) {
            return Err("the mass and the stiffness must be positive and the damping not negative".into());
        }
        Ok(Self {
            mass,
            stiffness,
            damping,
        })
    }

    pub fn from_modal(mass: f64, natural_hz: f64, zeta: f64) -> Result<Self> {
        let wn = TWO_PI * natural_hz;
        Self::new(mass, mass * wn * wn, 2.0 * zeta * mass * wn)
    }

    pub fn mass(&self) -> f64 {
        self.mass
    }

    pub fn stiffness(&self) -> f64 {
        self.stiffness
    }

    pub fn damping(&self) -> f64 {
        self.damping
    }

    pub fn omega_n(&self) -> f64 {
        (self.stiffness / self.mass).sqrt()
    }

    pub fn natural_hz(&self) -> f64 {
        self.omega_n() / TWO_PI
    }

    /// The critical damping 2√(km): the least that stops it oscillating.
    pub fn critical(&self) -> f64 {
        2.0 * (self.stiffness * self.mass).sqrt()
    }

    pub fn zeta(&self) -> f64 {
        self.damping / self.critical()
    }

    /// ω_n √(1 − ζ²); 0 at and above critical damping.
    pub fn omega_d(&self) -> f64 {
        let z = self.zeta();
        if z < 1.0 {
            self.omega_n() * (1.0 - z * z).sqrt()
        } else {
            0.0
        }
    }

    pub fn damped_hz(&self) -> f64 {
        self.omega_d() / TWO_PI
    }

    /// The undamped natural period 2π/ω_n.
    pub fn period(&self) -> f64 {
        TWO_PI / self.omega_n()
    }

    /// How long the slowest part of a free decay takes to fall by e.
    pub fn time_constant(&self) -> f64 {
        if self.damping == 0.0 {
            return f64::INFINITY;
        }
        let slowest = self.poles().iter().map(|p| p.re).fold(f64::NEG_INFINITY, f64::max);
        -1.0 / slowest
    }

    /// ln(x_k / x_{k+1}) between successive peaks: 2πζ/√(1 − ζ²); inf at and above critical damping.
    pub fn log_decrement(&self) -> f64 {
        let z = self.zeta();
        if z < 1.0 {
            TWO_PI * z / (1.0 - z * z).sqrt()
        } else {
            f64::INFINITY
        }
    }

    /// The static compliance 1/k (m/N).
    pub fn compliance(&self) -> f64 {
        1.0 / self.stiffness
    }

    /// The roots of m s² + c s + k: a conjugate pair below critical damping, two real roots above.
    pub fn poles(&self) -> [c64; 2] {
        let (wn, z) = (self.omega_n(), self.zeta());
        if z < 1.0 {
            let wd = wn * (1.0 - z * z).sqrt();
            return [c64::new(-z * wn, wd), c64::new(-z * wn, -wd)];
        }
        let root = wn * (z * z - 1.0).sqrt();
        [c64::new(-z * wn + root, 0.0), c64::new(-z * wn - root, 0.0)]
    }

    /// Where |H| peaks, f_n √(1 − 2ζ²); None for ζ ≥ 1/√2.
    pub fn peak_hz(&self) -> Option<f64> {
        let z = self.zeta();
        (2.0 * z * z < 1.0).then(|| self.natural_hz() * (1.0 - 2.0 * z * z).sqrt())
    }

    /// The two frequencies where |H| is its peak over √2 (exact); None without a peak or with no damping.
    pub fn half_power_hz(&self) -> Option<(f64, f64)> {
        let z = self.zeta();
        if z <= 0.0 || 2.0 * z * z >= 1.0 {
            return None;
        }
        let lo2 = 1.0 - 2.0 * z * z - 2.0 * z * (1.0 - z * z).sqrt();
        let hi2 = 1.0 - 2.0 * z * z + 2.0 * z * (1.0 - z * z).sqrt();
        if lo2 <= 0.0 {
            return None;
        }
        Some((self.natural_hz() * lo2.sqrt(), self.natural_hz() * hi2.sqrt()))
    }

    /// The transfer function 1/(ms² + cs + k) anywhere in the complex plane: the receptance is its value on
    /// s = iω, and its two poles are `poles`. Complex infinity at a pole.
    pub fn transfer(&self, s: c64) -> c64 {
        let d = s * s * self.mass + s * self.damping + c64::new(self.stiffness, 0.0);
        if d == c64::new(0.0, 0.0) {
            c64::new(f64::INFINITY, 0.0)
        } else {
            d.inv()
        }
    }

    /// H = X/F = 1/(k − ω²m + iωc), complex infinity on an undamped oscillator's natural frequency.
    pub fn receptance(&self, freqs_hz: &[f64]) -> Vec<c64> {
        freqs_hz
            .iter()
            .map(|f| {
                let w = TWO_PI * f;
                let z = c64::new(self.stiffness - w * w * self.mass, w * self.damping);
                if z == c64::new(0.0, 0.0) {
                    c64::new(f64::INFINITY, 0.0)
                } else {
                    z.inv()
                }
            })
            .collect()
    }

    /// Log-spaced frequencies (Hz) round f_n, packed across the peak; never exactly on an undamped f_n.
    pub fn frequency_grid(&self, lo_ratio: f64, hi_ratio: f64, points: usize) -> Vec<f64> {
        let fn_ = self.natural_hz();
        let mut f = geomspace(lo_ratio * fn_, hi_ratio * fn_, points);
        let z = self.zeta().max(1e-4);
        let (lo, hi) = (f[0], f[f.len() - 1]);
        let near = (0..241).map(|i| fn_ * (1.0 + z * (-6.0 + i as f64 * (12.0 / 240.0)))); // numpy's linspace
        f.extend(near.filter(|v| *v > lo && *v < hi));
        f.sort_by(f64::total_cmp);
        f.dedup();
        if self.damping == 0.0 {
            f.retain(|v| (v / fn_ - 1.0).abs() > 1e-9);
        }
        f
    }

    /// How long a release from rest takes to stay within `band` of where it was let go (inf with no damping):
    /// the last time |x| leaves the band, sampled over the decay and refined by `brentq` (`sdof.settling_time`).
    pub fn settling_time(&self, band: f64) -> f64 {
        const POINTS: usize = 20000;
        if self.damping == 0.0 {
            return f64::INFINITY;
        }
        let span = self.time_constant() * ((1.0 / band).ln() + 5.0) + 2.0 * self.period();
        let t = crate::damping_models::linspace(0.0, span, POINTS);
        let (x, _) = self.free_response(1.0, 0.0, &t);
        let Some(i) = x.iter().rposition(|x| x.abs() > band) else {
            return 0.0;
        };
        if i + 1 == t.len() {
            return f64::INFINITY;
        }
        let off = |s: f64| self.free_response(1.0, 0.0, &[s]).0[0].abs() - band;
        crate::numeric::brentq(off, t[i], t[i + 1]).expect("|x| leaves the band between the samples")
    }

    /// (A, B) of z' = A z + B f with z = [x, x'].
    pub fn matrices(&self) -> (vib_kernels::linalg::Mat, vib_kernels::linalg::Mat) {
        let (m, c, k) = (self.mass, self.damping, self.stiffness);
        (
            vib_kernels::linalg::Mat::from_rows(2, 2, vec![0.0, 1.0, -k / m, -c / m]),
            vib_kernels::linalg::Mat::from_rows(2, 1, vec![0.0, 1.0 / m]),
        )
    }

    /// h(t): the displacement after a unit impulse (1 N·s) at t = 0, the free motion from x' = 1/m (0 before).
    pub fn impulse_response(&self, t: &[f64]) -> Vec<f64> {
        let (x, _) = self.free_response(0.0, 1.0 / self.mass, &t.iter().map(|t| t.max(0.0)).collect::<Vec<_>>());
        x.iter().zip(t).map(|(x, t)| if *t >= 0.0 { *x } else { 0.0 }).collect()
    }

    /// The displacement under a unit force switched on at t = 0: (1/k)(1 − the free decay from x = 1).
    pub fn step_response(&self, t: &[f64]) -> Vec<f64> {
        let (x, _) = self.free_response(1.0, 0.0, &t.iter().map(|t| t.max(0.0)).collect::<Vec<_>>());
        x.iter()
            .zip(t)
            .map(|(x, t)| if *t >= 0.0 { (1.0 - x) / self.stiffness } else { 0.0 })
            .collect()
    }

    /// The step response's first peak over its final value, minus 1: e^{−ζπ/√(1 − ζ²)}; 0 at and above critical.
    pub fn step_overshoot(&self) -> f64 {
        let z = self.zeta();
        if z < 1.0 {
            (-z * PI / (1.0 - z * z).sqrt()).exp()
        } else {
            0.0
        }
    }

    /// (x, v) of the free motion from x(0) = x0, x'(0) = v0, in closed form for every damping.
    pub fn free_response(&self, x0: f64, v0: f64, t: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (wn, z) = (self.omega_n(), self.zeta());
        let each = |t: f64| -> (f64, f64) {
            if (z - 1.0).abs() < CRITICAL_BAND {
                let e = (-wn * t).exp();
                let b = v0 + wn * x0;
                ((x0 + b * t) * e, (b - wn * (x0 + b * t)) * e)
            } else if z < 1.0 {
                let wd = wn * (1.0 - z * z).sqrt();
                let s = z * wn;
                let e = (-s * t).exp();
                let b = (v0 + s * x0) / wd;
                let (cos, sin) = ((wd * t).cos(), (wd * t).sin());
                (
                    e * (x0 * cos + b * sin),
                    e * ((wd * b - s * x0) * cos - (wd * x0 + s * b) * sin),
                )
            } else {
                let [p1, p2] = self.poles();
                let (s1, s2) = (p1.re, p2.re);
                let a1 = (v0 - s2 * x0) / (s1 - s2);
                let a2 = (s1 * x0 - v0) / (s1 - s2);
                let (e1, e2) = ((s1 * t).exp(), (s2 * t).exp());
                (a1 * e1 + a2 * e2, a1 * s1 * e1 + a2 * s2 * e2)
            }
        };
        t.iter().map(|&t| each(t)).unzip()
    }
}

/// The positive local maxima of a sampled decay, each refined by a parabola: (times, heights) (`sdof.peaks`).
pub fn peaks(t: &[f64], x: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (mut times, mut heights) = (Vec::new(), Vec::new());
    if x.len() < 3 {
        return (times, heights);
    }
    let h = t[1] - t[0];
    for i in 1..x.len() - 1 {
        let (y0, y1, y2) = (x[i - 1], x[i], x[i + 1]);
        if y1 > y0 && y1 >= y2 && y1 > 0.0 {
            let den = y0 - 2.0 * y1 + y2;
            let d = if den != 0.0 { 0.5 * (y0 - y2) / den } else { 0.0 };
            times.push(t[i] + d * h);
            heights.push(y1 - 0.25 * (y0 - y2) * d);
        }
    }
    (times, heights)
}

/// numpy's geomspace: n points from a to b, evenly spaced in log, both ends exact.
pub fn geomspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    match n {
        0 => vec![],
        1 => vec![a],
        _ => {
            let (la, lb) = (a.log10(), b.log10());
            let step = (lb - la) / (n - 1) as f64; // as numpy's linspace: start + i × step
            (0..n)
                .map(|i| match i {
                    0 => a,
                    i if i == n - 1 => b,
                    i => 10f64.powf(la + i as f64 * step),
                })
                .collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_half_power_band_is_where_the_receptance_falls_by_root_two() {
        let o = Oscillator::default();
        let (lo, hi) = o.half_power_hz().unwrap();
        let peak = o.receptance(&[o.peak_hz().unwrap()])[0].norm();
        for f in [lo, hi] {
            let h = o.receptance(&[f])[0].norm();
            assert!((h * 2f64.sqrt() / peak - 1.0).abs() < 1e-12);
        }
    }
}
