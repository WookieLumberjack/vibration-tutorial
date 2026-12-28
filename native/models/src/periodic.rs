//! Periodic forcing: `core/periodic.py`'s `Wave`, `Forcing`, `response_coefficients` and `periodic_steady`, which
//! this mirrors. A force that repeats every T = 1/f₀, written exactly as f(t) = Re Σ C_k e^{ikω₀t} (its
//! coefficients in closed form), and the oscillator's steady response, each term times H(kω₀); `periodic_steady`
//! gives the steady state exactly, without the series: one period stepped by first-order hold from the state that
//! repeats, z₀ = (I − Φ_T)⁻¹ z_T.

use std::f64::consts::PI;

use faer::c64;
use vib_kernels::linalg::expm_balanced;

use crate::oscillator::Oscillator;
use crate::transient::respond;

pub const STEPS: usize = 4000; // first-order-hold steps per period for the exact steady state

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wave {
    Square,
    Sawtooth,
    Triangle,
    Rectified,
    Pulses,
    Impulses,
}

crate::plain_by_name!(Wave, Wave::from_name);

pub const WAVES: [Wave; 6] = [
    Wave::Square,
    Wave::Sawtooth,
    Wave::Triangle,
    Wave::Rectified,
    Wave::Pulses,
    Wave::Impulses,
];

impl Wave {
    /// Its name in the boxes (the Python enum's value).
    pub fn label(self) -> &'static str {
        match self {
            Wave::Square => "Square wave",
            Wave::Sawtooth => "Sawtooth",
            Wave::Triangle => "Triangle",
            Wave::Rectified => "Rectified sine",
            Wave::Pulses => "Rectangular pulses",
            Wave::Impulses => "Impulse train (hammer blows)",
        }
    }

    /// Its name in the code (the Python enum's name).
    pub fn name(self) -> &'static str {
        match self {
            Wave::Square => "SQUARE",
            Wave::Sawtooth => "SAWTOOTH",
            Wave::Triangle => "TRIANGLE",
            Wave::Rectified => "RECTIFIED",
            Wave::Pulses => "PULSES",
            Wave::Impulses => "IMPULSES",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        WAVES.into_iter().find(|w| w.name() == name)
    }
}

/// A periodic force of `amplitude` F (N; for impulses, each blow's impulse in N·s) at f₀ = `freq_hz`; `duty` is
/// the rectangular pulses' fraction of the period that they're on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Forcing {
    pub wave: Wave,
    pub amplitude: f64,
    pub freq_hz: f64,
    pub duty: f64,
}

impl Default for Forcing {
    fn default() -> Self {
        Self {
            wave: Wave::Square,
            amplitude: 1.0,
            freq_hz: 1.0,
            duty: 0.25,
        }
    }
}

impl Forcing {
    pub fn period(&self) -> f64 {
        1.0 / self.freq_hz
    }

    /// C_0 … C_N, with f(t) = Re Σ C_k e^{ikω₀t} (C_0 the mean).
    pub fn coefficients(&self, harmonics: usize) -> Vec<c64> {
        let f = self.amplitude;
        let zero = c64::new(0.0, 0.0);
        let mut c = vec![zero; harmonics + 1];
        match self.wave {
            Wave::Rectified => c[0] = c64::new(2.0 * f / PI, 0.0),
            Wave::Pulses => c[0] = c64::new(f * self.duty, 0.0),
            Wave::Impulses => c[0] = c64::new(f / self.period(), 0.0),
            _ => {}
        }
        for (k, ck) in c.iter_mut().enumerate().skip(1) {
            let n = k as f64;
            let odd = k % 2 == 1;
            *ck = match self.wave {
                // ±F, rising through 0 at t = 0: Σ (4F/πk) sin kω₀t over odd k
                Wave::Square if odd => c64::new(0.0, -4.0 * f / (PI * n)),
                Wave::Square => zero,
                // rising from −F to F over the period, centered on t = 0
                Wave::Sawtooth => c64::new(0.0, -2.0 * f * (-1f64).powf(n + 1.0) / (PI * n)),
                // ±F, rising through 0 at t = 0
                Wave::Triangle if odd => {
                    let sign = if ((n - 1.0) / 2.0).floor() % 2.0 == 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                    c64::new(0.0, -8.0 * f * sign / (PI * n).powi(2))
                }
                Wave::Triangle => zero,
                // F |sin(π t/T)|: −4F/π(4k² − 1) cos kω₀t
                Wave::Rectified => c64::new(-4.0 * f / (PI * (4.0 * n * n - 1.0)), 0.0),
                // F for the first duty × T of each period
                Wave::Pulses => {
                    let angle = -2.0 * PI * n * self.duty;
                    let one_minus = c64::new(1.0 - angle.cos(), -angle.sin());
                    one_minus * f / c64::new(0.0, PI * n)
                }
                // an impulse F every period: 2F/T cos kω₀t
                Wave::Impulses => c64::new(2.0 * f / self.period(), 0.0),
            };
        }
        c
    }

    /// The waveform at t (impulses drawn as nothing between the blows).
    pub fn force(&self, t: f64) -> f64 {
        let f = self.amplitude;
        let u = (t / self.period()).rem_euclid(1.0);
        match self.wave {
            Wave::Square => {
                if u < 0.5 {
                    f
                } else {
                    -f
                }
            }
            Wave::Sawtooth => f * 2.0 * if u < 0.5 { u } else { u - 1.0 },
            Wave::Triangle => {
                f * if u < 0.25 {
                    4.0 * u
                } else if u < 0.75 {
                    2.0 - 4.0 * u
                } else {
                    4.0 * u - 4.0
                }
            }
            Wave::Rectified => f * (PI * u).sin().abs(),
            Wave::Pulses => {
                if u < self.duty {
                    f
                } else {
                    0.0
                }
            }
            Wave::Impulses => 0.0,
        }
    }

    /// The force at t for the first-order-hold update: on a jump, the mean of its two sides, so the force linear
    /// between samples has the true one's impulse.
    fn sampled(&self, t: f64) -> f64 {
        let eps = 1e-9 * self.period();
        0.5 * (self.force(t - eps) + self.force(t + eps))
    }
}

/// X_k = H(kω₀) C_k: the steady response's own series (H(0) = 1/k; 0 where C_k is).
pub fn response_coefficients(osc: &Oscillator, forcing: &Forcing, harmonics: usize) -> Vec<c64> {
    let c = forcing.coefficients(harmonics);
    let freqs: Vec<f64> = (0..=harmonics).map(|k| forcing.freq_hz * k as f64).collect();
    let h = osc.receptance(&freqs);
    c.iter()
        .zip(h)
        .map(|(c, h)| if *c == c64::new(0.0, 0.0) { *c } else { h * c })
        .collect()
}

/// z₀ with z₀ = Φ z₀ + zp, or None if I − Φ is singular (undamped, a harmonic on f_n).
fn repeat(phi: &vib_kernels::linalg::Mat, zp: [f64; 2]) -> Option<[f64; 2]> {
    let (a, b, c, d) = (1.0 - phi.at(0, 0), -phi.at(0, 1), -phi.at(1, 0), 1.0 - phi.at(1, 1));
    let det = a * d - b * c;
    if det.abs() < 1e-12 {
        return None;
    }
    Some([(d * zp[0] - b * zp[1]) / det, (a * zp[1] - c * zp[0]) / det])
}

/// The steady periodic displacement at the instants t, exactly (no series; see the module): the force stepped
/// at `STEPS` a period, impulses as jumps in velocity. NaN if there is no steady state.
pub fn periodic_steady(osc: &Oscillator, forcing: &Forcing, t: &[f64]) -> Vec<f64> {
    let period = forcing.period();
    let (a, b) = osc.matrices();
    let phi = expm_balanced(&a.combine(period, &a, 0.0));
    if forcing.wave == Wave::Impulses {
        // just after each blow: z = Φ_T z + [0, I/m]
        let Some(z0) = repeat(&phi, [0.0, forcing.amplitude / osc.mass()]) else {
            return vec![f64::NAN; t.len()];
        };
        let u: Vec<f64> = t.iter().map(|t| t.rem_euclid(period)).collect();
        return osc.free_response(z0[0], z0[1], &u).0;
    }
    let h = period / STEPS as f64;
    let grid: Vec<f64> = (0..=STEPS).map(|i| i as f64 * h).collect();
    let f: Vec<f64> = grid.iter().map(|&s| forcing.sampled(s)).collect();
    let zp = respond(&a, &b, h, &f, [0.0, 0.0])[STEPS];
    let Some(z0) = repeat(&phi, zp) else {
        return vec![f64::NAN; t.len()];
    };
    let x: Vec<f64> = respond(&a, &b, h, &f, z0).iter().map(|z| z[0]).collect();
    t.iter().map(|t| interp(t.rem_euclid(period), &grid, &x)).collect()
}

/// y at x, linear between the samples (xs rising) and held past the ends (`np.interp`).
pub fn interp(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len();
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[n - 1] {
        return ys[n - 1];
    }
    let i = xs.partition_point(|s| *s <= x);
    let (x0, x1) = (xs[i - 1], xs[i]);
    ys[i - 1] + (x - x0) * (ys[i] - ys[i - 1]) / (x1 - x0)
}
