//! The Virtual modal test's measurement: what the sensors measure, the windows, the noise each channel takes, the
//! estimators, and the exact FRF to compare with: the parts of the Python's `core/measurement.py` the live test uses
//! (`view_models/live_modal_test.py`), checked against it by `tests/golden/live_modal_test.json`.
//!
//! The Python's batch acquisition (`Acquisition`, `FrfEstimator`, `ChainResponse`: an "analog" chain run at R × f_s
//! through an elliptic filter, and the stepped sine) is left out: the page measures live (`live_modal_test`), its
//! blocks cut from the run as it goes.

use faer::c64;

use crate::chain::ChainSystem;
use crate::modal::{ModalResult, receptance};
use crate::oscillator::TWO_PI;
use crate::signals::{Window as Taper, window};

pub const PRETRIGGER: usize = 4; // samples recorded before the hammer's blow
pub const FORCE_WINDOW_MARGIN: usize = 16; // samples kept after the blow by the force window (the filter's ringing)
pub const FORCE_WINDOW_TAPER: usize = 4; // samples
pub const SETTLE_TOL: f64 = 1e-3; // the transient left when a measurement starts
pub const MAX_SETTLE: f64 = 300.0; // s

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Window {
    Rectangular,
    Hann,
    FlatTop,
    ForceExponential,
}

impl Window {
    pub const ALL: [Window; 4] = [
        Window::Rectangular,
        Window::Hann,
        Window::FlatTop,
        Window::ForceExponential,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Window::Rectangular => "Rectangular (none)",
            Window::Hann => "Hann",
            Window::FlatTop => "Flat top",
            Window::ForceExponential => "Force + exponential",
        }
    }

    /// By the Python's enum name ("RECTANGULAR", "HANN", "FLAT_TOP", "FORCE_EXPONENTIAL").
    pub fn from_name(name: &str) -> Option<Window> {
        match name {
            "RECTANGULAR" => Some(Window::Rectangular),
            "HANN" => Some(Window::Hann),
            "FLAT_TOP" => Some(Window::FlatTop),
            "FORCE_EXPONENTIAL" => Some(Window::ForceExponential),
            _ => None,
        }
    }
}

/// What the response sensors measure, and so which form of the FRF is estimated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Response {
    Displacement,
    Acceleration,
}

impl Response {
    pub fn symbol(self) -> &'static str {
        match self {
            Response::Displacement => "x",
            Response::Acceleration => "a",
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            Response::Displacement => "m",
            Response::Acceleration => "m/s²",
        }
    }

    /// p in FRF = sᵖ × receptance.
    pub fn power(self) -> i32 {
        match self {
            Response::Displacement => 0,
            Response::Acceleration => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Estimator {
    H1,
    H2,
}

impl Estimator {
    pub fn name(self) -> &'static str {
        match self {
            Estimator::H1 => "H1 = G_xf / G_ff",
            Estimator::H2 => "H2 = G_xx / G_fx",
        }
    }

    pub fn from_name(name: &str) -> Option<Estimator> {
        match name {
            "H1" => Some(Estimator::H1),
            "H2" => Some(Estimator::H2),
            _ => None,
        }
    }
}

/// The test as the windows see it: the parts of the Python's `MeasurementSettings` the live test fills in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeasurementSettings {
    pub fs: f64,        // Hz
    pub block: usize,   // samples
    pub tip_width: f64, // s, the hammer's blow
}

impl MeasurementSettings {
    /// The block's length T = N_b / f_s (s).
    pub fn duration(&self) -> f64 {
        self.block as f64 / self.fs
    }
}

/// How the recorded blocks are turned into an FRF: changes without measuring again.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Processing {
    pub window: Window,
    pub exp_end: f64, // the exponential window's value at the block's end
    pub estimator: Estimator,
    pub force_noise: f64, // the noise's std, of the channel's peak
    pub response_noise: f64,
}

impl Default for Processing {
    fn default() -> Self {
        Self {
            window: Window::Hann,
            exp_end: 0.05,
            estimator: Estimator::H1,
            force_noise: 0.0,
            response_noise: 0.0,
        }
    }
}

impl Processing {
    /// The exponential window's time constant (s); infinite when it's off (exp_end = 1).
    pub fn exp_tau(&self, settings: &MeasurementSettings) -> f64 {
        if self.exp_end >= 1.0 {
            return f64::INFINITY;
        }
        settings.duration() / (1.0 / self.exp_end).ln()
    }
}

/// H(iω) = (K − ω² M + iω C)⁻¹ e_input at each frequency: a row a frequency, a column a mass.
pub fn transfer(system: &ChainSystem, freqs_hz: &[f64], input_dof: usize) -> Vec<Vec<c64>> {
    let (m, c, k) = system.matrices();
    let mut e = vec![c64::new(0.0, 0.0); system.n()];
    e[input_dof] = c64::new(1.0, 0.0);
    receptance(&m, &c, &k, freqs_hz, &e)
}

/// The FRF the sensors measure, (iω)ᵖ H, from receptance H (a row a frequency).
pub fn from_receptance(freqs_hz: &[f64], h: &[Vec<c64>], response: Response) -> Vec<Vec<c64>> {
    freqs_hz
        .iter()
        .zip(h)
        .map(|(f, row)| {
            let factor = c64::new(0.0, TWO_PI * f).powi(response.power());
            row.iter().map(|x| x * factor).collect()
        })
        .collect()
}

/// Receptance from a measured FRF: accelerance over −ω² (NaN at 0 Hz).
pub fn to_receptance(freqs_hz: &[f64], h: &[Vec<c64>], response: Response) -> Vec<Vec<c64>> {
    if response.power() == 0 {
        return h.to_vec();
    }
    freqs_hz
        .iter()
        .zip(h)
        .map(|(f, row)| {
            let iw = c64::new(0.0, TWO_PI * f);
            let factor = if *f != 0.0 {
                c64::new(1.0, 0.0) / iw.powi(response.power())
            } else {
                c64::new(f64::NAN, 0.0)
            };
            row.iter().map(|x| x * factor).collect()
        })
        .collect()
}

/// |F(f)| / F(0) of a half-sine pulse `width` s long: it rolls off above about 1/width, first zero at 1.5/width.
pub fn impact_spectrum(width: f64, freqs_hz: &[f64]) -> Vec<f64> {
    freqs_hz
        .iter()
        .map(|f| {
            let u = 2.0 * f * width;
            if (u - 1.0).abs() < 1e-9 {
                std::f64::consts::FRAC_PI_4
            } else {
                ((0.5 * std::f64::consts::PI * u).cos() / (1.0 - u * u)).abs()
            }
        })
        .collect()
}

/// The time for the slowest transient to decay to SETTLE_TOL (s), at most MAX_SETTLE.
pub fn settle_time(result: &ModalResult) -> f64 {
    let sigma = result
        .complex_modes
        .iter()
        .map(|m| -m.eigenvalue.re)
        .fold(f64::INFINITY, f64::min);
    let sigma = if sigma.is_finite() { sigma } else { 0.0 };
    if sigma <= 1e-9 {
        return MAX_SETTLE;
    }
    MAX_SETTLE.min((1.0 / SETTLE_TOL).ln() / sigma)
}

/// (the force's window, the response's), each a block long.
pub fn block_windows(settings: &MeasurementSettings, processing: &Processing) -> (Vec<f64>, Vec<f64>) {
    let nb = settings.block;
    match processing.window {
        Window::Rectangular => (vec![1.0; nb], vec![1.0; nb]),
        Window::Hann => {
            let w = window(Taper::Hann, nb);
            (w.clone(), w)
        }
        Window::FlatTop => {
            let w = window(Taper::FlatTop, nb);
            (w.clone(), w)
        }
        Window::ForceExponential => {
            // the force window keeps the blow (and the filter's ringing) and drops the noise after it; the
            // exponential on both channels
            let tau = processing.exp_tau(settings);
            let decay: Vec<f64> = (0..nb).map(|k| (-(k as f64 / settings.fs) / tau).exp()).collect();
            let end = PRETRIGGER + (settings.tip_width * settings.fs).ceil() as usize + FORCE_WINDOW_MARGIN;
            let mut force = vec![0.0; nb];
            for v in force.iter_mut().take(end.min(nb)) {
                *v = 1.0;
            }
            let stop = (end + FORCE_WINDOW_TAPER).min(nb);
            for (i, k) in (end..stop).enumerate() {
                let x = std::f64::consts::PI * (i + 1) as f64 / (FORCE_WINDOW_TAPER + 1) as f64;
                force[k] = 0.5 * (1.0 + x.cos());
            }
            let force = force.iter().zip(&decay).map(|(a, b)| a * b).collect();
            (force, decay)
        }
    }
}

/// The measured signals: clean plus unit noise scaled to a fraction of each channel's peak. `x` and `nx` are rows
/// of a sample, a column a sensor.
pub fn add_noise(
    f: &[f64],
    x: &[Vec<f64>],
    nf: &[f64],
    nx: &[Vec<f64>],
    processing: &Processing,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let f_peak = f.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let cols = x.first().map_or(0, |r| r.len());
    let x_peak: Vec<f64> = (0..cols)
        .map(|j| x.iter().fold(0.0f64, |m, r| m.max(r[j].abs())))
        .collect();
    let fo = f
        .iter()
        .zip(nf)
        .map(|(a, n)| a + processing.force_noise * f_peak * n)
        .collect();
    let xo = x
        .iter()
        .zip(nx)
        .map(|(r, n)| {
            r.iter()
                .zip(n)
                .zip(&x_peak)
                .map(|((a, n), p)| a + processing.response_noise * p * n)
                .collect()
        })
        .collect();
    (fo, xo)
}

/// An estimated FRF column and what went into it.
#[derive(Clone, Debug, PartialEq)]
pub struct Estimate {
    pub freqs: Vec<f64>,          // Hz
    pub h: Vec<Vec<c64>>,         // a row a line, a column a sensor
    pub coherence: Vec<Vec<f64>>, // likewise
    pub count: usize,             // blocks averaged
    // the latest block as measured (with its noise), for display
    pub t: Vec<f64>,
    pub f: Vec<f64>,
    pub x: Vec<Vec<f64>>, // a row a sample
    pub response_window: Vec<f64>,
    pub response: Response,
}
