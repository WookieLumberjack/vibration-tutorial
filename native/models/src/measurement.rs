//! The Virtual modal test's measurement: what the sensors measure, the windows, the noise each channel takes, the
//! estimators, and the exact FRF to compare with: the parts of the Python's `core/measurement.py` the live test uses
//! (`view_models/live_modal_test.py`), checked against it by `tests/golden/live_modal_test.json`.
//!
//! The Python's batch acquisition is here for the hammer only, as Model updating's test takes it (`oma::hammer_modes`):
//! `impact_blocks` is `Acquisition` run to its last impact block, the "analog" chain stepped at R × f_s
//! (`oversampling`) by the exact first-order hold from rest, every channel through the elliptic anti-alias filter
//! (`filters::ellip_sos`) and every R-th sample kept, the chain left to settle between blows; `estimate_blocks` is
//! `FrfEstimator.estimate` on them. A chain with friction, the shaker and the stepped sine are left out: the Virtual
//! modal test's page measures live (`live_modal_test`), its blocks cut from the run as it goes.
//!
//! **The draws.** Each record's unit noise is `Acquisition.block`'s: NumPy's, keyed by the record, in the Python; here
//! the app's generator keyed the same way (`impact_draws`), so the noise differs from the Python app's; the golden
//! test runs the Python on the app's draws.

use faer::c64;

use crate::chain::ChainSystem;
use crate::modal::{ModalResult, receptance};
use crate::oscillator::TWO_PI;
use crate::signals::{Window as Taper, window};

pub const PRETRIGGER: usize = 4; // samples recorded before the hammer's blow
pub const IMPACT_PEAK: f64 = 100.0; // N
pub const AA_CUTOFF: f64 = 0.8; // the batch test's anti-alias passband edge, a fraction of f_s/2
pub const MIN_OVERSAMPLE: usize = 4;
pub const MAX_OVERSAMPLE: usize = 64;
const AA_ORDER: usize = 8; // the elliptic filter's: 0.05 dB of ripple, 90 dB down
const AA_RIPPLE: f64 = 0.05;
const AA_STOP: f64 = 90.0;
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

/// A hammer test run as a batch (`MeasurementSettings` with `Excitation.IMPACT`, the anti-alias filter on): a blow at
/// `input_dof` for each of `averages` blocks of `block` samples at `fs`, every mass's displacement recorded.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpactTest {
    pub fs: f64,
    pub block: usize,
    pub averages: usize,
    pub input_dof: usize,
    pub tip_width: f64,   // s
    pub force_level: f64, // times IMPACT_PEAK
}

impl ImpactTest {
    /// The windows' view of it.
    pub fn settings(&self) -> MeasurementSettings {
        MeasurementSettings {
            fs: self.fs,
            block: self.block,
            tip_width: self.tip_width,
        }
    }

    /// The band, and the anti-alias passband (Hz).
    pub fn band(&self) -> f64 {
        AA_CUTOFF * self.fs / 2.0
    }
}

/// Analog samples a recorded one (`oversampling`): enough to resolve every mode and the hammer's blow.
pub fn oversampling(result: &ModalResult, test: &ImpactTest) -> usize {
    let top = result.complex_modes.iter().map(|m| m.fn_hz()).fold(0.0, f64::max);
    let need = (20.0 * top).max(10.0 / test.tip_width);
    ((need / test.fs).ceil() as usize).clamp(MIN_OVERSAMPLE, MAX_OVERSAMPLE)
}

/// Record `c`'s unit noise as the app draws it: the force's, then the sensors' a sample at a time, from the
/// generator seeded `seed` ^ (c + 1)·φ₆₄ (as `live_oma::OwnDraws` keys a mark).
pub fn impact_draws(seed: u64) -> impl FnMut(usize, usize, usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    move |c, len, n| {
        let mut rng = crate::practice::Rng::new(seed ^ ((c as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        let nf = (0..len).map(|_| rng.normal()).collect();
        let nx = (0..len).map(|_| (0..n).map(|_| rng.normal()).collect()).collect();
        (nf, nx)
    }
}

/// The hammer test's blocks, noise-free with their unit noise (`Acquisition.step` until done, then `block`): the
/// chain (linear: friction left out) stepped from rest at R × f_s, a half-sine blow `PRETRIGGER` samples into each
/// record, the force and every displacement through the anti-alias filter and every R-th sample kept; between
/// records the chain rings down for `settle_time`. `draws(c, samples, masses)` gives record c's unit noise.
pub fn impact_blocks(
    system: &ChainSystem,
    result: &ModalResult,
    test: &ImpactTest,
    draws: &mut dyn FnMut(usize, usize, usize) -> (Vec<f64>, Vec<Vec<f64>>),
) -> Vec<crate::live_modal_test::Block> {
    let n = system.n();
    let r = oversampling(result, test);
    let fs_sim = test.fs * r as f64;
    let h = 1.0 / fs_sim;
    let (a, b) = system.state_space();
    let column: Vec<f64> = (0..2 * n).map(|i| b.at(i, test.input_dof)).collect();
    let (phi, g0, g1) = crate::simulator::foh_input_step(&a, &column, None, h);
    let sos = crate::filters::ellip_sos(AA_ORDER, AA_RIPPLE, AA_STOP, test.band(), fs_sim);
    let mut zi = vec![vec![[0.0f64; 2]; sos.len()]; n + 1];
    let mut z = vec![0.0f64; 2 * n];
    let mut u_prev = 0.0;
    // one analog sample: the chain stepped to the force u, then each channel through its filter
    let sample = |u: f64, z: &mut Vec<f64>, zi: &mut [Vec<[f64; 2]>], u_prev: &mut f64| -> Vec<f64> {
        let next: Vec<f64> = (0..2 * n)
            .map(|i| (0..2 * n).map(|j| phi.at(i, j) * z[j]).sum::<f64>() + g0[i] * *u_prev + g1[i] * u)
            .collect();
        *z = next;
        *u_prev = u;
        (0..=n)
            .map(|ch| {
                let mut v = if ch == 0 { u } else { z[ch - 1] };
                for (s, st) in sos.iter().zip(zi[ch].iter_mut()) {
                    let y = s[0] * v + st[0];
                    st[0] = s[1] * v - s[4] * y + st[1];
                    st[1] = s[2] * v - s[5] * y;
                    v = y;
                }
                v
            })
            .collect()
    };
    let settle = (settle_time(result) * fs_sim).round() as usize;
    let analog = test.block * r;
    let blow: Vec<f64> = {
        let width = test.tip_width * fs_sim;
        (0..=(width.ceil() as usize))
            .map(|k| (test.force_level * IMPACT_PEAK * (std::f64::consts::PI * k as f64 / width).sin()).max(0.0))
            .collect()
    };
    let start = PRETRIGGER * r;
    (0..test.averages)
        .map(|c| {
            if c > 0 {
                for _ in 0..settle {
                    sample(0.0, &mut z, &mut zi, &mut u_prev);
                }
            }
            let (mut f, mut x) = (Vec::with_capacity(test.block), Vec::with_capacity(test.block));
            for k in 0..analog {
                let u = if k >= start {
                    blow.get(k - start).copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                let out = sample(u, &mut z, &mut zi, &mut u_prev);
                if k % r == r - 1 {
                    f.push(out[0]);
                    x.push(out[1..].to_vec());
                }
            }
            let (nf, nx) = draws(c, test.block, n);
            crate::live_modal_test::Block { f, x, nf, nx }
        })
        .collect()
}

/// The FRF averaged over the blocks under `processing` (`FrfEstimator.estimate`): H1 or H2 and the coherence at each
/// line up to f_s/2, the last block as measured.
pub fn estimate_blocks(
    blocks: &[crate::live_modal_test::Block],
    settings: &MeasurementSettings,
    processing: &Processing,
    response: Response,
) -> Option<Estimate> {
    let last = blocks.last()?;
    let (w_f, w_x) = block_windows(settings, processing);
    let nb = settings.block;
    let nbins = nb / 2 + 1;
    let s = last.x.first().map_or(0, |r| r.len());
    let rfft = |v: Vec<f64>| -> Vec<c64> {
        let mut a: Vec<c64> = v.into_iter().map(|x| c64::new(x, 0.0)).collect();
        crate::rotor_waterfall::fft(&mut a);
        a.truncate(nbins);
        a
    };
    let (mut sff, mut sxf, mut sxx) = (
        vec![0.0; nbins],
        vec![vec![c64::new(0.0, 0.0); s]; nbins],
        vec![vec![0.0; s]; nbins],
    );
    for b in blocks {
        let (f, x) = add_noise(&b.f, &b.x, &b.nf, &b.nx, processing);
        let big_f = rfft(f.iter().zip(&w_f).map(|(a, w)| a * w).collect());
        for (k, v) in big_f.iter().enumerate() {
            sff[k] += v.norm_sqr();
        }
        for j in 0..s {
            let big_x = rfft(x.iter().zip(&w_x).map(|(r, w)| r[j] * w).collect());
            for k in 0..nbins {
                sxf[k][j] += big_x[k] * big_f[k].conj();
                sxx[k][j] += big_x[k].norm_sqr();
            }
        }
    }
    let h = (0..nbins)
        .map(|k| {
            (0..s)
                .map(|j| match processing.estimator {
                    Estimator::H1 => sxf[k][j] / sff[k],
                    Estimator::H2 => c64::new(sxx[k][j], 0.0) / sxf[k][j].conj(),
                })
                .collect()
        })
        .collect();
    let coherence = (0..nbins)
        .map(|k| (0..s).map(|j| sxf[k][j].norm_sqr() / (sff[k] * sxx[k][j])).collect())
        .collect();
    let (f, x) = add_noise(&last.f, &last.x, &last.nf, &last.nx, processing);
    Some(Estimate {
        freqs: (0..nbins).map(|k| k as f64 * settings.fs / nb as f64).collect(),
        h,
        coherence,
        count: blocks.len(),
        t: (0..nb).map(|k| k as f64 / settings.fs).collect(),
        f,
        x,
        response_window: w_x,
        response,
    })
}

// The trials' plain form (`plain`).
crate::plain_by_name!(Window, Window::from_name);
crate::plain_by_name!(Estimator, Estimator::from_name);
