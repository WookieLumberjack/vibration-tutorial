//! Signals and spectra, `core/signals.py`, which this mirrors: the windows and what each does to a line, the
//! window's spectrum about a line, a record's averaged spectrum (Welch), the line a tone reads on, a seismic
//! sensor on a moving case, a sensor's mass on the mode it measures, and the anti-alias filter. A sine's phasor fitted
//! by least squares (`phasor`) is here too: every stepped sine and dwell is measured so (the recorder's).
//!
//! Not ported: the Python's analog `Source`, `sample` and `spectrogram`, which Signals & spectra's page doesn't use
//! (its live run, `live_signals`, samples a body and takes the spectrogram block by block).
//!
//! The windows are periodic (the DFT's own period), as analyzers use them; a block is a power of two long, as the
//! page's are, so `rotor_waterfall::fft` takes it.

use faer::c64;
use vib_kernels::linalg::Mat;

use crate::oscillator::TWO_PI;
use crate::rotor_waterfall::fft;

/// The anti-alias filter's corner is f_s/2.56, as analyzers set it.
pub const FILTER_RATIO: f64 = 2.56;
/// Its poles (a Butterworth).
pub const FILTER_POLES: usize = 8;

/// scipy's flat top window's cosine terms.
const FLAT_TOP: [f64; 5] = [0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Window {
    Rectangular,
    Hann,
    FlatTop,
}

crate::plain_by_name!(Window, [Window::Rectangular, Window::Hann, Window::FlatTop]);

pub const WINDOWS: [Window; 3] = [Window::Rectangular, Window::Hann, Window::FlatTop];

impl Window {
    pub fn name(self) -> &'static str {
        match self {
            Window::Rectangular => "Rectangular (none)",
            Window::Hann => "Hann",
            Window::FlatTop => "Flat top",
        }
    }

    pub fn from_name(name: &str) -> Option<Window> {
        WINDOWS.into_iter().find(|w| w.name() == name)
    }
}

/// Where a tone at `freq` shows after sampling at fs: folded into 0 … f_s/2.
pub fn apparent(freq: f64, fs: f64) -> f64 {
    let f = freq.abs() % fs;
    if f > fs / 2.0 { fs - f } else { f }
}

/// The window's n points, periodic (the DFT's own period).
pub fn window(kind: Window, n: usize) -> Vec<f64> {
    let terms: &[f64] = match kind {
        Window::Rectangular => return vec![1.0; n],
        Window::Hann => &[0.5, 0.5],
        Window::FlatTop => &FLAT_TOP,
    };
    // scipy's general cosine on n + 1 points from −π to π, the last dropped
    (0..n)
        .map(|k| {
            let x = -std::f64::consts::PI + TWO_PI * k as f64 / n as f64;
            terms.iter().enumerate().map(|(j, a)| a * (j as f64 * x).cos()).sum()
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindowProps {
    /// The mean of w: a tone on a line reads this fraction of its amplitude.
    pub coherent_gain: f64,
    /// The equivalent noise bandwidth, in lines: N Σw²/(Σw)².
    pub enbw: f64,
    /// The loss for a tone half-way between lines (dB).
    pub scalloping_db: f64,
    /// The highest sidelobe, below the main lobe (dB).
    pub sidelobe_db: f64,
    /// The main lobe's half-width to its first null, in lines.
    pub main_lobe: f64,
}

/// What the window does to a line, worked out from its n points.
pub fn window_props(kind: Window, n: usize) -> WindowProps {
    let w = window(kind, n);
    let sum: f64 = w.iter().sum();
    let sq: f64 = w.iter().map(|v| v * v).sum();
    let half = w
        .iter()
        .enumerate()
        .map(|(k, &v)| v * c64::cis(-std::f64::consts::PI * k as f64 / n as f64))
        .fold(c64::new(0.0, 0.0), |a, b| a + b)
        .norm()
        / sum;
    let (bins, level) = kernel(kind, 12.0, n, 64);
    let start = bins.iter().position(|&b| b >= 0.0).expect("bins from 0");
    let (b, level) = (&bins[start..], &level[start..]);
    let lin: Vec<f64> = level.iter().map(|l| 10f64.powf(l / 20.0)).collect();
    // the first null: the first local minimum away from 0
    let null = (1..lin.len() - 1)
        .find(|&i| lin[i] <= lin[i - 1] && lin[i] <= lin[i + 1])
        .expect("a null within 12 lines");
    let side = level[null..].iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
    WindowProps {
        coherent_gain: sum / n as f64,
        enbw: n as f64 * sq / (sum * sum),
        scalloping_db: 20.0 * half.log10(),
        sidelobe_db: side,
        main_lobe: b[null],
    }
}

/// The window's spectrum about a line, |W(f)|/W(0) in dB, against the offset in lines (−span … span): its n points
/// padded `pad` times.
pub fn kernel(kind: Window, span: f64, n: usize, pad: usize) -> (Vec<f64>, Vec<f64>) {
    let w = window(kind, n);
    let sum: f64 = w.iter().sum();
    let total = n * pad;
    let mut a = vec![c64::new(0.0, 0.0); total];
    for (z, &v) in a.iter_mut().zip(&w) {
        z.re = v;
    }
    fft(&mut a);
    let (mut bins, mut level) = (Vec::new(), Vec::new());
    for i in 0..total {
        let bin = (i as f64 - (total / 2) as f64) / pad as f64;
        if bin.abs() <= span {
            let mag = a[(i + total / 2) % total].norm() / sum; // fftshift
            bins.push(bin);
            level.push(20.0 * mag.max(1e-12).log10());
        }
    }
    (bins, level)
}

/// An averaged spectrum: the lines' frequencies, the peak amplitude (averaged as power: √⟨|X|²⟩ scaled), the
/// one-sided PSD (units²/Hz), the blocks averaged and the lines' spacing.
#[derive(Clone, Debug, PartialEq)]
pub struct Spectrum {
    pub freqs: Vec<f64>,
    pub amplitude: Vec<f64>,
    pub psd: Vec<f64>,
    pub blocks: usize,
    pub df: f64,
}

/// Samples between the starts of blocks of `block` overlapping by `overlap` (0 … <1).
pub fn block_step(block: usize, overlap: f64) -> usize {
    ((block as f64 * (1.0 - overlap)).round_ties_even() as usize).max(1)
}

/// Samples for `averages` blocks of `block` samples overlapping by `overlap` (0 … <1).
pub fn blocks_needed(block: usize, averages: usize, overlap: f64) -> usize {
    block + averages.saturating_sub(1) * block_step(block, overlap)
}

/// |X|² of one block windowed by w: the line powers an average adds up.
pub fn block_power(x: &[f64], w: &[f64]) -> Vec<f64> {
    let mut a: Vec<c64> = x.iter().zip(w).map(|(x, w)| c64::new(x * w, 0.0)).collect();
    fft(&mut a);
    a[..w.len() / 2 + 1].iter().map(|z| z.norm_sqr()).collect()
}

/// Averaged line powers (`block_power`'s mean) as a peak amplitude spectrum and a one-sided PSD.
pub fn scaled(power: &[f64], fs: f64, w: &[f64], blocks: usize) -> Spectrum {
    let block = w.len();
    let sum: f64 = w.iter().sum();
    let sq: f64 = w.iter().map(|v| v * v).sum();
    let last = power.len() - 1;
    let one_sided = |i: usize| {
        if i == 0 || (i == last && block.is_multiple_of(2)) {
            1.0
        } else {
            2.0
        }
    };
    Spectrum {
        freqs: (0..power.len()).map(|k| k as f64 * fs / block as f64).collect(),
        // 2|X|/Σw: a tone on a line reads its amplitude
        amplitude: power
            .iter()
            .enumerate()
            .map(|(i, p)| p.sqrt() * one_sided(i) / sum)
            .collect(),
        psd: power
            .iter()
            .enumerate()
            .map(|(i, p)| p * one_sided(i) / (fs * sq))
            .collect(),
        blocks,
        df: fs / block as f64,
    }
}

/// Averaged spectra of x over blocks of `block` samples (Welch): the peak amplitude and the PSD; None if the
/// record is shorter than one block.
pub fn spectrum(x: &[f64], fs: f64, block: usize, kind: Window, overlap: f64) -> Option<Spectrum> {
    let w = window(kind, block);
    let step = block_step(block, overlap);
    let mut power = vec![0.0; block / 2 + 1];
    let mut count = 0;
    let mut s = 0;
    while s + block <= x.len() {
        for (p, q) in power.iter_mut().zip(block_power(&x[s..s + block], &w)) {
            *p += q;
        }
        count += 1;
        s += step;
    }
    if count == 0 {
        return None;
    }
    power.iter_mut().for_each(|p| *p /= count as f64);
    Some(scaled(&power, fs, &w, count))
}

/// (the line nearest an apparent frequency, the amplitude the largest of it and its neighbors reads).
pub fn nearest_line_reading(spec: &Spectrum, freq: f64) -> (f64, f64) {
    let size = spec.freqs.len();
    let i = ((freq / spec.df).round_ties_even().max(0.0) as usize).min(size - 1);
    let (lo, hi) = (i.saturating_sub(1), (i + 2).min(size));
    let mut j = lo;
    for k in lo..hi {
        if spec.amplitude[k] > spec.amplitude[j] {
            j = k;
        }
    }
    (spec.freqs[j], spec.amplitude[j])
}

// ------------------------------------------------------------------------------------------------ transducers

/// A seismic sensor on a moving case at r = f/f_n: (accelerometer, seismometer, phase in degrees). The mass's motion
/// relative to the case over the case's is r²/(1 − r² + 2iζr): as an accelerometer it reads 1/(…), flat well below
/// f_n; as a seismometer r²/(…), flat well above. The phase is the accelerometer's lag.
pub fn base_excited(r: f64, zeta: f64) -> (f64, f64, f64) {
    let d = c64::new(1.0 - r * r, 2.0 * zeta * r);
    if d == c64::new(0.0, 0.0) {
        return (f64::INFINITY, f64::INFINITY, f64::NAN); // undamped at resonance: NumPy's 1/0
    }
    let acc = c64::new(1.0, 0.0) / d;
    (acc.norm(), (r * r / d).norm(), -acc.arg().to_degrees())
}

/// The frequency ratio r up to which (accelerometer) or from which (seismometer) the reading stays within
/// ± `tolerance` of the truth: on NumPy's geomspace(1e-3, 1e3, 200001).
pub fn usable_band(zeta: f64, tolerance: f64, accelerometer: bool) -> f64 {
    const N: usize = 200_001;
    let r = |i: usize| match i {
        0 => 1e-3,
        i if i == N - 1 => 1e3,
        i => 10f64.powf(i as f64 * (6.0 / (N - 1) as f64) - 3.0),
    };
    let bad = |i: usize| {
        let (acc, seis, _) = base_excited(r(i), zeta);
        (if accelerometer { acc } else { seis } - 1.0).abs() > tolerance
    };
    if accelerometer {
        (0..N).find(|&i| bad(i)).map_or(f64::INFINITY, r)
    } else {
        (0..N).rev().find(|&i| bad(i)).map_or(0.0, |i| r((i + 1).min(N - 1)))
    }
}

/// A mode's frequency with a sensor of `sensor_mass` added where the mode's modal mass (scaled to a unit motion
/// there) is `modal_mass`: f √(m/(m + m_s)), its stiffness unchanged.
pub fn mass_loaded(natural_hz: f64, modal_mass: f64, sensor_mass: f64) -> f64 {
    natural_hz * (modal_mass / (modal_mass + sensor_mass)).sqrt()
}

/// An anti-alias filter's state space (A, b, c): a Butterworth of `poles` poles, its corner at f_s/`ratio`, unit
/// gain at 0 Hz; scipy's realization (`butter` then `zpk2ss`: the controller form of its denominator).
pub fn anti_alias(fs: f64, poles: usize, ratio: f64) -> (Mat, Vec<f64>, Vec<f64>) {
    let wc = TWO_PI * fs / ratio;
    // the denominator, Π (s − p), its poles −wc e^{iπm/2n} for m = −n+1, −n+3, …, n−1
    let mut den = vec![c64::new(1.0, 0.0)];
    for j in 0..poles {
        let m = -(poles as f64) + 1.0 + 2.0 * j as f64;
        let p = -wc * c64::cis(std::f64::consts::PI * m / (2.0 * poles as f64));
        let mut next = den.clone();
        next.push(c64::new(0.0, 0.0));
        for (k, d) in den.iter().enumerate() {
            next[k + 1] -= d * p;
        }
        den = next;
    }
    let mut a = Mat::zeros(poles, poles);
    for j in 0..poles {
        a.set(0, j, -den[j + 1].re);
    }
    for i in 1..poles {
        a.set(i, i - 1, 1.0);
    }
    let mut b = vec![0.0; poles];
    b[0] = 1.0;
    let mut c = vec![0.0; poles];
    c[poles - 1] = wc.powi(poles as i32);
    (a, b, c)
}

/// The sine in `y` at `freq_hz` as a phasor c (y ≈ Re(c e^(iωt)) + a constant), fitted by least squares, and the
/// rms of what's left: (c, rest). A fit, not a Fourier sum, so the samples needn't make whole turns.
pub fn phasor(t: &[f64], y: &[f64], freq_hz: f64) -> (c64, f64) {
    let w = TWO_PI * freq_hz;
    let phase: Vec<f64> = t.iter().map(|t| w * t).collect();
    phasor_on(&phase, y)
}

/// `phasor` against a drive's own phase φ at each sample rather than the time: y ≈ Re(c e^(iφ)) + a constant, c
/// referred to the drive (a live model's, carried step to step; `core/signals.phasors_on` for one signal).
pub fn phasor_on(phase: &[f64], y: &[f64]) -> (c64, f64) {
    let basis = |p: f64| [p.cos(), p.sin(), 1.0];
    // The normal equations, BᵀB a = Bᵀy, solved by Gaussian elimination with partial pivoting.
    let mut m = [[0.0; 4]; 3];
    for (&pi, &yi) in phase.iter().zip(y) {
        let b = basis(pi);
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += b[i] * b[j];
            }
            m[i][3] += b[i] * yi;
        }
    }
    let coef = solve3(m);
    let rest = if phase.is_empty() {
        0.0
    } else {
        let sq: f64 = phase
            .iter()
            .zip(y)
            .map(|(&pi, &yi)| {
                let b = basis(pi);
                let r = yi - (coef[0] * b[0] + coef[1] * b[1] + coef[2] * b[2]);
                r * r
            })
            .sum();
        (sq / phase.len() as f64).sqrt()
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
