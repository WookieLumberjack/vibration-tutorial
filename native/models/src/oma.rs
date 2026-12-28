//! Operational (output-only) modal analysis, mirroring `core/oma.py`: the modes from the chain's responses alone, the
//! forces unmeasured.
//!
//! Welch's sums (`WelchSums`), added to block by block as the record grows, give the outputs' cross-spectral matrix
//! G_yy(f) (`Spectra`). Frequency domain decomposition (`fdd`) takes its eigendecomposition at every line (it is
//! Hermitian); s₁'s peaks (`pick_peaks`) give the frequencies and the first singular vectors the shapes; enhanced
//! FDD (`efdd`) the damping, from the autocorrelation of the bell of lines round a peak whose singular vector still
//! looks like the peak's. Covariance-driven SSI (`ssi_cov`) takes the correlations' block Toeplitz matrix's SVD, the
//! observability matrix at every even order and the poles from its shift structure, into a stabilization diagram as
//! LSCF's. `harmonics` crosses out a peak whose band-passed, shape-projected kurtosis is near a sine's 1.5 and whose
//! damping is nil.
//!
//! The decompositions' signs and phases are faer's, not LAPACK's: a shape is compared once `real_shape` has turned
//! its largest entry real and positive, and a pole doesn't depend on them.
//!
//! `hammer_modes` is the virtual modal test's chain run as a batch, Model updating's measurement: the blows on m1
//! (`measurement::impact_blocks`), H1 under the force-exponential window, LSCF's stable poles picked automatically
//! and LSFD's residues, the window's damping taken off.
//!
//! Working on it: `tests/oma.rs` (golden-checked against `tests/golden/oma.json`: the spectra, FDD's singular
//! values and shapes, EFDD's modes, the kurtosis and SSI's poles, on records the Python wrote).

use std::f64::consts::PI;

use faer::{Mat as FMat, c64};

use crate::filters::{butter_sos, irfft, sosfiltfilt};
use crate::identification::{
    IdentifiedMode, MAX_ZETA, Stabilization, classify, find_peaks_prominent, lstsq_real, pole_from,
};
use crate::modal::mac;

pub const TWO_PI: f64 = 2.0 * PI;
pub const PEAK_PROMINENCE: f64 = 0.3; // decades s₁ must rise above its surroundings to be a peak
pub const MAC_MIN: f64 = 0.8; // EFDD: lines whose first singular vector has a MAC with the peak's above this
pub const DECAY_FROM: f64 = 0.9; // EFDD: the extremes and crossings used, from where the envelope is below this...
pub const DECAY_TO: f64 = 0.1; // ... to where it falls below this
pub const MIN_EXTREMES: usize = 3;
pub const HARMONIC_KURTOSIS: f64 = 2.0; // below this a peak's filtered response is more a sine's (1.5) than a mode's
pub const HARMONIC_ZETA: f64 = 0.01; // ... and its damping (a sine's pole has next to none) below this
pub const KURTOSIS_BAND: f64 = 0.03; // the band-pass round a peak: ± this fraction of its frequency, at least the bell

/// The ambient forces' spectrum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Colour {
    White,
    LowPass,
}

impl Colour {
    pub const ALL: [Colour; 2] = [Colour::White, Colour::LowPass];

    pub fn name(self) -> &'static str {
        match self {
            Colour::White => "White",
            Colour::LowPass => "Low-pass",
        }
    }

    pub fn from_name(name: &str) -> Option<Colour> {
        Self::ALL.into_iter().find(|c| c.name() == name)
    }
}

/// The outputs' cross-spectral matrix, one-sided, by Welch's method (Hann window).
#[derive(Clone, Debug, PartialEq)]
pub struct Spectra {
    pub freqs: Vec<f64>,
    pub g: Vec<Vec<c64>>, // per line, n × n row-major, units²/Hz
    pub n: usize,
    pub blocks: usize,
    pub block: usize, // samples
}

impl Spectra {
    pub fn at(&self, line: usize, i: usize, j: usize) -> c64 {
        self.g[line][i * self.n + j]
    }
}

/// The periodic Hann window (scipy's `hann(block, sym=False)`).
pub fn hann(block: usize) -> Vec<f64> {
    (0..block)
        .map(|k| 0.5 - 0.5 * (TWO_PI * k as f64 / block as f64).cos())
        .collect()
}

/// NumPy's `rfft` of a real signal: its lines 0 … n/2.
fn rfft(x: &[f64]) -> Vec<c64> {
    let mut a: Vec<c64> = x.iter().map(|&v| c64::new(v, 0.0)).collect();
    crate::filters::dft(&mut a);
    a.truncate(x.len() / 2 + 1);
    a
}

/// Welch's sums, added to as a record grows (the live OMA run's, block by block): Σ Y Yᴴ over the half-overlapping
/// Hann blocks so far, each block's mean taken off, and where the next block starts.
#[derive(Clone, Debug, PartialEq)]
pub struct WelchSums {
    pub block: usize,
    pub channels: usize,
    pub overlap: f64,
    pub g: Vec<Vec<c64>>, // (lines, n × n), unscaled
    pub count: usize,
    pub next_start: usize,
}

impl WelchSums {
    pub fn new(block: usize, channels: usize, overlap: f64) -> Self {
        Self {
            block,
            channels,
            overlap,
            g: vec![vec![c64::new(0.0, 0.0); channels * channels]; block / 2 + 1],
            count: 0,
            next_start: 0,
        }
    }

    /// Every whole block of the record `y` (samples, each a row of the channels) not yet added: the record so far,
    /// from its start.
    pub fn add(&mut self, y: &[Vec<f64>]) -> &mut Self {
        let hop = ((self.block as f64 * (1.0 - self.overlap)).round() as usize).max(1);
        let w = hann(self.block);
        let n = self.channels;
        while self.next_start + self.block <= y.len() {
            let seg = &y[self.next_start..self.next_start + self.block];
            let spectra: Vec<Vec<c64>> = (0..n)
                .map(|c| {
                    let mean = seg.iter().map(|r| r[c]).sum::<f64>() / self.block as f64;
                    let x: Vec<f64> = seg.iter().zip(&w).map(|(r, w)| (r[c] - mean) * w).collect();
                    rfft(&x)
                })
                .collect();
            for (line, g) in self.g.iter_mut().enumerate() {
                for i in 0..n {
                    for j in 0..n {
                        g[i * n + j] += spectra[i][line] * spectra[j][line].conj();
                    }
                }
            }
            self.count += 1;
            self.next_start += hop;
        }
        self
    }

    /// G_yy(f) = 2 ⟨Y Yᴴ⟩ / (fs Σw²), one-sided, from the blocks so far; None before the first.
    pub fn spectra(&self, fs: f64) -> Option<Spectra> {
        if self.count == 0 {
            return None;
        }
        let w2: f64 = hann(self.block).iter().map(|w| w * w).sum();
        let scale = 2.0 / (fs * w2 * self.count as f64);
        let lines = self.g.len();
        let g: Vec<Vec<c64>> = self
            .g
            .iter()
            .enumerate()
            .map(|(k, g)| {
                let edge = k == 0 || (self.block.is_multiple_of(2) && k == lines - 1);
                let s = if edge { scale / 2.0 } else { scale };
                g.iter().map(|v| v * s).collect()
            })
            .collect();
        let freqs = (0..lines).map(|k| k as f64 * fs / self.block as f64).collect();
        Some(Spectra {
            freqs,
            g,
            n: self.channels,
            blocks: self.count,
            block: self.block,
        })
    }
}

/// G_yy(f) averaged over Hann-windowed blocks (`WelchSums` over the whole record, at least a block long).
pub fn cross_spectra(y: &[Vec<f64>], fs: f64, block: usize, overlap: f64) -> Spectra {
    let channels = y.first().map_or(0, Vec::len);
    let mut sums = WelchSums::new(block.min(y.len()), channels, overlap);
    sums.add(y);
    sums.spectra(fs).expect("a record at least a block long")
}

/// FDD: the cross-spectral matrix's singular values (largest first) and vectors at every line.
#[derive(Clone, Debug, PartialEq)]
pub struct Fdd {
    pub freqs: Vec<f64>,
    pub s: Vec<Vec<f64>>,      // (lines, n), largest first
    pub u: Vec<Vec<Vec<c64>>>, // (lines, columns, n): each singular vector, largest first
}

impl Fdd {
    /// The first singular vector at a line.
    pub fn first(&self, line: usize) -> &[c64] {
        &self.u[line][0]
    }
}

/// The SVD of the cross-spectral matrix at every line (it is Hermitian: an eigendecomposition).
pub fn fdd(spectra: &Spectra) -> Fdd {
    let n = spectra.n;
    let mut s = Vec::with_capacity(spectra.freqs.len());
    let mut u = Vec::with_capacity(spectra.freqs.len());
    for line in 0..spectra.freqs.len() {
        let g = FMat::<c64>::from_fn(n, n, |i, j| spectra.at(line, i, j));
        let evd = crate::numeric::self_adjoint_eigen(g.as_ref()).expect("a Hermitian matrix's eigenvalues");
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|a, b| evd.S()[*b].re.total_cmp(&evd.S()[*a].re));
        s.push(order.iter().map(|&k| evd.S()[k].re.max(0.0)).collect());
        u.push(
            order
                .iter()
                .map(|&k| (0..n).map(|i| evd.U()[(i, k)]).collect())
                .collect(),
        );
    }
    Fdd {
        freqs: spectra.freqs.clone(),
        s,
        u,
    }
}

/// Lines where s₁ peaks in the band, by prominence (decades), at most `max_modes`, lowest first.
pub fn pick_peaks(result: &Fdd, band: (f64, f64), max_modes: usize) -> Vec<usize> {
    let idx: Vec<usize> = (0..result.freqs.len())
        .filter(|&k| result.freqs[k] > 0.0 && result.freqs[k] >= band.0 && result.freqs[k] <= band.1)
        .collect();
    if idx.len() < 3 {
        return vec![];
    }
    let s1: Vec<f64> = idx.iter().map(|&k| result.s[k][0].max(1e-300).log10()).collect();
    let (found, prominences) = find_peaks_prominent(&s1, PEAK_PROMINENCE);
    let mut order: Vec<usize> = (0..found.len()).collect();
    order.sort_by(|a, b| prominences[*b].total_cmp(&prominences[*a]));
    let mut out: Vec<usize> = order.iter().take(max_modes).map(|&p| idx[found[p]]).collect();
    out.sort();
    out
}

/// A complex shape turned so its largest entry is real and positive, scaled to 1.
pub fn real_shape(u: &[c64]) -> Vec<c64> {
    let top = u
        .iter()
        .enumerate()
        .fold(
            (0, -1.0),
            |(k, m), (i, v)| if v.norm() > m { (i, v.norm()) } else { (k, m) },
        )
        .0;
    let d = u[top];
    u.iter().map(|v| v / d).collect()
}

/// A peak's mode by EFDD.
#[derive(Clone, Debug, PartialEq)]
pub struct FddMode {
    pub line: usize,           // the peak's line
    pub peak_hz: f64,          // FDD: the peak's frequency, to the line
    pub shape: Vec<c64>,       // the first singular vector there, largest entry 1
    pub bell: Vec<bool>,       // (lines,): the EFDD bell's lines
    pub fn_hz: f64,            // EFDD (NaN if it couldn't fit the decay)
    pub zeta: f64,             //
    pub lag: Vec<f64>,         // s, the autocorrelation's time axis
    pub correlation: Vec<f64>, // the bell's autocorrelation, 1 at zero lag
    pub extremes: Vec<usize>,  // indices into lag of the extremes fitted
    pub crossings: Vec<f64>,   // s, the zero crossings fitted
}

impl FddMode {
    /// As an `IdentifiedMode` (EFDD's pole, or the peak's undamped one), to match with the exact modes.
    pub fn identified(&self) -> IdentifiedMode {
        let pole = if self.fn_hz.is_finite() {
            pole_from(self.fn_hz, self.zeta)
        } else {
            c64::new(0.0, TWO_PI * self.peak_hz)
        };
        IdentifiedMode {
            pole,
            plus: self.shape.clone(),
            minus: self.shape.iter().map(|v| v.conj()).collect(),
        }
    }
}

/// The least-squares line's slope through (x, y) (`np.polyfit(x, y, 1)[0]`).
fn slope(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let sxy: f64 = x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my)).sum();
    let sxx: f64 = x.iter().map(|a| (a - mx) * (a - mx)).sum();
    sxy / sxx
}

/// The mode at a peak line: its shape, its SDOF bell, and the frequency and damping from the bell's autocorrelation.
pub fn efdd(result: &Fdd, line: usize, mac_min: f64) -> FddMode {
    let u0 = result.first(line);
    let lines = result.freqs.len();
    let mut bell = vec![false; lines];
    bell[line] = true;
    for step in [-1i64, 1] {
        let mut k = line as i64 + step;
        while 0 < k && (k as usize) < lines && mac(result.first(k as usize), u0) >= mac_min {
            bell[k as usize] = true;
            k += step;
        }
    }
    let spectrum: Vec<c64> = (0..lines)
        .map(|k| c64::new(if bell[k] { result.s[k][0] } else { 0.0 }, 0.0))
        .collect();
    let full = irfft(&spectrum, 2 * (lines - 1));
    let dt = 1.0 / (2.0 * result.freqs[lines - 1]);
    let r0 = full[0];
    let r: Vec<f64> = full[..full.len() / 2].iter().map(|v| v / r0).collect();
    let lag: Vec<f64> = (0..r.len()).map(|k| k as f64 * dt).collect();
    let peak = result.freqs[line];
    let shape = real_shape(u0);
    // the extremes of |r|, alternate signs, between DECAY_FROM and DECAY_TO of the start
    let mag: Vec<f64> = r.iter().map(|v| v.abs()).collect();
    let mut ext: Vec<usize> = (1..mag.len().saturating_sub(1))
        .filter(|&i| mag[i] >= mag[i - 1] && mag[i] > mag[i + 1])
        .collect();
    if let Some(end) = ext.iter().position(|&i| mag[i] < DECAY_TO) {
        ext.truncate(end);
    }
    ext.retain(|&i| mag[i] <= DECAY_FROM);
    let mode = |fn_hz, zeta, extremes, crossings| FddMode {
        line,
        peak_hz: peak,
        shape: shape.clone(),
        bell: bell.clone(),
        fn_hz,
        zeta,
        lag: lag.clone(),
        correlation: r.clone(),
        extremes,
        crossings,
    };
    if ext.len() < MIN_EXTREMES {
        return mode(f64::NAN, f64::NAN, ext, vec![]);
    }
    let (lo, hi) = (lag[ext[0]], lag[ext[ext.len() - 1]]);
    let reach = lo - 0.5 * (hi - lo) / ext.len() as f64;
    let cross: Vec<f64> = (0..r.len() - 1)
        .filter(|&i| r[i].is_sign_negative() != r[i + 1].is_sign_negative())
        .map(|i| lag[i] + dt * r[i] / (r[i] - r[i + 1]))
        .filter(|c| *c >= reach && *c <= hi)
        .collect();
    if cross.len() < 2 {
        return mode(f64::NAN, f64::NAN, ext, cross);
    }
    let counted: Vec<f64> = (0..cross.len()).map(|k| k as f64).collect();
    let half_period = slope(&counted, &cross);
    let at: Vec<f64> = ext.iter().map(|&i| lag[i]).collect();
    let logs: Vec<f64> = ext.iter().map(|&i| mag[i].ln()).collect();
    let sigma = -slope(&at, &logs);
    let wd = PI / half_period;
    let wn = wd.hypot(sigma);
    mode(wn / TWO_PI, sigma / wn, ext, cross)
}

/// EFDD at each peak line, the highest first; a peak inside a higher one's bell is that mode again (a ripple on its
/// s₁) and is dropped. Lowest frequency first.
pub fn identify(result: &Fdd, lines: &[usize], mac_min: f64) -> Vec<FddMode> {
    let mut sorted = lines.to_vec();
    sorted.sort_by(|a, b| result.s[*b][0].total_cmp(&result.s[*a][0]));
    let mut modes: Vec<FddMode> = Vec::new();
    for line in sorted {
        if !modes.iter().any(|m| m.bell[line]) {
            modes.push(efdd(result, line, mac_min));
        }
    }
    modes.sort_by_key(|m| m.line);
    modes
}

/// E[q⁴]/E[q²]² of the response projected on `shape` and band-passed over freq_hz ± half_width (at least
/// KURTOSIS_BAND of it): 3 for a mode's random response, 1.5 for a sine. `y` is (samples, channels).
pub fn kurtosis(y: &[Vec<f64>], fs: f64, shape: &[c64], freq_hz: f64, half_width: f64) -> f64 {
    let half = half_width.max(KURTOSIS_BAND * freq_hz);
    let (lo, hi) = ((freq_hz - half).max(1e-3 * fs), (freq_hz + half).min(0.49 * fs));
    if lo >= hi {
        return f64::NAN;
    }
    let q: Vec<c64> = y
        .iter()
        .map(|row| row.iter().zip(shape).map(|(v, s)| *v * s.conj()).sum())
        .collect();
    let qq: c64 = q.iter().map(|v| v * v).sum();
    let turn = c64::from_polar(1.0, -qq.arg() / 2.0);
    let q: Vec<f64> = q.iter().map(|v| (v * turn).re).collect();
    let x = sosfiltfilt(&butter_sos(4, &[lo, hi], fs), &q);
    let cut = x.len() / 20;
    let x = &x[cut..x.len() - cut];
    let n = x.len() as f64;
    let m2 = x.iter().map(|v| v * v).sum::<f64>() / n;
    if m2 > 0.0 {
        x.iter().map(|v| v.powi(4)).sum::<f64>() / n / (m2 * m2)
    } else {
        f64::NAN
    }
}

/// The kurtosis at each FDD mode: below HARMONIC_KURTOSIS, a harmonic rather than a mode.
pub fn harmonic_flags(y: &[Vec<f64>], fs: f64, result: &Fdd, modes: &[FddMode]) -> Vec<f64> {
    let df = result.freqs[1] - result.freqs[0];
    modes
        .iter()
        .map(|m| {
            let first = m.bell.iter().position(|b| *b).expect("the peak's line");
            let last = m.bell.iter().rposition(|b| *b).expect("the peak's line");
            let half = 0.5 * (last - first + 1) as f64 * df;
            kurtosis(y, fs, &m.shape, m.peak_hz, half)
        })
        .collect()
}

/// Which peaks (or poles) are harmonics: a kurtosis below HARMONIC_KURTOSIS and almost no damping. A sine inside a
/// mode's filtered band lowers the mode's kurtosis too, but the mode keeps its damping.
pub fn harmonics(zetas: &[f64], kurt: &[f64]) -> Vec<bool> {
    zetas
        .iter()
        .zip(kurt)
        .map(|(z, k)| k.is_finite() && *k < HARMONIC_KURTOSIS && !(z.is_finite() && *z >= HARMONIC_ZETA))
        .collect()
}

/// The SSI poles at every order (as LSCF's), with each pole's shape.
#[derive(Clone, Debug, PartialEq)]
pub struct SsiStabilization {
    pub stab: Stabilization,
    pub shapes: Vec<Vec<Vec<c64>>>, // per order, per pole, its shape (n)
}

/// R_i = mean of y_{k+i} y_kᵀ for i = 0 … lags − 1, each n × n row-major.
pub fn correlations(y: &[Vec<f64>], lags: usize) -> Vec<Vec<f64>> {
    let (rows, n) = (y.len(), y.first().map_or(0, Vec::len));
    let means: Vec<f64> = (0..n)
        .map(|c| y.iter().map(|r| r[c]).sum::<f64>() / rows as f64)
        .collect();
    let y: Vec<Vec<f64>> = y
        .iter()
        .map(|r| r.iter().zip(&means).map(|(v, m)| v - m).collect())
        .collect();
    (0..lags)
        .map(|i| {
            let mut r = vec![0.0; n * n];
            for k in 0..rows - i {
                for a in 0..n {
                    for b in 0..n {
                        r[a * n + b] += y[k + i][a] * y[k][b];
                    }
                }
            }
            r.iter().map(|v| v / (rows - i) as f64).collect()
        })
        .collect()
}

/// Covariance-driven SSI at every even order 2 … max_order, `rows` block rows.
pub fn ssi_cov(y: &[Vec<f64>], fs: f64, rows: usize, max_order: usize, band: (f64, f64)) -> SsiStabilization {
    let n = y.first().map_or(0, Vec::len);
    let r = correlations(y, 2 * rows);
    // T[a, b] = R_{rows + a − b}: lags 1 … 2 rows − 1
    let t = FMat::<f64>::from_fn(rows * n, rows * n, |i, j| {
        let (a, b) = (i / n, j / n);
        r[rows + a - b][(i % n) * n + j % n]
    });
    let svd = t.thin_svd().expect("the Toeplitz matrix's SVD");
    let (u, s) = (svd.U(), svd.S());
    let top = max_order.min(n * (rows - 1));
    let (lo, hi) = band;
    let mut stab = Stabilization {
        orders: vec![],
        poles: vec![],
        status: vec![],
        runs: vec![],
        band,
    };
    let mut shapes = Vec::new();
    for p in (2..=top).step_by(2) {
        let o = FMat::<f64>::from_fn(rows * n, p, |i, j| u[(i, j)] * s[j].sqrt());
        let above = FMat::<f64>::from_fn(rows * n - n, p, |i, j| o[(i, j)]);
        let below = FMat::<f64>::from_fn(rows * n - n, p, |i, j| o[(i + n, j)]);
        let a = lstsq_real(&above, &below);
        let e = a.eigen().expect("the state matrix's eigenvalues");
        let mut found: Vec<(c64, Vec<c64>)> = Vec::new();
        for k in 0..p {
            let mu = e.S()[k];
            if mu.norm() == 0.0 {
                continue;
            }
            let lam = mu.ln() * fs;
            let phi: Vec<c64> = (0..n)
                .map(|i| (0..p).map(|j| e.U()[(j, k)] * o[(i, j)]).sum())
                .collect();
            let f = lam.norm() / TWO_PI;
            if lam.im > 0.0 && lam.re < 0.0 && f >= lo && f <= hi && -lam.re / lam.norm() <= MAX_ZETA {
                found.push((lam, phi));
            }
        }
        found.sort_by(|a, b| a.0.norm().total_cmp(&b.0.norm()));
        let lam: Vec<c64> = found.iter().map(|f| f.0).collect();
        let (st, run) = classify(&lam, stab.poles.last(), stab.runs.last());
        stab.orders.push(p);
        stab.poles.push(lam);
        stab.status.push(st);
        stab.runs.push(run);
        shapes.push(found.into_iter().map(|f| f.1).collect());
    }
    SsiStabilization { stab, shapes }
}

/// The picked poles (order, index) as modes, lowest first, each shape scaled to its largest entry.
pub fn ssi_modes(ssi: &SsiStabilization, picked: &[(usize, usize)]) -> Vec<IdentifiedMode> {
    let mut out: Vec<IdentifiedMode> = picked
        .iter()
        .map(|&(order, i)| {
            let k = ssi
                .stab
                .orders
                .iter()
                .position(|o| *o == order)
                .expect("an order fitted");
            let phi = real_shape(&ssi.shapes[k][i]);
            IdentifiedMode {
                pole: ssi.stab.poles[k][i],
                minus: phi.iter().map(|v| v.conj()).collect(),
                plus: phi,
            }
        })
        .collect();
    out.sort_by(|a, b| a.fn_hz().total_cmp(&b.fn_hz()));
    out
}

pub const HAMMER_BLOCK: usize = 2048;
pub const HAMMER_AVERAGES: usize = 5;
pub const HAMMER_NOISE: f64 = 0.01; // the response's noise, of each channel's peak
pub const HAMMER_ORDER: usize = 30;

/// The virtual modal test's way to the modes (`hammer_modes`): blows on m1 at `fs`, the force and the displacements
/// measured, H1 averaged under the force-exponential window, LSCF's stable poles picked automatically and LSFD's
/// residues, the window's damping taken off. The modes by frequency, and the force window's time constant (s).
/// `draws` gives each record's unit noise (`measurement::impact_draws`).
pub fn hammer_modes(
    system: &crate::chain::ChainSystem,
    result: &crate::modal::ModalResult,
    fs: f64,
    draws: &mut dyn FnMut(usize, usize, usize) -> (Vec<f64>, Vec<Vec<f64>>),
) -> crate::Result<(Vec<IdentifiedMode>, f64)> {
    use crate::measurement::{
        Estimator, ImpactTest, Processing, Response, Window, estimate_blocks, impact_blocks, to_receptance,
    };
    let linear = system.linear();
    let test = ImpactTest {
        fs,
        block: HAMMER_BLOCK,
        averages: HAMMER_AVERAGES,
        input_dof: 0,
        tip_width: 0.05,
        force_level: 1.0,
    };
    let processing = Processing {
        window: Window::ForceExponential,
        exp_end: 0.05,
        estimator: Estimator::H1,
        force_noise: 0.0,
        response_noise: HAMMER_NOISE,
    };
    let blocks = impact_blocks(&linear, result, &test, draws);
    let est = estimate_blocks(&blocks, &test.settings(), &processing, Response::Displacement).expect("every block in");
    let h = to_receptance(&est.freqs, &est.h, Response::Displacement);
    let band = (0.0, test.band());
    let stab = crate::identification::lscf(&est.freqs, &h, band, HAMMER_ORDER, true);
    let poles: Vec<c64> = crate::identification::auto_select(&stab)
        .into_iter()
        .map(|(o, i)| stab.pole(o, i))
        .collect();
    let ident = crate::identification::lsfd(&est.freqs, &h, band, &poles, true);
    let tau = processing.exp_tau(&test.settings());
    let mut modes = ident.shifted(1.0 / tau).modes;
    modes.sort_by(|a, b| a.fn_hz().total_cmp(&b.fn_hz()));
    Ok((modes, tau))
}

// The trials' plain form (`plain`).
crate::plain_by_name!(Colour, [Colour::White, Colour::LowPass]);
