//! Random vibration of the chain, ported from `core/random_vibration.py`: a random input given by its spectrum, and
//! the response's spectrum, RMS and statistics.
//!
//! A flat band-limited PSD (a force on one mass or on every mass, N²/Hz, or the base's acceleration, g²/Hz, the
//! chain then relative to the base) drives the chain; the response's PSD is H G Hᴴ (`response_psd`) on a grid packed
//! round each mode's half-power band (`frequency_grid`), its cumulative RMS shows which modes make it up, and Miles'
//! equation estimates each mode's share (`miles`, combined by SRSS). A live run's input has Butterworth `edges` and
//! is made from white knots `step` apart (`noise`): `RandomInput::psd` is then what that makes, so everything here is
//! the truth for the run. Rice's rates come from the PSD's spectral moments (`rice`), the largest peak over a stretch
//! from Davenport and Vanmarcke, and the peaks' heights from Rice's distribution (`peak_pdf`).
//!
//! The Python's record path (`simulate`, `synthesize`, `welch`, `upsampled`, `record_statistics`) isn't ported: the
//! live page counts its own run's samples (`view_models/live_random.py`).
//!
//! Working on it: `tests/random_vibration.rs` checks every function here against `tests/golden/random_vibration.json`.

use faer::linalg::solvers::Solve;
use faer::{Mat as FMat, c64};

use crate::Result;
use crate::chain::ChainSystem;
use crate::modal::{ModalResult, modal_analysis};
use crate::noise::{Shaping, butterworth, sinc};
use crate::numeric::{erf, erfc, trapezoid};
use crate::oscillator::TWO_PI;

pub const G: f64 = 9.80665; // m/s² per g
pub const GRID_POINTS: usize = 4000; // uniform lines across the band
pub const MODE_POINTS: usize = 401; // more across each mode's ±MODE_REACH half-power widths
pub const MODE_REACH: f64 = 25.0;
pub const BLOCKS: [usize; 10] = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]; // Welch's
pub const SKIRT_DB: f64 = 80.0; // dB: a band's skirts (with Butterworth edges) are followed down this far
pub const EULER: f64 = std::f64::consts::EULER_GAMMA;
pub const LEVELS: [f64; 3] = [1.0, 2.0, 3.0]; // σ levels whose exceedances are compared
pub const SETTLE_TOL: f64 = 1e-3; // transient left when a measurement starts (`measurement.SETTLE_TOL`)
pub const MAX_SETTLE: f64 = 300.0; // s

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Input {
    ForceOne,
    ForceAll,
    Base,
}

crate::plain_by_name!(Input, [Input::ForceOne, Input::ForceAll, Input::Base]);

pub const INPUTS: [Input; 3] = [Input::ForceOne, Input::ForceAll, Input::Base];

impl Input {
    pub fn name(self) -> &'static str {
        match self {
            Input::ForceOne => "Force on one mass",
            Input::ForceAll => "Force on every mass",
            Input::Base => "Base acceleration",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Quantity {
    Displacement,
    Acceleration,
    Spring,
}

crate::plain_by_name!(
    Quantity,
    [Quantity::Displacement, Quantity::Acceleration, Quantity::Spring]
);

pub const QUANTITIES: [Quantity; 3] = [Quantity::Displacement, Quantity::Acceleration, Quantity::Spring];

impl Quantity {
    pub fn name(self) -> &'static str {
        match self {
            Quantity::Displacement => "Displacement",
            Quantity::Acceleration => "Acceleration",
            Quantity::Spring => "Spring force",
        }
    }
}

/// Flat at `level` (N²/Hz for a force, g²/Hz for the base) from f_lo to f_hi (Hz); `mass` is ForceOne's; `edges`
/// Butterworth poles at each of the band's edges (a live run's; 0: flat, nothing outside); `step` s between the white
/// knots of a live run's FOH input (0: none).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RandomInput {
    pub kind: Input,
    pub level: f64,
    pub f_lo: f64,
    pub f_hi: f64,
    pub mass: usize,
    pub edges: usize,
    pub step: f64,
}

impl Default for RandomInput {
    fn default() -> Self {
        Self {
            kind: Input::Base,
            level: 0.01,
            f_lo: 0.0,
            f_hi: 10.0,
            mass: 0,
            edges: 0,
            step: 0.0,
        }
    }
}

impl RandomInput {
    /// The input, checked as `RandomInput.__post_init__` checks it.
    pub fn checked(self) -> Result<Self> {
        if self.level.is_nan() || self.level <= 0.0 {
            return Err("the level must be positive".into());
        }
        if self.f_lo.is_nan() || self.f_hi.is_nan() || self.f_lo < 0.0 || self.f_lo >= self.f_hi {
            return Err("the band needs 0 ≤ f_lo < f_hi".into());
        }
        if self.edges > 0 && self.kind == Input::Base && self.f_lo <= 0.0 {
            return Err("a shaken base needs a band from above 0 Hz: below it, the base would wander off".into());
        }
        Ok(self)
    }

    /// The level in SI: N²/Hz, or (m/s²)²/Hz.
    pub fn si_level(&self) -> f64 {
        if self.kind == Input::Base {
            self.level * G * G
        } else {
            self.level
        }
    }

    /// The band's filter (`band_filter`), with `edges`.
    pub fn filter(&self) -> Option<Shaping> {
        (self.edges > 0).then(|| band_filter(self))
    }

    /// The one-sided PSD in SI at each f: flat across the band, or, with `edges`, the band's filter's |B|² times
    /// the knots' sinc⁴(f h).
    pub fn psd(&self, f: &[f64]) -> Vec<f64> {
        match self.filter() {
            None => f
                .iter()
                .map(|&x| {
                    if x >= self.f_lo && x <= self.f_hi {
                        self.si_level()
                    } else {
                        0.0
                    }
                })
                .collect(),
            Some(b) => f
                .iter()
                .map(|&x| {
                    let knots = if self.step != 0.0 {
                        sinc(x * self.step).powi(4)
                    } else {
                        1.0
                    };
                    self.si_level() * b.gain(x) * knots
                })
                .collect(),
        }
    }

    /// The input's RMS: N, or g for the base (the flat band's: its nominal one, with `edges`).
    pub fn rms(&self) -> f64 {
        (self.level * (self.f_hi - self.f_lo)).sqrt()
    }

    /// The frequencies (Hz) the input reaches: the band, or with `edges` its skirts too, down to SKIRT_DB.
    pub fn reach(&self) -> (f64, f64) {
        if self.edges == 0 {
            return (self.f_lo, self.f_hi);
        }
        let spread = 10f64.powf(SKIRT_DB / (20.0 * self.edges as f64));
        (self.f_lo / spread, self.f_hi * spread)
    }

    /// Each independent input's force on the masses per unit of it: a column each, as rows of n.
    pub fn patterns(&self, system: &ChainSystem) -> Result<Vec<Vec<f64>>> {
        let n = system.n();
        Ok(match self.kind {
            Input::ForceOne => {
                if self.mass >= n {
                    return Err("the force's mass isn't on the chain".into());
                }
                let mut b = vec![0.0; n];
                b[self.mass] = 1.0;
                vec![b]
            }
            Input::ForceAll => (0..n)
                .map(|j| (0..n).map(|i| if i == j { 1.0 } else { 0.0 }).collect())
                .collect(),
            Input::Base => vec![system.masses().iter().map(|m| -m).collect()],
        })
    }
}

/// A response: a mass's displacement or acceleration, or a spring's force (element `index`, 0 the ground's).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Output {
    pub quantity: Quantity,
    pub index: usize,
}

impl Default for Output {
    fn default() -> Self {
        Self {
            quantity: Quantity::Acceleration,
            index: 0,
        }
    }
}

impl Output {
    pub fn unit(&self) -> &'static str {
        match self.quantity {
            Quantity::Displacement => "m",
            Quantity::Acceleration => "g",
            Quantity::Spring => "N",
        }
    }

    /// SI to the output's unit.
    pub fn scale(&self) -> f64 {
        if self.quantity == Quantity::Acceleration {
            1.0 / G
        } else {
            1.0
        }
    }

    /// The displacements' (or accelerations') combination this output reads.
    pub fn row(&self, system: &ChainSystem) -> Result<Vec<f64>> {
        let n = system.n();
        let i = self.index;
        if i >= n {
            return Err("the output isn't on the chain".into());
        }
        let mut r = vec![0.0; n];
        if self.quantity == Quantity::Spring {
            r[i] = system.stiffness()[i];
            if i > 0 {
                r[i - 1] = -system.stiffness()[i];
            }
        } else {
            r[i] = 1.0;
        }
        Ok(r)
    }
}

/// The band's filter as states (`noise::butterworth`): Butterworth low-pass of `edges` poles at f_hi, and high-pass
/// at f_lo if it's above 0, unit gain across the band.
pub fn band_filter(inp: &RandomInput) -> Shaping {
    butterworth(inp.edges, inp.f_hi, inp.f_lo).expect("a band with edges")
}

/// |B(i2πf)|², the band's filter's power gain at f (Hz).
pub fn band_gain(inp: &RandomInput, f: &[f64]) -> Vec<f64> {
    let b = band_filter(inp);
    f.iter().map(|&x| b.gain(x)).collect()
}

/// The chain without its friction: random vibration needs it linear.
pub fn linear(system: &ChainSystem) -> ChainSystem {
    let n = system.n();
    ChainSystem::new(
        system.masses().to_vec(),
        system.stiffness().to_vec(),
        system.damping().to_vec(),
        vec![0.0; n],
        1.0,
    )
    .expect("a chain's own values")
}

/// The output (in its unit) per unit of each input (N, or m/s² of the base), at each f: a row a frequency, a column
/// an input.
pub fn transfer(system: &ChainSystem, inp: &RandomInput, out: &Output, f: &[f64]) -> Result<Vec<Vec<c64>>> {
    let (m, c, k) = linear(system).matrices();
    let b = inp.patterns(system)?;
    let row = out.row(system)?;
    let n = system.n();
    let rhs = FMat::<c64>::from_fn(n, b.len(), |i, j| c64::new(b[j][i], 0.0));
    Ok(f.iter()
        .map(|&hz| {
            let w = TWO_PI * hz;
            let z = FMat::<c64>::from_fn(n, n, |i, j| c64::new(k.at(i, j) - w * w * m.at(i, j), w * c.at(i, j)));
            let x = z.partial_piv_lu().solve(&rhs);
            (0..b.len())
                .map(|j| {
                    let mut t: c64 = (0..n).map(|i| x[(i, j)] * row[i]).sum();
                    if out.quantity == Quantity::Acceleration {
                        t *= -(w * w);
                        if inp.kind == Input::Base {
                            t += 1.0; // the absolute acceleration: the base's own on top of the motion relative to it
                        }
                    }
                    t * out.scale()
                })
                .collect()
        })
        .collect())
}

/// G_y = H G_u Hᴴ, the inputs independent: Σ |H_c|² G (the output's unit squared per Hz).
pub fn response_psd(system: &ChainSystem, inp: &RandomInput, out: &Output, f: &[f64]) -> Result<Vec<f64>> {
    let t = transfer(system, inp, out, f)?;
    let g = inp.psd(f);
    Ok(t.iter()
        .zip(g)
        .map(|(row, g)| row.iter().map(|h| h.norm_sqr()).sum::<f64>() * g)
        .collect())
}

/// NumPy's linspace (its last point exact).
fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![a];
    }
    let step = (b - a) / (n - 1) as f64;
    let mut v: Vec<f64> = (0..n).map(|i| a + step * i as f64).collect();
    v[n - 1] = b;
    v
}

/// The lines the input reaches (its band, or its skirts too): uniform, with more packed across each mode's
/// half-power width among them; sorted, each once (`np.unique`).
pub fn frequency_grid(inp: &RandomInput, result: &ModalResult) -> Vec<f64> {
    let (lo, hi) = inp.reach();
    let lo = if lo > 0.0 { lo } else { (1e-3 * inp.f_hi).min(1e-3) };
    let mut all = linspace(lo, hi, GRID_POINTS);
    let reach = linspace(-MODE_REACH, MODE_REACH, MODE_POINTS);
    for m in &result.modes {
        let z = m.zeta_modal;
        if m.fn_hz() > 0.0 && z.is_finite() && z > 0.0 {
            all.extend(
                reach
                    .iter()
                    .map(|r| m.fn_hz() * (1.0 + z.max(1e-4) * r))
                    .filter(|f| *f >= lo && *f <= hi),
            );
        }
    }
    all.sort_by(|a, b| a.total_cmp(b));
    all.dedup();
    all
}

/// √∫₀^f G df, by the trapezium rule on the grid.
pub fn cumulative_rms(f: &[f64], psd: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(f.len());
    let mut area = 0.0;
    out.push(0.0);
    for i in 1..f.len() {
        area += 0.5 * (psd[i] + psd[i - 1]) * (f[i] - f[i - 1]);
        out.push(area.sqrt());
    }
    out
}

/// One mode in the band's Miles estimate: its index (1-based), fₙ (Hz), ζ and the output's RMS from it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Miles {
    pub mode: usize,
    pub fn_hz: f64,
    pub zeta: f64,
    pub rms: f64,
}

/// The exact response PSD on its grid, its RMS, and Miles' estimate mode by mode.
#[derive(Clone, Debug, PartialEq)]
pub struct Prediction {
    pub f: Vec<f64>,
    pub psd: Vec<f64>,
    pub cumulative: Vec<f64>,
    pub miles: Vec<Miles>,
}

impl Prediction {
    pub fn rms(&self) -> f64 {
        *self.cumulative.last().unwrap_or(&0.0)
    }

    /// The modes' Miles estimates combined by SRSS.
    pub fn miles_rms(&self) -> f64 {
        self.miles.iter().map(|m| m.rms * m.rms).sum::<f64>().sqrt()
    }
}

/// Each mode in the band as a single-degree-of-freedom system under white input at its frequency (`miles`).
pub fn miles(system: &ChainSystem, inp: &RandomInput, out: &Output, result: &ModalResult) -> Result<Vec<Miles>> {
    let b = inp.patterns(system)?;
    let row = out.row(system)?;
    let mut rows = Vec::new();
    for m in &result.modes {
        let (z, f_n) = (m.zeta_modal, m.fn_hz());
        if !(f_n > 0.0 && z.is_finite() && z > 0.0 && inp.f_lo <= f_n && f_n <= inp.f_hi) {
            continue;
        }
        let phi = &m.shape_mass_normalized;
        let dot = |v: &[f64]| phi.iter().zip(v).map(|(p, x)| p * x).sum::<f64>();
        let g_q = b.iter().map(|col| dot(col).powi(2)).sum::<f64>() * inp.psd(&[f_n])[0];
        let w = m.omega_n;
        let sigma_q = (0.5 * std::f64::consts::PI * f_n * g_q / (2.0 * z)).sqrt() / (w * w);
        let mut sigma = dot(&row).abs() * sigma_q;
        if out.quantity == Quantity::Acceleration {
            sigma *= w * w;
        }
        rows.push(Miles {
            mode: m.index,
            fn_hz: f_n,
            zeta: z,
            rms: sigma * out.scale(),
        });
    }
    Ok(rows)
}

pub fn predict(
    system: &ChainSystem,
    inp: &RandomInput,
    out: &Output,
    result: Option<&ModalResult>,
) -> Result<Prediction> {
    let owned;
    let result = match result {
        Some(r) => r,
        None => {
            owned = modal_analysis(&linear(system))?;
            &owned
        }
    };
    let f = frequency_grid(inp, result);
    let psd = response_psd(system, inp, out, &f)?;
    let cumulative = cumulative_rms(&f, &psd);
    let miles = miles(system, inp, out, result)?;
    Ok(Prediction {
        f,
        psd,
        cumulative,
        miles,
    })
}

/// Time for the slowest transient to decay to SETTLE_TOL (s), at most MAX_SETTLE (`measurement.settle_time`).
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

/// The narrowest half-power width 2ζfₙ of the modes in the band (Hz), None if none is.
pub fn narrowest(inp: &RandomInput, result: &ModalResult) -> Option<f64> {
    result
        .modes
        .iter()
        .filter(|m| inp.f_lo <= m.fn_hz() && m.fn_hz() <= inp.f_hi && m.zeta_modal.is_finite() && m.zeta_modal > 0.0)
        .map(|m| 2.0 * m.zeta_modal * m.fn_hz())
        .reduce(f64::min)
}

/// The response's statistical bandwidth B = (∫G)² / ∫G² (Hz); 0 for no response.
pub fn statistical_bandwidth(prediction: &Prediction) -> f64 {
    let (f, g) = (&prediction.f, &prediction.psd);
    let area = trapezoid(g, f);
    if area > 0.0 {
        let squares: Vec<f64> = g.iter().map(|v| v * v).collect();
        area * area / trapezoid(&squares, f)
    } else {
        0.0
    }
}

/// The record's RMS's expected relative scatter, 1 / (2√(B T)), with B the response's statistical bandwidth.
pub fn rms_scatter(prediction: &Prediction, duration: f64) -> f64 {
    let bandwidth = statistical_bandwidth(prediction);
    if bandwidth > 0.0 {
        1.0 / (2.0 * (bandwidth * duration).sqrt())
    } else {
        0.0
    }
}

/// A Gaussian response's rates from its PSD's moments: RMS, upward zero crossings and peaks a second (Hz), and
/// Vanmarcke's bandwidth δ.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rice {
    pub sigma: f64,
    pub nu0: f64,
    pub nu_peak: f64,
    pub delta: f64,
}

impl Rice {
    /// The irregularity factor ν₀/ν_p: 1 narrow-band, toward 0 broad.
    pub fn alpha(&self) -> f64 {
        if self.nu_peak > 0.0 {
            self.nu0 / self.nu_peak
        } else {
            1.0
        }
    }

    /// Upward crossings of `level` a second.
    pub fn crossings(&self, level: f64) -> f64 {
        self.nu0 * (-0.5 * (level / self.sigma).powi(2)).exp()
    }

    /// Davenport's expected largest peak over `duration`, over σ.
    pub fn peak_factor(&self, duration: f64) -> f64 {
        davenport(self.nu0 * duration)
    }

    /// Vanmarcke's expected largest peak over `duration`, over σ.
    pub fn clumped_peak_factor(&self, duration: f64) -> f64 {
        vanmarcke(self.nu0 * duration, self.delta)
    }
}

/// m₀, m₁, m₂, m₄ = ∫ f^k G df (f in Hz).
pub fn spectral_moments(f: &[f64], psd: &[f64]) -> [f64; 4] {
    [0, 1, 2, 4].map(|k| {
        let y: Vec<f64> = f.iter().zip(psd).map(|(x, g)| x.powi(k) * g).collect();
        trapezoid(&y, f)
    })
}

pub fn rice(prediction: &Prediction) -> Rice {
    let [m0, m1, m2, m4] = spectral_moments(&prediction.f, &prediction.psd);
    if m0 <= 0.0 || m2 <= 0.0 {
        return Rice {
            sigma: 0.0,
            nu0: 0.0,
            nu_peak: 0.0,
            delta: 1.0,
        };
    }
    Rice {
        sigma: m0.sqrt(),
        nu0: (m2 / m0).sqrt(),
        nu_peak: (m4 / m2).sqrt(),
        delta: (1.0 - m1 * m1 / (m0 * m2)).max(0.0).sqrt(),
    }
}

/// The expected largest of a Gaussian process's peaks over ν₀T zero crossings, over σ.
pub fn davenport(cycles: f64) -> f64 {
    if cycles <= 1.0 {
        return 0.0;
    }
    let r = (2.0 * cycles.ln()).sqrt();
    r + EULER / r
}

/// The expected largest value over ν₀T zero crossings, over σ, the crossings clumped (Vanmarcke): the chance of
/// staying below r, (1 − e^{−r²/2}) exp(−ν₀T (1 − e^{−√(π/2) δ^1.2 r}) / (e^{r²/2} − 1)), integrated.
pub fn vanmarcke(cycles: f64, delta: f64) -> f64 {
    if cycles <= 1.0 {
        return 0.0;
    }
    let r = linspace(1e-6, 12.0, 6001);
    let shape = (0.5 * std::f64::consts::PI).sqrt() * delta.max(1e-6).powf(1.2);
    let above: Vec<f64> = r
        .iter()
        .map(|&r| {
            let x = (-0.5 * r * r).exp();
            let clumps = 1.0 - (-shape * r).exp();
            let below = (1.0 - x) * (-cycles * clumps * x / (1.0 - x)).exp();
            1.0 - below
        })
        .collect();
    trapezoid(&above, &r)
}

/// The fraction of the time a Gaussian signal is beyond ±kσ.
pub fn gaussian_exceedance(k: f64) -> f64 {
    erfc(k / 2f64.sqrt())
}

/// Rice's distribution of a Gaussian process's peaks (maxima), η = height / σ: Rayleigh for α = 1, Gaussian as α → 0.
pub fn peak_pdf(eta: &[f64], alpha: f64) -> Vec<f64> {
    let alpha = alpha.clamp(0.0, 1.0);
    let eps = (1.0 - alpha * alpha).max(0.0).sqrt();
    eta.iter()
        .map(|&e| {
            let rayleigh = alpha * e * (-0.5 * e * e).exp();
            if eps < 1e-9 {
                return if e > 0.0 { rayleigh } else { 0.0 };
            }
            let phi = 0.5 * (1.0 + erf(alpha * e / (eps * 2f64.sqrt())));
            eps / (2.0 * std::f64::consts::PI).sqrt() * (-0.5 * (e / eps).powi(2)).exp() + rayleigh * phi
        })
        .collect()
}
