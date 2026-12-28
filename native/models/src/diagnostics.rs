//! Machinery diagnostics' casing, `core/diagnostics.py`: an accelerometer on a gearbox's casing, its signal
//! synthesized as the live machine's shaft turns, and what's read from it.
//!
//! - The casing (`Casing`, `CasingStepper`): the pinion's mesh (`teeth` × the shaft's speed, three harmonics),
//!   modulated by a gear fault (`GearFault`); a rolling bearing's defect (`BearingFault`), an impact each time a
//!   ball meets it, at the `Bearing`'s defect frequencies, each ringing the casing's resonance (impulse
//!   invariance: `ring_filter`), the spacing jittered by the balls' slip, the impacts' size swelling with the load
//!   zone for an inner race or a ball; the shaft's 1X and 2X on the casing's low mode (the exact FOH update as a
//!   transfer function, `mode_filter`), its state carried from feed to feed; then white noise. It's sampled from
//!   the shaft's own angle and speed (`hermite_angle`, exact while the speed ramps linearly); a hammer's `knock`
//!   rings both modes. `Decimator` low-passes the record and keeps it at `RUN_FS` for the run-up's maps.
//! - `order_map` resamples a run-up's record at equal angles (a not-a-knot spline at the angles' times) and takes
//!   each block's spectrum, so an order stays on one line; `frequency_map` is the plain short-time spectrum.
//! - `envelope_spectrum`: band-pass round the resonance, the Hilbert envelope, its spectrum; `cepstrum`: the
//!   inverse transform of the log power spectrum.
//!
//! The stepper's draws (the first impact's place, the slip, the noise) are the app's generator's (`Draws`), not
//! NumPy's: the golden fixtures run it with no noise or slip and the first impact given (`CasingStepper::next`).

use std::f64::consts::{PI, TAU};

use crate::filters::{
    CubicSpline, Section, butter_sos, hilbert_envelope, interp, irfft, lfilter, sosfilt, sosfiltfilt,
};
use crate::practice::Rng;
use crate::rotor_waterfall::{fft, hanning};
use crate::signals::{Spectrum, Window, spectrum};

/// Hz, the accelerometer's sample rate.
pub const FS: f64 = 20480.0;
/// The spectra's block (2.5 Hz lines at FS).
pub const BLOCK: usize = 8192;
/// m/s², the mesh's harmonics at `RATED`.
pub const MESH_HARMONICS: [f64; 3] = [1.0, 0.4, 0.15];
/// Hz, the run-up's sample rate.
pub const RUN_FS: f64 = 2048.0;
/// Samples per revolution after resampling (orders up to 32, past the mesh at 27).
pub const PER_REV: usize = 64;
/// Revolutions per order block (1/8-order lines).
pub const REVS: usize = 8;
/// Hz: the speed the mesh's harmonics and the misalignment's 2X have their stated sizes at.
pub const RATED: f64 = 29.95;
/// m/s²: a hammer's knock on the casing, the resonance's peak response.
pub const KNOCK: f64 = 20.0;
/// Its push on the casing's low mode (per unit mass, over one sample).
pub const KNOCK_MODE: f64 = 0.5;
/// Hz: the run-up record's low-pass, before it's kept at `RUN_FS`.
pub const RUN_CUTOFF: f64 = 400.0;
pub const RUN_POLES: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GearFault {
    None,
    Eccentric,
    Crack,
}

crate::plain_by_name!(GearFault, [GearFault::None, GearFault::Eccentric, GearFault::Crack]);

impl GearFault {
    pub fn name(self) -> &'static str {
        match self {
            GearFault::None => "None",
            GearFault::Eccentric => "Eccentric pinion",
            GearFault::Crack => "Cracked tooth",
        }
    }
}

pub const GEAR_FAULTS: [GearFault; 3] = [GearFault::None, GearFault::Eccentric, GearFault::Crack];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BearingFault {
    None,
    Outer,
    Inner,
    Ball,
}

crate::plain_by_name!(
    BearingFault,
    [
        BearingFault::None,
        BearingFault::Outer,
        BearingFault::Inner,
        BearingFault::Ball
    ]
);

impl BearingFault {
    pub fn name(self) -> &'static str {
        match self {
            BearingFault::None => "None",
            BearingFault::Outer => "Outer race",
            BearingFault::Inner => "Inner race",
            BearingFault::Ball => "Ball",
        }
    }
}

pub const BEARING_FAULTS: [BearingFault; 4] = [
    BearingFault::None,
    BearingFault::Outer,
    BearingFault::Inner,
    BearingFault::Ball,
];

/// A ball bearing's defect frequencies (Hz) with the inner race turning: the cage's, a ball over a point on the
/// outer race, on the inner, and a ball's spin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frequencies {
    pub ftf: f64,
    pub bpfo: f64,
    pub bpfi: f64,
    pub bsf: f64,
}

/// A ball bearing's geometry (the defaults: a 6205, 9 balls).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bearing {
    pub balls: u32,
    /// m, the balls' diameter.
    pub ball: f64,
    /// m, the pitch circle's.
    pub pitch: f64,
    pub contact_deg: f64,
}

impl Default for Bearing {
    fn default() -> Self {
        Self {
            balls: 9,
            ball: 7.94e-3,
            pitch: 39.04e-3,
            contact_deg: 0.0,
        }
    }
}

impl Bearing {
    /// The defect frequencies with the inner race turning at `shaft_hz` and the outer one still.
    pub fn frequencies(&self, shaft_hz: f64) -> Frequencies {
        let r = self.ball / self.pitch * self.contact_deg.to_radians().cos();
        let n = f64::from(self.balls);
        Frequencies {
            ftf: shaft_hz / 2.0 * (1.0 - r),
            bpfo: n * shaft_hz / 2.0 * (1.0 - r),
            bpfi: n * shaft_hz / 2.0 * (1.0 + r),
            bsf: self.pitch / (2.0 * self.ball) * shaft_hz * (1.0 - r * r),
        }
    }
}

/// The live machine's gearbox casing, an accelerometer on it, and what shakes it as the shaft turns (`Casing`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Casing {
    pub teeth: u32,
    pub gear: GearFault,
    pub gear_severity: f64,
    pub bearing_fault: BearingFault,
    /// m/s², each impact's peak response.
    pub impact: f64,
    pub bearing: Bearing,
    /// Hz, the casing's mode the impacts ring.
    pub resonance: f64,
    pub zeta: f64,
    /// The impacts' spacing scatters by this share.
    pub slip: f64,
    /// m/s² RMS.
    pub noise: f64,
    /// Hz, the casing's low mode, which the shaft's 1X and 2X drive.
    pub mode: f64,
    pub mode_zeta: f64,
    /// m: the 1X force per unit mass is this × Ω².
    pub unbalance: f64,
    /// m/s²: the 2X force per unit mass at `RATED`.
    pub misalignment: f64,
}

impl Default for Casing {
    fn default() -> Self {
        Self {
            teeth: 27,
            gear: GearFault::None,
            gear_severity: 0.3,
            bearing_fault: BearingFault::None,
            impact: 3.0,
            bearing: Bearing::default(),
            resonance: 3000.0,
            zeta: 0.05,
            slip: 0.01,
            noise: 0.2,
            mode: 40.0,
            mode_zeta: 0.03,
            unbalance: 1e-5,
            misalignment: 0.1,
        }
    }
}

impl Casing {
    /// The impacts a turn of the shaft: BPFO, BPFI or twice BSF over the shaft's speed (0: no defect).
    pub fn defect_ratio(&self) -> f64 {
        let f = self.bearing.frequencies(1.0);
        match self.bearing_fault {
            BearingFault::Outer => f.bpfo,
            BearingFault::Inner => f.bpfi,
            BearingFault::Ball => 2.0 * f.bsf,
            BearingFault::None => 0.0,
        }
    }

    /// What swells and fades the impacts, a turn of the shaft: 1 for an inner race, FTF/1X for a ball.
    pub fn modulation_ratio(&self) -> f64 {
        match self.bearing_fault {
            BearingFault::Inner => 1.0,
            BearingFault::Ball => self.bearing.frequencies(1.0).ftf,
            _ => 0.0,
        }
    }

    /// The shaft's 1X or 2X acceleration amplitude on the casing, steady at `speed` (Hz).
    pub fn steady(&self, order: u32, speed: f64) -> f64 {
        let (w, wn) = (TAU * f64::from(order) * speed, TAU * self.mode);
        let force = if order == 1 {
            self.unbalance * (TAU * speed).powi(2)
        } else {
            self.misalignment * (speed / RATED).powi(2)
        };
        force * w * w / (wn * wn - w * w).hypot(2.0 * self.mode_zeta * wn * w)
    }

    /// The mesh's harmonics' sizes (m/s²) at `speed` (Hz).
    pub fn mesh(&self, speed: f64) -> [f64; 3] {
        MESH_HARMONICS.map(|a| a * (speed / RATED).powi(2))
    }
}

/// (amplitude factor, phase) of the mesh at the shaft's angle θ: once a turn for an eccentric pinion, a pulse a
/// tooth wide for a cracked tooth (at θ = 0).
pub fn gear_modulation(casing: &Casing, theta: f64) -> (f64, f64) {
    let s = casing.gear_severity;
    match casing.gear {
        GearFault::Eccentric => (1.0 + s * theta.cos(), 0.5 * s * theta.sin()),
        GearFault::Crack => {
            let width = 0.5 * TAU / f64::from(casing.teeth);
            let wrapped = (theta + PI).rem_euclid(TAU) - PI;
            let pulse = (-0.5 * (wrapped / width).powi(2)).exp();
            (1.0 + 3.0 * s * pulse, s * pulse)
        }
        GearFault::None => (1.0, 0.0),
    }
}

/// (b, a) of the resonance's impulse response e^{−ζωt} sin(ω_d t) sampled (impulse invariance), scaled so its
/// largest sample is about 1.
pub fn ring_filter(resonance: f64, zeta: f64, fs: f64) -> ([f64; 2], [f64; 3]) {
    let wn = TAU * resonance;
    let wd = wn * (1.0 - zeta * zeta).sqrt();
    let r = (-zeta * wn / fs).exp();
    let t_peak = ((1.0 - zeta * zeta).sqrt() / zeta).atan() / wd;
    let peak = (-zeta * wn * t_peak).exp() * (wd * t_peak).sin();
    (
        [0.0, r * (wd / fs).sin() / peak],
        [1.0, -2.0 * r * (wd / fs).cos(), r * r],
    )
}

/// (b, a): the casing's acceleration per unit force/mass, the exact FOH update (the force linear between samples)
/// as a transfer function (`mode_filter`): with s' = A s + B u, y = C s + u, v = s − Γ1 u, v' = Φ v + (ΦΓ1 + Γ0) u,
/// y = C v + (CΓ1 + 1) u.
pub fn mode_filter(mode: f64, zeta: f64, fs: f64) -> ([f64; 3], [f64; 3]) {
    use vib_kernels::linalg::{Mat, expm_foh};
    let wn = TAU * mode;
    let a = Mat::from_rows(2, 2, vec![0.0, 1.0, -wn * wn, -2.0 * zeta * wn]);
    let b = Mat::from_rows(2, 1, vec![0.0, 1.0]);
    let (phi, g1, g2) = expm_foh(&a, &b, 1.0 / fs);
    let (p, g0, g1) = (
        [[phi.at(0, 0), phi.at(0, 1)], [phi.at(1, 0), phi.at(1, 1)]],
        [g1.at(0, 0) - g2.at(0, 0), g1.at(1, 0) - g2.at(1, 0)],
        [g2.at(0, 0), g2.at(1, 0)],
    );
    let c = [-wn * wn, -2.0 * zeta * wn];
    // ss2tf: den = poly(Φ), num = poly(Φ - B' C) + (D - 1) den, B' = ΦΓ1 + Γ0, D = CΓ1 + 1
    let bb = [
        p[0][0] * g1[0] + p[0][1] * g1[1] + g0[0],
        p[1][0] * g1[0] + p[1][1] * g1[1] + g0[1],
    ];
    let d = c[0] * g1[0] + c[1] * g1[1] + 1.0;
    let poly = |m: [[f64; 2]; 2]| [1.0, -(m[0][0] + m[1][1]), m[0][0] * m[1][1] - m[0][1] * m[1][0]];
    let den = poly(p);
    let less = [
        [p[0][0] - bb[0] * c[0], p[0][1] - bb[0] * c[1]],
        [p[1][0] - bb[1] * c[0], p[1][1] - bb[1] * c[1]],
    ];
    let pn = poly(less);
    ([0, 1, 2].map(|i| pn[i] + (d - 1.0) * den[i]), den)
}

/// The defaults' flat-top windowed spectrum, averaged with half overlap: a tone reads its amplitude wherever it
/// falls between lines.
pub fn amplitude_spectrum(x: &[f64], fs: f64, block: usize) -> Option<Spectrum> {
    spectrum(x, fs, block, Window::FlatTop, 0.5)
}

/// x band-passed to `band` (Hz): 4 poles a side, forward and back.
pub fn band_pass(x: &[f64], fs: f64, band: (f64, f64)) -> Vec<f64> {
    sosfiltfilt(&butter_sos(4, &[band.0, band.1], fs), x)
}

/// The Hilbert envelope of x band-passed to `band` (Hz), its mean removed.
pub fn envelope(x: &[f64], fs: f64, band: (f64, f64)) -> Vec<f64> {
    let e = hilbert_envelope(&band_pass(x, fs, band));
    let mean = e.iter().sum::<f64>() / e.len() as f64;
    e.iter().map(|v| v - mean).collect()
}

pub fn envelope_spectrum(x: &[f64], fs: f64, band: (f64, f64), block: usize) -> Option<Spectrum> {
    amplitude_spectrum(&envelope(x, fs, band), fs, block)
}

/// (quefrency in s, the real power cepstrum): the inverse transform of the log of the averaged power spectrum.
pub fn cepstrum(x: &[f64], fs: f64, block: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let psd = spectrum(x, fs, block, Window::Hann, 0.5)?.psd;
    let logs: Vec<faer::c64> = psd.iter().map(|p| faer::c64::new(p.max(1e-30).ln(), 0.0)).collect();
    let c = irfft(&logs, block);
    let half = block / 2;
    Some(((0..half).map(|k| k as f64 / fs).collect(), c[..half].to_vec()))
}

pub use crate::filters::kurtosis;

/// The largest reading on the lines within one line of f (a tone between lines splits over two).
pub fn line_amplitude(freqs: &[f64], amplitude: &[f64], f: f64) -> f64 {
    let df = freqs[1] - freqs[0];
    let i = (f / df).round_ties_even() as i64;
    let lo = (i - 1).max(0) as usize;
    let hi = ((i + 2).max(0) as usize).min(amplitude.len());
    amplitude[lo.min(hi)..hi]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
}

/// (the orders −count … count, each line's amplitude at center + k spacing).
pub fn sidebands(freqs: &[f64], amplitude: &[f64], centre: f64, spacing: f64, count: i32) -> (Vec<i32>, Vec<f64>) {
    let k: Vec<i32> = (-count..=count).collect();
    let a = k
        .iter()
        .map(|&j| line_amplitude(freqs, amplitude, centre + f64::from(j) * spacing))
        .collect();
    (k, a)
}

// ------------------------------------------------------------- the run-up
/// A run-up's record: its times, the signal, the shaft's angle and speed (Hz), at `fs`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RunRecord {
    pub t: Vec<f64>,
    pub x: Vec<f64>,
    pub theta: Vec<f64>,
    pub speed: Vec<f64>,
    pub fs: f64,
}

/// Each block's mean speed (Hz), the lines (orders, or Hz) and the blocks' peak amplitudes.
#[derive(Debug, Clone, PartialEq)]
pub struct OrderMap {
    pub speed: Vec<f64>,
    pub axis: Vec<f64>,
    pub amplitude: Vec<Vec<f64>>,
}

/// (angles, the record at them): equal steps of 2π/per_rev, the record's not-a-knot spline at each angle's time.
pub fn resample_by_angle(rec: &RunRecord, per_rev: usize) -> (Vec<f64>, Vec<f64>) {
    let (first, last) = (rec.theta[0], rec.theta[rec.theta.len() - 1]);
    let step = TAU / per_rev as f64;
    // np.arange(first, last, step): ceil((last - first)/step) values
    let count = ((last - first) / step).ceil().max(0.0) as usize;
    let angles: Vec<f64> = (0..count).map(|k| first + k as f64 * step).collect();
    let times = interp(&angles, &rec.theta, &rec.t);
    let spline = CubicSpline::new(&rec.t, &rec.x);
    let y = times.iter().map(|&t| spline.at(t)).collect();
    (angles, y)
}

/// Each block's one-sided amplitude, 2|X|/Σw, Hann-windowed, half-overlapping blocks of y.
fn blocks(y: &[f64], block: usize) -> (Vec<usize>, Vec<Vec<f64>>) {
    let w = hanning(block);
    let sum: f64 = w.iter().sum();
    // np.arange(0, size - block + 1, block // 2)
    let starts: Vec<usize> = (0..(y.len() + 1).saturating_sub(block)).step_by(block / 2).collect();
    let amps = starts
        .iter()
        .map(|&s| {
            let mut a: Vec<faer::c64> = (0..block).map(|i| faer::c64::new(w[i] * y[s + i], 0.0)).collect();
            fft(&mut a);
            a[..block / 2 + 1].iter().map(|z| 2.0 * z.norm() / sum).collect()
        })
        .collect();
    (starts, amps)
}

/// The run-up's order map: the record at equal angles, a block of `revs` turns each, so an order stays on its line.
pub fn order_map(rec: &RunRecord, per_rev: usize, revs: usize) -> OrderMap {
    let (angles, y) = resample_by_angle(rec, per_rev);
    let block = per_rev * revs;
    let (starts, amplitude) = blocks(&y, block);
    let mids: Vec<f64> = starts.iter().map(|&s| angles[s + block / 2]).collect();
    let mid = interp(&mids, &rec.theta, &rec.t);
    OrderMap {
        speed: interp(&mid, &rec.t, &rec.speed),
        axis: (0..block / 2 + 1)
            .map(|k| k as f64 * per_rev as f64 / block as f64)
            .collect(),
        amplitude,
    }
}

/// The plain short-time spectrum (Hann, blocks of `block` samples, half overlap) against the speed.
pub fn frequency_map(rec: &RunRecord, block: usize) -> OrderMap {
    let (starts, amplitude) = blocks(&rec.x, block);
    OrderMap {
        speed: starts.iter().map(|&s| rec.speed[s + block / 2]).collect(),
        axis: (0..block / 2 + 1).map(|k| k as f64 * rec.fs / block as f64).collect(),
        amplitude,
    }
}

/// Each block's amplitude of an order (on its line: a whole number of revolutions per block).
pub fn order_track(m: &OrderMap, order: f64) -> Vec<f64> {
    let j = (order / (m.axis[1] - m.axis[0])).round_ties_even() as usize;
    m.amplitude.iter().map(|a| a[j]).collect()
}

// ------------------------------------------------------------- the live machine's casing
/// The casing's samples from a feed: times (s), the accelerometer (m/s²), the shaft's angle (rad, unwrapped from
/// the mark) and speed (Hz), and when the defect's impacts fell.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CasingSamples {
    pub t: Vec<f64>,
    pub x: Vec<f64>,
    pub theta: Vec<f64>,
    pub speed: Vec<f64>,
    pub impacts: Vec<f64>,
}

/// (θ, Ω, Ω') at the times `at`, from samples of the shaft's angle and speed (t, φ, Ω): the cubic Hermite curve
/// through each interval's ends, exact while Ω is linear over it.
pub fn hermite_angle(t: &[f64], phase: &[f64], omega: &[f64], at: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = t.len();
    let mut out = (
        Vec::with_capacity(at.len()),
        Vec::with_capacity(at.len()),
        Vec::with_capacity(at.len()),
    );
    for &x in at {
        let i = crate::numeric::searchsorted(t, x).clamp(1, n - 1);
        let (t0, t1) = (t[i - 1], t[i]);
        let h = t1 - t0;
        let u = (x - t0) / h;
        let (w0, w1) = (omega[i - 1], omega[i]);
        let (u2, u3) = (u * u, u * u * u);
        let (h00, h10, h01, h11) = (
            2.0 * u3 - 3.0 * u2 + 1.0,
            u3 - 2.0 * u2 + u,
            -2.0 * u3 + 3.0 * u2,
            u3 - u2,
        );
        out.0
            .push(h00 * phase[i - 1] + h10 * h * w0 + h01 * phase[i] + h11 * h * w1);
        out.1.push(w0 + u * (w1 - w0));
        out.2.push((w1 - w0) / h);
    }
    out
}

/// The stepper's random draws: uniform on [0, 1) and standard normal.
pub trait Draws: Send {
    fn uniform(&mut self) -> f64;
    fn normal(&mut self) -> f64;
}

impl Draws for Rng {
    fn uniform(&mut self) -> f64 {
        Rng::uniform(self)
    }
    fn normal(&mut self) -> f64 {
        Rng::normal(self)
    }
}

/// The casing's accelerometer, sampled at `fs` as the shaft turns, fed the shaft's angle and speed
/// (`CasingStepper`): its low mode and the resonance's ring recursive filters whose states carry over from feed to
/// feed; an impact each time the defect's count (the defect ratio × the turns) passes the next, spaced by 1 ± the
/// slip, on the nearest sample.
pub struct CasingStepper {
    pub fs: f64,
    pub casing: Casing,
    rng: Box<dyn Draws>,
    j: u64,
    last: (f64, f64, f64),
    mode: ([f64; 3], [f64; 3]),
    ring: ([f64; 2], [f64; 3]),
    mode_z: [f64; 2],
    ring_z: [f64; 2],
    knocked: f64,
    /// The defect's count at the next impact.
    pub next: f64,
}

impl CasingStepper {
    pub fn new(casing: Casing, fs: f64, seed: u64) -> Self {
        Self::with_draws(casing, fs, Box::new(Rng::new(seed)))
    }

    pub fn with_draws(casing: Casing, fs: f64, mut rng: Box<dyn Draws>) -> Self {
        let next = rng.uniform();
        Self {
            fs,
            casing,
            rng,
            j: 1,
            last: (0.0, 0.0, 0.0),
            mode: mode_filter(casing.mode, casing.mode_zeta, fs),
            ring: ring_filter(casing.resonance, casing.zeta, fs),
            mode_z: [0.0; 2],
            ring_z: [0.0; 2],
            knocked: 0.0,
            next,
        }
    }

    /// Its draws from now on, the next impact's place drawn first (the golden fixtures' replayed sequence).
    pub fn set_draws(&mut self, draws: Box<dyn Draws>) {
        self.rng = draws;
        self.next = self.rng.uniform();
    }

    /// A live change: the filters keep their state (a new resonance rings on from it); a new defect starts its
    /// impacts afresh from the shaft's angle `theta` now.
    pub fn set_casing(&mut self, casing: Casing, theta: f64) {
        let old = std::mem::replace(&mut self.casing, casing);
        if (casing.mode, casing.mode_zeta) != (old.mode, old.mode_zeta) {
            self.mode = mode_filter(casing.mode, casing.mode_zeta, self.fs);
        }
        if (casing.resonance, casing.zeta) != (old.resonance, old.zeta) {
            self.ring = ring_filter(casing.resonance, casing.zeta, self.fs);
        }
        if casing.defect_ratio() != old.defect_ratio() {
            self.next = casing.defect_ratio() * theta / TAU + self.rng.uniform();
        }
    }

    /// A hammer's knock on the casing at the next sample: it rings the resonance and the low mode.
    pub fn knock(&mut self, size: f64) {
        self.knocked += size;
    }

    /// The samples up to the last shaft sample's time, from the shaft's angle and speed (rad/s) at the times t;
    /// the first feed starts from rest at t = 0.
    pub fn feed(&mut self, t: &[f64], phase: &[f64], omega: &[f64]) -> CasingSamples {
        let (t0, p0, w0) = self.last;
        let ts: Vec<f64> = std::iter::once(t0).chain(t.iter().copied()).collect();
        let ps: Vec<f64> = std::iter::once(p0).chain(phase.iter().copied()).collect();
        let ws: Vec<f64> = std::iter::once(w0).chain(omega.iter().copied()).collect();
        if let (Some(&a), Some(&b), Some(&c)) = (t.last(), phase.last(), omega.last()) {
            self.last = (a, b, c);
        }
        let end = (ts[ts.len() - 1] * self.fs + 1e-9).floor() as i64;
        let n = end - self.j as i64 + 1;
        if n <= 0 || ts.len() < 2 {
            return CasingSamples::default();
        }
        let n = n as usize;
        let at: Vec<f64> = (0..n).map(|k| (self.j + k as u64) as f64 / self.fs).collect();
        self.j += n as u64;
        let (theta, w, alpha) = hermite_angle(&ts, &ps, &ws, &at);
        let c = self.casing;
        let speed: Vec<f64> = w.iter().map(|v| v / TAU).collect();
        let mut u: Vec<f64> = (0..n)
            .map(|k| {
                c.unbalance * (w[k] * w[k] * theta[k].cos() + alpha[k] * theta[k].sin())
                    + c.misalignment * (speed[k] / RATED).powi(2) * (2.0 * theta[k] + 0.8).cos()
            })
            .collect();
        let mut pulses = vec![0.0; n];
        if self.knocked != 0.0 {
            pulses[0] += self.knocked;
            u[0] += KNOCK_MODE * self.knocked;
            self.knocked = 0.0;
        }
        let (mut x, z) = lfilter(&self.mode.0, &self.mode.1, &u, self.mode_z);
        self.mode_z = z;
        let mesh = c.mesh(1.0);
        for k in 0..n {
            let (amp, pm) = gear_modulation(&c, theta[k]);
            for (h, a) in mesh.iter().enumerate() {
                let h = (h + 1) as f64;
                x[k] += a * speed[k] * speed[k] * amp * (h * (f64::from(c.teeth) * theta[k] + pm) + 0.7 * h).cos();
            }
        }
        let hits = self.impacts(&theta);
        let fm = c.modulation_ratio();
        for &j in &hits {
            // the defect passes through the load zone once a turn (of the shaft, or of the cage)
            let size = if fm > 0.0 {
                0.2 + 0.8 * 0.5 * (1.0 + (fm * theta[j]).cos())
            } else {
                1.0
            };
            pulses[j] += c.impact * size;
        }
        let (ring, z) = lfilter(&self.ring.0, &self.ring.1, &pulses, self.ring_z);
        self.ring_z = z;
        for k in 0..n {
            x[k] += ring[k];
        }
        // the noise drawn whatever its size, as the Python's: the draws that follow stay in step
        for v in x.iter_mut() {
            *v += c.noise * self.rng.normal();
        }
        let impacts = hits.iter().map(|&j| at[j]).collect();
        CasingSamples {
            t: at,
            x,
            theta,
            speed,
            impacts,
        }
    }

    /// The samples the impacts fall on: each where the defect's count passes the next, nearest sample.
    fn impacts(&mut self, theta: &[f64]) -> Vec<usize> {
        let ratio = self.casing.defect_ratio();
        if ratio <= 0.0 {
            return Vec::new();
        }
        let count: Vec<f64> = theta.iter().map(|t| ratio * t / TAU).collect();
        let mut hits = Vec::new();
        while count[count.len() - 1] >= self.next {
            let mut j = crate::numeric::searchsorted(&count, self.next);
            if j > 0 && self.next - count[j - 1] < count[j] - self.next {
                j -= 1;
            }
            hits.push(j);
            self.next += (1.0 + self.casing.slip * self.rng.normal()).max(0.5);
        }
        hits
    }
}

/// A record low-passed (`RUN_POLES` poles at `cutoff`) and kept every `factor`th sample, its state carried on
/// from feed to feed: the run-up's record, at fs/factor.
pub struct Decimator {
    pub factor: usize,
    sos: Vec<Section>,
    z: Vec<[f64; 2]>,
    skip: usize,
}

impl Default for Decimator {
    fn default() -> Self {
        Self::new(FS, (FS / RUN_FS).round() as usize, RUN_CUTOFF)
    }
}

impl Decimator {
    pub fn new(fs: f64, factor: usize, cutoff: f64) -> Self {
        let sos = butter_sos(RUN_POLES, &[cutoff], fs);
        let z = vec![[0.0; 2]; sos.len()];
        Self {
            factor,
            sos,
            z,
            skip: 0,
        }
    }

    /// The indices into x of the samples kept, and their filtered values.
    pub fn feed(&mut self, x: &[f64]) -> (Vec<usize>, Vec<f64>) {
        let (y, z) = sosfilt(&self.sos, x, &self.z);
        self.z = z;
        let keep: Vec<usize> = (self.skip..x.len()).step_by(self.factor).collect();
        self.skip = (self.skip as i64 - x.len() as i64).rem_euclid(self.factor as i64) as usize;
        let values = keep.iter().map(|&i| y[i]).collect();
        (keep, values)
    }
}
