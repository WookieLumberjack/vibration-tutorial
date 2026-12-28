//! The shock response spectrum: a pulse on a bank of single-degree-of-freedom oscillators. The Python's
//! `core/shock.py`, checked against it by `tests/golden/shock.json`.
//!
//! A pulse (`Pulse`: a classical shape, a measured record, or one synthesized to a target spectrum) is sampled by
//! `record`; each oscillator, z'' + 2ζω z' + ω² z = −a, is one complex pole stepped by the exact first-order-hold
//! update (`vib_kernels::srs::srs_peaks`), its absolute acceleration's largest values while the record lasts and in
//! the free decay after it the spectrum (`srs`). `chain_response` runs the chain on a shaken base; `synthesize`
//! builds damped sines or wavelets whose spectrum meets `target`.
//!
//! The draws (the transient's sines, a record's noise, a synthesis's delays) are the app's own generator's
//! (`practice::Rng`), as the Python's are (`core/xoshiro.py`).

use std::f64::consts::PI;

use faer::c64;

use crate::Result;
use crate::chain::ChainSystem;
use crate::modal::ModalResult;
use crate::oscillator::TWO_PI;
use crate::practice::Rng;
use crate::random_vibration::G;
use crate::simulator::foh_input_step;

pub const SAMPLES_PER_PULSE: f64 = 400.0; // samples across a classical pulse at least
pub const PER_PERIOD: f64 = 20.0; // samples per period of the bank's fastest oscillator at least
pub const PER_OCTAVE: f64 = 24.0; // oscillators per octave in the bank
pub const LOW: f64 = 0.02; // the bank's lowest f T
pub const HIGH: f64 = 20.0; // the bank's highest f T (a transient's: TRANSIENT_HIGH)
pub const RING: f64 = 4.0; // periods of the chain's mode 1 recorded after its base's pulse
pub const MAX_SAMPLES: usize = 400_000;
pub const TRAPEZOID_RISE: f64 = 0.1; // of the duration, each way

pub const TRANSIENT_SINES: usize = 12;
pub const TRANSIENT_BAND: (f64, f64) = (5.0, 40.0);
pub const TRANSIENT_DECAY: f64 = 10.0;
pub const TRANSIENT_START: f64 = 0.1;
pub const TRANSIENT_RISE: f64 = 3.0;
pub const TRANSIENT_HIGH: f64 = 400.0;

pub const SYNTH_SPAN: f64 = 10.0;
pub const SYNTH_PER_OCTAVE: f64 = 4.0;
pub const SYNTH_Q: f64 = 10.0;
pub const SYNTH_TOLERANCE: f64 = 0.5; // dB
pub const SYNTH_ITERATIONS: usize = 60;
pub const SYNTH_PATIENCE: usize = 6;
pub const SYNTH_START: f64 = 0.1;
pub const SYNTH_BELOW: f64 = 8.0;
pub const SYNTH_ABOVE: f64 = 2.0;
pub const WAVELET_FIRST: f64 = 5.0;
pub const WAVELET_MOST: f64 = 15.0;
pub const WAVELET_SPREAD: f64 = 0.2;
pub const SINE_PERIODS: f64 = 6.0;
pub const SINE_DECAY: f64 = 4.6;
pub const SINE_ZETA: f64 = 0.02;
pub const SINE_SPREAD: f64 = 0.02;

/// A pulse's kind (`Shape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shape {
    HalfSine,
    Haversine,
    TerminalPeak,
    InitialPeak,
    Trapezoid,
    Square,
    AtAMass,
    Transient,
    Sines,
    Wavelets,
}

pub const SHAPES: [Shape; 10] = [
    Shape::HalfSine,
    Shape::Haversine,
    Shape::TerminalPeak,
    Shape::InitialPeak,
    Shape::Trapezoid,
    Shape::Square,
    Shape::AtAMass,
    Shape::Transient,
    Shape::Sines,
    Shape::Wavelets,
];

impl Shape {
    /// Its name, the Python enum's value.
    pub fn name(self) -> &'static str {
        match self {
            Shape::HalfSine => "Half-sine",
            Shape::Haversine => "Haversine",
            Shape::TerminalPeak => "Terminal-peak sawtooth",
            Shape::InitialPeak => "Initial-peak sawtooth",
            Shape::Trapezoid => "Trapezoid",
            Shape::Square => "Square",
            Shape::AtAMass => "Measured at a mass",
            Shape::Transient => "Measured transient",
            Shape::Sines => "Damped sines to a spectrum",
            Shape::Wavelets => "Wavelets to a spectrum",
        }
    }

    pub fn from_name(name: &str) -> Option<Shape> {
        SHAPES.into_iter().find(|s| s.name() == name)
    }

    /// Its key, the Python enum member's name (a state's plain form).
    pub fn key(self) -> &'static str {
        match self {
            Shape::HalfSine => "HALF_SINE",
            Shape::Haversine => "HAVERSINE",
            Shape::TerminalPeak => "TERMINAL_PEAK",
            Shape::InitialPeak => "INITIAL_PEAK",
            Shape::Trapezoid => "TRAPEZOID",
            Shape::Square => "SQUARE",
            Shape::AtAMass => "AT_A_MASS",
            Shape::Transient => "TRANSIENT",
            Shape::Sines => "SINES",
            Shape::Wavelets => "WAVELETS",
        }
    }

    pub fn from_key(key: &str) -> Option<Shape> {
        SHAPES.into_iter().find(|s| s.key() == key)
    }

    /// A classical pulse: neither measured nor synthesized.
    pub fn classical(self) -> bool {
        !(self.measured() || self.synthesized())
    }

    pub fn measured(self) -> bool {
        matches!(self, Shape::AtAMass | Shape::Transient)
    }

    pub fn synthesized(self) -> bool {
        matches!(self, Shape::Sines | Shape::Wavelets)
    }
}

/// A base acceleration (`Pulse`): `peak` (g) and `duration` (s) set a classical pulse; `mass` is AT_A_MASS's
/// (negative from the end); `noise` (RMS) and `offset` are fractions of the peak, added to a measured record; a
/// synthesized pulse's target has its plateau at `peak` above `knee` (Hz).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pulse {
    pub shape: Shape,
    pub peak: f64,
    pub duration: f64,
    pub mass: i64,
    pub noise: f64,
    pub offset: f64,
    pub seed: u64,
    pub knee: f64,
}

impl Default for Pulse {
    fn default() -> Self {
        Pulse {
            shape: Shape::HalfSine,
            peak: 10.0,
            duration: 0.1,
            mass: -1,
            noise: 0.0,
            offset: 0.0,
            seed: 1,
            knee: 5.0,
        }
    }
}

impl Pulse {
    /// The bank's span (Hz): LOW / T to HIGH / T (TRANSIENT_HIGH for a transient), or round a synthesis's band.
    pub fn band(&self) -> (f64, f64) {
        if self.shape.synthesized() {
            let (lo, hi) = target_band(self);
            return (lo / SYNTH_BELOW, hi * SYNTH_ABOVE);
        }
        let t = self.duration;
        let high = if self.shape == Shape::Transient {
            TRANSIENT_HIGH
        } else {
            HIGH
        };
        (LOW / t, high / t)
    }

    /// The record's length (s) before any ringing: the duration, or a synthesis's.
    pub fn length(&self) -> f64 {
        match self.shape {
            Shape::Wavelets => (1.0 + WAVELET_SPREAD) * WAVELET_FIRST / (2.0 * target_band(self).0),
            Shape::Sines => SINE_PERIODS / target_band(self).0,
            _ => self.duration,
        }
    }

    fn check(&self) -> Result<()> {
        if self.duration > 0.0 && self.knee > 0.0 {
            Ok(())
        } else {
            Err("the pulse's duration and knee must be positive".into())
        }
    }
}

/// A classical pulse's shape at s = t / T in [0, 1], peak 1.
pub fn classical(shape: Shape, s: f64) -> Result<f64> {
    Ok(match shape {
        Shape::HalfSine => (PI * s).sin(),
        Shape::Haversine => (PI * s).sin().powi(2),
        Shape::TerminalPeak => s,
        Shape::InitialPeak => 1.0 - s,
        Shape::Trapezoid => 1.0f64.min(s.min(1.0 - s) / TRAPEZOID_RISE),
        Shape::Square => 1.0,
        _ => return Err(format!("{} isn't a classical pulse", shape.name())),
    })
}

/// A synthesis's components and how near the target it came (`Synthesis`).
#[derive(Clone, Debug, PartialEq)]
pub struct Synthesis {
    pub f: Vec<f64>,
    pub amplitude: Vec<f64>,
    pub delay: Vec<f64>,
    pub half_cycles: Option<Vec<f64>>,
    pub zeta: Option<Vec<f64>>,
    pub error: Vec<f64>, // dB, the target over the SRS, at f
    pub iterations: usize,
}

impl Synthesis {
    pub fn worst(&self) -> f64 {
        self.error.iter().fold(0.0f64, |m, e| m.max(e.abs()))
    }
}

/// A pulse sampled (`Record`): a (m/s²) at t = k h; linear between samples, zero before the first and after the
/// last. `end` is a classical pulse's end; None for a measured or synthesized record.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub pulse: Pulse,
    pub fs: f64,
    pub a: Vec<f64>,
    pub end: Option<f64>,
    pub synthesis: Option<Synthesis>,
}

impl Record {
    pub fn new(pulse: Pulse, fs: f64, a: Vec<f64>, end: Option<f64>) -> Self {
        Record {
            pulse,
            fs,
            a,
            end,
            synthesis: None,
        }
    }

    pub fn h(&self) -> f64 {
        1.0 / self.fs
    }

    pub fn t(&self) -> Vec<f64> {
        (0..self.a.len()).map(|k| k as f64 * self.h()).collect()
    }

    pub fn duration(&self) -> f64 {
        (self.a.len() as f64 - 1.0) * self.h()
    }

    /// ∫a dt (m/s) at each sample, from rest (the ramp from zero before the first sample included).
    pub fn velocity(&self) -> Vec<f64> {
        let h = self.h();
        let mut sum = 0.0;
        let mut prev = 0.0;
        self.a
            .iter()
            .map(|&a| {
                sum += 0.5 * (a + prev);
                prev = a;
                sum * h
            })
            .collect()
    }

    /// ∫∫a dt (m), from rest, exact for the linear segments.
    pub fn displacement(&self) -> Vec<f64> {
        let h = self.h();
        let v = self.velocity();
        let mut sum = 0.0;
        (0..self.a.len())
            .map(|k| {
                let (v0, a0) = if k == 0 { (0.0, 0.0) } else { (v[k - 1], self.a[k - 1]) };
                sum += v0 * h + h * h * (a0 / 3.0 + self.a[k] / 6.0);
                sum
            })
            .collect()
    }

    pub fn velocity_change(&self) -> f64 {
        self.velocity().last().copied().unwrap_or(0.0)
    }
}

/// The oscillators' frequencies (Hz): the pulse's `band`, widened to a quarter of the chain's lowest mode and four
/// times its highest, `per_octave` to the octave.
pub fn bank(pulse: &Pulse, result: Option<&ModalResult>, per_octave: f64) -> Vec<f64> {
    let (mut lo, mut hi) = pulse.band();
    if let Some(r) = result {
        let fn_: Vec<f64> = r.modes.iter().map(|m| m.fn_hz()).filter(|f| *f > 0.0).collect();
        if !fn_.is_empty() {
            let (least, most) = fn_
                .iter()
                .fold((f64::INFINITY, 0.0f64), |(a, b), f| (a.min(*f), b.max(*f)));
            lo = lo.min(least / 4.0);
            hi = hi.max(4.0 * most);
        }
    }
    let count = (per_octave * (hi / lo).log2()).ceil() as usize + 1;
    (0..count).map(|i| lo * 2f64.powf(i as f64 / per_octave)).collect()
}

/// SAMPLES_PER_PULSE across the pulse and PER_PERIOD to the fastest oscillator, whichever is more.
pub fn sample_rate(pulse: &Pulse, f_top: f64) -> f64 {
    (SAMPLES_PER_PULSE / pulse.length()).max(PER_PERIOD * f_top)
}

/// Sample the pulse at fs, raised to a whole number of samples across it (AT_A_MASS runs the chain, `system`).
pub fn record(pulse: &Pulse, fs: f64, system: Option<&ChainSystem>) -> Result<Record> {
    pulse.check()?;
    if pulse.shape.synthesized() {
        return synthesize(pulse, fs);
    }
    let t_pulse = pulse.duration;
    let amp = pulse.peak * G;
    let k = 2usize.max((t_pulse * fs - 1e-9).ceil() as usize);
    let fs = k as f64 / t_pulse;
    let h = 1.0 / fs;
    if !pulse.shape.measured() {
        let a = (0..=k)
            .map(|i| Ok(amp * classical(pulse.shape, i as f64 / k as f64)?))
            .collect::<Result<Vec<f64>>>()?;
        return Ok(Record::new(*pulse, fs, a, Some(k as f64 * h)));
    }
    let mut rng = Rng::new(pulse.seed);
    let mut a = if pulse.shape == Shape::AtAMass {
        let system = system.ok_or("a measured response needs the chain")?;
        let lin = system.linear();
        let result = crate::modal::modal_analysis(&lin)?;
        let f1 = result
            .modes
            .iter()
            .map(|m| m.fn_hz())
            .filter(|f| *f > 0.0)
            .fold(f64::INFINITY, f64::min);
        let f1 = if f1.is_finite() { f1 } else { 1.0 / t_pulse };
        let n = ((t_pulse + RING / f1) * fs).round() as usize + 1;
        if n > MAX_SAMPLES {
            return Err(format!("the record is too long: {n} samples, at most {MAX_SAMPLES}"));
        }
        let mut base = vec![0.0; n];
        for (i, b) in base.iter_mut().enumerate().take(k + 1) {
            *b = amp * (PI * (i as f64 / k as f64)).sin();
        }
        let mass = pulse.mass.rem_euclid(lin.n() as i64) as usize;
        chain_response(&lin, &base, fs)?
            .acceleration
            .iter()
            .map(|row| row[mass])
            .collect()
    } else {
        let (lo, hi) = TRANSIENT_BAND;
        let (llo, lhi) = (lo.ln(), hi.ln());
        let w: Vec<f64> = (0..TRANSIENT_SINES)
            .map(|_| TWO_PI * (llo + (lhi - llo) * rng.uniform()).exp() / t_pulse)
            .collect();
        let start: Vec<f64> = (0..TRANSIENT_SINES)
            .map(|_| TRANSIENT_START * t_pulse * rng.uniform())
            .collect();
        let size: Vec<f64> = (0..TRANSIENT_SINES).map(|_| 0.3 + 0.7 * rng.uniform()).collect();
        let sign: Vec<f64> = (0..TRANSIENT_SINES)
            .map(|_| if rng.uniform() < 0.5 { -1.0 } else { 1.0 })
            .collect();
        let sigma = TRANSIENT_DECAY / t_pulse;
        let mut a: Vec<f64> = (0..=k)
            .map(|i| {
                let t = i as f64 * h;
                (0..TRANSIENT_SINES)
                    .map(|j| {
                        let s = (t - start[j]).max(0.0);
                        let rho = TRANSIENT_RISE * w[j];
                        let (e1, e2) = ((-sigma * s).exp(), (-(sigma + rho) * s).exp());
                        let g = e1 - e2;
                        let dg = -sigma * e1 + (sigma + rho) * e2;
                        size[j] * sign[j] * (dg * (w[j] * s).sin() + g * w[j] * (w[j] * s).cos())
                    })
                    .sum::<f64>()
            })
            .collect();
        let top = a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for v in a.iter_mut() {
            *v *= amp / top;
        }
        a
    };
    if pulse.noise > 0.0 {
        for v in a.iter_mut() {
            *v += pulse.noise * amp * rng.normal();
        }
    }
    if pulse.offset != 0.0 {
        for v in a.iter_mut() {
            *v += pulse.offset * amp;
        }
    }
    Ok(Record::new(*pulse, fs, a, None))
}

// ------------------------------------------------------------- the oscillators
/// Each oscillator's pole, λ = ω(−ζ + i√(1 − ζ²)).
pub fn poles(f: &[f64], zeta: f64) -> Vec<c64> {
    let s = (1.0 - zeta * zeta).sqrt();
    f.iter().map(|&f| c64::new(-zeta, s) * (TWO_PI * f)).collect()
}

/// η_{k+1} = μ η_k + c0 u_k + c1 u_{k+1} for η' = λη + βu, the input linear over the step (`_foh`).
fn foh(lam: c64, h: f64) -> (c64, c64, c64) {
    let beta = -(c64::new(0.0, 2.0 * lam.im)).inv();
    let mu = (lam * h).exp();
    let i0 = (mu - 1.0) / lam;
    let i1 = (mu - 1.0 - lam * h) / (lam * lam * h);
    (mu, beta * (i0 - i1), beta * i1)
}

/// The SRS at damping ζ (`Spectrum`): the absolute acceleration's largest positive and negative values (as
/// positive numbers, m/s²), `primary` while the record lasts and `residual` after it; and the largest |z| (m).
#[derive(Clone, Debug, PartialEq)]
pub struct Spectrum {
    pub f: Vec<f64>,
    pub zeta: f64,
    pub primary: [Vec<f64>; 2],
    pub residual: [Vec<f64>; 2],
    pub displacement: Vec<f64>,
}

impl Spectrum {
    pub fn q(&self) -> f64 {
        if self.zeta > 0.0 {
            1.0 / (2.0 * self.zeta)
        } else {
            f64::INFINITY
        }
    }

    pub fn positive(&self) -> Vec<f64> {
        self.primary[0]
            .iter()
            .zip(&self.residual[0])
            .map(|(a, b)| a.max(*b))
            .collect()
    }

    pub fn negative(&self) -> Vec<f64> {
        self.primary[1]
            .iter()
            .zip(&self.residual[1])
            .map(|(a, b)| a.max(*b))
            .collect()
    }

    pub fn maximax(&self) -> Vec<f64> {
        self.positive()
            .iter()
            .zip(self.negative())
            .map(|(a, b)| a.max(b))
            .collect()
    }

    /// ω |z|max (m/s), the tripartite plot's.
    pub fn pseudo_velocity(&self) -> Vec<f64> {
        self.f
            .iter()
            .zip(&self.displacement)
            .map(|(f, z)| TWO_PI * f * z)
            .collect()
    }

    /// The maximax at f, interpolated in log–log (clamped at the ends, as `np.interp`).
    pub fn at(&self, f: f64) -> f64 {
        let lf: Vec<f64> = self.f.iter().map(|v| v.ln()).collect();
        let ly: Vec<f64> = self.maximax().iter().map(|v| v.ln()).collect();
        interp(f.ln(), &lf, &ly).exp()
    }
}

/// `np.interp`: linear between the knots, the end values outside them.
pub fn interp(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len();
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[n - 1] {
        return ys[n - 1];
    }
    let i = xs.partition_point(|v| *v <= x).max(1) - 1;
    let r = (x - xs[i]) / (xs[i + 1] - xs[i]);
    ys[i] + r * (ys[i + 1] - ys[i])
}

/// The shock response spectrum of the record over the oscillators at f (Hz), damping ζ < 1.
pub fn srs(rec: &Record, f: &[f64], zeta: f64) -> Result<Spectrum> {
    if !(0.0..1.0).contains(&zeta) {
        return Err("the oscillators' damping must be below critical".into());
    }
    let p = vib_kernels::srs::srs_peaks(&rec.a, rec.h(), f, zeta)?;
    let pos = |v: &Vec<f64>| v.iter().map(|x| x.max(0.0)).collect::<Vec<f64>>();
    Ok(Spectrum {
        f: f.to_vec(),
        zeta,
        primary: [pos(&p[0]), pos(&p[1])],
        residual: [pos(&p[2]), pos(&p[3])],
        displacement: pos(&p[4]),
    })
}

/// One oscillator's response at the record's h, through the record and `tail` s after (`Oscillator`).
#[derive(Clone, Debug, PartialEq)]
pub struct Oscillator {
    pub f: f64,
    pub zeta: f64,
    pub t: Vec<f64>,
    pub acceleration: Vec<f64>,
    pub displacement: Vec<f64>,
    pub end: f64,
}

pub fn oscillator(rec: &Record, f: f64, zeta: f64, tail: f64) -> Oscillator {
    let lam = poles(&[f], zeta)[0];
    let h = rec.h();
    let (mu, c0, c1) = foh(lam, h);
    let mut eta = Vec::with_capacity(rec.a.len());
    let (mut e, mut prev) = (c64::new(0.0, 0.0), 0.0);
    for &a in &rec.a {
        e = mu * e + c0 * prev + c1 * a;
        prev = a;
        eta.push(e);
    }
    let n = (tail * rec.fs).round() as usize;
    for i in 1..=n {
        eta.push(e * (lam * (i as f64 * h)).exp());
    }
    let lam2 = lam * lam;
    Oscillator {
        f,
        zeta,
        t: (0..eta.len()).map(|k| k as f64 * h).collect(),
        acceleration: eta.iter().map(|e| 2.0 * (lam2 * e).re).collect(),
        displacement: eta.iter().map(|e| 2.0 * e.re).collect(),
        end: rec.duration(),
    }
}

// ------------------------------------------------------------- the chain on a shaken base
/// The chain under its base's acceleration (`ChainResponse`): displacements relative to the base (m) and absolute
/// accelerations (m/s²), a row per sample.
#[derive(Clone, Debug, PartialEq)]
pub struct ChainResponse {
    pub displacement: Vec<Vec<f64>>,
    pub acceleration: Vec<Vec<f64>>,
}

/// The chain from rest, its base accelerated by a (m/s², linear between samples 1/fs apart): in coordinates
/// relative to the base each mass is pushed by −m a, by the exact FOH update.
pub fn chain_response(system: &ChainSystem, a: &[f64], fs: f64) -> Result<ChainResponse> {
    let lin = system.linear();
    let n = lin.n();
    let (sa, sb) = lin.state_space();
    let ns = 2 * n;
    let b: Vec<f64> = (0..ns)
        .map(|i| -(0..n).map(|j| sb.at(i, j) * lin.masses()[j]).sum::<f64>())
        .collect();
    let (phi, g0, g1) = foh_input_step(&sa, &b, None, 1.0 / fs);
    let mut z = vec![0.0; ns];
    let mut prev = 0.0;
    let (mut disp, mut acc) = (Vec::with_capacity(a.len()), Vec::with_capacity(a.len()));
    for &u in a {
        let next: Vec<f64> = (0..ns)
            .map(|i| (0..ns).map(|j| phi.at(i, j) * z[j]).sum::<f64>() + g0[i] * prev + g1[i] * u)
            .collect();
        z = next;
        prev = u;
        disp.push(z[..n].to_vec());
        acc.push(
            (0..n)
                .map(|i| (0..ns).map(|j| sa.at(n + i, j) * z[j]).sum::<f64>() + u * b[n + i] + u)
                .collect(),
        );
    }
    Ok(ChainResponse {
        displacement: disp,
        acceleration: acc,
    })
}

// ------------------------------------------------------------- synthesis to a target spectrum
pub fn target_band(pulse: &Pulse) -> (f64, f64) {
    (pulse.knee / SYNTH_SPAN, pulse.knee * SYNTH_SPAN)
}

/// The synthesis's target SRS (m/s², at SYNTH_Q): `peak` above the knee, ∝ f below it; NaN outside the band.
pub fn target(pulse: &Pulse, f: &[f64]) -> Vec<f64> {
    let (lo, hi) = target_band(pulse);
    f.iter()
        .map(|&f| {
            if f >= lo * (1.0 - 1e-9) && f <= hi * (1.0 + 1e-9) {
                pulse.peak * G * (f / pulse.knee).min(1.0)
            } else {
                f64::NAN
            }
        })
        .collect()
}

pub fn components(pulse: &Pulse) -> Vec<f64> {
    let (lo, hi) = target_band(pulse);
    let count = (SYNTH_PER_OCTAVE * (hi / lo).log2()).round() as usize + 1;
    (0..count)
        .map(|i| lo * (hi / lo).powf(i as f64 / (count - 1) as f64))
        .collect()
}

/// The components' half-cycles and ζ (wavelets'), delays and waveforms.
type Components = (Option<Vec<f64>>, Option<Vec<f64>>, Vec<f64>, Vec<Vec<f64>>);
/// A synthesis round: its worst error (dB), number, record, amplitudes and errors.
type Round = (f64, usize, Vec<f64>, Vec<f64>, Vec<f64>);

/// A record of damped sines or wavelets whose SRS at Q = SYNTH_Q meets the pulse's target: each component's
/// amplitude multiplied by the target over the SRS at its frequency until all are within SYNTH_TOLERANCE dB (or the
/// worst hasn't improved for SYNTH_PATIENCE rounds: the best is kept), signs alternating, delays drawn from `seed`.
pub fn synthesize(pulse: &Pulse, fs: f64) -> Result<Record> {
    let f = components(pulse);
    let t_len = pulse.length();
    let k = 2usize.max((t_len * fs - 1e-9).ceil() as usize);
    let fs = k as f64 / t_len;
    let t: Vec<f64> = (0..=k).map(|i| i as f64 / fs).collect();
    let w: Vec<f64> = f.iter().map(|f| TWO_PI * f).collect();
    let mut rng = Rng::new(pulse.seed);
    let (half, zeta, delay, basis): Components = if pulse.shape == Shape::Wavelets {
        let half: Vec<f64> = f
            .iter()
            .map(|fi| (2.0 * (WAVELET_FIRST * fi / f[0] / 2.0).floor() + 1.0).clamp(3.0, WAVELET_MOST))
            .collect();
        let span: Vec<f64> = half.iter().zip(&f).map(|(n, f)| n / (2.0 * f)).collect();
        let delay: Vec<f64> = span
            .iter()
            .map(|s| WAVELET_SPREAD * ((t_len - s) * rng.uniform()))
            .collect();
        let basis = (0..f.len())
            .map(|i| {
                t.iter()
                    .map(|&tt| {
                        let s = tt - delay[i];
                        if (0.0..=span[i]).contains(&s) {
                            (w[i] * s / half[i]).sin() * (w[i] * s).sin()
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
        (Some(half), None, delay, basis)
    } else {
        let zeta: Vec<f64> = w.iter().map(|w| SINE_ZETA.max(SINE_DECAY / (w * t_len))).collect();
        let delay: Vec<f64> = (0..f.len()).map(|_| SINE_SPREAD * t_len * rng.uniform()).collect();
        let basis = (0..f.len())
            .map(|i| {
                t.iter()
                    .map(|&tt| {
                        let s = (tt - delay[i]).max(0.0);
                        (-(zeta[i] * w[i]) * s).exp() * (w[i] * s).sin()
                    })
                    .collect()
            })
            .collect();
        (None, Some(zeta), delay, basis)
    };
    let goal = target(pulse, &f);
    let mut amplitude: Vec<f64> = goal
        .iter()
        .enumerate()
        .map(|(i, g)| if i % 2 == 1 { -1.0 } else { 1.0 } * SYNTH_START * g)
        .collect();
    let z = 1.0 / (2.0 * SYNTH_Q);
    let mut best: Option<Round> = None;
    for it in 1..=SYNTH_ITERATIONS {
        let a: Vec<f64> = (0..t.len())
            .map(|j| amplitude.iter().zip(&basis).map(|(c, b)| c * b[j]).sum())
            .collect();
        let got = srs(&Record::new(*pulse, fs, a.clone(), None), &f, z)?.maximax();
        let ratio: Vec<f64> = goal.iter().zip(&got).map(|(g, s)| g / s).collect();
        let error: Vec<f64> = ratio.iter().map(|r| 20.0 * r.log10()).collect();
        let worst = error.iter().fold(0.0f64, |m, e| m.max(e.abs()));
        if best.as_ref().is_none_or(|b| worst < b.0) {
            best = Some((worst, it, a, amplitude.clone(), error));
        }
        let since = it - best.as_ref().map_or(it, |b| b.1);
        if worst < SYNTH_TOLERANCE || since >= SYNTH_PATIENCE {
            break;
        }
        for (c, r) in amplitude.iter_mut().zip(&ratio) {
            *c *= r;
        }
    }
    let (_, it, a, amplitude, error) = best.ok_or("no synthesis round")?;
    let mut rec = Record::new(*pulse, fs, a, None);
    rec.synthesis = Some(Synthesis {
        f,
        amplitude,
        delay,
        half_cycles: half,
        zeta,
        error,
        iterations: it,
    });
    Ok(rec)
}

// The trials' plain form (`plain`).
crate::plain_by_name!(Shape, Shape::from_key);
