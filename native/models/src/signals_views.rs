//! Signals & spectra's state and views, `view_models/signals.py`: the state (`SignalsState`) and the run it makes,
//! the texts under the boxes, the block filling (`time_view`), the spectrum against its truth (`spectrum_view`), the
//! body's forces (`free_body`), the readout, and the three tabs (`windows_view`, `spectrogram_view`, `sensor_view`).
//! The trials themselves, their notes and predictions are the export's (`native/data/signals_page.json`).
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/signals_views.rs` holds them to
//! `tests/golden/signals_views.json` (a noisy run's samples by the parts that don't depend on its draws: the noise is
//! the app's own, `live_signals`' module). A window's properties take a padded transform of the block, a million
//! points for the longest: `props` keeps each it has worked out.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Mutex, OnceLock};

use crate::free_body::{ArrowScale, FreeBody, arrow, fsum};
use crate::live_signals::{
    Acquisition, Body, Channel, Drive, Excitation, LiveSignals, Sensor, accelerances, blow_spectrum, random_psd,
};
use crate::oscillator::geomspace;
use crate::plot::Curve;
use crate::signals::{
    FILTER_RATIO, WINDOWS, Window, WindowProps, apparent, base_excited, kernel, mass_loaded, nearest_line_reading,
    usable_band, window, window_props,
};
use crate::text::{fixed, fmt, number, number_with};
use crate::transient::linspace;

const TWO_PI: f64 = 2.0 * PI;
/// 64 … 16384 samples.
pub const BLOCKS: [usize; 9] = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384];
pub const TAB_WINDOWS: usize = 0;
pub const TAB_SPECTROGRAM: usize = 1;
pub const TAB_SENSORS: usize = 2;
pub const TABS: [&str; 3] = ["Windows", "Spectrogram", "Sensors"];
/// Samples the close-up shows.
pub const CLOSE_UP: usize = 64;
/// Most points the window's outline is drawn with.
pub const WINDOW_POINTS: usize = 512;
/// Samples in a block drawn as dots (more: a line).
pub const SYMBOLS_UP_TO: usize = 2048;
/// Lines either side drawn on the Windows tab.
pub const SPAN: f64 = 12.0;
/// The Sensors tab's frequency ratios.
pub const SENSOR_POINTS: usize = 1200;
/// A true spectrum's points up to Nyquist.
pub const TRUTH_POINTS: usize = 1500;
/// The spectrogram's color spans this far below the strongest.
pub const SPECTROGRAM_DB: f64 = 60.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scale {
    Amplitude,
    Psd,
}

crate::plain_by_name!(Scale, [Scale::Amplitude, Scale::Psd]);

pub const SCALES: [Scale; 2] = [Scale::Amplitude, Scale::Psd];

impl Scale {
    pub fn name(self) -> &'static str {
        match self {
            Scale::Amplitude => "Peak amplitude",
            Scale::Psd => "PSD",
        }
    }
}

/// How a trial sets it going: the tones as they'd be after running for ever, or from rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Start {
    Settled,
    Run,
}

crate::plain_by_name!(Start, [Start::Settled, Start::Run]);

/// The page's state (`SignalsState`): the body, the accelerometer, the force, the acquisition, how the spectrum is
/// scaled, the close-up, the tab and how a trial sets it going (None: at rest, waiting for Start). The overlap is
/// in percent.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct SignalsState {
    pub mass: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub sensor_mass: f64,
    pub sensor_hz: f64,
    pub sensor_zeta: f64,
    pub drive: Drive,
    pub f1: f64,
    pub force1: f64,
    pub f2: f64,
    pub force2: f64,
    pub sweep: f64,
    pub random: f64,
    pub hammer: f64,
    pub tip: f64,
    pub auto_hit: bool,
    pub fs: f64,
    pub filtered: bool,
    pub noise: f64,
    pub block: usize,
    pub window: Window,
    pub overlap: f64,
    pub averages: usize,
    pub channel: Channel,
    pub scale: Scale,
    pub zoom: bool,
    pub tab: usize,
    pub start: Option<Start>,
}

impl Default for SignalsState {
    fn default() -> Self {
        Self {
            mass: 1.0,
            stiffness: 35_530.6, // 30 Hz with 1 kg
            damping: 7.54,       // ζ = 2 %
            sensor_mass: 0.01,   // kg: the accelerometer, its case and mounting
            sensor_hz: 30_000.0,
            sensor_zeta: 0.01,
            drive: Drive::Tones,
            f1: 50.0,
            force1: 1.0,
            f2: 120.0,
            force2: 0.1,
            sweep: 4.0,
            random: 1.0,
            hammer: 100.0,
            tip: 0.001,
            auto_hit: false,
            fs: 1024.0,
            filtered: true,
            noise: 0.0,
            block: 1024,
            window: Window::Hann,
            overlap: 50.0,
            averages: 1,
            channel: Channel::Acceleration,
            scale: Scale::Amplitude,
            zoom: false,
            tab: TAB_WINDOWS,
            start: None,
        }
    }
}

pub fn body(s: &SignalsState) -> Body {
    Body {
        mass: s.mass,
        stiffness: s.stiffness,
        damping: s.damping,
    }
}

pub fn sensor(s: &SignalsState) -> Sensor {
    Sensor {
        mass: s.sensor_mass,
        hz: s.sensor_hz,
        zeta: s.sensor_zeta,
    }
}

pub fn excitation(s: &SignalsState) -> Excitation {
    Excitation {
        drive: s.drive,
        f1: s.f1,
        force1: s.force1,
        f2: s.f2,
        force2: s.force2,
        sweep: s.sweep,
        random: s.random,
        hammer: s.hammer,
        tip: s.tip,
        auto_hit: s.auto_hit,
    }
}

pub fn acquisition(s: &SignalsState) -> Acquisition {
    Acquisition {
        fs: s.fs,
        filtered: s.filtered,
        noise: s.noise,
        block: s.block,
        window: s.window,
        overlap: s.overlap / 100.0,
        averages: s.averages,
        channel: s.channel,
    }
}

/// A run of the state from rest (settled, if it says so).
pub fn live(s: &SignalsState) -> LiveSignals {
    let mut run = LiveSignals::new(body(s), sensor(s), excitation(s), acquisition(s), 1);
    if s.start == Some(Start::Settled) {
        run.settle();
    }
    run
}

/// The run changed to the state as it runs (`LiveSignals`' rules).
pub fn configure(run: &mut LiveSignals, s: &SignalsState) {
    run.set_body(body(s));
    run.set_sensor(sensor(s));
    run.set_excitation(excitation(s));
    run.set_acquisition(acquisition(s));
}

/// The body's natural frequency, with the accelerometer's mass on it (`loaded`) or without.
pub fn natural_hz(s: &SignalsState, loaded: bool) -> f64 {
    let bare = (s.stiffness / s.mass).sqrt() / TWO_PI;
    if loaded {
        mass_loaded(bare, s.mass, s.sensor_mass)
    } else {
        bare
    }
}

pub fn zeta(s: &SignalsState) -> f64 {
    s.damping / (2.0 * (s.stiffness * (s.mass + s.sensor_mass)).sqrt())
}

fn sig(x: f64) -> String {
    number(x, 3)
}

pub fn info(s: &SignalsState) -> String {
    let (bare, on) = (natural_hz(s, false), natural_hz(s, true));
    format!(
        "f<sub>n</sub> = {} Hz with the accelerometer's {} on it ({} Hz without), ζ = {}.",
        number(on, 4),
        grams(s.sensor_mass),
        number(bare, 4),
        sig(zeta(s))
    )
}

/// A printed number's sign as a minus, not a hyphen.
fn minus(text: &str) -> String {
    text.replace('-', "−")
}

/// A level in dB to two places, signed (0.00 when it rounds to it).
fn db(level: f64) -> String {
    if level.abs() < 0.005 {
        return "0.00".into();
    }
    minus(&format!("{}{}", if level > 0.0 { "+" } else { "" }, fixed(level, 2)))
}

fn grams(kg: f64) -> String {
    if kg < 1.0 {
        format!("{} g", sig(1000.0 * kg))
    } else {
        format!("{} kg", sig(kg))
    }
}

/// Python's `round`: halves to even.
fn round_half_even(x: f64) -> f64 {
    x.round_ties_even()
}

pub fn acquisition_note(s: &SignalsState) -> String {
    let step = round_half_even(s.block as f64 * (1.0 - s.overlap / 100.0)).max(1.0);
    let record = s.block as f64 + (s.averages as f64 - 1.0) * step;
    let good = if s.filtered {
        format!("; good to f<sub>s</sub>/2.56 = {}", fmt(s.fs / FILTER_RATIO, "Hz"))
    } else {
        String::new()
    };
    format!(
        "Block T = {}, lines Δf = {} apart up to Nyquist, {}{good}. {} average{}: a record of {}.",
        fmt(s.block as f64 / s.fs, "s"),
        fmt(s.fs / s.block as f64, "Hz"),
        fmt(s.fs / 2.0, "Hz"),
        s.averages,
        if s.averages > 1 { "s" } else { "" },
        fmt(record / s.fs, "s")
    )
}

/// The window's properties (`window_props`), each worked out once.
pub fn props(kind: Window, block: usize) -> WindowProps {
    static KEPT: OnceLock<Mutex<HashMap<(Window, usize), WindowProps>>> = OnceLock::new();
    let kept = KEPT.get_or_init(Default::default);
    if let Some(p) = kept.lock().expect("not poisoned").get(&(kind, block)) {
        return *p;
    }
    let p = window_props(kind, block);
    kept.lock().expect("not poisoned").insert((kind, block), p);
    p
}

/// The window's noise bandwidth in lines, N Σw²/(Σw)² (`window_props`' `enbw`, without its transform).
pub fn enbw(kind: Window, n: usize) -> f64 {
    let w = window(kind, n);
    let sum: f64 = w.iter().sum();
    n as f64 * w.iter().map(|v| v * v).sum::<f64>() / (sum * sum)
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |m, x| m.max(x.abs()))
}

// ------------------------------------------------------------------ the block filling

#[derive(Clone, Debug, PartialEq)]
pub struct TimeView {
    pub analog: Curve, // what the sampler sees, between the samples
    pub samples: Curve,
    pub dots: bool,   // the samples drawn as dots (not too many of them)
    pub upper: Curve, // the window over the block, scaled to its largest sample so far
    pub lower: Curve,
    pub blows: Curve,     // the hammer's blows within the span, at 0
    pub span: (f64, f64), // the time axis
    pub peak: f64,        // the largest |value| shown (the y axis fits it)
    pub label: &'static str,
    pub units: &'static str,
}

fn analog_column(s: &SignalsState) -> usize {
    let acc = s.channel == Channel::Acceleration;
    match (s.filtered, acc) {
        (true, true) => 4,
        (true, false) => 5,
        (false, true) => 2,
        (false, false) => 3,
    }
}

pub fn time_view(run: &LiveSignals, s: &SignalsState) -> TimeView {
    let (ft, fx) = run.filling();
    let (n, fs) = (s.block, s.fs);
    let t0 = ft.first().copied().unwrap_or_else(|| run.next_sample());
    let (lo, hi) = if s.zoom {
        let hi = run.t.max(t0 + (CLOSE_UP - 1) as f64 / fs);
        (hi - (CLOSE_UP - 1) as f64 / fs, hi)
    } else {
        (t0, t0 + (n - 1) as f64 / fs)
    };
    let from = run.trace.window_start((run.t - lo).max(0.0) + 1e-9);
    let column = analog_column(s);
    let (mut ax, mut ay) = (vec![], vec![]);
    for i in from..run.trace.len() {
        if run.trace.t[i] >= lo - 1e-12 {
            ax.push(run.trace.t[i]);
            ay.push(run.trace.row(i)[column]);
        }
    }
    let (mut sx, mut sy) = (vec![], vec![]);
    for (&t, &x) in ft.iter().zip(fx) {
        if t >= lo - 1e-12 && t <= hi + 1e-12 {
            sx.push(t);
            sy.push(x);
        }
    }
    let top = max_abs(fx);
    let peak = top.max(max_abs(&ay));
    let every = (n / WINDOW_POINTS).max(1);
    let gain = if top != 0.0 {
        top
    } else if peak != 0.0 {
        peak
    } else {
        1.0
    };
    let (mut wt, mut w) = (vec![], vec![]);
    if !s.zoom {
        // a few samples close up: the block's window would be a flat line across them
        let points = window(s.window, n);
        for k in (0..n).step_by(every) {
            wt.push(t0 + k as f64 / fs);
            w.push(points[k] * gain);
        }
    }
    let blows: Vec<f64> = run.blows.iter().copied().filter(|b| lo <= *b && *b <= hi).collect();
    let acc = s.channel == Channel::Acceleration;
    TimeView {
        analog: Curve::new(ax, ay),
        samples: Curve::new(sx, sy),
        dots: s.zoom || n <= SYMBOLS_UP_TO,
        upper: Curve::new(wt.clone(), w.clone()),
        lower: Curve::new(wt, w.iter().map(|v| -v).collect()),
        blows: Curve::new(blows.clone(), vec![0.0; blows.len()]),
        span: (lo, hi),
        peak,
        label: if acc { "Acceleration" } else { "Force" },
        units: if acc { "m/s²" } else { "N" },
    }
}

// ------------------------------------------------------------------ the spectrum

#[derive(Clone, Debug, PartialEq)]
pub struct SpectrumView {
    pub spectrum: Curve,          // the analyzer's average (empty before its first block)
    pub tones: Curve,             // each tone's true value where it should show
    pub truth: Curve,             // the random force's or a blow's true spectrum through the body
    pub noise: Curve,             // the measurement noise's expected level
    pub band: Option<(f64, f64)>, // past f_s/2.56: what the filter cuts (None: no filter)
    pub nyquist: f64,
    pub y_range: (f64, f64), // log10
    pub label: &'static str,
    pub units: String,
    pub note: String,
}

fn is_psd(s: &SignalsState) -> bool {
    s.scale == Scale::Psd
}

/// The peak amplitude a line reads of a density `psd` (its expected level): √(2 G B), B the window's noise
/// bandwidth, ENBW Δf.
fn as_amplitude(psd: f64, s: &SignalsState, enbw: f64) -> f64 {
    (2.0 * psd * enbw * s.fs / s.block as f64).sqrt()
}

/// NumPy's `union1d`: the sorted values of both, each once.
fn union(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut all: Vec<f64> = a.iter().chain(b).copied().collect();
    all.sort_by(f64::total_cmp);
    all.dedup();
    all
}

/// The random force's (or a triggered blow's) true spectrum, through the body for the acceleration.
fn truth(run: &LiveSignals, s: &SignalsState, enbw: f64) -> Curve {
    let nyquist = s.fs / 2.0;
    let fn_ = natural_hz(s, true);
    let width = 2.0 * zeta(s) * fn_; // dense across the mode's peak, however narrow
    let near: Vec<f64> = linspace(fn_ - 20.0 * width, fn_ + 20.0 * width, 401)
        .into_iter()
        .filter(|f| *f > 0.0 && *f < nyquist)
        .collect();
    let hz = union(&linspace(0.0, nyquist, TRUTH_POINTS), &near);
    let acc = s.channel == Channel::Acceleration;
    let through: Vec<f64> = if acc {
        accelerances(&run.body, &run.sensor, &hz)
            .iter()
            .map(|a| a.norm())
            .collect()
    } else {
        vec![1.0; hz.len()]
    };
    if s.drive == Drive::Noise && s.random > 0.0 {
        let psd: Vec<f64> = random_psd(s.random, &hz)
            .iter()
            .zip(&through)
            .map(|(p, a)| a * a * p)
            .collect();
        let y = if is_psd(s) {
            psd
        } else {
            psd.iter().map(|p| as_amplitude(*p, s, enbw)).collect()
        };
        return Curve::new(hz, y);
    }
    if s.auto_hit && s.overlap == 0.0 && !is_psd(s) {
        // a blow at each block's start, the motion dying away inside it: a line reads 2 f_s |X(f)| / N
        let blow = blow_spectrum(s.hammer, s.tip, &hz);
        let y = through
            .iter()
            .zip(&blow)
            .map(|(a, b)| 2.0 * s.fs * a * b.norm() / s.block as f64)
            .collect();
        return Curve::new(hz, y);
    }
    Curve::empty()
}

fn capitalized(text: &str) -> String {
    let mut chars = text.chars();
    match chars.next() {
        Some(c) => c.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

pub fn spectrum_view(run: &LiveSignals, s: &SignalsState) -> SpectrumView {
    let psd = is_psd(s);
    let acc = s.channel == Channel::Acceleration;
    let unit = if acc { "m/s²" } else { "N" };
    let nyquist = s.fs / 2.0;
    let spec = run.spectrum();
    let enbw = enbw(s.window, s.block);
    let df = s.fs / s.block as f64;
    let values: Vec<f64> = spec
        .as_ref()
        .map(|sp| if psd { sp.psd.clone() } else { sp.amplitude.clone() })
        .unwrap_or_default();
    let curve = spec
        .as_ref()
        .map(|sp| Curve::new(sp.freqs.clone(), values.iter().map(|v| v.max(1e-300)).collect()))
        .unwrap_or_default();

    let mut texts = vec![];
    let (mut tx, mut ty) = (vec![], vec![]);
    for tone in run.tone_truth() {
        let a = if acc { tone.acceleration } else { tone.force };
        let shown = apparent(tone.hz, s.fs);
        tx.push(shown);
        ty.push(if psd { a * a / 2.0 / (enbw * df) } else { a });
        let mut place = fmt(tone.hz, "Hz");
        if (shown - tone.hz).abs() > 1e-9 {
            place += &format!(", shown at {}", fmt(shown, "Hz"));
        }
        match &spec {
            None => texts.push(format!("{place}: truly {} {unit}", number(a, 4))),
            Some(_) if psd => texts.push(format!(
                "{place}: its power {} ({unit})² spread over {} lines",
                sig(a * a / 2.0),
                sig(enbw)
            )),
            Some(sp) => {
                let (at, reads) = nearest_line_reading(sp, shown);
                let off = if a > 0.0 && reads > 0.0 {
                    20.0 * (reads / a).log10()
                } else {
                    0.0
                };
                texts.push(format!(
                    "{place}: truly {}, reads {} at {} ({} dB)",
                    number(a, 4),
                    number(reads, 4),
                    fmt(at, "Hz"),
                    db(off)
                ));
            }
        }
    }
    let mut noise = Curve::empty();
    if acc && s.noise > 0.0 {
        let level = if psd {
            s.noise * s.noise / nyquist
        } else {
            2.0 * s.noise * (enbw / s.block as f64).sqrt()
        };
        noise = Curve::new(vec![0.0, nyquist], vec![level, level]);
    }
    let truth = truth(run, s, enbw);
    if let Some(sp) = &spec {
        let area = sp.psd.iter().sum::<f64>() * sp.df;
        texts.push(format!(
            "the PSD's area, the mean square, {} ({unit})²",
            number(area, 4)
        ));
    }
    let joined = texts.join("; ");
    let mut note = if joined.is_empty() {
        "No tones: the spectrum's truth is drawn dashed.".to_string()
    } else {
        capitalized(&joined) + "."
    };
    if spec.is_none() {
        note = format!("Start it: the spectrum shows once the first block is full. {note}");
    }

    let mut tops = vec![];
    if !values.is_empty() {
        tops.push(values.iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v)));
    }
    if !ty.is_empty() {
        tops.push(ty.iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v)));
    }
    if !truth.y.is_empty() {
        tops.push(truth.y.iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v)));
    }
    if !noise.y.is_empty() {
        tops.push(noise.y[0]);
    }
    let most = tops.iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v));
    let top = if !tops.is_empty() && most > 0.0 { most } else { 1.0 };
    let low = values
        .iter()
        .copied()
        .filter(|v| *v > 0.0)
        .fold(f64::INFINITY, f64::min);
    let low = if low.is_finite() { low } else { top * 1e-4 };
    let bottom = low.max(top * 1e-7);
    SpectrumView {
        spectrum: curve,
        tones: Curve::new(tx, ty),
        truth,
        noise,
        band: s.filtered.then_some((s.fs / FILTER_RATIO, nyquist)),
        nyquist,
        y_range: (bottom.log10() - 0.3, top.log10() + 0.5),
        label: if psd { "PSD" } else { "Amplitude" },
        units: if psd {
            format!("({unit})²/Hz")
        } else {
            unit.to_string()
        },
        note,
    }
}

/// The forces on the body now: its spring's, its damper's, the force on it (the shaker's and the hammer's) and the
/// accelerometer's, which pushes back as it's carried along (m<sub>s</sub> times its acceleration).
pub fn free_body(run: &LiveSignals, scale: Option<&mut ArrowScale>) -> FreeBody {
    let (y, v, w, u) = (run.x[0], run.x[1], run.x[2], run.x[3]);
    let (b, sn) = (&run.body, &run.sensor);
    let drive = if run.trace.is_empty() {
        0.0
    } else {
        run.trace.row(run.trace.len() - 1)[3]
    };
    let arrows = vec![
        arrow("spring", "kx", -b.stiffness * y, "energy.potential", None),
        arrow("damper", "cẋ", -b.damping * v, "energy.dissipated", None),
        arrow("drive", "f", drive, "force", None),
        arrow(
            "sensor",
            "sensor",
            sn.stiffness() * (w - y) + sn.damping() * (u - v),
            "muted",
            None,
        ),
    ];
    let total = fsum(arrows.iter().map(|a| a.value));
    let net = arrow("net", "mẍ", total, "strong", None);
    let largest = arrows.iter().chain([&net]).fold(0.0f64, |m, a| m.max(a.value.abs()));
    let k = match scale {
        Some(scale) => scale.update(run.t, largest),
        None if largest > 0.0 => 1.0 / largest,
        None => 0.0,
    };
    FreeBody {
        arrows,
        net,
        scale: k,
        ..FreeBody::default()
    }
}

/// What acts on the body, and how far the average has come.
pub fn readout(run: &LiveSignals, s: &SignalsState) -> String {
    let e = run.excitation;
    let mut acting = match e.drive {
        Drive::Tones => {
            let tones: Vec<String> = [(e.f1, e.force1), (e.f2, e.force2)]
                .into_iter()
                .filter(|(_, f)| *f > 0.0)
                .map(|(hz, f)| format!("{} at {}", fmt(f, "N"), fmt(hz, "Hz")))
                .collect();
            match tones.len() {
                2 => format!("two tones, {}", tones.join(" and ")),
                1 => format!("a tone, {}", tones[0]),
                _ => String::new(),
            }
        }
        Drive::Chirp => format!(
            "a chirp of {}, {} to {} every {}",
            fmt(e.force1, "N"),
            fmt(e.f1, "Hz"),
            fmt(e.f2, "Hz"),
            fmt(e.sweep, "s")
        ),
        Drive::Noise => format!("a random force of RMS {}", fmt(e.random, "N")),
        Drive::None => String::new(),
    };
    let hammer = format!("the hammer ({} over {})", fmt(e.hammer, "N"), fmt(e.tip, "s"));
    if e.auto_hit {
        if !acting.is_empty() {
            acting += "; ";
        }
        acting += &format!("{hammer} at each block's start");
    }
    let mut parts = vec![if acting.is_empty() {
        format!("Nothing acting: tap the mass, or Hit, for {hammer}.")
    } else {
        format!("Acting: {acting}.")
    }];
    let have = run.averaged();
    let (ft, _) = run.filling();
    let left = (s.block - ft.len()) as f64 / s.fs;
    if have == 0 {
        parts.push(format!(
            "The first block is {} % full ({} to go).",
            number(100.0 * ft.len() as f64 / s.block as f64, 2),
            fmt(left, "s")
        ));
    } else {
        let done = if s.averages == 1 {
            "Each block shown as it fills, not averaged".to_string()
        } else if have < s.averages {
            if have > 1 {
                format!("{have} blocks averaged of {}", s.averages)
            } else {
                format!("1 block averaged of {}", s.averages)
            }
        } else {
            format!("The last {} blocks averaged", s.averages)
        };
        parts.push(format!("{done}; the next in {}.", fmt(left, "s")));
    }
    parts.join(" ")
}

// ------------------------------------------------------------------ the tabs

#[derive(Clone, Debug, PartialEq)]
pub struct WindowsView {
    pub kernels: Vec<Curve>, // each window's spectrum about a line, dB against the offset in lines
    pub shapes: Vec<Curve>,  // each window across the block
    pub current: usize,      // the one in use
    pub note: String,
}

pub fn windows_view(s: &SignalsState) -> WindowsView {
    let u = linspace(0.0, 1.0, 257);
    let mut kernels = vec![];
    let mut shapes = vec![];
    for w in WINDOWS {
        let (bins, level) = kernel(w, SPAN, 256, 64);
        kernels.push(Curve::new(bins, level.iter().map(|l| l.max(-140.0)).collect()));
        shapes.push(Curve::new(u.clone(), window(w, 257)));
    }
    let p = props(s.window, s.block);
    let note = format!(
        "{}: main lobe {} lines each side, highest sidelobe {} dB, scalloping loss {} dB, noise bandwidth {} lines \
         ({} here).",
        s.window.name(),
        fixed(p.main_lobe, 0),
        minus(&fixed(p.sidelobe_db, 0)),
        minus(&fixed(p.scalloping_db, 2)),
        fixed(p.enbw, 2),
        fmt(p.enbw * s.fs / s.block as f64, "Hz")
    );
    WindowsView {
        kernels,
        shapes,
        current: WINDOWS.iter().position(|w| *w == s.window).expect("a window"),
        note,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpectrogramView {
    /// A row a line (frequency), a column a block (time), 0 … 1 over `SPECTROGRAM_DB`.
    pub image: Vec<Vec<f64>>,
    /// x, y, width, height in s and Hz (empty: width 0).
    pub rect: (f64, f64, f64, f64),
    pub nyquist: f64,
    pub note: String,
}

pub fn spectrogram_view(run: &LiveSignals, s: &SignalsState) -> SpectrogramView {
    let (times, freqs, amp) = run.spectrogram();
    let nyquist = s.fs / 2.0;
    if times.len() < 2 {
        return SpectrogramView {
            image: vec![],
            rect: (0.0, 0.0, 0.0, 0.0),
            nyquist,
            note: "Each block lands here as it fills: run it a while.".into(),
        };
    }
    let level: Vec<Vec<f64>> = amp
        .iter()
        .map(|row| row.iter().map(|a| 20.0 * a.max(1e-12).log10()).collect())
        .collect();
    let top = level.iter().flatten().fold(f64::NEG_INFINITY, |m, v| m.max(*v));
    let image = (0..freqs.len())
        .map(|line| {
            level
                .iter()
                .map(|row| ((row[line] - (top - SPECTROGRAM_DB)) / SPECTROGRAM_DB).clamp(0.0, 1.0))
                .collect()
        })
        .collect();
    let dt = times[1] - times[0];
    let df = s.fs / s.block as f64;
    let note = format!(
        "{} blocks of {}, {} apart, lines {} apart; the color spans {} dB below the strongest. Δf Δt = {}.",
        times.len(),
        fmt(s.block as f64 / s.fs, "s"),
        fmt(dt, "s"),
        fmt(df, "Hz"),
        sig(SPECTROGRAM_DB),
        sig(df * s.block as f64 / s.fs)
    );
    SpectrogramView {
        image,
        rect: (
            times[0] - dt / 2.0,
            0.0,
            dt * times.len() as f64,
            freqs[freqs.len() - 1] + df,
        ),
        nyquist,
        note,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SensorView {
    pub accelerometer: Curve, // reading over truth against f/f_n (the sensor's)
    pub seismometer: Curve,
    pub lag: Curve,   // the accelerometer's lag, degrees
    pub tones: Curve, // where the tones sit on the accelerometer's curve
    pub note: String,
}

pub fn sensor_view(s: &SignalsState) -> SensorView {
    let ratios = geomspace(0.01, 100.0, SENSOR_POINTS);
    let read: Vec<(f64, f64, f64)> = ratios.iter().map(|&r| base_excited(r, s.sensor_zeta)).collect();
    let rs: Vec<f64> = [(s.f1, s.force1), (s.f2, s.force2)]
        .into_iter()
        .filter(|(_, a)| *a > 0.0)
        .map(|(f, _)| f / s.sensor_hz)
        .collect();
    let on_tones: Vec<f64> = if s.drive == Drive::Tones {
        rs.iter().map(|&r| base_excited(r, s.sensor_zeta).0).collect()
    } else {
        vec![]
    };
    let (up, down) = (
        usable_band(s.sensor_zeta, 0.05, true),
        usable_band(s.sensor_zeta, 0.05, false),
    );
    let (bare, on) = (natural_hz(s, false), natural_hz(s, true));
    let note = format!(
        "Within ±5 %: as an accelerometer up to r = {} ({}); as a seismometer from r = {} ({}) up. Its {} on the {} \
         body moves its mode from {} Hz to {} Hz ({} %).",
        sig(up),
        fmt(up * s.sensor_hz, "Hz"),
        sig(down),
        fmt(down * s.sensor_hz, "Hz"),
        grams(s.sensor_mass),
        grams(s.mass),
        number(bare, 4),
        number(on, 4),
        minus(&number_with(100.0 * (on / bare - 1.0), 2, false, true))
    );
    SensorView {
        accelerometer: Curve::new(ratios.clone(), read.iter().map(|r| r.0).collect()),
        seismometer: Curve::new(ratios.clone(), read.iter().map(|r| r.1).collect()),
        lag: Curve::new(ratios, read.iter().map(|r| r.2).collect()),
        tones: Curve::new(if on_tones.is_empty() { vec![] } else { rs }, on_tones),
        note,
    }
}
