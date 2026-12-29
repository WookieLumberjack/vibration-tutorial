//! Random vibration's state and views, `view_models/random_vibration.py`: the state (`RandomState`), what a trial
//! leaves to the chain worked out (`resolve`) and the run it makes, and a function per panel: the info and the
//! analyzer's note, the drawn chain, the time trace, the running RMS, the PSD and the input's, the statistics, Miles'
//! table and the readout. The trials themselves, their notes and predictions are the export's
//! (`native/data/random_page.json`).
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/random_views.rs` holds them to
//! `tests/golden/random_views.json` (runs with their knots silenced from a state set by hand, as
//! `tests/golden/live_random.json`'s: the knots are the app's own).

use crate::chain::ChainSystem;
use crate::live_random::{LiveRandom, suggested_block};
use crate::modal::{ModalResult, modal_analysis};
use crate::plot::Curve;
use crate::random_vibration::{
    BLOCKS, G, Input, LEVELS, Output, Quantity, RandomInput, cumulative_rms, gaussian_exceedance, linear, peak_pdf,
    rms_scatter, statistical_bandwidth,
};
use crate::text::{fixed, fmt, number, number_with};
use crate::transient::linspace;

pub const TAB_PSD: usize = 0;
pub const TAB_STATISTICS: usize = 1;
pub const TAB_MILES: usize = 2;
pub const TABS: [&str; 3] = ["PSD", "Statistics", "Miles"];
pub const SPEEDS: [f64; 9] = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0];
pub const STRETCHES: [f64; 3] = [10.0, 60.0, 600.0]; // s: the largest peak's stretch, on offer
pub const SHOWN_PERIODS: f64 = 30.0; // of mode 1, on the time plot
pub const BAND_ROOM: f64 = 1.5; // the PSD plots run on past the band's top, by this factor
pub const GAUSSIAN_POINTS: usize = 241;
pub const SCATTER_SHOWN: f64 = 0.5; // the RMS's expected scatter drawn up to ±50 %

/// The input's level unit.
pub fn psd_units(kind: Input) -> &'static str {
    if kind == Input::Base { "g²/Hz" } else { "N²/Hz" }
}

/// A kind's level when a trial leaves it.
pub fn default_level(kind: Input) -> f64 {
    if kind == Input::Base { 0.01 } else { 1.0 }
}

/// The page's state (`RandomState`): its trials, `practice_state()` and `load_setup` all use one.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct RandomState {
    pub name: String,
    pub note: String,
    pub masses: Vec<f64>, // the chain; empty: the one the page follows
    pub springs: Vec<f64>,
    pub dampers: Vec<f64>,
    pub kind: Input,
    pub level: Option<f64>, // g²/Hz for the base, N²/Hz for a force
    pub f_lo: Option<f64>,
    pub f_hi: Option<f64>,
    pub mass: i64, // the force's (counting from the end when negative)
    pub quantity: Quantity,
    pub index: i64, // the mass or spring watched (from the end when negative)
    pub block: Option<usize>,
    pub stretch: f64,
    pub speed: f64,
    pub tab: usize,
    pub band: Option<(f64, f64)>, // a trial's band, × mode 2's frequency
    pub block_scale: f64,
    pub settled: bool, // a trial starts it as a long-shaken chain would be, and sets it going
}

impl Default for RandomState {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            masses: vec![],
            springs: vec![],
            dampers: vec![],
            kind: Input::Base,
            level: None,
            f_lo: None,
            f_hi: None,
            mass: -1,
            quantity: Quantity::Acceleration,
            index: -1,
            block: None,
            stretch: 60.0,
            speed: 1.0,
            tab: TAB_PSD,
            band: None,
            block_scale: 1.0,
            settled: true,
        }
    }
}

impl RandomState {
    /// The state's chain, or None if it leaves it to the page (`ChainFields.chain`).
    pub fn chain(&self) -> Option<ChainSystem> {
        if self.masses.is_empty() {
            return None;
        }
        let n = self.masses.len();
        ChainSystem::new(
            self.masses.clone(),
            self.springs.clone(),
            self.dampers.clone(),
            vec![0.0; n],
            1.0,
        )
        .ok()
    }

    /// The state's chain, which it holds.
    pub fn system(&self) -> ChainSystem {
        self.chain().expect("a state that holds its chain")
    }

    /// The state with `system` as its chain (`ChainFields.with_system`).
    pub fn with_system(&self, system: &ChainSystem) -> Self {
        Self {
            masses: system.masses().to_vec(),
            springs: system.stiffness().to_vec(),
            dampers: system.damping().to_vec(),
            ..self.clone()
        }
    }
}

/// x rounded up to 1, 2 or 5 times a power of ten.
pub fn nice(x: f64) -> f64 {
    let p = 10f64.powf(x.log10().floor());
    [1.0, 2.0, 5.0, 10.0]
        .iter()
        .map(|m| m * p)
        .find(|v| *v >= x * (1.0 - 1e-9))
        .unwrap_or(10.0 * p)
}

/// x rounded down to 1, 2 or 5 times a power of ten.
pub fn nice_down(x: f64) -> f64 {
    let p = 10f64.powf(x.log10().floor());
    [5.0, 2.0, 1.0]
        .iter()
        .map(|m| m * p)
        .find(|v| *v <= x * (1.0 + 1e-9))
        .unwrap_or(p)
}

/// Python's `round(x, 2)`.
fn round2(x: f64) -> f64 {
    (x * 100.0).round_ties_even() / 100.0
}

/// The state with the chain and everything a trial left to it worked out (see the module).
pub fn resolve(s: &RandomState, system: &ChainSystem, result: Option<&ModalResult>) -> RandomState {
    let system = linear(system);
    let owned;
    let result = match result {
        Some(r) => r,
        None => {
            owned = modal_analysis(&system).expect("a chain's modes");
            &owned
        }
    };
    let n = system.n() as i64;
    let mut freqs: Vec<f64> = result.modes.iter().map(|m| m.fn_hz()).filter(|f| *f > 0.0).collect();
    freqs.sort_by(f64::total_cmp);
    if freqs.is_empty() {
        freqs.push(1.0);
    }
    let mut lo = s.f_lo.unwrap_or(if s.kind == Input::Base {
        nice_down(0.5 * freqs[0])
    } else {
        0.0
    });
    let mut hi = s.f_hi.unwrap_or_else(|| nice(1.5 * freqs[freqs.len() - 1]));
    if let Some(band) = s.band {
        let f2 = if freqs.len() > 1 { freqs[1] } else { freqs[0] };
        if s.f_lo.is_none() {
            lo = round2(band.0 * f2); // as the boxes show it
        }
        if s.f_hi.is_none() {
            hi = round2(band.1 * f2);
        }
    }
    let mut resolved = RandomState {
        level: Some(s.level.unwrap_or(default_level(s.kind))),
        f_lo: Some(lo),
        f_hi: Some(hi),
        mass: s.mass.rem_euclid(n),
        index: s.index.rem_euclid(n),
        band: None,
        block_scale: 1.0,
        ..s.with_system(&system)
    };
    if s.block.is_none() {
        let block = suggested_block(&random_input(&resolved), result);
        let scaled = BLOCKS[0].max((block as f64 * s.block_scale) as usize);
        let nearest = BLOCKS
            .iter()
            .copied()
            .min_by_key(|b| b.abs_diff(scaled))
            .expect("blocks on offer");
        resolved.block = Some(nearest);
    }
    resolved
}

pub fn random_input(s: &RandomState) -> RandomInput {
    RandomInput {
        kind: s.kind,
        level: s.level.expect("a resolved state"),
        f_lo: s.f_lo.expect("a resolved state"),
        f_hi: s.f_hi.expect("a resolved state"),
        mass: s.mass.max(0) as usize,
        edges: 0,
        step: 0.0,
    }
}

pub fn output(s: &RandomState) -> Output {
    Output {
        quantity: s.quantity,
        index: s.index.max(0) as usize,
    }
}

/// A run of a resolved state from rest (settled, if it says so).
pub fn live(s: &RandomState, seed: u64) -> LiveRandom {
    let block = s.block.expect("a resolved state");
    let mut run = LiveRandom::new(
        &s.system(),
        Some(random_input(s)),
        Some(output(s)),
        Some(block),
        s.stretch,
        seed,
    );
    if s.settled {
        run.settle();
    }
    run
}

/// The run changed to a resolved state as it runs (`LiveRandom`'s rules).
pub fn configure(run: &mut LiveRandom, s: &RandomState) {
    run.set_system(&s.system());
    run.set_input(&random_input(s));
    run.set_output(&output(s));
    run.set_block(s.block.expect("a resolved state"));
    run.set_stretch(s.stretch);
}

// ------------------------------------------------------------- the panels
pub fn info(live: &LiveRandom) -> String {
    let mut freqs: Vec<f64> = live.result.modes.iter().map(|m| m.fn_hz()).collect();
    freqs.sort_by(f64::total_cmp);
    let modes = freqs.iter().map(|f| number(*f, 3)).collect::<Vec<_>>().join(", ") + " Hz";
    let unit = if live.input.kind == Input::Base { "g" } else { "N" };
    format!(
        "Modes at {modes}. The input: {} {unit} RMS across its band.",
        number(live.input.rms(), 3)
    )
}

pub fn analyzer_note(live: &LiveRandom) -> String {
    let (fs, block) = (live.fs(), live.block as f64);
    let width = live
        .result
        .modes
        .iter()
        .filter(|m| live.input.f_lo <= m.fn_hz() && m.fn_hz() <= live.input.f_hi && m.zeta_modal > 0.0)
        .map(|m| 2.0 * m.zeta_modal * m.fn_hz())
        .reduce(f64::min)
        .unwrap_or(f64::NAN);
    let across = if width.is_finite() {
        format!(", {} across the narrowest peak", number(width * block / fs, 2))
    } else {
        String::new()
    };
    format!(
        "Lines Δf = {} apart{across}. A block is {} of the run, and one is added every {} (half overlapping).",
        fmt(fs / block, "Hz"),
        fmt(block / fs, "s"),
        fmt(block / fs / 2.0, "s")
    )
}

/// The drawn chain now: each mass's displacement and the base's (m), the largest recent one (for the scale), and the
/// input's force (N) on the mass it acts on (`target` None: none drawn).
#[derive(Clone, Debug, PartialEq)]
pub struct ChainDrawing {
    pub x: Vec<f64>,
    pub ground: f64,
    pub peak: f64,
    pub force: f64,
    pub target: Option<usize>,
    pub force_scale: f64,
}

pub fn chain_view(live: &LiveRandom) -> ChainDrawing {
    let n = live.n();
    let from = live.trace.window_start(2.0);
    let peak = (from..live.trace.len())
        .flat_map(|i| live.trace.row(i)[1..].iter().map(|v| v.abs()))
        .fold(0.0, f64::max);
    let (forces, _) = live.acting();
    let target = (live.input.kind == Input::ForceOne).then_some(live.input.mass);
    let inp = &live.input;
    ChainDrawing {
        x: live.x[..n].to_vec(),
        ground: live.x[2 * n],
        peak,
        force: target.map_or(0.0, |t| forces[t]),
        target,
        force_scale: 3.0 * (inp.level * (inp.f_hi - inp.f_lo)).sqrt(),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TimeView {
    pub response: Curve,
    pub sigma: f64, // the exact RMS: ±1σ and ±3σ are drawn
    pub span: (f64, f64),
    pub marks: Vec<f64>, // where the chain was changed
    pub label: String,
    pub units: &'static str,
}

/// The response's name and unit.
pub fn label(out: &Output) -> (String, &'static str) {
    match out.quantity {
        Quantity::Acceleration => (format!("m{}'s acceleration", out.index + 1), "g"),
        Quantity::Displacement => (format!("m{}'s displacement", out.index + 1), "m"),
        Quantity::Spring => (format!("Spring {}'s force", out.index + 1), "N"),
    }
}

pub fn time_view(live: &LiveRandom) -> TimeView {
    let f1 = live
        .result
        .modes
        .iter()
        .map(|m| m.fn_hz())
        .filter(|f| *f > 0.0)
        .reduce(f64::min)
        .unwrap_or(1.0);
    let shown = SHOWN_PERIODS / f1;
    let from = live.trace.window_start(shown);
    let (label, units) = label(&live.output);
    let end = live.t.max(shown);
    TimeView {
        response: Curve::new(live.trace.t[from..].to_vec(), live.trace.column(0, from)),
        sigma: live.prediction.rms(),
        span: (end - shown, end),
        marks: live.jumps.iter().map(|j| j.t).filter(|t| *t >= end - shown).collect(),
        label,
        units,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RmsView {
    pub run: Curve, // the RMS so far against the time counted
    pub exact: f64,
    pub upper: Curve, // the exact RMS ± its expected scatter, 1/(2√(BT))
    pub lower: Curve,
    pub span: (f64, f64),
}

pub fn rms_view(live: &LiveRandom) -> RmsView {
    let exact = live.prediction.rms();
    if live.rms_history.is_empty() {
        return RmsView {
            run: Curve::empty(),
            exact,
            upper: Curve::empty(),
            lower: Curve::empty(),
            span: (0.0, 1.0),
        };
    }
    let t: Vec<f64> = live.rms_history.iter().map(|p| p.0 - live.started).collect();
    let rms: Vec<f64> = live.rms_history.iter().map(|p| p.1).collect();
    let bandwidth = statistical_bandwidth(&live.prediction);
    let kept: Vec<f64> = t.iter().copied().filter(|t| *t > 0.0).collect();
    let scatter: Vec<f64> = kept
        .iter()
        .map(|t| {
            let spread = if bandwidth > 0.0 {
                1.0 / (2.0 * (bandwidth * t).sqrt())
            } else {
                0.0
            };
            spread.min(SCATTER_SHOWN)
        })
        .collect();
    let end = t[t.len() - 1].max(1.0);
    RmsView {
        run: Curve::new(t, rms),
        exact,
        upper: Curve::new(kept.clone(), scatter.iter().map(|s| exact * (1.0 + s)).collect()),
        lower: Curve::new(kept, scatter.iter().map(|s| exact * (1.0 - s)).collect()),
        span: (0.0, end),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PsdView {
    pub estimate: Curve,
    pub exact: Curve,
    pub modes: Vec<f64>,
    pub cumulative_exact: Curve,
    pub cumulative_estimate: Curve,
    pub miles: f64,
    pub run: f64, // the RMS so far
    pub x_range: (f64, f64),
    pub units: String,
    pub note: String,
}

/// The points of (x, y) with x ≤ top.
fn up_to(x: &[f64], y: &[f64], top: f64) -> Curve {
    let (x, y): (Vec<f64>, Vec<f64>) = x
        .iter()
        .zip(y)
        .filter(|(f, _)| **f <= top)
        .map(|(f, g)| (*f, *g))
        .unzip();
    Curve::new(x, y)
}

pub fn psd_view(live: &LiveRandom) -> PsdView {
    let p = &live.prediction;
    let top = BAND_ROOM * live.input.f_hi;
    let unit = live.output.unit();
    let (estimate, cumulative, note) = match live.spectrum() {
        Some(spectrum) => {
            let cum = cumulative_rms(&spectrum.freqs, &spectrum.psd);
            let scatter = 1.0 / (spectrum.blocks as f64).sqrt();
            let note = format!(
                "{} block{} averaged: each line scatters by about {} % (1/√n<sub>d</sub>). {}",
                spectrum.blocks,
                if spectrum.blocks > 1 { "s" } else { "" },
                number(100.0 * scatter, 2),
                analyzer_note(live)
            );
            (
                up_to(&spectrum.freqs[1..], &spectrum.psd[1..], top),
                up_to(&spectrum.freqs[1..], &cum[1..], top),
                note,
            )
        }
        None => (
            Curve::empty(),
            Curve::empty(),
            format!(
                "The first block is {} % full. {}",
                number(100.0 * live.filled(), 2),
                analyzer_note(live)
            ),
        ),
    };
    PsdView {
        estimate,
        exact: up_to(&p.f, &p.psd, top),
        modes: live
            .result
            .modes
            .iter()
            .map(|m| m.fn_hz())
            .filter(|f| *f > 0.0 && *f <= top)
            .collect(),
        cumulative_exact: up_to(&p.f, &p.cumulative, top),
        cumulative_estimate: cumulative,
        miles: p.miles_rms(),
        run: live.rms(),
        x_range: (0.0, top),
        units: format!("{unit}²/Hz"),
        note,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct InputView {
    pub psd: Curve,
    pub band: (f64, f64),
    pub units: &'static str,
}

pub fn input_view(live: &LiveRandom) -> InputView {
    let inp = &live.input;
    let top = BAND_ROOM * inp.f_hi;
    let f = linspace(top / 2000.0, top, 1000);
    let scale = if inp.kind == Input::Base { 1.0 / (G * G) } else { 1.0 }; // back to g²/Hz for a base
    let psd = inp.psd(&f).iter().map(|g| g * scale).collect();
    InputView {
        psd: Curve::new(f, psd),
        band: (inp.f_lo, inp.f_hi),
        units: psd_units(inp.kind),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StatisticsView {
    pub histogram: Curve, // the bins' edges and densities (a step curve)
    pub gaussian: Curve,
    pub peaks: Curve,
    pub rice: Curve,
    pub alpha: f64,
    pub rows: Vec<[String; 3]>, // (what, the run's, the theory's)
    pub largest: String,
}

pub fn statistics_view(live: &LiveRandom) -> StatisticsView {
    let (st, r) = (live.statistics(), live.rice);
    let eta = linspace(-4.5, 4.5, GAUSSIAN_POINTS);
    let counted = st.steps > 0;
    let dash = || "–".to_string();
    let mut rows: Vec<[String; 3]> = LEVELS
        .iter()
        .zip(&st.exceedance)
        .map(|(k, frac)| {
            [
                format!("Time beyond ±{}σ", number(*k, 3)),
                if counted {
                    format!("{} %", fixed(100.0 * frac, 2))
                } else {
                    dash()
                },
                format!("{} %", fixed(100.0 * gaussian_exceedance(*k), 2)),
            ]
        })
        .collect();
    rows.push([
        "Skewness".into(),
        if counted { fixed(st.skewness, 2) } else { dash() },
        "0".into(),
    ]);
    rows.push([
        "Kurtosis".into(),
        if counted { fixed(st.kurtosis, 2) } else { dash() },
        "3".into(),
    ]);
    rows.push([
        "Upward zero crossings ν₀".into(),
        if counted {
            format!("{} /s", number(st.nu0, 3))
        } else {
            dash()
        },
        format!("{} /s", number(r.nu0, 3)),
    ]);
    rows.push([
        "Peaks ν<sub>p</sub>".into(),
        if counted {
            format!("{} /s", number(st.nu_peak, 3))
        } else {
            dash()
        },
        format!("{} /s", number(r.nu_peak, 3)),
    ]);
    rows.push([
        "Irregularity α = ν₀/ν<sub>p</sub>".into(),
        if st.nu_peak != 0.0 {
            fixed(st.nu0 / st.nu_peak, 2)
        } else {
            dash()
        },
        fixed(r.alpha(), 2),
    ]);
    let stretch = live.stretch;
    let largest = if st.maxima.is_empty() {
        format!(
            "The first {} stretch is still running: Davenport expects its largest value at {}σ, Vanmarcke at {}σ.",
            fmt(stretch, "s"),
            number(r.peak_factor(stretch), 3),
            number(r.clumped_peak_factor(stretch), 3)
        )
    } else {
        let mean = st.maxima.iter().sum::<f64>() / st.maxima.len() as f64;
        format!(
            "Largest value in each {}: {}σ on average over {}; Davenport expects {}σ, Vanmarcke {}σ (ν₀T = {}).",
            fmt(stretch, "s"),
            number(mean, 3),
            st.maxima.len(),
            number(r.peak_factor(stretch), 3),
            number(r.clumped_peak_factor(stretch), 3),
            number(r.nu0 * stretch, 3)
        )
    };
    let with_zero = |d: &[f64]| d.iter().copied().chain([0.0]).collect::<Vec<_>>();
    let root = (2.0 * std::f64::consts::PI).sqrt();
    StatisticsView {
        histogram: Curve::new(st.bins.clone(), with_zero(&st.density)),
        gaussian: Curve::new(eta.clone(), eta.iter().map(|e| (-0.5 * e * e).exp() / root).collect()),
        peaks: Curve::new(st.peak_bins.clone(), with_zero(&st.peak_density)),
        rice: Curve::new(eta.clone(), peak_pdf(&eta, r.alpha())),
        alpha: r.alpha(),
        rows,
        largest,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MilesView {
    pub rows: Vec<[String; 6]>,
    pub note: String,
}

pub fn miles_view(live: &LiveRandom) -> MilesView {
    let p = &live.prediction;
    let unit = live.output.unit();
    let level_unit = psd_units(live.input.kind);
    let scale = if live.input.kind == Input::Base {
        1.0 / (G * G)
    } else {
        1.0
    };
    let rows = p
        .miles
        .iter()
        .map(|m| {
            [
                m.mode.to_string(),
                format!("{} Hz", number(m.fn_hz, 4)),
                fixed(m.zeta, 4),
                number(1.0 / (2.0 * m.zeta), 3),
                format!("{} {level_unit}", number(live.input.psd(&[m.fn_hz])[0] * scale, 3)),
                format!("{} {unit}", number(m.rms, 3)),
            ]
        })
        .collect();
    let off = if p.rms() > 0.0 {
        100.0 * (p.miles_rms() / p.rms() - 1.0)
    } else {
        0.0
    };
    let note = format!(
        "Miles' equation, the modes by SRSS: {} {unit}, against the exact {} {unit} from H G Hᴴ ({} %).",
        number(p.miles_rms(), 3),
        number(p.rms(), 3),
        number_with(off, 2, false, true)
    );
    MilesView { rows, note }
}

pub fn readout(live: &LiveRandom) -> String {
    let p = &live.prediction;
    let unit = live.output.unit();
    let counted = live.t - live.started;
    if counted <= 0.0 {
        return format!(
            "The exact RMS is {} {unit}. Start it and watch the run's RMS settle toward it.",
            number(p.rms(), 3)
        );
    }
    let scatter = rms_scatter(p, counted);
    format!(
        "RMS over {} s: {} {unit}; exact {} {unit}, which a run this long matches to about ±{} % (1/(2√(BT))).",
        number(counted, 3),
        number(live.rms(), 3),
        number(p.rms(), 3),
        number(100.0 * scatter, 2)
    )
}
