//! What each panel of the Duffing & Mathieu page shows, `view_models/duffing.py`'s, which this mirrors: a pure function
//! each.
//!
//! - `info(state)`: the oscillator's line under its boxes.
//! - `response(osc, span, pumped)` and `response_view(...)`: the amplitude against the frequency the reader builds
//!   (points landed by dwelling, a sweep's cycles by leg, a pluck's backbone) and harmonic balance's curves.
//! - `phase_view(...)`: the path in the phase plane, the Poincaré section, the harmonics' text.
//! - `chart(zeta)` and `chart_view(...)`: the Ince–Strutt chart, Floquet's growth and harmonic balance's first tongue,
//!   with the reader's points.
//! - `steady_states`, `readout`, `section`: the readout's texts and the section's dots.
//!
//! Working on it: `tests/duffing_views.rs` checks each against the Python's (`tests/golden/duffing_views.json`).

use crate::duffing::{
    Cycle, Duffing, Leg, ResponseCurve, amplitudes, floquet_growth, linear_response, linspace, measured_jump,
    parametric_amplitudes, parametric_curve, response_curve, tongue_hz,
};
use crate::duffing_trials::{DuffingState, JUMP_FLOOR, SECTION_POINTS, natural_hz, span};
use crate::live_duffing::{Backbone, Harmonics, Landed, Mode, PumpPoint};
use crate::numeric::cubic_roots;
use crate::plot::Curve;
use crate::text::{fmt_with, number, number_with};

pub const CHART_STEPS: usize = 300; // RK4 steps per pump period for its Floquet multipliers

/// Ω / ω_n across the Ince–Strutt chart.
pub fn chart_ratios() -> Vec<f64> {
    linspace(0.3, 4.0, 186)
}

/// μ up it.
pub fn chart_depths() -> Vec<f64> {
    linspace(0.0, 1.0, 61)
}

/// The response plot's legend entries, by key: the page maps each to its item.
pub const LEGEND: [(&str, &str); 9] = [
    ("points", "Landed by dwelling"),
    ("earlier", "Before a change"),
    ("up", "Sweeping up"),
    ("down", "Sweeping down"),
    ("bone", "A free swing's cycles"),
    ("stable", "Harmonic balance"),
    ("unstable", "… unstable"),
    ("backbone", "Backbone"),
    ("linear", "Linear spring (k₃ = 0)"),
];

fn sig(x: f64) -> String {
    number(x, 3)
}

/// Three significant figures, trailing zeros kept as the notes print them: 24.0, 8.80, 5.23, 112.
pub fn sig3(value: f64) -> String {
    number_with(value, 3, true, false)
}

/// A length in mm below a meter, in km from one, else in m (three significant figures, zeros kept).
pub fn fmt_length(a: f64) -> String {
    fmt_with(a, "m", 3, "k", "m", true)
}

/// The oscillator's line under its boxes: f_n and ζ, and the escape amplitude or the cubic's share at the peak.
pub fn info(state: &DuffingState) -> String {
    let osc = state.oscillator();
    let mut parts = vec![];
    if osc.stiffness > 0.0 {
        parts.push(format!(
            "Small swings: f<sub>n</sub> = {} Hz, ζ = {} %.",
            sig(osc.natural_hz()),
            number(100.0 * osc.zeta(), 2)
        ));
    } else {
        parts.push("No linear spring: the frequency depends on the swing alone.".to_string());
    }
    if osc.cubic < 0.0 {
        parts.push(format!("Escape amplitude {}.", fmt_length(osc.escape())));
    } else if osc.cubic > 0.0 && osc.stiffness > 0.0 && state.mode == Mode::Drive {
        let tip = response_curve(&osc, 3.0 * osc.natural_hz(), 300).tip;
        if 0.0 < tip && tip < f64::INFINITY {
            let share = 0.75 * osc.cubic * tip.powi(2) / osc.stiffness;
            parts.push(format!(
                "At the peak ({}) the cubic adds {} % to the stiffness.",
                fmt_length(tip),
                sig(100.0 * share)
            ));
        }
    }
    parts.join(" ")
}

// ------------------------------------------------------------------ the response plot

/// Harmonic balance's curves for the oscillator as it runs.
#[derive(Clone, Debug, PartialEq)]
pub struct Response {
    pub curve: ResponseCurve, // the drive's, or the pump's half harmonic
    pub stable: Curve,        // pieces joined by NaN gaps
    pub unstable: Curve,
    pub linear: Curve,   // driven only
    pub backbone: Curve, // at twice its frequency when pumped
    pub jumps: Curve,    // pairs: each fold's drop or jump
    pub y_top: f64,
}

fn joined(parts: &[(&[f64], &[f64])]) -> Curve {
    let mut c = Curve::empty();
    for (x, y) in parts {
        c.x.extend_from_slice(x);
        c.x.push(f64::NAN);
        c.y.extend_from_slice(y);
        c.y.push(f64::NAN);
    }
    c
}

fn bone(osc: &Duffing, top: f64, pumped: bool) -> Curve {
    let a = linspace(0.0, top, 300);
    let f = a
        .iter()
        .map(|a| osc.backbone_hz(*a) * if pumped { 2.0 } else { 1.0 })
        .collect();
    Curve::new(f, a)
}

/// Harmonic balance over `x_span`: the drive's curve, or (`pumped`) the pump's half-harmonic swing.
pub fn response(osc: &Duffing, x_span: (f64, f64), pumped: bool) -> Response {
    let (lo, hi) = x_span;
    let curve = if pumped {
        parametric_curve(osc, hi, 800)
    } else {
        response_curve(osc, hi, 1200)
    };
    let mut top = 0.0f64;
    for p in &curve.pieces {
        for (f, a) in p.freq_hz.iter().zip(&p.amplitude) {
            if *f >= lo && *f <= hi && a.is_finite() {
                top = top.max(*a);
            }
        }
    }
    let y_top = 1.15 * if top > 0.0 { top } else { 1e-3 };
    let pieces = |stable: bool| -> Vec<(&[f64], &[f64])> {
        curve
            .pieces
            .iter()
            .filter(|p| p.stable == stable)
            .map(|p| (p.freq_hz.as_slice(), p.amplitude.as_slice()))
            .collect()
    };
    let (stable, unstable) = (joined(&pieces(true)), joined(&pieces(false)));
    let mut linear = Curve::empty();
    if osc.force > 0.0 && osc.stiffness > 0.0 {
        let f = linspace(lo, hi, 600);
        let lin = linear_response(osc, &f)
            .into_iter()
            .map(|l| if l <= 2.0 * y_top { l } else { f64::NAN })
            .collect();
        linear = Curve::new(f, lin);
    }
    let jumps = Curve::new(
        curve.folds.iter().flat_map(|j| [j.freq_hz, j.freq_hz]).collect(),
        curve.folds.iter().flat_map(|j| [j.amplitude, j.lands_at]).collect(),
    );
    Response {
        stable,
        unstable,
        linear,
        backbone: bone(osc, 2.0 * y_top, pumped),
        jumps,
        y_top,
        curve,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResponseView {
    pub points: Curve,  // landed on this system
    pub earlier: Curve, // landed before a change
    pub up: Curve,      // a sweep's drive cycles, by leg
    pub down: Curve,
    pub bone: Curve, // a free swing's cycles
    pub now: Curve,  // the last drive cycle's (or the swing's) point
    pub theory: Option<Response>,
    pub x_span: (f64, f64),
    pub y_span: (f64, f64),
    pub y_label: &'static str,
    pub legend: Vec<&'static str>, // LEGEND's keys shown
    pub note: String,
}

fn cloud(pairs: impl Iterator<Item = (f64, f64)>) -> Curve {
    let (x, y) = pairs.unzip();
    Curve::new(x, y)
}

/// The response plot (see the module): `cycles` are the run's drive cycles (a sweep's are drawn by leg), `bone` a
/// free swing's, `freq_hz` the drive's now.
pub fn response_view(
    state: &DuffingState,
    current: &[Landed],
    earlier: &[Landed],
    cycles: &[Cycle],
    bone_cycles: Option<&Backbone>,
    freq_hz: f64,
) -> ResponseView {
    let pumped = state.mode == Mode::Pump;
    let x_span = span(state, Some(freq_hz));
    let osc = state.oscillator();
    let half: Vec<&Cycle> = cycles.iter().filter(|c| !pumped || c.half.is_finite()).collect();
    let amp = |c: &Cycle| if pumped { c.half } else { c.amplitude };
    let leg = |l: Leg| cloud(half.iter().filter(|c| c.leg == l).map(|c| (c.freq_hz, amp(c))));
    let (up, down) = if state.mode != Mode::Free {
        (leg(Leg::Up), leg(Leg::Down))
    } else {
        (Curve::empty(), Curve::empty())
    };
    let bone_curve = bone_cycles.map_or_else(Curve::empty, |b| Curve::new(b.freq_hz.clone(), b.amplitude.clone()));
    let mut now = Curve::empty();
    if state.mode != Mode::Free && !half.is_empty() {
        let last = half[half.len() - 1];
        now = Curve::point(last.freq_hz, amp(last));
    } else if let Some(b) = bone_cycles.filter(|b| !b.amplitude.is_empty()) {
        now = Curve::point(b.freq_hz[b.freq_hz.len() - 1], b.amplitude[b.amplitude.len() - 1]);
    }
    let mut theory = state.theory.then(|| response(&osc, x_span, pumped));
    let shown = current
        .iter()
        .chain(earlier)
        .map(|p| p.amplitude)
        .chain(up.y.iter().copied())
        .chain(down.y.iter().copied())
        .chain(bone_curve.y.iter().copied());
    let mut top = shown.filter(|a| a.is_finite()).fold(f64::NEG_INFINITY, f64::max);
    top = top.max(theory.as_ref().map_or(0.0, |t| t.y_top / 1.15)).max(1e-3);
    if let Some(t) = theory.as_mut()
        && t.y_top < 1.15 * top
    {
        // the backbone up to the plot's top, past a free swing's points
        t.backbone = bone(&osc, 1.15 * top, pumped);
    }
    let mut legend = vec!["points", "earlier"];
    if state.mode == Mode::Free {
        legend.push("bone");
    } else {
        legend.extend(["up", "down"]);
    }
    if theory.is_some() {
        if state.mode != Mode::Free {
            legend.extend(["stable", "unstable"]); // nothing drives a free swing
        }
        legend.push("backbone");
        if state.mode == Mode::Drive && osc.force > 0.0 && osc.stiffness > 0.0 {
            legend.push("linear");
        }
    }
    let count = current.len();
    let note = if state.mode == Mode::Free {
        match bone_cycles.filter(|b| !b.amplitude.is_empty()) {
            None => {
                "Pluck it: drag the mass out and let go. Each swing lands its frequency at its amplitude as it dies \
                     away."
                    .to_string()
            }
            Some(b) => format!(
                "{} swings since the pluck, the last ±{} at {} Hz.",
                b.amplitude.len(),
                fmt_length(b.amplitude[b.amplitude.len() - 1]),
                sig(b.freq_hz[b.freq_hz.len() - 1])
            ),
        }
    } else {
        let what = if pumped { "half-harmonic swing" } else { "swing" };
        format!(
            "{count} point{} landed. Hold a frequency until the {what} settles, and its point lands; sweep to see the \
             jumps.",
            if count != 1 { "s" } else { "" }
        )
    };
    ResponseView {
        points: cloud(current.iter().map(|p| (p.freq_hz, p.amplitude))),
        earlier: cloud(earlier.iter().map(|p| (p.freq_hz, p.amplitude))),
        up,
        down,
        bone: bone_curve,
        now,
        theory,
        x_span,
        y_span: (0.0, 1.15 * top),
        y_label: if pumped {
            "Amplitude, ½X (half harmonic)"
        } else {
            "Amplitude (first harmonic)"
        },
        legend,
        note,
    }
}

// ------------------------------------------------------------------ the phase plane

#[derive(Clone, Debug, PartialEq)]
pub struct PhaseView {
    pub path: Curve,    // v against x since the last change, the last few cycles
    pub section: Curve, // the Poincaré section: (x, v) at each drive cycle's end, at the held frequency
    pub note: String,
}

/// The path, the section and the harmonics' text (`harm`, the steady response's; None when free).
pub fn phase_view(x: &[f64], v: &[f64], section: &[(f64, f64)], harm: Option<&Harmonics>) -> PhaseView {
    let note = match harm {
        None => "Free: the path spirals in as the swing dies away. Drive or pump it for the section and the harmonics."
            .to_string(),
        Some(h) => {
            let one = h.orders.iter().position(|n| *n == 1.0).map_or(0.0, |i| h.amplitudes[i]);
            let mut biggest = h.amplitudes.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if biggest == 0.0 {
                biggest = 1.0;
            }
            let parts: Vec<String> = h
                .orders
                .iter()
                .zip(&h.amplitudes)
                .filter(|(_, a)| **a >= 1e-4 * biggest)
                .map(|(n, a)| {
                    format!(
                        "{}X {}",
                        if *n == 0.5 { "½".to_string() } else { sig(*n) },
                        fmt_length(*a)
                    )
                })
                .collect();
            let lead = if parts.len() == 1 && one > 0.0 {
                "Linear: all 1X.".to_string()
            } else {
                format!(
                    "The harmonics: {} (over the last {} drive periods).",
                    parts.join(", "),
                    h.periods
                )
            };
            lead + " The dots are the Poincaré section, the state once a drive cycle: one dot for a steady swing at the \
                    drive's frequency, two for ½X, a cloud that never settles for chaos."
        }
    };
    let from = section.len().saturating_sub(SECTION_POINTS);
    PhaseView {
        path: Curve::new(x.to_vec(), v.to_vec()),
        section: cloud(section[from..].iter().copied()),
        note,
    }
}

// ------------------------------------------------------------------ the Ince–Strutt chart

#[derive(Clone, Debug, PartialEq)]
pub struct Chart {
    pub growth: Vec<Vec<f64>>, // a row a ratio, a column a depth: σ / ω_n of the pumped linear spring's swing
    pub rect: (f64, f64, f64, f64), // the image's x, y, width, height on the axes
    pub tongue: Curve,         // harmonic balance's first tongue (NaN where it has none)
    pub zeta: f64,             // the damping ratio it's for
}

/// Floquet's chart at a damping ratio (the page redraws it only when ζ changes).
pub fn chart(zeta: f64) -> Chart {
    let (ratios, depths) = (chart_ratios(), chart_depths());
    let by_depth = floquet_growth(zeta, &ratios, &depths, CHART_STEPS);
    let growth = (0..ratios.len())
        .map(|i| by_depth.iter().map(|row| row[i]).collect())
        .collect();
    let (dr, dm) = (ratios[1] - ratios[0], depths[1] - depths[0]);
    let rect = (
        ratios[0] - dr / 2.0,
        depths[0] - dm / 2.0,
        ratios[ratios.len() - 1] - ratios[0] + dr,
        depths[depths.len() - 1] - depths[0] + dm,
    );
    // harmonic balance's first tongue: (1 − r²/4)² + (ζ r)² = (μ/2)², a quadratic in r²
    let (mut lo, mut hi) = (vec![], vec![]);
    for mu in &depths {
        let mut r2: Vec<f64> = cubic_roots(0.0, 1.0 / 16.0, zeta * zeta - 0.5, 1.0 - mu * mu / 4.0)
            .into_iter()
            .filter(|(re, im)| im.abs() < 1e-12 && *re > 0.0)
            .map(|(re, _)| re)
            .collect();
        r2.sort_by(f64::total_cmp);
        let two = r2.len() == 2;
        lo.push(if two { r2[0].sqrt() } else { f64::NAN });
        hi.push(if two { r2[1].sqrt() } else { f64::NAN });
    }
    let x = lo.iter().rev().chain(&hi).copied().collect();
    let y = depths.iter().rev().chain(&depths).copied().collect();
    Chart {
        growth,
        rect,
        tongue: Curve::new(x, y),
        zeta,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChartView {
    pub grew: Curve,   // (Ω/ω_n, μ) pumped from rest: rest grew
    pub stayed: Curve, // ... rest stayed
    pub now: Curve,    // the pump now
    pub note: String,
}

pub const NO_SPRING: &str = "No linear spring: no natural frequency to chart the pump against.";

/// The reader's Ince–Strutt points and the pump now, with what the last point measured.
pub fn chart_view(state: &DuffingState, points: &[PumpPoint], freq_hz: f64) -> ChartView {
    let p = state.params();
    if p.stiffness <= 0.0 {
        return ChartView {
            grew: Curve::empty(),
            stayed: Curve::empty(),
            now: Curve::empty(),
            note: NO_SPRING.into(),
        };
    }
    let grew = cloud(points.iter().filter(|q| q.grows).map(|q| (q.ratio, q.depth)));
    let stayed = cloud(points.iter().filter(|q| !q.grows).map(|q| (q.ratio, q.depth)));
    let r = freq_hz / p.natural_hz();
    let now = if state.mode == Mode::Pump {
        Curve::point(r, state.pump)
    } else {
        Curve::empty()
    };
    let note = if state.mode != Mode::Pump {
        "Switch to Pump the spring: each pump setting, started from rest, lands a point here.".to_string()
    } else if let Some(last) = points.last() {
        let end = if last.grows {
            format!("grew as e<sup>{} ω<sub>n</sub> t</sup>.", sig(last.rate))
        } else {
            format!("stayed, {} s and more.", sig((10.0 * p.decay_time()).ceil()))
        };
        format!(
            "The last point: at Ω/ω<sub>n</sub> = {}, μ = {}, rest {end}",
            sig(last.ratio),
            sig(last.depth)
        )
    } else {
        format!(
            "Pumping at Ω/ω<sub>n</sub> = {} with μ = {}: start from rest (Reset, then Start) and wait. Its point lands \
             once rest has grown, or stayed.",
            sig(r),
            sig(state.pump)
        )
    };
    ChartView {
        grew,
        stayed,
        now,
        note,
    }
}

// ------------------------------------------------------------------ the readout

/// Harmonic balance's steady amplitudes at a frequency (smallest first) and their stability: the drive's, or pumped
/// the half-harmonic swing's (rest first).
pub fn steady_states(state: &DuffingState, freq_hz: f64) -> (Vec<f64>, Vec<bool>) {
    let osc = state.oscillator();
    if state.mode == Mode::Pump {
        parametric_amplitudes(&osc, freq_hz)
    } else {
        amplitudes(&osc, freq_hz)
    }
}

/// "Measured: the jump at ..." for a sweep's legs so far, if any jumped.
fn measured(cycles: &[Cycle], pumped: bool, floor: f64) -> Option<String> {
    let found: Vec<String> = [(Leg::Up, "going up"), (Leg::Down, "going down")]
        .into_iter()
        .filter_map(|(leg, word)| {
            measured_jump(cycles, leg, 3.0, 1.5, pumped, floor).map(|f| format!("{} Hz {word}", sig(f)))
        })
        .collect();
    (!found.is_empty()).then(|| format!("Measured: the jump at {}.", found.join(" and ")))
}

/// The text under the time plot: what the run is doing and what it measured, and a run-away.
#[allow(clippy::too_many_arguments)]
pub fn readout(
    state: &DuffingState,
    t: f64,
    freq_hz: f64,
    sweeping: bool,
    cycles: &[Cycle],
    last: Option<&Landed>,
    escaped: bool,
    held: bool,
) -> String {
    let osc = state.oscillator();
    if escaped {
        return if osc.cubic < 0.0 {
            format!(
                "<b>Over the hilltop (±{}): the mass ran away.</b> Drag it back, or Reset.",
                fmt_length(osc.escape())
            )
        } else {
            "<b>The swing grew without bound: a linear spring has nothing to stop it.</b> Reset to start again."
                .to_string()
        };
    }
    if held {
        return "Held: let go to set it swinging.".into();
    }
    if t <= 0.0 {
        return match state.mode {
            Mode::Free => "Pluck it: drag the mass out and let go.",
            Mode::Drive => "Start, and the force drives it from rest.",
            Mode::Pump => "Start, and the pump works on it from rest: a little noise gives it something to grow from.",
        }
        .into();
    }
    let pumped = state.mode == Mode::Pump;
    let mut lines = vec![];
    if sweeping {
        lines.push(format!("Sweeping, now at {} Hz.", number(freq_hz, 4)));
    } else if state.mode != Mode::Free {
        lines.push(format!("At {} Hz.", number(freq_hz, 4)));
    }
    if let Some(l) = last {
        lines.push(format!(
            "Steady: {}{} at {} Hz, landed.",
            if l.half { "½X " } else { "" },
            fmt_length(l.amplitude),
            number(l.freq_hz, 4)
        ));
    }
    if state.mode != Mode::Free {
        let floor = if pumped {
            JUMP_FLOOR * parametric_curve(&osc, 3.0 * natural_hz(&state.params()), 800).tip
        } else {
            0.0
        };
        if let Some(m) = measured(cycles, pumped, floor) {
            lines.push(m);
        }
    }
    if pumped && osc.stiffness > 0.0 && !sweeping && tongue_hz(&osc).is_none() {
        lines.push("The pump is too weak for the damping: rest is stable at every frequency.".into());
    }
    lines.join(" ")
}

/// The Poincaré section: each held drive cycle's end state since the last change.
pub fn section(cycles: &[Cycle], since: f64) -> Vec<(f64, f64)> {
    cycles
        .iter()
        .filter(|c| c.leg == Leg::Hold && c.t > since)
        .map(|c| (c.x, c.v))
        .collect()
}
