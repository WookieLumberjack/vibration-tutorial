//! What each of Forcing an oscillator's panels shows: `view_models/forcing.py`, which this mirrors (its docstring
//! has the rules). `info` under the oscillator's boxes, `drive_note` under the time plots; the Convolution tab
//! (`conv_view`), the Pulse spectrum built by hand from the pulses landed (`pulse_view`) and the Harmonics tab from
//! the steady run (`harmonics_view`, drawn as `stems`).

use crate::live_forcing::{Convolution, Harmonics, LiveForcing, PulsePeak};
use crate::oscillator::{Oscillator, geomspace};
use crate::periodic::{Forcing, Wave, response_coefficients};
use crate::plot::Curve;
use crate::text::{fixed, fmt, fmt_with, number};
use crate::transient::{PulseKind, linspace, peak_ratio};

/// The pulses with a length, the ones the Pulse spectrum shows.
pub const SPECTRUM_KINDS: [PulseKind; 3] = [PulseKind::Rectangle, PulseKind::HalfSine, PulseKind::Ramp];
/// A pulse's length over the natural period, on the Pulse spectrum, log-spaced.
pub const RATIOS: (f64, f64, usize) = (0.05, 4.0, 160);
/// The smallest share of the swing's power the Harmonics note lists (to one decimal: 0.1 %).
pub const SHARE_SHOWN: f64 = 0.0005;

/// A length with no prefix above the unit's own (`fmt(x, "m", largest="")`).
fn small(value: f64, unit: &str) -> String {
    fmt_with(value, unit, 3, "", "n", false)
}

/// The oscillator under its boxes (the worked example's first step).
pub fn info(osc: &Oscillator) -> String {
    let z = osc.zeta();
    let damped = if z < 1.0 {
        format!(", ω<sub>d</sub> = {} rad/s", number(osc.omega_d(), 4))
    } else {
        " (overdamped: no ω<sub>d</sub>)".to_string()
    };
    format!(
        "f<sub>n</sub> = {} Hz, T<sub>n</sub> = {} s, ζ = {}{damped}; the static deflection under 1 N is {}.",
        number(osc.natural_hz(), 3),
        number(osc.period(), 3),
        number(z, 3),
        fmt(osc.compliance(), "m")
    )
}

/// What acts on the mass now, and what's held.
pub fn drive_note(live: &LiveForcing) -> String {
    if let Some(x) = live.held_at {
        return format!("Held at x = {}: let go to pluck it.", small(x, "m"));
    }
    let mut parts = Vec::new();
    for p in live.pushes.iter().filter(|p| p.finish() > live.t) {
        let name = match p.pulse.kind {
            PulseKind::Impulse => continue,
            PulseKind::Step => "a push",
            PulseKind::Ramp => "a ramp",
            PulseKind::Rectangle => "a rectangular pulse",
            PulseKind::HalfSine => "a half-sine pulse",
        };
        let held = if p.held() { " (held: Let go ends it)" } else { "" };
        parts.push(format!("{name} of {}{held}", fmt(p.pulse.amplitude, "N")));
    }
    if let Some(w) = &live.wave {
        let size = if w.wave == Wave::Impulses {
            fmt(w.amplitude, "N·s") + " blows"
        } else {
            "±".to_string() + &fmt(w.amplitude, "N")
        };
        parts.push(format!(
            "{} {size} at {} Hz",
            w.wave.label().to_lowercase(),
            number(w.freq_hz, 3)
        ));
    }
    if parts.is_empty() {
        return "Nothing acting: Apply a force or switch on a Wave (or pull the mass and let go).".to_string();
    }
    format!("Acting: {}.", parts.join("; "))
}

// ------------------------------------------------------------------ the Convolution tab

#[derive(Clone, Debug, PartialEq)]
pub struct ConvView {
    pub force: Curve,   // F(τ) against τ, since the integral's start
    pub h: Curve,       // h(t − τ), scaled to the force's plot
    pub product: Curve, // F(τ) h(t − τ), m/s
    pub hits: Curve,    // the impulses' times, at their sizes' heights (I ω_n, on the force's axis)
    pub at: f64,        // the instant (s)
    pub note: String,
}

pub fn conv_view(conv: Option<&Convolution>, osc: &Oscillator) -> ConvView {
    let Some(conv) = conv else {
        return ConvView {
            force: Curve::empty(),
            h: Curve::empty(),
            product: Curve::empty(),
            hits: Curve::empty(),
            at: 0.0,
            note: "Apply a force: the integral is drawn from the run's own record.".to_string(),
        };
    };
    let wn = osc.omega_n();
    let big_f = conv.force.iter().fold(0.0f64, |m, f| m.max(f.abs()));
    let big_f = big_f.max(conv.hits.iter().fold(0.0f64, |m, (_, i)| m.max(i.abs())) * wn);
    let big_h = conv.h.iter().fold(0.0f64, |m, h| m.max(h.abs()));
    let big_h = if big_h == 0.0 { 1.0 } else { big_h };
    let scale = if big_f == 0.0 { 1.0 } else { big_f } / big_h;
    let note = format!(
        "At {} s after the integral's start: ∫F h dτ{} = {}; the run: {}.",
        number(conv.at - conv.since, 3),
        if conv.hits.is_empty() {
            ""
        } else {
            " plus the hits' I h"
        },
        small(conv.area, "m"),
        small(conv.x, "m")
    );
    ConvView {
        force: Curve::new(conv.tau.clone(), conv.force.clone()),
        h: Curve::new(conv.tau.clone(), conv.h.iter().map(|h| h * scale).collect()),
        product: Curve::new(conv.tau.clone(), conv.product.clone()),
        hits: Curve::new(
            conv.hits.iter().map(|(t, _)| *t).collect(),
            conv.hits.iter().map(|(_, i)| i * wn).collect(),
        ),
        at: conv.at,
        note,
    }
}

// ------------------------------------------------------------------ the Pulse spectrum tab

#[derive(Clone, Debug, PartialEq)]
pub struct PulseView {
    /// Each spectrum kind's landed peaks against their length over T_n (`SPECTRUM_KINDS`' order).
    pub points: Vec<(PulseKind, Curve)>,
    /// Each kind's theory, on request (empty without).
    pub theory: Vec<(PulseKind, Curve)>,
    pub note: String,
}

pub fn pulse_view(points: &[PulsePeak], zeta: f64, theory: bool) -> PulseView {
    let mine: Vec<(PulseKind, Vec<&PulsePeak>)> = SPECTRUM_KINDS
        .iter()
        .map(|&k| {
            let ps = points
                .iter()
                .filter(|p| p.kind == k && (p.zeta - zeta).abs() < 1e-9)
                .collect();
            (k, ps)
        })
        .collect();
    let curves = mine
        .iter()
        .map(|(k, ps)| {
            (
                *k,
                Curve::new(
                    ps.iter().map(|p| p.ratio).collect(),
                    ps.iter().map(|p| p.peak).collect(),
                ),
            )
        })
        .collect();
    let lines = if theory {
        let ratios = geomspace(RATIOS.0, RATIOS.1, RATIOS.2);
        SPECTRUM_KINDS
            .iter()
            .map(|&k| (k, Curve::new(ratios.clone(), peak_ratio(zeta, k, &ratios))))
            .collect()
    } else {
        Vec::new()
    };
    let n: usize = mine.iter().map(|(_, ps)| ps.len()).sum();
    let note = match points.last() {
        Some(last) if n > 0 => format!(
            "{n} pulse{} at ζ = {}. The last: a {} {} periods long peaked at {} times its static deflection.",
            if n > 1 { "s" } else { "" },
            number(zeta, 3),
            last.kind.label().to_lowercase(),
            number(last.ratio, 3),
            number(last.peak, 3)
        ),
        _ => "Apply a rectangular, half-sine or ramp pulse with the mass at rest: a period after it ends, its peak \
              lands here against its length over the natural period."
            .to_string(),
    };
    PulseView {
        points: curves,
        theory: lines,
        note,
    }
}

// ------------------------------------------------------------------ the Harmonics tab

#[derive(Clone, Debug, PartialEq)]
pub struct HarmonicsView {
    pub force: Curve,        // each harmonic's height |C_j| against its frequency (Hz): the measured force
    pub response: Curve,     // |X_j| (m)
    pub force_series: Curve, // the series' own |C_j|, on request
    pub response_series: Curve, // H(jω₀) C_j, on request
    pub receptance: Curve,   // |H| against frequency, scaled to the response's largest line, on request
    pub natural_hz: f64,
    pub note: String,
}

fn ordinal(n: usize) -> String {
    let suffix = if (10..=20).contains(&(n % 100)) {
        "th"
    } else {
        match n % 10 {
            1 => "st",
            2 => "nd",
            3 => "rd",
            _ => "th",
        }
    };
    format!("{n}{suffix}")
}

pub fn harmonics_view(
    h: Option<&Harmonics>,
    osc: &Oscillator,
    wave: &Forcing,
    count: usize,
    theory: bool,
) -> HarmonicsView {
    let f: Vec<f64> = (0..=count).map(|j| j as f64 * wave.freq_hz).collect();
    let fn_hz = osc.natural_hz();
    let (mut fs, mut xs, mut rc) = (Curve::empty(), Curve::empty(), Curve::empty());
    if theory {
        let c = wave.coefficients(count);
        let x = response_coefficients(osc, wave, count);
        fs = Curve::new(f.clone(), c.iter().map(|c| c.norm()).collect());
        xs = Curve::new(f.clone(), x.iter().map(|x| x.norm()).collect());
        let top = f[count].max(1.5 * fn_hz) * 1.05;
        let grid = linspace(0.0, top, 400);
        let big_h: Vec<f64> = osc.receptance(&grid).iter().map(|h| h.norm()).collect();
        let big = x.iter().map(|x| x.norm()).fold(f64::NEG_INFINITY, f64::max);
        let big = if big == 0.0 { 1.0 } else { big };
        let most = big_h.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        rc = Curve::new(grid, big_h.iter().map(|h| h * big / most).collect());
    }
    let view = |force: Curve, response: Curve, note: String| HarmonicsView {
        force,
        response,
        force_series: fs.clone(),
        response_series: xs.clone(),
        receptance: rc.clone(),
        natural_hz: fn_hz,
        note,
    };
    let Some(h) = h else {
        return view(
            Curve::empty(),
            Curve::empty(),
            "Switch on a Wave: its harmonics land here once steady.".to_string(),
        );
    };
    if !h.steady {
        return view(
            Curve::empty(),
            Curve::empty(),
            "Waiting for the start's free vibration to die away (a few of 1/ζω<sub>n</sub>)…".to_string(),
        );
    }
    let power: Vec<f64> = h.response[1..].iter().map(|x| x.norm_sqr()).collect();
    let total: f64 = power.iter().sum();
    let total = if total == 0.0 { 1.0 } else { total };
    let mut order: Vec<usize> = (0..power.len()).collect();
    order.sort_by(|a, b| power[*b].total_cmp(&power[*a]));
    let shares: Vec<String> = order
        .iter()
        .filter(|k| power[**k] / total >= SHARE_SHOWN)
        .map(|&k| format!("{} {} %", ordinal(k + 1), fixed(100.0 * power[k] / total, 1)))
        .collect();
    view(
        Curve::new(f.clone(), h.force.iter().map(|c| c.norm()).collect()),
        Curve::new(f.clone(), h.response.iter().map(|c| c.norm()).collect()),
        format!("The swing's power by harmonic: {}.", shares.join(", ")),
    )
}

/// Vertical lines from `floor` up to each y, as pairs of points (a line from each even point to the next).
pub fn stems(x: &[f64], y: &[f64], floor: f64) -> (Vec<f64>, Vec<f64>) {
    let xs = x.iter().flat_map(|x| [*x, *x]).collect();
    let ys = y.iter().flat_map(|y| [floor, *y]).collect();
    (xs, ys)
}
