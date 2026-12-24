//! What each panel of the Fatigue page shows, `view_models/fatigue.py`'s, which this mirrors: a pure function each.
//!
//! - `chain_drawing(run)`: the bracket and its payload on the shaken base (Random vibration's chain, drawn the same
//!   way); `picture_at(run, t)` the same at a past moment (the scrub's).
//! - `free_body(run, scale)`: the forces on the bracket: its root's spring and damper (the stress is the spring's),
//!   the mount's, and the net, the bracket's mass times its acceleration.
//! - `trace(run)`: the root's stress, its ±σ lines and the reader's changes.
//! - `readout(run)`: what's been counted since the last change, against the two spectral estimates.
//! - `rainflow_view(run)`: the Rainflow tab: the last reversals read, the stack still open, the cycles counted.
//! - `ranges_view(run)`: the Ranges tab: the counted ranges' density against Rayleigh's and Dirlik's, and the same
//!   weighted by the damage each range does.
//! - `damage_view(run)`: the Damage tab: the S–N curve with the counted cycles' exceedance, and Miner's sum as it
//!   grows against the two estimates' straight lines.
//!
//! Working on it: `tests/fatigue_views.rs` checks each against the Python's (`tests/golden/fatigue_views.json`).

use std::collections::HashMap;

use crate::fatigue::{dirlik_pdf_of, rayleigh_pdf_of};
use crate::fatigue_trials::{HOUR, N_REF};
use crate::free_body::{ArrowScale, FreeBody, arrow, fsum};
use crate::live_fatigue::LiveFatigue;
use crate::numeric::trapezoid;
use crate::plot::Curve as Line;
use crate::random_views::{ChainDrawing, chain_view};
use crate::seismic::geomspace;
use crate::text::{fmt, number};

pub const TRACE_PERIODS: f64 = 12.0; // of the bracket's lowest mode, on the trace
pub const RANGE_BINS: usize = 40;
pub const RANGE_TOP: f64 = 7.0; // the Ranges tab's axis, in σ (a range of 2σ is a Rayleigh's commonest)
pub const SHOWN_REVERSALS: usize = 40; // on the Rainflow tab
pub const SN_FLOOR: f64 = 0.1; // the S–N plot's smallest range, in σ

fn sig(x: f64) -> String {
    number(x, 3)
}

/// `np.linspace(a, b, n)`: a + i·step, the last b exactly.
fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let step = (b - a) / (n - 1) as f64;
    (0..n)
        .map(|i| if i + 1 == n { b } else { i as f64 * step + a })
        .collect()
}

/// A damage rate per second as a life, in the largest sensible unit.
pub fn life(rate: f64) -> String {
    if rate <= 0.0 {
        return "no damage yet".into();
    }
    let seconds = 1.0 / rate;
    for (unit, length) in [
        ("years", 365.25 * 86400.0),
        ("days", 86400.0),
        ("hours", HOUR),
        ("minutes", 60.0),
    ] {
        if seconds >= length {
            return format!("{} {unit}", sig(seconds / length));
        }
    }
    format!("{} s", sig(seconds))
}

/// The bracket's two natural frequencies (Hz).
pub fn modes(run: &LiveFatigue) -> Vec<f64> {
    run.random.result.modes.iter().map(|m| m.fn_hz()).collect()
}

// ------------------------------------------------------------------ the bracket drawn

pub fn chain_drawing(run: &LiveFatigue) -> ChainDrawing {
    chain_view(&run.random)
}

/// The bracket as it was at `t` (within the trace's record): the scrub's.
pub fn picture_at(run: &LiveFatigue, t: f64) -> ChainDrawing {
    let tr = &run.random.trace;
    let now = chain_drawing(run);
    if tr.is_empty() {
        return now;
    }
    let i = tr.t.partition_point(|s| *s < t).min(tr.len() - 1);
    let row = tr.row(i);
    ChainDrawing {
        x: row[2..].to_vec(),
        ground: row[1],
        force: 0.0,
        target: None,
        ..now
    }
}

/// The forces on the bracket now (its mass m₁): the root's spring and damper, k₁s₁ and c₁ṡ₁ with s₁ the root's
/// stretch (the stress is σ = k₁s₁ times the stress factor), and the mount's pull, k₂s₂ and c₂ṡ₂ with s₂ the mount's;
/// their sum is m₁ẍ₁.
pub fn free_body(run: &LiveFatigue, scale: Option<&mut ArrowScale>) -> FreeBody {
    let system = &run.random.system;
    let st = run.state();
    let (x1, x2, v1, v2, xb, vb) = (st[0], st[1], st[2], st[3], st[4], st[5]);
    let (k1, k2) = (system.stiffness()[0], system.stiffness()[1]);
    let (c1, c2) = (system.damping()[0], system.damping()[1]);
    let arrows = vec![
        arrow("spring", "k₁s₁", -k1 * (x1 - xb), "energy.potential", None),
        arrow("damper", "c₁ṡ₁", -c1 * (v1 - vb), "energy.dissipated", None),
        arrow("mount spring", "k₂s₂", k2 * (x2 - x1), "mass.1", None),
        arrow("mount damper", "c₂ṡ₂", c2 * (v2 - v1), "faint", None),
    ];
    let total = fsum(arrows.iter().map(|a| a.value));
    let net = arrow("net", "m₁ẍ₁", total, "strong", None);
    let largest = arrows.iter().chain([&net]).map(|a| a.value.abs()).fold(0.0, f64::max);
    let scale = match scale {
        Some(s) => s.update(run.t(), largest),
        None if largest > 0.0 => 1.0 / largest,
        None => 0.0,
    };
    FreeBody {
        arrows,
        net,
        scale,
        ..FreeBody::default()
    }
}

// ------------------------------------------------------------------ the trace and the readout

#[derive(Clone, Debug, PartialEq)]
pub struct TraceView {
    pub stress: Line, // MPa
    pub sigma: f64,   // the exact RMS: ±σ drawn
    pub span: (f64, f64),
    pub marks: Vec<f64>, // the reader's changes
}

pub fn trace(run: &LiveFatigue) -> TraceView {
    let lowest = modes(run).into_iter().fold(f64::INFINITY, f64::min);
    let shown = TRACE_PERIODS / lowest.max(1e-3);
    let (t, stress) = run.stress_trace(shown);
    let end = run.t().max(shown);
    let span = (end - shown, end);
    let marks = run
        .edits
        .iter()
        .copied()
        .filter(|e| span.0 <= *e && *e <= span.1)
        .collect();
    let stress = if t.is_empty() {
        Line::empty()
    } else {
        Line::new(t, stress)
    };
    TraceView {
        stress,
        sigma: run.prediction().rates.sigma,
        span,
        marks,
    }
}

/// What's been counted since the last change, and what the spectrum says it should come to.
pub fn readout(run: &LiveFatigue) -> String {
    let p = run.prediction();
    let estimates = format!(
        "From the PSD: Dirlik's {}, the narrow band's {}.",
        life(p.dirlik),
        life(p.narrow_band)
    );
    let seconds = run.counted_for();
    if seconds < 1.0 {
        return format!("Counting from the last change: the damage comes in as it runs. {estimates}");
    }
    format!(
        "Over the last {} s: {} cycles counted, a damage of {}; at this rate a life of {}. {estimates}",
        sig(seconds),
        sig(run.cycles()),
        sig(run.damage()),
        life(run.damage_rate())
    )
}

// ------------------------------------------------------------------ the Rainflow tab

/// A cycle drawn: (x₀, y₀, x₁, y₁), its two reversals' numbers and stresses.
pub type Joined = (f64, f64, f64, f64);

#[derive(Clone, Debug, PartialEq)]
pub struct RainflowView {
    pub reversals: Line, // the last reversals read, x their numbers, y their stress (MPa)
    pub open: Line,      // those still on the stack
    pub full: Vec<Joined>,
    pub half: Vec<Joined>,
    pub span: (f64, f64),
    pub note: String,
}

pub fn rainflow_view(run: &LiveFatigue) -> RainflowView {
    let rf = &run.rainflow;
    let recent: Vec<(usize, f64)> = rf
        .recent
        .iter()
        .skip(rf.recent.len().saturating_sub(SHOWN_REVERSALS))
        .copied()
        .collect();
    let Some(&(first, _)) = recent.first() else {
        return RainflowView {
            reversals: Line::empty(),
            open: Line::empty(),
            full: Vec::new(),
            half: Vec::new(),
            span: (0.0, SHOWN_REVERSALS as f64),
            note: "Start the run: the reversals come in as it goes.".into(),
        };
    };
    let value: HashMap<usize, f64> = recent.iter().copied().collect();
    let ids: Vec<f64> = recent.iter().map(|r| r.0 as f64).collect();
    let ys: Vec<f64> = recent.iter().map(|r| r.1).collect();
    let on: Vec<(usize, f64)> = rf
        .ids
        .iter()
        .copied()
        .zip(rf.stack.iter().copied())
        .filter(|(i, _)| *i >= first)
        .collect();
    let open = Line::new(
        on.iter().map(|o| o.0 as f64).collect(),
        on.iter().map(|o| o.1).collect(),
    );
    let (mut full, mut half) = (Vec::new(), Vec::new());
    for &(a, b, _, count) in &rf.closed {
        if a >= first && b >= first {
            let joined = (a as f64, value[&a], b as f64, value[&b]);
            if count == 1.0 {
                full.push(joined);
            } else {
                half.push(joined);
            }
        }
    }
    let told = rf.closed.back().map_or(String::new(), |last| {
        format!(
            " The last counted: {} of {} MPa.",
            if last.3 == 1.0 { "a full cycle" } else { "half a cycle" },
            sig(last.2)
        )
    });
    let note = format!(
        "{} reversals read; {} still open on the stack.{told}",
        sig(rf.read as f64),
        rf.stack.len()
    );
    let shown = SHOWN_REVERSALS as f64;
    let end = ids[ids.len() - 1].max(first as f64 + shown - 1.0);
    RainflowView {
        reversals: Line::new(ids, ys),
        open,
        full,
        half,
        span: (end - shown + 1.0, end),
        note,
    }
}

// ------------------------------------------------------------------ the Ranges tab

#[derive(Clone, Debug, PartialEq)]
pub struct RangesView {
    pub counted: Line, // the counted ranges' density (per MPa), steps: x the bins' edges, y its last 0
    pub rayleigh: Line,
    pub dirlik: Line,
    pub counted_damage: Line, // the same, each range weighted by Sᵇ, each scaled to area 1
    pub rayleigh_damage: Line,
    pub dirlik_damage: Line,
    pub note: String,
}

fn scaled(x: &[f64], y: &[f64]) -> Vec<f64> {
    let area = if x.len() > 1 { trapezoid(y, x) } else { 0.0 };
    if area > 0.0 {
        y.iter().map(|v| v / area).collect()
    } else {
        y.to_vec()
    }
}

/// A histogram's densities with a 0 after the last, as many as its edges (`random_views`' step curves).
fn with_zero(d: &[f64]) -> Vec<f64> {
    d.iter().copied().chain([0.0]).collect()
}

pub fn ranges_view(run: &LiveFatigue) -> RangesView {
    let p = run.prediction();
    let (sigma, b) = (p.rates.sigma, run.curve.b);
    let edges = linspace(0.0, RANGE_TOP * sigma, RANGE_BINS + 1);
    let width = edges[1] - edges[0];
    let s = linspace(0.0, RANGE_TOP * sigma, 281);
    let (ray, dir) = (rayleigh_pdf_of(sigma, &s), dirlik_pdf_of(&p.rates, &s));
    let hist = run.histogram(&edges);
    let total: f64 = hist.iter().sum();
    let density: Vec<f64> = hist
        .iter()
        .map(|h| if total > 0.0 { h / (total * width) } else { 0.0 })
        .collect();
    let mut weighted: Vec<f64> = density
        .iter()
        .enumerate()
        .map(|(i, d)| d * (0.5 * (edges[i] + edges[i + 1])).powf(b))
        .collect();
    let weighted_area = weighted.iter().sum::<f64>() * width;
    if weighted_area > 0.0 {
        weighted.iter_mut().for_each(|w| *w /= weighted_area);
    }
    let weigh = |pdf: &[f64]| -> Vec<f64> { pdf.iter().zip(&s).map(|(v, x)| v * x.powf(b)).collect() };
    let (ray_d, dir_d) = (scaled(&s, &weigh(&ray)), scaled(&s, &weigh(&dir)));
    let at = dir_d
        .iter()
        .enumerate()
        .fold(0, |best, (i, v)| if *v > dir_d[best] { i } else { best });
    let top = s[at]; // where Dirlik's damage density peaks
    let note = format!(
        "{} cycles counted since the last change, in {RANGE_BINS} bins of {}. Weighted by S<sup>{}</sup>, the damage \
         comes most from ranges near {}, {} times the RMS.",
        sig(total),
        fmt(width, "MPa"),
        sig(b),
        fmt(top, "MPa"),
        sig(top / sigma)
    );
    RangesView {
        counted: Line::new(edges.clone(), with_zero(&density)),
        rayleigh: Line::new(s.clone(), ray),
        dirlik: Line::new(s.clone(), dir),
        counted_damage: Line::new(edges, with_zero(&weighted)),
        rayleigh_damage: Line::new(s.clone(), ray_d),
        dirlik_damage: Line::new(s, dir_d),
        note,
    }
}

// ------------------------------------------------------------------ the Damage tab

#[derive(Clone, Debug, PartialEq)]
pub struct DamageView {
    pub sn: Line,        // the S–N curve: x cycles, y the range (MPa), from `SN_FLOOR` σ up
    pub spectrum: Line,  // the counted cycles: x how many had at least the range y
    pub reference: Line, // the curve's reference point (N_ref, S_ref)
    pub counted: Line,   // Miner's sum against the seconds counted
    pub dirlik: Line,    // Dirlik's rate's straight line
    pub narrow: Line,    // the narrow band's
    pub note: String,
}

pub fn damage_view(run: &LiveFatigue) -> DamageView {
    let c = run.curve;
    let p = run.prediction();
    let low = SN_FLOOR * p.rates.sigma; // the smallest ranges do next to no damage: left off
    let (ranges, counts) = run.counted(true);
    let kept: Vec<(f64, f64)> = ranges.into_iter().zip(counts).filter(|(r, _)| *r >= low).collect();
    let spectrum = if kept.is_empty() {
        Line::empty()
    } else {
        // largest first, as NumPy's argsort reversed (ties keep its order, reversed)
        let mut order: Vec<usize> = (0..kept.len()).collect();
        order.sort_by(|a, b| kept[*a].0.total_cmp(&kept[*b].0));
        order.reverse();
        let mut sum = 0.0;
        let x: Vec<f64> = order
            .iter()
            .map(|i| {
                sum += kept[*i].1;
                sum
            })
            .collect();
        Line::new(x, order.iter().map(|i| kept[*i].0).collect())
    };
    let most = kept.iter().map(|k| k.0).fold(0.0, f64::max);
    let top = most.max(2.0 * c.s_ref);
    let s_line = geomspace(low, top * 1.2, 60);
    let sn = Line::new(s_line.iter().map(|s| c.cycles(*s)).collect(), s_line);
    let (t, d) = run.damage_history();
    let end = t.last().copied().unwrap_or(0.0).max(1.0);
    let note = if run.counted_for() >= 1.0 {
        format!(
            "Miner's sum over what's counted grows by {} an hour; Dirlik's estimate is {}, the narrow band's {}.",
            sig(HOUR * run.damage_rate()),
            sig(HOUR * p.dirlik),
            sig(HOUR * p.narrow_band)
        )
    } else {
        "Miner's sum grows as each cycle is counted; the straight lines are what the PSD says it should.".into()
    };
    DamageView {
        sn,
        spectrum,
        reference: Line::point(N_REF, c.s_ref),
        counted: Line::new(t, d),
        dirlik: Line::new(vec![0.0, end], vec![0.0, p.dirlik * end]),
        narrow: Line::new(vec![0.0, end], vec![0.0, p.narrow_band * end]),
        note,
    }
}
