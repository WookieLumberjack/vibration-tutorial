//! What Shock and earthquakes' panels show, `view_models/shock.py`'s panel functions, worked out from its live run
//! and its state with no egui: the table drawn riding with the shot (`table_picture`), the picked oscillator's free
//! body and trace, the spectrum built live (`dots`) and the readout, and the three tabs (Spectrum: `spectrum_view`;
//! Building: `building_view`; Design: `design_view`). Checked against the Python by `tests/golden/shock_views.json`.

use crate::Result;
use crate::chain::ChainSystem;
use crate::free_body::{ArrowScale, FreeBody, arrow, fsum};
use crate::live_shock::{LiveShock, Records};
use crate::oscillator::TWO_PI;
use crate::plot::Curve;
use crate::random_vibration::G;
use crate::seismic::{GROUND, RULES, Rule, combine, correlation, design_sa, geomspace, modal};
use crate::shock::srs;
use crate::shock_trials::{ShockState, building, design};
use crate::text::{fmt_with, number_with};
use crate::variability::chain_modes;

pub const DENSE: usize = 200; // the Spectrum tab's oscillators
pub const TRACE_AFTER: f64 = 3.0; // the trace runs this many of the picked oscillator's periods past the record
pub const FLOOR_H: f64 = 1.0; // display units a story
pub const REED_SPACE: f64 = 0.32; // display units between reeds
pub const REED_MOST: f64 = 1.6; // the tallest reed's height
pub const SWAY: f64 = 0.3; // display units the largest sway (a floor's, a reed's bend) is drawn

fn sig(x: f64, digits: usize) -> String {
    number_with(x, digits, false, false)
}

fn fmt(x: f64, unit: &str, digits: usize) -> String {
    fmt_with(x, unit, digits, "k", "n", false)
}

fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0f64, |a, v| a.max(v.abs()))
}

fn pick(run: &LiveShock, j: usize) -> usize {
    j.min(run.m() - 1)
}

// ------------------------------------------------------------- the table
/// What a grip on the table picture takes hold of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spot {
    Floor,
    Reed,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TablePicture {
    pub table: (f64, f64, f64, f64), // x₀, y₀, x₁, y₁
    pub floors: Curve,               // each floor's slab's center
    pub columns: Curve,              // the stories' columns, NaN-separated
    pub slab_width: f64,
    pub reeds: Curve, // each reed from its foot to its tip, NaN-separated
    pub tips: Curve,
    pub reached: Vec<bool>,
    pub picked: Curve,
    pub shelf: Curve,                        // the row's shelf on a floor (empty on the table)
    pub spots: Vec<(Spot, usize, f64, f64)>, // (what, which, x, y): the grips
}

/// The floors' displacements and the reeds' bends now, or as the record has them at `at`. A bend is drawn as the
/// spring's force over the mass, ω² q; the record keeps each oscillator's absolute acceleration, drawn when scrubbed.
fn sways(run: &LiveShock, at: Option<f64>) -> (Vec<f64>, Vec<f64>) {
    let (n, m) = (run.n(), run.m());
    if let Some(at) = at
        && !run.record.is_empty()
    {
        let t = &run.record.t;
        let i = t.partition_point(|x| *x < at).min(t.len() - 1);
        let y = run.record.row(i);
        return (y[2..2 + n].to_vec(), y[2 + n..2 + n + m].iter().map(|v| -v).collect());
    }
    let bends = run
        .freqs
        .iter()
        .zip(run.swings())
        .map(|(f, q)| (TWO_PI * f).powi(2) * q)
        .collect();
    (run.floors(), bends)
}

/// The table now (or as the record has it at `at`), drawn riding with it, oscillator j ringed. Sways are drawn to
/// the shot's largest so far, so the hardest hit reed bends SWAY.
pub fn table_picture(run: &LiveShock, j: usize, at: Option<f64>) -> TablePicture {
    let (n, m) = (run.n(), run.m());
    let (floors, bends) = sways(run, at);
    let floor_peak = largest(run.peaks.floor.iter().copied())
        .max(largest(floors.iter().copied()))
        .max(1e-12);
    let reed_peak = largest(run.peaks.maximax())
        .max(largest(bends.iter().copied()))
        .max(1e-12);
    let sway: Vec<f64> = floors.iter().map(|v| SWAY * v / floor_peak).collect();
    let bend: Vec<f64> = bends.iter().map(|v| SWAY * v / reed_peak).collect();
    let width = REED_SPACE * (m + 1) as f64;
    let x_b = width + 0.8; // the building stands right of the row
    let ys: Vec<f64> = (1..=n).map(|i| FLOOR_H * i as f64).collect();
    let floor_x: Vec<f64> = sway.iter().map(|s| x_b + s).collect();
    let (mut cols_x, mut cols_y) = (Vec::new(), Vec::new());
    for side in [-0.35, 0.35] {
        cols_x.push(x_b + side);
        cols_y.push(0.0);
        for i in 0..n {
            cols_x.push(floor_x[i] + side);
            cols_y.push(ys[i]);
        }
        cols_x.push(f64::NAN);
        cols_y.push(f64::NAN);
    }
    let (base_x, base_y) = match run.mount {
        None => (0.0, 0.0),
        Some(k) => (sway[k], ys[k]),
    };
    let f0 = run.freqs[0];
    let heights: Vec<f64> = run.freqs.iter().map(|f| REED_MOST * (f0 / f).sqrt()).collect();
    let feet: Vec<f64> = (1..=m).map(|i| REED_SPACE * i as f64 + base_x).collect();
    let tips_x: Vec<f64> = feet.iter().zip(&bend).map(|(a, b)| a + b).collect();
    let tips_y: Vec<f64> = heights.iter().map(|h| base_y + h).collect();
    let mut reeds_x = Vec::with_capacity(3 * m);
    let mut reeds_y = Vec::with_capacity(3 * m);
    for i in 0..m {
        reeds_x.extend([feet[i], tips_x[i], f64::NAN]);
        reeds_y.extend([base_y, tips_y[i], f64::NAN]);
    }
    let j = pick(run, j);
    let shelf = match run.mount {
        None => Curve::empty(),
        Some(_) => Curve::new(vec![base_x, width + base_x], vec![base_y, base_y]),
    };
    let spots = (0..n)
        .map(|i| (Spot::Floor, i, floor_x[i], ys[i]))
        .chain((0..m).map(|i| (Spot::Reed, i, tips_x[i], tips_y[i])))
        .collect();
    TablePicture {
        table: (-0.2, -0.25, x_b + 0.8, 0.0),
        floors: Curve::new(floor_x, ys),
        columns: Curve::new(cols_x, cols_y),
        slab_width: 0.9,
        reeds: Curve::new(reeds_x, reeds_y),
        picked: Curve::point(tips_x[j], tips_y[j]),
        tips: Curve::new(tips_x, tips_y),
        reached: run.peaks.reached.clone(),
        shelf,
        spots,
    }
}

// ------------------------------------------------------------- the picked oscillator
/// The forces on oscillator j's mass (1 kg), + along the table's motion: its spring's and its damper's; their net is
/// its absolute acceleration.
pub fn free_body(run: &LiveShock, j: usize, scale: Option<&mut ArrowScale>) -> FreeBody {
    let j = pick(run, j);
    let w = TWO_PI * run.freqs[j];
    let q = run.swings()[j];
    let qd = run.s[2 + 2 * run.n() + run.m() + j];
    let arrows = vec![
        arrow("spring", "kz", -w * w * q, "energy.potential", Some("k")),
        arrow("damper", "cż", -2.0 * run.zeta * w * qd, "energy.dissipated", Some("c")),
    ];
    let net = arrow("net", "mÿ", fsum(arrows.iter().map(|a| a.value)), "strong", None);
    let top = largest(arrows.iter().chain(std::iter::once(&net)).map(|a| a.value));
    let k = match scale {
        Some(scale) => scale.update(run.t, top),
        None if top > 0.0 => 1.0 / top,
        None => 0.0,
    };
    FreeBody {
        arrows,
        net,
        scale: k,
        ..FreeBody::default()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TraceView {
    pub picked: Curve, // its absolute acceleration, g, against the time since the shot
    pub table: Curve,  // the table's, g
    pub span: (f64, f64),
    pub top: f64, // g, the larger of the two so far
    pub end: f64, // the record's end, s after the shot (NaN with none)
}

/// The picked oscillator's absolute acceleration since the shot, and the table's.
pub fn trace(run: &LiveShock, j: usize) -> TraceView {
    let j = pick(run, j);
    if run.rec.is_none() {
        return TraceView {
            picked: Curve::empty(),
            table: Curve::empty(),
            span: (0.0, 1.0),
            top: 0.0,
            end: f64::NAN,
        };
    }
    let from = run.since_change();
    let r = &run.record;
    let t: Vec<f64> = r.t[from..].iter().map(|t| t - run.changed_at).collect();
    let span = (0.0, (run.end() + TRACE_AFTER / run.freqs[j]).max(1e-3));
    let picked: Vec<f64> = r.column(2 + run.n() + j, from).iter().map(|v| v / G).collect();
    let table: Vec<f64> = r.column(0, from).iter().map(|v| v / G).collect();
    let top = largest(picked.iter().copied()).max(largest(table.iter().copied()));
    TraceView {
        picked: Curve::new(t.clone(), picked),
        table: Curve::new(t, table),
        span,
        top,
        end: run.end(),
    }
}

// ------------------------------------------------------------- the spectrum, built live
#[derive(Clone, Debug, PartialEq)]
pub struct Dots {
    pub reached: Curve,  // Hz, g: the peaks no later swing can pass
    pub rising: Curve,   // the peaks so far of those still swinging
    pub modes: Vec<f64>, // the building's modes, Hz
    pub picked: Curve,
}

pub fn dots(run: &LiveShock, j: usize) -> Result<Dots> {
    let p = &run.peaks;
    let top: Vec<f64> = p.maximax().iter().map(|v| v / G).collect();
    let (mut reached, mut rising) = (Curve::empty(), Curve::empty());
    for (i, (f, y)) in run.freqs.iter().zip(&top).enumerate() {
        if *y > 0.0 {
            let c = if p.reached[i] { &mut reached } else { &mut rising };
            c.x.push(*f);
            c.y.push(*y);
        }
    }
    let j = pick(run, j);
    let (modes, _) = chain_modes(&run.building)?;
    Ok(Dots {
        reached,
        rising,
        modes,
        picked: if top[j] > 0.0 {
            Curve::point(run.freqs[j], top[j])
        } else {
            Curve::empty()
        },
    })
}

/// Where the run stands: waiting, the shot going on, the row's peaks reached.
pub fn readout(run: &LiveShock, j: usize) -> String {
    let Some(rec) = &run.rec else {
        return "Waiting for a shot: Fire puts it on the table.".into();
    };
    let p = &run.peaks;
    let maximax = p.maximax();
    let since = run.t - run.changed_at;
    let count = p.reached.iter().filter(|r| **r).count();
    let j = pick(run, j);
    let picked = format!(
        "The picked oscillator ({} Hz) has taken {} ({}).",
        sig(run.freqs[j], 3),
        fmt(maximax[j] / G, "g", 3),
        if p.primary[j] >= p.residual[j] {
            "primary"
        } else {
            "residual"
        }
    );
    if since <= run.end() {
        return format!(
            "The shot is on the table ({} of {}). {picked}",
            fmt(since, "s", 3),
            fmt(run.end(), "s", 3)
        );
    }
    if count < run.m() {
        return format!(
            "After the shot: {count} of {} oscillators have reached their peaks. {picked}",
            run.m()
        );
    }
    let worst = argmax(&maximax);
    let table = largest(rec.a.iter().copied()).max(1e-12);
    format!(
        "Every peak reached. The hardest hit, at {} Hz, took {}, {} × the table's peak. {picked}",
        sig(run.freqs[worst], 3),
        fmt(maximax[worst] / G, "g", 3),
        sig(maximax[worst] / table, 3)
    )
}

/// NumPy's argmax: the first of the largest.
fn argmax(v: &[f64]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best
}

// ------------------------------------------------------------- the Spectrum tab
#[derive(Clone, Debug, PartialEq)]
pub struct SpectrumView {
    pub maximax: Curve, // g
    pub primary: Curve,
    pub residual: Curve,
    pub pseudo_velocity: Curve, // m/s, ω |z|max (the tripartite's)
    pub peak: f64,              // the record's largest |a|, g (the stiff end's asymptote)
    pub impulse: Curve,         // 2π f Δv, g (the soft end's)
    pub note: String,
}

/// The whole spectrum of the shot on the table at the row's ζ (None before one): what the row's dots land on. A
/// page keeps it for the shot, as the Python's `_dense` does.
pub fn spectrum_view(run: &LiveShock) -> Result<Option<SpectrumView>> {
    let Some(rec) = &run.rec else { return Ok(None) };
    let (lo, hi) = (run.freqs[0] / 2.0, run.freqs[run.m() - 1] * 2.0);
    let f = geomspace(lo, hi, DENSE);
    let sp = srs(rec, &f, run.zeta)?;
    let maximax = sp.maximax();
    let dv = rec.velocity_change().abs();
    let peak = largest(rec.a.iter().copied()) / G;
    let i = argmax(&maximax);
    let note = format!(
        "The spectrum at Q = {} peaks at {}, {} × the table's peak, at {} Hz. Its stiff end follows the table ({}); \
         its soft end rises as 2πfΔv, Δv = {}.",
        sig(1.0 / (2.0 * run.zeta), 3),
        fmt(maximax[i] / G, "g", 3),
        sig(maximax[i] / G / peak, 3),
        sig(f[i], 3),
        fmt(peak, "g", 3),
        fmt(dv, "m/s", 3)
    );
    let both =
        |pair: &[Vec<f64>; 2]| -> Vec<f64> { pair[0].iter().zip(&pair[1]).map(|(a, b)| a.max(*b) / G).collect() };
    Ok(Some(SpectrumView {
        maximax: Curve::new(f.clone(), maximax.iter().map(|v| v / G).collect()),
        primary: Curve::new(f.clone(), both(&sp.primary)),
        residual: Curve::new(f.clone(), both(&sp.residual)),
        pseudo_velocity: Curve::new(f.clone(), sp.pseudo_velocity()),
        peak,
        impulse: Curve::new(f.clone(), f.iter().map(|f| TWO_PI * f * dv / G).collect()),
        note,
    }))
}

// ------------------------------------------------------------- the Building tab
#[derive(Clone, Debug, PartialEq)]
pub struct BuildingView {
    pub f: Vec<f64>,             // each mode's, Hz
    pub share: Vec<f64>,         // its effective mass over the building's
    pub run: Curve,              // floor (from 1) against the run's largest story shear so far, N
    pub rule: Curve,             // and the modes' combined by the rule
    pub rules: Vec<(Rule, f64)>, // the base shear by each rule, N
    pub rows: Vec<[String; 4]>,  // the table's: mode, f, mass, base shear
    pub note: String,
}

/// Each mode an oscillator at its own f and ζ driven by Γ times the table: its peak from the shot's spectrum, each
/// story's shear from them combined by the rule, against the run's (None before a shot).
pub fn building_view(run: &LiveShock, rule: Rule) -> Result<Option<BuildingView>> {
    let Some(rec) = &run.rec else { return Ok(None) };
    let b = &run.building;
    let n = b.n();
    let (f, phi) = chain_modes(b)?;
    let (_, c, _) = b.matrices();
    let masses = b.masses();
    let gamma: Vec<f64> = (0..n).map(|r| (0..n).map(|i| phi.at(i, r) * masses[i]).sum()).collect();
    let z: Vec<f64> = (0..n)
        .map(|r| {
            let mut s = 0.0;
            for i in 0..n {
                for j in 0..n {
                    s += phi.at(i, r) * c.at(i, j) * phi.at(j, r);
                }
            }
            (s / (2.0 * TWO_PI * f[r])).clamp(0.0, 0.99)
        })
        .collect();
    let sd = (0..n)
        .map(|r| Ok(srs(rec, &f[r..r + 1], z[r])?.displacement[0]))
        .collect::<Result<Vec<f64>>>()?;
    let u: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|r| phi.at(i, r) * gamma[r] * sd[r]).collect())
        .collect();
    let k = b.stiffness();
    let shear: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|r| (u[i][r] - if i > 0 { u[i - 1][r] } else { 0.0 }) * k[i])
                .collect()
        })
        .collect();
    let rho = correlation(&f, &z);
    let combined = combine(&shear, rule, Some(&rho))?;
    let rules = RULES
        .into_iter()
        .map(|r| Ok((r, combine(&shear[..1], r, Some(&rho))?[0])))
        .collect::<Result<Vec<_>>>()?;
    let mine = rules.iter().find(|(r, _)| *r == rule).map_or(0.0, |(_, v)| *v);
    let stories: Vec<f64> = (1..=n).map(|i| i as f64).collect();
    let total: f64 = masses.iter().sum();
    let rows = (0..n)
        .map(|r| {
            [
                format!("{}", r + 1),
                format!("{} Hz", sig(f[r], 3)),
                format!("{} %", sig(100.0 * gamma[r].powi(2) / total, 3)),
                fmt(shear[0][r].abs(), "N", 3),
            ]
        })
        .collect();
    let exact = run.peaks.shear[0];
    let done = run.peaks.reached.iter().all(|r| *r) || run.t - run.changed_at > run.end() + 3.0 / f[0];
    let note = format!(
        "From the spectrum by {}: base shear {}. ",
        rule.name(),
        fmt(mine, "N", 3)
    ) + &if done && exact > 0.0 {
        format!(
            "The run's: {}, the spectrum's {} % off it.",
            fmt(exact, "N", 3),
            number_with(100.0 * (mine / exact - 1.0), 2, false, true)
        )
    } else {
        "The run's is still coming.".to_string()
    };
    Ok(Some(BuildingView {
        f,
        share: gamma.iter().map(|g| g * g / total).collect(),
        run: Curve::new(stories.clone(), run.peaks.shear.clone()),
        rule: Curve::new(stories, combined),
        rules,
        rows,
        note,
    }))
}

// ------------------------------------------------------------- the Design tab
#[derive(Clone, Debug, PartialEq)]
pub struct DesignView {
    pub target: Curve, // T (s) against S_a (g)
    pub mean: Curve,   // the records' mean spectrum
    pub modes: Curve,  // each mode's T and S_a
    pub shear: f64,    // the design base shear, by CQC, N
    pub drift: f64,    // the largest story drift, by CQC, m
    pub note: String,
}

/// The code's spectrum for the ground and a_g, the records matched to it (`records` keeps them), the building's
/// modes on it, and its peaks from it by CQC.
pub fn design_view(s: &ShockState, chain: &ChainSystem, records: &mut Records) -> Result<DesignView> {
    let d = design(s);
    let t = geomspace(0.04, 4.0, 200);
    let b = building(s, chain)?;
    let m = modal(&b, &d)?;
    let rho = correlation(&m.f, &vec![d.zeta; m.f.len()]);
    let shear = combine(&m.shear[..1], Rule::Cqc, Some(&rho))?[0];
    let drift = combine(&m.drift, Rule::Cqc, Some(&rho))?
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max);
    let unit = records.unit(&d)?;
    let f = unit[0].f.clone();
    let mean: Vec<f64> = (0..f.len())
        .map(|i| d.pga_g * unit.iter().map(|r| r.spectrum[i]).sum::<f64>() / unit.len() as f64)
        .collect();
    let note = format!(
        "Ground {}, a<sub>g</sub> = {} g, ζ = {} %: mode 1 (T = {}, {} % of the mass) takes {}. By CQC the base shear \
         is {} and the largest story drift {}.",
        GROUND[d.ground].0,
        sig(d.pga_g, 3),
        sig(100.0 * d.zeta, 3),
        fmt(m.period[0], "s", 3),
        sig(100.0 * m.mass_share()[0], 3),
        fmt(m.sa[0] / G, "g", 3),
        fmt(shear, "N", 3),
        fmt(drift, "m", 3)
    );
    Ok(DesignView {
        target: Curve::new(t.clone(), t.iter().map(|t| design_sa(&d, *t) / G).collect()),
        mean: Curve::new(
            f.iter().rev().map(|f| 1.0 / f).collect(),
            mean.iter().rev().map(|v| v / G).collect(),
        ),
        modes: Curve::new(m.period.clone(), m.sa.iter().map(|v| v / G).collect()),
        shear,
        drift,
        note,
    })
}
