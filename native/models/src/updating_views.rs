//! What Model updating's page shows, `view_models/updating.py`'s panels: a pure function a panel, from the live run
//! (`live_updating::LiveUpdating`).
//!
//! - `info`: what the test found, at how many sensors, and the drive.
//! - `chain_views`, `free_body`: the structure and the model now, to one scale, the sensors on the structure; the
//!   forces on the model's picked mass.
//! - `trace`: the picked mass's displacement in the structure and in the model, the last `TRACE_S` s.
//! - `readout`: the drive against each chain's response: the structure on its resonance, the model ahead or behind.
//! - `correlation_view`, `sensors_view`, `updating_view`: the tabs: the MACs, the pairs and their frequency errors;
//!   the auto-MAC and COMAC; each updated parameter's factor step by step, the residual, the singular values and the
//!   sensitivities.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/updating_views.rs` holds them to
//! `tests/golden/updating_views.json`, the Python's panels on its runs with the app's draws.

use faer::c64;

use crate::Result;
use crate::free_body::{Arrow, ArrowScale, FreeBody, arrow, fsum};
use crate::live_updating::{LiveUpdating, PERIODS};
use crate::modal_test_views::FORCE_FLOOR;
use crate::model_updating::{Kind, MIN_MAC, Source, frequency_sensitivity, parameters};
use crate::plot::Curve;
use crate::text::{fixed, fmt, number as sig, number_with};

pub const TRACE_S: f64 = 20.0; // s of the run the trace shows
pub const MODE_COLORS: usize = 8; // the themes' mode colors
pub const GOOD_F: f64 = 0.01; // a pair's frequency error: green within 1 %, amber 3 %
pub const FAIR_F: f64 = 0.03;
pub const GOOD_MAC: f64 = 0.98;
pub const FAIR_MAC: f64 = 0.9;
pub const HEADERS: [&str; 8] = ["Test", "f test", "ζ test", "Model", "f model", "ζ model", "Δf", "MAC"];
pub const IN_STEP: f64 = 10.0; // degrees: a model's lag this close to the structure's is in step
pub const SAME_SIZE: f64 = 1.15; // an amplitude ratio within this (or its inverse): the same size
pub const LOOK_ALIKE: f64 = 0.5; // an off-diagonal auto-MAC above this: two modes the sensors can't tell apart
pub const TIE: f64 = 1e-12; // auto-MAC terms this close are a tie (round-off): the note names the first pair of them

/// A table cell: its text, its color's role (None: the text's), its tip.
pub type Cell = (String, Option<String>, String);

fn cell(text: &str, role: Option<&str>, tip: &str) -> Cell {
    (text.into(), role.map(Into::into), tip.into())
}

fn plural(count: usize) -> &'static str {
    if count != 1 { "s" } else { "" }
}

pub fn info(live: &LiveUpdating) -> Result<String> {
    let t = &live.test;
    let (found, n) = (t.modes.len(), live.n());
    let sensors = t.sensors.iter().filter(|s| **s).count();
    let what = if t.source == Source::Hammer {
        "the virtual modal test (a hammer on m1)"
    } else {
        "the exact modes with noise"
    };
    let drive = if t.modes.is_empty() {
        " The test found no mode: driven at the structure's lowest.".to_string()
    } else {
        format!(
            " Both chains driven on m1 at test mode {}'s {}.",
            live.drive.mode + 1,
            fmt(live.freq()?, "Hz")
        )
    };
    Ok(format!(
        "Measured by {what}: {found} of {n} modes, at {sensors} sensor{}.{drive}",
        plural(sensors)
    ))
}

/// A chain drawn now: each mass's displacement (m), the drive on m1 (N) and its scale.
#[derive(Clone, Debug, PartialEq)]
pub struct ChainPicture {
    pub x: Vec<f64>,
    pub force: f64,
    pub force_scale: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChainViews {
    pub structure: ChainPicture,
    pub model: ChainPicture,
    pub peak: f64,           // m: the largest recent displacement in either: both drawn to one scale
    pub sensors: Vec<usize>, // 0-based, on the structure
}

/// The two chains now (or as the record has them at `at`, scrubbed back), to one scale.
pub fn chain_views(live: &LiveUpdating, at: Option<f64>) -> ChainViews {
    let n = live.n();
    let r = &live.record;
    let peak = (r.window_start(2.0)..r.len())
        .flat_map(|i| r.row(i)[..2 * n].iter().map(|v| v.abs()).collect::<Vec<_>>())
        .fold(0.0, f64::max);
    let scale = 1.2 * live.drive.force;
    let sensors: Vec<usize> = (0..n).filter(|&i| live.test.sensors[i]).collect();
    if let Some(at) = at
        && !r.is_empty()
    {
        let row = r.row(r.t.partition_point(|t| *t < at).min(r.len() - 1));
        let f = row[2 * n];
        let picture = |x: &[f64]| ChainPicture {
            x: x.to_vec(),
            force: f,
            force_scale: scale,
        };
        return ChainViews {
            structure: picture(&row[..n]),
            model: picture(&row[n..2 * n]),
            peak,
            sensors,
        };
    }
    let f = live.force();
    let picture = |x: &[f64]| ChainPicture {
        x: x.to_vec(),
        force: f,
        force_scale: scale,
    };
    ChainViews {
        structure: picture(live.x_structure()),
        model: picture(live.x_model()),
        peak,
        sensors,
    }
}

fn floored(name: &str, symbol: &str, value: f64, role: &str, short: Option<&str>) -> Arrow {
    arrow(
        name,
        symbol,
        if value.abs() < FORCE_FLOOR { 0.0 } else { value },
        role,
        short,
    )
}

/// The forces on the model's picked mass now: the spring and damper on each side and, on m1, the drive; their net is
/// m a.
pub fn free_body(live: &LiveUpdating, element: usize, scale: Option<&mut ArrowScale>) -> Result<FreeBody> {
    let (s, n) = (live.model()?, live.n());
    let i = element.min(n - 1);
    let z = &live.z[2 * n..];
    let (x, v) = (&z[..n], &z[n..]);
    let below_x = if i > 0 { x[i - 1] } else { 0.0 };
    let below_v = if i > 0 { v[i - 1] } else { 0.0 };
    let mut arrows = vec![
        floored(
            "spring",
            "k(x − x₋)",
            -s.stiffness()[i] * (x[i] - below_x),
            "energy.potential",
            Some("k"),
        ),
        floored(
            "damper",
            "c(ẋ − ẋ₋)",
            -s.damping()[i] * (v[i] - below_v),
            "energy.dissipated",
            Some("c"),
        ),
    ];
    if i + 1 < n {
        arrows.push(floored(
            "spring above",
            "k(x₊ − x)",
            s.stiffness()[i + 1] * (x[i + 1] - x[i]),
            "energy.potential",
            Some("k₊"),
        ));
        arrows.push(floored(
            "damper above",
            "c(ẋ₊ − ẋ)",
            s.damping()[i + 1] * (v[i + 1] - v[i]),
            "energy.dissipated",
            Some("c₊"),
        ));
    }
    if i == 0 {
        arrows.push(floored("drive", "F sin Ωt", live.force(), "force", Some("F")));
    }
    let net = floored("net", "mẍ", fsum(arrows.iter().map(|a| a.value)), "strong", None);
    let largest = arrows
        .iter()
        .chain(std::iter::once(&net))
        .map(|a| a.value.abs())
        .fold(0.0, f64::max);
    let k = match scale {
        Some(scale) => scale.update(live.t, largest),
        None if largest > 0.0 => 1.0 / largest,
        None => 0.0,
    };
    Ok(FreeBody {
        arrows,
        net,
        scale: k,
        ..FreeBody::default()
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct TraceView {
    pub structure: Curve, // the picked mass's displacement in the structure (m)
    pub model: Curve,     // and in the model
    pub span: (f64, f64),
    pub marks: Vec<f64>,
    pub top: f64, // m: the largest shown
}

pub fn trace(live: &LiveUpdating, element: usize) -> TraceView {
    let n = live.n();
    let i = element.min(n - 1);
    let r = &live.record;
    let from = r.window_start(TRACE_S);
    let end = live.t.max(TRACE_S);
    let span = (end - TRACE_S, end);
    if from >= r.len() {
        return TraceView {
            structure: Curve::new(vec![], vec![]),
            model: Curve::new(vec![], vec![]),
            span,
            marks: vec![],
            top: 0.0,
        };
    }
    let t = r.t[from..].to_vec();
    let (a, b) = (r.column(i, from), r.column(n + i, from));
    let top = a.iter().chain(&b).map(|v| v.abs()).fold(0.0, f64::max);
    TraceView {
        structure: Curve::new(t.clone(), a),
        model: Curve::new(t, b),
        span,
        marks: live.edits.iter().copied().filter(|e| *e >= end - TRACE_S).collect(),
        top,
    }
}

/// How far a response lags the force F sin Ωt (degrees, 0 … 360): its phasor is −iF.
fn behind(x: c64) -> f64 {
    (-(x / c64::new(0.0, -1.0)).arg().to_degrees()).rem_euclid(360.0)
}

/// The drive against each chain's response, at the mass the test mode moves most.
pub fn readout(live: &LiveUpdating) -> String {
    let Some(p) = live.phasors(PERIODS) else {
        return "Waiting for a whole period of the drive since the last change.".into();
    };
    let mut top = 0;
    for (k, v) in p.structure.iter().enumerate() {
        if v.norm() > p.structure[top].norm() {
            top = k;
        }
    }
    let (s, m) = (p.structure[top], p.model[top]);
    let (lag_s, lag_m) = (behind(s), behind(m));
    let ratio = if s.norm() > 0.0 { m.norm() / s.norm() } else { f64::NAN };
    let verdict = if (lag_m - lag_s).abs() < IN_STEP {
        if ratio < 1.0 / SAME_SIZE {
            "in step with the structure but smaller: the model's mode is on the frequency, more damped"
        } else if ratio > SAME_SIZE {
            "in step with the structure but larger: the model's mode is on the frequency, less damped"
        } else {
            "in step with the structure: the model's mode is on the test's frequency"
        }
    } else if lag_m < lag_s {
        "less behind than the structure: its mode is above the drive, the model too stiff or too light there"
    } else {
        "further behind than the structure: its mode is below the drive, too soft or too heavy there"
    };
    let settling = if p.periods < 4 || live.t - live.changed_at < 30.0 {
        " (still settling)"
    } else {
        ""
    };
    format!(
        "At m{}: the structure swings {}, {}° behind the force; the model {} ({} of it), {}° behind, {verdict}{settling}.",
        top + 1,
        fmt(s.norm(), "m"),
        sig(lag_s, 3),
        fmt(m.norm(), "m"),
        fixed(ratio, 2),
        sig(lag_m, 3)
    )
}

fn graded(value: f64, good: f64, fair: f64) -> &'static str {
    let v = value.abs();
    if v <= good {
        "good"
    } else if v <= fair {
        "fair"
    } else {
        "poor"
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MacMatrix {
    pub values: Vec<Vec<f64>>, // rows × columns, 0 … 1
    pub rows: Vec<String>,
    pub columns: Vec<String>,
    pub boxes: Vec<(usize, usize)>, // (row, column) outlined: the pairs
}

#[derive(Clone, Debug, PartialEq)]
pub struct CorrelationView {
    pub mac: MacMatrix,
    pub rows: Vec<Vec<Cell>>, // the table: a test mode a row
    pub errors: Curve,        // each pair's frequency error (%), at its test mode's number
    pub roles: Vec<String>,   // each error bar's color: its model mode's
    pub note: String,
}

fn names(prefix: &str, count: usize) -> Vec<String> {
    (1..=count).map(|i| format!("{prefix}{i}")).collect()
}

pub fn correlation_view(live: &mut LiveUpdating) -> Result<CorrelationView> {
    let c = live.correlation()?;
    let test = &c.test;
    let (found, modes) = (test.modes.len(), c.result.modes.len());
    let mac = MacMatrix {
        values: c.macs.clone(),
        rows: names("T", found),
        columns: names("M", modes),
        boxes: c.pairs.iter().map(|p| (p.test, p.model)).collect(),
    };
    let mut rows = Vec::new();
    for (i, m) in test.modes.iter().enumerate() {
        let mut cells = vec![
            cell(&format!("T{}", i + 1), None, ""),
            cell(&sig(m.fn_hz, 4), None, "Hz"),
            cell(&(fixed(100.0 * m.zeta, 2) + " %"), None, ""),
        ];
        match c.pairs.iter().find(|p| p.test == i) {
            None => {
                cells.push(cell(
                    "unpaired",
                    Some("poor"),
                    &format!("MAC under {} with every model mode", sig(MIN_MAC, 4)),
                ));
                cells.extend((0..4).map(|_| cell("", None, "")));
            }
            Some(p) => {
                let mode = &c.result.modes[p.model];
                let zeta = mode.damped.as_ref().map_or(f64::NAN, |d| d.zeta());
                cells.extend([
                    cell(
                        &format!("M{}", p.model + 1),
                        Some(&format!("mode.{}", p.model % MODE_COLORS)),
                        "",
                    ),
                    cell(&sig(p.f_model, 4), None, "Hz"),
                    cell(&(fixed(100.0 * zeta, 2) + " %"), None, ""),
                    cell(
                        &format!("{} %", number_with(100.0 * p.error(), 3, false, true)),
                        Some(graded(p.error(), GOOD_F, FAIR_F)),
                        "(f model − f test)/f test",
                    ),
                    cell(
                        &fixed(p.mac, 3),
                        Some(graded(1.0 - p.mac, 1.0 - GOOD_MAC, 1.0 - FAIR_MAC)),
                        "",
                    ),
                ]);
            }
        }
        rows.push(cells);
    }
    let errors = Curve::new(
        c.pairs.iter().map(|p| (p.test + 1) as f64).collect(),
        c.pairs.iter().map(|p| 100.0 * p.error()).collect(),
    );
    let roles = c
        .pairs
        .iter()
        .map(|p| format!("mode.{}", p.model % MODE_COLORS))
        .collect();
    let note = if c.pairs.is_empty() {
        format!(
            "No pairs: no test shape matches a model shape with a MAC of {} or more.",
            sig(MIN_MAC, 4)
        )
    } else {
        // the first of the largest, as Python's max and min do
        let mut worst = &c.pairs[0];
        let mut low = &c.pairs[0];
        for p in &c.pairs {
            if p.error().abs() > worst.error().abs() {
                worst = p;
            }
            if p.mac < low.mac {
                low = p;
            }
        }
        let unpaired = found - c.pairs.len();
        format!(
            "{} pairs. Largest frequency error {} % (test mode {}); lowest MAC {} (test mode {}).{}",
            c.pairs.len(),
            number_with(100.0 * worst.error(), 3, false, true),
            worst.test + 1,
            fixed(low.mac, 3),
            low.test + 1,
            if unpaired > 0 {
                format!(" {unpaired} test mode{} unpaired.", if unpaired > 1 { "s" } else { "" })
            } else {
                String::new()
            }
        )
    };
    Ok(CorrelationView {
        mac,
        rows,
        errors,
        roles,
        note,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct SensorsView {
    pub auto: MacMatrix,    // the test's shapes against each other
    pub comac: Curve,       // at each sensor's mass (1-based)
    pub roles: Vec<String>, // each bar's color: its mass's
    pub auto_note: String,
    pub comac_note: String,
}

pub fn sensors_view(live: &mut LiveUpdating) -> Result<SensorsView> {
    let c = live.correlation()?;
    let k = c.test.modes.len();
    let auto = MacMatrix {
        values: c.auto_mac.clone(),
        rows: names("T", k),
        columns: names("T", k),
        boxes: vec![],
    };
    let sensors: Vec<usize> = (0..c.test.sensors.len()).filter(|&i| c.test.sensors[i]).collect();
    let values: Vec<f64> = c.comac.iter().map(|v| if v.is_nan() { 0.0 } else { *v }).collect();
    let mut auto_note = String::new();
    if k >= 2 {
        // The upper triangle (the matrix is symmetric), the first pair of a tie: which of a few zeros is largest is
        // each machine's round-off.
        let pairs: Vec<(usize, usize)> = (0..k).flat_map(|i| (i + 1..k).map(move |j| (i, j))).collect();
        let best = pairs
            .iter()
            .map(|&(i, j)| c.auto_mac[i][j])
            .fold(f64::NEG_INFINITY, f64::max);
        let (bi, bj) = *pairs
            .iter()
            .find(|&&(i, j)| c.auto_mac[i][j] >= best - TIE)
            .expect("k ≥ 2: a pair");
        auto_note = format!(
            "Largest off-diagonal term {}, test modes {} and {}.",
            fixed(best, 2),
            bi + 1,
            bj + 1
        );
        if best > LOOK_ALIKE {
            auto_note += &format!(
                " At {} sensors these two look alike: add a sensor or move one.",
                sensors.len()
            );
        }
    }
    let mut comac_note = String::new();
    if !c.pairs.is_empty() && !sensors.is_empty() {
        let mut low = 0;
        for (i, v) in values.iter().enumerate() {
            if *v < values[low] {
                low = i;
            }
        }
        comac_note = format!(
            "Lowest at m{}: {}, over {} pairs. A weak locator: a stiffness error changes every shape a little.",
            sensors[low] + 1,
            fixed(values[low], 3),
            c.pairs.len()
        );
    }
    Ok(SensorsView {
        auto,
        comac: Curve::new(sensors.iter().map(|i| (i + 1) as f64).collect(), values),
        roles: sensors.iter().map(|i| format!("mass.{}", i % MODE_COLORS)).collect(),
        auto_note,
        comac_note,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct FactorLine {
    pub name: String, // "k3"
    pub curve: Curve, // its factor (model over structure) at each step
    pub role: String, // its mass's color
    pub kind: String, // "k", "m" or "c": drawn solid, dashed, dotted
}

#[derive(Clone, Debug, PartialEq)]
pub struct UpdatingView {
    pub factors: Vec<FactorLine>,
    pub cost: Curve,                     // ‖residual‖ at each step
    pub singular: Curve,                 // the last step's Jacobian's singular values, largest first
    pub sensitivity: MacMatrix,          // |∂ln f/∂ln p| scaled to the largest, modes by parameters
    pub sensitivity_text: Vec<Vec<f64>>, // the signed values
    pub note: String,
}

pub fn updating_view(live: &mut LiveUpdating) -> Result<UpdatingView> {
    let u = live.updating.clone();
    let n = live.n();
    let params = if live.params().is_empty() {
        parameters(n, &u.kinds)
    } else {
        live.params().to_vec()
    };
    let fitted = live.params().to_vec();
    let history = live.history.clone();
    let c = live.correlation()?;
    let sens = if params.is_empty() {
        vec![vec![]; c.result.modes.len()]
    } else {
        frequency_sensitivity(&c.model, &c.result, &params)
    };
    let top = sens.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max);
    let top = if sens.iter().all(|r| r.is_empty()) { 1.0 } else { top };
    let scale = if top == 0.0 { 1.0 } else { top };
    let sensitivity = MacMatrix {
        values: sens
            .iter()
            .map(|r| r.iter().map(|v| v.abs() / scale).collect())
            .collect(),
        rows: names("M", sens.len()),
        columns: params.iter().map(|p| p.name()).collect(),
        boxes: vec![],
    };
    let steps: Vec<f64> = (0..history.len()).map(|i| i as f64).collect();
    let lines: Vec<FactorLine> = if history.is_empty() {
        vec![]
    } else {
        fitted
            .iter()
            .map(|p| {
                let y = history
                    .iter()
                    .map(|it| match p.kind {
                        Kind::Mass => it.errors.mass[p.element],
                        Kind::Spring => it.errors.stiffness[p.element],
                        Kind::Damper => it.errors.damping[p.element],
                    })
                    .collect();
                FactorLine {
                    name: p.name(),
                    curve: Curve::new(steps.clone(), y),
                    role: format!("mass.{}", p.element % MODE_COLORS),
                    kind: p.kind.letter().into(),
                }
            })
            .collect()
    };
    let cost = Curve::new(steps.clone(), history.iter().map(|it| it.cost).collect());
    let last: Vec<f64> = if history.len() > 1 {
        history.last().expect("steps").singular.clone()
    } else {
        vec![]
    };
    let singular = Curve::new((1..=last.len()).map(|i| i as f64).collect(), last.clone());
    let note = if params.is_empty() {
        "Nothing to update: tick a kind of parameter.".to_string()
    } else if c.pairs.is_empty() {
        "Nothing to fit: no test mode pairs with a model mode.".to_string()
    } else if history.is_empty() {
        format!(
            "Press <i>Update</i> for a Gauss–Newton step on {} parameters, against {} pairs' frequencies{}{}.",
            params.len(),
            c.pairs.len(),
            if u.residuals.shapes { ", shapes" } else { "" },
            if u.residuals.damping { " and damping" } else { "" }
        )
    } else {
        let (first, now) = (&history[0], history.last().expect("steps"));
        let f0: Vec<f64> = lines.iter().map(|l| l.curve.y[0]).collect();
        let f1: Vec<f64> = lines.iter().map(|l| *l.curve.y.last().expect("a step")).collect();
        let argmax = |v: &[f64]| {
            let mut best = 0;
            for (i, x) in v.iter().enumerate() {
                if *x > v[best] {
                    best = i;
                }
            }
            best
        };
        let moved = argmax(&f0.iter().zip(&f1).map(|(a, b)| (b / a).ln().abs()).collect::<Vec<_>>());
        let worst = argmax(&f1.iter().map(|b| b.ln().abs()).collect::<Vec<_>>());
        let mut note = format!(
            "{} step{}: ‖residual‖ {} → {}. Moved most: {}, {} → {} of the structure's. Furthest from the truth now: {} at {}.",
            history.len() - 1,
            if history.len() > 2 { "s" } else { "" },
            sig(first.cost, 3),
            sig(now.cost, 3),
            lines[moved].name,
            fixed(f0[moved], 3),
            fixed(f1[moved], 3),
            lines[worst].name,
            fixed(f1[worst], 3)
        );
        let unseen = if last.is_empty() {
            0
        } else {
            last.iter().filter(|v| **v < 1e-3 * last[0]).count()
        };
        if unseen > 0 {
            note += &format!(
                " {unseen} direction{} in the parameters change{} nothing the test measures (a singular value of 0): the data can't settle {}.",
                if unseen > 1 { "s" } else { "" },
                if unseen == 1 { "s" } else { "" },
                if unseen == 1 { "it" } else { "them" }
            );
        }
        note
    };
    Ok(UpdatingView {
        factors: lines,
        cost,
        singular,
        sensitivity,
        sensitivity_text: sens,
        note,
    })
}
