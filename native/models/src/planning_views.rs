//! What Test planning's page shows, `view_models/planning.py`'s panels: a pure function a panel, from the plan
//! (`planning_trials::Plan`) and the live run (`live_planning::LivePlanning`).
//!
//! - `info`: the targets, by frequency.
//! - `chain_picture`, `free_body`, `trace`: the chain now (or scrubbed back), the force on its mass, the sensors and
//!   the reference; the forces on the picked mass; the picked mass's and the reference's displacements.
//! - `ods_view`, `readout`: the ODS built so far, a quarter cycle on, the mode most like it, the measured points at the
//!   sensors; how far it has settled and what it is like.
//! - `placement_view`: the target modes with the sensors on them, EfI's eliminations step by step, the placement
//!   against the methods' and its auto-MAC.
//! - `spectrum_curves`, `spectrum_dots`, `parts_view`: every mass's steady response over frequency, the live ODS's
//!   amplitudes at the drive on it, and each mode's share of the ODS.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/planning_views.rs` holds them to
//! `tests/golden/planning_views.json`, the Python's panels on its runs.

use faer::c64;

use crate::Result;
use crate::free_body::{Arrow, ArrowScale, FreeBody, arrow, fsum};
use crate::live_planning::{LivePlanning, PERIODS};
use crate::modal::mac;
use crate::modal_test_views::FORCE_FLOOR;
use crate::planning_trials::Plan;
use crate::plot::Curve;
use crate::table::Cell;
use crate::test_planning::{Method, Placement, at_phase, ods, ods_parts, ods_spectrum, place, quality, spectrum_grid};
use crate::text::{fixed, number as sig};

pub const TRACE_S: f64 = 10.0; // s of the run the trace shows
pub const COLORS: usize = 8; // the themes' mode and mass colors
pub const SETTLED: f64 = 0.01; // the live ODS within this (relative) of the steady one: settled
pub const QUIET_REFERENCE: f64 = 0.2; // a reference moving under this share of the most: its ratios magnify its noise
const GRID: usize = 800; // `spectrum_grid`'s points (its default)

fn cell(text: impl Into<String>) -> Cell {
    Cell::new(text.into(), None)
}

fn styled(text: impl Into<String>, role: Option<&str>, bold: bool) -> Cell {
    Cell {
        bold,
        ..Cell::new(text.into(), role)
    }
}

fn complexified(x: &[f64]) -> Vec<c64> {
    x.iter().map(|v| c64::new(*v, 0.0)).collect()
}

fn column(phi: &[Vec<f64>], r: usize) -> Vec<f64> {
    phi.iter().map(|row| row[r]).collect()
}

/// The first largest (`np.argmax`).
fn argmax(v: &[f64]) -> usize {
    let mut k = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[k] {
            k = i;
        }
    }
    k
}

fn largest(v: impl IntoIterator<Item = f64>) -> f64 {
    v.into_iter().fold(0.0, |a, b| a.max(b.abs()))
}

fn norm(x: &[c64]) -> f64 {
    x.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt()
}

/// The targets, by frequency.
pub fn info(p: &Plan) -> String {
    let hz: Vec<String> = p.hz[..p.targets].iter().map(|f| sig(*f, 4)).collect();
    format!("Targets: the lowest {} modes, {} Hz.", p.targets, hz.join(", "))
}

/// The chain drawn now: each mass's displacement (m), the force (N) on mass `driven`, its scale, the peak, the
/// sensors and the reference (0-based).
#[derive(Clone, Debug, PartialEq)]
pub struct ChainPicture {
    pub x: Vec<f64>,
    pub force: f64,
    pub force_scale: f64,
    pub peak: f64,
    pub driven: usize,
    pub sensors: Vec<usize>,
    pub reference: usize,
}

/// The chain now, or as the record has it at `at` (scrubbed back).
pub fn chain_picture(live: &LivePlanning, at: Option<f64>) -> ChainPicture {
    let n = live.n();
    let r = &live.record;
    let peak = (r.window_start(2.0)..r.len())
        .map(|i| largest(r.row(i)[..n].iter().copied()))
        .fold(0.0, f64::max);
    let sensors = (0..n).filter(|&i| live.sensors[i]).collect();
    let (mut x, mut f) = (live.x().to_vec(), live.force());
    if let Some(at) = at
        && !r.is_empty()
    {
        let row = r.row(r.t.partition_point(|t| *t < at).min(r.len() - 1));
        x = row[..n].to_vec();
        f = row[n];
    }
    ChainPicture {
        x,
        force: f,
        force_scale: 1.2 * live.drive.force,
        peak,
        driven: live.drive.mass,
        sensors,
        reference: live.reference,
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

/// The forces on the picked mass now: the spring and damper on each side and, on the driven mass, the force; their
/// net is m a.
pub fn free_body(live: &LivePlanning, element: usize, scale: Option<&mut ArrowScale>) -> FreeBody {
    let (s, n) = (&live.system, live.n());
    let i = element.min(n - 1);
    let (x, v) = (&live.z[..n], &live.z[n..]);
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
    if i == live.drive.mass {
        arrows.push(floored("drive", "F sin Ωt", live.force(), "force", Some("F")));
    }
    let net = floored("net", "mẍ", fsum(arrows.iter().map(|a| a.value)), "strong", None);
    let top = largest(arrows.iter().chain(std::iter::once(&net)).map(|a| a.value));
    let k = match scale {
        Some(scale) => scale.update(live.t, top),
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
    pub picked: Curve,    // the picked mass's displacement (m)
    pub reference: Curve, // the reference sensor's
    pub span: (f64, f64),
    pub marks: Vec<f64>,
    pub top: f64, // m: the largest shown
}

pub fn trace(live: &LivePlanning, element: usize) -> TraceView {
    let n = live.n();
    let i = element.min(n - 1);
    let r = &live.record;
    let from = r.window_start(TRACE_S);
    let end = live.t.max(TRACE_S);
    let span = (end - TRACE_S, end);
    if from >= r.len() {
        return TraceView {
            picked: Curve::empty(),
            reference: Curve::empty(),
            span,
            marks: vec![],
            top: 0.0,
        };
    }
    let t = r.t[from..].to_vec();
    let (a, b) = (r.column(i, from), r.column(live.reference, from));
    let top = largest(a.iter().chain(&b).copied());
    TraceView {
        picked: Curve::new(t.clone(), a),
        reference: Curve::new(t, b),
        span,
        marks: live.edits.iter().copied().filter(|e| *e >= end - TRACE_S).collect(),
        top,
    }
}

// ------------------------------------------------------------- the ODS

/// The ODS built so far, along the chain (the ground at 0): at the instant it's largest (scaled to 1), a quarter
/// cycle on, the mode most like it (`mode`, 0-based, its MAC `macs[mode]`), the measured points at the sensors (the
/// ratios to the reference, on the same scale), the force's and the reference's masses; `error`: how far from the
/// steady ODS, relatively; `periods` it's built over. Empty before a whole period since the last change.
#[derive(Clone, Debug, PartialEq)]
pub struct OdsView {
    pub ods: Curve,
    pub quarter: Curve,
    pub mode_shape: Curve,
    pub measured: Curve,
    pub mode: usize,
    pub macs: Vec<f64>,
    pub driven: usize,
    pub reference: usize,
    pub error: f64,
    pub periods: usize,
}

impl OdsView {
    pub fn is_empty(&self) -> bool {
        self.ods.x.is_empty()
    }
}

/// The complex shape turned to the instant it's largest, its largest entry positive: (shape, its scale).
fn turned(x: &[c64]) -> (Vec<c64>, f64) {
    let shape = at_phase(x);
    let k = argmax(&shape.iter().map(|v| v.abs()).collect::<Vec<_>>());
    let sign = if shape[k] >= 0.0 { 1.0 } else { -1.0 };
    let sum: c64 = x.iter().map(|v| v * v).sum();
    let turn = c64::from_polar(1.0, -0.5 * sum.arg()) * sign;
    let t: Vec<c64> = x.iter().map(|v| v * turn).collect();
    let scale = largest(t.iter().map(|v| v.re));
    let scale = if scale != 0.0 {
        scale
    } else {
        x.iter().map(|v| v.norm()).fold(0.0, f64::max)
    };
    (t, scale)
}

fn along(values: impl IntoIterator<Item = f64>) -> Curve {
    let y: Vec<f64> = std::iter::once(0.0).chain(values).collect();
    Curve::new((0..y.len()).map(|i| i as f64).collect(), y)
}

pub fn ods_view(live: &LivePlanning, p: &Plan) -> OdsView {
    let n = live.n();
    let periods = live.drive_periods().min(4);
    let x = match live.ods(PERIODS) {
        Some(x) if x.iter().any(|v| v.norm() != 0.0) => x,
        _ => {
            return OdsView {
                ods: Curve::empty(),
                quarter: Curve::empty(),
                mode_shape: Curve::empty(),
                measured: Curve::empty(),
                mode: 0,
                macs: vec![0.0; n],
                driven: live.drive.mass,
                reference: live.reference,
                error: f64::INFINITY,
                periods: 0,
            };
        }
    };
    let (t, scale) = turned(&x);
    let real: Vec<f64> = t.iter().map(|v| v.re / scale).collect();
    let quad: Vec<f64> = t.iter().map(|v| v.im / scale).collect();
    let macs: Vec<f64> = (0..n).map(|r| mac(&x, &complexified(&column(&p.phi, r)))).collect();
    let best = argmax(&macs);
    let phi = column(&p.phi, best);
    let dot: f64 = phi.iter().zip(&real).map(|(a, b)| a * b).sum();
    let sign = if dot >= 0.0 { 1.0 } else { -1.0 };
    let phi: Vec<f64> = phi.iter().map(|v| v * sign).collect();
    let top = largest(phi.iter().copied());
    let exact: Vec<c64> = ods(&live.system, live.drive.mass, live.drive.freq)
        .iter()
        .map(|v| v * c64::new(0.0, -live.drive.force))
        .collect();
    let off: Vec<c64> = x.iter().zip(&exact).map(|(a, b)| a - b).collect();
    let error = norm(&off) / norm(&exact);
    // a test's points: each sensor's ratio to the reference, back on the ODS's scale through the reference's own
    let on: Vec<usize> = (0..n).filter(|&i| live.sensors[i]).collect();
    let measured = match live.measured(PERIODS) {
        Some(m) if !on.is_empty() => {
            let r = t[live.reference];
            Curve::new(
                on.iter().map(|&i| i as f64 + 1.0).collect(),
                on.iter().map(|&i| (m[i] * r).re / scale).collect(),
            )
        }
        _ => Curve::empty(),
    };
    OdsView {
        ods: along(real),
        quarter: along(quad),
        mode_shape: along(phi.iter().map(|v| v / top)),
        measured,
        mode: best,
        macs,
        driven: live.drive.mass,
        reference: live.reference,
        error,
        periods,
    }
}

/// How far the ODS has settled, what it's like, and what the reference does to the ratios.
pub fn readout(live: &LivePlanning, view: &OdsView) -> String {
    if view.is_empty() {
        return "Waiting for a whole period of the force since the last change.".into();
    }
    let (f, n) = (live.drive.freq, live.n());
    let state = if view.error > SETTLED {
        format!(
            "Building: {} period{} in, {} % from steady",
            view.periods,
            if view.periods != 1 { "s" } else { "" },
            sig(100.0 * view.error, 2)
        )
    } else {
        "Settled".into()
    };
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| view.macs[*b].total_cmp(&view.macs[*a])); // stable, as Python's sorted
    let others: Vec<String> = order[..2.min(n)]
        .iter()
        .map(|&r| format!("{} with mode {}", fixed(view.macs[r], 3), r + 1))
        .collect();
    let x = live.ods(PERIODS).expect("the view isn't empty");
    let ratio = x[live.reference].norm() / x.iter().map(|v| v.norm()).fold(0.0, f64::max);
    let mut text = format!(
        "{state}. At {} Hz, a force on mass {}: MAC {}. The reference, mass {}, moves {} % as much as the most",
        sig(f, 4),
        live.drive.mass + 1,
        others.join(" and "),
        live.reference + 1,
        sig(100.0 * ratio, 3)
    );
    if ratio < QUIET_REFERENCE {
        text += &format!(
            ": every ratio X<sub>j</sub>/X<sub>ref</sub> is up to {} times its sensor's motion, its noise with it.",
            sig(1.0 / ratio, 3)
        );
    } else {
        text += ".";
    }
    text
}

// ------------------------------------------------------------- the tabs

/// A Fisher information share in %, a tiny one as a power of ten.
fn share(information: f64) -> String {
    let pct = 100.0 * information;
    if pct >= 0.01 || pct == 0.0 {
        return format!("{} %", sig(pct, 3));
    }
    let exponent = pct.log10().floor();
    format!(
        "{} × 10<sup>{}</sup> %",
        sig(pct / 10f64.powf(exponent), 2),
        exponent as i64
    )
}

fn times(x: f64) -> String {
    if x.is_finite() {
        format!("×{}", sig(x, 3))
    } else {
        "∞".into()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModeLine {
    pub name: String,
    pub curve: Curve,
    pub role: String,
    pub sensors: Curve, // its value at each sensor
}

#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    pub head: Vec<String>,
    pub rows: Vec<Vec<Cell>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PlacementView {
    pub modes: Vec<ModeLine>,
    pub sensors: Vec<usize>, // masses, from 0
    pub n: usize,
    pub summary: String,
    pub steps: Table,
    pub steps_note: String,
    pub compare: Table,
    pub compare_note: String,
    pub auto_mac: Table,
}

fn plural(count: usize, many: &'static str) -> &'static str {
    if count > 1 { many } else { "" }
}

fn summary(p: &Plan) -> String {
    let (q, sensors, m) = (&p.quality, p.sensors(), p.targets);
    if sensors.is_empty() {
        return "No sensors: click a mass's sensor spot to put one there.".into();
    }
    let where_: Vec<String> = sensors.iter().map(|s| (s + 1).to_string()).collect();
    let mut text = format!("Sensors on mass{} {}. ", plural(sensors.len(), "es"), where_.join(", "));
    if p.raised {
        text += &format!("(EfI needs a sensor per target: {}.) ", sensors.len());
    }
    if q.singular() {
        return text
            + &format!(
                "<b>Too few, or in the wrong places, for {m} target{}</b>: Φ<sub>s</sub>ᵀΦ<sub>s</sub> is singular, and the \
                 modes can't be told apart.",
                plural(m, "s")
            );
    }
    let noise: Vec<String> = q.noise.iter().map(|x| times(*x)).collect();
    text + &format!(
        "Fisher information {} of every mass's; the modes' noise {}; auto-MAC's largest off-diagonal {}.",
        share(q.information),
        noise.join(", "),
        fixed(q.worst, 3)
    )
}

pub fn placement_view(p: &Plan) -> Result<PlacementView> {
    let (n, m) = (p.phi.len(), p.targets);
    let on = p.sensors();
    let modes = (0..m)
        .map(|r| {
            let col = column(&p.phi, r);
            let top = largest(col.iter().copied());
            let shape: Vec<f64> = col.iter().map(|v| v / top).collect();
            ModeLine {
                name: format!("mode {}, {} Hz", r + 1, sig(p.hz[r], 4)),
                curve: along(shape.iter().copied()),
                role: format!("mode.{}", r % COLORS),
                sensors: Curve::new(
                    on.iter().map(|&i| i as f64 + 1.0).collect(),
                    on.iter().map(|&i| shape[i]).collect(),
                ),
            }
        })
        .collect();
    // EfI's steps
    let weighted = p.method == Method::EfiDpr;
    let head: Vec<String> = std::iter::once("Step".to_string())
        .chain((0..n).map(|i| format!("m{}", i + 1)))
        .chain(std::iter::once("drops".to_string()))
        .collect();
    let (steps, steps_note) = if !p.placement.steps.is_empty() {
        let mut rows = Vec::new();
        for (k, step) in p.placement.steps.iter().enumerate() {
            let mut cells = vec![cell(""); n];
            for (c, v) in step.candidates.iter().zip(&step.score) {
                cells[*c] = if *c == step.dropped {
                    styled(sig(*v, 3), Some("force"), true)
                } else {
                    cell(sig(*v, 3))
                };
            }
            let mut row = vec![cell((k + 1).to_string())];
            row.extend(cells);
            row.push(cell(format!("m{}", step.dropped + 1)));
            rows.push(row);
        }
        let mut kept = vec![cell(""); n];
        for (c, v) in p.placement.sensors.iter().zip(&p.placement.final_score) {
            kept[*c] = styled(sig(*v, 3), None, true);
        }
        let mut row = vec![cell("kept")];
        row.extend(kept);
        row.push(cell(""));
        rows.push(row);
        let note = format!(
            "Each row: every candidate's E<sub>j</sub>{} (its share of the Fisher information), and the one dropped, \
             in red. The shares are worked out again after each drop: losing one candidate raises the others'.{}",
            if weighted { " × DPR<sub>j</sub>" } else { "" },
            if weighted {
                " (The DPR weights are in s/kg: compare along a row.)"
            } else {
                ""
            }
        );
        (Table { head, rows }, note)
    } else {
        let why = match p.method {
            Method::Even => "Evenly spaced sensors have no steps.",
            Method::Hand => "Sensors placed by hand have no steps.",
            _ => "Every mass has a sensor: nothing to drop.",
        };
        (
            Table { head, rows: vec![] },
            format!("{why} Pick effective independence to see it drop candidates one by one."),
        )
    };
    // this placement against the methods'
    let t: Vec<Vec<f64>> = p.phi.iter().map(|r| r[..m].to_vec()).collect();
    let hz = &p.hz[..m];
    let mut options: Vec<(&str, Placement)> = vec![("Here", p.placement.clone())];
    for (name, method) in [
        ("EfI", Method::Efi),
        ("EfI × DPR", Method::EfiDpr),
        ("Evenly", Method::Even),
    ] {
        options.push((name, place(&t, hz, method, p.keep, &[])?));
    }
    let scored: Vec<_> = options.iter().map(|(_, placed)| quality(&t, &placed.sensors)).collect();
    let mut rows2 = vec![
        std::iter::once(cell("Sensors"))
            .chain(options.iter().map(|(_, placed)| {
                let s: Vec<String> = placed.sensors.iter().map(|s| format!("m{}", s + 1)).collect();
                cell(if s.is_empty() { "none".into() } else { s.join(", ") })
            }))
            .collect::<Vec<_>>(),
        std::iter::once(cell("Fisher information"))
            .chain(scored.iter().map(|q| cell(share(q.information))))
            .collect(),
    ];
    for r in 0..m {
        rows2.push(
            std::iter::once(cell(format!("Mode {}'s noise", r + 1)))
                .chain(scored.iter().map(|q| cell(times(q.noise[r]))))
                .collect(),
        );
    }
    rows2.push(
        std::iter::once(cell("Worst auto-MAC"))
            .chain(scored.iter().map(|q| cell(fixed(q.worst, 3))))
            .collect(),
    );
    let compare = Table {
        head: std::iter::once(String::new())
            .chain(options.iter().map(|(name, _)| name.to_string()))
            .collect(),
        rows: rows2,
    };
    let compare_note = format!(
        "This placement (Here) beside effective independence, EfI weighted by the driving-point residue, and evenly \
         spaced sensors, each with {} sensors for {m} target{}. Noise: each mode's against what a sensor on every \
         mass would give (∞: the modes can't be told apart). Worst auto-MAC: the largest off-diagonal; near 1 is \
         spatial aliasing.",
        p.keep,
        plural(m, "s")
    );
    let am = &p.quality.auto_mac;
    let auto_mac = Table {
        head: std::iter::once(String::new())
            .chain((0..m).map(|s| format!("mode {}", s + 1)))
            .collect(),
        rows: if m > 1 {
            (0..m)
                .map(|r| {
                    std::iter::once(cell(format!("mode {}", r + 1)))
                        .chain((0..m).map(|s| {
                            let poor = r != s && am[r][s] > 0.5;
                            Cell::new(fixed(am[r][s], 3), poor.then_some("poor"))
                        }))
                        .collect()
                })
                .collect()
        } else {
            vec![]
        },
    };
    Ok(PlacementView {
        modes,
        sensors: on.to_vec(),
        n,
        summary: summary(p),
        steps,
        steps_note,
        compare,
        compare_note,
        auto_mac,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct PartsView {
    pub parts: Curve, // each mode's share of the ODS, against the ODS's largest (x: mode, from 1)
    pub note: String,
}

/// Every mass's steady response to a unit force on the driven mass, over the modes' band, its role (the heavy part:
/// the page draws it again only when the chain or the driven mass changes).
pub fn spectrum_curves(live: &LivePlanning, p: &Plan) -> Vec<(Curve, String)> {
    let freqs = spectrum_grid(&p.hz, GRID);
    let x = ods_spectrum(&live.system, live.drive.mass, &freqs);
    (0..live.n())
        .map(|i| {
            (
                Curve::new(freqs.clone(), x.iter().map(|row| row[i].norm().max(1e-300)).collect()),
                format!("mass.{}", i % COLORS),
            )
        })
        .collect()
}

/// The ODS built so far, per N, at the drive's frequency: a dot each mass, on its curve once it has settled.
pub fn spectrum_dots(live: &LivePlanning) -> Curve {
    match live.ods(PERIODS) {
        None => Curve::empty(),
        Some(x) => Curve::new(
            vec![live.drive.freq; live.n()],
            x.iter().map(|v| (v.norm() / live.drive.force).max(1e-300)).collect(),
        ),
    }
}

/// Each mode's share of the steady ODS at the drive, and the tab's note.
pub fn parts_view(live: &LivePlanning) -> Result<PartsView> {
    let (n, f, force) = (live.n(), live.drive.freq, live.drive.mass);
    let parts = ods_parts(&live.system, force, f)?;
    let top = ods(&live.system, force, f).iter().map(|v| v.norm()).fold(0.0, f64::max);
    let size: Vec<f64> = (0..n)
        .map(|r| {
            if top > 0.0 {
                parts.iter().map(|row| row[r].norm()).fold(0.0, f64::max) / top
            } else {
                0.0
            }
        })
        .collect();
    let lead = argmax(&size);
    let note = format!(
        "Above: every mass's steady response to a unit force on mass {} (a color per mass), the operating frequency \
         dashed, and the ODS built so far on it (the dots, which climb onto the curves as it settles). Below: each \
         mode's share of the ODS at {} Hz, φ<sub>r</sub>p<sub>r</sub>'s largest against the ODS's: mode {} leads with \
         {}. They add up (with their phases) to the ODS exactly.",
        force + 1,
        sig(f, 4),
        lead + 1,
        sig(size[lead], 3)
    );
    Ok(PartsView {
        parts: Curve::new((1..=n).map(|i| i as f64).collect(), size),
        note,
    })
}
