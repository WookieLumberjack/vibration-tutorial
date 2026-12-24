//! What the Virtual modal test page shows, `view_models/modal_test.py`: one function per panel, worked out from the
//! live run (`live_modal_test::LiveModalTest`) and the page's state (`modal_test_trials::ModalTestState`).
//!
//! - `info`: the modes, the sample rate and the lines across each mode's half-power width (C-15: four or more).
//! - `chain_view`: the drawn chain now (or scrubbed back): each mass's place, the force on the struck mass, the
//!   sensors.
//! - `free_body`: the forces on the struck mass now: its springs', its dampers', the hammer's or the shaker's, and
//!   friction's.
//! - `strip`: the force and the response shown over the last `STRIP_S` s, the changes marked.
//! - `block_view`: the block being filled (or the last one, once done), force and response, and the window.
//! - `frf_view`: the estimated FRF of the response shown against the exact one, its phase, and the coherence.
//! - `modes_view`: the modes extracted once the averages are in, against the exact ones (each one's MPC), how far
//!   the fit misses, and LSCF's stabilization diagram (`stabilization_view`); with `real`, each mode's constants
//!   fitted real on the same poles.
//! - `shape_view`: an identified mode's shape in the complex plane over the exact one's, its best-fit line, MPC
//!   and MPD.
//! - `readout`: what the test is doing: the blocks in, the one filling, a rejected blow.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/modal_test_views.rs` holds them to
//! `tests/golden/modal_test_views.json`.

use std::f64::consts::TAU;

use faer::c64;

use crate::free_body::{Arrow, ArrowScale, FreeBody, arrow, fsum};
use crate::identification::{
    Identification, IdentifiedMode, Method, ModeMatch, Stability, Stabilization, auto_select, band_mask, circle_fit,
    complexity, lscf, lsfd, mac_matrix, match_modes, mode_indicator, peak_picking, real_mode_lsfd,
};
use crate::live_modal_test::{Exciter, LiveModalTest};
use crate::measurement::{Estimator, Response, Window, to_receptance};
use crate::modal_test_trials::{ModalTestState, processing};
use crate::plot::Curve;
use crate::signals::FILTER_RATIO;
use crate::text::{fixed, fmt, number as sig};

/// C-15: lines across a mode's half-power width, at least.
pub const LINES: f64 = 4.0;
/// s of the run the strip shows.
pub const STRIP_S: f64 = 10.0;
/// s: the strip's scale fits the largest value over this long since the last change.
pub const TOP_S: f64 = 600.0;
/// The exact FRF's points across the band.
pub const TRUTH_POINTS: usize = 1200;
/// The themes' mode colors.
pub const MODE_COLORS: usize = 8;
/// N: a force under this, a ring long died away, reads 0 (not 7×10⁻⁴⁴ nN).
pub const FORCE_FLOOR: f64 = 1e-9;
pub const HEADERS: [&str; 9] = [
    "Mode",
    "fₙ exact",
    "fₙ found",
    "error",
    "ζ exact",
    "ζ found",
    "error",
    "MAC",
    "MPC",
];

/// NumPy's `linspace(a, b, n)`.
fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let step = (b - a) / (n - 1) as f64;
    (0..n)
        .map(|i| if i == n - 1 { b } else { a + i as f64 * step })
        .collect()
}

/// Python's `round` of a percentage, ties to even.
fn percent(share: f64) -> i64 {
    (100.0 * share).round_ties_even() as i64
}

fn plural(count: usize) -> &'static str {
    if count != 1 { "s" } else { "" }
}

// ------------------------------------------------------------- the panels

/// The lines across each mode's half-power width, the ones under `LINES` marked.
pub fn lines_text(live: &LiveModalTest) -> String {
    live.lines_across()
        .iter()
        .map(|&k| {
            let text = sig(k, 2);
            if k < LINES { format!("<b>{text}</b>") } else { text }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

pub fn info(live: &LiveModalTest) -> String {
    let modes = live
        .result
        .modes
        .iter()
        .map(|m| sig(m.fn_hz(), 3))
        .collect::<Vec<_>>()
        .join(", ")
        + " Hz";
    let (fs, block) = (live.fs, live.test.block as f64);
    let short: Vec<String> = live
        .lines_across()
        .iter()
        .enumerate()
        .filter(|(_, k)| **k < LINES)
        .map(|(i, _)| (i + 1).to_string())
        .collect();
    let warn = if short.is_empty() {
        String::new()
    } else {
        format!(
            " Under {LINES} on mode{} {}: its peak reads low and wide (a longer block, or a lighter-damped peak needs \
             more).",
            if short.len() > 1 { "s" } else { "" },
            short.join(", ")
        )
    };
    format!(
        "Modes at {modes}. Sampled at f<sub>s</sub> = {} (the filters' band {}), lines Δf = {} apart, a block {}: {} \
         lines across each mode's half-power width.{warn}",
        fmt(fs, "Hz"),
        fmt(fs / FILTER_RATIO, "Hz"),
        fmt(fs / block, "Hz"),
        fmt(block / fs, "s"),
        lines_text(live)
    )
}

/// The drawn chain now: each mass's displacement (m), the largest recent one (for the scale), the force (N) on the
/// mass it acts on and the scale it's drawn to, and the masses with an accelerometer.
#[derive(Clone, Debug, PartialEq)]
pub struct ChainDrawing {
    pub x: Vec<f64>,
    pub peak: f64,
    pub force: f64,
    pub target: usize,
    pub force_scale: f64,
    pub sensors: Vec<usize>,
}

/// The chain now, or as the record has it at time `at` (scrubbed back). `hold` (s): the force drawn is the largest
/// of the last `hold` s, so a blow shorter than a frame still shows.
pub fn chain_view(live: &LiveModalTest, at: Option<f64>, hold: f64) -> ChainDrawing {
    let n = live.n();
    let r = &live.record;
    let from = r.window_start(2.0);
    let peak = (from..r.len())
        .flat_map(|i| r.row(i)[2..2 + n].iter().map(|v| v.abs()).collect::<Vec<_>>())
        .fold(0.0, f64::max);
    let t = &live.test;
    let scale = if t.exciter == Exciter::Hammer {
        t.blow
    } else {
        3.0 * t.shaker
    };
    if let Some(at) = at
        && !r.is_empty()
    {
        let k = r.t.partition_point(|s| *s < at).min(r.len() - 1);
        let row = r.row(k);
        return ChainDrawing {
            x: row[2..2 + n].to_vec(),
            peak,
            force: row[0],
            target: t.at,
            force_scale: scale,
            sensors: live.sensors(),
        };
    }
    let mut force = live.force();
    if hold > 0.0 && !r.is_empty() {
        let from = r.window_start(hold);
        let mut best = from;
        for i in from..r.len() {
            if r.row(i)[0].abs() > r.row(best)[0].abs() {
                best = i;
            }
        }
        if r.row(best)[0].abs() > force.abs() {
            force = r.row(best)[0];
        }
    }
    ChainDrawing {
        x: live.z[..n].to_vec(),
        peak,
        force,
        target: t.at,
        force_scale: scale,
        sensors: live.sensors(),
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

/// The forces on the struck mass now: the spring and damper on each side, the hammer's or shaker's force and
/// friction's (what's left of m a); their net is m a.
pub fn free_body(live: &LiveModalTest, scale: Option<&mut ArrowScale>) -> FreeBody {
    let (s, i, n) = (&live.system, live.test.at, live.n());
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
    let drive = if live.test.exciter == Exciter::Hammer {
        "hammer"
    } else {
        "shaker"
    };
    arrows.push(floored(drive, "f", live.force(), "force", None));
    let ma = s.masses()[i] * live.accel[i];
    if live.nonlinear() {
        let rest = ma - fsum(arrows.iter().map(|a| a.value));
        arrows.push(floored("friction", "friction", rest, "energy.friction", None));
    }
    let net_value = if live.nonlinear() {
        ma
    } else {
        fsum(arrows.iter().map(|a| a.value))
    };
    let net = floored("net", "mẍ", net_value, "strong", None);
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
    FreeBody {
        arrows,
        net,
        scale: k,
        ..FreeBody::default()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StripView {
    pub force: Curve,
    pub response: Curve, // the response shown, m/s²
    pub span: (f64, f64),
    pub marks: Vec<f64>,
    pub label: String,
    pub force_top: f64,    // N: the largest force since the last change (the blow, at least)
    pub response_top: f64, // m/s²: the largest response since the last change, over the last `TOP_S` s
}

/// The response shown's column among the sensors.
fn column(live: &LiveModalTest, shown: i64) -> usize {
    let sensors = live.sensors();
    sensors
        .iter()
        .position(|&s| s as i64 == shown)
        .unwrap_or(sensors.len() - 1)
}

/// Column `j` of the record from row `from` on.
fn record_column(live: &LiveModalTest, j: usize, from: usize) -> Vec<f64> {
    live.record.column(j, from)
}

pub fn strip(live: &LiveModalTest, s: &ModalTestState) -> StripView {
    let n = live.n();
    let r = &live.record;
    let from = r.window_start(STRIP_S);
    let end = live.t.max(STRIP_S);
    let shown = live.sensors()[column(live, s.shown)];
    let since = live.edits.last().copied().unwrap_or(0.0).max(live.t - TOP_S);
    let lately = r.window_start(live.t - since);
    let test = &live.test;
    let floor = if test.exciter == Exciter::Hammer {
        test.blow
    } else {
        3.0 * test.shaker
    };
    let t = r.t[from..].to_vec();
    let top = |j: usize| {
        record_column(live, j, lately)
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max)
    };
    StripView {
        force: if t.is_empty() {
            Curve::empty()
        } else {
            Curve::new(t.clone(), record_column(live, 0, from))
        },
        response: if t.is_empty() {
            Curve::empty()
        } else {
            Curve::new(t, record_column(live, 2 + n + shown, from))
        },
        span: (end - STRIP_S, end),
        marks: live.edits.iter().copied().filter(|e| *e >= end - STRIP_S).collect(),
        label: format!("m{}'s acceleration", shown + 1),
        force_top: floor.max(if r.len() > lately { top(0) } else { 0.0 }),
        response_top: if r.len() > lately { top(2 + n + shown) } else { 0.0 },
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BlockView {
    pub force: Curve,
    pub response: Curve,
    pub window: Curve,    // the response's window, scaled to the response's peak
    pub span: (f64, f64), // the block's length (s)
    pub filled: f64,      // 0 … 1
    pub note: String,
}

/// The block being filled; once the averages are in, the last one, as analyzed (its noise and window).
pub fn block_view(live: &mut LiveModalTest, s: &ModalTestState) -> BlockView {
    let j = column(live, s.shown);
    let nb = live.test.block;
    let span = nb as f64 / live.fs;
    let t_all: Vec<f64> = (0..nb).map(|k| k as f64 / live.fs).collect();
    let e = if live.done() { live.estimate() } else { None };
    let (f, x, w, note) = match &e {
        Some(e) => (
            e.f.clone(),
            e.x.iter().map(|r| r[j]).collect::<Vec<_>>(),
            if e.response_window.is_empty() {
                vec![1.0; nb]
            } else {
                e.response_window.clone()
            },
            format!(
                "The last of the {} blocks, as analyzed: noise added, the window drawn dashed.",
                e.count
            ),
        ),
        None => {
            let rows = live.filling();
            let note = if live.test.exciter == Exciter::Hammer && rows.is_empty() {
                if !live.test.auto {
                    "Waiting for a blow: a block starts just before it.".to_string()
                } else {
                    "The next blow…".to_string()
                }
            } else if live.test.exciter == Exciter::Random && rows.is_empty() {
                "Waiting for the chain to settle before the first block.".to_string()
            } else {
                format!(
                    "Block {} of {}, {} % filled.",
                    live.blocks.len() + 1,
                    live.test.averages,
                    percent(live.filled())
                )
            };
            (
                rows.iter().map(|r| r[0]).collect(),
                rows.iter().map(|r| r[1 + j]).collect(),
                vec![1.0; nb],
                note,
            )
        }
    };
    let t = t_all[..f.len()].to_vec();
    let top = x.iter().map(|v| v.abs()).fold(0.0, f64::max);
    BlockView {
        force: if t.is_empty() {
            Curve::empty()
        } else {
            Curve::new(t.clone(), f)
        },
        response: if t.is_empty() { Curve::empty() } else { Curve::new(t, x) },
        window: if top > 0.0 && e.is_some() {
            Curve::new(t_all, w.iter().map(|v| top * v).collect())
        } else {
            Curve::empty()
        },
        span: (0.0, span),
        filled: live.filled(),
        note,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrfView {
    pub estimate: Curve, // |H|, m/s² per N
    pub exact: Curve,
    pub phase: Curve, // degrees
    pub exact_phase: Curve,
    pub coherence: Curve,
    pub fit: Curve,       // the extracted modes' FRF, |H|
    pub band: (f64, f64), // Hz
    pub modes: Vec<f64>,  // the exact natural frequencies (Hz)
    pub label: String,
    pub note: String,
}

fn band(live: &LiveModalTest) -> (f64, f64) {
    (0.0, live.fs / FILTER_RATIO)
}

pub fn frf_view(live: &mut LiveModalTest, s: &ModalTestState, modes: Option<&ModesView>) -> FrfView {
    let j = column(live, s.shown);
    let (lo, hi) = band(live);
    let f = linspace(hi / TRUTH_POINTS as f64, hi, TRUTH_POINTS);
    let truth: Vec<c64> = live.truth(&f).iter().map(|r| r[j]).collect();
    let shown = live.sensors()[j];
    let at = live.test.at;
    let label = format!(
        "A{},{}: m{}'s acceleration per newton at m{}",
        shown + 1,
        at + 1,
        shown + 1,
        at + 1
    );
    let natural: Vec<f64> = live.result.modes.iter().map(|m| m.fn_hz()).collect();
    let exact = Curve::new(f.clone(), truth.iter().map(|h| h.norm()).collect());
    let exact_phase = Curve::new(f, truth.iter().map(|h| h.arg().to_degrees()).collect());
    let Some(e) = live.estimate() else {
        return FrfView {
            estimate: Curve::empty(),
            exact,
            phase: Curve::empty(),
            exact_phase,
            coherence: Curve::empty(),
            fit: Curve::empty(),
            band: (lo, hi),
            modes: natural,
            label,
            note: "The estimate shows once the first block is in; the exact FRF is drawn dashed.".into(),
        };
    };
    let keep: Vec<usize> = (0..e.freqs.len())
        .filter(|&k| e.freqs[k] > 0.0 && e.freqs[k] <= hi)
        .collect();
    let lines: Vec<f64> = keep.iter().map(|&k| e.freqs[k]).collect();
    let h: Vec<c64> = keep.iter().map(|&k| e.h[k][j]).collect();
    let coherence: Vec<f64> = keep
        .iter()
        .map(|&k| {
            let g = e.coherence[k][j];
            if g.is_nan() { 0.0 } else { g }
        })
        .collect();
    let fit = match modes {
        Some(m) if !m.fit_freqs.is_empty() => Curve::new(m.fit_freqs.clone(), m.fit.iter().map(|r| r[j]).collect()),
        _ => Curve::empty(),
    };
    let estimator = if s.estimator == Estimator::H1 { "H1" } else { "H2" };
    let note = format!(
        "{estimator} from {} block{}{}; lines {} apart.",
        e.count,
        plural(e.count),
        if live.done() {
            String::new()
        } else {
            format!(" of {}", live.test.averages)
        },
        fmt(live.fs / live.test.block as f64, "Hz")
    );
    FrfView {
        estimate: Curve::new(lines.clone(), h.iter().map(|z| z.norm()).collect()),
        exact,
        phase: Curve::new(lines.clone(), h.iter().map(|z| z.arg().to_degrees()).collect()),
        exact_phase,
        coherence: Curve::new(lines, coherence),
        fit,
        band: (lo, hi),
        modes: natural,
        label,
        note,
    }
}

/// A table cell: its text and its color's role (None: the text's own).
pub type Cell = (String, Option<String>);

/// (text, role) by |value| against two thresholds.
fn graded(value: f64, good: f64, fair: f64, text: String) -> Cell {
    let v = value.abs();
    let role = if v <= good {
        "good"
    } else if v <= fair {
        "fair"
    } else {
        "poor"
    };
    (text, Some(role.into()))
}

/// A signed error in percent: "+0.12 %", "−3.4 %".
fn signed_percent(value: f64, decimals: usize) -> String {
    let text = fixed(value.abs(), decimals);
    let sign = if text == "0" {
        ""
    } else if value > 0.0 {
        "+"
    } else {
        "−"
    };
    format!("{sign}{text} %")
}

fn plain_cell(text: impl Into<String>) -> Cell {
    (text.into(), None)
}

/// A table row: each cell's text and its color's role, and the identified shape's MPC (1: a real mode).
fn row(m: &ModeMatch) -> Vec<Cell> {
    let mut cells: Vec<Cell> = vec![match m.mode {
        Some(mode) => (mode.to_string(), Some(format!("mode.{}", (mode - 1) % MODE_COLORS))),
        None => ("extra".into(), Some("muted".into())),
    }];
    let (fe, ze) = match m.exact {
        Some(e) => (Some(e.norm() / TAU), Some(-e.re / e.norm())),
        None => (None, None),
    };
    cells.push(plain_cell(fe.map_or("—".into(), |f| sig(f, 4))));
    let ze_text = ze.map_or("—".into(), |z| fixed(z, 4));
    let Some(found) = &m.identified else {
        cells.extend([
            ("missed".into(), Some("poor".into())),
            plain_cell(""),
            plain_cell(ze_text),
            plain_cell(""),
            plain_cell(""),
            plain_cell(""),
        ]);
        cells.push(plain_cell(""));
        return cells;
    };
    cells.push(plain_cell(sig(found.fn_hz(), 4)));
    match fe.filter(|f| *f != 0.0) {
        Some(fe) => {
            let df = 100.0 * (found.fn_hz() / fe - 1.0);
            cells.push(graded(df, 0.5, 2.0, signed_percent(df, 2)));
        }
        None => cells.push(plain_cell("")),
    }
    cells.push(plain_cell(ze_text));
    cells.push(plain_cell(fixed(found.zeta(), 4)));
    match ze.filter(|z| *z != 0.0) {
        Some(ze) => {
            let dz = 100.0 * (found.zeta() / ze - 1.0);
            cells.push(graded(dz, 5.0, 20.0, signed_percent(dz, 1)));
        }
        None => cells.push(plain_cell("")),
    }
    cells.push(if m.mode.is_some() {
        graded(1.0 - m.mac, 0.01, 0.1, fixed(m.mac, 3))
    } else {
        plain_cell("")
    });
    cells.push(plain_cell(fixed(complexity(&found.shape()).mpc, 2)));
    cells
}

/// One stability's poles in the diagram: its status, the (frequency, order) points, each one's (order, index).
pub type StabilityPoints = (Stability, Curve, Vec<(usize, usize)>);

/// LSCF's poles at every order: (frequency, order) points by their stability, each point's (order, index), the ones
/// used, the mode indicator scaled to the orders, the band and the top order.
#[derive(Clone, Debug, PartialEq)]
pub struct StabilizationView {
    pub points: Vec<StabilityPoints>,
    pub used: Curve,
    pub indicator: Curve,
    pub band: (f64, f64),
    pub top: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModesView {
    pub rows: Vec<Vec<Cell>>, // `HEADERS`' cells
    pub macs: Vec<Vec<f64>>,  // identified (rows) against exact (columns), at the sensors
    pub found: Vec<String>,   // the identified modes' labels (Hz)
    pub exact: Vec<String>,   // the exact modes' numbers
    pub stabilization: Option<StabilizationView>,
    pub fit: Vec<Vec<f64>>, // the fitted accelerance's magnitude: a row a frequency, a column a sensor
    pub fit_freqs: Vec<f64>,
    pub exact_hz: Vec<f64>,
    pub count: usize, // modes identified
    pub note: String,
    pub shapes: Vec<Vec<c64>>,       // identified, at the sensors
    pub exact_shapes: Vec<Vec<c64>>, // each one's match (NaN: none)
}

fn exact_hz(live: &LiveModalTest) -> Vec<f64> {
    live.result
        .modes
        .iter()
        .filter_map(|m| m.damped.as_ref())
        .map(|d| d.fn_hz())
        .collect()
}

fn empty_modes(live: &LiveModalTest, note: &str) -> ModesView {
    ModesView {
        rows: vec![],
        macs: vec![],
        found: vec![],
        exact: vec![],
        stabilization: None,
        fit: vec![],
        fit_freqs: vec![],
        exact_hz: exact_hz(live),
        count: 0,
        note: note.into(),
        shapes: vec![],
        exact_shapes: vec![],
    }
}

/// A stabilization diagram as plain data: the poles by their stability, the ones used, the indicator scaled to the
/// orders (shared with OMA's SSI).
pub fn stabilization_view(
    stab: &Stabilization,
    used: &[(usize, usize)],
    freqs: &[f64],
    indicator: &[f64],
) -> StabilizationView {
    let mut points = vec![];
    for status in [Stability::New, Stability::Frequency, Stability::Stable] {
        let (mut xs, mut ys, mut ids) = (vec![], vec![], vec![]);
        for ((order, poles), statuses) in stab.orders.iter().zip(&stab.poles).zip(&stab.status) {
            for (i, (pole, st)) in poles.iter().zip(statuses).enumerate() {
                if *st == status {
                    xs.push(pole.norm() / TAU);
                    ys.push(*order as f64);
                    ids.push((*order, i));
                }
            }
        }
        points.push((status, Curve::new(xs, ys), ids));
    }
    let top = stab.orders.iter().copied().max().unwrap_or(0);
    let ux = used.iter().map(|&(o, i)| stab.pole(o, i).norm() / TAU).collect();
    let uy = used.iter().map(|&(o, _)| o as f64).collect();
    let mut y: Vec<f64> = indicator.iter().map(|v| v.max(1e-300).log10()).collect();
    if !y.is_empty() {
        let lo = y.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let span = hi - lo;
        let span = if span > 0.0 { span } else { 1.0 };
        for v in &mut y {
            *v = (*v - lo) / span * top as f64;
        }
    }
    StabilizationView {
        points,
        used: Curve::new(ux, uy),
        indicator: Curve::new(freqs.to_vec(), y),
        band: stab.band,
        top,
    }
}

/// The poles to use: automatic, or the ones picked by hand ((order, Hz)) found again in a new diagram.
pub fn pick_poles(stab: &Stabilization, picked: Option<&[(usize, f64)]>) -> Vec<(usize, usize)> {
    let Some(picked) = picked else {
        return auto_select(stab);
    };
    let mut out = vec![];
    for &(order, f) in picked {
        let mut orders = stab.orders.clone();
        orders.sort_by_key(|o| o.abs_diff(order)); // stable, as Python's sorted
        for o in orders {
            let k = stab.orders.iter().position(|x| *x == o).expect("an order fitted");
            let fs: Vec<f64> = stab.poles[k].iter().map(|p| p.norm() / TAU).collect();
            if fs.is_empty() {
                continue;
            }
            let mut best = 0;
            for (i, v) in fs.iter().enumerate() {
                if (v - f).abs() < (fs[best] - f).abs() {
                    best = i;
                }
            }
            if (fs[best] - f).abs() <= 0.02 * f {
                out.push((o, best));
                break;
            }
        }
    }
    out
}

/// The Frobenius norm of a matrix of complex rows.
fn norm(rows: &[Vec<c64>]) -> f64 {
    rows.iter().flatten().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

/// The modes extracted once the averages are in (`picked`: LSCF's poles picked by hand, (order, Hz); None: picked
/// automatically).
pub fn modes_view(live: &mut LiveModalTest, s: &ModalTestState, picked: Option<&[(usize, f64)]>) -> ModesView {
    let e = match live.estimate() {
        Some(e) if live.done() => e,
        _ => return empty_modes(live, "The modes are extracted once the averages are in."),
    };
    let band = band(live);
    let h = to_receptance(&e.freqs, &e.h, Response::Acceleration); // the methods fit receptance
    let mask = band_mask(&e.freqs, band);
    let inside: Vec<usize> = (0..mask.len()).filter(|&k| mask[k]).collect();
    if !inside
        .iter()
        .all(|&k| h[k].iter().all(|z| z.re.is_finite() && z.im.is_finite()))
    {
        return empty_modes(
            live,
            "No FRF to fit: the force measured nothing at some lines in the band.",
        );
    }
    let n_modes = live.result.modes.len();
    let mut stab: Option<Stabilization> = None;
    let mut poles: Vec<(usize, usize)> = vec![];
    let mut ident = match s.method {
        Method::Peak => peak_picking(&e.freqs, &h, band, n_modes),
        Method::Circle => circle_fit(&e.freqs, &h, band, n_modes),
        Method::Lscf => {
            let st = lscf(&e.freqs, &h, band, s.order, true);
            poles = pick_poles(&st, picked);
            let chosen: Vec<c64> = poles.iter().map(|&(o, i)| st.pole(o, i)).collect();
            stab = Some(st);
            lsfd(&e.freqs, &h, band, &chosen, true)
        }
    };
    let f_band: Vec<f64> = inside.iter().map(|&k| e.freqs[k]).collect();
    let h_band: Vec<Vec<c64>> = inside.iter().map(|&k| h[k].clone()).collect();
    let sensors = live.sensors();
    let fitted_band = if s.real && !ident.modes.is_empty() {
        // the same poles, each mode's constants held real: proportional damping's model
        let modal_poles: Vec<c64> = ident.modes.iter().map(|m| m.pole).collect();
        let (real_modes, fitted) = real_mode_lsfd(&f_band, &h_band, &modal_poles);
        let zero = vec![c64::new(0.0, 0.0); h[0].len()];
        ident = Identification {
            method: ident.method,
            modes: real_modes,
            upper: zero.clone(),
            lower: zero,
            notes: ident.notes.clone(),
        };
        fitted
    } else if !ident.modes.is_empty() {
        ident.synthesize(&f_band)
    } else {
        vec![vec![c64::new(0.0, 0.0); h[0].len()]; f_band.len()]
    };
    let miss = if ident.modes.is_empty() {
        f64::NAN
    } else {
        let diff: Vec<Vec<c64>> = fitted_band
            .iter()
            .zip(&h_band)
            .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x - y).collect())
            .collect();
        norm(&diff) / norm(&h_band)
    };
    let mut notes = ident.notes.clone();
    notes.push("Fitted to the receptance: the measured accelerance divided by −ω².".into());
    if !ident.modes.is_empty() {
        let kind = if s.real {
            "real modes (each one's constants real)"
        } else {
            "complex modes"
        };
        notes.push(format!(
            "With {kind}, the fit misses the measured FRF by {} % across the band.",
            sig(100.0 * miss, 2)
        ));
    }
    let mut reported = ident.clone();
    if s.window == Some(Window::ForceExponential) && s.exp_end < 100.0 {
        let sigma = 1.0 / processing(s).exp_tau(&live.settings());
        if s.correct {
            reported = ident.shifted(sigma);
            notes.push(format!(
                "Poles moved {} 1/s to the right to take the exponential window's damping off.",
                sig(sigma, 3)
            ));
        } else {
            notes.push("<b>Not corrected</b> for the exponential window: every ζ includes its extra damping.".into());
        }
    }
    let mut modes = reported.modes.clone();
    modes.sort_by(|a, b| a.fn_hz().total_cmp(&b.fn_hz())); // stable, as Python's sorted
    let rows = match_modes(&modes, &live.result, band.1, Some(&sensors));
    let found = rows
        .iter()
        .filter(|r| r.mode.is_some() && r.identified.is_some())
        .count();
    let head = format!(
        "<b>{}</b>: {} mode{} identified, {found} matched.",
        s.method.name(),
        modes.len(),
        plural(modes.len())
    );
    let (g, fit_h) = if s.real {
        // no residual terms beyond the band's lines to draw it between: on the lines
        (f_band.clone(), fitted_band)
    } else {
        let g = linspace(band.1 / TRUTH_POINTS as f64, band.1, TRUTH_POINTS);
        let fit_h = if ident.modes.is_empty() {
            vec![vec![c64::new(0.0, 0.0); sensors.len()]; g.len()]
        } else {
            ident.synthesize(&g)
        };
        (g, fit_h)
    };
    let fit: Vec<Vec<f64>> = if ident.modes.is_empty() {
        vec![]
    } else {
        g.iter()
            .zip(&fit_h)
            .map(|(f, r)| {
                let w = TAU * f;
                r.iter().map(|z| (z * -(w * w)).norm()).collect()
            })
            .collect()
    };
    let (shapes, exact_shapes) = shapes_of(&modes, &rows, live, &sensors);
    let stabilization = stab.as_ref().map(|st| {
        let masked: Vec<Vec<c64>> = h_band.clone();
        stabilization_view(st, &poles, &f_band, &mode_indicator(&masked))
    });
    ModesView {
        rows: rows.iter().map(row).collect(),
        macs: mac_matrix(&modes, &live.result, Some(&sensors)),
        found: modes.iter().map(|m| format!("{} Hz", sig(m.fn_hz(), 3))).collect(),
        exact: live
            .result
            .modes
            .iter()
            .filter(|m| m.damped.is_some())
            .map(|m| m.index.to_string())
            .collect(),
        stabilization,
        fit,
        fit_freqs: if ident.modes.is_empty() { vec![] } else { g },
        exact_hz: exact_hz(live),
        count: modes.len(),
        note: format!("{head}<br>{}", notes.join("<br>")),
        shapes,
        exact_shapes,
    }
}

/// Each identified shape (its largest entry 1), and its matched exact shape at the sensors turned to it by the
/// complex factor that brings it closest (a row of NaN: no match).
fn shapes_of(
    modes: &[IdentifiedMode],
    rows: &[ModeMatch],
    live: &LiveModalTest,
    sensors: &[usize],
) -> (Vec<Vec<c64>>, Vec<Vec<c64>>) {
    let found: Vec<Vec<c64>> = modes
        .iter()
        .map(|m| {
            let psi = m.shape();
            let mut top = 0;
            for (i, z) in psi.iter().enumerate() {
                if z.norm() > psi[top].norm() {
                    top = i;
                }
            }
            match psi.get(top).copied() {
                Some(t) if t != c64::new(0.0, 0.0) => psi.iter().map(|z| z / t).collect(),
                _ => psi,
            }
        })
        .collect();
    let nan = c64::new(f64::NAN, f64::NAN);
    let matched = modes
        .iter()
        .zip(&found)
        .map(|(m, psi)| {
            let index = rows
                .iter()
                .find(|r| r.mode.is_some() && r.identified.as_ref() == Some(m))
                .and_then(|r| r.mode);
            let Some(index) = index else {
                return vec![nan; psi.len()];
            };
            let damped = live
                .result
                .modes
                .iter()
                .find(|x| x.index == index)
                .and_then(|x| x.damped.as_ref())
                .expect("a matched mode's shape");
            let e: Vec<c64> = sensors.iter().map(|&i| damped.shape[i]).collect();
            let ee: c64 = e.iter().map(|z| z.conj() * z).sum();
            let scale = if ee != c64::new(0.0, 0.0) {
                e.iter().zip(psi).map(|(a, b)| a.conj() * b).sum::<c64>() / ee
            } else {
                c64::new(0.0, 0.0)
            };
            e.iter().map(|z| scale * z).collect()
        })
        .collect();
    (found, matched)
}

/// A mode's shape in the complex plane: each sensor's entry, the matched exact entries, the best-fit line through
/// the origin, and the title with its MPC and MPD.
#[derive(Clone, Debug, PartialEq)]
pub struct ShapeView {
    pub found: Curve,
    pub exact: Curve,
    pub line: Curve,
    pub title: String,
}

/// Identified mode `index`'s shape (1 the lowest; clipped to those found).
pub fn shape_view(view: &ModesView, index: usize) -> ShapeView {
    if view.count == 0 {
        return ShapeView {
            found: Curve::empty(),
            exact: Curve::empty(),
            line: Curve::empty(),
            title: "No modes yet".into(),
        };
    }
    let r = index.clamp(1, view.count) - 1;
    let psi = &view.shapes[r];
    let c = complexity(psi);
    let exact: Vec<&c64> = view.exact_shapes[r].iter().filter(|z| z.re.is_finite()).collect();
    ShapeView {
        found: Curve::new(psi.iter().map(|z| z.re).collect(), psi.iter().map(|z| z.im).collect()),
        exact: Curve::new(
            exact.iter().map(|z| z.re).collect(),
            exact.iter().map(|z| z.im).collect(),
        ),
        line: Curve::new(
            vec![-1.1 * c.angle.cos(), 1.1 * c.angle.cos()],
            vec![-1.1 * c.angle.sin(), 1.1 * c.angle.sin()],
        ),
        title: format!("{}: MPC {}, MPD {}°", view.found[r], fixed(c.mpc, 2), fixed(c.mpd, 1)),
    }
}

pub fn readout(live: &LiveModalTest) -> String {
    let t = &live.test;
    let mut text = if live.done() {
        format!(
            "All {} blocks in: the estimate is done. Measure again, or change the test.",
            t.averages
        )
    } else {
        let mut text = format!("{} of {} blocks in", live.blocks.len(), t.averages);
        if live.filled() > 0.0 {
            text += &format!(", the next {} % filled", percent(live.filled()));
        }
        text + "."
    };
    if live.rejected > 0 {
        text += &format!(
            " {} block{} rejected: a second blow inside it.",
            live.rejected,
            if live.rejected > 1 { "s" } else { "" }
        );
    }
    text
}
