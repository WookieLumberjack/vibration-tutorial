//! What Operational modal analysis's page shows, `view_models/oma.py`'s panels: a pure function a panel, from the
//! live run (`live_oma::LiveOma`).
//!
//! - `info`: the modes, the sample rate, the lines and the lines across each mode's half-power width.
//! - `chain_view`, `free_body`: the chain now (the ambient force on the picked mass, the sensors) and the forces on
//!   the picked mass (its springs', its dampers', the ambient force, never measured, and the machine's).
//! - `strip`: each accelerometer's signal over the last `STRIP_S` s, the changes marked.
//! - `analyze`: FDD and EFDD on the blocks in so far (`Analysis`): s₁'s peaks (or those picked by hand), each one's
//!   bell, damping and kurtosis, the harmonics crossed out. `ssi_fit`: SSI-cov on the record so far (`SsiFit`).
//! - `spectrum_view`, `modes_view`, `efdd_view`, `ssi_view`, `readout`: the tabs and what the record is doing.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/oma_views.rs` holds them to
//! `tests/golden/oma_views.json`, the Python's panels on its live runs with NumPy's draws replayed.

use std::f64::consts::TAU;

use crate::free_body::{Arrow, ArrowScale, FreeBody, arrow, fsum};
use crate::identification::{IdentifiedMode, ModeMatch, auto_select, match_modes};
use crate::live_oma::LiveOma;
use crate::modal_test_views::{ChainDrawing, FORCE_FLOOR, LINES, StabilizationView, pick_poles, stabilization_view};
use crate::oma::{
    Fdd, FddMode, MAC_MIN, SsiStabilization, fdd, harmonic_flags, harmonics, identify, kurtosis, pick_peaks, ssi_cov,
    ssi_modes,
};
use crate::oma_trials::band;
use crate::plot::Curve;
use crate::text::{fixed, fmt, number as sig};

pub const STRIP_S: f64 = 20.0; // s of the run the strip shows
pub const TOP_S: f64 = 600.0; // s: the strip's scale fits the largest value over this long since the last change
pub const MODE_COLORS: usize = 8; // the themes' mode colors
pub const HEADERS: [&str; 7] = ["Mode", "fₙ exact", "ζ exact", "EFDD fₙ", "EFDD ζ", "SSI fₙ", "SSI ζ"];

/// A table cell: its text, its color's role (None: the text's), its tip.
pub type Cell = (String, Option<String>, String);

fn cell(text: &str, role: Option<&str>, tip: &str) -> Cell {
    (text.into(), role.map(Into::into), tip.into())
}

fn blank() -> Cell {
    cell("", None, "")
}

/// The lines across each mode's half-power width, the ones under `LINES` marked.
pub fn lines_text(live: &LiveOma) -> String {
    live.lines_across()
        .iter()
        .map(|&k| {
            let text = sig(k, 2);
            if k < LINES { format!("<b>{text}</b>") } else { text }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

pub fn info(live: &LiveOma) -> String {
    let modes = live
        .result
        .modes
        .iter()
        .map(|m| sig(m.fn_hz(), 3))
        .collect::<Vec<_>>()
        .join(", ")
        + " Hz";
    let (fs, block) = (live.fs, live.processing.block);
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
            " Under {} on mode{} {}: its bell is too few lines to fit a decay (a longer block).",
            sig(LINES, 6),
            if short.len() > 1 { "s" } else { "" },
            short.join(", ")
        )
    };
    format!(
        "Modes at {modes}. Sampled at f<sub>s</sub> = {}, lines Δf = {} apart: {} lines across each mode's \
         half-power width.{warn} The record holds {} half-overlapping blocks.",
        fmt(fs, "Hz"),
        fmt(fs / block as f64, "Hz"),
        lines_text(live),
        live.blocks_wanted()
    )
}

/// The machine's force on m1 now (N).
fn machine(live: &LiveOma) -> f64 {
    let a = &live.ambient;
    if a.machine_hz > 0.0 {
        a.machine_force * (TAU * a.machine_hz * live.t).sin()
    } else {
        0.0
    }
}

/// The drawn chain now, or as the record has it at time `at` (scrubbed back): the force drawn is the one on the
/// picked mass (`element`), random and machine together.
pub fn chain_view(live: &LiveOma, element: usize, at: Option<f64>) -> ChainDrawing {
    let n = live.n();
    let i = element.min(n - 1);
    let r = &live.record;
    let from = r.window_start(2.0);
    let peak = (from..r.len())
        .flat_map(|k| r.row(k)[n..2 * n].iter().map(|v| v.abs()).collect::<Vec<_>>())
        .fold(0.0, f64::max);
    let a = &live.ambient;
    let scale = 3.0 * a.level + if a.machine_hz > 0.0 { a.machine_force } else { 0.0 };
    if let Some(at) = at
        && !r.is_empty()
    {
        let k = r.t.partition_point(|s| *s < at).min(r.len() - 1);
        let row = r.row(k);
        return ChainDrawing {
            x: row[n..2 * n].to_vec(),
            peak,
            force: row[i],
            target: i,
            force_scale: scale,
            sensors: live.sensors(),
        };
    }
    ChainDrawing {
        x: live.z[..n].to_vec(),
        peak,
        force: live.forces[i],
        target: i,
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

/// The forces on the picked mass now: the spring and damper on each side, the ambient force (nobody measures it)
/// and, on m1, the machine's; their net is m a.
pub fn free_body(live: &LiveOma, element: usize, scale: Option<&mut ArrowScale>) -> FreeBody {
    let (s, n) = (&live.system, live.n());
    let i = element.min(n - 1);
    let (x, v) = (&live.z[..n], &live.z[n..2 * n]);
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
    let drive = if i == 0 { machine(live) } else { 0.0 };
    arrows.push(floored(
        "ambient",
        "f, not measured",
        live.forces[i] - drive,
        "force",
        Some("f"),
    ));
    if i == 0 && live.ambient.machine_hz > 0.0 {
        arrows.push(floored("machine", "F sin Ωt", drive, "energy.added", Some("F")));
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
    FreeBody {
        arrows,
        net,
        scale: k,
        ..FreeBody::default()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StripView {
    pub signals: Vec<(Curve, String)>, // each accelerometer's (m/s²) and its color's role
    pub span: (f64, f64),
    pub marks: Vec<f64>,
    pub top: f64,                 // m/s²: the largest since the last change, over the last `TOP_S` s
    pub record_from: Option<f64>, // s: where the record starts, if it shows
}

pub fn strip(live: &LiveOma) -> StripView {
    let n = live.n();
    let r = &live.record;
    let from = r.window_start(STRIP_S);
    let end = live.t.max(STRIP_S);
    let since = live.edits.last().copied().unwrap_or(0.0).max(live.t - TOP_S);
    let lately = r.window_start(live.t - since);
    let sensors = live.sensors();
    let t = r.t[from..].to_vec();
    let signals = sensors
        .iter()
        .map(|&i| {
            let curve = if t.is_empty() {
                Curve::empty()
            } else {
                Curve::new(t.clone(), r.column(2 * n + i, from))
            };
            (curve, format!("mass.{}", i % MODE_COLORS))
        })
        .collect();
    let top = if r.len() > lately {
        sensors
            .iter()
            .flat_map(|&i| r.column(2 * n + i, lately))
            .map(f64::abs)
            .fold(0.0, f64::max)
    } else {
        0.0
    };
    let settling = live.settling();
    let start = (settling > 0.0).then_some(live.t + settling);
    StripView {
        signals,
        span: (end - STRIP_S, end),
        marks: live.edits.iter().copied().filter(|e| *e >= end - STRIP_S).collect(),
        top,
        record_from: start.filter(|s| *s <= end),
    }
}

// ------------------------------------------------------------- the analysis
/// FDD and EFDD on the blocks in: s₁'s peaks, each one's bell and fit, its kurtosis and whether it's a harmonic.
#[derive(Clone, Debug, PartialEq)]
pub struct Analysis {
    pub blocks: usize,
    pub fdd: Option<Fdd>,
    pub modes: Vec<FddMode>,
    pub kurt: Vec<f64>,
    pub harmonic: Vec<bool>,
}

impl Analysis {
    /// The peaks that are modes (the harmonics left out), as identified modes.
    pub fn found(&self) -> Vec<IdentifiedMode> {
        self.modes
            .iter()
            .zip(&self.harmonic)
            .filter(|(_, h)| !**h)
            .map(|(m, _)| m.identified())
            .collect()
    }
}

/// FDD and EFDD on the blocks in so far: s₁'s most prominent peaks (one a mass, and one for a machine), or the ones
/// picked by hand (`peaks`, Hz).
pub fn analyze(live: &mut LiveOma, peaks: Option<&[f64]>) -> Analysis {
    let Some(spectra) = live.spectra() else {
        return Analysis {
            blocks: 0,
            fdd: None,
            modes: vec![],
            kurt: vec![],
            harmonic: vec![],
        };
    };
    let f = fdd(&spectra);
    let lines = match peaks {
        None => pick_peaks(&f, band(live), live.n() + usize::from(live.ambient.machine_hz > 0.0)),
        Some(peaks) => {
            let mut lines: Vec<usize> = peaks
                .iter()
                .map(|p| {
                    (0..f.freqs.len())
                        .min_by(|a, b| (f.freqs[*a] - p).abs().total_cmp(&(f.freqs[*b] - p).abs()))
                        .expect("lines")
                })
                .collect();
            lines.sort();
            lines.dedup();
            lines
        }
    };
    let modes = identify(&f, &lines, MAC_MIN);
    let kurt = if modes.is_empty() {
        vec![]
    } else {
        harmonic_flags(&live.measured(), live.fs, &f, &modes)
    };
    let zetas: Vec<f64> = modes.iter().map(|m| m.zeta).collect();
    let harmonic = harmonics(&zetas, &kurt);
    Analysis {
        blocks: spectra.blocks,
        fdd: Some(f),
        modes,
        kurt,
        harmonic,
    }
}

/// SSI-cov on the record's first `samples`: its stabilization diagram, the poles used, their modes, each one's
/// kurtosis and whether it's a harmonic.
#[derive(Clone, Debug, PartialEq)]
pub struct SsiFit {
    pub samples: usize,
    pub stab: SsiStabilization,
    pub poles: Vec<(usize, usize)>,
    pub modes: Vec<IdentifiedMode>,
    pub kurt: Vec<f64>,
    pub harmonic: Vec<bool>,
}

impl SsiFit {
    pub fn found(&self) -> Vec<IdentifiedMode> {
        self.modes
            .iter()
            .zip(&self.harmonic)
            .filter(|(_, h)| !**h)
            .map(|(m, _)| m.clone())
            .collect()
    }
}

/// SSI's block rows (two periods of the slowest mode) and highest order (15 a mass, at most 120).
pub fn ssi_settings(live: &LiveOma) -> (usize, usize) {
    let slow = live
        .result
        .modes
        .iter()
        .map(|m| m.fn_hz())
        .fold(f64::INFINITY, f64::min);
    let slow = if slow.is_finite() { slow } else { 1.0 };
    let rows = ((2.0 * live.fs / slow).round_ties_even() as usize).clamp(4, 100);
    (rows, (15 * live.n()).min(120))
}

/// SSI-cov on the record so far (`picked`: poles picked by hand, (order, Hz); None: automatically); None while the
/// record is too short to fit.
pub fn ssi_fit(live: &LiveOma, picked: Option<&[(usize, f64)]>) -> Option<SsiFit> {
    let y = live.measured();
    let (rows, order) = ssi_settings(live);
    if y.len() < 20 * rows {
        return None;
    }
    let stab = ssi_cov(&y, live.fs, rows, order, band(live));
    let poles = match picked {
        Some(_) => pick_poles(&stab.stab, picked),
        None => auto_select(&stab.stab),
    };
    let modes = ssi_modes(&stab, &poles);
    let kurt: Vec<f64> = modes
        .iter()
        .map(|m| kurtosis(&y, live.fs, &m.shape(), m.fn_hz(), 2.0 * m.zeta() * m.fn_hz()))
        .collect();
    let zetas: Vec<f64> = modes.iter().map(|m| m.zeta()).collect();
    let harmonic = harmonics(&zetas, &kurt);
    Some(SsiFit {
        samples: y.len(),
        stab,
        poles,
        modes,
        kurt,
        harmonic,
    })
}

// ------------------------------------------------------------- the tabs
#[derive(Clone, Debug, PartialEq)]
pub struct SpectrumView {
    pub first: Curve,                       // s₁
    pub rest: Vec<Curve>,                   // s₂, s₃, …
    pub bells: Vec<(Curve, String)>,        // each mode's bell (s₁ over its lines) and its color's role
    pub peaks: Vec<(f64, f64, String)>,     // each mode's peak (Hz, s₁) and role
    pub harmonics: Vec<(f64, f64, String)>, // each harmonic's peak (Hz, s₁) and its label
    pub exact: Vec<f64>,                    // Hz
    pub band: (f64, f64),
    pub floor: f64, // the plot's bottom (the bells are filled down to it)
    pub top: f64,
    pub note: String,
}

pub fn spectrum_view(live: &LiveOma, a: &Analysis) -> SpectrumView {
    let (lo, hi) = band(live);
    let exact: Vec<f64> = live
        .result
        .modes
        .iter()
        .map(|m| m.fn_hz())
        .filter(|f| *f <= hi)
        .collect();
    let Some(d) = &a.fdd else {
        let settling = live.settling();
        let wait = if settling > 0.0 {
            format!(
                "The chain is settling from rest: the record starts in {} s.",
                sig(settling, 2)
            )
        } else {
            let share = (live.y.len() as f64 / live.processing.block as f64).min(1.0);
            format!("The first block is {} % filled.", (100.0 * share).round_ties_even())
        };
        return SpectrumView {
            first: Curve::empty(),
            rest: vec![],
            bells: vec![],
            peaks: vec![],
            harmonics: vec![],
            exact,
            band: (lo, hi),
            floor: 1e-12,
            top: 1.0,
            note: wait,
        };
    };
    let keep: Vec<bool> = d.freqs.iter().map(|f| *f > 0.0 && *f <= hi).collect();
    let kept: Vec<usize> = (0..d.freqs.len()).filter(|&k| keep[k]).collect();
    let top_s1 = kept.iter().map(|&k| d.s[k][0]).fold(f64::NEG_INFINITY, f64::max);
    let floor = (top_s1 * 1e-8).max(1e-300);
    let f: Vec<f64> = kept.iter().map(|&k| d.freqs[k]).collect();
    let channels = d.s.first().map_or(0, Vec::len);
    let column = |i: usize| Curve::new(f.clone(), kept.iter().map(|&k| d.s[k][i].max(floor)).collect());
    let first = column(0);
    let rest = (1..channels).map(column).collect();
    let (mut bells, mut peaks, mut marks) = (vec![], vec![], vec![]);
    let mut k = 0;
    for ((m, h), kurt) in a.modes.iter().zip(&a.harmonic).zip(&a.kurt) {
        let at = (d.freqs[m.line], d.s[m.line][0]);
        if *h {
            marks.push((at.0, at.1, format!("harmonic (kurtosis {})", sig(*kurt, 2))));
            continue;
        }
        let lines: Vec<usize> = (0..d.freqs.len()).filter(|&l| m.bell[l] && keep[l]).collect();
        let role = format!("mode.{}", k % MODE_COLORS);
        bells.push((
            Curve::new(
                lines.iter().map(|&l| d.freqs[l]).collect(),
                lines.iter().map(|&l| d.s[l][0].max(floor)).collect(),
            ),
            role.clone(),
        ));
        peaks.push((at.0, at.1, role));
        k += 1;
    }
    let blocks = live.blocks_wanted();
    let note = format!(
        "{} of {blocks} blocks averaged{}; lines {} apart. Click near a peak to add or drop it.",
        a.blocks,
        if a.blocks < blocks { "" } else { ": the record is in" },
        fmt(live.fs / live.processing.block as f64, "Hz")
    );
    SpectrumView {
        first,
        rest,
        bells,
        peaks,
        harmonics: marks,
        exact,
        band: (lo, hi),
        floor,
        top: top_s1 * 3.0,
        note,
    }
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

fn found_cells(r: Option<&ModeMatch>, fe: f64, ze: f64) -> (Cell, Cell) {
    let Some((r, m)) = r.and_then(|r| r.identified.as_ref().map(|m| (r, m))) else {
        return (
            cell("missed", Some("poor"), "No peak or pole matched this mode"),
            blank(),
        );
    };
    let df = 100.0 * (m.fn_hz() / fe - 1.0);
    let dz = if ze != 0.0 {
        100.0 * (m.zeta() / ze - 1.0)
    } else {
        f64::NAN
    };
    let tip = format!("fₙ {} %, ζ {} %, MAC {}", sig(df, 2), sig(dz, 2), fixed(r.mac, 3));
    let f_cell = cell(&sig(m.fn_hz(), 4), Some(graded(df, 0.5, 2.0)), &tip);
    if !m.zeta().is_finite() {
        return (
            f_cell,
            cell("no fit", Some("poor"), "The bell too narrow to fit a decay"),
        );
    }
    (
        f_cell,
        cell(&(fixed(100.0 * m.zeta(), 2) + " %"), Some(graded(dz, 10.0, 30.0)), &tip),
    )
}

/// A row for a peak or pole that isn't a mode (a harmonic, an extra), in its method's columns.
fn aside(method: &str, label: &str, role: &str, tip: &str, f: &str, zeta: &str) -> Vec<Cell> {
    let found = [cell(f, Some(role), tip), cell(zeta, Some(role), tip)];
    let mut row = vec![cell(label, Some(role), tip), blank(), blank()];
    if method == "EFDD" {
        row.extend(found.clone());
    } else {
        row.extend([blank(), blank()]);
    }
    if method == "SSI" {
        row.extend(found);
    } else {
        row.extend([blank(), blank()]);
    }
    row
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModesView {
    pub rows: Vec<Vec<Cell>>, // `HEADERS`' cells
    pub note: String,
    pub count: usize, // EFDD's modes, for the mode box
}

/// Each exact mode in the band against EFDD's and SSI's (the harmonics left out, and listed after).
pub fn modes_view(live: &LiveOma, a: &Analysis, ssi: Option<&SsiFit>) -> ModesView {
    let hi = band(live).1;
    let sensors = live.sensors();
    let efdd_rows = match_modes(&a.found(), &live.result, hi, Some(&sensors));
    let ssi_rows = ssi.map_or(vec![], |s| match_modes(&s.found(), &live.result, hi, Some(&sensors)));
    let by = |rows: &[ModeMatch], index: usize| rows.iter().find(|r| r.mode == Some(index)).cloned();
    let mut rows: Vec<Vec<Cell>> = vec![];
    for m in &live.result.modes {
        if m.fn_hz() > hi {
            continue;
        }
        let (fe, ze) = (m.fn_hz(), m.zeta_modal);
        let mut cells = vec![
            cell(
                &m.index.to_string(),
                Some(&format!("mode.{}", (m.index - 1) % MODE_COLORS)),
                "",
            ),
            cell(&sig(fe, 4), None, "The exact natural frequency (Hz)"),
            cell(&(fixed(100.0 * ze, 2) + " %"), None, "The exact damping ratio"),
        ];
        let (f, z) = if a.blocks > 0 {
            found_cells(by(&efdd_rows, m.index).as_ref(), fe, ze)
        } else {
            // before any block is averaged: not fitted yet, not missed (#950 A11)
            (
                cell(
                    "–",
                    None,
                    "Not fitted yet: the modes are found once blocks are averaged",
                ),
                blank(),
            )
        };
        cells.extend([f, z]);
        if ssi.is_some() {
            let (f, z) = found_cells(by(&ssi_rows, m.index).as_ref(), fe, ze);
            cells.extend([f, z]);
        } else {
            cells.extend([blank(), blank()]);
        }
        rows.push(cells);
    }
    let efdd_modes: Vec<IdentifiedMode> = a.modes.iter().map(FddMode::identified).collect();
    let empty = (vec![], vec![], vec![]);
    let (ssi_modes_, ssi_flags, ssi_kurt) =
        ssi.map_or(empty, |s| (s.modes.clone(), s.harmonic.clone(), s.kurt.clone()));
    for (name, modes, flags, kurt) in [
        ("EFDD", &efdd_modes, &a.harmonic, &a.kurt),
        ("SSI", &ssi_modes_, &ssi_flags, &ssi_kurt),
    ] {
        for ((p, h), k) in modes.iter().zip(flags).zip(kurt) {
            if *h {
                let tip = format!(
                    "{name}'s peak at {} Hz: kurtosis {} (a sine's 1.5, a mode's 3)",
                    sig(p.fn_hz(), 4),
                    sig(*k, 2)
                );
                rows.push(aside(
                    name,
                    "harmonic",
                    "force",
                    &tip,
                    &sig(p.fn_hz(), 4),
                    &format!("K = {}", sig(*k, 2)),
                ));
            }
        }
    }
    for (name, matched) in [("EFDD", &efdd_rows), ("SSI", &ssi_rows)] {
        for r in matched.iter() {
            if r.mode.is_none()
                && let Some(p) = &r.identified
            {
                let tip = format!(
                    "{name}'s {} Hz matches no mode: a bump of noise taken for one",
                    sig(p.fn_hz(), 4)
                );
                rows.push(aside(
                    name,
                    "extra",
                    "muted",
                    &tip,
                    &sig(p.fn_hz(), 4),
                    &(fixed(100.0 * p.zeta(), 2) + " %"),
                ));
            }
        }
    }
    let mut notes = vec![if a.blocks > 0 {
        format!(
            "EFDD on the {} block{} in so far",
            a.blocks,
            if a.blocks != 1 { "s" } else { "" }
        )
    } else {
        "EFDD once the first block is in".to_string()
    }];
    match ssi {
        None => notes.push("SSI fits once the record is in, or on <i>Fit now</i>".into()),
        Some(s) => notes.push(format!("SSI on {} s of record", sig(s.samples as f64 / live.fs, 3))),
    }
    let failed = a.modes.iter().filter(|m| !m.zeta.is_finite()).count();
    if failed > 0 {
        notes.push(format!(
            "{failed} bell{} too narrow to fit a decay",
            if failed > 1 { "s" } else { "" }
        ));
    }
    ModesView {
        rows,
        note: notes.join("; ") + ".",
        count: a.modes.len(),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EfddView {
    pub near: Curve, // s₁ round the bell
    pub bell: Curve, // s₁ over the bell's lines
    pub role: String,
    pub correlation: Curve, // the bell's autocorrelation against lag (s)
    pub extremes: Curve,
    pub envelope: Curve, // the decay fitted, + (the − one is its mirror)
    pub span: f64,       // s, the lag drawn
    pub note: String,
}

/// Found mode `mode`'s (1 the lowest; clipped to those found) bell and autocorrelation.
pub fn efdd_view(a: &Analysis, mode: usize) -> EfddView {
    let (Some(d), false) = (&a.fdd, a.modes.is_empty()) else {
        return EfddView {
            near: Curve::empty(),
            bell: Curve::empty(),
            role: "strong".into(),
            correlation: Curve::empty(),
            extremes: Curve::empty(),
            envelope: Curve::empty(),
            span: 1.0,
            note: "No peak found yet.".into(),
        };
    };
    let k = mode.clamp(1, a.modes.len()) - 1;
    let m = &a.modes[k];
    let role = if a.harmonic[k] {
        "force".to_string()
    } else {
        format!("mode.{}", a.harmonic[..k].iter().filter(|h| !**h).count() % MODE_COLORS)
    };
    let lines = d.freqs.len();
    let span: Vec<usize> = (0..lines).filter(|&l| m.bell[l]).collect();
    let (first, last, size) = (span[0], span[span.len() - 1], span.len());
    let lo = first.saturating_sub(size).max(1);
    let hi = (last + size).min(lines - 1);
    let floor = ((lo..=hi).map(|l| d.s[l][0]).fold(f64::NEG_INFINITY, f64::max) * 1e-6).max(1e-300);
    let near = Curve::new(
        (lo..=hi).map(|l| d.freqs[l]).collect(),
        (lo..=hi).map(|l| d.s[l][0].max(floor)).collect(),
    );
    let bell = Curve::new(
        span.iter().map(|&l| d.freqs[l]).collect(),
        span.iter().map(|&l| d.s[l][0].max(floor)).collect(),
    );
    let reach = match m.extremes.last() {
        Some(&e) => m.lag[e] * 1.3,
        None => m.lag[m.lag.len() - 1] * 0.1,
    };
    let shown: Vec<usize> = (0..m.lag.len()).filter(|&i| m.lag[i] <= reach).collect();
    let t: Vec<f64> = shown.iter().map(|&i| m.lag[i]).collect();
    let extremes = if m.extremes.is_empty() {
        Curve::empty()
    } else {
        Curve::new(
            m.extremes.iter().map(|&e| m.lag[e]).collect(),
            m.extremes.iter().map(|&e| m.correlation[e]).collect(),
        )
    };
    let head = format!(
        "Peak {} of {}, at {} Hz: a bell of {} lines",
        k + 1,
        a.modes.len(),
        sig(m.peak_hz, 4),
        size
    );
    let (envelope, mut note) = if m.zeta.is_finite() && !m.extremes.is_empty() {
        let sigma = m.zeta * TAU * m.fn_hz;
        // through the extremes' fitted line, not from 1: the bell's edges shift it a little
        let mean = m
            .extremes
            .iter()
            .map(|&e| m.correlation[e].abs().ln() + sigma * m.lag[e])
            .sum::<f64>()
            / m.extremes.len() as f64;
        let amp = mean.exp();
        (
            Curve::new(t.clone(), t.iter().map(|ti| amp * (-sigma * ti).exp()).collect()),
            format!(
                "{head}; {} extremes and {} zero crossings fitted: f<sub>n</sub> = {} Hz, ζ = {} %.",
                m.extremes.len(),
                m.crossings.len(),
                sig(m.fn_hz, 4),
                fixed(100.0 * m.zeta, 2)
            ),
        )
    } else {
        (
            Curve::empty(),
            format!("{head}: too few extremes to fit a decay. A longer block makes the bell wider in lines."),
        )
    };
    if a.harmonic[k] {
        note += &format!(
            " Its kurtosis is {}, a sine's (1.5), not a mode's (3): a harmonic.",
            sig(a.kurt[k], 2)
        );
    }
    EfddView {
        near,
        bell,
        role,
        correlation: Curve::new(t.clone(), shown.iter().map(|&i| m.correlation[i]).collect()),
        extremes,
        envelope,
        span: t.last().copied().unwrap_or(1.0),
        note,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SsiView {
    pub diagram: Option<StabilizationView>,
    pub exact: Vec<f64>,
    pub note: String,
}

pub fn ssi_view(live: &LiveOma, a: &Analysis, ssi: Option<&SsiFit>) -> SsiView {
    let exact: Vec<f64> = live.result.modes.iter().map(|m| m.fn_hz()).collect();
    let Some(ssi) = ssi else {
        return SsiView {
            diagram: None,
            exact,
            note: "SSI fits once the record is in, or on <i>Fit now</i>.".into(),
        };
    };
    let (lo, hi) = ssi.stab.stab.band;
    let (freqs, indicator): (Vec<f64>, Vec<f64>) = match &a.fdd {
        Some(d) => (0..d.freqs.len())
            .filter(|&k| d.freqs[k] >= lo && d.freqs[k] <= hi)
            .map(|k| (d.freqs[k], d.s[k][0]))
            .unzip(),
        None => (vec![], vec![]),
    };
    let (rows, order) = ssi_settings(live);
    let harmonic = ssi.harmonic.iter().filter(|h| **h).count();
    let note = format!(
        "SSI-cov on {} s of record, {rows} block rows, orders 2 to {order}: {} poles used{}. Click a pole to use it \
         or drop it; s₁ is drawn gray behind.",
        sig(ssi.samples as f64 / live.fs, 3),
        ssi.poles.len(),
        if harmonic > 0 {
            format!(", {harmonic} of them a harmonic")
        } else {
            String::new()
        }
    );
    SsiView {
        diagram: Some(stabilization_view(&ssi.stab.stab, &ssi.poles, &freqs, &indicator)),
        exact,
        note,
    }
}

pub fn readout(live: &mut LiveOma) -> String {
    let settling = live.settling();
    if settling > 0.0 {
        return format!(
            "The chain is settling from rest: the record starts in {} s.",
            sig(settling, 2)
        );
    }
    let (held, want) = (live.y.len() as f64 / live.fs, live.ambient.duration);
    let count = live.spectra().map_or(0, |s| s.blocks);
    if live.done() {
        return format!(
            "The record is in: {} s, {count} blocks. Record again, or change the test.",
            sig(want, 4)
        );
    }
    format!(
        "Recording: {} of {} s, {count} of {} blocks in.",
        sig(held, 3),
        sig(want, 4),
        live.blocks_wanted()
    )
}
