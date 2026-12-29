//! The FRF matrix page's state and panels (`view_models/frf_matrix.py`): every receptance H_jk of the chain, and the
//! modal terms that add up to it.
//!
//! The state, `FrfTrial`, is the cell shown, what is plotted (`Quantity`), which expansion splits H into modes
//! (`Expansion`), the modes left out of the sum, the chain's dampers and springs, and the Forces tab's measurement
//! and how it is solved (`frf_forces`). `frf_data` works out what every panel draws from; `grid_view` is the N × N
//! grid, `detail_view` the selected cell large with its header, `mode_items` the mode boxes, `antiresonance_view`
//! the Antiresonances tab. Colors are theme roles' names; a header's colored words are `text::tint`ed.
//!
//! Working on it: each function mirrors its Python line for line, texts included; `tests/frf_views.rs` holds them to
//! `tests/golden/frf_views.json`.

use std::f64::consts::PI;

use faer::{Mat as FMat, c64};

use crate::chain::ChainSystem;
use crate::force_id::{Method, Output, Shape};
use crate::frf_matrix::{Frf, ModalTerm, frf_matrix, modal_frf_terms};
use crate::modal::ModalResult;
use crate::sim_views::{frequency_grid, mode_role};
use crate::text::{number, number_with, tint};

pub const FREQ_POINTS: usize = 600; // per curve
pub const WORST_FRACTION: f64 = 0.5; // the shaded band is where the difference is at least this share of its largest
pub const ROOT_COLORS: usize = 3; // every theme's colors for non-oscillatory roots
pub const NODE: f64 = 1e-8; // a modal constant below this share of the largest: a node at m_j or m_k
pub const SAME_HZ: f64 = 1e-6; // relative: a held piece's frequency on a hidden mode's own
pub const CLIP: f64 = 50.0; // a term past this many times the plot's height is left out (the line breaks)

fn sig(x: f64) -> String {
    number(x, 3)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantity {
    Magnitude,
    Phase,
    Real,
    Imag,
}

crate::plain_by_name!(Quantity, |n: &str| Quantity::ALL.into_iter().find(|q| q.name() == n));

impl Quantity {
    pub const ALL: [Quantity; 4] = [Quantity::Magnitude, Quantity::Phase, Quantity::Real, Quantity::Imag];

    pub fn label(self) -> &'static str {
        match self {
            Quantity::Magnitude => "Magnitude |H|",
            Quantity::Phase => "Phase ∠H",
            Quantity::Real => "Real part Re H",
            Quantity::Imag => "Imaginary part Im H",
        }
    }

    /// The Python enum member's name.
    pub fn name(self) -> &'static str {
        match self {
            Quantity::Magnitude => "MAGNITUDE",
            Quantity::Phase => "PHASE",
            Quantity::Real => "REAL",
            Quantity::Imag => "IMAG",
        }
    }

    /// The quantity drawn with this one in the large plot.
    pub fn partner(self) -> Quantity {
        match self {
            Quantity::Magnitude => Quantity::Phase,
            Quantity::Phase => Quantity::Magnitude,
            Quantity::Real => Quantity::Imag,
            Quantity::Imag => Quantity::Real,
        }
    }

    pub fn axis_label(self) -> &'static str {
        match self {
            Quantity::Magnitude => "|H|  [m/N]",
            Quantity::Phase => "∠H  [deg]",
            Quantity::Real => "Re H  [m/N]",
            Quantity::Imag => "Im H  [m/N]",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Expansion {
    Exact,
    Classical,
}

crate::plain_by_name!(Expansion, |n: &str| [Expansion::Exact, Expansion::Classical]
    .into_iter()
    .find(|e| e.name() == n));

impl Expansion {
    pub fn label(self) -> &'static str {
        match self {
            Expansion::Exact => "Exact (complex modes)",
            Expansion::Classical => "Classical (real modes, ζ modal)",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Expansion::Exact => "EXACT",
            Expansion::Classical => "CLASSICAL",
        }
    }
}

/// The page's state (`FrfTrial`): a chain (the uniform 4-mass one, its dampers and springs changed) and what to show
/// of its H, and the Forces tab's measurement.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct FrfTrial {
    pub name: String,
    pub note: String,
    pub output: usize,      // the response's mass
    pub inputs: Vec<usize>, // the forces' masses
    pub quantity: Quantity,
    pub unticked: Vec<usize>, // modes (1-based) left out of the sum
    pub damping: Vec<f64>,    // c_i, else the default 2 N·s/m each
    pub expansion: Expansion,
    pub show_terms: bool,
    pub stiffness: Vec<f64>, // k_i, else the default 400 N/m each
    pub shape: Shape,
    pub width: f64, // s, each impact's length (a burst's smoothing)
    pub measure: Output,
    pub noise: f64, // %, of the sensor's RMS
    pub method: Method,
    pub log_lam: f64, // Tikhonov's log₁₀ λ
    pub keep: usize,  // truncated SVD's k
    pub tab: usize,   // Selected, Antiresonances, Forces, Theory
}

impl Default for FrfTrial {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            output: 0,
            inputs: vec![0],
            quantity: Quantity::Magnitude,
            unticked: Vec::new(),
            damping: Vec::new(),
            expansion: Expansion::Exact,
            show_terms: false,
            stiffness: Vec::new(),
            shape: Shape::Impact,
            width: 0.1,
            measure: Output::Displacement,
            noise: 2.0,
            method: Method::Tikhonov,
            log_lam: -4.0,
            keep: 40,
            tab: 0,
        }
    }
}

impl FrfTrial {
    pub fn system(&self) -> ChainSystem {
        let n = if !self.damping.is_empty() {
            self.damping.len()
        } else if !self.stiffness.is_empty() {
            self.stiffness.len()
        } else {
            4
        };
        let damping = if self.damping.is_empty() {
            vec![2.0; n]
        } else {
            self.damping.clone()
        };
        let stiffness = if self.stiffness.is_empty() {
            vec![400.0; n]
        } else {
            self.stiffness.clone()
        };
        ChainSystem::new(vec![1.0; n], stiffness, damping, vec![0.0; n], 1.0).expect("a uniform chain")
    }
}

// ------------------------------------------------------------------ the numbers

/// H and its modal terms over the frequency grid (`FrfData`).
#[derive(Clone, Debug)]
pub struct FrfData {
    pub freqs: Vec<f64>,
    pub h: Frf, // the full solution, [f][j][k]
    pub terms: Vec<ModalTerm>,
    pub term_h: Vec<Frf>,
    pub roles: Vec<String>,
    pub static_: Option<Vec<Vec<f64>>>, // K⁻¹; None if the chain can move as a rigid body
    pub term_static: Vec<Vec<Vec<f64>>>, // each term at Ω = 0
    pub note: String,
}

impl FrfData {
    pub fn n(&self) -> usize {
        self.h[0].len()
    }
}

/// A mode's term takes its mode's color; a non-oscillatory root one of the roots' grays in turn.
pub fn term_role(term: &ModalTerm, roots_seen: usize) -> String {
    match term.mode {
        Some(m) => mode_role(m - 1),
        None => format!("roots.{}", roots_seen % ROOT_COLORS),
    }
}

/// K⁻¹ if K's condition number is under 10¹² (`np.linalg.cond(K) < 1e12`).
fn static_compliance(k: &FMat<f64>) -> Option<Vec<Vec<f64>>> {
    let n = k.nrows();
    let e = crate::numeric::self_adjoint_eigen(k.as_ref()).ok()?;
    let abs: Vec<f64> = (0..n).map(|i| e.S()[i].abs()).collect();
    let (big, small) = abs
        .iter()
        .fold((0.0f64, f64::INFINITY), |(b, s), x| (b.max(*x), s.min(*x)));
    if big / small >= 1e12 || small == 0.0 {
        return None;
    }
    let (u, s) = (e.U(), e.S());
    Some(
        (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| (0..n).map(|r| u[(i, r)] * u[(j, r)] / s[r]).sum())
                    .collect()
            })
            .collect(),
    )
}

/// H, its terms by `expansion` and the static compliance (`frf_data`): the classical expansion stands in where the
/// exact one has none, with a note.
pub fn frf_data(system: &ChainSystem, result: &ModalResult, expansion: Expansion) -> FrfData {
    let freqs = frequency_grid(result, FREQ_POINTS);
    let h = frf_matrix(system, &freqs);
    let (_, _, k) = system.matrices();
    let n = system.n();
    let static_ = static_compliance(&FMat::<f64>::from_fn(n, n, |i, j| k.at(i, j)));
    let mut note = String::new();
    let terms = match modal_frf_terms(system, result, expansion == Expansion::Exact) {
        Ok(t) => t,
        Err(_) => {
            note = "<b>The exact expansion is not available:</b> the chain has a repeated eigenvalue (a free, \
                    unsprung chain moves as a rigid body), which has no pole-residue form. Showing the classical \
                    expansion instead."
                .into();
            modal_frf_terms(system, result, false).expect("the classical expansion always exists")
        }
    };
    let term_h: Vec<Frf> = terms.iter().map(|t| t.evaluate(&freqs)).collect();
    // imaginary parts cancel at Ω = 0 (a pair's two terms are conjugates)
    let term_static = terms
        .iter()
        .map(|t| {
            t.evaluate(&[0.0])[0]
                .iter()
                .map(|row| row.iter().map(|v| v.re).collect())
                .collect()
        })
        .collect();
    let (mut roles, mut roots) = (Vec::new(), 0);
    for t in &terms {
        roles.push(term_role(t, roots));
        roots += usize::from(t.mode.is_none());
    }
    FrfData {
        freqs,
        h,
        terms,
        term_h,
        roles,
        static_,
        term_static,
        note,
    }
}

/// Each term's check box: its text and color (`mode_items`).
pub fn mode_items(data: &FrfData) -> Vec<(String, String)> {
    data.terms
        .iter()
        .zip(&data.roles)
        .map(|(t, r)| {
            let mut detail = if t.fn_hz > 0.0 {
                format!("{} Hz", sig(t.fn_hz))
            } else {
                "non-oscillatory".into()
            };
            if t.zeta.is_finite() {
                detail += &format!(", ζ {}", sig(t.zeta));
            }
            (format!("{}   ({detail})", t.label), r.clone())
        })
        .collect()
}

/// NumPy's `unwrap` of angles (rad) in sequence.
pub fn unwrap(p: &[f64]) -> Vec<f64> {
    let mut out = p.to_vec();
    let mut correction = 0.0;
    for i in 1..p.len() {
        let dd = p[i] - p[i - 1];
        let mut ddmod = (dd + PI).rem_euclid(2.0 * PI) - PI;
        if ddmod == -PI && dd > 0.0 {
            ddmod = PI;
        }
        let fix = if dd.abs() < PI { 0.0 } else { ddmod - dd };
        correction += fix;
        out[i] = p[i] + correction;
    }
    out
}

/// The plotted real quantity of complex FRF values in frequency order (`part`): a magnitude NaN where it's 0 (a
/// log axis), a phase unwrapped (so a lag that builds over several resonances shows).
pub fn part(h: &[c64], q: Quantity) -> Vec<f64> {
    match q {
        Quantity::Magnitude => h
            .iter()
            .map(|v| v.norm())
            .map(|m| if m > 0.0 { m } else { f64::NAN })
            .collect(),
        Quantity::Phase => {
            let angles: Vec<f64> = h.iter().map(|v| v.im.atan2(v.re)).collect();
            unwrap(&angles).into_iter().map(f64::to_degrees).collect()
        }
        Quantity::Real => h.iter().map(|v| v.re).collect(),
        Quantity::Imag => h.iter().map(|v| v.im).collect(),
    }
}

/// `part` of every cell of an [f][j][k] array, kept as [f][j][k].
fn part_cells(h: &Frf, q: Quantity) -> Vec<Vec<Vec<f64>>> {
    let (f, n) = (h.len(), h[0].len());
    let cells: Vec<Vec<Vec<f64>>> = (0..n)
        .map(|j| {
            (0..n)
                .map(|k| part(&(0..f).map(|i| h[i][j][k]).collect::<Vec<_>>(), q))
                .collect()
        })
        .collect();
    (0..f)
        .map(|i| (0..n).map(|j| (0..n).map(|k| cells[j][k][i]).collect()).collect())
        .collect()
}

/// The shared y range (log₁₀ units for a magnitude) covering `values` (`y_range`).
pub fn y_range(q: Quantity, values: &[f64]) -> (f64, f64) {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    match q {
        Quantity::Phase => {
            if finite.is_empty() {
                return (-195.0, 195.0);
            }
            let (lo, hi) = min_max(&finite);
            (90.0 * (lo / 90.0).floor() - 15.0, 90.0 * (hi / 90.0).ceil() + 15.0)
        }
        Quantity::Magnitude => {
            let positive: Vec<f64> = finite.into_iter().filter(|v| *v > 0.0).collect();
            if positive.is_empty() {
                return (-6.0, 0.0);
            }
            let (lo, hi) = min_max(&positive);
            (lo.log10() - 0.3, hi.log10() + 0.3)
        }
        _ => {
            let m = if finite.is_empty() {
                1.0
            } else {
                finite.iter().fold(0.0f64, |a, v| a.max(v.abs()))
            };
            (-1.1 * m, 1.1 * m)
        }
    }
}

fn min_max(v: &[f64]) -> (f64, f64) {
    v.iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(*x), b.max(*x)))
}

/// (low, high, peak) frequencies of the band around the largest |partial − full|, as long as the difference stays
/// above `WORST_FRACTION` of its largest; None if the two agree to rounding (`worst_band`).
pub fn worst_band(f: &[f64], full: &[c64], partial: &[c64]) -> Option<(f64, f64, f64)> {
    let d: Vec<f64> = partial.iter().zip(full).map(|(p, q)| (p - q).norm()).collect();
    let mut i = 0;
    for (k, v) in d.iter().enumerate() {
        if *v > d[i] {
            i = k;
        }
    }
    let biggest = full.iter().fold(0.0f64, |a, v| a.max(v.norm())).max(1e-300);
    if d[i] <= 1e-9 * biggest {
        return None;
    }
    let above = |k: usize| d[k] >= WORST_FRACTION * d[i];
    let mut lo = i;
    while lo > 0 && above(lo - 1) {
        lo -= 1;
    }
    let mut hi = i;
    while hi < d.len() - 1 && above(hi + 1) {
        hi += 1;
    }
    Some((f[lo.saturating_sub(1)], f[(hi + 1).min(d.len() - 1)], f[i]))
}

/// Labeled ticks at mantissa × 10^e and unlabeled minor ones, in log₁₀ view units (`log_ticks`).
pub fn log_ticks(lo: f64, hi: f64, mantissas: &[u32]) -> [Vec<(f64, String)>; 2] {
    let (mut major, mut minor) = (Vec::new(), Vec::new());
    for e in (lo.log10().floor() as i32)..=(hi.log10().ceil() as i32) {
        for m in 1..10u32 {
            let v = f64::from(m) * 10f64.powi(e);
            if lo <= v && v <= hi {
                if mantissas.contains(&m) {
                    major.push((v.log10(), number(v, 6)));
                } else {
                    minor.push((v.log10(), String::new()));
                }
            }
        }
    }
    [major, minor]
}

/// Which terms are summed: all but the modes `unticked` (1-based; a non-oscillatory root always) (`selected`).
pub fn selected(data: &FrfData, unticked: &[usize]) -> Vec<bool> {
    data.terms
        .iter()
        .map(|t| t.mode.is_none_or(|m| !unticked.contains(&m)))
        .collect()
}

fn total(data: &FrfData, sel: &[bool]) -> Frf {
    let (f, n) = (data.h.len(), data.n());
    let mut out = vec![vec![vec![c64::new(0.0, 0.0); n]; n]; f];
    for (h, _) in data.term_h.iter().zip(sel).filter(|(_, on)| **on) {
        for i in 0..f {
            for j in 0..n {
                for k in 0..n {
                    out[i][j][k] += h[i][j][k];
                }
            }
        }
    }
    out
}

fn cell(h: &Frf, j: usize, k: usize) -> Vec<c64> {
    h.iter().map(|m| m[j][k]).collect()
}

fn row_sum(h: &Frf, j: usize, ks: &[usize]) -> Vec<c64> {
    h.iter().map(|m| ks.iter().map(|&k| m[j][k]).sum()).collect()
}

// ------------------------------------------------------------------ the grid

/// A real quantity at every frequency and cell, [f][j][k].
pub type Cells = Vec<Vec<Vec<f64>>>;

/// The N × N grid (`GridView`): the plotted quantity of the full solution and the ticked terms' sum in every cell,
/// and each term if asked ([f][j][k] each).
#[derive(Clone, Debug)]
pub struct GridView {
    pub freqs: Vec<f64>,
    pub quantity: Quantity,
    pub full: Cells,
    pub total: Cells,
    pub terms: Vec<Option<(String, Cells)>>, // (role, values) per term, or None where not drawn
    pub y_range: (f64, f64),
    pub title: String,
}

fn flat(cells: &[Vec<Vec<f64>>]) -> Vec<f64> {
    cells.iter().flatten().flatten().copied().collect()
}

pub fn grid_view(data: &FrfData, q: Quantity, sel: &[bool], show_terms: bool) -> GridView {
    let summed = total(data, sel);
    let (full_q, total_q) = (part_cells(&data.h, q), part_cells(&summed, q));
    let terms = data
        .term_h
        .iter()
        .zip(&data.roles)
        .zip(sel)
        .map(|((h, r), on)| (*on && show_terms).then(|| (r.clone(), part_cells(h, q))))
        .collect();
    let (n, used) = (data.n(), sel.iter().filter(|s| **s).count());
    let title = format!(
        "<b>All {n}×{n} = {} receptances H<sub>jk</sub> = x<sub>j</sub>/F<sub>k</sub></b> (row: response, column: \
         force). {}; {}. Shaded: driving point (j = k). The matrix is symmetric, H<sub>jk</sub> = H<sub>kj</sub>.",
        n * n,
        tint("strong", "Solid: full solution", false),
        tint(
            "force",
            &format!("dashed red: sum of the {used} of {} modal terms ticked", sel.len()),
            false
        ),
    );
    let mut all = flat(&full_q);
    all.extend(flat(&total_q));
    GridView {
        freqs: data.freqs.clone(),
        quantity: q,
        y_range: y_range(q, &all),
        full: full_q,
        total: total_q,
        terms,
        title,
    }
}

// ------------------------------------------------------------------ the selected cell

/// A curve of a panel: its name, role and the panel's quantity at each frequency.
#[derive(Clone, Debug, PartialEq)]
pub struct Curve {
    pub name: String,
    pub role: String,
    pub values: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct Panel {
    pub quantity: Quantity,
    pub terms: Vec<Curve>, // each ticked term (one force) or each force's (several)
    pub full: Vec<f64>,
    pub total: Vec<f64>,
    pub y_range: (f64, f64),
}

#[derive(Clone, Debug)]
pub struct DetailView {
    pub freqs: Vec<f64>,
    pub panels: [Panel; 2],        // top (magnitude or real part), bottom (its partner)
    pub lines: Vec<(f64, String)>, // (frequency, role): each term's natural frequency
    pub worst: Option<(f64, f64, f64)>,
    pub header: String,
}

/// The selected cell large (or the row's sum for several forces): its terms, their sum and the full solution.
pub fn detail_view(data: &FrfData, q: Quantity, output: usize, inputs: &[usize], sel: &[bool]) -> DetailView {
    let j = output;
    let mut inputs = inputs.to_vec();
    inputs.sort_unstable();
    let summed = total(data, sel);
    let full = row_sum(&data.h, j, &inputs);
    let partial = row_sum(&summed, j, &inputs);
    let parts: Vec<(String, String, Vec<c64>)> = if inputs.len() == 1 {
        let k = inputs[0];
        data.terms
            .iter()
            .zip(&data.term_h)
            .zip(&data.roles)
            .zip(sel)
            .filter(|(_, on)| **on)
            .map(|(((t, h), r), _)| (t.label.clone(), r.clone(), cell(h, j, k)))
            .collect()
    } else {
        inputs
            .iter()
            .map(|&k| {
                (
                    format!("H{}{}: force at m{}", j + 1, k + 1, k + 1),
                    format!("mass.{k}"),
                    cell(&summed, j, k),
                )
            })
            .collect()
    };
    let first = if matches!(q, Quantity::Magnitude | Quantity::Real) {
        q
    } else {
        q.partner()
    };
    let panel = |pq: Quantity| -> Panel {
        let (full_q, total_q) = (part(&full, pq), part(&partial, pq));
        let terms = parts
            .iter()
            .map(|(name, r, h)| Curve {
                name: name.clone(),
                role: r.clone(),
                values: part(h, pq),
            })
            .collect();
        let mut both = full_q.clone();
        both.extend(&total_q);
        Panel {
            quantity: pq,
            terms,
            y_range: y_range(pq, &both),
            full: full_q,
            total: total_q,
        }
    };
    let panels = [panel(first), panel(first.partner())];
    let lines = data
        .terms
        .iter()
        .zip(&data.roles)
        .filter(|(t, _)| t.fn_hz >= data.freqs[0])
        .map(|(t, r)| (t.fn_hz, r.clone()))
        .collect();
    let worst = if sel.iter().any(|s| *s) {
        worst_band(&data.freqs, &full, &partial)
    } else {
        None
    };
    let header = detail_header(data, j, &inputs, sel, &full, &partial, worst);
    DetailView {
        freqs: data.freqs.clone(),
        panels,
        lines,
        worst,
        header,
    }
}

/// How many antiresonances the undamped chain's H_jk has: one per mass outside the stretch from m_j to m_k.
pub fn antiresonance_count(n: usize, j: usize, k: usize) -> usize {
    j.min(k) + (n - 1 - j.max(k))
}

fn verdict_role(err: f64) -> &'static str {
    if err < 1e-6 {
        "good"
    } else if err < 0.05 {
        "fair"
    } else {
        "poor"
    }
}

/// What the large plot shows, how far the sum is from the full solution, and the static compliance
/// (`detail_header`).
pub fn detail_header(
    data: &FrfData,
    j: usize,
    inputs: &[usize],
    sel: &[bool],
    full: &[c64],
    partial: &[c64],
    worst: Option<(f64, f64, f64)>,
) -> String {
    let (title, parts) = if inputs.len() == 1 {
        let k = inputs[0];
        let kind = if j == k { "driving point" } else { "transfer" };
        let title = format!(
            "<b>H<sub>{}{}</sub> = x<sub>{}</sub> / F<sub>{}</sub></b> ({kind}): response of m{} to a force at m{}.",
            j + 1,
            k + 1,
            j + 1,
            k + 1,
            j + 1,
            k + 1
        );
        let mut parts = format!(
            "Colored: each ticked mode's term. {} = Σ over the ticked modes r of mode r's ({},{}) entry only; the \
             other cells are responses to other forces.",
            tint("force", "Dashed red", false),
            j + 1,
            k + 1
        );
        let zeros = antiresonance_count(data.n(), j, k);
        parts += &if zeros == 0 {
            " Undamped, it has no antiresonances (see the notes).".to_string()
        } else {
            format!(
                " Undamped, it has {zeros} antiresonance{}{} (see the notes).",
                if zeros > 1 { "s" } else { "" },
                if zeros > 1 { ", counting any that coincide" } else { "" }
            )
        };
        (title, parts)
    } else {
        let names: Vec<String> = inputs.iter().map(|k| format!("m{}", k + 1)).collect();
        let terms: Vec<String> = inputs
            .iter()
            .map(|k| format!("H<sub>{}{}</sub>", j + 1, k + 1))
            .collect();
        let title = format!(
            "<b>x<sub>{}</sub> for unit in-phase forces at {}</b> = {}.",
            j + 1,
            names.join(", "),
            terms.join(" + ")
        );
        let cols: Vec<String> = inputs.iter().map(|k| format!("({},{})", j + 1, k + 1)).collect();
        let parts = format!(
            "Colored: each force's term (from the ticked modes). {} = Σ over these forces and the ticked modes r of \
             mode r's entries {}: the sum along row {}.",
            tint("force", "Dashed red", false),
            cols.join(", "),
            j + 1
        );
        (title, parts)
    };
    let largest = full.iter().fold(0.0f64, |a, v| a.max(v.norm())).max(1e-300);
    let err = partial.iter().zip(full).fold(0.0f64, |a, (p, f)| a.max((p - f).norm())) / largest;
    let amount = if err < 1e-9 {
        "none (equal to rounding error)".to_string()
    } else {
        format!("{}%", sig(100.0 * err))
    };
    let mut verdict = format!(
        "Largest difference from the full solution: {} of the peak",
        tint(verdict_role(err), &amount, true)
    );
    if let Some((lo, hi, peak)) = worst {
        let shaded = format!("Shaded: {}–{} Hz", sig(lo), sig(hi));
        verdict += &format!(
            ", at <b>{} Hz</b> (dashed red line). {}, where the difference is at least {}% of that.",
            sig(peak),
            tint("force", &shaded, false),
            sig(100.0 * WORST_FRACTION)
        );
    } else {
        verdict += ".";
    }
    if !sel.iter().any(|s| *s) {
        verdict = "No modes ticked: the sum is zero.".into();
    }
    let note = if data.note.is_empty() {
        String::new()
    } else {
        format!("<br>{}", tint("muted", &data.note, false))
    };
    format!(
        "{title} {parts}<br>{verdict}<br>{}{note}",
        static_text(data, j, inputs, sel)
    )
}

/// The static compliance (Ω = 0): the ticked modes' sum against K⁻¹, and each mode's share (`static_text`).
pub fn static_text(data: &FrfData, j: usize, inputs: &[usize], sel: &[bool]) -> String {
    let Some(stat) = &data.static_ else {
        return "<b>Static compliance</b> (Ω = 0): none. K is singular, so the chain can move as a rigid body and a \
                steady force has no static deflection."
            .into();
    };
    let full: f64 = inputs.iter().map(|&k| stat[j][k]).sum();
    let each: Vec<f64> = data
        .term_static
        .iter()
        .map(|t| inputs.iter().map(|&k| t[j][k]).sum())
        .collect();
    let partial: f64 = each.iter().zip(sel).filter(|(_, on)| **on).map(|(v, _)| v).sum();
    let err = if full != 0.0 { (partial - full) / full } else { 0.0 };
    let amount = if err.abs() < 1e-9 {
        "0% (exact)".to_string()
    } else {
        format!("{}%", number_with(100.0 * err, 3, false, true))
    };
    let shares: Vec<String> = data
        .terms
        .iter()
        .zip(&data.roles)
        .zip(each.iter().zip(sel))
        .map(|((t, r), (value, on))| {
            let share = if !(full != 0.0 && value.is_finite()) {
                "—".to_string()
            } else if (value / full).abs() < 1e-9 {
                "0%".to_string() // a node's share is round-off
            } else {
                format!("{}%", sig(100.0 * value / full))
            };
            let label = format!("{} {share}", t.label);
            tint(r, "■", false) + &if *on { label } else { tint("grey", &label, false) }
        })
        .collect();
    format!(
        "<b>Static compliance</b> (Ω = 0): K<sup>−1</sup> gives {} m/N; the ticked modes give {} m/N, error {}. {} {}.",
        number(full, 4),
        number(partial, 4),
        tint(verdict_role(err.abs()), &amount, true),
        tint("muted", "Each mode's share (gray: not ticked):", false),
        shares.join(", ")
    )
}

// ------------------------------------------------------------------ the Antiresonances tab

/// The undamped modes: ω_r (rad/s) and the mass-normalized shapes, shape r at `phi[r]`.
fn undamped(result: &ModalResult) -> (Vec<f64>, Vec<Vec<f64>>) {
    let w = result.modes.iter().map(|m| m.omega_n).collect();
    let phi = result.modes.iter().map(|m| m.shape_mass_normalized.clone()).collect();
    (w, phi)
}

/// The natural frequencies (Hz) of the masses `dofs`, the masses either side held still, ascending (`_held_hz`).
fn held_hz(system: &ChainSystem, dofs: std::ops::Range<usize>) -> Vec<f64> {
    let (m, _, k) = system.matrices();
    let idx: Vec<usize> = dofs.collect();
    if idx.is_empty() {
        return Vec::new();
    }
    let size = idx.len();
    let scaled = FMat::<f64>::from_fn(size, size, |a, b| {
        k.at(idx[a], idx[b]) / (m.at(idx[a], idx[a]) * m.at(idx[b], idx[b])).sqrt()
    });
    let Ok(e) = crate::numeric::self_adjoint_eigen(scaled.as_ref()) else {
        return Vec::new();
    };
    let mut values: Vec<f64> = (0..size).map(|i| e.S()[i]).collect();
    values.sort_by(f64::total_cmp);
    values.into_iter().map(|v| v.max(0.0).sqrt() / (2.0 * PI)).collect()
}

/// Where the undamped H_jk is zero, and why (`Antiresonances`).
#[derive(Clone, Debug, PartialEq)]
pub struct Antiresonances {
    pub constants: Vec<f64>, // φ_jr φ_kr, each mode's
    pub hidden: Vec<usize>,  // 0-based modes with a node at m_j or m_k: their term is missing
    pub held: Vec<f64>,      // Hz: the chain outside m_j … m_k, both held
    pub zeros: Vec<f64>,     // Hz: the antiresonances, less any on a hidden mode's own frequency
}

/// H_jk's antiresonances, undamped (`antiresonances`): the held pieces' natural frequencies, less any on a hidden
/// mode's own, where the two cancel.
pub fn antiresonances(system: &ChainSystem, result: &ModalResult, j: usize, k: usize) -> Antiresonances {
    let (lo, hi) = (j.min(k), j.max(k));
    let (w, phi) = undamped(result);
    let constants: Vec<f64> = phi.iter().map(|p| p[j] * p[k]).collect();
    let largest = constants.iter().fold(0.0f64, |a, c| a.max(c.abs()));
    let hidden: Vec<usize> = (0..constants.len())
        .filter(|&r| constants[r].abs() <= NODE * largest)
        .collect();
    let mut held = held_hz(system, 0..lo);
    held.extend(held_hz(system, hi + 1..system.n()));
    held.sort_by(f64::total_cmp);
    let mut zeros: Vec<f64> = held.iter().copied().filter(|f| *f > 0.0).collect();
    for &r in &hidden {
        let fn_hz = w[r] / (2.0 * PI);
        if let Some(i) = zeros.iter().position(|f| (f - fn_hz).abs() <= SAME_HZ * fn_hz) {
            zeros.remove(i);
        }
    }
    Antiresonances {
        constants,
        hidden,
        held,
        zeros,
    }
}

/// Two neighboring peaks of H_jk (a hidden mode skipped) and the antiresonances between them (`Pair`).
#[derive(Clone, Debug, PartialEq)]
pub struct Pair {
    pub lower: usize,
    pub upper: usize,
    pub same: bool, // their modal constants have the same sign
    pub zeros: Vec<f64>,
}

pub fn pairs(result: &ModalResult, found: &Antiresonances) -> Vec<Pair> {
    let (w, _) = undamped(result);
    let shown: Vec<usize> = (0..w.len()).filter(|r| !found.hidden.contains(r)).collect();
    shown
        .windows(2)
        .map(|ab| {
            let (a, b) = (ab[0], ab[1]);
            let (fa, fb) = (w[a] / (2.0 * PI), w[b] / (2.0 * PI));
            let zeros = found.zeros.iter().copied().filter(|f| fa < *f && *f < fb).collect();
            Pair {
                lower: a,
                upper: b,
                same: found.constants[a] * found.constants[b] > 0.0,
                zeros,
            }
        })
        .collect()
}

#[derive(Clone, Debug)]
pub struct AntiresonanceView {
    pub freqs: Vec<f64>,
    pub terms: Vec<Curve>, // each mode's undamped term (a hidden mode's left out)
    pub total: Vec<f64>,   // their sum: H_jk with no damping
    pub y_range: (f64, f64),
    pub peaks: Vec<(f64, String)>,
    pub zeros: Vec<f64>,
    pub damped: Vec<f64>, // |H_jk| with the chain's damping
    pub damped_range: (f64, f64),
    pub header: String,
    pub note: String,
    pub single: bool,
}

/// NumPy's median.
fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n == 0 {
        f64::NAN
    } else if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

/// The terms' plot's half-height (`_term_scale`).
fn term_scale(f: &[f64], terms: &[&Vec<f64>], total: &[f64], peaks: &[f64]) -> f64 {
    let mut sizes = Vec::new();
    for ab in peaks.windows(2) {
        let (lo, hi) = (ab[0], ab[1]);
        let inside: Vec<usize> = (0..f.len()).filter(|&i| f[i] > lo * 1.02 && f[i] < hi / 1.02).collect();
        if let Some(&first) = inside.first() {
            let mut i = first;
            for &c in &inside {
                if total[c].abs() < total[i].abs() {
                    i = c;
                }
            }
            sizes.push(terms.iter().fold(f64::NEG_INFINITY, |a, t| a.max(t[i].abs())));
        }
    }
    if !sizes.is_empty() {
        return 2.0 * sizes.iter().fold(f64::NEG_INFINITY, |a, s| a.max(*s));
    }
    let m = 3.0 * median(&total.iter().map(|v| v.abs()).collect::<Vec<_>>());
    if m == 0.0 { 1.0 } else { m } // Python's `or 1.0`: a NaN stays
}

/// The Antiresonances tab for the selected cell (`antiresonance_view`).
pub fn antiresonance_view(
    system: &ChainSystem,
    result: &ModalResult,
    data: &FrfData,
    output: usize,
    inputs: &[usize],
) -> AntiresonanceView {
    let f = &data.freqs;
    let empty = vec![f64::NAN; f.len()];
    if inputs.len() != 1 {
        let text = "Antiresonances belong to one FRF, H<sub>jk</sub>: click a single cell of the grid (several forces \
                    at once sum a row, whose dips move with the forces' sizes).";
        return AntiresonanceView {
            freqs: f.clone(),
            terms: Vec::new(),
            total: empty.clone(),
            y_range: (-1.0, 1.0),
            peaks: Vec::new(),
            zeros: Vec::new(),
            damped: empty,
            damped_range: (-6.0, 0.0),
            header: text.into(),
            note: String::new(),
            single: false,
        };
    }
    let (j, k) = (output, inputs[0]);
    let found = antiresonances(system, result, j, k);
    let (w, _) = undamped(result);
    let roles: Vec<String> = (0..w.len()).map(mode_role).collect();
    let raw: Vec<Vec<f64>> = (0..w.len())
        .map(|r| {
            f.iter()
                .map(|hz| {
                    let big_w = 2.0 * PI * hz;
                    found.constants[r] / (w[r] * w[r] - big_w * big_w)
                })
                .collect()
        })
        .collect();
    let shown: Vec<usize> = (0..w.len()).filter(|r| !found.hidden.contains(r)).collect();
    let total: Vec<f64> = (0..f.len()).map(|i| shown.iter().map(|&r| raw[r][i]).sum()).collect();
    let shown_raw: Vec<&Vec<f64>> = shown.iter().map(|&r| &raw[r]).collect();
    let peak_hz: Vec<f64> = shown.iter().map(|&r| w[r] / (2.0 * PI)).collect();
    let scale = term_scale(f, &shown_raw, &total, &peak_hz);
    let clipped = |v: &[f64]| -> Vec<f64> {
        v.iter()
            .map(|x| if x.abs() <= CLIP * scale { *x } else { f64::NAN })
            .collect()
    };
    let terms = shown
        .iter()
        .map(|&r| Curve {
            name: format!("Mode {}", r + 1),
            role: roles[r].clone(),
            values: clipped(&raw[r]),
        })
        .collect();
    let peaks = shown.iter().map(|&r| (w[r] / (2.0 * PI), roles[r].clone())).collect();
    let damped: Vec<f64> = cell(&data.h, j, k).iter().map(|v| v.norm()).collect();
    let positive: Vec<f64> = damped.iter().copied().filter(|v| *v > 0.0).collect();
    let damped_range = if positive.is_empty() {
        (-6.0, 0.0)
    } else {
        let (lo, hi) = min_max(&positive);
        (lo.log10() - 0.3, hi.log10() + 0.3)
    };
    AntiresonanceView {
        freqs: f.clone(),
        terms,
        total: clipped(&total),
        y_range: (-scale, scale),
        peaks,
        zeros: found.zeros.clone(),
        damped,
        damped_range,
        header: antiresonance_header(j, k, &found),
        note: antiresonance_note(system, result, j, k, &found),
        single: true,
    }
}

/// "1.42, 3.97 and 5.74 Hz" (`hz_list`).
pub fn hz_list(values: &[f64]) -> String {
    let texts: Vec<String> = values.iter().map(|v| number_with(*v, 3, true, false)).collect();
    let head = texts[..texts.len() - 1].join(", ");
    if head.is_empty() {
        format!("{} Hz", texts[0])
    } else {
        format!("{head} and {} Hz", texts[texts.len() - 1])
    }
}

/// What the upper plot shows, and each mode's constant with its sign (`antiresonance_header`).
pub fn antiresonance_header(j: usize, k: usize, found: &Antiresonances) -> String {
    let constants: Vec<String> = found
        .constants
        .iter()
        .enumerate()
        .map(|(r, a)| {
            let value = if found.hidden.contains(&r) {
                "0 (a node)".to_string()
            } else {
                number_with(*a, 3, false, true)
            };
            tint(&mode_role(r), &format!("mode {} {value}", r + 1), false)
        })
        .collect();
    format!(
        "<b>H<sub>{}{}</sub> with no damping</b>: each mode's term φ<sub>{}r</sub>φ<sub>{}r</sub>/(ω<sub>r</sub>² − \
         Ω²), and their sum (thick). Below its peak a term has its constant's sign (it acts as a spring), above it \
         the opposite sign (as a mass). Between two peaks, two modes whose constants share a sign pull opposite ways \
         and cancel somewhere: an antiresonance (dot). The constants: {}.",
        j + 1,
        k + 1,
        j + 1,
        k + 1,
        constants.join(", ")
    )
}

/// Each pair of neighboring peaks, then the held chain whose frequencies the antiresonances are
/// (`antiresonance_note`).
pub fn antiresonance_note(
    system: &ChainSystem,
    result: &ModalResult,
    j: usize,
    k: usize,
    found: &Antiresonances,
) -> String {
    let mut lines: Vec<String> = Vec::new();
    let (_, phi) = undamped(result);
    for &r in &found.hidden {
        let node = if phi[r][j].abs() <= phi[r][k].abs() { j } else { k };
        lines.push(format!(
            "Mode {} has a node at m{}: its term is missing, and its peak with it.",
            r + 1,
            node + 1
        ));
    }
    for p in pairs(result, found) {
        let modes = format!("Modes {} and {}", p.lower + 1, p.upper + 1);
        let count = p.zeros.len();
        if p.same {
            let place = if count == 1 {
                format!("an antiresonance at {}", hz_list(&p.zeros))
            } else {
                format!("{count} of them, at {}", hz_list(&p.zeros))
            };
            lines.push(format!(
                "{modes}: the same sign, so they cancel between their peaks: {place}."
            ));
        } else if count == 0 {
            lines.push(format!(
                "{modes}: opposite signs, so they add: no antiresonance, only a minimum between them."
            ));
        } else {
            lines.push(format!(
                "{modes}: opposite signs, yet {count} antiresonances, at {}: the other modes pull the sum through zero \
                 and back. (Opposite signs give none or two; the same sign one or three.)",
                hz_list(&p.zeros)
            ));
        }
    }
    let (lo, hi) = (j.min(k), j.max(k));
    let held: Vec<f64> = found.held.iter().copied().filter(|f| *f > 0.0).collect();
    let mut cancelled = held.clone();
    for z in &found.zeros {
        if let Some(i) = cancelled.iter().position(|c| c == z) {
            cancelled.remove(i);
        }
    }
    let paragraphs = |lines: &[String]| -> String { lines.iter().map(|l| format!("<p>{l}</p>")).collect() };
    if held.is_empty() {
        if system.n() > 1 {
            lines.push(format!(
                "No chain lies outside m{} to m{}, so there are no antiresonances.",
                lo + 1,
                hi + 1
            ));
        }
        return paragraphs(&lines);
    }
    let who = if j == k {
        format!("With m{} held still, the rest of the chain", j + 1)
    } else {
        format!(
            "With m{} and m{} both held still, the chain outside them",
            lo + 1,
            hi + 1
        )
    };
    let absorbs = format!(
        "where the outer chain takes the force, as a vibration absorber does, and m{} stands still",
        j + 1
    );
    let mut text = format!("{who} vibrates at {}", hz_list(&held));
    if cancelled.is_empty() {
        text += &format!(": the antiresonances, {absorbs}.");
    } else {
        let modes: Vec<String> = found.hidden.iter().map(|r| format!("mode {}", r + 1)).collect();
        let modes = modes.join(" and ");
        if !found.zeros.is_empty() {
            text += &format!(
                ". The one at {}, {modes}'s own frequency, cancels its peak; the rest are the antiresonances, {absorbs}.",
                hz_list(&cancelled)
            );
        } else {
            text += &format!(": {modes}'s own frequency, where the two cancel, so no antiresonance is left.");
        }
    }
    lines.push(text);
    paragraphs(&lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unwrap_is_numpys() {
        let p = [3.0, -3.0, 2.9, -3.1];
        // numpy.unwrap([3, -3, 2.9, -3.1]) = [3, 3.28318531, 2.9, 3.18318531]
        let u = unwrap(&p);
        let want = [3.0, -3.0 + 2.0 * PI, 2.9, -3.1 + 2.0 * PI];
        for (a, b) in u.iter().zip(want) {
            assert!((a - b).abs() < 1e-12, "{u:?}");
        }
    }
}
