//! Substructuring's state and views, `view_models/cms.py`: the chain cut and reduced (`reduce`), the left column's
//! method buttons, kept-mode boxes, summary and tables, the schematic, the Modes & FRF tab, the Basis tab and the
//! Compare methods tab. The Matrices tab is the page's, written from the model; the Time response and Back expansion
//! tabs are live runs (`cms_response`, `back_expansion`). The trials themselves, their notes and predictions are the
//! export's (`native/data/cms_page.json`).
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/cms_views.rs` holds them to
//! `tests/golden/cms_views.json`.

use crate::chain::ChainSystem;
use crate::forcing::ForceKind;
use crate::modal::{ModalResult, frf};
use crate::oscillator::{TWO_PI, geomspace};
use crate::sim_views::mode_role;
use crate::substructure::{
    CmsModel, ComponentMode, METHODS, ModeComparison, Substructure, compare_modes, component_mode_synthesis,
    component_modes, kept_ranges, method_name, method_short, reduced_frf,
};
use crate::table::{Cell, Row, error_role, zeta_text};
use crate::text::{self, tint};

pub const TAB_MODES: usize = 0;
pub const TAB_TIME: usize = 1;
pub const TAB_RECOVERY: usize = 2;
pub const TAB_COMPARE: usize = 3;
pub const TAB_BASIS: usize = 4;
pub const TAB_MATRICES: usize = 5;
pub const TAB_THEORY: usize = 6;
pub const CB: &str = "craig-bampton";
pub const SUB_NAMES: [char; 8] = crate::substructure::SUBSTRUCTURE_NAMES;
pub const SUB_COLORS: usize = 4; // every theme's substructure colors
pub const FRF_FREQS: usize = 2000;
pub const ERROR_FLOOR: f64 = 1e-9; // relative; smaller errors (exact models) are drawn at this level on the log plot
pub const WORDS_UP_TO: usize = 5; // masses whose marks are spelled out

/// Substructure s's color, a theme role's name; the colors repeat, never next door (`sub_role`).
pub fn sub_role(s: usize) -> String {
    format!("sub.{}", s % SUB_COLORS)
}

/// A substructure's index from its letter.
pub fn sub_index(name: char) -> usize {
    SUB_NAMES.iter().position(|&c| c == name).unwrap_or(0)
}

fn sig(x: f64) -> String {
    text::number(x, 3)
}

fn sig4(x: f64) -> String {
    text::number(x, 4)
}

fn signed(x: f64) -> String {
    text::number_with(x, 3, false, true)
}

/// The course's uniform chain of `n` masses as a state's elements; `floating`: its first two springs gone (`chain`).
pub fn chain(n: usize, floating: bool) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut springs = vec![400.0; n];
    if floating {
        for k in springs.iter_mut().take(2) {
            *k = 0.0;
        }
    }
    (vec![1.0; n], springs, vec![2.0; n])
}

/// The page's state (`CmsTrial`): a chain (for the Simulation page) and how this page cuts and reduces it.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct CmsTrial {
    pub name: String,
    pub note: String,
    pub masses: Vec<f64>, // the chain; empty: the one the page follows
    pub springs: Vec<f64>,
    pub dampers: Vec<f64>,
    pub interfaces: Vec<usize>,   // 0-based interface masses
    pub kept: Vec<usize>,         // modes kept per substructure, the last repeated
    pub method: String,           // one of METHODS
    pub tab: usize, // Modes & FRF, Time response, Back expansion, Compare methods, Basis, Matrices, Theory
    pub force: Option<ForceKind>, // a trial's force on its tab's tip (Time response or Back expansion)
    pub tune: usize, // a trial's harmonic force at this mode (1-based) of the full chain
    pub mode: usize, // the comparison table's row a trial selects (1-based), 0 to leave it
}

impl Default for CmsTrial {
    fn default() -> Self {
        let (masses, springs, dampers) = chain(8, false);
        Self {
            name: String::new(),
            note: String::new(),
            masses,
            springs,
            dampers,
            interfaces: Vec::new(),
            kept: vec![1],
            method: CB.into(),
            tab: TAB_MODES,
            force: None,
            tune: 0,
            mode: 0,
        }
    }
}

impl CmsTrial {
    /// The modes kept in each of `count` substructures, the last repeated (`kept_in`).
    pub fn kept_in(&self, count: usize) -> Vec<usize> {
        if self.kept.is_empty() {
            return vec![0; count];
        }
        (0..count).map(|s| self.kept[s.min(self.kept.len() - 1)]).collect()
    }

    pub fn with_chain(self, (masses, springs, dampers): (Vec<f64>, Vec<f64>, Vec<f64>)) -> Self {
        Self {
            masses,
            springs,
            dampers,
            ..self
        }
    }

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

// ------------------------------------------------------------------ the numbers

/// What every panel draws from (`Cms`): the chain cut and reduced, or why there's no model.
#[derive(Clone)]
pub struct Cms {
    pub system: ChainSystem,
    pub full: ModalResult,
    pub method: String,
    pub interfaces: Vec<usize>,      // those that fit the chain
    pub ranges: Vec<(usize, usize)>, // the fewest and most modes each substructure can keep
    pub kept: Vec<usize>,            // the state's, fitted to them
    pub model: Option<CmsModel>,
    pub comparisons: Vec<ModeComparison>,
    pub components: Vec<ComponentMode>,
    pub reason: String, // why there's no model, or ""
}

/// The state's cuts that fit the chain, the fewest and most modes each substructure can keep with its method, and
/// its modes kept fitted to them (`fit`).
pub fn fit(state: &CmsTrial, system: &ChainSystem) -> (Vec<usize>, Vec<(usize, usize)>, Vec<usize>) {
    let n = system.n();
    let mut interfaces: Vec<usize> = state.interfaces.iter().copied().filter(|&i| i + 1 < n).collect();
    interfaces.sort_unstable();
    interfaces.dedup();
    let ranges = kept_ranges(system, &interfaces, &state.method).unwrap_or_default();
    let kept = state
        .kept_in(ranges.len())
        .iter()
        .zip(&ranges)
        .map(|(&k, &(lo, hi))| k.clamp(lo, hi))
        .collect();
    (interfaces, ranges, kept)
}

/// The state's chain (or `system`, the one the page follows) cut and reduced, its cuts and modes kept fitted to what
/// the chain has (`reduce`).
pub fn reduce(state: &CmsTrial, full: ModalResult, system: Option<&ChainSystem>) -> Cms {
    let system = system.cloned().unwrap_or_else(|| state.system());
    let (interfaces, ranges, kept) = fit(state, &system);
    let mut c = Cms {
        system,
        full,
        method: state.method.clone(),
        interfaces,
        ranges,
        kept,
        model: None,
        comparisons: Vec::new(),
        components: Vec::new(),
        reason: String::new(),
    };
    match component_mode_synthesis(&c.system, &c.interfaces, &c.kept, &state.method) {
        Ok(model) => {
            c.comparisons = compare_modes(&model, &c.full);
            c.components = component_modes(&model, &c.full);
            c.model = Some(model);
        }
        Err(why) => c.reason = why,
    }
    c
}

// ------------------------------------------------------------------ the left column

/// What changes with the method: the two preset buttons, and the components' table's title (`MethodText`).
#[derive(Clone, Debug, PartialEq)]
pub struct MethodText {
    pub fewest: String,
    pub fewest_tip: String,
    pub most: String,
    pub most_tip: String,
    pub components_title: String,
}

pub fn method_text(method: &str) -> MethodText {
    let free = method != CB;
    let (fewest, fewest_tip) = if free {
        (
            "Fewest modes",
            "Keep only the rigid-body modes (none in A): the residual flexibility stands in for every other mode.",
        )
    } else {
        (
            "Guyan (0 modes)",
            "Keep no fixed-interface modes: only the boundary DOFs remain (static condensation).",
        )
    };
    let (most, most_tip) = if method == "macneal" {
        (
            "All modes",
            "Keep as many free-interface modes as there are interior DOFs. MacNeal is still not exact: the \
             discarded modes' mass is dropped.",
        )
    } else {
        (
            "All modes (exact)",
            "Keep every mode there is room for: no reduction, so the result must be exact.",
        )
    };
    MethodText {
        fewest: fewest.into(),
        fewest_tip: fewest_tip.into(),
        most: most.into(),
        most_tip: most_tip.into(),
        components_title: format!(
            "<b>Substructures on their own</b> (boundary masses {}), and the coupled mode each one becomes",
            if free { "free" } else { "held fixed" }
        ),
    }
}

/// One "Modes kept in X" box: its label, range, value, tooltip and what it keeps (`KeptRow`).
#[derive(Clone, Debug, PartialEq)]
pub struct KeptRow {
    pub label: String, // tinted
    pub lo: usize,
    pub hi: usize,
    pub value: usize,
    pub tip: String,
    pub info: String, // the kept modes' frequencies, and the next
}

pub fn kept_rows(c: &Cms) -> Vec<KeptRow> {
    let free = c.method != CB;
    c.ranges
        .iter()
        .zip(&c.kept)
        .enumerate()
        .map(|(s, (&(lo, hi), &value))| {
            let name = SUB_NAMES[s];
            let tip = if free {
                format!(
                    "Number of free-interface modes of {name} kept in the reduced model (lowest first). Rigid-body \
                     modes are always kept, so a floating substructure keeps at least one."
                )
            } else {
                format!(
                    "Number of fixed-interface normal modes of {name} kept in the reduced model (lowest first). 0 = \
                     Guyan (static) condensation of that substructure."
                )
            };
            let info = c
                .model
                .as_ref()
                .and_then(|m| m.substructures.get(s))
                .map(kept_text)
                .unwrap_or_default();
            KeptRow {
                label: tint(&sub_role(s), &format!("Modes kept in {name}:"), true),
                lo,
                hi,
                value,
                tip,
                info,
            }
        })
        .collect()
}

/// A substructure's kept modes' frequencies, its rigid ones, and the next it could keep (`kept_text`).
pub fn kept_text(sub: &Substructure) -> String {
    if sub.ni() == 0 {
        return "no interior DOFs".into();
    }
    let freqs: Vec<String> = sub
        .omegas
        .iter()
        .map(|w| w / TWO_PI)
        .map(|f| if f > 1e-9 { sig(f) } else { "0".into() })
        .collect();
    let mut kept = freqs[..sub.n_kept].join(", ");
    if kept.is_empty() {
        kept = "none".into();
    }
    let rigid = if sub.n_rigid > 0 {
        format!(", {} rigid", sub.n_rigid)
    } else {
        String::new()
    };
    let next = if sub.n_kept < sub.omegas.len() {
        format!("  (next: {} Hz)", freqs[sub.n_kept])
    } else {
        String::new()
    };
    format!("kept: {kept}{}{rigid}{next}", if sub.n_kept > 0 { " Hz" } else { "" })
}

/// The first of the largest |x| (Python's `max(..., key=abs, default=0.0)`).
fn worst(xs: impl Iterator<Item = f64>) -> f64 {
    xs.fold(None, |best: Option<f64>, x| match best {
        Some(b) if x.abs() <= b.abs() => Some(b),
        _ => Some(x),
    })
    .unwrap_or(0.0)
}

/// The reduced model's size and coordinates, what kind of reduction it is, and its largest errors (`summary`).
pub fn summary(c: &Cms) -> String {
    let Some(model) = &c.model else {
        return tint("poor", &c.reason, true);
    };
    let n = model.system.n();
    let coords: Vec<String> = model
        .labels
        .iter()
        .map(|l| match l.strip_prefix("q_") {
            Some(rest) => format!("q<sub>{rest}</sub>"),
            None => l.clone(),
        })
        .collect();
    let fewest = model.n_modal() == model.substructures.iter().map(|s| s.n_rigid).sum::<usize>();
    let mut kind = if !model.free() {
        if fewest {
            "Guyan (static) condensation: no fixed-interface modes kept.".to_string()
        } else if model.n_red() == n {
            "All fixed-interface modes kept: no reduction, so the result is exact.".into()
        } else {
            String::new()
        }
    } else if model.method == "rubin" {
        if fewest {
            format!(
                "{}; the residual flexibility stands in for the rest.",
                if model.n_modal() > 0 {
                    "Fewest modes: only rigid-body modes kept"
                } else {
                    "No modes kept"
                }
            )
        } else if model.n_red() == n {
            "All the modes there is room for: no reduction, so the result is exact.".into()
        } else {
            String::new()
        }
    } else {
        let mut k = format!(
            "The boundary DOFs have no mass and are condensed out, so the model has <b>{} modes</b>. ",
            model.omegas.len()
        );
        if model.n_red() == n {
            k += "Not exact even now: the mass of the discarded modes is dropped.";
        }
        k
    };
    if model.substructures.len() == 1 {
        kind = format!(
            "No cut: the whole chain is one substructure, and the tip is its only boundary DOF. {}{kind}",
            if model.free() {
                "Its free-interface modes are the chain's own modes, so the kept ones are exact, and the residual \
                 flexibility adds the static response of the rest. "
            } else {
                "Its modes with the tip held, plus the static shape of a tip displacement. "
            }
        );
    }
    let err = worst(c.comparisons.iter().filter_map(ModeComparison::error));
    let err_zeta = worst(c.comparisons.iter().filter_map(ModeComparison::zeta_error));
    let n_red = model.n_red();
    format!(
        "{} reduced model: <b>{n_red} DOF{}</b> instead of {n} ({} modal + {} boundary): [{}]. {kind} Largest \
         frequency error: {}; damping ratio: {}.",
        model.name(),
        if n_red != 1 { "s" } else { "" },
        model.n_modal(),
        model.boundary.len(),
        coords.join(", "),
        tint(error_role(err), &format!("{}%", signed(100.0 * err)), true),
        tint(error_role(err_zeta), &format!("{}%", signed(100.0 * err_zeta)), true),
    )
}

fn comparison_bound(method: &str) -> &'static str {
    match method {
        "craig-bampton" => {
            "Never negative: Craig–Bampton is a Rayleigh–Ritz method, so it can only over-estimate stiffness."
        }
        "rubin" => "Never negative: Rubin's method is a Rayleigh–Ritz method, so it can only over-estimate stiffness.",
        _ => {
            "Either sign in principle: MacNeal drops the residual mass, so it is not a Rayleigh–Ritz method and gives \
             no bound."
        }
    }
}

/// The comparison table's headers and their tooltips, for the method (`comparison_headers`).
pub fn comparison_headers(method: &str) -> (Vec<String>, Vec<String>) {
    let (m, name) = (method_short(method), method_name(method));
    let headers = vec![
        "Mode".into(),
        "fₙ true\n[Hz]".into(),
        format!("fₙ {m}\n[Hz]"),
        "Error".into(),
        "ζ true".into(),
        format!("ζ {m}"),
        "MAC".into(),
    ];
    let tips = vec![
        "Mode number, ordered by frequency".into(),
        "Natural frequency of the full N-DOF model (Kφ = ω²Mφ)".into(),
        format!(
            "Natural frequency of the {name} reduced model (K̂φ̂ = ω²M̂φ̂). Blank when the reduced model has fewer \
             modes than this mode number."
        ),
        format!(
            "<p>(f<sub>{m}</sub> − f<sub>true</sub>) / f<sub>true</sub>. {}</p>",
            comparison_bound(method)
        ),
        "Exact damping ratio of the full model (from its damped eigenvalue λ: −Re λ / |λ|)".into(),
        "Exact damping ratio of the reduced model M̂p̈ + Ĉṗ + K̂p = 0. Colored by its error relative to ζ true, which \
         can have either sign. With stiffness-proportional damping it tracks the frequency error; with \
         non-proportional damping it can be much worse."
            .into(),
        format!(
            "Modal assurance criterion between the true shape φ and the recovered {m} shape Tφ̂: (φᵀx)² / (φᵀφ · \
             xᵀx). 1 = identical shape, 0 = unrelated."
        ),
    ];
    (headers, tips)
}

fn cell(text: impl Into<String>, role: Option<&str>) -> Cell {
    Cell::new(text.into(), role)
}

/// The reduced model's modes against the chain's: frequency, damping ratio, their errors and the MAC
/// (`comparison_rows`).
pub fn comparison_rows(c: &Cms) -> Vec<Row> {
    c.comparisons
        .iter()
        .enumerate()
        .map(|(r, k)| {
            let missing = k.fn_red.is_none();
            let grey = missing.then_some("grey");
            let error = if missing {
                cell("not in model", grey)
            } else {
                match k.error() {
                    None => cell("—", None),
                    Some(err) => cell(format!("{}%", signed(100.0 * err)), Some(error_role(err))),
                }
            };
            let zeta = if missing {
                cell("—", grey)
            } else if let Some(ze) = k.zeta_error() {
                let mut z = cell(zeta_text(k.zeta_red), Some(error_role(ze)));
                z.tip = format!("{}% vs ζ true", signed(100.0 * ze));
                z
            } else {
                cell(zeta_text(k.zeta_red), None)
            };
            let mode = mode_role(r);
            Row {
                cells: vec![
                    cell(k.index.to_string(), Some(&mode)),
                    cell(sig4(k.fn_true), grey),
                    cell(k.fn_red.map_or("—".into(), sig4), grey),
                    error,
                    cell(zeta_text(k.zeta_true), grey),
                    zeta,
                    cell(k.mac.map_or("—".into(), |m| format!("{m:.3}")), grey),
                ],
                sub: String::new(),
                mode: r,
            }
        })
        .collect()
}

pub const COMPONENT_HEADERS: [&str; 7] = [
    "Mode",
    "fₙ alone [Hz]",
    "ζ alone",
    "Kept",
    "Becomes",
    "fₙ [Hz]",
    "Share",
];

/// The components' table's header tooltips: its modes are free or held at the boundary (`component_tips`).
pub fn component_tips(method: &str) -> [&'static str; 7] {
    if method != CB {
        [
            "Free-interface mode r of substructure A, B, ...",
            "Natural frequency of the substructure on its own, with its boundary masses free: Kφ = ω²Mφ over all its \
             DOFs (the interface mass split half and half). 0 = rigid body.",
            "Exact damping ratio of the substructure on its own (boundary free), from the damped eigenvalues of its \
             M, C, K",
            "Whether this mode is one of the free-interface modes kept in the reduced model. Rigid-body modes are \
             always kept.",
            "The mode of the full, coupled chain that this component mode contributes most to",
            "Natural frequency of that coupled mode: compare with fₙ alone to see how coupling through the interface \
             shifts it",
            "Fraction of the coupled mode's kinetic energy carried by this component mode. The free modes of a \
             substructure describe any motion of it, so each coupled mode's motion there is a sum of free modes with \
             amplitudes q; mode r holds q_r² of its kinetic energy (rigid-body modes included). Summed over all \
             substructures the shares make 100%.",
        ]
    } else {
        [
            "Fixed-interface mode r of substructure A, B, ...",
            "<p>Natural frequency of the substructure on its own, with its boundary masses held fixed: K<sub>ii</sub> \
             φ = ω² M<sub>ii</sub> φ</p>",
            "<p>Exact damping ratio of the substructure on its own (boundary held), from the damped eigenvalues of \
             M<sub>ii</sub>, C<sub>ii</sub>, K<sub>ii</sub></p>",
            "Whether this mode is one of the fixed-interface modes kept in the reduced model",
            "The mode of the full, coupled chain that this component mode contributes most to",
            "Natural frequency of that coupled mode: compare with fₙ alone to see how coupling through the interface \
             shifts it",
            "Fraction of the coupled mode's strain energy carried by this component mode. Each coupled mode is \
             written in Craig–Bampton coordinates (fixed-interface amplitudes q plus boundary motion); component \
             mode r holds ω_r² q_r² of its energy ω². Well below 100% means the coupled mode mixes several component \
             modes and boundary motion.",
        ]
    }
}

/// Each substructure's own modes, whether kept, and the coupled mode each one becomes (`component_rows`).
pub fn component_rows(c: &Cms) -> Vec<Row> {
    c.components
        .iter()
        .map(|k| {
            let rigid = k.fn_hz < 1e-9;
            let role = sub_role(sub_index(k.substructure));
            let becomes = mode_role(k.closest - 1);
            Row {
                cells: vec![
                    cell(format!("{}{}", k.substructure, k.index), Some(&role)),
                    cell(if rigid { "0 (rigid)".into() } else { sig4(k.fn_hz) }, None),
                    cell(if rigid { "—".into() } else { zeta_text(k.zeta) }, None),
                    if k.kept {
                        cell("yes", None)
                    } else {
                        cell("no", Some("grey"))
                    },
                    cell(format!("mode {}", k.closest), Some(&becomes)),
                    cell(sig4(k.closest_fn_hz), None),
                    cell(format!("{:.0}%", 100.0 * k.share), None),
                ],
                sub: k.substructure.to_string(),
                mode: k.index - 1,
            }
        })
        .collect()
}

/// What the components' table shows, for the method, and a substructure with no interior (`component_note`).
pub fn component_note(c: &Cms) -> String {
    let Some(model) = &c.model else {
        return String::new();
    };
    let empty: Vec<String> = model
        .substructures
        .iter()
        .filter(|s| s.ni() == 0)
        .map(|s| s.name.to_string())
        .collect();
    let mut note = String::new();
    if !empty.is_empty() {
        note = format!(
            "{} has no interior masses, so it is kept as its physical boundary DOFs, with no modes of its own. ",
            empty.join(" and ")
        );
    }
    if c.components.is_empty() {
        return note;
    }
    if model.free() {
        return note
            + &format!(
                "Each substructure's free modes include its interface masses, so the interface moves in every one of \
                 them. A floating substructure (B) has a rigid-body mode at 0 Hz: it carries B's share of every low \
                 coupled mode, and is always kept. The {} model keeps the <i>kept</i> rows as its modal coordinates \
                 q, and the residual flexibility of the others ties them to the boundary DOFs.",
                model.name()
            );
    }
    note + "Coupling through the interface shifts each substructure's modes and mixes them: a share well below 100% \
            means the coupled mode is built from several component modes plus boundary motion. The Craig–Bampton \
            model keeps the <i>kept</i> rows as its modal coordinates q and lets the boundary DOFs do the coupling."
}

/// A substructure's band on the schematic, around its elements, and its label (`Band`).
#[derive(Clone, Debug, PartialEq)]
pub struct Band {
    pub x0: f64,
    pub x1: f64,
    pub y0: f64,
    pub y1: f64,
    pub role: String,
    pub label: String,
    pub above: bool, // the label above its left edge, else below its right
}

/// The chain with its substructures banded and its boundary masses outlined (`SchematicView`).
#[derive(Clone, Debug, PartialEq)]
pub struct SchematicView {
    pub n: usize,
    pub bands: Vec<Band>,
    pub springs: Vec<String>, // each spring's color, its substructure's
    pub boundary: Vec<usize>, // 0-based boundary masses
    pub marks: Vec<String>,   // each mass's mark, boundary or interior, as HTML (none without a model)
}

pub fn schematic_view(c: &Cms) -> SchematicView {
    let n = c.system.n();
    let Some(model) = &c.model else {
        return SchematicView {
            n,
            bands: Vec::new(),
            springs: vec!["structure".into(); n],
            boundary: Vec::new(),
            marks: Vec::new(),
        };
    };
    let mut owner = vec![0; n];
    let many = model.substructures.len() > 2;
    let mut bands = Vec::new();
    for (s, sub) in model.substructures.iter().enumerate() {
        for &e in &sub.elements {
            owner[e] = s;
        }
        let left = if s == 0 { 0.0 } else { sub.boundary[0] as f64 + 1.0 };
        let right = sub.boundary[sub.boundary.len() - 1] as f64 + 1.0;
        let (y0, y1) = if s % 2 == 0 { (-0.62, 0.45) } else { (-0.55, 0.52) }; // overlap at the interface
        let kind = if sub.free { "free" } else { "clamped" };
        let label = if many {
            format!("{}: keep {} of {}", sub.name, sub.n_kept, sub.ni())
        } else {
            format!(
                "{}: {} interior, keep {} {kind} mode{}",
                sub.name,
                sub.ni(),
                sub.n_kept,
                if sub.n_kept != 1 { "s" } else { "" }
            )
        };
        bands.push(Band {
            x0: left - 0.3,
            x1: right + 0.3,
            y0,
            y1,
            role: sub_role(s),
            label,
            above: s % 2 == 0,
        });
    }
    let words = n <= WORDS_UP_TO;
    let marks = (0..n)
        .map(|i| {
            let b = model.boundary.contains(&i);
            match (b, words) {
                (true, true) => "boundary",
                (true, false) => "x<sub>b</sub>",
                (false, true) => "interior",
                (false, false) => "x<sub>i</sub>",
            }
            .to_string()
        })
        .collect();
    SchematicView {
        n,
        bands,
        springs: owner.iter().map(|&s| sub_role(s)).collect(),
        boundary: model.boundary.clone(),
        marks,
    }
}

// ------------------------------------------------------------------ the tabs

/// One curve (`Curve`).
#[derive(Clone, Debug, PartialEq)]
pub struct Curve {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub role: String,
    pub width: f64,
    pub style: &'static str,  // "solid", "dash" or "dot"
    pub name: String,         // its legend entry, if any
    pub symbol: &'static str, // its markers' shape ("o", "s", "t"), if any
    pub filled: bool,         // its markers filled in its color, else outlined
}

impl Curve {
    pub fn new(x: Vec<f64>, y: Vec<f64>, role: impl Into<String>) -> Self {
        Self {
            x,
            y,
            role: role.into(),
            width: 2.0,
            style: "solid",
            name: String::new(),
            symbol: "",
            filled: true,
        }
    }
}

/// One mode of the chain, true and reduced, and a substructure's own mode over it (`ShapeView`).
#[derive(Clone, Debug, PartialEq)]
pub struct ShapeView {
    pub n: usize,
    pub interfaces: Vec<f64>, // where the interface lines go (mass numbers)
    pub curves: Vec<Curve>,   // true, then reduced and the component's where there are
    pub title: String,
}

fn grounded(y: &[f64]) -> Vec<f64> {
    std::iter::once(0.0).chain(y.iter().copied()).collect()
}

/// Mode r (0-based) of the chain beside the reduced model's, and component mode `component` (an index into
/// `c.components`) over it if it becomes this mode; None with no such mode (`shape_view`).
pub fn shape_view(c: &Cms, r: usize, component: Option<usize>) -> Option<ShapeView> {
    let k = c.comparisons.get(r)?;
    let model = c.model.as_ref();
    let n = k.shape_true.len();
    let xs: Vec<f64> = (0..=n).map(|i| i as f64).collect();
    let interfaces = model.map_or(Vec::new(), |m| {
        m.boundary[..m.boundary.len() - 1]
            .iter()
            .map(|&b| b as f64 + 1.0)
            .collect()
    });
    let mut curves = vec![Curve {
        width: 3.0,
        name: format!("Mode {} true: {} Hz", k.index, sig4(k.fn_true)),
        symbol: "s",
        ..Curve::new(xs.clone(), grounded(&k.shape_true), mode_role(r))
    }];
    let title = match (&k.shape_red, k.fn_red) {
        (Some(red), Some(fn_red)) => {
            let short = model.map_or("reduced", CmsModel::short_name);
            curves.push(Curve {
                style: "dash",
                name: format!("Mode {} {short}: {} Hz", k.index, sig4(fn_red)),
                symbol: "o",
                filled: false,
                ..Curve::new(xs.clone(), grounded(red), "strong")
            });
            let err = k.error().map_or("—".into(), |e| format!("{}%", signed(100.0 * e)));
            format!("Mode {}: error {err}, MAC {:.3}", k.index, k.mac.unwrap_or(f64::NAN))
        }
        _ => format!("Mode {} is not in the reduced model", k.index),
    };
    if let Some(comp) = component.and_then(|i| c.components.get(i))
        && comp.closest == k.index
    {
        let mut x: Vec<f64> = comp.dofs.iter().map(|&d| d as f64 + 1.0).collect();
        let mut y = comp.shape.clone();
        if comp.substructure == SUB_NAMES[0] {
            x.insert(0, 0.0); // A starts at the ground
            y.insert(0, 0.0);
        }
        let free = model.is_some_and(CmsModel::free);
        curves.push(Curve {
            width: 3.0,
            style: "dot",
            name: format!(
                "{}{} alone, boundary {}: {} Hz ({:.0}% of mode {})",
                comp.substructure,
                comp.index,
                if free { "free" } else { "held" },
                sig4(comp.fn_hz),
                100.0 * comp.share,
                comp.closest
            ),
            symbol: "t",
            ..Curve::new(x, y, sub_role(sub_index(comp.substructure)))
        });
    }
    Some(ShapeView {
        n,
        interfaces,
        curves,
        title,
    })
}

/// The receptances at the tip and each interface for a force at the tip, the chain's and the reduced model's
/// (`FrfView`).
#[derive(Clone, Debug, PartialEq)]
pub struct FrfView {
    pub freqs: Vec<f64>,    // Hz
    pub curves: Vec<Curve>, // |X/F|, m/N
    pub lines: Vec<f64>,    // the reduced model's frequencies, Hz
    pub span: (f64, f64),   // Hz
    pub title: String,
}

pub fn frf_view(c: &Cms) -> FrfView {
    frf_view_with(c, FRF_FREQS)
}

/// `frf_view` on a grid of `points` (the fixture's is coarser).
pub fn frf_view_with(c: &Cms, points: usize) -> FrfView {
    let (system, model) = (&c.system, c.model.as_ref());
    let tip = system.n() - 1;
    let fns: Vec<f64> = c.full.modes.iter().map(|m| m.fn_hz()).filter(|&f| f > 0.0).collect();
    let (lo, hi) = if fns.is_empty() {
        (0.1, 10.0)
    } else {
        (
            0.2 * fns.iter().copied().fold(f64::INFINITY, f64::min),
            1.5 * fns.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        )
    };
    let mut peaks: Vec<f64> = c
        .full
        .modes
        .iter()
        .filter_map(|m| m.damped.as_ref().map(|d| d.fd_hz()))
        .collect();
    if let Some(m) = model {
        peaks.extend(m.fn_hz().into_iter().filter(|&f| f > 0.0));
    }
    let mut f = geomspace(lo, hi, points);
    f.extend(&fns);
    f.extend(peaks.into_iter().filter(|&p| lo < p && p < hi));
    f.sort_by(f64::total_cmp);
    f.dedup_by(|x, last| *x - *last <= 1e-9 * *x); // an exact model's fₙ, the chain's to round-off: one
    let h = frf(system, &f, tip);
    let hr = model.map(|m| reduced_frf(m, &f, tip));
    let mut dofs = vec![tip];
    if let Some(m) = model {
        dofs.extend(&m.boundary[..m.boundary.len() - 1]);
    }
    let mut curves = Vec::new();
    for &d in &dofs {
        let at = if d == tip { "tip" } else { "interface" };
        curves.push(Curve {
            name: format!("x{} ({at}) true", d + 1),
            ..Curve::new(
                f.clone(),
                h.iter().map(|row| row[d].norm()).collect(),
                format!("mass.{d}"),
            )
        });
        if let (Some(m), Some(hr)) = (model, &hr) {
            let role = if d == tip {
                "strong".to_string()
            } else {
                format!("mass.{d}")
            };
            curves.push(Curve {
                style: "dash",
                name: format!("x{} {}", d + 1, m.short_name()),
                ..Curve::new(f.clone(), hr.iter().map(|row| row[d].norm()).collect(), role)
            });
        }
    }
    let lines = model.map_or(Vec::new(), |m| {
        m.fn_hz().into_iter().filter(|&x| lo < x && x < hi).collect()
    });
    let short = model.map_or("reduced", CmsModel::short_name);
    FrfView {
        freqs: f,
        curves,
        lines,
        span: (lo, hi),
        title: format!(
            "Force at m{} (tip) · solid: full model · dashed: {short} · dotted: {short} fₙ",
            tip + 1
        ),
    }
}

/// One column of T drawn along the chain (`BasisColumn`).
#[derive(Clone, Debug, PartialEq)]
pub struct BasisColumn {
    pub title: String,
    pub role: String,
    pub y: Vec<f64>, // from the ground (0) to the tip
    pub y_range: (f64, f64),
}

/// Every column of the reduced model's T (`BasisView`).
#[derive(Clone, Debug, PartialEq)]
pub struct BasisView {
    pub header: String, // tinted
    pub n: usize,
    pub boundary: Vec<f64>, // where the boundary lines go (mass numbers)
    pub columns: Vec<BasisColumn>,
}

/// Every column of the reduced model's T as a shape along the chain; None with no model (`basis_view`).
pub fn basis_view(c: &Cms) -> Option<BasisView> {
    let model = c.model.as_ref()?;
    let n = model.system.n();
    let detail = if model.free() {
        "Modal columns q start from the substructures' own <i>free</i> modes, with the part that the boundary \
         columns already describe taken out, so they are zero at every boundary mass (and outside their \
         substructure). Boundary columns x<sub>b</sub> are residual attachment modes: the static deflection under a \
         force at that boundary mass, using only the flexibility of the discarded modes, scaled to 1 there and 0 at \
         the other boundary masses. That is why x<sub>b</sub> stays a physical displacement. Compare them with \
         Craig–Bampton's straight-line constraint modes."
    } else {
        "Modal columns q are the substructures' own clamped modes (zero outside their substructure and at every \
         boundary mass). Boundary columns x<sub>b</sub> are constraint modes: 1 at that boundary mass, 0 at the \
         others, and the static shape in between. That is why x<sub>b</sub> stays a physical displacement."
    };
    let n_red = model.n_red();
    let header = format!(
        "<b>The reduced model's basis ({}):</b> x = T [q; x<sub>b</sub>]. Each of the {n_red} columns of T is one \
         shape over the whole chain, and every motion the reduced model can make is a combination of these {n_red} \
         shapes (the full model has {n}). {}",
        model.name(),
        tint("muted", detail, false)
    );
    let mut columns = Vec::new();
    for (col, label) in model.labels.iter().enumerate() {
        let t: Vec<f64> = (0..n).map(|i| model.t.at(i, col)).collect();
        if let Some(rest) = label.strip_prefix("q_") {
            let name = rest.chars().next().unwrap_or('A');
            let number = &rest[name.len_utf8()..];
            let sub = &model.substructures[sub_index(name)];
            let k: usize = number.parse::<usize>().unwrap_or(1) - 1;
            let f = sub.omegas[k] / TWO_PI;
            let what = if !model.free() {
                format!("clamped mode {number} ({} Hz)", sig(f))
            } else if f < 1e-9 {
                format!("free mode {number}, rigid body, minus its boundary part")
            } else {
                format!("free mode {number} ({} Hz) minus its boundary part", sig(f))
            };
            let peak = t.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            columns.push(BasisColumn {
                title: format!("q<sub>{rest}</sub>: {name}'s {what}"),
                role: sub_role(sub_index(name)),
                y: grounded(&t.iter().map(|v| v / peak).collect::<Vec<_>>()),
                y_range: (-1.15, 1.15),
            });
        } else {
            let kind = if model.free() {
                "residual attachment"
            } else {
                "constraint"
            };
            let (low, top) = t
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
            columns.push(BasisColumn {
                title: format!("{label}: {kind} mode ({label} = 1, others held)"),
                role: "strong".into(),
                y: grounded(&t),
                y_range: ((1.1 * low).min(-0.1), (1.1 * top).max(1.15)),
            });
        }
    }
    Some(BasisView {
        header,
        n,
        boundary: model.boundary.iter().map(|&b| b as f64 + 1.0).collect(),
        columns,
    })
}

/// The same cut reduced by all three methods: each model now (or why there's none) and each mode's error as more
/// modes are kept (`Methods`).
#[derive(Clone)]
pub struct Methods {
    pub full: ModalResult,
    pub current: Vec<Option<CmsModel>>,      // one a method, in METHODS' order
    pub errors: Vec<Vec<f64>>,               // each one's relative frequency error of each true mode (NaN: not in it)
    pub reasons: Vec<String>,                // why a method has no model, or ""
    pub sweeps: Vec<Vec<(usize, Vec<f64>)>>, // each method's (coordinates, errors) as it keeps more
}

/// The relative frequency error of each true mode; NaN where the model has no such mode (`_errors`).
fn errors(model: &CmsModel, full: &ModalResult) -> Vec<f64> {
    compare_modes(model, full)
        .iter()
        .map(|k| k.error().unwrap_or(f64::NAN))
        .collect()
}

/// From the fewest modes to all of them, one more at a time, taking turns between substructures (`_sweep`).
pub fn sweep_configs(ranges: &[(usize, usize)]) -> Vec<Vec<usize>> {
    let mut kept: Vec<usize> = ranges.iter().map(|r| r.0).collect();
    let mut configs = vec![kept.clone()];
    while kept.iter().zip(ranges).any(|(k, r)| *k < r.1) {
        for (s, r) in ranges.iter().enumerate() {
            if kept[s] < r.1 {
                kept[s] += 1;
                configs.push(kept.clone());
            }
        }
    }
    configs
}

/// Each method with this cut and as many modes kept in each substructure as the page keeps (a method that can't keep
/// so few says why), and its sweep (`methods`).
pub fn methods(c: &Cms) -> Methods {
    let (system, full) = (&c.system, &c.full);
    let mut out = Methods {
        full: full.clone(),
        current: Vec::new(),
        errors: Vec::new(),
        reasons: Vec::new(),
        sweeps: Vec::new(),
    };
    for method in METHODS {
        let ranges = kept_ranges(system, &c.interfaces, method).unwrap_or_default();
        let (model, reason) = match component_mode_synthesis(system, &c.interfaces, &c.kept, method) {
            Ok(m) => (Some(m), String::new()),
            Err(why) => (None, why),
        };
        out.errors.push(
            model
                .as_ref()
                .map_or(vec![f64::NAN; full.modes.len()], |m| errors(m, full)),
        );
        out.current.push(model);
        out.reasons.push(reason);
        let points = sweep_configs(&ranges)
            .iter()
            .filter_map(|config| component_mode_synthesis(system, &c.interfaces, config, method).ok())
            .map(|swept| (swept.n_red(), errors(&swept, full)))
            .collect();
        out.sweeps.push(points);
    }
    out
}

/// The Compare methods table's headers (`METHODS_HEADERS`).
pub fn methods_headers() -> Vec<String> {
    let mut h = vec!["Mode".to_string(), "fₙ true [Hz]".into()];
    h.extend(METHODS.iter().map(|m| format!("{} error", method_short(m))));
    h
}

/// Its error columns' tooltips (`METHODS_TIPS`).
pub fn methods_tips() -> Vec<String> {
    METHODS
        .iter()
        .map(|m| {
            format!(
                "<p>(f − f<sub>true</sub>) / f<sub>true</sub> for the {} model with the same interfaces and the same \
                 number of modes kept in each substructure as on the left</p>",
                method_name(m)
            )
        })
        .collect()
}

pub fn methods_rows(m: &Methods) -> Vec<Row> {
    m.full
        .modes
        .iter()
        .enumerate()
        .map(|(r, mode)| {
            let role = mode_role(r);
            let mut cells = vec![cell((r + 1).to_string(), Some(&role)), cell(sig4(mode.fn_hz()), None)];
            for (model, err) in m.current.iter().zip(&m.errors) {
                cells.push(match model {
                    None => cell("—", Some("grey")),
                    Some(model) if r >= model.omegas.len() => cell("not in model", Some("grey")),
                    Some(_) if err[r].is_nan() => cell("—", None),
                    Some(_) => cell(format!("{}%", signed(100.0 * err[r])), Some(error_role(err[r]))),
                });
            }
            Row {
                cells,
                sub: String::new(),
                mode: r,
            }
        })
        .collect()
}

pub fn methods_header(m: &Methods) -> String {
    let sizes: Vec<usize> = m.current.iter().flatten().map(CmsModel::n_red).collect();
    let macneal = &m.current[2];
    let mut out = "<b>Three methods, same cut, same modes kept</b> (as set on the left). ".to_string();
    if let Some(first) = sizes.first() {
        out += &format!("Each reduced model has {first} coordinates. ");
    }
    if let Some(mac) = macneal {
        out += &format!(
            "MacNeal's boundary coordinates have no mass, so it has only {} modes. ",
            mac.omegas.len()
        );
    }
    for (method, reason) in METHODS.iter().zip(&m.reasons) {
        if !reason.is_empty() {
            out += &format!(
                "<br>{}",
                tint("poor", &format!("{}: {reason}", method_name(method)), false)
            );
        }
    }
    out
}

/// How a mode's error converges as each method keeps more modes (`ConvergenceView`).
#[derive(Clone, Debug, PartialEq)]
pub struct ConvergenceView {
    pub curves: Vec<Curve>, // each method's |error| in %, by the reduced model's size
    pub now: Vec<Curve>,    // each method's settings now: one point, a large open circle
    pub ticks: Vec<usize>,  // the sizes swept
    pub title: String,
}

pub const CONVERGENCE_NOTE: &str = "Each curve starts from the fewest modes (none for Craig–Bampton; B's rigid-body \
     mode for the free-interface methods) and adds one mode at a time, taking turns between the substructures. Large \
     open circles: the settings on the left. Errors below 10⁻⁷% (exact models) are drawn at 10⁻⁷%. Select a mode in \
     the table on the left to plot it.";

/// How true mode r's (0-based) error converges as each method keeps more modes; None with no such mode
/// (`convergence_view`).
pub fn convergence_view(m: &Methods, r: usize) -> Option<ConvergenceView> {
    let mode = m.full.modes.get(r)?;
    let (mut curves, mut now) = (Vec::new(), Vec::new());
    for (i, method) in METHODS.iter().enumerate() {
        let role = format!("method.{method}");
        let pts: Vec<(f64, f64)> = m.sweeps[i]
            .iter()
            .filter(|(_, e)| !e[r].is_nan())
            .map(|(n, e)| (*n as f64, 100.0 * e[r].abs().max(ERROR_FLOOR)))
            .collect();
        if !pts.is_empty() {
            curves.push(Curve {
                name: method_name(method).into(),
                symbol: "o",
                ..Curve::new(
                    pts.iter().map(|p| p.0).collect(),
                    pts.iter().map(|p| p.1).collect(),
                    role.clone(),
                )
            });
        }
        if let Some(model) = &m.current[i]
            && r < model.omegas.len()
            && !m.errors[i][r].is_nan()
        {
            let y = 100.0 * m.errors[i][r].abs().max(ERROR_FLOOR);
            now.push(Curve {
                symbol: "o",
                filled: false,
                ..Curve::new(vec![model.n_red() as f64], vec![y], role)
            });
        }
    }
    let sizes: Vec<usize> = m.sweeps.iter().flatten().map(|(n, _)| *n).collect();
    let ticks = match (sizes.iter().min(), sizes.iter().max()) {
        (Some(&lo), Some(&hi)) => (lo..=hi).collect(),
        _ => Vec::new(),
    };
    Some(ConvergenceView {
        curves,
        now,
        ticks,
        title: format!(
            "Mode {} ({} Hz): error as more modes are kept",
            r + 1,
            sig4(mode.fn_hz())
        ),
    })
}
