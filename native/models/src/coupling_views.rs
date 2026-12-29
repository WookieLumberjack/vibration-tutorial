//! Modal coupling's state and views, `view_models/coupling.py`: the chain split and coupled (`couple`), the left
//! column's mode boxes and tables, the summary and the note under the results, the schematic, the Veering, Mode
//! shapes and Drive-point FRF tabs; and the Matrices tab's numbers (`course/coupling_matrices.py`'s steps), which
//! the page writes out. The trials themselves, their notes and predictions are the export's
//! (`native/data/coupling_page.json`).
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/coupling_views.rs` holds them to
//! `tests/golden/coupling_views.json`.

use faer::c64;

use crate::chain::ChainSystem;
use crate::modal::{ModalResult, frf};
use crate::modal_coupling::{
    CoupledComparison, CoupledModel, Subsystem, alone_frf, chain_dof, compare_coupled, coupled_frf, coupled_model,
    subsystems, sweep,
};
use crate::presets::presets;
use crate::sim_views::mode_role;
use crate::table::{Cell, Row, error_role, zeta_text};
use crate::text::{self, tint};
use vib_kernels::linalg::{Mat, dot, solve};

pub const TAB_VEERING: usize = 0;
pub const TAB_SHAPES: usize = 1;
pub const TAB_FRF: usize = 2;
pub const TAB_MATRICES: usize = 3;
pub const TAB_THEORY: usize = 4;
pub const FRF_FREQS: usize = 2000;
pub const SWEEP_POINTS: usize = 241; // `sweep`'s default

/// A side's color, a theme role's name (`SUB_ROLES`).
pub fn sub_role(name: &str) -> &'static str {
    if name == "A" { "sub.0" } else { "sub.1" }
}

fn sig(x: f64, digits: usize) -> String {
    text::number(x, digits)
}

/// A named chain as a state's elements (`chain`): "uniform" (the Simulation page's 4 masses), "light" (its m3 and
/// m4 a tenth, tuned to the rest), "eight" (8 uniform masses) or "absorber" (the Vibration absorber preset).
pub fn chain(kind: &str) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let system = match kind {
        "absorber" => {
            presets()
                .expect("the presets")
                .into_iter()
                .find(|p| p.name.starts_with("Vibration absorber"))
                .expect("the absorber preset")
                .system
        }
        "eight" => ChainSystem::uniform(8, 1.0, 400.0, 2.0).expect("a chain"),
        _ => {
            let mut masses = vec![1.0; 4];
            let mut springs = vec![400.0; 4];
            let mut dampers = vec![2.0; 4];
            if kind == "light" {
                // B a tenth of A, tuned to it, still C = K/200
                for i in 2..4 {
                    masses[i] = 0.1;
                    springs[i] = 40.0;
                    dampers[i] = 0.2;
                }
            }
            return (masses, springs, dampers);
        }
    };
    (
        system.masses().to_vec(),
        system.stiffness().to_vec(),
        system.damping().to_vec(),
    )
}

/// The page's state (`CouplingTrial`): a chain (for the Simulation page) and how this page splits and couples it.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct CouplingTrial {
    pub name: String,
    pub note: String,
    pub masses: Vec<f64>, // the chain; empty: the one the page follows
    pub springs: Vec<f64>,
    pub dampers: Vec<f64>,
    pub split: usize,  // A is masses 1..split
    pub mode_a: usize, // 0-based
    pub mode_b: usize,
    pub a_mass: String,    // one of A_MASSES
    pub residual: bool,    // B's residual mass added to A's oscillator
    pub sweep: String,     // what the Veering tab sweeps, one of SWEEPS
    pub frf_point: String, // where the drive-point FRF is taken, one of FRF_POINTS
    pub tab: usize,        // Veering, Mode shapes, Drive-point FRF, Matrices, Theory
}

impl Default for CouplingTrial {
    fn default() -> Self {
        Self {
            name: String::new(),
            note: String::new(),
            masses: vec![1.0; 4],
            springs: vec![400.0; 4],
            dampers: vec![2.0; 4],
            split: 2,
            mode_a: 0,
            mode_b: 0,
            a_mass: "tip".into(),
            residual: true,
            sweep: "frequency".into(),
            frf_point: "interface".into(),
            tab: TAB_VEERING,
        }
    }
}

impl CouplingTrial {
    /// The state with a named chain's elements (`**chain(kind)`).
    pub fn on(kind: &str) -> Self {
        Self::default().with_chain(chain(kind))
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

/// What every panel draws from (`Coupling`): the chain's two sides and the 2-DOF model of them, or why there's none.
pub struct Coupling {
    pub system: ChainSystem,
    pub full: ModalResult,
    pub split: usize, // A is masses 1..split; 0 if the chain can't be split
    pub a: Option<Subsystem>,
    pub b: Option<Subsystem>,
    pub mode_a: usize,
    pub mode_b: usize,
    pub a_mass: String,
    pub model: Option<CoupledModel>,
    pub comparisons: Vec<CoupledComparison>,
    pub reason: String, // why there's no model, or ""
}

/// The state's chain (or `system`, the one the page follows) split and coupled, its split and modes clipped to what
/// the chain has (`couple`).
pub fn couple(state: &CouplingTrial, full: ModalResult, system: Option<&ChainSystem>) -> Coupling {
    let system = system.cloned().unwrap_or_else(|| state.system());
    let n = system.n();
    let none = |system, full, split, a, b, mode_a, mode_b, reason: String| Coupling {
        system,
        full,
        split,
        a,
        b,
        mode_a,
        mode_b,
        a_mass: state.a_mass.clone(),
        model: None,
        comparisons: Vec::new(),
        reason,
    };
    if n < 2 {
        let reason = "Modal coupling needs two subsystems: use at least 2 masses.".to_string();
        return none(system, full, 0, None, None, 0, 0, reason);
    }
    let split = state.split.clamp(1, n - 1);
    let (a, b) = subsystems(&system, split).expect("a split inside the chain");
    let mode_a = state.mode_a.min(a.omegas.len() - 1);
    let mode_b = state.mode_b.min(b.omegas.len() - 1);
    match coupled_model(&system, split, mode_a, mode_b, &state.a_mass, state.residual) {
        Err(why) => none(system, full, split, Some(a), Some(b), mode_a, mode_b, why),
        Ok(model) => {
            let comparisons = compare_coupled(&model, &full);
            Coupling {
                system,
                full,
                split,
                a: Some(a),
                b: Some(b),
                mode_a,
                mode_b,
                a_mass: state.a_mass.clone(),
                model: Some(model),
                comparisons,
                reason: String::new(),
            }
        }
    }
}

// ------------------------------------------------------------------ the left column

/// The two mode combo boxes' items: each side's modes and their frequencies (`mode_choices`).
pub fn mode_choices(c: &Coupling) -> (Vec<String>, Vec<String>) {
    let (Some(a), Some(b)) = (&c.a, &c.b) else {
        return (Vec::new(), Vec::new());
    };
    let items = |sub: &Subsystem| -> Vec<String> {
        sub.fn_hz()
            .iter()
            .enumerate()
            .map(|(k, f)| format!("{}{}: {} Hz", sub.name, k + 1, sig(*f, 4)))
            .collect()
    };
    (items(a), items(b))
}

/// A's and B's modes on their own, with the masses a joint would feel; the mass each oscillator takes in bold
/// (`subsystem_rows`).
pub fn subsystem_rows(c: &Coupling) -> Vec<Row> {
    let (Some(a_sub), Some(b_sub)) = (&c.a, &c.b) else {
        return Vec::new();
    };
    let mut rows = Vec::new();
    for (sub, used_mode) in [(a_sub, c.mode_a), (b_sub, c.mode_b)] {
        let a = sub.name == "A";
        let used_col = if a && c.a_mass == "tip" { 5 } else { 3 };
        let tips = sub.tip_masses();
        let (fns, zetas, eff) = (sub.fn_hz(), sub.zetas(), sub.effective_masses());
        let total = sub.total_mass();
        for r in 0..sub.omegas.len() {
            let used = r == used_mode;
            let meff = eff[r];
            let rigid = sub.omegas[r] < 1e-9;
            let tip = if !a {
                "—".to_string()
            } else if !tips[r].is_finite() {
                "∞".to_string()
            } else {
                sig(tips[r], 3)
            };
            let texts = [
                format!("{}{}{}", sub.name, r + 1, if used { "  ◀" } else { "" }),
                if rigid { "0 (rigid)".into() } else { sig(fns[r], 4) },
                if rigid {
                    "—".into()
                } else {
                    format!("{:.4}", zetas[r])
                },
                sig(meff, 3),
                format!("{:.1}%", 100.0 * meff / total),
                tip,
            ];
            let cells = texts
                .into_iter()
                .enumerate()
                .map(|(col, text)| Cell {
                    text,
                    role: (col == 0).then(|| sub_role(sub.name).to_string()),
                    bold: used && (col == 0 || col == used_col),
                    tip: String::new(),
                })
                .collect();
            rows.push(Row {
                cells,
                sub: sub.name.to_string(),
                mode: r,
            });
        }
    }
    rows
}

/// " + m_residual" after A's oscillator mass, when the residual is added and isn't nothing.
fn residual_text(model: &CoupledModel, digits: usize) -> String {
    if model.residual && model.m_residual > 1e-9 {
        format!(" + {}", sig(model.m_residual, digits))
    } else {
        String::new()
    }
}

/// The two equivalent oscillators: the mode each stands for, its m, k, c, frequency and damping ratio
/// (`oscillator_rows`).
pub fn oscillator_rows(model: &CoupledModel) -> Vec<Row> {
    let res = residual_text(model, 3);
    [
        ("A", model.mode_a, &model.osc_a, sig(model.osc_a.m, 3) + &res),
        ("B", model.mode_b, &model.osc_b, sig(model.osc_b.m, 3)),
    ]
    .into_iter()
    .map(|(name, mode, osc, m_text)| {
        let texts = [
            m_text,
            sig(osc.k, 4),
            sig(osc.c, 3),
            sig(osc.fn_hz(), 4),
            if osc.k > 0.0 {
                zeta_text(osc.zeta())
            } else {
                "—".into()
            },
        ];
        let mut cells = vec![Cell::new(format!("{name}{}", mode + 1), Some(sub_role(name)))];
        cells.extend(texts.into_iter().map(|t| Cell::new(t, None)));
        Row {
            cells,
            sub: name.into(),
            mode,
        }
    })
    .collect()
}

/// The 2-DOF model's modes against the chain's they stand for (`result_rows`).
pub fn result_rows(comparisons: &[CoupledComparison]) -> Vec<Row> {
    comparisons
        .iter()
        .map(|c| {
            let error = match c.error() {
                None => Cell::new("—".into(), None),
                Some(e) => Cell::new(
                    format!("{}%", text::number_with(100.0 * e, 3, false, true)),
                    Some(error_role(e)),
                ),
            };
            Row {
                cells: vec![
                    Cell::new(c.index.to_string(), None),
                    Cell::new(sig(c.fn_hz, 4), None),
                    Cell::new(zeta_text(c.zeta), None),
                    Cell {
                        text: format!("mode {}", c.full_index),
                        role: Some(mode_role(c.full_index - 1)),
                        bold: false,
                        tip: String::new(),
                    },
                    Cell::new(sig(c.fn_full, 4), None),
                    Cell::new(zeta_text(c.zeta_full), None),
                    error,
                    Cell::new(format!("{:.3}", c.mac), (c.mac < 0.8).then_some("poor")),
                ],
                sub: String::new(),
                mode: 0,
            }
        })
        .collect()
}

/// The two modes coupled, their frequency and mass ratios, what they become, and how strongly they couple
/// (`summary`).
pub fn summary(c: &Coupling) -> String {
    let Some(model) = &c.model else {
        return tint("poor", &c.reason, true);
    };
    let (mu, ratio) = (model.mass_ratio(), model.freq_ratio());
    let [f1, f2] = model.fn_hz();
    let (fa, fb) = (model.osc_a.fn_hz(), model.osc_b.fn_hz());
    let mut tuned = "";
    if ratio.is_finite() && ratio > 0.0 {
        tuned = if ratio.ln().abs() < mu.sqrt() {
            "f<sub>B</sub>/f<sub>A</sub> is within about √μ of 1, so the modes are <b>strongly coupled</b>: each \
             coupled mode is a mix of A's and B's, and they split apart either side."
        } else {
            "The two modes are far apart compared with √μ, so they are <b>weakly coupled</b>: each coupled mode is \
             mostly A's or B's, shifted a little."
        };
    }
    format!(
        "A (m1–m{}) mode {} at {} Hz and B (m{}–m{}) mode {} at {} Hz, f<sub>B</sub>/f<sub>A</sub> = <b>{}</b>, \
         mass ratio μ = m<sub>b</sub>/m<sub>a</sub> = <b>{}</b>. Joined, they become <b>{}</b> and <b>{} Hz</b>. \
         {tuned}",
        model.split,
        model.mode_a + 1,
        sig(fa, 4),
        model.split + 1,
        model.system.n(),
        model.mode_b + 1,
        sig(fb, 4),
        sig(ratio, 3),
        sig(mu, 3),
        sig(f1, 4),
        sig(f2, 4),
    )
}

/// Whether the model bounds the chain's frequencies (Rayleigh–Ritz), and what a low MAC means (`result_note`).
pub fn result_note(c: &Coupling) -> String {
    let Some(model) = &c.model else {
        return String::new();
    };
    let (full, comparisons) = (&c.full, &c.comparisons);
    let mut note;
    if model.rayleigh_ritz() {
        note = "With the modal mass at the interface and B's residual mass, the 2-DOF model is a Rayleigh–Ritz model \
                of the chain (A's mode shape, and B's on a fixed base), so its frequencies are upper bounds of the \
                chain's lowest two"
            .to_string();
        if model.a_mass == "effective" {
            note += " (A is one mass, so its effective mass and its modal mass at the interface are the same)";
        }
        if comparisons.iter().map(|k| k.full_index).collect::<Vec<_>>() == [1, 2] {
            note += ". ";
        } else {
            let fns = model.fn_hz();
            note += &format!(
                " ({} ≥ {} Hz and {} ≥ {} Hz), not of the modes they are paired with here. ",
                sig(fns[0], 4),
                sig(full.modes[0].fn_hz(), 4),
                sig(fns[1], 4),
                sig(full.modes[1].fn_hz(), 4)
            );
        }
    } else {
        note = format!(
            "Without {} the 2-DOF model is no longer a Rayleigh–Ritz model, so its errors can have either sign. ",
            if !model.residual {
                "B's residual mass"
            } else {
                "A's modal mass at the interface"
            }
        );
    }
    if comparisons.iter().map(|k| k.mac).fold(f64::INFINITY, f64::min) < 0.8 {
        note += "A MAC well below 1: the other modes of A or B, which the 2-DOF model leaves out, take part in that \
                 chain mode. ";
    }
    note + "The chain's other modes come from the modes of A and B that are not coupled here."
}

/// A and B on their own (top) and the 2-DOF model they become (bottom) (`SchematicView`).
#[derive(Clone, Debug, PartialEq)]
pub struct SchematicView {
    pub n: usize,
    pub split: usize, // where the top row is cut (n: not cut)
    pub model: bool,  // the bottom row drawn
    pub label_a: String,
    pub label_b: String,
    pub mass_a: String, // "m<sub>a</sub> = … kg"
    pub mass_b: String,
}

pub fn schematic_view(c: &Coupling) -> SchematicView {
    let n = c.system.n();
    let Some(model) = &c.model else {
        return SchematicView {
            n,
            split: if c.split == 0 { n } else { c.split },
            model: false,
            label_a: String::new(),
            label_b: String::new(),
            mass_a: String::new(),
            mass_b: String::new(),
        };
    };
    SchematicView {
        n,
        split: c.split,
        model: true,
        label_a: format!("A{}", model.mode_a + 1),
        label_b: format!("B{}", model.mode_b + 1),
        mass_a: format!(
            "m<sub>a</sub> = {}{} kg",
            sig(model.osc_a.m, 3),
            residual_text(model, 3)
        ),
        mass_b: format!("m<sub>b</sub> = {} kg", sig(model.osc_b.m, 3)),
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
    pub style: &'static str, // "solid", "dash" or "dot"
    pub name: String,        // its legend entry, if any
}

fn curve(x: &[f64], y: Vec<f64>, role: &str, width: f64, style: &'static str, name: String) -> Curve {
    Curve {
        x: x.to_vec(),
        y,
        role: role.to_string(),
        width,
        style,
        name,
    }
}

/// The chain's frequencies and the 2-DOF model's as B's frequency or its mass is swept (`VeeringView`).
#[derive(Clone, Debug, PartialEq)]
pub struct VeeringView {
    pub kind: &'static str,
    pub curves: Vec<Curve>,
    pub x_now: f64,
    pub now: [f64; 2], // the model's two frequencies at x_now, circled
    pub x_range: (f64, f64),
    pub y_range: (f64, f64), // Hz, positive
    pub bottom: String,      // the x axis's label
    pub title: String,
    pub note: String,
}

pub const SWEEP_NOTE_FREQUENCY: &str = "Solid: the chain's natural frequencies (thick: the two the 2-DOF modes stand \
    for). Dashed: the 2-DOF model. Dotted: A's and B's modes on their own. Far from f<sub>B</sub> = f<sub>A</sub> \
    each coupled mode follows one of them. Near it the two modes <i>veer</i> apart instead of crossing, and trade \
    shapes: the mode splitting of a vibration absorber. ";
pub const SWEEP_NOTE_MASS: &str = "Solid: the chain's natural frequencies (thick: the two the 2-DOF modes stand \
    for). Dashed: the 2-DOF model. Dotted: A's and B's modes on their own, which do not change. A light B barely \
    moves A's mode; the heavier B, the more the two modes are pushed apart. The closer f<sub>B</sub>/f<sub>A</sub> \
    is to 1, the smaller the mass ratio it takes. ";

fn column<R: AsRef<[f64]>>(rows: &[R], r: usize) -> Vec<f64> {
    rows.iter().map(|row| row.as_ref()[r]).collect()
}

/// The Veering tab's curves, or why there are none (the text to show) (`veering_view`).
pub fn veering_view(c: &Coupling, kind: &str) -> Result<VeeringView, String> {
    veering_view_with(c, kind, SWEEP_POINTS)
}

/// `veering_view` with the sweep's points given (a test's fewer).
pub fn veering_view_with(c: &Coupling, kind: &str, points: usize) -> Result<VeeringView, String> {
    let Some(model) = &c.model else {
        return Err(c.reason.clone());
    };
    let s = sweep(model, kind, points)?;
    let paired: Vec<usize> = c.comparisons.iter().map(|k| k.full_index - 1).collect();
    let modes = s.full.first().map_or(0, Vec::len);
    let mut curves: Vec<Curve> = (0..modes)
        .map(|r| {
            curve(
                &s.x,
                column(&s.full, r),
                &mode_role(r),
                if paired.contains(&r) { 3.0 } else { 1.5 },
                "solid",
                if r == 0 {
                    "chain (every mode)".into()
                } else {
                    String::new()
                },
            )
        })
        .collect();
    for r in 0..2 {
        curves.push(curve(
            &s.x,
            column(&s.two_dof, r),
            "strong",
            2.0,
            "dash",
            if r == 0 { "2-DOF model".into() } else { String::new() },
        ));
    }
    curves.push(curve(
        &s.x,
        s.f_a.clone(),
        sub_role("A"),
        2.0,
        "dot",
        format!("A{} alone", model.mode_a + 1),
    ));
    curves.push(curve(
        &s.x,
        s.f_b.clone(),
        sub_role("B"),
        2.0,
        "dot",
        format!("B{} alone", model.mode_b + 1),
    ));
    let all: Vec<f64> = s.two_dof.iter().flatten().copied().collect();
    let max = all.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let min = all.iter().copied().fold(f64::INFINITY, f64::min);
    let fa_min = s.f_a.iter().copied().fold(f64::INFINITY, f64::min);
    let top = 1.4 * max.max(1e-9);
    let bottom = min.min(fa_min).max(1e-9) / 1.4;
    let (note, bottom_label, title);
    if s.kind == "frequency" {
        let gap = gap_at_tuning(&s.x, &s.two_dof, s.f_a[0]);
        note = SWEEP_NOTE_FREQUENCY.to_string()
            + &gap.map_or(String::new(), |gap| {
                format!(
                    "At f<sub>B</sub> = f<sub>A</sub> the 2-DOF modes are {}% of f<sub>A</sub> apart; two oscillators \
                     tuned exactly are √μ = {}% apart, whatever μ. ",
                    sig(100.0 * gap, 3),
                    sig(100.0 * model.mass_ratio().sqrt(), 3)
                )
            });
        bottom_label = "f<sub>B</sub> / f<sub>A</sub> (B's springs scaled)".to_string();
        title = format!("μ = {} fixed", sig(model.mass_ratio(), 3));
    } else {
        note = SWEEP_NOTE_MASS.to_string();
        bottom_label = "μ = m<sub>b</sub> / m<sub>a</sub> (all of B scaled)".to_string();
        title = format!("f<sub>B</sub> / f<sub>A</sub> = {} fixed", sig(model.freq_ratio(), 3));
    }
    Ok(VeeringView {
        kind: s.kind,
        curves,
        x_now: s.x_now,
        now: model.fn_hz(),
        x_range: (s.x[0], s.x[s.x.len() - 1]),
        y_range: (bottom, top),
        bottom: bottom_label,
        title,
        note: note + "Circles: the current parameters.",
    })
}

/// NumPy's `interp`: `x` ascending, clamped at the ends.
fn interp(at: f64, x: &[f64], y: &[f64]) -> f64 {
    if at <= x[0] {
        return y[0];
    }
    let last = x.len() - 1;
    if at >= x[last] {
        return y[last];
    }
    let i = x.partition_point(|&v| v <= at) - 1;
    let t = (at - x[i]) / (x[i + 1] - x[i]);
    y[i] + t * (y[i + 1] - y[i])
}

/// (f₂ − f₁)/f_A where f_B = f_A, if the sweep reaches it (`gap_at_tuning`).
pub fn gap_at_tuning(x: &[f64], two_dof: &[[f64; 2]], f_a: f64) -> Option<f64> {
    if !(x[0] <= 1.0 && 1.0 <= x[x.len() - 1]) {
        return None;
    }
    let lx: Vec<f64> = x.iter().map(|v| v.ln()).collect();
    let f1 = interp(0.0, &lx, &column(two_dof, 0));
    let f2 = interp(0.0, &lx, &column(two_dof, 1));
    Some((f2 - f1) / f_a)
}

/// One 2-DOF mode drawn on the chain, over the chain's mode it stands for (`ShapePanel`).
#[derive(Clone, Debug, PartialEq)]
pub struct ShapePanel {
    pub x: Vec<f64>,     // 0 (the ground), 1 … n
    pub chain: Vec<f64>, // the chain's mode, its largest entry ±1
    pub model: Vec<f64>, // the 2-DOF mode on the chain, signed to match
    pub role: String,    // the chain mode's color
    pub chain_name: String,
    pub model_name: String,
    pub title: String,
    pub split_at: f64, // where the split line is drawn
}

/// The Mode shapes tab's two panels (`shapes_view`).
pub fn shapes_view(c: &Coupling) -> Vec<ShapePanel> {
    let Some(model) = &c.model else {
        return Vec::new();
    };
    let n = model.system.n();
    let x: Vec<f64> = (0..=n).map(|i| i as f64).collect();
    let mut panels = Vec::new();
    for (r, k) in c.comparisons.iter().enumerate() {
        let truth = &c.full.modes[k.full_index - 1].shape;
        let mut red: Vec<f64> = (0..n).map(|i| model.shapes.at(i, r)).collect();
        if dot(&red, truth) < 0.0 {
            red.iter_mut().for_each(|v| *v = -*v);
        }
        let eta_max = model.eta.at(0, r).abs().max(model.eta.at(1, r).abs());
        let (ua, ub) = (model.eta.at(0, r) / eta_max, model.eta.at(1, r) / eta_max);
        let err = k.error().map_or("—".to_string(), |e| {
            format!("{}%", text::number_with(100.0 * e, 3, false, true))
        });
        let title = if ua.abs() > 1e-12 {
            let phase = if ua * ub > 0.0 { "in phase" } else { "in opposite phase" };
            format!(
                "2-DOF mode {}: m<sub>a</sub> and m<sub>b</sub> {phase} (u<sub>b</sub>/u<sub>a</sub> = {}) · error \
                 {err}, MAC {:.3}",
                r + 1,
                sig(ub / ua, 3),
                k.mac
            )
        } else {
            format!(
                "2-DOF mode {}: m<sub>a</sub> still · error {err}, MAC {:.3}",
                r + 1,
                k.mac
            )
        };
        let top = truth.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let mut chain = vec![0.0];
        chain.extend(truth.iter().map(|v| v / top));
        let mut drawn = vec![0.0];
        drawn.extend(red);
        panels.push(ShapePanel {
            x: x.clone(),
            chain,
            model: drawn,
            role: mode_role(k.full_index - 1),
            chain_name: format!("chain mode {}: {} Hz", k.full_index, sig(k.fn_full, 4)),
            model_name: format!("2-DOF mode {}: {} Hz", r + 1, sig(k.fn_hz, 4)),
            title,
            split_at: model.split as f64 + 0.5,
        });
    }
    panels
}

/// The drive-point receptance at A's tip or B's: the chain, the 2-DOF model, and A and B alone (`FrfView`).
#[derive(Clone, Debug, PartialEq)]
pub struct FrfView {
    pub freqs: Vec<f64>,    // Hz
    pub curves: Vec<Curve>, // |X/F|, m/N
    pub lines: Vec<f64>,    // the 2-DOF model's frequencies, Hz
    pub title: String,
}

/// NumPy's `geomspace(lo, hi, n)`.
fn geomspace(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    let (a, b) = (lo.log10(), hi.log10());
    (0..n)
        .map(|i| {
            if i == 0 {
                lo
            } else if i == n - 1 {
                hi
            } else {
                10f64.powf(a + (b - a) * i as f64 / (n - 1) as f64)
            }
        })
        .collect()
}

/// The Drive-point FRF tab's frequencies: `points` from a fifth of the lowest mode to 1.5 times the highest, the
/// modes' own added (`np.unique`).
pub fn frf_freqs(c: &Coupling, model: &CoupledModel, points: usize) -> (Vec<f64>, f64, f64) {
    let mut reference: Vec<f64> = c.full.modes.iter().map(|m| m.fn_hz()).filter(|f| *f > 0.0).collect();
    reference.extend(model.fn_hz().into_iter().filter(|f| *f > 0.0));
    let (lo, hi) = if reference.is_empty() {
        (0.1, 10.0)
    } else {
        (
            0.2 * reference.iter().copied().fold(f64::INFINITY, f64::min),
            1.5 * reference.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        )
    };
    let mut f = geomspace(lo, hi, points);
    f.extend(reference.into_iter().filter(|r| *r > lo && *r < hi));
    f.sort_by(f64::total_cmp);
    f.dedup();
    (f, lo, hi)
}

/// The Drive-point FRF tab, or None with no model (`frf_view`).
pub fn frf_view(c: &Coupling, point: &str) -> Option<FrfView> {
    frf_view_with(c, point, FRF_FREQS)
}

/// `frf_view` with its points given (a test's fewer).
pub fn frf_view_with(c: &Coupling, point: &str, points: usize) -> Option<FrfView> {
    let model = c.model.as_ref()?;
    let dof = chain_dof(model, point);
    let (f, lo, hi) = frf_freqs(c, model, points);
    let x = format!("x{} / F{}", dof + 1, dof + 1);
    let n = c.system.n();
    let abs = |h: Vec<c64>| -> Vec<f64> { h.iter().map(|v| v.norm()).collect() };
    let chain: Vec<c64> = frf(&c.system, &f, dof).iter().map(|row| row[dof]).collect();
    let curves = vec![
        curve(&f, abs(chain), "strong", 2.0, "solid", format!("chain: {x}")),
        curve(
            &f,
            abs(coupled_frf(model, &f, point).expect("a point")),
            "force",
            2.0,
            "dash",
            if point == "free" {
                format!("2-DOF: {x}")
            } else {
                "2-DOF: u<sub>a</sub> / F".into()
            },
        ),
        curve(
            &f,
            abs(alone_frf(model, &f, "A").expect("a side")),
            sub_role("A"),
            1.5,
            "dot",
            format!("A alone at m{} (B removed)", model.split),
        ),
        curve(
            &f,
            abs(alone_frf(model, &f, "B").expect("a side")),
            sub_role("B"),
            1.5,
            "dot",
            format!("B alone at m{n} (A removed, base on ground)"),
        ),
    ];
    let place = if point == "interface" {
        "A's tip (the interface)"
    } else {
        "B's tip (the free end)"
    };
    let lines = model.fn_hz().into_iter().filter(|fr| lo < *fr && *fr < hi).collect();
    Some(FrfView {
        freqs: f,
        curves,
        lines,
        title: format!("Force at m{}, {place} · dotted lines: 2-DOF fₙ", dof + 1),
    })
}

// ------------------------------------------------------------------ the Matrices tab's numbers

/// What `course/coupling_matrices.py`'s steps work out on the way from the chain to the 2-DOF model; the page writes
/// the steps out around them.
#[derive(Clone)]
pub struct MatrixSteps {
    pub psi_a: Vec<f64>, // A's mode scaled to 1 at its tip (at its largest if the tip is still)
    pub gm_a: f64,       // its generalized mass
    pub tip: f64,        // φ_tip, the mass-normalized mode's
    pub peak: usize,     // B's mode's largest entry, within B
    pub psi_b: Vec<f64>, // B's mode scaled to 1 there
    pub gm_b: f64,
    pub rhs: Vec<f64>,    // k_{j+1} e₁
    pub r: Vec<f64>,      // the influence vector
    pub part_b: Vec<f64>, // m_i r_i φ_i
    pub gamma: f64,       // Γ
    pub m_tip: f64,       // 1/φ_tip²
    pub psi_mr: f64,      // ψ̃ᵀ M_B r
    pub gamma_a: f64,     // A's own participation
    pub t: Mat,           // the Rayleigh–Ritz shapes, N × 2
    pub tm: Mat,          // TᵀMT
    pub tk: Mat,          // TᵀKT
    pub same: bool,       // they are the 2-DOF model's M and K
}

fn transpose(a: &Mat) -> Mat {
    let mut t = Mat::zeros(a.cols, a.rows);
    for i in 0..a.rows {
        for j in 0..a.cols {
            t.set(j, i, a.at(i, j));
        }
    }
    t
}

/// NumPy's `allclose(a, b, rtol, atol)`.
fn allclose(a: &Mat, b: &Mat, rtol: f64, atol: f64) -> bool {
    (0..a.rows).all(|i| (0..a.cols).all(|j| (a.at(i, j) - b.at(i, j)).abs() <= atol + rtol * b.at(i, j).abs()))
}

fn mat_max(a: &Mat) -> f64 {
    (0..a.rows)
        .flat_map(|i| (0..a.cols).map(move |j| (i, j)))
        .map(|(i, j)| a.at(i, j))
        .fold(f64::NEG_INFINITY, f64::max)
}

/// The Matrices tab's numbers (`matrices_html`'s).
pub fn matrix_steps(model: &CoupledModel) -> MatrixSteps {
    let system = &model.system;
    let (j, n) = (model.split, system.n());
    let (a, b) = (&model.a, &model.b);
    let (ra, rb) = (model.mode_a, model.mode_b);
    let (m, _, k) = system.matrices();
    let phi_a = a.mode(ra);
    let phi_b = b.mode(rb);
    let diag = |x: &Mat| -> Vec<f64> { (0..x.rows).map(|i| x.at(i, i)).collect() };
    let mb_diag = diag(&b.m);
    let quad = |x: &Mat, v: &[f64], w: &[f64]| -> f64 {
        let mut out = vec![0.0; x.rows];
        x.mul_add(w, &mut out);
        dot(v, &out)
    };
    let tip = phi_a[j - 1];
    let top_a = phi_a.iter().fold(0.0f64, |s, v| s.max(v.abs()));
    let psi_a: Vec<f64> = phi_a
        .iter()
        .map(|v| if tip.abs() > 1e-12 { v / tip } else { v / top_a })
        .collect();
    let gm_a = quad(&a.m, &psi_a, &psi_a);
    let mut peak = 0;
    for (i, v) in phi_b.iter().enumerate() {
        if v.abs() > phi_b[peak].abs() {
            peak = i;
        }
    }
    let psi_b: Vec<f64> = phi_b.iter().map(|v| v / phi_b[peak]).collect();
    let gm_b = quad(&b.m, &psi_b, &psi_b);
    let kj = system.stiffness()[j];
    let mut rhs = vec![0.0; n - j];
    rhs[0] = kj;
    let r = if kj > 0.0 {
        let x = solve(b.k.clone(), Mat::from_rows(n - j, 1, rhs.clone()));
        (0..n - j).map(|i| x.at(i, 0)).collect()
    } else {
        vec![1.0; n - j]
    };
    let part_b: Vec<f64> = (0..n - j).map(|i| mb_diag[i] * r[i] * phi_b[i]).collect();
    let gamma: f64 = part_b.iter().sum();
    let m_tip = a.tip_masses()[ra];
    let psi_mr = quad(&b.m, &psi_b, &r);
    let gamma_a = a.participation()[ra];
    let mut t = Mat::zeros(n, 2);
    for (i, v) in psi_a.iter().enumerate() {
        t.set(i, 0, if tip.abs() > 1e-12 { *v } else { 0.0 });
    }
    let gb = b.participation()[rb];
    for i in 0..n - j {
        let rel = gb * phi_b[i];
        t.set(j + i, 0, r[i] - rel);
        t.set(j + i, 1, rel);
    }
    let tt = transpose(&t);
    let tm = tt.matmul(&m).matmul(&t);
    let tk = tt.matmul(&k).matmul(&t);
    let same =
        allclose(&tm, &model.m, 0.0, 1e-9 * 1f64.max(mat_max(&m))) && allclose(&tk, &model.k, 1e-9, 1e-9 * mat_max(&k));
    MatrixSteps {
        psi_a,
        gm_a,
        tip,
        peak,
        psi_b,
        gm_b,
        rhs,
        r,
        part_b,
        gamma,
        m_tip,
        psi_mr,
        gamma_a,
        t,
        tm,
        tk,
        same,
    }
}
