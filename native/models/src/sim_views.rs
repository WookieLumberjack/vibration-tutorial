//! What the Simulation & modal analysis page's panels show: `view_models/simulation.py`, which this mirrors (its
//! docstring lists the panels). Each is plain data, colors as theme roles' names.
//!
//! - `mode_entries`: the modes by the method picked, as rows the table, the shapes, the phasors, the release and the
//!   tune and fit combos share; `table_view` and `modal_note`, the modal table and the note under it;
//! - `frf_view` and `friction_view`: the Frequency response tab's curves (a force's receptance or the ground's
//!   transmissibility, the chain without its absorber dashed, friction's describing function dash-dot);
//! - `plot_curves` and `plot_rows`: the strip chart's curves in the coordinates picked, and its rows;
//! - `energy_state`, `store_stride`, `clock_text`.

use faer::c64;

use crate::Result;
use crate::chain::ChainSystem;
use crate::describing::{friction_frf, friction_transmissibility};
use crate::forcing::{ForceKind, ForceSettings};
use crate::modal::{ModalResult, frf, modal_analysis, modal_energies, transmissibility};
use crate::oscillator::geomspace;
use crate::sim_trials::{COORD_ENERGY, COORD_FORCES, COORD_MODAL};
use crate::text::number as sig;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Classical,
    StateSpace,
}

impl Method {
    /// The method's combo text (`simulation.Method`'s values).
    pub fn text(self) -> &'static str {
        match self {
            Method::Classical => "Classical: N real modes (undamped Kφ = ω²Mφ)",
            Method::StateSpace => "State-space: 2N complex modes (damped ż = Az)",
        }
    }
}

pub const MODE_COLORS: usize = 8;

/// Mode r's color (0-based), a theme role's name: the theme's mode colors in turn.
pub fn mode_role(r: usize) -> String {
    format!("mode.{}", r % MODE_COLORS)
}

/// One row of the modes (`simulation.ModeEntry`).
#[derive(Clone, Debug, PartialEq)]
pub struct ModeEntry {
    pub key: String,            // "Mode 2" or "λ3"
    pub shape: Vec<c64>,        // largest |entry| 1 (real for classical)
    pub spin: i32,              // +1 / −1: turns as e^{±iωt}; 0 if it doesn't swing
    pub freq_hz: f64,           // to tune or fit to; 0 if none
    pub color: String,          // a theme role's name
    pub legend: Option<String>, // None hides it (a pair's conjugate)
    pub state0: Vec<f64>,       // the real [x, v] a release starts from, largest |x| 1
}

impl ModeEntry {
    /// Offered in the tune and fit combos (not a rigid mode or a conjugate).
    pub fn listed(&self) -> bool {
        self.freq_hz > 0.0 && self.legend.is_some()
    }
}

/// The modes by `method`, as the same rows (`simulation.mode_entries`).
pub fn mode_entries(result: &ModalResult, method: Method) -> Vec<ModeEntry> {
    if method == Method::Classical {
        return result
            .modes
            .iter()
            .enumerate()
            .map(|(r, m)| ModeEntry {
                key: format!("Mode {}", m.index),
                shape: m.shape.iter().map(|&x| c64::new(x, 0.0)).collect(),
                spin: 1,
                freq_hz: m.fn_hz(),
                color: mode_role(r),
                legend: Some(format!("Mode {}: {} Hz", m.index, sig(m.fn_hz(), 3))),
                state0: m.shape.iter().copied().chain(m.shape.iter().map(|_| 0.0)).collect(),
            })
            .collect();
    }
    let mut entries = Vec::new();
    let mut group: i64 = -1;
    for m in &result.complex_modes {
        let first = m.conjugate.is_none_or(|c| c > m.index);
        if first {
            group += 1;
        }
        let legend = if m.is_oscillatory() {
            first.then(|| format!("λ{},{}: {} Hz", m.index, m.conjugate.unwrap_or(0), sig(m.fd_hz(), 3)))
        } else {
            Some(format!("λ{}: {}", m.index, time_constant_text(m.eigenvalue.re)))
        };
        entries.push(ModeEntry {
            key: format!("λ{}", m.index),
            shape: m.shape.clone(),
            spin: if m.is_oscillatory() {
                m.eigenvalue.im.signum() as i32
            } else {
                0
            },
            freq_hz: if m.is_oscillatory() { m.fd_hz() } else { 0.0 },
            color: mode_role(group as usize),
            legend,
            // x(t) = Re(ψ e^{λt}) needs x₀ = Re ψ and v₀ = Re λψ, the same for ψ and its conjugate
            state0: m.state_vector.iter().map(|x| x.re).collect(),
        });
    }
    entries
}

/// A real eigenvalue as its decay's time constant τ = −1/λ.
pub fn time_constant_text(root: f64) -> String {
    if root.abs() < 1e-9 {
        "rigid (τ = ∞)".into()
    } else {
        format!("τ = {} s", sig(-1.0 / root, 3))
    }
}

/// ψ e^{±iθ}: a mode's complex amplitudes at phase θ (still if it doesn't swing).
pub fn rotate(entry: &ModeEntry, theta: f64) -> Vec<c64> {
    let turn = c64::new(theta.cos(), f64::from(entry.spin) * theta.sin());
    entry.shape.iter().map(|s| s * turn).collect()
}

/// The state [x, v] (m, m/s) a mode's release starts from, the mass moving most at `amplitude_mm`.
pub fn release_state(entry: &ModeEntry, amplitude_mm: f64) -> Vec<f64> {
    entry.state0.iter().map(|s| s * amplitude_mm * 1e-3).collect()
}

pub const CLASSICAL_HEADERS: [&str; 6] = ["Mode", "fₙ [Hz]", "ζ modal", "ζ exact", "f damped", "ζ friction"];
pub const CLASSICAL_TIPS: [&str; 6] = [
    "Mode number (ordered by undamped natural frequency)",
    "Undamped natural frequency: Kφ = ω²Mφ",
    "Modal damping ratio φᵀCφ / (2ωₙ) using the undamped (mass-normalized) mode shape. Exact only for \
     proportional damping.",
    "Exact damping ratio from the complex eigenvalue λ of the state matrix: -Re(λ)/|λ|",
    "Damped natural frequency Im(λ)/2π, in Hz",
    "<p>Equivalent viscous damping ratio of the Coulomb friction, for the mode vibrating with the <i>Initial \
     displacement</i> below at the mass that moves most.</p><p>Friction takes a fixed amplitude ΔA per cycle out of \
     the mode (4F<sub>f</sub>/k for a single mass), whatever its size; a damper with ratio ζ takes about 2πζA. \
     Matching the two gives ζ = ΔA / 2πA, the energy-equivalent damper c<sub>eq</sub> = 4F<sub>f</sub>/πωX. It \
     falls as the amplitude grows: friction damps small motions most.</p><p>Add it to ζ exact for the total. It \
     assumes the motion stays in the mode shape, which friction, being nonlinear, only roughly allows.</p>",
];
pub const FRICTION_COLUMN: usize = 5;
pub const STATE_SPACE_HEADERS: [&str; 5] = ["λ #", "λ [1/s]", "|λ|/2π [Hz]", "ζ", "f damped"];
pub const STATE_SPACE_TIPS: [&str; 5] = [
    "Eigenvalue number: all 2N eigenvalues of the state matrix A, ordered by |λ|. λ* marks the complex conjugate \
     of another row.",
    "<p>Eigenvalue of A. Re(λ) = σ is the decay rate, Im(λ) = ±ω<sub>d</sub> the oscillation frequency. \
     Oscillatory eigenvalues come in conjugate pairs; real ones are non-oscillatory.</p>",
    "Natural frequency ωₙ = |λ| (for a real eigenvalue this is only a decay rate)",
    "Damping ratio -Re(λ)/|λ|, exact for any damping",
    "Damped frequency |Im(λ)|/2π, in Hz. For a real eigenvalue: its decay time constant τ = -1/λ",
];

/// The modal table (`simulation.TableView`).
#[derive(Clone, Debug, PartialEq)]
pub struct TableView {
    pub headers: Vec<&'static str>,
    pub tips: Vec<&'static str>,
    pub rows: Vec<Vec<String>>,
    pub colors: Vec<String>, // each row's first cell's color, a theme role
    pub hidden: Vec<usize>,  // columns not shown (friction's without friction)
}

/// ζ to four places, as the Python's `f"{z:.4f}"`.
fn ratio(z: f64) -> String {
    if z.is_nan() { "nan".into() } else { format!("{z:.4}") }
}

/// The modal table: `friction_zeta` (a value a mode, or None) fills the classical table's friction column.
pub fn table_view(result: &ModalResult, method: Method, friction_zeta: Option<&[f64]>) -> TableView {
    let colors = mode_entries(result, method).into_iter().map(|e| e.color).collect();
    let mut rows = Vec::new();
    if method == Method::Classical {
        for (r, mode) in result.modes.iter().enumerate() {
            let d = mode.damped.as_ref();
            rows.push(vec![
                mode.index.to_string(),
                sig(mode.fn_hz(), 4),
                if mode.zeta_modal.is_nan() {
                    "rigid".into()
                } else {
                    ratio(mode.zeta_modal)
                },
                d.map_or("overdamped".into(), |d| ratio(d.zeta())),
                d.map_or("—".into(), |d| sig(d.fd_hz(), 4)),
                match friction_zeta {
                    Some(z) if !z[r].is_nan() => ratio(z[r]),
                    _ => "—".into(),
                },
            ]);
        }
        return TableView {
            headers: CLASSICAL_HEADERS.to_vec(),
            tips: CLASSICAL_TIPS.to_vec(),
            rows,
            colors,
            hidden: if friction_zeta.is_none() {
                vec![FRICTION_COLUMN]
            } else {
                Vec::new()
            },
        };
    }
    for m in &result.complex_modes {
        let lam = m.eigenvalue;
        if m.is_oscillatory() {
            let conj = m.conjugate.filter(|&c| c < m.index);
            rows.push(vec![
                conj.map_or(m.index.to_string(), |c| format!("{} = λ{c}*", m.index)),
                format!(
                    "{} {} {}i",
                    sig(lam.re, 4),
                    if lam.im < 0.0 { '−' } else { '+' },
                    sig(lam.im.abs(), 4)
                ),
                sig(m.fn_hz(), 4),
                ratio(m.zeta()),
                sig(m.fd_hz(), 4),
            ]);
        } else {
            rows.push(vec![
                m.index.to_string(),
                sig(lam.re, 4),
                "—".into(),
                "real".into(),
                time_constant_text(lam.re),
            ]);
        }
    }
    TableView {
        headers: STATE_SPACE_HEADERS.to_vec(),
        tips: STATE_SPACE_TIPS.to_vec(),
        rows,
        colors,
        hidden: Vec::new(),
    }
}

/// The note under the modal table: proportional or not, what the method gives, friction left out
/// (`simulation.modal_note`).
pub fn modal_note(system: &ChainSystem, result: &ModalResult, method: Method) -> String {
    let mut notes: Vec<String> = Vec::new();
    let n = system.n();
    if method == Method::StateSpace {
        notes.push(format!(
            "State-space form: N = {n} second-order equations → 2N = {} first-order ones, so 2N eigenvalues. \
             Oscillatory ones come in conjugate pairs λ, λ* that together make one real motion x(t) = 2 Re(ψ \
             e<sup>λt</sup>).",
            2 * n
        ));
        notes.push(if result.is_proportional() {
            "Damping is <b>proportional</b>, so every ψ is real (phases 0° or 180°).".into()
        } else {
            "Damping is <b>non-proportional</b>, so the ψ are complex: the masses peak at different times (select a \
             row to see the phases)."
                .into()
        });
    } else if result.is_proportional() {
        notes.push(
            "Damping is <b>proportional</b>: it does not couple the undamped modes, so the modes are real and ζ \
             modal = ζ exact."
                .into(),
        );
    } else {
        notes.push(format!(
            "Damping is <b>non-proportional</b>: it couples the undamped modes (coupling index {:.2}; 0 = none, 1 = \
             strong). The exact damped modes are complex (masses peak at different times) and ζ modal is an \
             approximation.",
            result.coupling
        ));
    }
    if method == Method::Classical && system.has_friction() {
        notes.push(
            "Friction is nonlinear, so the modes leave it out; <i>ζ friction</i> is its equivalent damping at the \
             initial displacement below, larger for smaller motions."
                .into(),
        );
    }
    notes.push("<a href='#background'>Why?</a>".into());
    let roots = result.overdamped_roots();
    if method == Method::Classical && !roots.is_empty() {
        let list: Vec<String> = roots.iter().map(|r| sig(*r, 3)).collect();
        notes.push(format!(
            "Non-oscillatory (overdamped) roots λ = {} 1/s.",
            list.join(", ")
        ));
    }
    notes.join(" ")
}

pub const UNDAMPED: f64 = 1e-9; // a mode's ζ at most this is undamped: its fₙ is left off the FRF grid
pub const FRF_POINTS: usize = 1500;
pub const FRICTION_POINTS: usize = 600;

fn sorted_unique(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(f64::total_cmp);
    v.dedup();
    v
}

/// Log-spaced FRF frequencies (Hz) spanning the modes, and every peak (`simulation.frequency_grid`).
pub fn frequency_grid(result: &ModalResult, points: usize) -> Vec<f64> {
    let all: Vec<f64> = result.modes.iter().map(|m| m.fn_hz()).collect();
    let top = all.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b)).max(1e-300);
    let kept: Vec<f64> = all.iter().copied().filter(|&f| f > 1e-6 * top).collect();
    let (lo, hi) = if kept.is_empty() {
        (0.1, 10.0)
    } else {
        (
            0.2 * kept.iter().fold(f64::INFINITY, |a, &b| a.min(b)),
            2.5 * kept.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b)),
        )
    };
    let mut f = geomspace(lo, hi, points);
    for m in &result.modes {
        if let Some(d) = &m.damped
            && d.zeta() > UNDAMPED
            && lo < d.fd_hz()
            && d.fd_hz() < hi
        {
            f.push(d.fd_hz());
        }
    }
    for m in &result.modes {
        let fn_hz = m.fn_hz();
        if kept.contains(&fn_hz) && m.zeta_modal > UNDAMPED {
            f.push(fn_hz);
        }
    }
    for m in &result.modes {
        let fn_hz = m.fn_hz();
        if kept.contains(&fn_hz) && m.zeta_modal.partial_cmp(&UNDAMPED) != Some(std::cmp::Ordering::Greater) {
            f.push(fn_hz * (1.0 - 1e-6));
            f.push(fn_hz * (1.0 + 1e-6));
        }
    }
    sorted_unique(f)
}

/// numpy's `unwrap`: each jump over π taken out by whole turns.
pub fn unwrap(p: &[f64]) -> Vec<f64> {
    use std::f64::consts::PI;
    let mut out = p.to_vec();
    let mut correction = 0.0;
    for i in 1..p.len() {
        let dd = p[i] - p[i - 1];
        let mut ddmod = (dd + PI).rem_euclid(2.0 * PI) - PI;
        if ddmod == -PI && dd > 0.0 {
            ddmod = PI;
        }
        if dd.abs() >= PI {
            correction += ddmod - dd;
        }
        out[i] = p[i] + correction;
    }
    out
}

/// One curve on the Frequency response tab (`simulation.FrfCurve`).
#[derive(Clone, Debug, PartialEq)]
pub struct FrfCurve {
    pub magnitude: Vec<f64>,
    pub phase: Option<Vec<f64>>, // degrees, unwrapped; None: magnitude only (the reference)
    pub color: String,
    pub style: &'static str, // "solid", "dash" (without the absorber) or "dashdot" (friction)
    pub name: Option<String>,
}

/// What the describing-function curves need, worked out only when the plot shows (`simulation.FrictionArgs`).
#[derive(Clone, Debug, PartialEq)]
pub struct FrictionArgs {
    pub system: ChainSystem,
    pub freqs: Vec<f64>,
    pub input_dof: usize,
    pub base: bool,
    pub amplitude: f64, // N, or m of ground motion
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrfView {
    pub freqs: Vec<f64>,
    pub curves: Vec<FrfCurve>,
    pub mode_lines: Vec<(f64, String)>, // each mode's fₙ and color
    pub label: &'static str,
    pub title: String,
    pub span: (f64, f64),
    pub friction: Option<FrictionArgs>,
}

fn magnitude_phase(h: &[Vec<c64>], i: usize) -> (Vec<f64>, Vec<f64>) {
    let mag = h.iter().map(|r| r[i].norm()).collect();
    let angles: Vec<f64> = h.iter().map(|r| r[i].im.atan2(r[i].re)).collect();
    (mag, unwrap(&angles).into_iter().map(f64::to_degrees).collect())
}

/// The receptance for a force at `input_dof`, or with `base` the ground's transmissibility; a `reference` chain
/// (without its absorber) dashed; with `friction_amplitude` and friction, the describing function's to come
/// (`simulation.frf_view`).
pub fn frf_view(
    system: &ChainSystem,
    result: &ModalResult,
    input_dof: usize,
    base: bool,
    reference: Option<&ChainSystem>,
    friction_amplitude: Option<f64>,
) -> Result<FrfView> {
    let mut f = frequency_grid(result, FRF_POINTS);
    let (lo, hi) = (f[0], f[f.len() - 1]);
    let reference = reference.filter(|r| base || input_dof < r.n());
    if let Some(r) = reference {
        // its resonant peaks, so a lightly damped one isn't clipped
        for m in modal_analysis(r)?.modes {
            if let Some(d) = m.damped
                && lo < d.fd_hz()
                && d.fd_hz() < hi
            {
                f.push(d.fd_hz());
            }
        }
        f = sorted_unique(f);
    }
    let respond = |s: &ChainSystem| {
        if base {
            transmissibility(s, &f)
        } else {
            frf(s, &f, input_dof)
        }
    };
    let h = respond(system);
    let mut curves: Vec<FrfCurve> = (0..system.n())
        .map(|i| {
            let (mag, phase) = magnitude_phase(&h, i);
            FrfCurve {
                magnitude: mag,
                phase: Some(phase),
                color: format!("mass.{i}"),
                style: "solid",
                name: Some(format!("x{}", i + 1)),
            }
        })
        .collect();
    if let Some(r) = reference {
        let h0 = respond(r);
        curves.extend((0..r.n()).map(|i| FrfCurve {
            magnitude: h0.iter().map(|row| row[i].norm()).collect(),
            phase: None,
            color: format!("mass.{i}"),
            style: "dash",
            name: None,
        }));
    }
    let mode_lines = result
        .modes
        .iter()
        .filter(|m| lo < m.fn_hz())
        .enumerate()
        .map(|(r, m)| (m.fn_hz(), mode_role(r)))
        .collect();
    let source = if base {
        "Ground motion".into()
    } else {
        format!("Force at m{}", input_dof + 1)
    };
    let without = if reference.is_some() {
        format!(" · thin dashed: without m{}", system.n())
    } else {
        String::new()
    };
    let mut with_friction = String::new();
    let mut friction = None;
    if let Some(amplitude) = friction_amplitude
        && amplitude != 0.0
        && system.has_friction()
    {
        let amount = if base {
            format!("{} mm", sig(1e3 * amplitude, 3))
        } else {
            format!("{} N", sig(amplitude, 3))
        };
        with_friction = format!(" · dash-dot: friction at {amount}");
        friction = Some(FrictionArgs {
            system: system.clone(),
            freqs: frequency_grid(result, FRICTION_POINTS),
            input_dof,
            base,
            amplitude,
        });
    }
    Ok(FrfView {
        freqs: f,
        curves,
        mode_lines,
        label: if base { "|X / X<sub>g</sub>|" } else { "|X / F|  [m/N]" },
        title: format!("{source} · dotted: fₙ · dashed: drive{without}{with_friction}"),
        span: (lo, hi),
        friction,
    })
}

/// The describing-function curves, a curve a mass: NaN where friction holds a mass still (`simulation.friction_view`).
pub fn friction_view(args: &FrictionArgs) -> (Vec<f64>, Vec<FrfCurve>) {
    let f = &args.freqs;
    let response = if args.base {
        friction_transmissibility(&args.system, f, args.amplitude)
    } else {
        friction_frf(&args.system, f, args.input_dof, args.amplitude)
    };
    let nan = c64::new(f64::NAN, f64::NAN);
    let curves = (0..args.system.n())
        .map(|i| {
            let h: Vec<c64> = (0..f.len())
                .map(|k| {
                    if response.stuck[k][i] {
                        nan
                    } else {
                        response.x[k][i] / args.amplitude
                    }
                })
                .collect();
            let mut phase: Vec<f64> = h.iter().map(|x| x.im.atan2(x.re).to_degrees()).collect();
            let ok: Vec<usize> = (0..phase.len()).filter(|&k| phase[k].is_finite()).collect();
            let unwrapped = unwrap(&ok.iter().map(|&k| phase[k].to_radians()).collect::<Vec<_>>());
            for (j, &k) in ok.iter().enumerate() {
                phase[k] = unwrapped[j].to_degrees();
            }
            FrfCurve {
                magnitude: h.iter().map(|x| x.norm()).collect(),
                phase: Some(phase),
                color: format!("mass.{i}"),
                style: "dashdot",
                name: None,
            }
        })
        .collect();
    (f.clone(), curves)
}

/// Where the FRF marks the drive: the harmonic's frequency, or where a running chirp has swept to.
pub fn drive_hz(s: &ForceSettings, on: bool, frequency: Option<f64>) -> Option<f64> {
    if s.kind == ForceKind::Harmonic || (s.kind == ForceKind::Chirp && on) {
        frequency
    } else {
        None
    }
}

/// The energy curves: (legend, energy role), in the order of `energy_curves`.
pub const ENERGY_CURVES: [(&str, &str); 7] = [
    ("T", "energy_colors.kinetic"),
    ("V", "energy_colors.potential"),
    ("T + V", "energy_colors.stored"),
    ("E₀", "energy_colors.added"),
    ("W", "energy_colors.work"),
    ("D", "energy_colors.dissipated"),
    ("D<sub>f</sub>", "energy_colors.friction"),
];
pub const MIN_ENERGY_SPAN: f64 = 1e-9; // J
/// The element forces to plot: (combo text, key, legend's start).
pub const ELEMENT_FORCES: [(&str, &str, &str); 3] = [
    ("Springs", "spring", "k"),
    ("Dampers", "damper", "c"),
    ("Spring + damper", "total", "k"),
];
pub const MIN_FORCE_SPAN: f64 = 1e-4; // N

/// The strip chart's upper plot (`simulation.Curves`): no curves is the masses' displacements.
#[derive(Clone, Debug, PartialEq)]
pub struct Curves {
    pub title: String,
    pub curves: Vec<(String, String)>, // (legend, color role)
    pub units: Option<&'static str>,
    pub min_span: f64,
}

/// The strip chart's curves in the coordinates picked (`COORDS`), `element` the element forces' pick.
pub fn plot_curves(coords: usize, element: usize, n: usize, entries: &[ModeEntry]) -> Curves {
    match coords {
        COORD_FORCES => {
            let (label, key, _) = ELEMENT_FORCES[element];
            let legend = |i: usize| match key {
                "spring" => format!("k{i}"),
                "damper" => format!("c{i}"),
                _ => format!("k{i} + c{i}"),
            };
            Curves {
                title: format!("Tension: {}", label.to_lowercase()),
                curves: (0..n).map(|i| (legend(i + 1), format!("mass.{i}"))).collect(),
                units: Some("N"),
                min_span: MIN_FORCE_SPAN,
            }
        }
        COORD_ENERGY => Curves {
            title: "Energy".into(),
            curves: ENERGY_CURVES.iter().map(|(a, b)| ((*a).into(), (*b).into())).collect(),
            units: Some("J"),
            min_span: MIN_ENERGY_SPAN,
        },
        COORD_MODAL => Curves {
            title: "Modal coordinate".into(),
            curves: entries
                .iter()
                .filter_map(|e| {
                    e.legend
                        .as_ref()
                        .map(|l| (l.split(':').next().unwrap_or("").into(), e.color.clone()))
                })
                .collect(),
            units: None,
            min_span: 0.0,
        },
        _ => Curves {
            title: "Displacement".into(),
            curves: Vec::new(),
            units: None,
            min_span: 0.0,
        },
    }
}

/// The record's energy columns (T, V, E₀, W, D, D_f) as the `ENERGY_CURVES` (T, V, T + V, E₀, W, D, D_f).
pub fn energy_curves(e: &[f64]) -> Vec<f64> {
    vec![e[0], e[1], e[0] + e[1], e[2], e[3], e[4], e[5]]
}

/// The record's element forces (n springs, n dampers) as the element forces picked.
pub fn element_curves(s_el: &[f64], element: usize) -> Vec<f64> {
    let n = s_el.len() / 2;
    match ELEMENT_FORCES[element].1 {
        "spring" => s_el[..n].to_vec(),
        "damper" => s_el[n..].to_vec(),
        _ => (0..n).map(|i| s_el[i] + s_el[n + i]).collect(),
    }
}

/// One row of the strip chart: the curves picked, then the force (`simulation.plot_rows`, a sample at a time).
/// `x`, `v` the masses' displacements and velocities, `f` the force, `e` the energy columns, `s_el` the element
/// forces, `g` the ground's displacement and velocity.
#[allow(clippy::too_many_arguments)]
pub fn plot_row(
    coords: usize,
    element: usize,
    modal_map: &vib_kernels::linalg::Mat,
    x: &[f64],
    v: &[f64],
    f: f64,
    e: &[f64],
    s_el: &[f64],
    g: [f64; 2],
) -> Vec<f64> {
    let n = x.len();
    let mut y = match coords {
        COORD_FORCES => element_curves(s_el, element),
        COORD_ENERGY => energy_curves(e),
        COORD_MODAL => (0..modal_map.cols)
            .map(|j| {
                (0..n)
                    .map(|i| (x[i] - g[0]) * modal_map.at(i, j) + (v[i] - g[1]) * modal_map.at(n + i, j))
                    .sum()
            })
            .collect(),
        _ => x.to_vec(),
    };
    y.push(f);
    y
}

/// The energy now (`simulation.EnergyState`).
#[derive(Clone, Debug, PartialEq)]
pub struct EnergyState {
    pub kinetic: f64,
    pub potential: f64,
    pub modal: Vec<f64>,
    pub added: f64,
    pub work: f64,
    pub dissipated: f64,
    pub friction: f64,
    pub relative: bool, // modal holds the energy of the motion relative to a moving ground
}

impl EnergyState {
    pub fn stored(&self) -> f64 {
        self.kinetic + self.potential
    }
}

/// The energy now: stored, each mode's share, and the ledger since the reset (added, work, dissipated, friction)
/// (`simulation.energy_state`).
pub fn energy_state(
    system: &ChainSystem,
    result: &ModalResult,
    x: &[f64],
    v: &[f64],
    ground: f64,
    ground_velocity: f64,
    ledger: (f64, f64, f64, f64),
) -> EnergyState {
    let xr: Vec<f64> = x.iter().map(|a| a - ground).collect();
    let vr: Vec<f64> = v.iter().map(|a| a - ground_velocity).collect();
    EnergyState {
        kinetic: system.kinetic_energy(v),
        potential: system.potential_energy(&xr),
        modal: modal_energies(system, result, &xr, &vr),
        added: ledger.0,
        work: ledger.1,
        dissipated: ledger.2,
        friction: ledger.3,
        relative: ground != 0.0 || ground_velocity != 0.0,
    }
}

pub const STORE_DT: f64 = 1e-3; // s
pub const STORE_PER_PERIOD: f64 = 16.0;

/// Steps between the samples the history keeps (`simulation.store_stride`).
pub fn store_stride(step: f64, fastest_hz: f64, s: &ForceSettings) -> usize {
    let mut spacing = STORE_DT;
    if fastest_hz > 0.0 {
        spacing = spacing.min(1.0 / (STORE_PER_PERIOD * fastest_hz));
    }
    if s.kind == ForceKind::Pulse {
        spacing = spacing.min(s.pulse_duration / 10.0);
    }
    ((spacing / step) as usize).max(1)
}

/// The run's clock: the time and step, or the instant scrubbed back to.
pub fn clock_text(t: f64, step: f64, looking_back: Option<f64>) -> String {
    match looking_back {
        Some(back) => format!("{back:8.3} s   (looking back; paused at {t:.3} s)"),
        None => format!("{t:8.3} s   (step {} ms)", sig(step * 1e3, 3)),
    }
}
