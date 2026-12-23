//! The Simulation page's Damping tab: what one damper does to every mode. `view_models/damper_sweep.py`, which this
//! mirrors (its docstring has the physics and the rules): each value of the damper's c the reader sets lands a
//! point a mode, its exact ζ, kept with the key of the chain it was taken on (`chain_key`) so a point from before
//! another change is drawn faded; the curves (exact, and the approximation's) can be shown over them.
//!
//! The Python keeps each chain's sweep in an `lru_cache`; here a `Sweeps` cache, which the page holds, does.

use crate::Result;
use crate::chain::ChainSystem;
use crate::complex_modes::{Parameter, SWEEP_POINTS, Sweep, match_poles, sweep, sweep_values};
use crate::modal::modal_analysis;
use crate::sim_views::mode_role;
use crate::text::number as sig;

pub const SAME_C: f64 = 1e-6; // relative: a damper value already landed
pub const KEPT: usize = 16; // sweeps the cache keeps

/// The chain less the damper's own value: what a point was taken on (`damper_sweep.ChainKey`).
#[derive(Clone, Debug, PartialEq)]
pub struct ChainKey {
    pub element: usize,
    pub masses: Vec<f64>,
    pub stiffness: Vec<f64>,
    pub damping: Vec<f64>, // the damper's own as 0
}

#[derive(Clone, Debug, PartialEq)]
pub struct Landed {
    pub c: f64,         // N·s/m
    pub zeta: Vec<f64>, // each mode's exact ζ (NaN: overdamped there)
    pub key: ChainKey,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct DamperRecord {
    pub element: usize,
    pub points: Vec<Landed>,
}

impl DamperRecord {
    pub fn new(element: usize) -> Self {
        Self {
            element,
            points: Vec::new(),
        }
    }
}

pub fn chain_key(system: &ChainSystem, element: usize) -> ChainKey {
    let mut damping = system.damping().to_vec();
    damping[element] = 0.0;
    ChainKey {
        element,
        masses: system.masses().to_vec(),
        stiffness: system.stiffness().to_vec(),
        damping,
    }
}

/// Each chain's sweep, worked out once (the Python's `_sweep` cache).
#[derive(Clone, Debug, Default)]
pub struct Sweeps {
    kept: Vec<(ChainKey, Sweep)>,
}

impl Sweeps {
    /// The damper swept over its log grid, the rest of the chain as it is (`damper_sweep.curves_of`).
    pub fn curves_of(&mut self, system: &ChainSystem, element: usize) -> Result<&Sweep> {
        let key = chain_key(system, element);
        if let Some(i) = self.kept.iter().position(|(k, _)| *k == key) {
            let hit = self.kept.remove(i);
            self.kept.push(hit);
        } else {
            let base = ChainSystem::new(
                key.masses.clone(),
                key.stiffness.clone(),
                key.damping.clone(),
                vec![0.0; key.masses.len()],
                1.0,
            )?;
            let values = sweep_values(&base, Parameter::Damper, element, SWEEP_POINTS);
            let swept = sweep(&base, Parameter::Damper, element, values)?;
            if self.kept.len() >= KEPT {
                self.kept.remove(0);
            }
            self.kept.push((key, swept));
        }
        Ok(&self.kept.last().expect("just kept").1)
    }
}

/// Each mode's exact ζ at the damper's present value, its poles given to the sweep's tracks
/// (`damper_sweep.exact_zeta`).
pub fn exact_zeta(sweeps: &mut Sweeps, system: &ChainSystem, element: usize) -> Result<Vec<f64>> {
    let n = system.n();
    let mut zeta = vec![f64::NAN; n];
    let c = system.damping()[element];
    let tracks = sweeps.curves_of(system, element)?;
    let mut near = 0;
    for (i, v) in tracks.values.iter().enumerate() {
        if (v.ln() - c.ln()).abs() < (tracks.values[near].ln() - c.ln()).abs() {
            near = i;
        }
    }
    let known: Vec<usize> = (0..n).filter(|&k| tracks.poles[near][k].re.is_finite()).collect();
    let refs: Vec<_> = known.iter().map(|&k| tracks.poles[near][k]).collect();
    let pairs: Vec<_> = modal_analysis(system)?
        .complex_modes
        .into_iter()
        .filter(|m| m.is_oscillatory() && m.eigenvalue.im > 0.0)
        .map(|m| m.eigenvalue)
        .collect();
    if !pairs.is_empty() && !known.is_empty() {
        let (rows, cols) = match_poles(&pairs, &refs);
        for (i, j) in rows.into_iter().zip(cols) {
            zeta[known[j]] = -pairs[i].re / pairs[i].norm();
        }
    }
    Ok(zeta)
}

/// The record with the damper's present value landed: a new record for another damper; none for c = 0, which the
/// log axis can't show (`damper_sweep.land`).
pub fn land(sweeps: &mut Sweeps, record: &DamperRecord, system: &ChainSystem, element: usize) -> Result<DamperRecord> {
    let mut record = if element == record.element {
        record.clone()
    } else {
        DamperRecord::new(element)
    };
    let c = system.damping()[element];
    if c <= 0.0 {
        return Ok(record);
    }
    let key = chain_key(system, element);
    record
        .points
        .retain(|p| !(p.key == key && (p.c - c).abs() <= SAME_C * c));
    let zeta = exact_zeta(sweeps, system, element)?;
    record.points.push(Landed { c, zeta, key });
    Ok(record)
}

/// The chain with the damper's joint rigid: damper 1 holds mass 1 to the wall; any other joins its two masses into
/// one (`damper_sweep.locked`).
pub fn locked(system: &ChainSystem, element: usize) -> Result<ChainSystem> {
    let (mut m, mut k, mut c) = (
        system.masses().to_vec(),
        system.stiffness().to_vec(),
        system.damping().to_vec(),
    );
    if element == 0 {
        m.remove(0);
        k.remove(0);
        c.remove(0);
    } else {
        m[element - 1] += m[element];
        m.remove(element);
        k.remove(element);
        c.remove(element);
    }
    let n = m.len();
    ChainSystem::new(m, k, c, vec![0.0; n], 1.0)
}

/// The natural frequencies the modes go to as the damper locks its joint (Hz).
pub fn locked_hz(system: &ChainSystem, element: usize) -> Result<Vec<f64>> {
    if system.n() < 2 {
        return Ok(Vec::new());
    }
    Ok(modal_analysis(&locked(system, element)?)?
        .modes
        .iter()
        .map(|m| m.fn_hz())
        .collect())
}

pub fn joint_text(element: usize) -> String {
    if element == 0 {
        "the wall and m<sub>1</sub>".into()
    } else {
        format!("m<sub>{element}</sub> and m<sub>{}</sub>", element + 1)
    }
}

/// One mode on the tab (`damper_sweep.ModeSeries`): its points now and earlier, and its curves once shown.
#[derive(Clone, Debug, PartialEq)]
pub struct ModeSeries {
    pub label: String,
    pub role: String,
    pub now: (Vec<f64>, Vec<f64>),     // (c, ζ) landed on this chain
    pub earlier: (Vec<f64>, Vec<f64>), // landed before another change: drawn faded
    pub exact: Option<(Vec<f64>, Vec<f64>)>,
    pub approx: Option<(Vec<f64>, Vec<f64>)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DampingView {
    pub title: String,
    pub x_label: String,
    pub y_label: &'static str,
    pub modes: Vec<ModeSeries>,
    pub marker: Option<f64>, // the damper's present c, None at 0
    pub x_range: (f64, f64),
    pub y_range: (f64, f64),
    pub note: String,
    pub empty: bool,
}

fn points_of(points: &[&Landed], r: usize) -> (Vec<f64>, Vec<f64>) {
    points
        .iter()
        .filter(|p| r < p.zeta.len() && p.zeta[r].is_finite())
        .map(|p| (p.c, p.zeta[r]))
        .unzip()
}

/// The Damping tab for damper `element` (`damper_sweep.damping_view`).
pub fn damping_view(
    sweeps: &mut Sweeps,
    record: &DamperRecord,
    system: &ChainSystem,
    element: usize,
    curves: bool,
) -> Result<DampingView> {
    let n = system.n();
    let element = element.min(n - 1);
    let key = chain_key(system, element);
    let points: Vec<&Landed> = if record.element == element {
        record.points.iter().collect()
    } else {
        Vec::new()
    };
    let now: Vec<&Landed> = points.iter().copied().filter(|p| p.key == key).collect();
    let earlier: Vec<&Landed> = points.iter().copied().filter(|p| p.key != key).collect();
    let locked_f = if now.is_empty() {
        Vec::new()
    } else {
        locked_hz(system, element)?
    };
    let tracks = sweeps.curves_of(system, element)?;
    let column = |rows: &[Vec<f64>], r: usize| -> Vec<f64> { rows.iter().map(|row| row[r]).collect() };
    let modes = (0..n)
        .map(|r| ModeSeries {
            label: format!("Mode {}", r + 1),
            role: mode_role(r),
            now: points_of(&now, r),
            earlier: points_of(&earlier, r),
            exact: curves.then(|| (tracks.values.clone(), column(&tracks.zeta_exact, r))),
            approx: curves.then(|| (tracks.values.clone(), column(&tracks.zeta_approx, r))),
        })
        .collect();
    let c = system.damping()[element];
    let mut cs = vec![tracks.values[0], tracks.values[tracks.values.len() - 1]];
    cs.extend(points.iter().map(|p| p.c));
    let x_range = (
        cs.iter().fold(f64::INFINITY, |a, &b| a.min(b)),
        cs.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b)),
    );
    let mut shown: Vec<Vec<f64>> = points.iter().map(|p| p.zeta.clone()).collect();
    if curves {
        // each mode's largest exact ζ over the sweep (nanmax)
        shown.push(
            (0..n)
                .map(|r| {
                    column(&tracks.zeta_exact, r)
                        .into_iter()
                        .filter(|z| !z.is_nan())
                        .fold(f64::NAN, f64::max)
                })
                .collect(),
        );
    }
    let top = shown
        .iter()
        .map(|zs| zs.iter().copied().filter(|z| z.is_finite()).fold(0.0f64, f64::max))
        .fold(0.0f64, f64::max);
    let note = damping_note(element, &now, curves, tracks, &locked_f);
    Ok(DampingView {
        title: format!("Each mode's damping against damper {}'s c", element + 1),
        x_label: format!("c<sub>{}</sub> [N·s/m]", element + 1),
        y_label: "ζ",
        modes,
        marker: (c > 0.0).then_some(c),
        x_range,
        y_range: (0.0, 0.1f64.max(1.0f64.min(1.15 * top))),
        note,
        empty: points.is_empty(),
    })
}

/// What the tab says under its plot (`damper_sweep.damping_note`): what to do while it's empty, then the locked
/// joint's frequencies, and the peaks once the curves show.
pub fn damping_note(element: usize, now: &[&Landed], curves: bool, tracks: &Sweep, locked_f: &[f64]) -> String {
    let joint = joint_text(element);
    if now.is_empty() {
        return format!(
            "<p>Damper {} joins {joint}. Change its c in the chain's boxes as the chain runs (over a wide range: the \
             axis is logarithmic): each value lands every mode's damping ratio here.</p>",
            element + 1
        );
    }
    let list: Vec<String> = locked_f.iter().map(|f| sig(*f, 3)).collect();
    let mut text = format!(
        "<p>Damper {} joins {joint}. Stiff enough, it holds them together: the modes go to those of the chain with \
         that joint rigid, at {} Hz.</p>",
        element + 1,
        list.join(", ")
    );
    if curves {
        let (mut peaks, mut gone) = (Vec::new(), Vec::new());
        let n = tracks.zeta_exact.first().map_or(0, Vec::len);
        for r in 0..n {
            if let Some(first) = tracks.zeta_exact.iter().position(|row| row[r].is_nan()) {
                gone.push(format!(
                    "mode {} past {} N·s/m",
                    r + 1,
                    sig(tracks.values[first.saturating_sub(1)], 2)
                ));
                continue;
            }
            let (value, zeta) = tracks.peak(r);
            if zeta.is_finite() {
                peaks.push(format!(
                    "mode {} ζ = {} at {} N·s/m",
                    r + 1,
                    sig(zeta, 3),
                    sig(value, 2)
                ));
            }
        }
        if !peaks.is_empty() {
            text += &format!(
                "<p>Each mode's exact damping is greatest at one c: {}.</p>",
                peaks.join("; ")
            );
        }
        if !gone.is_empty() {
            text += &format!(
                "<p>Overdamped, leaving as two real roots: {}. The approximation (dashed) only climbs.</p>",
                gone.join("; ")
            );
        }
    }
    text
}

/// The tab's work for a change: each chain in `landing` landed in turn, then the view of `system`, the chain as it
/// is now (`damper_sweep.update`).
pub fn update(
    sweeps: &mut Sweeps,
    record: &DamperRecord,
    landing: &[ChainSystem],
    system: &ChainSystem,
    element: usize,
    curves: bool,
) -> Result<(DamperRecord, DampingView)> {
    let element = element.min(system.n() - 1);
    let mut record = record.clone();
    for s in landing {
        if s.n() == system.n() {
            record = land(sweeps, &record, s, element)?;
        }
    }
    let view = damping_view(sweeps, &record, system, element, curves)?;
    Ok((record, view))
}
