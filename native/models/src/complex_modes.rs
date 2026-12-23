//! Non-proportional damping: the exact modes against the proportional approximation, and one element swept:
//! `core/complex_modes.py`, which this mirrors (its docstring has the physics), with `core/identification.py`'s
//! `complexity` (MPC and MPD) and a linear assignment for SciPy's `linear_sum_assignment`.
//!
//! `sweep` pairs the poles with the undamped modes by MAC at the first value only, then by continuity: the poles at
//! each value go to the tracks' last poles by the assignment with the least total relative distance (`match_poles`).

use faer::c64;

use crate::Result;
use crate::chain::ChainSystem;
use crate::modal::{ModalResult, complexified, mac, modal_analysis};
use crate::oscillator::{TWO_PI, geomspace};

pub const SWEEP_POINTS: usize = 161;
pub const DAMPER_DECADES: f64 = 2.0; // a damper swept this many decades either side of the chain's √(km)
pub const SPRING_SPAN: (f64, f64) = (0.05, 20.0); // a spring swept from these times its value

/// How complex a shape is (`identification.Complexity`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Complexity {
    pub mpc: f64,   // modal phase collinearity: 1 for a real shape
    pub mpd: f64,   // mean phase deviation (degrees) from the entries' best line
    pub angle: f64, // that line's angle (rad)
}

/// MPC and MPD of a complex shape, both the same for ψ times any complex number (`identification.complexity`).
pub fn complexity(psi: &[c64]) -> Complexity {
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for p in psi {
        sxx += p.re * p.re;
        syy += p.im * p.im;
        sxy += p.re * p.im;
    }
    let total = sxx + syy;
    if total <= 0.0 {
        return Complexity {
            mpc: 1.0,
            mpd: 0.0,
            angle: 0.0,
        };
    }
    let mpc = ((sxx - syy).powi(2) + 4.0 * sxy * sxy) / (total * total);
    let angle = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let turn = c64::new(0.0, -angle).exp();
    let (mut weighted, mut size) = (0.0, 0.0);
    for p in psi {
        let t = p * turn;
        let mut dev = t.im.atan2(t.re).to_degrees();
        dev = (dev + 90.0).rem_euclid(180.0) - 90.0; // an entry pointing back along the line is on it too
        if dev == -90.0 {
            dev = 90.0;
        }
        weighted += p.norm() * dev.abs();
        size += p.norm();
    }
    Complexity {
        mpc,
        mpd: weighted / size,
        angle,
    }
}

/// One mode: the exact pole and shape against the proportional approximation's (`complex_modes.ModeComparison`).
#[derive(Clone, Debug, PartialEq)]
pub struct ModeComparison {
    pub index: usize,
    pub fn_hz: f64,
    pub zeta_approx: f64,
    pub exact: Option<c64>,
    pub shape: Option<Vec<c64>>,
    pub mac: f64,
    pub measures: Option<Complexity>,
}

impl ModeComparison {
    /// The approximation's pole, −ζω + iω√(1 − ζ²) (real when ζ ≥ 1).
    pub fn approx(&self) -> c64 {
        let (w, z) = (TWO_PI * self.fn_hz, self.zeta_approx);
        c64::new(-z * w, w * (1.0 - z * z).max(0.0).sqrt())
    }

    pub fn zeta_exact(&self) -> f64 {
        self.exact.map_or(f64::NAN, |e| -e.re / e.norm())
    }
}

/// Each undamped mode with its exact damped mode, and how complex that is (`complex_modes.compare`).
pub fn compare(result: &ModalResult) -> Vec<ModeComparison> {
    result
        .modes
        .iter()
        .map(|m| {
            let d = m.damped.as_ref();
            ModeComparison {
                index: m.index,
                fn_hz: m.fn_hz(),
                zeta_approx: m.zeta_modal,
                exact: d.map(|d| d.eigenvalue),
                shape: d.map(|d| d.shape.clone()),
                mac: d.map_or(f64::NAN, |d| mac(&complexified(&m.shape), &d.shape)),
                measures: d.map(|d| complexity(&d.shape)),
            }
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parameter {
    Damper,
    Spring,
}

/// The values to sweep element `element` over: log-spaced, its own value among them (`complex_modes.sweep_values`).
pub fn sweep_values(system: &ChainSystem, parameter: Parameter, element: usize, points: usize) -> Vec<f64> {
    let mean = |a: &[f64]| a.iter().sum::<f64>() / a.len() as f64;
    let (lo, hi, own) = match parameter {
        Parameter::Damper => {
            let s = (mean(system.stiffness()) * mean(system.masses())).sqrt();
            let scale = if s == 0.0 { 1.0 } else { s };
            (
                scale * 10f64.powf(-DAMPER_DECADES),
                scale * 10f64.powf(DAMPER_DECADES),
                system.damping()[element],
            )
        }
        Parameter::Spring => {
            let own = system.stiffness()[element];
            let m = mean(system.stiffness());
            let base = if own > 0.0 {
                own
            } else if m != 0.0 {
                m
            } else {
                1.0
            };
            (base * SPRING_SPAN.0, base * SPRING_SPAN.1, own)
        }
    };
    let mut values = geomspace(lo, hi, points);
    if lo < own && own < hi {
        values.push(own);
        values.sort_by(f64::total_cmp);
        values.dedup();
    }
    values
}

/// The chain with element `element`'s damper or spring set to `value` (`complex_modes.with_element`).
pub fn with_element(system: &ChainSystem, parameter: Parameter, element: usize, value: f64) -> Result<ChainSystem> {
    let (mut k, mut c) = (system.stiffness().to_vec(), system.damping().to_vec());
    match parameter {
        Parameter::Damper => c[element] = value,
        Parameter::Spring => k[element] = value,
    }
    ChainSystem::new(
        system.masses().to_vec(),
        k,
        c,
        system.friction().to_vec(),
        system.static_ratio(),
    )
}

/// Every mode as one element changes, a row a value, NaN where a mode is overdamped (`complex_modes.Sweep`).
#[derive(Clone, Debug, PartialEq)]
pub struct Sweep {
    pub parameter: Parameter,
    pub element: usize,
    pub values: Vec<f64>,
    pub poles: Vec<Vec<c64>>, // the exact pole matched to each undamped mode, Im > 0
    pub roots: Vec<Vec<f64>>, // the real (overdamped) roots at each value
    pub fn_hz: Vec<Vec<f64>>,
    pub zeta_exact: Vec<Vec<f64>>,
    pub zeta_approx: Vec<Vec<f64>>,
    pub mpc: Vec<Vec<f64>>,
    pub mpd: Vec<Vec<f64>>,
}

impl Sweep {
    /// (value, ζ) where mode `mode`'s exact damping is greatest over the sweep.
    pub fn peak(&self, mode: usize) -> (f64, f64) {
        let mut best: Option<usize> = None;
        for (i, row) in self.zeta_exact.iter().enumerate() {
            let z = row[mode];
            if z.is_finite() && best.is_none_or(|b| z > self.zeta_exact[b][mode]) {
                best = Some(i);
            }
        }
        best.map_or((f64::NAN, f64::NAN), |i| (self.values[i], self.zeta_exact[i][mode]))
    }
}

/// Follow each mode's exact pole as the element changes (`complex_modes.sweep`).
pub fn sweep(system: &ChainSystem, parameter: Parameter, element: usize, values: Vec<f64>) -> Result<Sweep> {
    let n = system.n();
    let nan_c = c64::new(f64::NAN, 0.0); // as numpy fills a complex array with NaN
    let rows = || vec![vec![f64::NAN; n]; values.len()];
    let mut out = Sweep {
        parameter,
        element,
        poles: vec![vec![nan_c; n]; values.len()],
        roots: Vec::with_capacity(values.len()),
        fn_hz: rows(),
        zeta_exact: rows(),
        zeta_approx: rows(),
        mpc: rows(),
        mpd: rows(),
        values: Vec::new(),
    };
    let mut last = vec![nan_c; n];
    for (v, &value) in values.iter().enumerate() {
        let s = with_element(system, parameter, element, value)?;
        let r = modal_analysis(&s)?;
        let compared = compare(&r);
        for c in &compared {
            out.fn_hz[v][c.index - 1] = c.fn_hz;
            out.zeta_approx[v][c.index - 1] = c.zeta_approx;
        }
        let mut found: Vec<(usize, c64, Vec<c64>)> = Vec::new();
        if v == 0 {
            for c in &compared {
                if let (Some(e), Some(shape)) = (c.exact, &c.shape) {
                    found.push((c.index - 1, e, shape.clone()));
                }
            }
        } else {
            let pairs: Vec<_> = r
                .complex_modes
                .iter()
                .filter(|m| m.is_oscillatory() && m.eigenvalue.im > 0.0)
                .collect();
            let known: Vec<usize> = (0..n).filter(|&k| last[k].re.is_finite()).collect();
            if !pairs.is_empty() && !known.is_empty() {
                let lams: Vec<c64> = pairs.iter().map(|m| m.eigenvalue).collect();
                let refs: Vec<c64> = known.iter().map(|&k| last[k]).collect();
                let (ri, ci) = match_poles(&lams, &refs);
                for (i, j) in ri.into_iter().zip(ci) {
                    found.push((known[j], pairs[i].eigenvalue, pairs[i].shape.clone()));
                }
            }
        }
        for (k, lam, psi) in found {
            let measures = complexity(&psi);
            out.poles[v][k] = lam;
            out.zeta_exact[v][k] = -lam.re / lam.norm();
            out.mpc[v][k] = measures.mpc;
            out.mpd[v][k] = measures.mpd;
            last[k] = lam;
        }
        out.roots.push(r.overdamped_roots());
    }
    out.values = values;
    Ok(out)
}

/// (rows, cols): each pole paired with the reference it's nearest, relatively, one to one: the assignment with the
/// least total |λ − λ_ref| / |λ_ref| (`complex_modes.match_poles`), rows ascending.
pub fn match_poles(poles: &[c64], reference: &[c64]) -> (Vec<usize>, Vec<usize>) {
    let cost: Vec<Vec<f64>> = poles
        .iter()
        .map(|p| reference.iter().map(|r| (p - r).norm() / r.norm()).collect())
        .collect();
    linear_sum_assignment(&cost)
}

/// The least-cost one-to-one assignment of rows to columns (as many pairs as the shorter side), rows ascending:
/// SciPy's `linear_sum_assignment`, by shortest augmenting paths with potentials.
pub fn linear_sum_assignment(cost: &[Vec<f64>]) -> (Vec<usize>, Vec<usize>) {
    let nr = cost.len();
    let nc = cost.first().map_or(0, Vec::len);
    if nr == 0 || nc == 0 {
        return (Vec::new(), Vec::new());
    }
    if nr > nc {
        let t: Vec<Vec<f64>> = (0..nc).map(|j| (0..nr).map(|i| cost[i][j]).collect()).collect();
        let (cols, rows) = linear_sum_assignment(&t);
        let mut pairs: Vec<(usize, usize)> = rows.into_iter().zip(cols).collect();
        pairs.sort_unstable();
        return pairs.into_iter().unzip();
    }
    // rows ≤ cols: 1-based arrays, p[j] the row on column j (0: none)
    let (mut u, mut v) = (vec![0.0; nr + 1], vec![0.0; nc + 1]);
    let (mut p, mut way) = (vec![0usize; nc + 1], vec![0usize; nc + 1]);
    for i in 1..=nr {
        p[0] = i;
        let mut j0 = 0;
        let mut minv = vec![f64::INFINITY; nc + 1];
        let mut used = vec![false; nc + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let (mut delta, mut j1) = (f64::INFINITY, 0);
            for j in 1..=nc {
                if !used[j] {
                    let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=nc {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut pairs: Vec<(usize, usize)> = (1..=nc).filter(|&j| p[j] != 0).map(|j| (p[j] - 1, j - 1)).collect();
    pairs.sort_unstable();
    pairs.into_iter().unzip()
}
