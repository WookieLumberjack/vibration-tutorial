//! A critical's speed and damping fitted to a run as it was run: the *Rotor measurements* page's swept fit,
//! mirroring `core/rotor_swept_fit.py`.
//!
//! Each mode is an oscillator driven by the unbalance (or a bow, or both: `Forcing`) as the run drove it, at the
//! leg's known ramp, read by the leg's own tracker (the one-revolution DFT, or the band filter's two lags), its 2X
//! image too; its speed and damping are what make that model match the measured vectors. For each trial (ω_d, ζ)
//! the modes' coefficients and each leg's offset are solved linearly (variable projection); the speeds and dampings
//! are searched from a start the other fits give. `grow` adds a mode where the misfit peaks while it pays.
//!
//! The Python searches with SciPy's `least_squares` (trust region reflective, bounded, in `x_scale` units); this
//! searches by Levenberg–Marquardt held inside the same bounds, in the same units, from the same start, which lands
//! on the same minimum to the search's tolerance (`tests/rotor_swept_fit.rs` says how near), not to the last digit.
//! The Python reports its steps (`worker.report`) and stops when asked (`worker.check`); here one callback does
//! both, `report`, its `false` stopping the fit (`Stopped`).
//!
//! Golden-checked by `tests/rotor_swept_fit.rs` against `tests/golden/rotor_swept_fit.json`.

use std::f64::consts::PI;

use faer::{Mat, c64};

use crate::identification::lstsq_real;
use crate::rotor_builder::{RPM, TWO_PI};
use crate::rotor_fits::Found;
use crate::rotor_measurements::SETTLE_TAUS;

/// A mode's damped speed may move this share of its start.
pub const SPAN: f64 = 0.1;
/// ζ's bounds.
pub const ZETA: (f64, f64) = (1e-4, 0.3);
/// A mode found under this many times ζ's floor is noise (`held`).
pub const HELD_FLOOR: f64 = 3.0;
/// Of the band's width: how far ahead of the band the model starts, steady.
pub const MARGIN: f64 = 0.25;
/// rpm.
pub const MIN_MARGIN: f64 = 60.0;
/// |λ - iΩ| h at most: the step's share of the fastest rotation w makes.
pub const STEP: f64 = 0.4;
/// Steps a revolution at least: what the tracker's 2X image needs.
pub const REV_STEPS: f64 = 32.0;
/// Modes `grow` fits in one band at most.
pub const GROW_MOST: usize = 3;
/// A mode more is kept if it cuts the misfit by this share.
pub const GROW_GAIN: f64 = 0.3;
/// A mode added where the misfit peaks starts at this ζ.
pub const GROW_ZETA: f64 = 0.02;
/// The steady curve's speeds over the band.
pub const STEADY_POINTS: usize = 200;

/// What the model says drives each mode: an unbalance (Ω², turning with the shaft), a bow (the same at every speed),
/// or both, each its own coefficients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Forcing {
    Unbalance,
    Bow,
    Both,
}

impl Forcing {
    pub const ALL: [Forcing; 3] = [Forcing::Unbalance, Forcing::Bow, Forcing::Both];

    pub fn name(self) -> &'static str {
        match self {
            Forcing::Unbalance => "Unbalance (Ω²)",
            Forcing::Bow => "Bow (constant)",
            Forcing::Both => "Both",
        }
    }

    /// The Python's member name.
    pub fn key(self) -> &'static str {
        match self {
            Forcing::Unbalance => "UNBALANCE",
            Forcing::Bow => "BOW",
            Forcing::Both => "BOTH",
        }
    }

    /// The force's powers of Ω.
    pub fn powers(self) -> &'static [i32] {
        match self {
            Forcing::Unbalance => &[2],
            Forcing::Bow => &[0],
            Forcing::Both => &[2, 0],
        }
    }
}

/// One leg of a run as fitted: its speeds (rpm, any order) and vectors [speed][sensor], prepared as the other fits';
/// its ramp, signed (rpm/s, + up, - down, 0 steady); its tracker (the band filter's settling time, s; 0 the
/// one-revolution DFT); and whether the vectors were divided by Ω².
#[derive(Clone, Debug, PartialEq)]
pub struct SweptLeg {
    pub rpm: Vec<f64>,
    pub vectors: Vec<Vec<c64>>,
    pub rate: f64,
    pub settling: f64,
    pub weighted: bool,
}

/// A curve: (rpm, vectors [speed][sensor]).
pub type Curve = (Vec<f64>, Vec<Vec<c64>>);

#[derive(Clone, Debug, PartialEq)]
pub struct SweptFit {
    pub found: Vec<Found>,
    /// Each leg's (rpm in the band, ascending; the model's vectors).
    pub curves: Vec<Curve>,
    /// How far the model misses the vectors in the band: |V - model| / |V|.
    pub misfit: f64,
    /// With several legs: each leg's own fit, the joint's start.
    pub alone: Vec<SweptFit>,
    /// The same modes, coefficients and (the legs' mean) offset held at each speed, no ramp.
    pub steady: Option<Curve>,
    /// "few", "no start", "edge", "failed".
    pub notes: Vec<String>,
}

impl SweptFit {
    fn empty() -> Self {
        Self {
            found: Vec::new(),
            curves: Vec::new(),
            misfit: f64::NAN,
            alone: Vec::new(),
            steady: None,
            notes: Vec::new(),
        }
    }
}

/// What the fit is doing, reported as it goes: "legs" (fitting `legs` from `modes`), "misfit" (the model nearer:
/// `modes` now, `misfit`, `curves`), "trying" (a mode more at `at`), "added", "refused" (`why`: "gain" or "held"),
/// "dropped" (`modes`: the ones the band doesn't hold).
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub kind: &'static str,
    /// Each leg fitted: "up", "down" or "steady".
    pub legs: Vec<&'static str>,
    /// (rpm, ζ).
    pub modes: Vec<(f64, f64)>,
    pub misfit: f64,
    pub at: f64,
    pub why: &'static str,
    /// Each leg's (rpm, model over the band's largest vector).
    pub curves: Vec<Curve>,
}

impl Step {
    fn new(kind: &'static str, legs: Vec<&'static str>) -> Self {
        Self {
            kind,
            legs,
            modes: Vec::new(),
            misfit: f64::NAN,
            at: f64::NAN,
            why: "",
            curves: Vec::new(),
        }
    }
}

/// The fit was asked to stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stopped;

/// Each step reported; `false` stops the fit.
pub type Report<'a> = &'a mut dyn FnMut(Step) -> bool;

fn names(legs: &[SweptLeg]) -> Vec<&'static str> {
    legs.iter()
        .map(|l| {
            if l.rate > 0.0 {
                "up"
            } else if l.rate < 0.0 {
                "down"
            } else {
                "steady"
            }
        })
        .collect()
}

/// λ for a damped speed (rpm) and ζ.
pub fn pole(rpm: f64, zeta: f64) -> c64 {
    let wd = rpm * RPM;
    c64::new(-zeta * wd / (1.0 - zeta * zeta).sqrt(), wd)
}

/// numpy's complex `expm1`: exact near 0.
fn expm1(z: c64) -> c64 {
    let a = (z.im / 2.0).sin();
    c64::new(z.re.exp_m1() * z.im.cos() - 2.0 * a * a, z.re.exp() * z.im.sin())
}

/// A leg's time grid, fixed for the search: t from the start speed, its speeds Ω (rad/s), the ramp α (rad/s²).
#[derive(Clone, Debug)]
struct Grid {
    t: Vec<f64>,
    omega: Vec<f64>,
    alpha: f64,
}

fn grid(leg: &SweptLeg, lo: f64, hi: f64, wmax: f64) -> Grid {
    let alpha = leg.rate * RPM;
    let margin = (MARGIN * (hi - lo))
        .max(MIN_MARGIN)
        .max(3.0 * leg.settling * leg.rate.abs());
    let least = leg.rpm.iter().copied().fold(f64::INFINITY, f64::min);
    let most = leg.rpm.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let (a, b) = if alpha > 0.0 {
        ((lo - margin).max(least), hi)
    } else {
        ((hi + margin).min(most), lo)
    };
    let (a, b) = (a * RPM, b * RPM);
    let span = (b - a).abs() / alpha.abs();
    let fastest = ZETA.1 * wmax
        + (wmax - a.min(b))
            .abs()
            .max((a.max(b) - wmax * (1.0 - 2.0 * SPAN)).abs());
    let mut h = (STEP / fastest).min(TWO_PI / a.max(b) / REV_STEPS);
    if leg.settling != 0.0 {
        h = h.min(leg.settling / SETTLE_TAUS / 20.0);
    }
    let n = ((span / h).ceil() as usize).max(50);
    let end = span + 4.0 * TWO_PI / a.min(b); // a little past the band: a revolution's other half
    let t: Vec<f64> = (0..=n).map(|i| end * i as f64 / n as f64).collect();
    let omega = t.iter().map(|t| a + alpha * t).collect();
    Grid { t, omega, alpha }
}

/// numpy's `interp` of one series at `at` (clamped at the ends).
fn interp(at: f64, t: &[f64], x: &[c64]) -> c64 {
    let n = t.len();
    if at <= t[0] {
        return x[0];
    }
    if at >= t[n - 1] {
        return x[n - 1];
    }
    let j = t.partition_point(|v| *v <= at).clamp(1, n - 1);
    let f = (at - t[j - 1]) / (t[j] - t[j - 1]);
    c64::new(
        x[j - 1].re + f * (x[j].re - x[j - 1].re),
        x[j - 1].im + f * (x[j].im - x[j - 1].im),
    )
}

/// The leg's tracker on the series u (on the grid, [time][pole]) read at the speeds `rpm`: [speed][pole]. An
/// `image` series rotates with e^{-2iφ} counted from the grid's start: each reading turns it to the angle its
/// keyphasor mark sets.
fn track(leg: &SweptLeg, g: &Grid, rpm: &[f64], u: &[Vec<c64>], image: bool) -> Vec<Vec<c64>> {
    let (t, w0) = (&g.t, g.omega[0]);
    let m = u[0].len();
    let turn = |at: f64| -> c64 {
        if image {
            c64::from_polar(1.0, 2.0 * (w0 * at + 0.5 * g.alpha * at * at))
        } else {
            c64::new(1.0, 0.0)
        }
    };
    let column = |series: &[Vec<c64>], j: usize| -> Vec<c64> { series.iter().map(|row| row[j]).collect() };
    if leg.settling != 0.0 {
        let tau = leg.settling / SETTLE_TAUS;
        let h0 = t[1] - t[0];
        let beta = (-h0 / tau).exp();
        let gamma = tau * (1.0 - beta) / h0;
        let b = [1.0 - gamma, gamma - beta];
        // settled at the start: on w, each lag's output is its input; on the image, turning at -2Ω, u/(1 - 2iΩτ)
        let settled = if image {
            c64::new(1.0, 0.0) / c64::new(1.0, -2.0 * w0 * tau)
        } else {
            c64::new(1.0, 0.0)
        };
        let mut y: Vec<Vec<c64>> = u.to_vec();
        for _ in 0..2 {
            for j in 0..m {
                let mut z = (settled - b[0]) * y[0][j];
                for row in y.iter_mut() {
                    let x = row[j];
                    let out = x * b[0] + z;
                    z = x * b[1] + out * beta;
                    row[j] = out;
                }
            }
        }
        let cols: Vec<Vec<c64>> = (0..m).map(|j| column(&y, j)).collect();
        return rpm
            .iter()
            .map(|r| {
                let tc = (r * RPM - w0) / g.alpha;
                (0..m).map(|j| interp(tc, t, &cols[j]) * turn(tc)).collect()
            })
            .collect();
    }
    // the mean over the revolution whose mean speed is N: centered on tc, 2π/Ω long; ∫ u Ω dt / 2π
    let k = t.len();
    let mut integral = vec![vec![c64::new(0.0, 0.0); m]; k];
    for i in 1..k {
        let h = t[i] - t[i - 1];
        for j in 0..m {
            let d = (u[i][j] * g.omega[i] + u[i - 1][j] * g.omega[i - 1]) * (0.5 * h);
            integral[i][j] = integral[i - 1][j] + d;
        }
    }
    let cols: Vec<Vec<c64>> = (0..m).map(|j| column(&integral, j)).collect();
    rpm.iter()
        .map(|r| {
            let w = r * RPM;
            let tc = (w - w0) / g.alpha;
            let (t1, t2) = (tc - PI / w, tc + PI / w);
            (0..m)
                .map(|j| (interp(t2, t, &cols[j]) - interp(t1, t, &cols[j])) / TWO_PI * turn(t1))
                .collect()
        })
        .collect()
}

/// Each pole's response to a force Ω^power e^{iφ} as the leg's tracker reads it at the speeds `rpm`, [speed][pole]
/// each: A, what a mode's coefficient c multiplies, and B, the 2X image's, which c̄ multiplies (V = c A + c̄ B);
/// divided by Ω² if the leg's vectors are.
fn columns(leg: &SweptLeg, g: Option<&Grid>, rpm: &[f64], poles: &[c64], power: i32) -> (Vec<Vec<c64>>, Vec<Vec<c64>>) {
    let i = c64::new(0.0, 1.0);
    let (mut a, mut b): (Vec<Vec<c64>>, Vec<Vec<c64>>) = match g {
        None => {
            // steady: no image
            let a = rpm
                .iter()
                .map(|r| {
                    let w = r * RPM;
                    poles
                        .iter()
                        .map(|p| c64::new(w.powi(power), 0.0) / (i * w - p))
                        .collect()
                })
                .collect();
            let b = vec![vec![c64::new(0.0, 0.0); poles.len()]; rpm.len()];
            (a, b)
        }
        Some(g) => {
            let k = g.t.len();
            let w0 = g.omega[0];
            let mut w = vec![vec![c64::new(0.0, 0.0); poles.len()]; k];
            for (j, p) in poles.iter().enumerate() {
                w[0][j] = c64::new(w0.powi(power), 0.0) / (i * w0 - p);
                for s in 0..k - 1 {
                    let h = g.t[s + 1] - g.t[s];
                    let mid = g.omega[s] + 0.5 * g.alpha * h;
                    let a = p - i * mid;
                    let l = a * h;
                    let step = expm1(l) / a * mid.powi(power);
                    w[s + 1][j] = l.exp() * w[s][j] + step;
                }
            }
            let a = track(leg, g, rpm, &w, false);
            let image: Vec<Vec<c64>> = w
                .iter()
                .zip(&g.t)
                .map(|(row, t)| {
                    let phase = w0 * t + 0.5 * g.alpha * t * t;
                    let e = c64::from_polar(1.0, -2.0 * phase);
                    row.iter().map(|x| x.conj() * e).collect()
                })
                .collect();
            let b = track(leg, g, rpm, &image, true);
            (a, b)
        }
    };
    if leg.weighted {
        for (r, (ra, rb)) in rpm.iter().zip(a.iter_mut().zip(b.iter_mut())) {
            let w2 = (r * RPM).powi(2);
            for x in ra.iter_mut().chain(rb.iter_mut()) {
                *x /= w2;
            }
        }
    }
    (a, b)
}

/// The search: Levenberg–Marquardt held inside the bounds, in units of `scale`, its Jacobian by forward differences
/// (SciPy's step, turned back from a bound). `None`: stopped. Returns (x, converged).
fn search(
    residual: &mut dyn FnMut(&[f64]) -> Option<Vec<f64>>,
    x0: &[f64],
    lower: &[f64],
    upper: &[f64],
    scale: &[f64],
) -> Option<(Vec<f64>, bool)> {
    let n = x0.len();
    let cost = |r: &[f64]| r.iter().map(|v| v * v).sum::<f64>();
    let clamp = |x: &mut [f64]| {
        for k in 0..n {
            x[k] = x[k].clamp(lower[k], upper[k]);
        }
    };
    let mut x = x0.to_vec();
    clamp(&mut x);
    let mut r = residual(&x)?;
    let mut c = cost(&r);
    let mut lambda = 1.0; // small first steps, as a trust region starts
    for _ in 0..200 {
        // the Jacobian in scaled units: J_z = J_x scale
        let mut jac = vec![vec![0.0; n]; r.len()];
        for k in 0..n {
            let mut h = f64::EPSILON.sqrt() * x[k].abs().max(1.0);
            if x[k] + h > upper[k] {
                h = -h;
            }
            let mut xh = x.clone();
            xh[k] += h;
            let rh = residual(&xh)?;
            let dk = xh[k] - x[k];
            for (row, (a, b)) in jac.iter_mut().zip(rh.iter().zip(&r)) {
                row[k] = (a - b) / dk * scale[k];
            }
        }
        let mut jtj = vec![vec![0.0; n]; n];
        let mut grad = vec![0.0; n];
        for (row, rv) in jac.iter().zip(&r) {
            for a in 0..n {
                grad[a] += row[a] * rv;
                for b in 0..n {
                    jtj[a][b] += row[a] * row[b];
                }
            }
        }
        loop {
            let m = Mat::<f64>::from_fn(n, n, |a, b| {
                jtj[a][b] + if a == b { lambda * jtj[a][a].max(1e-12) } else { 0.0 }
            });
            let rhs = Mat::<f64>::from_fn(n, 1, |a, _| -grad[a]);
            let dz = lstsq_real(&m, &rhs);
            let mut xn: Vec<f64> = (0..n).map(|k| x[k] + dz[(k, 0)] * scale[k]).collect();
            clamp(&mut xn);
            let moved = (0..n).map(|k| ((xn[k] - x[k]) / scale[k]).powi(2)).sum::<f64>().sqrt();
            let rn = residual(&xn)?;
            let cn = cost(&rn);
            if cn < c {
                let gain = c - cn;
                x = xn;
                r = rn;
                c = cn;
                lambda = (lambda / 3.0).max(1e-12);
                if gain <= 1e-14 * c || moved <= 1e-12 {
                    return Some((x, true));
                }
                break;
            }
            lambda *= 4.0;
            if lambda > 1e14 || moved <= 1e-12 {
                return Some((x, true)); // no step lowers it: at the minimum, or held at a bound
            }
        }
    }
    Some((x, false))
}

/// The modes started at `start` ((damped speed rpm, ζ) each) fitted together to the legs' vectors on `sensors` over
/// the band lo–hi (rpm): the run modeled at each leg's ramp and read by its tracker, each mode driven as `forcing`
/// says; with several legs and `each`, each leg is fitted alone first and the joint fit starts from their mean.
#[allow(clippy::too_many_arguments)]
pub fn swept(
    legs: &[SweptLeg],
    sensors: &[usize],
    lo: f64,
    hi: f64,
    start: &[(f64, f64)],
    forcing: Forcing,
    each: bool,
    report: Report,
) -> Result<SweptFit, Stopped> {
    let mut out = SweptFit::empty();
    if start.is_empty() {
        out.notes.push("no start".into());
        return Ok(out);
    }
    let m = start.len();
    let powers = forcing.powers();
    let q = m * powers.len(); // the model's columns: each mode under each force
    let rpm0: Vec<f64> = start.iter().map(|s| s.0).collect(); // the bounds stay about the caller's start
    let mut x0: Vec<f64> = start
        .iter()
        .flat_map(|(_, z)| [0.0, z.max(ZETA.0 * 2.0).min(ZETA.1 / 2.0).ln()])
        .collect();
    let lower: Vec<f64> = start.iter().flat_map(|_| [-SPAN, ZETA.0.ln()]).collect();
    let upper: Vec<f64> = start.iter().flat_map(|_| [SPAN, ZETA.1.ln()]).collect();
    if legs.len() > 1 && each {
        // each leg alone first: the legs' mean is a start the joint fit can't be led astray from
        for leg in legs {
            let alone = swept(std::slice::from_ref(leg), sensors, lo, hi, start, forcing, true, report)?;
            out.alone.push(alone);
        }
        if out.alone.iter().all(|a| !a.found.is_empty()) {
            let k_legs = out.alone.len() as f64;
            for k in 0..m {
                let mean_rpm = out.alone.iter().map(|a| a.found[k].rpm).sum::<f64>() / k_legs;
                let mean_z = out.alone.iter().map(|a| a.found[k].zeta.ln()).sum::<f64>() / k_legs;
                x0[2 * k] = (mean_rpm / rpm0[k] - 1.0).clamp(lower[2 * k], upper[2 * k]);
                x0[2 * k + 1] = mean_z.clamp(lower[2 * k + 1], upper[2 * k + 1]);
            }
        }
    }
    let picked: Vec<Curve> = legs
        .iter()
        .map(|leg| {
            let mut idx: Vec<usize> = (0..leg.rpm.len())
                .filter(|i| leg.rpm[*i] >= lo && leg.rpm[*i] <= hi)
                .collect();
            idx.sort_by(|a, b| leg.rpm[*a].total_cmp(&leg.rpm[*b]));
            (
                idx.iter().map(|i| leg.rpm[*i]).collect(),
                idx.iter()
                    .map(|i| sensors.iter().map(|s| leg.vectors[*i][*s]).collect())
                    .collect(),
            )
        })
        .collect();
    let n: usize = picked.iter().map(|(r, _)| r.len()).sum();
    if n < 2 * q + 2 * legs.len() {
        out.notes.push("few".into());
        return Ok(out);
    }
    let s = sensors.len();
    let mut d: Vec<Vec<c64>> = picked.iter().flat_map(|(_, v)| v.iter().cloned()).collect();
    let largest = d.iter().flatten().map(|x| x.norm()).fold(0.0, f64::max);
    let scale = if largest > 0.0 { largest } else { 1.0 };
    for row in d.iter_mut() {
        for x in row.iter_mut() {
            *x /= scale;
        }
    }
    let wmax = start.iter().map(|s| s.0).fold(f64::NEG_INFINITY, f64::max) * (1.0 + SPAN) * RPM;
    let grids: Vec<Option<Grid>> = legs
        .iter()
        .map(|leg| (leg.rate != 0.0).then(|| grid(leg, lo, hi, wmax)))
        .collect();
    let leg_of: Vec<usize> = picked
        .iter()
        .enumerate()
        .flat_map(|(k, (r, _))| std::iter::repeat_n(k, r.len()))
        .collect();
    let cols = 2 * q + 2 * legs.len();

    let poles_at = |x: &[f64]| -> Vec<c64> {
        (0..m)
            .map(|k| pole(rpm0[k] * (1.0 + x[2 * k]), x[2 * k + 1].exp()))
            .collect()
    };
    // The model's complex columns for real unknowns: Re c and Im c of each mode under each force (c A + c̄ B = Re c
    // (A + B) + Im c i(A - B)), and each leg's offset's, 1 and i. [row][column].
    let design = |x: &[f64]| -> Vec<Vec<c64>> {
        let poles = poles_at(x);
        let mut g = vec![vec![c64::new(0.0, 0.0); cols]; n];
        for (pi, power) in powers.iter().enumerate() {
            let mut row = 0;
            for ((leg, gr), (r, _)) in legs.iter().zip(&grids).zip(&picked) {
                let (a, b) = columns(leg, gr.as_ref(), r, &poles, *power);
                for (ra, rb) in a.iter().zip(&b) {
                    for k in 0..m {
                        let c = pi * m + k;
                        g[row][c] = ra[k] + rb[k];
                        g[row][q + c] = c64::new(0.0, 1.0) * (ra[k] - rb[k]);
                    }
                    row += 1;
                }
            }
        }
        for (row, k) in leg_of.iter().enumerate() {
            g[row][2 * q + k] = c64::new(1.0, 0.0);
            g[row][2 * q + legs.len() + k] = c64::new(0.0, 1.0);
        }
        g
    };
    // The real unknowns [column][sensor] and the residual [row][sensor], each column scaled to 1 for the solve.
    let solve = |g: &[Vec<c64>]| -> (Vec<Vec<f64>>, Vec<Vec<c64>>) {
        let mut size = vec![0.0f64; cols];
        for row in g {
            for (c, x) in row.iter().enumerate() {
                size[c] = size[c].max(x.norm());
            }
        }
        for v in size.iter_mut() {
            if *v == 0.0 {
                *v = 1.0;
            }
        }
        let a = Mat::<f64>::from_fn(2 * n, cols, |r, c| {
            let x = g[r % n][c] / size[c];
            if r < n { x.re } else { x.im }
        });
        let b = Mat::<f64>::from_fn(2 * n, s, |r, c| if r < n { d[r][c].re } else { d[r - n][c].im });
        let coef = lstsq_real(&a, &b);
        let miss = (0..n)
            .map(|r| {
                (0..s)
                    .map(|j| {
                        let model: c64 = (0..cols).map(|c| g[r][c] / size[c] * coef[(c, j)]).sum();
                        d[r][j] - model
                    })
                    .collect()
            })
            .collect();
        let coef = (0..cols)
            .map(|c| (0..s).map(|j| coef[(c, j)] / size[c]).collect())
            .collect();
        (coef, miss)
    };
    let norm = |v: &[Vec<c64>]| v.iter().flatten().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
    let d_norm = norm(&d);
    let leg_names = names(legs);

    let mut first = Step::new("legs", leg_names.clone());
    first.modes = start.to_vec();
    if !report(first) {
        return Err(Stopped);
    }
    let mut best = f64::INFINITY;
    let mut residual = |x: &[f64]| -> Option<Vec<f64>> {
        let (_, miss) = solve(&design(x));
        let size = norm(&miss) / d_norm;
        if size < best {
            best = size;
            let mut curves = Vec::new();
            let mut row = 0;
            for (r, _) in &picked {
                let model = (row..row + r.len())
                    .map(|k| d[k].iter().zip(&miss[k]).map(|(a, b)| a - b).collect())
                    .collect();
                curves.push((r.clone(), model));
                row += r.len();
            }
            let mut step = Step::new("misfit", leg_names.clone());
            step.modes = (0..m)
                .map(|k| (rpm0[k] * (1.0 + x[2 * k]), x[2 * k + 1].exp()))
                .collect();
            step.misfit = size;
            step.curves = curves;
            if !report(step) {
                return None;
            }
        }
        let flat: Vec<c64> = miss.into_iter().flatten().collect();
        Some(flat.iter().map(|z| z.re).chain(flat.iter().map(|z| z.im)).collect())
    };
    let x_scale: Vec<f64> = (0..m).flat_map(|_| [0.01, 0.3]).collect();
    let (x, converged) = search(&mut residual, &x0, &lower, &upper, &x_scale).ok_or(Stopped)?;
    if !converged {
        out.notes.push("failed".into());
    }
    let near = |a: f64, b: f64| (a - b).abs() <= 1e-6 + 1e-5 * b.abs(); // np.isclose(atol=1e-6)
    if (0..2 * m).any(|k| near(x[k], lower[k]) || near(x[k], upper[k])) {
        out.notes.push("edge".into());
    }
    let g = design(&x);
    let (coef, _) = solve(&g);
    let model: Vec<Vec<c64>> = g
        .iter()
        .map(|row| {
            (0..s)
                .map(|j| (0..cols).map(|c| row[c] * coef[c][j]).sum::<c64>() * scale)
                .collect()
        })
        .collect();
    let miss: f64 = d
        .iter()
        .zip(&model)
        .flat_map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a * scale - b).norm_sqr()))
        .sum::<f64>()
        .sqrt();
    out.misfit = miss / (d_norm * scale);
    let width = legs[0].vectors.first().map_or(0, Vec::len);
    let poles = poles_at(&x);
    for k in 0..m {
        let wd = poles[k].im;
        // the mode's coefficients at its critical: each force's at its own size there (Ω^power)
        let mut shape = vec![c64::new(0.0, 0.0); width];
        for (j, sensor) in sensors.iter().enumerate() {
            shape[*sensor] = powers
                .iter()
                .enumerate()
                .map(|(pi, power)| {
                    let c = pi * m + k;
                    c64::new(coef[c][j], coef[q + c][j]) * scale * wd.powi(*power)
                })
                .sum();
        }
        out.found.push(Found {
            rpm: rpm0[k] * (1.0 + x[2 * k]),
            zeta: x[2 * k + 1].exp(),
            shape,
            sensor: None,
        });
    }
    let mut row = 0;
    for (r, _) in &picked {
        let full = (row..row + r.len())
            .map(|k| {
                let mut v = vec![c64::new(f64::NAN, 0.0); width];
                for (j, sensor) in sensors.iter().enumerate() {
                    v[*sensor] = model[k][j];
                }
                v
            })
            .collect();
        out.curves.push((r.clone(), full));
        row += r.len();
    }
    out.steady = Some(steady(
        legs[0].weighted,
        lo,
        hi,
        &poles,
        powers,
        &coef,
        q,
        legs.len(),
        scale,
        sensors,
        width,
    ));
    Ok(out)
}

/// The fitted modes held at each speed of the band (`SweptFit::steady`).
#[allow(clippy::too_many_arguments)]
fn steady(
    weighted: bool,
    lo: f64,
    hi: f64,
    poles: &[c64],
    powers: &[i32],
    coef: &[Vec<f64>],
    q: usize,
    legs: usize,
    scale: f64,
    sensors: &[usize],
    width: usize,
) -> Curve {
    let rpm: Vec<f64> = (0..STEADY_POINTS)
        .map(|i| lo + (hi - lo) * i as f64 / (STEADY_POINTS - 1) as f64)
        .collect();
    let still = SweptLeg {
        rpm: rpm.clone(),
        vectors: vec![vec![c64::new(0.0, 0.0); width]; rpm.len()],
        rate: 0.0,
        settling: 0.0,
        weighted,
    };
    let m = poles.len();
    let a: Vec<Vec<Vec<c64>>> = powers
        .iter()
        .map(|p| columns(&still, None, &rpm, poles, *p).0)
        .collect();
    let s = sensors.len();
    let offsets: Vec<c64> = (0..s)
        .map(|j| {
            (0..legs)
                .map(|k| c64::new(coef[2 * q + k][j], coef[2 * q + legs + k][j]))
                .sum::<c64>()
                / legs as f64
        })
        .collect();
    let curve = (0..rpm.len())
        .map(|r| {
            let mut v = vec![c64::new(f64::NAN, 0.0); width];
            for (j, sensor) in sensors.iter().enumerate() {
                let mut x = c64::new(0.0, 0.0);
                for (pi, ap) in a.iter().enumerate() {
                    for (k, v) in ap[r].iter().enumerate() {
                        let c = pi * m + k;
                        x += v * coef[c][j] + c64::new(0.0, 1.0) * v * coef[q + c][j];
                    }
                }
                v[*sensor] = (x + offsets[j]) * scale;
            }
            v
        })
        .collect();
    (rpm, curve)
}

/// A mode the run can show: its ζ off both bounds.
fn held(mode: &Found) -> bool {
    HELD_FLOOR * ZETA.0 < mode.zeta && mode.zeta < 0.99 * ZETA.1
}

fn starts(found: &[Found], keep: impl Fn(&Found) -> bool) -> Vec<(f64, f64)> {
    found.iter().filter(|x| keep(x)).map(|x| (x.rpm, x.zeta)).collect()
}

/// `swept` from `start`, then a mode more where the misfit peaks, kept while each cuts the misfit by `GROW_GAIN` at
/// least and is held, to `most` modes, after dropping any mode the start gave that isn't.
#[allow(clippy::too_many_arguments)]
pub fn grow(
    legs: &[SweptLeg],
    sensors: &[usize],
    lo: f64,
    hi: f64,
    start: &[(f64, f64)],
    forcing: Forcing,
    most: usize,
    report: Report,
) -> Result<SweptFit, Stopped> {
    let leg_names = names(legs);
    let mut fit = pruned(legs, sensors, lo, hi, start, forcing, false, report)?;
    while !fit.found.is_empty() && fit.found.len() < most {
        let (mut worst, mut at) = (0.0, f64::NAN);
        for (leg, (r, model)) in legs.iter().zip(&fit.curves) {
            let mut idx: Vec<usize> = (0..leg.rpm.len())
                .filter(|i| leg.rpm[*i] >= lo && leg.rpm[*i] <= hi)
                .collect();
            idx.sort_by(|a, b| leg.rpm[*a].total_cmp(&leg.rpm[*b]));
            for (j, i) in idx.iter().enumerate() {
                let miss = sensors
                    .iter()
                    .map(|s| (leg.vectors[*i][*s] - model[j][*s]).norm_sqr())
                    .sum::<f64>()
                    .sqrt();
                if miss > worst {
                    // the first largest of each leg, the legs in turn: as the Python's argmax
                    worst = miss;
                    at = r[j];
                }
            }
        }
        if !at.is_finite() {
            break;
        }
        let mut more = starts(&fit.found, |_| true);
        more.push((at, GROW_ZETA));
        more.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let mut trying = Step::new("trying", leg_names.clone());
        trying.at = at;
        if !report(trying) {
            return Err(Stopped);
        }
        let bigger = swept(legs, sensors, lo, hi, &more, forcing, false, report)?;
        if bigger.found.is_empty() || bigger.misfit > (1.0 - GROW_GAIN) * fit.misfit {
            let mut refused = Step::new("refused", leg_names.clone());
            refused.at = at;
            refused.why = "gain";
            if !report(refused) {
                return Err(Stopped);
            }
            break;
        }
        if !bigger.found.iter().all(held) {
            let mut refused = Step::new("refused", leg_names.clone());
            refused.at = at;
            refused.why = "held";
            if !report(refused) {
                return Err(Stopped);
            }
            break;
        }
        let mut added = Step::new("added", leg_names.clone());
        added.modes = starts(&bigger.found, |_| true);
        added.misfit = bigger.misfit;
        added.at = at;
        if !report(added) {
            return Err(Stopped);
        }
        fit = bigger;
    }
    if legs.len() == 1 {
        return Ok(fit);
    }
    let mut joint = swept(
        legs,
        sensors,
        lo,
        hi,
        &starts(&fit.found, |_| true),
        forcing,
        true,
        report,
    )?;
    if joint.found.len() > 1 && !joint.found.iter().all(held) {
        // refitted jointly only: each leg's own fit is a row of its own, and refitting it each time is slow
        let alone = std::mem::take(&mut joint.alone);
        joint = pruned(
            legs,
            sensors,
            lo,
            hi,
            &starts(&joint.found, held),
            forcing,
            false,
            report,
        )?;
        joint.alone = alone;
    }
    Ok(joint)
}

/// `swept`, refitted without any mode it found that the band doesn't hold, while one is left.
#[allow(clippy::too_many_arguments)]
fn pruned(
    legs: &[SweptLeg],
    sensors: &[usize],
    lo: f64,
    hi: f64,
    start: &[(f64, f64)],
    forcing: Forcing,
    each: bool,
    report: Report,
) -> Result<SweptFit, Stopped> {
    let mut fit = swept(legs, sensors, lo, hi, start, forcing, each, report)?;
    while fit.found.len() > 1 && !fit.found.iter().all(held) {
        let mut dropped = Step::new("dropped", names(legs));
        dropped.modes = starts(&fit.found, |x| !held(x));
        if !report(dropped) {
            return Err(Stopped);
        }
        fit = swept(legs, sensors, lo, hi, &starts(&fit.found, held), forcing, each, report)?;
    }
    Ok(fit)
}

// The trials' plain form (`plain`).
crate::plain_by_name!(Forcing, |n: &str| Forcing::ALL.into_iter().find(|f| f.key() == n));
