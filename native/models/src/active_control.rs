//! Active vibration control on the chain, as `core/active_control.py`, which this mirrors: velocity feedback,
//! collocation, spillover, actuator lag, against a TMD.
//!
//! A `Controller` measures one mass's velocity (or, with `Law::Position`, its displacement) and pushes on another (or
//! the same) with u = −g ẋ_s (u = −g x_s) through two first-order lags of time constant τ (a sensor filter and the
//! actuator). `control_loop` is the chain's state space with the loop open, the actuator's force an input and the
//! force the loop asks for a row of the state; `Loop::closed` closes it, so its poles give each mode's damping
//! exactly. `modal_damping_estimate` is the light-feedback estimate Δζ_r = g φ_r(a) φ_r(s) / 2ω_r; `tmd_for` is Den
//! Hartog's absorber on mode 1; `skyhook` the single-mass isolator's transmissibilities.
//!
//! Working on it: `tracked_damping` pairs poles by `complex_modes::linear_sum_assignment`, as SciPy's; checked
//! against `tests/golden/active_control.json` (`tests/active_control.rs`).

use faer::{Mat as FMat, c64};
use vib_kernels::linalg::Mat;

use crate::Result;
use crate::chain::ChainSystem;
use crate::cms_response::second_order;
use crate::complex_modes::linear_sum_assignment;
use crate::frame_response::state_receptance;
use crate::modal::normal_modes;

pub const TWO_PI: f64 = 2.0 * std::f64::consts::PI;

/// What's fed back: the sensor's velocity, or its displacement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Law {
    Velocity,
    Position,
}

impl Law {
    pub fn text(self) -> &'static str {
        match self {
            Law::Velocity => "velocity",
            Law::Position => "position",
        }
    }

    pub fn from_text(text: &str) -> Option<Law> {
        [Law::Velocity, Law::Position].into_iter().find(|l| l.text() == text)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Controller {
    pub sensor: usize,   // mass index whose velocity (or displacement) is measured
    pub actuator: usize, // mass index pushed on
    pub gain: f64,       // N·s/m (N/m for Position)
    pub lag: f64,        // s, each of the two lags' time constant (0: ideal)
    pub law: Law,
}

impl Default for Controller {
    fn default() -> Self {
        Controller {
            sensor: 3,
            actuator: 3,
            gain: 20.0,
            lag: 0.0,
            law: Law::Velocity,
        }
    }
}

/// An absorber hung from a mass: (mass index, m, k, c).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tmd {
    pub mass: usize,
    pub m: f64,
    pub k: f64,
    pub c: f64,
}

/// The chain (with an absorber, if one hangs on it) and the loop, opened at the actuator: z' = A z + B f + b u,
/// u = k·z the force the loop asks for, f a force on each of the chain's masses, x = C_x z.
#[derive(Clone)]
pub struct Loop {
    pub a: Mat,
    pub b: Mat,       // a column a mass
    pub bu: Vec<f64>, // the actuator's column
    pub k: Vec<f64>,  // the force the loop asks for, as a row of the state (0 with no controller)
    pub cx: Mat,
    pub n: usize, // the chain's masses (the absorber's state follows them)
}

impl Loop {
    /// A + b kᵀ: the loop closed.
    pub fn closed(&self) -> Mat {
        let s = self.a.rows;
        let mut c = self.a.clone();
        for i in 0..s {
            for j in 0..s {
                c.set(i, j, c.at(i, j) + self.bu[i] * self.k[j]);
            }
        }
        c
    }
}

/// The chain and the loop, opened at the actuator (`loop`): its masses' states, the absorber's, then the lags'
/// (τu̇₁ = −u₁ − g y_s, τu̇₂ = u₁ − u₂, the force u₂).
pub fn control_loop(system: &ChainSystem, ctrl: Option<&Controller>, tmd: Option<&Tmd>) -> Loop {
    let (m0, c0, k0) = system.matrices();
    let n = system.n();
    let m = n + usize::from(tmd.is_some());
    let grow = |x: &Mat| {
        let mut g = Mat::zeros(m, m);
        for i in 0..n {
            for j in 0..n {
                g.set(i, j, x.at(i, j));
            }
        }
        g
    };
    let (mut mm, mut cc, mut kk) = (grow(&m0), grow(&c0), grow(&k0));
    if let Some(t) = tmd {
        let j = t.mass;
        mm.set(n, n, t.m);
        for (mat, v) in [(&mut kk, t.k), (&mut cc, t.c)] {
            mat.set(j, j, mat.at(j, j) + v);
            mat.set(n, n, mat.at(n, n) + v);
            mat.set(j, n, mat.at(j, n) - v);
            mat.set(n, j, mat.at(n, j) - v);
        }
    }
    let a_idx = ctrl.map_or(0, |c| c.actuator);
    let cols: Vec<Vec<f64>> = (0..=n)
        .map(|e| {
            (0..m)
                .map(|i| {
                    let unit = if e < n { (i == e) as u8 as f64 } else { 0.0 };
                    unit + if e == n && i == a_idx { 1.0 } else { 0.0 }
                })
                .collect()
        })
        .collect();
    let refs: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
    let (a2, b2) = second_order(&mm, &cc, &kk, &refs);
    let lagged = ctrl.is_some_and(|c| c.lag > 0.0);
    let size = 2 * m + if lagged { 2 } else { 0 };
    let mut a = Mat::zeros(size, size);
    for i in 0..2 * m {
        for j in 0..2 * m {
            a.set(i, j, a2.at(i, j));
        }
    }
    let mut b = Mat::zeros(size, n);
    let mut bu = vec![0.0; size];
    for (i, u) in bu.iter_mut().enumerate().take(2 * m) {
        for j in 0..n {
            b.set(i, j, b2.at(i, j));
        }
        *u = b2.at(i, n);
    }
    let mut k = vec![0.0; size];
    if let Some(c) = ctrl {
        let y = c.sensor + if c.law == Law::Position { 0 } else { m }; // the sensed state
        if lagged {
            let t = c.lag;
            a.set(2 * m, y, -c.gain / t);
            a.set(2 * m, 2 * m, -1.0 / t);
            a.set(2 * m + 1, 2 * m, 1.0 / t);
            a.set(2 * m + 1, 2 * m + 1, -1.0 / t);
            k[2 * m + 1] = 1.0;
        } else {
            k[y] = -c.gain;
        }
    }
    let mut cx = Mat::zeros(n, size);
    for i in 0..n {
        cx.set(i, i, 1.0);
    }
    Loop { a, b, bu, k, cx, n }
}

/// (A, B, C_x) of the chain with the loop closed (`closed_loop`).
pub fn closed_loop(system: &ChainSystem, ctrl: Option<&Controller>, tmd: Option<&Tmd>) -> (Mat, Mat, Mat) {
    let lp = control_loop(system, ctrl, tmd);
    (lp.closed(), lp.b.clone(), lp.cx.clone())
}

/// A's eigenvalues (NumPy's `eigvals`, in faer's order).
pub fn eigvals(a: &Mat) -> Vec<c64> {
    if a.rows == 0 {
        return Vec::new();
    }
    FMat::<f64>::from_fn(a.rows, a.cols, |i, j| a.at(i, j))
        .eigenvalues()
        .unwrap_or_default()
}

/// The closed loop's poles in the upper half plane (real ones included) at each of `gains`, and each pole's gain;
/// a gain's poles by size, then by real part (the Python's are in LAPACK's order, which the locus doesn't depend on).
pub fn root_locus(system: &ChainSystem, ctrl: &Controller, gains: &[f64]) -> (Vec<c64>, Vec<f64>) {
    let (mut roots, mut at) = (Vec::new(), Vec::new());
    for g in gains {
        let c = Controller { gain: *g, ..*ctrl };
        let mut up: Vec<c64> = eigvals(&closed_loop(system, Some(&c), None).0)
            .into_iter()
            .filter(|l| l.im >= 0.0)
            .collect();
        up.sort_by(|p, q| p.norm().total_cmp(&q.norm()).then(p.re.total_cmp(&q.re)));
        at.extend(std::iter::repeat_n(*g, up.len()));
        roots.extend(up);
    }
    (roots, at)
}

/// A's eigenvalues in the upper half plane (real ones included), by size.
pub fn poles(a: &Mat) -> Vec<c64> {
    let mut lam: Vec<c64> = eigvals(a).into_iter().filter(|l| l.im >= 0.0).collect();
    lam.sort_by(|p, q| p.norm().total_cmp(&q.norm()));
    lam
}

/// Receptance x_out / f_inp at the frequencies f (Hz).
pub fn frf(a: &Mat, b: &Mat, cx: &Mat, out: usize, inp: usize, f: &[f64]) -> Vec<c64> {
    let bcol: Vec<f64> = (0..b.rows).map(|i| b.at(i, inp)).collect();
    let crow: Vec<f64> = (0..cx.cols).map(|j| cx.at(out, j)).collect();
    state_receptance(a, &bcol, &crow, f)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pole {
    pub freq_hz: f64,
    pub zeta: f64,
}

/// The poles with Im > 0 (one per oscillating mode), by frequency.
pub fn oscillating_poles(a: &Mat) -> Vec<Pole> {
    let mut up: Vec<c64> = eigvals(a).into_iter().filter(|p| p.im > 1e-9).collect();
    up.sort_by(|p, q| p.norm().total_cmp(&q.norm()));
    up.iter()
        .map(|p| Pole {
            freq_hz: p.norm() / TWO_PI,
            zeta: -p.re / p.norm(),
        })
        .collect()
}

pub fn max_real(a: &Mat) -> f64 {
    eigvals(a).iter().map(|l| l.re).fold(f64::NEG_INFINITY, f64::max)
}

/// The chain's undamped modes: ω (rad/s), ascending, and Φ mass-normalized (`ChainSystem.modes("rad/s")`).
pub fn chain_modes(system: &ChainSystem) -> Result<(Vec<f64>, Mat)> {
    let (m, _, k) = system.matrices();
    let (w2, phi) = normal_modes(&k, &m, None, false)?;
    Ok((w2.iter().map(|w| w.max(0.0).sqrt()).collect(), phi))
}

/// Δζ_r = g φ_r(a) φ_r(s) / 2ω_r for each mode: light, ideal feedback, the modes left uncoupled.
pub fn modal_damping_estimate(system: &ChainSystem, ctrl: &Controller) -> Result<Vec<f64>> {
    let (w, phi) = chain_modes(system)?;
    Ok((0..w.len())
        .map(|r| ctrl.gain * phi.at(ctrl.actuator, r) * phi.at(ctrl.sensor, r) / (2.0 * w[r]))
        .collect())
}

/// Each mode's damping ratio (its pole followed from the first gain by continuity) at each gain; NaN once the pole
/// has reached the real axis. A row a gain, a column a mode.
pub fn tracked_damping(system: &ChainSystem, ctrl: &Controller, gains: &[f64]) -> Vec<Vec<f64>> {
    let n = system.n();
    let mut out = vec![vec![f64::NAN; n]; gains.len()];
    let mut prev: Vec<c64> = Vec::new();
    for (i, g) in gains.iter().enumerate() {
        let c = Controller { gain: *g, ..*ctrl };
        let lam = eigvals(&closed_loop(system, Some(&c), None).0);
        if i == 0 {
            let mut up: Vec<c64> = lam.into_iter().filter(|l| l.im > 1e-9).collect();
            up.sort_by(|p, q| p.norm().total_cmp(&q.norm()));
            up.truncate(n);
            prev = up;
        } else {
            let pool: Vec<c64> = lam.into_iter().filter(|l| l.im > -1e-9).collect();
            let cost: Vec<Vec<f64>> = prev
                .iter()
                .map(|p| pool.iter().map(|q| (p - q).norm()).collect())
                .collect();
            let (rows, cols) = linear_sum_assignment(&cost);
            let mut next = prev.clone();
            for (r, c) in rows.iter().zip(&cols) {
                next[*r] = pool[*c];
            }
            prev = next;
        }
        for (r, p) in prev.iter().enumerate() {
            let oscillating = p.im > 1e-9 * p.norm().max(1.0);
            out[i][r] = if oscillating { -p.re / p.norm() } else { f64::NAN };
        }
    }
    out
}

/// NumPy's `geomspace(a, b, n)`.
fn geomspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let (la, lb) = (a.log10(), b.log10());
    (0..n)
        .map(|i| match i {
            0 => a,
            _ if i == n - 1 => b,
            _ => 10f64.powf(la + (lb - la) * i as f64 / (n - 1) as f64),
        })
        .collect()
}

/// (g, ζ): the gain that damps `mode` most, collocated or not, and the damping it reaches.
pub fn best_gain(system: &ChainSystem, ctrl: &Controller, mode: usize, top: Option<f64>) -> Result<(f64, f64)> {
    let (w, _) = chain_modes(system)?;
    let heaviest = system.masses().iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let top = top.filter(|t| *t != 0.0).unwrap_or(20.0 * heaviest * w[w.len() - 1]);
    let mut gains = vec![0.0];
    gains.extend(geomspace(1e-3 * top, top, 400));
    let z = tracked_damping(system, ctrl, &gains);
    // nanargmax: the first largest
    let (mut best, mut at) = (f64::NAN, 0);
    for (i, row) in z.iter().enumerate() {
        let v = row[mode];
        if !v.is_nan() && (best.is_nan() || v > best) {
            best = v;
            at = i;
        }
    }
    Ok((gains[at], best))
}

/// Den Hartog's absorber on mode 1 at `mass`: m_t = μ × the mode's modal mass there (1/φ²), tuned to f = 1/(1 + μ)
/// and ζ = √(3μ / 8(1 + μ)³).
pub fn tmd_for(system: &ChainSystem, mass: usize, ratio: f64) -> Result<Tmd> {
    let (w, phi) = chain_modes(system)?;
    let modal_mass = 1.0 / phi.at(mass, 0).powi(2);
    let mt = ratio * modal_mass;
    let wt = w[0] / (1.0 + ratio);
    let zt = (3.0 * ratio / (8.0 * (1.0 + ratio).powi(3))).sqrt();
    Ok(Tmd {
        mass,
        m: mt,
        k: mt * wt * wt,
        c: 2.0 * zt * mt * wt,
    })
}

/// Transmissibility |X/Y| of a mass on a spring over a moving base, against r = ω/ω_n: a passive damper (to the
/// base), a skyhook damper (to an inertial frame) and both together.
pub fn skyhook(r: &[f64], zeta_passive: f64, zeta_sky: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let j = |x: f64| c64::new(0.0, x);
    let one = c64::new(1.0, 0.0);
    let (mut passive, mut sky, mut both) = (Vec::new(), Vec::new(), Vec::new());
    for r in r {
        let base = c64::new(1.0 - r * r, 0.0);
        passive.push(((one + j(2.0 * zeta_passive * r)) / (base + j(2.0 * zeta_passive * r))).norm());
        sky.push((one / (base + j(2.0 * zeta_sky * r))).norm());
        both.push(((one + j(2.0 * zeta_passive * r)) / (base + j(2.0 * (zeta_passive + zeta_sky) * r))).norm());
    }
    (passive, sky, both)
}

// The trials' plain form (`plain`).
crate::plain_by_name!(Law, Law::from_text);
