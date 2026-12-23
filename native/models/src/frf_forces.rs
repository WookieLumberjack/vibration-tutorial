//! The FRF matrix page's Forces tab (`view_models/frf_forces.py`): which force made a measured response, H turned
//! round.
//!
//! The selected cell picks both ends: the force on its column's mass (the first, if several), the sensor on its row's.
//! `identify` does the work once (the true force, G's SVD, the noisy measurement, the L-curve and the identified
//! force); `force_view` is the force against the true one, `lcurve_view` the L-curve, its corner and the solution
//! now, `picard_view` G's singular values and the data's coefficient on each. The noise is NumPy's draws
//! (`frf_draws`), so the port identifies from the Python's measurement.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/frf_views.rs` holds them to
//! `tests/golden/frf_views.json`.

use crate::chain::ChainSystem;
use crate::force_id::{self as fid, LAMBDAS, LCurve, Method, Problem, SAMPLES};
use crate::frf_draws::DRAWS;
use crate::frf_views::FrfTrial;
use crate::plot::Curve;
use crate::text::number;

pub const FLOOR: f64 = 1e-300; // what a log axis draws a zero as
pub const BLOWN_UP: f64 = 3.0; // an estimate past this many times the true force's peak is clipped on the plot

fn sig(x: f64) -> String {
    number(x, 3)
}

/// The measurement and what it gives back (`Identified`).
#[derive(Clone)]
pub struct Identified {
    pub force: usize,
    pub sensor: usize,
    pub h: f64,
    pub truth: Vec<f64>,
    pub problem: Problem,
    pub curve: LCurve,
    pub lam: Option<f64>, // Tikhonov's α, or the last singular value truncated SVD keeps; None for the plain inverse
    pub estimate: Vec<f64>,
}

impl Identified {
    pub fn error(&self) -> f64 {
        fid::error(&self.estimate, &self.truth)
    }

    /// How far G's singular values spread, those zero to round-off left out (under NumPy's `matrix_rank`
    /// tolerance, s₀ max(G's shape) ε).
    pub fn decades(&self) -> f64 {
        let s = &self.problem.s;
        let floor = s[0] * self.problem.g.rows.max(self.problem.g.cols) as f64 * f64::EPSILON;
        let kept: Vec<f64> = s.iter().copied().filter(|v| *v > floor).collect();
        (kept[0] / kept[kept.len() - 1]).log10()
    }
}

/// The page's force measured at its sensor and identified as `state` says (`identify`).
pub fn identify(state: &FrfTrial, system: &ChainSystem) -> crate::Result<Identified> {
    let force = *state.inputs.iter().min().ok_or("no force")?;
    let sensor = state.output;
    let h = fid::step_for(system, SAMPLES, 4.0);
    let truth = fid::force_history(state.shape, SAMPLES, h, state.width, &DRAWS)?;
    let g = fid::markov(system, force, &[sensor], state.measure, h, SAMPLES);
    let p = fid::set_up(g, &truth, state.noise / 100.0, &DRAWS)?;
    let curve = fid::l_curve(&p, LAMBDAS);
    let (lam, estimate) = match state.method {
        Method::Inverse => (None, fid::inverse(&p)),
        Method::Tsvd => {
            let keep = state.keep.clamp(1, p.s.len());
            (Some(p.s[keep - 1]), fid::tsvd(&p, keep))
        }
        Method::Tikhonov => {
            let lam = 10f64.powf(state.log_lam);
            (Some(lam), fid::tikhonov(&p, lam))
        }
    };
    Ok(Identified {
        force,
        sensor,
        h,
        truth,
        problem: p,
        curve,
        lam,
        estimate,
    })
}

/// What solved it, in words.
pub fn how(state: &FrfTrial, found: &Identified) -> String {
    match state.method {
        Method::Inverse => "the plain inverse".into(),
        Method::Tsvd => format!("truncated SVD, q = {}", state.keep),
        Method::Tikhonov => format!("Tikhonov, α = {}", sig(found.lam.expect("Tikhonov's α is set"))),
    }
}

#[derive(Clone, Debug)]
pub struct ForceView {
    pub title: String,
    pub truth: Curve,
    pub estimate: Curve,
    pub y_range: Option<(f64, f64)>, // clipped when the estimate is blown up; else None (fitted)
    pub smooth: bool,
    pub note: String,
}

pub fn force_view(state: &FrfTrial, found: &Identified) -> ForceView {
    let t: Vec<f64> = (0..SAMPLES).map(|k| k as f64 * found.h).collect();
    let top = found.truth.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let big = found.estimate.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let blown = big > BLOWN_UP * top;
    let measured = state.measure.label().to_lowercase();
    let title = format!(
        "The force on m{}, from m{}'s {measured} with {} % noise: the true one and the one worked back",
        found.force + 1,
        found.sensor + 1,
        number(state.noise, 3)
    );
    let mut note = format!(
        "Identified by {}: off by <b>{} %</b> (the error's norm against the force's). G's singular values span {} \
         decades.",
        how(state, found),
        sig(100.0 * found.error()),
        sig(found.decades())
    );
    if blown {
        note += &format!(
            " Its largest is {} times the true force's (clipped here).",
            sig(big / top)
        );
    }
    ForceView {
        title,
        truth: Curve::new(t.clone(), found.truth.clone()),
        estimate: Curve::new(t, found.estimate.clone()),
        y_range: blown.then_some((-1.5 * top, 1.5 * top)),
        smooth: !blown,
        note,
    }
}

#[derive(Clone, Debug)]
pub struct LCurveView {
    pub curve: Curve, // the residual against the force's size, a point an α
    pub corner: Curve,
    pub now: Curve, // the solution shown, if it is on the plot
    pub note: String,
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

pub fn lcurve_view(found: &Identified) -> LCurveView {
    let (c, p) = (&found.curve, &found.problem);
    let target = c.corner.ln();
    let mut k = 0;
    for (i, l) in c.lams.iter().enumerate() {
        if (l.ln() - target).abs() < (c.lams[k].ln() - target).abs() {
            k = i;
        }
    }
    let gf: Vec<f64> = (0..p.g.rows)
        .map(|i| p.g.row(i).iter().zip(&found.estimate).map(|(a, b)| a * b).sum::<f64>() - p.y[i])
        .collect();
    let (residual, size) = (norm(&gf), norm(&found.estimate));
    let now = if residual > 0.0 && size > 0.0 {
        Curve::point(residual, size)
    } else {
        Curve::new(Vec::new(), Vec::new())
    };
    let note = format!(
        "Each point an α: the residual ‖Gf − y‖ against the force's size ‖f‖. The diamond is the corner, α = {}; the \
         dot is the solution now. Left of the corner, a smaller α buys almost no residual and a much larger force \
         (noise); below it, a larger α smooths the force away. The noise's own norm is {}.",
        sig(c.corner),
        sig(p.noise)
    );
    LCurveView {
        curve: Curve::new(c.residual.clone(), c.size.clone()),
        corner: Curve::point(c.residual[k], c.size[k]),
        now,
        note,
    }
}

#[derive(Clone, Debug)]
pub struct PicardView {
    pub singular: Curve, // s_i against i
    pub data: Curve,     // |u_iᵀy| against i
    pub lam: Option<f64>,
    pub y_range: (f64, f64), // log₁₀
    pub note: String,
}

pub fn picard_view(state: &FrfTrial, found: &Identified) -> PicardView {
    let p = &found.problem;
    let i: Vec<f64> = (1..=p.s.len()).map(|k| k as f64).collect();
    let low = p.s[p.s.len() - 1].max(p.s[0] * 1e-22);
    let mut note = "G's singular values (line) and the data's coefficient on each direction (dots), \
                    |u<sub>i</sub>ᵀy|. Where the dots stop falling with the line, they're noise: dividing them by \
                    s<sub>i</sub> is what blows the plain inverse up."
        .to_string();
    match state.method {
        Method::Tikhonov => note += " The dashed line is α: Tikhonov keeps the directions above it.",
        Method::Tsvd => note += " The dashed line is the last s<sub>i</sub> truncated SVD keeps.",
        Method::Inverse => {}
    }
    PicardView {
        singular: Curve::new(i.clone(), p.s.iter().map(|s| s.max(FLOOR)).collect()),
        data: Curve::new(i, p.coefficients().iter().map(|b| b.abs().max(FLOOR)).collect()),
        lam: found.lam,
        y_range: (low.log10(), p.s[0].log10() + 1.0),
        note,
    }
}
