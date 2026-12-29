//! Numerical integration's state and views, `view_models/integration.py`: the state (`IntegrationTrial`), the body
//! against the true motion, the trace with each run's steps as dots, the errors, each scheme's row at this step, and
//! the spectral plots built by hand (`measure`, `SpectralRecorder`, `spectral_view`). The trials themselves, their
//! notes and predictions are the export's (`native/data/integration_page.json`).
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/integration_views.rs` holds them to
//! `tests/golden/integration_views.json`.

use crate::integration::{Model, Scheme, spectral, spectral_curves};
use crate::live_integration::{Drive, LiveIntegration, period};
use crate::live_mass::Record;
use crate::oscillator::TWO_PI;
use crate::text::{fmt, number};

pub const TAB_RADIUS: usize = 0;
pub const TAB_PERIOD: usize = 1;
pub const TAB_DAMPING: usize = 2;
pub const TABS: [&str; 3] = ["Spectral radius", "Period error", "Numerical damping"];
pub const ROLES: [&str; 2] = ["mode.0", "mode.1"]; // each slot's color
pub const RATIO_POINTS: usize = 241; // Δt/T for the theory's curves, from 0.01 to 10
pub const SPANS: [(f64, f64); 3] = [(0.0, 2.0), (-50.0, 100.0), (-10.0, 20.0)];
pub const MIN_STEPS: usize = 10; // a run's steps since its last change before its point lands ...
pub const FEWEST: usize = 4; // ... or, blown up, this many
pub const SKIP: usize = 2; // the first steps after a change, left out of the fit
pub const WINDOW: f64 = 4.0; // periods of the first mode the time plot shows

/// Δt/T for the theory's curves (`RATIOS`: `np.logspace(-2, 1, 241)`).
pub fn ratios() -> Vec<f64> {
    (0..RATIO_POINTS)
        .map(|i| 10f64.powf(-2.0 + 3.0 * i as f64 / (RATIO_POINTS - 1) as f64))
        .collect()
}

/// The page's state (`IntegrationTrial`): the oscillator, the step as steps a period of the first mode, the start,
/// the force, the two schemes, HHT-α's α, the tab and whether the theory's curves show.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default, deny_unknown_fields))]
pub struct IntegrationTrial {
    pub per_period: f64,
    pub mass: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub stiff_hz: f64,
    pub x0: f64,
    pub force: f64,
    pub freq_hz: f64,
    pub scheme_a: Scheme,
    pub scheme_b: Scheme,
    pub alpha: f64,
    pub tab: usize,
    pub theory: bool,
}

impl Default for IntegrationTrial {
    fn default() -> Self {
        Self {
            per_period: 10.0,
            mass: 1.0,
            stiffness: 400.0,
            damping: 0.0,
            stiff_hz: 0.0,
            x0: 0.01,
            force: 0.0,
            freq_hz: 2.0,
            scheme_a: Scheme::Central,
            scheme_b: Scheme::Average,
            alpha: -0.1,
            tab: TAB_RADIUS,
            theory: false,
        }
    }
}

impl IntegrationTrial {
    pub fn model(&self) -> Model {
        Model {
            mass: self.mass,
            stiffness: self.stiffness,
            damping: self.damping,
            stiff_hz: self.stiff_hz,
        }
    }

    pub fn drive(&self) -> Drive {
        Drive {
            force: self.force,
            freq_hz: self.freq_hz,
        }
    }

    /// Δt (s).
    pub fn step(&self) -> f64 {
        period(&self.model()) / self.per_period
    }

    pub fn schemes(&self) -> [Scheme; 2] {
        [self.scheme_a, self.scheme_b]
    }
}

/// A run set up as the state says, at t = 0.
pub fn live(t: &IntegrationTrial) -> LiveIntegration {
    LiveIntegration::new(
        t.model(),
        Some(t.step()),
        t.schemes(),
        t.alpha,
        t.drive(),
        t.x0,
        200_000,
    )
}

/// The first mass's damping ratio on its own spring, c/2√(km).
pub fn zeta(model: &Model) -> f64 {
    model.damping / (2.0 * (model.stiffness * model.mass).sqrt())
}

pub fn info(model: &Model) -> String {
    let f: Vec<String> = model
        .frequencies_hz()
        .iter()
        .map(|v| format!("{} Hz", number(*v, 4)))
        .collect();
    format!(
        "Modes: {}; T₁ = {}, ζ = {}.",
        f.join(", "),
        fmt(period(model), "s"),
        number(zeta(model), 3)
    )
}

pub fn step_text(model: &Model, h: f64) -> String {
    let f = model.frequencies_hz();
    let w: Vec<String> = f.iter().map(|v| number(TWO_PI * v * h, 3)).collect();
    format!(
        "Δt = {}, {} steps a period: ωΔt = {}{}",
        fmt(h, "s"),
        number(period(model) / h, 3),
        w.join(", "),
        if f.len() > 1 { " (mode by mode)." } else { "." }
    )
}

// ------------------------------------------------------------------ the body and the trace

#[derive(Clone, Debug, PartialEq)]
pub struct Body {
    pub name: String,
    pub role: String,
    pub x: Option<Vec<f64>>, // the masses where the last step left them; None: blown up
    pub blew_at: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BodyView {
    pub truth: Vec<f64>, // the true motion's masses now (the ghost)
    pub bodies: [Body; 2],
    pub held: bool,
}

pub fn body_view(run: &LiveIntegration) -> BodyView {
    let n = run.model.n();
    let truth = run.true_state(run.t)[..n].to_vec();
    let body = |i: usize| Body {
        name: run.schemes[i].name().into(),
        role: ROLES[i].into(),
        x: run.run_x(i).map(<[f64]>::to_vec),
        blew_at: run.blew_at[i],
    };
    BodyView {
        truth,
        bodies: [body(0), body(1)],
        held: run.held.is_some(),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Dots {
    pub name: String,
    pub role: String,
    pub t: Vec<f64>,
    pub y: Vec<f64>,
    pub blew_at: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TimeView {
    pub t: Vec<f64>, // the true motion
    pub x: Vec<f64>,
    pub dots: [Dots; 2],
    pub edits: Vec<f64>,
    pub span: (f64, f64), // the time shown
    pub y_range: (f64, f64),
}

fn window(run: &LiveIntegration) -> (f64, f64) {
    let width = WINDOW * period(&run.model);
    ((run.t - width).max(0.0), run.t.max(width))
}

/// The index of a record's first sample at or after `lo` (`_since`).
fn since<const N: usize>(record: &Record<N>, lo: f64) -> usize {
    record.t.partition_point(|t| *t < lo)
}

/// The last `WINDOW` periods: the true motion, each run's steps as dots.
pub fn time_view(run: &LiveIntegration) -> TimeView {
    let (lo, hi) = window(run);
    let i0 = since(&run.record, lo);
    let t: Vec<f64> = run.record.t.range(i0..).copied().collect();
    let x = run.record.column(0, i0);
    let dots = std::array::from_fn(|i| {
        let b = &run.steps[i];
        let j0 = since(b, lo);
        Dots {
            name: run.schemes[i].name().into(),
            role: ROLES[i].into(),
            t: b.t.range(j0..).copied().collect(),
            y: b.column(0, j0),
            blew_at: run.blew_at[i],
        }
    });
    let swing = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let swing = swing.max(run.x0.abs()).max(run.x().abs()).max(1e-9);
    let edits = run.edits.iter().copied().filter(|e| *e >= lo).collect();
    TimeView {
        t,
        x,
        dots,
        edits,
        span: (lo, hi),
        y_range: (-1.4 * swing, 1.4 * swing),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ErrorView {
    pub curves: [Dots; 2], // |error| at each step (m)
    pub span: (f64, f64),
}

pub fn error_view(run: &LiveIntegration) -> ErrorView {
    let (lo, hi) = window(run);
    let curves = std::array::from_fn(|i| {
        let b = &run.steps[i];
        let j0 = since(b, lo);
        let (t, y): (Vec<f64>, Vec<f64>) =
            b.t.range(j0..)
                .zip(b.rows.range(j0..))
                .map(|(t, r)| (*t, r[crate::live_integration::ERROR].abs()))
                .filter(|(_, e)| *e > 0.0)
                .unzip();
        Dots {
            name: run.schemes[i].name().into(),
            role: ROLES[i].into(),
            t,
            y,
            blew_at: run.blew_at[i],
        }
    });
    ErrorView { curves, span: (lo, hi) }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SchemeRow {
    pub name: String,
    pub role: String,
    pub text: String,
}

/// A period error as the row gives it: round-off (the exact update's) is "exact".
fn signed(error: f64) -> String {
    if error.abs() <= 1e-9 {
        return "exact".into();
    }
    let word = if error > 0.0 { "long" } else { "short" };
    format!("{} % {word}", number((100.0 * error).abs(), 2))
}

/// Each scheme at this step, from its amplification matrix: what it does to the first mode, ρ at the others, whether
/// it's stable mode by mode, and when it blew up.
pub fn scheme_rows(run: &LiveIntegration) -> [SchemeRow; 2] {
    let f = run.model.frequencies_hz();
    let z = zeta(&run.model);
    std::array::from_fn(|i| {
        let s = run.schemes[i];
        let at = |v: f64| spectral(s, TWO_PI * v * run.h, z, run.alpha);
        let first = at(f[0]);
        let unstable: Vec<usize> = (0..f.len()).filter(|&k| at(f[k]).radius > 1.0 + 1e-9).collect();
        let mut parts = vec![format!("ρ = {}", number(first.radius, 5))];
        if first.period_error.is_finite() {
            parts.push(format!("period {}", signed(first.period_error)));
            let added = first.damping - z;
            let shown = if added.abs() > 1e-9 { 100.0 * added } else { 0.0 };
            parts.push(format!("numerical damping {} %", number(shown, 2)));
        } else {
            parts.push("no longer swings".into());
        }
        for (k, v) in f.iter().enumerate().skip(1) {
            parts.push(format!("ρ = {} at mode {}", number(at(*v).radius, 3), k + 1));
        }
        if !unstable.is_empty() {
            let which: Vec<String> = unstable.iter().map(|k| format!("mode {}", k + 1)).collect();
            parts.push(format!("<b>unstable</b> at {}", which.join(" and ")));
        }
        if let Some(blew) = run.blew_at[i] {
            parts.push(format!("<b>blew up</b> at t = {}", fmt(blew, "s")));
        }
        SchemeRow {
            name: s.name().into(),
            role: ROLES[i].into(),
            text: format!("{}: {}.", s.name(), parts.join(", ")),
        }
    })
}

/// The schemes once each, in order (`dict.fromkeys`).
fn unique(schemes: &[Scheme]) -> Vec<Scheme> {
    let mut out: Vec<Scheme> = Vec::new();
    for s in schemes {
        if !out.contains(s) {
            out.push(*s);
        }
    }
    out
}

/// Each explicit scheme's limit (the implicit ones have none).
pub fn limit_text(schemes: &[Scheme]) -> String {
    let schemes = unique(schemes);
    let parts: Vec<String> = schemes
        .iter()
        .filter(|s| s.stable_limit() > 0.0 && s.stable_limit().is_finite())
        .map(|s| format!("{} ωΔt ≤ {}", s.name(), number(s.stable_limit(), 3)))
        .collect();
    let euler: Vec<&str> = schemes
        .iter()
        .filter(|s| s.stable_limit() == 0.0)
        .map(|s| s.name())
        .collect();
    let mut text = if parts.is_empty() {
        String::new()
    } else {
        format!("Stable while {}.", parts.join(", "))
    };
    if let Some(e) = euler.first() {
        if !text.is_empty() {
            text.push(' ');
        }
        text.push_str(&format!("{e} is unstable at every Δt."));
    }
    text
}

// ------------------------------------------------------------------ the spectral plots, built by hand

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measured {
    pub radius: f64,       // ρ, a step
    pub period_error: f64, // (T̄ − T_d)/T_d; NaN if it no longer swings
    pub damping: f64,      // ζ̄ of the motion it computed; NaN if it no longer swings
}

/// What a run did a step, from its first mass's steps since its last change: fitting x_{n+1} = p x_n + q x_{n−1},
/// the roots of λ² − pλ − q = 0 give ρ and the period. ωΔt and ζ are the oscillator's. None with too few steps.
pub fn measure(x: &[f64], omega_h: f64, z: f64, blown: bool) -> Option<Measured> {
    let x = if x.len() >= MIN_STEPS {
        &x[SKIP..]
    } else if blown && x.len() >= FEWEST {
        x
    } else {
        return None;
    };
    let m = x.len() - 2;
    let (a1, a2, b) = (&x[1..m + 1], &x[..m], &x[2..]);
    if !a1.iter().chain(a2).all(|v| v.is_finite()) {
        return None;
    }
    // least squares by Householder QR (two columns), the rank as NumPy's, from R's singular values
    let mut cols = [a1.to_vec(), a2.to_vec(), b.to_vec()];
    let mut r = [[0.0; 2]; 2];
    for k in 0..2 {
        let norm = cols[k][k..].iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm == 0.0 {
            return None;
        }
        let alpha = if cols[k][k] > 0.0 { -norm } else { norm };
        let mut v: Vec<f64> = cols[k][k..].to_vec();
        v[0] -= alpha;
        let vv: f64 = v.iter().map(|x| x * x).sum();
        for c in cols.iter_mut().skip(k) {
            let f = 2.0 * v.iter().zip(&c[k..]).map(|(a, b)| a * b).sum::<f64>() / vv;
            for (x, vi) in c[k..].iter_mut().zip(&v) {
                *x -= f * vi;
            }
        }
        r[k][k] = cols[k][k];
        if k == 0 {
            r[0][1] = cols[1][0];
        }
    }
    let (r11, r12, r22) = (r[0][0], r[0][1], r[1][1]);
    let sum = r11 * r11 + r12 * r12 + r22 * r22;
    let prod = (r11 * r22).abs();
    let smax = ((sum + (sum * sum - 4.0 * prod * prod).max(0.0).sqrt()) / 2.0).sqrt();
    let smin = prod / smax;
    if smin <= smax * m as f64 * f64::EPSILON {
        return None;
    }
    let q = cols[2][1] / r22;
    let p = (cols[2][0] - r12 * q) / r11;
    let d = p * p + 4.0 * q;
    if d >= 0.0 {
        let s = d.sqrt();
        let radius = ((p + s) / 2.0).abs().max(((p - s) / 2.0).abs());
        return Some(Measured {
            radius,
            period_error: f64::NAN,
            damping: f64::NAN,
        });
    }
    let (re, im) = (p / 2.0, (-d).sqrt() / 2.0);
    let radius = re.hypot(im);
    if im < 1e-12 {
        return Some(Measured {
            radius,
            period_error: f64::NAN,
            damping: f64::NAN,
        });
    }
    let (log_re, theta) = (radius.ln(), im.atan2(re).abs());
    let damped = omega_h * (1.0 - z * z).max(1e-300).sqrt();
    Some(Measured {
        radius,
        period_error: damped / theta - 1.0,
        damping: -log_re / log_re.hypot(theta),
    })
}

/// Why the runs can't be measured now, or "" if they can.
pub fn measurable(run: &LiveIntegration) -> &'static str {
    if run.model.n() > 1 {
        return "With the stiff mode, x₁ moves in two modes at once: the points need one mass.";
    }
    if run.drive.force != 0.0 {
        return "With the force on, the runs follow the force: the points need a free run.";
    }
    ""
}

/// What a point was measured on: it's plotted against Δt/T alone, so the model's ζ (and HHT-α's α) set it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Key {
    pub zeta: f64,
    pub alpha: Option<f64>,
}

pub fn key(model: &Model, scheme: Scheme, alpha: f64) -> Key {
    Key {
        zeta: (zeta(model) * 1e9).round() / 1e9,
        alpha: (scheme == Scheme::Hht).then_some(alpha),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub scheme: Scheme,
    pub ratio: f64, // Δt/T₁
    pub measured: Measured,
    pub key: Key,
}

/// The points the reader's runs land on the spectral plots (`SpectralRecorder`).
#[derive(Clone, Debug, Default)]
pub struct SpectralRecorder {
    pub points: Vec<Point>,
    landed: Vec<(usize, f64)>, // (slot, change) already measured
}

fn same(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-6 * a.max(b)
}

impl SpectralRecorder {
    pub fn clear(&mut self) {
        self.points.clear();
        self.landed.clear();
    }

    /// Land a point for each run that has run long enough since its last change: how many landed.
    pub fn take(&mut self, run: &LiveIntegration) -> usize {
        if !measurable(run).is_empty() {
            return 0;
        }
        let t1 = period(&run.model);
        let z = zeta(&run.model);
        let mut landed = 0;
        for i in 0..2 {
            let s = run.schemes[i];
            let k = key(&run.model, s, run.alpha);
            let mark = (i, run.changed_at[i]);
            if self.landed.contains(&mark) {
                continue;
            }
            let x = run.steps[i].column(0, run.since_change(i));
            let Some(m) = measure(&x, TWO_PI / t1 * run.h, z, run.blew_at[i].is_some()) else {
                continue;
            };
            self.landed.push(mark);
            let ratio = run.h / t1;
            self.points
                .retain(|p| !(p.scheme == s && p.key == k && same(p.ratio, ratio)));
            self.points.push(Point {
                scheme: s,
                ratio,
                measured: m,
                key: k,
            });
            landed += 1;
        }
        landed
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Curve {
    pub name: String,
    pub role: String,
    pub x: Vec<f64>, // Δt/T
    pub y: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Marks {
    pub name: String,
    pub role: String,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub faded: bool, // measured on an earlier model
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpectralView {
    pub title: String,
    pub left: String,
    pub units: Option<String>,
    pub curves: Vec<Curve>, // the theory's (empty until asked for)
    pub points: Vec<Marks>,
    pub steps: Vec<f64>, // this Δt/T, mode by mode
    pub y_range: (f64, f64),
    pub unit_line: Option<f64>, // ρ = 1
    pub note: String,
}

fn value(m: &Measured, tab: usize) -> f64 {
    [m.radius, 100.0 * m.period_error, 100.0 * m.damping][tab]
}

/// One spectral tab: the points measured, faded if from an earlier model, the theory's curves for the two schemes at
/// the model's damping if `theory`, and the step marked mode by mode.
pub fn spectral_view(tab: usize, run: &LiveIntegration, recorder: &SpectralRecorder, theory: bool) -> SpectralView {
    let z = zeta(&run.model);
    let mut roles: Vec<(Scheme, &str)> = Vec::new();
    for (i, s) in run.schemes.iter().enumerate() {
        if !roles.iter().any(|(r, _)| r == s) {
            roles.push((*s, ROLES[i]));
        }
    }
    let mut curves = Vec::new();
    if theory {
        let ratios = ratios();
        let omegas: Vec<f64> = ratios.iter().map(|r| TWO_PI * r).collect();
        for (s, role) in &roles {
            let y = &spectral_curves(*s, &omegas, z, run.alpha)[tab];
            let (x, y): (Vec<f64>, Vec<f64>) = ratios
                .iter()
                .zip(y)
                .map(|(r, v)| (*r, if tab == TAB_RADIUS { *v } else { 100.0 * v }))
                .filter(|(_, v)| v.is_finite())
                .unzip();
            curves.push(Curve {
                name: s.name().into(),
                role: (*role).into(),
                x,
                y,
            });
        }
    }
    let mut marks = Vec::new();
    for (s, role) in &roles {
        let k = key(&run.model, *s, run.alpha);
        for faded in [true, false] {
            let (x, y): (Vec<f64>, Vec<f64>) = recorder
                .points
                .iter()
                .filter(|p| p.scheme == *s && (p.key != k) == faded)
                .map(|p| (p.ratio, value(&p.measured, tab)))
                .filter(|(_, v)| v.is_finite())
                .unzip();
            if !x.is_empty() {
                marks.push(Marks {
                    name: s.name().into(),
                    role: if faded { "grey".into() } else { (*role).into() },
                    x,
                    y,
                    faded,
                });
            }
        }
    }
    let (title, left, units) = [
        ("ρ, a step: past 1 it grows", "Spectral radius ρ", None),
        (
            "The period it computes, against the true one",
            "Period error",
            Some("%"),
        ),
        (
            "The damping it adds to an undamped swing",
            "Numerical damping ζ̄",
            Some("%"),
        ),
    ][tab];
    let why = measurable(run);
    let note = if !why.is_empty() {
        why.to_string()
    } else if recorder.points.is_empty() {
        "Drag Δt and let each run go a few steps: each lands a point here, measured from its steps.".into()
    } else {
        format!(
            "Each point is measured from a run's own steps. {}",
            limit_text(&run.schemes)
        )
    };
    SpectralView {
        title: title.into(),
        left: left.into(),
        units: units.map(Into::into),
        curves,
        points: marks,
        steps: run.model.frequencies_hz().iter().map(|v| v * run.h).collect(),
        y_range: SPANS[tab],
        unit_line: (tab == TAB_RADIUS).then_some(1.0),
        note,
    }
}
