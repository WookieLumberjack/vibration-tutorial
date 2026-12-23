//! What each of Pendulums' panels shows: `view_models/pendulum.py`, which this mirrors (its docstring has the
//! rules). `info` under the boxes; `free_body`, the pendulum cut free at its pivot, its forces where they act and
//! its moments about the pivot as arcs there (the disk on its wire, seen from above, moments alone); the Period tab,
//! built by hand from the swings (`cycles`, `PeriodRecorder`, `period_view`); the Phase plane (`phase_view`); the
//! restoring moment (`moment_view`); and the grips (`grips`, `pivot_dragged`). The Energy tab is
//! `live_pendulum::energy_view`'s.

use crate::free_body::{Arrow, ArrowScale, FreeBody, Outline, arrow_in, force, fsum, turn_scale};
use crate::grips::Grip;
use crate::pendulum::{Kind, Pendulum, duffing_period, orbit, period, phase_curve};
use crate::pendulum_trials::MIN_PIVOT;
use crate::plot::Curve;
use crate::text::{fmt, number, number_with};

/// J, the stiffness k<sub>θ</sub>, f<sub>n</sub> and T₀ under the boxes (rich text).
pub fn info(p: &Pendulum) -> String {
    let j = format!("J = {} kg·m²", number(p.inertia(), 4));
    if p.stable() {
        let extra = if matches!(p.kind, Kind::Simple | Kind::Rod) {
            format!(", L<sub>eq</sub> = {}", fmt(p.equivalent_length(), "m"))
        } else {
            String::new()
        };
        return format!(
            "{j}, k<sub>θ</sub> = {} N·m/rad: f<sub>n</sub> = {} Hz, T₀ = {} s{extra}.",
            number(p.stiffness(), 4),
            number(p.natural_hz(), 4),
            number(p.period0(), 4)
        );
    }
    if p.stiffness() == 0.0 {
        return format!("{j}, k<sub>θ</sub> = 0: no restoring moment.");
    }
    format!(
        "{j}, k<sub>θ</sub> = {} N·m/rad: negative, so it can't stay at θ = 0.",
        number(p.stiffness(), 4)
    )
}

// ------------------------------------------------------------------ the grips

/// The drawn pendulum's grips: the bob's (rod's end's, arm's) drag out from the pivot, its mass, the spring.
pub fn grip(name: &str) -> Grip {
    match name {
        "length" => Grip::new("length", 0.05, 20.0, 0.5, 0.0),
        "mass" => Grip::new("mass", 0.01, 1e4, 0.4, 0.0),
        "spring" => Grip::new("spring", 0.01, 1e5, 0.3, 0.0),
        _ => panic!("no grip {name}"),
    }
}

/// The rod's pivot (m from its center) after its grip is slid `along` m toward the rod's end from `start`.
pub fn pivot_dragged(length: f64, start: f64, along: f64) -> f64 {
    (start + along).max(MIN_PIVOT * length).min(0.5 * length)
}

// ------------------------------------------------------------------ the free-body diagram

/// The pull along the string, rod or arm on the body (N, + toward the pivot): its name, symbol and size (`pull`).
pub fn pull(p: &Pendulum, theta: f64, omega: f64) -> (&'static str, &'static str, f64) {
    let (m, g) = (p.mass, p.gravity);
    match p.kind {
        Kind::Torsion => ("wire", "Tₛ", m * g),
        Kind::Inverted => ("arm", "arm", -m * (g * theta.cos() - p.length * omega * omega)),
        Kind::Simple => ("string", "Tₛ", m * (g * theta.cos() + p.arm() * omega * omega)),
        Kind::Rod => ("pivot", "R", m * (g * theta.cos() + p.arm() * omega * omega)),
    }
}

pub const BODY: f64 = 1.2; // the body's length in the diagram (its units)
pub const BOB: f64 = 0.09; // a bob's radius there
pub const ARC: f64 = 0.16; // the first moment's arc's radius at the pivot, the next ones `ARC_STEP` further out
pub const ARC_STEP: f64 = 0.08;

/// From the pivot toward the center of mass (a unit vector, y up), and the way it moves as θ grows.
fn axis(p: &Pendulum, theta: f64) -> ((f64, f64), (f64, f64)) {
    let (s, c) = theta.sin_cos();
    if p.kind == Kind::Inverted {
        ((s, c), (c, -s))
    } else {
        ((s, -c), (c, s))
    }
}

/// A moment's arc about `at` from angle `start`, the `i`th out (`Arrow` with `at`, `direction`, `radius`).
fn arc(a: &Arrow, value: f64, at: (f64, f64), start: f64, radius: f64) -> Arrow {
    Arrow {
        value,
        at: Some(at),
        direction: Some((start.cos(), start.sin())),
        radius,
        ..a.clone()
    }
}

/// The pendulum cut free at its pivot, drawn as it is at θ (`free_body`): its forces where they act (the weight at
/// its center of mass, the pivot's push or the string's pull at the pivot; their sum m·a, the net) and, aside, its
/// moments about the pivot as arcs there (the weight's, the spring's, the damper's, a hand's while `held`; their sum
/// Jθ̈). `scale` sizes the forces and `aside_scale` the arcs over the last few seconds, at time `t`.
pub fn free_body(
    p: &Pendulum,
    theta: f64,
    omega: f64,
    held: bool,
    scale: Option<&mut ArrowScale>,
    aside_scale: Option<&mut ArrowScale>,
    t: f64,
) -> FreeBody {
    if p.kind == Kind::Torsion {
        return disk(p, theta, omega, held, aside_scale, t);
    }
    let (m, g) = (p.mass, p.gravity);
    let d = if p.kind == Kind::Rod { "d" } else { "L" };
    let mut moments = vec![arrow_in(
        "weight",
        &format!("mg{d} sin θ"),
        -p.weight_moment() * theta.sin(),
        "energy.potential",
        "N·m",
    )];
    if p.kind == Kind::Inverted {
        moments.push(arrow_in("spring", "kₜθ", -p.torsion() * theta, "energy.added", "N·m"));
    }
    moments.push(arrow_in(
        "damper",
        "cθ̇",
        -p.damping() * omega,
        "energy.dissipated",
        "N·m",
    ));
    if held {
        moments.push(arrow_in("hand", "hand", p.moment(theta), "muted", "N·m"));
    }
    let total = fsum(moments.iter().map(|a| a.value));
    moments.push(arrow_in("net", "Jθ̈", total, "strong", "N·m"));
    let alpha = total / p.inertia();

    let (e, tangent) = axis(p, theta);
    let arm = p.arm();
    let a_g = (
        arm * (alpha * tangent.0 - omega * omega * e.0),
        arm * (alpha * tangent.1 - omega * omega * e.1),
    ); // the center of mass's acceleration
    let weight = (0.0, -m * g);
    let reaction = (m * a_g.0 - weight.0, m * a_g.1 - weight.1);
    // the body along its axis from the pivot (0): the string or arm to its bob, the rod end to end
    let (lo, hi) = if p.kind == Kind::Rod {
        (arm - p.length / 2.0, arm + p.length / 2.0)
    } else {
        (0.0, p.length)
    };
    let (lo, hi) = (lo.min(0.0), hi.max(0.0));
    let k = BODY / (hi - lo);
    let shift = (0.5 * (lo + hi) * k * e.0, 0.5 * (lo + hi) * k * e.1);
    let place = |r: f64| (r * k * e.0 - shift.0, r * k * e.1 - shift.1);

    let (pivot, centre) = (place(0.0), place(arm));
    let outline = if p.kind == Kind::Rod {
        let (a, b) = (place(arm - p.length / 2.0), place(arm + p.length / 2.0));
        Outline {
            bars: vec![[a.0, a.1, b.0, b.1]],
            pins: vec![pivot],
            ..Outline::default()
        }
    } else {
        Outline {
            lines: vec![[pivot.0, pivot.1, centre.0, centre.1]],
            circles: vec![[centre.0, centre.1, BOB]],
            pins: vec![pivot],
            ..Outline::default()
        }
    };
    let (name, symbol) = if p.kind == Kind::Simple {
        ("string", "Tₛ")
    } else {
        ("pivot", "R")
    };
    let forces = vec![
        force("weight", "mg", weight, centre, "energy.potential"),
        force(name, symbol, reaction, pivot, "structure"),
    ];
    let net = force("net", "ma", (m * a_g.0, m * a_g.1), centre, "strong");
    let largest = forces
        .iter()
        .chain([&net])
        .map(|a| a.value)
        .fold(f64::NEG_INFINITY, f64::max);
    let s = match scale {
        Some(scale) => scale.update(t, largest),
        None if largest > 0.0 => 1.0 / largest,
        None => 0.0,
    };

    // the arcs start pointing away from the body, + counterclockwise on the page (θ grows clockwise upright)
    let start = (-e.1).atan2(-e.0);
    let sign = if p.kind == Kind::Inverted { -1.0 } else { 1.0 };
    let arcs: Vec<Arrow> = moments
        .iter()
        .enumerate()
        .map(|(i, a)| arc(a, sign * a.value, pivot, start, ARC + ARC_STEP * i as f64))
        .collect();
    let largest = arcs.iter().map(|a| a.value.abs()).fold(f64::NEG_INFINITY, f64::max);
    let turn = turn_scale(aside_scale.map(|s| (s, t)), largest);
    FreeBody {
        arrows: forces,
        net,
        scale: s,
        aside: arcs,
        outline: Some(outline),
        turn,
        ..FreeBody::default()
    }
}

/// The disk seen from above, its moments about the wire as arcs (+ θ clockwise: the arcs' signs flipped), their sum
/// Jθ̈; aside, the wire's pull, which holds up its weight, out of the plane (`_disk`).
fn disk(p: &Pendulum, theta: f64, omega: f64, held: bool, scale: Option<&mut ArrowScale>, t: f64) -> FreeBody {
    let mut rows = vec![arrow_in("spring", "kₜθ", -p.torsion() * theta, "energy.added", "N·m")];
    rows.push(arrow_in(
        "damper",
        "cθ̇",
        -p.damping() * omega,
        "energy.dissipated",
        "N·m",
    ));
    if held {
        rows.push(arrow_in("hand", "hand", p.moment(theta), "muted", "N·m"));
    }
    let total = fsum(rows.iter().map(|a| a.value));
    rows.push(arrow_in("net", "Jθ̈", total, "strong", "N·m"));
    let mark = (0.6 * theta.sin(), 0.6 * theta.cos());
    let start = (-mark.1).atan2(-mark.0);
    let mut arcs: Vec<Arrow> = rows
        .iter()
        .enumerate()
        .map(|(i, a)| arc(a, -a.value, (0.0, 0.0), start, 0.2 + 0.1 * i as f64))
        .collect();
    let largest = arcs.iter().map(|a| a.value.abs()).fold(f64::NEG_INFINITY, f64::max);
    let turn = turn_scale(scale.map(|s| (s, t)), largest);
    let (name, symbol, value) = pull(p, theta, omega);
    let wire = arrow_in(name, symbol, value, "structure", "N");
    let net = arcs.pop().expect("the net");
    FreeBody {
        arrows: arcs,
        net,
        scale: 0.0,
        aside: vec![wire],
        outline: Some(Outline {
            lines: vec![[0.0, 0.0, mark.0, mark.1]],
            circles: vec![[0.0, 0.0, 0.6]],
            pins: vec![(0.0, 0.0)],
            ..Outline::default()
        }),
        turn,
        ..FreeBody::default()
    }
}

// ------------------------------------------------------------------ the period, built by hand

/// A swing's measured period at its amplitude (rad, half its peak to peak), on the pendulum `key` (`key`: its
/// damping aside), and when it ended.
#[derive(Clone, Debug, PartialEq)]
pub struct PeriodPoint {
    pub amplitude: f64,
    pub period: f64,
    pub key: Pendulum,
    pub t: f64,
}

/// What a measured period belongs to: the pendulum, its damping aside (a swing's period hardly moves with it).
pub fn key(p: &Pendulum) -> Pendulum {
    Pendulum { zeta: 0.0, ..*p }
}

/// The times and heights of θ's maxima (`sign` 1) or minima (−1), each by a parabola through three samples.
fn extremes(t: &[f64], theta: &[f64], sign: f64) -> (Vec<f64>, Vec<f64>) {
    let (mut ts, mut hs) = (Vec::new(), Vec::new());
    for i in 1..theta.len().saturating_sub(1) {
        let (a, b, c) = (sign * theta[i - 1], sign * theta[i], sign * theta[i + 1]);
        if !(b > a && b >= c) {
            continue;
        }
        let den = a - 2.0 * b + c;
        let shift = if den != 0.0 { 0.5 * (a - c) / den } else { 0.0 };
        ts.push(t[i] + shift * (t[i + 1] - t[i]));
        hs.push(sign * (b - 0.25 * (a - c) * shift));
    }
    (ts, hs)
}

/// Each whole swing in the samples, maximum to maximum with one minimum between: (when it ended, its amplitude
/// (rad, half its peak to peak), its period (s)). A pendulum going over the top has none.
pub fn cycles(t: &[f64], theta: &[f64]) -> Vec<(f64, f64, f64)> {
    if t.len() < 5 {
        return Vec::new();
    }
    let (tmax, hmax) = extremes(t, theta, 1.0);
    let (tmin, hmin) = extremes(t, theta, -1.0);
    let mut out = Vec::new();
    for k in 0..tmax.len().saturating_sub(1) {
        let between: Vec<usize> = (0..tmin.len())
            .filter(|&j| tmin[j] > tmax[k] && tmin[j] < tmax[k + 1])
            .collect();
        if between.len() != 1 {
            continue;
        }
        let amplitude = 0.25 * (hmax[k] + hmax[k + 1]) - 0.5 * hmin[between[0]];
        out.push((tmax[k + 1], amplitude, tmax[k + 1] - tmax[k]));
    }
    out
}

/// A swing this near one already measured on the same pendulum replaces it (rad).
pub const SAME_AMPLITUDE: f64 = 0.5 * std::f64::consts::PI / 180.0;

/// The Period tab's points: each whole swing after the last change lands one, a swing at an amplitude already
/// measured on the same pendulum replacing it; those from another pendulum stay, faded.
#[derive(Clone, Debug)]
pub struct PeriodRecorder {
    pub points: Vec<PeriodPoint>,
    after: f64, // the last landed swing's end: the next starts from its maximum
}

impl Default for PeriodRecorder {
    fn default() -> Self {
        Self {
            points: Vec::new(),
            after: f64::NEG_INFINITY,
        }
    }
}

impl PeriodRecorder {
    /// Land the swings in (t, θ) after `since` (the last change or let-go) not landed yet: how many.
    pub fn update(&mut self, t: &[f64], theta: &[f64], since: f64, key: &Pendulum) -> usize {
        let start = since.max(self.after);
        let i0 = t.partition_point(|s| *s < start).saturating_sub(2);
        let mut landed = 0;
        for (end, amplitude, period) in cycles(&t[i0..], &theta[i0..]) {
            if end <= self.after || end - period < since {
                continue;
            }
            self.points
                .retain(|q| !(q.key == *key && (q.amplitude - amplitude).abs() < SAME_AMPLITUDE));
            self.points.push(PeriodPoint {
                amplitude,
                period,
                key: *key,
                t: end,
            });
            self.after = end;
            landed += 1;
        }
        landed
    }

    pub fn current(&self, key: &Pendulum) -> Vec<PeriodPoint> {
        self.points.iter().filter(|q| q.key == *key).cloned().collect()
    }

    pub fn earlier(&self, key: &Pendulum) -> Vec<PeriodPoint> {
        self.points.iter().filter(|q| q.key != *key).cloned().collect()
    }

    /// A reset: the run's time starts again, the points stay.
    pub fn restart(&mut self) {
        self.after = f64::NEG_INFINITY;
    }

    pub fn clear(&mut self) {
        self.points.clear();
        self.after = f64::NEG_INFINITY;
    }
}

/// The Period tab: the points measured on this pendulum and those from another (faded), period (s) against
/// amplitude (°); the theory's curves when shown (empty otherwise); the axes' spans, which showing the theory
/// leaves put; and the note.
#[derive(Clone, Debug, PartialEq)]
pub struct PeriodView {
    pub points: Curve,
    pub earlier: Curve,
    pub exact: Curve,
    pub duffing: Curve,
    pub linear: Curve,
    pub x_span: (f64, f64),
    pub y_span: (f64, f64),
    pub note: String,
}

/// The theory's amplitudes (°): 180 from 0.5 to 179.
pub fn theory_degrees() -> Vec<f64> {
    (0..180).map(|i| 0.5 + (179.0 - 0.5) * i as f64 / 179.0).collect()
}

/// How much longer a swing took than T₀, as a percentage to 3 figures (under 0.001 %: none).
pub fn longer(measured: f64, period0: f64) -> String {
    let pct = 100.0 * (measured / period0 - 1.0);
    format!(
        "{} %",
        number_with(if pct.abs() >= 1e-3 { pct } else { 0.0 }, 3, false, true)
    )
}

/// The exact and Duffing periods over `theory_degrees` (`_theory`): the Period tab's curves, slow enough (180
/// quadratures) that the page works them out once a pendulum.
pub fn theory(p: &Pendulum) -> (Vec<f64>, Vec<f64>) {
    let a: Vec<f64> = theory_degrees().iter().map(|d| d.to_radians()).collect();
    (
        a.iter().map(|x| period(p, *x)).collect(),
        a.iter().map(|x| duffing_period(p, *x)).collect(),
    )
}

fn as_curve(points: &[PeriodPoint]) -> Curve {
    let mut q: Vec<&PeriodPoint> = points.iter().collect();
    q.sort_by(|a, b| a.amplitude.total_cmp(&b.amplitude));
    Curve::new(
        q.iter().map(|x| x.amplitude.to_degrees()).collect(),
        q.iter().map(|x| x.period).collect(),
    )
}

/// The Period tab (`period_view`), `curves` the pendulum's `theory` (unused if it isn't stable). The axes span the
/// swings measured and the theory's curve over them, shown or not, so showing it moves nothing.
pub fn period_view(
    p: &Pendulum,
    current: &[PeriodPoint],
    earlier: &[PeriodPoint],
    show: bool,
    curves: &(Vec<f64>, Vec<f64>),
) -> PeriodView {
    let (points, faded) = (as_curve(current), as_curve(earlier));
    if !p.stable() {
        let note = if p.stiffness() != 0.0 {
            "Upright is unstable: there is no swing about it to time."
        } else {
            "No restoring moment."
        };
        return PeriodView {
            points,
            earlier: faded,
            exact: Curve::empty(),
            duffing: Curve::empty(),
            linear: Curve::empty(),
            x_span: (0.0, 180.0),
            y_span: (0.0, 1.0),
            note: note.into(),
        };
    }
    let (exact, duff) = curves;
    let degrees = theory_degrees();
    let widest = points.x.iter().chain(&faded.x).fold(90.0f64, |m, x| m.max(*x));
    let x_span = (0.0, 180f64.min(1.1 * widest));
    let seen: Vec<f64> = degrees
        .iter()
        .zip(exact)
        .filter(|(d, _)| **d <= x_span.1)
        .map(|(_, y)| *y)
        .chain(points.y.iter().copied())
        .chain(faded.y.iter().copied())
        .chain([p.period0()])
        .filter(|y| y.is_finite())
        .collect();
    let lo = seen.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = seen
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        .min(3.0 * p.period0());
    let pad = 0.08 * (hi - lo).max(0.05 * p.period0());
    let y_span = ((lo - pad).max(0.0), hi + pad);
    let (exact, duffing, linear) = if show {
        (
            Curve::new(degrees.clone(), exact.clone()),
            Curve::new(degrees, duff.clone()),
            Curve::new(vec![0.0, 180.0], vec![p.period0(); 2]),
        )
    } else {
        (Curve::empty(), Curve::empty(), Curve::empty())
    };
    let note = match current.iter().max_by(|a, b| a.t.total_cmp(&b.t)) {
        None => "Pluck it: each whole swing lands its period here, at its amplitude.".to_string(),
        Some(last) => {
            let mut note = format!(
                "The last swing, ±{}°, took {} s: {} on the small swing's T₀ = {} s.",
                number(last.amplitude.to_degrees(), 3),
                number(last.period, 4),
                longer(last.period, p.period0()),
                number(p.period0(), 4)
            );
            if p.cubic() == 0.0 {
                note += " Its moment is linear (no gravity in it): the same period at any swing.";
            }
            note
        }
    };
    PeriodView {
        points,
        earlier: faded,
        exact,
        duffing,
        linear,
        x_span,
        y_span,
        note,
    }
}

// ------------------------------------------------------------------ the phase plane

/// The Phase plane tab: the undamped orbits of constant energy (°, °/s; NaN between them), the separatrix through
/// the upside-down balance where there is one, the live path, the θ span and the note.
#[derive(Clone, Debug, PartialEq)]
pub struct PhaseView {
    pub orbits: Curve,
    pub separatrix: Curve,
    pub path: Curve,
    pub x_span: (f64, f64),
    pub note: String,
}

pub const ORBITS: usize = 6;

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..n).map(|i| a + (b - a) * i as f64 / (n - 1) as f64).collect()
}

fn hanging(p: &Pendulum) -> bool {
    p.weight_moment() > 0.0 && p.torsion() == 0.0
}

/// The phase plane's half-width (rad): past the upside-down balance for a hanging pendulum, else the swing's.
pub fn phase_reach(p: &Pendulum, amplitude: f64) -> f64 {
    if hanging(p) {
        return 1.05 * std::f64::consts::PI;
    }
    (1.3 * amplitude).max(1.3 * p.leaning().abs()).max(0.3)
}

/// The Phase plane tab over ±`reach` rad: the path (θ, θ') of the samples given over the orbits.
pub fn phase_view(p: &Pendulum, theta: &[f64], omega: &[f64], reach: f64) -> PhaseView {
    let x = linspace(-reach, reach, 801);
    let v: Vec<f64> = x.iter().map(|t| p.potential(*t)).collect();
    let low = v.iter().copied().fold(f64::INFINITY, f64::min);
    let top = if hanging(p) {
        p.potential(std::f64::consts::PI)
    } else {
        v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    };
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    for e in &linspace(low, top, ORBITS + 2)[1..=ORBITS] {
        let (ox, oy) = orbit(p, *e, &x);
        xs.extend(ox.iter().map(|a| a.to_degrees()));
        xs.push(f64::NAN);
        ys.extend(oy.iter().map(|a| a.to_degrees()));
        ys.push(f64::NAN);
    }
    let (separatrix, note) = if hanging(p) {
        let inside = linspace(-std::f64::consts::PI, std::f64::consts::PI, 801);
        let mut y = phase_curve(p, top, &inside);
        let n = y.len();
        y[0] = 0.0;
        y[n - 1] = 0.0;
        let sx: Vec<f64> = inside
            .iter()
            .chain(inside.iter().rev())
            .map(|a| a.to_degrees())
            .collect();
        let sy: Vec<f64> = y
            .iter()
            .copied()
            .chain(y.iter().rev().map(|a| -a))
            .map(|a| a.to_degrees())
            .collect();
        (
            Curve::new(sx, sy),
            "Gray: the undamped orbits of constant energy; bold: the separatrix through the upside-down balance \
             (±180°). Inside it the pendulum swings; outside it, it goes round.",
        )
    } else {
        (
            Curve::empty(),
            "Gray: the undamped orbits of constant energy. Color: the swing as it runs.",
        )
    };
    PhaseView {
        orbits: Curve::new(xs, ys),
        separatrix,
        path: Curve::new(
            theta.iter().map(|a| a.to_degrees()).collect(),
            omega.iter().map(|a| a.to_degrees()).collect(),
        ),
        x_span: (-reach.to_degrees(), reach.to_degrees()),
        note: note.into(),
    }
}

// ------------------------------------------------------------------ the restoring moment

/// The whole restoring moment against θ (°), its tangent at 0 (the linearized stiffness), where the pendulum is
/// on it, and the θ span.
#[derive(Clone, Debug, PartialEq)]
pub struct MomentView {
    pub moment: Curve,
    pub tangent: Curve,
    pub now: Curve,
    pub x_span: (f64, f64),
}

pub fn moment_view(p: &Pendulum, theta: f64, reach: f64) -> MomentView {
    let x = linspace(-reach, reach, 400);
    let degrees: Vec<f64> = x.iter().map(|a| a.to_degrees()).collect();
    MomentView {
        moment: Curve::new(degrees.clone(), x.iter().map(|a| p.moment(*a)).collect()),
        tangent: Curve::new(degrees, x.iter().map(|a| p.stiffness() * a).collect()),
        now: Curve::point(theta.to_degrees(), p.moment(theta)),
        x_span: (-reach.to_degrees(), reach.to_degrees()),
    }
}
