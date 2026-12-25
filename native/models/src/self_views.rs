//! Self-excited vibration's panels, `view_models/self_excited.py`, which this mirrors: what the page draws and prints,
//! from its state (`self_trials::SelfState`) and the points its run has landed.
//!
//! - `onset_view`: the Onset tab: each tap's ζ against the speed, and its frequency (the wing's two modes both); with
//!   the theory, the linearized ζ and frequency (the belt's friction slope, galloping's quasi-steady damping, the
//!   wing's two modes by `self_excited::Flutter`).
//! - `amplitude_view`: the Amplitude tab: each steady swing against the speed (the cylinder's against the reduced
//!   velocity), and its frequency over the body's own; with the theory, the onset, galloping's averaged swings and
//!   the cylinder's Strouhal line.
//! - `phase_view`: the Phase plane tab: the path since the change, the belt's speed, the last cycle's books.
//! - `info`, `readout`, `strip_label`, `speed_label`: the texts.
//!
//! Checked against `tests/golden/self_views.json` (`tests/self_views.rs`).

use crate::free_body::FreeBody;
use crate::live_self::{AmplitudePoint, Body, OnsetPoint, Params, STROUHAL, key};
use crate::plot::Curve;
use crate::self_excited::{Galloping, PARKINSON, galloping_branches};
use crate::self_trials::{Point, SelfState, speed_top};
use crate::text::{fmt_with, number as sig};

pub const THEORY_POINTS: usize = 240;
pub const ANGLE_HELD: f64 = 0.45; // rad: the force polynomial's reach
pub const ZETA_CLIP: f64 = 0.12; // the Onset plot's ζ reaches the theory's this far
pub const PHASE_PERIODS: f64 = 8.0; // the phase plane's path: the last this many natural periods since the change

/// The Amplitude tab's y, by body.
pub fn amplitude_label(body: Body) -> &'static str {
    match body {
        Body::Belt => "Swing (mm)",
        Body::Gallop | Body::Viv => "Swing over D",
        Body::Wing => "Plunge over b",
    }
}

/// The tabs' speed axis, by body.
pub fn speed_axis(body: Body) -> &'static str {
    match body {
        Body::Belt => "Belt speed V (m/s)",
        Body::Gallop => "Wind speed U (m/s)",
        Body::Viv => "Reduced velocity U/f<sub>n</sub>D",
        Body::Wing => "Airspeed U (m/s)",
    }
}

/// A frequency in Hz, never mHz.
pub fn hz(f: f64) -> String {
    fmt_with(f, "Hz", 3, "k", "", false)
}

pub fn speed_text(p: &Params) -> String {
    format!("{} m/s", sig(p.speed, 3))
}

pub fn percent(z: f64) -> String {
    format!("{} %", sig(100.0 * z, 3))
}

fn s3(x: f64) -> String {
    sig(x, 3)
}

/// The line under the boxes: what runs, without what it will do.
pub fn info(state: &SelfState) -> String {
    let p = state.params();
    let own = format!("ζ = {}", percent(p.zeta()));
    match p.body {
        Body::Belt => format!(
            "A {} kg block on a spring at {} ({own}), riding a belt. Its friction is μ<sub>s</sub> = {} at rest on \
             the belt, falling toward μ<sub>k</sub> = {} as it slides (by half within {} mm/s of slip).",
            s3(p.mass),
            hz(p.natural_hz()),
            s3(p.static_mu),
            s3(p.kinetic),
            sig(1000.0 * p.stribeck * 2f64.ln(), 2)
        ),
        Body::Gallop => format!(
            "A square section {} mm across, {} kg a meter, on a spring at {} ({own}), across a wind.",
            s3(1000.0 * p.side),
            s3(p.mass),
            hz(p.natural_hz())
        ),
        Body::Viv => format!(
            "A cylinder {} mm across, {} kg a meter (mass ratio m* = {}), on a spring at {} in still water ({own}), \
             in a current.",
            s3(1000.0 * p.diameter),
            s3(p.mass),
            sig(p.mass / p.added_mass(), 3),
            hz(p.natural_hz())
        ),
        Body::Wing => format!(
            "A wing section {} m in chord, {} kg a meter: plunge at {} ({own}), pitch at {}, its center of mass {} \
             semichords behind its elastic axis (the dot), in an airflow.",
            s3(2.0 * p.semichord),
            s3(p.mass),
            hz(p.natural_hz()),
            hz(p.pitch_hz()),
            s3(p.x_cg)
        ),
    }
}

pub fn strip_label(state: &SelfState) -> &'static str {
    match state.body {
        Body::Belt => "Block's x",
        Body::Gallop | Body::Viv => "Displacement y",
        Body::Wing => "Plunge h",
    }
}

/// The speed box's label.
pub fn speed_label(state: &SelfState) -> &'static str {
    match state.body {
        Body::Belt => "Belt speed V:",
        Body::Gallop => "Wind U:",
        Body::Viv => "Current U:",
        Body::Wing => "Airspeed U:",
    }
}

// ------------------------------------------------------------------ the theory, linearized

/// The block's ζ at each belt speed.
pub fn belt_zeta(p: &Params, speeds: &[f64]) -> Vec<f64> {
    let belt = p.belt();
    speeds
        .iter()
        .map(|v| crate::self_excited::Belt { speed: *v, ..belt }.zeta())
        .collect()
}

pub fn galloping(p: &Params) -> Galloping {
    Galloping {
        side: p.side,
        mass: p.mass,
        freq_hz: p.natural_hz(),
        zeta: p.zeta(),
        speed: p.speed,
        ..Galloping::default()
    }
}

/// The section's ζ: its own less the wind's ρUDA₁/(4mω_n).
pub fn gallop_zeta(p: &Params, speeds: &[f64]) -> Vec<f64> {
    let g = galloping(p);
    speeds
        .iter()
        .map(|u| p.zeta() - g.rho * u * p.side * PARKINSON[0] / (4.0 * p.mass * g.omega()))
        .collect()
}

/// Where rest stops being stable (NaN if it never does).
pub fn onset_speed(p: &Params) -> f64 {
    match p.body {
        Body::Belt => {
            let b = p.belt();
            let drop = b.normal() * (b.static_mu - b.kinetic) / b.stribeck;
            if p.damping < drop { b.onset() } else { f64::NAN }
        }
        Body::Gallop => galloping(p).onset(),
        Body::Viv => 1.0 / STROUHAL,
        Body::Wing => p.flutter().flutter_speed(200.0),
    }
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let step = (b - a) / (n - 1) as f64;
    (0..n)
        .map(|i| if i == n - 1 { b } else { a + i as f64 * step })
        .collect()
}

fn damped(fn_: f64, zeta: &[f64]) -> Vec<f64> {
    zeta.iter().map(|z| fn_ * (1.0 - z * z).max(0.0).sqrt()).collect()
}

/// The linearized ζ and frequency against the speed, a curve a mode each.
pub fn theory_onset(p: &Params, top: f64) -> (Vec<Curve>, Vec<Curve>) {
    let speeds = linspace(0.0, top, THEORY_POINTS);
    if p.body == Body::Wing {
        let (f, z) = p.flutter().modes(&speeds);
        let col = |m: &[[f64; 2]], j: usize| m.iter().map(|r| r[j]).collect::<Vec<f64>>();
        return (
            vec![
                Curve::new(speeds.clone(), col(&z, 0)),
                Curve::new(speeds.clone(), col(&z, 1)),
            ],
            vec![Curve::new(speeds.clone(), col(&f, 0)), Curve::new(speeds, col(&f, 1))],
        );
    }
    let zeta = if p.body == Body::Belt {
        belt_zeta(p, &speeds)
    } else {
        gallop_zeta(p, &speeds)
    };
    let f = damped(p.natural_hz(), &zeta);
    (vec![Curve::new(speeds.clone(), zeta)], vec![Curve::new(speeds, f)])
}

fn nanmax(v: &[f64]) -> f64 {
    v.iter()
        .filter(|x| !x.is_nan())
        .fold(f64::NAN, |m, x| if m.is_nan() || *x > m { *x } else { m })
}

fn nanmin(v: &[f64]) -> f64 {
    v.iter()
        .filter(|x| !x.is_nan())
        .fold(f64::NAN, |m, x| if m.is_nan() || *x < m { *x } else { m })
}

/// Python's `max` over a list: the first, then each that compares greater (a NaN never does, nor is passed).
fn py_max(v: &[f64]) -> f64 {
    let mut it = v.iter();
    let mut m = *it.next().expect("a value");
    for x in it {
        if *x > m {
            m = *x;
        }
    }
    m
}

/// NumPy's `insert` of NaN before each of `at` (indices into `v`, ascending).
fn insert_nan(v: &[f64], at: &[usize]) -> Vec<f64> {
    let mut out = Vec::with_capacity(v.len() + at.len());
    let mut k = 0;
    for (i, x) in v.iter().enumerate() {
        while k < at.len() && at[k] == i {
            out.push(f64::NAN);
            k += 1;
        }
        out.push(*x);
    }
    out
}

/// Galloping's averaged steady swings over D, (stable, unstable).
pub fn branches(p: &Params, top: f64) -> (Vec<Curve>, Vec<Curve>) {
    let speeds = linspace(0.05 * top, top, THEORY_POINTS);
    let g = galloping(p);
    let (mut stable, mut unstable) = (Vec::new(), Vec::new());
    for b in galloping_branches(&g, &speeds, None) {
        let a: Vec<f64> = b
            .amplitude
            .iter()
            .zip(&b.speed)
            .map(|(amp, u)| {
                if amp * g.omega() <= ANGLE_HELD * u {
                    amp / p.side
                } else {
                    f64::NAN
                }
            })
            .collect();
        let top_a = nanmax(&a);
        let jumps: Vec<usize> = (0..a.len().saturating_sub(1))
            .filter(|&i| (a[i + 1] - a[i]).abs() > 0.1 * top_a)
            .map(|i| i + 1)
            .collect();
        let curve = Curve::new(insert_nan(&b.speed, &jumps), insert_nan(&a, &jumps));
        if b.stable {
            stable.push(curve);
        } else {
            unstable.push(curve);
        }
    }
    (stable, unstable)
}

// ------------------------------------------------------------------ the Onset tab

/// The range taking in `values` and 0, at least `floor` across, padded.
fn span(values: &[f64], floor: f64, pad: f64) -> (f64, f64) {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).chain([0.0]).collect();
    let (mut lo, mut hi) = (py_min(&finite), py_max(&finite));
    if hi - lo < floor {
        let mid = 0.5 * (hi + lo);
        lo = mid - floor / 2.0;
        hi = mid + floor / 2.0;
    }
    let room = pad * (hi - lo);
    (lo - room, hi + room)
}

fn py_min(v: &[f64]) -> f64 {
    let mut it = v.iter();
    let mut m = *it.next().expect("a value");
    for x in it {
        if *x < m {
            m = *x;
        }
    }
    m
}

#[derive(Clone, Debug)]
pub struct OnsetView {
    pub zeta: Curve,         // each tap's ζ against the speed (each mode's), on this system
    pub zeta_earlier: Curve, // on another (before a change)
    pub freq: Curve,         // and their frequencies (Hz)
    pub freq_earlier: Curve,
    pub zeta_theory: Vec<Curve>, // the linearized ζ, a mode each; empty unless shown
    pub freq_theory: Vec<Curve>,
    pub speed_now: f64,
    pub x_span: (f64, f64),
    pub zeta_span: (f64, f64),
    pub freq_span: (f64, f64),
    pub note: String,
}

fn flat(points: &[&OnsetPoint], zeta: bool) -> Curve {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for q in points {
        let values = if zeta { &q.zeta } else { &q.freq_hz };
        for v in values {
            xs.push(q.speed);
            ys.push(*v);
        }
    }
    Curve::new(xs, ys)
}

/// The Onset tab; `theory`, the linearized curves (worked out by `theory_onset`, which a page may keep).
pub fn onset_view(state: &SelfState, points: &[OnsetPoint], theory: Option<&(Vec<Curve>, Vec<Curve>)>) -> OnsetView {
    let p = state.params();
    let k = key(&p);
    let current: Vec<&OnsetPoint> = points.iter().filter(|q| q.key == k).collect();
    let earlier: Vec<&OnsetPoint> = points.iter().filter(|q| q.key.body == p.body && q.key != k).collect();
    let shown: Vec<&OnsetPoint> = points.iter().filter(|q| q.key.body == p.body).collect();
    let mut tops = vec![speed_top(p.body), 1.1 * p.speed];
    tops.extend(shown.iter().map(|q| 1.1 * q.speed));
    let top = py_max(&tops);
    let worked;
    let (zt, ft): (&[Curve], &[Curve]) = if state.theory && p.body != Body::Viv {
        let t = match theory {
            Some(t) => t,
            None => {
                worked = theory_onset(&p, top);
                &worked
            }
        };
        (&t.0, &t.1)
    } else {
        (&[], &[])
    };
    let mut zetas: Vec<f64> = shown.iter().flat_map(|q| q.zeta.iter().copied()).collect();
    for c in zt {
        zetas.push(nanmin(&c.y).clamp(-ZETA_CLIP, ZETA_CLIP));
        zetas.push(nanmax(&c.y).clamp(-ZETA_CLIP, ZETA_CLIP));
    }
    let mut freqs: Vec<f64> = points.iter().flat_map(|q| q.freq_hz.iter().copied()).collect();
    freqs.extend(ft.iter().map(|c| nanmax(&c.y)));
    freqs.push(p.natural_hz());
    let mut note = if p.body == Body::Viv {
        "The cylinder never rests in a current: its wake sheds all the time. See the Amplitude tab.".to_string()
    } else if let Some(q) = points.last() {
        let modes: Vec<String> = q
            .freq_hz
            .iter()
            .zip(&q.zeta)
            .map(|(f, z)| format!("{} with ζ = {}", hz(*f), sig(*z, 3)))
            .collect();
        let mut note = format!("Last: at {} m/s, it rang at {}.", sig(q.speed, 3), modes.join(", "));
        if q.zeta.iter().any(|z| *z < 0.0) {
            note += " Negative: the source feeds it faster than the damper takes out, and it grows.";
        }
        note
    } else {
        "Tap it: drag it a little off rest and let go. Once it has rung four times, or grown twenty-fold, its ζ \
         lands (negative: growing). Tap it at other speeds to build the plot."
            .to_string()
    };
    if state.theory && p.body != Body::Viv {
        let onset = onset_speed(&p);
        note += &if onset.is_finite() {
            format!(" The theory's onset: {} m/s.", sig(onset, 3))
        } else {
            " The theory: rest stays stable at every speed here.".to_string()
        };
    }
    let finite: Vec<f64> = freqs.iter().copied().filter(|f| f.is_finite()).collect();
    OnsetView {
        zeta: flat(&current, true),
        zeta_earlier: flat(&earlier, true),
        freq: flat(&current, false),
        freq_earlier: flat(&earlier, false),
        zeta_theory: zt.to_vec(),
        freq_theory: ft.to_vec(),
        speed_now: p.speed,
        x_span: (0.0, top),
        zeta_span: span(&zetas, 0.02, 0.1),
        freq_span: (0.0, 1.15 * py_max(&finite)),
        note,
    }
}

// ------------------------------------------------------------------ the Amplitude tab

/// A point's speed as the plot's x: the cylinder's as a reduced velocity.
fn x_of(q: &AmplitudePoint) -> f64 {
    if q.key.body == Body::Viv {
        q.speed / (q.key.natural_hz() * q.key.diameter)
    } else {
        q.speed
    }
}

fn y_of(q: &AmplitudePoint) -> f64 {
    let k = &q.key;
    q.amplitude
        * match k.body {
            Body::Belt => 1000.0,
            Body::Gallop => 1.0 / k.side,
            Body::Viv => 1.0 / k.diameter,
            Body::Wing => 1.0 / k.semichord,
        }
}

/// A steady swing as the Amplitude tab plots it: in mm, or over the body's size.
pub fn swing_text(q: &AmplitudePoint) -> String {
    let unit = match q.key.body {
        Body::Belt => " mm",
        Body::Gallop | Body::Viv => " D",
        Body::Wing => " b in plunge",
    };
    format!("{}{unit}", sig(y_of(q), 3))
}

pub fn x_now(p: &Params) -> f64 {
    if p.body == Body::Viv { p.reduced() } else { p.speed }
}

#[derive(Clone, Debug)]
pub struct AmplitudeView {
    pub amplitude: Curve, // each steady swing against the speed (the cylinder's U_r), on this system
    pub amplitude_earlier: Curve,
    pub ratio: Curve, // its frequency over the body's own
    pub ratio_earlier: Curve,
    pub stable: Vec<Curve>, // galloping's averaged swings, shown with the theory
    pub unstable: Vec<Curve>,
    pub onset: f64,              // the theory's onset, on the x axis (NaN: none, or not shown)
    pub strouhal: Option<Curve>, // the cylinder's wake alone: f/f_n = St U_r
    pub speed_now: f64,
    pub x_span: (f64, f64),
    pub y_span: (f64, f64),
    pub ratio_span: (f64, f64),
    pub note: String,
}

/// The Amplitude tab; `theory`, galloping's averaged swings (worked out by `branches`, which a page may keep).
pub fn amplitude_view(
    state: &SelfState,
    points: &[AmplitudePoint],
    theory: Option<&(Vec<Curve>, Vec<Curve>)>,
) -> AmplitudeView {
    let p = state.params();
    let k = key(&p);
    let current: Vec<&AmplitudePoint> = points.iter().filter(|q| q.key == k).collect();
    let earlier: Vec<&AmplitudePoint> = points.iter().filter(|q| q.key.body == p.body && q.key != k).collect();
    let here = x_now(&p);
    let mut tops = vec![speed_top(p.body), 1.1 * here];
    tops.extend(points.iter().filter(|q| q.key.body == p.body).map(|q| 1.1 * x_of(q)));
    let top = py_max(&tops);
    let shown = state.theory;
    let worked;
    let (stable, unstable): (&[Curve], &[Curve]) = if shown && p.body == Body::Gallop {
        let t = match theory {
            Some(t) => t,
            None => {
                worked = branches(&p, top);
                &worked
            }
        };
        (&t.0, &t.1)
    } else {
        (&[], &[])
    };
    let strouhal = (shown && p.body == Body::Viv).then(|| Curve::new(vec![0.0, top], vec![0.0, STROUHAL * top]));
    let curve = |qs: &[&AmplitudePoint], ratio: bool| {
        let keep: Vec<&&AmplitudePoint> = qs.iter().filter(|q| !ratio || q.freq_hz.is_finite()).collect();
        Curve::new(
            keep.iter().map(|q| x_of(q)).collect(),
            keep.iter()
                .map(|q| if ratio { q.freq_hz / q.key.natural_hz() } else { y_of(q) })
                .collect(),
        )
    };
    let ours: Vec<&AmplitudePoint> = points.iter().filter(|q| q.key.body == p.body).collect();
    let mut amps: Vec<f64> = ours.iter().map(|q| y_of(q)).collect();
    amps.extend(stable.iter().chain(unstable).map(|c| nanmax(&c.y)));
    let ratios: Vec<f64> = ours
        .iter()
        .filter(|q| q.freq_hz.is_finite())
        .map(|q| q.freq_hz / q.key.natural_hz())
        .collect();
    let lead = if p.body == Body::Viv {
        "Let the current run: its point lands once the swing is steady. Step the current to build the plot."
    } else {
        "Tap it, or pluck it, and let it run: its point lands once the swing is steady, or at rest."
    };
    let mut note = match points.last() {
        None => lead.to_string(),
        Some(q) => {
            let place = if q.key.body == Body::Viv {
                format!("U/f<sub>n</sub>D = {}", sig(x_of(q), 3))
            } else {
                format!("{} m/s", sig(q.speed, 3))
            };
            if q.amplitude == 0.0 {
                format!("Last: at {place}, it came to rest.")
            } else {
                format!(
                    "Last: at {place}, it swings {} at {}, {} of its own frequency.",
                    swing_text(q),
                    hz(q.freq_hz),
                    sig(q.freq_hz / q.key.natural_hz(), 3)
                )
            }
        }
    };
    let onset = if shown { onset_speed(&p) } else { f64::NAN };
    if shown {
        if p.body == Body::Gallop {
            note += " Solid, the averaged steady swings that last; dashed, those that don't.";
        }
        if p.body == Body::Viv {
            note += " The dotted line is the wake's own frequency, St U/D, without the cylinder.";
        }
    }
    amps.push(1e-9);
    let mut ratio_top = ratios.clone();
    ratio_top.push(0.0);
    let ratio_span = (
        0.0,
        py_max(&[
            2.0,
            1.15 * py_max(&ratio_top),
            if strouhal.is_some() { STROUHAL * top } else { 0.0 },
        ]),
    );
    AmplitudeView {
        amplitude: curve(&current, false),
        amplitude_earlier: curve(&earlier, false),
        ratio: curve(&current, true),
        ratio_earlier: curve(&earlier, true),
        stable: stable.to_vec(),
        unstable: unstable.to_vec(),
        onset,
        strouhal,
        speed_now: here,
        x_span: (0.0, top),
        y_span: (0.0, 1.15 * py_max(&amps)),
        ratio_span,
        note,
    }
}

// ------------------------------------------------------------------ the Phase plane tab

/// What the source fed and the dampers took over the last whole cycle, or None before one.
pub fn last_cycle(v: &[f64], fed: &[f64], lost: &[f64]) -> Option<(f64, f64)> {
    let up: Vec<usize> = (0..v.len().saturating_sub(1))
        .filter(|&i| v[i] < 0.0 && v[i + 1] >= 0.0)
        .collect();
    if up.len() < 2 {
        return None;
    }
    let (i, k) = (up[up.len() - 2], up[up.len() - 1]);
    Some((fed[k] - fed[i], lost[k] - lost[i]))
}

#[derive(Clone, Debug)]
pub struct PhaseView {
    pub path: Curve,         // velocity against the displacement from rest
    pub belt: Option<Curve>, // the belt's speed: a stuck block rides along it
    pub note: String,
}

/// The path (`x` from rest), and `cycle`, what the source fed and the dampers took over the last cycle.
pub fn phase_view(state: &SelfState, x: Vec<f64>, v: Vec<f64>, cycle: Option<(f64, f64)>) -> PhaseView {
    let p = state.params();
    let belt = (p.body == Body::Belt).then(|| {
        let reach = x.iter().fold(0.0f64, |m, a| m.max(a.abs())).max(1e-3);
        Curve::new(vec![-1.2 * reach, 1.2 * reach], vec![p.speed, p.speed])
    });
    let note = match cycle {
        None => "Set it going: the path is the velocity against the displacement, the last few cycles.".to_string(),
        Some((fed, lost)) => {
            let net = fed - lost;
            let scale = fed.max(lost).max(1e-15);
            let verdict = if net > 1e-3 * scale {
                "more than the damper takes: the swing grows"
            } else if net < -1e-3 * scale {
                "less than the damper takes: the swing dies"
            } else {
                "as much as the damper takes: a steady swing, a limit cycle"
            };
            let source = match p.body {
                Body::Belt => "the belt",
                Body::Gallop => "the wind",
                Body::Viv => "the wake",
                Body::Wing => "the airflow",
            };
            let mut note = format!(
                "Over the last cycle {source} fed it {} and the damping took {}: {verdict}.",
                fmt_with(fed, "J", 3, "k", "n", false),
                fmt_with(lost, "J", 3, "k", "n", false)
            );
            if p.body == Body::Belt {
                note += " Stuck, the block rides the belt: the flat part of the path, at the belt's speed.";
            }
            note
        }
    };
    PhaseView {
        path: Curve::new(x, v),
        belt,
        note,
    }
}

// ------------------------------------------------------------------ the forces

/// The free body as drawn: up positive for a section, so the wing's (in h, down) turned over.
pub fn drawn_forces(p: &Params, mut body: FreeBody) -> FreeBody {
    if p.body == Body::Wing {
        for a in body.arrows.iter_mut().chain([&mut body.net]) {
            a.value = -a.value;
        }
    }
    body
}

// ------------------------------------------------------------------ the readout

/// The line under the strip: the time, and what the last landed point says, or what to do next.
pub fn readout(state: &SelfState, t: f64, held: bool, moving: bool, stuck: bool, last: Option<&Point>) -> String {
    let head = format!("t = {} s. ", sig(t, 4));
    let p = state.params();
    if held {
        return head + "Held: let go a little off rest to tap it, farther to pluck it.";
    }
    match last {
        Some(Point::Onset(q)) => {
            let modes: Vec<String> = q
                .freq_hz
                .iter()
                .zip(&q.zeta)
                .map(|(f, z)| format!("ζ = {} at {}", sig(*z, 3), hz(*f)))
                .collect();
            return head + &format!("The tap rang with {}.", modes.join(" and "));
        }
        Some(Point::Amplitude(q)) => {
            if q.amplitude == 0.0 {
                return head + "At rest: rest is stable here.";
            }
            return head + &format!("Steady: it swings {} at {}.", swing_text(q), hz(q.freq_hz));
        }
        None => {}
    }
    if p.body == Body::Belt && stuck {
        return head + "Stuck to the belt, riding it until the spring's pull beats the static friction.";
    }
    if p.body == Body::Viv {
        return head
            + &format!(
                "In the current at U/f<sub>n</sub>D = {}: settling.",
                sig(p.reduced(), 3)
            );
    }
    head + if moving {
        "Moving: its points land as it settles."
    } else {
        "At rest: tap it."
    }
}
