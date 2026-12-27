//! What each of Active control's panels shows, `view_models/active_control.py`'s panel functions, which this mirrors:
//! the chain now (or scrubbed back), the trace, the Damping tab (each tap's poles landed against the gain, each mode's
//! exact ζ beside them), the Root locus tab (the poles at the gain set, the gains visited, the whole locus), the
//! Response tab (the dwells' points and the exact curves) and the readout. The free body is `live_control`'s.
//!
//! Working on it: checked against `tests/golden/control_views.json` (`tests/control_views.rs`).

use faer::c64;

use crate::Result;
use crate::active_control::{Pole, TWO_PI, closed_loop, oscillating_poles, poles, root_locus, tracked_damping};
use crate::control_trials::{Landed, SWEEP_POINTS, TRACE_S, gain_unit, gains, geomspace, info, modes_hz, round3};
use crate::live_control::{DampingPoint, Key, Kind, LiveControl, steady_response};
use crate::plot::Curve;
use crate::recorder::{Point, Recorder};
use crate::text::{fmt, number as sig};

fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().map(f64::abs).fold(0.0, f64::max)
}

// ------------------------------------------------------------- the chain and its forces

/// The chain drawn now: each mass's displacement (m), the actuator's push (N) on mass `actuator`, its scale, the peak,
/// the sensor's mass, the floor's displacement (m), the absorber's (m; None if none hangs), and whether the actuator
/// is pushing its limit.
#[derive(Clone, Debug, PartialEq)]
pub struct ChainPicture {
    pub x: Vec<f64>,
    pub force: f64,
    pub force_scale: f64,
    pub peak: f64,
    pub actuator: usize,
    pub sensor: usize,
    pub floor: f64,
    pub absorber: Option<f64>,
    pub saturated: bool,
}

/// The chain now, or as the record has it at `at` (scrubbed back).
pub fn chain_picture(live: &LiveControl, at: Option<f64>) -> ChainPicture {
    let n = live.n();
    let r = &live.record;
    let from = r.window_start(2.0);
    let mut shown: Vec<usize> = (0..n).collect();
    if live.tmd.is_some() {
        shown.push(live.col_absorber()); // the absorber swings most
    }
    let floor_kind = live.disturbance.kind == Kind::Floor;
    if floor_kind {
        shown.push(live.col_disturbance()); // the floor too: the wall moves with it
    }
    let peak = largest((from..r.len()).flat_map(|i| shown.iter().map(move |&j| r.row(i)[j])));
    let pushes = largest((from..r.len()).map(|i| r.row(i)[live.col_force()]));
    let c = live.control;
    let scale = 1.2
        * if c.limit.is_finite() && c.limit > 0.0 {
            c.limit
        } else {
            pushes.max(1e-9)
        };
    let (mut x, mut f, mut floor, mut absorber) = (live.x().to_vec(), live.force(), live.floor().0, live.absorber_x());
    if let Some(at) = at
        && !r.is_empty()
    {
        let row = r.row(r.t.partition_point(|t| *t < at).min(r.len() - 1));
        x = row[..n].to_vec();
        f = row[live.col_force()];
        floor = if floor_kind { row[live.col_disturbance()] } else { 0.0 };
        absorber = live.tmd.map(|_| row[live.col_absorber()]);
    }
    ChainPicture {
        x,
        force: f,
        force_scale: scale,
        peak,
        actuator: c.actuator,
        sensor: c.sensor,
        floor,
        absorber,
        saturated: live.saturated(),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TraceView {
    pub watched: Curve, // the watched mass's displacement (m)
    pub sensor: Curve,  // the sensor's mass's (m), empty when it's the watched one
    pub force: Curve,   // the actuator's push (N)
    pub limit: f64,     // N; inf: none
    pub span: (f64, f64),
    pub marks: Vec<f64>,
    pub top: f64,       // m: the largest displacement shown
    pub force_top: f64, // N: the largest push shown
}

pub fn trace(live: &LiveControl, out: usize) -> TraceView {
    let n = live.n();
    let i = out.min(n - 1);
    let s = live.control.sensor;
    let r = &live.record;
    let from = r.window_start(TRACE_S);
    let end = live.t.max(TRACE_S);
    let span = (end - TRACE_S, end);
    if from >= r.len() {
        return TraceView {
            watched: Curve::empty(),
            sensor: Curve::empty(),
            force: Curve::empty(),
            limit: live.control.limit,
            span,
            marks: vec![],
            top: 0.0,
            force_top: 0.0,
        };
    }
    let t = r.t[from..].to_vec();
    let (a, b, force) = (r.column(i, from), r.column(s, from), r.column(live.col_force(), from));
    TraceView {
        top: largest(a.iter().chain(&b).copied()),
        force_top: largest(force.iter().copied()),
        sensor: if s != i {
            Curve::new(t.clone(), b)
        } else {
            Curve::empty()
        },
        watched: Curve::new(t.clone(), a),
        force: Curve::new(t, force),
        limit: live.control.limit,
        span,
        marks: live.edits.iter().copied().filter(|e| *e >= span.0).collect(),
    }
}

// ------------------------------------------------------------- the Damping tab

/// The points landed on this system (ζ in % against the gain) and on earlier ones, each mode's exact ζ against the
/// gain once a point has landed (NaN where it no longer oscillates), the gain set, the ζ range, a note.
#[derive(Clone, Debug, PartialEq)]
pub struct DampingView {
    pub now: Curve,
    pub earlier: Curve,
    pub exact: Vec<Curve>,
    pub gain: f64,
    pub x_range: (f64, f64),
    pub y_range: (f64, f64),
    pub unit: &'static str,
    pub note: String,
}

pub fn damping_view(live: &LiveControl, landed: &Landed) -> DampingView {
    let c = live.control;
    let grid: Vec<f64> = gains(c.law)[1..].to_vec();
    let key = live.key(false);
    let mine: Vec<&DampingPoint> = landed.points.iter().filter(|p| p.key == key).collect();
    // earlier systems' points under the same law only: another law's gain is in other units (#950 A11: after
    // Position instead, the velocity gains' points sat on the N/m axis)
    let others: Vec<&DampingPoint> = landed
        .points
        .iter()
        .filter(|p| p.key != key && p.key.control.law == c.law)
        .collect();
    let dots = |points: &[&DampingPoint]| {
        let g: Vec<f64> = points
            .iter()
            .flat_map(|p| std::iter::repeat_n(p.gain.max(grid[0]), p.zeta.len()))
            .collect();
        let z: Vec<f64> = points.iter().flat_map(|p| p.zeta.iter().map(|z| 100.0 * z)).collect();
        Curve::new(g, z)
    };
    let mut exact = Vec::new();
    if !mine.is_empty() {
        let mut ctrl = c.controller();
        ctrl.gain = 0.0;
        let z = tracked_damping(&live.system, &ctrl, &grid);
        for r in 0..live.n() {
            exact.push(Curve::new(grid.clone(), z.iter().map(|row| 100.0 * row[r]).collect()));
        }
    }
    let now = dots(&mine);
    let shown: Vec<f64> = now
        .y
        .iter()
        .chain(exact.iter().flat_map(|e| e.y.iter()))
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let low = shown.iter().copied().fold(-5.0f64, f64::min);
    let high = 105.0f64.min(shown.iter().copied().fold(10.0f64, f64::max) + 5.0);
    let note = if !c.on {
        "The loop is off: switch it on to see what the gain does.".to_string()
    } else if live.disturbance.kind != Kind::Tap {
        "Choose Tap as the disturbance, then tap the chain: its ring lands each mode's ζ here.".to_string()
    } else if mine.is_empty() {
        "Tap the chain (click a mass, or Tap): once it has rung, its modes' ζ land here at this gain.".to_string()
    } else {
        format!(
            "{} gain{} measured. Each dot is a pole the ring had; the lines are each mode's exact ζ (a line that ends \
             has stopped oscillating: overdamped).",
            mine.len(),
            if mine.len() != 1 { "s" } else { "" }
        )
    };
    DampingView {
        earlier: dots(&others),
        now,
        exact,
        gain: c.gain.max(grid[0]),
        x_range: (grid[0], grid[grid.len() - 1]),
        y_range: (low, high),
        unit: gain_unit(c.law),
        note,
    }
}

// ------------------------------------------------------------- the Root locus tab

/// In the plane of Re λ (1/s) and Im λ/2π (Hz): the open loop's poles, the closed loop's at the gain set, the gains
/// visited since the last change (the trail the reader draws), and the whole locus with each point's gain (for a
/// pole dragged along it); `whole` whether to draw the locus, `stable` whether the loop is.
#[derive(Clone, Debug, PartialEq)]
pub struct LocusView {
    pub open: Curve,
    pub now: Curve,
    pub trail: Curve,
    pub path: Curve,
    pub path_gains: Vec<f64>,
    pub whole: bool,
    pub stable: bool,
    pub x_range: (f64, f64),
    pub y_range: (f64, f64),
    pub note: String,
}

fn plane(lam: &[c64]) -> Curve {
    Curve::new(
        lam.iter().map(|l| l.re).collect(),
        lam.iter().map(|l| l.im / TWO_PI).collect(),
    )
}

pub fn locus_view(live: &LiveControl, trail: &[f64], whole: bool) -> Result<LocusView> {
    let c = live.control;
    let ctrl = c.controller();
    let (path, path_gains) = root_locus(&live.system, &ctrl, &gains(c.law));
    let lam0 = poles(&closed_loop(&live.system, None, None).0);
    let now = if c.on {
        poles(&closed_loop(&live.system, Some(&ctrl), None).0)
    } else {
        lam0.clone()
    };
    let visited: Vec<c64> = trail
        .iter()
        .flat_map(|g| {
            let mut at = ctrl;
            at.gain = *g;
            poles(&closed_loop(&live.system, Some(&at), None).0)
        })
        .collect();
    let stable = now.iter().map(|l| l.re).fold(f64::NEG_INFINITY, f64::max) < 0.0 || now.is_empty();
    let hz = modes_hz(&live.system)?;
    let fmax = 1.3 * hz[hz.len() - 1];
    let w = TWO_PI * fmax;
    let reals: Vec<f64> = path.iter().map(|l| l.re).filter(|r| r.abs() < 5.0 * w).collect();
    let lo = reals.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = reals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let note = if !c.on {
        "The loop is off: the poles are the chain's own."
    } else if stable {
        "Every pole is left of Re λ = 0: stable. Change the gain to draw its path; drag a pole along it."
    } else {
        "A pole is right of Re λ = 0: unstable. It grows until the actuator pushes its limit."
    };
    Ok(LocusView {
        open: plane(&lam0),
        now: plane(&now),
        trail: plane(&visited),
        path: plane(&path),
        path_gains,
        whole,
        stable,
        x_range: (lo.max(-1.2 * w), hi.max(1.0) * 1.1),
        y_range: (0.0, fmax),
        note: note.into(),
    })
}

// ------------------------------------------------------------- the Response tab

/// A dwell's system: the run's key with its gain, and the mass watched.
pub type ResponseKey = (Key, usize);

/// The dwells' points on this system (|X/F| or |X/Y| against Hz) and on earlier ones, the exact curves once a point
/// has landed (named), the drive's frequency, the axis label and units, a note.
#[derive(Clone, Debug, PartialEq)]
pub struct ResponseView {
    pub now: Curve,
    pub earlier: Curve,
    pub exact: Vec<(Curve, &'static str)>,
    pub hz: f64,
    pub x_range: (f64, f64),
    pub label: String,
    pub units: Option<&'static str>,
    pub note: String,
}

pub fn response_key(live: &LiveControl, out: usize) -> ResponseKey {
    (live.key(true), out)
}

/// The modes' span, and with the floor shaking well past the last, where isolation is.
pub fn frequency_range(live: &LiveControl) -> Result<(f64, f64)> {
    let hz = modes_hz(&live.system)?;
    let top = if live.disturbance.kind == Kind::Floor { 6.0 } else { 1.6 };
    Ok((0.4 * hz[0], top * hz[hz.len() - 1]))
}

/// A stepped sweep over the modes, each mode's frequency among them.
pub fn sweep_frequencies(live: &LiveControl) -> Result<Vec<f64>> {
    let (lo, hi) = frequency_range(live)?;
    let mut f: Vec<f64> = geomspace(lo, hi, SWEEP_POINTS - live.n())
        .into_iter()
        .chain(modes_hz(&live.system)?)
        .map(round3)
        .collect();
    f.sort_by(f64::total_cmp);
    f.dedup();
    Ok(f)
}

pub fn response_view(live: &LiveControl, recorder: &Recorder<ResponseKey>, out: usize) -> Result<ResponseView> {
    let key = response_key(live, out);
    let floor = live.disturbance.kind == Kind::Floor;
    let dots = |points: &[Point<ResponseKey>]| {
        Curve::new(
            points.iter().map(|p| p.freq_hz).collect(),
            points.iter().map(|p| p.response.norm()).collect(),
        )
    };
    let mine = recorder.current(&key);
    let (mut lo, mut hi) = frequency_range(live)?;
    let shown: Vec<f64> = std::iter::once(live.disturbance.freq)
        .chain(recorder.points.iter().map(|p| p.freq_hz))
        .collect();
    lo = lo.min(shown.iter().copied().fold(f64::INFINITY, f64::min) / 1.3);
    hi = hi.max(shown.iter().copied().fold(f64::NEG_INFINITY, f64::max) * 1.3);
    let mut exact = Vec::new();
    if !mine.is_empty() {
        let f = geomspace(lo, hi, 800);
        let d = &live.disturbance;
        let size = |z: Vec<c64>| z.iter().map(|v| v.norm()).collect::<Vec<f64>>();
        exact.push((
            Curve::new(f.clone(), size(steady_response(&live.system, None, None, d, out, &f))),
            "no control",
        ));
        if live.control.on {
            let ctrl = live.control.controller();
            exact.push((
                Curve::new(
                    f.clone(),
                    size(steady_response(&live.system, Some(&ctrl), None, d, out, &f)),
                ),
                "the loop",
            ));
        }
        if let Some(tmd) = live.tmd {
            exact.push((
                Curve::new(
                    f.clone(),
                    size(steady_response(&live.system, None, Some(&tmd), d, out, &f)),
                ),
                "the absorber",
            ));
        }
    }
    let note = if live.disturbance.kind == Kind::Tap {
        "Choose a sine force or the floor as the disturbance, then dwell or sweep to land points.".to_string()
    } else if mine.is_empty() {
        "Dwell at a frequency until the swing settles (a point lands), or Sweep.".to_string()
    } else {
        format!(
            "{} point{} on this setup. The lines are the exact responses.",
            mine.len(),
            if mine.len() != 1 { "s" } else { "" }
        )
    };
    Ok(ResponseView {
        now: dots(&mine),
        earlier: dots(&recorder.earlier(&key)),
        exact,
        hz: live.disturbance.freq,
        x_range: (lo, hi),
        label: if floor {
            format!("|X{}/Y| (transmissibility)", out + 1)
        } else {
            format!("|X{}/F| (receptance)", out + 1)
        },
        units: if floor { None } else { Some("m/N") },
        note,
    })
}

// ------------------------------------------------------------- the readout

/// What the loop does now.
pub fn readout(live: &LiveControl) -> Result<String> {
    let c = live.control;
    if !c.on {
        return Ok(format!("The loop is off: the actuator pushes nothing. {}", info(live)?));
    }
    let a = closed_loop(&live.system, Some(&c.controller()), live.tmd.as_ref()).0;
    let found = oscillating_poles(&a);
    let mut least: Option<Pole> = None;
    for p in &found {
        if least.is_none_or(|l| p.zeta < l.zeta) {
            least = Some(*p);
        }
    }
    let mut text = info(live)? + " ";
    if !live.stable() {
        text += "The closed loop is unstable";
        text += if c.limit.is_finite() {
            ": it grows until the actuator pushes its limit, then holds a limit cycle."
        } else {
            ": with no limit on the actuator it grows without end."
        };
    } else if let Some(l) = least {
        text += &format!(
            "Least damped: {} Hz at ζ = {} %.",
            sig(l.freq_hz, 3),
            sig(100.0 * l.zeta, 3)
        );
    }
    if live.saturated() {
        text += &format!(
            " The actuator is pushing its limit, {}: the loop is open while it does.",
            fmt(c.limit, "N")
        );
    }
    Ok(text)
}
