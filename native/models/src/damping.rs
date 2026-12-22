//! The Single oscillator's damping laws' panels: `view_models/damping.py`, which this mirrors. `loop_view` (the
//! loop the run draws over its last cycle, beside the four laws' loops at that frequency and amplitude, and the
//! energy it encloses), `loss_view` (storage stiffness and loss factor against frequency), `phasors` and `turn`
//! (the driven steady state's forces as rotating phasors, and X = HF as a turn), and `decay_readout` (the readout
//! after a pluck: friction's falls by the same amount a cycle).

use faer::c64;

use crate::Result;
use crate::damping_models::Model;
use crate::live_mass::ring_down;
use crate::numeric::{gradient, searchsorted, trapezoid};
use crate::oscillator::{TWO_PI, geomspace, peaks};
use crate::plot::Curve;
use crate::sdof::SdofTrial;
use crate::text::{fmt_with, number as sig};

pub const TURN_RADIUS: f64 = 0.4; // the turn's arc, a fraction of the longer of F and kX

/// Frequency over f_n on the loss plots (`damping.RATIOS`).
pub fn ratios() -> Vec<f64> {
    geomspace(0.05, 20.0, 400)
}

/// Each law's color, a theme role's name (`damping.ROLES`).
pub fn role(model: Model) -> &'static str {
    match model {
        Model::Viscous => "mode.0",
        Model::Hysteretic => "mode.1",
        Model::Coulomb => "mode.2",
        Model::Zener => "mode.3",
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LoopView {
    pub live: Curve, // the damping force (or the whole element's) against x over the last cycle
    pub theory: Vec<(Model, Curve)>, // each law's steady loop at that frequency and amplitude
    pub spring: Curve, // kx, dashed, when the spring's force is in
    pub energy: f64, // J, the energy the live loop encloses
    pub note: String,
    pub axis: String, // what the loops plot
}

/// What the spring and the damping element push back with, f − mẍ, from the record (ẍ by differences).
pub fn element_force(t: &[f64], v: &[f64], f: &[f64], mass: f64) -> Vec<f64> {
    if t.len() < 3 {
        return vec![0.0; t.len()];
    }
    f.iter().zip(gradient(v, t)).map(|(f, a)| f - mass * a).collect()
}

/// The last cycle's loop (`period`: the drive's, or the ringing's; None: nothing to draw yet).
pub fn loop_view(
    trial: &SdofTrial,
    t: &[f64],
    x: &[f64],
    v: &[f64],
    f: &[f64],
    period: Option<f64>,
) -> Result<LoopView> {
    let m = trial.matched()?;
    let axis = if trial.damping_only {
        "Damping force"
    } else {
        "Spring + damping force"
    };
    let empty = |note: &str| LoopView {
        live: Curve::empty(),
        theory: vec![],
        spring: Curve::empty(),
        energy: 0.0,
        note: note.into(),
        axis: axis.into(),
    };
    let n = t.len();
    let Some(period) = period.filter(|p| n >= 8 && t[n - 1] - t[0] >= *p) else {
        return Ok(empty("Pluck the mass or drive it: its loop is drawn here."));
    };
    let i0 = searchsorted(t, t[n - 2] - period);
    let total = &element_force(t, v, f, trial.mass)[i0..n - 1]; // ẍ by central differences: the ends left out
    let xc = &x[i0..n - 1];
    let (lo, hi) = xc
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(*x), b.max(*x)));
    if hi - lo < 1e-9 {
        return Ok(empty("It's still: no cycle, no loop."));
    }
    let damping: Vec<f64> = total.iter().zip(xc).map(|(f, x)| f - trial.stiffness * x).collect();
    let shown = if trial.damping_only {
        damping.clone()
    } else {
        total.to_vec()
    };
    let enclosed = trapezoid(&damping, xc); // ∮F dx round the cycle: the work done against the damping
    let amplitude = xc.iter().map(|x| x.abs()).fold(0.0, f64::max);
    let omega = TWO_PI / period;
    let mut theory = Vec::new();
    if amplitude > 0.0 {
        for model in Model::ALL {
            let l = m.hysteresis_loop(model, omega, 200, Some(amplitude))?;
            theory.push((
                model,
                Curve::new(l.x, if trial.damping_only { l.damping } else { l.force }),
            ));
        }
    }
    let spring = if trial.damping_only {
        Curve::empty()
    } else {
        Curve::new(
            vec![-amplitude, amplitude],
            vec![-trial.stiffness * amplitude, trial.stiffness * amplitude],
        )
    };
    let viscous = std::f64::consts::PI * m.c() * omega * amplitude.powi(2);
    let mut note = format!(
        "The last cycle, ±{} at {} Hz, encloses {}: what the damping took out that cycle (a viscous damper's πcΩX² \
         there is {}).",
        fmt_with(amplitude, "m", 3, "", "n", false),
        sig(1.0 / period, 3),
        fmt_with(enclosed.abs(), "J", 3, "k", "µ", false),
        fmt_with(viscous, "J", 3, "k", "µ", false)
    );
    if !trial.damping_only {
        note += " With the spring's kx in, the loop leans along its dashed line: the lean is the stiffness, its width the damping.";
    }
    Ok(LoopView {
        live: Curve::new(xc.to_vec(), shown),
        theory,
        spring,
        energy: enclosed,
        note,
        axis: axis.into(),
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct LossView {
    pub storage: Vec<(Model, Curve)>, // K′/k against f/f_n
    pub loss: Vec<(Model, Curve)>,    // η against f/f_n
    pub now: Option<f64>,             // the drive's f/f_n, while it drives
}

pub fn loss_view(t: &SdofTrial) -> Result<LossView> {
    let m = t.matched()?;
    let r = ratios();
    let w: Vec<f64> = r.iter().map(|r| r * m.omega_n()).collect();
    let (mut storage, mut loss) = (Vec::new(), Vec::new());
    for model in Model::ALL {
        let k = m.dynamic_stiffness(model, &w, None)?;
        storage.push((
            model,
            Curve::new(r.clone(), k.iter().map(|k| k.re / m.stiffness()).collect()),
        ));
        loss.push((model, Curve::new(r.clone(), k.iter().map(|k| k.im / k.re).collect())));
    }
    let now = t.drive.then(|| t.drive_freq() / m.natural_hz());
    Ok(LossView { storage, loss, now })
}

#[derive(Clone, Debug, PartialEq)]
pub struct Phasor {
    pub name: String,
    pub start: (f64, f64), // N, (real, imaginary), head to tail
    pub end: (f64, f64),
    pub role: String,
}

fn phasor(name: &str, start: c64, end: c64, role: &str) -> Phasor {
    Phasor {
        name: name.into(),
        start: (start.re, start.im),
        end: (end.re, end.im),
        role: role.into(),
    }
}

/// The driven steady state: Ω (rad/s), the force F (N) and H = X/F there (m/N); friction's by its describing
/// function, its phase where that function's stiffness puts it.
fn steady(t: &SdofTrial) -> Result<(f64, f64, c64)> {
    let m = t.matched()?;
    let f = t.drive_freq();
    let omega = TWO_PI * f;
    let force = t.force_amplitude();
    let mut h = m.receptance(t.model, &[f], force)?[0];
    if t.model == Model::Coulomb {
        let k = m.dynamic_stiffness(Model::Coulomb, &[omega], Some((h.norm() * force).max(1e-12)))?[0];
        let z = k - omega * omega * t.mass;
        h = if h.norm() > 0.0 {
            c64::cis(-z.im.atan2(z.re)) * h.norm()
        } else {
            c64::new(0.0, 0.0)
        };
    }
    Ok((omega, force, h))
}

/// The steady state's forces at `time` as phasors (N), rotating at Ω: kX, iΩc_eqX, −Ω²mX head to tail, adding to
/// the drive F. Empty while it doesn't drive.
pub fn phasors(t: &SdofTrial, time: f64) -> Result<Vec<Phasor>> {
    if !t.drive {
        return Ok(vec![]);
    }
    let m = t.matched()?;
    let (omega, force, h) = steady(t)?;
    let x = h * force * c64::cis(omega * time);
    let k = m.dynamic_stiffness(t.model, &[omega], Some(x.norm().max(1e-12)))?[0];
    let spring = x * k.re;
    let loss = c64::new(0.0, k.im) * x;
    let inertia = x * (-omega * omega * t.mass);
    let zero = c64::new(0.0, 0.0);
    Ok(vec![
        phasor("spring", zero, spring, "energy.potential"),
        phasor("damping", spring, spring + loss, "energy.dissipated"),
        phasor("mass", spring + loss, spring + loss + inertia, "energy.kinetic"),
        phasor("drive", zero, spring + loss + inertia, "force"),
    ])
}

/// X = HF drawn on the phasors: multiplying by the complex H turns F back by the lag and scales it.
#[derive(Clone, Debug, PartialEq)]
pub struct Turn {
    pub arc: Curve, // N, from the drive's direction back to the motion's
    pub note: String,
}

pub fn turn(t: &SdofTrial, time: f64) -> Result<Option<Turn>> {
    if !t.drive {
        return Ok(None);
    }
    let (omega, force, h) = steady(t)?;
    let start = omega * time; // F's angle
    let lag = if h.norm() > 0.0 { -h.im.atan2(h.re) } else { 0.0 };
    let angles: Vec<f64> = crate::damping_models::linspace(0.0, lag, 33)
        .iter()
        .map(|a| start - a)
        .collect();
    let k = t.matched()?.stiffness();
    let r = TURN_RADIUS * force * (k * h.norm()).max(1.0);
    let note = format!(
        "X = HF: the motion is the drive turned back by φ = {}° and scaled by |H| = {} (k|H| = {}, the spring's kX \
         over F).",
        sig(lag.to_degrees(), 3),
        fmt_with(h.norm(), "m/N", 3, "", "n", false),
        sig(k * h.norm(), 3)
    );
    Ok(Some(Turn {
        arc: Curve::new(
            angles.iter().map(|a| r * a.cos()).collect(),
            angles.iter().map(|a| r * a.sin()).collect(),
        ),
        note,
    }))
}

/// The readout under the time plot after a pluck (the samples since it): friction's swing falls by the same amount
/// each cycle and sticks; the others' by the same fraction (`live_mass::ring_down`).
pub fn decay_readout(t: &SdofTrial, ts: &[f64], x: &[f64], still: bool) -> Result<String> {
    if t.model != Model::Coulomb {
        return Ok(ring_down(ts, x).map(|d| d.text).unwrap_or_default());
    }
    let (_, heights) = peaks(ts, x);
    let m = t.matched()?;
    let drop = 4.0 * m.friction() / m.stiffness();
    let mut text = String::new();
    if heights.len() >= 2 {
        let measured = heights.windows(2).map(|w| w[0] - w[1]).sum::<f64>() / (heights.len() - 1) as f64;
        text = format!(
            "Each peak is {} lower than the one before: 4F<sub>f</sub>/k = {}, the same amount each cycle.",
            fmt_with(measured, "m", 3, "", "n", false),
            fmt_with(drop, "m", 3, "", "n", false)
        );
    }
    if still && !ts.is_empty() {
        text += &format!(
            " Stuck {} off center: the spring can't beat the friction.",
            fmt_with(x[x.len() - 1].abs(), "m", 3, "", "n", false)
        );
    }
    Ok(text.trim().to_string())
}
