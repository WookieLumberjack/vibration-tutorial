//! One oscillator's transient response: `core/transient.py`'s `Pulse`, `peak_ratio`, `peak_ratio_undamped` and
//! `step_metrics`, which this mirrors (the pulses Forcing an oscillator applies, its Pulse spectrum's theory and
//! its problems' step shape).
//!
//! A `Pulse` is an impulse, a step, a ramp up to a step, a rectangular or a half-sine pulse from t = 0.
//! `peak_ratio` gives each pulse's largest response over the static one against its length over the natural
//! period, by the first-order-hold update through the pulse and the free vibration after it in closed form.
//! `respond` is `core/foh.respond` for the oscillator's two states, which `periodic` steps with too.

use std::f64::consts::PI;

use vib_kernels::linalg::{Mat, expm_foh};

use crate::oscillator::Oscillator;

pub const RATIO_STEPS: f64 = 60.0; // the pulse spectrum's steps per period of its fastest oscillator

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PulseKind {
    Impulse,
    Step,
    Ramp,
    Rectangle,
    HalfSine,
}

crate::plain_by_name!(PulseKind, PulseKind::from_name);

pub const KINDS: [PulseKind; 5] = [
    PulseKind::Impulse,
    PulseKind::Step,
    PulseKind::Ramp,
    PulseKind::Rectangle,
    PulseKind::HalfSine,
];

impl PulseKind {
    /// Its name in the boxes (the Python enum's value).
    pub fn label(self) -> &'static str {
        match self {
            PulseKind::Impulse => "Impulse",
            PulseKind::Step => "Step",
            PulseKind::Ramp => "Ramp, then hold",
            PulseKind::Rectangle => "Rectangular pulse",
            PulseKind::HalfSine => "Half-sine pulse",
        }
    }

    /// Its name in the code (the Python enum's name), as the fixtures and trials spell it.
    pub fn name(self) -> &'static str {
        match self {
            PulseKind::Impulse => "IMPULSE",
            PulseKind::Step => "STEP",
            PulseKind::Ramp => "RAMP",
            PulseKind::Rectangle => "RECTANGLE",
            PulseKind::HalfSine => "HALF_SINE",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        KINDS.into_iter().find(|k| k.name() == name)
    }

    /// A ramp's rise time or a pulse's length matters; a step and an impulse ignore it.
    pub fn has_duration(self) -> bool {
        matches!(self, PulseKind::Ramp | PulseKind::Rectangle | PulseKind::HalfSine)
    }
}

/// F(t) from t = 0: `amplitude` is the force (N), or for an impulse the impulse I (N·s); `duration` the ramp's
/// rise time or the pulse's length (s).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pulse {
    pub kind: PulseKind,
    pub amplitude: f64,
    pub duration: f64,
}

impl Default for Pulse {
    fn default() -> Self {
        Self {
            kind: PulseKind::Step,
            amplitude: 1.0,
            duration: 0.1,
        }
    }
}

impl Pulse {
    pub fn new(kind: PulseKind, amplitude: f64, duration: f64) -> Self {
        Self {
            kind,
            amplitude,
            duration,
        }
    }

    pub fn has_duration(&self) -> bool {
        self.kind.has_duration()
    }

    /// The force at t (an impulse is drawn as nothing: it has no finite value).
    pub fn force(&self, t: f64) -> f64 {
        let (a, d) = (self.amplitude, self.duration);
        match self.kind {
            PulseKind::Impulse => 0.0,
            PulseKind::Step => {
                if t >= 0.0 {
                    a
                } else {
                    0.0
                }
            }
            PulseKind::Ramp => a * (t / d).clamp(0.0, 1.0),
            PulseKind::Rectangle => {
                if (0.0..d).contains(&t) {
                    a
                } else {
                    0.0
                }
            }
            PulseKind::HalfSine => {
                if (0.0..=d).contains(&t) {
                    a * (PI * t.clamp(0.0, d) / d).sin()
                } else {
                    0.0
                }
            }
        }
    }

    /// ∫F dt over the whole pulse (N·s); infinite for a step and a ramp.
    pub fn impulse(&self) -> f64 {
        let (a, d) = (self.amplitude, self.duration);
        match self.kind {
            PulseKind::Impulse => a,
            PulseKind::Rectangle => a * d,
            PulseKind::HalfSine => 2.0 * a * d / PI,
            _ => f64::INFINITY,
        }
    }
}

/// The oscillator's states [x, x'] at the samples of `f` (h apart, the force linear between them), from z0:
/// `core/foh.respond` (z[0] = z0).
pub fn respond(a: &Mat, b: &Mat, h: f64, f: &[f64], z0: [f64; 2]) -> Vec<[f64; 2]> {
    let (phi, g1, g2) = expm_foh(a, b, h);
    let g0 = g1.combine(1.0, &g2, -1.0);
    let mut z = z0;
    let mut out = Vec::with_capacity(f.len());
    if f.is_empty() {
        return out;
    }
    out.push(z);
    for w in f.windows(2) {
        let next = [
            phi.at(0, 0) * z[0] + phi.at(0, 1) * z[1] + g0.at(0, 0) * w[0] + g2.at(0, 0) * w[1],
            phi.at(1, 0) * z[0] + phi.at(1, 1) * z[1] + g0.at(1, 0) * w[0] + g2.at(1, 0) * w[1],
        ];
        z = next;
        out.push(z);
    }
    out
}

/// `n` evenly spaced from `a` to `b`, both included (`np.linspace`).
pub fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![a];
    }
    let step = (b - a) / (n - 1) as f64;
    (0..n)
        .map(|i| if i == n - 1 { b } else { a + step * i as f64 })
        .collect()
}

/// max |x| k / F over all time for a pulse of length T = ratio × T_n, for each ratio (see the module): an
/// oscillator of unit natural frequency, the rectangle's force held through it, then the free vibration from where
/// the pulse leaves it over the next period.
pub fn peak_ratio(zeta: f64, kind: PulseKind, ratios: &[f64]) -> Vec<f64> {
    let osc = Oscillator::from_modal(1.0, 1.0, zeta).expect("a unit oscillator");
    let (a, b) = osc.matrices();
    let after = linspace(0.0, 1.05 * osc.period(), 400);
    let k = osc.stiffness();
    ratios
        .iter()
        .map(|&r| {
            let big_t = r * osc.period();
            let n = ((RATIO_STEPS * r.max(0.2)).ceil() as usize).max(40);
            let h = big_t / n as f64;
            let pulse = Pulse::new(kind, 1.0, big_t);
            let f: Vec<f64> = (0..=n)
                .map(|i| {
                    if kind == PulseKind::Rectangle {
                        1.0 // 1 all through [0, T]: its drop at T is the free vibration's start
                    } else {
                        pulse.force(i as f64 * h)
                    }
                })
                .collect();
            let z = respond(&a, &b, h, &f, [0.0, 0.0]);
            let during = z.iter().fold(0.0f64, |m, z| m.max(z[0].abs()));
            let hold = if kind == PulseKind::Ramp { 1.0 } else { 0.0 }; // the force left on after the pulse
            let last = z[z.len() - 1];
            let (free, _) = osc.free_response(last[0] - hold / k, last[1], &after);
            let later = free.iter().fold(0.0f64, |m, x| m.max((x + hold / k).abs()));
            during.max(later) * k
        })
        .collect()
}

/// The undamped closed forms: a rectangle's 2 sin(πr) below r = ½ and 2 above, a ramp's 1 + |sin πr|/πr; None
/// for the other kinds.
pub fn peak_ratio_undamped(kind: PulseKind, r: f64) -> Option<f64> {
    match kind {
        PulseKind::Rectangle => Some(if r < 0.5 { 2.0 * (PI * r).sin() } else { 2.0 }),
        PulseKind::Ramp => Some(1.0 + (PI * r).sin().abs() / (PI * r)),
        _ => None,
    }
}

/// A step response's shape: its overshoot (a fraction of the final value), when it peaks, and when it stays
/// within 2 % (exactly, and the classic 4/ζω_n).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepMetrics {
    pub overshoot: f64,
    pub peak_time: f64,         // s; inf with no overshoot
    pub settling: f64,          // s: the last time it is 2 % or more off its final value
    pub settling_estimate: f64, // 4/ζω_n
}

pub fn step_metrics(osc: &Oscillator) -> StepMetrics {
    let z = osc.zeta();
    let est = if z > 0.0 {
        4.0 / (z * osc.omega_n())
    } else {
        f64::INFINITY
    };
    if z == 0.0 {
        return StepMetrics {
            overshoot: 1.0,
            peak_time: PI / osc.omega_n(),
            settling: f64::INFINITY,
            settling_estimate: f64::INFINITY,
        };
    }
    let span = 3.0 * osc.time_constant().max(est).max(osc.period()) + osc.period();
    let t = linspace(0.0, span, 20001);
    let x = osc.step_response(&t);
    let k = osc.stiffness();
    let settle = x
        .iter()
        .rposition(|x| (x * k - 1.0).abs() >= 0.02)
        .map_or(0.0, |i| t[i]);
    StepMetrics {
        overshoot: osc.step_overshoot(),
        peak_time: if z < 1.0 { PI / osc.omega_d() } else { f64::INFINITY },
        settling: settle,
        settling_estimate: est,
    }
}
