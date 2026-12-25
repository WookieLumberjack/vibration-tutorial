//! Active control's practice problems, `course/active_control_trials.py`'s `PROBLEMS`, which this mirrors: each
//! question's numbers printed round, its answer worked from them as printed.
//!
//! Working on it: checked against `tests/golden/control_problems.json` (`tests/problems.rs`).

use crate::active_control::{Controller, Law, TWO_PI, chain_modes, closed_loop, max_real, oscillating_poles, skyhook};
use crate::chain::ChainSystem;
use crate::control_trials::{ControlState, TAB_DAMPING, TAB_LOCUS, TAB_RESPONSE, geomspace, round3};
use crate::live_control::Kind;
use crate::practice::{Draw, Problem, Question, Requirement, at_least, kept, number, pick};
use crate::text::number as sig;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<ControlState>; 12] = [
    Problem {
        key: "one-mass",
        make: one_mass,
    },
    Problem {
        key: "position",
        make: position,
    },
    Problem {
        key: "modal-estimate",
        make: modal_estimate,
    },
    Problem {
        key: "spillover",
        make: spillover,
    },
    Problem {
        key: "den-hartog",
        make: den_hartog,
    },
    Problem {
        key: "skyhook",
        make: skyhook_problem,
    },
    Problem {
        key: "lag-phase",
        make: lag_phase,
    },
    Problem {
        key: "too-much-gain",
        make: too_much_gain,
    },
    Problem {
        key: "non-collocated",
        make: non_collocated,
    },
    Problem {
        key: "lagged",
        make: lagged,
    },
    Problem {
        key: "passive-damping",
        make: passive_damping,
    },
    Problem {
        key: "gain-spec",
        make: gain_spec,
    },
];

/// The trials' chain: four 1 kg masses on 400 N/m springs with 2 N·s/m dampers (`UNIFORM`).
pub fn uniform() -> ChainSystem {
    ChainSystem::uniform(4, 1.0, 400.0, 2.0).expect("the uniform chain")
}

/// A one-mass chain.
fn one(m: f64, k: f64, c: f64) -> ChainSystem {
    ChainSystem::new(vec![m], vec![k], vec![c], vec![0.0], 1.0).expect("one mass")
}

/// A state on `system`, changed by `f`.
fn on(system: &ChainSystem, f: impl FnOnce(&mut ControlState)) -> ControlState {
    let mut s = ControlState::default().with_system(system);
    f(&mut s);
    s
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// The closed loop's least damped oscillating pole's ζ; −inf if the loop is unstable (`_least_damped`).
fn least_damped(system: &ChainSystem, ctrl: &Controller) -> f64 {
    let a = closed_loop(system, Some(ctrl), None).0;
    if max_real(&a) >= 0.0 {
        return f64::NEG_INFINITY;
    }
    oscillating_poles(&a)
        .iter()
        .map(|p| p.zeta)
        .fold(f64::INFINITY, f64::min)
}

fn one_mass(rng: &mut dyn Draw) -> Question<ControlState> {
    let m = pick(rng, &[1.0, 2.0, 5.0, 10.0]);
    let k = pick(rng, &[100.0, 400.0, 1000.0, 4000.0]);
    let g = pick(rng, &[2.0, 5.0, 10.0, 20.0]);
    let zeta = g / (2.0 * (k * m).sqrt());
    Question::number(
        format!(
            "A {} kg mass on a {} N/m spring, undamped, with a velocity sensor and a force actuator on it: \
             u = −k<sub>v</sub>ẋ with k<sub>v</sub> = {} N·s/m. What damping ratio does the loop give it?",
            sig(m, 6),
            sig(k, 6),
            sig(g, 6)
        ),
        100.0 * zeta,
        format!(
            "Collocated velocity feedback is a damper of c = k<sub>v</sub> to the ground: ζ = k<sub>v</sub>/2√(km) = \
             {}/(2√({})) = {} %.",
            sig(g, 6),
            number(k * m, 3),
            number(100.0 * zeta, 3)
        ),
        "%",
    )
    .setup(on(&one(m, k, 0.0), |s| {
        s.sensor = 0;
        s.actuator = 0;
        s.gain = g;
        s.tab = TAB_DAMPING;
    }))
}

fn position(rng: &mut dyn Draw) -> Question<ControlState> {
    let m = pick(rng, &[1.0, 2.0, 5.0]);
    let k = pick(rng, &[100.0, 400.0, 1000.0]);
    let g = pick(rng, &[100.0, 200.0, 400.0, 800.0]);
    let f = ((k + g) / m).sqrt() / TWO_PI;
    Question::number(
        format!(
            "A {} kg mass on a {} N/m spring, with a displacement sensor and a force actuator on it: \
             u = −k<sub>p</sub>x with k<sub>p</sub> = {} N/m. At what frequency does it ring?",
            sig(m, 6),
            sig(k, 6),
            sig(g, 6)
        ),
        f,
        format!(
            "Position feedback is a spring of k<sub>p</sub> to the ground, beside k: f = √((k + k<sub>p</sub>)/m)/2π = \
             √({}/{})/2π = {} Hz. It changes the frequency, not the damping.",
            number(k + g, 3),
            sig(m, 6),
            number(f, 3)
        ),
        "Hz",
    )
    .setup(on(&one(m, k, 0.0), |s| {
        s.sensor = 0;
        s.actuator = 0;
        s.law = Law::Position;
        s.gain = g;
        s.tab = TAB_DAMPING;
    }))
}

fn modal_estimate(rng: &mut dyn Draw) -> Question<ControlState> {
    let a = pick(rng, &[1.0, 2.0, 4.0]) as usize;
    let r = pick(rng, &[1.0, 2.0, 3.0, 4.0]) as usize;
    let g = pick(rng, &[0.5, 1.0, 2.0, 5.0]);
    let (w, phi) = chain_modes(&uniform()).expect("the uniform chain's modes");
    let f = round3(w[r - 1] / TWO_PI);
    let shape = round3(phi.at(a - 1, r - 1).abs());
    let dz = g * shape * shape / (2.0 * TWO_PI * f);
    Question::number(
        format!(
            "The uniform chain (four 1 kg masses, 400 N/m): mode {r} is at {} Hz, and its mass-normalized shape is \
             {} at m{a} (in kg<sup>−½</sup>). Collocated velocity feedback at m{a}, k<sub>v</sub> = {} N·s/m: how much \
             damping does mode {r} gain, by the light-gain estimate?",
            sig(f, 6),
            sig(shape, 6),
            sig(g, 6)
        ),
        100.0 * dz,
        format!(
            "Δζ<sub>r</sub> = k<sub>v</sub>φ<sub>r</sub>(a)²/2ω<sub>r</sub> = {} × {}²/(2 × 2π × {}) = {} %: the modes \
             that move m{a} most gain most.",
            sig(g, 6),
            sig(shape, 6),
            sig(f, 6),
            number(100.0 * dz, 3)
        ),
        "%",
    )
    .setup(on(&uniform(), |s| {
        s.sensor = a as i64 - 1;
        s.actuator = a as i64 - 1;
        s.gain = g;
        s.tab = TAB_DAMPING;
    }))
}

fn spillover(rng: &mut dyn Draw) -> Question<ControlState> {
    let sensor = pick(rng, &[1.0, 2.0]) as usize;
    let g = pick(rng, &[2.0, 5.0, 10.0, 20.0]);
    let (w, phi) = chain_modes(&uniform()).expect("the uniform chain's modes");
    let sign = if phi.at(0, 1) > 0.0 { 1.0 } else { -1.0 }; // quoted with m1 moving positive
    let f = round3(w[1] / TWO_PI);
    let (ps, pa) = (round3(sign * phi.at(sensor - 1, 1)), round3(sign * phi.at(3, 1)));
    let loss = -g * ps * pa / (2.0 * TWO_PI * f);
    Question::number(
        format!(
            "The uniform chain's mode 2 is at {} Hz, its mass-normalized shape {} at m{sensor} and {} at m4. \
             Velocity measured at m{sensor} is fed back as a force on m4, k<sub>v</sub> = {} N·s/m. By how much does \
             the light-gain estimate lower mode 2's damping ratio?",
            sig(f, 6),
            sig(ps, 6),
            sig(pa, 6),
            sig(g, 6)
        ),
        100.0 * loss,
        format!(
            "Δζ = k<sub>v</sub>φ(a)φ(s)/2ω = {} × ({}) × {}/(2 × 2π × {}) = −{} %: in mode 2 the two masses move \
             against each other, so the force pushes with m4's motion and feeds the mode energy (spillover).",
            sig(g, 6),
            sig(pa, 6),
            sig(ps, 6),
            sig(f, 6),
            number(100.0 * loss, 3)
        ),
        "%",
    )
    .setup(on(&uniform(), |s| {
        s.sensor = sensor as i64 - 1;
        s.actuator = 3;
        s.gain = g;
        s.limit = 5.0;
        s.tab = TAB_LOCUS;
    }))
}

fn den_hartog(rng: &mut dyn Draw) -> Question<ControlState> {
    let mu = pick(rng, &[0.01, 0.02, 0.05, 0.1]);
    let zeta = (3.0 * mu / (8.0 * (1.0 + mu).powi(3))).sqrt();
    Question::number(
        format!(
            "A tuned mass damper with {} of its mode's modal mass. What damping ratio does Den Hartog's tuning give \
             it?",
            sig(mu, 6)
        ),
        100.0 * zeta,
        format!(
            "ζ = √(3μ/8(1 + μ)³) = √(3 × {}/(8 × {})) = {} %, with the absorber tuned to f/(1 + μ) = {} f.",
            sig(mu, 6),
            number((1.0 + mu).powi(3), 4),
            number(100.0 * zeta, 3),
            number(1.0 / (1.0 + mu), 4)
        ),
        "%",
    )
    .setup(on(&uniform(), |s| {
        s.absorber = true;
        s.ratio = mu;
        s.on = false;
        s.kind = Kind::Sine;
        s.tab = TAB_RESPONSE;
    }))
}

fn skyhook_problem(rng: &mut dyn Draw) -> Question<ControlState> {
    let zs = pick(rng, &[0.2, 0.5, 0.7, 1.0]);
    let r = pick(rng, &[1.0, 2.0, 3.0, 5.0]);
    let t = skyhook(&[r], 0.1, zs).1[0];
    Question::number(
        format!(
            "A machine on a spring mount, with a skyhook damper of ζ<sub>sky</sub> = {}. Leaving out its passive \
             damper, what is its transmissibility from the floor at {} times its natural frequency?",
            sig(zs, 6),
            sig(r, 6)
        ),
        t,
        format!(
            "|X/Y| = 1/|1 − r² + 2iζr| = 1/√(({})² + ({})²) = {}: the skyhook damper pushes against the sky, so it \
             never carries the floor's motion through.",
            number(1.0 - r * r, 3),
            number(2.0 * zs * r, 3),
            number(t, 3)
        ),
        "",
    )
    .setup(on(&one(1.0, 400.0, 0.0), |s| {
        s.sensor = 0;
        s.actuator = 0;
        s.gain = 40.0 * zs;
        s.kind = Kind::Floor;
        s.hz = Some(round3(r * 20.0 / TWO_PI));
        s.tab = TAB_RESPONSE;
    }))
}

fn lag_phase(rng: &mut dyn Draw) -> Question<ControlState> {
    let tau = pick(rng, &[5.0, 10.0, 20.0]);
    let f = pick(rng, &[5.0, 10.0, 20.0, 50.0]);
    let phase = 2.0 * (TWO_PI * f * tau / 1000.0).atan().to_degrees();
    Question::number(
        format!(
            "A loop has two first-order lags, each τ = {} ms. How far do they turn the feedback's phase at {} Hz?",
            sig(tau, 6),
            sig(f, 6)
        ),
        phase,
        format!(
            "Each lag 1/(1 + iωτ) turns it by arctan(ωτ) = arctan(2π × {} × {}) = {}°, so the two by {}°. Near 180° \
             the force that should oppose the velocity helps it.",
            sig(f, 6),
            sig(tau / 1000.0, 6),
            number(phase / 2.0, 3),
            number(phase, 3)
        ),
        "°",
    )
    .tolerance(0.01)
    .setup(on(&uniform(), |s| {
        s.lag_ms = tau;
        s.gain = 100.0;
        s.limit = 5.0;
        s.tab = TAB_LOCUS;
    }))
}

fn too_much_gain(_rng: &mut dyn Draw) -> Question<ControlState> {
    Question::choice(
        "Collocated velocity feedback at the uniform chain's tip: the gain is raised from 20 to 2000 N·s/m. What \
         happens to the higher modes' damping?"
            .into(),
        0,
        "It falls again: the actuator holds m4 nearly still, and the chain vibrates round it as the chain with m4 \
         fixed, lightly damped. Each mode's damping has an optimal gain, as a damper's does."
            .into(),
        &strings(&[
            "It falls again",
            "It keeps growing",
            "It stays where it was at 20 N·s/m",
            "The loop goes unstable",
        ]),
        &[
            "",
            "At a very high gain the actuator holds m4 nearly still, and the chain vibrates round it, lightly \
             damped: each mode's damping has an optimal gain.",
            "The damping does change with the gain: it rises to an optimum, then falls as the actuator pins m4.",
            "Collocated velocity feedback with no lag only takes energy out, at any gain: it can't go unstable.",
        ],
    )
    .predict(on(&uniform(), |s| {
        s.gain = 2000.0;
        s.tab = TAB_DAMPING;
    }))
}

fn non_collocated(_rng: &mut dyn Draw) -> Question<ControlState> {
    Question::choice(
        "The uniform chain: velocity measured at m1, the force on m4, k<sub>v</sub> = 20 N·s/m. What does the loop do?"
            .into(),
        0,
        "It goes unstable (from 6.1 N·s/m): in mode 2 m1 and m4 move against each other, so the force feeds mode 2 \
         energy faster than its damping takes it out."
            .into(),
        &strings(&[
            "It goes unstable",
            "It damps every mode",
            "It damps mode 1 only, the rest unchanged",
        ]),
        &[
            "",
            "Measured at m1 and pushed at m4, the force works against the motion only where they move together; in \
             mode 2 they move against each other, and it feeds that mode.",
            "It does damp mode 1, but in mode 2 m1 and m4 move against each other, so the force feeds that mode, \
             past its damping from 6.1 N·s/m.",
        ],
    )
    .predict(on(&uniform(), |s| {
        s.sensor = 0;
        s.actuator = 3;
        s.gain = 20.0;
        s.limit = 5.0;
        s.tab = TAB_LOCUS;
    }))
}

fn lagged(_rng: &mut dyn Draw) -> Question<ControlState> {
    Question::choice(
        "Collocated velocity feedback at the uniform chain's tip, k<sub>v</sub> = 100 N·s/m, with two 20 ms lags in \
         the loop. Stable?"
            .into(),
        0,
        "No: above 96 N·s/m the two lags turn the force far enough at a high mode that it feeds the motion. \
         Collocation alone doesn't guarantee stability; lag limits the gain."
            .into(),
        &strings(&["No, it's unstable", "Yes: collocated loops are stable at any gain"]),
        &[
            "",
            "Collocation guarantees stability only with no lag in the loop: two 20 ms lags turn the force at a high \
             mode until it feeds the motion, above 96 N·s/m.",
        ],
    )
    .predict(on(&uniform(), |s| {
        s.gain = 100.0;
        s.lag_ms = 20.0;
        s.limit = 5.0;
        s.tab = TAB_LOCUS;
    }))
}

fn passive_damping(_rng: &mut dyn Draw) -> Question<ControlState> {
    let low = skyhook(&[5.0], 0.1, 0.0).0[0];
    let high = skyhook(&[5.0], 0.5, 0.0).0[0];
    Question::choice(
        "A passive isolator's damper (to the floor) goes from ζ = 0.1 to 0.5. What happens to its transmissibility \
         at 5 times its natural frequency?"
            .into(),
        0,
        format!(
            "It gets worse, {} to {}: above √2 f<sub>n</sub> the damper carries the floor's motion through. A skyhook \
             damper doesn't.",
            number(low, 3),
            number(high, 3)
        ),
        &strings(&["It gets worse", "It gets better", "It stays the same"]),
        &[
            "",
            "Damping helps only near resonance. Above √2 f<sub>n</sub> the damper to the floor carries the floor's \
             motion through, more of it the more damping.",
            "Above √2 f<sub>n</sub> the damper's force grows with the damping, so more of the floor's motion comes \
             through.",
        ],
    )
    .predict(on(&one(1.0, 400.0, 20.0), |s| {
        s.on = false;
        s.kind = Kind::Floor;
        s.hz = Some(15.915);
        s.tab = TAB_RESPONSE;
    }))
}

/// Python's `round(x, 2)`.
fn round2(x: f64) -> f64 {
    format!("{x:.2}").parse().expect("a number")
}

fn gain_spec(rng: &mut dyn Draw) -> Question<ControlState> {
    let a = pick(rng, &[2.0, 4.0]) as usize;
    let lag = pick(rng, &[0.0, 5.0, 10.0]); // ms
    let spec_gains = geomspace(0.1, 2000.0, 300);
    let system = uniform();
    let z: Vec<f64> = spec_gains
        .iter()
        .map(|g| {
            least_damped(
                &system,
                &Controller {
                    sensor: a - 1,
                    actuator: a - 1,
                    gain: *g,
                    lag: lag / 1000.0,
                    law: Law::Velocity,
                },
            )
        })
        .collect();
    let mut best = 0;
    for (i, v) in z.iter().enumerate() {
        if *v > z[best] {
            best = i;
        }
    }
    let target = round3(0.9 * z[best]);
    let design = round2(spec_gains[best]);
    let window: Vec<f64> = spec_gains
        .iter()
        .zip(&z)
        .filter(|(_, v)| **v >= target)
        .map(|(g, _)| *g)
        .collect();
    let goal = Box::new(move |t: &ControlState| -> Vec<Requirement> {
        let Some(system) = t.chain() else {
            return vec![Requirement {
                wanted: "The uniform four-mass chain".into(),
                now: "0 masses".into(),
                met: false,
                given: false,
            }];
        };
        let n = system.n();
        let at = |i: i64| (i.rem_euclid(n as i64) as usize).min(n - 1);
        let (sensor, actuator) = (at(t.sensor), at(t.actuator));
        let least = if t.on {
            least_damped(
                &system,
                &Controller {
                    sensor,
                    actuator,
                    gain: t.gain,
                    lag: t.lag_ms / 1000.0,
                    law: t.law,
                },
            )
        } else {
            0.0
        };
        let stable = t.on && least.is_finite();
        vec![
            Requirement {
                wanted: "The uniform four-mass chain".into(),
                now: format!("{n} masses"),
                met: n == 4 && system.same_as(&uniform()),
                given: false,
            },
            kept("The sensor's mass", (sensor + 1) as f64, a as f64, ""),
            kept("The actuator's mass", (actuator + 1) as f64, a as f64, ""),
            Requirement {
                wanted: "Velocity feedback".into(),
                now: t.law.text().into(),
                met: t.law != Law::Position,
                given: false,
            },
            if lag > 0.0 {
                kept("The lags", t.lag_ms, lag, "ms")
            } else {
                Requirement {
                    wanted: "No lag".into(),
                    now: format!("{} ms", number(t.lag_ms, 3)),
                    met: t.lag_ms == 0.0,
                    given: false,
                }
            },
            Requirement {
                wanted: "The loop on, stable".into(),
                now: if stable { "yes" } else { "no" }.into(),
                met: stable,
                given: false,
            },
            at_least("The least damped mode's ζ", 100.0 * least, 100.0 * target, "%"),
        ]
    });
    let lagged = if lag > 0.0 {
        format!(", with two {} ms lags in the loop", sig(lag, 6))
    } else {
        String::new()
    };
    let state = |gain: f64| {
        on(&uniform(), |s| {
            s.sensor = a as i64 - 1;
            s.actuator = a as i64 - 1;
            s.gain = gain;
            s.lag_ms = lag;
            s.tab = TAB_DAMPING;
        })
    };
    let low = window.iter().copied().fold(f64::INFINITY, f64::min);
    let high = window.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Question::spec(
        format!(
            "The uniform chain (four 1 kg masses, 400 N/m, 2 N·s/m dampers), collocated velocity feedback at \
             m{a}{lagged}. Choose the gain so that every mode still oscillating has ζ ≥ {} %.",
            number(100.0 * target, 3)
        ),
        format!(
            "Too little gain leaves mode 1 lightly damped; too much pins m{a}, and the chain vibrates round it, \
             lightly damped again. The least damped mode's ζ peaks at {} % near k<sub>v</sub> = {} N·s/m; anything \
             from about {} to {} N·s/m meets it.",
            number(100.0 * z[best], 3),
            number(design, 3),
            number(low, 3),
            number(high, 3)
        ),
        state(0.5),
        goal,
        state(design),
    )
}
