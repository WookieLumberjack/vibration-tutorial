//! The Single oscillator's practice problems, as `course/sdof_trials.py`'s `PROBLEMS` (the oscillator's, then
//! `course/damping_trials.py`'s): each question's numbers printed round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/golden.rs` holds every one to
//! `tests/golden/sdof_problems.json`, made from the Python's draws. A problem's title, hint and figure are in
//! `native/data/sdof_page.json`.

use std::f64::consts::PI;

use crate::damping_models::{Matched, Model, coulomb_stop};
use crate::live_mass::DriveKind;
use crate::oscillator::Oscillator;
use crate::practice::{Draw, Problem, Question, Requirement, at_most, kept, number, pick, rounded};
use crate::sdof::{SdofTrial, TAB_FRF, TAB_LOOP, TAB_POLES};
use crate::text;

const TWO_PI: f64 = 2.0 * PI;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<SdofTrial>; 19] = [
    Problem {
        key: "natural-frequency",
        make: natural_frequency,
    },
    Problem {
        key: "critical-damping",
        make: critical_damping,
    },
    Problem {
        key: "log-decrement",
        make: log_decrement,
    },
    Problem {
        key: "resonant-amplitude",
        make: resonant_amplitude,
    },
    Problem {
        key: "half-power",
        make: half_power,
    },
    Problem {
        key: "more-damping",
        make: more_damping,
    },
    Problem {
        key: "heavier",
        make: heavier,
    },
    Problem {
        key: "quickest-return",
        make: quickest_return,
    },
    Problem {
        key: "settle-spec",
        make: settle_spec,
    },
    Problem {
        key: "detune-spec",
        make: detune_spec,
    },
    Problem {
        key: "viscous-energy",
        make: viscous_energy,
    },
    Problem {
        key: "friction-decay",
        make: friction_from_decay,
    },
    Problem {
        key: "friction-swings",
        make: friction_swings,
    },
    Problem {
        key: "equivalent-viscous",
        make: equivalent_viscous,
    },
    Problem {
        key: "zener-peak",
        make: zener_peak,
    },
    Problem {
        key: "frequency-doubled",
        make: frequency_doubled,
    },
    Problem {
        key: "amplitude-halved",
        make: amplitude_halved,
    },
    Problem {
        key: "friction-resonance",
        make: friction_resonance,
    },
    Problem {
        key: "friction-spec",
        make: friction_spec,
    },
];

/// `sig(v, 6)`: the pages' number (`view_models.text.number`), as the prompts print a given value.
fn sig(v: f64) -> String {
    text::number(v, 6)
}

/// `number(v)`: a question's number to 3 figures.
fn n3(v: f64) -> String {
    number(v, 3)
}

fn trial() -> SdofTrial {
    SdofTrial::default()
}

fn osc(m: f64, k: f64, c: f64) -> Oscillator {
    Oscillator::new(m, k, c).expect("a problem's oscillator")
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

// ------------------------------------------------------------------ the oscillator's

fn natural_frequency(rng: &mut dyn Draw) -> Question<SdofTrial> {
    let m = pick(rng, &[0.5, 1.0, 2.0, 4.0, 5.0, 10.0]);
    let k = pick(rng, &[50.0, 100.0, 200.0, 400.0, 800.0, 1000.0, 2500.0, 5000.0]);
    let o = osc(m, k, 0.0);
    Question::number(
        format!(
            "A {} kg mass sits on a spring of {} N/m. What is its natural frequency f<sub>n</sub>?",
            sig(m),
            sig(k)
        ),
        o.natural_hz(),
        format!(
            "ω<sub>n</sub> = √(k/m) = √({}/{}) = {} rad/s, and f<sub>n</sub> = ω<sub>n</sub>/2π = {} Hz.",
            sig(k),
            sig(m),
            n3(o.omega_n()),
            n3(o.natural_hz())
        ),
        "Hz",
    )
    .setup(SdofTrial {
        mass: m,
        stiffness: k,
        damping: rounded(0.1 * (k * m).sqrt(), 3),
        x0_mm: 10.0,
        tab: TAB_POLES,
        ..trial()
    })
}

fn critical_damping(rng: &mut dyn Draw) -> Question<SdofTrial> {
    let m = pick(rng, &[0.5, 1.0, 2.0, 4.0, 5.0, 10.0]);
    let k = pick(rng, &[50.0, 100.0, 200.0, 400.0, 800.0, 1000.0, 2500.0, 5000.0]);
    let cc = osc(m, k, 0.0).critical();
    Question::number(
        format!(
            "A {} kg mass on a spring of {} N/m. What damping coefficient c makes it critically damped?",
            sig(m),
            sig(k)
        ),
        cc,
        format!(
            "c<sub>c</sub> = 2√(km) = 2√({} × {}) = {} N·s/m (that is, 2mω<sub>n</sub>).",
            sig(k),
            sig(m),
            n3(cc)
        ),
        "N·s/m",
    )
    .setup(SdofTrial {
        mass: m,
        stiffness: k,
        damping: rounded(cc, 3),
        x0_mm: 10.0,
        tab: TAB_POLES,
        ..trial()
    })
}

/// δ = 2πζ/√(1 − ζ²), ζ held within ±0.999999 (`core/modal.log_decrement`).
fn log_dec(zeta: f64) -> f64 {
    let z = zeta.clamp(-0.999999, 0.999999);
    TWO_PI * z / (1.0 - z * z).sqrt()
}

fn log_decrement(rng: &mut dyn Draw) -> Question<SdofTrial> {
    let k = pick(rng, &[100.0, 400.0, 900.0, 1600.0]);
    let zeta = pick(rng, &[0.01, 0.02, 0.03, 0.05, 0.08, 0.1]);
    let n = pick(rng, &[1.0, 2.0, 3.0, 5.0]);
    let x0 = pick(rng, &[5.0, 10.0, 20.0]);
    let delta = log_dec(zeta);
    let xn = rounded(x0 * (-n * delta).exp(), 3);
    let d = (x0 / xn).ln() / n; // from the printed peaks
    let answer = d / (TWO_PI * TWO_PI + d * d).sqrt();
    let cycles = if n == 1.0 {
        "the next peak".to_string()
    } else {
        format!("the peak {n} cycles later")
    };
    Question::number(
        format!(
            "A mass released from rest rings down. One peak is {} mm and {cycles} is {} mm. What is its damping \
             ratio ζ?",
            sig(x0),
            n3(xn)
        ),
        answer,
        format!(
            "The log decrement is δ = (1/{n}) ln({}/{}) = {}, and ζ = δ/√(4π² + δ²) = {} (δ/2π = {} is near \
             enough when ζ is small).",
            sig(x0),
            n3(xn),
            n3(d),
            n3(answer),
            n3(d / TWO_PI)
        ),
        "",
    )
    .tolerance(0.03)
    .setup(SdofTrial {
        mass: 1.0,
        stiffness: k,
        damping: rounded(2.0 * zeta * k.sqrt(), 3),
        x0_mm: x0,
        tab: TAB_POLES,
        ..trial()
    })
}

fn resonant_amplitude(rng: &mut dyn Draw) -> Question<SdofTrial> {
    let m = pick(rng, &[1.0, 2.0, 5.0]);
    let k = pick(rng, &[200.0, 400.0, 800.0, 2000.0]);
    let c = rounded(pick(rng, &[0.02, 0.05, 0.1]) * 2.0 * (k * m).sqrt(), 3);
    let force = pick(rng, &[0.5, 1.0, 2.0, 5.0]);
    let o = osc(m, k, c);
    let x = force / (c * o.omega_n());
    Question::number(
        format!(
            "m = {} kg, k = {} N/m and c = {} N·s/m, driven by {} N at exactly its natural frequency. What is the \
             steady amplitude?",
            sig(m),
            sig(k),
            n3(c),
            sig(force)
        ),
        1e3 * x,
        format!(
            "At ω<sub>n</sub> = {} rad/s the spring and the mass cancel, and only the damper holds the force: X = \
             F/(cω<sub>n</sub>) = {}/({} × {}) = {} mm. That's (F/k)/2ζ: Q = 1/2ζ = {} times the static {} mm.",
            n3(o.omega_n()),
            sig(force),
            n3(c),
            n3(o.omega_n()),
            n3(1e3 * x),
            n3(1.0 / (2.0 * o.zeta())),
            n3(1e3 * force / k)
        ),
        "mm",
    )
    .setup(SdofTrial {
        mass: m,
        stiffness: k,
        damping: c,
        drive: true,
        amplitude: force,
        tune: true,
        tab: TAB_FRF,
        ..trial()
    })
}

fn half_power(rng: &mut dyn Draw) -> Question<SdofTrial> {
    let k = pick(rng, &[400.0, 1000.0, 2500.0, 10000.0]);
    let zeta = pick(rng, &[0.02, 0.03, 0.05, 0.08, 0.1]);
    let o = osc(1.0, k, 2.0 * zeta * k.sqrt());
    let band = o.half_power_hz().expect("ζ ≤ 0.1 has a peak");
    let (lo, hi) = (rounded(band.0, 4), rounded(band.1, 4));
    let estimate = (hi - lo) / (hi + lo);
    Question::number(
        format!(
            "A receptance's peak has its half-power points at {} Hz and {} Hz. What is the damping ratio ζ?",
            number(lo, 4),
            number(hi, 4)
        ),
        zeta,
        format!(
            "ζ ≈ Δf/2f<sub>n</sub>, with f<sub>n</sub> ≈ ({} + {})/2 = {} Hz and Δf = {} Hz: ζ ≈ {}. (Exactly, ζ = \
             {}.)",
            number(lo, 4),
            number(hi, 4),
            number((lo + hi) / 2.0, 4),
            n3(hi - lo),
            n3(estimate),
            n3(zeta)
        ),
        "",
    )
    .tolerance(0.03)
    .setup(SdofTrial {
        mass: 1.0,
        stiffness: k,
        damping: rounded(2.0 * zeta * k.sqrt(), 3),
        drive: true,
        sweep: true,
        tab: TAB_FRF,
        ..trial()
    })
}

fn more_damping(rng: &mut dyn Draw) -> Question<SdofTrial> {
    let n = pick(rng, &[2.0, 3.0, 5.0]);
    Question::choice(
        format!(
            "An oscillator driven at its natural frequency has settled to its steady swing. Its damper is made {n} \
             times stronger. What happens to the steady amplitude?"
        ),
        0,
        format!(
            "At resonance the spring's and the mass's forces cancel, so only the damper holds the force: X = \
             F/(cω<sub>n</sub>), and {n} times the c gives 1/{n} of the swing. (Off resonance damping matters far \
             less.)"
        ),
        &[
            format!("It falls to 1/{n}"),
            format!("It falls to 1/√{n}"),
            "It stays the same".into(),
            format!("It grows {n} times"),
        ],
        &[
            "",
            "A square root comes in where the frequency depends on stiffness or mass; the amplitude at resonance is \
             inversely proportional to the damping itself.",
            "That holds well away from resonance, where the spring or the mass carries the force; at resonance they \
             cancel, and the damper alone holds it.",
            "Damping takes energy out every cycle: more of it can only lower the swing.",
        ],
    )
    .predict(SdofTrial {
        damping: 2.0 * n,
        drive: true,
        tune: true,
        tab: TAB_FRF,
        ..trial()
    })
}

fn heavier(rng: &mut dyn Draw) -> Question<SdofTrial> {
    let n = pick(rng, &[4.0, 9.0]);
    let root = n.sqrt();
    Question::choice(
        format!(
            "The mass on a spring is made {n} times heavier, the spring the same. What happens to its natural \
             frequency?"
        ),
        0,
        format!("f<sub>n</sub> = √(k/m)/2π: {n} times the mass gives 1/√{n} = 1/{root} of the frequency."),
        &[
            format!("It falls to 1/{root}"),
            format!("It falls to 1/{n}"),
            "It stays the same".into(),
            format!("It rises {root} times"),
        ],
        &[
            "",
            "The frequency goes as the square root of k/m, not as k/m itself.",
            "A pendulum's frequency doesn't depend on its mass, as gravity pulls the heavier bob harder in step; a \
             spring's force doesn't grow with the mass.",
            "The heavier mass is slower to move: the same spring swings it less often, not more.",
        ],
    )
    .predict(SdofTrial {
        mass: n,
        x0_mm: 10.0,
        tab: TAB_POLES,
        ..trial()
    })
}

fn quickest_return(_rng: &mut dyn Draw) -> Question<SdofTrial> {
    Question::choice(
        "The same mass and spring, released from the same place, once critically damped (ζ = 1) and once with \
         twice that damping (ζ = 2). Which settles back to rest sooner?"
            .into(),
        0,
        "Critical damping. More damping slows the return: ζ = 2's slow root at −0.27ω<sub>n</sub> holds it back (a \
         time constant of 0.19 s here, against critical's 0.05 s)."
            .into(),
        &strings(&["ζ = 1", "ζ = 2", "They settle together"]),
        &[
            "",
            "More damping takes energy out faster, but it also holds the mass back: past critical, the slow root \
             moves toward zero and the creep back takes longer.",
            "Their slowest roots differ: −ω<sub>n</sub> for ζ = 1 and −0.27ω<sub>n</sub> for ζ = 2.",
        ],
    )
    .predict(SdofTrial {
        damping: 40.0,
        x0_mm: 10.0,
        tab: TAB_POLES,
        ..trial()
    })
}

/// The drive's force amplitude at its frequency: F, or mₑe Ω² for the unbalance.
fn drive_force(t: &SdofTrial) -> f64 {
    match t.kind {
        DriveKind::Unbalance => t.amplitude * (TWO_PI * t.freq_hz).powi(2),
        DriveKind::Force => t.amplitude,
    }
}

/// The time to settle within 2 %; inf where the state's oscillator isn't one.
fn settling(m: f64, k: f64, c: f64) -> f64 {
    Oscillator::new(m, k, c).map_or(f64::INFINITY, |o| o.settling_time(0.02))
}

fn settle_spec(rng: &mut dyn Draw) -> Question<SdofTrial> {
    let m = pick(rng, &[1.0, 2.0, 5.0]);
    let k = pick(rng, &[100.0, 400.0, 1000.0, 2500.0]);
    let c = rounded(0.8 * 2.0 * (k * m).sqrt(), 3); // ζ = 0.8: an overshoot that lands just inside the band
    let best = settling(m, k, c);
    let most = rounded(best * pick(rng, &[1.2, 1.5]), 2);
    let goal = move |t: &SdofTrial| {
        vec![
            kept("The mass", t.mass, m, "kg"),
            kept("The spring", t.stiffness, k, "N/m"),
            at_most(
                "Time to settle within 2 %",
                settling(t.mass, t.stiffness, t.damping),
                most,
                "s",
            ),
        ]
    };
    let critical = 2.0 * (k * m).sqrt();
    let at = |damping: f64| SdofTrial {
        mass: m,
        stiffness: k,
        damping,
        x0_mm: 10.0,
        tab: TAB_POLES,
        ..trial()
    };
    Question::spec(
        format!(
            "A {} kg mass on a spring of {} N/m is a pointer that must come to rest quickly when released. Choose \
             the damper so that, released at rest from x<sub>0</sub>, it stays within 2 % of x<sub>0</sub> of its \
             rest position after {} s.",
            sig(m),
            sig(k),
            number(most, 2)
        ),
        format!(
            "Too little damping rings on; too much creeps back on its slow root. The quickest into a ±2 % band is \
             near ζ ≈ 0.8, which overshoots just inside the band: c = 2ζ√(km) = {} N·s/m settles in {} s. \
             (Critically damped, c = {} N·s/m, it takes {} s.)",
            n3(c),
            n3(best),
            n3(critical),
            n3(settling(m, k, critical))
        ),
        at(rounded(0.1 * (k * m).sqrt(), 3)),
        Box::new(goal),
        at(c),
    )
}

fn detune_spec(rng: &mut dyn Draw) -> Question<SdofTrial> {
    let m = pick(rng, &[1.0, 2.0, 5.0]);
    let k = pick(rng, &[400.0, 1000.0, 2500.0]);
    let c = rounded(2.0 * pick(rng, &[0.02, 0.05]) * (k * m).sqrt(), 3);
    let force = pick(rng, &[1.0, 2.0, 5.0]);
    let f = rounded(osc(m, k, c).natural_hz(), 3);
    let w2 = m * (TWO_PI * f).powi(2);
    let stiffer = rounded(pick(rng, &[1.5, 2.0]) * k, 3);
    let most = rounded(1.1 * 1e3 * force * osc(m, stiffer, c).receptance(&[f])[0].norm(), 2);
    let goal = move |t: &SdofTrial| {
        let x = Oscillator::new(t.mass, t.stiffness, t.damping)
            .map_or(f64::INFINITY, |o| drive_force(t) * o.receptance(&[t.freq_hz])[0].norm());
        vec![
            kept("The mass", t.mass, m, "kg"),
            kept("The damper", t.damping, c, "N·s/m"),
            Requirement {
                wanted: format!("The drive kept at {} N", sig(force)),
                now: format!("{} N", number(drive_force(t), 4)),
                met: t.kind == DriveKind::Force && (t.amplitude - force).abs() <= 0.005 * force,
                given: false,
            },
            kept("Its frequency", t.freq_hz, f, "Hz"),
            at_most("The steady amplitude", 1e3 * x, most, "mm"),
        ]
    };
    let at = |stiffness: f64| SdofTrial {
        mass: m,
        stiffness,
        damping: c,
        drive: true,
        amplitude: force,
        freq_hz: f,
        tab: TAB_FRF,
        ..trial()
    };
    let gap = force / (1e-3 * most);
    Question::spec(
        format!(
            "A {} kg mass on a spring of {} N/m, with a {} N·s/m damper, is shaken by {} N at {} Hz: right on its \
             resonance. The mass, the damper and the drive can't change. Change the spring so the steady amplitude \
             is no more than {} mm.",
            sig(m),
            sig(k),
            n3(c),
            sig(force),
            n3(f),
            number(most, 2)
        ),
        format!(
            "At resonance only the damper holds the force: X = F/(cω) = {} mm. Move the resonance away from the \
             drive: X ≈ F/|k − mω²| (the damper hardly matters off resonance), so |k − mω²| ≥ F/X = {} N/m with \
             mω² = {} N/m: k ≥ {} N/m, or k ≤ {} N/m. A spring of {} N/m does it.",
            n3(1e3 * force / (c * TWO_PI * f)),
            n3(gap),
            n3(w2),
            n3(w2 + gap),
            n3(w2 - gap),
            n3(stiffer)
        ),
        at(k),
        Box::new(goal),
        at(stiffer),
    )
}

// ------------------------------------------------------------------ the damping laws'

fn viscous_energy(rng: &mut dyn Draw) -> Question<SdofTrial> {
    let c = pick(rng, &[0.5, 1.0, 2.0, 5.0, 10.0]);
    let f = pick(rng, &[2.0, 5.0, 10.0, 20.0, 50.0]);
    let x = pick(rng, &[1.0, 2.0, 5.0, 10.0]);
    let energy = PI * c * TWO_PI * f * (1e-3 * x).powi(2);
    Question::number(
        format!(
            "A viscous damper of {} N·s/m is cycled at {} Hz through ±{} mm. How much energy does it take out per \
             cycle?",
            sig(c),
            sig(f),
            sig(x)
        ),
        1e3 * energy,
        format!(
            "W<sub>d</sub> = πcΩX² with Ω = 2π × {} = {} rad/s and X = {} m: π × {} × {} × {}² = {} mJ.",
            sig(f),
            n3(TWO_PI * f),
            n3(1e-3 * x),
            sig(c),
            n3(TWO_PI * f),
            n3(1e-3 * x),
            n3(1e3 * energy)
        ),
        "mJ",
    )
}

fn friction_from_decay(rng: &mut dyn Draw) -> Question<SdofTrial> {
    let k = pick(rng, &[200.0, 400.0, 1000.0, 2500.0]);
    let drop = pick(rng, &[0.5, 1.0, 2.0, 3.0, 4.0]);
    let friction = k * 1e-3 * drop / 4.0;
    Question::number(
        format!(
            "A mass on a spring of {} N/m rings down in a straight line, its swing falling by {} mm every cycle. \
             What friction force is it sliding against?",
            sig(k),
            sig(drop)
        ),
        friction,
        format!(
            "Each half cycle swings about the point F<sub>f</sub>/k off center on the side friction pushes to, so \
             the swing loses 2F<sub>f</sub>/k a half cycle, 4F<sub>f</sub>/k a cycle: F<sub>f</sub> = k × drop/4 = \
             {} × {}/4 = {} N.",
            sig(k),
            n3(1e-3 * drop),
            n3(friction)
        ),
        "N",
    )
    .setup(SdofTrial {
        model: Model::Coulomb,
        stiffness: k,
        x0_mm: 10.0,
        tab: TAB_LOOP,
        ..trial()
    })
}

fn friction_swings(rng: &mut dyn Draw) -> Question<SdofTrial> {
    let k = pick(rng, &[200.0, 400.0, 1000.0]);
    let friction = pick(rng, &[0.2, 0.5, 1.0, 2.0]);
    let d = 1e3 * friction / k; // mm
    let n = pick(rng, &[2.0, 3.0, 4.0, 5.0, 6.0]);
    let x0 = rounded(d * (2.0 * n + pick(rng, &[-0.6, -0.3, 0.3, 0.6])), 2);
    let (swings, _) = coulomb_stop(k, friction, 1e-3 * x0);
    Question::number(
        format!(
            "A mass on a spring of {} N/m slides against a friction force of {} N. Released from rest {} mm from \
             center, how many half cycles (swings from one turn to the next) does it make before it sticks?",
            sig(k),
            sig(friction),
            number(x0, 2)
        ),
        swings as f64,
        format!(
            "F<sub>f</sub>/k = {} mm. Each swing takes 2F<sub>f</sub>/k = {} mm off the distance from center, and \
             it sticks at the first turn within {} mm of it: {} mm takes {swings} swings.",
            n3(d),
            n3(2.0 * d),
            n3(d),
            number(x0, 2)
        ),
        "",
    )
    .tolerance(0.01)
}

fn equivalent_viscous(rng: &mut dyn Draw) -> Question<SdofTrial> {
    let friction = pick(rng, &[0.5, 1.0, 2.0, 5.0]);
    let f = pick(rng, &[2.0, 5.0, 10.0, 20.0]);
    let x = pick(rng, &[1.0, 2.0, 5.0, 10.0]);
    let w = TWO_PI * f;
    let c = 4.0 * friction / (PI * w * 1e-3 * x);
    Question::number(
        format!(
            "A friction force of {} N is cycled at {} Hz through ±{} mm. What viscous damper takes the same energy \
             per cycle?",
            sig(friction),
            sig(f),
            sig(x)
        ),
        c,
        format!(
            "Friction takes 4F<sub>f</sub>X, a viscous damper πcΩX²; equal when c<sub>eq</sub> = \
             4F<sub>f</sub>/πΩX = 4 × {}/(π × {} × {}) = {} N·s/m. Half the amplitude, twice the c<sub>eq</sub>: \
             friction is heavy damping for small motions.",
            sig(friction),
            n3(w),
            n3(1e-3 * x),
            n3(c)
        ),
        "N·s/m",
    )
}

fn zener_peak(rng: &mut dyn Draw) -> Question<SdofTrial> {
    let k0 = pick(rng, &[100.0, 200.0, 400.0, 1000.0]);
    let a = pick(rng, &[0.1, 0.25, 0.5, 1.0, 2.0, 3.0]);
    let k1 = rounded(a * k0, 3);
    let a = k1 / k0;
    let eta = a / (2.0 * (1.0 + a).sqrt());
    Question::number(
        format!(
            "A rubber mount behaves as a Zener element: {} N/m slowly (relaxed), {} N/m fast (unrelaxed). What is \
             its loss factor at its peak?",
            sig(k0),
            n3(k0 + k1)
        ),
        eta,
        format!(
            "k<sub>1</sub> = {} N/m, so a = k<sub>1</sub>/k<sub>0</sub> = {}. η(Ωτ<sub>r</sub>) = \
             aΩτ<sub>r</sub>/(1 + (1 + a)Ω²τ<sub>r</sub>²) peaks at Ωτ<sub>r</sub> = 1/√(1 + a), where η = a/(2√(1 \
             + a)) = {}. The further apart the relaxed and unrelaxed stiffnesses, the more it can damp.",
            n3(k1),
            n3(a),
            n3(eta)
        ),
        "",
    )
    .setup(SdofTrial {
        model: Model::Zener,
        x0_mm: 10.0,
        tab: TAB_LOOP,
        ..trial()
    })
}

fn frequency_doubled(_rng: &mut dyn Draw) -> Question<SdofTrial> {
    Question::choice(
        "Four dampers, viscous, hysteretic, Zener (its loss peak at f<sub>n</sub>) and friction, each take the same \
         energy per cycle at f<sub>n</sub>. Cycled through the same amplitude at 2f<sub>n</sub>, which takes the \
         most?"
            .into(),
        0,
        "Viscous: its force grows with the velocity, so it takes twice as much. Hysteretic and friction take the \
         same as before, and the Zener element, past its peak, a little less."
            .into(),
        &strings(&["Viscous", "Hysteretic", "Friction", "Zener"]),
        &[
            "",
            "Hysteretic damping takes the same energy per cycle at any frequency: its force is sized by the \
             displacement, not the velocity.",
            "Friction's force is the same at any speed, so over the same stroke it takes 4F<sub>f</sub>X a cycle at \
             any frequency.",
            "Past its loss peak at f<sub>n</sub>, the Zener element's loss falls a little; the viscous damper's \
             doubles.",
        ],
    )
    .predict(SdofTrial {
        drive: true,
        freq_hz: 6.366,
        amplitude: 12.0,
        tab: TAB_LOOP,
        ..trial()
    })
}

fn amplitude_halved(_rng: &mut dyn Draw) -> Question<SdofTrial> {
    Question::choice(
        "A friction damper is cycled through half the amplitude it was, at the same frequency. What happens to the \
         energy it takes per cycle?"
            .into(),
        0,
        "It halves: W<sub>d</sub> = 4F<sub>f</sub>X, the same force over half the stroke. A viscous or hysteretic \
         damper's (∝ X²) falls to a quarter; so friction is relatively heavier damping for small motions."
            .into(),
        &strings(&["It halves", "It falls to a quarter", "It stays the same", "It doubles"]),
        &[
            "",
            "That's a viscous or hysteretic damper, whose force grows with the motion (∝ X²). Friction's force stays \
             the same, over half the stroke.",
            "The force is the same, but it acts over half the distance: 4F<sub>f</sub>X halves with X.",
            "Less motion can't take more energy: the same friction force acts over half the stroke.",
        ],
    )
    .predict(SdofTrial {
        model: Model::Coulomb,
        friction_mm: 5.0,
        x0_mm: 5.0,
        tab: TAB_LOOP,
        ..trial()
    })
}

fn friction_resonance(_rng: &mut dyn Draw) -> Question<SdofTrial> {
    Question::choice(
        "A mass on a spring with friction (no other damping) is driven by a harmonic force at its natural \
         frequency, the force larger than 4/π times the friction. What becomes of its swing?"
            .into(),
        0,
        "It grows without bound (until something else stops it). At resonance the force puts in πFX a cycle and \
         friction takes 4F<sub>f</sub>X: both grow as X, so if F &gt; 4F<sub>f</sub>/π the input wins at every \
         amplitude."
            .into(),
        &strings(&[
            "It grows without bound",
            "It settles where friction balances the force",
            "It stays stuck",
        ]),
        &[
            "",
            "A balance needs the loss to grow faster than the input. At resonance both grow as X (πFX in, \
             4F<sub>f</sub>X out), so past 4/π times the friction no swing balances.",
            "It sticks only while the force can't beat the friction. This force is more than 4/π times it, so the \
             mass slips and the swing builds.",
        ],
    )
    .predict(SdofTrial {
        model: Model::Coulomb,
        drive: true,
        tune: true,
        amplitude: 1.0,
        tab: TAB_FRF,
        ..trial()
    })
}

fn friction_spec(rng: &mut dyn Draw) -> Question<SdofTrial> {
    let k = pick(rng, &[200.0, 400.0, 1000.0]);
    let x0 = pick(rng, &[5.0, 10.0, 20.0]);
    let swings = pick(rng, &[3.0, 4.0, 5.0]);
    // friction that stops it after `swings` half cycles with room either side
    let d = x0 / (2.0 * swings + 0.5); // mm
    let wn = k.sqrt(); // on 1 kg
    let c = rounded(4.0 * k * d / (PI * wn * x0), 3); // F_f/k = d (mm), F_f = πcω_nX/4
    let design = Matched::new(1.0, k, c / (2.0 * wn), 1e-3 * x0, 1.0).expect("the design's damping");
    let (n_d, end) = coulomb_stop(k, design.friction(), 1e-3 * x0);
    let off = rounded(1.25 * 1e3 * end.abs(), 2);
    let goal = move |t: &SdofTrial| {
        let (n, stop) = t.matched().map_or((usize::MAX, f64::INFINITY), |m| {
            coulomb_stop(t.stiffness, m.friction(), 1e-3 * t.friction_mm)
        });
        vec![
            kept("The mass", t.mass, 1.0, "kg"),
            kept("The spring", t.stiffness, k, "N/m"),
            kept("The release, X", t.friction_mm, x0, "mm"),
            at_most("Swings before it sticks", n as f64, swings, ""),
            at_most("Where it sticks, off center", 1e3 * stop.abs(), off, "mm"),
        ]
    };
    let at = |damping: f64| SdofTrial {
        model: Model::Coulomb,
        stiffness: k,
        damping,
        friction_mm: x0,
        x0_mm: x0,
        tab: TAB_LOOP,
        ..trial()
    };
    Question::spec(
        format!(
            "A 1 kg mass on a spring of {} N/m, released from {} mm, is to be stopped by friction alone (the \
             Coulomb friction law, plucked from X). It must stick within {swings} swings (half cycles), no more \
             than {} mm off center. The page sets the friction by matching it to the damper c at the amplitude X: \
             choose c.",
            sig(k),
            sig(x0),
            number(off, 2)
        ),
        format!(
            "More friction stops it sooner, but further off center (anywhere within F<sub>f</sub>/k), and too much \
             never lets it move. Each swing takes 2F<sub>f</sub>/k off, so {swings} swings need about \
             2F<sub>f</sub>/k ≈ {}/{swings} mm. F<sub>f</sub> = πcω<sub>n</sub>X/4 with ω<sub>n</sub> = {} rad/s: \
             c = {} N·s/m gives F<sub>f</sub> = {} N, {n_d} swings, stuck {} mm off center. Much more friction does \
             too: with F<sub>f</sub>/k just under X/2 it makes one swing and sticks near the center.",
            sig(x0),
            n3(wn),
            n3(c),
            n3(design.friction()),
            n3(1e3 * end.abs())
        ),
        at(rounded(0.01 * wn, 3)),
        Box::new(goal),
        at(c),
    )
}
