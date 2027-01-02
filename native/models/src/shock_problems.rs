//! Shock and earthquakes' practice problems, as `course/shock_trials.py`'s `PROBLEMS`: each question's numbers printed
//! round, its answer worked from them as printed (the shocks' first, then the earthquakes' from the retired Seismic
//! page).
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/shock_problems.json`, made from the Python's draws. A problem's title and hint are the export's
//! (`native/data/shock_page.json`).

use std::sync::OnceLock;

use crate::chain::ChainSystem;
use crate::oscillator::TWO_PI;
use crate::practice::{Draw, Problem, Question, Requirement, at_least, at_most, kept, number, pick, rounded};
use crate::random_vibration::G;
use crate::seismic::{Design, GROUND, Rule, building, combine, correlation, design_sa, modal, with_tank};
use crate::shock::{Pulse, Shape, record, sample_rate, srs};
use crate::shock_trials::{ShockState, TAB_BUILDING, TAB_DESIGN, TAB_SPECTRUM, design};
use crate::text::number as sig_with;

pub const Q: f64 = 10.0; // the row's, by custom

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<ShockState>; 24] = [
    Problem {
        key: "velocity-change",
        make: velocity_change,
    },
    Problem {
        key: "soft-asymptote",
        make: soft_asymptote,
    },
    Problem {
        key: "rattle-space",
        make: rattle_space,
    },
    Problem {
        key: "hardest-hit",
        make: hardest_hit,
    },
    Problem {
        key: "component-force",
        make: component_force,
    },
    Problem {
        key: "combine",
        make: combine_modes,
    },
    Problem {
        key: "more-q",
        make: more_q,
    },
    Problem {
        key: "square-top",
        make: square_top,
    },
    Problem {
        key: "srss-short",
        make: srss_short,
    },
    Problem {
        key: "zero-shift",
        make: zero_shift,
    },
    Problem {
        key: "test-spec",
        make: test_spec,
    },
    Problem {
        key: "design-sa",
        make: sa,
    },
    Problem { key: "eta", make: eta },
    Problem {
        key: "period",
        make: period,
    },
    Problem {
        key: "effective-mass",
        make: effective_mass,
    },
    Problem {
        key: "modal-shear",
        make: modal_shear,
    },
    Problem {
        key: "srss",
        make: srss,
    },
    Problem { key: "rho", make: rho },
    Problem {
        key: "soft-soil",
        make: soft_soil,
    },
    Problem {
        key: "stiffer",
        make: stiffer,
    },
    Problem {
        key: "tank-srss",
        make: tank_srss,
    },
    Problem {
        key: "abs",
        make: abs_rule,
    },
    Problem {
        key: "damping-spec",
        make: damping_spec,
    },
    Problem {
        key: "isolation-spec",
        make: isolation_spec,
    },
];

fn sig(x: f64, digits: usize) -> String {
    sig_with(x, digits)
}

fn n3(x: f64) -> String {
    number(x, 3)
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// A state changed by `f` (`ShockState("", "", **setup)`).
fn state(f: impl FnOnce(&mut ShockState)) -> ShockState {
    let mut s = ShockState::default();
    f(&mut s);
    s
}

/// The default chain (`UNIFORM`), changed by `f`.
fn on_uniform(f: impl FnOnce(&mut ShockState)) -> ShockState {
    let mut s = ShockState::default().with_system(&ChainSystem::uniform(4, 1.0, 400.0, 2.0).expect("the chain"));
    f(&mut s);
    s
}

/// A pulse's area over A τ (`AREA`).
fn area(shape: Shape) -> f64 {
    match shape {
        Shape::HalfSine => 2.0 / std::f64::consts::PI,
        Shape::Square => 1.0,
        _ => 0.5,
    }
}

/// The maximax (g) of the pulse's SRS at f, at Q.
fn peak_srs(pulse: &Pulse, f: &[f64], q: f64) -> Vec<f64> {
    let top = f.iter().fold(f64::NEG_INFINITY, |a, v| a.max(*v));
    let rec = record(pulse, sample_rate(pulse, top), None).expect("a classical pulse");
    srs(&rec, f, 1.0 / (2.0 * q))
        .expect("its spectrum")
        .maximax()
        .iter()
        .map(|v| v / G)
        .collect()
}

/// (f T, SRS over the pulse's peak) where a half-sine's spectrum peaks, at Q = 10.
fn half_sine_peak() -> (f64, f64) {
    static PEAK: OnceLock<(f64, f64)> = OnceLock::new();
    *PEAK.get_or_init(|| {
        let x: Vec<f64> = (0..101).map(|i| 0.6 + 0.5 * i as f64 / 100.0).collect();
        let pulse = Pulse {
            shape: Shape::HalfSine,
            peak: 1.0,
            duration: 1.0,
            ..Pulse::default()
        };
        let s = peak_srs(&pulse, &x, Q);
        let mut i = 0;
        for (j, v) in s.iter().enumerate() {
            if *v > s[i] {
                i = j;
            }
        }
        (x[i], s[i])
    })
}

/// Python's `round(x, 2)`: to two places, the decimal that's nearest the binary value.
fn round2(x: f64) -> f64 {
    format!("{x:.2}").parse().expect("a number")
}

fn half_sine(peak: f64, ms: f64) -> Pulse {
    Pulse {
        shape: Shape::HalfSine,
        peak,
        duration: ms / 1000.0,
        ..Pulse::default()
    }
}

fn velocity_change(rng: &mut dyn Draw) -> Question<ShockState> {
    let shape = [Shape::HalfSine, Shape::Haversine, Shape::TerminalPeak, Shape::Square][rng.below(4)];
    let a = pick(rng, &[10.0, 20.0, 50.0, 100.0]);
    let t = pick(rng, &[5.0, 6.0, 11.0, 20.0]);
    let dv = area(shape) * a * G * t / 1000.0;
    let how = match shape {
        Shape::HalfSine => "2Aτ/π",
        Shape::Square => "Aτ",
        _ => "Aτ/2",
    };
    Question::number(
        format!(
            "A {} pulse, {} g for {} ms. What velocity change does it give the base?",
            shape.name().to_lowercase(),
            sig(a, 6),
            sig(t, 6)
        ),
        dv,
        format!(
            "Δv is the pulse's area, {how}: A = {} × 9.807 = {} m/s², τ = {} s, so Δv = {} m/s.",
            sig(a, 6),
            n3(a * G),
            sig(t / 1000.0, 6),
            n3(dv)
        ),
        "m/s",
    )
    .setup(state(|s| {
        s.shape = shape;
        s.peak = a;
        s.duration = Some(t);
    }))
}

fn soft_asymptote(rng: &mut dyn Draw) -> Question<ShockState> {
    let a = pick(rng, &[10.0, 20.0, 50.0]);
    let t = pick(rng, &[5.0, 10.0, 20.0]);
    let f = pick(rng, &[0.25, 0.5, 1.0]) * 10.0 / t;
    let dv = 2.0 * a * G * t / 1000.0 / std::f64::consts::PI;
    let peak = TWO_PI * f * dv / G;
    let page = peak_srs(&half_sine(a, t), &[f], Q)[0];
    Question::number(
        format!(
            "A {} g, {} ms half-sine. What peak acceleration does a soft oscillator at {} Hz see, by the spectrum's \
             low-frequency asymptote?",
            sig(a, 6),
            sig(t, 6),
            n3(f)
        ),
        peak,
        format!(
            "fτ = {} ≪ 1: it takes the pulse as an impulse, Δv = 2Aτ/π = {} m/s, and rings at ω Δv = 2π × {} × {} = {} \
             m/s², {} g. (The page, at Q = 10, reads {} g: the damping takes e<sup>−ζπ/2</sup> off before the first \
             peak.)",
            n3(f * t / 1000.0),
            n3(dv),
            n3(f),
            n3(dv),
            n3(peak * G),
            n3(peak),
            n3(page)
        ),
        "g",
    )
    .setup(state(|s| {
        s.peak = a;
        s.duration = Some(t);
    }))
}

fn rattle_space(rng: &mut dyn Draw) -> Question<ShockState> {
    let a = pick(rng, &[10.0, 20.0]);
    let t = pick(rng, &[5.0, 10.0, 20.0]);
    let f = pick(rng, &[1.0, 2.0]) * 10.0 / t;
    let dv = 2.0 * a * G * t / 1000.0 / std::f64::consts::PI;
    let z = dv / (TWO_PI * f);
    Question::number(
        format!(
            "A soft mount at {} Hz on a base given a {} g, {} ms half-sine. About how far does its spring stretch?",
            n3(f),
            sig(a, 6),
            sig(t, 6)
        ),
        1000.0 * z,
        format!(
            "The mount stays put while the base moves off at Δv = 2Aτ/π = {} m/s, then rings at that speed: |z| = Δv/ω \
             = {}/(2π × {}) = {} mm, the rattle space it needs (the tripartite plot's flat left end; at Q = 10 the \
             damping takes a few percent off its first swing).",
            n3(dv),
            n3(dv),
            n3(f),
            n3(1000.0 * z)
        ),
        "mm",
    )
    .setup(state(|s| {
        s.peak = a;
        s.duration = Some(t);
        s.tab = TAB_SPECTRUM;
    }))
}

fn hardest_hit(rng: &mut dyn Draw) -> Question<ShockState> {
    let t = pick(rng, &[2.0, 5.0, 6.0, 11.0, 20.0]);
    let (x, _) = half_sine_peak();
    Question::number(
        format!(
            "A {} ms half-sine, Q = 10. A component of which natural frequency does it hit hardest?",
            sig(t, 6)
        ),
        1000.0 * x / t,
        format!(
            "A half-sine's spectrum peaks at fτ ≈ {}, an oscillator whose period is a little longer than the pulse: f = \
             {}/{} s = {} Hz.",
            n3(x),
            n3(x),
            sig(t / 1000.0, 6),
            n3(1000.0 * x / t)
        ),
        "Hz",
    )
    .tolerance(0.05)
    .setup(state(|s| s.duration = Some(t)))
}

fn component_force(rng: &mut dyn Draw) -> Question<ShockState> {
    let m = pick(rng, &[0.2, 0.5, 2.0, 5.0]);
    let s = pick(rng, &[15.0, 30.0, 80.0, 150.0]);
    let f = m * s * G;
    Question::number(
        format!(
            "A {} kg component's natural frequency is where a shock's SRS reads {} g. What peak force does its mount \
             carry?",
            sig(m, 6),
            sig(s, 6)
        ),
        f,
        format!(
            "The SRS is the mass's peak absolute acceleration, and the mount's spring and damper push it there: F = m × \
             SRS = {} × {} × 9.807 = {} N.",
            sig(m, 6),
            sig(s, 6),
            n3(f)
        ),
        "N",
    )
}

fn combine_modes(rng: &mut dyn Draw) -> Question<ShockState> {
    let a = pick(rng, &[3.0, 4.0, 5.0, 6.0]);
    let b = pick(rng, &[1.5, 2.0, 2.5]);
    let c = pick(rng, &[0.5, 1.0]);
    let rule = [Rule::Abs, Rule::Srss, Rule::Nrl][rng.below(3)];
    let (value, how) = match rule {
        Rule::Abs => (
            a + b + c,
            format!("ABS adds them: {} + {} + {}", sig(a, 6), sig(b, 6), sig(c, 6)),
        ),
        Rule::Srss => (
            (a * a + b * b + c * c).sqrt(),
            format!("SRSS is √({}² + {}² + {}²)", sig(a, 6), sig(b, 6), sig(c, 6)),
        ),
        _ => (
            a + (b * b + c * c).sqrt(),
            format!(
                "NRL is the largest plus the root of the others' squares: {} + √({}² + {}²)",
                sig(a, 6),
                sig(b, 6),
                sig(c, 6)
            ),
        ),
    };
    Question::number(
        format!(
            "Three modes' peak terms at a mass, φΓ times the SRS at each mode: {}, {} and {} g. What peak does the {} \
             rule give?",
            sig(a, 6),
            sig(b, 6),
            sig(c, 6),
            rule.name()
        ),
        value,
        format!("{how} = {} g.", n3(value)),
        "g",
    )
    .setup(on_uniform(|s| s.tab = TAB_BUILDING))
}

fn more_q(_rng: &mut dyn Draw) -> Question<ShockState> {
    Question::choice(
        "A half-sine's spectrum at Q = 10 peaks at 1.65 × the pulse's peak. What does it peak at with twice the \
         damping, Q = 5?"
            .into(),
        0,
        "A little less, 1.56 ×: the shock is over before the damping has acted much on the primary peak, either way. \
         A steady sine's resonance would halve."
            .into(),
        &strings(&["A little less", "About half as much", "About 1/√2 as much", "More"]),
        &[
            "",
            "That's a steady sine's resonance, Q itself, which builds over many cycles. A shock is over before the \
             damping has acted much on the first peak.",
            "Damping hardly touches the first swing a shock sets off, whatever the Q: the peak moves only 1.65 to 1.56.",
            "More damping can't raise the peak; it lowers it a little, as the shock is over before damping acts.",
        ],
    )
    .predict(state(|s| s.q = 5.0))
}

fn square_top(_rng: &mut dyn Draw) -> Question<ShockState> {
    Question::choice(
        "A square pulse, a step up and a step down. At the top of its spectrum (stiff oscillators), how high is the SRS \
         against the pulse's peak?"
            .into(),
        0,
        "Nearly twice it, 1.85 × at Q = 10: a stiff oscillator overshoots a step, to 2 × undamped. A half-sine's top \
         falls to 1 ×."
            .into(),
        &strings(&["Nearly twice it", "About the same", "Far below it"]),
        &[
            "",
            "That's a half-sine's top, whose rise is gradual. A square pulse is a step, and a stiff oscillator \
             overshoots a step to twice.",
            "A stiff oscillator follows a pulse closely and overshoots a sudden step, to nearly twice; only a soft one \
             stays below the pulse.",
        ],
    )
    .predict(state(|s| {
        s.shape = Shape::Square;
        s.duration = Some(11.0);
    }))
}

fn srss_short(_rng: &mut dyn Draw) -> Question<ShockState> {
    Question::choice(
        "The default chain on a base given a 10 g, 100 ms half-sine, its modes' peaks from the SRS combined by SRSS. \
         Against the exact peak acceleration at the last mass, the SRSS comes out…"
            .into(),
        0,
        "…short: 6.62 g against 9.14 g exactly, −28 %. At the last mass modes 1 and 2 count about alike, and the \
         shock sets them off together, so their peaks add nearly in step; the SRSS assumes unrelated times. (The base \
         shear, nearly all mode 1, comes out the other way: which modes rule a response, and whether they peak \
         together there, decides.) ABS gives 11.0 g, NRL 9.27 g."
            .into(),
        &strings(&["Short", "About right", "Over"]),
        &[
            "",
            "SRSS assumes the modes peak at unrelated times. At the last mass modes 1 and 2 count about alike, and \
             the shock sets them off together, so they peak nearly in step and it comes out short.",
            "That's ABS, which adds the peaks (11.0 g). SRSS, assuming unrelated times, falls short of a shock's peaks \
             in step.",
        ],
    )
    .predict(on_uniform(|s| {
        s.duration = Some(100.0);
        s.tab = TAB_BUILDING;
    }))
}

fn zero_shift(_rng: &mut dyn Draw) -> Question<ShockState> {
    Question::choice(
        "A pyrotechnic transient's record gets a 1 % offset, an accelerometer's zero shift. What happens to its \
         spectrum's low end?"
            .into(),
        0,
        "It rises, about ten times at 0.2 Hz: integrated over the record the offset is a velocity change the shock \
         didn't have, and the soft oscillators ring with it (the 2π f Δv line)."
            .into(),
        &strings(&["It rises a lot", "It hardly changes", "It falls"]),
        &[
            "",
            "Integrated over the record the offset is a velocity change the shock didn't have, and the soft oscillators \
             ring with it.",
            "An offset adds a false velocity change, which can only add response at the low end.",
        ],
    )
}

fn test_spec(rng: &mut dyn Draw) -> Question<ShockState> {
    let fc = pick(rng, &[50.0, 100.0, 200.0, 500.0]);
    let a = pick(rng, &[20.0, 50.0, 100.0]);
    let (x, top) = half_sine_peak();
    let t = round2(1000.0 * x / fc); // ms, as the box holds it
    let reach = peak_srs(&half_sine(a, t), &[fc], Q)[0];
    let lowest = rounded(0.95 * reach, 2);
    let highest = rounded(1.25 * a, 2);
    let dv = area(Shape::HalfSine) * a * G * t / 1000.0;
    let most_dv = rounded(1.1 * dv, 2);
    let goal = Box::new(move |s: &ShockState| -> Vec<Requirement> {
        let pulse = Pulse {
            shape: s.shape,
            peak: s.peak,
            duration: 1e-3 * s.ms(),
            ..Pulse::default()
        };
        let rec = record(&pulse, sample_rate(&pulse, fc), None).expect("a classical pulse");
        let at = srs(&rec, &[fc], 1.0 / (2.0 * s.q)).expect("its spectrum").maximax()[0] / G;
        vec![
            Requirement {
                wanted: "A half-sine".into(),
                now: s.shape.name().into(),
                met: s.shape == Shape::HalfSine,
                given: false,
            },
            kept("Q", s.q, Q, ""),
            at_least(&format!("The SRS at {} Hz", n3(fc)), at, lowest, "g"),
            at_most("The peak", s.peak, highest, "g"),
            at_most("The velocity change", rec.velocity_change(), most_dv, "m/s"),
        ]
    });
    Question::spec(
        format!(
            "A shock test on a half-sine machine must put {} g or more (SRS, Q = 10) into a component at {} Hz. The \
             machine gives at most {} g and a velocity change of at most {} m/s. Choose the pulse's peak and duration.",
            number(lowest, 2),
            sig(fc, 6),
            number(highest, 2),
            number(most_dv, 2)
        ),
        format!(
            "The spectrum is A times a curve in fτ, highest ({} ×) at fτ ≈ {}: τ = {}/{} Hz = {} ms. Then A = {} g \
             gives {} g at {} Hz, with Δv = 2Aτ/π = {} m/s. A shorter pulse at the peak limit does too, its Δv lower; a \
             longer one soon runs out of velocity change.",
            n3(top),
            n3(x),
            n3(x),
            sig(fc, 6),
            sig(t, 6),
            sig(a, 6),
            n3(reach),
            sig(fc, 6),
            n3(dv)
        ),
        state(|s| {
            s.peak = a;
            s.duration = Some(round2(10.0 * t));
        }),
        goal,
        state(|s| {
            s.peak = a;
            s.duration = Some(t);
        }),
    )
}

// ------------------------------------------------------------------ earthquakes' problems
/// A setup (`_quake`): an earthquake under a uniform shear building of n stories (m kg floors, k N/m stories), on
/// the Design tab, changed by `f`.
fn quake(n: usize, m: f64, k: f64, f: impl FnOnce(&mut ShockState)) -> ShockState {
    let mut s = ShockState {
        quake: true,
        tab: TAB_DESIGN,
        ..ShockState::default()
    }
    .with_system(&building(n, m, k, 0.05).expect("the building"));
    f(&mut s);
    s
}

fn five(f: impl FnOnce(&mut ShockState)) -> ShockState {
    quake(5, 1e4, 5e6, f)
}

fn system(t: &ShockState) -> ChainSystem {
    t.chain().expect("a practice state has its building")
}

fn base_shear(t: &ShockState, rule: Rule) -> f64 {
    let d = design(t);
    let m = modal(&system(t), &d).expect("the modes");
    let rho = correlation(&m.f, &vec![d.zeta; m.f.len()]);
    combine(&m.shear, rule, Some(&rho)).expect("the rule")[0]
}

fn ground_name(i: usize) -> &'static str {
    GROUND[i].0
}

fn sa(rng: &mut dyn Draw) -> Question<ShockState> {
    let ground = pick(rng, &[0.0, 1.0, 2.0, 3.0, 4.0]) as usize;
    let pga = pick(rng, &[0.1, 0.2, 0.3, 0.4]);
    let t = pick(rng, &[0.1, 0.3, 0.6, 1.0, 1.5, 2.5]);
    let d = Design {
        pga_g: pga,
        ground,
        zeta: 0.05,
    };
    let [s, tb, tc, td] = d.corners();
    let value = design_sa(&d, t) / G;
    let branch = if t < tb {
        "below T<sub>B</sub>: a<sub>g</sub>S[1 + T/T<sub>B</sub>(2.5η − 1)]"
    } else if t <= tc {
        "on the plateau: 2.5η a<sub>g</sub>S"
    } else if t <= td {
        "between T<sub>C</sub> and T<sub>D</sub>: 2.5η a<sub>g</sub>S T<sub>C</sub>/T"
    } else {
        "past T<sub>D</sub>: 2.5η a<sub>g</sub>S T<sub>C</sub>T<sub>D</sub>/T²"
    };
    Question::number(
        format!(
            "A design spectrum for a<sub>g</sub> = {} g on ground type {}: S = {}, T<sub>B</sub> = {} s, T<sub>C</sub> = \
             {} s, T<sub>D</sub> = {} s, ζ = 5 % (η = 1). What is S<sub>a</sub> at T = {} s?",
            sig(pga, 6),
            ground_name(ground),
            sig(s, 6),
            sig(tb, 6),
            sig(tc, 6),
            sig(td, 6),
            sig(t, 6)
        ),
        value,
        format!("{} s is {branch} = {} g.", sig(t, 6), n3(value)),
        "g",
    )
    .setup(five(|s| {
        s.pga = pga;
        s.ground = ground;
    }))
}

fn eta(rng: &mut dyn Draw) -> Question<ShockState> {
    let zeta = pick(rng, &[2.0, 3.0, 8.0, 10.0, 15.0, 20.0]);
    let eta = Design {
        zeta: zeta / 100.0,
        ..Design::default()
    }
    .eta();
    let tail = if eta > 1.0 {
        ": the spectrum rises.".to_string()
    } else {
        format!(": every peak {} % lower.", n3(100.0 * (1.0 - eta)))
    };
    Question::number(
        format!(
            "Dampers bring every mode of a building to ζ = {} %. By what factor η does that scale its design spectrum, \
             against 5 %?",
            sig(zeta, 6)
        ),
        eta,
        format!("η = √(10/(5 + ζ%)) = √(10/{}) = {}{tail}", sig(5.0 + zeta, 6), n3(eta)),
        "",
    )
    .setup(five(|s| s.zeta_design = zeta))
}

fn period(rng: &mut dyn Draw) -> Question<ShockState> {
    let n = pick(rng, &[3.0, 4.0, 5.0, 6.0, 8.0]) as usize;
    let m = pick(rng, &[5.0, 10.0, 20.0]);
    let k = pick(rng, &[2.0, 5.0, 10.0, 20.0]);
    let b = building(n, 1000.0 * m, 1e6 * k, 0.05).expect("the building");
    let t = modal(&b, &Design::default()).expect("its modes").period[0];
    let w = 2.0 * (k * 1e6 / (m * 1000.0)).sqrt() * (std::f64::consts::PI / (2 * (2 * n + 1)) as f64).sin();
    Question::number(
        format!(
            "A uniform shear building of {n} stories: {} t floors on {} MN/m stories. What is its first mode's period?",
            sig(m, 6),
            sig(k, 6)
        ),
        t,
        format!(
            "A uniform chain fixed at the ground and free at the top has ω<sub>r</sub> = 2√(k/m) sin((2r − 1)π/(2(2n + \
             1))): ω₁ = 2 × √({}) × sin(π/{}) = {} rad/s, so T₁ = 2π/ω₁ = {} s.",
            n3(k * 1e6 / (m * 1000.0)),
            2 * (2 * n + 1),
            n3(w),
            n3(t)
        ),
        "s",
    )
    .setup(quake(n, 1000.0 * m, 1e6 * k, |_| {}))
}

fn effective_mass(rng: &mut dyn Draw) -> Question<ShockState> {
    let m1 = pick(rng, &[10.0, 15.0, 20.0]);
    let m2 = pick(rng, &[5.0, 10.0, 15.0]);
    let a = pick(rng, &[1.3, 1.5, 1.8, 2.0]);
    let (num, den) = (m1 + m2 * a, m1 + m2 * a * a);
    let meff = num * num / den;
    Question::number(
        format!(
            "A two-story building, {} t on the first floor and {} t on the second, has a mode shaped (1, {}). What is \
             that mode's effective mass?",
            sig(m1, 6),
            sig(m2, 6),
            sig(a, 6)
        ),
        meff,
        format!(
            "M<sub>eff</sub> = (φᵀM1)²/φᵀMφ = ({} + {} × {})²/({} + {} × {}²) = {}²/{} = {} t, {} % of the {} t.",
            sig(m1, 6),
            sig(m2, 6),
            sig(a, 6),
            sig(m1, 6),
            sig(m2, 6),
            sig(a, 6),
            n3(num),
            n3(den),
            n3(meff),
            n3(100.0 * meff / (m1 + m2)),
            sig(m1 + m2, 6)
        ),
        "t",
    )
}

fn modal_shear(rng: &mut dyn Draw) -> Question<ShockState> {
    let meff = pick(rng, &[30.0, 44.0, 60.0, 85.0, 120.0]);
    let sa = pick(rng, &[0.2, 0.35, 0.5, 0.8]);
    let v = meff * sa * G;
    Question::number(
        format!(
            "A mode with {} t of effective mass sits at S<sub>a</sub> = {} g on the design spectrum. What base shear \
             does it give?",
            sig(meff, 6),
            sig(sa, 6)
        ),
        v,
        format!(
            "V = M<sub>eff</sub>S<sub>a</sub> = {} t × {} × 9.81 m/s² = {} kN.",
            sig(meff, 6),
            sig(sa, 6),
            n3(v)
        ),
        "kN",
    )
}

fn srss(rng: &mut dyn Draw) -> Question<ShockState> {
    let v = [
        pick(rng, &[150.0, 200.0, 250.0]),
        pick(rng, &[40.0, 60.0, 80.0]),
        pick(rng, &[10.0, 20.0, 30.0]),
    ];
    let value = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    Question::number(
        format!(
            "Three well-separated modes give base shears of {}, {} and {} kN. What base shear does SRSS combine them \
             into?",
            sig(v[0], 6),
            sig(v[1], 6),
            sig(v[2], 6)
        ),
        value,
        format!(
            "√({}² + {}² + {}²) = {} kN (ABS would say {} kN; CQC, with the modes this far apart, about the same as \
             SRSS).",
            sig(v[0], 6),
            sig(v[1], 6),
            sig(v[2], 6),
            n3(value),
            sig(v.iter().sum(), 6)
        ),
        "kN",
    )
}

fn rho(rng: &mut dyn Draw) -> Question<ShockState> {
    let ratio = pick(rng, &[1.05, 1.1, 1.2, 1.5, 3.0]);
    let zeta = pick(rng, &[0.02, 0.05, 0.1]);
    let r = correlation(&[1.0, ratio], &[zeta, zeta])[0][1];
    let tail = if r < 0.1 {
        ": well apart, SRSS will do."
    } else {
        ": correlated, so CQC's cross term matters."
    };
    Question::number(
        format!(
            "Two modes, ζ = {} % each, their frequencies {} times apart. What is Der Kiureghian's correlation ρ between \
             them?",
            sig(100.0 * zeta, 6),
            sig(ratio, 6)
        ),
        r,
        format!(
            "ρ = 8ζ²(1 + r)r<sup>3/2</sup> / ((1 − r²)² + 4ζ²r(1 + r)²) with r = {}: {}{tail}",
            sig(ratio, 6),
            n3(r)
        ),
        "",
    )
    .tolerance(0.02)
}

fn soft_soil(_rng: &mut dyn Draw) -> Question<ShockState> {
    Question::choice(
        "A five-story building four times as stiff as the trial's (T₁ = 0.49 s) is moved from ground type C to D, the \
         same a<sub>g</sub>. What does its base shear do?"
            .into(),
        0,
        "It rises a little, 374 to 439 kN, as S does (1.15 to 1.35): T₁ = 0.49 s is on the plateau on both grounds (it \
         ends at T<sub>C</sub> = 0.6 s on C, 0.8 s on D), so only the soil factor changes. It's a building past \
         T<sub>C</sub> that the plateau's longer reach catches."
            .into(),
        &strings(&[
            "It rises a little, as S does",
            "It rises by more than half",
            "It stays the same",
            "It falls",
        ]),
        &[
            "",
            "That needs mode 1 past the plateau, where D's longer one reaches it. At 0.49 s this one is on the plateau \
             on both grounds, so only S changes.",
            "Softer ground amplifies the shaking: S rises from 1.15 to 1.35, and the whole spectrum with it.",
            "Softer ground amplifies the shaking (S from 1.15 to 1.35): the shear rises.",
        ],
    )
    .predict(quake(5, 1e4, 2e7, |s| s.ground = 3))
}

fn stiffer(_rng: &mut dyn Draw) -> Question<ShockState> {
    Question::choice(
        "Every story of the five-story building (T₁ = 0.99 s, past T<sub>C</sub> = 0.6 s on ground C) is made twice as \
         stiff. What does its base shear do?"
            .into(),
        0,
        "It rises, 229 to 322 kN: T₁ falls by √2 to 0.70 s, still on the 1/T branch, so S<sub>a</sub> rises by √2. A \
         stiffer building attracts more force (its drifts still fall)."
            .into(),
        &strings(&["It rises", "It falls", "It stays the same"]),
        &[
            "",
            "The drifts fall, but the force rises: T₁ moves left on the 1/T branch, where S<sub>a</sub> grows as 1/T.",
            "On the 1/T branch S<sub>a</sub> grows as the period falls: twice the stiffness is 1/√2 of T₁ and √2 of \
             the force.",
        ],
    )
    .predict(quake(5, 1e4, 1e7, |_| {}))
}

fn tank_srss(_rng: &mut dyn Draw) -> Question<ShockState> {
    let tank = with_tank(&building(5, 1e4, 5e6, 0.05).expect("the building"), 0.01).expect("the tank");
    Question::choice(
        "A tank on the roof, tuned to mode 1, splits it into two close modes (0.96 and 1.06 Hz). Against CQC, what \
         does SRSS give for the base shear?"
            .into(),
        0,
        "Less, 165 kN against CQC's 200, which is near the records' mean: SRSS treats the two modes as independent, \
         but with ρ = 0.50 they move together much of the time, and CQC keeps the cross term."
            .into(),
        &strings(&["Less", "About the same", "More"]),
        &[
            "",
            "Two close modes (ρ = 0.50) move together much of the time; SRSS drops their cross term, which CQC keeps.",
            "SRSS leaves out the positive cross term of two close modes in step, so it comes out under CQC, not over.",
        ],
    )
    .predict(
        ShockState {
            quake: true,
            tab: TAB_BUILDING,
            rule: Rule::Srss,
            ..ShockState::default()
        }
        .with_system(&tank),
    )
}

fn abs_rule(_rng: &mut dyn Draw) -> Question<ShockState> {
    Question::choice(
        "Combining the five-story building's modes by ABS (adding their peaks), against the mean of the records. What \
         does ABS give?"
            .into(),
        0,
        "Too much, 277 kN against the records' 235: ABS assumes every mode peaks at the same moment, and modes this far \
         apart (ρ₁₂ = 0.007) don't."
            .into(),
        &strings(&["Too much", "About the records' mean", "Too little"]),
        &[
            "",
            "ABS assumes every mode peaks at the same moment; modes this far apart (ρ₁₂ = 0.007) don't, so it \
             overestimates.",
            "Adding every mode's peak is the most they could give together, never less than what they do.",
        ],
    )
    .predict(five(|s| {
        s.rule = Rule::Abs;
        s.tab = TAB_BUILDING;
    }))
}

/// NumPy's `allclose`: |a − b| ≤ 1e-8 + 1e-5 |b| everywhere.
fn allclose(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-8 + 1e-5 * y.abs())
}

fn damping_spec(rng: &mut dyn Draw) -> Question<ShockState> {
    let n = pick(rng, &[4.0, 5.0, 6.0]) as usize;
    let ground = pick(rng, &[1.0, 2.0, 3.0]) as usize;
    let pga = pick(rng, &[0.2, 0.3, 0.4]);
    let zd = pick(rng, &[10.0, 12.0, 15.0, 20.0]); // %, the design
    let at = move |zeta: f64| {
        quake(n, 1e4, 5e6, |s| {
            s.pga = pga;
            s.ground = ground;
            s.zeta_design = zeta;
        })
    };
    let start = at(5.0);
    let designed = at(zd);
    let limit = rounded(1.04 * base_shear(&designed, Rule::Cqc) / 1000.0, 3); // kN
    let most = (1.3 * zd).round_ties_even();
    let given = system(&start);
    let goal = Box::new(move |t: &ShockState| -> Vec<Requirement> {
        let s = system(t);
        let same =
            s.n() == given.n() && allclose(s.masses(), given.masses()) && allclose(s.stiffness(), given.stiffness());
        vec![
            Requirement {
                wanted: format!("The {n}-story building as given"),
                now: format!("{} floors", s.n()),
                met: same,
                given: false,
            },
            kept("a<sub>g</sub>", t.pga, pga, "g"),
            Requirement {
                wanted: "Ground type".into(),
                now: ground_name(t.ground.min(GROUND.len() - 1)).into(),
                met: t.ground == ground,
                given: false,
            },
            at_most("Damping ζ", t.zeta_design, most, "%"),
            at_most("Base shear", base_shear(t, Rule::Cqc) / 1000.0, limit, "kN"),
        ]
    });
    let (mut lo, mut hi) = (5.0, zd);
    for _ in 0..30 {
        let mid = 0.5 * (lo + hi);
        if base_shear(&at(mid), Rule::Cqc) / 1000.0 > limit {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let start_shear = base_shear(&start, Rule::Cqc);
    Question::spec(
        format!(
            "The uniform {n}-story building (10 t floors, 5 MN/m stories) on ground type {}, a<sub>g</sub> = {} g. \
             Dampers can raise every mode's ζ, to {} % at most. Choose ζ so that the base shear, combined by CQC, is {} \
             kN or less.",
            ground_name(ground),
            sig(pga, 6),
            sig(most, 6),
            n3(limit)
        ),
        format!(
            "Every peak scales with η = √(10/(5 + ζ%)), down to 0.55: at 5 % the base shear is {} kN, so η must come \
             down to {}, ζ ≥ about {} % (ζ = {} % gives {} kN).",
            n3(start_shear / 1000.0),
            n3(limit * 1000.0 / start_shear),
            n3(hi),
            sig(zd, 6),
            n3(base_shear(&designed, Rule::Cqc) / 1000.0)
        ),
        start,
        goal,
        designed,
    )
}

/// The shear in the story above the bearings and the bearings' own displacement, by CQC (N, m).
fn isolated(t: &ShockState) -> (f64, f64) {
    let d = design(t);
    let m = modal(&system(t), &d).expect("the modes");
    let rho = correlation(&m.f, &vec![d.zeta; m.f.len()]);
    (
        combine(&m.shear, Rule::Cqc, Some(&rho)).expect("CQC")[1],
        combine(&m.displacement, Rule::Cqc, Some(&rho)).expect("CQC")[0],
    )
}

fn isolation_spec(rng: &mut dyn Draw) -> Question<ShockState> {
    let n = pick(rng, &[4.0, 5.0, 6.0]) as usize;
    let ground = pick(rng, &[1.0, 2.0]) as usize;
    let pga = pick(rng, &[0.2, 0.3, 0.4]);
    let period = pick(rng, &[2.0, 2.5, 3.0]); // s, the design's
    let masses = vec![1e4; n + 1]; // the floors on a slab of the same mass
    let total: f64 = masses.iter().sum();
    let kb = rounded(total * (TWO_PI / period).powi(2), 3);
    let common = |springs: Vec<f64>| ShockState {
        quake: true,
        pga,
        ground,
        zeta_design: 15.0,
        tab: TAB_BUILDING,
        masses: masses.clone(),
        springs,
        dampers: vec![0.0; n + 1],
        ..ShockState::default()
    };
    let start = common(vec![5e6; n + 1]); // the slab fixed to the ground as a story
    let design_state = common([kb].into_iter().chain(vec![5e6; n]).collect());
    let (shear, drift) = isolated(&design_state);
    let shear_limit = rounded(1.15 * shear / 1000.0, 3); // kN
    let move_limit = rounded(1.05 * drift * 1000.0, 3); // mm
    let kept_masses = masses.clone();
    let goal = Box::new(move |t: &ShockState| -> Vec<Requirement> {
        let s = system(t);
        let same = s.n() == n + 1 && allclose(s.masses(), &kept_masses) && allclose(&s.stiffness()[1..], &vec![5e6; n]);
        let (above, moved) = isolated(t);
        vec![
            Requirement {
                wanted: format!("The {n} stories on their slab as given"),
                now: format!("{} masses", s.n()),
                met: same,
                given: false,
            },
            kept("a<sub>g</sub>", t.pga, pga, "g"),
            Requirement {
                wanted: "Ground type".into(),
                now: ground_name(t.ground.min(GROUND.len() - 1)).into(),
                met: t.ground == ground,
                given: false,
            },
            kept("Damping ζ", t.zeta_design, 15.0, "%"),
            at_most("Shear above the bearings", above / 1000.0, shear_limit, "kN"),
            at_most("The bearings' displacement", moved * 1000.0, move_limit, "mm"),
        ]
    });
    Question::spec(
        format!(
            "The uniform {n}-story building (10 t floors, 5 MN/m stories) stands on a 10 t slab, on ground type {}, \
             a<sub>g</sub> = {} g, ζ = 15 %. Choose the bearings under the slab (story 1's k<sub>1</sub>) so that the \
             story above them carries {} kN or less, by CQC, while the bearings move {} mm or less.",
            ground_name(ground),
            sig(pga, 6),
            n3(shear_limit),
            n3(move_limit)
        ),
        format!(
            "The whole {} t moves on the bearings at T<sub>b</sub> = 2π√(Σm/k<sub>1</sub>). A longer period lowers the \
             shear (S<sub>a</sub> falls), but the bearings move more, up to the spectrum's T<sub>D</sub>: a period of \
             about {} s, k<sub>1</sub> ≈ {} N/m, meets both.",
            n3(total / 1000.0),
            sig(period, 6),
            n3(kb)
        ),
        start,
        goal,
        design_state,
    )
}
