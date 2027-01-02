//! The Quarter-car's practice problems, as `course/quarter_car_trials.py`'s `PROBLEMS`: each question's numbers
//! printed round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/quarter_car_problems.json`, made from the Python's draws. A problem's title and hint are the export's
//! (`native/data/quarter_car_page.json`).

use crate::numeric::erfc;
use crate::practice::{Draw, Problem, Question, Requirement, at_most, kept, number, pick};
use crate::quarter_car::{CLASS_NAMES, Car, Road, TWO_PI, class_gd0, response};
use crate::quarter_car_trials::{CarState, TAB_HALF, TAB_PSD, TAB_TRADE, car, road};
use crate::text::number as sig_with;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<CarState>; 12] = [
    Problem {
        key: "road-psd",
        make: road_psd,
    },
    Problem {
        key: "rougher-faster",
        make: rougher_faster,
    },
    Problem {
        key: "bounce",
        make: bounce,
    },
    Problem {
        key: "wheel-hop",
        make: wheel_hop,
    },
    Problem {
        key: "body-zeta",
        make: body_zeta,
    },
    Problem { key: "sag", make: sag },
    Problem {
        key: "lift",
        make: lift,
    },
    Problem {
        key: "soft-damper",
        make: hard_damper,
    },
    Problem {
        key: "heavy-wheel",
        make: heavy_wheel,
    },
    Problem {
        key: "faster",
        make: faster,
    },
    Problem {
        key: "pitch-only",
        make: pitch_only,
    },
    Problem {
        key: "damper-spec",
        make: damper_spec,
    },
];

fn sig(x: f64) -> String {
    sig_with(x, 6)
}

fn n3(x: f64) -> String {
    number(x, 3)
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// A state changed by `f` (`CarState("", "", **setup)`).
fn state(f: impl FnOnce(&mut CarState)) -> CarState {
    let mut s = CarState::default();
    f(&mut s);
    s
}

/// `float(f"{x:.3g}")`: three significant figures.
fn g3(x: f64) -> f64 {
    format!("{x:.2e}").parse().expect("a number")
}

fn road_psd(rng: &mut dyn Draw) -> Question<CarState> {
    let grade = CLASS_NAMES[pick(rng, &[1.0, 2.0, 3.0, 4.0]) as usize];
    let kmh = pick(rng, &[36.0, 72.0, 108.0]);
    let f = pick(rng, &[1.0, 2.0, 5.0, 10.0]);
    let gd0 = class_gd0(grade).expect("a class");
    let v = kmh / 3.6;
    let g = Road {
        grade: grade.into(),
        speed: v,
    }
    .psd(&[f])
    .expect("a class")[0];
    Question::number(
        format!(
            "A class {grade} road (G<sub>d</sub>(n₀) = {}×10⁻⁶ m³, n₀ = 0.1 cycles/m) driven at {} km/h. What is its \
             height's PSD in time at {} Hz?",
            sig(gd0 * 1e6),
            sig(kmh),
            sig(f)
        ),
        1e6 * g,
        format!(
            "G<sub>d</sub>(n) = G<sub>d</sub>(n₀)(n/n₀)<sup>−2</sup>, and at v = {} m/s a frequency f is n = f/v, so \
             G<sub>z</sub>(f) = G<sub>d</sub>(f/v)/v = G<sub>d</sub>(n₀) n₀² v/f² = {}×10⁻⁶ × 0.01 × {}/{}² = {} mm²/Hz.",
            n3(v),
            sig(gd0 * 1e6),
            n3(v),
            sig(f),
            n3(1e6 * g)
        ),
        "mm²/Hz",
    )
    .setup(state(|s| {
        s.grade = grade.into();
        s.kmh = kmh;
        s.tab = TAB_PSD;
    }))
}

fn rougher_faster(rng: &mut dyn Draw) -> Question<CarState> {
    let steps = pick(rng, &[1.0, 2.0]) as i32;
    let times = pick(rng, &[2.0, 4.0, 9.0]);
    let factor = 2f64.powi(steps) * times.sqrt();
    let grade = CLASS_NAMES[2 + steps as usize];
    Question::number(
        format!(
            "A car on a class C road goes onto a class {grade} road ({steps} class{} rougher) at {} times the speed. By \
             what factor does its RMS body acceleration grow?",
            if steps > 1 { "es" } else { "" },
            sig(times)
        ),
        factor,
        format!(
            "Each class has four times the last's PSD, twice its RMS: × {}. The road's PSD in time grows as v (its \
             velocity is white, of intensity ∝ v), so the RMS as √v: × √{} = {}. Together × {}, the car's transfer \
             unchanged.",
            sig(2f64.powi(steps)),
            sig(times),
            n3(times.sqrt()),
            n3(factor)
        ),
        "times",
    )
    .tolerance(0.01)
    .setup(state(|s| {
        s.grade = grade.into();
        s.kmh = 36.0 * times;
    }))
}

fn bounce(rng: &mut dyn Draw) -> Question<CarState> {
    let ms = pick(rng, &[250.0, 300.0, 400.0, 500.0]);
    let ks = pick(rng, &[15.0, 20.0, 30.0, 40.0]);
    let kt = pick(rng, &[150.0, 200.0, 250.0]);
    let keff = ks * kt / (ks + kt) * 1e3;
    let f = (keff / ms).sqrt() / TWO_PI;
    Question::number(
        format!(
            "A quarter-car's body is {} kg on a {} kN/m spring, over a {} kN/m tire. Roughly where does it bounce?",
            sig(ms),
            sig(ks),
            sig(kt)
        ),
        f,
        format!(
            "The wheel is light, so the body sits on the spring and the tire in series: k = k<sub>s</sub>k<sub>t</sub>/\
             (k<sub>s</sub> + k<sub>t</sub>) = {} kN/m, and f = √(k/m<sub>s</sub>)/2π = {} Hz.",
            n3(keff / 1e3),
            n3(f)
        ),
        "Hz",
    )
    .setup(state(|s| {
        s.sprung = ms;
        s.spring = ks;
        s.tyre = kt;
    }))
}

fn wheel_hop(rng: &mut dyn Draw) -> Question<CarState> {
    let mu = pick(rng, &[30.0, 40.0, 50.0, 60.0]);
    let ks = pick(rng, &[15.0, 20.0, 30.0]);
    let kt = pick(rng, &[150.0, 200.0, 250.0]);
    let f = ((ks + kt) * 1e3 / mu).sqrt() / TWO_PI;
    Question::number(
        format!(
            "A {} kg wheel between a {} kN/m suspension spring and a {} kN/m tire, under a heavy body. Roughly where \
             does it hop?",
            sig(mu),
            sig(ks),
            sig(kt)
        ),
        f,
        format!(
            "The body barely moves at that frequency, so the wheel bounces on both springs at once: f = √((k<sub>s</sub> \
             + k<sub>t</sub>)/m<sub>u</sub>)/2π = √({}/{})/2π = {} Hz.",
            n3((ks + kt) * 1e3),
            sig(mu),
            n3(f)
        ),
        "Hz",
    )
    .setup(state(|s| {
        s.unsprung = mu;
        s.spring = ks;
        s.tyre = kt;
    }))
}

fn body_zeta(rng: &mut dyn Draw) -> Question<CarState> {
    let ms = pick(rng, &[250.0, 300.0, 400.0]);
    let ks = pick(rng, &[15.0, 20.0, 30.0]);
    let c = pick(rng, &[800.0, 1200.0, 1500.0, 2500.0]);
    let zeta = Car {
        sprung: ms,
        spring: ks * 1e3,
        damper: c,
        ..Car::default()
    }
    .body_zeta();
    Question::number(
        format!(
            "A {} kg body on a {} kN/m spring and a {} N·s/m damper. What is its damping ratio on the suspension (the \
             wheel held)?",
            sig(ms),
            sig(ks),
            sig(c)
        ),
        zeta,
        format!(
            "ζ = c/(2√(k<sub>s</sub>m<sub>s</sub>)) = {}/(2√({} × {})) = {}.",
            sig(c),
            n3(ks * 1e3),
            sig(ms),
            n3(zeta)
        ),
        "",
    )
    .tolerance(0.01)
    .setup(state(|s| {
        s.sprung = ms;
        s.spring = ks;
        s.damper = c;
    }))
}

fn sag(rng: &mut dyn Draw) -> Question<CarState> {
    let ms = pick(rng, &[250.0, 300.0, 400.0, 500.0]);
    let ks = pick(rng, &[10.0, 15.0, 20.0, 30.0]);
    let sag = ms * 9.81 / (ks * 1e3);
    Question::number(
        format!(
            "A {} kg body sits on a {} kN/m suspension spring. How far does it sag under its weight?",
            sig(ms),
            sig(ks)
        ),
        1000.0 * sag,
        format!(
            "δ = m<sub>s</sub>g/k<sub>s</sub> = {} × 9.81/{} = {} mm. A softer spring is more comfortable but sags \
             further.",
            sig(ms),
            n3(ks * 1e3),
            n3(1000.0 * sag)
        ),
        "mm",
    )
    .tolerance(0.01)
}

fn lift(rng: &mut dyn Draw) -> Question<CarState> {
    let ratio = pick(rng, &[0.3, 0.4, 0.5, 0.6]);
    let share = 100.0 * 0.5 * erfc(1.0 / (std::f64::consts::SQRT_2 * ratio));
    Question::number(
        format!(
            "A tire's dynamic load is Gaussian, its RMS {} % of the static load. What percentage of the time is the \
             tire off the road?",
            sig(100.0 * ratio)
        ),
        share,
        format!(
            "It leaves the road when the dynamic load falls below −W: W/σ = {} standard deviations down, a fraction \
             Φ(−{}) = ½ erfc({}/√2) = {} % of the time.",
            n3(1.0 / ratio),
            n3(1.0 / ratio),
            n3(1.0 / ratio),
            n3(share)
        ),
        "%",
    )
    .tolerance(0.02)
}

fn hard_damper(_rng: &mut dyn Draw) -> Question<CarState> {
    Question::choice(
        "The family car's damper is stiffened from 1.5 to 2.5 kN·s/m. What happens to comfort and grip?".into(),
        0,
        "Comfort worsens (the body's acceleration rises from 1.48 to 1.76 m/s²) and grip improves a little (the tire's \
         load swings by 22.7 % of its static load, not 23.9 %): the wheel hop is better damped, at the body's cost. \
         Past about 2.5 kN·s/m grip worsens again (23.1 % at 3 kN·s/m)."
            .into(),
        &strings(&[
            "Comfort worsens, grip improves",
            "Both improve",
            "Both worsen",
            "Comfort improves, grip worsens",
        ]),
        &[
            "",
            "The damper is the conflict: harder damps the wheel's hop, but it also passes more of the road's harshness \
             to the body.",
            "A harder damper damps the wheel's hop: grip improves, here from 23.9 to 22.7 % of the static load; it's \
             comfort that suffers.",
            "That's a softer damper. Stiffening it damps the wheel's hop, helping grip, but passes more of the road's \
             harshness to the body.",
        ],
    )
    .predict(state(|s| {
        s.damper = 2500.0;
        s.tab = TAB_TRADE;
    }))
}

fn heavy_wheel(_rng: &mut dyn Draw) -> Question<CarState> {
    Question::choice(
        "The car's wheel gets heavier, 40 to 60 kg (a solid axle). What happens to its grip?".into(),
        0,
        "It worsens: the wheel hops lower and harder (9.65 Hz, not 11.8), and the tire's load swings by 26.4 % of its \
         static load, not 23.9 %. Unsprung mass costs grip."
            .into(),
        &strings(&["It worsens", "It improves", "It stays the same"]),
        &[
            "",
            "A heavier wheel is harder for the tire to keep on the road: it hops lower and harder, and the tire's load \
             swings more.",
            "Unsprung mass moves the wheel hop (9.65 Hz, not 11.8), and with it the swing in the tire's load.",
        ],
    )
    .predict(state(|s| s.unsprung = 60.0))
}

fn faster(_rng: &mut dyn Draw) -> Question<CarState> {
    Question::choice(
        "The car drives the same road four times as fast, 36 to 144 km/h. What happens to its RMS body acceleration?"
            .into(),
        0,
        "It doubles (1.05 to 2.09 m/s²): the road's PSD in time grows as v, so every RMS grows as √v.".into(),
        &strings(&["It doubles", "It grows four times", "It grows sixteen times", "It stays the same"]),
        &[
            "",
            "The road's PSD in time grows as v, and the mean square with it: the RMS grows as √v, so twice.",
            "Even the mean square grows only four times (the PSD in time goes as v); the RMS, its square root, doubles.",
            "Faster over the same road the bumps come quicker, and the PSD in time grows as v: the RMS grows as √v.",
        ],
    )
    .predict(state(|s| s.kmh = 144.0))
}

fn pitch_only(rng: &mut dyn Draw) -> Question<CarState> {
    let l = pick(rng, &[2.4, 2.6, 2.8, 3.0]);
    let kmh = pick(rng, &[36.0, 54.0, 72.0, 90.0, 108.0]);
    let v = kmh / 3.6;
    let f = v / (2.0 * l);
    Question::number(
        format!(
            "A car of wheelbase {} m drives a rough road at {} km/h. At what lowest frequency does the road drive its \
             body's pitch alone, and none of its bounce?",
            sig(l),
            sig(kmh)
        ),
        f,
        format!(
            "The rear wheel meets the road τ = L/v = {}/{} = {} s after the front. Bounce is driven by the mean of the \
             two inputs, |cos πfτ| of the front's, nil first at f = 1/2τ = v/2L = {} Hz: one wheel on a crest, the \
             other in a trough.",
            sig(l),
            n3(v),
            n3(l / v),
            n3(f)
        ),
        "Hz",
    )
    .setup(state(|s| {
        s.half = true;
        s.kmh = kmh;
        s.tab = TAB_HALF;
    }))
}

fn damper_spec(rng: &mut dyn Draw) -> Question<CarState> {
    let grade = CLASS_NAMES[pick(rng, &[1.0, 2.0, 3.0]) as usize];
    let kmh = pick(rng, &[54.0, 72.0, 90.0]);
    let cd = pick(rng, &[1000.0, 1200.0, 1500.0, 1800.0, 2000.0]);
    let base = Car::default();
    let r = response(
        &Car {
            damper: cd,
            ..Car::default()
        },
        &Road {
            grade: grade.into(),
            speed: kmh / 3.6,
        },
    )
    .expect("a class");
    let most_body = g3(1.02 * r.rms[0]);
    let most_tyre = g3(102.0 * r.load_ratio());
    let goal = Box::new(move |t: &CarState| {
        let now = response(&car(t), &road(t)).expect("a class");
        vec![
            Requirement {
                wanted: format!("A class {grade} road"),
                now: format!("class {}", t.grade),
                met: t.grade == grade,
                given: false,
            },
            kept("The speed", t.kmh, kmh, "km/h"),
            kept("The body", t.sprung, base.sprung, "kg"),
            kept("The wheel", t.unsprung, base.unsprung, "kg"),
            kept("The spring", t.spring, base.spring / 1e3, "kN/m"),
            kept("The tire", t.tyre, base.tyre / 1e3, "kN/m"),
            Requirement {
                wanted: "The quarter car".into(),
                now: if t.half { "the half car" } else { "the quarter car" }.into(),
                met: !t.half,
                given: false,
            },
            at_most("The body's RMS acceleration", now.rms[0], most_body, "m/s²"),
            at_most(
                "The tire load's RMS",
                100.0 * now.load_ratio(),
                most_tyre,
                "% of static",
            ),
        ]
    });
    Question::spec(
        format!(
            "The family car (300 kg body, 40 kg wheel, 20 kN/m spring, 200 kN/m tire) at {} km/h on a class {grade} \
             road. Choose its damper so that the body's RMS acceleration is at most {} m/s² and the tire's load swings \
             by at most {} % of its static load, RMS.",
            sig(kmh),
            n3(most_body),
            n3(most_tyre)
        ),
        format!(
            "A softer damper helps comfort and a firmer one grip, so the two limits leave a window between them. {} \
             N·s/m gives {} m/s² and {} %; the Trade-off tab shows how each moves either side of it.",
            sig(cd),
            n3(r.rms[0]),
            n3(100.0 * r.load_ratio())
        ),
        state(|s| {
            s.grade = grade.into();
            s.kmh = kmh;
            s.damper = 300.0;
            s.tab = TAB_TRADE;
        }),
        goal,
        state(|s| {
            s.grade = grade.into();
            s.kmh = kmh;
            s.damper = cd;
            s.tab = TAB_TRADE;
        }),
    )
}
