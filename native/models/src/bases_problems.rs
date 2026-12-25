//! Coordinates & bases' practice problems, as `course/bases_trials.py`'s `PROBLEMS`: each question's numbers
//! printed round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/bases_problems.json`, made from the Python's draws. A problem's title, hint and figure are the
//! export's (`native/data/bases_page.json`).

use crate::bases::{TwoMass, quad, rayleigh_hz};
use crate::bases_trials::{BasesTrial, TAB_COUPLING};
use crate::practice::{Draw, Problem, Question, number, pick};

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<BasesTrial>; 6] = [
    Problem {
        key: "symmetric-pair",
        make: symmetric_pair,
    },
    Problem {
        key: "beat-time",
        make: beat_time,
    },
    Problem {
        key: "rail-frequency",
        make: rail_frequency,
    },
    Problem {
        key: "coupling-kind",
        make: coupling_kind,
    },
    Problem {
        key: "mode-shape",
        make: mode_shape,
    },
    Problem {
        key: "energy-share",
        make: energy_share,
    },
];

const R: f64 = std::f64::consts::FRAC_1_SQRT_2;
pub const IN_PHASE: [f64; 2] = [R, R];
pub const OPPOSED: [f64; 2] = [R, -R];
pub const COUPLINGS: [&str; 4] = [
    "Static: through the springs",
    "Dynamic: through the masses",
    "Both",
    "Neither: they're uncoupled",
];

/// The practice module's `number(x)`: 3 figures, trailing zeros kept, as a question prints it.
fn n3(x: f64) -> String {
    number(x, 3)
}

fn two_mass(m1: f64, m2: f64, k1: f64, k2: f64, k3: f64) -> TwoMass {
    TwoMass {
        m1,
        m2,
        k1,
        k2,
        k3,
        c: 0.0,
    }
}

/// Python's `round(x, 6)`, correctly rounded.
fn round6(x: f64) -> f64 {
    format!("{x:.6}").parse().expect("a number formatted")
}

/// The modes' arrows, of unit length, rounded so a trial's numbers print as its note says (`_modes`).
pub fn modes_rounded(s: &TwoMass) -> ([f64; 2], [f64; 2]) {
    let (_, p) = s.modes();
    ([round6(p[0][0]), round6(p[1][0])], [round6(p[0][1]), round6(p[1][1])])
}

fn symmetric_pair(rng: &mut dyn Draw) -> Question<BasesTrial> {
    let m = pick(rng, &[0.5, 1.0, 2.0, 5.0]);
    let k = pick(rng, &[200.0, 400.0, 1000.0]);
    let kc = pick(rng, &[20.0, 50.0, 100.0, 300.0]);
    let (hz, _) = two_mass(m, m, k, kc, k).modes();
    Question::number(
        format!(
            "Two {} kg masses are each tied to a wall by a {} N/m spring and to each other by a {} N/m spring. At \
             what frequency do they swing in opposite directions?",
            n3(m),
            n3(k),
            n3(kc)
        ),
        hz[1],
        format!(
            "Opposed, each mass stretches the coupling spring by twice its own motion: its stiffness is k + \
             2k<sub>c</sub> = {} N/m, so f₂ = √({}/{})/2π = {} Hz. In phase the coupling spring is idle: f₁ = \
             √(k/m)/2π = {} Hz.",
            n3(k + 2.0 * kc),
            n3(k + 2.0 * kc),
            n3(m),
            n3(hz[1]),
            n3(hz[0])
        ),
        "Hz",
    )
    .setup(BasesTrial {
        m1: m,
        m2: m,
        k1: k,
        k2: kc,
        k3: k,
        pluck: [0.0, 0.0],
        v1: IN_PHASE,
        v2: OPPOSED,
        modes: true,
        ..BasesTrial::default()
    })
}

fn beat_time(rng: &mut dyn Draw) -> Question<BasesTrial> {
    let k = pick(rng, &[200.0, 400.0, 1000.0]);
    let kc = pick(rng, &[10.0, 20.0, 50.0, 100.0]);
    let (hz, _) = two_mass(1.0, 1.0, k, kc, k).modes();
    let half = 1.0 / (2.0 * (hz[1] - hz[0]));
    Question::number(
        format!(
            "Two 1 kg masses are each tied to a wall by a {} N/m spring and to each other by a {} N/m spring. One is \
             pulled aside and let go. How long until the other swings with all the energy?",
            n3(k),
            n3(kc)
        ),
        half,
        format!(
            "f₁ = √({})/2π = {} Hz, f₂ = √({})/2π = {} Hz. The two modes drift out of step at f₂ − f₁, so the \
             energy is all across after half a beat: 1/(2(f₂ − f₁)) = {} s.",
            n3(k),
            n3(hz[0]),
            n3(k + 2.0 * kc),
            n3(hz[1]),
            n3(half)
        ),
        "s",
    )
    .tolerance(0.03)
    .setup(BasesTrial {
        k1: k,
        k2: kc,
        k3: k,
        pluck: [0.05, 0.0],
        tab: TAB_COUPLING,
        ..BasesTrial::default()
    })
}

/// A 30 mm pluck along the line x₂ = r x₁.
fn along(r: f64) -> [f64; 2] {
    let h = 1f64.hypot(r);
    [0.03 / h, 0.03 * r / h]
}

fn rail_frequency(rng: &mut dyn Draw) -> Question<BasesTrial> {
    let m2 = pick(rng, &[1.0, 2.0, 3.0]);
    let k2 = pick(rng, &[50.0, 100.0, 200.0]);
    let r = pick(rng, &[-1.0, 0.5, 1.0, 2.0]);
    let s = two_mass(1.0, m2, 400.0, k2, 400.0);
    let (m, _, k) = s.matrices();
    let v = [1.0, r];
    let f = rayleigh_hz(&v, &m, &k);
    let (kv, mv) = (quad(&v, &k, &v), quad(&v, &m, &v));
    let (hz, _) = s.modes();
    let h = 1f64.hypot(r);
    Question::number(
        format!(
            "Two masses, 1 kg and {} kg, are tied to the walls by 400 N/m springs and to each other by {} N/m. They \
             are held to move along the line x₂ = {} x₁. At what frequency do they swing?",
            n3(m2),
            n3(k2),
            n3(r)
        ),
        f,
        format!(
            "Along v = (1, {}): vᵀKv = {} N/m and vᵀMv = {} kg, so ω² = {} (Rayleigh's quotient) and f = {} Hz, \
             between the free modes' {} and {} Hz.",
            n3(r),
            n3(kv),
            n3(mv),
            n3(kv / mv),
            n3(f),
            n3(hz[0]),
            n3(hz[1])
        ),
        "Hz",
    )
    .setup(BasesTrial {
        m2,
        k2,
        rail: true,
        v1: [1.0 / h, r / h],
        pluck: along(r),
        ..BasesTrial::default()
    })
}

fn coupling_kind(rng: &mut dyn Draw) -> Question<BasesTrial> {
    let case = rng.below(3);
    let m2 = pick(rng, &[2.0, 3.0, 4.0]);
    let base = BasesTrial {
        m2,
        pluck: [0.05, 0.0],
        ..BasesTrial::default()
    };
    let (prompt, answer, setup, working) = match case {
        0 => (
            "each mass's own displacement, x₁ and x₂",
            0,
            base,
            "The masses' matrix is diagonal, M itself; the coupling spring couples K: static coupling.".to_string(),
        ),
        1 => (
            "the arrows (1, 1) and (1, −1)",
            1,
            BasesTrial {
                v1: IN_PHASE,
                v2: OPPOSED,
                ..base
            },
            format!(
                "With equal walls' springs these are K's own directions, so VᵀKV is diagonal; but with unequal \
                 masses VᵀMV has (1 − {})/2 off its diagonal: dynamic coupling.",
                n3(m2)
            ),
        ),
        _ => {
            let (a, b) = modes_rounded(&TwoMass {
                m2,
                ..TwoMass::default()
            });
            (
                "the system's two mode shapes",
                3,
                BasesTrial {
                    v1: a,
                    v2: b,
                    modes: true,
                    ..base
                },
                "The modes are orthogonal through both M and K, so both matrices are diagonal: uncoupled.".to_string(),
            )
        }
    };
    let reasons = [
        "Look at VᵀMV: is it diagonal in these coordinates?",
        "Look at VᵀKV: does the coupling spring still show off its diagonal?",
        "One of the two matrices is diagonal here: work out each.",
        "Only the modes make both matrices diagonal at once.",
    ];
    let why: Vec<&str> = (0..4).map(|i| if i == answer { "" } else { reasons[i] }).collect();
    let choices: Vec<String> = COUPLINGS.iter().map(|c| c.to_string()).collect();
    Question::choice(
        format!(
            "Two masses, 1 kg and {} kg, between walls with equal 400 N/m springs and a 100 N/m spring between them, \
             are described in {prompt}. How are the coordinates coupled?",
            n3(m2)
        ),
        answer,
        working,
        &choices,
        &why,
    )
    .setup(setup)
}

fn mode_shape(rng: &mut dyn Draw) -> Question<BasesTrial> {
    let m2 = pick(rng, &[2.0, 3.0, 4.0]);
    let kc = pick(rng, &[50.0, 100.0, 200.0]);
    let s = two_mass(1.0, m2, 400.0, kc, 400.0);
    let (hz, p) = s.modes();
    let w2 = (2.0 * std::f64::consts::PI * hz[0]).powi(2);
    let r = p[1][0] / p[0][0];
    let (a, b) = modes_rounded(&s);
    Question::number(
        format!(
            "Two masses, 1 kg and {} kg, are tied to the walls by 400 N/m springs and to each other by {} N/m. In \
             their first mode, how far does m₂ move for each meter m₁ moves (x₂/x₁)?",
            n3(m2),
            n3(kc)
        ),
        r,
        format!(
            "The first mode swings at f₁ = {} Hz, ω₁² = {} rad²/s². Its first row, (k₁ + k<sub>c</sub> − \
             ω₁²m₁)x₁ = k<sub>c</sub>x₂, gives x₂/x₁ = ({} − {})/{} = {}: both move the same way, the heavier mass \
             the more, and the softer the coupling the more the slow mode keeps to it.",
            n3(hz[0]),
            n3(w2),
            n3(400.0 + kc),
            n3(w2),
            n3(kc),
            n3(r)
        ),
        "",
    )
    .tolerance(0.03)
    .setup(BasesTrial {
        m2,
        k2: kc,
        v1: a,
        v2: b,
        modes: true,
        pluck: [0.0, 0.0],
        ..BasesTrial::default()
    })
}

fn energy_share(rng: &mut dyn Draw) -> Question<BasesTrial> {
    let k = pick(rng, &[200.0, 400.0, 1000.0]);
    let kc = pick(rng, &[20.0, 50.0, 100.0, 300.0]);
    let (hz, p) = two_mass(1.0, 1.0, k, kc, k).modes();
    let energy: Vec<f64> = (0..2)
        .map(|r| {
            let w2 = (2.0 * std::f64::consts::PI * hz[r]).powi(2);
            let q = p[0][r] * 0.05 + p[1][r] * 0.0;
            0.5 * w2 * q * q
        })
        .collect();
    let share = 100.0 * energy[0] / (energy[0] + energy[1]);
    Question::number(
        format!(
            "Two 1 kg masses are each tied to a wall by a {} N/m spring and to each other by a {} N/m spring. m₁ is \
             pulled aside and let go, m₂ held at rest. What share of the energy is in the in-phase mode?",
            n3(k),
            n3(kc)
        ),
        share,
        format!(
            "Let go at rest, all the energy is in the springs, ½Σω<sub>r</sub>²q<sub>r</sub>². Pulling m₁ alone \
             puts equal amounts along the arrows (1, 1) and (1, −1), so each mode's share goes as its ω²: k/(2k + \
             2k<sub>c</sub>) = {}/{} = {} %. It stays there: the modes don't trade energy.",
            n3(k),
            n3(2.0 * k + 2.0 * kc),
            n3(share)
        ),
        "%",
    )
    .setup(BasesTrial {
        k1: k,
        k2: kc,
        k3: k,
        v1: IN_PHASE,
        v2: OPPOSED,
        pluck: [0.05, 0.0],
        tab: TAB_COUPLING,
        ..BasesTrial::default()
    })
}
