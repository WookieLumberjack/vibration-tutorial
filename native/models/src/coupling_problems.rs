//! Modal coupling's practice problems, as `course/coupling_trials.py`'s `PROBLEMS`: each question's numbers printed
//! round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/coupling_problems.json`, made from the Python's draws. A problem's title, hint and figure are the
//! export's (`native/data/coupling_page.json`).

use crate::chain::ChainSystem;
use crate::coupling_views::{CouplingTrial, TAB_MATRICES, chain};
use crate::modal::modal_analysis;
use crate::modal_coupling::subsystems;
use crate::oscillator::TWO_PI;
use crate::practice::{Draw, Problem, Question, Requirement, at_least, at_most, kept, number, pick, rounded};
use crate::text;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<CouplingTrial>; 11] = [
    Problem {
        key: "tip-mass",
        make: tip_mass,
    },
    Problem {
        key: "effective-mass",
        make: effective_mass,
    },
    Problem {
        key: "oscillator-stiffness",
        make: oscillator_stiffness,
    },
    Problem {
        key: "tuned-gap",
        make: tuned_gap,
    },
    Problem {
        key: "tuned-lower",
        make: tuned_lower,
    },
    Problem {
        key: "wrong-mass",
        make: wrong_mass,
    },
    Problem {
        key: "no-residual",
        make: no_residual,
    },
    Problem {
        key: "heavier-b",
        make: heavier_b,
    },
    Problem {
        key: "detuned",
        make: detuned,
    },
    Problem {
        key: "shared-damping",
        make: shared_damping,
    },
    Problem {
        key: "split-spec",
        make: split_spec,
    },
];

/// `view_models.text.number(x, digits)`.
fn sig(x: f64, digits: usize) -> String {
    text::number(x, digits)
}

/// The practice module's `number(x)`: 3 figures.
fn n3(x: f64) -> String {
    number(x, 3)
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// A state on its own chain.
fn on(masses: &[f64], springs: &[f64], dampers: &[f64]) -> CouplingTrial {
    CouplingTrial::default().with_chain((masses.to_vec(), springs.to_vec(), dampers.to_vec()))
}

fn tip_mass(rng: &mut dyn Draw) -> Question<CouplingTrial> {
    let (m1, m2) = (pick(rng, &[1.0, 2.0, 5.0]), pick(rng, &[0.5, 1.0, 2.0]));
    let (k1, k2) = (pick(rng, &[400.0, 1000.0]), pick(rng, &[200.0, 400.0, 1000.0]));
    let state = on(&[m1, m2, 0.1, 0.1], &[k1, k2, 40.0, 40.0], &[0.0; 4]);
    let (a, _) = subsystems(&state.system(), 2).expect("a split");
    let psi = rounded(a.phi.at(0, 0) / a.phi.at(1, 0), 3);
    let m_tip = m1 * psi * psi + m2;
    Question::number(
        format!(
            "A is two masses, m1 = {} kg and m2 = {} kg (its tip). Its mode 1, scaled to 1 at the tip, is φ̃ = ({}, \
             1). What is its modal mass at the interface, the mass of A's oscillator?",
            sig(m1, 6),
            sig(m2, 6),
            n3(psi)
        ),
        m_tip,
        format!(
            "m<sub>tip</sub> = 1/φ<sub>tip</sub>² = φ̃<sup>T</sup>Mφ̃ with φ̃ scaled to 1 at the tip: {} × {}² + {} × \
             1² = {} kg, less than A's {} kg: per unit of tip motion the mode looks light.",
            sig(m1, 6),
            n3(psi),
            sig(m2, 6),
            n3(m_tip),
            sig(m1 + m2, 6)
        ),
        "kg",
    )
    .setup(CouplingTrial {
        tab: TAB_MATRICES,
        ..state
    })
}

fn effective_mass(rng: &mut dyn Draw) -> Question<CouplingTrial> {
    let (m3, m4) = (pick(rng, &[0.1, 0.2, 0.5]), pick(rng, &[0.1, 0.2, 0.5]));
    let (k3, k4) = (pick(rng, &[40.0, 100.0]), pick(rng, &[20.0, 40.0, 100.0]));
    let state = on(&[1.0, 1.0, m3, m4], &[400.0, 400.0, k3, k4], &[0.0; 4]);
    let (_, b) = subsystems(&state.system(), 2).expect("a split");
    let psi = rounded(b.phi.at(0, 0) / b.phi.at(1, 0), 3);
    let (top, bottom) = ((m3 * psi + m4).powi(2), m3 * psi * psi + m4);
    let gamma2 = top / bottom;
    Question::number(
        format!(
            "B is two masses on a held base, m3 = {} kg and m4 = {} kg. Its mode 1, scaled to 1 at m4, is φ̃ = ({}, \
             1). What is its effective mass, the mass of B's oscillator?",
            sig(m3, 6),
            sig(m4, 6),
            n3(psi)
        ),
        gamma2,
        format!(
            "For any scaling, Γ² = (φ̃<sup>T</sup>M<b>1</b>)²/(φ̃<sup>T</sup>Mφ̃) = ({} × {} + {})² / ({} × {}² + {}) \
             = {}/{} = {} kg. The rest of B's {} kg, {} kg, is residual mass.",
            sig(m3, 6),
            n3(psi),
            sig(m4, 6),
            sig(m3, 6),
            n3(psi),
            sig(m4, 6),
            n3(top),
            n3(bottom),
            n3(gamma2),
            sig(m3 + m4, 6),
            n3(m3 + m4 - gamma2)
        ),
        "kg",
    )
    .setup(CouplingTrial {
        tab: TAB_MATRICES,
        ..state
    })
}

fn oscillator_stiffness(rng: &mut dyn Draw) -> Question<CouplingTrial> {
    let m = pick(rng, &[0.05, 0.1, 0.2, 0.5, 1.4]);
    let f = pick(rng, &[2.0, 5.0, 10.0, 20.0]);
    let k = m * (TWO_PI * f).powi(2);
    Question::number(
        format!(
            "A mode at {} Hz has an effective mass of {} kg. What stiffness does its equivalent oscillator get?",
            sig(f, 6),
            sig(m, 6)
        ),
        k,
        format!(
            "The oscillator keeps the mode's frequency: k = mω² = {} × (2π × {})² = {} N/m.",
            sig(m, 6),
            sig(f, 6),
            n3(k)
        ),
        "N/m",
    )
}

fn tuned_gap(rng: &mut dyn Draw) -> Question<CouplingTrial> {
    let fa = pick(rng, &[2.0, 5.0, 10.0, 50.0]);
    let mu = pick(rng, &[0.01, 0.02, 0.05, 0.1, 0.2]);
    let gap = mu.sqrt() * fa;
    Question::number(
        format!(
            "Two oscillators are tuned to the same {} Hz and joined, B's on A's, with a mass ratio μ = {}. How far \
             apart are the two modes they split into?",
            sig(fa, 6),
            sig(mu, 6)
        ),
        gap,
        format!(
            "Tuned, the roots' product is ω<sub>a</sub>⁴ and their sum (2 + μ)ω<sub>a</sub>², so (ω₂ − ω₁)² = \
             μω<sub>a</sub>²: Δf = √μ f<sub>a</sub> = √{} × {} = {} Hz, whatever μ is.",
            sig(mu, 6),
            sig(fa, 6),
            n3(gap)
        ),
        "Hz",
    )
    .tolerance(0.01)
}

fn tuned_lower(rng: &mut dyn Draw) -> Question<CouplingTrial> {
    let fa = pick(rng, &[2.0, 5.0, 10.0, 50.0]);
    let mu = pick(rng, &[0.01, 0.05, 0.1, 0.2, 0.5]);
    let ratio = 1.0 + mu / 2.0 - (mu + mu * mu / 4.0).sqrt();
    let lower = fa * ratio.sqrt();
    Question::number(
        format!(
            "Two oscillators are tuned to {} Hz and joined, B's on A's, with μ = {}. Where is the lower of the two \
             modes?",
            sig(fa, 6),
            sig(mu, 6)
        ),
        lower,
        format!(
            "Tuned, ω²/ω<sub>a</sub>² = 1 + μ/2 ± √(μ + μ²/4): with the minus, {}, so f₁ = {} × √that = {} Hz.",
            number(ratio, 4),
            sig(fa, 6),
            n3(lower)
        ),
        "Hz",
    )
    .tolerance(0.01)
}

fn light() -> CouplingTrial {
    on(
        &[1.0, 1.0, 0.1, 0.1],
        &[400.0, 400.0, 40.0, 40.0],
        &[2.0, 2.0, 0.2, 0.2],
    )
}

fn wrong_mass(_rng: &mut dyn Draw) -> Question<CouplingTrial> {
    Question::choice(
        "On the uniform four-mass chain split in half, A's oscillator is given its effective mass Γ² instead of its \
         modal mass at the interface. What happens to the 2-DOF model's frequencies against the chain's?"
            .into(),
        0,
        "They're no longer an upper bound: mode 1 comes out 9.1 % high and mode 2 1.9 % low, against 1.1 % and 4.9 % \
         high with the modal mass at the interface. Only that mass (with the residual mass) makes the model \
         Rayleigh–Ritz, on any chain."
            .into(),
        &strings(&[
            "Their errors grow, and can now have either sign",
            "They stay upper bounds, just less close",
            "Nothing: either mass will do",
        ]),
        &[
            "",
            "Only the modal mass at the interface (with the residual mass) makes the model Rayleigh–Ritz, whose \
             frequencies are bounds; with the effective mass mode 2 comes out 1.9 % low.",
            "The two masses differ, and only the modal mass at the interface keeps the model a Rayleigh–Ritz one: \
             the effective mass moves both frequencies, mode 1's from 1.1 % to 9.1 % high.",
        ],
    )
    .predict(CouplingTrial {
        a_mass: "effective".into(),
        ..on(&[1.0; 4], &[400.0; 4], &[2.0; 4])
    })
}

fn no_residual(_rng: &mut dyn Draw) -> Question<CouplingTrial> {
    Question::choice(
        "B's residual mass is left off A's oscillator. Which way do the 2-DOF model's frequencies move?".into(),
        0,
        "Up: the model loses mass that does move with A's tip (B's other modes, riding rigidly on it), so both \
         frequencies rise, here from 0.2 % to 0.35 % high and from 0.33 % to 0.55 % high."
            .into(),
        &strings(&["Both up", "Both down", "They don't move"]),
        &[
            "",
            "Leaving out mass raises a frequency: the residual mass rides with A's tip, and without it the model is \
             lighter there.",
            "B's other modes ride rigidly on A's tip; their mass, the residual, moves with it, and leaving it off \
             lightens the model.",
        ],
    )
    .predict(CouplingTrial {
        residual: false,
        ..light()
    })
}

fn heavier_b(_rng: &mut dyn Draw) -> Question<CouplingTrial> {
    Question::choice(
        "B stays tuned to A, but is made four times as heavy (its masses and springs both ×4). What happens to the \
         two coupled modes?"
            .into(),
        0,
        "They split further apart: at tuning they're √μ f<sub>A</sub> apart, and μ grew four times, so the gap about \
         doubles (the chain's 1.63 and 2.35 Hz become 1.35 and 2.75 Hz)."
            .into(),
        &strings(&[
            "They split about twice as far apart",
            "They split four times as far",
            "They move closer",
            "Nothing",
        ]),
        &[
            "",
            "The split at tuning is √μ f<sub>A</sub>: four times the mass ratio is √4 = 2 times the split.",
            "A heavier absorber couples more strongly, pushing the two modes further apart, not closer.",
            "Tuned the same, B's frequency stays, but the mass ratio μ sets the split, √μ f<sub>A</sub>, and it grew \
             four times.",
        ],
    )
    .predict(on(
        &[1.0, 1.0, 0.4, 0.4],
        &[400.0, 400.0, 160.0, 160.0],
        &[2.0, 2.0, 0.8, 0.8],
    ))
}

fn detuned(_rng: &mut dyn Draw) -> Question<CouplingTrial> {
    Question::choice(
        "B is retuned to twice A's frequency (its springs ×4). What does coupling do to the two modes, against A's \
         and B's own frequencies?"
            .into(),
        0,
        "It pushes them apart: the lower mode, mostly A, comes out below A's 1.97 Hz (1.81 Hz); the upper, mostly B, \
         above B's 3.93 Hz (4.10 Hz). Far apart they don't split, each keeps its mode, shifted outwards."
            .into(),
        &strings(&[
            "The lower moves below A's, the upper above B's",
            "Both stay where they were",
            "Both move up",
            "They meet in the middle",
        ]),
        &[
            "",
            "Coupling always pushes the modes apart: far from tuning they don't split, but each still shifts outwards \
             a little.",
            "Coupling pushes the two apart: the lower goes down, the upper up.",
            "Coupled modes repel, never meet: the lower goes below A's, the upper above B's.",
        ],
    )
    .predict(on(
        &[1.0, 1.0, 0.1, 0.1],
        &[400.0, 400.0, 160.0, 160.0],
        &[2.0, 2.0, 0.8, 0.8],
    ))
}

fn shared_damping(_rng: &mut dyn Draw) -> Question<CouplingTrial> {
    Question::choice(
        "A machine with ζ = 0.025 carries an undamped absorber tuned to it. What damping do the two coupled modes \
         get?"
            .into(),
        0,
        "About half each, the average: at exact tuning each coupled mode is half machine and half absorber, and here \
         both come out at ζ = 0.012. That's how a tuned mass damper shares damping."
            .into(),
        &strings(&[
            "About half the machine's each",
            "The machine's 0.025 and 0",
            "None",
            "0.025 each",
        ]),
        &[
            "",
            "At exact tuning each coupled mode is half machine and half absorber, so each gets about half the \
             machine's damping.",
            "The machine's damper still works in both coupled modes, each of which is half machine.",
            "The machine's damping is shared, not copied: each mode is half machine, so it gets about half, 0.012.",
        ],
    )
    .predict(CouplingTrial {
        split: 1,
        ..CouplingTrial::default().with_chain(chain("absorber"))
    })
}

/// Python's `round(x, 2)`.
fn round2(x: f64) -> f64 {
    format!("{x:.2}").parse().expect("a number formatted")
}

/// The spec's chain: A the uniform m1 and m2, B a single m3 on k3, tuned to `ratio` times A's mode 1.
fn spec_chain(fa: f64, m3: f64, ratio: f64) -> CouplingTrial {
    let k3 = round2(m3 * (TWO_PI * fa * ratio).powi(2));
    CouplingTrial {
        split: 2,
        ..on(&[1.0, 1.0, m3], &[400.0, 400.0, k3], &[2.0, 2.0, 0.0])
    }
}

/// The chain's modes 1 and 2 apart, over f_A.
fn spec_gap(t: &CouplingTrial, fa: f64) -> f64 {
    let mut f: Vec<f64> = modal_analysis(&t.system())
        .expect("the chain's modes")
        .modes
        .iter()
        .map(|m| m.fn_hz())
        .collect();
    f.sort_by(f64::total_cmp);
    (f[1] - f[0]) / fa
}

fn split_spec(rng: &mut dyn Draw) -> Question<CouplingTrial> {
    let base = ChainSystem::uniform(3, 1.0, 400.0, 2.0).expect("a chain");
    let (a, _) = subsystems(&base, 2).expect("a split");
    let fa = a.fn_hz()[0];
    let m_tip = a.tip_masses()[0];
    let md = pick(rng, &[0.05, 0.08, 0.1, 0.15, 0.2]);
    let tuned_gap = spec_gap(&spec_chain(fa, md, 1.0), fa);
    let wanted = rounded(100.0 * tuned_gap / 1.05, 2);
    let heaviest = rounded(1.25 * md, 2);
    let goal = Box::new(move |t: &CouplingTrial| -> Vec<Requirement> {
        let three = t.masses.len() == 3;
        let tuned = if three {
            (t.springs[2] / t.masses[2]).sqrt() / TWO_PI / fa
        } else {
            f64::NAN
        };
        let at = |v: &[f64], i: usize| if three { v[i] } else { f64::NAN };
        vec![
            Requirement {
                wanted: "Three masses".into(),
                now: t.masses.len().to_string(),
                met: three,
                given: false,
            },
            kept("m1", t.masses[0], 1.0, "kg"),
            kept("m2", at(&t.masses, 1), 1.0, "kg"),
            kept("k1", t.springs[0], 400.0, "N/m"),
            kept("k2", at(&t.springs, 1), 400.0, "N/m"),
            Requirement {
                wanted: format!("B tuned to A: f<sub>B</sub> within 2 % of {} Hz", n3(fa)),
                now: format!("f<sub>B</sub>/f<sub>A</sub> = {}", number(tuned, 4)),
                met: (tuned - 1.0).abs() <= 0.02,
                given: false,
            },
            at_least(
                "The chain's modes 1 and 2 apart, over f<sub>A</sub>",
                if three { 100.0 * spec_gap(t, fa) } else { 0.0 },
                wanted,
                "%",
            ),
            at_most(
                "B's mass m3",
                if three { t.masses[2] } else { f64::INFINITY },
                heaviest,
                "kg",
            ),
        ]
    });
    let design = spec_chain(fa, md, 1.0);
    Question::spec(
        format!(
            "A is the uniform chain's m1 and m2 (1 kg, 400 N/m each; its mode 1 at {} Hz). On the Simulation page, \
             choose B, a single m3 on k3, so that B is tuned to A and the chain's first two modes split at least {} \
             % of f<sub>A</sub> apart, with m3 no more than {} kg.",
            n3(fa),
            number(wanted, 2),
            number(heaviest, 2)
        ),
        format!(
            "Tuned, the modes are √μ f<sub>A</sub> apart, μ = m3/m<sub>tip</sub> with A's modal mass at the interface \
             m<sub>tip</sub> = {} kg (B has no residual mass: it is one mass). So m3 ≥ ({})² × {} ≈ {} kg, and k3 = \
             m3 (2π × {})² keeps it tuned: m3 = {} kg on k3 = {} N/m splits them {} %.",
            n3(m_tip),
            number(wanted / 100.0, 3),
            n3(m_tip),
            n3((wanted / 100.0).powi(2) * m_tip),
            n3(fa),
            sig(md, 6),
            n3(design.springs[2]),
            n3(100.0 * tuned_gap)
        ),
        spec_chain(fa, md, 1.5),
        goal,
        design,
    )
}
