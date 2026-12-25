//! Rotor stability's practice problems, as `course/stability_trials.py`'s `PROBLEMS` (the five it takes from the
//! old rotor page and the seal's onset, `course/rotor_practice.py`): each question's numbers printed round, its answer worked from them
//! as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/stability_problems.rs` holds every
//! one to `tests/golden/stability_problems.json`, made from the Python's draws. A problem's title, hint and figure
//! are the export's (`native/data/stability_page.json`).

use crate::practice::{Draw, Problem, Question, number, pick};
use crate::rotor_modes::SWIRL;
use crate::stability_trials::StabilityTrial;
use crate::text;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<StabilityTrial>; 6] = [
    Problem {
        key: "oil-whip",
        make: oil_whip,
    },
    Problem {
        key: "internal-onset",
        make: internal_onset,
    },
    Problem {
        key: "oil-damping",
        make: oil_damping,
    },
    Problem {
        key: "gravity-critical",
        make: gravity_critical,
    },
    Problem {
        key: "rub-whirl",
        make: rub_whirl,
    },
    Problem {
        key: "cross-onset",
        make: cross_onset,
    },
];

fn sig(x: f64) -> String {
    text::number(x, 6)
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn oil_whip(draw: &mut dyn Draw) -> Question<StabilityTrial> {
    let lam = pick(draw, &[0.42, 0.45, 0.48, 0.5]);
    let f = pick(draw, &[20.0, 26.0, 30.0, 40.0]);
    let rpm = 60.0 * f / lam;
    Question::number(
        format!(
            "A rotor's first forward whirl is at {} Hz, and its bearings' oil swirls round at λ = {} of the \
             shaft's speed. Above what speed does the whirl grow (oil whip)?",
            sig(f),
            sig(lam)
        ),
        rpm,
        format!(
            "The swirl's cross-coupling λcΩ outruns the damping cω once λΩ > ω: Ω > ω/λ, {}/{} = {} Hz, {} rpm. \
             Whatever the damping: c is on both sides.",
            sig(f),
            sig(lam),
            number(f / lam, 3),
            number(rpm, 3)
        ),
        "rpm",
    )
}

fn internal_onset(draw: &mut dyn Draw) -> Question<StabilityTrial> {
    let fn_ = pick(draw, &[20.0, 25.0, 30.0]);
    let ce = pick(draw, &[10.0, 20.0, 50.0]);
    let ci = pick(draw, &[10.0, 20.0, 40.0]);
    let rpm = 60.0 * fn_ * (1.0 + ce / ci);
    Question::number(
        format!(
            "A Jeffcott rotor on rigid bearings, its natural frequency {} Hz, has c<sub>e</sub> = {} N·s/m of \
             damping at the disk and c<sub>i</sub> = {} N·s/m in the shaft. Above what speed does it whirl unstably?",
            sig(fn_),
            sig(ce),
            sig(ci)
        ),
        rpm,
        format!(
            "Internal damping drives a forward whirl once the shaft turns faster than it whirls: the onset is \
             Ω = ω<sub>n</sub>(1 + c<sub>e</sub>/c<sub>i</sub>) = {} Hz × {} = {} Hz, {} rpm: above the critical, \
             however little c<sub>i</sub> is.",
            sig(fn_),
            number(1.0 + ce / ci, 3),
            number(fn_ * (1.0 + ce / ci), 3),
            number(rpm, 3)
        ),
        "rpm",
    )
}

fn oil_damping(_: &mut dyn Draw) -> Question<StabilityTrial> {
    let same = "The swirl's cross-coupling is λcΩ: doubling c doubles the force driving the whirl as well as the \
                damping, so the onset stays.";
    Question {
        choices: strings(&["It stays put", "Up, about twice as high", "Up a little", "Down"]),
        why: strings(&[
            "",
            same,
            same,
            "It doesn't fall either: c drives and damps alike, and the whirl grows once λΩ > ω, whatever c is.",
        ]),
        setup: Some(StabilityTrial {
            preset: SWIRL.into(),
            cx: Some(200.0),
            ..StabilityTrial::default()
        }),
        predict: true,
        ..Question::number(
            "With oil swirling at half the shaft's speed, the rotor goes unstable at 3136 rpm. The bearings' damping \
             is doubled. Where does the onset go?"
                .into(),
            0.0,
            "Nowhere: it stays at 3136 rpm. The swirl's cross-coupling is λcΩ, so doubling c doubles the force \
             driving the whirl as well as the one damping it: the whirl grows once λΩ > ω, whatever c is."
                .into(),
            "",
        )
    }
}

fn gravity_critical(draw: &mut dyn Draw) -> Question<StabilityTrial> {
    let crit = pick(draw, &[1584.0, 2000.0, 2700.0, 3600.0]);
    Question::number(
        format!(
            "A horizontal rotor's shaft is a little stiffer one way across than the other (a two-pole rotor), and \
             its critical speed is {} rpm. At what running speed does its own weight drive a resonance?",
            sig(crit)
        ),
        crit / 2.0,
        format!(
            "Half the critical, {} rpm. Seen from the bearings, a stiffness that turns with the shaft changes twice \
             a revolution, so the constant weight on it drives 2X, and 2X meets the critical at half its speed: the \
             gravity critical.",
            number(crit / 2.0, 3)
        ),
        "rpm",
    )
}

fn rub_whirl(_: &mut dyn Draw) -> Question<StabilityTrial> {
    Question {
        choices: strings(&[
            "Backward round the ring",
            "Forward, with the spin",
            "Neither: friction only damps the whirl",
        ]),
        why: strings(&[
            "",
            "Friction acts against the slip, and the rim slips forward over the ring: so on the disk it acts backward.",
            "Friction at a slipping contact acts along the tangent, a cross-coupled stiffness: it drives a whirl, it \
             doesn't only damp it.",
        ]),
        ..Question::number(
            "A disk rubs all the way round its stator ring, its rim slipping forward over the ring. Which way does \
             the friction push the disk round the ring?"
                .into(),
            0.0,
            "Backward. The rim's speed R<sub>d</sub>Ω is far faster than the whirl, so it slips forward over the \
             ring and the friction on it acts backward; enough of it flips the whirl backward, to the disk's \
             frequency on the ring, far above the speed: dry whirl."
                .into(),
            "",
        )
    }
}

fn cross_onset(draw: &mut dyn Draw) -> Question<StabilityTrial> {
    let c = pick(draw, &[100.0, 200.0, 400.0]);
    let f = pick(draw, &[20.0, 25.0, 30.0, 40.0]);
    let kxy = c * 2.0 * std::f64::consts::PI * f;
    Question::number(
        format!(
            "A rotor's disk has {} N·s/m of damping on it, and its forward whirl rings at {} Hz. A seal pushes it at \
             right angles to its displacement, with a cross-coupled stiffness k<sub>xy</sub>. Above what \
             k<sub>xy</sub> does the forward whirl grow?",
            sig(c),
            sig(f)
        ),
        kxy,
        format!(
            "On a forward circle of radius r the cross-coupled push feeds in 2πk<sub>xy</sub>r² a cycle, and the \
             damper takes out 2πcωr²: the whirl grows once k<sub>xy</sub> > cω = {} × 2π × {} = {} N/m. The \
             backward whirl gains the same damping the forward loses.",
            sig(c),
            sig(f),
            number(kxy, 3)
        ),
        "N/m",
    )
}
