//! Fatigue's practice problems, as `course/fatigue_trials.py`'s `PROBLEMS`: each question's numbers printed round,
//! its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/fatigue_problems.json`, made from the Python's draws. A problem's title and hint are the export's
//! (`native/data/fatigue_page.json`).

use crate::fatigue::{Curve, rainflow};
use crate::fatigue_trials::{FatigueState, TAB_DAMAGE, TAB_RAINFLOW, TAB_RANGES, dirlik_hours};
use crate::numeric::gamma;
use crate::practice::{Draw, Problem, Question, at_least, at_most, kept, number, pick, rounded};
use crate::text::number as sig_with;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<FatigueState>; 9] = [
    Problem {
        key: "basquin",
        make: basquin,
    },
    Problem {
        key: "miner",
        make: miner,
    },
    Problem {
        key: "narrow-life",
        make: narrow_life,
    },
    Problem {
        key: "rainflow",
        make: rainflow_by_hand,
    },
    Problem {
        key: "overload",
        make: overload,
    },
    Problem {
        key: "second-mode",
        make: second_mode,
    },
    Problem {
        key: "steep-slope",
        make: steep_slope,
    },
    Problem {
        key: "short-record",
        make: short_record,
    },
    Problem {
        key: "damping-spec",
        make: damping_spec,
    },
];

const DAY: f64 = 86400.0;

fn sig(x: f64) -> String {
    sig_with(x, 6)
}

fn n3(x: f64) -> String {
    number(x, 3)
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// A state changed by `f` (`FatigueState("", "", **setup)`).
fn state(f: impl FnOnce(&mut FatigueState)) -> FatigueState {
    let mut s = FatigueState::default();
    f(&mut s);
    s
}

fn hours(s: &FatigueState) -> f64 {
    dirlik_hours(s).expect("the bracket's response")
}

fn basquin(rng: &mut dyn Draw) -> Question<FatigueState> {
    let s_ref = pick(rng, &[50.0, 80.0, 100.0, 125.0]);
    let b = pick(rng, &[3.0, 4.0, 5.0]);
    let s = pick(rng, &[0.5, 0.8, 1.5, 2.0]) * s_ref;
    let n = Curve { b, s_ref, n_ref: 2e6 }.cycles(s) / 1e6;
    Question::number(
        format!(
            "A detail survives two million cycles of a {} MPa range, on an S–N slope of {}. How many million cycles \
             of a {} MPa range does it survive?",
            sig(s_ref),
            sig(b),
            sig(s)
        ),
        n,
        format!(
            "N = N<sub>ref</sub>(S/S<sub>ref</sub>)<sup>−b</sup> = 2 million × ({}/{})<sup>−{}</sup> = {} million \
             cycles.",
            sig(s),
            sig(s_ref),
            sig(b),
            n3(n)
        ),
        "million cycles",
    )
    .setup(state(|t| {
        t.b = b;
        t.s_ref = s_ref;
        t.tab = TAB_DAMAGE;
    }))
}

fn miner(rng: &mut dyn Draw) -> Question<FatigueState> {
    let c = Curve::default();
    let ranges = [
        pick(rng, &[40.0, 60.0]),
        pick(rng, &[80.0, 100.0]),
        pick(rng, &[120.0, 160.0]),
    ];
    let counts = [
        pick(rng, &[1.0, 2.0, 5.0]) * 1e6,
        pick(rng, &[1.0, 2.0, 5.0]) * 1e5,
        pick(rng, &[1.0, 2.0, 5.0]) * 1e4,
    ];
    let lives: Vec<f64> = ranges.iter().map(|s| c.cycles(*s)).collect();
    let d: f64 = counts.iter().zip(&lives).map(|(n, l)| n / l).sum();
    let blocks: Vec<String> = ranges
        .iter()
        .zip(&counts)
        .map(|(s, n)| format!("{} million cycles of {} MPa", sig(n / 1e6), sig(*s)))
        .collect();
    let terms: Vec<String> = counts
        .iter()
        .zip(&lives)
        .map(|(n, l)| format!("{}/{}", sig(n / 1e6), n3(l / 1e6)))
        .collect();
    Question::number(
        format!(
            "A welded detail (slope 3, 80 MPa range at two million cycles) takes {}. What is its Miner's sum?",
            blocks.join(", ")
        ),
        d,
        format!(
            "Each range's life is N = 2 million × (80/S)³; D = Σ n/N, in millions of cycles: {} = {}{}",
            terms.join(" + "),
            n3(d),
            if d > 1.0 { ": past 1, it has failed." } else { "." }
        ),
        "",
    )
}

fn narrow_life(rng: &mut dyn Draw) -> Question<FatigueState> {
    let nu0 = pick(rng, &[1.0, 2.0, 5.0, 10.0]);
    let sigma = pick(rng, &[10.0, 15.0, 20.0, 30.0]);
    let c = Curve::default();
    let cube = (2.0 * 2f64.sqrt() * sigma).powi(3);
    let rate = nu0 * cube * gamma(2.5) / c.K();
    Question::number(
        format!(
            "A narrow-band stress at {} Hz, {} MPa RMS, on a welded detail (slope 3, 80 MPa range at two million \
             cycles). By the narrow-band formula, how many days does it last?",
            sig(nu0),
            sig(sigma)
        ),
        1.0 / rate / DAY,
        format!(
            "Each up-crossing is a cycle, its amplitude Rayleigh: the damage a second is ν₀(2√2σ)<sup>b</sup>Γ(1 + \
             b/2)/K = {} × {} × {}/{} = {}, so the life is {} s, {} days.",
            sig(nu0),
            n3(cube),
            n3(gamma(2.5)),
            n3(c.K()),
            n3(rate),
            n3(1.0 / rate),
            n3(1.0 / rate / DAY)
        ),
        "days",
    )
    .setup(state(|t| t.tab = TAB_DAMAGE))
}

fn rainflow_by_hand(rng: &mut dyn Draw) -> Question<FatigueState> {
    let top = pick(rng, &[80.0, 100.0, 120.0]);
    let low = pick(rng, &[20.0, 30.0, 40.0]);
    let high = pick(rng, &[60.0, 70.0]);
    let bottom = pick(rng, &[-40.0, -20.0, 0.0]);
    let fall = sig(bottom).replace('-', "−");
    let (ranges, counts) = rainflow(&[0.0, top, low, high, bottom]);
    let full = ranges
        .iter()
        .zip(&counts)
        .find(|(_, c)| **c == 1.0)
        .map(|(r, _)| *r)
        .expect("a full cycle");
    let mut halves: Vec<f64> = ranges
        .iter()
        .zip(&counts)
        .filter(|(_, c)| **c == 0.5)
        .map(|(r, _)| *r)
        .collect();
    halves.sort_by(f64::total_cmp);
    let halves: Vec<String> = halves.iter().map(|h| n3(*h)).collect();
    Question::number(
        format!(
            "Rainflow-count the stress history 0, {}, {}, {}, {fall} MPa. What range has the one full cycle it finds?",
            sig(top),
            sig(low),
            sig(high)
        ),
        full,
        format!(
            "The ripple {} → {} is no larger than the swing before it, and the fall to {fall} goes past it: it closes \
             a full cycle of {} MPa and is taken out. What's left, 0, {}, {fall}, is two half cycles, {} MPa: the big \
             swing still counted whole.",
            sig(low),
            sig(high),
            n3(full),
            sig(top),
            halves.join(" and ")
        ),
        "MPa",
    )
    .setup(state(|t| {
        t.tab = TAB_RAINFLOW;
        t.speed = 0.02;
    }))
}

fn overload(rng: &mut dyn Draw) -> Question<FatigueState> {
    let high = pick(rng, &[5.0, 10.0, 15.0, 20.0]);
    let b = pick(rng, &[3.0, 4.0, 5.0]);
    let share = 100.0 / (1.0 + high / 100.0).powf(b);
    Question::number(
        format!(
            "The stress on a part turns out {} % higher than designed for, its S–N slope {}. What percentage of the \
             life it was designed for does it have?",
            sig(high),
            sig(b)
        ),
        share,
        format!(
            "The damage goes as S<sup>b</sup>, so the life as S<sup>−b</sup>: 1/{}<sup>{}</sup> = {} %.",
            n3(1.0 + high / 100.0),
            sig(b),
            n3(share)
        ),
        "%",
    )
    .tolerance(0.01)
}

fn second_mode(_rng: &mut dyn Draw) -> Question<FatigueState> {
    Question::choice(
        "A narrow-band stress gains a second mode well apart from the first. Against a rainflow count, the \
         narrow-band formula's damage comes out…"
            .into(),
        0,
        "…too high: it counts every up-crossing as a cycle of the whole σ's Rayleigh, but many of the crossings are \
         small ripples of one mode riding on the other's swing."
            .into(),
        &strings(&["Too high", "About right", "Too low"]),
        &[
            "",
            "The narrow-band formula counts every up-crossing as a cycle of the whole σ, but many are small ripples \
             on the slow swing: it counts too much.",
            "It errs the other way: counting every crossing as a large cycle overcounts the damage.",
        ],
    )
    .predict(state(|t| {
        t.payload = 2.0;
        t.tab = TAB_DAMAGE;
    }))
}

fn steep_slope(_rng: &mut dyn Draw) -> Question<FatigueState> {
    Question::choice(
        "On a steep S–N curve (slope 5 or more), which of a random stress's cycles do most of the damage?".into(),
        0,
        "The few largest: each cycle's damage goes as S⁵, so a range twice as large does 32 times the damage (the \
         Ranges tab's damage weighting)."
            .into(),
        &strings(&[
            "The few largest",
            "The many small ones",
            "The ones near the RMS, evenly",
        ]),
        &[
            "",
            "Small cycles are many, but each does damage as S<sup>5</sup>: half the range does 1/32 of the damage.",
            "The damage per cycle grows as S<sup>5</sup>, so it's weighted hard toward the largest, rarest ranges, \
             far above the RMS.",
        ],
    )
    .predict(state(|t| {
        t.b = 5.0;
        t.tab = TAB_RANGES;
    }))
}

fn short_record(_rng: &mut dyn Draw) -> Question<FatigueState> {
    Question::choice(
        "Only 20 s of the stress is counted, on a slope of 5. What does its rainflow damage do, from one 20 s \
         stretch to the next?"
            .into(),
        0,
        "It scatters widely: a few large cycles do most of the damage, and 20 s may or may not catch them. The \
         spectral methods give one number: the long run's."
            .into(),
        &strings(&[
            "It scatters widely",
            "It stays within a few percent",
            "It's always low",
            "It's always high",
        ]),
        &[
            "",
            "A few large cycles do most of the damage, and 20 s may or may not catch them: the scatter is wide.",
            "It's low when the stretch misses the large cycles and high when it catches one: it scatters both ways.",
            "It's low when the stretch misses the large cycles and high when it catches one: it scatters both ways.",
        ],
    )
    .predict(state(|t| {
        t.b = 5.0;
        t.tab = TAB_DAMAGE;
    }))
}

fn damping_spec(rng: &mut dyn Draw) -> Question<FatigueState> {
    let base = FatigueState::default();
    let zd = pick(rng, &[3.0, 4.0, 5.0, 6.0]);
    let at_zd = hours(&state(|t| t.zeta = zd));
    let target = rounded(at_zd / 1.1, 2);
    let most = rounded(1.25 * zd, 2);
    let given = base.clone();
    let goal = Box::new(move |s: &FatigueState| {
        vec![
            kept("The shaking's level", s.level, given.level, "g²/Hz"),
            kept("The bracket's mass", s.arm, given.arm, "kg"),
            kept("The payload", s.payload, given.payload, "kg"),
            kept("The root's stiffness", s.k_arm, given.k_arm, "kN/m"),
            kept("The mount's stiffness", s.k_mount, given.k_mount, "kN/m"),
            kept("The slope", s.b, given.b, ""),
            kept("S<sub>ref</sub>", s.s_ref, given.s_ref, "MPa"),
            at_most("The damping", s.zeta, most, "%"),
            at_least("Dirlik's life", hours(s), target, "hours"),
        ]
    });
    Question::spec(
        format!(
            "The bracket as it opens (a welded detail, slope 3, 80 MPa at two million cycles) lasts {} hours by \
             Dirlik. Raise its damping, no more than {} %, so that Dirlik's life is {} hours or more.",
            number(hours(&base), 2),
            n3(most),
            number(target, 2)
        ),
        format!(
            "The RMS stress falls as 1/√ζ (Miles), so the damage as ζ<sup>−1.5</sup>, a little less with the \
             payload's mode in: {} % gives {} hours.",
            sig(zd),
            n3(at_zd)
        ),
        state(|t| t.tab = TAB_DAMAGE),
        goal,
        state(|t| {
            t.zeta = zd;
            t.tab = TAB_DAMAGE;
        }),
    )
}
