//! Substructuring's practice problems, as `course/cms_trials.py`'s `PROBLEMS`: each question's numbers printed round,
//! its answer worked from them as printed. The chain is the course's uniform one: 1 kg masses on 400 N/m springs, so
//! √(k/m) = 20 rad/s.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/cms_problems.json`, made from the Python's draws. A problem's title, hint and figure are the
//! export's (`native/data/cms_page.json`).

use std::cell::RefCell;
use std::collections::HashMap;

use crate::chain::ChainSystem;
use crate::cms_views::{CB, CmsTrial, SUB_NAMES, TAB_BASIS, TAB_MATRICES, TAB_RECOVERY, chain};
use crate::forcing::ForceKind;
use crate::modal::modal_analysis;
use crate::oscillator::TWO_PI;
use crate::practice::{Draw, Problem, Question, Requirement, at_most, number, pick};
use crate::substructure::{compare_modes, component_mode_synthesis, kept_ranges, method_name};
use crate::text;

const ROOT: f64 = 20.0; // √(k/m), rad/s

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<CmsTrial>; 12] = [
    Problem {
        key: "reduced-dofs",
        make: reduced_dofs,
    },
    Problem {
        key: "guyan-frequency",
        make: guyan_frequency,
    },
    Problem {
        key: "guyan-error",
        make: guyan_error,
    },
    Problem {
        key: "fixed-mode",
        make: fixed_mode,
    },
    Problem {
        key: "upper-bound",
        make: upper_bound,
    },
    Problem {
        key: "all-modes",
        make: all_modes,
    },
    Problem {
        key: "late-cut",
        make: late_cut,
    },
    Problem {
        key: "rubin-one",
        make: rubin_one,
    },
    Problem {
        key: "macneal-all",
        make: macneal_all,
    },
    Problem {
        key: "floating-parts",
        make: floating_parts,
    },
    Problem {
        key: "recovered-force",
        make: recovered_force,
    },
    Problem {
        key: "fewest-spec",
        make: fewest_spec,
    },
];

/// The practice module's `number(x)`: 3 figures.
fn n3(x: f64) -> String {
    number(x, 3)
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn state(interfaces: &[usize], kept: &[usize]) -> CmsTrial {
    CmsTrial {
        interfaces: interfaces.to_vec(),
        kept: kept.to_vec(),
        ..CmsTrial::default()
    }
}

fn uniform(n: usize) -> ChainSystem {
    ChainSystem::uniform(n, 1.0, 400.0, 2.0).expect("a chain")
}

fn reduced_dofs(rng: &mut dyn Draw) -> Question<CmsTrial> {
    let count = pick(rng, &[1.0, 2.0]) as usize;
    let mut cuts: Vec<usize> = rng.choose(6, count).iter().map(|i| i + 1).collect();
    cuts.sort_unstable();
    let system = uniform(8);
    let ranges = kept_ranges(&system, &cuts, CB).expect("the ranges");
    let kept: Vec<usize> = ranges.iter().map(|&(_, hi)| rng.below(hi + 1)).collect();
    let model = component_mode_synthesis(&system, &cuts, &kept, CB).expect("a model");
    let at: Vec<String> = cuts.iter().map(|c| format!("m{}", c + 1)).collect();
    let each: Vec<String> = kept
        .iter()
        .enumerate()
        .map(|(s, k)| format!("{k} in {}", SUB_NAMES[s]))
        .collect();
    let n_red = model.n_red();
    Question::number(
        format!(
            "The 8-mass chain is cut at {} and reduced by Craig–Bampton, keeping {}. How many coordinates has the \
             reduced model?",
            at.join(" and "),
            each.join(", ")
        ),
        n_red as f64,
        format!(
            "The boundary DOFs stay: the {} interface{} and the tip, {}; each kept fixed-interface mode adds one modal \
             coordinate, {}: {n_red} in all, against 8.",
            cuts.len(),
            if cuts.len() > 1 { "s" } else { "" },
            cuts.len() + 1,
            kept.iter().sum::<usize>()
        ),
        "coordinates",
    )
    .tolerance(0.01)
    .setup(state(&cuts, &kept))
}

/// The uniform chain's Guyan frequency (Hz) with only the tip kept: k/n over Σ m(i/n)² (`_guyan`).
fn guyan(n: f64) -> f64 {
    ((400.0 / n) / ((n + 1.0) * (2.0 * n + 1.0) / (6.0 * n))).sqrt() / TWO_PI
}

fn guyan_frequency(rng: &mut dyn Draw) -> Question<CmsTrial> {
    let n = pick(rng, &[3.0, 4.0, 5.0, 6.0, 8.0]);
    let f = guyan(n);
    let mass = (n + 1.0) * (2.0 * n + 1.0) / (6.0 * n);
    let n_int = n as usize;
    Question::number(
        format!(
            "A chain of {n_int} masses of 1 kg on {n_int} springs of 400 N/m, fixed at the ground, is reduced by Guyan \
             to its tip alone (no cut, no modes kept). At what frequency is its one mode?"
        ),
        f,
        format!(
            "The constraint mode is the static shape under a tip force, a straight line x<sub>i</sub> = i/{n_int}: the \
             tip sees the springs in series, k/{n_int} = {} N/m, and a mass Σ m(i/{n_int})² = (n + 1)(2n + 1)/6n = {} \
             kg. f = √({}/{})/2π = {} Hz: Rayleigh's quotient with a straight line.",
            n3(400.0 / n),
            n3(mass),
            n3(400.0 / n),
            n3(mass),
            n3(f)
        ),
        "Hz",
    )
    .setup(CmsTrial {
        kept: vec![0],
        tab: TAB_BASIS,
        ..CmsTrial::default().with_chain(chain(n_int, false))
    })
}

fn guyan_error(rng: &mut dyn Draw) -> Question<CmsTrial> {
    let n = pick(rng, &[3.0, 4.0, 5.0, 6.0, 8.0]);
    let f = guyan(n);
    let truth = 2.0 * ROOT * (std::f64::consts::PI / (2.0 * (2.0 * n + 1.0))).sin() / TWO_PI;
    let error = 100.0 * (f / truth - 1.0);
    let n_int = n as usize;
    Question::number(
        format!(
            "The same chain of {n_int} masses (1 kg, 400 N/m), reduced by Guyan to its tip. By how many percent is its \
             frequency above the chain's first mode?"
        ),
        error,
        format!(
            "Guyan gives {} Hz (k/{n_int} over Σ m(i/{n_int})²). A uniform fixed–free chain's modes are \
             ω<sub>j</sub> = 2√(k/m) sin((2j − 1)π/2(2n + 1)), so f<sub>1</sub> = 40 sin(π/{})/2π = {} Hz: Guyan is {} \
             % high, and never low.",
            n3(f),
            2 * (2 * n_int + 1),
            n3(truth),
            n3(error)
        ),
        "%",
    )
    .tolerance(0.03)
    .setup(CmsTrial {
        kept: vec![0],
        ..CmsTrial::default().with_chain(chain(n_int, false))
    })
}

fn fixed_mode(rng: &mut dyn Draw) -> Question<CmsTrial> {
    let cut = pick(rng, &[3.0, 4.0, 5.0, 6.0]) as usize; // the interface mass, 1-based
    let side = pick(rng, &[0.0, 1.0]) as usize;
    let inner = if side == 0 { cut - 1 } else { 7 - cut };
    let w = 2.0 * ROOT * (std::f64::consts::PI / (2.0 * (inner as f64 + 1.0))).sin();
    let held = if side == 0 {
        format!("the ground and m{cut}")
    } else {
        format!("m{cut} and the tip")
    };
    Question::number(
        format!(
            "The 8-mass chain (1 kg, 400 N/m) is cut at m{cut} for Craig–Bampton. At what frequency is substructure \
             {}'s first fixed-interface mode?",
            SUB_NAMES[side]
        ),
        w / TWO_PI,
        format!(
            "{}'s interior is the {inner} mass{} between {held}, both held: a fixed–fixed chain, ω<sub>j</sub> = 2√(k/m) \
             sin(jπ/2(p + 1)) with p = {inner}: ω₁ = 40 sin(π/{}) = {} rad/s, {} Hz.",
            SUB_NAMES[side],
            if inner > 1 { "es" } else { "" },
            2 * (inner + 1),
            n3(w),
            n3(w / TWO_PI)
        ),
        "Hz",
    )
    .setup(state(&[cut - 1], &[1]))
}

fn upper_bound(_rng: &mut dyn Draw) -> Question<CmsTrial> {
    Question::choice(
        "The 8-mass chain cut at m4, one fixed-interface mode kept in each half. How do the reduced model's \
         frequencies compare with the chain's?"
            .into(),
        0,
        "Each is at or above the true one (0.02 % up to 7 % here): Craig–Bampton is a Rayleigh–Ritz projection, so it \
         can only stiffen."
            .into(),
        &strings(&[
            "Each at or above the true one",
            "Each at or below",
            "Some above, some below",
        ]),
        &[
            "",
            "Craig–Bampton is a Rayleigh–Ritz projection: restricting the motion can only stiffen, never soften.",
            "A Rayleigh–Ritz model's frequencies are each at or above the true one they stand for, every one.",
        ],
    )
    .predict(state(&[3], &[1]))
}

fn all_modes(_rng: &mut dyn Draw) -> Question<CmsTrial> {
    Question::choice(
        "Cut at m4, Craig–Bampton keeps every fixed-interface mode of both halves. How far off are its frequencies?"
            .into(),
        0,
        "Not at all: the basis then spans every motion the chain has, so it's the same model in other coordinates, \
         however different its matrices look."
            .into(),
        &strings(&["They're exact", "Within a percent", "A few percent high"]),
        &[
            "",
            "With every mode kept the basis spans every motion the chain has: it's the same model in other \
             coordinates, exact.",
            "The error comes from the modes left out; with none left out there's nothing to stiffen it.",
        ],
    )
    .predict(CmsTrial {
        tab: TAB_MATRICES,
        ..state(&[3], &[8])
    })
}

fn macneal_all(_rng: &mut dyn Draw) -> Question<CmsTrial> {
    Question::choice(
        "Cut at m4, MacNeal's method keeps every free-interface mode of both halves. Is the reduced model exact?".into(),
        0,
        "No: MacNeal's residual flexibility has no mass, so the boundary DOFs carry no inertia, and the model has only \
         six modes (mode 5 is 3.9 % high, mode 6 66 %). Rubin, which keeps the residual mass, is exact here."
            .into(),
        &strings(&["No: it drops the boundary's inertia", "Yes, as Craig–Bampton would be"]),
        &[
            "",
            "MacNeal's residual flexibility has no mass, so the boundary carries no inertia and the model has fewer \
             modes than the chain: it isn't exact (Rubin's, with the residual mass, is).",
        ],
    )
    .predict(CmsTrial {
        method: "macneal".into(),
        ..state(&[3], &[8])
    })
}

fn late_cut(_rng: &mut dyn Draw) -> Question<CmsTrial> {
    Question::choice(
        "The interface moves to m7 (B is just the last spring), and A keeps only one fixed-interface mode. How good is \
         mode 3?"
            .into(),
        0,
        "Badly off, 51 % high (MAC 0.27): B has no interior, so all the reduction is in A, and one mode can't describe \
         the third mode across A's six interior masses. Keep three in A and modes 1 to 4 are within 0.2 %."
            .into(),
        &strings(&["Badly off", "Within a percent", "Exact"]),
        &[
            "",
            "B has no interior, so all the reduction is in A, and one mode of A's six interior masses can't describe \
             mode 3.",
            "Exact needs every interior mode kept, and A keeps one of its six.",
        ],
    )
    .predict(state(&[6], &[1, 0]))
}

fn rubin_one(_rng: &mut dyn Draw) -> Question<CmsTrial> {
    Question::choice(
        "The 8-mass chain, uncut, reduced by Rubin's method with one free-interface mode kept. How good is its first \
         frequency?"
            .into(),
        0,
        "Exact: with no cut, the only substructure's free-interface modes are the chain's own modes, so the one kept is \
         mode 1 itself. The residual flexibility gets the statics right, not the next mode: mode 2 is 16 % high."
            .into(),
        &strings(&["Exact", "Within a percent", "A few percent high"]),
        &[
            "",
            "Uncut, the free-interface modes are the chain's own modes: the one kept is mode 1 itself, exact.",
            "Rubin's kept mode is the chain's mode 1 itself here, so nothing is held to the wrong shape.",
        ],
    )
    .predict(CmsTrial {
        method: "rubin".into(),
        ..state(&[], &[1])
    })
}

fn floating_parts(_rng: &mut dyn Draw) -> Question<CmsTrial> {
    Question::choice(
        "The 8-mass chain with k<sub>1</sub> = k<sub>2</sub> = 0, so m1 and m2 hang on the rest, cut at m4. Which \
         method can't reduce it?"
            .into(),
        0,
        "Craig–Bampton: it holds A's boundary and asks for A's modes, but with m4 held m1 and m2 still float, so \
         K<sub>ii</sub> is singular. The free-interface methods just find more rigid-body modes in A, and keep them."
            .into(),
        &strings(&["Craig–Bampton", "Rubin", "None: all three work"]),
        &[
            "",
            "Free-interface methods expect a floating part: its rigid-body modes are kept, as B's always are.",
            "Craig–Bampton's fixed-interface modes need A to stand with its boundary held, and m1 and m2 don't.",
        ],
    )
    .predict(CmsTrial {
        interfaces: vec![3],
        method: "rubin".into(),
        ..CmsTrial::default().with_chain(chain(8, true))
    })
}

fn recovered_force(_rng: &mut dyn Draw) -> Question<CmsTrial> {
    Question::choice(
        "Cut at m4, two modes kept each side, driven at the chain's mode 4. Which does the coupled model recover worse: \
         m2's displacement, or the force in spring k<sub>2</sub>?"
            .into(),
        0,
        "The force, off by nearly 40 % where x<sub>2</sub> is off by about 15 %: a force is a difference of \
         displacements, which brings out the truncated higher modes. The enhanced recovery puts them back."
            .into(),
        &strings(&["The force in k2", "m2's displacement", "Both about the same"]),
        &[
            "",
            "A spring's force is the difference of its ends' displacements, which weights the short, truncated modes \
             more: it's the worse of the two.",
            "Differencing two displacements brings out the higher modes the model left out, so the force is worse.",
        ],
    )
    .predict(CmsTrial {
        tab: TAB_RECOVERY,
        force: Some(ForceKind::Harmonic),
        tune: 4,
        ..state(&[3], &[2])
    })
}

type Fewest = (usize, Vec<usize>, Vec<usize>);

thread_local! {
    static FEWEST: RefCell<HashMap<(usize, u64), Fewest>> = RefCell::new(HashMap::new());
}

/// The fewest Craig–Bampton coordinates that keep the 8-mass chain's first `modes` modes within `worst` %, up to two
/// cuts: (count, cuts, kept) (`_fewest`, worked out once).
fn fewest(modes: usize, worst: f64) -> Fewest {
    let key = (modes, worst.to_bits());
    if let Some(found) = FEWEST.with(|c| c.borrow().get(&key).cloned()) {
        return found;
    }
    let system = uniform(8);
    let full = modal_analysis(&system).expect("the modes");
    let mut cutsets: Vec<Vec<usize>> = vec![Vec::new()];
    cutsets.extend((0..7).map(|a| vec![a]));
    for a in 0..7 {
        for b in a + 1..7 {
            cutsets.push(vec![a, b]);
        }
    }
    let mut best: Option<Fewest> = None;
    for cuts in &cutsets {
        let ranges = kept_ranges(&system, cuts, CB).expect("the ranges");
        // every kept count in turn, the last substructure's fastest (`itertools.product`)
        let mut kept: Vec<usize> = ranges.iter().map(|r| r.0).collect();
        loop {
            let model = component_mode_synthesis(&system, cuts, &kept, CB).expect("a model");
            let comparisons = compare_modes(&model, &full);
            let fine = comparisons
                .iter()
                .take(modes)
                .all(|c| c.error().is_some_and(|e| 100.0 * e <= worst));
            if fine && best.as_ref().is_none_or(|b| model.n_red() < b.0) {
                best = Some((model.n_red(), cuts.clone(), kept.clone()));
            }
            let Some(s) = (0..kept.len()).rev().find(|&s| kept[s] < ranges[s].1) else {
                break;
            };
            kept[s] += 1;
            for (k, r) in kept.iter_mut().zip(&ranges).skip(s + 1) {
                *k = r.0;
            }
        }
    }
    let best = best.expect("a reduction that will do");
    FEWEST.with(|c| c.borrow_mut().insert(key, best.clone()));
    best
}

fn fewest_spec(rng: &mut dyn Draw) -> Question<CmsTrial> {
    let modes = pick(rng, &[2.0, 3.0, 4.0]) as usize;
    let worst = pick(rng, &[0.1, 0.5, 1.0]);
    let (count, cuts, kept) = fewest(modes, worst);
    let goal = Box::new(move |t: &CmsTrial| -> Vec<Requirement> {
        let system = t.system();
        let is_uniform = system.same_as(&uniform(8));
        let ranges = kept_ranges(&system, &t.interfaces, &t.method).unwrap_or_default();
        let wanted: Vec<usize> = t
            .kept_in(ranges.len())
            .iter()
            .zip(&ranges)
            .map(|(&k, &(lo, hi))| k.clamp(lo, hi))
            .collect();
        let (error, n_red) = match component_mode_synthesis(&system, &t.interfaces, &wanted, &t.method) {
            Ok(model) => {
                let full = modal_analysis(&system).expect("the modes");
                let errors: Vec<Option<f64>> = compare_modes(&model, &full)
                    .iter()
                    .take(modes)
                    .map(|c| c.error())
                    .collect();
                let known: Vec<f64> = errors.iter().flatten().copied().collect();
                let error = if known.len() < errors.len() {
                    f64::INFINITY
                } else {
                    100.0 * known.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                };
                (error, model.n_red() as f64)
            }
            Err(_) => (f64::INFINITY, f64::INFINITY),
        };
        let n = system.n();
        vec![
            Requirement {
                wanted: "The 8-mass chain, as the Simulation page's trials set it".into(),
                now: format!("{n} masses{}", if is_uniform || n != 8 { "" } else { ", changed" }),
                met: is_uniform,
                given: false,
            },
            Requirement {
                wanted: "Craig–Bampton".into(),
                now: method_name(&t.method).into(),
                met: t.method == CB,
                given: false,
            },
            at_most(&format!("Modes 1 to {modes}'s largest error"), error, worst, "%"),
            at_most("The reduced model's coordinates", n_red, count as f64, ""),
        ]
    });
    let design = if cuts.is_empty() {
        format!("no cut, keeping {} modes,", kept[0])
    } else {
        let each: Vec<String> = kept
            .iter()
            .enumerate()
            .map(|(s, k)| format!("{k} in {}", SUB_NAMES[s]))
            .collect();
        let at: Vec<String> = cuts.iter().map(|c| format!("m{}", c + 1)).collect();
        format!("cut at {}, keeping {},", at.join(" and "), each.join(", "))
    };
    Question::spec(
        format!(
            "Reduce the 8-mass chain by Craig–Bampton (cut it where you like, keep what modes you like) so that its \
             first {modes} modes are within {} %, with no more than {count} coordinates.",
            text::number(worst, 6)
        ),
        format!(
            "Each cut adds a boundary coordinate that a kept mode could have used, so cutting rarely pays here: {design} \
             is {count} coordinates (the fewest with up to two cuts). A cut can pay where it leaves a substructure \
             with no interior, as one at m7 does."
        ),
        state(&[], &[0]),
        goal,
        state(&cuts, &kept),
    )
}
