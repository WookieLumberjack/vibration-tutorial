//! FRF matrix's practice problems, as `course/frf_trials.py`'s `PROBLEMS`: each question's numbers printed round, its
//! answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/frf_problems.json`, made from the Python's draws. A problem's title, hint and figure are the
//! export's (`native/data/frf_page.json`).

use std::f64::consts::PI;

use faer::Mat as FMat;
use faer::linalg::solvers::Solve;

use crate::chain::ChainSystem;
use crate::force_id::{Method, Output, Shape};
use crate::frf_forces::identify;
use crate::frf_views::{Expansion, FrfTrial, Quantity};
use crate::modal::modal_analysis;
use crate::practice::{Draw, Problem, Question, Requirement, at_most, kept, number, pick};
use crate::text;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<FrfTrial>; 13] = [
    Problem {
        key: "static-compliance",
        make: static_compliance,
    },
    Problem {
        key: "mode-share",
        make: mode_share,
    },
    Problem {
        key: "accelerance-limit",
        make: accelerance_limit,
    },
    Problem {
        key: "antiresonance",
        make: antiresonance,
    },
    Problem {
        key: "count-dips",
        make: count_dips,
    },
    Problem {
        key: "mobility",
        make: mobility,
    },
    Problem {
        key: "reciprocity",
        make: reciprocity,
    },
    Problem {
        key: "truncated-static",
        make: truncated_static,
    },
    Problem {
        key: "driving-point-dips",
        make: driving_point_dips,
    },
    Problem {
        key: "neighbor-signs",
        make: neighbor_signs,
    },
    Problem {
        key: "truncation-spec",
        make: truncation_spec,
    },
    Problem {
        key: "filter-factor",
        make: filter_factor,
    },
    Problem {
        key: "identify-spec",
        make: identify_spec,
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

fn cell(output: usize, input: usize) -> FrfTrial {
    FrfTrial {
        output,
        inputs: vec![input],
        ..FrfTrial::default()
    }
}

/// Each mode's share of the uniform 4-mass chain's static compliance H_jk(0) = (K⁻¹)_jk, in %, a node's 0
/// (`static_shares`).
pub fn static_shares(j: usize, k: usize) -> Vec<f64> {
    let system = ChainSystem::uniform(4, 1.0, 400.0, 2.0).expect("the default chain");
    let (_, _, kk) = system.matrices();
    let n = system.n();
    let inv = FMat::<f64>::from_fn(n, n, |a, b| kk.at(a, b))
        .partial_piv_lu()
        .solve(FMat::<f64>::identity(n, n));
    let flexibility = inv[(j, k)];
    modal_analysis(&system)
        .expect("the uniform chain's modes")
        .modes
        .iter()
        .map(|m| {
            let phi = &m.shape_mass_normalized;
            let share = 100.0 * phi[j] * phi[k] / (m.omega_n * m.omega_n) / flexibility;
            if share.abs() < 1e-9 { 0.0 } else { share } // a node's share is round-off
        })
        .collect()
}

/// Two indices drawn as `sorted(rng.integers(low, low + n, 2))`.
fn two_sorted(rng: &mut dyn Draw, low: usize, n: usize) -> (usize, usize) {
    let (a, b) = (low + rng.below(n), low + rng.below(n));
    (a.min(b), a.max(b))
}

fn static_compliance(rng: &mut dyn Draw) -> Question<FrfTrial> {
    let (j, k) = two_sorted(rng, 0, 4);
    let h = (j + 1) as f64 / 400.0;
    Question::number(
        format!(
            "The default chain: four 1 kg masses on four 400 N/m springs, the first to the ground. A steady force at \
             m{}: how far does m{} move per newton?",
            k + 1,
            j + 1
        ),
        1e3 * h,
        format!(
            "Statically only the springs between the ground and the force stretch, each by the whole force; m{} sits \
             above {} of them: (K⁻¹)<sub>{}{}</sub> = min(j, k)/k = {}/400 = {} mm/N (Maxwell: the same either way \
             round).",
            j + 1,
            j + 1,
            j + 1,
            k + 1,
            j + 1,
            n3(1e3 * h)
        ),
        "mm/N",
    )
    .setup(FrfTrial {
        quantity: Quantity::Real,
        ..cell(j, k)
    })
}

fn mode_share(rng: &mut dyn Draw) -> Question<FrfTrial> {
    let r = pick(rng, &[1.0, 2.0, 3.0]) as usize;
    let j = pick(rng, &[0.0, 3.0]) as usize;
    let share = static_shares(j, j)[r - 1];
    Question::number(
        format!(
            "In the default four-mass chain, what share of m{}'s static compliance H<sub>{}{}</sub>(0) does mode {r} \
             hold?",
            j + 1,
            j + 1,
            j + 1
        ),
        share,
        format!(
            "H<sub>jj</sub>(0) = Σ φ<sub>jr</sub>²/ω<sub>r</sub>², so mode {r}'s share is φ<sub>{}{r}</sub>²/ω<sub>{r}\
             </sub>² over (K⁻¹)<sub>{}{}</sub> = {}/400: {} %. The large plot's header lists every mode's.",
            j + 1,
            j + 1,
            j + 1,
            j + 1,
            n3(share)
        ),
        "%",
    )
    .setup(FrfTrial {
        quantity: Quantity::Real,
        expansion: Expansion::Classical,
        ..cell(j, j)
    })
}

fn accelerance_limit(rng: &mut dyn Draw) -> Question<FrfTrial> {
    let m = pick(rng, &[0.5, 1.0, 2.0, 5.0, 10.0]);
    Question::number(
        format!(
            "A force pushes a {} kg mass in a chain of springs and masses. What does its driving-point accelerance \
             level off at, far above every mode?",
            sig(m, 6)
        ),
        1.0 / m,
        format!(
            "Far above the modes the springs can't keep up and the mass is pushed alone: ẍ = F/m, so \
             −Ω²H<sub>jj</sub> → 1/m = {} 1/kg.",
            n3(1.0 / m)
        ),
        "1/kg",
    )
}

fn antiresonance(rng: &mut dyn Draw) -> Question<FrfTrial> {
    let m2 = pick(rng, &[0.5, 1.0, 2.0]);
    let k2 = pick(rng, &[100.0, 200.0, 400.0, 800.0]);
    let f = (k2 / m2).sqrt() / (2.0 * PI);
    Question::number(
        format!(
            "Two masses: m<sub>1</sub> on a spring to the ground, and m<sub>2</sub> = {} kg on k<sub>2</sub> = {} N/m \
             to m<sub>1</sub>. At what frequency does the driving-point FRF H<sub>11</sub> have its antiresonance?",
            sig(m2, 6),
            sig(k2, 6)
        ),
        f,
        format!(
            "At an antiresonance m<sub>1</sub> stands still under the force: the chain beyond it vibrates on its own, \
             m<sub>2</sub> on k<sub>2</sub> with m<sub>1</sub> held, √(k<sub>2</sub>/m<sub>2</sub>)/2π = {} Hz. It's \
             an absorber, whatever m<sub>1</sub> and k<sub>1</sub> are.",
            n3(f)
        ),
        "Hz",
    )
}

fn count_dips(rng: &mut dyn Draw) -> Question<FrfTrial> {
    let n = pick(rng, &[3.0, 4.0, 5.0, 6.0]) as usize;
    let (j, k) = loop {
        let (j, k) = two_sorted(rng, 1, n);
        if (j - 1) + (n - k) > 0 {
            break (j, k);
        }
    };
    let count = (j - 1) + (n - k);
    let q = Question::number(
        format!(
            "An undamped chain of {n} masses, the first on a spring to the ground. How many antiresonances does \
             H<sub>{j}{k}</sub> have?"
        ),
        count as f64,
        format!(
            "One for each mass outside the stretch from m{j} to m{k}: the pieces of chain beyond it, with m{j} and \
             m{k} held, have their own natural frequencies. ({j} − 1) + ({n} − {k}) = {count}."
        ),
        "",
    )
    .tolerance(0.01);
    if n == 4 { q.setup(cell(j - 1, k - 1)) } else { q }
}

fn mobility(rng: &mut dyn Draw) -> Question<FrfTrial> {
    let h = pick(rng, &[0.1, 0.2, 0.5, 1.0, 2.0]);
    let f = pick(rng, &[2.0, 5.0, 10.0, 20.0]);
    let v = 2.0 * PI * f * 1e-3 * h;
    Question::number(
        format!(
            "A receptance measures {} mm/N at {} Hz. What is the mobility there?",
            sig(h, 6),
            sig(f, 6)
        ),
        v,
        format!(
            "For harmonic motion velocity is iΩ times displacement: |iΩH| = 2π × {} × {} = {} m/(N·s).",
            sig(f, 6),
            n3(1e-3 * h),
            n3(v)
        ),
        "m/(N·s)",
    )
}

fn reciprocity(rng: &mut dyn Draw) -> Question<FrfTrial> {
    let picked = rng.choose(4, 2);
    let (j, k) = (picked[0].min(picked[1]), picked[0].max(picked[1]));
    Question::choice(
        format!(
            "m{} is pushed and m{} measured, then m{} pushed and m{} measured. How do the two FRFs compare?",
            k + 1,
            j + 1,
            j + 1,
            k + 1
        ),
        0,
        "They are identical, magnitude and phase (Maxwell–Betti): M, C and K are symmetric, so H is.".into(),
        &strings(&["Identical", "The same magnitude, phases opposite", "Different"]),
        &[
            "",
            "Reciprocity holds for the phase too: H<sub>jk</sub> = H<sub>kj</sub> as complex numbers, as M, C and K \
             are symmetric.",
            "M, C and K are symmetric, so H is: pushing at one point and measuring at the other gives the same as the \
             other way round (Maxwell–Betti).",
        ],
    )
    .predict(cell(j, k))
}

fn truncated_static(_rng: &mut dyn Draw) -> Question<FrfTrial> {
    Question::choice(
        "A driving-point FRF is summed from every mode but the highest. At low frequency, how does the sum compare \
         with the full FRF?"
            .into(),
        0,
        "Too small: at a driving point every mode's term starts positive (φ<sub>jr</sub>²/ω<sub>r</sub>²), so \
         leaving one out loses its share of the static compliance, its residual flexibility."
            .into(),
        &strings(&["Too small", "Too large", "The same"]),
        &[
            "",
            "At a driving point every mode's term starts positive at low frequency, φ<sub>jr</sub>²/ω<sub>r</sub>²: \
             leaving one out can only take some away.",
            "The highest mode still adds φ<sub>jr</sub>²/ω<sub>r</sub>² to the static compliance: without it the sum \
             falls short by that, its residual flexibility.",
        ],
    )
    .predict(FrfTrial {
        quantity: Quantity::Real,
        unticked: vec![4],
        expansion: Expansion::Classical,
        ..cell(0, 0)
    })
}

fn driving_point_dips(_rng: &mut dyn Draw) -> Question<FrfTrial> {
    Question::choice(
        "Between two neighboring resonances of an undamped driving-point FRF, what is there?".into(),
        0,
        "Always an antiresonance: both modes' constants φ<sub>jr</sub>² are positive, and between the peaks the lower \
         is already mass-like and the upper still spring-like, so they cancel somewhere. (Damped, a dip squeezed \
         between two close peaks can wash out to a shoulder, as H22's at 5.15 Hz does.)"
            .into(),
        &strings(&["Always an antiresonance", "Sometimes one, sometimes not", "Never one"]),
        &[
            "",
            "That's a transfer FRF, whose modes' constants can have either sign. At a driving point they're all \
             positive, φ<sub>jr</sub>², so neighboring modes always cancel between their peaks.",
            "Between two peaks the lower mode is mass-like and the upper spring-like, opposite in sign; with both \
             constants positive they cancel somewhere.",
        ],
    )
    .predict(cell(1, 1))
}

fn neighbor_signs(_rng: &mut dyn Draw) -> Question<FrfTrial> {
    Question::choice(
        "Between two neighboring peaks of an undamped FRF, the two modes' constants φ<sub>jr</sub>φ<sub>kr</sub> have \
         opposite signs. How many antiresonances can lie between the peaks?"
            .into(),
        0,
        "None or two: just above the lower peak and just below the upper one the sum is on the same side of zero, so \
         it crosses an even number of times. Most often none; the other modes can make it two."
            .into(),
        &strings(&["None or two", "Always none", "Exactly one"]),
        &[
            "",
            "Usually none, but the other modes can pull the sum through zero and back: two. Try k1 = 200 N/m and H23.",
            "One crossing takes the sum from one side of zero to the other, which takes constants of the same sign. \
             With opposite signs it crosses an even number of times.",
        ],
    )
    .predict(FrfTrial {
        stiffness: vec![200.0, 400.0, 400.0, 400.0],
        tab: 1,
        ..cell(1, 2)
    })
}

/// Every subset of the four modes, by size, each size in `itertools.combinations` order.
fn subsets() -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    for size in 1..=4usize {
        for mask in 0u32..16 {
            if mask.count_ones() as usize == size {
                out.push((0..4).filter(|r| mask & (1 << r) != 0).collect::<Vec<usize>>());
            }
        }
    }
    // combinations come in lexicographic order of their indices
    out.sort_by(|a, b| a.len().cmp(&b.len()).then(a.cmp(b)));
    out
}

fn truncation_spec(rng: &mut dyn Draw) -> Question<FrfTrial> {
    const CELLS: [(usize, usize); 7] = [(0, 0), (1, 1), (0, 1), (1, 3), (2, 2), (3, 3), (0, 3)];
    let (j, k, most, shares, best) = loop {
        let (j, k) = CELLS[rng.below(CELLS.len())];
        let most = pick(rng, &[2.0, 5.0, 10.0]);
        let shares = static_shares(j, k);
        let key = |c: &Vec<usize>| -> (bool, usize) {
            let sum: f64 = c.iter().map(|&r| shares[r]).sum();
            ((100.0 - sum).abs() > most, c.len())
        };
        let mut best: Option<Vec<usize>> = None;
        for c in subsets() {
            if best.as_ref().is_none_or(|b| key(&c) < key(b)) {
                best = Some(c);
            }
        }
        let best = best.expect("subsets");
        if best.len() < 4 {
            break (j, k, most, shares, best);
        }
    };
    let fewest = best.len();
    let goal_shares = shares.clone();
    let goal = Box::new(move |t: &FrfTrial| -> Vec<Requirement> {
        let kept_modes: Vec<usize> = (0..4).filter(|r| !t.unticked.contains(&(r + 1))).collect();
        let mut error = (100.0 - kept_modes.iter().map(|&r| goal_shares[r]).sum::<f64>()).abs();
        if error < 1e-9 {
            error = 0.0; // every mode ticked: the shares' sum is 100 % to round-off
        }
        let inputs: Vec<String> = t.inputs.iter().map(|i| (i + 1).to_string()).collect();
        vec![
            Requirement {
                wanted: format!("The cell H<sub>{}{}</sub>", j + 1, k + 1),
                now: format!("H{}{}", t.output + 1, inputs.join("+")),
                met: t.output == j && t.inputs == [k],
                given: false,
            },
            at_most("Modes ticked", kept_modes.len() as f64, fewest as f64, ""),
            at_most("The static compliance's error", error, most, "%"),
        ]
    });
    let kept_text: Vec<String> = best.iter().map(|r| (r + 1).to_string()).collect();
    let each: Vec<String> = shares
        .iter()
        .enumerate()
        .map(|(r, v)| format!("mode {} {} %", r + 1, n3(*v)))
        .collect();
    let solution = format!(
        "Each mode holds φ<sub>jr</sub>φ<sub>kr</sub>/ω<sub>r</sub>² of it: {}. Keeping {fewest} (mode{} {}) is the \
         fewest that does it{}",
        each.join(", "),
        if fewest > 1 { "s" } else { "" },
        kept_text.join(", "),
        if j != k {
            ": off the diagonal the shares have signs, and some cancel."
        } else {
            "."
        }
    );
    let setup = FrfTrial {
        quantity: Quantity::Real,
        expansion: Expansion::Classical,
        ..cell(j, k)
    };
    let design = FrfTrial {
        unticked: (0..4).filter(|r| !best.contains(r)).map(|r| r + 1).collect(),
        ..setup.clone()
    };
    Question::spec(
        format!(
            "Show H<sub>{}{}</sub> of the default chain and untick as many modes as you can while the ticked ones' sum \
             still gets its static compliance within {} % (the large plot's header gives the error).",
            j + 1,
            k + 1,
            sig(most, 6)
        ),
        solution,
        setup,
        goal,
        design,
    )
}

fn filter_factor(rng: &mut dyn Draw) -> Question<FrfTrial> {
    let s = pick(rng, &[1e-3, 1e-4, 1e-5]);
    let ratio = pick(rng, &[0.3, 1.0, 3.0, 10.0]);
    let lam = s * ratio;
    let factor = s * s / (s * s + lam * lam);
    Question::number(
        format!(
            "Tikhonov regularization with α = {}: by what factor does it keep the direction whose singular value is \
             s = {}?",
            sig(lam, 2),
            sig(s, 2)
        ),
        factor,
        format!(
            "s²/(s² + α²) = 1/(1 + (α/s)²) = 1/(1 + {}²) = {}. Directions with s ≫ α are kept whole, those with s ≪ α \
             dropped, with a smooth step between.",
            sig(ratio, 6),
            n3(factor)
        ),
        "",
    )
}

fn identify_spec(rng: &mut dyn Draw) -> Question<FrfTrial> {
    let target = pick(rng, &[10.0, 12.0]);
    let goal = Box::new(move |t: &FrfTrial| -> Vec<Requirement> {
        let err = identify(t, &t.system()).map_or(f64::NAN, |found| 100.0 * found.error());
        let on_m4 = t.inputs.iter().min() == Some(&3);
        let impact = t.shape == Shape::Impact && t.width == 0.1;
        vec![
            kept("Noise", t.noise, 2.0, "%"),
            Requirement {
                wanted: "The impact on m4 kept".into(),
                now: if on_m4 { "kept" } else { "moved" }.into(),
                met: on_m4,
                given: false,
            },
            Requirement {
                wanted: "An impact of 0.1 s".into(),
                now: if impact { "kept" } else { "changed" }.into(),
                met: impact,
                given: false,
            },
            at_most("The identified force's error", err, target, "%"),
        ]
    });
    Question::spec(
        format!(
            "On the Forces tab, identify the 0.1 s impact on m4 within {} % (the error's norm against the force's), \
             the noise left at 2 %: pick the sensor (the cell's row), what it reads and how it's solved.",
            sig(target, 6)
        ),
        "Read the acceleration on m4 itself (it feels the force at once, so G is well conditioned) and regularize \
         with Tikhonov near α = 0.025: about 5 %. A displacement anywhere gets 27 % at best, whatever α, and an \
         accelerometer on m3 15 %."
            .into(),
        FrfTrial {
            method: Method::Inverse,
            tab: 2,
            ..cell(0, 3)
        },
        goal,
        FrfTrial {
            measure: Output::Acceleration,
            method: Method::Tikhonov,
            log_lam: 0.025f64.log10(),
            tab: 2,
            ..cell(3, 3)
        },
    )
}
