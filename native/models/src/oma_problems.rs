//! Operational modal analysis's practice problems, as `course/oma_trials.py`'s `PROBLEMS`: each question's numbers
//! printed round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/oma_problems.json`, made from the Python's draws. A problem's title and hint are the export's
//! (`native/data/oma_page.json`).

use std::f64::consts::{PI, TAU};

use crate::chain::ChainSystem;
use crate::live_modal_test::sample_rate;
use crate::live_oma::BLOCKS;
use crate::modal::{ModalResult, Mode, modal_analysis};
use crate::oma_trials::{OmaState, TAB_MODES, TAB_SPECTRUM};
use crate::practice::{Draw, Problem, Question, Requirement, at_least, at_most, kept, number, pick, rounded};
use crate::text::number as sig;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<OmaState>; 11] = [
    Problem {
        key: "line-spacing",
        make: line_spacing,
    },
    Problem {
        key: "blocks",
        make: blocks,
    },
    Problem {
        key: "record-length",
        make: record_length,
    },
    Problem {
        key: "line-error",
        make: line_error,
    },
    Problem {
        key: "efdd-damping",
        make: efdd_damping,
    },
    Problem {
        key: "kurtosis",
        make: kurtosis,
    },
    Problem {
        key: "node",
        make: node,
    },
    Problem {
        key: "short-blocks",
        make: short_blocks,
    },
    Problem {
        key: "machine",
        make: machine,
    },
    Problem {
        key: "harmonic-block",
        make: harmonic_block,
    },
    Problem {
        key: "acquisition-spec",
        make: acquisition_spec,
    },
];

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// The uniform chain of `n` masses (1 kg, 400 N/m, `c` N·s/m each).
fn uniform(n: usize, c: f64) -> ChainSystem {
    ChainSystem::uniform(n, 1.0, 400.0, c).expect("the uniform chain")
}

/// A state on the uniform chain of `n` masses, changed by `f`.
fn on(n: usize, c: f64, f: impl FnOnce(&mut OmaState)) -> OmaState {
    let mut s = OmaState::default().with_system(&uniform(n, c));
    f(&mut s);
    s
}

/// On the page's default chain (four masses, 2 N·s/m).
fn default(f: impl FnOnce(&mut OmaState)) -> OmaState {
    on(4, 2.0, f)
}

/// Welch's half-overlapping blocks in `samples`, as `cross_spectra` counts them.
fn welch_blocks(samples: usize, block: usize) -> usize {
    let hop = ((block as f64 * 0.5).round_ties_even() as usize).max(1);
    if samples >= block {
        (samples - block) / hop + 1
    } else {
        0
    }
}

fn line_spacing(rng: &mut dyn Draw) -> Question<OmaState> {
    let fs = pick(rng, &[10.0, 19.0, 25.0, 50.0, 100.0]);
    let blocks: Vec<f64> = BLOCKS[1..].iter().map(|b| *b as f64).collect();
    let block = pick(rng, &blocks) as usize;
    let b = block as f64;
    Question::number(
        format!(
            "Responses sampled at {} Hz are cut into Welch blocks of {block} samples. How far apart are the lines of \
             their cross-spectral matrix?",
            sig(fs, 6)
        ),
        1000.0 * fs / b,
        format!(
            "Δf = f<sub>s</sub>/N<sub>b</sub> = {}/{block} = {} Hz, {} mHz: the record's block lasts \
             N<sub>b</sub>/f<sub>s</sub>, and the lines are its reciprocal apart.",
            sig(fs, 6),
            number(fs / b, 3),
            number(1000.0 * fs / b, 3)
        ),
        "mHz",
    )
    .setup(default(|s| s.block = block))
}

fn blocks(rng: &mut dyn Draw) -> Question<OmaState> {
    let fs = pick(rng, &[10.0, 19.0, 20.0, 50.0]);
    let block = pick(rng, &[1024.0, 2048.0, 4096.0]) as usize;
    let minutes = pick(rng, &[10.0, 20.0, 30.0, 60.0]);
    let samples = (60.0 * minutes * fs).round_ties_even() as usize;
    let count = welch_blocks(samples, block);
    Question::number(
        format!(
            "A {}-minute record sampled at {} Hz, Welch's blocks {block} samples long, overlapping by half. How many \
             blocks does the estimate average?",
            sig(minutes, 6),
            sig(fs, 6)
        ),
        count as f64,
        format!(
            "{samples} samples; each block starts {} after the last, so (N − N<sub>b</sub>)/(N<sub>b</sub>/2) + 1 = \
             ({samples} − {block})/{} + 1, rounded down: {count}.",
            block / 2,
            block / 2
        ),
        "blocks",
    )
    .tolerance(0.005)
}

fn record_length(rng: &mut dyn Draw) -> Question<OmaState> {
    let f_n = pick(rng, &[0.2, 0.5, 1.1, 2.0, 4.0]);
    let periods = pick(rng, &[1000.0, 2000.0]);
    Question::number(
        format!(
            "A structure's slowest mode is at {} Hz. How many minutes of ambient record does OMA's rule of thumb, {} \
             periods of the slowest mode, ask for?",
            sig(f_n, 6),
            sig(periods, 6)
        ),
        periods / f_n / 60.0,
        format!(
            "{} periods of {} s: {} s, {} min. The input is random and unknown, so only many averages make the \
             spectra smooth.",
            sig(periods, 6),
            number(1.0 / f_n, 3),
            number(periods / f_n, 3),
            number(periods / f_n / 60.0, 3)
        ),
        "min",
    )
}

fn line_error(rng: &mut dyn Draw) -> Question<OmaState> {
    let f_n = pick(rng, &[1.1, 2.5, 4.0, 7.5]);
    let fs = pick(rng, &[19.0, 25.0, 50.0]);
    let block = pick(rng, &[512.0, 1024.0, 2048.0]);
    let worst = 100.0 * fs / block / 2.0 / f_n;
    Question::number(
        format!(
            "FDD picks a mode at {} Hz to the nearest line, sampling at {} Hz with {}-sample blocks. What is the \
             largest error in its frequency, as a percentage of it?",
            sig(f_n, 6),
            sig(fs, 6),
            block as usize
        ),
        worst,
        format!(
            "The lines are {} Hz apart, so the nearest is at most half that, {} Hz, off: {} % of {} Hz. (EFDD's zero \
             crossings refine it.)",
            number(fs / block, 3),
            number(fs / block / 2.0, 3),
            number(worst, 3),
            sig(f_n, 6)
        ),
        "%",
    )
}

fn efdd_damping(rng: &mut dyn Draw) -> Question<OmaState> {
    let zeta = pick(rng, &[0.005, 0.01, 0.02, 0.05]);
    let n = pick(rng, &[3.0, 5.0, 10.0]);
    let ratio = rounded((TAU * zeta * n / (1.0 - zeta * zeta).sqrt()).exp(), 3);
    let delta = ratio.ln() / n;
    let z = delta / (4.0 * PI * PI + delta * delta).sqrt();
    Question::number(
        format!(
            "A mode's EFDD autocorrelation falls from one peak to the peak {} periods later by a factor of {}. What \
             damping ratio does that give?",
            n as usize,
            number(ratio, 3)
        ),
        100.0 * z,
        format!(
            "As in a free decay: δ = ln({})/{} = {} per period, and ζ = δ/√(4π² + δ²) = {} % (δ/2π = {} % for light \
             damping).",
            number(ratio, 3),
            n as usize,
            number(delta, 3),
            number(100.0 * z, 3),
            number(100.0 * delta / TAU, 3)
        ),
        "%",
    )
    .setup(default(|s| s.tab = TAB_MODES))
}

fn kurtosis(rng: &mut dyn Draw) -> Question<OmaState> {
    let sine = pick(rng, &[0.5, 1.0, 2.0, 3.0]);
    let noise = pick(rng, &[0.5, 1.0, 2.0]);
    let p = sine * sine / (noise * noise);
    let k = (1.5 * p * p + 6.0 * p + 3.0) / ((p + 1.0) * (p + 1.0));
    Question::number(
        format!(
            "Filtered round a peak, the response is a sine of {} RMS plus independent Gaussian noise of {} RMS. What \
             is its kurtosis E[x⁴]/E[x²]²?",
            sig(sine, 6),
            sig(noise, 6)
        ),
        k,
        format!(
            "A sine's E[s⁴] is 1.5 σ<sub>s</sub>⁴ and a Gaussian's 3 σ<sub>g</sub>⁴; with the cross term 6 \
             σ<sub>s</sub>²σ<sub>g</sub>², and p = σ<sub>s</sub>²/σ<sub>g</sub>² = {}: K = (1.5p² + 6p + 3)/(p + \
             1)² = {}, between the sine's 1.5 and a mode's 3.",
            number(p, 3),
            number(k, 3)
        ),
        "",
    )
    .setup(default(|s| {
        s.machine_hz = 2.144;
        s.machine_force = 1.0;
    }))
}

fn node(_rng: &mut dyn Draw) -> Question<OmaState> {
    Question::choice(
        "On the uniform four-mass chain, mode 2 has a node at m3. With the ambient forces on m3 alone, what does FDD \
         find of mode 2?"
            .into(),
        0,
        "Nothing: a force at a node does no work on the mode, so it isn't excited and s₁ has no peak there. OMA needs \
         the forces spread over the structure."
            .into(),
        &strings(&[
            "Nothing: it isn't excited",
            "It, with too much damping",
            "It, as usual",
            "It, twice over",
        ]),
        &[
            "",
            "A force at the node does no work on the mode: it isn't excited at all, so there's no peak to fit.",
            "OMA finds only the modes the ambient forces excite, and a force at a node excites none of that mode.",
            "A force at its node doesn't excite mode 2 at all, so there's nothing to find, let alone twice.",
        ],
    )
    .predict(default(|s| {
        s.forces = 3;
        s.tab = TAB_SPECTRUM;
    }))
}

fn short_blocks(_rng: &mut dyn Draw) -> Question<OmaState> {
    Question::choice(
        "EFDD's blocks are made short (512 samples at 20 Hz) on the uniform chain, its first mode lightly damped. \
         What happens to that mode's damping?"
            .into(),
        0,
        "It comes out too high (about 3.3 % against 1.7 %): the lines are coarse beside the peak, and the Hann \
         window's leakage widens it. Long blocks resolve it."
            .into(),
        &strings(&[
            "It comes out too high",
            "It comes out too low",
            "It comes out right, only noisier",
        ]),
        &[
            "",
            "Coarse lines and the Hann window's leakage widen the peak, and a wide peak reads as more damping.",
            "Short blocks do lower the scatter, but they bias the estimate: the coarse lines and leakage widen the \
             peak, raising ζ.",
        ],
    )
    .predict(default(|s| {
        s.block = 512;
        s.tab = TAB_MODES;
    }))
}

fn machine(_rng: &mut dyn Draw) -> Question<OmaState> {
    Question::choice(
        "A machine runs on m1, a sine between the uniform chain's second and third modes (at 4 Hz). What does FDD \
         make of it?"
            .into(),
        0,
        "A sharp peak with almost no damping, just like a very lightly damped mode. Its filtered response's \
         kurtosis, about 1.5 (a sine's; a mode's is 3), gives it away, and the page crosses it out."
            .into(),
        &strings(&[
            "A sharp, nearly undamped peak, like a mode",
            "Nothing: a sine isn't random",
            "A broad bump",
            "It shifts the modes beside it",
        ]),
        &[
            "",
            "FDD sees the spectrum, and a sine puts all its power into one line: a sharp peak, like a lightly damped \
             mode.",
            "A sine is a single frequency: in s₁ it's a sharp peak, narrower than any mode's.",
            "A sine is a force, not part of the structure: it adds its own peak and leaves the modes where they were.",
        ],
    )
    .predict(default(|s| {
        s.machine_hz = 4.0;
        s.machine_force = 1.0;
    }))
}

fn harmonic_block(_rng: &mut dyn Draw) -> Question<OmaState> {
    Question::choice(
        "With a machine's sine on the structure, Welch's block is doubled. What happens to the sine's peak in s₁, \
         against a mode's?"
            .into(),
        0,
        "The sine's about doubles: its power sits in one line however fine, so finer lines make it taller. A mode's \
         is a density, and grows only until its peak is resolved."
            .into(),
        &strings(&[
            "The sine's grows about twice; the mode's much less",
            "Both stay the same",
            "Both double",
            "The mode's grows; the sine's stays",
        ]),
        &[
            "",
            "A sine's power sits in one line however fine, so finer lines make it taller; a mode's is a density, and \
             stays once resolved.",
            "A mode's peak is a density: once the lines resolve it, finer ones don't raise it. Only the sine's, all \
             in one line, doubles.",
            "It's the other way round: the sine's power, in one line, rises as the lines narrow; the mode's density \
             stays once resolved.",
        ],
    )
    .predict(default(|s| {
        s.machine_hz = 2.144;
        s.machine_force = 1.0;
        s.block = 8192;
    }))
}

/// The slowest mode (Python's `min(result.modes, key=fn_hz)`: the first on a tie).
fn slowest(result: &ModalResult) -> Option<&Mode> {
    result
        .modes
        .iter()
        .reduce(|a, b| if b.fn_hz() < a.fn_hz() { b } else { a })
}

fn acquisition_spec(rng: &mut dyn Draw) -> Question<OmaState> {
    let n = pick(rng, &[2.0, 3.0, 4.0]) as usize;
    let c = pick(rng, &[1.0, 2.0]); // (lighter needs blocks past the longest)
    let averages = pick(rng, &[15.0, 31.0]) as usize;
    let chain = uniform(n, c);
    let result = modal_analysis(&chain).expect("the uniform chain's modes");
    let slow = slowest(&result).expect("a mode");
    let fs = sample_rate(&result);
    let width = 2.0 * slow.zeta_modal * slow.fn_hz();
    let block = *BLOCKS
        .iter()
        .find(|b| fs / **b as f64 <= width / 4.0)
        .expect("a block long enough");
    let half = (block / 2) as f64;
    let mut need = (1000.0 / slow.fn_hz()).max((averages + 1) as f64 * half / fs).ceil();
    while welch_blocks((need * fs).round_ties_even() as usize, block) < averages {
        need += 1.0;
    }
    let longest = 10.0 * (1.3 * need / 10.0).ceil();
    let given = chain.clone();
    let goal = Box::new(move |t: &OmaState| -> Vec<Requirement> {
        let result = t.chain().and_then(|s| modal_analysis(&s).ok());
        let rate = result.as_ref().map_or(f64::NAN, sample_rate);
        let first = result.as_ref().and_then(slowest);
        let f1 = first.map_or(f64::NAN, Mode::fn_hz);
        let lines = first.map_or(f64::NAN, |m| 2.0 * m.zeta_modal * f1 * t.block as f64 / rate);
        let mut out = vec![Requirement {
            wanted: format!("{n} masses"),
            now: format!("{}", t.masses.len()),
            met: t.masses.len() == n,
            given: false,
        }];
        for (what, now, want, unit) in [
            ("m", &t.masses, given.masses(), "kg"),
            ("k", &t.springs, given.stiffness(), "N/m"),
            ("c", &t.dampers, given.damping(), "N·s/m"),
        ] {
            for (i, given) in want.iter().enumerate().take(n) {
                out.push(kept(what, now.get(i).copied().unwrap_or(f64::NAN), *given, unit));
            }
        }
        let samples = (t.duration * rate).round_ties_even();
        let welch = if samples.is_finite() {
            welch_blocks(samples as usize, t.block) as f64
        } else {
            0.0
        };
        out.extend([
            at_least("Lines across mode 1's half-power width", lines, 4.0, ""),
            at_least("Periods of mode 1 recorded", t.duration * f1, 1000.0, ""),
            at_least("Welch's averages", welch, averages as f64, ""),
            at_most("The record's length", t.duration, longest, "s"),
        ]);
        out
    });
    Question::spec(
        format!(
            "The uniform chain of {n} masses (1 kg, 400 N/m, {} N·s/m each): its first mode is at {} Hz with ζ = {} \
             %, sampled at {} Hz. Choose the block and the record's length so that four or more lines fall across \
             that mode's half-power width, the record holds a thousand of its periods and {averages} or more Welch \
             blocks, in no more than {} s.",
            sig(c, 6),
            number(slow.fn_hz(), 3),
            number(100.0 * slow.zeta_modal, 3),
            sig(fs, 6),
            sig(longest, 6)
        ),
        format!(
            "The half-power width is 2ζf₁ = {} Hz, so the lines must be {} Hz apart or closer: a block of {} samples \
             or more, {block} the shortest on offer. Half overlapping, {averages} blocks need ({averages} + 1) × {} \
             samples, {} s, and a thousand periods {} s: {} s does both. A longer block needs twice the record.",
            number(width, 3),
            number(width / 4.0, 3),
            number(4.0 * fs / width, 3),
            block / 2,
            number((averages + 1) as f64 * half / fs, 3),
            number(1000.0 / slow.fn_hz(), 3),
            need as usize
        ),
        on(n, c, |s| {
            s.duration = longest;
            s.block = BLOCKS[0];
        }),
        goal,
        on(n, c, |s| {
            s.duration = need;
            s.block = block;
        }),
    )
}
