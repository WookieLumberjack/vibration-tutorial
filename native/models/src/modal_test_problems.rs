//! The Virtual modal test's practice problems, as `course/modal_test_trials.py`'s `PROBLEMS`: each question's
//! numbers printed round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/modal_test_problems.json`, made from the Python's draws. A problem's title and hint are the
//! export's (`native/data/test_page.json`).

use std::f64::consts::TAU;

use faer::c64;

use crate::chain::ChainSystem;
use crate::identification::complexity;
use crate::live_modal_test::{BLOCKS, sample_rate};
use crate::measurement::{Estimator, Window, impact_spectrum};
use crate::modal::modal_analysis;
use crate::modal_test_trials::{ModalTestState, TAB_MEASUREMENT, TAB_MODES};
use crate::practice::{Draw, Problem, Question, Requirement, at_least, at_most, number, pick};
use crate::text::number as sig;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<ModalTestState>; 13] = [
    Problem {
        key: "half-power",
        make: half_power,
    },
    Problem {
        key: "lines",
        make: lines,
    },
    Problem {
        key: "exp-window",
        make: exp_window,
    },
    Problem { key: "tip", make: tip },
    Problem {
        key: "coherence",
        make: coherence,
    },
    Problem {
        key: "alias",
        make: alias,
    },
    Problem {
        key: "node",
        make: node,
    },
    Problem {
        key: "force-noise",
        make: force_noise,
    },
    Problem {
        key: "short-block",
        make: short_block,
    },
    Problem {
        key: "one-average",
        make: one_average,
    },
    Problem {
        key: "acquisition-spec",
        make: acquisition_spec,
    },
    Problem { key: "mpc", make: mpc },
    Problem { key: "mac", make: mac },
];

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn state(f: impl FnOnce(&mut ModalTestState)) -> ModalTestState {
    let mut s = ModalTestState::default();
    f(&mut s);
    s
}

/// The uniform chain (1 kg, 400 N/m, `c` N·s/m each) a problem sets.
fn uniform(c: f64) -> ChainSystem {
    ChainSystem::uniform(4, 1.0, 400.0, c).expect("the uniform chain")
}

fn with_uniform(s: &mut ModalTestState, c: f64) {
    let chain = uniform(c);
    s.masses = chain.masses().to_vec();
    s.springs = chain.stiffness().to_vec();
    s.dampers = chain.damping().to_vec();
}

/// `number` read back, as the Python's `float(number(x))`.
fn printed(value: f64, digits: usize) -> f64 {
    number(value, digits).parse().expect("a plain number")
}

fn half_power(rng: &mut dyn Draw) -> Question<ModalTestState> {
    let f_n = pick(rng, &[1.105, 3.183, 4.877, 5.982]);
    let zeta = pick(rng, &[0.01, 0.02, 0.025, 0.05]);
    let f1 = printed(f_n * (1.0 - zeta), 4);
    let f2 = printed(f_n * (1.0 + zeta), 4);
    let z = (f2 - f1) / (2.0 * f_n);
    Question::number(
        format!(
            "A measured FRF peaks at {} Hz, and its magnitude is 1/√2 of the peak at {} Hz and {} Hz. What damping \
             ratio do the half-power points give?",
            number(f_n, 4),
            number(f1, 4),
            number(f2, 4)
        ),
        z,
        format!(
            "ζ ≈ (f₂ − f₁)/2f<sub>n</sub> = ({} − {})/(2 × {}) = {}.",
            number(f2, 4),
            number(f1, 4),
            number(f_n, 4),
            number(z, 3)
        ),
        "",
    )
}

fn lines(rng: &mut dyn Draw) -> Question<ModalTestState> {
    let f_n = pick(rng, &[1.105, 3.183, 4.877]);
    let zeta = pick(rng, &[0.005, 0.01, 0.02, 0.05]);
    let fs = pick(rng, &[10.0, 15.0, 20.0, 25.0]);
    let block = pick(rng, &[256.0, 512.0, 1024.0, 2048.0]);
    let width = 2.0 * zeta * f_n;
    let count = width * block / fs;
    Question::number(
        format!(
            "A mode at {} Hz with ζ = {}, measured at f<sub>s</sub> = {} Hz in blocks of N<sub>b</sub> = {block}. How \
             many spectral lines fall across its half-power bandwidth?",
            number(f_n, 4),
            sig(zeta, 6),
            sig(fs, 6)
        ),
        count,
        format!(
            "The lines are Δf = f<sub>s</sub>/N<sub>b</sub> = {} Hz apart (the block lasts {} s); the bandwidth is \
             2ζf<sub>n</sub> = {} Hz, so {} lines. Under four, the peak comes out too low and looks too damped.",
            number(fs / block, 3),
            number(block / fs, 3),
            number(width, 3),
            number(count, 3)
        ),
        "lines",
    )
    .tolerance(0.02)
    .setup(state(|s| {
        s.block = block as usize;
        s.tab = TAB_MEASUREMENT;
    }))
}

fn exp_window(rng: &mut dyn Draw) -> Question<ModalTestState> {
    let fs = pick(rng, &[10.0, 20.0, 25.0]);
    let block = pick(rng, &[512.0, 1024.0, 2048.0]);
    let end = pick(rng, &[1.0, 5.0, 10.0, 20.0]);
    let f_n = pick(rng, &[1.105, 3.183, 5.982]);
    let t = block / fs;
    let tau = t / (100.0 / end).ln();
    let dz = 1.0 / (tau * TAU * f_n);
    Question::number(
        format!(
            "An impact test at f<sub>s</sub> = {} Hz, N<sub>b</sub> = {block}, with an exponential window that has \
             fallen to {} % at the block's end. How much damping ratio does it add to the mode at {} Hz?",
            sig(fs, 6),
            sig(end, 6),
            number(f_n, 4)
        ),
        100.0 * dz,
        format!(
            "T = N<sub>b</sub>/f<sub>s</sub> = {} s and e<sup>−T/τ<sub>w</sub></sup> = {}, so τ<sub>w</sub> = T/ln({}) \
             = {} s. Every pole moves 1/τ<sub>w</sub> left: Δζ = 1/(τ<sub>w</sub>ω) = 1/({} × {}) = {} %.",
            number(t, 3),
            sig(end / 100.0, 6),
            number(100.0 / end, 3),
            number(tau, 3),
            number(tau, 3),
            number(TAU * f_n, 3),
            number(100.0 * dz, 3)
        ),
        "%",
    )
    .tolerance(0.02)
    .setup(state(|s| {
        s.block = block as usize;
        s.exp_end = end;
        s.window = Some(Window::ForceExponential);
        s.tab = TAB_MODES;
    }))
}

fn tip(rng: &mut dyn Draw) -> Question<ModalTestState> {
    // u = 2fτ from 0.6 to 1.2: well down the roll-off, short of its first zero at 1.5
    const CASES: [(f64, f64); 10] = [
        (10.0, 40.0),
        (20.0, 20.0),
        (20.0, 30.0),
        (50.0, 6.0),
        (50.0, 10.0),
        (50.0, 12.0),
        (100.0, 4.0),
        (100.0, 6.0),
        (200.0, 2.0),
        (200.0, 3.0),
    ];
    let (tip, f) = CASES[rng.below(10)];
    let down = -20.0 * impact_spectrum(tip / 1000.0, &[f])[0].log10();
    let u = 2.0 * f * tip / 1000.0;
    Question::number(
        format!(
            "A hammer's tip makes a {} ms half-sine pulse. How many dB below its level at 0 Hz is the force's \
             spectrum at {} Hz?",
            sig(tip, 6),
            sig(f, 6)
        ),
        down,
        format!(
            "A half-sine of length τ<sub>p</sub> has |F(f)|/F(0) = |cos(πu/2)/(1 − u²)|, u = 2fτ<sub>p</sub> = {}: {}, \
             {} dB down. It first reaches zero at 1.5/τ<sub>p</sub> = {} Hz.",
            number(u, 3),
            number(10f64.powf(-down / 20.0), 3),
            number(down, 3),
            number(1500.0 / tip, 3)
        ),
        "dB",
    )
    .tolerance(0.03)
    .setup(state(|s| {
        s.tip = tip;
        s.tab = TAB_MEASUREMENT;
    }))
}

fn coherence(rng: &mut dyn Draw) -> Question<ModalTestState> {
    let h1 = pick(rng, &[0.5, 1.2, 2.0, 3.5]);
    let ratio = pick(rng, &[1.02, 1.05, 1.1, 1.25]);
    let h2 = printed(h1 * ratio, 3);
    let g = h1 / h2;
    Question::number(
        format!(
            "At one frequency, H1 reads {} (m/s²)/N and H2 reads {} (m/s²)/N (same phase). What is the coherence \
             there?",
            sig(h1, 6),
            number(h2, 3)
        ),
        g,
        format!(
            "γ² = |G<sub>xf</sub>|²/(G<sub>ff</sub>G<sub>xx</sub>) = H1/H2 = {}/{} = {}.",
            sig(h1, 6),
            number(h2, 3),
            number(g, 3)
        ),
        "",
    )
}

fn alias(rng: &mut dyn Draw) -> Question<ModalTestState> {
    let f = pick(rng, &[4.877, 5.982]);
    let fs = pick(rng, &[7.0, 8.0, 9.0]);
    let seen = (f - fs * (f / fs).round()).abs();
    Question::number(
        format!(
            "A mode at {} Hz, sampled at {} Hz with no anti-alias filter. At what frequency does it appear?",
            number(f, 4),
            sig(fs, 6)
        ),
        seen,
        format!(
            "It's above the Nyquist frequency f<sub>s</sub>/2 = {} Hz, so it folds back to |f − kf<sub>s</sub>| = \
             |{} − {}| = {} Hz, looking like a real mode there. The analyzer's filters stop it: this page's always run.",
            sig(fs / 2.0, 6),
            number(f, 4),
            sig(fs, 6),
            number(seen, 3)
        ),
        "Hz",
    )
}

fn node(_rng: &mut dyn Draw) -> Question<ModalTestState> {
    Question::choice(
        "The uniform 4-mass chain is hit at m3, which doesn't move in mode 2. How many modes can the test find?".into(),
        0,
        "Three: a force at a mode's node puts nothing into it, so mode 2 drops out of every FRF in the column. Hit m4 \
         and it's back."
            .into(),
        &strings(&["Three", "All four", "Two"]),
        &[
            "",
            "A force at a mode's node puts nothing into it: mode 2 drops out of every FRF in the column.",
            "Only mode 2 has its node at m3; the other three are still excited.",
        ],
    )
    .predict(state(|s| {
        with_uniform(s, 2.0);
        s.at = 2;
        s.block = 2048;
        s.tab = TAB_MODES;
    }))
}

fn force_noise(_rng: &mut dyn Draw) -> Question<ModalTestState> {
    Question::choice(
        "5 % noise on the force channel, the FRF estimated by H1. What does H1 do at the resonances?".into(),
        0,
        "It reads low: noise on the force adds to G<sub>ff</sub>, the denominator of H1 = G<sub>fx</sub>/G<sub>ff</sub>, \
         at every line, and the coherence drops with it. H2 leaves it out."
            .into(),
        &strings(&["It reads low", "It reads high", "It's unaffected"]),
        &[
            "",
            "Noise on the force adds to G<sub>ff</sub>, the denominator of H1 = G<sub>fx</sub>/G<sub>ff</sub>: it can only \
             read low.",
            "Noise on the force adds to G<sub>ff</sub>, H1's denominator, at every line, so H1 reads low.",
        ],
    )
    .predict(state(|s| {
        s.force_noise = 5.0;
        s.estimator = Estimator::H1;
        s.tab = TAB_MEASUREMENT;
    }))
}

fn short_block(_rng: &mut dyn Draw) -> Question<ModalTestState> {
    Question::choice(
        "An impact test with N<sub>b</sub> = 256 and no window: the response is still ringing when the block ends. How \
         does the identified damping come out?"
            .into(),
        0,
        "Too high: the block cuts the ringing off, the peaks leak, low and wide, and a wide peak looks damped.".into(),
        &strings(&["Too high", "Too low", "About right"]),
        &[
            "",
            "Cutting the ringing off spreads the peak out, low and wide, and a wide peak looks more damped, not less.",
            "The block ends while the response still rings: leakage widens the peaks, and the fit reads the width as \
             damping.",
        ],
    )
    .predict(state(|s| {
        s.block = 256;
        s.window = Some(Window::Rectangular);
        s.tab = TAB_MODES;
    }))
}

fn one_average(_rng: &mut dyn Draw) -> Question<ModalTestState> {
    Question::choice(
        "A test with 5 % noise on the response, but only one average. What does the coherence read?".into(),
        0,
        "1 at every frequency: with one block, |XF*|² = |X|²|F|² exactly, whatever the noise. It takes several \
         averages before noise can show."
            .into(),
        &strings(&["1 at every frequency", "Low at the antiresonances", "Low everywhere"]),
        &[
            "",
            "That's what several averages show. With one block |XF*|² = |X|²|F|² exactly, so the coherence is 1 \
             whatever the noise.",
            "With one block the coherence is 1 by its definition: it takes several averages before noise can show.",
        ],
    )
    .predict(state(|s| {
        s.averages = 1;
        s.response_noise = 5.0;
        s.tab = TAB_MEASUREMENT;
    }))
}

/// The chain's narrowest half-power width (Hz) and its sample rate on this page.
fn modes_of(system: &ChainSystem) -> (f64, f64) {
    let result = modal_analysis(system).expect("a chain's modes");
    let width = result
        .modes
        .iter()
        .filter_map(|m| m.damped.as_ref())
        .map(|d| 2.0 * d.zeta() * d.fn_hz())
        .fold(f64::INFINITY, f64::min);
    (width, sample_rate(&result))
}

fn acquisition_spec(rng: &mut dyn Draw) -> Question<ModalTestState> {
    let c = pick(rng, &[1.0, 2.0, 4.0]);
    let given = uniform(c);
    let (width, fs) = modes_of(&given);
    let block = *BLOCKS
        .iter()
        .find(|b| **b as f64 >= 4.0 * fs / width)
        .expect("a block long enough");
    let longest = (1.2 * 10.0 * block as f64 / fs / 60.0).ceil(); // minutes: a fifth over 10 averages
    let goal = Box::new(move |s: &ModalTestState| -> Vec<Requirement> {
        let system = s.chain();
        let same = system.as_ref().is_some_and(|sys| sys.same_as(&given));
        let (w, rate) = system.as_ref().map_or((width, fs), modes_of);
        vec![
            Requirement {
                wanted: format!("The uniform 4-mass chain, {} N·s/m dampers", sig(c, 6)),
                now: format!("{} masses", s.masses.len()),
                met: same,
                given: false,
            },
            at_least(
                "Lines across the narrowest half-power width",
                w * s.block as f64 / rate,
                4.0,
                "",
            ),
            at_least("Averages", s.averages as f64, 10.0, ""),
            at_most(
                "The test's time, averages × T",
                s.averages as f64 * s.block as f64 / rate / 60.0,
                longest,
                "min",
            ),
        ]
    });
    Question::spec(
        format!(
            "The uniform 4-mass chain (1 kg, 400 N/m, {} N·s/m each) is to be hammer tested at f<sub>s</sub> = {} Hz \
             with four or more lines across each mode's half-power width and at least 10 averages, in no more than {} \
             minutes. Choose the block and the averages.",
            sig(c, 6),
            sig(fs, 6),
            sig(longest, 6)
        ),
        format!(
            "Mode 1 is the narrowest, 2ζf<sub>n</sub> = {} Hz, so a block must last 4/{} = {} s or more: N<sub>b</sub> \
             ≥ {} at {} Hz, so {block}, {} s a block, {} minutes for 10 averages. A longer block would take too long.",
            number(width, 3),
            number(width, 3),
            number(4.0 / width, 3),
            number(4.0 * fs / width, 3),
            sig(fs, 6),
            number(block as f64 / fs, 3),
            number(10.0 * block as f64 / fs / 60.0, 3)
        ),
        state(|s| {
            with_uniform(s, c);
            s.block = 256;
            s.averages = 5;
            s.tab = TAB_MEASUREMENT;
        }),
        goal,
        state(|s| {
            with_uniform(s, c);
            s.block = block;
            s.averages = 10;
            s.tab = TAB_MEASUREMENT;
        }),
    )
}

fn mpc(rng: &mut dyn Draw) -> Question<ModalTestState> {
    let re = pick(rng, &[-0.8, -0.5, 0.5, 0.8]);
    let im = pick(rng, &[0.1, 0.2, 0.3, 0.5]);
    let m = complexity(&[c64::new(1.0, 0.0), c64::new(re, im)]).mpc;
    Question::number(
        format!(
            "A measured mode shape of two entries, ψ = (1, {} + {}i). What is its MPC?",
            sig(re, 6),
            sig(im, 6)
        ),
        m,
        format!(
            "s<sub>xx</sub> = Σ(Re ψ)² = {}, s<sub>yy</sub> = Σ(Im ψ)² = {}, s<sub>xy</sub> = Σ Re ψ Im ψ = {}; MPC = \
             [(s<sub>xx</sub> − s<sub>yy</sub>)² + 4s<sub>xy</sub>²]/(s<sub>xx</sub> + s<sub>yy</sub>)² = {}. (1 for a \
             real mode.)",
            number(1.0 + re * re, 3),
            number(im * im, 3),
            number(re * im, 3),
            number(m, 3)
        ),
        "",
    )
    .tolerance(0.01)
}

fn mac(rng: &mut dyn Draw) -> Question<ModalTestState> {
    let b = pick(rng, &[0.5, 1.0, 1.5, 2.0]);
    let im = pick(rng, &[0.5, 1.0, 1.5]);
    let dot = c64::new(1.0 + b * b, b * im); // φᵀψ
    let m = dot.norm().powi(2) / (1.0 + b * b) / (1.0 + b * b + im * im);
    Question::number(
        format!(
            "A real shape φ = (1, {}) against an identified complex one ψ = (1, {} + {}i). What is their MAC?",
            sig(b, 6),
            sig(b, 6),
            sig(im, 6)
        ),
        m,
        format!(
            "MAC = |φᴴψ|²/(φᴴφ ψᴴψ): φᴴψ = {} + {}i, |φᴴψ|² = {}; φᴴφ = {}, ψᴴψ = {}: {}.",
            number(1.0 + b * b, 3),
            number(b * im, 3),
            number(dot.norm().powi(2), 3),
            number(1.0 + b * b, 3),
            number(1.0 + b * b + im * im, 3),
            number(m, 3)
        ),
        "",
    )
    .tolerance(0.005)
}
