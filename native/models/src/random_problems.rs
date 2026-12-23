//! Random vibration's practice problems, as `course/random_trials.py`'s `PROBLEMS`: each question's numbers printed
//! round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/random_problems.json`, made from the Python's draws. A problem's title and hint are the export's
//! (`native/data/random_page.json`).

use std::f64::consts::PI;

use crate::live_random::{KEEP, STEPS_A_PERIOD};
use crate::modal::modal_analysis;
use crate::practice::{Draw, Problem, Question, Requirement, at_least, at_most, kept, number, pick};
use crate::random_vibration::{BLOCKS, Input, Quantity};
use crate::random_views::{RandomState, TAB_MILES, TAB_PSD, TAB_STATISTICS, nice};
use crate::text;

const TWO_PI: f64 = 2.0 * PI;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<RandomState>; 11] = [
    Problem {
        key: "grms",
        make: grms,
    },
    Problem {
        key: "miles-base",
        make: miles_base,
    },
    Problem {
        key: "miles-force",
        make: miles_force,
    },
    Problem {
        key: "crossings",
        make: crossings,
    },
    Problem {
        key: "davenport",
        make: davenport,
    },
    Problem {
        key: "lines",
        make: lines,
    },
    Problem {
        key: "double-damping",
        make: double_damping,
    },
    Problem {
        key: "longer-record",
        make: longer_record,
    },
    Problem {
        key: "coarse-lines",
        make: coarse_lines,
    },
    Problem {
        key: "mass-line",
        make: mass_line,
    },
    Problem {
        key: "welch-spec",
        make: welch_spec,
    },
];

/// The practice module's `number(x)`: 3 figures.
fn n3(x: f64) -> String {
    number(x, 3)
}

/// The view's `number(x, 6)`, as the prompts print a drawn value.
fn sig(x: f64) -> String {
    text::number(x, 6)
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// A single mass with natural frequency fn and damping ratio ζ, as a state's chain (`_one_mass`).
fn one_mass(fn_: f64, zeta: f64, m: f64) -> RandomState {
    let k = m * (TWO_PI * fn_).powi(2);
    RandomState {
        masses: vec![m],
        springs: vec![k],
        dampers: vec![2.0 * zeta * (k * m).sqrt()],
        ..RandomState::default()
    }
}

fn grms(rng: &mut dyn Draw) -> Question<RandomState> {
    let level = pick(rng, &[0.001, 0.004, 0.01, 0.04, 0.1]);
    let lo = pick(rng, &[10.0, 20.0, 50.0]);
    let hi = pick(rng, &[500.0, 1000.0, 2000.0]);
    let g = (level * (hi - lo)).sqrt();
    Question::number(
        format!(
            "A random shaker test is flat at {} g²/Hz from {} to {} Hz. What is its RMS acceleration?",
            sig(level),
            sig(lo),
            sig(hi)
        ),
        g,
        format!(
            "The mean square is the area under the PSD: {} × ({} − {}) = {} g², so the RMS is √{} = {} g (Grms).",
            sig(level),
            sig(hi),
            sig(lo),
            n3(g * g),
            n3(g * g),
            n3(g)
        ),
        "g",
    )
    .setup(RandomState {
        level: Some(level),
        f_lo: Some(lo),
        f_hi: Some(hi),
        ..RandomState::default()
    })
}

fn miles_base(rng: &mut dyn Draw) -> Question<RandomState> {
    let fn_ = pick(rng, &[5.0, 10.0, 20.0, 50.0]);
    let q = pick(rng, &[5.0, 10.0, 20.0, 25.0]);
    let level = pick(rng, &[0.001, 0.01, 0.04]);
    let a = (0.5 * PI * fn_ * q * level).sqrt();
    Question::number(
        format!(
            "A single mass on a spring, its natural frequency {} Hz and Q = {}, sits on a base shaken flat at {} \
             g²/Hz across its resonance. What RMS acceleration does Miles' equation give it?",
            sig(fn_),
            sig(q),
            sig(level)
        ),
        a,
        format!(
            "a<sub>RMS</sub> = √((π/2) f<sub>n</sub> Q G) = √(1.571 × {} × {} × {}) = {} g.",
            sig(fn_),
            sig(q),
            sig(level),
            n3(a)
        ),
        "g",
    )
    .setup(RandomState {
        level: Some(level),
        f_hi: Some(nice(3.0 * fn_)),
        tab: TAB_MILES,
        ..one_mass(fn_, 0.5 / q, 1.0)
    })
}

fn miles_force(rng: &mut dyn Draw) -> Question<RandomState> {
    let m = pick(rng, &[1.0, 2.0, 5.0]);
    let k = pick(rng, &[1000.0, 4000.0, 10000.0]);
    let zeta = pick(rng, &[0.01, 0.02, 0.05]);
    let level = pick(rng, &[0.1, 1.0, 10.0]);
    let fn_ = (k / m).sqrt() / TWO_PI;
    let square = PI * fn_ * level / (4.0 * zeta);
    let x = square.sqrt() / k;
    let c = 2.0 * zeta * (k * m).sqrt();
    Question::number(
        format!(
            "A {} kg mass on a {} N/m spring, ζ = {}, takes a random force flat at {} N²/Hz across its resonance. \
             What is the RMS of its displacement, by Miles' equation?",
            sig(m),
            sig(k),
            sig(zeta),
            sig(level)
        ),
        1000.0 * x,
        format!(
            "f<sub>n</sub> = √(k/m)/2π = {} Hz. The resonant part of the force's mean square is (π/2) f<sub>n</sub> \
             Q G = (π/4ζ) f<sub>n</sub> G = {} N², and the spring turns its RMS into displacement: x<sub>RMS</sub> = \
             √({})/k = {} mm.",
            n3(fn_),
            n3(square),
            n3(square),
            n3(1000.0 * x)
        ),
        "mm",
    )
    .setup(RandomState {
        masses: vec![m],
        springs: vec![k],
        dampers: vec![c],
        kind: Input::ForceOne,
        level: Some(level),
        f_hi: Some(nice(3.0 * fn_)),
        quantity: Quantity::Displacement,
        tab: TAB_MILES,
        ..RandomState::default()
    })
}

fn crossings(rng: &mut dyn Draw) -> Question<RandomState> {
    let nu0 = pick(rng, &[5.0, 10.0, 20.0, 50.0]);
    let k = pick(rng, &[2.0, 3.0, 4.0]);
    let rate = 60.0 * nu0 * (-0.5 * k * k).exp();
    Question::number(
        format!(
            "A Gaussian response crosses zero upward {} times a second. How many times a minute, on average, does it \
             cross {}σ upward?",
            sig(nu0),
            sig(k)
        ),
        rate,
        format!(
            "Rice: ν<sub>a</sub> = ν₀ e<sup>−a²/2σ²</sup> = {} × e<sup>−{}</sup> = {} a second, {} a minute.",
            sig(nu0),
            sig(k * k / 2.0),
            n3(rate / 60.0),
            n3(rate)
        ),
        "per minute",
    )
    .tolerance(0.02)
}

fn davenport(rng: &mut dyn Draw) -> Question<RandomState> {
    let fn_ = pick(rng, &[10.0, 20.0, 50.0, 100.0]);
    let minutes = pick(rng, &[1.0, 10.0, 60.0]);
    let cycles = fn_ * 60.0 * minutes;
    let r = (2.0 * cycles.ln()).sqrt();
    #[allow(clippy::approx_constant)] // the Python's 0.5772, as the solution prints it, not γ
    let factor = r + 0.5772 / r;
    Question::number(
        format!(
            "A narrow-band response at {} Hz runs for {} min. By Davenport, what is its expected largest peak, in \
             multiples of σ?",
            sig(fn_),
            sig(minutes)
        ),
        factor,
        format!(
            "ν₀T = {} × {} s = {} cycles; √(2 ln ν₀T) = {}, and the expected largest peak is that + 0.577/{} = {}σ: \
             well past 3σ.",
            sig(fn_),
            sig(60.0 * minutes),
            n3(cycles),
            n3(r),
            n3(r),
            n3(factor)
        ),
        "σ",
    )
    .tolerance(0.01)
    .setup(RandomState {
        tab: TAB_STATISTICS,
        ..RandomState::default()
    })
}

fn lines(rng: &mut dyn Draw) -> Question<RandomState> {
    let fn_ = pick(rng, &[2.0, 5.0, 10.0, 20.0]);
    let zeta = pick(rng, &[0.005, 0.01, 0.02, 0.05]);
    let fs = pick(rng, &[100.0, 200.0, 500.0, 1000.0]);
    let block = pick(rng, &[1024.0, 2048.0, 4096.0, 8192.0]);
    let width = 2.0 * zeta * fn_;
    let lines = width * block / fs;
    Question::number(
        format!(
            "A mode at {} Hz with ζ = {}, estimated by Welch's method from a record sampled at {} Hz in blocks of {}. \
             How many lines fall across its half-power width?",
            sig(fn_),
            sig(zeta),
            sig(fs),
            block as usize
        ),
        lines,
        format!(
            "The lines are f<sub>s</sub>/block = {} Hz apart; the half-power width is 2ζf<sub>n</sub> = {} Hz: {} \
             lines. Four or more resolve the peak.",
            n3(fs / block),
            n3(width),
            n3(lines)
        ),
        "lines",
    )
    .tolerance(0.02)
}

fn double_damping(_rng: &mut dyn Draw) -> Question<RandomState> {
    Question::choice(
        "A lightly damped mass on a shaken base: its damping is doubled. What happens to its RMS acceleration?".into(),
        0,
        "It falls by √2, to 71 %: Miles' a<sub>RMS</sub> = √((π/2) f<sub>n</sub> Q G) goes as √Q. The peak halves, \
         but it's twice as wide."
            .into(),
        &strings(&[
            "It falls to about 71 %",
            "It halves",
            "It falls to a quarter",
            "It stays the same",
        ]),
        &[
            "",
            "The peak halves, but it's twice as wide: the area, the mean square, halves, so the RMS falls by √2.",
            "Miles' mean square goes as Q and the RMS as √Q: half the Q is 1/√2 of the RMS, not a quarter.",
            "A broadband input feeds the resonance, whose area goes as Q: less Q, less response.",
        ],
    )
    .predict(RandomState {
        f_hi: Some(50.0),
        tab: TAB_MILES,
        ..one_mass(10.0, 0.04, 1.0)
    })
}

fn longer_record(_rng: &mut dyn Draw) -> Question<RandomState> {
    Question::choice(
        "A random response is recorded ten times as long. What happens to the largest peak you expect in it?".into(),
        0,
        "It grows a little: the largest peak goes as about √(2 ln ν₀T), so ten times the time adds only 10–20 % \
         (3.2σ over a hundred cycles, 3.9σ over a thousand)."
            .into(),
        &strings(&[
            "It grows a little",
            "It stays the same",
            "It grows about √10 times",
            "It grows ten times",
        ]),
        &[
            "",
            "A longer record has more cycles, and more chances of a rare large peak: it grows, as √(2 ln ν₀T).",
            "The largest peak grows only as √(2 ln ν₀T): 10–20 % for ten times the time.",
            "The response's σ doesn't change with the record's length, only the chance of a rare peak, which grows \
             slowly, as √(2 ln ν₀T).",
        ],
    )
    .predict(RandomState {
        tab: TAB_STATISTICS,
        ..RandomState::default()
    })
}

fn coarse_lines(_rng: &mut dyn Draw) -> Question<RandomState> {
    Question::choice(
        "Welch's block is cut to a sixteenth, so the lines are coarser than a mode's peak. What happens to the \
         estimated peak and the RMS?"
            .into(),
        0,
        "The peak comes out low and wide, smeared by the window over the coarse lines; the RMS, the area, is still \
         right."
            .into(),
        &strings(&[
            "The peak comes out low; the RMS is still right",
            "Both come out low",
            "The peak comes out high; the RMS low",
            "Neither changes",
        ]),
        &[
            "",
            "Coarse lines smear the peak sideways, but the area under the PSD, the mean square, is kept: only the peak's \
             height suffers.",
            "Smearing over wide lines can only spread the peak out, lowering it; the area, and so the RMS, stays.",
            "A line wider than the peak can't show its height: the window spreads it, and it comes out low and wide.",
        ],
    )
    .predict(RandomState {
        f_hi: Some(20.0),
        block: Some(256),
        speed: 20.0,
        ..one_mass(5.0, 0.01, 1.0)
    })
}

fn mass_line(_rng: &mut dyn Draw) -> Question<RandomState> {
    Question::choice(
        "A random force on a single mass, ζ = 0.1, its acceleration: the force's band is widened from 2 to 20 times \
         the natural frequency, the level kept. What happens to the RMS acceleration?"
            .into(),
        0,
        "It nearly doubles, 0.66 g to 1.19 g: far above resonance the mass's acceleration is the force over the mass \
         (the mass line), flat, so every hertz of the band adds to it. Miles' equation, which only sees the peak, \
         stays at 0.64 g."
            .into(),
        &strings(&["It grows a lot", "It hardly changes: the resonance dominates", "It falls"]),
        &[
            "",
            "That's Miles' view, which sees only the peak. Above resonance a mass's acceleration is F/m, flat, so every \
             hertz the band adds adds to it.",
            "A wider band at the same level adds force, and above resonance all of it shows in the acceleration (F/m): \
             it can only grow.",
        ],
    )
    .predict(RandomState {
        kind: Input::ForceOne,
        level: Some(1.0),
        f_hi: Some(100.0),
        block: Some(256),
        tab: TAB_MILES,
        ..one_mass(5.0, 0.1, 1.0)
    })
}

fn welch_spec(rng: &mut dyn Draw) -> Question<RandomState> {
    let fn_ = pick(rng, &[2.0, 5.0, 10.0]);
    let zeta = pick(rng, &[0.01, 0.02, 0.05]);
    let chain = one_mass(fn_, zeta, 1.0);
    let hi = 5.0 * fn_;
    let fs = 1.0 / (KEEP as f64 / (STEPS_A_PERIOD * hi));
    let shortest = *BLOCKS
        .iter()
        .find(|b| **b as f64 >= 4.0 * fs / (2.0 * zeta * fn_))
        .expect("a block long enough");
    let given = chain.clone();
    let goal = move |t: &RandomState| {
        let top = t.f_hi.expect("the page's state has them all");
        let block = t.block.expect("the page's state has them all") as f64;
        let rate = 1.0 / (KEEP as f64 / (STEPS_A_PERIOD * top));
        let width = t
            .chain()
            .and_then(|system| modal_analysis(&system).ok())
            .and_then(|r| r.modes.first().map(|m| 2.0 * m.zeta_modal * m.fn_hz()))
            .unwrap_or(f64::NAN);
        let first = |v: &[f64]| v.first().copied().unwrap_or(f64::NAN);
        vec![
            Requirement {
                wanted: "One mass".into(),
                now: t.masses.len().to_string(),
                met: t.masses.len() == 1,
                given: false,
            },
            kept("Its mass", first(&t.masses), given.masses[0], "kg"),
            kept("Its spring", first(&t.springs), given.springs[0], "N/m"),
            kept("Its damper", first(&t.dampers), given.dampers[0], "N·s/m"),
            kept("The band's top", top, hi, "Hz"),
            at_least("Lines across the half-power width", width * block / rate, 4.0, ""),
            at_most("Welch's block", block, shortest as f64, "samples"),
        ]
    };
    Question::spec(
        format!(
            "A single mass, f<sub>n</sub> = {} Hz and ζ = {}, on a base shaken to {} Hz (sampled at {} Hz). Choose \
             Welch's block so that four or more lines fall across the mode's half-power width, and no longer than \
             that needs: each block takes its own length to fill.",
            sig(fn_),
            sig(zeta),
            sig(hi),
            n3(fs)
        ),
        format!(
            "The half-power width is 2ζf<sub>n</sub> = {} Hz, so the lines must be {} Hz apart or closer: a block of \
             {} samples or more, {shortest} the shortest on offer, {} s of the run. Twice that would average half as \
             many blocks in the same time.",
            n3(2.0 * zeta * fn_),
            n3(zeta * fn_ / 2.0),
            n3(4.0 * fs / (2.0 * zeta * fn_)),
            n3(shortest as f64 / fs)
        ),
        RandomState {
            f_hi: Some(hi),
            block: Some(BLOCKS[0]),
            tab: TAB_PSD,
            ..chain.clone()
        },
        Box::new(goal),
        RandomState {
            f_hi: Some(hi),
            block: Some(shortest),
            tab: TAB_PSD,
            ..chain
        },
    )
}
