//! Signals & spectra's practice problems, as `course/signals_trials.py`'s `PROBLEMS`: each question's numbers printed
//! round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/signals_problems.json`, made from the Python's draws. A problem's title and hint are the export's
//! (`native/data/signals_page.json`).

use crate::live_signals::Drive;
use crate::practice::{Draw, Problem, Question, Requirement, at_least, at_most, number, pick, rounded};
use crate::signals::{FILTER_RATIO, Window, apparent, blocks_needed, mass_loaded, usable_band, window_props};
use crate::signals_views::{BLOCKS, Scale, SignalsState, Start, TAB_SENSORS};
use crate::text;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<SignalsState>; 10] = [
    Problem {
        key: "alias",
        make: alias,
    },
    Problem {
        key: "line-spacing",
        make: line_spacing,
    },
    Problem {
        key: "record-length",
        make: record_length,
    },
    Problem {
        key: "scalloping",
        make: scalloping,
    },
    Problem {
        key: "accelerometer-band",
        make: accelerometer_band,
    },
    Problem {
        key: "mass-loading",
        make: mass_loading,
    },
    Problem {
        key: "faster-sampling",
        make: faster_sampling,
    },
    Problem {
        key: "more-averages",
        make: more_averages,
    },
    Problem {
        key: "longer-block",
        make: longer_block,
    },
    Problem {
        key: "acquisition-spec",
        make: acquisition_spec,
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

/// Python's `round` of a float to an integer: halves to even.
fn round_even(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// The trials' struck mode (`STRUCK`): a 1 kg body at 50 Hz with ζ = 0.01, struck as each block starts, no window,
/// one blow a block.
pub fn struck() -> SignalsState {
    SignalsState {
        stiffness: 98_696.0,
        #[allow(clippy::approx_constant)] // the trials' 6.283 N·s/m (ζ = 0.01), not 2π
        damping: 6.283,
        drive: Drive::None,
        auto_hit: true,
        overlap: 0.0,
        window: Window::Rectangular,
        block: 4096,
        start: Some(Start::Run),
        ..SignalsState::default()
    }
}

fn settled() -> SignalsState {
    SignalsState {
        start: Some(Start::Settled),
        ..SignalsState::default()
    }
}

fn alias(rng: &mut dyn Draw) -> Question<SignalsState> {
    let fs = pick(rng, &[500.0, 1000.0, 1024.0, 2000.0, 2048.0]);
    let f = rounded(fs * pick(rng, &[0.6, 0.7, 0.85, 1.15, 1.3, 1.6, 2.2]), 3);
    let shown = apparent(f, fs);
    Question::number(
        format!(
            "A {} Hz tone is sampled at {} Hz with no anti-alias filter. At what frequency does it show in the \
             spectrum?",
            n3(f),
            sig(fs)
        ),
        shown,
        format!(
            "Nyquist is f<sub>s</sub>/2 = {} Hz, below the tone, so it folds back: the samples fit a sine at |f − \
             kf<sub>s</sub>| for the k that lands in 0 … f<sub>s</sub>/2, here {} Hz.",
            n3(fs / 2.0),
            n3(shown)
        ),
        "Hz",
    )
    .setup(SignalsState {
        f1: f,
        force2: 0.0,
        fs,
        filtered: false,
        window: Window::Hann,
        ..settled()
    })
}

fn line_spacing(rng: &mut dyn Draw) -> Question<SignalsState> {
    let fs = pick(rng, &[512.0, 1000.0, 1024.0, 2048.0, 4096.0, 5000.0]);
    let blocks: Vec<f64> = BLOCKS[2..].iter().map(|b| *b as f64).collect();
    let n = pick(rng, &blocks) as usize;
    Question::number(
        format!(
            "An analyzer takes blocks of {n} samples at {} Hz. How far apart are the spectrum's lines?",
            sig(fs)
        ),
        fs / n as f64,
        format!(
            "The block lasts T = N/f<sub>s</sub> = {} s, and the lines are Δf = 1/T = f<sub>s</sub>/N = {} Hz apart.",
            n3(n as f64 / fs),
            n3(fs / n as f64)
        ),
        "Hz",
    )
    .setup(SignalsState {
        fs,
        block: n,
        ..settled()
    })
}

fn record_length(rng: &mut dyn Draw) -> Question<SignalsState> {
    let fs = pick(rng, &[1024.0, 2048.0, 4096.0]);
    let n = pick(rng, &[1024.0, 2048.0, 4096.0, 8192.0]) as usize;
    let averages = pick(rng, &[4.0, 8.0, 10.0, 20.0]) as usize;
    let overlap = pick(rng, &[0.0, 50.0, 75.0]);
    let samples = blocks_needed(n, averages, overlap / 100.0);
    let step = round_even(n as f64 * (1.0 - overlap / 100.0));
    Question::number(
        format!(
            "{averages} averages of {n}-sample blocks at {} Hz, overlapping by {} %. How long a record does that take?",
            sig(fs),
            sig(overlap)
        ),
        samples as f64 / fs,
        format!(
            "Each new block starts {} % of a block, {step} samples, after the last: N + (n − 1) × {step} = {samples} \
             samples, {} s.",
            sig(100.0 - overlap),
            n3(samples as f64 / fs)
        ),
        "s",
    )
    .setup(SignalsState {
        fs,
        block: n,
        averages,
        overlap,
        drive: Drive::Noise,
        scale: Scale::Psd,
        start: Some(Start::Run),
        ..SignalsState::default()
    })
}

fn scalloping(rng: &mut dyn Draw) -> Question<SignalsState> {
    let kind = [Window::Rectangular, Window::Hann][rng.below(2)];
    let a = pick(rng, &[1.0, 2.0, 5.0, 10.0]);
    let loss = -window_props(kind, 1024).scalloping_db; // dB
    let reads = a * 10f64.powf(-loss / 20.0);
    let name = if kind == Window::Rectangular {
        "no window".to_string()
    } else {
        format!("a {} window", kind.name())
    };
    Question::number(
        format!(
            "A tone of amplitude {} lies exactly half-way between two lines. With {name}, what amplitude does the \
             largest line read?",
            sig(a)
        ),
        reads,
        format!(
            "Half-way between lines is the worst place: the window's spectrum half a line from its center, the \
             scalloping loss, is {} dB for {name}: {} × 10<sup>−{}/20</sup> = {}. (No window: 2/π, 3.92 dB; Hann 1.42 \
             dB; a flat top, almost none: that's what it's for.)",
            n3(loss),
            sig(a),
            n3(loss),
            n3(reads)
        ),
        "",
    )
    .setup(SignalsState {
        f1: 50.5,
        force2: 0.0,
        window: kind,
        ..settled()
    })
}

fn accelerometer_band(rng: &mut dyn Draw) -> Question<SignalsState> {
    let fn_ = pick(rng, &[10000.0, 20000.0, 30000.0, 50000.0]);
    let zeta = 0.01;
    let r = usable_band(zeta, 0.05, true);
    Question::number(
        format!(
            "A piezoelectric accelerometer resonates at {} kHz, almost undamped (ζ = 0.01). Up to what frequency \
             does it read the acceleration within 5 %?",
            sig(fn_ / 1000.0)
        ),
        r * fn_,
        format!(
            "It reads 1/|1 − r² + 2iζr| of the truth; with ζ small, 1/(1 − r²) = 1.05 at r = √(1 − 1/1.05) = {}: {} \
             Hz, about a fifth of its f<sub>n</sub>.",
            n3(r),
            n3(r * fn_)
        ),
        "Hz",
    )
    .setup(SignalsState {
        sensor_hz: fn_,
        sensor_zeta: zeta,
        tab: TAB_SENSORS,
        ..SignalsState::default()
    })
}

fn mass_loading(rng: &mut dyn Draw) -> Question<SignalsState> {
    let f = pick(rng, &[100.0, 200.0, 500.0, 1000.0]);
    let m = pick(rng, &[0.2, 0.5, 1.0, 2.0]);
    let ms = pick(rng, &[0.005, 0.01, 0.03, 0.05]);
    let shift = f - mass_loaded(f, m, ms);
    Question::number(
        format!(
            "A {} g accelerometer is fixed where a {} Hz mode's modal mass is {} kg. How far does it lower the mode's \
             frequency?",
            sig(1000.0 * ms),
            sig(f),
            sig(m)
        ),
        shift,
        format!(
            "Its mass adds to the modal mass, the stiffness unchanged: f √(m/(m + m<sub>s</sub>)) = {} × √({}/{}) = \
             {} Hz, {} Hz lower.",
            sig(f),
            sig(m),
            n3(m + ms),
            number(f - shift, 5),
            n3(shift)
        ),
        "Hz",
    )
    .tolerance(0.03)
    .setup(SignalsState {
        tab: TAB_SENSORS,
        ..struck()
    })
}

fn faster_sampling(_rng: &mut dyn Draw) -> Question<SignalsState> {
    Question::choice(
        "An analyzer's sample rate is doubled, its block still the same number of samples. What happens to the \
         spacing between lines?"
            .into(),
        0,
        "It doubles: Δf = f<sub>s</sub>/N, or 1/T with the block now half as long. A higher f<sub>s</sub> reaches \
         higher frequencies, but only a longer block resolves finer."
            .into(),
        &strings(&["It doubles (coarser)", "It halves (finer)", "It stays the same"]),
        &[
            "",
            "A higher f<sub>s</sub> reaches higher frequencies, not finer ones: Δf = f<sub>s</sub>/N doubles, the \
             block now half as long in time.",
            "Δf = f<sub>s</sub>/N: twice the sample rate over the same N samples is twice the spacing.",
        ],
    )
    .predict(SignalsState {
        fs: 2048.0,
        f2: 51.0,
        force2: 0.5,
        ..settled()
    })
}

fn more_averages(rng: &mut dyn Draw) -> Question<SignalsState> {
    let n = pick(rng, &[4.0, 16.0]) as usize;
    let last = format!("The level stays, but each line's scatter falls, to 1/√{n} of a single block's 100 %.");
    Question::choice(
        format!("A noise PSD is averaged over {n} blocks instead of one. What happens to it?"),
        0,
        format!(
            "Its level stays (the density doesn't depend on the averaging), but each line's scatter falls to 1/√{n} of \
             the single block's 100 %."
        ),
        &[
            format!("The level stays; the scatter falls to 1/√{n}"),
            format!("The level falls to 1/{n}"),
            format!("The level falls to 1/√{n}"),
            "Nothing changes".to_string(),
        ],
        &[
            "",
            "Averaging takes the mean of the blocks' PSDs, which is the same density: only its scatter falls.",
            "That's how the scatter falls; the level, the mean of the blocks' densities, stays.",
            &last,
        ],
    )
    .predict(SignalsState {
        drive: Drive::Noise,
        averages: n,
        scale: Scale::Psd,
        start: Some(Start::Run),
        ..SignalsState::default()
    })
}

fn longer_block(_rng: &mut dyn Draw) -> Question<SignalsState> {
    Question::choice(
        "A tone sits in white noise, read on a peak amplitude spectrum. The block is made 16 times longer (same sample \
         rate). What happens to the tone's line and to the noise around it?"
            .into(),
        0,
        "The tone stays at its amplitude; the noise in each line falls to a quarter (√16), since each line now holds \
         the noise in a band a sixteenth as wide. That is how a tone is dug out of noise."
            .into(),
        &strings(&[
            "The tone stays; the noise falls to a quarter",
            "Both stay the same",
            "The tone grows 16 times; the noise stays",
            "Both fall to a quarter",
        ]),
        &[
            "",
            "Each line now holds the noise of a band a sixteenth as wide, so the noise in it falls by √16; the tone, all \
             in one line, keeps its amplitude.",
            "A peak amplitude spectrum reads a tone at its amplitude whatever the block; it's the noise per line that \
             falls, by √16.",
            "The tone's power sits in one line however fine the lines are, so its amplitude stays; only the noise per \
             line falls.",
        ],
    )
    .predict(SignalsState {
        force2: 0.0,
        noise: 2.0,
        block: 16384,
        ..settled()
    })
}

fn acquisition_spec(rng: &mut dyn Draw) -> Question<SignalsState> {
    let top = pick(rng, &[100.0, 200.0, 400.0]);
    let gap = pick(rng, &[0.5, 1.0, 2.0]);
    let averages = pick(rng, &[4.0, 8.0]) as usize;
    let fs = rounded(1.1 * FILTER_RATIO * top, 2);
    let n = *BLOCKS
        .iter()
        .find(|b| fs / **b as f64 <= gap / 4.0)
        .expect("a block fine enough");
    let longest = rounded(1.2 * blocks_needed(n, averages, 0.5) as f64 / fs, 2);
    let goal = move |t: &SignalsState| {
        let record = blocks_needed(t.block, t.averages, t.overlap / 100.0) as f64 / t.fs;
        vec![
            Requirement {
                wanted: "The anti-alias filter on".into(),
                now: if t.filtered { "on" } else { "off" }.into(),
                met: t.filtered,
                given: false,
            },
            at_least("The good band, f<sub>s</sub>/2.56", t.fs / FILTER_RATIO, top, "Hz"),
            at_most("The lines' spacing Δf", t.fs / t.block as f64, gap / 4.0, "Hz"),
            at_least("Averages", t.averages as f64, averages as f64, ""),
            at_most("The record", record, longest, "s"),
        ]
    };
    let tones = SignalsState {
        f1: top - gap,
        f2: top,
        force2: 0.5,
        ..settled()
    };
    Question::spec(
        format!(
            "Two tones {} Hz apart near {} Hz are to be measured with an anti-alias filter, at least 4 lines apart (Δf \
             ≤ {} Hz), averaged {averages} times, all from a record no longer than {} s. Set up the acquisition.",
            sig(gap),
            sig(top),
            n3(gap / 4.0),
            number(longest, 2)
        ),
        format!(
            "The filter keeps f<sub>s</sub>/2.56, so f<sub>s</sub> ≥ 2.56 × {} = {} Hz; no higher than needed, since \
             Δf = f<sub>s</sub>/N and the block's length T = 1/Δf ≥ {} s is fixed by the resolution. With \
             f<sub>s</sub> = {} Hz, N = {n} gives Δf = {} Hz. {averages} blocks end to end take {} s, too long; \
             overlapping them by 50 % takes {} s.",
            sig(top),
            number(2.56 * top, 4),
            n3(4.0 / gap),
            number(fs, 2),
            n3(fs / n as f64),
            n3(averages as f64 * n as f64 / fs),
            n3(blocks_needed(n, averages, 0.5) as f64 / fs)
        ),
        SignalsState {
            filtered: false,
            ..tones
        },
        Box::new(goal),
        SignalsState {
            fs,
            block: n,
            averages,
            overlap: 50.0,
            ..tones
        },
    )
}
