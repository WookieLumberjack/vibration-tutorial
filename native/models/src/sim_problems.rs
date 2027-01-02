//! Simulation & modal analysis's practice problems, as `course/sim_trials.py`'s `PROBLEMS`: each question's numbers
//! printed round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/sim_problems.json`, made from the Python's draws. A problem's title, hint and figure are the
//! export's (`native/data/sim_page.json`).

use crate::chain::ChainSystem;
use crate::forcing::ForceKind;
use crate::modal::{frf, modal_analysis};
use crate::oscillator::TWO_PI;
use crate::practice::{Draw, Problem, Question, Requirement, at_least, at_most, kept, number, pick, rounded};
use crate::sim_trials::{COORD_MODAL, SimTrial, chain};
use crate::text;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<SimTrial>; 16] = [
    Problem {
        key: "lowest-frequency",
        make: lowest_frequency,
    },
    Problem {
        key: "shape-ratio",
        make: shape_ratio,
    },
    Problem {
        key: "rayleigh",
        make: rayleigh,
    },
    Problem {
        key: "dunkerley",
        make: dunkerley,
    },
    Problem {
        key: "proportional-zeta",
        make: proportional_zeta,
    },
    Problem {
        key: "absorber-stiffness",
        make: absorber_stiffness,
    },
    Problem {
        key: "proportional-release",
        make: proportional_release,
    },
    Problem {
        key: "one-strong-damper",
        make: one_strong_damper,
    },
    Problem {
        key: "stiffer-damper",
        make: stiffer_damper,
    },
    Problem {
        key: "best-damper-spec",
        make: best_damper_spec,
    },
    Problem {
        key: "absorber-at-tuning",
        make: absorber_at_tuning,
    },
    Problem {
        key: "absorber-spec",
        make: absorber_spec,
    },
    Problem {
        key: "approx-zeta",
        make: approx_zeta,
    },
    Problem {
        key: "made-proportional",
        make: made_proportional,
    },
    Problem {
        key: "drift-time",
        make: drift_time,
    },
    Problem {
        key: "damper-at-top",
        make: damper_at_top,
    },
];

/// The view's `number(x, 6)`: the inputs as drawn.
fn sig(x: f64) -> String {
    text::number(x, 6)
}

/// The practice module's `number(x)`: 3 figures, trailing zeros kept.
fn n3(x: f64) -> String {
    number(x, 3)
}

fn r3(x: f64) -> f64 {
    rounded(x, 3)
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn undamped(masses: &[f64], springs: &[f64]) -> ChainSystem {
    let n = masses.len();
    ChainSystem::new(masses.to_vec(), springs.to_vec(), vec![0.0; n], vec![0.0; n], 1.0).expect("a chain")
}

fn two_masses(rng: &mut dyn Draw) -> (f64, f64, f64, f64) {
    (
        pick(rng, &[1.0, 2.0, 4.0]),
        pick(rng, &[0.5, 1.0, 2.0]),
        pick(rng, &[200.0, 400.0, 800.0]),
        pick(rng, &[100.0, 200.0, 400.0]),
    )
}

fn two_mass_setup(m1: f64, m2: f64, k1: f64, k2: f64) -> SimTrial {
    SimTrial {
        masses: vec![m1, m2],
        springs: vec![k1, k2],
        dampers: vec![0.2, 0.2],
        release: Some(0),
        ..SimTrial::default()
    }
}

fn lowest_frequency(rng: &mut dyn Draw) -> Question<SimTrial> {
    let (m1, m2, k1, k2) = two_masses(rng);
    let w = modal_analysis(&undamped(&[m1, m2], &[k1, k2])).expect("modes").modes[0].omega_n;
    Question::number(
        format!(
            "A chain of two masses: m<sub>1</sub> = {} kg on k<sub>1</sub> = {} N/m to the ground, and m<sub>2</sub> \
             = {} kg on k<sub>2</sub> = {} N/m to m<sub>1</sub>. What is its lowest natural frequency?",
            sig(m1),
            sig(k1),
            sig(m2),
            sig(k2)
        ),
        w / TWO_PI,
        format!(
            "K = [[k<sub>1</sub> + k<sub>2</sub>, −k<sub>2</sub>], [−k<sub>2</sub>, k<sub>2</sub>]], M = \
             diag(m<sub>1</sub>, m<sub>2</sub>); det(K − ω²M) = 0 is a quadratic in ω²: m<sub>1</sub>m<sub>2</sub>ω⁴ \
             − ((k<sub>1</sub> + k<sub>2</sub>)m<sub>2</sub> + k<sub>2</sub>m<sub>1</sub>)ω² + \
             k<sub>1</sub>k<sub>2</sub> = 0. Its smaller root is ω² = {}, so f<sub>1</sub> = {}/2π = {} Hz.",
            n3(w * w),
            n3(w),
            n3(w / TWO_PI)
        ),
        "Hz",
    )
    .setup(two_mass_setup(m1, m2, k1, k2))
}

fn shape_ratio(rng: &mut dyn Draw) -> Question<SimTrial> {
    let (m1, m2, k1, k2) = two_masses(rng);
    let w = modal_analysis(&undamped(&[m1, m2], &[k1, k2])).expect("modes").modes[0].omega_n;
    let w2 = r3(w * w);
    let ratio = (k1 + k2 - w2 * m1) / k2;
    Question::number(
        format!(
            "The same kind of chain: m<sub>1</sub> = {} kg on k<sub>1</sub> = {} N/m, m<sub>2</sub> = {} kg on \
             k<sub>2</sub> = {} N/m. Its first mode has ω² = {} (rad/s)². In that mode, how far does m<sub>2</sub> \
             move for each unit m<sub>1</sub> moves?",
            sig(m1),
            sig(k1),
            sig(m2),
            sig(k2),
            n3(w2)
        ),
        ratio,
        format!(
            "The first row of (K − ω²M)φ = 0: (k<sub>1</sub> + k<sub>2</sub> − ω²m<sub>1</sub>)φ<sub>1</sub> = \
             k<sub>2</sub>φ<sub>2</sub>, so φ<sub>2</sub>/φ<sub>1</sub> = ({} − {} × {})/{} = {}: positive, the \
             masses move together.",
            sig(k1 + k2),
            n3(w2),
            sig(m1),
            sig(k2),
            n3(ratio)
        ),
        "",
    )
    .setup(two_mass_setup(m1, m2, k1, k2))
}

fn rayleigh(rng: &mut dyn Draw) -> Question<SimTrial> {
    let m = pick(rng, &[1.0, 2.0, 5.0]);
    let k = pick(rng, &[200.0, 400.0, 1000.0]);
    let guess = pick(rng, &[1.5, 2.0, 3.0]);
    let system = undamped(&[m, m], &[k, k]);
    // xᵀKx for x = (1, guess), K = [[2k, −k], [−k, k]], summed as numpy does
    let xkx = (2.0 * k - k * guess) + guess * (-k + k * guess);
    let xx = 1.0 + guess * guess;
    let w2 = xkx / (m * xx);
    let exact = modal_analysis(&system).expect("modes").modes[0].fn_hz();
    Question::number(
        format!(
            "Two {} kg masses on two {} N/m springs (ground, m<sub>1</sub>, m<sub>2</sub>). Guess the first mode's \
             shape as x = (1, {}). What frequency does Rayleigh's quotient give?",
            sig(m),
            sig(k),
            sig(guess)
        ),
        w2.sqrt() / TWO_PI,
        format!(
            "ω² ≈ xᵀKx / xᵀMx: the springs stretch by 1 and {}, so xᵀKx = {}(1 + {}) = {}; xᵀMx = {}(1 + {}) = {}. ω² \
             = {}, f = {} Hz, above the exact {} Hz, as it always is.",
            n3(guess - 1.0),
            sig(k),
            n3((guess - 1.0).powi(2)),
            n3(xkx),
            sig(m),
            n3(guess * guess),
            n3(m * xx),
            n3(w2),
            n3(w2.sqrt() / TWO_PI),
            n3(exact)
        ),
        "Hz",
    )
    .setup(SimTrial {
        masses: vec![m, m],
        springs: vec![k, k],
        dampers: vec![0.2, 0.2],
        release: Some(0),
        ..SimTrial::default()
    })
}

fn dunkerley(rng: &mut dyn Draw) -> Question<SimTrial> {
    let (m1, m2, k1, k2) = two_masses(rng);
    let s = m1 / k1 + m2 * (1.0 / k1 + 1.0 / k2);
    let exact = modal_analysis(&undamped(&[m1, m2], &[k1, k2])).expect("modes").modes[0].fn_hz();
    Question::number(
        format!(
            "Two masses: m<sub>1</sub> = {} kg on k<sub>1</sub> = {} N/m to the ground, m<sub>2</sub> = {} kg on \
             k<sub>2</sub> = {} N/m to m<sub>1</sub>. What lower bound on f<sub>1</sub> does Dunkerley's sum give?",
            sig(m1),
            sig(k1),
            sig(m2),
            sig(k2)
        ),
        1.0 / s.sqrt() / TWO_PI,
        format!(
            "The flexibilities at each mass: (K<sup>−1</sup>)<sub>11</sub> = 1/k<sub>1</sub>, \
             (K<sup>−1</sup>)<sub>22</sub> = 1/k<sub>1</sub> + 1/k<sub>2</sub>. 1/ω² ≈ \
             m<sub>1</sub>(K<sup>−1</sup>)<sub>11</sub> + m<sub>2</sub>(K<sup>−1</sup>)<sub>22</sub> = {} s², so ω = \
             {} rad/s, f = {} Hz, below the exact {} Hz.",
            n3(s),
            n3(1.0 / s.sqrt()),
            n3(1.0 / s.sqrt() / TWO_PI),
            n3(exact)
        ),
        "Hz",
    )
    .setup(two_mass_setup(m1, m2, k1, k2))
}

fn proportional_zeta(rng: &mut dyn Draw) -> Question<SimTrial> {
    let beta = pick(rng, &[0.002, 0.005, 0.01]);
    let r = pick(rng, &[2.0, 3.0, 4.0]) as usize;
    let uniform = ChainSystem::uniform(4, 1.0, 400.0, 2.0).expect("a chain");
    let w = r3(modal_analysis(&uniform).expect("modes").modes[r - 1].omega_n);
    Question::number(
        format!(
            "The default chain (four 1 kg masses on 400 N/m springs) has every damper β = {} s times its spring. \
             Mode {r} is at ω = {} rad/s. What is its damping ratio?",
            sig(beta),
            n3(w)
        ),
        beta * w / 2.0,
        format!(
            "C = βK keeps the modes real, and each mode's ζ = φᵀCφ/2ω = βω²/2ω = βω/2 = {} × {}/2 = {}: the higher \
             modes are damped more.",
            sig(beta),
            n3(w),
            n3(beta * w / 2.0)
        ),
        "",
    )
    .setup(SimTrial {
        damping: (0..4).map(|i| (i, 400.0 * beta)).collect(),
        coords: COORD_MODAL,
        release: Some(r - 1),
        ..SimTrial::default()
    })
}

fn absorber_stiffness(rng: &mut dyn Draw) -> Question<SimTrial> {
    let m = pick(rng, &[1.0, 2.0, 5.0]);
    let k = pick(rng, &[400.0, 1000.0, 2000.0]);
    let ma = r3(pick(rng, &[0.05, 0.1, 0.2]) * m);
    let f = r3((k / m).sqrt() / TWO_PI);
    let ka = ma * (TWO_PI * f).powi(2);
    Question::number(
        format!(
            "A {} kg machine on {} N/m is shaken at {} Hz. A {} kg absorber is to be hung on it to hold it still at \
             that frequency. What spring should the absorber have?",
            sig(m),
            sig(k),
            n3(f),
            n3(ma)
        ),
        ka,
        format!(
            "Tuned to the drive, the absorber's spring pushes back with the whole force and the machine stands \
             still: k<sub>a</sub> = m<sub>a</sub>(2πf)² = {} × {}² = {} N/m.",
            n3(ma),
            n3(TWO_PI * f),
            n3(ka)
        ),
        "N/m",
    )
    .setup(SimTrial {
        masses: vec![m, ma],
        springs: vec![k, rounded(ka, 4)],
        dampers: vec![0.2, 0.0],
        target: Some(0),
        freq_hz: Some(f),
        apply: true,
        frf_tab: true,
        ..SimTrial::default()
    })
}

fn modal_release(r: usize) -> SimTrial {
    SimTrial {
        coords: COORD_MODAL,
        by_mode: true,
        speed: 0.25,
        window: 2.05,
        release: Some(r),
        ..SimTrial::default()
    }
}

fn proportional_release(rng: &mut dyn Draw) -> Question<SimTrial> {
    let r = pick(rng, &[2.0, 4.0]) as usize; // the trial lets go mode 3
    Question::choice(
        format!(
            "The default chain, its dampers proportional to its springs (C = βK), is released in mode {r}'s shape. \
             What do the other modes do as it decays?"
        ),
        0,
        format!(
            "Nothing: proportional damping doesn't couple the modes, so each modal coordinate obeys its own equation \
             and only mode {r}'s has started moving. It decays in one clean shape."
        ),
        &[
            "They stay still".into(),
            format!("They pick up energy from mode {r}"),
            "They all decay together".into(),
        ],
        &[
            "",
            "That takes damping that couples the modes. C = βK is diagonal in the modal coordinates, so no energy \
             passes between them.",
            "Only one mode was started: the others have nothing to decay from.",
        ],
    )
    .predict(modal_release(r - 1))
}

fn one_strong_damper(_rng: &mut dyn Draw) -> Question<SimTrial> {
    Question::choice(
        "The default chain with only its last damper made strong (c<sub>4</sub> = 15 N·s/m, the others 2) is released \
         in mode 2's shape. What do the other modes do?"
            .into(),
        0,
        "They pick up energy: the damping is no longer proportional, φᵀCφ has terms off the diagonal, and they couple \
         the modes, whichever damper is the odd one out."
            .into(),
        &strings(&[
            "They pick up energy from mode 2",
            "They stay still",
            "They lose energy to mode 2",
        ]),
        &[
            "",
            "That holds for proportional damping. One strong damper, first or last, makes φᵀCφ non-diagonal, and its \
             terms off the diagonal pass energy between the modes.",
            "They start with none to lose: only mode 2 was released.",
        ],
    )
    .predict(SimTrial {
        damping: vec![(3, 15.0)],
        ..modal_release(1)
    })
}

fn absorber_at_tuning(_rng: &mut dyn Draw) -> Question<SimTrial> {
    Question::choice(
        "A machine with an undamped absorber tuned to the drive's frequency is driven at that frequency. What does \
         the machine do once the start-up has died away?"
            .into(),
        0,
        "It stands still: the absorber swings so that its spring pushes on the machine with exactly the opposite of \
         the applied force. (The absorber adds two new resonances either side, though.)"
            .into(),
        &strings(&[
            "It stands still",
            "It swings at resonance",
            "It swings half as much as without the absorber",
        ]),
        &[
            "",
            "The absorber splits the machine's resonance into two, either side of the tuning; at the tuning itself the \
             machine sits at an antiresonance.",
            "Undamped and tuned exactly, the absorber cancels the force on the machine wholly, not by half.",
        ],
    )
    .predict(SimTrial {
        preset: "Vibration absorber".into(),
        apply: true,
        frf_tab: true,
        ..SimTrial::default()
    })
}

fn absorber_spec(rng: &mut dyn Draw) -> Question<SimTrial> {
    let m = pick(rng, &[1.0, 2.0, 5.0]);
    let k = pick(rng, &[400.0, 1000.0, 2000.0]);
    let c = r3(0.04 * (k * m).sqrt());
    let force = pick(rng, &[1.0, 2.0, 5.0]);
    let f = r3((k / m).sqrt() / TWO_PI);
    let w2 = (TWO_PI * f).powi(2);
    let cap = r3(0.2 * m);
    let ma = r3(0.8 * cap);
    let ka = rounded(ma * w2, 5);
    let stroke = rounded(1.2e3 * force / ka, 2); // mm: the absorber's swing ≈ F/k_a
    let alone_system = ChainSystem::new(vec![m], vec![k], vec![c], vec![0.0], 1.0).expect("a chain");
    let alone = 1e3 * force * frf(&alone_system, &[f], 0)[0][0].norm();
    let still = rounded(0.01 * alone, 2); // mm: a hundredth of its swing without the absorber
    let goal = move |t: &SimTrial| {
        let system = chain(t).expect("a chain");
        let driven = matches!(t.kind, None | Some(ForceKind::Harmonic)) && t.base.is_none();
        let (amp, hz) = (t.force.unwrap_or(0.0), t.freq_hz.unwrap_or(0.0));
        let drive = Requirement {
            wanted: format!("The drive: {} N at {} Hz on m<sub>1</sub>", sig(force), n3(f)),
            now: format!("{} N at {} Hz on m{}", n3(amp), n3(hz), t.target.unwrap_or(0) + 1),
            met: driven && t.target == Some(0) && (amp - force).abs() <= 0.005 * force && (hz - f).abs() <= 0.0005 * f,
            given: false,
        };
        let x: Vec<f64> = if system.n() == 2 {
            frf(&system, &[f], 0)[0]
                .iter()
                .map(|h| 1e3 * force * h.norm())
                .collect()
        } else {
            vec![f64::INFINITY; 2]
        };
        let n = system.n();
        vec![
            kept("The machine's mass m<sub>1</sub>", system.masses()[0], m, "kg"),
            kept("Its mount k<sub>1</sub>", system.stiffness()[0], k, "N/m"),
            kept("Its damper c<sub>1</sub>", system.damping()[0], c, "N·s/m"),
            drive,
            Requirement {
                wanted: "One absorber (two masses)".into(),
                now: format!("{n} mass{}", if n > 1 { "es" } else { "" }),
                met: n == 2,
                given: false,
            },
            at_most(
                "The absorber's mass",
                if n > 1 { system.masses()[1] } else { 0.0 },
                cap,
                "kg",
            ),
            at_most("The machine's swing", x[0], still, "mm"),
            at_most("The absorber's swing", x[1], stroke, "mm"),
        ]
    };
    let on = |masses: Vec<f64>, springs: Vec<f64>, dampers: Vec<f64>| SimTrial {
        masses,
        springs,
        dampers,
        target: Some(0),
        freq_hz: Some(f),
        force: Some(force),
        frf_tab: true,
        ..SimTrial::default()
    };
    Question::spec(
        format!(
            "A {} kg machine on a {} N/m mount with a {} N·s/m damper is shaken by {} N at {} Hz, its resonance. Hang \
             an absorber on it (a second mass on its own spring) so the machine swings no more than ±{} mm. The \
             absorber may weigh {} kg at most, and has room to swing ±{} mm.",
            sig(m),
            sig(k),
            n3(c),
            sig(force),
            n3(f),
            number(still, 2),
            n3(cap),
            number(stroke, 2)
        ),
        format!(
            "Tuned to the drive, k<sub>a</sub> = m<sub>a</sub>ω² with ω² = {}, the absorber's spring cancels the \
             force: the machine stands still and the absorber swings F/k<sub>a</sub>. Room for ±{} mm needs \
             k<sub>a</sub> ≥ {} N/m, so m<sub>a</sub> ≥ {} kg. Take {} kg on {} N/m, with no damper (one would let \
             the machine move). Without it the machine swings ±{} mm.",
            n3(w2),
            number(stroke, 2),
            n3(1e3 * force / stroke),
            n3(1e3 * force / stroke / w2),
            n3(ma),
            number(ka, 5),
            n3(alone)
        ),
        on(vec![m], vec![k], vec![c]),
        Box::new(goal),
        on(vec![m, ma], vec![k, ka], vec![c, 0.0]),
    )
}

fn stiffer_damper(_rng: &mut dyn Draw) -> Question<SimTrial> {
    Question::choice(
        "A single damper at the base of the chain is made stiffer and stiffer. What does mode 1's exact damping \
         ratio do?"
            .into(),
        0,
        "It rises to a peak and falls again: a stiff damper holds its ends together and stops working, and the \
         chain's modes become those with that joint locked. The approximation's ζ keeps rising."
            .into(),
        &strings(&["It rises, then falls", "It keeps rising", "It rises, then levels off"]),
        &[
            "",
            "That's the modal-damping approximation, which keeps the undamped shape. A very stiff damper locks its \
             ends together and stops working, so the exact ζ falls again.",
            "A damper too stiff to stretch takes no energy: the exact ζ falls back toward zero as it locks its joint.",
        ],
    )
    .predict(SimTrial {
        dampers: vec![20.0, 0.0, 0.0, 0.0],
        damping_tab: true,
        curves: true,
        ..SimTrial::default()
    })
}

fn all_close(a: &[f64], value: f64, rtol: f64) -> bool {
    a.iter().all(|x| (x - value).abs() <= 1e-8 + rtol * value.abs())
}

fn best_damper_spec(rng: &mut dyn Draw) -> Question<SimTrial> {
    let least = pick(rng, &[0.12, 0.13, 0.14]);
    let goal = move |t: &SimTrial| {
        let system = chain(t).expect("a chain");
        let n = system.n();
        let same = n == 4 && all_close(system.masses(), 1.0, 0.005) && all_close(system.stiffness(), 400.0, 0.005);
        let others: f64 = if n > 1 { system.damping()[1..].iter().sum() } else { 0.0 };
        let zeta = modal_analysis(&system).expect("modes").modes[0]
            .damped
            .as_ref()
            .map_or(0.0, |d| -d.eigenvalue.re / d.eigenvalue.norm());
        vec![
            Requirement {
                wanted: "The default chain's masses and springs".into(),
                now: format!("{n} masses"),
                met: same,
                given: false,
            },
            Requirement {
                wanted: "Only a damper at the base (c<sub>2</sub> … c<sub>4</sub> = 0)".into(),
                now: format!("{} N·s/m besides", n3(others)),
                met: others == 0.0,
                given: false,
            },
            at_least("Mode 1's exact ζ", zeta, least, ""),
        ]
    };
    let with = |c1: f64| SimTrial {
        dampers: vec![c1, 0.0, 0.0, 0.0],
        damping_tab: true,
        ..SimTrial::default()
    };
    Question::spec(
        format!(
            "The default chain with only one damper, at its base. Choose c<sub>1</sub> so mode 1's exact damping \
             ratio is at least {}.",
            sig(least)
        ),
        "Mode 1's ζ rises with c<sub>1</sub> to a peak of 0.147 at about 60 N·s/m, then falls as the damper locks m1 \
         to the wall (the Damping tab draws it); a stiffer damper is worse, not better. Anything near 60 N·s/m does."
            .into(),
        with(5.0),
        Box::new(goal),
        with(60.0),
    )
}

/// numpy's `round(x, 3)`: halves to even.
fn round3(x: f64) -> f64 {
    let y = x * 1000.0;
    let r = y.round();
    let r = if (y - y.trunc()).abs() == 0.5 {
        2.0 * (y / 2.0).round()
    } else {
        r
    };
    r / 1000.0
}

fn approx_zeta(rng: &mut dyn Draw) -> Question<SimTrial> {
    loop {
        let c = pick(rng, &[5.0, 10.0, 20.0]);
        let r = pick(rng, &[1.0, 2.0, 3.0, 4.0]) as usize;
        let e = pick(rng, &[1.0, 2.0, 3.0, 4.0]) as usize; // the damper's element
        let system = undamped(&[1.0; 4], &[400.0; 4]);
        let result = modal_analysis(&system).expect("modes");
        let mode = &result.modes[r - 1];
        let phi: Vec<f64> = mode.shape_mass_normalized.iter().map(|x| round3(*x)).collect();
        let w = r3(mode.omega_n);
        let lower = if e > 1 { phi[e - 2] } else { 0.0 };
        let stretch = phi[e - 1] - lower;
        if stretch.abs() <= 0.05 {
            continue;
        }
        let zeta = c * stretch * stretch / (2.0 * w);
        let ends = if e > 1 {
            format!(
                "φ<sub>{}</sub> = {} and φ<sub>{e}</sub> = {}",
                e - 1,
                sig(lower),
                sig(phi[e - 1])
            )
        } else {
            format!("φ<sub>1</sub> = {} (the ground still)", sig(phi[0]))
        };
        return Question::number(
            format!(
                "The default chain with a single damper, c = {} N·s/m on element {e}. Its undamped mode {r} \
                 (mass-normalized) has {ends}, at ω = {} rad/s. What ζ does the proportional approximation give it?",
                sig(c),
                n3(w)
            ),
            zeta,
            format!(
                "ζ ≈ φᵀCφ/2ω, and a single damper's φᵀCφ is c times its stretch squared: {} × ({})² / (2 × {}) = {}. \
                 Whether the exact mode agrees depends on how much the damper changes the shape.",
                sig(c),
                n3(stretch),
                n3(w),
                n3(zeta)
            ),
            "",
        )
        .tolerance(0.03)
        .setup(SimTrial {
            dampers: (0..4).map(|i| if i == e - 1 { c } else { 0.0 }).collect(),
            ..SimTrial::default()
        });
    }
}

fn drift_time(rng: &mut dyn Draw) -> Question<SimTrial> {
    let n = pick(rng, &[2.0, 3.0, 4.0]);
    let m = pick(rng, &[0.5, 1.0, 2.0]);
    let c1 = pick(rng, &[1.0, 2.0, 5.0, 10.0]);
    let tau = n * m / c1;
    Question::number(
        format!(
            "A chain of {} masses of {} kg has no spring to the ground, only a damper of {} N·s/m there. Pushed, it \
             slides to a new position as its velocity dies away. With what time constant?",
            n as usize,
            sig(m),
            sig(c1)
        ),
        tau,
        format!(
            "Moving together, the chain is its whole mass on the ground damper: m<sub>total</sub>v' = \
             −c<sub>1</sub>v, a real root λ = −c<sub>1</sub>/Σm, τ = Σm/c<sub>1</sub> = {}/{} = {} s.",
            n3(n * m),
            sig(c1),
            n3(tau)
        ),
        "s",
    )
}

fn made_proportional(_rng: &mut dyn Draw) -> Question<SimTrial> {
    Question::choice(
        "A chain with a single damper has complex modes. Its dampers are replaced by ones proportional to its springs \
         (c<sub>i</sub> = βk<sub>i</sub>). What becomes of its exact modes' shapes?"
            .into(),
        0,
        "They become real, the undamped shapes: with C = βK, ΦᵀCΦ is diagonal, the modes don't couple, and every mass \
         moves in phase or in antiphase."
            .into(),
        &strings(&[
            "They become the real undamped shapes",
            "They stay as complex as they were",
            "They grow more complex",
        ]),
        &[
            "",
            "The single damper made them complex. With C = βK, ΦᵀCΦ is diagonal and the modes are the real undamped \
             ones.",
            "Proportional damping couples no modes: the shapes come out real, every mass in phase or in antiphase.",
        ],
    )
    .predict(SimTrial {
        dampers: vec![20.0, 0.0, 0.0, 0.0],
        ..SimTrial::default()
    })
}

fn damper_at_top(_rng: &mut dyn Draw) -> Question<SimTrial> {
    Question::choice(
        "A single 20 N·s/m damper between m3 and m4 of the default chain. How does the proportional approximation's ζ \
         of mode 4 compare with the exact one?"
            .into(),
        0,
        "About ten times too high (0.17 against 0.017): the approximation counts the damper's stretch in the undamped \
         mode 4, but in the exact mode m3 and m4 move nearly together, so the damper hardly works."
            .into(),
        &strings(&["Far too high", "About right", "Far too low"]),
        &[
            "",
            "The approximation counts the damper's stretch in the undamped mode 4, but in the exact mode m3 and m4 \
             move nearly together, so the damper hardly works.",
            "The approximation keeps the undamped shape, which stretches the damper hard. The exact mode avoids \
             stretching it, so it's the exact ζ that's lower.",
        ],
    )
    .predict(SimTrial {
        dampers: vec![0.0, 0.0, 0.0, 20.0],
        damping_tab: true,
        ..SimTrial::default()
    })
}
