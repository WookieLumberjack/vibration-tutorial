//! Duffing & Mathieu's practice problems, as `course/duffing_trials.py`'s `PROBLEMS`: each question's numbers printed
//! round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/duffing_problems.json`, made from the Python's draws. A problem's title and hint are the export's
//! (`native/data/duffing_page.json`).

use std::f64::consts::PI;

use crate::duffing::{Duffing, Sweep, TWO_PI, gap_stiffness, parametric_amplitudes, response_curve};
use crate::duffing_trials::{DuffingState, MODE_NAMES, MODES};
use crate::live_duffing::Mode;
use crate::practice::{Draw, Problem, Question, Requirement, at_least, kept, number, pick, rounded};
use crate::text::number as sig_with;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<DuffingState>; 16] = [
    Problem {
        key: "backbone",
        make: backbone,
    },
    Problem {
        key: "stiffening",
        make: stiffening,
    },
    Problem {
        key: "escape",
        make: escape,
    },
    Problem {
        key: "pump-frequency",
        make: pump_frequency,
    },
    Problem {
        key: "threshold",
        make: threshold,
    },
    Problem {
        key: "growth-time",
        make: growth_time,
    },
    Problem {
        key: "settled-swing",
        make: settled_swing,
    },
    Problem {
        key: "lean",
        make: lean,
    },
    Problem {
        key: "hysteresis",
        make: hysteresis,
    },
    Problem {
        key: "softening",
        make: softening,
    },
    Problem {
        key: "half-frequency",
        make: half_frequency,
    },
    Problem {
        key: "jump-spec",
        make: jump_spec,
    },
    Problem {
        key: "gap-stiffness",
        make: gap_stiffness_problem,
    },
    Problem {
        key: "gap-level",
        make: gap_level,
    },
    Problem {
        key: "friction-level",
        make: friction_level,
    },
    Problem {
        key: "third-harmonic",
        make: third_harmonic,
    },
];

fn sig(x: f64) -> String {
    sig_with(x, 6)
}

fn n3(x: f64) -> String {
    number(x, 3)
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// A state changed by `f` (`DuffingTrial("", "", **setup)`).
fn state(f: impl FnOnce(&mut DuffingState)) -> DuffingState {
    let mut s = DuffingState::default();
    f(&mut s);
    s
}

fn oscillator(m: f64, k: f64, c: f64, k3: f64) -> Duffing {
    Duffing {
        mass: m,
        stiffness: k,
        damping: c,
        cubic: k3,
        ..Duffing::default()
    }
}

fn backbone(rng: &mut dyn Draw) -> Question<DuffingState> {
    let (m, k) = (pick(rng, &[0.5, 1.0, 2.0]), pick(rng, &[200.0, 400.0, 1000.0]));
    let (k3, a) = (pick(rng, &[5e4, 1e5, 2e5]), pick(rng, &[10.0, 20.0, 30.0, 40.0])); // a in mm
    let osc = oscillator(m, k, 1.0, k3);
    let kap = osc.kappa(a / 1000.0);
    let f = osc.backbone_hz(a / 1000.0);
    Question::number(
        format!(
            "A {} kg mass on a hardening spring, k = {} N/m and k₃ = {} N/m³, swings freely at {} mm. At what \
             frequency, by harmonic balance?",
            sig(m),
            sig(k),
            sig(k3),
            sig(a)
        ),
        f,
        format!(
            "The spring acts on the first harmonic as κ(a) = k + ¾ k₃ a² = {} + 0.75 × {} × {}² = {} N/m, so f = \
             √(κ/m)/2π = {} Hz, against {} Hz for small swings.",
            sig(k),
            sig(k3),
            sig(a / 1000.0),
            n3(kap),
            n3(f),
            n3(osc.natural_hz())
        ),
        "Hz",
    )
    .setup(state(|t| {
        t.mode = Mode::Free;
        t.mass = m;
        t.stiffness = k;
        t.cubic = k3;
        t.damping = 0.5;
    }))
}

fn stiffening(rng: &mut dyn Draw) -> Question<DuffingState> {
    let k = pick(rng, &[200.0, 400.0, 1000.0]);
    let k3 = pick(rng, &[5e4, 1e5, 2e5, 5e5]);
    let a = pick(rng, &[10.0, 20.0, 30.0]);
    let added = 100.0 * 0.75 * k3 * (a / 1000.0).powi(2) / k;
    Question::number(
        format!(
            "A spring with k = {} N/m and k₃ = {} N/m³ swings at {} mm. By how many percent does the cubic stiffen it, \
             as harmonic balance sees it?",
            sig(k),
            sig(k3),
            sig(a)
        ),
        added,
        format!(
            "κ(a) = k + ¾ k₃ a²: the cubic adds ¾ k₃ a²/k = 0.75 × {} × {}²/{} = {} %.",
            sig(k3),
            sig(a / 1000.0),
            sig(k),
            n3(added)
        ),
        "%",
    )
}

fn escape(rng: &mut dyn Draw) -> Question<DuffingState> {
    let k = pick(rng, &[100.0, 400.0, 1000.0, 2500.0]);
    let k3 = pick(rng, &[-1e4, -2e4, -4e4, -1e5]);
    let x = (k / -k3).sqrt();
    Question::number(
        format!(
            "A softening spring, k = {} N/m and k₃ = {} N/m³. Past what amplitude does it push the mass outwards (its \
             escape amplitude)?",
            sig(k),
            sig(k3).replace('-', "−")
        ),
        1000.0 * x,
        format!(
            "k x + k₃ x³ is back to zero at x = √(k/−k₃) = √({}/{}) = {} mm, the potential's hilltop. (The force peaks \
             at 1/√3 of that.)",
            sig(k),
            n3(-k3),
            n3(1000.0 * x)
        ),
        "mm",
    )
    .setup(state(|t| {
        t.mode = Mode::Free;
        t.stiffness = k;
        t.cubic = k3;
        t.damping = 0.8;
    }))
}

fn pump_frequency(rng: &mut dyn Draw) -> Question<DuffingState> {
    let m = pick(rng, &[0.5, 1.0, 2.0, 5.0]);
    let k = pick(rng, &[100.0, 400.0, 1000.0, 4000.0]);
    let fn_ = (k / m).sqrt() / TWO_PI;
    Question::number(
        format!(
            "A {} kg mass on a {} N/m spring. At what frequency should its stiffness pulse to swing it hardest from \
             rest (the first tongue's center)?",
            sig(m),
            sig(k)
        ),
        2.0 * fn_,
        format!(
            "f<sub>n</sub> = √(k/m)/2π = {} Hz; the principal parametric resonance pumps at twice it, {} Hz, and the \
             mass swings at {} Hz, half the pump's frequency.",
            n3(fn_),
            n3(2.0 * fn_),
            n3(fn_)
        ),
        "Hz",
    )
    .setup(state(|t| {
        t.mode = Mode::Pump;
        t.mass = m;
        t.stiffness = k;
        t.cubic = 0.0;
        t.pump = 0.3;
        t.freq_hz = rounded(2.0 * fn_, 4);
    }))
}

fn threshold(rng: &mut dyn Draw) -> Question<DuffingState> {
    let m = pick(rng, &[0.5, 1.0, 2.0]);
    let k = pick(rng, &[100.0, 400.0, 1000.0]);
    let zeta = pick(rng, &[0.005, 0.01, 0.02, 0.05]);
    let c = 2.0 * zeta * (k * m).sqrt();
    Question::number(
        format!(
            "A {} kg mass on a {} N/m spring with damping c = {} N·s/m. Pumped at exactly twice its natural frequency, \
             how deep must the pump μ be to make rest unstable?",
            sig(m),
            sig(k),
            n3(c)
        ),
        4.0 * zeta,
        format!(
            "At Ω = 2ω<sub>n</sub>, (k − mΩ²/4)² + (cΩ/2)² = (μk/2)² leaves c ω<sub>n</sub> = μk/2, so μ = \
             2cω<sub>n</sub>/k = 4ζ, with ζ = c/2√(km) = {}: μ = {}.",
            n3(zeta),
            n3(4.0 * zeta)
        ),
        "",
    )
    .tolerance(0.02)
}

fn growth_time(rng: &mut dyn Draw) -> Question<DuffingState> {
    let fn_ = pick(rng, &[2.0, 3.18, 5.0, 10.0]);
    let zeta = pick(rng, &[0.005, 0.01, 0.02]);
    let mu = pick(rng, &[0.1, 0.2, 0.3]);
    let rate = (mu / 4.0 - zeta) * TWO_PI * fn_;
    Question::number(
        format!(
            "A spring with f<sub>n</sub> = {} Hz and ζ = {} is pumped at 2f<sub>n</sub> with μ = {}. How long does a \
             small swing take to grow e times?",
            sig(fn_),
            sig(zeta),
            sig(mu)
        ),
        1.0 / rate,
        format!(
            "σ ≈ (μ/4 − ζ) ω<sub>n</sub> = ({}/4 − {}) × 2π × {} = {} /s, so 1/σ = {} s. (Floquet's exact rate is \
             within 1 % of this here.)",
            sig(mu),
            sig(zeta),
            sig(fn_),
            n3(rate),
            n3(1.0 / rate)
        ),
        "s",
    )
}

fn settled_swing(rng: &mut dyn Draw) -> Question<DuffingState> {
    let (m, k, c) = (1.0, 400.0, 1.0);
    let k3 = pick(rng, &[5e4, 1e5, 2e5]);
    let mu = pick(rng, &[0.2, 0.3, 0.4]);
    let f = pick(rng, &[6.4, 6.6, 6.8]);
    let osc = Duffing {
        force: 0.0,
        pump: mu,
        ..oscillator(m, k, c, k3)
    };
    let w = TWO_PI * f;
    let d = ((mu * k / 2.0).powi(2) - (c * w / 2.0).powi(2)).sqrt();
    let kap = m * w * w / 4.0 + d;
    let a = ((kap - k) / (0.75 * k3)).sqrt();
    let (amps, stable) = parametric_amplitudes(&osc, f);
    let top = amps
        .iter()
        .zip(&stable)
        .filter(|(_, s)| **s)
        .map(|(a, _)| *a)
        .fold(f64::NEG_INFINITY, f64::max);
    assert!((top - a).abs() < 1e-9 * a, "the stable branch is the one worked out");
    Question::number(
        format!(
            "A 1 kg mass on a hardening spring, k = 400 N/m, k₃ = {} N/m³, c = 1 N·s/m, its stiffness pumped by μ = {} \
             at {} Hz. What amplitude does its half-harmonic swing settle at?",
            sig(k3),
            sig(mu),
            sig(f)
        ),
        1000.0 * a,
        format!(
            "x = a cos(Ωt/2 − θ): (κ(a) − mΩ²/4)² + (cΩ/2)² = (μk/2)². The stable branch is the one detuned the \
             cubic's way: κ(a) = mΩ²/4 + √((μk/2)² − (cΩ/2)²) = {} + {} = {} N/m, so ¾ k₃ a² = {} N/m and a = {} mm.",
            n3(m * w * w / 4.0),
            n3(d),
            n3(kap),
            n3(kap - k),
            n3(1000.0 * a)
        ),
        "mm",
    )
    .setup(state(|t| {
        t.mode = Mode::Pump;
        t.cubic = k3;
        t.pump = mu;
        t.freq_hz = f;
    }))
}

fn lean(_rng: &mut dyn Draw) -> Question<DuffingState> {
    Question::choice(
        "A hardening spring (k = 400 N/m, so 3.18 Hz for small swings) is swept up in frequency. Where does its swing \
         jump down?"
            .into(),
        0,
        "Above the linear resonance, at 4.45 Hz: the curve leans right along the backbone, a big swing being a stiff \
         one, and the upper branch carries the mass past 3.18 Hz to its fold."
            .into(),
        &strings(&["Above 3.18 Hz", "At 3.18 Hz", "Below 3.18 Hz"]),
        &[
            "",
            "That's a linear spring's peak. A hardening spring is stiffer at a big swing, so the curve leans right and \
             the upper branch carries on past 3.18 Hz.",
            "That's a softening spring, leaning left. A hardening one leans right, and jumps down above 3.18 Hz.",
        ],
    )
    .predict(state(|t| t.sweep = Sweep::Up))
}

fn hysteresis(_rng: &mut dyn Draw) -> Question<DuffingState> {
    Question::choice(
        "The same hardening spring is swept up, then back down. Where does it jump up on the way down, against where \
         it jumped down on the way up?"
            .into(),
        0,
        "Lower: the lower branch's fold is at 3.64 Hz, the upper one's at 4.45 Hz. Between them both branches are \
         stable, and which the mass is on depends on where it came from."
            .into(),
        &strings(&["Lower", "At the same frequency", "Higher"]),
        &[
            "",
            "The two folds are at different frequencies, 3.64 and 4.45 Hz; between them both branches are stable, and \
             which one it's on depends on where it came from.",
            "On the way down the mass is on the lower branch, whose fold, at 3.64 Hz, is below the upper's 4.45 Hz.",
        ],
    )
    .predict(state(|t| t.sweep = Sweep::UpDown))
}

fn softening(_rng: &mut dyn Draw) -> Question<DuffingState> {
    Question::choice(
        "A softening spring (k₃ < 0, 3.18 Hz for small swings) is swept up. Where does its swing jump?".into(),
        0,
        "Up, below 3.18 Hz (at 2.97 Hz): a softening spring's curve leans left, so the lower branch reaches its fold \
         first and the mass jumps up to the upper one."
            .into(),
        &strings(&[
            "Up, below 3.18 Hz",
            "Down, above 3.18 Hz",
            "Nowhere: it softens smoothly",
        ]),
        &[
            "",
            "That's a hardening spring, leaning right. A softening spring's curve leans left, so on the way up the \
             lower branch folds first, below 3.18 Hz, and the swing jumps up.",
            "Driven hard enough, a softening spring's curve leans left far enough to fold, so the swing jumps.",
        ],
    )
    .predict(state(|t| {
        t.damping = 0.8;
        t.cubic = -2e4;
        t.force = 1.25;
        t.sweep = Sweep::Up;
    }))
}

fn half_frequency(_rng: &mut dyn Draw) -> Question<DuffingState> {
    Question::choice(
        "No force, but the spring's stiffness pulses ±30 % at 6.37 Hz, twice its natural frequency. At what frequency \
         does the mass end up swinging?"
            .into(),
        0,
        "At half the pump's, 3.18 Hz: each pulse comes when the stretch adds energy, twice a swing. Rest is unstable \
         there, and the noise grows into the swing."
            .into(),
        &strings(&[
            "3.18 Hz, half the pump's",
            "6.37 Hz, the pump's",
            "12.7 Hz, twice the pump's",
            "It stays at rest",
        ]),
        &[
            "",
            "The pump changes the stiffness, it doesn't push: the swing it grows is at the natural frequency, half the \
             pump's, each pulse adding energy twice a swing.",
            "Pumping at twice f<sub>n</sub> grows a swing at f<sub>n</sub>: the stiffness pulses twice a swing.",
            "At twice the natural frequency rest is unstable: the slightest noise grows into the swing.",
        ],
    )
    .predict(state(|t| {
        t.mode = Mode::Pump;
        t.cubic = 0.0;
        t.pump = 0.3;
        t.freq_hz = rounded(20.0 / PI, 4);
    }))
}

fn gap_stiffness_problem(rng: &mut dyn Draw) -> Question<DuffingState> {
    let k = pick(rng, &[5e3, 1e4, 2e4]);
    let gap = pick(rng, &[1.0, 2.0]);
    let amp = gap * pick(rng, &[1.5, 2.0, 3.0, 5.0]);
    let r = gap / amp;
    let keq = gap_stiffness(k, gap * 1e-3, amp * 1e-3);
    Question::number(
        format!(
            "A spring of {} N/m behind a {} mm gap (it pushes only once the stretch passes the gap) swings at {} mm \
             amplitude. What stiffness does its first harmonic add, in N/m?",
            sig(k),
            sig(gap),
            sig(amp)
        ),
        keq,
        format!(
            "With r = δ₀/a = {}/{} = {}, k<sub>eq</sub> = k<sub>g</sub>(1 − (2/π)(arcsin r + r√(1 − r²))) = {} × (1 − \
             0.6366 × ({} + {})) = {} N/m. It rises from 0 at the gap toward k<sub>g</sub> far past it: a gap stiffens \
             as the level grows.",
            sig(gap),
            sig(amp),
            n3(r),
            sig(k),
            n3(r.asin()),
            n3(r * (1.0 - r * r).sqrt()),
            n3(keq)
        ),
        "N/m",
    )
}

fn gap_level(_rng: &mut dyn Draw) -> Question<DuffingState> {
    Question::choice(
        "A structure with a gap (a spring that only touches once a stretch passes a clearance) is tested at two levels \
         so low that the stretch never reaches it. What do its two FRFs show?"
            .into(),
        0,
        "The same FRF, the linear one: the gap never closes, so nothing nonlinear happens. A level test only tests the \
         levels it's run at: test at the levels the structure works at."
            .into(),
        &strings(&[
            "The same, linear FRF",
            "A peak leaning to higher frequency",
            "Jumps between sweeping up and down",
            "Odd harmonics in the response",
        ]),
        &[
            "",
            "A peak leans when the stiffness changes with the amplitude; the gap never closes here, so the stiffness is \
             the linear one.",
            "Jumps come with a leaning peak, at levels where the gap closes; here it never does.",
            "Harmonics need a force that isn't in proportion to the motion; with the gap open, every force is.",
        ],
    )
}

fn friction_level(_rng: &mut dyn Draw) -> Question<DuffingState> {
    Question::choice(
        "A structure with Coulomb friction is tested at a low and then a high force. How does its peak FRF |X/F| \
         change?"
            .into(),
        0,
        "It rises: friction is a fixed force, so at a higher level it's a smaller share of the motion's forces and \
         damps less (its describing function is an equivalent damper c<sub>eq</sub> = 4F<sub>f</sub>/πΩa, falling as \
         a grows)."
            .into(),
        &strings(&[
            "It rises",
            "It falls",
            "It doesn't change",
            "It leans to a higher frequency",
        ]),
        &[
            "",
            "Friction is a fixed force: at a higher level it's a smaller share of the motion's forces and damps less, \
             so the peak rises.",
            "Friction's equivalent damper, 4F<sub>f</sub>/πΩa, falls as a grows, so the FRF depends on the level: the \
             peak rises.",
            "Friction changes the damping, not the stiffness: the peak grows taller; it doesn't lean.",
        ],
    )
}

fn third_harmonic(rng: &mut dyn Draw) -> Question<DuffingState> {
    let k3 = pick(rng, &[1e6, 2e6, 5e6]);
    let amp = pick(rng, &[2.0, 5.0, 10.0]);
    let f3 = 0.25 * k3 * (amp / 1000.0).powi(3);
    Question::number(
        format!(
            "A cubic spring k₃x³ with k₃ = {} N/m³ swings at {} mm amplitude. How large is its force's third harmonic \
             (the 3X a spectrum shows), in N?",
            sig_with(k3, 2),
            sig(amp)
        ),
        f3,
        format!(
            "cos³u = ¾ cos u + ¼ cos 3u, so k₃(a cos u)³ has ¼k₃a³ at 3u: ¼ × {} × ({} × 10⁻³)³ = {} N, a third of its \
             first harmonic. It grows as a³: distortion shows the nonlinearity at a single level.",
            sig_with(k3, 2),
            sig(amp),
            n3(f3)
        ),
        "N",
    )
}

fn has_jump(osc: &Duffing) -> bool {
    !response_curve(osc, 3.0 * osc.natural_hz(), 1200).folds.is_empty()
}

fn jump_spec(rng: &mut dyn Draw) -> Question<DuffingState> {
    let f = pick(rng, &[1.0, 2.0, 3.0]);
    let k3 = pick(rng, &[5e4, 1e5, 2e5]);
    let base = Duffing {
        force: f,
        cubic: k3,
        ..Duffing::default()
    };
    let (mut lo, mut hi) = (0.01f64, 50.0f64);
    for _ in 0..40 {
        // the damping at which the folds vanish
        let mid = (lo * hi).sqrt();
        if has_jump(&Duffing { damping: mid, ..base }) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let least = hi;
    let design = rounded(1.2 * least, 3);
    let damped = Duffing {
        damping: 1.4 * least,
        ..base
    };
    let lowest = (10_000.0 * response_curve(&damped, 3.0 * base.natural_hz(), 1200).peak()).floor() / 10.0;
    let goal = Box::new(move |t: &DuffingState| {
        let osc = t.oscillator();
        let peak = response_curve(&osc, 3.0 * osc.natural_hz(), 1200).peak();
        let jumps = has_jump(&osc);
        let driven = t.mode == Mode::Drive;
        vec![
            kept("The mass", t.mass, base.mass, "kg"),
            kept("k", t.stiffness, base.stiffness, "N/m"),
            kept("k₃", t.cubic, k3, "N/m³"),
            kept("The drive F", t.force, f, "N"),
            Requirement {
                wanted: "Driven, not pumped".into(),
                now: MODE_NAMES[MODES.iter().position(|m| *m == t.mode).expect("a mode")].into(),
                met: driven,
                given: false,
            },
            Requirement {
                wanted: "No jump: one steady amplitude at every frequency".into(),
                now: if jumps { "jumps" } else { "no jump" }.into(),
                met: !jumps,
                given: false,
            },
            at_least("The peak swing", 1000.0 * peak, lowest, "mm"),
        ]
    });
    let with_damping = move |c: f64| {
        state(|t| {
            t.force = f;
            t.cubic = k3;
            t.damping = c;
        })
    };
    Question::spec(
        format!(
            "A 1 kg mass on a hardening spring (k = 400 N/m, k₃ = {} N/m³) driven by {} N jumps on a sweep. Choose its \
             damping so that it doesn't jump at all, but still swings to {} mm or more at its peak.",
            sig(k3),
            sig(f),
            n3(lowest)
        ),
        format!(
            "More damping lowers the peak, so the curve leans less and stops folding over: the folds meet and vanish \
             at c ≈ {} N·s/m. Above that the peak keeps falling, to {} mm at about {} N·s/m: c = {} N·s/m, say.",
            n3(least),
            n3(lowest),
            n3(1.4 * least),
            n3(design)
        ),
        with_damping(1.0),
        goal,
        with_damping(design),
    )
}
